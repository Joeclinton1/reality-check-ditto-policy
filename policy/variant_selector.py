"""Rank analytical motion alternatives using offline measured outcomes."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

KINDS = ("bolt", "nut", "washer")
DESTINATIONS = ("hole", "pocket", "tray", "bolt")
GROUPS = tuple(f"{kind}:{destination}" for kind in KINDS for destination in DESTINATIONS)
SCHEMA_VERSION = 1


def group_for(part):
    return f"{part.get('kind')}:{part.get('destination')}"


def geometry_features(part):
    source = np.asarray(part["source"], dtype=float)
    target = np.asarray(part["target"], dtype=float)
    axis = np.asarray(part.get("axis", (0., 0., 1.)), dtype=float)
    goal_axis = np.asarray(part.get("target_axis", (0., 0., 1.)), dtype=float)
    shift = target - source
    source_bearing = math.atan2(source[1], source[0])
    target_bearing = math.atan2(target[1], target[0])
    fixture_yaw = float(part.get("fixture_yaw", 0.))
    bearing_vector = np.array([math.cos(target_bearing), math.sin(target_bearing)])
    across_bearing = np.array([-bearing_vector[1], bearing_vector[0]])
    return np.array([
        float(part["size"]) / 30., float(bool(part.get("support"))),
        *source, *target, *shift,
        float(np.linalg.norm(source[:2])), float(np.linalg.norm(target[:2])),
        float(np.linalg.norm(shift[:2])), math.sin(source_bearing - target_bearing),
        math.sin(fixture_yaw), math.cos(fixture_yaw),
        axis[2], abs(axis[2]), goal_axis[2], abs(float(axis @ goal_axis)),
        abs(float(axis[:2] @ bearing_vector)), abs(float(axis[:2] @ across_bearing)),
        abs(axis[0]), abs(axis[1]),
    ], dtype=float)


def candidate_features(part, attempt, mode="geometry"):
    group = np.array([group_for(part) == known for known in GROUPS], dtype=float)
    variants = np.array([attempt == index for index in range(4)], dtype=float)
    bases = np.concatenate((group, variants, np.outer(group, variants).ravel()))
    if mode == "group":
        return bases
    geometry = geometry_features(part)
    return np.concatenate((bases, geometry, np.outer(geometry, variants).ravel()))


class VariantSelector:
    """The weights contain coefficients only. The policy supplies observed part geometry."""

    def __init__(self, model=None):
        self.model = model

    @classmethod
    def load(cls, weights):
        path = Path(weights) / "variant_selector.json"
        if not path.is_file():
            return cls()
        model = json.loads(path.read_text(encoding="utf-8"))
        if model.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported variant selector schema")
        return cls(model)

    def predict(self, part, attempt):
        model = self.model
        x = candidate_features(part, attempt, model["mode"])
        x = np.clip((x - model["center"]) / model["scale"], -5., 5.)
        completion = 1. / (1. + math.exp(-float(np.clip(x @ model["completion_coef"] + model["completion_bias"], -20., 20.))))
        finish = float(np.clip(x @ model["finish_coef"] + model["finish_bias"], 70., 120.))
        return completion, finish, completion * finish + (1. - completion) * model["failed_points"]

    def rank(self, part, candidate_attempts):
        attempts = list(candidate_attempts)
        model = self.model
        if len(attempts) < 2 or model is None or group_for(part) not in model["enabled_groups"] or part.get("support"):
            return attempts
        if not set(attempts) <= {0, 1, 2, 3}:
            return attempts
        # The offline teacher runs have no recorded replay library. Preserve
        # a primary replay-enabled attempt 0 and reorder analytical fallbacks.
        primary = attempts[:1] if attempts[0] == 0 else []
        alternatives = attempts[len(primary):]
        if len(alternatives) < 2:
            return attempts
        values = {}
        for attempt in alternatives:
            try:
                values[attempt] = self.predict(part, attempt)[2]
            except (ValueError, TypeError, KeyError, OverflowError):
                return attempts
        if not all(math.isfinite(value) for value in values.values()):
            return attempts
        best = max(alternatives, key=values.get)
        if values[best] < values[alternatives[0]] + model["minimum_gain"]:
            return attempts
        return primary + sorted(alternatives, key=values.get, reverse=True)
