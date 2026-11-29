"""Attempt one retry when both cameras see the first ordered part at its source."""

import re

import numpy as np

from .ordered_goal import role_slots
from .vision import _placement_clauses


def is_ordered_source(obs, part):
    kind, destination = part["kind"], part["destination"]
    if (kind, destination) not in (("nut", "tray"), ("washer", "hole")):
        return False
    text = obs["instruction"].lower()
    if not re.search(r"\bthen\b", text):
        return False
    _, clauses = _placement_clauses(text)
    roles = role_slots(text, clauses)
    return len(roles) == 2 and roles[0][:3] == (kind, part["size"], destination) and roles[1][:3] != roles[0][:3]


def retry_ordered_source(policy, obs, part):
    if (getattr(policy, "ordered_source_retry_count", 0) or policy.attempt > 1
            or obs["step"] >= 440 or not policy.motion.released or not is_ordered_source(obs, part)):
        return False
    source = np.asarray(part["source"])
    target = np.asarray(part["target"])
    if np.linalg.norm(source[:2] - target[:2]) < .10:
        return False
    fit = policy.vision.recover(obs, part, drop_center=source)
    if (fit is None or fit.get("vision_error", 2.) > 1.45
            or np.linalg.norm(np.asarray(fit["source"]) - source) >= .028):
        return False
    previous_attempt = policy.attempt
    previous_part = policy.part
    policy.ordered_source_retry_count = 1
    policy.part = fit
    policy.attempt = 3
    if policy._begin(fit, allow_staging=False):
        return True
    policy.part = previous_part
    policy.attempt = previous_attempt
    return False
