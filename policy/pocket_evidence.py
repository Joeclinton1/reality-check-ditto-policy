"""Two-view registration of a placed nut against its goal-image pixels."""
from itertools import product

import cv2
import numpy as np

from .vision import SHAPES, _decode, _goal_mask


def pocket_evidence(vision, obs, part):
    target = np.asarray(part["target"])
    rotation = np.asarray(part["target_rotation"])
    shape = SHAPES[(part["kind"], part["size"])] @ rotation.T + target
    offsets = np.asarray(list(product((-.003, -.0015, 0., .0015, .003),
                                      (-.003, -.0015, 0., .0015, .003),
                                      (0., .0015, .004, .007, .010))))
    offsets = offsets[np.linalg.norm(offsets[:, :2], axis=1) <= .0035]
    view_costs = []
    counts = []
    for name in ("left", "right"):
        camera = vision.cameras.get(name)
        if camera is None:
            return None
        initial = vision.initial_images[name]
        goal = vision.goal_images[name]
        current = _decode(obs["images"][name])
        if current is None:
            return None
        aimed = camera.project(shape)
        if not np.isfinite(aimed).all():
            return None
        mask = np.zeros(goal.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(aimed.round().astype(np.int32)), 1)
        y, x = np.nonzero(mask & _goal_mask(initial, goal))
        if len(x) < 18:
            return None
        pixel = np.column_stack([x, y]).astype(np.float32)
        desired = goal[y, x].astype(np.float32)
        before = initial[y, x].astype(np.float32)
        contrast = np.maximum(20., np.abs(desired - before).mean(axis=1))
        shift = camera.project(target + offsets) - camera.project(target)
        mapped = (pixel[None] + shift[:, None]).astype(np.float32)
        sampled = cv2.remap(current, mapped[..., 0], mapped[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        normalized = np.abs(sampled - desired).mean(axis=2) / contrast[None]
        agree = np.mean(normalized < .55, axis=1)
        view_costs.append(agree)
        counts.append(len(x))
    cost = np.mean(view_costs, axis=0) - .018 * np.linalg.norm(offsets[:, :2], axis=1) / .003
    seated = offsets[:, 2] <= .0015
    index = np.flatnonzero(seated)[np.argmax(cost[seated])]
    elevated = float(np.max(cost[~seated]))
    return {"cost": float(cost[index]), "raised": elevated,
            "view": [float(scores[index]) for scores in view_costs], "count": counts,
            "offset_mm": (offsets[index] * 1000).tolist()}


def confident_seated(evidence):
    return bool(evidence and min(evidence["view"]) > .72 and evidence["cost"] > .84
                and evidence["cost"] - evidence["raised"] > .028)
