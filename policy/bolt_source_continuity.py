"""Retain an untouched bolt association when fixed RGB views prove continuity."""
import cv2
import numpy as np

from .vision import _decode, _source_masks
from .vision_geometry import SHAPES


def remains_at_source(vision, obs, proposal):
    if vision.initial_images is None or vision.goal_images is None:
        return False
    model = SHAPES[(proposal["kind"], proposal["size"])]
    points = model @ np.asarray(proposal["source_rotation"]).T + np.asarray(proposal["source"])
    passed = 0
    for name in ("left", "right"):
        if name not in vision.cameras:
            continue
        initial = vision.initial_images[name]
        goal = vision.goal_images[name]
        current = _decode(obs["images"][name])
        if current is None or initial is None or goal is None:
            continue
        hull = cv2.convexHull(np.round(vision.cameras[name].project(points)).astype(np.int32))
        covered = np.zeros(initial.shape[:2], np.uint8)
        cv2.fillConvexPoly(covered, hull, 1)
        visible = covered.astype(bool) & _source_masks(initial, goal).astype(bool)
        if np.count_nonzero(visible) < 35:
            continue
        after = current[visible].astype(np.int16)
        old = np.mean(np.abs(after - initial[visible]), axis=1)
        background = np.mean(np.abs(after - goal[visible]), axis=1)
        if np.mean((old < 17) & (old < .48 * background)) >= .76:
            passed += 1
    return passed == 2
