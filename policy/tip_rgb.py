"""Reassociate an intentionally tipped bolt using simultaneous fixed RGB views."""

import math

import numpy as np

from .vision import _RecoverySearch, _decode, _fit_source, _source_masks, _source_regions
from .vision_geometry import PARTS, TABLE_Z


class _TipCorridor(_RecoverySearch):
    def __init__(self, proposal, direction):
        self.origin = np.asarray(proposal["source"][:2])
        self.direction = np.asarray(direction[:2])
        self.length = PARTS[("bolt", proposal["size"])][0]
        centre = self.origin + .57 * self.length * self.direction
        super().__init__(centre, np.asarray(proposal["target"]), proposal["destination"], "bolt",
                         "table", np.asarray(proposal["target_axis"]))

    def accepts(self, origin, local, mode):
        if mode != "flat" or not super().accepts(origin, local, mode):
            return False
        travel = origin[:2] - self.origin
        along = float(travel @ self.direction)
        sideways = np.linalg.norm(travel - along * self.direction)
        return .006 < along < self.length + .055 and sideways < .047


def recover_tipped(vision, obs, proposal, direction, before):
    fixture = vision.fixture
    cameras = {name:camera for name,camera in vision.cameras.items() if name in ("left", "right")}
    if fixture is None or len(cameras) != 2:
        return None
    current = {name:_decode(obs["images"][name]) for name in cameras}
    goal = {name:_decode(obs["goal"][name]) for name in cameras}
    if any(im is None for im in (*current.values(), *goal.values())):
        return None
    detections = _source_regions(cameras, current, goal, fixture, height=.13)
    prior_images = {name: _decode(before[name]) for name in cameras}
    for name in cameras:
        prior = prior_images[name]
        if prior is None:
            return None
        appeared = _source_masks(current[name], prior)
        detections[name] = [
            blob for blob in detections[name]
            if np.mean(appeared[blob[4][:, 1], blob[4][:, 0]]) > .28
        ]
    corridor = _TipCorridor(proposal, direction)
    fit = _fit_source(("bolt", proposal["size"]), cameras, detections, fixture, [], current,
                      TABLE_Z, search=corridor)
    if (fit is None or fit[0] > 1.5) and proposal["size"] >= 24:
        changed = _source_regions(cameras, current, prior_images, fixture, height=.13)
        fit = _fit_source(("bolt", proposal["size"]), cameras, changed, fixture, [], current,
                          TABLE_Z, search=corridor)
    if fit is None or fit[0] > 1.5:
        return None
    score, _, origin, rotation, pose = fit
    return dict(proposal, source=origin.tolist(), source_rotation=rotation.tolist(), source_pose=pose,
                source_floor=TABLE_Z, tipped_rgb=True, axis=(-rotation[:, 0]).tolist(),
                yaw=math.atan2(rotation[1, 0], rotation[0, 0]), vision_error=float(score))
