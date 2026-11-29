"""Resolve small-nut ambiguity from the closer pre-grasp camera pose."""

import itertools
import math

import cv2
import numpy as np

from .settings import release_option
from . import vision


class LocalSource:
    def __init__(self, centre):
        self.centre = centre[:2]

    def accepts(self, origin, _fixture_local, _mode):
        return np.linalg.norm(origin[:2] - self.centre[:2]) < .030


def register_nut_axis(perception, obs, proposal):
    source = np.asarray(proposal["source"], dtype=float)
    floor = float(proposal.get("source_floor", vision.TABLE_Z))
    if abs(floor - vision.TABLE_Z) > .006:
        return None
    side = {name: camera for name, camera in perception.cameras.items() if name != "wrist"}
    current = {name: vision._decode(obs["images"][name]) for name in side}
    if len(current) < 2 or any(image is None for image in current.values()):
        return None
    blobs = vision._source_regions(side, current, perception.goal_images, perception.fixture)
    wrist = vision.wrist_camera(obs["proprio"])
    image = vision._decode(obs["images"]["wrist"])
    if image is None:
        return None
    points = np.array(list(itertools.product((source[0] - .033, source[0] + .033),
                                              (source[1] - .033, source[1] + .033),
                                              (floor, floor + .042))))
    projected = wrist.project(points)
    if not np.isfinite(projected).all():
        return None
    keep = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(keep, cv2.convexHull(projected.round().astype(np.int32)), 1)
    blue, green, red = cv2.split(image.astype(np.int16))
    gray = (abs(blue - red) < 33) & (abs(blue - green) < 23) & (red > 58)
    mask = cv2.morphologyEx((gray & (blue > 76)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blobs["wrist"] = vision._blobs(mask, keep)
    if not blobs["wrist"]:
        return None
    cameras = {**side, "wrist": wrist}
    current["wrist"] = image
    key = ("nut", int(proposal["size"]))
    matches = [
        vision._fit_source(key, cameras, blobs, perception.fixture, [], current, floor,
                           search=LocalSource(source), pose_hint=mode)
        for mode in ("flat", "edge")
    ]
    choices = [item for item in matches if item is not None]
    if len(choices) < 2:
        return None
    best, other = sorted(choices, key=lambda item: item[0])
    cost, _, origin, rotation, mode = best
    prior_axis = np.asarray(proposal["axis"], dtype=float)
    axis = rotation[:, 2]
    shift = np.linalg.norm(origin - source)
    if cost > 1.5 or other[0] - cost < 1.0 or shift > .017:
        return None
    agreement = abs(float(axis @ prior_axis))
    if agreement > .94:
        return None
    if (release_option("RC_DITTO_M20_NUT_AXIS_GUARDED") == "1" and mode == "edge"
            and abs(float(prior_axis[2])) < .35 and agreement > .25
            and not proposal.get("_m20_axis_refine_retry")):
        # Edge fits initialise from each image's two perpendicular silhouette
        # axes. A confident posture score alone cannot justify a third heading.
        return None
    return dict(proposal, source=origin.tolist(), source_rotation=rotation.tolist(), axis=axis.tolist(),
                yaw=math.atan2(rotation[1, 0], rotation[0, 0]), source_pose=mode, vision_error=float(cost))
