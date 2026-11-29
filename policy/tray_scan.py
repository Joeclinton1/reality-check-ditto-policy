"""Bounded wrist-camera check for a washer inside the tray."""

import math

import cv2
import numpy as np

from .arm import UP, frame, rotation_quat
from .motion import Waypoint, along
from .vision import _decode
from .vision_geometry import PARTS, TABLE_Z, TRAY, transform_fixture, wrist_camera, yaw_rotation


INNER_RADIUS = {12: .0065, 16: .0085, 20: .0105, 33: .017}


def prepare_tray_scan(motion, fixture):
    optical_focus = transform_fixture(np.array([[*TRAY, .005]]), fixture)[0]
    start, rotation = motion.arm.pose(motion.target)
    travel = start.copy()
    travel[2] = max(.175, travel[2])
    for yaw in (fixture[2], fixture[2] + math.pi):
        scan_rotation = frame(-UP, along(yaw))
        camera = wrist_camera({"ee_pos": np.zeros(3), "ee_quat": rotation_quat(scan_rotation)})
        ray = camera.rotation[:, 2]
        position = optical_focus - camera.position - ray * (.275 / -ray[2])
        transit = position.copy()
        transit[2] = travel[2]
        plan = motion.compile([
            Waypoint("tray_scan", start, rotation, 1., 3),
            Waypoint("tray_scan", travel, rotation, 1.),
            Waypoint("tray_scan", transit, scan_rotation, 1.),
            Waypoint("tray_scan", position, scan_rotation, 1., 8),
        ])
        if plan:
            motion.plan = plan
            motion.cursor = motion.ticks = 0
            return True
    return False


def detect_washer_in_tray(obs, fixture, part, occupied=()):
    size = int(part["size"])
    thickness, diameter, _ = PARTS[("washer", size)]
    inner, outer = INNER_RADIUS[size], diameter / 2
    y = np.arange(-.111 + outer, .111 - outer, .0015)
    x = np.arange(-.121 + outer, -.026 - outer, .0015)
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    centers = transform_fixture(np.column_stack([xy, np.full(len(xy), .004 + thickness)]), fixture)
    if occupied:
        valid = np.ones(len(centers), dtype=bool)
        for point in occupied:
            valid &= np.linalg.norm(centers[:, :2] - np.asarray(point)[:2], axis=1) > .032
        centers = centers[valid]
    if not len(centers):
        return None
    angle = np.arange(36) * math.tau / 36
    directions = np.column_stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)])
    radii = (.70 * inner, inner + .31 * (outer - inner), inner + .67 * (outer - inner), outer + .002)
    rings = np.asarray(radii)[:, None, None] * directions
    camera = wrist_camera(obs["proprio"])
    image = _decode(obs["images"]["wrist"])
    if image is None:
        return None
    uv = np.rint(camera.project(centers[:, None, None] + rings)).astype(int)
    visible = np.all((uv >= [2, 2]) & (uv < [638, 358]), axis=(1, 2, 3))
    uv[..., 0] = np.clip(uv[..., 0], 0, image.shape[1] - 1)
    uv[..., 1] = np.clip(uv[..., 1], 0, image.shape[0] - 1)
    blue, green, red = cv2.split(image.astype(np.int16))
    brightness = red + green + blue
    neutral = (brightness > 186) & (abs(blue - red) < 45) & (abs(green - red) < 42)
    metal = cv2.GaussianBlur(neutral.astype(np.float32), (3, 3), .55)
    band = metal[uv[..., 1], uv[..., 0]].mean(axis=2)
    inside, ring, outside = band[:, 0], band[:, 1:3].mean(axis=1), band[:, 3]
    score = np.where(visible, ring - .50 * inside - .60 * outside, -1.)
    index = int(np.argmax(score))
    if score[index] >= .42 and ring[index] >= .61 and inside[index] <= .43 and outside[index] <= .34:
        return centers[index] - [0., 0., thickness / 2]
    return _tilted_washer(camera, fixture, metal, thickness, outer, directions, radii, occupied)



def _tilted_washer(camera, fixture, metal, thickness, outer, directions, radii, occupied):
    # The tray lip can support a washer at a steep angle. Reconstruct its
    # center near a visible metal component at the corresponding support height.
    vertices = np.array([[x, y, z] for x in (-.121, -.026) for y in (-.111, .111)
                         for z in (.004, .023)])
    hull = cv2.convexHull(np.rint(camera.project(transform_fixture(vertices, fixture))).astype(np.int32))
    crop = np.zeros(metal.shape, dtype=np.uint8)
    cv2.fillConvexPoly(crop, hull, 1)
    blob_count, _, stats, pixels = cv2.connectedComponentsWithStats((metal > .52).astype(np.uint8) & crop)
    visible = [pixels[i] for i in range(1, blob_count) if 12 <= stats[i, cv2.CC_STAT_AREA] <= 520]
    if not visible:
        return None
    visible = np.asarray(visible[:12], dtype=float)
    shifts = np.array([[dx, dy, 0.] for dx in (-.003, 0., .003) for dy in (-.003, 0., .003)])
    origin = np.r_[fixture[:2], TABLE_Z]
    local_basis = yaw_rotation(fixture[2])
    best = None
    for tilt in np.radians((32., 46., 60., 73.)):
        height = TABLE_Z + .004 + outer * math.sin(tilt) + thickness * .5 * math.cos(tilt)
        centres = (camera.plane(visible, height)[:, None, :] + shifts).reshape(-1, 3)
        inside = (centres - origin) @ local_basis
        keep = (-.121 < inside[:, 0]) & (inside[:, 0] < -.026) & (abs(inside[:, 1]) < .111)
        for previous in occupied:
            keep &= np.linalg.norm(centres[:, :2] - np.asarray(previous)[:2], axis=1) > .032
        centres = centres[keep]
        if not len(centres):
            continue
        for yaw in np.arange(12) * math.tau / 12:
            across = np.array([math.cos(yaw), math.sin(yaw), 0.])
            up = np.array([-math.sin(yaw) * math.cos(tilt), math.cos(yaw) * math.cos(tilt), math.sin(tilt)])
            diffuse = directions[:, :2] @ np.stack([across, up])
            rings = np.asarray(radii)[:, None, None] * diffuse
            front = np.cross(across, up) * thickness / 2
            if (camera.position - centres[0]) @ front < 0.:
                front = -front
            uv = np.rint(camera.project(centres[:, None, None] + rings + front)).astype(int)
            in_image = np.all((uv >= [2, 2]) & (uv < [638, 358]), axis=(1, 2, 3))
            uv[..., 0] = np.clip(uv[..., 0], 0, metal.shape[1] - 1)
            uv[..., 1] = np.clip(uv[..., 1], 0, metal.shape[0] - 1)
            band = metal[uv[..., 1], uv[..., 0]].mean(axis=2)
            opening, annulus, margin = band[:, 0], band[:, 1:3].mean(axis=1), band[:, 3]
            qualified = in_image & (annulus > .58) & (opening < .39) & (margin < .35)
            confidence = np.where(qualified, annulus - .55 * opening - .62 * margin, -1.)
            index = int(np.argmax(confidence))
            if confidence[index] > .43 and (best is None or confidence[index] > best[0]):
                best = (confidence[index], centres[index])
    return None if best is None else best[1]
