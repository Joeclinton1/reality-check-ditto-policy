"""Compare proud and nominal nut pose hypotheses in simultaneous static views."""
from itertools import product

import cv2
import numpy as np

from .pocket_yaw_vision import _cyan_strength
from .vision import _decode
from .vision_geometry import PARTS


def _ring_template(width, thickness, yaw):
    angles = yaw + np.arange(6) * np.pi / 3 + np.pi / 6
    radius = width / np.sqrt(3)
    corners = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.concatenate([np.column_stack([corners, np.full(6, z)])
                           for z in [-thickness / 2, thickness / 2]])


def _scores(camera, image, background, part, offsets, angles):
    centre = np.asarray(part["target"])
    thickness, width, _ = PARTS[("nut", 24)]
    hsv_diff = np.abs(image.astype(np.float32) - background.astype(np.float32)).mean(axis=2)
    evidence = .7 * np.clip(hsv_diff / 80., 0., 1.) + .3 * (1 - _cyan_strength(image))
    values = []
    for angle in angles:
        mesh = _ring_template(width, thickness, angle)
        uv = camera.project(mesh + centre)
        ids = cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
        a, b = mesh[ids], mesh[np.roll(ids, -1)]
        inside = np.mean(mesh, axis=0)
        frac = np.linspace(.09, .91, 8)
        edges = (a[:, None, :] * frac[None, :, None] +
                 b[:, None, :] * (1. - frac[None, :, None])).reshape(-1, 3)
        active = np.ones(len(edges), dtype=bool)
        # Cyan deck hides lower edges below its top plane.
        active[(edges[:, 2] < -.004)] = False
        edges = edges[active]
        if len(edges) < 12:
            return None
        points = np.concatenate([edges + (inside - edges) * .10,
                                 edges - (inside - edges) * .12])
        pixels = camera.project(points[None, ...] + centre + offsets[:, None]).astype(np.float32)
        pix = cv2.remap(evidence, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT).reshape(len(offsets), 2, len(edges))
        contrast = pix[:, 0] - pix[:, 1]
        values.append(np.mean(np.clip(contrast, -.28, .80), axis=1))
    return np.asarray(values)


def probe(vision, obs, part):
    if vision.cameras is None:
        return None
    offsets = np.asarray(list(product((-.004, -.002, 0., .002, .004),
                                      (-.004, -.002, 0., .002, .004),
                                      (-.002, 0., .002, .004, .006, .008, .010, .012))))
    target_yaw = float(part["target_yaw"])
    angles = target_yaw + np.radians(np.arange(0, 60, 5))
    results = []
    for name in ("left", "right"):
        camera = vision.cameras.get(name)
        image = _decode(obs["images"][name])
        if camera is None or image is None:
            return None
        initial = vision.initial_images[name]
        goal = vision.goal_images[name]
        nominal = _scores(camera, goal, initial, part, offsets, angles[:1])
        actual = _scores(camera, image, initial, part, offsets, angles)
        if nominal is None or actual is None:
            return None
        calibration = offsets[np.argmax(nominal[0])]
        results.append((calibration, actual, float(np.max(nominal))))
    def fit(views):
        a = np.mean([t[1] for t in views], axis=0)
        score = a - .012 * np.linalg.norm(offsets[:, :2], axis=1)[None, :] / .004
        ang, j = np.unravel_index(np.argmax(score), score.shape)
        raised = offsets[:, 2] >= .004
        low = offsets[:, 2] <= .002
        return {"xyz_mm": (offsets[j] * 1e3).tolist(), "yaw_deg": int(ang * 5),
                "score": float(score[ang, j]), "raised_margin": float(np.max(score[:, raised]) - np.max(score[:, low])),
                "height_curve": np.max(score, axis=0).reshape(25, 8).max(axis=0).tolist()}
    return {"joint": fit(results), "views": [dict(fit([r]), goal_calibration_mm=(r[0] * 1e3).tolist(),
                                                goal_strength=r[2]) for r in results]}
