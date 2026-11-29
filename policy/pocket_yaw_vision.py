"""Fit the measured phase of a held hex nut from the wrist RGB silhouette."""
import math

import cv2
import numpy as np

from .arm import quat_rotation
from .vision_geometry import PARTS, wrist_camera


PERIOD = math.pi / 3.


def wrapped(angle):
    return (angle + .5 * PERIOD) % PERIOD - .5 * PERIOD


def _cyan_strength(rgb):
    b, g, r = np.moveaxis(rgb.astype(np.float32), -1, 0)
    return np.clip((np.minimum(b, g) - r - 16.) / 85., 0., 1.)


def estimate(image, proprio, size, position, rotation, reference_yaw, *, camera=None, contact_phase=False):
    if image is None or abs(float(rotation[2][2])) < .91:
        return None
    camera = camera or wrist_camera(proprio)
    centre = np.asarray(position, dtype=float)
    thickness, width, _ = PARTS[("nut", int(size))]
    view = camera.position - centre
    if contact_phase and abs(view[2]) / np.linalg.norm(view) < .24:
        return None
    direction = 1. if view[2] > 0. else -1.
    centre = centre + [0., 0., direction * .5 * thickness]
    closing = quat_rotation(proprio["ee_quat"])[:2, 1]
    if np.linalg.norm(closing) < .75:
        return None
    closing /= np.linalg.norm(closing)
    bounds = (-.006, -.004, -.002, 0., .002, .004, .006) if contact_phase else (-.004, -.002, 0., .002, .004)
    centre_shifts = np.array([(x, y, z) for x in bounds for y in bounds for z in (-.003, 0., .003)], dtype=float)
    if contact_phase:
        jaw_yaw = math.atan2(closing[1], closing[0])
        if abs(wrapped(jaw_yaw - reference_yaw)) < math.radians(20.):
            return None
        local = np.radians([-6., -3., 0., 3., 6.])
        candidates = np.r_[reference_yaw + local, jaw_yaw + local]
    else:
        candidates = reference_yaw + np.arange(20) * PERIOD / 20
    yaw = candidates[:, None] + np.arange(6)[None, :] * PERIOD
    outward = np.stack([np.cos(yaw), np.sin(yaw)], axis=2)
    side = np.stack([-np.sin(yaw), np.cos(yaw)], axis=2)
    width_half = width / 2.
    fractions = np.linspace(-.74, .74, 5)
    edge = width_half * outward[:, :, None] + (fractions[None, None, :, None] *
                                                (width_half / math.sqrt(3)) * side[:, :, None])
    normal = np.repeat(outward[:, :, None], len(fractions), axis=2).reshape(len(candidates), -1, 2)
    edges = edge.reshape(len(candidates), -1, 2)
    visible = np.abs(normal @ closing) < .76
    margin = .0008 + .030 * width

    def sample(offset):
        plane = edges + offset * normal
        xyz = np.concatenate([plane, np.zeros((*plane.shape[:-1], 1))], axis=2)
        locations = xyz[:, None] + centre[None, None, None, :] + centre_shifts[None, :, None, :]
        projected = camera.project(locations).reshape(-1, edges.shape[1], 2).astype(np.float32)
        values = cv2.remap(image, projected[..., 0], projected[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        return values.reshape(len(candidates), len(centre_shifts), edges.shape[1], 3)

    interior = sample(-margin)
    exterior = sample(margin)
    contrast = _cyan_strength(exterior) - _cyan_strength(interior)
    if contact_phase:
        grey_difference = (interior.astype(np.float32).mean(axis=3) - exterior.astype(np.float32).mean(axis=3)) / 150.
        contrast = np.maximum(contrast, .60 * grey_difference)
    positive = contrast > .30
    inside_gray = np.clip(interior.astype(np.float32).mean(axis=3) / 105., .25, 1.)
    active = visible[:, None, :]
    raw = np.sum((np.maximum(contrast, -.20) * inside_gray) * active, axis=2) / np.maximum(1., np.sum(active, axis=2))
    preference = .02 * np.linalg.norm(centre_shifts / [.004, .004, .006], axis=1)
    score = raw - preference[None, :]
    best_angle, best_center = np.unravel_index(np.argmax(score), score.shape)
    best = float(score[best_angle, best_center])
    if contact_phase:
        alternate = float(np.max(score[5:] if best_angle < 5 else score[:5]))
    else:
        flipped = (best_angle + len(candidates) // 2) % len(candidates)
        alternate = float(np.max(score[flipped]))
    coverage = float(np.count_nonzero(positive[best_angle, best_center] & visible[best_angle]) / np.count_nonzero(visible[best_angle]))
    return {"yaw": float(candidates[best_angle]), "strength": best, "phase_margin": best - alternate, "coverage": coverage,
            "center_shift": centre_shifts[best_center].tolist(),
            "phase": ("jaw" if best_angle >= 5 else "target") if contact_phase else None}
