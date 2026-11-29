"""Fixture clearance for open-jaw M12 washer pickups and recoveries."""
from itertools import product
import math

import numpy as np

from .arm import blend_rotation
from .motion import finger_reach


# Public fixture v3: solid deck, tray floor and three perimeter walls.
FIXTURE_BOXES = np.array([
    [[-.026, -.115, .004], [.125, .115, .115]],
    [[-.125, -.115, 0.], [.125, .115, .004]],
    [[-.125, -.115, .004], [-.121, .115, .022]],
    [[-.121, -.115, .004], [-.026, -.111, .022]],
    [[-.121, .111, .004], [-.026, .115, .022]],
])
PICKUP_PHASES = {"transit", "approach", "pregrasp", "grasp", "close"}
CORNERS = np.array(list(product((-1., 1.), repeat=3)))


def pad_centers_and_radii(opening):
    width = .126 * float(np.clip(opening, 0., 1.))
    reach = finger_reach(width)
    centers = np.array([[0., sign * (width * .5 + .004), reach - .0325] for sign in (-1., 1.)])
    return centers, np.array([.0135, .007, .033])


def clear_pad_sweep(motion, part):
    """Check both gripper pads along the commanded pickup in fixture coordinates."""
    fixture_center = part.get("fixture_center")
    if fixture_center is None or part.get("fixture_yaw") is None:
        return False
    yaw = float(part["fixture_yaw"])
    sine, cosine = math.sin(yaw), math.cos(yaw)
    fixture_rotation = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])
    fixture_center = np.asarray(fixture_center)
    margin = np.array([.005, .005, .004])
    low = FIXTURE_BOXES[:, 0] - margin
    high = FIXTURE_BOXES[:, 1] + margin
    previous_pos, previous_rot = motion.arm.pose(motion.target)
    previous_grip = motion.gripper

    for _, knot, _ in motion.plan:
        if knot.phase not in PICKUP_PHASES:
            break
        length = np.linalg.norm(knot.position - previous_pos)
        for fraction in np.linspace(0., 1., 1 + max(2, int(np.ceil(length / .012)))):
            pos = previous_pos + fraction * (knot.position - previous_pos)
            if pos[2] - fixture_center[2] > .268:
                continue
            rot = blend_rotation(previous_rot, knot.rotation, fraction)
            relative = fixture_rotation.T @ rot
            palm = (pos - fixture_center) @ fixture_rotation
            for opening in (previous_grip, knot.gripper):
                centers, radii = pad_centers_and_radii(opening)
                corners = (centers[:, None, :] + radii * CORNERS) @ relative.T + palm
                lower = corners.min(axis=1)[:, None, :]
                upper = corners.max(axis=1)[:, None, :]
                hit = ((lower <= high) & (upper >= low)).all(axis=-1)
                if np.any(hit):
                    return False
        previous_pos, previous_rot, previous_grip = knot.position, knot.rotation, knot.gripper
    return True
