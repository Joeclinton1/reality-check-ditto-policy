"""Choose a tray release heading with gripper clearance above the fixture deck."""

import math

import numpy as np

from .settings import release_option
from .arm import UP, axis_rotation
from .motion import Waypoint, part_grasp_width
from .vision_geometry import TABLE_Z


TERMINAL = {"transfer", "place", "release", "separate", "withdraw"}


def body_samples(knot, width):
    """Sample the coupling, knuckles and finger sweep in the palm frame."""
    opening = knot.phase in ("release", "separate", "withdraw")
    spread = .053 if opening else .009 + .5 * width
    offsets = [
        [side * radius, across * half, depth]
        for depth, radius, half in ((.015, .032, .034), (.055, .022, .032),
                                    (.091, .015, spread), (.119, .014, spread),
                                    (.143, .012, spread))
        for side in (-1, 1) for across in (-1, 0, 1)
    ]
    return knot.position + np.asarray(offsets) @ knot.rotation.T


def fixture_clearance(points, centre, yaw):
    relative = points - centre
    co, si = math.cos(yaw), math.sin(yaw)
    x = co * relative[:, 0] + si * relative[:, 1]
    y = -si * relative[:, 0] + co * relative[:, 1]
    z = points[:, 2] - TABLE_Z
    distances = np.maximum.reduce((-.026 - x, x - .125, np.abs(y) - .115, z - .115))
    return float(np.min(distances))


def orient_path(motion, plan, part, late=False):
    """Rotate the carried part about the tray target's vertical axis."""
    if (part["destination"] != "tray" or part.get("support") or "fixture_center" not in part
            or abs(float(part["target_axis"][2])) < .85
            or part["kind"] not in ("bolt", "nut")):
        return plan
    remaining = plan[motion.cursor:] if late else plan
    endpoints = [knot for _, knot, endpoint in remaining if endpoint and knot.phase != "transit"]
    fixed = [knot for knot in endpoints if knot.phase not in TERMINAL]
    terminal = [knot for knot in endpoints if knot.phase in TERMINAL]
    if (not (late or fixed) or not terminal
            or not any(k.phase == "release" for k in terminal)):
        return plan
    if any(knot.phase in TERMINAL for knot in endpoints[:len(fixed)]):
        return plan
    centre = np.asarray(part["fixture_center"])
    target = np.asarray(part["target"])
    yaw = float(part["fixture_yaw"])
    width = part_grasp_width(part)

    def clearance(path):
        return min(fixture_clearance(body_samples(knot, width), centre, yaw) for knot in path)

    original = clearance(terminal)
    if not hasattr(motion, "tray_force_clearances"):
        motion.tray_force_clearances = []
    diagnostics = {"kind": part["kind"], "size": int(part["size"]), "margin": original,
                   "alternatives": [], "accepted": None}
    motion.tray_force_clearances.append(diagnostics)
    if original >= .008:
        return plan
    candidates = []
    for degrees in (-35, 35, -60, 60, -90, 90, -125, 125, 180):
        rotation = axis_rotation(UP, math.radians(degrees))
        changed = [Waypoint(knot.phase, target + rotation @ (knot.position - target),
                            rotation @ knot.rotation, knot.gripper, knot.hold)
                   for knot in terminal]
        margin = clearance(changed)
        diagnostics["alternatives"].append((degrees, margin))
        if margin > max(.008, original + .016):
            candidates.append((margin - .00012 * abs(degrees), degrees, changed))
    for _, degrees, changed in sorted(candidates, key=lambda x: x[0], reverse=True)[:3]:
        if late and changed[0].phase == "place":
            high = changed[0].position.copy()
            high[2] = max(.125, motion.arm.pose(motion.target)[0][2])
            changed.insert(0, Waypoint("transfer", high, changed[0].rotation, changed[0].gripper))
        candidate = motion.compile([*fixed, *changed], at_pregrasp=late)
        if candidate:
            diagnostics["accepted"] = degrees
            if not hasattr(motion, "tray_force_headings"):
                motion.tray_force_headings = []
            motion.tray_force_headings.append((part["kind"], int(part["size"]), degrees))
            return candidate
    if late and part["kind"] == "bolt" and release_option("RC_DITTO_TRAY_HIGH_TURN") == "1":
        # Try the same landing pose after rotating at an elevated waypoint.
        start = terminal[0]
        for _, degrees, changed in sorted(candidates, key=lambda x: x[0], reverse=True)[:2]:
            for signed in (degrees, -degrees) if degrees == 180 else (degrees,):
                high = max(.180, float(start.position[2]) + .035)
                elevated = []
                for fraction in (0., .5, 1.):
                    turn = axis_rotation(UP, math.radians(signed * fraction))
                    pos = target + turn @ (start.position - target)
                    pos[2] = high
                    elevated.append(Waypoint("transfer", pos, turn @ start.rotation, start.gripper))
                candidate = motion.compile([*fixed, *elevated, *changed], at_pregrasp=True)
                if candidate:
                    diagnostics["accepted"] = signed
                    diagnostics["elevated"] = True
                    motion.tray_force_headings = getattr(motion, "tray_force_headings", [])
                    motion.tray_force_headings.append(("bolt", int(part["size"]), signed))
                    return candidate
    return plan


def check_transfer(policy):
    """Choose the terminal heading after source refinement has finished."""
    motion = policy.motion
    if getattr(motion, "tray_force_considered_plan", None) is motion.plan:
        return False
    chosen = orient_path(motion, motion.plan, policy.part, late=True)
    motion.tray_force_considered_plan = chosen
    if chosen is motion.plan:
        return False
    motion.plan = chosen
    motion.cursor = 0
    motion.ticks = 0
    return True
