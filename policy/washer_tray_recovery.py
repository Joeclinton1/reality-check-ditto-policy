"""Recover a tray-bound M20 washer during release or after it lands on the deck."""

import math

import numpy as np

from .arm import TABLE
from .motion import Waypoint, references


def stabilize_release(motion, obs, part, stable_opening):
    opening = float(obs["proprio"]["gripper"])
    if stable_opening < .25 or not .018 < stable_opening - opening < .075:
        return False
    held = motion.held_prediction(part, obs)
    if held is None:
        return False
    offset = held[0] - np.asarray(part["target"])
    if np.linalg.norm(offset[:2]) > .024 or not .07 < offset[2] < .23:
        return False
    position, orientation = motion.arm.pose(motion.target)
    up = position.copy()
    up[2] += .045
    updated = motion.compile([
        Waypoint("tray_settle", position, orientation, motion.gripper, 2),
        Waypoint("release", position, orientation, 1., 7),
        Waypoint("withdraw", up, orientation, 1.),
    ], at_pregrasp=True)
    if not updated:
        return False
    motion.plan = motion.plan[:motion.cursor] + updated
    motion.ticks = 0
    return True


def prepare_deck(motion, part):
    if (part["kind"], part["size"], part["destination"]) != ("washer", 20, "tray"):
        return False
    floor = part.get("source_floor")
    if floor is None or not TABLE + .100 <= floor <= TABLE + .125 or part["axis"][2] < .95:
        return False
    heading = math.atan2(part["target"][1] - part["source"][1], part["target"][0] - part["source"][0])
    all_phases = references(part, heading, 0)
    close = next(k for k in all_phases if k.phase == "close")
    orientation = close.rotation
    adjusted = []
    for knot in all_phases:
        position = knot.position.copy()
        if knot.phase in ("pregrasp", "grasp", "close"):
            position[2] -= .0011
        target = .21 if knot.phase in ("close", "lift", "transfer", "place") else knot.gripper
        if knot.phase == "close":
            adjusted.append(Waypoint("close", position, orientation, .28, 6))
            adjusted.append(Waypoint("close", position, orientation, target, 6))
            raised = position.copy()
            raised[2] += .012
            adjusted.append(Waypoint("lift", raised, orientation, target, 5))
        else:
            adjusted.append(Waypoint(knot.phase, position, orientation, target, knot.hold))
    _, current = motion.arm.pose(motion.target)
    reverse = np.diag([-1., -1., 1.])
    mirrored = [Waypoint(k.phase,k.position,k.rotation @ reverse,k.gripper,k.hold) for k in adjusted]
    candidates = sorted((adjusted,mirrored), key=lambda knots: np.trace(np.eye(3) - knots[0].rotation @ current.T))
    for waypoints in candidates:
        compiled = motion.compile(waypoints)
        if compiled:
            motion.plan = compiled
            motion.cursor = motion.ticks = 0
            motion.reference_kind = "analytical deck regrasp"
            return True
    return False
