"""Fast, self-contained trajectory and execution tuning for flat single-tray tasks."""

import re

from .arm import TABLE, UP
from .motion import Waypoint, pad_bottom_offset, part_grasp_width


_PICK_AND_PLACE_RE = re.compile(
    r"\bpick\s+up\b[^;,.]*?\band\s+(?:place|put|drop|set|move|carry)\s+it\b",
    re.I,
)
_SEQ_RE = re.compile(r"\b(?:and|then|first|second|before|after|through|both)\b|[;]", re.I)
_MULTI_RE = re.compile(r"\b(?:all|two|three|multiple|several|each)\b", re.I)


def is_single_tray_instruction(expected_goals, instruction):
    """Return True for a single-goal instruction, allowing pick up X and place it."""
    if expected_goals != 1:
        return False
    stripped = _PICK_AND_PLACE_RE.sub("", instruction)
    return not _SEQ_RE.search(stripped) and not _MULTI_RE.search(stripped)


def is_fast_tray_part(motion, part):
    """Return True when part is a flat single-goal tray transfer suitable for fast_tray."""
    if part is None or part.get("destination") != "tray" or part.get("support"):
        return False
    kind = part["kind"]
    size = int(part["size"])
    axis_z = abs(float(part.get("axis", UP)[2]))
    target_axis_z = abs(float(part.get("target_axis", UP)[2]))
    if motion.single_tray_flow and (
            (kind == "bolt" and target_axis_z < .20)
            or (kind == "washer" and size == 33)):
        return True
    if motion.single_nut_tray_flow and kind == "nut" and size in (24, 30, 36) and axis_z >= .35:
        return True
    return False


def is_standing_source_bolt(part):
    return part is not None and part["kind"] == "bolt" and abs(float(part.get("axis", UP)[2])) > .25


def is_small_tray_part(part):
    return part is not None and int(part.get("size", 30)) <= 20


def tune_tray_waypoints(motion, waypoints, at_pregrasp=False):
    """Pre-open gripper, lower excess transfer height, raise flat drop height, and shorten holds."""
    if at_pregrasp or not getattr(motion, "fast_tray", False):
        return waypoints
    part = motion.active_part
    if part is None:
        return waypoints
    grasp = next((k for k in waypoints if k.phase == "grasp"), None)
    close = next((k for k in waypoints if k.phase == "close"), None)
    if grasp is None or close is None:
        return waypoints

    standing = is_standing_source_bolt(part)
    width = part_grasp_width(part)
    preopen = min(1.0, max(0.52, (width + 0.032) / 0.126))
    floor = float(part.get("source_floor", TABLE))
    if grasp.position[2] + pad_bottom_offset(grasp.rotation, 0.126 * preopen) < floor + 0.006:
        preopen = grasp.gripper

    if part["kind"] == "washer" and int(part["size"]) == 33:
        close_hold = 4
    elif standing:
        close_hold = 7
    else:
        close_hold = 5
    if preopen > 0.9:
        close_hold = min(close.hold, 7)

    release_hold = 2 if standing else 1
    drop_raise = 0.0 if standing else 0.038
    max_transfer_z = None if standing else 0.115

    out = []
    for k in waypoints:
        pos = k.position.copy()
        grip = k.gripper
        hold = k.hold
        if k.phase in ("approach", "pregrasp", "grasp"):
            grip = min(grip, preopen)
            if k.phase == "approach" and not standing:
                pos[2] = min(pos[2], max(grasp.position[2] + 0.095, 0.090))
        elif k.phase == "close":
            hold = min(hold, close_hold)
        elif k.phase in ("lift", "carry", "transfer"):
            if max_transfer_z is not None:
                pos[2] = min(pos[2], max(max_transfer_z, grasp.position[2] + 0.065))
        elif k.phase in ("place", "release"):
            pos[2] += drop_raise
            if k.phase == "release":
                hold = min(hold, release_hold)
        elif k.phase == "withdraw":
            pos[2] += drop_raise
        out.append(Waypoint(k.phase, pos, k.rotation, grip, hold))
    return out


FLOW_SKIP_PHASES = frozenset(("approach", "lift", "carry", "transfer"))
STANDING_SKIP_PHASES = frozenset(("approach", "lift", "carry"))
