"""Pickup refinement for an M16 washer."""

from .arm import TABLE
from .motion import Waypoint, pad_bottom_offset, part_grasp_width


def prepare_m16_washer(motion, part):
    """Lower the pickup for a flat M16 washer going to the tray or standing bolt."""
    if not (part["kind"] == "washer" and part["size"] == 16 and part["destination"] in ("tray", "bolt")):
        return False
    endpoints = [knot for _, knot, endpoint in motion.plan if endpoint]
    grasp = next((knot for knot in endpoints if knot.phase == "grasp"), None)
    if grasp is None or not any(knot.phase == "close" for knot in endpoints):
        return False
    width = part_grasp_width(part)
    bottom = grasp.position[2] + pad_bottom_offset(grasp.rotation, width)
    floor = float(part.get("source_floor", TABLE))
    drop = min(.0012, max(0., bottom - (floor - .0043)))
    if drop <= 0.:
        return False
    adjusted = tuple(
        Waypoint(k.phase, k.position - [0., 0., drop], k.rotation, k.gripper, k.hold)
        if k.phase in ("pregrasp", "grasp", "close") else k for k in endpoints
    )
    plan = motion.compile(adjusted)
    if not plan:
        return False
    motion.plan = plan
    motion.cursor = motion.ticks = 0
    return True


def prepare_m20_retry(motion, part, attempt):
    """Lower the pickup after an M20 tray, bore, or post grasp failed."""
    if not (attempt > 0 and part["kind"] == "washer" and part["size"] == 20 and
            part["destination"] in ("tray", "hole", "bolt")):
        return False
    return _adjust_m20_pickup(motion, part)


def _adjust_m20_pickup(motion, part):
    endpoints = [knot for _, knot, endpoint in motion.plan if endpoint]
    grasp = next((knot for knot in endpoints if knot.phase == "grasp"), None)
    if grasp is None or not any(knot.phase == "close" for knot in endpoints):
        return False
    width = part_grasp_width(part)
    bottom = grasp.position[2] + pad_bottom_offset(grasp.rotation, width)
    floor = float(part.get("source_floor", TABLE))
    drop = min(.0012, bottom - (floor - .0043))
    if drop == 0.:
        return False
    adjusted = tuple(
        Waypoint(k.phase, k.position - [0., 0., drop], k.rotation, k.gripper, k.hold)
        if k.phase in ("pregrasp", "grasp", "close") or (k.phase == "approach" and drop < 0.)
        else k for k in endpoints
    )
    plan = motion.compile(adjusted)
    if not plan:
        return False
    motion.plan = plan
    motion.cursor = motion.ticks = 0
    return True
