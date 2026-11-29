"""Clearance-checked dwell before releasing bolts and nuts into seats."""
from .motion import Waypoint


def settle_release(policy):
    part = policy.part
    if policy.staging_target is not None or part is None:
        return False
    supported = ((part["kind"] == "bolt" and part["size"] in (16, 24, 30) and part["destination"] == "hole")
                 or (part["kind"] == "nut" and part["size"] in (24, 30, 36) and part["destination"] == "pocket"))
    if not supported:
        return False
    motion = policy.motion
    plan, current = motion.plan, motion.cursor
    endpoints = [knot for _, knot, endpoint in plan[current:] if endpoint]
    if not any(knot.phase == "release" for knot in endpoints):
        return False
    position, rotation = motion.arm.pose(motion.target)
    waypoints = [Waypoint("aligned", position, rotation, motion.gripper)]
    for knot in endpoints:
        hold = knot.hold + (3 if knot.phase == "place" else 0)
        waypoints.append(Waypoint(knot.phase, knot.position, knot.rotation, knot.gripper, hold))
    revised = motion.compile(waypoints)
    if not revised:
        return False
    motion.plan = plan[:current] + revised
    motion.ticks = 0
    return True
