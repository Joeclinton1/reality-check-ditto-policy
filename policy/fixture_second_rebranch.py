"""Recover two independent matching fixture roles that cannot compile in sequence."""
import math

import numpy as np

from .arm import UP, frame
from .motion import Waypoint, along, fixture_seat_size


def prepare(policy, part):
    motion=policy.motion
    role=(part["kind"],part["size"],part["destination"],fixture_seat_size(part))
    target={("bolt",16,"hole",16):"nut",("nut",30,"pocket",30):"bolt"}.get(role)
    if (target is None or policy.expected_goals!=2 or not motion.obstacles
            or policy.order_critical or policy.attempt>1 or part.get("support")):
        return False
    if not any(other["kind"]==target for other,*_ in motion.obstacles):
        return False
    start=motion.target.copy()
    where, orientation=motion.arm.pose(start)
    if not .051 < where[2] < .19:
        return False
    clear=where.copy()
    clear[2]=max(.156,clear[2])
    neutral=np.array([.54,np.clip(part["source"][1]*.35,-.195,.19),.235])
    for bearing in (0.,math.pi/2.,-math.pi/2.):
        wrist=frame(-UP,along(bearing))
        original=motion.active_part
        motion.active_part=None
        bridge=motion.compile([Waypoint("transit",where,orientation,1.),
                               Waypoint("transit",clear,orientation,1.),
                               Waypoint("transit",neutral,wrist,1.,3)])
        motion.active_part=original
        if bridge is None:
            continue
        motion.target=bridge[-1][0].copy()
        try:
            staged=(role[0]=="bolt" and part["axis"][2]>.75 and policy.staging_target is None
                    and policy._stage_bolt(part))
            prepared=staged or motion.prepare(part,policy.attempt)
        finally:
            motion.target=start.copy()
        if prepared:
            motion.plan=bridge+motion.plan
            motion.cursor=motion.ticks=0
            return True
    return False
