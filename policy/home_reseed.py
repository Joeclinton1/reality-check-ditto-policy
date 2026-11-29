"""Replan a compound pickup from a configuration unwound toward the start posture.

The joint-space IK seed follows the previous placement. After a long carry the
wrist can be wound onto a branch from which no pickup for the next goal solves,
although the same pickup solves from the start posture. Lift the empty hand,
move in joint space part of the way toward HOME, and plan the pickup from there.
"""
import numpy as np

from .arm import HOME
from .motion import Waypoint


def _segment(motion, start, end):
    count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .10)))
    knots = []
    for index in range(1, count + 1):
        q = start + (end - start) * (index / count)
        if motion.arm.clearance(q) < .004 or motion.arm.camera_clearance() < .007:
            return None
        where, rotation = motion.arm.pose(q)
        knot = Waypoint("transit", where, rotation, 1.)
        if where[2] < .12 or not motion.clear_placed_parts(knot):
            return None
        knots.append((q, knot, index == count))
    return knots


def prepare(policy, part):
    motion = policy.motion
    if policy.expected_goals < 2 or not motion.obstacles or motion.gripper < .74:
        return False
    start = motion.target.copy()
    if np.max(np.abs(HOME - start)) < .35:
        return False
    where, rotation = motion.arm.pose(start)
    original = motion.active_part
    motion.active_part = None
    try:
        lift = []
        if where[2] < .26:
            raised = where.copy()
            raised[2] = .26
            lift = motion.compile([Waypoint("transit", where, rotation, 1.),
                                   Waypoint("transit", raised, rotation, 1.)])
            if not lift:
                return False
        ready = lift[-1][0].copy() if lift else start
        for share in (.34, .67, 1.):
            motion.active_part = None
            seed = ready + share * (HOME - ready)
            bridge = _segment(motion, ready, seed)
            if bridge is None:
                break
            motion.target = seed.copy()
            try:
                prepared = motion.prepare(part, policy.attempt)
            finally:
                motion.target = start.copy()
            if prepared:
                motion.plan = list(lift) + bridge + motion.plan
                motion.cursor = motion.ticks = 0
                return True
        return False
    finally:
        if motion.active_part is None:
            motion.active_part = original
