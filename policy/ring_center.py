"""Short optically guided centering motion for a flat M20 washer on the deck."""
import numpy as np

from .arm import TABLE, UP, frame, rotation_error
from .motion import Waypoint, finger_reach

_DECK_HEIGHT = TABLE + .115
_RING_RADIUS = .0185
_JAW = .48
_WIDTH = .126 * _JAW


def prepare_ring_center(motion, part, fit):
    """Move one pad against the visible rim while its opposite pad stays outside."""
    if (part.get("fixture_center") is None or fit["tilted"] or fit["raised"] > .0025
            or len(fit["confidence"]) < 3 or fit["confidence"][-1] < .75):
        return False
    # A strongly visible flat ring can be centered as soon as the seat verifier flags it.
    minimum_offset = .0048 if fit["confidence"][-1] >= .90 and fit["raised"] <= .001 else .005
    if not minimum_offset <= fit["offset"] <= .015:
        return False
    source = np.asarray(fit["center"], dtype=float)
    target = np.asarray(part["target"], dtype=float)
    fixture = np.asarray(part["fixture_center"], dtype=float)
    travel = source - target
    travel[2] = 0.
    length = np.linalg.norm(travel)
    if not minimum_offset <= length <= .015:
        return False
    outward = travel / length
    start = source + outward * (_RING_RADIUS + .5 * _WIDTH + .008)
    completed = start - outward * (length + .004)
    reach = finger_reach(_WIDTH)
    start[2] = completed[2] = _DECK_HEIGHT + reach + .0012
    current, current_rotation = motion.arm.pose(motion.target)
    axis = (frame(-UP, outward), frame(-UP, -outward))
    rot = min(axis, key=lambda candidate: np.linalg.norm(rotation_error(candidate, current_rotation)))
    yaw = float(part["fixture_yaw"])
    deck_x = np.array([np.cos(yaw), np.sin(yaw)])
    deck_y = np.array([-deck_x[1], deck_x[0]])
    for point in (source, target):
        relative = point[:2] - fixture[:2]
        if not (-.022 < relative @ deck_x < .121 and abs(relative @ deck_y) < .111):
            return False
    # Pad bottoms remain above the highest fixture surface during the slide.
    if start[2] - reach < _DECK_HEIGHT + .001:
        return False
    for point in np.linspace(start, completed, 5):
        for sign in (-1., 1.):
            pad = point[:2] + sign * (_WIDTH * .5 + .004) * rot[:2, 1]
            for obstacle, placed, radius, half_height in motion.obstacles:
                if (placed[2] + half_height >= _DECK_HEIGHT + .001
                        and np.linalg.norm(placed[:2] - pad) < radius + .016):
                    return False
    rise = np.array([0., 0., .063])
    plan = motion.compile([
        Waypoint("aligned", current + [0., 0., .035], current_rotation, 1.),
        Waypoint("aligned", start + rise, rot, _JAW, 6),
        Waypoint("ring_center", start, rot, _JAW, 4),
        Waypoint("ring_center", completed, rot, _JAW, 8),
        Waypoint("withdraw", completed + rise, rot, _JAW, 8),
        Waypoint("withdraw", completed + rise + [0., 0., .022], rot, 1., 6),
    ])
    if not plan:
        return False
    motion.plan, motion.cursor, motion.ticks = plan, 0, 0
    motion.released = True
    return True
