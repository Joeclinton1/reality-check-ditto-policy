"""Keep bore capture while changing wrist clocking to clear the fixture."""
import math

import numpy as np

from .hand_fixture_preflight import ApproachClearance
from .motion import Waypoint, axis_rotation, fixture_seat_size


def alternatives(part, original):
    if (not part or (part["kind"], part["size"], part["destination"]) != ("bolt", 16, "hole")
            or part.get("support") or fixture_seat_size(part) != 16
            or part.get("fixture_center") is None or part.get("fixture_yaw") is None):
        return None
    grasp = next((k for k in original if k.phase == "close"), None)
    place = next((k for k in original if k.phase == "place"), None)
    release = next((k for k in original if k.phase == "release"), None)
    if grasp is None or place is None or release is None or abs(place.rotation[2, 2]) > .25:
        return None
    guard = ApproachClearance(part["fixture_center"], part["fixture_yaw"])
    if guard.clearance(place.position, place.rotation, place.gripper) > -.014:
        return None
    source = np.asarray(part["source"])
    capture = source - grasp.position
    relative = place.rotation @ grasp.rotation.T
    center = place.position + relative @ capture
    axis = relative @ np.asarray(part["axis"])
    target = np.asarray(part["target"])
    if axis[2] > -.945 or np.linalg.norm(center[:2] - target[:2]) > .011:
        return None

    accepted = []
    for angle in (math.pi / 3, -math.pi / 3, 2 * math.pi / 3, -2 * math.pi / 3, math.pi):
        turn = axis_rotation([0., 0., 1.], angle)
        rotation = turn @ place.rotation
        for rise in (.010, .015, .020):
            position = center + [0., 0., rise] - turn @ (center - place.position)
            opening = .31
            grip = place.gripper
            up = np.array([0., 0., 1.])
            departure = position - .045 * rotation[:, 2] + .020 * up
            clearance = min(guard.clearance(position + dz * up, rotation, aperture)
                            for dz in (0., .005, .013, .025, .050)
                            for aperture in (grip, opening))
            for weight in (.25, .50, .75, 1.):
                clearance = min(clearance, guard.clearance(
                    (1. - weight) * position + weight * departure, rotation, opening))
            if clearance < .0020:
                continue
            first = next((i for i, step in enumerate(original) if step.phase == "place"), None)
            if first is None or first == 0:
                continue
            prefix = original[:first]
            if prefix[-1].position[2] < .09:
                continue
            new = [*prefix, Waypoint("transfer", position + .17 * up, rotation, grip),
                   Waypoint("place", position, rotation, grip, place.hold),
                   Waypoint("release", position, rotation, opening, release.hold),
                   Waypoint("separate", departure, rotation, opening),
                   Waypoint("withdraw", departure + .063 * up, rotation, 1.)]
            accepted.append((rise + .002 * abs(angle), new))
    return [knots for _, knots in sorted(accepted, key=lambda pair: pair[0])]
