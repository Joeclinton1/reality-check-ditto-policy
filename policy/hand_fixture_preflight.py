"""Check source-approach hand bounds against the RGB-estimated fixture pose."""

import math

import numpy as np

from .hand_fixture_collision_bounds import APERTURE_BOUNDS, COLLISION_BODIES, FIXTURE_BOUNDS


APPROACH_PHASES = ("approach", "pregrasp", "grasp", "close")
_HAND = np.asarray(APERTURE_BOUNDS)
_FIXTURE = np.asarray(FIXTURE_BOUNDS)
_EXTENT = np.vstack((_FIXTURE[:, 0].min(axis=0), _FIXTURE[:, 1].max(axis=0)))
_PADS = [COLLISION_BODIES.index(f"gripper/{side}_pad1") for side in ("left", "right")]


def aperture_bounds(aperture):
    # Cover neighbouring measured jaw states to include interpolation and servo lag.
    sample = int(np.clip(aperture, 0., 1.) * (len(_HAND) - 1))
    indices = slice(max(0, sample - 1), min(len(_HAND), sample + 2))
    return _HAND[indices, 0].min(axis=0), _HAND[indices, 1].max(axis=0)


def narrow_opening(width):
    """Select a smaller preaperture only if modelled inner gap still clears the part."""
    left, right = _PADS
    for aperture in np.linspace(.23, .85, 24):
        low, high = aperture_bounds(aperture)
        if low[right, 1] - high[left, 1] > width + .010:
            return float(aperture)
    return 1.


class ApproachClearance:
    def __init__(self, fixture, yaw):
        co, si = math.cos(yaw), math.sin(yaw)
        self.transform = np.asarray([[co, si, 0.], [-si, co, 0.], [0., 0., 1.]])
        self.fixture = np.asarray(fixture)

    def clearance(self, position, rotation, aperture):
        lower, upper = aperture_bounds(aperture)
        transform = self.transform @ rotation
        centre = self.transform @ (position - self.fixture) + ((lower + upper) * .5) @ transform.T
        radius = ((upper - lower) * .5) @ np.abs(transform).T
        lo, hi = centre - radius, centre + radius
        relevant = np.all((hi >= _EXTENT[0] - .004) & (lo <= _EXTENT[1] + .004), axis=1)
        if not np.any(relevant):
            return .004
        gaps = np.maximum(lo[relevant, None, :] - _FIXTURE[None, :, 1, :],
                          _FIXTURE[None, :, 0, :] - hi[relevant, None, :])
        return float(np.min(np.max(gaps, axis=2)))

    def safe_segment(self, arm, start, end, previous_aperture, current_aperture):
        distance = float(np.max(np.abs(end - start)))
        samples = max(2, math.ceil(distance / .065))
        for fraction in np.linspace(0., 1., samples + 1):
            q = start + fraction * (end - start)
            position, rotation = arm.pose(q)
            aperture = previous_aperture + fraction * (current_aperture - previous_aperture)
            if self.clearance(position, rotation, aperture) < .0015:
                return False
        return True

    def nearest_edge(self, source):
        x, y, z = self.transform @ (np.asarray(source) - self.fixture)
        at_height = _FIXTURE[:, 1, 2] > z + .022
        obstacles = _FIXTURE[at_height] if np.any(at_height) else _FIXTURE
        # The nearest exposed face of the tall material, ignoring inset holes.
        low, high = obstacles[:, 0, :2].min(axis=0), obstacles[:, 1, :2].max(axis=0)
        index = int(np.argmin(np.abs(np.asarray((x - low[0], x - high[0],
                                                 y - low[1], y - high[1])))))
        normals = np.asarray(((-1., 0., 0.), (1., 0., 0.), (0., -1., 0.), (0., 1., 0.)))
        return self.transform.T @ normals[index]


def late_nut_approach(part):
    return (part is not None and "late_recovery_attempt" in part
            and (part["kind"], int(part["size"]), part["destination"]) == ("nut", 30, "pocket"))


def source_guard(part):
    if (not part or part.get("fixture_center") is None or part.get("fixture_yaw") is None
            or ((part["kind"], int(part["size"])) not in (("bolt", 16), ("bolt", 24), ("washer", 16), ("washer", 20))
                and not late_nut_approach(part))):
        return None
    guard = ApproachClearance(part["fixture_center"], part["fixture_yaw"])
    source = guard.transform @ (np.asarray(part["source"]) - guard.fixture)
    expanded = np.maximum(_EXTENT[0] - source, source - _EXTENT[1])
    if max(expanded[:2]) > .145 or source[2] > .085:
        return None
    return guard
