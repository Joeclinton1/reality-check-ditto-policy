"""Camera-runtime pickup profile for a flat M12 washer moving into the tray."""

import numpy as np

from .arm import TABLE, axis_rotation
from .motion import Waypoint, finger_reach, pad_bottom_offset, part_grasp_width


# Selected from the team's camera-perturbed simulated M12 grasp search.
PROFILES = {
    "search_7": (-.002727415441552819, -.0025899830582314562, 0., 0., .82, .103),
    "search_83": (.0015047673164845453, .0013063651795863162, 0., 3.5, .64, .124),
    "search_49": (-.0017919057471620376, .0022981401292145967, -.0016, 0., .36, .103),
    "search_269": (-.0037829799740388744, .00012113360932312044, -.0009, 0., .82, .148),
    "wide_73": (-.003450881345605722, .0012763241908881626, .0009, 3., .64, .137),
    "wide_157": (-.004418788859814155, .003658066256508839, .0009, 6., .64, .079),
}


def applies(part):
    return bool(part and part["kind"] == "washer" and part["size"] == 12
                and part["destination"] == "tray")


def offset_source(part, profile):
    """Express the experimental pickup bias relative to observed tray travel."""
    along, across = PROFILES[profile][:2]
    if along == across == 0.:
        return part
    source = np.array(part["source"], dtype=float)
    travel = np.asarray(part["target"][:2]) - source[:2]
    distance = np.linalg.norm(travel)
    if distance < .03:
        return part
    travel /= distance
    source[:2] += along * travel + across * np.array([-travel[1], travel[0]])
    return dict(part, source=source.tolist())


def _prepare(motion, part, profile):
    """Replace the prepared grasp if the modified path passes normal IK checks."""
    if not applies(part):
        return False
    endpoints = [knot for _, knot, endpoint in motion.plan if endpoint]
    grasp = next((knot for knot in endpoints if knot.phase == "grasp"), None)
    if grasp is None or not any(knot.phase == "close" for knot in endpoints):
        return False

    _, _, depth, tilt, aperture, close = PROFILES[profile]
    width = part_grasp_width(part)
    rotation = grasp.rotation @ axis_rotation(np.array([0., 1., 0.]), np.deg2rad(tilt))
    if profile == "wide_157":
        rotation = axis_rotation(np.array([0., 0., 1.]), np.deg2rad(8.)) @ rotation
    translation = finger_reach(width) * (grasp.rotation[:, 2] - rotation[:, 2])
    translation[2] += depth
    baseline = grasp.position[2] + pad_bottom_offset(grasp.rotation, width)
    bottom = grasp.position[2] + translation[2] + pad_bottom_offset(rotation, width)
    minimum = max(float(part.get("source_floor", TABLE)) - .0043, baseline + min(depth, 0.))
    translation[2] += max(minimum - bottom, 0.)

    waypoints = []
    paused = False
    for knot in endpoints:
        phase = knot.phase
        if phase in ("approach", "pregrasp", "grasp", "close"):
            position = knot.position + translation
            if phase == "approach":
                position[2] = max(position[2], knot.position[2])
            grip = close if phase == "close" else aperture
            waypoints.append(Waypoint(phase, position, rotation, grip, knot.hold))
            continue
        if phase == "lift" and not paused:
            position = grasp.position + translation + [0., 0., .014]
            waypoints.append(Waypoint("lift", position, rotation, close, 6))
            paused = True
        grip = close if phase in ("lift", "carry", "transfer", "place") else knot.gripper
        waypoints.append(Waypoint(phase, knot.position, knot.rotation, grip, knot.hold))

    plan = motion.compile(waypoints)
    if not plan:
        return False
    motion.plan = plan
    motion.cursor = motion.ticks = 0
    return True


def prepare_ranked(motion, part, attempt):
    """Use the paired-training winner first, then distinct recovery contacts."""
    if not applies(part):
        return False
    profile = ("search_7", "search_83", "search_49")[min(attempt, 2)]
    contact = offset_source(part, profile)
    if not motion.prepare(contact, attempt):
        return False
    _prepare(motion, contact, profile)
    return True


def refresh_source(vision, obs, part):
    """Use a nearby current ring fit before recompiling an empty-grasp retry."""
    if not applies(part):
        return part
    source = np.asarray(part["source"])
    fitted = vision.refine_source(obs, part)
    if fitted is None:
        fitted = vision.recover(obs, part, drop_center=source)
    if fitted is None or np.linalg.norm(np.asarray(fitted["source"]) - source) > .025:
        return part
    return fitted


def prepare_wide(motion, part, attempt, reverse=False, compound_retry=False):
    """Prepare two distinct rim contacts, using the ordinary collision checks."""
    if not applies(part):
        return False
    ordering = ("wide_157", "wide_73") if reverse else ("wide_73", "wide_157")
    distinct_retry = compound_retry and attempt > 0
    profile = "search_269" if distinct_retry else ordering[int(attempt > 0)]
    contact = offset_source(part, profile)
    if not motion.prepare(contact, attempt):
        return False
    if not _prepare(motion, contact, profile):
        return False
    motion.precise_release = not distinct_retry
    return True


def empty_check(motion, part, obs, phase, threshold):
    """Use measured raised clearance before interpreting jaw opening."""
    if not applies(part):
        return threshold, phase == "lift"
    if motion.stage in ("close", "lift", "carry", "transfer", "place"):
        threshold = motion.gripper + .0015
    clearance = obs["proprio"]["ee_pos"][2] - part["source"][2]
    return threshold, clearance >= .170 and phase in ("lift", "carry", "transfer", "place")
