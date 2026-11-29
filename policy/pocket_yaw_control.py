"""Correct a measured nut flat direction before releasing into a wider pocket."""
from dataclasses import replace
import math

import numpy as np

from .arm import UP, axis_rotation, quat_rotation
from .motion import Waypoint
from .pocket_yaw_vision import estimate, wrapped
from .vision import _decode
from .vision_geometry import POCKETS, transform_fixture


def wider_pocket(part):
    if part["kind"] != "nut" or part["destination"] != "pocket" or int(part["size"]) > 24:
        return False
    if "fixture_center" not in part or "fixture_yaw" not in part:
        return False
    pose = [*part["fixture_center"][:2], part["fixture_yaw"]]
    centres = transform_fixture([[x, y, .115] for x, y, _ in POCKETS.values()], pose)
    errors = np.linalg.norm(centres[:, :2] - np.asarray(part["target"][:2]), axis=1)
    index = int(np.argmin(errors))
    return errors[index] < .005 and tuple(POCKETS)[index] > int(part["size"])


def rotate_release(policy, obs, actual_yaw, pivot, matching_clock=False):
    motion, part = policy.motion, policy.part
    correction = wrapped(float(part["target_yaw"]) - actual_yaw)
    if abs(correction) < math.radians(8.):
        return False
    cursor = motion.cursor
    knots = [knot for _, knot, endpoint in motion.plan[cursor:] if endpoint]
    released = next((knot for knot in knots if knot.phase == "release"), None)
    if released is None or not .10 <= float(obs["proprio"]["gripper"]) <= .40:
        return False
    start, start_rotation = motion.arm.pose(motion.target)
    carry_height = max(start[2] + .035, released.position[2] + .040)
    high = start.copy()
    high[2] = carry_height
    angles = [correction]
    if abs(correction) > math.radians(25.) or (matching_clock and abs(correction) >= math.radians(17.)):
        angles.append(correction - math.copysign(math.pi / 3., correction))
    for angle in angles:
        turn = axis_rotation(UP, angle)
        rotated_high = pivot + turn @ (high - pivot)
        out = [Waypoint("aligned", start, start_rotation, motion.gripper),
               Waypoint("carry", high, start_rotation, motion.gripper),
               Waypoint("carry", rotated_high, turn @ start_rotation, motion.gripper)]
        for knot in knots:
            if knot.phase in {"release", "separate", "withdraw"}:
                knot = replace(knot, position=pivot + turn @ (knot.position - pivot), rotation=turn @ knot.rotation)
            if knot.phase == "release" and not any(end.phase == "place" for end in out):
                out.append(replace(knot, phase="place", gripper=motion.gripper, hold=2))
            out.append(knot)
        plan = motion.compile(out)
        if plan:
            motion.plan = motion.plan[:cursor] + plan
            motion.ticks = 0
            return True
    return False


def _jaw_yaw(obs):
    closing = quat_rotation(obs["proprio"]["ee_quat"])[:, 1]
    return math.atan2(closing[1], closing[0])


def _optical_contact(policy, obs, part, predicted):
    for name in ("wrist", "right"):
        camera = None if name == "wrist" else policy.vision.cameras.get(name)
        if name == "right" and camera is None:
            continue
        fit = estimate(_decode(obs["images"][name]), obs["proprio"], part["size"], *predicted,
                       part["target_yaw"], camera=camera, contact_phase=True)
        if (fit and fit["phase"] == "jaw" and fit["strength"] > .20
                and fit["coverage"] > .28 and fit["phase_margin"] >= .028):
            return fit
    return None


def observe_held_phase(policy, obs):
    part = policy.part
    if part is None or policy.staging_target is not None or not wider_pocket(part):
        return
    predicted = policy.motion.held_prediction(part, obs)
    if predicted is None:
        return
    fit = _optical_contact(policy, obs, part, predicted)
    if fit is not None:
        relation = wrapped(fit["yaw"] - _jaw_yaw(obs))
        policy.pocket_optical_phase = (obs["episode_id"], part, policy.motion.plan, relation,
                                       float(obs["proprio"]["gripper"]))


def refine_release(policy, obs, *, contact_phase=False, temporal=False):
    part = policy.part
    motion = policy.motion
    if (part is None or policy.staging_target is not None or getattr(policy, "seating", False)
            or motion.ticks or not wider_pocket(part)):
        return False
    moved = getattr(policy, "pocket_yaw_refined", None)
    if moved is not None and moved[0] == obs["episode_id"] and moved[1] is part:
        return False
    policy.pocket_yaw_refined = (obs["episode_id"], part)
    predicted = motion.held_prediction(part, obs)
    if predicted is None:
        return False
    if temporal:
        fit = _optical_contact(policy, obs, part, predicted)
        if fit is None:
            prior = getattr(policy, "pocket_optical_phase", None)
            if (prior is None or prior[0] != obs["episode_id"] or prior[1] is not part or prior[2] is not motion.plan
                    or abs(prior[4] - float(obs["proprio"]["gripper"])) > .018):
                return False
            fit = {"yaw": _jaw_yaw(obs) + prior[3], "center_shift": [0., 0., 0.]}
        shift = np.asarray(fit["center_shift"]) * [.45, .45, 0.]
        return rotate_release(policy, obs, fit["yaw"], np.asarray(predicted[0]) + shift)
    if contact_phase:
        fits = []
        for name in ("wrist", "right"):
            camera = None if name == "wrist" else policy.vision.cameras.get(name)
            if name == "right" and camera is None:
                continue
            fitted = estimate(_decode(obs["images"][name]), obs["proprio"], part["size"], *predicted,
                              part["target_yaw"], camera=camera, contact_phase=True)
            if fitted and fitted["strength"] > .20 and fitted["coverage"] > .28:
                fits.append(fitted)
        if not fits:
            return False
        fit = max(fits, key=lambda item: item["phase_margin"] * math.sqrt(item["strength"]))
        margin = fit["phase_margin"]
        if fit["phase"] != "jaw" or margin < .028 or any(
            item["phase"] == "target" and item["phase_margin"] > margin for item in fits
        ):
            return False
    else:
        image = _decode(obs["images"]["wrist"])
        fit = estimate(image, obs["proprio"], part["size"], *predicted, part["target_yaw"])
        if not fit or fit["strength"] < .22 or fit["phase_margin"] < .045 or fit["coverage"] < .34:
            return False
    pivot = np.asarray(predicted[0]) + fit["center_shift"]
    return rotate_release(policy, obs, fit["yaw"], pivot)
