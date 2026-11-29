"""Closed-loop relative placement of an annulus on a bore or upright shaft."""
from dataclasses import dataclass

import numpy as np

from .arm import UP, blend_rotation, quat_rotation, rotation_error
from .motion import Waypoint, part_grasp_width, rotation_between
from .tray_force_placement import body_samples, fixture_clearance


@dataclass
class RelativePlacement:
    stage: int = 0
    first_at: int = -10
    last_rejection: str = ''

    def update(self, policy, obs, phase, estimator):
        part, motion = policy.part, policy.motion
        if (part is None or part["kind"] != "washer" or part["destination"] not in ("hole", "bolt")
                or policy.staging_target is not None or policy.seating or not policy.closed_checked
                or self.stage >= 2 or phase != "place" or obs["step"] >= 1050
                or (self.stage == 0 and motion.ticks) or (self.stage == 1 and obs["step"] - self.first_at < 4)):
            return False
        if float(obs["proprio"]["gripper"]) < motion.gripper + .004:
            return False
        where, orient = motion.arm.pose(motion.target)
        terminal = [k for _, k, end in motion.plan[motion.cursor:] if end]
        if not terminal or terminal[0].phase != "place" or not any(k.phase == "release" for k in terminal):
            return False
        tracking = np.max(np.abs(motion.target - np.asarray(obs["proprio"]["joint_pos"])))
        if tracking > .03:
            self.last_rejection = "tracking_at_preseat"
            return False
        prior = motion.held_prediction(part, obs)
        if prior is None:
            return False
        estimate = estimator.predict(obs, policy.vision.cameras, part, held_prior=prior)
        self.last_rejection = rejection_reason(estimate, part, prior)
        if self.last_rejection:
            if self.stage:
                self.stage = 2
            return False
        if self.stage and estimate["held_center"][2] - estimate["target_center"][2] < .029:
            self.last_rejection = "terminal_contact_proximity"
            self.stage = 2
            return False
        aligned, required = align_knots(obs, part, estimate, terminal, self.stage)
        if aligned is not None and not required:
            self.last_rejection = "already_coaxial"
            self.stage = 2
            return False
        if aligned is None or not safe_placement(part, estimate, terminal, aligned):
            self.last_rejection = "alignment" if aligned is None else "clearance"
            self.stage = 2
            return False
        plan = motion.compile(aligned)
        if plan is None:
            self.last_rejection = "ik"
            self.stage = 2
            return False
        install(motion, plan)
        self.stage += 1
        if self.stage == 1:
            self.first_at = obs["step"]
        policy.refined = True
        return True


def install(motion, tail):
    motion.plan = motion.plan[:motion.cursor] + tail
    motion.ticks = 0


def rejection_reason(estimate, part, prior):
    if estimate is None:
        return "no_estimate"
    confidence = min(estimate["held_confidence"], estimate["target_confidence"],
                     estimate["plane_confidence"], estimate["holding"])
    if confidence < .78:
        return "low_confidence"
    sigma = estimate["relative_xy_sigma"]
    max_sigma = .0018 if part["destination"] == "bolt" else .0023
    if not 0. <= sigma <= max_sigma:
        return "uncertain"
    fit = np.asarray(estimate["held_center"], dtype=float)
    target = np.asarray(estimate["target_center"], dtype=float)
    if not np.isfinite(np.r_[fit, target]).all():
        return "nonfinite"
    held_limit = .030 if confidence >= .91 and sigma <= .0014 else .017
    if np.linalg.norm(fit - prior[0]) > held_limit:
        return "held_prior_discrepancy"
    if np.linalg.norm(target[:2] - part["target"][:2]) > .011:
        return "target_identity"
    return ""


def align_knots(obs, part, estimate, terminal, stage):
    palm = np.asarray(obs["proprio"]["ee_pos"])
    palm_rotation = quat_rotation(obs["proprio"]["ee_quat"])
    held_center = np.asarray(estimate["held_center"])
    held_axis = np.asarray(estimate["held_axis"])
    target_center = np.asarray(estimate["target_center"])
    target_axis = np.asarray(estimate["target_axis"])
    if not np.isfinite(np.r_[held_axis, target_axis]).all():
        return None, False
    if not .92 <= np.linalg.norm(held_axis) <= 1.08 or not .92 <= np.linalg.norm(target_axis) <= 1.08:
        return None, False
    target_axis = target_axis / np.linalg.norm(target_axis)
    target_axis *= 1. if target_axis[2] >= 0. else -1.
    held_axis = held_axis / np.linalg.norm(held_axis)
    if target_axis[2] < .985:
        return None, False
    local_center = palm_rotation.T @ (held_center - palm)
    local_axis = palm_rotation.T @ held_axis
    if np.linalg.norm(local_center[:2]) > .034 or not .105 < local_center[2] < .160:
        return None, False

    gain = .82 if stage == 0 else .70
    revised = []
    required = False
    release_transform = None
    for knot in terminal:
        if knot.phase in ("separate", "withdraw") and release_transform is not None:
            old_release, new_release, turn = release_transform
            revised.append(Waypoint(knot.phase, new_release + turn @ (knot.position - old_release),
                                    turn @ knot.rotation, knot.gripper, knot.hold))
            continue
        if knot.phase not in ("place", "release"):
            revised.append(knot)
            continue
        projected_axis = knot.rotation @ local_axis
        # An annulus has no clocking, and its two normal signs represent the same pose.
        if projected_axis @ target_axis < 0.:
            projected_axis = -projected_axis
        whole_turn = rotation_between(projected_axis, target_axis, knot.rotation[:, 1])
        turn_angle = np.linalg.norm(rotation_error(whole_turn, np.eye(3)))
        if turn_angle > (.26 if stage == 0 else .17):
            return None, False
        corrected_rotation = blend_rotation(np.eye(3), whole_turn, gain) @ knot.rotation
        current_center = knot.position + knot.rotation @ local_center
        # Intersect the calibrated bore/shaft line at the existing clearance height.
        # This preserves the verified vertical schedule and guides the ring along the line.
        h = (current_center[2] - target_center[2]) / target_axis[2]
        goal_center = target_center + h * target_axis
        shift = goal_center - current_center
        if np.linalg.norm(shift[:2]) > (.017 if stage == 0 else .009):
            return None, False
        xy_limit = .0022 if part["destination"] == "bolt" else .0030
        angular_limit = .090 if part["destination"] == "bolt" else .105
        if knot.phase == "release":
            required |= np.linalg.norm(shift[:2]) > xy_limit or turn_angle > angular_limit
        center = current_center + gain * shift
        position = center - corrected_rotation @ local_center
        z_change = position[2] - knot.position[2]
        if not -.003 <= z_change <= .012:
            return None, False
        if knot.phase == "release" and release_transform is None:
            release_transform = (knot.position, position, corrected_rotation @ knot.rotation.T)
        revised.append(Waypoint(knot.phase, position, corrected_rotation, knot.gripper, knot.hold))
    return revised, required


def safe_placement(part, estimate, before, after):
    """Keep pads above the calibrated receiver and outside the exposed shaft."""
    width = part_grasp_width(part)
    fixture = part.get("fixture_center")
    for old, new in zip(before, after):
        if new.phase not in ("place", "release", "withdraw"):
            continue
        samples = body_samples(new, width)
        if fixture is not None:
            current = fixture_clearance(samples, np.asarray(fixture), float(part["fixture_yaw"]))
            old_clearance = fixture_clearance(body_samples(old, width), np.asarray(fixture), float(part["fixture_yaw"]))
            if current < min(-.004, old_clearance - .002):
                return False
        if part["destination"] == "bolt":
            point = np.asarray(estimate["target_center"])
            axis = np.asarray(estimate["target_axis"])
            axis = axis if axis[2] > 0. else -axis
            vectors = samples - point
            axial = vectors @ axis
            radial = np.linalg.norm(vectors - axial[:, None] * axis, axis=1)
            radius = float(part.get("support_size") or 16) / 2000.
            if np.any((axial < -.002) & (axial > -.075) & (radial < radius + .002)):
                return False
    return True
