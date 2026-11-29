"""Observation-conditioned hex-pocket approach with cyclic nut symmetry."""
from dataclasses import dataclass

import numpy as np

from .arm import UP, axis_rotation, quat_rotation, rotation_error
from .motion import Waypoint, fixture_seat_size, nut_dimensions, pad_bottom_offset, rotation_between
from .relative_washer_placement import install
from .tray_force_placement import body_samples, fixture_clearance
from .vision_geometry import POCKETS, TABLE_Z

# Interior across-flats dimensions from the public fixture drawing.
APOTHEM = {24: .0205, 30: .0255, 36: .0300}
SIXTH = np.pi / 3.


def yaw6(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (2,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < .8:
        return None
    return float(np.arctan2(vector[1], vector[0]) / 6.)


def wrapped(yaw):
    return (yaw + SIXTH / 2.) % SIXTH - SIXTH / 2.


def margin_for_pocket(offset, orientation, width, target_yaw, size):
    """Signed clearance of all six nut corners against the six pocket flats."""
    normals_angle = target_yaw + SIXTH * np.arange(6)
    normals = np.column_stack((np.cos(normals_angle), np.sin(normals_angle)))
    corners_angle = SIXTH / 2. + SIXTH * np.arange(6)
    corners = width / np.sqrt(3.) * np.column_stack(
        (np.cos(corners_angle), np.sin(corners_angle), np.zeros(6)))
    points = offset + (corners @ orientation.T)[:, :2]
    return APOTHEM[size] - float(np.max(points @ normals.T))


@dataclass
class RelativeNutPlacement:
    applied: int = 0
    first_at: int = -10
    last_rejection: str = ""

    def update(self, policy, obs, phase, estimator):
        part, motion = policy.part, policy.motion
        if (part is None or part["kind"] != "nut" or part["destination"] != "pocket"
                or policy.staging_target is not None or policy.seating or phase != "place"
                or self.applied >= 2 or obs["step"] >= 1040
                or (not self.applied and motion.ticks) or (self.applied and obs["step"] - self.first_at < 5)):
            return False
        opening = float(obs["proprio"]["gripper"])
        if not .095 < opening < .62 or opening < motion.gripper + .003:
            return False
        if np.max(np.abs(motion.target - np.asarray(obs["proprio"]["joint_pos"]))) > .035:
            return False
        prior = motion.held_prediction(part, obs)
        if prior is None:
            return False
        fit = estimator.predict(obs, policy.vision.cameras, part, held_prior=prior)
        pose = self._validate(part, prior, fit)
        if pose is None:
            return False
        centre, axis, phase_yaw, seat, seat_yaw, radius = pose
        cursor = motion.cursor
        terminal = [k for _, k, endpoint in motion.plan[cursor:] if endpoint]
        release = next((k for k in terminal if k.phase == "release"), None)
        if release is None or part.get("fixture_center") is None:
            return False
        palm = np.asarray(obs["proprio"]["ee_pos"])
        rotation = quat_rotation(obs["proprio"]["ee_quat"])
        local = rotation.T @ (centre - palm)
        if np.linalg.norm(local[:2]) > .037 or not .084 < local[2] < .163:
            self.last_rejection = "grasp_transform"
            return False
        if self.applied and centre[2] - seat[2] < .034:
            self.last_rejection = "descent_has_started"
            return False
        tangent = np.array([np.cos(phase_yaw), np.sin(phase_yaw), 0.])
        tangent -= axis * (axis @ tangent)
        tangent /= np.linalg.norm(tangent)
        object_from_palm = rotation.T @ np.column_stack((tangent, np.cross(axis, tangent), axis))
        receiver = fixture_seat_size(part)
        width, thickness = nut_dimensions(int(part["size"]))
        current = release.rotation @ object_from_palm
        desired_tilt = rotation_between(current[:, 2], UP, release.rotation[:, 1])
        if np.linalg.norm(rotation_error(desired_tilt, np.eye(3))) > .24:
            self.last_rejection = "tilt"
            return False
        flattened = desired_tilt @ current
        yaw_error = wrapped(seat_yaw - np.arctan2(flattened[1, 0], flattened[0, 0]))
        expected = release.position + release.rotation @ local
        requested_xy = seat[:2] - expected[:2]
        if np.linalg.norm(requested_xy) > (.018 if not self.applied else .008):
            self.last_rejection = "lateral_travel"
            return False
        if np.linalg.norm(requested_xy) < .0017 and abs(yaw_error) < .070 and np.linalg.norm(current[:2, 2]) < .06:
            self.last_rejection = "already_aligned"
            return False
        if self.applied and abs(yaw_error) > .22:
            self.last_rejection = "late_turn"
            return False

        variants = [yaw_error + k * SIXTH for k in (0., -1., 1.)]
        variants.sort(key=abs)
        for angle in variants:
            if abs(angle) > (.58 if not self.applied else .23):
                continue
            turn = axis_rotation(UP, angle) @ desired_tilt
            release_rotation = turn @ release.rotation
            goal = expected.copy()
            goal[:2] += requested_xy * (.94 if not self.applied else .86)
            if margin_for_pocket(goal[:2] - seat[:2], release_rotation @ object_from_palm,
                                 width, seat_yaw, receiver) < radius + .0005:
                continue
            original_plane = TABLE_Z + .115
            floor = seat[2] - (.115 - POCKETS[receiver][2])
            z_adjustment = float(np.clip(seat[2] - original_plane, -.003, .005))
            goal[2] = max(goal[2] + z_adjustment, floor + .5 * thickness + .003)
            release_position = goal - release_rotation @ local
            raise_by = max(0., seat[2] + .0015 - (release_position[2] + pad_bottom_offset(release_rotation, width)))
            if raise_by > .011 or goal[2] + raise_by > seat[2] + .027:
                continue
            release_position[2] += raise_by
            height_change = goal[2] + raise_by - expected[2]
            revised = []
            for knot in terminal:
                if knot.phase in ("place", "release"):
                    centre_at_knot = knot.position + knot.rotation @ local
                    centre_at_knot[:2] += goal[:2] - expected[:2]
                    centre_at_knot[2] += height_change
                    rotation_at_knot = turn @ knot.rotation
                    position = centre_at_knot - rotation_at_knot @ local
                    revised.append(Waypoint(knot.phase, position, rotation_at_knot, knot.gripper, knot.hold))
                elif knot.phase in ("separate", "withdraw"):
                    position = release_position + turn @ (knot.position - release.position)
                    revised.append(Waypoint(knot.phase, position, turn @ knot.rotation, knot.gripper, knot.hold))
                else:
                    revised.append(knot)
            if not self._clear(part, width, terminal, revised):
                continue
            plan = motion.compile(revised)
            if plan is None:
                continue
            install(motion, plan)
            self.applied += 1
            self.first_at = obs["step"]
            self.last_rejection = ""
            policy.refined = True
            return True
        self.last_rejection = "pocket_clearance_or_ik"
        return False

    def _validate(self, part, prior, fit):
        if fit is None or min(fit["held_confidence"], fit["target_confidence"], fit["holding"]) < .83:
            self.last_rejection = "low_confidence"
            return None
        relative = float(fit["relative_xy_sigma"])
        angle_bound = float(fit.get("plane90_rad", .20))
        if not 0. <= relative < .0018 or not 0. <= angle_bound < .13:
            self.last_rejection = "uncertain"
            return None
        c, n, d, a = (np.asarray(fit[k], dtype=float) for k in
                      ("held_center", "held_axis", "target_center", "target_axis"))
        if (not np.isfinite(np.r_[c, n, d, a]).all() or abs(n[2]) < .91 or abs(a[2]) < .977
                or np.linalg.norm(c - prior[0]) > .034 or np.linalg.norm(d[:2] - part["target"][:2]) > .012):
            self.last_rejection = "implausible_pose"
            return None
        learned_yaw = yaw6(fit.get("held_yaw6"))
        goal_yaw = yaw6(fit.get("target_yaw6"))
        if learned_yaw is None or goal_yaw is None or fixture_seat_size(part) not in APOTHEM:
            self.last_rejection = "unobserved_clocking"
            return None
        n = n / np.linalg.norm(n)
        if n[2] < 0.:
            n = -n
        return c, n, learned_yaw, d, goal_yaw, relative

    @staticmethod
    def _clear(part, width, before, after):
        fixture = np.asarray(part["fixture_center"])
        yaw = float(part["fixture_yaw"])
        for old, new in zip(before, after):
            if new.phase in ("place", "release", "withdraw"):
                current = fixture_clearance(body_samples(new, width), fixture, yaw)
                old_clearance = fixture_clearance(body_samples(old, width), fixture, yaw)
                if current < min(-.005, old_clearance - .002):
                    return False
        return True

