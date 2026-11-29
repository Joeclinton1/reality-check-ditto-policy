"""Simulation demonstration replay with observation-frame retargeting."""

import json
import math
import os
import re
from pathlib import Path

import numpy as np
from rc_sdk.policy import Policy

from .settings import release_option
from .fixture_second_rebranch import prepare as rebranch_matching_fixture_second
from .unordered_fixture_route import can_bridge, compress_carry, matching_pair
from .hand_fixture_preflight import late_nut_approach
from .tray_speed import FLOW_SKIP_PHASES, STANDING_SKIP_PHASES, is_fast_tray_part, is_single_tray_instruction, is_small_tray_part, is_standing_source_bolt, tune_tray_waypoints
from .arm import Arm, HOME, TABLE, UP, axis_rotation, blend_rotation, quat_rotation, rotation_error, frame, unit
from .tray_goal_recovery import is_tray_sequence, remember_tray_views, rebranch_tray_bolt
from .late_recovery import recover_when_idle, remember_goals
from .m12_pickup import applies as ranked_m12, empty_check as check_m12, prepare_ranked, prepare_wide, refresh_source
from .stack_ring import measure_ring
from .post_donor import prepare_post_donor
from .m12_donor import prepare_m12_donor
from .ring_center import prepare_ring_center
from .washer_clearance import clear_pad_sweep
from .bore_corrective import landing_profiles, measure_seat, release_lead, retry_proposal
from .tip_rgb import recover_tipped
from .tray_scan import detect_washer_in_tray, prepare_tray_scan
from .pocket_evidence import confident_seated, pocket_evidence
from .small_nut import empty_threshold, softer_references
from .washer_tray_recovery import prepare_deck, stabilize_release
from .washer_pickup import prepare_m16_washer, prepare_m20_retry
from .washer_profile import (empty_gate as learned_washer_gate, grip_evidence, limit_carry,
                             matches as washer_matches, prepare_m16_tray, prepare_scoped_washer)
from .motion import (Waypoint, along, bolt_dimensions, fixture_seat_size, interpolate, nut_dimensions, pad_bottom_offset, part_grasp_width, references as standard_references,
                     rotation_between, scene_frames)


# The production envelope is the measured default. Offline collection can
# explore faster joint profiles against the engine's 5 ms protective stops.
PACE_PROFILES = {
    "default": (.41, .035, .20, .012),
    "wide": (.41, .055, .27, .015),
    "fast": (.46, .050, .24, .015),
    "fast_wide": (.46, .075, .32, .020),
    "upper_trial": (.51, .075, .32, .020),
    "ranked": (.46, .055, .27, .020),
    "flow": (.46, .055, .27, .020),
}


def displacement(a, b):
    return float(np.linalg.norm(a - b))


def references(part, heading, variant):
    return softer_references(standard_references(part, heading, variant), part)


class Motion:
    def __init__(self, library=(), pace="default", nut_pace=None):
        self.single_tray_flow = False
        self.single_nut_tray_flow = False
        self.single_nut_pocket_flow = False
        self.primary_pace = pace
        self.nut_pace = nut_pace or pace
        self.pace = PACE_PROFILES[pace]
        self.pace_name = pace
        if self.nut_pace not in PACE_PROFILES:
            raise ValueError(f"Unknown nut pace profile {self.nut_pace!r}")
        self.arm = Arm()
        self.library = library
        self.start()

    def start(self):
        self.target = HOME.copy()
        self.last_delta = np.zeros(6)
        self.learned_washer = None
        self.plan = []
        self.cursor = 0
        self.ticks = 0
        self.stage = ""
        self.gripper = 1.
        self.reference_kind = ""
        self.released = False
        self.thin_part = False
        self.gentle_part = False
        self.release_aperture = None
        self.precise_release = False
        self.large_bolt = False
        self.bolt_insertion = False
        self.obstacles = []
        self.active_part = None
        self.flat_tray_analytic = False
        self.fixture_speed_pair = False
        self.fast_tray = False
        self.fast_tray_standing = False
        self.fast_tray_small = False

    def retarget(self, object_, sample, preserve_contact=False):
        (source, source_rot), (target, target_rot) = scene_frames(object_)
        (demo_source, demo_source_rot), (demo_target, demo_target_rot) = scene_frames(sample["object"])
        source_align = source_rot @ demo_source_rot.T
        target_align = target_rot @ demo_target_rot.T

        def align(pos, orient, weight):
            src = source + source_align @ (pos - demo_source)
            dst = target + target_align @ (pos - demo_target)
            warped = src * (1 - weight) + dst * weight
            rotated = blend_rotation(source_align @ orient, target_align @ orient, weight)
            return warped, rotated

        out = []
        frames = {knot["phase"]: knot for knot in sample["keyframes"]}
        trace = np.asarray(sample["executed_trace"], dtype=float)
        for knot in sample["keyframes"]:
            phase = knot["phase"]
            if phase in ("transit", "aligned"):
                continue
            weight = float(phase in ("transfer", "place", "release", "separate", "withdraw"))
            command = np.asarray(knot["position"])
            observed = np.asarray(knot.get("achieved_position", command))
            orient = quat_rotation(knot["orientation"])
            if phase in ("close", "place", "release") and displacement(observed, command) < .003:
                command = .65 * observed + .35 * command
                orient = blend_rotation(orient, quat_rotation(knot.get("achieved_orientation", knot["orientation"])), .60)

            pos, rot = align(command, orient, weight)
            if phase in ("approach", "pregrasp", "lift", "transfer", "withdraw"):
                # Retain clearance measured along gravity as object frames rotate.
                delta = (target[2] - demo_target[2]) if weight else (source[2] - demo_source[2])
                pos[2] = max(pos[2], command[2] + delta)
            if (phase == "transfer" and "lift" in frames and "step" in frames["lift"] and "step" in knot
                    and trace.ndim == 2):
                start, end = frames["lift"]["step"], knot["step"]
                available = trace[(trace[:, 0] >= start) & (trace[:, 0] <= end)]
                if len(available) >= 6:
                    for amount in (.24, .50, .76):
                        i = int(amount * (len(available) - 1))
                        step = available[i]
                        blend = amount * amount * (3 - 2 * amount)
                        mids, midrot = align(step[1:4], quat_rotation(step[4:8]), blend)
                        clearance = out[-1].position[2] * (1 - amount) + pos[2] * amount
                        mids[2] = max(mids[2], clearance - .012)
                        out.append(Waypoint("carry", mids, midrot, knot["gripper"]))
            out.append(Waypoint(phase, pos, rot, knot["gripper"], knot["hold"]))
        if object_["destination"] in ("hole", "pocket"):
            placement = next((knot for knot in out if knot.phase == "release"), None)
            if placement:
                bottom = placement.position[2] + pad_bottom_offset(placement.rotation, part_grasp_width(object_))
                raise_by = np.clip(-.070 - bottom, 0., .013)
                for knot in out:
                    if knot.phase in ("place", "release", "separate", "withdraw"):
                        knot.position[2] += raise_by
        if object_["kind"] == "bolt" and object_["destination"] == "hole":
            release_index = next((index for index, knot in enumerate(out) if knot.phase == "release"), None)
            if release_index is not None:
                released = out[release_index]
                released.hold = max(8, released.hold)
                if (np.linalg.norm(released.rotation[:2, 2]) > .4 and
                        not any(knot.phase == "separate" for knot in out)):
                    away = released.position - .042 * released.rotation[:, 2]
                    out[release_index + 1:] = [
                        Waypoint("separate", away, released.rotation, 1.),
                        Waypoint("withdraw", away + np.array([0., 0., .063]), released.rotation, 1.),
                    ]
        if not preserve_contact and object_["kind"] == "washer" and (int(object_["size"]) <= 20 or
                                                                    object_["destination"] in ("hole", "bolt")):
            grasp = next((knot for knot in out if knot.phase == "grasp"), None)
            if grasp is not None and displacement(source[:2], target[:2]) > .03:
                delta = target - source
                co = grasp.rotation[:, 1]
                heading = math.atan2(delta[1], delta[0]) - math.atan2(co[1], co[0])
                heading = (heading + math.pi / 2) % math.pi - math.pi / 2
                turn = axis_rotation(UP, heading)
                for knot in out:
                    knot.rotation = turn @ knot.rotation
            for knot in out:
                if knot.phase in ("close", "lift", "carry", "transfer", "place"):
                    knot.gripper = .13 if int(object_["size"]) <= 20 else .18
        if not preserve_contact and object_["kind"] == "nut" and int(object_["size"]) <= 20:
            for knot in out:
                if knot.phase in ("close", "lift", "carry", "transfer", "place"):
                    knot.gripper = .135 + .0035 * (int(object_["size"]) - 12)
                elif knot.phase in ("approach", "pregrasp", "grasp"):
                    knot.gripper = .25 + .004 * (int(object_["size"]) - 12)
        if out and out[-1].phase == "release":
            lifted = out[-1].position + np.array([0., 0., .072])
            out.append(Waypoint("withdraw", lifted, out[-1].rotation, 1.))
        return out

    def retarget_pick(self, object_, sample, nominal):
        """Reuse a demonstrated contact and attach a new goal-relative release."""
        warped = self.retarget(object_, sample, preserve_contact=True)
        pick = [knot for knot in warped if knot.phase in ("approach", "pregrasp", "grasp", "close", "lift")]
        learned = next((knot for knot in pick if knot.phase == "close"), None)
        original = next(knot for knot in nominal if knot.phase == "close")
        if learned is None or not pick or pick[-1].phase != "lift":
            return None
        if displacement(learned.position, original.position) > .021:
            return None
        if object_.get("stack_washer") and release_option("RC_DITTO_STACK_CLAMP") == "1":
            # Recorded tray grasps can use full closing pressure. A ring being
            # delivered to a bore must retain broad, level contact between pads.
            for knot in pick:
                if knot.phase in ("close", "lift"):
                    knot.gripper = max(knot.gripper, .10)
        last = pick[-1]
        plan = list(pick)
        for knot in nominal:
            if knot.phase not in ("transfer", "place", "release", "separate", "withdraw"):
                continue
            relative = knot.rotation @ original.rotation.T
            position = knot.position + relative @ (learned.position - original.position)
            rotation = relative @ learned.rotation
            if knot.phase == "transfer":
                position[2] = max(position[2], last.position[2] - .010)
            elif knot.phase in ("place", "release") and object_["destination"] in ("hole", "pocket"):
                bottom = position[2] + pad_bottom_offset(rotation, part_grasp_width(object_))
                position[2] += np.clip(-.070 - bottom, 0., .012)
            grip = learned.gripper if knot.phase in ("transfer", "place") else knot.gripper
            plan.append(Waypoint(knot.phase, position, rotation, grip, knot.hold))
        return plan

    def mark_placed(self, part):
        centre = np.asarray(part["target"], dtype=float)
        kind, size = part["kind"], int(part["size"])
        if kind == "nut":
            width, thickness = nut_dimensions(size)
            radius, half_height = width / np.sqrt(3.), thickness / 2.
        elif kind == "bolt":
            length, head, width = bolt_dimensions(size)
            upright = abs(float(part["target_axis"][2])) > .75
            radius = width / np.sqrt(3.) if upright else (length + head) / 2.
            half_height = (length + head) / 2. if upright else width / 2.
        else:
            radius = {12: .012, 16: .015, 20: .0185, 33: .030}.get(size, .030)
            half_height = .003
        self.obstacles.append((part, centre, radius, half_height))

    def clear_placed_parts(self, knot):
        if not self.obstacles:
            return True
        if self.active_part is not None and self.active_part["destination"] == "tray":
            return True
        centre = knot.position
        approach = knot.rotation[:, 2]
        closing = knot.rotation[:, 1]
        reach = .116 if knot.gripper > .80 else .138
        if knot.phase in ("place", "release", "separate"):
            width = part_grasp_width(self.active_part) if self.active_part else .035
            half_span = .006 + width / 2.
        else:
            half_span = .015 if knot.gripper < .45 else .061
        tip = centre + reach * approach
        for part, offset, radius, half_height in self.obstacles:
            if self.active_part is not None:
                goal = np.asarray(self.active_part["target"])
                if displacement(goal[:2], offset[:2]) < .012:
                    continue
            relative = offset - centre
            length = float(relative @ approach)
            # Ignore points behind the coupling or beyond the fingertip.
            if length < -.018 or length > reach + half_height + .012:
                continue
            near = centre + np.clip(length, .025, reach) * approach
            if abs(near[2] - offset[2]) > half_height + .024:
                continue
            if displacement(near[:2], offset[:2]) <= radius + .022:
                return False
            if knot.phase not in ("place", "release", "separate", "withdraw"):
                continue
            for sign in (-1., 1.):
                fingertip = tip + sign * half_span * closing
                if (abs(fingertip[2] - offset[2]) < half_height + .013 and
                        displacement(fingertip[:2], offset[:2]) <= radius + .012):
                    return False
        return True

    def payload_clearance(self, waypoints):
        part = self.active_part
        if not self.obstacles or part is None or part["kind"] != "bolt" or int(part["size"]) < 30 or part["destination"] != "hole":
            return waypoints
        grasp = next((knot for knot in waypoints if knot.phase == "close"), None)
        if grasp is None:
            return waypoints
        length, head, _ = bolt_dimensions(int(part["size"]))
        below = displacement(grasp.position, np.asarray(part["source"])) + .5 * (length + head)
        top = max(offset[2] + height for _, offset, _, height in self.obstacles)
        height = min(.235, top + below + .042)
        out = []
        for knot in waypoints:
            if knot.phase in ("lift", "carry", "transfer") and knot.position[2] < height:
                position = knot.position.copy()
                position[2] = height
                knot = Waypoint(knot.phase, position, knot.rotation, knot.gripper, knot.hold)
            out.append(knot)
        return out

    def compile(self, waypoints, at_pregrasp=False):
        if not at_pregrasp and self.fast_tray:
            tuned = tune_tray_waypoints(self, waypoints, at_pregrasp)
            if tuned is not waypoints:
                compiled = self._compile_path(tuned, at_pregrasp)
                if compiled:
                    return compiled
        if not at_pregrasp:
            from .bore_hand_escape import alternatives

            escape = alternatives(self.active_part, waypoints)
            if escape is not None:
                for candidate in escape:
                    compiled = self._compile_path(candidate, at_pregrasp, blend_empty=self.fixture_speed_pair)
                    if compiled:
                        return compiled
                return None
        if self.fixture_speed_pair:
            shortened = compress_carry(waypoints)
            improved = self._compile_path(shortened, at_pregrasp, blend_empty=True)
            if improved:
                return improved
        return self._compile_path(waypoints, at_pregrasp)

    def _compile_path(self, waypoints, at_pregrasp=False, blend_empty=False):

        self.fixture_hand_rejected = False
        plan = self._compile_fixture_checked(waypoints, at_pregrasp, blend_empty=blend_empty)
        if plan is not None or at_pregrasp or not self.fixture_hand_rejected:
            return plan
        from .hand_fixture_preflight import narrow_opening

        compact = narrow_opening(part_grasp_width(self.active_part))
        precontact = ("approach", "pregrasp", "grasp")
        if not any(k.phase in precontact and k.gripper > compact + .028 for k in waypoints):
            return None
        changed = [Waypoint(k.phase, k.position, k.rotation, min(compact, k.gripper), k.hold)
                   if k.phase in precontact else k for k in waypoints]
        return self._compile_fixture_checked(changed, at_pregrasp, blend_empty=blend_empty)

    def _compile_fixture_checked(self, waypoints, at_pregrasp=False, blend_empty=False):
        guard = None
        if (release_option("RC_DITTO_FIXTURE_HAND_PREFLIGHT") == "1"
                and (getattr(self, "singleton_source_approach", False) or late_nut_approach(self.active_part))):
            from .hand_fixture_preflight import source_guard

            guard = source_guard(self.active_part)
        commanded_aperture = self.gripper
        waypoints = self.payload_clearance(waypoints)
        if self.active_part is not None and self.active_part.get("_standing_compact"):
            waypoints = [
                Waypoint(k.phase, k.position, k.rotation, min(.39, k.gripper), k.hold)
                if k.phase in ("approach", "pregrasp", "grasp") else k
                for k in waypoints
            ]
        q = self.target.copy()
        plan = []
        where, orient = self.arm.pose(self.target)
        last = Waypoint("pregrasp", where, orient, self.gripper) if at_pregrasp else None
        if at_pregrasp:
            waypoints = [k for k in waypoints if k.phase not in ("approach", "pregrasp", "transit")]
        elif waypoints[0].phase == "approach" and where[2] < .12:
            raise_palm = where.copy()
            raise_palm[2] = .135
            last = Waypoint("transit", where, orient, self.gripper)
            safe = Waypoint("transit", raise_palm, orient, 1.)
            if not blend_empty or not can_bridge(self, last, waypoints[0]):
                waypoints = [safe, *waypoints]
        for waypoint in waypoints:
            if last is None:
                via = [waypoint]
            else:
                gap = displacement(waypoint.position, last.position)
                turn = np.linalg.norm(rotation_error(waypoint.rotation, last.rotation))
                _, knot_distance, knot_angle, _ = self.pace
                count = max(1, int(np.ceil(max(gap / knot_distance, turn / knot_angle))))
                via = [interpolate(last, waypoint, (i + 1) / count) for i in range(count - 1)]
                via.append(waypoint)
            for i, knot in enumerate(via):
                if not self.clear_placed_parts(knot):
                    return None
                new_q, err = self.arm.solve(knot.position, knot.rotation, q)
                if err > .002 or self.arm.clearance(new_q) < .004 or self.arm.camera_clearance() < .007:
                    return None
                sweep = int(np.ceil(np.max(np.abs(new_q - q)) / .20))
                for index in range(1, sweep):
                    mid = q + (new_q - q) * (index / sweep)
                    if self.arm.clearance(mid) < .004 or self.arm.camera_clearance() < .007:
                        return None
                if guard is not None and knot.phase in ("approach", "pregrasp", "grasp", "close"):
                    if not guard.safe_segment(self.arm, q, new_q, commanded_aperture, knot.gripper):
                        self.fixture_hand_rejected = True
                        return None
                commanded_aperture = knot.gripper
                plan.append((new_q, knot, i == len(via) - 1))
                q = new_q
            last = waypoint
        return plan

    def path_steps(self, plan):
        """Estimate command-duration lower bound to rank kinematically valid paths."""
        old = self.target
        self.arm.pose(old)
        flange = self.arm.data.xpos[self.arm.flange].copy()
        elapsed = 0.
        for q, knot, endpoint in plan:
            self.arm.pose(q)
            next_flange = self.arm.data.xpos[self.arm.flange].copy()
            distance = np.linalg.norm(next_flange - flange)
            elapsed += max(np.max(np.abs(q - old)) / .0495, distance / (self.pace[0] * .05))
            if endpoint:
                elapsed += knot.hold
            flange = next_flange
            old = q
        return elapsed

    def prepare(self, object_, attempt, at_pregrasp=False):
        target = np.asarray(object_["target"][:2])
        placed_neighbor = any(displacement(target, centre[:2]) < .16 for _, centre, _, _ in self.obstacles)
        if placed_neighbor:
            object_ = dict(object_, placed_neighbor=True)
        kind = object_["kind"]
        size = int(object_["size"])
        destination = object_["destination"]
        self.pace_name = self.nut_pace if kind == "nut" else self.primary_pace
        if self.single_tray_flow and destination == "tray" and (
                (kind == "bolt" and abs(float(object_["target_axis"][2])) < .20)
                or (kind == "washer" and size == 33)):
            self.pace_name = "flow"
        self.fast_tray = is_fast_tray_part(self, object_)
        self.fast_tray_standing = self.fast_tray and is_standing_source_bolt(object_)
        self.fast_tray_small = self.fast_tray and is_small_tray_part(object_)
        if kind == "nut" and (
                (self.single_nut_tray_flow and destination == "tray" and size in (24, 30))
                or (self.single_nut_pocket_flow and destination == "pocket" and size == 24
                    and fixture_seat_size(object_) == 30)):
            self.pace_name = "flow"
        self.pace = PACE_PROFILES[self.pace_name]
        if kind == "nut" and size <= 20 and attempt > 0:
            object_ = dict(object_, _wide_nut_retry=True)
        if (release_option("RC_DITTO_STANDING_COMPACT") == "1" and kind == "bolt" and size == 16
                and destination == "tray" and object_["axis"][2] > .90
                and object_["target_axis"][2] > .90 and "fixture_center" in object_):
            from .tray_force_placement import fixture_clearance
            source = np.asarray(object_["source"], dtype=float)
            fixture = np.asarray(object_["fixture_center"], dtype=float)
            margin = fixture_clearance(source[None, :], fixture, float(object_["fixture_yaw"]))
            if .033 < margin < .072:
                object_ = dict(object_, _standing_compact=True)
        self.active_part = object_

        self.slow_m12_carry = kind == "nut" and size == 12 and release_option("RC_DITTO_M12_CARRY") == "slow"
        self.thin_part = kind == "washer" and size <= 20
        self.release_aperture = None
        self.precise_release = kind == "nut" and destination == "pocket"
        self.large_bolt = kind == "bolt" and size >= 24 and destination in ("hole", "stage")
        self.bolt_insertion = kind == "bolt" and destination == "hole"
        self.gentle_part = self.thin_part or (kind == "nut" and size <= 20) or (
            kind == "washer" and destination in ("hole", "bolt"))
        axis_z = float(object_.get("axis", [0., 0., 1.])[2])
        target_axis_z = float(object_.get("target_axis", UP)[2])
        compatible = [sample for sample in self.library if sample["object"]["kind"] == kind and
                      int(sample["object"]["size"]) == size and
                      abs(axis_z - sample["object"]["axis"][2]) < .25 and
                      (attempt > 0 or not sample.get("retry_only", False))]
        start_angle = math.atan2(object_["target"][1], object_["target"][0])
        # Reference selection uses scene correspondence and only accepts retargeted
        # grasps that remain close to the analytical contact manifold.
        analytic = references(object_, start_angle, attempt % 4)
        candidates = []
        for sample in compatible:
            sample_object = sample["object"]
            local = np.asarray(object_["source"]) - np.asarray(sample_object["source"])
            axis_cost = np.linalg.norm(np.asarray(object_["axis"]) - sample_object["axis"])
            score_penalty = .002 * max(0., 99. - sample.get("episode_score", 85.))
            support_penalty = .05 * (sample_object.get("support") != object_.get("support"))
            candidates.append((np.linalg.norm(local) + .14 * axis_cost + score_penalty + support_penalty, sample))
        ranked_samples = [sample for _, sample in sorted(candidates, key=lambda item: item[0])]
        same_goal = [sample for sample in ranked_samples if sample["object"]["destination"] == destination and
                     abs(target_axis_z - sample["object"].get("target_axis", UP)[2]) < .35]
        if attempt == 0:
            full_replays = same_goal[:4]
        else:
            donors = [sample for sample in same_goal if sample.get("retry_only", False)]
            full_replays = donors[attempt - 1:attempt + 2]
        if (self.flat_tray_analytic and destination == "tray" and (
                (kind == "bolt" and size == 30 and abs(axis_z) < .25 and abs(target_axis_z) < .25)
                or (kind == "washer" and size == 33))):
            full_replays = ()
        washer_bore_near_bolt = (
            (kind, size, destination) == ("washer", 33, "hole") and fixture_seat_size(object_) == 16
            and any(placed["kind"] == "bolt" and placed["destination"] == "hole"
                    and displacement(target, centre[:2]) < .12
                    for placed, centre, _, _ in self.obstacles)
        )
        if washer_bore_near_bolt:
            full_replays = ()
        for sample in full_replays:
            donor = sample.get("retry_only", False)
            retargeted = self.retarget(object_, sample, preserve_contact=donor)
            grasp = next((k for k in retargeted if k.phase == "grasp"), None)
            if grasp is None or not any(k.phase == "release" for k in retargeted):
                continue
            if displacement(analytic[2].position, grasp.position) > (.017 if donor else .010):
                continue
            candidate = self.compile(retargeted, at_pregrasp)
            if candidate:
                self.plan = candidate
                self.reference_kind = "recorded retry" if donor else "recorded"
                self.cursor = 0
                self.ticks = 0
                return True
        reuse_pick = size <= 20 and (kind == "nut" or (kind == "washer" and destination in ("hole", "bolt")))
        if destination != "stage" and reuse_pick and attempt < 2:
            normal = [sample for sample in ranked_samples if not sample.get("retry_only", False)]
            for sample in normal[attempt:attempt + 5]:
                remapped = self.retarget_pick(object_, sample, analytic)
                if remapped is None:
                    continue
                candidate = self.compile(remapped, at_pregrasp)
                if candidate:
                    self.plan = candidate
                    self.reference_kind = "recorded grasp"
                    self.cursor = 0
                    self.ticks = 0
                    return True
        candidate = None
        compensate_torque = size >= 30 and attempt == 0 and abs(axis_z) < .25
        variant_order = (1, 0, 2, 3) if destination == "hole" and kind == "bolt" and not compensate_torque else (0, 1, 2, 3)
        angles = [start_angle + difference for difference in (0, -.65, .65, -1.25, 1.25, -1.9, 1.9, math.pi)]
        if destination == "hole" and kind == "bolt" and abs(axis_z) < .25:
            axis = object_["axis"]
            angles.insert(0, math.atan2(-axis[1], -axis[0]))
        variants = variant_order[attempt % 4:] + variant_order[:attempt % 4]
        if kind == "nut" and size == 30 and destination == "pocket" and abs(axis_z) < .35 and attempt >= 2:
            object_ = dict(object_, _edge_nut_retry=True)
            variants = (1,)
        _, current_rotation = self.arm.pose(self.target)
        # Candidate order favors the previous wrist branch and limits the
        # intake cost of unreachable or poorly observed parts.
        search = [(variant, angle) for angle in angles for variant in variants[:2]]
        ranked = []
        pick_fastest = self.pace_name in ("ranked", "flow")
        for variant, angle in search[:12]:
            original = references(object_, angle, variant)
            if washer_bore_near_bolt:
                for knot in original:
                    if knot.phase == "release":
                        knot.gripper = .53
                        knot.hold = 9
            mirrored = [Waypoint(k.phase, k.position, k.rotation @ np.diag([-1., -1., 1.]),
                                 k.gripper, k.hold) for k in original]
            alternatives = sorted([original, mirrored], key=lambda w: np.linalg.norm(
                rotation_error(w[0].rotation, current_rotation)))
            for waypoints in alternatives:
                candidate = self.compile(waypoints, at_pregrasp)
                if candidate is not None:
                    if not pick_fastest:
                        break
                    ranked.append(candidate)
            if candidate is not None and not pick_fastest:
                break
            if len(ranked) >= 6:
                break
        if ranked:
            candidate = min(ranked, key=self.path_steps)
        if (candidate is None and not at_pregrasp
                and (getattr(self, "singleton_source_approach", False) or late_nut_approach(object_))):
            from .hand_fixture_preflight import source_guard

            guard = source_guard(object_)
            if guard is not None:
                outside = guard.nearest_edge(object_["source"])
                tangent = math.atan2(outside[1], outside[0]) + math.pi / 2
                options = []
                for lean in (.17, .32):
                    geometry = dict(object_, _fixture_edge_normal=outside.tolist(), _fixture_edge_lean=lean)
                    for delta in (0., .23, -.23, math.pi):
                        angle = tangent + delta
                        for variant in variants[:2]:
                            path = references(geometry, angle, variant)
                            first = [guard.clearance(k.position, k.rotation, k.gripper) for k in path
                                     if k.phase in ("pregrasp", "grasp")]
                            if first:
                                options.append((min(first), path))
                for _, path in sorted(options, key=lambda item: item[0], reverse=True)[:6]:
                    candidate = self.compile(path, at_pregrasp)
                    if candidate is not None:
                        break
        self.plan = candidate or []
        self.reference_kind = "analytical" if candidate else "none"
        self.cursor = 0
        self.ticks = 0
        return bool(self.plan)

    def held_prediction(self, part, obs):
        grasp = next((k for _, k, end in self.plan if end and k.phase == "close"), None)
        if grasp is None:
            return None
        palm = np.asarray(obs["proprio"]["ee_pos"])
        palm_rotation = quat_rotation(obs["proprio"]["ee_quat"])
        source_rotation = np.asarray(part.get("source_rotation", scene_frames(part)[0][1]))
        carry_rotation = palm_rotation @ grasp.rotation.T
        position = palm + carry_rotation @ (np.asarray(part["source"]) - grasp.position)
        return position, carry_rotation @ source_rotation

    def align_held(self, part, obs, predicted, fitted, gain=1.):
        pos, rotation = predicted
        measured_pos, measured_rot = (np.asarray(x) for x in fitted)
        if displacement(pos, measured_pos) > .022:
            return False
        if part["kind"] == "bolt":
            correction = rotation_between(-measured_rot[:, 0], -rotation[:, 0], UP)
        elif part["kind"] == "washer":
            correction = rotation_between(measured_rot[:, 2], rotation[:, 2], UP)
        else:
            correction = rotation @ measured_rot.T
        if gain < 1.:
            if displacement(pos, measured_pos) > .011:
                return False
            measured_pos = pos + gain * (measured_pos - pos)
            correction = blend_rotation(np.eye(3), correction, gain)
        max_turn = .34 if part["kind"] == "washer" else .20
        if np.linalg.norm(rotation_error(correction, np.eye(3))) > max_turn:
            return False

        palm = np.asarray(obs["proprio"]["ee_pos"])
        palm_rot = quat_rotation(obs["proprio"]["ee_quat"])
        where, rotation = self.arm.pose(self.target)
        update = [Waypoint("aligned", where, rotation, self.gripper)]
        for _, knot, endpoint in self.plan[self.cursor:]:
            if not endpoint:
                continue
            adjustment = knot.rotation @ palm_rot.T
            new_rot = adjustment @ correction @ palm_rot
            new_pos = knot.position + adjustment @ (pos - palm - correction @ (measured_pos - palm))
            update.append(Waypoint(knot.phase, new_pos, new_rot, knot.gripper, knot.hold))
        aligned = self.compile(update)
        if aligned:
            self.plan = self.plan[:self.cursor] + aligned
            self.ticks = 0
        return bool(aligned)

    def delta(self, obs):
        self.wait_for_settle_sample = False
        if self.cursor >= len(self.plan):
            self.stage = "idle"
            self.last_delta = np.zeros(6)
            return self.last_delta, self.gripper
        q, knot, endpoint = self.plan[self.cursor]
        if self.pace_name == "flow":
            lookahead = .048 if self.fast_tray else .035
            skip_phases = STANDING_SKIP_PHASES if self.fast_tray_standing else FLOW_SKIP_PHASES
            while (not endpoint or (self.fast_tray and knot.phase in skip_phases)) and self.cursor + 1 < len(self.plan) and np.max(np.abs(q - self.target)) < lookahead:
                self.cursor += 1
                q, knot, endpoint = self.plan[self.cursor]
        self.stage = knot.phase
        self.gripper = knot.gripper
        if knot.phase == "release":
            self.released = True
            if self.precise_release and self.release_aperture is None:
                self.release_aperture = min(.96, float(obs["proprio"]["gripper"]) + .15)
        if knot.phase in ("release", "withdraw") and knot.gripper > .9 and self.release_aperture is not None:
            self.gripper = self.release_aperture
        self.ticks += 1
        gentle_carry = self.gentle_part and knot.phase in ("lift", "carry", "transfer", "place")
        speed_limit, _, _, cutoff = self.pace
        heavy_carry = self.large_bolt and knot.phase in ("carry", "transfer")
        terminal_insert = self.bolt_insertion and knot.phase in ("place", "separate", "withdraw")
        speed = speed_limit
        if knot.phase == "ring_center":
            speed = min(speed, .035)
        if knot.phase == "tip":
            speed = min(speed, .20)
        short_loaded_time = (
            knot.phase in ("carry", "transfer") and self.learned_washer
            and self.learned_washer.get("short_loaded_time", False)
        )
        if gentle_carry and not short_loaded_time:
            speed = min(speed, .27)
        if heavy_carry:
            speed = min(speed, .34)
        if terminal_insert:
            speed = min(speed, .24)
        acceleration = .009 if terminal_insert else (.010 if gentle_carry or heavy_carry or knot.phase in ("tip", "ring_center") else .018)
        if self.fast_tray and knot.phase not in ("ring_center", "tip"):
            if self.fast_tray_standing and knot.phase in ("carry", "transfer", "place"):
                speed = max(speed, .40)
                acceleration = max(acceleration, .018)
            else:
                speed = max(speed, .54)
                acceleration = max(acceleration, .042)

        # A slower transfer reduces M12 nut slip under lateral acceleration.
        if getattr(self, "slow_m12_carry", False) and knot.phase in ("carry", "transfer"):
            speed = min(speed, .16)
            acceleration = min(acceleration, .005)
        delta = limit_carry(self, self.arm.limit_delta, self.learned_washer, self.target,
                            q - self.target, self.last_delta, speed, acceleration)
        self.target += delta
        self.last_delta = delta
        if np.max(np.abs(q - self.target)) < (.004 if endpoint else cutoff):
            error = np.max(np.abs(q - np.asarray(obs["proprio"]["joint_pos"])))
            tolerance = .002 if knot.phase == "place" or (self.thin_part and knot.phase == "grasp") else .007
            if self.fast_tray and knot.phase == "place":
                settled = (error < .006) if self.fast_tray_standing else True
            elif self.fast_tray and knot.phase == "grasp":
                settled = error < (.012 if (self.fast_tray_standing or self.fast_tray_small) else .024)
            else:
                settled = error < tolerance

            time_ok = self.ticks >= knot.hold
            strict = knot.phase in ("grasp", "place", "close", "release", "ring_center")
            if self.fast_tray and ((not self.fast_tray_standing and knot.phase in ("place", "release")) or knot.phase == "release"):
                strict = False
            if not endpoint or ((settled or not strict or self.ticks >= knot.hold + 26) and time_ok):
                self.cursor += 1
                self.ticks = 0
            elif (not knot.hold and knot.phase in ("grasp", "place") and not self.fast_tray
                  and getattr(self, "singleton_source_approach", False)
                  and self.active_part is not None and self.active_part["destination"] == "tray"
                  and error < 3 * tolerance and np.max(np.abs(delta)) < .001):
                self.wait_for_settle_sample = True
        return delta, self.gripper


class DittoPolicy(Policy):
    def load(self):
        from .vision import Vision

        folder = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        self.post_donors = ()
        if release_option("RC_DITTO_WASHER_POST_DONOR") == "1":
            with (folder / "post_demos.json").open(encoding="utf-8") as file:
                data = json.load(file)
            self.post_donors = tuple(row for row in data["demonstrations"] if row["placement_verified"])
        self.m12_donors = ()
        if release_option("RC_DITTO_M12_LOCAL_DONOR") == "retry":
            with (folder / "m12_tray_demos.json").open(encoding="utf-8") as file:
                data = json.load(file)
            self.m12_donors = tuple(row for row in data["demonstrations"] if row["placement_verified"])

        with (folder / "demonstrations.json").open(encoding="utf-8") as file:
            library = json.load(file)
        if library["version"] != 1 or not library["demonstrations"]:
            raise ValueError("Expected a non-empty version 1 demonstration library")
        self.motion = Motion(library["demonstrations"],
                             pace=release_option("RC_DITTO_PACE_PROFILE", "default"),
                             nut_pace=release_option("RC_DITTO_NUT_PACE_PROFILE"))
        self.vision = Vision()
        from .bolt_bore_release import BoltBoreRelease

        self.bolt_bore_release = BoltBoreRelease()
        profile_flags = {
            "m20_bore16": "RC_DITTO_M20_BORE_LEARNED",
            "m16_post16": "RC_DITTO_M16_POST_LEARNED",
            "m16_long_post16": "RC_DITTO_M16_POST_SETTLED",
            "m20_post16": "RC_DITTO_M20_POST_LEARNED",
        }
        active_profiles = [scope for scope, flag in profile_flags.items() if release_option(flag) == "1"]
        self.scoped_washer_profiles = {}
        if active_profiles:
            with (folder / "washer_profiles.json").open(encoding="utf-8") as file:
                profiles = json.load(file)
            if profiles.get("version") != 1 or any(not profiles.get(scope) for scope in active_profiles):
                raise ValueError("Expected nonempty version 1 profiles for each enabled washer scope")
            self.scoped_washer_profiles = {scope: profiles[scope] for scope in active_profiles}
        self.episode_id = None

    def _reset(self, episode_id):
        self.episode_id = episode_id
        self.motion.start()
        self.washer_profile_used = set()
        self.m12_empty_goal = None
        self.washer_profile_evidence = None
        self.queue = None
        self.part = None
        self.claimed_goals = []
        self.recovery_goals = []
        self.tray_rebind_views = {}
        self.order_slot = 0
        self.ordered_source_retry_count = 0
        self.parked_goals = {}
        self.tray_verified = []
        self.m20_tray_opening = 0.
        self.m20_bore_opening = 0.
        self.tray_scan_goals = []
        self.tray_scanning = False
        self.tray_scan_settled = False
        self.stack_ring = None
        self.bore_checks = set()
        self.centered_rings = set()
        self.ring_center_samples = {}
        self.ring_verdict = {}
        self.stack_missing = False
        self.late_idle = None
        self.home_reseed_allowed = False
        self.home_reseeds = 0
        self.late_observing = False
        self.late_recovery_round = 0
        self.late_extra_rounds = 0
        self.tip_direction = self.tip_before = None
        self.expected_goals = 0
        self.explicit_sequence = False
        self.order_critical = False
        self.attempt = 0
        self.last_step = None
        self.view_attempts = 0
        self.verify_after = None
        self.staging_target = None
        self.staged_prior = None
        self.bolt_stage_check = None
        self.bolt_stage_images = None
        self.recovery_center = None
        self.closed_checked = False
        self.grasp_visually_checked = False
        self.source_refined = False
        self.reseat_goals = []
        self.seating = False
        self.refined = False
        self.replays = 0
        self.synthesized = 0

    def _perceive(self, obs):
        self.explicit_sequence |= bool(
            re.search(r"\b(?:and|then|first|second|before|after|through|both)\b|[;]", obs["instruction"], re.I)
        )
        proposals = list(self.vision.infer(obs))
        self.expected_goals = max(self.expected_goals, len(proposals), getattr(self.vision, "expected_goals", 0))
        simple_single_goal = (self.expected_goals == 1 and not self.explicit_sequence and not re.search(
            r"\b(?:all|two|three|multiple|several|each)\b", obs["instruction"], re.I))
        single_tray_ok = simple_single_goal or is_single_tray_instruction(self.expected_goals, obs["instruction"])
        self.motion.single_tray_flow = single_tray_ok and release_option("RC_DITTO_SINGLE_TRAY_FLOW") == "1"
        self.motion.single_nut_tray_flow = single_tray_ok and release_option("RC_DITTO_SINGLE_NUT_TRAY_FLOW") == "1"
        self.motion.single_nut_pocket_flow = simple_single_goal and release_option("RC_DITTO_SINGLE_NUT_POCKET_FLOW") == "1"
        self.order_critical = self.expected_goals > 1 and bool(
            re.search(r"\b(?:then|first|before|after|through)\b", obs["instruction"].lower()))
        if release_option("RC_DITTO_STACK_VERIFY") == "1":
            known_bolt = next((part for part in self.recovery_goals if part.get("support") == "washer"), None)
            if known_bolt is not None:
                anchor = np.asarray(known_bolt["target"][:2])
                known_washer = next((p for p in self.recovery_goals if p["kind"] == "washer"
                                     and p["destination"] == "hole"
                                     and displacement(np.asarray(p["target"][:2]), anchor) < .012), None)
                stable = []
                for part in proposals:
                    if displacement(np.asarray(part["target"][:2]), anchor) < .012:
                        if part["kind"] == "bolt" and self._same_skill(part, known_bolt):
                            part = dict(part, support="washer", target=known_bolt["target"])
                        if part["kind"] == "washer" and known_washer is not None and part["size"] != known_washer["size"]:
                            continue
                    stable.append(part)
                proposals = stable
        for index, part in enumerate(proposals):
            if part.get("support") != "washer":
                continue
            for source_index in range(index + 1, len(proposals)):
                washer = proposals[source_index]
                if (washer["kind"] == "washer" and washer["destination"] == "hole" and
                        displacement(np.asarray(washer["target"][:2]), np.asarray(part["target"][:2])) < .01):
                    proposals.insert(index, proposals.pop(source_index))
                    break
        if obs["step"] == 0:
            self.motion.fixture_speed_pair = matching_pair(self, proposals, obs)
        ordinary_tray = not re.search(
            r"\b(?:both|two|three|all|each|stand|standing|upright|left|right|front|rear|center|centre|slot|then|before|after)\b",
            obs["instruction"], re.I)
        self.motion.flat_tray_analytic = self.expected_goals == 1 and (
            obs.get("task_id") == "bolt_to_tray" or ordinary_tray)
        remember_goals(self, proposals)
        if release_option("RC_DITTO_TRAY_SOURCE_REBIND") == "1":
            remember_tray_views(self, obs, proposals)
        return proposals

    @staticmethod
    def _same_skill(left, right):
        return (left["kind"], left["size"], left["destination"]) == (
            right["kind"], right["size"], right["destination"])

    @staticmethod
    def _association_cost(left, right):
        source = displacement(np.asarray(left["source"]), np.asarray(right["source"]))
        target = displacement(np.asarray(left["target"]), np.asarray(right["target"]))
        return source + 2 * target

    @classmethod
    def _same_goal(cls, left, right):
        if not cls._same_skill(left, right):
            return False
        return displacement(np.asarray(left["target"]), np.asarray(right["target"])) < .024

    def _mark_placed(self, part):
        bound = self.order_critical and getattr(self.vision, "order_count", 0)
        if not bound or not any(self._same_goal(part, other) for other, *_ in self.motion.obstacles):
            self.motion.mark_placed(part)
        if bound and part.get("order_slot") == self.order_slot:
            self.order_slot += 1

    def _bind_queue(self):
        if not (self.order_critical and getattr(self.vision, "order_count", 0)):
            return
        eligible = []
        for part in self.queue:
            slot = part.get("order_slot")
            if slot == self.order_slot:
                eligible.append(part)
            elif slot is not None and slot > self.order_slot:
                self.parked_goals[slot] = part
        parked = self.parked_goals.pop(self.order_slot, None)
        if parked is not None and not eligible:
            eligible.append(parked)
        self.queue = eligible

    def _remember_new_goals(self, observed, active):
        known = [*self.claimed_goals, *(self.queue or [])]
        if active is not None:
            known.append(active)
        for proposal in observed:
            if len(known) >= self.expected_goals or proposal.get("vision_error", 0.) > 1.:
                continue
            if any(self._same_goal(proposal, other) for other in known):
                continue
            self.queue.append(proposal)
            known.append(proposal)

    def _refresh_queue(self, observed, obs):
        available = list(observed)
        for index, planned in enumerate(self.queue or []):
            matching = [p for p in available if self._same_goal(p, planned)]
            if not matching:
                continue
            match = min(matching, key=lambda p: self._association_cost(p, planned))
            if (release_option("RC_DITTO_M20_BORE_VERIFIED") == "1" and planned["kind"] == "bolt"
                    and planned["size"] == 16 and planned.get("support") == "washer"
                    and displacement(np.asarray(match["source"]), np.asarray(planned["source"])) > .028):
                continue
            if (planned["kind"] == "bolt" and planned["size"] == 16 and planned["destination"] == "hole"
                    and planned["axis"][2] < .20 and match["axis"][2] < .20
                    and np.asarray(planned["axis"]) @ np.asarray(match["axis"]) < -.80
                    and .012 < displacement(np.asarray(match["source"]), np.asarray(planned["source"])) < .045):
                from .bolt_source_continuity import remains_at_source

                if remains_at_source(self.vision, obs, planned):
                    available.remove(match)
                    continue
            if self._association_cost(match, planned) < .085:
                available.remove(match)
                self.queue[index] = match
        return available

    def _stage_bolt(self, part):
        """Lay an upright bolt on its side in an open patch for a second grasp."""
        if part["axis"][2] > .96 and self._tip_upright(part):
            return True
        origin = np.asarray(part["source"])
        yaw = float(part.get("fixture_yaw", -math.pi / 2))
        outward = along(yaw)
        sideways = along(yaw + math.pi / 2)
        _, _, flats = bolt_dimensions(int(part["size"]))
        shifts = (outward * .12, outward * .06 + sideways * .09,
                  outward * .06 - sideways * .09, -outward * .12) if part["axis"][2] < .95 else (
                      -outward * .12, outward * .08, outward * .04 + sideways * .09, outward * .04 - sideways * .09)
        for shift in shifts:
            target = origin + shift
            if not .35 < target[0] < .88 or not -.46 < target[1] < .39:
                continue
            if any(displacement(np.asarray(other["source"])[:2], target[:2]) < .08 for other in self.queue or ()):
                continue
            target[2] = TABLE + flats / 2
            source_axis = np.asarray(part["axis"])
            axis = sideways if source_axis @ sideways >= 0. else -sideways
            staging = dict(part, target=target.tolist(), target_axis=axis.tolist(), destination="stage")
            if self.motion.prepare(staging, self.attempt):
                self.staging_target = target
                self.bolt_stage_check = (None, None)
                length, _, flats = bolt_dimensions(int(part["size"]))
                radius_deflection = (flats - int(part["size"]) * .001) / 2.
                laid_axis = unit(axis - UP * (radius_deflection / length))
                laid_pos = target.copy()
                laid_pos[2] = TABLE + .25 * (flats + int(part["size"]) * .001)
                model_y = unit(np.cross(UP, laid_axis))
                model_x = -laid_axis
                model_z = np.cross(model_x, model_y)
                prediction = np.column_stack((model_x, model_y, model_z))
                self.staged_prior = dict(part, source=laid_pos.tolist(), axis=laid_axis.tolist(),
                                         source_rotation=prediction.tolist(), source_pose="flat",
                                         yaw=math.atan2(model_x[1], model_x[0]))
                return True
        if part["axis"][2] > .95:
            return self._tip_upright(part)
        return False

    def _stage_nut(self, part):
        """Set an edge-standing nut flat before the precise pocket placement."""
        origin = np.asarray(part["source"])
        yaw = float(part.get("fixture_yaw", -math.pi / 2))
        outward = along(yaw)
        sideways = along(yaw + math.pi / 2)
        _, thickness = nut_dimensions(int(part["size"]))
        toward = unit(np.array([.66, -.33, origin[2]]) - origin)
        shifts = (toward * .11, outward * .06 + sideways * .085, outward * .06 - sideways * .085)
        for shift in shifts:
            target = origin + shift
            if not .38 < target[0] < .88 or not -.47 < target[1] < -.23:
                continue
            if any(displacement(np.asarray(other["source"])[:2], target[:2]) < .09 for other in self.queue or ()):
                continue
            target[2] = TABLE + thickness / 2.
            staging = dict(part, target=target.tolist(), target_axis=UP.tolist(), target_rotation=np.eye(3).tolist(),
                           target_yaw=0., destination="stage")
            if self.motion.prepare(staging, self.attempt):
                self.staging_target = target
                return True
        return False

    def _tip_upright(self, part):
        """Use a slow closed-pad sweep to lay a bolt that side grasps cannot reach."""
        source = np.asarray(part["source"])
        length, head, _ = bolt_dimensions(int(part["size"]))
        top = source[2] + .5 * (length + head)
        away_from_fixture = along(float(part.get("fixture_yaw", -math.pi / 2)))
        inward = unit(np.array([.66, -.32, source[2]]) - source)
        directions = (inward, away_from_fixture, along(0.), along(math.pi), -away_from_fixture)
        for direction in directions:
            if np.linalg.norm(direction) < .3:
                continue
            before = source - .044 * direction
            after = source + (.033 + .26 * (length + head)) * direction
            if not .34 < after[0] < .93 or not -.53 < after[1] < .43:
                continue
            if not .30 < before[0] < .95 or not -.59 < before[1] < .43:
                continue
            before[2] = after[2] = top + .129
            rot = frame(-UP, direction)
            high = before + np.array([0., 0., .060])
            raise_up = after + np.array([0., 0., .080])
            for symmetry in (np.eye(3), np.diag([-1., -1., 1.])):
                r = rot @ symmetry
                plan = self.motion.compile([
                    Waypoint("approach", high, r, 0.),
                    Waypoint("tip", before, r, 0.),
                    Waypoint("tip", after, r, 0., 8),
                    Waypoint("withdraw", raise_up, r, 0.),
                    Waypoint("release", raise_up, r, 1., 6),
                    Waypoint("withdraw", raise_up, r, 1.),
                ])
                if plan:
                    self.motion.plan = plan
                    self.motion.cursor = 0
                    self.motion.ticks = 0
                    self.motion.reference_kind = "analytical"
                    self.tip_direction = direction
                    self.tip_before = None
                    self.staging_target = source + direction * .028
                    return True
        return False

    def _begin(self, part, allow_staging=True):
        # Compound moves use the earlier planner outside the tested singleton guard.
        self.motion.singleton_source_approach = self.expected_goals == 1 and not self.explicit_sequence
        self.m20_tray_opening = 0.
        self.m20_bore_opening = 0.
        self.motion.learned_washer = None
        check_pad_sweep = ranked_m12(part) and release_option("RC_DITTO_M12_PAD_SWEEP") == "1"
        if self.attempt == 0:
            self.washer_profile_used.clear()
            self.washer_profile_evidence = None
        if part["kind"] == "washer" and part["size"] == 20 and part["destination"] == "hole" and (
                release_option("RC_DITTO_STACK_CLAMP") == "1"):
            anchor = np.asarray(part["target"][:2])
            if any(other.get("support") == "washer" and
                   displacement(np.asarray(other["target"][:2]), anchor) < .012
                   for other in self.recovery_goals):
                part = dict(part, stack_washer=True)
        peripheral_large = (int(part["size"]) >= 24 and
                            (part["source"][1] < -.47 or part["source"][1] > .36))
        can_stage = (allow_staging and part["kind"] == "bolt" and part["destination"] == "hole"
                     and (part["axis"][2] > .75 or peripheral_large) and self.staging_target is None)
        prefer_stage = can_stage and (part["axis"][2] > .96 or part["size"] >= 30 or
                                     (part["size"] >= 24 and part["axis"][2] > .75))
        edge_nut = (allow_staging and part["kind"] == "nut" and part["destination"] == "pocket" and
                    int(part["size"]) == 24 and abs(part["axis"][2]) < .35)
        prepared = self._stage_bolt(part) if prefer_stage else False
        if not prepared and self.m12_donors and ranked_m12(part):
            use_donor = (self.expected_goals > 1 and self.attempt == 1 and self.m12_empty_goal is not None
                         and self._same_goal(part, self.m12_empty_goal))
            self.m12_empty_goal = None
            if use_donor:
                prepared = prepare_m12_donor(self.motion, part, self.m12_donors)
        if not prepared and ranked_m12(part):
            wide = release_option("RC_DITTO_M12_WIDE")
            if wide in ("forward", "reverse"):
                compound_retry = (release_option("RC_DITTO_M12_COMPOUND_269") == "retry"
                                  and self.expected_goals > 1 and not self.order_critical)
                prepared = prepare_wide(self.motion, part, self.attempt, reverse=wide == "reverse",
                                        compound_retry=compound_retry)
            elif release_option("RC_DITTO_M12_RANKED") == "1":
                prepared = prepare_ranked(self.motion, part, self.attempt)
        if not prepared and release_option('RC_DITTO_M16_TRAY_LEARNED') == '1':
            prepared = prepare_m16_tray(self.motion, part, self.attempt)
        pickup_retry = self.washer_profile_evidence and self.washer_profile_evidence.get("branch") == "pickup"
        if (not prepared and self.post_donors and self.attempt == 1 and pickup_retry
                and self.expected_goals == 1 and not self.explicit_sequence and washer_matches(part, 20, "bolt", 16)):
            prepared = prepare_post_donor(self.motion, part, self.post_donors)
        if not prepared and self.scoped_washer_profiles:
            profiles = self._washer_profiles(part)
            minimize_drop = (release_option("RC_DITTO_M20_BORE_VERIFIED") == "1"
                             and washer_matches(part, 20, "hole", 16))
            if minimize_drop:
                profiles = landing_profiles(profiles)
            learned_long = (self.scoped_washer_profiles.get("m16_long_post16", ())
                            if self.expected_goals == 1 and not self.explicit_sequence
                            and washer_matches(part, 16, "bolt", 16)
                            and np.linalg.norm(np.asarray(part["source"][:2]) - part["target"][:2]) >= .40
                            else ())
            original_profiles = profiles
            if learned_long:
                profiles = (*learned_long, *profiles[:3])
            quicker_post = (
                release_option("RC_DITTO_WASHER_SHORT_CARRY") == "1"
                and washer_matches(part, 16, "bolt", 16)
                and np.linalg.norm(np.asarray(part["source"][:2]) - part["target"][:2]) >= .40
            )
            if quicker_post:
                profiles = tuple(dict(option, parameters=dict(
                    option["parameters"], carry_speed=.39, short_loaded_time=True))
                    for option in profiles)
            prepared = prepare_scoped_washer(self.motion, part, self.attempt, profiles,
                                             self.washer_profile_used, self.washer_profile_evidence)
            if not prepared and learned_long:
                prepared = prepare_scoped_washer(self.motion, part, self.attempt, original_profiles,
                                                 self.washer_profile_used, self.washer_profile_evidence)
            if prepared and minimize_drop:
                release_lead(self.motion, part)
        if not prepared and self.attempt > 0 and self._m20_tray_recovery(part):
            prepared = prepare_deck(self.motion, part)
        if not prepared:
            prepared = self.motion.prepare(part, self.attempt)
            if prepared:
                prepare_m16_washer(self.motion, part)
                prepare_m20_retry(self.motion, part, self.attempt)
        if not prepared and release_option("RC_DITTO_FAR_SIDE_PLAN") == "1":
            prepared = self._prepare_far_side(part) or self._rebranch_far_side(part)
        if not prepared and release_option("RC_DITTO_TRAY_EMPTY_REBRANCH") == "1":
            prepared = rebranch_tray_bolt(self, part)
        if not prepared and edge_nut:
            prepared = self._stage_nut(part)
        if not prepared and can_stage and not prefer_stage:
            prepared = self._stage_bolt(part)
        if not prepared and self.attempt == 0:
            prepared = self._prepare_standing_tray(part)
        if not prepared and allow_staging:
            prepared = rebranch_matching_fixture_second(self, part)
        if not prepared and self.home_reseed_allowed and self.home_reseeds < 2:
            from .home_reseed import prepare as prepare_home_reseed

            self.home_reseeds += 1
            prepared = prepare_home_reseed(self, part)
        if prepared and check_pad_sweep and not clear_pad_sweep(self.motion, part):
            wide = release_option("RC_DITTO_M12_WIDE")
            alternatives = (wide == "reverse", wide != "reverse")
            for reverse in alternatives:
                prepared = prepare_wide(self.motion, part, self.attempt, reverse=reverse)
                if prepared and clear_pad_sweep(self.motion, part):
                    break
            else:
                self.motion.plan = []
                self.motion.cursor = self.motion.ticks = 0
                prepared = False
        if prepared:
            if (not self.motion.learned_washer and self.attempt > 0 and
                    self.motion.reference_kind == "analytical" and
                    part["kind"] == "washer" and int(part["size"]) == 20 and part["destination"] == "tray"):
                for _, knot, _ in self.motion.plan:
                    if knot.phase in ("close", "lift", "carry", "transfer", "place"):
                        knot.gripper = .24
            if not any(self._same_goal(part, previous) for previous in self.claimed_goals):
                self.claimed_goals.append(part)
            self.verify_after = None
            self.closed_checked = False
            self.grasp_visually_checked = False
            self.seating = False
            self.source_refined = False
            self.recovery_center = None
            self.refined = False
            self.motion.released = False
            self.replays += self.motion.reference_kind.startswith("recorded")
            print(f"[ditto] {part['kind']} M{part['size']} {part['destination']}: {self.motion.reference_kind}"
                  + (" staging" if self.staging_target is not None else " motion"), flush=True)
            self.synthesized += self.motion.reference_kind == "analytical"
        return prepared

    def _prepare_standing_tray(self, part):
        if (part["kind"] != "bolt" or part["destination"] != "tray"
                or part["target_axis"][2] < .85 or abs(part["axis"][2]) >= .25):
            return False
        motion = self.motion
        motion.active_part = part
        _, rotation = motion.arm.pose(motion.target)
        long_axis = part["fixture_yaw"] + math.pi / 2
        peripheral = abs(part["source"][1]) > .46
        if peripheral:
            options = ((-.60, .55), (-.35, .45), (-.60, .8), (.40, .5))
        else:
            options = ((-.30, 0.), (.30, 0.), (-.60, 0.), (.60, 0.))
        for lead, pull in options:
            alternate = dict(part, _standing_lead=lead, _far_side_pull=pull)
            for heading in (long_axis, long_axis + math.pi):
                path = references(alternate, heading, 0)
                mirrored = [Waypoint(k.phase, k.position, k.rotation @ np.diag([-1., -1., 1.]),
                                     k.gripper, k.hold) for k in path]
                for knots in sorted((path, mirrored), key=lambda w: np.linalg.norm(
                        rotation_error(w[0].rotation, rotation))):
                    plan = motion.compile(knots)
                    if plan:
                        motion.plan, motion.cursor, motion.ticks = plan, 0, 0
                        motion.reference_kind = "analytical"
                        return True
        return False

    def _prepare_far_side(self, part, pull=0.):
        if self.expected_goals < 2 or not abs(float(part["source"][1])) > .47:
            return False
        if part["kind"] != "nut" or abs(part["axis"][2]) >= .35:
            return False
        profiles = (.42, .26, .91, .12)
        _, current_rotation = self.motion.arm.pose(self.motion.target)
        angle = math.atan2(part["target"][1], part["target"][0])
        for profile in profiles:
            alternate = dict(part, _far_side_grip=profile, _far_side_pull=pull)
            for heading in (angle, angle - 1.20, angle + 1.20, angle + math.pi):
                waypoints = references(alternate, heading, self.attempt % 4)
                mirrored = [Waypoint(k.phase, k.position, k.rotation @ np.diag([-1., -1., 1.]),
                                     k.gripper, k.hold) for k in waypoints]
                for candidate in sorted((waypoints, mirrored), key=lambda knots: np.linalg.norm(
                        rotation_error(knots[0].rotation, current_rotation))):
                    plan = self.motion.compile(candidate)
                    if plan:
                        self.motion.plan = plan
                        self.motion.cursor = self.motion.ticks = 0
                        self.motion.reference_kind = "analytical"
                        print(f"[ditto] peripheral {part['kind']} M{part['size']} grip {profile}", flush=True)
                        return True
        return False

    def _rebranch_far_side(self, part):
        if self.expected_goals < 2 or abs(float(part["source"][1])) <= .47:
            return False
        edge_nut = part["kind"] == "nut" and abs(part["axis"][2]) < .35
        upright_tray = (part["kind"] == "bolt" and part["destination"] == "tray"
                        and part["target_axis"][2] > .85 and abs(part["axis"][2]) < .25)
        if not (edge_nut or upright_tray):
            return False
        motion = self.motion
        start = motion.target
        position, orientation = motion.arm.pose(start)
        if position[2] > .12:
            return False
        neutral = np.array([.52, np.clip(part["source"][1] * .4, -.19, .19), .23])
        bridges = []
        for bearing in (0., math.pi / 2, -math.pi / 2):
            vertical = frame(-UP, along(bearing))
            active = motion.active_part
            motion.active_part = None
            bridge = motion.compile([Waypoint("transit", position, orientation, 1.),
                                     Waypoint("transit", neutral, vertical, 1., 4)])
            motion.active_part = active
            if bridge:
                bridges.append(bridge)

        for use_staging in ((False, True) if upright_tray and self.attempt == 0 else (False,)):
            for bridge in bridges:
                motion.target = bridge[-1][0]
                try:
                    if use_staging:
                        ready = self._stage_peripheral_bolt(part)
                    else:
                        ready = motion.prepare(part, self.attempt)
                        if not ready and upright_tray:
                            ready = motion.prepare(part, 3)
                        if not ready and edge_nut:
                            ready = (self._prepare_far_side(part) or self._prepare_far_side(part, .45)
                                     or self._prepare_far_side(part, .75))
                finally:
                    motion.target = start
                if ready:
                    motion.plan = bridge + motion.plan
                    motion.cursor = motion.ticks = 0
                    return True
        return False

    def _stage_peripheral_bolt(self, part):
        source = np.asarray(part["source"])
        axis = np.asarray(part["axis"])
        length, _, flats = bolt_dimensions(int(part["size"]))
        direction = np.array([math.copysign(1., axis[0] or 1.), 0., 0.])
        _, current_rotation = self.motion.arm.pose(self.motion.target)
        for inset in (.18, .22):
            target = source.copy()
            target[1] -= math.copysign(inset, source[1])
            target[2] = TABLE + (flats + .001 * int(part["size"])) * .25
            if any(displacement(target[:2], np.asarray(other["source"])[:2]) < .11 for other in self.queue):
                continue
            staged = dict(part, target=target.tolist(), target_axis=direction.tolist(), destination="stage")
            for pull in (.45, .65, .85):
                shifted = dict(staged, _far_side_pull=pull)
                self.motion.active_part = shifted
                waypoints = references(shifted, math.atan2(direction[1], direction[0]), 0)
                mirrored = [Waypoint(k.phase, k.position, k.rotation @ np.diag([-1., -1., 1.]),
                                     k.gripper, k.hold) for k in waypoints]
                for candidate in sorted((waypoints, mirrored), key=lambda knots: np.linalg.norm(
                        rotation_error(knots[0].rotation, current_rotation))):
                    plan = self.motion.compile(candidate)
                    if not plan:
                        continue
                    self.motion.plan = plan
                    self.motion.reference_kind = "analytical"
                    self.motion.cursor = self.motion.ticks = 0
                    self.staging_target = target
                    lay_axis = unit(direction - UP * (.5 * (flats - int(part["size"]) * .001) / length))
                    model_x = -lay_axis
                    model_y = unit(np.cross(UP, lay_axis))
                    model_z = np.cross(model_x, model_y)
                    rotation = np.column_stack((model_x, model_y, model_z))
                    self.staged_prior = dict(part, source=target.tolist(), axis=lay_axis.tolist(),
                                             source_rotation=rotation.tolist(), source_pose="flat")
                    return True
        return False

    def _m20_tray_recovery(self, part):
        return (release_option("RC_DITTO_M20_TRAY_RECOVERY") == "1"
                and self.expected_goals == 1 and not self.explicit_sequence and part is not None
                and (part["kind"], part["size"], part["destination"]) == ("washer", 20, "tray"))

    def _washer_profiles(self, part):
        if self.scoped_washer_profiles:
            if washer_matches(part, 20, "hole", 16):
                return self.scoped_washer_profiles.get("m20_bore16", ())
            if washer_matches(part, 16, "bolt", 16):
                return self.scoped_washer_profiles.get("m16_post16", ())
            if (self.expected_goals == 1 and not self.explicit_sequence and
                    washer_matches(part, 20, "bolt", 16)):
                return self.scoped_washer_profiles.get("m20_post16", ())
        return ()

    def _retry(self, obs):
        if (self.expected_goals > 1 and self.attempt == 0 and ranked_m12(self.part)
                and release_option("RC_DITTO_M12_LOCAL_DONOR") == "retry"):
            self.m12_empty_goal = self.part

        if self._washer_profiles(self.part):
            self.washer_profile_evidence = grip_evidence(self.vision, self.motion, self.part, obs, "retry")
        wide = release_option("RC_DITTO_M12_WIDE")
        if self.attempt == 0 and wide in ("forward", "reverse") and ranked_m12(self.part):
            self.part = refresh_source(self.vision, obs, self.part)
        self.attempt += 1
        if self.attempt >= 3:
            self.motion.cursor = len(self.motion.plan)
            self.part = None
            return
        if self.attempt == 2:
            observed = self._refresh_queue(self._perceive(obs), obs)
            matches = [p for p in observed if self._same_goal(p, self.part) and
                       displacement(np.asarray(p["source"]), np.asarray(self.part["source"])) < .085]
            if matches:
                self.part = min(matches, key=lambda p: self._association_cost(p, self.part))
        self.staging_target = None
        self.staged_prior = None
        self.bolt_stage_check = None
        self.bolt_stage_images = None
        if not self._begin(self.part, allow_staging=self.attempt == 1):
            self.motion.cursor = len(self.motion.plan)
            self.part = None

    def _pending(self):
        if self.motion.cursor >= len(self.motion.plan):
            return "", False
        _, knot, endpoint = self.motion.plan[self.motion.cursor]
        return knot.phase, endpoint

    def _refine_source(self, obs):
        self.source_refined = True
        if self.staging_target is not None or not hasattr(self.vision, "refine_source"):
            return

        refine_part = self.part
        if (release_option("RC_DITTO_M20_NUT_AXIS_GUARDED") == "1" and self.attempt > 0
                and self.part["kind"] == "nut" and int(self.part["size"]) == 20
                and self.part["destination"] == "pocket"):
            refine_part = dict(refine_part, _m20_axis_refine_retry=True)
        fit = self.vision.refine_source(obs, refine_part)
        if fit is not None:
            fit.pop("_m20_axis_refine_retry", None)

        if fit is None:
            return
        if not self._same_goal(fit, self.part):
            return
        offset = displacement(np.asarray(fit["source"]), np.asarray(self.part["source"]))
        if offset > .018:
            return
        previous = self.motion.plan, self.motion.cursor, self.motion.ticks, self.motion.reference_kind
        if self.motion.prepare(fit, self.attempt, at_pregrasp=True):
            self.part = fit
        else:
            self.motion.plan, self.motion.cursor, self.motion.ticks, self.motion.reference_kind = previous

    def _refine(self, obs):
        self.refined = True
        if self.staging_target is not None or self.part["destination"] == "tray":
            return
        predicted = self.motion.held_prediction(self.part, obs)
        if predicted is None:
            return
        wrist = getattr(self.vision, "refine_held_wrist", None)
        if (release_option("RC_DITTO_REFINE_WRIST_HELD") == "1" and wrist is not None and
                self.part["kind"] in ("nut", "washer")):
            measured = wrist(obs, self.part, *predicted)
            if measured is not None:
                if displacement(np.asarray(predicted[0])[:2], np.asarray(measured[0])[:2]) > .0015:
                    self.motion.align_held(self.part, obs, predicted, measured, gain=.78)
                return
        if release_option("RC_DITTO_REFINE_HELD") == "1" and hasattr(self.vision, "refine_held"):
            measured = self.vision.refine_held(obs, self.part, *predicted)
            if measured is not None:
                self.motion.align_held(self.part, obs, predicted, measured, gain=.45)

    def _reseat_nut(self, part, raised=False):
        """Grip the exposed nut above its pocket and let the flats settle."""
        centre = np.asarray(part["target"], dtype=float).copy()
        centre[2] = -.072 + .1377 + (.011 if raised else .003)
        high = centre + np.array([0., 0., .060])
        lift = centre + np.array([0., 0., .026])
        place = centre + np.array([0., 0., .006])
        _, current = self.motion.arm.pose(self.motion.target)
        angles = [float(part["target_yaw"]) + index * math.pi / 3 for index in range(6)]
        rotations = [frame(-UP, along(yaw)) for yaw in angles]
        rotations.sort(key=lambda rotation: np.linalg.norm(rotation_error(rotation, current)))
        for rotation in rotations[:4]:
            if raised:
                pick_rotation = axis_rotation(UP, math.pi / 6.) @ rotation
                lift_and_turn = [Waypoint("lift", lift, pick_rotation, 0.),
                                 Waypoint("lift", lift, rotation, 0., 3)]
            else:
                pick_rotation = rotation
                lift_and_turn = [Waypoint("lift", lift, rotation, 0.)]
            plan = self.motion.compile([
                Waypoint("approach", high, pick_rotation, .50),
                Waypoint("grasp", centre, pick_rotation, .50),
                Waypoint("close", centre, pick_rotation, 0., 10),
                *lift_and_turn,
                Waypoint("place", place, rotation, 0.),
                Waypoint("release", place, rotation, 1., 8),
                Waypoint("withdraw", high, rotation, 1.),
            ])
            if plan is not None:
                self.motion.plan = plan
                self.motion.cursor = 0
                self.motion.ticks = 0
                self.motion.precise_release = False
                self.motion.release_aperture = None
                self.motion.released = False
                self.part = part
                self.seating = True
                self.reseat_goals.append(part)
                return True
        return False

    def _verify_bore_seat(self, obs, part):
        if not washer_matches(part, 20, "hole", 16) or obs["step"] > 720 or self.staging_target is not None:
            return False
        seat = tuple(np.round(part["target"][:2], 3))
        fit = measure_seat(self.vision, obs, part)
        if seat in self.centered_rings and self.seating and self.motion.released:
            visible = fit is not None and len(fit["confidence"]) == 3 and fit["confidence"][2] > .75
            if not visible and seat not in self.ring_verdict:
                self.ring_verdict[seat] = None
                self.verify_after = obs["step"] + 12
                return True
            if visible:
                self.ring_verdict[seat] = bool(
                    fit["offset"] <= .004 and fit["raised"] <= .002 and not fit["tilted"])
        if fit is None:
            return False
        high_confidence = len(fit["confidence"]) == 3 and fit["confidence"][2] > .70
        suspect = fit["offset"] > .0065 or (fit["raised"] > .003 and fit["tilted"])
        if high_confidence and self.motion.released and self.attempt < 2:
            suspect |= fit["offset"] > .0048 or fit["raised"] > .003
        if not suspect:
            return False
        tag = (*np.round(part["target"][:2], 3), self.attempt)
        if tag not in self.bore_checks:
            self.bore_checks.add(tag)
            if high_confidence and not fit["tilted"] and fit["raised"] <= .0025:
                self.ring_center_samples[tag] = np.asarray(fit["center"]).copy()
            self.verify_after = obs["step"] + 18
            return True
        prior_center = self.ring_center_samples.get(tag)
        if (release_option("RC_DITTO_RING_CENTER") == "1" and seat not in self.centered_rings
                and prior_center is not None and np.linalg.norm(fit["center"][:2] - prior_center[:2]) <= .002
                and self.recovery_center is None and self.motion.released
                and prepare_ring_center(self.motion, part, fit)):
            self.centered_rings.add(seat)
            self.verify_after = None
            self.seating = True
            return True
        if self.attempt >= 2:
            return False
        candidate = retry_proposal(part, fit)
        if candidate is None:
            return False
        previous_attempt = self.attempt
        self.part = candidate
        self.attempt += 1
        if self._begin(candidate, allow_staging=False):
            return True
        self.attempt, self.part = previous_attempt, part
        return False

    def _regrasp_raised_pocket(self, obs, old):
        fit = self.vision.recover(obs, old)
        if fit is None or fit["source_pose"] != "flat" or fit["vision_error"] > -1.:
            return False
        offset = np.asarray(fit["source"]) - np.asarray(old["target"])
        if np.linalg.norm(offset[:2]) > .014 or not .0018 < offset[2] < .012:
            return False
        previous_attempt = self.attempt
        self.part = fit
        self.attempt = 3
        if self._begin(fit, allow_staging=False):
            self.reseat_goals.append(old)
            return True
        self.part = None
        self.attempt = previous_attempt
        return False

    def _try_m24_proud_reseat(self, obs, part):
        edge_first = self.attempt == 0 and part and abs(part["axis"][2]) < .35
        if (not part or (part["kind"], part["size"], part["destination"]) != ("nut", 24, "pocket")
                or int(part.get("target_size", part["size"])) != 24
                or not self.motion.released or self.seating or self.staging_target is not None
                or self.recovery_center is not None or (self.attempt < 1 and not edge_first)
                or obs["step"] > 795 or any(self._same_goal(part, goal) for goal in self.reseat_goals)):
            return False
        from .m24_height_stereo import probe
        observed = probe(self.vision, obs, part)
        if observed is None:
            return False
        joint, views = observed["joint"], observed["views"]
        centre = np.asarray(joint["xyz_mm"])
        if (np.linalg.norm(centre[:2]) > 2.5 or not 4. <= centre[2] <= 8.
                or not 25 <= joint["yaw_deg"] <= 35 or joint["raised_margin"] < .10):
            return False
        if edge_first:
            if fixture_seat_size(part) != 24 or joint["score"] < .38 or not any(
                    v["score"] >= .46 and 4. <= v["xyz_mm"][2] <= 8.
                    and 25 <= v["yaw_deg"] <= 35 for v in views):
                return False
        elif (joint["score"] < .43 or any(v["score"] < .39 or v["raised_margin"] < .025
                or not 4. <= v["xyz_mm"][2] <= 8. for v in views)
                or abs(views[0]["xyz_mm"][2] - views[1]["xyz_mm"][2]) > 2.1):
            return False
        if self._reseat_nut(part, raised=True):
            self.m24_proud_reseat = observed
            self.verify_after = None
            return True
        return False

    def _verify_previous(self, obs):
        old = self.part
        if self._try_m24_proud_reseat(obs, old):
            return
        if (release_option("RC_DITTO_M20_BORE_VERIFIED") == "1"
                and self._verify_bore_seat(obs, old)):
            return
        staged = self.staging_target is not None
        lost = self.recovery_center is not None
        staged_fit = None
        if staged and not lost and self.bolt_stage_check is not None:
            deadline, previous = self.bolt_stage_check
            if deadline is not None or self.vision.staged_bolt_moving(obs, self.bolt_stage_images, self.staging_target):
                self.bolt_stage_images = None
                if deadline is None:
                    deadline = obs["step"] + 24
                staged_fit = self.vision.refine_staged_bolt(obs, old, self.staging_target)
                agreed = (previous is not None and staged_fit is not None
                          and displacement(np.asarray(previous["source"]), np.asarray(staged_fit["source"])) <= .004
                          and np.asarray(previous["axis"]) @ np.asarray(staged_fit["axis"]) >= .985)
                if not agreed and obs["step"] < deadline:
                    self.bolt_stage_check = (deadline, staged_fit)
                    self.verify_after = min(obs["step"] + 8, deadline)
                    return
        search = self.recovery_center if lost else (self.staging_target if staged else np.asarray(old["source"]))
        self.verify_after = None
        previous_stage_prior = self.staged_prior
        tipped = self.tip_direction
        tip_before = self.tip_before
        self.tip_direction = self.tip_before = None
        self.staging_target = None
        self.staged_prior = None
        self.bolt_stage_check = None
        self.bolt_stage_images = None
        self.part = None
        self.seating = False
        status = None
        seat = tuple(np.round(old["target"][:2], 3))
        ring_verdict = self.ring_verdict.pop(seat, None)
        order_binding = self.order_critical and getattr(self.vision, "order_count", 0)
        revalidate_loss = (self.order_critical and getattr(self.vision, "ordered_tray_washer", False)
                           and old["kind"] == "washer" and old["destination"] == "tray")
        if ring_verdict is not None:
            status = ring_verdict
        elif not staged and (not lost or revalidate_loss) and hasattr(self.vision, "placement_status"):
            status = self.vision.placement_status(obs, old)
        extra_tray_check = (release_option("RC_DITTO_TRAY_PROVE_PREDECESSOR") == "1"
                            and not staged and old["kind"] == "washer" and old["size"] in (16,20,33)
                            and (lost or self.motion.released) and is_tray_sequence(self, obs, old))
        if (revalidate_loss and lost or extra_tray_check) and status is not True:
            contained = self.vision.tray_contains_washer(obs, old, self.tray_verified)
            if contained is None and self.tray_scanning:
                contained = detect_washer_in_tray(obs, self.vision.fixture, old, self.tray_verified)
            if contained is not None:
                self.tray_verified.append(contained)
                status = True
            elif (self.tray_scanning and not self.tray_scan_settled
                  and release_option("RC_DITTO_ORDER_TRAY_SETTLE") == "1"):
                self.tray_scan_settled = True
                self.part = old
                self.verify_after = obs["step"] + 24
                return
            elif (release_option("RC_DITTO_ORDER_TRAY_SCAN") == "1" and not self.tray_scanning
                  and obs["step"] < 690 and self.vision.fixture is not None
                  and not any(self._same_goal(old, goal) for goal in self.tray_scan_goals)
                  and prepare_tray_scan(self.motion, self.vision.fixture)):
                self.tray_scan_goals.append(old)
                self.tray_scanning = True
                self.tray_scan_settled = False
                self.part = old
                return
        self.tray_scanning = False
        fitted_retry = staged_fit
        checking_stack = (release_option("RC_DITTO_STACK_VERIFY") == "1" and old["kind"] == "washer"
                          and old["size"] in (20, 33) and old["destination"] == "hole"
                          and any(p.get("support") == "washer" and displacement(
                              np.asarray(p["target"][:2]), np.asarray(old["target"][:2])) < .012
                              for p in self.recovery_goals))
        if checking_stack:
            fit = measure_ring(self.vision, obs, old)
            target = np.asarray(old["target"], dtype=float)
            if fit is not None:
                estimate, _ = fit
                offset = displacement(estimate[:2], target[:2])
                if .011 < offset < .023:
                    self.stack_ring = None
                    self.stack_missing = True
                    status = False
                    source = np.r_[estimate[:2], target[2]]
                    fitted_retry = dict(old, source=source.tolist(), axis=[0., 0., 1.], yaw=0.,
                                        source_rotation=np.eye(3).tolist(), source_pose="flat",
                                        source_floor=TABLE + .115)
                elif offset < .009:
                    self.stack_ring = estimate
                    self.stack_missing = False
            elif lost and displacement(search[:2], target[:2]) > .045:
                self.stack_ring = None
                self.stack_missing = True
            elif status is True:
                self.stack_missing = False
        verify_nut = (release_option("RC_DITTO_CONFIRM_MATCHING_NUT") == "1" and status is None
                      and bool(self.queue) and not staged and not lost and self.motion.released
                      and old["kind"] == "nut" and old["destination"] == "pocket"
                      and old.get("fixture_center") is not None and fixture_seat_size(old) == old["size"])
        pocket_fit = pocket_evidence(self.vision, obs, old) if verify_nut else None
        if confident_seated(pocket_fit):
            status = True
        if (release_option("RC_DITTO_ORDER_M24_RAISED_VETO") == "1" and status is True
                and self.order_critical and self.queue and not staged and not lost and self.motion.released
                and old["kind"] == "nut" and old["size"] == 24 and old["destination"] == "pocket"
                and fixture_seat_size(old) == 24 and abs(old["axis"][2]) < .35 and obs["step"] < 450
                and not any(self._same_goal(old, part) for part in self.reseat_goals)):
            evidence = pocket_evidence(self.vision, obs, old)
            if (evidence is not None and evidence["cost"] > .89 and min(evidence["view"]) > .81
                    and evidence["offset_mm"][2] >= 1.49 and evidence["cost"] - evidence["raised"] < .022
                    and self._regrasp_raised_pocket(obs, old)):
                return
        if status is True and len(self.queue) + len(self.claimed_goals) >= self.expected_goals:
            self._mark_placed(old)
            return

        observed = self._refresh_queue(self._perceive(obs), obs)
        self._remember_new_goals(observed, old)
        if status is True:
            self._mark_placed(old)
            return
        same = [p for p in observed if self._same_goal(p, old) and
                displacement(np.asarray(p["source"][:2]), search[:2]) < .095 and
                displacement(np.asarray(p["source"]), np.asarray(old["target"])) > .06]
        reseat = (status is None and self.order_critical and self.queue and not staged and not lost and not same and
                  old["kind"] == "nut" and old["destination"] == "pocket" and int(old["size"]) == 24 and
                  abs(old["axis"][2]) < .35 and obs["step"] < 580 and
                  not any(self._same_goal(old, prior) for prior in self.reseat_goals))
        raised_pocket = (release_option("RC_DITTO_ORDER_M24_RAISED") == "1"
                         and self.order_critical and pocket_fit is not None and old["size"] == 24
                         and abs(old["axis"][2]) < .35 and obs["step"] < 450
                         and pocket_fit["cost"] > .84 and min(pocket_fit["view"]) > .77
                         and pocket_fit["raised"] - pocket_fit["cost"] > .012
                         and not any(self._same_goal(old, prior) for prior in self.reseat_goals))
        if (reseat or raised_pocket) and self._reseat_nut(old, raised=raised_pocket):
            return
        if (release_option("RC_DITTO_TIP_RGB") == "1" and staged and not lost and tipped is not None
                and tip_before is not None and old["kind"] == "bolt" and self.expected_goals > 1):
            fit = recover_tipped(self.vision, obs, old, tipped, tip_before)
            if fit is not None and (not same or all(displacement(
                    np.asarray(fit["source"]), np.asarray(candidate["source"])) > .020 for candidate in same)):
                fitted_retry = fit
        retry_limit = 3 if status is False and obs["step"] < 650 else 2
        if self.attempt < retry_limit:
            recovered = fitted_retry
            if recovered is None and same:
                recovered = min(same, key=lambda p: displacement(np.asarray(p["source"]), search))
            can_recover = old["destination"] in ("hole", "pocket") or old["kind"] == "washer"
            if recovered is None and can_recover and hasattr(self.vision, "recover"):
                drop_center = self.recovery_center
                if status is False and drop_center is None and not staged:
                    drop_center = np.asarray(old["target"])
                recovered = self.vision.recover(obs, old, drop_center=drop_center)
            if (recovered is None and staged and not lost and previous_stage_prior is not None and self.closed_checked and
                    self.motion.released and obs["proprio"]["gripper"] > .70):
                recovered = previous_stage_prior
            if recovered is not None:
                self.part = recovered
                self.attempt += 1
                if self._begin(recovered, allow_staging=not staged and self.attempt == 1):
                    return
                self.part = None

        if status is None and not staged and not lost and not same:
            from .ordered_pocket_recheck import retry_raised_first_pocket

            if retry_raised_first_pocket(self, obs, old):
                return
            if release_option("RC_DITTO_ORDERED_SOURCE_RETRY") == "1":
                from .ordered_source_retry import retry_ordered_source

                if retry_ordered_source(self, obs, old):
                    return
            self._mark_placed(old)
        if self.order_critical and (status is False or staged or lost or bool(same)):
            # Preserve later verified roles while leaving them unavailable.
            if order_binding:
                for proposal in self.queue:
                    slot = proposal.get("order_slot")
                    if slot is not None and slot > self.order_slot:
                        self.parked_goals[slot] = proposal
            self.queue.clear()

    def _check_lifted_grasp(self, obs):
        status = getattr(self.vision, "grasp_status", None)
        if status is None:
            self.grasp_visually_checked = True
            return False
        expected = self.motion.held_prediction(self.part, obs)
        if expected is None or displacement(np.asarray(self.part["source"]), expected[0]) < .067:
            return False
        self.grasp_visually_checked = True
        if status(obs, self.part, *expected) is False:
            self._retry(obs)
            return True
        return False

    def _lost_grasp(self, obs):
        if self._washer_profiles(self.part):
            self.washer_profile_evidence = grip_evidence(self.vision, self.motion, self.part, obs, "lost")
        expected = self.motion.held_prediction(self.part, obs)
        self.recovery_center = expected[0] if expected is not None else np.asarray(obs["proprio"]["ee_pos"])
        self.motion.cursor = len(self.motion.plan)
        self.motion.gripper = 1.
        self.motion.last_delta[:] = 0.
        self.verify_after = obs["step"] + 12

    def _release_slipping_bore_washer(self, obs, phase):
        if (phase not in ("transfer", "place") or self.seating or not self.closed_checked
                or not self.motion.learned_washer or not washer_matches(self.part, 20, "hole", 16)):
            return False
        opening = float(obs["proprio"]["gripper"])
        command = self.motion.gripper
        if phase == "transfer" and opening - command > .050:
            self.m20_bore_opening = max(self.m20_bore_opening, opening)
        if (phase != "place" or command < .17 or opening - command < .035
                or self.m20_bore_opening - opening < .010):
            return False
        held = self.motion.held_prediction(self.part, obs)
        if held is None:
            return False
        offset = held[0] - np.asarray(self.part["target"])
        if np.linalg.norm(offset[:2]) > .009 or not .035 < offset[2] < .080:
            return False
        palm, rotation = self.motion.arm.pose(self.motion.target)
        plan = self.motion.compile([
            Waypoint("release", palm, rotation, 1., 9),
            Waypoint("withdraw", palm + [0., 0., .045], rotation, 1.),
        ])
        if not plan:
            return False
        self.motion.plan = self.motion.plan[:self.motion.cursor] + plan
        self.motion.ticks = 0
        return True

    def _action(self, obs):
        action, grip = self.motion.delta(obs)
        return {"type": "joint_delta", "values": action.tolist(), "gripper": grip}

    def act(self, obs):
        if obs["episode_id"] != self.episode_id:
            self._reset(obs["episode_id"])
        if obs["step"] == self.last_step:
            return self.last_action
        if self.verify_after is not None and obs["step"] >= self.verify_after and self.part is not None:
            self._verify_previous(obs)
        if self.queue is None:
            self.queue = self._perceive(obs)
        self._bind_queue()
        if release_option("RC_DITTO_LATE_RECOVERY") == "1":
            recover_when_idle(self, obs)
            self._bind_queue()
        while self.motion.cursor >= len(self.motion.plan) and self.queue and self.verify_after is None:
            self.part = self.queue.pop(0)
            self.attempt = self.part.get("late_recovery_attempt", 0)
            self.staging_target = None
            self.staged_prior = None
            if self.part.get("support") == "washer" and self.stack_missing:
                self.part = None
                continue
            if self.part.get("support") == "washer" and self.stack_ring is not None and (
                    release_option("RC_DITTO_STACK_BIAS") == "1"):
                target = np.asarray(self.part["target"], dtype=float)
                offset = self.stack_ring[:2] - target[:2]
                correction = np.linalg.norm(offset)
                if .0018 < correction < .0065:
                    target[:2] += offset * min(.37, .0012 / correction)
                    self.part = dict(self.part, target=target.tolist())
            self.home_reseed_allowed = True
            try:
                began = self._begin(self.part)
            finally:
                self.home_reseed_allowed = False
            if not began:
                if (release_option("RC_DITTO_ORDERED_PLAN_GUARD") == "1"
                        and self.order_critical and self.queue and self.part["kind"] == "nut"
                        and abs(self.part["axis"][2]) < .35 and abs(self.part["source"][1]) > .47):
                    # Keep the unmet prerequisite in recovery_goals for the next calibrated rescan.
                    # A failed plan has executed no motion and cannot authorize the following goal.
                    self.queue.clear()
                self.part = None
        phase, endpoint = self._pending()
        if not phase and not self.queue and self.part is None and self.view_attempts == 0 and self.replays + self.synthesized == 0:
            self.view_attempts += 1
            # The home tool hides part of the scene. Move the wrist away once
            # if no initial proposal survived the fit.
            where, orient = self.motion.arm.pose(self.motion.target)
            where[1] = .12
            where[2] = .40
            plan = self.motion.compile([Waypoint("observe", where, orient, 1., 8)])
            if plan:
                self.motion.plan = plan
                self.motion.cursor = 0
                self.motion.ticks = 0
                phase = "observe"
        if (release_option("RC_DITTO_TIP_RGB") == "1" and phase == "approach" and self.tip_direction is not None
                and self.tip_before is None and self.expected_goals > 1):
            self.tip_before = {name: obs["images"][name] for name in ("left", "right")}
        can_refine = self.part and (self.part["kind"] == "nut" or
                                    (self.part["kind"] == "bolt" and self.part["destination"] == "hole" and
                                     self.part.get("source_pose") == "flat" and
                                     (self.part.get("tipped_rgb") or self.part["size"] == 16 or
                                      (self.part["size"] == 24 and self.part["source"][1] < -.46))))
        if can_refine and not self.source_refined and not self.seating:
            clearance = float(obs["proprio"]["ee_pos"][2] - self.part["source"][2])
            if (phase == "pregrasp" and .205 <= clearance <= .270) or phase == "grasp":
                self._refine_source(obs)
                phase, endpoint = self._pending()
        empty = .105
        if self.motion.thin_part:
            previous = self.motion.stage
            if previous == "close" or previous in ("lift", "carry", "transfer", "place"):
                margin = .010 if self.motion.gripper >= .23 and self.attempt > 0 else .025
                empty = max(.105, self.motion.gripper + margin)
        if self.part is not None and self.part["kind"] == "nut" and self.part["size"] <= 20:
            previous = self.motion.stage
            if previous == "close" or previous in ("lift", "carry", "transfer", "place"):
                empty = min(.185, self.motion.gripper + .006)
        empty = empty_threshold(obs, self.part, empty)
        check_phase = phase == "lift"
        m12_ranked = release_option("RC_DITTO_M12_RANKED") == "1"
        m12_wide = release_option("RC_DITTO_M12_WIDE") in ("forward", "reverse")
        if (m12_ranked or m12_wide) and ranked_m12(self.part):
            empty, check_phase = check_m12(self.motion, self.part, obs, phase, empty)
        if self.motion.learned_washer:
            empty, check_phase = learned_washer_gate(self.motion, self.part, obs, phase, empty)
        if check_phase and self.part and not self.closed_checked and not self.seating:
            self.closed_checked = True
            if obs["proprio"]["gripper"] < empty:
                self._retry(obs)
                phase, endpoint = self._pending()
        inspect_lift = (self.part is not None and self.closed_checked and not self.grasp_visually_checked and
                        not self.seating and phase in ("lift", "carry", "transfer") and
                        (self.motion.thin_part or self.motion.large_bolt))
        if inspect_lift and self._check_lifted_grasp(obs):
            phase, endpoint = self._pending()
        if self._release_slipping_bore_washer(obs, phase):
            phase, endpoint = self._pending()
        if (phase in ("carry", "transfer", "place") and self.part and self.closed_checked and not self.seating
                and obs["proprio"]["gripper"] < empty):
            self._lost_grasp(obs)
            phase, endpoint = self._pending()
        if self._m20_tray_recovery(self.part) and self.closed_checked and not self.seating:
            opening = float(obs["proprio"]["gripper"])
            if phase in ("lift", "carry") and .21 < opening < .33:
                self.m20_tray_opening = max(self.m20_tray_opening, opening)
            if phase == "place" and stabilize_release(self.motion, obs, self.part, self.m20_tray_opening):
                phase, endpoint = self._pending()
        if (release_option("RC_DITTO_TRAY_FORCE_HEADING") == "1" and self.part
                and self.part["destination"] == "tray" and phase in ("transfer", "place")
                and self.closed_checked and not self.seating and not self.motion.ticks
                and self.staging_target is None):
            from .tray_force_placement import check_transfer
            if check_transfer(self):
                phase, endpoint = self._pending()
        if phase in ("transfer", "place") and self.part and not self.refined and not self.seating:
            if phase == "place":
                self._refine(obs)
                if release_option("RC_DITTO_POCKET_YAW") == "1":
                    from .pocket_yaw_control import observe_held_phase

                    observe_held_phase(self, obs)
                dwell_enabled = release_option("RC_DITTO_PLACE_DWELL") == "1"
                ordered_or_mid_bolt = self.order_critical or (
                    self.part["kind"] == "bolt" and self.part["size"] == 24 and self.part["destination"] == "hole")
                if dwell_enabled and ordered_or_mid_bolt:
                    from .settle_release import settle_release

                    settle_release(self)
                phase, endpoint = self._pending()

        if phase == "release" and endpoint and release_option("RC_DITTO_POCKET_YAW") == "1":
            from .pocket_yaw_control import refine_release

            if refine_release(self, obs, contact_phase=False, temporal=True):
                phase, endpoint = self._pending()
        if self.bolt_bore_release.apply(self, obs, phase):
            phase, endpoint = self._pending()
        if release_option("RC_DITTO_M24_MATCHED_CLOCK") == "1":
            from .m24_pocket_clock import update as update_m24_clock

            if update_m24_clock(self, obs, phase, endpoint):
                phase, endpoint = self._pending()
        self.last_step = obs["step"]
        first = self._action(obs)
        actions = [first]
        if phase in ("idle", ""):
            pause = 16 if self.verify_after is None else max(1, min(16, self.verify_after - obs["step"]))
            actions *= pause
        elif phase != "observe":
            chunk = 1 if self.motion.thin_part and phase in ("grasp", "close") else 4
            for _ in range(chunk - 1):
                next_phase, _ = self._pending()
                if next_phase != phase or self.motion.wait_for_settle_sample:
                    break
                actions.append(self._action(obs))
        elif self.motion.cursor >= len(self.motion.plan):
            self.queue = None
        if phase == "withdraw" and self.motion.cursor >= len(self.motion.plan) and self.motion.released:
            wait = 4 if self.order_critical else (0 if self.queue else 8)
            self.verify_after = obs["step"] + len(actions) + wait
        if phase == "tray_scan" and self.motion.cursor >= len(self.motion.plan) and self.tray_scanning:
            self.verify_after = obs["step"] + len(actions) + 3
        if (phase == "reobserve" and self.motion.cursor >= len(self.motion.plan)
                and self.part is not None and getattr(self, "ordered_pocket_scan", None) == obs["episode_id"]):
            self.verify_after = obs["step"] + len(actions) + 3
        if self.bolt_stage_check == (None, None) and self.verify_after is not None and self.recovery_center is None:
            self.bolt_stage_images = {name: obs["images"][name] for name in ("left", "right")
                                      if name in obs["images"]}
        self.last_action = first if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        return self.last_action


