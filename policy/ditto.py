"""Simulation demonstration replay with observation-frame retargeting."""

import json
import math
import os
from pathlib import Path

import numpy as np
from rc_sdk.policy import Policy

from .arm import Arm, HOME, TABLE, UP, axis_rotation, blend_rotation, quat_rotation, rotation_error, frame, unit
from .motion import (Waypoint, along, bolt_dimensions, interpolate, pad_bottom_offset, part_grasp_width, references,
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


class Motion:
    def __init__(self, library=(), pace="default"):
        self.pace = PACE_PROFILES[pace]
        self.pace_name = pace
        self.arm = Arm()
        self.library = library
        self.start()

    def start(self):
        self.target = HOME.copy()
        self.last_delta = np.zeros(6)
        self.plan = []
        self.cursor = 0
        self.ticks = 0
        self.stage = ""
        self.gripper = 1.
        self.reference_kind = ""
        self.released = False
        self.thin_part = False

    def retarget(self, object_, sample):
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
            weight = float(phase in ("transfer", "place", "release", "withdraw"))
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
                    if knot.phase in ("place", "release", "withdraw"):
                        knot.position[2] += raise_by
        if object_["kind"] == "washer" and int(object_["size"]) <= 20:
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
                    knot.gripper = .13
        if out and out[-1].phase == "release":
            lifted = out[-1].position + np.array([0., 0., .072])
            out.append(Waypoint("withdraw", lifted, out[-1].rotation, 1.))
        return out

    def compile(self, waypoints):
        q = self.target.copy()
        plan = []
        where, orient = self.arm.pose(self.target)
        last = None
        if waypoints[0].phase == "approach" and where[2] < .12:
            raise_palm = where.copy()
            raise_palm[2] = .135
            last = Waypoint("transit", where, orient, self.gripper)
            safe = Waypoint("transit", raise_palm, orient, 1.)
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
                new_q, err = self.arm.solve(knot.position, knot.rotation, q)
                if err > .002 or self.arm.clearance(new_q) < .004 or self.arm.camera_clearance() < .007:
                    return None
                sweep = int(np.ceil(np.max(np.abs(new_q - q)) / .20))
                for index in range(1, sweep):
                    mid = q + (new_q - q) * (index / sweep)
                    if self.arm.clearance(mid) < .004 or self.arm.camera_clearance() < .007:
                        return None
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

    def prepare(self, object_, attempt):
        kind = object_["kind"]
        size = int(object_["size"])
        destination = object_["destination"]
        self.thin_part = kind == "washer" and size <= 20
        axis_z = float(object_.get("axis", [0., 0., 1.])[2])
        target_axis_z = float(object_.get("target_axis", UP)[2])
        compatible = [sample for sample in self.library if sample["object"]["kind"] == kind and
                      int(sample["object"]["size"]) == size and sample["object"]["destination"] == destination and
                      abs(axis_z - sample["object"]["axis"][2]) < .25 and
                      abs(target_axis_z - sample["object"].get("target_axis", UP)[2]) < .35]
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
        for _, sample in sorted(candidates, key=lambda item: item[0])[:4] if attempt == 0 else []:
            retargeted = self.retarget(object_, sample)
            grasp = next((k for k in retargeted if k.phase == "grasp"), None)
            if grasp is None or not any(k.phase == "release" for k in retargeted):
                continue
            if displacement(analytic[2].position, grasp.position) > .010:
                continue
            candidate = self.compile(retargeted)
            if candidate:
                self.plan = candidate
                self.reference_kind = "recorded"
                self.cursor = 0
                self.ticks = 0
                return True
        candidate = None
        variant_order = (1, 0, 2, 3) if destination == "hole" and kind == "bolt" else (0, 1, 2, 3)
        angles = [start_angle + difference for difference in (0, -.65, .65, -1.25, 1.25, -1.9, 1.9, math.pi)]
        if destination == "hole" and kind == "bolt" and abs(axis_z) < .25:
            axis = object_["axis"]
            angles.insert(0, math.atan2(-axis[1], -axis[0]))
        variants = variant_order[attempt % 4:] + variant_order[:attempt % 4]
        _, current_rotation = self.arm.pose(self.target)
        # Candidate order favors the previous wrist branch and limits the
        # intake cost of unreachable or poorly observed parts.
        search = [(variant, angle) for angle in angles for variant in variants[:2]]
        ranked = []
        pick_fastest = self.pace_name in ("ranked", "flow")
        for variant, angle in search[:12]:
            original = references(object_, angle, variant)
            mirrored = [Waypoint(k.phase, k.position, k.rotation @ np.diag([-1., -1., 1.]),
                                 k.gripper, k.hold) for k in original]
            alternatives = sorted([original, mirrored], key=lambda w: np.linalg.norm(
                rotation_error(w[0].rotation, current_rotation)))
            for waypoints in alternatives:
                candidate = self.compile(waypoints)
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
        if self.cursor >= len(self.plan):
            self.stage = "idle"
            self.last_delta = np.zeros(6)
            return self.last_delta, self.gripper
        q, knot, endpoint = self.plan[self.cursor]
        if self.pace_name == "flow":
            while not endpoint and np.max(np.abs(q - self.target)) < .035:
                self.cursor += 1
                q, knot, endpoint = self.plan[self.cursor]
        self.stage = knot.phase
        self.gripper = knot.gripper
        if knot.phase == "release":
            self.released = True
        self.ticks += 1
        gentle_carry = self.thin_part and knot.phase in ("lift", "carry", "transfer", "place")
        speed_limit, _, _, cutoff = self.pace
        speed = .20 if knot.phase == "tip" else (.27 if gentle_carry else speed_limit)
        acceleration = .010 if gentle_carry or knot.phase == "tip" else .018
        delta = self.arm.limit_delta(self.target, q - self.target, self.last_delta, speed, acceleration)
        if np.max(np.abs(q - self.target)) < .010:
            delta = q - self.target
        self.target += delta
        self.last_delta = delta
        if np.max(np.abs(q - self.target)) < (.004 if endpoint else cutoff):
            error = np.max(np.abs(q - np.asarray(obs["proprio"]["joint_pos"])))
            settled = error < (.002 if knot.phase == "place" or (self.thin_part and knot.phase == "grasp") else .007)

            time_ok = self.ticks >= knot.hold
            strict = knot.phase in ("grasp", "place", "close", "release")
            if not endpoint or ((settled or not strict or self.ticks >= knot.hold + 26) and time_ok):
                self.cursor += 1
                self.ticks = 0
        return delta, self.gripper


class DittoPolicy(Policy):
    def load(self):
        from .vision import Vision

        folder = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        with (folder / "demonstrations.json").open(encoding="utf-8") as file:
            library = json.load(file)
        if library["version"] != 1 or not library["demonstrations"]:
            raise ValueError("Expected a non-empty version 1 demonstration library")
        self.motion = Motion(library["demonstrations"])
        self.vision = Vision()
        self.episode_id = None

    def _reset(self, episode_id):
        self.episode_id = episode_id
        self.motion.start()
        self.queue = None
        self.part = None
        self.attempt = 0
        self.last_step = None
        self.view_attempts = 0
        self.verify_after = None
        self.staging_target = None
        self.recovery_center = None
        self.closed_checked = False
        self.refined = False
        self.replays = 0
        self.synthesized = 0

    def _perceive(self, obs):
        proposals = list(self.vision.infer(obs))
        for index, part in enumerate(proposals):
            if part.get("support") != "washer":
                continue
            for source_index in range(index + 1, len(proposals)):
                washer = proposals[source_index]
                if (washer["kind"] == "washer" and washer["destination"] == "hole" and
                        displacement(np.asarray(washer["target"][:2]), np.asarray(part["target"][:2])) < .01):
                    proposals.insert(index, proposals.pop(source_index))
                    break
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

    def _refresh_queue(self, observed):
        available = list(observed)
        for index, planned in enumerate(self.queue or []):
            matching = [p for p in available if self._same_skill(p, planned)]
            if not matching:
                continue
            match = min(matching, key=lambda p: self._association_cost(p, planned))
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
            staging = dict(part, target=target.tolist(), target_axis=sideways.tolist(), destination="stage")
            if self.motion.prepare(staging, self.attempt):
                self.staging_target = target
                return True
        if part["axis"][2] > .95:
            return self._tip_upright(part)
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
                    self.staging_target = source + direction * .028
                    return True
        return False

    def _begin(self, part, allow_staging=True):
        can_stage = (allow_staging and part["kind"] == "bolt" and part["destination"] == "hole"
                     and part["axis"][2] > .75 and self.staging_target is None)
        prefer_stage = can_stage and (part["axis"][2] > .96 or part["size"] >= 24)
        prepared = self._stage_bolt(part) if prefer_stage else False
        if not prepared:
            prepared = self.motion.prepare(part, self.attempt)
        if not prepared and can_stage and not prefer_stage:
            prepared = self._stage_bolt(part)
        if prepared:
            self.verify_after = None
            self.closed_checked = False
            self.recovery_center = None
            self.refined = False
            self.motion.released = False
            self.replays += self.motion.reference_kind == "recorded"
            print(f"[ditto] {part['kind']} M{part['size']} {part['destination']}: {self.motion.reference_kind}"
                  + (" staging" if self.staging_target is not None else " motion"), flush=True)
            self.synthesized += self.motion.reference_kind == "analytical"
        return prepared

    def _retry(self, obs):
        self.attempt += 1
        if self.attempt >= 3:
            self.motion.cursor = len(self.motion.plan)
            self.part = None
            return
        if self.attempt == 2:
            observed = self._refresh_queue(self._perceive(obs))
            matches = [p for p in observed if self._same_skill(p, self.part)]
            if matches:
                self.part = min(matches, key=lambda p: self._association_cost(p, self.part))
        self.staging_target = None
        if not self._begin(self.part, allow_staging=self.attempt == 1):
            self.motion.cursor = len(self.motion.plan)
            self.part = None

    def _pending(self):
        if self.motion.cursor >= len(self.motion.plan):
            return "", False
        _, knot, endpoint = self.motion.plan[self.motion.cursor]
        return knot.phase, endpoint

    def _refine(self, obs):
        self.refined = True
        if (self.staging_target is not None or os.environ.get("RC_DITTO_REFINE_HELD") != "1" or
                self.part["destination"] == "tray" or
                not hasattr(self.vision, "refine_held")):
            return
        predicted = self.motion.held_prediction(self.part, obs)
        if predicted is None:
            return
        measured = self.vision.refine_held(obs, self.part, *predicted)
        if measured is not None:
            self.motion.align_held(self.part, obs, predicted, measured, gain=.45)

    def _lost_grasp(self, obs):
        expected = self.motion.held_prediction(self.part, obs)
        self.recovery_center = expected[0] if expected is not None else np.asarray(obs["proprio"]["ee_pos"])
        self.motion.cursor = len(self.motion.plan)
        self.motion.gripper = 1.
        self.motion.last_delta[:] = 0.
        self.verify_after = obs["step"] + 12

    def _action(self, obs):
        action, grip = self.motion.delta(obs)
        return {"type": "joint_delta", "values": action.tolist(), "gripper": grip}

    def act(self, obs):
        if obs["episode_id"] != self.episode_id:
            self._reset(obs["episode_id"])
        if obs["step"] == self.last_step:
            return self.last_action
        if self.verify_after is not None and obs["step"] >= self.verify_after and self.part is not None:
            old = self.part
            self.verify_after = None
            observed = self._refresh_queue(self._perceive(obs))
            search = self.recovery_center
            if search is None:
                search = self.staging_target if self.staging_target is not None else np.asarray(old["source"])
            staged = self.staging_target is not None
            self.staging_target = None
            same = [p for p in observed if self._same_skill(p, old) and
                    displacement(np.asarray(p["source"][:2]), search[:2]) < .095 and
                    displacement(np.asarray(p["source"]), np.asarray(old["target"])) > .06]
            self.part = None
            if self.attempt < 2:
                recovered = min(same, key=lambda p: displacement(np.asarray(p["source"]), search)) if same else None
                can_recover = old["destination"] in ("hole", "pocket") or old["kind"] == "washer"
                if recovered is None and can_recover and hasattr(self.vision, "recover"):
                    if self.recovery_center is None:
                        recovered = self.vision.recover(obs, old)
                    else:
                        recovered = self.vision.recover(obs, old, drop_center=self.recovery_center)
                if recovered is not None:
                    self.part = recovered
                    self.attempt += 1
                    if not self._begin(recovered, allow_staging=not staged and self.attempt == 1):
                        self.part = None
        if self.queue is None:
            self.queue = self._perceive(obs)
        while self.motion.cursor >= len(self.motion.plan) and self.queue and self.verify_after is None:
            self.part = self.queue.pop(0)
            self.attempt = 0
            self.staging_target = None
            if not self._begin(self.part):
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
        empty = .168 if self.motion.thin_part else .105
        if phase == "lift" and self.part and not self.closed_checked:
            self.closed_checked = True
            if obs["proprio"]["gripper"] < empty:
                self._retry(obs)
                phase, endpoint = self._pending()
        if (phase in ("carry", "transfer", "place") and self.part and self.closed_checked
                and obs["proprio"]["gripper"] < empty):
            self._lost_grasp(obs)
            phase, endpoint = self._pending()
        if phase in ("transfer", "place") and self.part and not self.refined:
            if phase == "place":
                self._refine(obs)
                phase, endpoint = self._pending()

        self.last_step = obs["step"]
        first = self._action(obs)
        actions = [first]
        if phase in ("idle", ""):
            actions *= 16
        elif phase != "observe":
            chunk = 1 if self.motion.thin_part and phase in ("grasp", "close") else 4
            for _ in range(chunk - 1):
                next_phase, _ = self._pending()
                if next_phase != phase:
                    break
                actions.append(self._action(obs))
        elif self.motion.cursor >= len(self.motion.plan):
            self.queue = None
        if phase == "withdraw" and self.motion.cursor >= len(self.motion.plan) and self.motion.released:
            self.verify_after = obs["step"] + len(actions) + (0 if self.queue else 8)
        self.last_action = first if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        return self.last_action


