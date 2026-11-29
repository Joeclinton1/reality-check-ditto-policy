"""Collect and verify simulator rollouts for the DITTO motion library.

Run at the bundle root with the public engine dependencies installed:
    python starter/scripts/collect_demos.py --output ditto-weights/demonstrations.json

Oracle part poses are used here, during public simulation collection only.
The submission's runtime instead obtains those estimates from the cameras.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "starter"), str(ROOT / "starter" / "rc_sdk")]

from rc_engine.schema import JointDelta
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from policy.arm import axis_rotation, rotation_quat
from policy.ditto import Motion, PACE_PROFILES

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def skills():
    """Original single-part teaching layouts, independent of held-out evaluation."""
    names = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30",
             "nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36",
             "washer_m20": "tray", "washer_m33": "tray"}
    poses = (("lying", [0.65, -.30], 0.), ("lying", [.71, -.34], 112.))
    for name, seat in names.items():
        kind = name.split("_")[0]
        extra = []
        if kind == "nut":
            extra.append(("on_edge", [.72, -.24], -31.))
        if kind == "bolt":
            extra.append(("standing", [.68, -.25], -62.))
        for index, (pose, xy, yaw) in enumerate((*poses, *extra)):
            ident = "teach_" + name + "_" + str(index)
            yield TableTask.from_json({
                "task_id": ident,
                "visibility": "public",
                "instruction": f"Place the {kind} in its corresponding seat.",
                "parts": [{"id": "part", "part": name, "spawn": {
                    "xy": xy, "jitter": [.025, .02], "yaw_deg": yaw, "yaw_jitter_deg": 20., "pose": pose}}],
                "goals": [{"part": "part", "seat": seat}],
            }, default_visibility="public")


def compound_skills():
    bolts = {16: "bolt_m16x50", 24: "bolt_m24x70", 30: "bolt_m30x100"}
    for size, bolt in bolts.items():
        washer = "washer_m20" if size == 16 else "washer_m33"
        obj = {"id": "pin", "part": bolt,
               "spawn": {"xy": [0.64, -.37], "jitter": [.018, .02], "yaw_deg": -135,
                         "yaw_jitter_deg": 30., "pose": "standing"}}
        ring = {"id": "ring", "part": washer,
                "spawn": {"xy": [0.78, -.21], "jitter": [.022, .016], "yaw_deg": 9.,
                          "yaw_jitter_deg": 45., "pose": "lying"}}
        bore = f"bore_m{size}"
        for variant in ("standing_tray", "ring_on_pin", "pin_on_ring"):
            pin = dict(obj)
            if variant != "ring_on_pin":
                pin["spawn"] = dict(pin["spawn"], pose="lying")
            parts, goals = {
                "standing_tray": ([pin], [{"part": "pin", "seat": "tray", "pose": "standing"}]),
                "ring_on_pin": ([pin, ring], [{"part": "ring", "on": "pin"}]),
                "pin_on_ring": ([pin, ring], [{"part": "ring", "seat": bore},
                                             {"part": "pin", "seat": bore, "on": "ring"}]),
            }[variant]
            yield TableTask.from_json({
                "task_id": f"teach_{variant}_m{size}",
                "visibility": "public",
                "instruction": "Move the parts to the corresponding target arrangement.",
                "parts": parts, "goals": goals, "ordered": variant == "pin_on_ring",
            }, default_visibility="public")


def observation(env):
    site = env.data.site("gripperframe")
    palm = site.xpos.copy()
    palm[2] -= .187
    q = rotation_quat(site.xmat.reshape(3, 3))
    driver = env.data.joint("gripper/right_driver_joint").qpos[0]
    return {"proprio": {"joint_pos": env.data.qpos[:6].copy(), "ee_pos": palm,
                         "ee_quat": q, "gripper": np.clip((driver - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0., 1.)}}


def object_for(env, goal):
    part = env.task.part(goal.part).part
    seat = env.seats.get(goal.seat)
    source, rot = env.part_pose(goal.part)
    target, quat = env.seated_pose(goal, *env._tray_slots().get(goal.part, (0, 1)))
    from policy.arm import quat_rotation
    target_rot = quat_rotation(quat)
    source[2] -= .187
    target[2] -= .187
    is_bolt = part.shape == "bolt"
    if seat is None:
        destination, fixture_yaw = "bolt", 0.
    else:
        destination = {"tray": "tray", "hole_vertical": "hole", "hex_pocket": "pocket"}[seat.kind]
        fixture_yaw = seat.pose.yaw
    sample = dict(kind=part.shape, size=int(part.part_id.split("_m")[1].split("x")[0]), source=source.tolist(),
                  source_rotation=rot.tolist(), target_rotation=target_rot.tolist(),
                  axis=(-rot[:, 0] if is_bolt else rot[:, 2]).tolist(), target=target.tolist(),
                  target_axis=(-target_rot[:, 0] if is_bolt else target_rot[:, 2]).tolist(),
                  yaw=math.atan2(rot[1, 0], rot[0, 0]), target_yaw=math.atan2(target_rot[1, 0], target_rot[0, 0]),
                  fixture_yaw=fixture_yaw, destination=destination)
    if goal.on:
        support = env.task.part(goal.on).part
        sample["support"] = support.shape
        sample["support_size"] = int(support.part_id.split("_m")[1].split("x")[0])
    return sample



def jitter_proposal(part, rng, translation_mm, axis_degrees):
    """Generate a bounded RGB-pose surrogate for offline robustness tests."""
    if translation_mm <= 0 and axis_degrees <= 0:
        return part
    proposal = dict(part)
    linear = translation_mm * .001
    source_error = rng.uniform(-linear, linear, 3) * [1., 1., .35]
    target_error = rng.uniform(-linear, linear, 3) * [.33, .33, .12]
    angle = math.radians(axis_degrees) * rng.uniform(-1., 1.)
    rotation = axis_rotation(rng.normal(size=3), angle) @ np.asarray(part["source_rotation"])
    axis = -rotation[:, 0] if part["kind"] == "bolt" else rotation[:, 2]
    if part["kind"] == "washer":
        rotation = np.asarray(part["source_rotation"])
        axis = rotation[:, 2]
    proposal.update(source=(part["source"] + source_error).tolist(), target=(part["target"] + target_error).tolist(),
                    source_rotation=rotation.tolist(), axis=axis.tolist(),
                    yaw=math.atan2(rotation[1, 0], rotation[0, 0]))
    return proposal


def collect(env, seed, attempt, verbose=False, refine=False, translation_mm=0., axis_degrees=0.,
            perturbation=0, pace="default", diagnostics=None):
    env._obs = lambda: None
    env._capture_episode_goal = lambda *args: None
    env.reset(seed)
    controller = Motion(pace=pace)
    result = None
    phase_steps = Counter()
    peak_flange_speed_hz20 = 0.
    samples = []
    rng = np.random.default_rng(np.random.SeedSequence([seed, perturbation]))
    for goal in env.task.goals:
        true_part = object_for(env, goal)
        part = jitter_proposal(true_part, rng, translation_mm, axis_degrees)
        if not controller.prepare(part, attempt):
            print(f"no IK path for {part['kind']}/{part['size']}", flush=True)
            if diagnostics is not None:
                diagnostics.update(steps=env.step_count, score=0., success=False, end_reason="no_ik_path")
            return [], 0
        trace = []
        keyframes = []
        refined = False
        while controller.cursor < len(controller.plan):
            old_cursor = controller.cursor
            if refine and not refined and part["destination"] != "tray" and controller.plan[old_cursor][1].phase == "place":
                refined = True
                state = observation(env)
                prediction = controller.held_prediction(part, state)
                measured_pos, measured_rot = env.part_pose(goal.part)
                measured_pos[2] -= .187
                if prediction is not None:
                    controller.align_held(part, state, prediction, (measured_pos, measured_rot))
            action = controller.delta(observation(env))
            q, knot, endpoint = controller.plan[old_cursor]
            result = env.step(JointDelta(tuple(action[0]), action[1]))
            phase_steps[knot.phase] += 1
            peak_flange_speed_hz20 = max(peak_flange_speed_hz20, env._box.speed(env.data))
            proprio = observation(env)["proprio"]
            trace.append([env.step_count, *proprio["ee_pos"], *proprio["ee_quat"], proprio["gripper"],
                          *proprio["joint_pos"], *action[0], action[1]])
            if endpoint and (old_cursor != controller.cursor or result.done):
                measured = proprio["ee_pos"]
                frame = dict(phase=knot.phase, step=env.step_count, position=knot.position.tolist(),
                             orientation=rotation_quat(knot.rotation).tolist(), gripper=knot.gripper,
                             hold=knot.hold, achieved_position=measured.tolist(),
                             achieved_orientation=proprio["ee_quat"].tolist())
                if knot.phase not in ("transit", "aligned"):
                    keyframes.append(frame)
                if verbose:
                    obj, rot = env.part_pose(goal.part)
                    print(env.step_count, goal.part, knot.phase, "palm", measured.round(3),
                          "ref", knot.position.round(3), "obj", (obj - [0, 0, .187]).round(4),
                          "axis", (-rot[:, 0] if part["kind"] == "bolt" else rot[:, 2]).round(3),
                          "grip", round(proprio["gripper"], 3), "error", str(env.goal_measures(goal)), flush=True)
            if result.done:
                break
        if env._goal_ok(goal):
            samples.append(dict(task=env.task.task_id, seed=seed, attempt=attempt, object=true_part,
                                proposal_at_collection=part,
                                perturbation=perturbation,
                                translation_noise_mm=translation_mm, axis_noise_deg=axis_degrees,
                                keyframes=keyframes, executed_trace=trace, placement_verified=True))
        if result.done:
            break
    for _ in range(35):
        if result is None or result.done:
            break
        result = env.step(JointDelta((0,) * 6, 1.))
        phase_steps["settle"] += 1
        peak_flange_speed_hz20 = max(peak_flange_speed_hz20, env._box.speed(env.data))
    print(env.task.task_id, seed, attempt, env.step_count, result.success if result else None,
          result.score if result else 0, env.protective_stop,
          [env._goal_ok(g) for g in env.task.goals], flush=True)
    if result and result.success:
        for sample in samples:
            sample["episode_score"] = result.score
            sample["episode_quality"] = result.quality
            sample["episode_quality_limit"] = result.quality_limit
    if diagnostics is not None:
        diagnostics.update(steps=env.step_count, score=result.score if result else 0.,
                           success=bool(result and result.success), quality=result.quality if result else None,
                           quality_limit=result.quality_limit if result else None,
                           protective_stop=env.protective_stop, phase_steps=dict(phase_steps),
                           peak_flange_speed_20hz_m_s=peak_flange_speed_hz20)
    return samples, result.score if result else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--attempt", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--translation-noise-mm", type=float, default=0.)
    parser.add_argument("--axis-noise-deg", type=float, default=0.)
    parser.add_argument("--perturbations", type=int, nargs="+", default=[0])
    parser.add_argument("--retain-all", action="store_true", help="Write every successful rollout, including alternate paths")
    parser.add_argument("--pace-profile", choices=tuple(PACE_PROFILES), nargs="+", default=["default"])
    parser.add_argument("--diagnostics", type=Path, help="Write per-phase timing and actual protective stops")
    parser.add_argument("--skills", action="store_true", help="Use independent single-part teaching layouts")
    parser.add_argument("--compound-skills", action="store_true", help="Use independent stacked and standing layouts")
    parser.add_argument("--skill-kind", nargs="+", choices=["bolt", "nut", "washer"])
    args = parser.parse_args()
    if any(seed < 0 or 701 <= seed <= 704 for seed in args.seeds):
        parser.error("collection requires nonnegative training seeds outside 701-704")
    library = []
    attempts = []
    definitions = compound_skills() if args.compound_skills else (skills() if args.skills else (args.task or TASKS))
    for name in definitions:
        if args.skill_kind and isinstance(name, TableTask) and name.parts[0].part.shape not in args.skill_kind:
            continue
        for seed in args.seeds:
            env = TabletopEnv(name)
            try:
                for perturbation in args.perturbations:
                    best_samples, best_score = [], -1
                    for pace in args.pace_profile:
                        for attempt in args.attempt:
                            metrics = {}
                            samples, score = collect(env, seed, attempt, args.verbose, args.refine,
                                                     args.translation_noise_mm, args.axis_noise_deg,
                                                     perturbation, pace, metrics)
                            attempts.append(dict(task=env.task.task_id, seed=seed, attempt=attempt,
                                                 perturbation=perturbation, pace=pace, **metrics))
                            if args.retain_all and score >= 70:
                                library.extend(samples)
                            if score > best_score:
                                best_samples, best_score = samples, score
                    if not args.retain_all:
                        library.extend(best_samples)
            finally:
                env.close()
    if args.diagnostics:
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        args.diagnostics.write_text(json.dumps({"attempts": attempts}, indent=2), encoding="utf-8")
    if args.output:
        if not library:
            raise RuntimeError("No verified placements to save")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "version": 1, "rate_hz": 20, "demonstrations": library, "attempts": attempts,
            "trace_columns": ["step", "palm_x", "palm_y", "palm_z", "quat_w", "quat_x", "quat_y", "quat_z",
                              "opening", *[f"measured_q{i}" for i in range(6)],
                              *[f"delta_q{i}" for i in range(6)], "gripper_command"],
        }, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

