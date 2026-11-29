"""Contact-relative search and deployment profiles for flat M16 and M20 washers."""
from dataclasses import replace
import math

import numpy as np


LOADED = ("lift", "carry", "transfer", "place")
M16_TRAY = {
    "depth": .0013,
    "offset": (.0005562963614200315, -.0005412931375564974),
    "yaw": 38.,
    "tilt": 2.5,
    "tilt_axis": "closing",
    "opening": .43,
    "close": .225,
    "transport": .2,
    "squeeze_steps": 7,
    "lift_pause": 4,
    "lock_yaw": False,
    "settle": 3,
    "carry_speed": .3,
    "carry_accel": .012,
    "raise_release": -.004,
    "release": .49,
    "release_dwell": 8,
}


# A lighter transport grip and different pad contact for long flat-washer carries.
M16_TRAY_LONG = dict(
    M16_TRAY,
    offset=(-.00269, .00442),
    yaw=-55.,
    tilt=-2.5,
    tilt_axis="normal",
    opening=.55,
    transport=.235,
    squeeze_steps=5,
    lift_pause=0,
    settle=6,
    raise_release=.025,
    release=.34,
)


def matches(part, size, destination, support_size=None):
    if not part or part["kind"] != "washer" or part["size"] != size or part["destination"] != destination:
        return False
    if support_size is None or destination == "tray":
        return True
    if destination == "bolt":
        return part.get("support_size") == support_size
    from policy.motion import fixture_seat_size

    return int(fixture_seat_size(part)) == support_size


def shifted_source(part, profile, noise=None):
    source = np.asarray(part["source"], dtype=float).copy()
    vector = np.asarray(part["target"][:2]) - source[:2]
    if noise is not None:
        source += np.asarray(noise, dtype=float)
    if not profile.get("baseline", False) and np.linalg.norm(vector) > .03:
        vector /= np.linalg.norm(vector)
        across = np.array([-vector[1], vector[0]])
        along, sideways = profile["offset"]
        source[:2] += along * vector + sideways * across
    return dict(part, source=source.tolist())


def tune_plan(motion, part, profile):
    """Modify an existing collision-checked trajectory and compile it again."""
    from policy.arm import TABLE, axis_rotation
    from policy.motion import Waypoint, finger_reach, pad_bottom_offset, part_grasp_width

    if profile.get("baseline", False):
        return True
    knots = [knot for _, knot, endpoint in motion.plan if endpoint]
    grasp = next((knot for knot in knots if knot.phase == "grasp"), None)
    if grasp is None or not any(knot.phase == "close" for knot in knots):
        return False
    width = part_grasp_width(part)
    upward = np.array([0., 0., 1.])
    tilt_axis = np.array([1., 0., 0.]) if profile["tilt_axis"] == "closing" else np.array([0., 1., 0.])
    turned = (axis_rotation(upward, math.radians(profile["yaw"])) @ grasp.rotation
              @ axis_rotation(tilt_axis, math.radians(profile["tilt"])))
    depth = profile["depth"]
    shift = finger_reach(width) * (grasp.rotation[:, 2] - turned[:, 2]) + [0., 0., depth]
    baseline_bottom = grasp.position[2] + pad_bottom_offset(grasp.rotation, width)
    floor = float(part.get("source_floor", TABLE))
    contact_floor = max(floor - .0043, baseline_bottom + min(0., depth))
    shift[2] += max(0., contact_floor - (grasp.position[2] + shift[2] + pad_bottom_offset(turned, width)))

    yaw_at_grasp = math.atan2(turned[1, 1], turned[0, 1])
    part_from_contact = turned.T @ (np.asarray(part["source"]) - grasp.position - shift)
    plan, first_lift, final_settle = [], True, True
    for knot in knots:
        phase = knot.phase
        if phase in ("approach", "pregrasp", "grasp", "close"):
            position = knot.position + shift
            if phase == "approach":
                position[2] = max(position[2], knot.position[2])
            command = profile["close"] if phase == "close" else profile["opening"]
            hold = profile["squeeze_steps"] if phase == "close" else knot.hold
            plan.append(Waypoint(phase, position, turned, command, hold))
            continue
        if phase == "lift" and first_lift:
            first_lift = False
            if profile["lift_pause"]:
                near = grasp.position + shift + [0., 0., .015]
                plan.append(Waypoint("lift", near, turned, profile["close"], profile["lift_pause"]))
        position, rotation = knot.position.copy(), knot.rotation
        if profile["lock_yaw"] and phase in (*LOADED, "release", "withdraw"):
            yaw = math.atan2(rotation[1, 1], rotation[0, 1])
            locked = axis_rotation(upward, yaw_at_grasp - yaw) @ rotation
            position += (rotation - locked) @ part_from_contact
            rotation = locked
        if phase in ("place", "release", "withdraw"):
            raise_by = profile["raise_release"]
            if part["destination"] == "hole":
                bottom = position[2] + pad_bottom_offset(rotation, width)
                raise_by = max(raise_by, TABLE + .116 - bottom)
            if part["destination"] == "tray":
                bottom = position[2] + pad_bottom_offset(rotation, width)
                raise_by = max(raise_by, TABLE + .0005 - bottom)
            position[2] += raise_by
        if phase == "place" and final_settle:
            final_settle = False
            if profile["settle"] and plan:
                prior = plan[-1]
                plan.append(replace(prior, phase="aligned", hold=profile["settle"]))
        command = profile["transport"] if phase in LOADED else knot.gripper
        hold = knot.hold
        if phase in ("release", "withdraw"):
            command = profile["release"]
        if phase == "release":
            hold = profile["release_dwell"]
        plan.append(Waypoint(phase, position, rotation, command, hold))

    compiled = motion.compile(plan)
    if not compiled:
        return False
    motion.plan, motion.cursor, motion.ticks = compiled, 0, 0
    motion.precise_release = False
    motion.release_aperture = None
    return True


def limit_carry(motion, limiter, profile, q, delta, previous, speed, acceleration):
    if profile and not profile.get("baseline", False) and motion.stage in LOADED:
        speed = min(speed, profile["carry_speed"])
        acceleration = min(acceleration, profile["carry_accel"])
    return limiter(q, delta, previous, speed, acceleration)


def empty_gate(motion, part, obs, phase, threshold):
    """Evaluate the empty jaw only after a learned profile has raised the palm."""
    if not getattr(motion, "learned_washer", False) or not part:
        return threshold, phase == "lift"
    clearance = float(obs["proprio"]["ee_pos"][2] - part["source"][2])
    if motion.stage in ("close", *LOADED, "aligned"):
        threshold = float(motion.gripper) + .0015
        if (motion.learned_washer is M16_TRAY_LONG and phase in ("carry", "transfer")
                and motion.stage in ("carry", "transfer")):
            # The unloaded jaw settles slightly below its command. During a long traverse,
            # an opening still at the command is insufficient evidence to drop the washer.
            threshold = float(motion.gripper) - .0015
    check = clearance >= .170 and phase in LOADED
    return threshold, check


def prepare_m16_tray(motion, part, attempt):
    """Prepare the validated M16 tray contact before stock preparation."""
    motion.learned_washer = None
    if not matches(part, 16, "tray"):
        return False
    travel = np.linalg.norm(np.asarray(part["source"][:2]) - part["target"][:2])
    long_carry = attempt == 0 and travel >= .48 and abs(part["axis"][2]) >= .94
    profiles = (M16_TRAY_LONG, M16_TRAY) if long_carry else (M16_TRAY,)
    for profile in profiles:
        source = shifted_source(part, profile)
        if motion.prepare(source, attempt) and tune_plan(motion, source, profile):
            motion.learned_washer = profile
            return True
    return False




def grip_evidence(vision, motion, part, obs, trigger):
    """Classify visible grip failure cues using only the request observations."""
    measured = float(obs["proprio"]["gripper"])
    command = float(motion.gripper)
    prediction = motion.held_prediction(part, obs)
    source = np.asarray(part["source"], dtype=float)
    height = 0. if prediction is None else float(prediction[0][2] - source[2])
    visible = None
    if prediction is not None and height > .060:
        visible = vision.grasp_status(obs, part, *prediction)
    failure = "unknown"
    if visible is True:
        failure = "still_held"
    elif trigger == "retry" and (height < .065 or visible is False):
        failure = "pickup"
    elif trigger == "lost" and prediction is not None:
        target = np.asarray(part["target"], dtype=float)
        near_target = np.linalg.norm(prediction[0][:2] - target[:2]) < .045
        if part["destination"] == "bolt" and near_target and motion.stage == "place":
            failure = "post_contact"
        else:
            failure = "carry_loss"
    return dict(branch=failure, stage=motion.stage, measured=measured, commanded=command,
                predicted_lift=height, visible=None if visible is None else bool(visible))


def select_profile(options, used, evidence):
    """Prefer verified full holds and avoid repeating the same kind of miss."""
    available = [option for option in options if option["profile"] not in used]
    pool = available or options
    branch = evidence.get("branch") if evidence else None
    if branch not in ("pickup", "carry_loss", "post_contact"):
        return pool[0]
    return max(pool, key=lambda option: (
        option["wins"] - .35 * option.get("failure_counts", {}).get(branch, 0),
        option["mean_score"], -option["profile"]))

def prepare_scoped_washer(motion, part, attempt, profiles, used, evidence):
    if not profiles:
        return False
    chosen = select_profile(profiles, used, evidence)
    used.add(chosen["profile"])
    parameters = chosen["parameters"]
    source = shifted_source(part, parameters)
    if not motion.prepare(source, attempt) or not tune_plan(motion, source, parameters):
        return False
    motion.learned_washer = parameters
    return True
