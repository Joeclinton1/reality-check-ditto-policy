"""Fallbacks for a tray bolt after completion of a preceding goal."""

import math
import re

import numpy as np

from .arm import UP, frame
from .motion import Waypoint, along
from .vision import _RecoverySearch, _decode, _fit_source, _source_regions
from .vision_geometry import SHAPES, TABLE_Z, yaw_rotation


def _tray_bolt(part):
    return (part is not None and part["kind"] == "bolt" and part["size"] in (16, 30)
            and part["destination"] == "tray")


def _named_role(obs, proposal):
    size = proposal["size"]
    return len(re.findall(rf"\bM\s*{size}(?:x\d+)?\s+bolt\b", obs["instruction"], re.I)) == 1


def remember_tray_views(policy, obs, proposals):
    if policy.expected_goals != 2:
        return
    for proposal in proposals:
        if not _tray_bolt(proposal) or not _named_role(obs, proposal) or proposal.get("vision_error", 2.) > 1.3:
            continue
        size = proposal["size"]
        source = np.asarray(proposal["source"])
        previous = policy.tray_rebind_views.get(size)
        frame = obs["step"]
        if previous is None or np.linalg.norm(source - previous[0]) > .020:
            policy.tray_rebind_views[size] = source, frame, frame
        elif frame > previous[2]:
            policy.tray_rebind_views[size] = source, previous[1], frame


def stable_tray_rebind(policy, obs, goal, observed):
    if not _tray_bolt(goal) or not _named_role(obs, goal) or policy.expected_goals != 2:
        return None
    stable = policy.tray_rebind_views.get(goal["size"])
    if stable is None or stable[2] != obs["step"] or stable[2] - stable[1] < 12:
        return None
    matches = [p for p in observed if policy._same_skill(p, goal) and p.get("vision_error", 2.) <= 1.3]
    if len(matches) != 1:
        return None
    fit = matches[0]
    source = np.asarray(fit["source"])
    moved = np.linalg.norm(source[:2] - np.asarray(goal["source"][:2]))
    posture_changed = fit.get("source_pose") != goal.get("source_pose") and goal.get("vision_error", 0.) > .35
    if moved < .115 and not (moved > .014 and posture_changed):
        return None
    if np.linalg.norm(source - np.asarray(goal["target"])) < .075:
        return None
    geometry = {key: fit[key] for key in ("source", "axis", "source_rotation", "source_pose", "yaw", "vision_error")}
    return dict(goal, **geometry)


def rebranch_tray_bolt(policy, part):
    if (not _tray_bolt(part) or policy.expected_goals != 2 or not policy.motion.obstacles
            or policy.motion.gripper < .70):
        return False
    motion = policy.motion
    start = motion.target
    position, rotation = motion.arm.pose(start)
    neutral = np.array([.54, np.clip(part["source"][1] * .36, -.17, .17), .255])
    bearings = (0., math.pi / 2, -math.pi / 2)
    initial_part = motion.active_part
    for bearing in bearings:
        motion.active_part = None
        try:
            bridge = motion.compile([
                Waypoint("transit", position, rotation, 1.),
                Waypoint("transit", neutral, frame(-UP, along(bearing)), 1., 4),
            ])
        finally:
            motion.active_part = initial_part
        if not bridge:
            continue
        motion.target = bridge[-1][0]
        try:
            ready = motion.prepare(part, policy.attempt)
            if not ready and policy.attempt != 3:
                ready = motion.prepare(part, 3)
        finally:
            motion.target = start
        if ready:
            motion.plan = bridge + motion.plan
            motion.cursor = motion.ticks = 0
            return True
    return False



def is_tray_sequence(policy, obs, preceding):
    if policy.expected_goals != 2 or not policy.order_critical or preceding["destination"] != "tray":
        return False
    return any(_tray_bolt(p) and _named_role(obs, p) and not policy._same_skill(p, preceding)
               for p in policy.recovery_goals)


def distinct_tray_roles(policy, obs, known):
    if policy.expected_goals != 2:
        return known
    selected = []
    sizes = set()
    for goal in known:
        if _tray_bolt(goal) and _named_role(obs, goal):
            size = goal["size"]
            if size in sizes:
                continue
            sizes.add(size)
        selected.append(goal)
    return selected


def verify_tray_bolt(policy, obs, goal):
    if not _tray_bolt(goal) or not _named_role(obs, goal) or not is_tray_sequence(policy, obs, goal):
        return False
    if not any(policy._same_skill(goal,p) for p in policy.claimed_goals):
        return False
    vision = policy.vision
    fixture = vision.fixture
    if fixture is None:
        return False
    cameras = {n:c for n,c in vision.cameras.items() if n in ("left","right")}
    images = {n:_decode(obs["images"][n]) for n in cameras}
    if len(cameras) != 2 or any(image is None for image in images.values()):
        return False
    target = np.asarray(goal["target"])
    axis = np.asarray(goal["target_axis"])
    key = ("bolt", goal["size"])
    observed = _source_regions(cameras, images, vision.initial_images, fixture, height=.15)
    search = _RecoverySearch(target[:2],target,"tray","bolt","tray",axis,accept_placed=True)
    mode = "standing" if axis[2] > .90 else "flat"
    fit = _fit_source(key,cameras,observed,fixture,[],images,TABLE_Z+.004,search=search,pose_hint=mode)
    if fit is None or fit[0] > 1.15:
        return False
    _, _, position, rotation, _ = fit
    local = (SHAPES[key] @ rotation.T + position - [*fixture[:2], TABLE_Z]) @ yaw_rotation(fixture[2])
    return (local[:,0].min() > -.121 and local[:,0].max() < -.027
            and np.max(np.abs(local[:,1])) < .111)
