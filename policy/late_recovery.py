"""Bounded rescan of object placements after the active plan has been exhausted."""

import numpy as np

from .settings import release_option

from .motion import Waypoint
from .tray_goal_recovery import distinct_tray_roles, is_tray_sequence, stable_tray_rebind, verify_tray_bolt


def remember_goals(policy, proposals):
    for part in proposals:
        if not any(policy._same_goal(part, known) for known in policy.recovery_goals):
            policy.recovery_goals.append(part)


def _safe_view(policy):
    motion = policy.motion
    start, rotation = motion.arm.pose(motion.target)
    above = start.copy()
    above[2] = max(.26, start[2])
    for side in (-1., 1.):
        park = above.copy()
        park[1] = np.clip(park[1] + side * .17, -.36, .30)
        if abs(park[1] - start[1]) < .09:
            continue
        plan = motion.compile([
            Waypoint("reobserve", start, rotation, 1., 3),
            Waypoint("reobserve", above, rotation, 1.),
            Waypoint("reobserve", park, rotation, 1., 8),
        ])
        if plan:
            motion.plan = plan
            motion.cursor = motion.ticks = 0
            return True
    return False


def _obstruction(policy, observed, active):
    source = np.asarray(observed["source"])
    for part, centre, radius, height in policy.motion.obstacles:
        if policy._same_goal(active, part):
            continue
        clearance = max(.034, radius + .018)
        if np.linalg.norm(source[:2] - centre[:2]) < clearance and abs(source[2] - centre[2]) < height + .04:
            return True
    return False


def _rescan(policy, obs):
    current = policy._perceive(obs)
    known = list(policy.recovery_goals)
    prove_tray = release_option("RC_DITTO_TRAY_PROVE_PREDECESSOR") == "1"
    if prove_tray:
        known = distinct_tray_roles(policy, obs, known)
    if policy.order_critical and getattr(policy.vision, "order_count", 0):
        known = sorted((p for p in known if p.get("order_slot", -1) >= policy.order_slot),
                       key=lambda p: p["order_slot"])
        if known and known[0]["order_slot"] != policy.order_slot:
            return []
    found = []
    confirmed_predecessors = 0
    for index, goal in enumerate(known):
        status = policy.vision.placement_status(obs, goal)
        if (prove_tray and index == 0 and status is not True and goal["destination"] == "tray"
                and is_tray_sequence(policy, obs, goal)):
            if goal["kind"] == "bolt":
                if verify_tray_bolt(policy, obs, goal):
                    status = True
            elif goal["kind"] == "washer" and goal["size"] in (16,20,33):
                if (any(policy._same_skill(goal, p) for p in policy.claimed_goals)
                        and policy.vision.tray_contains_washer(obs, goal, ()) is not None):
                    status = True
        if status is True:
            policy._mark_placed(goal)
            confirmed_predecessors += 1
            continue
        target = np.asarray(goal["target"])
        prior = np.asarray(goal["source"])
        options = []
        for proposal in current:
            if not policy._same_goal(goal, proposal) or proposal.get("vision_error", 0.) > 1.5:
                continue
            source = np.asarray(proposal["source"])
            if np.linalg.norm(source - target) < .046 or np.linalg.norm(source[:2] - prior[:2]) > .15:
                continue
            if not _obstruction(policy, proposal, goal):
                options.append(proposal)
        candidate = min(options, key=lambda p: policy._association_cost(p, goal), default=None)
        if (candidate is None and status is not True and index > 0 and confirmed_predecessors == index
                and release_option("RC_DITTO_TRAY_SOURCE_REBIND") == "1"):
            replacement = stable_tray_rebind(policy, obs, goal, current)
            if replacement is not None and not _obstruction(policy, replacement, goal):
                candidate = replacement
        if candidate is None and goal["destination"] in ("hole", "pocket") and (status is False or not found):
            candidate = policy.vision.recover(obs, goal)
            if candidate is not None:
                distance = np.linalg.norm(np.asarray(candidate["source"][:2]) - target[:2])
                if distance > .050 or _obstruction(policy, candidate, goal):
                    candidate = None
        if candidate is None:
            placed = any(policy._same_goal(goal, part) for part, *_ in policy.motion.obstacles)
            if policy.order_critical and (status is False or not placed):
                break
            continue
        policy.motion.obstacles = [item for item in policy.motion.obstacles if not policy._same_goal(goal, item[0])]
        current = [proposal for proposal in current if np.linalg.norm(
            np.asarray(proposal["source"]) - np.asarray(candidate["source"])) > .035]
        found.append(dict(candidate, late_recovery_attempt=2 + policy.late_recovery_round))
        if policy.order_critical:
            # Restore known goals after the first confirmed missing placement. The
            # existing post-release verification will refresh their source poses.
            for remaining in known[index + 1:]:
                for proposal in current:
                    if (policy._same_goal(remaining, proposal) and proposal.get("vision_error", 0.) < 1.5
                            and policy.vision.placement_status(obs, remaining) is not True
                            and not _obstruction(policy, proposal, remaining)):
                        found.append(proposal)
                        break
            break
    return found


def recover_when_idle(policy, obs):
    if policy.motion.cursor < len(policy.motion.plan) or policy.verify_after is not None:
        policy.late_idle = None
        return
    if policy.late_observing:
        policy.late_observing = False
        policy.queue = _rescan(policy, obs)
        if policy.late_extra_rounds and policy.queue:
            available = 1200 - obs["step"]
            if available < 160 + 110 * (len(policy.queue) - 1):
                policy.queue = []
        policy.late_idle = None
        return
    if policy.queue or policy.part is not None or not policy.recovery_goals:
        policy.late_idle = None
        return
    step = obs["step"]
    if policy.late_idle is None:
        policy.late_idle = step
    if step - policy.late_idle < 32:
        return
    if step >= 780:
        if (release_option("RC_DITTO_LATE_ENDGAME") != "1"
                or not 800 <= step <= 980 or policy.late_extra_rounds >= 2
                or policy.expected_goals < 2 or policy.motion.gripper < .74
                or float(obs["proprio"]["gripper"]) < .74):
            return
        if max(abs(v) for v in obs["proprio"]["joint_vel"]) > .045:
            return
        policy.late_extra_rounds += 1
    elif policy.late_recovery_round >= 2:
        return
    policy.late_recovery_round += 1
    policy.late_observing = _safe_view(policy)
