"""Guarded wrist-clock correction for an edge-picked nut over a matching M24 pocket."""
import math

import numpy as np

from .arm import UP, axis_rotation, quat_rotation
from .motion import fixture_seat_size, nut_dimensions
from .pocket_yaw_control import rotate_release
from .pocket_yaw_vision import estimate, wrapped
from .relative_nut_placement import margin_for_pocket
from .vision import _decode


def update(policy, obs, phase, endpoint):
    part=policy.part
    motion=policy.motion
    if (part is None or (part["kind"],part["size"],part["destination"])!=("nut",24,"pocket")
            or fixture_seat_size(part)!=24 or abs(part["axis"][2])>.28
            or policy.staging_target is not None or policy.seating or motion.released
            or not policy.closed_checked or phase!="release" or not endpoint or motion.ticks
            or obs["step"]>755):
        return False
    visit=(obs["episode_id"],tuple(np.round(part["target"][:2],3)),policy.attempt)
    if getattr(policy,"m24_clock_visit",None)==visit:
        return False
    policy.m24_clock_visit=visit
    log=getattr(policy,"m24_clock_events",None)
    if log is None or getattr(policy,"m24_clock_episode",None)!=obs["episode_id"]:
        log=[]
        policy.m24_clock_events=log
        policy.m24_clock_episode=obs["episode_id"]
    marker=dict(step=obs["step"],attempt=policy.attempt,status="grip")
    log.append(marker)
    if not .21<float(obs["proprio"]["gripper"])<.40:
        return False
    prior=motion.held_prediction(part,obs)
    if prior is None or abs(prior[1][2,2])<.95:
        return False
    marker["status"]="tracking"
    if np.max(np.abs(motion.target-np.asarray(obs["proprio"]["joint_pos"])))>.046:
        return False
    marker["status"]="optics"
    image=_decode(obs["images"]["wrist"])
    if image is None:
        return False
    target_yaw=float(part["target_yaw"])
    fit=estimate(image,obs["proprio"],24,*prior,target_yaw,contact_phase=True)
    if (fit is None or fit["phase"]!="jaw" or fit["strength"]<.62 or fit["coverage"]<.85
            or fit["phase_margin"]<.095 or np.linalg.norm(fit["center_shift"])>.004):
        return False
    correction=wrapped(target_yaw-fit["yaw"])
    marker.update(status="clock",optical_fit=fit,yaw_delta_deg=math.degrees(correction))
    if abs(correction)<math.radians(17):
        return False
    palm=np.asarray(obs["proprio"]["ee_pos"])
    palm_rot=quat_rotation(obs["proprio"]["ee_quat"])
    release=next((k for _,k,end in motion.plan[motion.cursor:] if end and k.phase=="release"),None)
    if release is None:
        return False
    pivot=np.asarray(prior[0])+np.asarray(fit["center_shift"])*[.35,.35,0.]
    if np.linalg.norm((pivot-np.asarray(part["target"]))[:2])>.012:
        marker["status"]="center"
        return False
    # Rotate only about the held object's center, after the existing release
    # planner lifts away from the deck. Preserve the original release height.
    hold_to_release=release.rotation@palm_rot.T
    nominal_yaw=float(np.arctan2(prior[1][1,0],prior[1][0,0]))
    observed=axis_rotation(UP,wrapped(fit["yaw"]-nominal_yaw))@prior[1]
    at_release=hold_to_release@observed
    center=(release.position+hold_to_release@(pivot-palm))[:2]-np.asarray(part["target"][:2])
    width,_=nut_dimensions(24)
    before=margin_for_pocket(center,at_release,width,target_yaw,24)
    attempted=[]
    marker.update(status="margin",before_mm=1000*before,planned_turns=attempted)
    for degrees in (24.,18.,14.):
        limited=float(np.clip(correction,-math.radians(degrees),math.radians(degrees)))
        after=margin_for_pocket(center,axis_rotation(UP,limited)@at_release,width,target_yaw,24)
        if after<.00035 or after-before<.0005:
            continue
        trial=dict(turn_deg=math.degrees(limited),after_mm=1000*after)
        attempted.append(trial)
        if rotate_release(policy,obs,target_yaw-limited,pivot,matching_clock=True):
            marker["status"]="applied"
            return True
        marker["status"]="ik"
    return False

