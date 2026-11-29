"""Recheck a visually recovered raised first nut before dispatching the ordered bolt."""
import numpy as np
from .ordered_goal import role_slots
from .vision import _placement_clauses
from .motion import fixture_seat_size
from .late_recovery import _safe_view


def retry_raised_first_pocket(policy, obs, old):
    if (getattr(policy,"ordered_pocket_recheck",None)==obs["episode_id"]
            or not policy.order_critical or policy.attempt != 2 or obs["step"]>=585
            or not policy.motion.released
            or (old["kind"],old["size"],old["destination"])!=("nut",24,"pocket")
            or fixture_seat_size(old)!=24):
        return False
    instruction=obs["instruction"].lower()
    _,clauses=_placement_clauses(instruction)
    roles=role_slots(instruction,clauses)
    if len(roles)!=2 or roles[0][:3]!=("nut",24,"pocket") or roles[1][::2]!=("bolt","hole"):
        return False
    if np.linalg.norm(np.asarray(old["source"][:2])-old["target"][:2])>.065:
        return False
    fit=policy.vision.recover(obs,old)
    if fit is not None:
        delta=np.asarray(fit["source"])-np.asarray(old["target"])
        if (abs(fit["axis"][2])<.87 or fit.get("vision_error",99.)>=-2.
                or not (.004<delta[2]<.023 and np.linalg.norm(delta[:2])<.026)):
            fit=None
    scanned=getattr(policy,"ordered_pocket_scan",None)==obs["episode_id"]
    if not scanned and fit is not None:
        return False
    if fit is None:
        if scanned or not _safe_view(policy):
            return False
        policy.ordered_pocket_scan=obs["episode_id"]
        policy.part=old
        return True
    policy.ordered_pocket_recheck=obs["episode_id"]
    previous=policy.attempt
    policy.attempt=3
    policy.part=fit
    if policy._begin(fit,allow_staging=False):
        return True
    policy.part=None
    policy.attempt=previous
    return False

