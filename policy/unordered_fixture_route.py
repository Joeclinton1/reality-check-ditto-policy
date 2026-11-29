"""Plan both admissible orders for a pair of independent matching fixture placements."""
import numpy as np

from .arm import blend_rotation, rotation_error
from .motion import Waypoint, fixture_seat_size
from .tray_force_placement import body_samples, fixture_clearance


def matching_pair(policy, proposals, obs):
    canonical = obs.get("task_id") == "bolt_and_nut_to_fixture"
    if (policy.order_critical and not canonical) or len(proposals)!=2 or policy.expected_goals!=2:
        return False
    if any(p.get("support") or p.get("fixture_center") is None for p in proposals):
        return False
    roles={(p["kind"],p["size"],p["destination"],fixture_seat_size(p)) for p in proposals}
    return roles=={("bolt",16,"hole",16),("nut",30,"pocket",30)}


def can_bridge(motion, start, finish):
    if start.position[2]<.085 or finish.position[2]<.125 or min(start.gripper,finish.gripper)<.60:
        return False
    part=motion.active_part
    if part is None or part.get("fixture_center") is None:
        return False
    if not motion.obstacles or np.linalg.norm(rotation_error(finish.rotation,start.rotation))>1.50:
        return False
    fixture=np.asarray(part["fixture_center"])
    yaw=part["fixture_yaw"]
    for amount in np.linspace(0.,1.,9):
        p=start.position+amount*(finish.position-start.position)
        r=blend_rotation(start.rotation,finish.rotation,amount)
        k=Waypoint("withdraw",p,r,1.)
        if fixture_clearance(body_samples(k,.095),fixture,yaw)<.022:
            return False
        if not motion.clear_placed_parts(k):
            return False
    return True


def compress_carry(waypoints):
    if len(waypoints)<3:
        return waypoints
    out=[waypoints[0]]
    for i,middle in enumerate(waypoints[1:-1],1):
        before,after=out[-1],waypoints[i+1]
        skippable=(middle.phase=="carry" and before.phase in ("lift","carry")
                   and after.phase in ("carry","transfer") and not middle.hold
                   and min(before.position[2],middle.position[2],after.position[2])>.111
                   and abs(before.gripper-middle.gripper)<1.e-7 and abs(after.gripper-middle.gripper)<1.e-7)
        if skippable:
            line=after.position-before.position
            norm=line@line
            progress=float((middle.position-before.position)@line/max(norm,1.e-8))
            deviation=np.linalg.norm(middle.position-before.position-progress*line)
            rotation=blend_rotation(before.rotation,after.rotation,np.clip(progress,0.,1.))
            if (.05<progress<.95 and deviation<.006
                    and np.linalg.norm(rotation_error(middle.rotation,rotation))<.11):
                continue
        out.append(middle)
    out.append(waypoints[-1])
    return out

