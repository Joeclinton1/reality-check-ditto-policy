"""Use a limited pad opening when the predicted full-opening sweep touches the deck."""
import numpy as np

from .arm import TABLE
from .motion import Waypoint, fixture_seat_size, part_grasp_width
from .tray_force_placement import body_samples, fixture_clearance


class BoltBoreRelease:
    def __init__(self):
        self.events=[]
        self.seen=set()
        self.episode=None

    def apply(self,policy,obs,phase):
        part,motion=policy.part,policy.motion
        if (phase!="release" or part is None or not policy.closed_checked or policy.seating
                or motion.ticks or policy.staging_target is not None
                or (part["kind"],part["size"],part["destination"])!=("bolt",16,"hole")
                or part.get("support") or fixture_seat_size(part)!=16 or part.get("fixture_center") is None):
            return False
        xy=np.asarray(part["target"][:2])
        if any(other.get("support")=="washer" and np.linalg.norm(np.asarray(other["target"][:2])-xy)<.016
               for other in policy.recovery_goals):
            return False
        if self.episode!=obs["episode_id"]:
            self.episode=obs["episode_id"]
            self.seen.clear()
        key=(tuple(np.round(xy,3)),policy.attempt)
        if key in self.seen:
            return False
        self.seen.add(key)
        grip=float(obs["proprio"]["gripper"])
        if not .115<=grip<=.237:
            return False
        endpoints=[k for _,k,end in motion.plan[motion.cursor:] if end]
        if not endpoints or endpoints[0].phase!="release":
            return False
        old=endpoints[0]
        if old.position[2]>-.030 or abs(old.rotation[2,2])>.55 or old.gripper<.65:
            return False
        clearance=fixture_clearance(body_samples(old,part_grasp_width(part)),
                                    np.asarray(part["fixture_center"]),part["fixture_yaw"])
        if not -.014<=clearance<-.004:
            return False
        prior=motion.held_prediction(part,obs)
        if prior is None:
            return False
        center,rotation=prior
        axis=rotation[:,0]
        axis=axis if axis[2]>=0 else -axis
        tip=center-.030*axis
        observed_depth=TABLE+.115-tip[2]
        lateral=np.linalg.norm(tip[:2]-xy)
        if not -.019<=observed_depth<=.022 or lateral>.011 or axis[2]<.970:
            return False
        # Keep the jaws above separation width while avoiding the large full-open sweep.
        opening=float(max(.29,grip+.065))
        alternate=[Waypoint(k.phase,k.position,k.rotation,opening if k.phase in ("release","separate","withdraw")
                            else k.gripper,k.hold) for k in endpoints]
        closed=Waypoint("place",old.position,old.rotation,motion.gripper,6)
        compiled=motion.compile([closed,*alternate])
        if not compiled:
            return False
        motion.plan=motion.plan[:motion.cursor]+compiled
        motion.ticks=0
        motion.release_aperture=None
        motion.precise_release=False
        self.events.append(dict(step=obs["step"],action="partial_release",opening=opening,
                                clearance=clearance,depth=observed_depth,radial=float(lateral)))
        return True
