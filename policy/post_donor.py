"""Replay a successful long-carry reference when the observed scene is similar."""
import numpy as np


def prepare_post_donor(motion, part, donors):
    source = np.asarray(part["source"][:2])
    target = np.asarray(part["target"][:2])
    direction = target - source
    length = np.linalg.norm(direction)
    if length < .39:
        return False
    matches = []
    for record in donors:
        obj = record["object"]
        if obj["size"] != part["size"] or obj.get("support_size") != part.get("support_size"):
            continue
        demo_source = np.asarray(obj["source"][:2])
        demo_target = np.asarray(obj["target"][:2])
        distance = np.linalg.norm(demo_source - source)
        end_distance = np.linalg.norm(demo_target - target)
        demo_direction = demo_target - demo_source
        alignment = (direction @ demo_direction) / (length * np.linalg.norm(demo_direction))
        if distance > .14 or end_distance > .26 or alignment < .86:
            continue
        rank = distance + .5 * end_distance + .1 * (1. - alignment)
        matches.append((rank - .04 * record.get("episode_quality", 0.), record))
    if not matches:
        return False
    original = motion.library
    try:
        for _, record in sorted(matches, key=lambda row: row[0])[:2]:
            motion.library = [dict(record, retry_only=True)]
            if motion.prepare(part, 1) and motion.reference_kind == "recorded retry":
                motion.learned_washer = record["profile_parameters"]
                return True
        return False
    finally:
        motion.library = original
