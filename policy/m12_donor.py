"""RGB-conditioned M12 tray motion replay for two trained source regions."""
import numpy as np

from .washer_clearance import clear_pad_sweep


def prepare_m12_donor(motion, part, catalog):
    source = np.asarray(part["source"][:2])
    target = np.asarray(part["target"][:2])
    travel = target - source
    length = np.linalg.norm(travel)
    if length < .08:
        return False
    ranked = []
    for row in catalog:
        other = row["object"]
        demo_source = np.asarray(other["source"][:2])
        demo_target = np.asarray(other["target"][:2])
        change = demo_target - demo_source
        similarity = float(travel @ change) / (length * np.linalg.norm(change))
        source_error = np.linalg.norm(source - demo_source)
        target_error = np.linalg.norm(target - demo_target)
        if source_error > .145 or target_error > .125 or similarity < .82:
            continue
        rank = source_error + .5 * target_error + .08 * (1 - similarity)
        ranked.append((rank - .03 * row["episode_quality"], row))
    previous = motion.library
    try:
        for _, row in sorted(ranked, key=lambda candidate: candidate[0])[:3]:
            motion.library = [dict(row, retry_only=True)]
            if (motion.prepare(part, 1) and motion.reference_kind == "recorded retry"
                    and clear_pad_sweep(motion, part)):
                motion.precise_release = bool(row["profile_parameters"].get("precise_release"))
                return True
        return False
    finally:
        motion.library = previous
