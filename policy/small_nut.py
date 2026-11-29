"""Grasp and grip-check adjustments for M12–M20 nuts."""
from dataclasses import replace


def is_small_nut(part):
    return part is not None and part["kind"] == "nut" and int(part["size"]) <= 20


def softer_references(frames, part):
    if not is_small_nut(part):
        return frames
    close = .163 + .003 * (int(part["size"]) - 12)
    preopen = .60 if part.get("_wide_nut_retry") and abs(float(part["axis"][2])) < .35 else .33
    pickup_offset, release_offset = -.0005, -.004
    result = []
    for frame in frames:
        position = frame.position.copy()
        opening = frame.gripper
        if frame.phase in ("pregrasp", "grasp", "close"):
            position[2] += pickup_offset
        if frame.phase in ("place", "release"):
            position[2] += pickup_offset + release_offset
        if frame.phase in ("approach", "pregrasp", "grasp"):
            opening = preopen
        if frame.phase in ("close", "lift", "carry", "transfer", "place"):
            opening = close
        result.append(replace(frame, position=position, gripper=opening))
    return result


def empty_threshold(obs, part, threshold):
    if not is_small_nut(part):
        return threshold
    clearance = float(obs["proprio"]["ee_pos"][2]) - float(part["source"][2])
    # While the jaws settle, opening alone does not distinguish a small nut
    # from an empty close. Recheck after the palm has moved clear of the part.
    return 0. if clearance < .170 else min(threshold, .107)
