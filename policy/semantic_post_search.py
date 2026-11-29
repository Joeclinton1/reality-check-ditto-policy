"""Jointly assign named rings to distinct upright supports from RGB fits."""

from itertools import product

import numpy as np

from . import vision


def find_posts(clauses, cameras, current, goal, fixture, detections, prior):
    named = [vision._named_sizes([clause]) for clause in clauses]
    if len(prior) >= len(clauses) or not 1 <= len(named) <= 2:
        return prior
    if any(len(names.get("bolt", ())) != 1 or len(names.get("washer", ())) != 1 for names in named):
        return prior
    target_blobs = vision._source_regions(cameras, goal, current, fixture)
    choices = []
    for names in named:
        ring_size, = names["washer"]
        bolt_size, = names["bolt"]
        key = ("washer", ring_size)
        if key not in vision.PARTS or ("bolt", bolt_size) not in vision.PARTS or not 0 <= ring_size - bolt_size <= 9:
            return prior
        source = vision._fit_source(key, cameras, detections, fixture, [], current)
        if source is None or source[0] > 4.:
            return prior
        head = vision.PARTS[("bolt", bolt_size)][2]
        targets = vision._fit_source(key, cameras, target_blobs, fixture, [source[2]], goal,
                                     vision.TABLE_Z + head, alternatives=True)
        candidates = []
        for target in targets:
            if target[0] > 11.5:
                continue
            anchor = vision._standing_anchor(bolt_size, target[2][:2], cameras, current)
            if anchor is None or anchor[1] > 9.:
                continue
            centre, residual = anchor
            if np.linalg.norm(centre - target[2][:2]) > .028:
                continue
            tip = vision._shaft_tip(bolt_size, centre, cameras, current)
            if tip is not None and np.linalg.norm(tip - centre) < .010:
                centre = tip
            xy = [*centre, float(target[2][2])]
            quality = float(source[0] + .55 * target[0] + 2.45 * residual)
            candidates.append((quality, {
                "kind": "washer", "size": ring_size, "destination": "bolt",
                "source": source[2].tolist(), "target": xy, "axis": [0., 0., 1.],
                "target_axis": [0., 0., 1.], "yaw": 0., "target_yaw": 0.,
                "source_rotation": source[3].tolist(), "target_rotation": target[3].tolist(),
                "fixture_yaw": float(fixture[2]), "fixture_center": [*fixture[:2], vision.TABLE_Z],
                "source_pose": source[4], "support": "bolt", "support_size": bolt_size,
                "vision_error": quality,
            }))
        choices.append(candidates)
    valid = []
    for pair in product(*choices):
        placements = [proposal for _, proposal in pair]
        if len(placements) == 2 and any(np.linalg.norm(np.subtract(placements[0][k][:2], placements[1][k][:2]))
                                       < .031 for k in ("source", "target")):
            continue
        valid.append((sum(score for score, _ in pair), placements))
    return min(valid, key=lambda item: item[0])[1] if valid else prior
