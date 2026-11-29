"""Visual seat checks and controlled release for an M20 washer over the M16 bore."""
from dataclasses import replace
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def release_lead(motion, part, distance=.0032):
    """Reduce the small forward displacement measured during the release."""
    direction = np.asarray(part["target"][:2]) - np.asarray(part["source"][:2])
    length = float(np.linalg.norm(direction))
    if length < .10:
        return False
    offset = np.r_[-distance * direction / length, 0.]
    plan = [replace(knot, position=knot.position + offset)
            if knot.phase in ("place", "release", "withdraw") else knot
            for _, knot, endpoint in motion.plan if endpoint]
    updated = motion.compile(plan)
    if updated:
        motion.plan, motion.cursor, motion.ticks = updated, 0, 0
        return True
    return False


def measure_seat(vision, obs, part):
    """Fit an optically visible ring near the calibrated bore work plane."""
    from .vision import _decode, cyan
    from .vision_geometry import wrist_camera

    if vision.cameras is None or vision.fixture is None:
        return None
    cameras = {name: value for name, value in vision.cameras.items() if name in ("left", "right")}
    if len(cameras) != 2:
        return None
    view_data = []
    for name, camera in cameras.items():
        current = _decode(obs["images"][name])
        initial = vision.initial_images[name]
        if current is None:
            return None
        delta = current.astype(np.int16) - initial.astype(np.int16)
        metal = ((~cyan(current).astype(bool)) & ((delta.max(axis=2) > 12) | (delta.mean(axis=2) < -50.))
                 & (np.ptp(current, axis=2) < 68) & (current.mean(axis=2) > 48.))
        view_data.append((camera, cv2.GaussianBlur(metal.astype(np.float32), (3, 3), .65), 1.))
    target = np.asarray(part["target"], dtype=float)
    camera = wrist_camera(obs["proprio"])
    image = _decode(obs["images"]["wrist"])
    corners = target + [[-.031, -.031, 0.], [.031, .031, 0.], [-.031, .031, 0.], [.031, -.031, 0.]]
    pixels = camera.project(corners)
    if (image is not None and np.ptp(pixels, axis=0).min() > 17.
            and (pixels.min(axis=0) > [7, 7]).all() and (pixels.max(axis=0) < [632, 352]).all()):
        mask = ((~cyan(image).astype(bool)) & (np.ptp(image, axis=2) < 55) & (image.mean(axis=2) > 53.))
        view_data.append((camera, cv2.GaussianBlur(mask.astype(np.float32), (3, 3), .65), 2.))
    axis = np.arange(48) * math.tau / 48
    radii = [.0075, .0119, .0145, .0172, .021]
    rings = np.asarray(radii)[:, None, None] * np.column_stack([np.cos(axis), np.sin(axis), np.zeros(48)])
    rings[..., 2] = .0015
    plane = np.array([[0., 0.], [.244, 0.], [-.244, 0.], [0., .244], [0., -.244]])
    rotations = Rotation.from_euler("xy", plane).as_matrix()
    oriented = rings @ rotations[:, None].transpose(0, 1, 3, 2)
    grid = np.arange(-.016, .017, .002)
    x, y, z = np.meshgrid(grid, grid, (0., .002, .0045, .007), indexing="ij")
    centers = np.column_stack([x.ravel(), y.ravel(), z.ravel()]) + target
    by_plane = np.repeat(centers, len(rotations), axis=0)
    tiles = np.tile(np.arange(len(rotations)), len(centers))

    def scores(locations, indices):
        samples = locations[:, None, None, :] + oriented[indices]
        all_scores = []
        for camera, mask, _ in view_data:
            pixels = camera.project(samples).reshape(len(locations), -1, 2).astype(np.float32)
            values = cv2.remap(mask, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)
            bands = values.reshape(len(locations), len(radii), len(axis)).mean(axis=2)
            all_scores.append(bands[:, 1:4].mean(axis=1) - .40 * bands[:, 0] - .52 * bands[:, 4])
        return np.asarray(all_scores)

    coarse = scores(by_plane, tiles)
    weights = [entry[2] for entry in view_data]
    regularization = .020 * ((by_plane[:, 2] - target[2]) / .007) + .018 * (tiles != 0)
    best = int(np.argmax(np.average(coarse, axis=0, weights=weights) - regularization))
    chosen_plane = int(tiles[best])
    shifts = np.arange(-.0016, .0017, .0008)
    xx, yy = np.meshgrid(shifts, shifts, indexing="ij")
    fine = by_plane[best] + np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    refined = scores(fine, np.full(len(fine), chosen_plane))
    candidate = int(np.argmax(np.average(refined, axis=0, weights=weights)))
    certainty = refined[:, candidate]
    strong = np.argsort(certainty)[-2:]
    disagreement = np.linalg.norm(by_plane[int(np.argmax(coarse[strong[0]])), :2]
                                 - by_plane[int(np.argmax(coarse[strong[1]])), :2])
    if max(certainty) < .44 or min(certainty[strong]) < .080 or disagreement > .022:
        return None
    return dict(center=fine[candidate], rotation=rotations[chosen_plane],
                confidence=certainty.tolist(),
                offset=float(np.linalg.norm(fine[candidate, :2] - target[:2])),
                raised=float(fine[candidate, 2] - target[2]), tilted=bool(chosen_plane))


def retry_proposal(part, measurement):
    from .vision_geometry import TABLE_Z

    if measurement["offset"] > .021:
        return None
    center = measurement["center"]
    rotation = measurement["rotation"]
    return dict(part, source=center.tolist(), source_rotation=rotation.tolist(),
                axis=rotation[:, 2].tolist(), source_floor=TABLE_Z + .115, source_pose="flat")


def landing_profiles(profiles):
    """Lower the washer before opening while keeping IK's pad clearance."""
    return tuple(dict(option, parameters=dict(
        option["parameters"],
        raise_release=min(option["parameters"]["raise_release"], .004),
        release=1.,
        release_dwell=max(9, option["parameters"]["release_dwell"]),
    )) for option in profiles)
