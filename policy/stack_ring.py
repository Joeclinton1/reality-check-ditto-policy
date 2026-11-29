"""RGB fit for a loose washer immediately above a fixture bore."""

import cv2
import numpy as np


def measure_ring(vision, obs, proposal):
    from .vision import _decode, cyan
    if vision.cameras is None:
        return None
    target = np.asarray(proposal["target"], dtype=float)
    grid = np.linspace(-.020, .020, 41)
    shifts = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    centers = np.repeat(target[None], len(shifts), axis=0)
    centers[:, :2] += shifts
    centers[:, 2] += .00135
    size = int(proposal["size"])
    od, inner = (.0185, .0105) if size == 20 else (.030, .017)
    radii = [inner - .003, inner + .002, .5 * (inner + od), od - .0012, od + .003]
    angles = np.linspace(0., 2*np.pi, 48, endpoint=False)
    axes = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    offsets = np.asarray(radii)[:,None,None] * axes
    scores = []
    for name, camera in vision.cameras.items():
        if name == "wrist":
            continue
        current = _decode(obs["images"][name])
        initial = vision.initial_images[name]
        # Isolate newly visible neutral metal and reject unchanged interior.
        d = current.astype(np.int16) - initial.astype(np.int16)
        brightness = current.mean(axis=2)
        metal = (~cyan(current).astype(bool)) & ((d.max(axis=2) > 12) | (d.mean(axis=2) < -50.))
        metal &= (np.ptp(current, axis=2) < 68) & (brightness > 48.)
        filtered = cv2.GaussianBlur(metal.astype(np.float32), (3, 3), .65)
        uv = np.rint(camera.project(centers[:,None,None,:] + offsets)).astype(int)
        uv[...,0] = np.clip(uv[...,0], 0, filtered.shape[1]-1)
        uv[...,1] = np.clip(uv[...,1], 0, filtered.shape[0]-1)
        bands = filtered[uv[...,1], uv[...,0]].mean(axis=2)
        score = bands[:,1:4].mean(axis=1) - .40 * bands[:,0] - .52 * bands[:,4]
        scores.append(score)
    if len(scores) != 2:
        return None
    summed = .5 * (scores[0] + scores[1])
    best = int(np.argmax(summed))
    confidence = [float(view[best]) for view in scores]
    disagreement = float(np.linalg.norm(shifts[np.argmax(scores[0])] - shifts[np.argmax(scores[1])]))
    if max(confidence) < .44 or min(confidence) < .075 or disagreement > .027:
        return None
    return centers[best], confidence
