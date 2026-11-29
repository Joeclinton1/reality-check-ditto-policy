"""Calibrated RGB projection and geometric models for the public workcell."""
from dataclasses import dataclass
import itertools
import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

TABLE_Z = -0.187
SIDE_POSES = {
    "left": ([1.0258, .3027, .0043], [-.57209, .82018, -.00376], [-.09034, -.05846, .99419]),
    "right": ([1.1212, -.1976, .3731], [.43279, .90074, -.03695], [-.59615, .3167, .73777]),
}
TRAY = (-.0735, 0.)
BORES = {16: (.0072, .0035, .010), 24: (.0072, .086, .014), 30: (.0072, -.0825, .0175)}
POCKETS = {24: (.07735, -.0825, .105), 30: (.07735, .0775, .102), 36: (.07735, -.005, .100)}
FIXTURE_NOMINAL = np.array([.594, .009, -math.pi / 2])
SUPPORT_DIRS = np.stack([np.cos(np.arange(32) * math.tau / 32), np.sin(np.arange(32) * math.tau / 32)])
BLOCK_VERTICES = np.array(list(itertools.product((-.026, .125), (-.115, .115), (0., .115))))
# The front of the low tray is a closed rim. The interior height is irrelevant
# to the exterior silhouette.
TRAY_VERTICES = np.array(list(itertools.product((-.125, -.026), (-.115, .115), (0., .022))))
FIXTURE_VERTICES = np.concatenate([BLOCK_VERTICES, TRAY_VERTICES])

# Kind and size -> length (bolt) or thickness, across flats or outer diameter,
# and head thickness for bolts. Dimensions are from the public kit specification.
PARTS = {
    ("bolt", 16): (.050, .024, .010),
    ("bolt", 24): (.070, .036, .015),
    ("bolt", 30): (.100, .046, .0187),
    ("nut", 12): (.0108, .018, 0.),
    ("nut", 16): (.0148, .024, 0.),
    ("nut", 20): (.018, .030, 0.),
    ("nut", 24): (.0215, .036, 0.),
    ("nut", 30): (.0256, .046, 0.),
    ("nut", 36): (.031, .055, 0.),
    ("washer", 12): (.0025, .024, 0.),
    ("washer", 16): (.003, .030, 0.),
    ("washer", 20): (.003, .037, 0.),
    ("washer", 33): (.005, .060, 0.),
}


def yaw_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


@dataclass
class Camera:
    position: np.ndarray
    rotation: np.ndarray
    focal: float

    def project(self, points):
        local = (points - self.position) @ self.rotation
        return local[..., :2] * (self.focal / local[..., 2:3]) + [319.5, 179.5]

    def plane(self, pixels, height):
        rays = np.column_stack([(pixels - [319.5, 179.5]) / self.focal, np.ones(len(pixels))])
        rays = rays @ self.rotation.T
        return self.position + rays * ((height - self.position[2]) / rays[:, 2:3])


def _camera(pos, right, up, fovy):
    right = np.asarray(right) / np.linalg.norm(right)
    forward = np.cross(up, right)
    forward /= np.linalg.norm(forward)
    down = np.cross(forward, right)
    return Camera(np.asarray(pos), np.column_stack([right, down, forward]), 180 / math.tan(math.radians(fovy / 2)))


def wrist_camera(proprio):
    w, x, y, z = proprio["ee_quat"]
    palm = Rotation.from_quat([x, y, z, w]).as_matrix()
    mount = palm @ yaw_rotation(math.pi / 2)
    pos = np.asarray(proprio["ee_pos"]) + mount @ np.array([.0140, .1103, .0649 - .1314])
    return _camera(pos, mount @ [-1., 0., 0.], mount @ [0., .92388, .38268], 61.1)


def transform_fixture(points, pose):
    return np.asarray(points) @ yaw_rotation(pose[2]).T + [pose[0], pose[1], TABLE_Z]


def cyan(image):
    b, g, r = cv2.split(image.astype(np.int16))
    return ((g - r > 27) & (b - r > 31)).astype(np.uint8)


def fixture_hull(image):
    mask = cyan(image)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < 700:
        return None
    px = cv2.findNonZero((labels == largest).astype(np.uint8))
    return cv2.convexHull(px).reshape(-1, 2)


def _clipped_support(pixels):
    """Support of the visible polygon, including intersections at image edges."""
    if np.all((pixels >= 0) & (pixels <= [639, 359])):
        return np.max(pixels @ SUPPORT_DIRS, axis=0)
    hull = cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)
    bounds = np.array([[0., 0.], [639., 0.], [639., 359.], [0., 359.]], np.float32)
    _, visible = cv2.intersectConvexConvex(hull, bounds)
    if visible is None:
        return np.full(SUPPORT_DIRS.shape[1], 1000.)
    return np.max(visible.reshape(-1, 2) @ SUPPORT_DIRS, axis=0)


def estimate_geometry(current, proprio):
    wrist = wrist_camera(proprio)
    cameras = {"wrist": wrist}
    hull = fixture_hull(current["wrist"])
    if hull is None:
        return cameras, None
    extents = np.max(hull @ SUPPORT_DIRS, axis=0)

    def wrist_residual(pose):
        pixels = wrist.project(transform_fixture(FIXTURE_VERTICES, pose))
        return _clipped_support(pixels) - extents

    pose = least_squares(wrist_residual, FIXTURE_NOMINAL, loss="soft_l1", f_scale=2., diff_step=1e-4,
                         bounds=([.46, -.14, -2.3], [.73, .15, -.83])).x
    world = transform_fixture(FIXTURE_VERTICES, pose)
    for name, (p, x, y) in SIDE_POSES.items():
        cam = _camera(p, x, y, 54.9)
        side = fixture_hull(current[name])
        if side is None:
            continue
        side_extents = np.max(side @ SUPPORT_DIRS, axis=0)

        def adjusted(delta):
            return Camera(cam.position + .03 * delta[:3],
                          Rotation.from_rotvec(.06 * delta[3:]).as_matrix() @ cam.rotation, cam.focal)

        def side_residual(delta):
            pixels = adjusted(delta).project(world)
            support = _clipped_support(pixels) - side_extents
            return np.r_[support, .6 * delta]

        delta = least_squares(side_residual, np.zeros(6), loss="soft_l1", f_scale=2.,
                              bounds=(-3., 3.), max_nfev=35).x
        cameras[name] = adjusted(delta)
    return cameras, pose


def _ring(radius, segments, phase=0.):
    angle = np.arange(segments) * math.tau / segments + phase
    return radius * np.column_stack([np.cos(angle), np.sin(angle)])


def _bolt_section(radius, start, stop, n):
    yz = _ring(radius, n)
    return np.concatenate([np.column_stack([np.full(n, x), yz]) for x in (start, stop)])


def part_shape(key):
    kind, diameter = key
    length, width, head = PARTS[key]
    if kind == "bolt":
        half = (length + head) / 2
        return np.concatenate([_bolt_section(width / math.sqrt(3.), half - head, half, 6),
                               _bolt_section(diameter / 2000., -half, half - head, 12)])
    xy = _ring(width / math.sqrt(3.) if kind == "nut" else width / 2,
               6 if kind == "nut" else 16, math.pi / 6)
    return np.concatenate([np.column_stack([xy, np.full(len(xy), z)]) for z in (-length / 2, length / 2)])


SHAPES = {key: part_shape(key) for key in PARTS}
