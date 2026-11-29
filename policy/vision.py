"""Recover goal-conditioned fastener poses from the policy RGB views."""
import base64
from dataclasses import dataclass
import math
import re

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from .settings import release_option
from .ordered_goal import bind_roles, role_slots
from .vision_geometry import (BORES, PARTS, POCKETS, SHAPES, SUPPORT_DIRS,
                              TABLE_Z, TRAY, cyan, estimate_geometry,
                              transform_fixture, wrist_camera, yaw_rotation, _clipped_support)


def _decode(encoded):
    return cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)


def _source_masks(current, goal):
    # A part is lighter and less chromatic than most wood, whereas its
    # cast shadow reduces brightness. Cyan replacement detects leaning parts.
    a, b = current.astype(np.int16), goal.astype(np.int16)
    d = a - b
    delta_b, delta_g, delta_r = cv2.split(d)
    bright = (delta_b > 10) & (d.mean(axis=2) > 12)
    neutral = (delta_b > 3) & (delta_b - delta_r > 9) & (delta_g > -3)
    bright = (bright | neutral) & ~cyan(current).astype(bool)
    replace = cyan(goal).astype(bool) & ~cyan(current).astype(bool) & (abs(d).max(axis=2) > 32)
    return (bright | replace).astype(np.uint8)


def _goal_mask(current, goal):
    diff = abs(current.astype(np.int16) - goal.astype(np.int16)).max(axis=2)
    return cyan(current).astype(bool) & ~cyan(goal).astype(bool) & (diff > 30)


def _blobs(mask, filter_mask):
    mask = mask & filter_mask
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 9 or w < 3 or h < 2 or area > 3800:
            continue
        yi, xi = np.nonzero(labels[y:y+h, x:x+w] == index)
        points = np.column_stack([xi+x, yi+y])
        major = np.linalg.svd(points - centers[index], full_matrices=False)[2][0]
        blobs.append((centers[index], major, np.max(points @ SUPPORT_DIRS, axis=0), area, points))
    return sorted(blobs, key=lambda b: b[3], reverse=True)[:12]


def _source_regions(cameras, current, goal, fixture, height=.13):
    source = {}
    for name, camera in cameras.items():
        # The same fixed workbench bounds apply to every supported part.
        region = np.array([[x, y, z] for x in (.31, 1.01) for y in (-.60, .55)
                           for z in (TABLE_Z, TABLE_Z + height)])
        outline = cv2.convexHull(np.round(camera.project(region)).astype(np.int32))
        keep = np.zeros(current[name].shape[:2], np.uint8)
        cv2.fillConvexPoly(keep, outline, 1)
        mask = _source_masks(current[name], goal[name])
        # A goal in the fixture can produce lighting differences around the
        # part. Mask those directly in front of newly grey goal pixels.
        new = _goal_mask(current[name], goal[name]).astype(np.uint8)
        keep &= 1 - cv2.dilate(new, np.ones((3, 3), np.uint8))
        source[name] = _blobs(mask, keep)
    return source


def _part_pose(key, params, mode, floor=TABLE_Z, fixture=None):
    x, y, yaw, tilt = params
    kind, size = key
    if kind == "bolt":
        if mode == "standing":
            rotation = yaw_rotation(yaw) @ Rotation.from_euler("y", math.pi / 2).as_matrix()
        elif mode == "leaning":
            rotation = yaw_rotation(yaw) @ Rotation.from_euler("y", tilt).as_matrix()
        else:
            length, width, _ = PARTS[key]
            pitch = -math.asin((width / 2 - size / 2000.) / length)
            rotation = yaw_rotation(yaw) @ Rotation.from_euler("y", pitch).as_matrix()
    elif mode == "edge":
        rotation = yaw_rotation(yaw) @ Rotation.from_euler("y", tilt).as_matrix()
    else:
        rotation = yaw_rotation(yaw)
    shape = SHAPES[key] @ rotation.T
    origin = np.array([x, y, floor - np.min(shape[:, 2])])
    if mode == "leaning" and fixture is not None:
        direction = yaw_rotation(fixture[2])[:2, 0]
        # A leaning shank tip touches the outer block face. Enforce contact
        # in metres so a clipped view cannot pull the bolt through that face.
        shape_extent = float(np.min(shape[:, :2] @ direction))
        signed_contact = (origin[:2] - fixture[:2]) @ direction + shape_extent
        origin[:2] += (.125 - signed_contact) * direction
    return origin, rotation, shape + origin


def _initializations(key, blob, camera, fixture, floor=TABLE_Z):
    centre, major, _, _, _ = blob
    kind, _ = key
    length, width, head = PARTS[key]
    modes = ["flat"] if kind == "washer" else (["flat", "edge"] if kind == "nut" else ["flat", "standing", "leaning"])
    for mode in modes:
        height = (width if kind == "bolt" or mode == "edge" else length) / 2
        if mode in ("standing", "leaning"):
            height = (length + head) / 2
        xy = camera.plane(np.array([centre, centre + major * 10]), floor + height)
        x, y = xy[0, :2]
        if not .27 < x < 1.04 or abs(y) > .58:
            continue
        delta = xy[1] - xy[0]
        principal = math.atan2(delta[1], delta[0])
        if kind == "bolt" and mode == "flat":
            directions = [principal, principal + math.pi]
        elif mode == "leaning":
            # Toward the head points out of the block, along fixture +X.
            directions = [fixture[2]]
        elif mode == "edge":
            directions = [principal + math.pi / 2, principal]
        elif kind == "nut":
            directions = [principal + angle for angle in (0., math.pi / 9., 2 * math.pi / 9.)]
        else:
            directions = [0.]
        tilt = (math.pi / 2 if mode == "edge" else 1.01)
        for angle in directions:
            yield mode, np.array([x, y, angle, tilt])


def _blob_match(camera, shape, blobs):
    pixels = camera.project(shape)
    pred = _clipped_support(pixels)
    match = None
    if blobs:
        rms = [np.sqrt(np.mean((pred - blob[2]) ** 2)) for blob in blobs]
        index = np.argmin(rms)
        match = (rms[index], blobs[index])
    return match


def _silhouette_similarity(pixels, points, key):
    """Score agreement of the footprint including the head and shaft profile."""
    lo = np.maximum(0, np.floor(np.minimum(pixels.min(axis=0), points.min(axis=0))).astype(int) - 2)
    hi = np.minimum([640, 360], np.ceil(np.maximum(pixels.max(axis=0), points.max(axis=0))).astype(int) + 2)
    shape = tuple((hi - lo)[::-1])
    if not all(3 <= size <= 200 for size in shape):
        return 0.
    predicted = np.zeros(shape, np.uint8)
    sections = [pixels[:12], pixels[12:]] if key[0] == "bolt" else [pixels]
    for section in sections:
        hull = cv2.convexHull(np.round((section - lo) * 16).astype(np.int32))
        cv2.fillConvexPoly(predicted, hull, 1, shift=4)
    observed = np.zeros(shape, np.uint8)
    xy = points - lo
    observed[xy[:, 1], xy[:, 0]] = 1
    contours, _ = cv2.findContours(observed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(observed, contours, -1, 1, cv2.FILLED)
    intersection = np.count_nonzero(predicted & observed)
    return intersection / max(1, np.count_nonzero(predicted | observed))


def _opening_score(key, origin, rotation, cameras, images):
    """Find the contrast between a nut's visible threaded bore and its rim."""
    if key[0] != "nut":
        return 0.
    thickness, width, _ = PARTS[key]
    axis = rotation[:, 2]
    score = 0.
    for name, camera in cameras.items():
        ray = camera.position - origin
        facing = np.dot(ray, axis) / np.linalg.norm(ray)
        if abs(facing) < .27:
            continue
        angles = np.arange(12) * math.tau / 12
        direction = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(12)])
        centre = origin + axis * math.copysign(thickness / 2 - .002, facing)
        inner = camera.project(centre + direction @ rotation.T * (key[1] * .00027))
        rim = camera.project(centre + direction @ rotation.T * (width * .43))
        px = np.rint(np.concatenate([inner, rim])).astype(int)
        if np.min(px) < 0 or (px[:, 0] >= 640).any() or (px[:, 1] >= 360).any():
            continue
        rgb = images[name][px[:, 1], px[:, 0]].mean(axis=1)
        contrast = (np.median(rgb[12:]) - np.quantile(rgb[:12], .35)) / 47.
        score = max(score, np.clip(contrast, 0., 1.9) * (abs(facing) ** .5))
    return score


@dataclass
class _RecoverySearch:
    centre: np.ndarray
    target: np.ndarray
    destination: str
    kind: str
    support: str
    target_axis: np.ndarray
    accept_placed: bool = False
    radius: float = .125

    def accepts(self, origin, fixture_local, mode):
        if np.linalg.norm(origin[:2] - self.centre) > self.radius:
            return False
        x, y = fixture_local
        on_deck = -.029 < x < .127 and abs(y) < .117
        in_tray = -.123 < x < -.026 and abs(y) < .113
        if self.support == "deck" and not on_deck:
            return False
        if self.support == "tray" and not in_tray:
            return False
        if self.support == "table" and (on_deck or in_tray):
            return False
        if self.accept_placed:
            return in_tray
        if self.destination == "tray" and in_tray:
            return self.kind == "bolt" and self.target_axis[2] > .75 and mode != "standing"
        tolerance = .005 if self.destination == "pocket" else .007
        near_axis = np.linalg.norm(origin[:2] - self.target[:2]) < tolerance
        already_seated = near_axis and (self.destination == "pocket" or abs(origin[2] - self.target[2]) < .006)
        return not already_seated


def _fit_source(key, cameras, detections, fixture, already_used, images, floor=TABLE_Z,
                search=None, alternatives=False, pose_hint=None, bolt_polarity=False):
    hypotheses = []
    def contact_terms(params):
        return [52. * math.sin(params[2] - fixture[2]), 25. * (params[3] - 1.0)]

    shape_radius = max(np.linalg.norm(SHAPES[key], axis=1))
    for name, camera in cameras.items():
        for blob in detections[name]:
            if blob[3] < 11:
                continue
            for mode, start in _initializations(key, blob, camera, fixture, floor):
                if pose_hint is not None and mode != pose_hint:
                    continue
                if search is not None and (np.linalg.norm(start[:2] - search.centre) > .155 or mode == "leaning"):
                    continue
                if any(np.linalg.norm(start[:2] - xyz[:2]) < .039 for xyz in already_used):
                    continue

                def loss(params):
                    _, _, shape = _part_pose(key, params, mode, floor, fixture)
                    pixels = camera.project(shape)
                    support = _clipped_support(pixels) - blob[2]
                    regularizer = contact_terms(params) if mode == "leaning" else []
                    return np.r_[support, regularizer, .5 * (params[3] - start[3])]

                raw = loss(start)
                if np.sqrt(np.mean(raw ** 2)) > 55.:
                    continue
                yaw_limit = .14 if mode == "leaning" else math.pi / 3
                tilt_limit = .075 if mode == "edge" else .28
                lo = start + [-shape_radius, -shape_radius, -yaw_limit, -tilt_limit]
                hi = start + [shape_radius, shape_radius, yaw_limit, tilt_limit]
                match = least_squares(loss, start, bounds=(lo, hi), max_nfev=16, loss="soft_l1", f_scale=2.)
                origin, rotation, shape = _part_pose(key, match.x, mode, floor, fixture)
                local = (origin[:2] - fixture[:2]) @ yaw_rotation(fixture[2])[:2, :2]
                if any(np.linalg.norm(origin[:2] - xyz[:2]) < .033 for xyz in already_used):
                    continue
                if search is None:
                    if -.118 < local[0] < .122 and abs(local[1]) < .112:
                        continue
                elif not search.accepts(origin, local, mode):
                    continue
                silhouette = camera.project(shape)
                scale = np.linalg.norm(np.ptp(silhouette, axis=0))
                if scale < 6:
                    continue
                score = np.sqrt(np.mean(loss(match.x) ** 2))
                others = []
                for other_name, other_cam in cameras.items():
                    if other_name == name:
                        continue
                    result = _blob_match(other_cam, shape, detections[other_name])
                    if result is not None and result[0] < min(16., 3. + scale * .27):
                        others.append((other_cam, result[1], result[0]))
                if search is not None and not others:
                    continue
                consensus = sum(max(0., 1. - val / 14.) for _, _, val in others)
                small_blob_penalty = max(0., 1. - blob[3] / 45.) * 2.
                similarity = _silhouette_similarity(silhouette, blob[4], key)
                score = score / max(9., scale) * 30. - 3.2 * consensus + small_blob_penalty + 3.5 * (1. - similarity)
                if mode == "leaning" and consensus >= .3:
                    score -= .72
                score -= 1.7 * _opening_score(key, origin, rotation, cameras, images)
                if key[0] == "nut":
                    # A second side view distinguishes an edge-on nut from
                    # a flat object whose silhouette matches one projection.
                    score -= sum(2.5 * _silhouette_similarity(cam.project(shape), other[4], key)
                                 for cam, other, _ in others)
                hypotheses.append((score, key, mode, match.x, blob, camera, others))

    if not hypotheses:
        return [] if alternatives else None
    hypotheses.sort(key=lambda h: h[0])
    candidate_limit = 12 if key[0] == "nut" else (10 if alternatives or bolt_polarity else 1)
    candidates = []
    seen = []
    for score, key, mode, params, blob, primary, others in hypotheses:
        if any(mode == other_mode and np.linalg.norm(params[:2] - other[:2]) < .004 and
               abs(math.sin(params[2] - other[2])) < .13 and
               (not bolt_polarity or math.cos(params[2] - other[2]) > 0.)
               for other_mode, other in seen):
            continue
        seen.append((mode, params))

        def joint_loss(p):
            _, _, shape = _part_pose(key, p, mode, floor, fixture)
            res = [_clipped_support(primary.project(shape)) - blob[2]]
            for cam, other, error in others:
                weight = 1. / (1 + error / 9.)
                residual = _clipped_support(cam.project(shape)) - other[2]
                res.append(weight * residual)
            if mode == "leaning":
                res.append(contact_terms(p))
            return np.concatenate(res)

        yaw_radius = .06 if mode == "leaning" else (.58 if key[0] == "nut" else .25)
        tilt_radius = .025 if mode == "edge" else .13
        limits = np.array([.017, .017, yaw_radius, tilt_radius])
        refined = least_squares(joint_loss, params, max_nfev=22, loss="soft_l1", f_scale=2.,
                                bounds=(params - limits, params + limits))
        origin, rotation, shape = _part_pose(key, refined.x, mode, floor, fixture)
        local = (origin[:2] - fixture[:2]) @ yaw_rotation(fixture[2])[:2, :2]
        if search is not None and not search.accepts(origin, local, mode):
            continue
        if mode == "standing" and search is None and floor == TABLE_Z:
            tip = _shaft_tip(key[1], origin[:2], cameras, images)
            if tip is not None:
                origin[:2] += .80 * (tip - origin[:2])
        if all(np.linalg.norm(origin[:2] - xyz[:2]) > .033 for xyz in already_used):
            if key[0] == "nut" or bolt_polarity:
                errors = []
                similarity = []
                for name, cam in cameras.items():
                    projected = cam.project(shape)
                    if np.count_nonzero(np.all((projected >= 0) & (projected <= [639, 359]), axis=1)) < 6:
                        continue
                    if cam is primary:
                        observed = blob
                    else:
                        match = _blob_match(cam, shape, detections[name])
                        if match is None or match[0] > 20.:
                            continue
                        observed = match[1]
                    scale = np.linalg.norm(np.ptp(projected, axis=0))
                    err = _clipped_support(projected) - observed[2]
                    errors.append(np.sqrt(np.mean(err ** 2)) / max(10., scale) * 30.)
                    similarity.append(_silhouette_similarity(projected, observed[4], key))
                if not similarity or (bolt_polarity and len(similarity) != 2):
                    continue
                fit = np.mean(errors) + 4. * (1. - np.mean(similarity)) - 5.3 * sum(similarity)
                if len(similarity) == 1:
                    fit += .9
                score = fit - 2.3 * _opening_score(key, origin, rotation, cameras, images)
            candidates.append((score, key, origin, rotation, mode))
        if len(seen) >= candidate_limit:
            break
    candidates.sort(key=lambda item: item[0])
    if not alternatives:
        return candidates[0] if candidates else None
    distinct = []
    for item in candidates:
        if all(np.linalg.norm(item[2][:2] - other[2][:2]) > .026 for other in distinct):
            distinct.append(item)
    return distinct[:5]


def _seat_score(cameras, masks, fixture, local, radius):
    point = transform_fixture(np.array([local]), fixture)
    score = 0.
    for name, mask in masks.items():
        if name not in cameras:
            continue
        camera = cameras[name]
        centre = camera.project(point)[0]
        px_radius = np.linalg.norm(camera.project(point + [.0, radius, 0])[0] - centre)
        px_radius = max(5.0, px_radius)
        y, x = np.nonzero(mask)
        distance = np.hypot(x-centre[0], y-centre[1])
        score += np.exp(-.5 * (distance / px_radius) ** 2).sum() / px_radius
    return score


_TRAY_WORDS = r"\b(?:in|into|to|onto|inside) (?:the |a )?tray\b"
_SEAT_WORDS = r"\b(?:holes?|bores?|pockets?)\b"
_KIND_WORDS = r"\b(?:bolt|nut|washer)s?\b"
_ANCHOR_WORDS = r"\b(?:(?:standing|upright) bolt|shank|bolt head|(?:on|over|onto|around) (?:the |a )?(?:m\d+ )?bolt)\b"


def _placement_clauses(instruction):
    # A nearby tray can identify the source object without naming a destination.
    text = re.sub(r"\b(?:near(?:er|est)?|closest|next) +(?:(?:to|from) +)?(?:the )?tray",
                  "near fixture", instruction)
    text = re.sub(r"\b(?:farther|farthest) +(?:(?:to|from) +)?(?:the )?tray",
                  "far from fixture", text)
    text = re.sub(r"\bbolt[ -]+(?:holes?|bores?)\b", "hole", text)
    clauses = []
    for segment in re.split(r"[,.] +|\b(?:then|before|after(?: that)?)\b", text):
        left, join, right = segment.partition(" and ")
        destination = _TRAY_WORDS + "|" + _SEAT_WORDS + "|" + _ANCHOR_WORDS
        distinct = re.search(destination, left) and re.search(destination, right)
        explicit = re.match(r"\s*(?:put|seat|place|insert|position|stand|move|drop|carry|set)\b", right)
        if join and (distinct or explicit):
            clauses.extend([left, right])
        else:
            clauses.append(segment)
    return text, clauses


def _clause_kinds(clauses, destination, fallback):
    specific = set()
    for clause in clauses:
        if re.search(destination, clause):
            specific.update(hit.group().rstrip("s") for hit in re.finditer(_KIND_WORDS, clause))
    return [kind for kind in fallback if kind in specific] if specific else fallback


def _named_sizes(clauses):
    sizes = {}
    for clause in clauses:
        for size, kind in re.findall(r"\bm(\d+) +(bolt|washer|nut)s?\b", clause):
            sizes.setdefault(kind, set()).add(int(size))
    return sizes


def _named_seats(clauses):
    seats = {}
    for clause in clauses:
        seat = re.search(r"\bm(\d+) +(holes?|bores?|(?:hex )?pockets?)\b", clause)
        role = re.search(_KIND_WORDS, clause)
        if seat and role:
            kind = role.group().rstrip("s")
            destination = "pocket" if "pocket" in seat.group(2) else "hole"
            sizes = _named_sizes([clause]).get(kind, set())
            seats.setdefault((kind, destination), {})[int(seat.group(1))] = sizes
    return seats


def _seat_keys(kind, destination, seat, named, declared):
    seats = named.get((kind, destination))
    if seats is not None and seat not in seats:
        return []
    sizes = seats.get(seat, set()) if seats else set()
    if not sizes and len(declared.get(kind, set())) == 1:
        sizes = declared[kind]
    if kind != "washer":
        if not sizes:
            return [(kind, seat)]
        return [(kind, size) for size in sorted(sizes) if (kind, size) in PARTS]
    return [key for key in PARTS if key[0] == kind and (not sizes or key[1] in sizes)]


def _targets(cameras, current, goal, fixture, instruction):
    """Match newly occupied regions against the public fixture seats."""
    masks = {name: _goal_mask(current[name], goal[name]) for name in cameras}
    text, clauses = _placement_clauses(instruction)
    selector = [kind for kind in ("bolt", "nut", "washer") if re.search(r"\b" + kind + r"s?\b", text)]
    if not selector:
        selector = ["bolt", "nut", "washer"]
    want_tray = bool(re.search(_TRAY_WORDS, text))
    want_seats = bool(re.search(_SEAT_WORDS, text))
    tray_kinds = _clause_kinds(clauses, _TRAY_WORDS, selector)
    seat_kinds = _clause_kinds(clauses, _SEAT_WORDS, selector)
    named = _named_seats(clauses)
    declared = _named_sizes([clause for clause in clauses if re.search(_SEAT_WORDS, clause)])
    stack = bool(re.search(r"\bthrough (?:the washer|it|its)\b", text))
    if stack and "washer" in selector and "bolt" in selector:
        seat_kinds = list({*seat_kinds, "washer", "bolt"})
    targets = []
    if want_seats or not want_tray:
        if "nut" in seat_kinds:
            scores = [(size, _seat_score(cameras, masks, fixture, (x, y, .115), .026))
                      for size, (x, y, _) in POCKETS.items()]
            best = max(score for _, score in scores)
            for size, score in scores:
                keys = _seat_keys("nut", "pocket", size, named, declared)
                if keys and score > max(1.7, 0. if named.get(("nut", "pocket")) else best * .28):
                    x, y, floor = POCKETS[size]
                    key = keys[0]
                    local = (x, y, floor + PARTS[key][0] / 2.)
                    targets.append((key, "pocket", local, yaw_rotation(fixture[2] + math.pi / 6), score))
        if "bolt" in seat_kinds or "washer" in seat_kinds:
            scores = [(size, _seat_score(cameras, masks, fixture, (x, y, .115), .016))
                      for size, (x, y, _) in BORES.items()]
            best = max(score for _, score in scores)
            for size, score in scores:
                known = any(size in named.get((kind, "hole"), {}) for kind in ("bolt", "washer"))
                if score < max(1.3, 0. if known else best * .32):
                    continue
                x, y, radius = BORES[size]
                washer_keys = _seat_keys("washer", "hole", size, named, declared) if "washer" in seat_kinds else []
                bolt_keys = _seat_keys("bolt", "hole", size, named, declared) if "bolt" in seat_kinds else []
                if washer_keys:
                    targets.append((washer_keys, "hole", (x, y, .115), yaw_rotation(fixture[2]), score))
                if bolt_keys:
                    key = bolt_keys[0]
                    length, width, head = PARTS[key]
                    sink = np.clip(radius + .008 - width / math.sqrt(3.), 0., .008)
                    surface = .115 if stack and washer_keys else .115 - sink
                    local = (x, y, surface - (length - head) / 2)
                    targets.append((key, "hole", local, Rotation.from_euler("y", -math.pi / 2).as_matrix(), score))
    if "wrist" in cameras and (want_tray or not targets or not want_seats):
        tray_clauses = [clause for clause in clauses if re.search(_TRAY_WORDS, clause)]
        targets.extend(_tray_goal_hypotheses(cameras["wrist"], masks["wrist"], fixture, tray_kinds, tray_clauses))
    elif want_tray and not targets:
        # At a rotated wrist, only the static side views remain comparable.
        score = _seat_score(cameras, masks, fixture, (*TRAY, .017), .048)
        for kind in tray_kinds:
            keys = [key for key in PARTS if key[0] == kind]
            rotation = _tray_rotation(fixture[2], kind, _standing_requested(instruction))
            targets.append((keys, "tray", (*TRAY, .004), rotation, score))
    return targets


def _tray_candidates(camera, mask, fixture, local, rotation, sizes, slot_half=.111):
    """Rank models by the grey silhouette added to the tray in the goal."""
    centre = transform_fixture(np.array([local]), fixture)[0]
    uv = camera.project(centre[None])[0]
    yy, xx = np.nonzero(mask)
    valid = np.linalg.norm(np.column_stack([xx, yy]) - uv, axis=1) < 64
    points = np.column_stack([xx[valid], yy[valid]])
    if len(points) < 15:
        return {key: 0. for key in sizes}
    # Only points inside the projected tray catchment belong to this seat.
    x0, y0 = local[:2]
    corners = [[x0 + x, y0 + y, .005] for x in (-.048, .048) for y in (-slot_half, slot_half)]
    hull = cv2.convexHull(camera.project(transform_fixture(np.array(corners), fixture)).astype(np.float32))
    points = np.array([px for px in points if cv2.pointPolygonTest(hull, tuple(map(float, px)), False) >= 0])
    if len(points) < 15:
        return {key: 0. for key in sizes}

    scores = {}
    for key in sizes:
        shape = SHAPES[key] @ rotation.T
        world = shape + centre - [0., 0., np.min(shape[:, 2])]
        pixels = camera.project(world)
        scores[key] = _silhouette_similarity(pixels, points, key)
    return scores


def _standing_requested(instruction):
    return bool(re.search(r"\b(?:stand|standing|upright|threads pointing up)\b", instruction))


def _tray_rotation(fixture_yaw, kind, standing):
    rotation = yaw_rotation(fixture_yaw + (math.pi / 2 if kind == "bolt" else 0.))
    if kind == "bolt" and standing:
        rotation = rotation @ Rotation.from_euler("y", math.pi / 2).as_matrix()
    return rotation


def _tray_goal_hypotheses(camera, mask, fixture, kinds, clauses):
    """Identify occupied tray slots from the deposited silhouettes."""
    named = _named_sizes(clauses)
    upright = [clause for clause in clauses if _standing_requested(clause)]
    standing_sizes = _named_sizes(upright).get("bolt", set())
    only_upright = bool(upright) and not any("bolt" in clause and clause not in upright for clause in clauses)
    layout = []
    for count in range(1, 4):
        slots = []
        half = .111 / count
        for index in range(count):
            local = (TRAY[0], - .111 + (2 * index + 1) * half, .004)
            candidates = []
            for kind in kinds:
                sizes = [key for key in PARTS if key[0] == kind and (kind not in named or key[1] in named[kind])]
                if kind == "bolt" and upright:
                    placements = [(False, [key for key in sizes if not only_upright and key[1] not in standing_sizes]),
                                  (True, [key for key in sizes if not standing_sizes or key[1] in standing_sizes])]
                else:
                    placements = [(False, sizes)]
                for standing, keys in placements:
                    if not keys:
                        continue
                    rotation = _tray_rotation(fixture[2], kind, standing)
                    scores = _tray_candidates(camera, mask, fixture, local, rotation, keys, half)
                    candidates.append((max(scores.values()), rotation, scores))
            if not candidates:
                break
            confidence, rotation, scores = max(candidates, key=lambda candidate: candidate[0])
            if confidence < .31:
                break
            options = sorted(scores, key=scores.get, reverse=True)
            if len(options) > 1 and confidence > .55 and confidence - scores[options[1]] > .073:
                options = options[:1]
            else:
                options = [key for key in options if scores[key] > confidence - .17]
            slots.append((options, "tray", local, rotation, 12. * confidence))
        if len(slots) == count:
            layout.append((np.mean([slot[-1] for slot in slots]) - (.20 * (count - 1)), slots))
    return max(layout, key=lambda x: x[0], default=(0., []))[1]


def _shaft_tip(support_size, xy, cameras, images):
    """Refine the anchor using the bright end face of the exposed shank."""
    length, _, head = PARTS[("bolt", support_size)]
    centre = np.array([*xy, TABLE_Z + length + head])
    radius = support_size / 2000.
    angles = np.arange(24) * math.tau / 24
    unit = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(24)])
    offsets = np.concatenate([unit * radius * fraction for fraction in (.35, .70, 1.02, 1.20)])
    moves = np.array([[x, y, 0.] for x in np.arange(-.012, .0121, .0015)
                       for y in np.arange(-.012, .0121, .0015)])
    best = None
    for name in ("wrist", "right", "left"):
        if name not in cameras:
            continue
        camera = cameras[name]
        direction = camera.position - centre
        if direction[2] / np.linalg.norm(direction) < .42:
            continue
        pixels = camera.project(centre + moves[:, None] + offsets).astype(np.float32)
        screen = np.all((pixels >= 1.) & (pixels <= [638., 358.]), axis=(1, 2))
        if not np.any(screen):
            continue
        gray = cv2.cvtColor(images[name], cv2.COLOR_BGR2GRAY)
        rgb = cv2.remap(gray, pixels[:, :, 0], pixels[:, :, 1], cv2.INTER_LINEAR).astype(np.float32)
        inner = np.mean(rgb[:, :48], axis=1)
        outer = np.mean(rgb[:, 48:], axis=1)
        contrast = inner - outer
        merit = contrast - 720. * np.linalg.norm(moves[:, :2], axis=1)
        index = np.argmax(np.where(screen, merit, -np.inf))
        if contrast[index] > 21. and inner[index] > 95.:
            option = (float(merit[index]) + (7. if name == "wrist" else 0.), centre[:2] + moves[index, :2])
            if best is None or option[0] > best[0]:
                best = option
    return None if best is None else best[1]


def _standing_anchor(support_size, centre, cameras, images):
    """Fit the unchanged standing bolt from its grey outline."""
    key = ("bolt", support_size)
    start = np.array([*centre, 0., 1.])
    _, _, model = _part_pose(key, start, "standing")
    evidence = []
    for name, camera in cameras.items():
        uv = camera.project(model)
        if (uv.max(axis=0) < [4, 4]).any() or (uv.min(axis=0) > [636, 356]).any():
            continue
        x0, y0 = np.maximum([0, 0], np.floor(uv.min(axis=0)).astype(int) - 22)
        x1, y1 = np.minimum([640, 360], np.ceil(uv.max(axis=0)).astype(int) + 23)
        image = images[name]
        keep = np.zeros(image.shape[:2], np.uint8)
        keep[y0:y1, x0:x1] = 1
        blue, green, red = cv2.split(image.astype(np.int16))
        gray = (blue > 78) & (green > 70) & (red > 65) & (abs(blue - red) < 33) & (abs(blue - green) < 20)
        clean = cv2.morphologyEx(gray.astype(np.uint8) & keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        blobs = _blobs(clean, keep)
        match = _blob_match(camera, model, blobs)
        if match is not None and match[0] < 19.:
            evidence.append((camera, match[1]))
    if not evidence:
        return None

    def residual(params):
        _, _, shape = _part_pose(key, (*params, 1.), "standing")
        return np.concatenate([_clipped_support(camera.project(shape)) - blob[2]
                               for camera, blob in evidence])

    first = start[:3]
    limits = np.array([.037, .037, math.pi / 6])
    fit = least_squares(residual, first, bounds=(first - limits, first + limits),
                       loss="soft_l1", f_scale=2.5, max_nfev=30)
    origin, _, shape = _part_pose(key, (*fit.x, 1.), "standing")
    similarities = [_silhouette_similarity(camera.project(shape), blob[4], key) for camera, blob in evidence]
    if max(similarities) < .50:
        return None
    error = float(np.sqrt(np.mean(residual(fit.x) ** 2)))
    return origin[:2], error - 7. * float(np.mean(similarities)) + (2. if len(evidence) < 2 else 0.)


def _on_bolt_proposals(cameras, current, goal, fixture, detections, instruction):
    """Find a washer added on an existing upright bolt outside the fixture."""
    target_blobs = _source_regions(cameras, goal, current, fixture)
    hypotheses = []
    named = _named_sizes([instruction])
    for key in PARTS:
        if key[0] != "washer" or ("washer" in named and key[1] not in named["washer"]):
            continue
        src = _fit_source(key, cameras, detections, fixture, [], current)
        if src is None:
            continue
        for support_size in named.get("bolt", (16, 24, 30)):
            if ("bolt", support_size) not in PARTS or support_size > key[1]:
                continue
            if key[1] - support_size > 9:
                continue
            head_height = PARTS[("bolt", support_size)][2]
            tgt = _fit_source(key, cameras, target_blobs, fixture, [src[2]], goal, TABLE_Z + head_height)
            if tgt is None:
                continue
            anchor = _standing_anchor(support_size, tgt[2][:2], cameras, current)
            quality = src[0] + tgt[0]
            if quality > 8.:
                continue
            if anchor is None:
                rank = quality
            else:
                xy, residual = anchor
                move = np.linalg.norm(xy - tgt[2][:2])
                fraction = 1. if move > .008 else (.45 if tgt[0] < -2. else .72)
                tgt[2][:2] += fraction * (xy - tgt[2][:2])
                tip = _shaft_tip(support_size, xy, cameras, current)
                if tip is not None:
                    tgt[2][:2] = tip
                rank = src[0] + .55 * tgt[0] + 2.45 * residual
            hypotheses.append((anchor is None, rank, key, src, tgt, support_size))
    if not hypotheses:
        return []
    _, quality, key, src, tgt, support_size = min(hypotheses, key=lambda candidate: candidate[:2])
    return [{"kind": "washer", "size": key[1], "destination": "bolt",
             "source": src[2].tolist(), "target": tgt[2].tolist(), "axis": [0., 0., 1.],
             "target_axis": [0., 0., 1.], "yaw": 0., "target_yaw": 0.,
             "source_rotation": src[3].tolist(), "target_rotation": tgt[3].tolist(),
             "fixture_yaw": float(fixture[2]), "fixture_center": [*fixture[:2], TABLE_Z],
             "source_pose": src[4], "support": "bolt", "support_size": support_size,
             "vision_error": float(quality)}]


def _ordered_proposals(proposals, instruction, fixture):
    if len(proposals) < 2:
        return proposals
    _, clauses = _placement_clauses(instruction)
    if (" after " in instruction and "after that" not in instruction
            and " before " not in instruction and "first" not in instruction
            and not instruction.startswith("after ")):
        clauses.reverse()
    tray = transform_fixture(np.array([[*TRAY, .004]]), fixture)[0, :2]
    pending = proposals.copy()
    ordered = []
    for clause in clauses:
        kinds = {hit.group().rstrip("s") for hit in re.finditer(_KIND_WORDS, clause)}
        if re.search(_TRAY_WORDS, clause):
            dest = {"tray"}
        elif re.search(_ANCHOR_WORDS, clause) and not re.search(_SEAT_WORDS, clause):
            dest = {"bolt"}
        elif re.search(r"\bpockets?\b", clause):
            dest = {"pocket"}
        elif re.search(r"\b(?:holes?|bores?|through)\b", clause):
            dest = {"hole"}
        else:
            dest = set()
        pool = [p for p in pending if (not kinds or p["kind"] in kinds) and
                (not dest or p["destination"] in dest)]
        if len(pool) > 1:
            size = re.search(r"\bm(12|16|20|24|30|33|36)\b", clause)
            if size:
                pool = [p for p in pool if p["size"] == int(size.group(1))]
            elif re.search(r"\b(?:small(?:er|est)?|short(?:er|est)?)\b", clause):
                pool = [min(pool, key=lambda p: p["size"])]
            elif re.search(r"\b(?:large(?:r|st)?|long(?:er|est)?)\b", clause):
                pool = [max(pool, key=lambda p: p["size"])]
            elif "near fixture" in clause or "far from fixture" in clause:
                select = min if "near fixture" in clause else max
                pool = [select(pool, key=lambda p: np.linalg.norm(p["source"][:2] - tray))]
            elif kinds:
                pool.sort(key=lambda p: clause.index(p["kind"]))
        for proposal in pool:
            ordered.append(proposal)
            pending.remove(proposal)
    return ordered + pending


def _source_affinity(fits, destination, clauses, fixture):
    """Resolve relational source descriptions when both parts change."""
    cue_patterns = {"hole": r"\b(?:holes?|bores?)\b", "pocket": r"\bpockets?\b", "tray": _TRAY_WORDS}
    relevant = [clause for clause in clauses if re.search(cue_patterns[destination], clause)]
    tray = transform_fixture(np.array([[*TRAY, .004]]), fixture)[0, :2]
    ranks = [0.] * len(fits)
    for index, fit in enumerate(fits):
        kind, size = fit[1]
        for clause in relevant:
            part = re.search(_KIND_WORDS, clause)
            sizes = _named_sizes([clause]).get(kind, set())
            if part is None or part.group().rstrip("s") != kind or (sizes and size not in sizes):
                continue
            if "near fixture" in clause or "far from fixture" in clause:
                direction = 1. if "near fixture" in clause else -1.
                ranks[index] = direction * np.linalg.norm(fit[2][:2] - tray)
                break
    minima = {}
    for rank, fit in zip(ranks, fits):
        minima[fit[1]] = min(rank, minima.get(fit[1], rank))
    return [32. * (rank - minima[fit[1]]) for rank, fit in zip(ranks, fits)]


def _assign_sources(candidates, reserved):
    # A small bounded beam lets one observed part match only one goal. Every
    # target can remain unmatched when all its candidates have poor evidence.
    beam = [(0., [])]
    for options in candidates:
        next_beam = []
        for score, assigned in beam:
            for contribution, candidate in (*options, (6.1, None)):
                if candidate is not None:
                    used = [previous[2][:2] for previous in assigned if previous is not None]
                    if any(np.linalg.norm(candidate[2][:2] - source) < .027 for source in (*reserved, *used)):
                        continue
                next_beam.append((score + contribution, [*assigned, candidate]))
        beam = sorted(next_beam, key=lambda item: item[0])[:48]
    return beam[0][1]


def _infer(obs, context):
    # Use catalog dimensions, current-to-goal RGB changes, and the instruction
    # to propose placements. Fit part and fixture poses from the RGB views.
    # Public simulator rollouts evaluate the resulting proposals offline.
    instruction = obs["instruction"].lower()
    if release_option("RC_DITTO_SEMANTIC_CANONICAL") == "1":
        from .semantic_roles import normalize_instruction
        instruction = normalize_instruction(instruction)

    new_episode = context is not None and obs.get("episode_id") != context.episode
    if new_episode:
        context.order_guard = None
        context.order_count = 0
    current = {name: _decode(frame) for name, frame in obs["images"].items()}
    goal = {name: _decode(frame) for name, frame in obs["goal"].items()}
    if any(img is None for img in (*current.values(), *goal.values())):
        return []
    if (context is not None and context.fixture is not None
            and obs.get("episode_id") == context.episode):
        cameras = {name: cam for name, cam in context.cameras.items() if name != "wrist"}
        fixture = context.fixture
    else:
        cameras, fixture = estimate_geometry(current, obs["proprio"])
        if context is not None:
            if context.episode != obs.get("episode_id"):
                context.expected_goals = 0
            context.cameras, context.fixture = cameras, fixture
            context.initial_images, context.goal_images = current, goal
            context.episode = obs.get("episode_id")
    if fixture is None:
        return []
    detections = _source_regions(cameras, current, goal, fixture)
    _, clauses = _placement_clauses(instruction)
    slots = role_slots(instruction, clauses) if release_option("RC_DITTO_ORDER_BINDING") == "1" else []
    scoped_tray_order = (len(slots) >= 2 and slots[0][0] == "washer" and slots[0][1] is not None
                         and slots[0][2] == "tray" and all(role[2] != "tray" for role in slots[1:]))
    post_then_tray = (len(slots) == 2 and slots[0][0] == "washer" and slots[0][2] == "bolt"
                      and slots[1][0] == "nut" and slots[1][1] is not None and slots[1][2] == "tray")
    scoped_order = scoped_tray_order or post_then_tray
    if not scoped_order:
        slots = []
    has_guard = scoped_order and context is not None and context.order_guard is True
    use_fallback = False
    if context is not None:
        context.ordered_tray_washer = scoped_tray_order
    support = [clause for clause in clauses if "washer" in clause and
               re.search(_ANCHOR_WORDS, clause)
               and not re.search(_SEAT_WORDS + "|" + _TRAY_WORDS, clause)]

    if support and release_option("RC_DITTO_SEMANTIC_POSTS") == "1":
        from .semantic_roles import post_proposals

        def fit_post(clause):
            return _on_bolt_proposals(cameras, current, goal, fixture, detections, clause)

        proposals = post_proposals(support, fit_post, _named_sizes)
    else:
        proposals = _on_bolt_proposals(cameras, current, goal, fixture, detections, " ".join(support)) if support else []

    if support and release_option("RC_DITTO_SEMANTIC_POST_SEARCH") == "1":
        from .semantic_post_search import find_posts
        proposals = find_posts(support, cameras, current, goal, fixture, detections, proposals)
    board = " and ".join(clause for clause in clauses if clause not in support)
    reference_cameras, reference_before, reference_goal = cameras, current, goal
    if has_guard:
        reference_cameras = context.cameras
        reference_before = context.initial_images
        reference_goal = context.goal_images
    targets = (_targets(reference_cameras, reference_before, reference_goal, fixture, board)
               if board.strip() else [])
    ordered_tray = [(kind, size) for kind, size, destination, _ in slots if destination == "tray"]
    if post_then_tray:
        tray_key = ordered_tray[0]
        targets = [
            (tray_key if destination == "tray" else keys, destination, local, orientation, score)
            for keys, destination, local, orientation, score in targets
            if destination != "tray" or (tray_key in keys if isinstance(keys, list) else tray_key == keys)
        ]
    may_add_tray = scoped_order and (context is None or context.order_guard is not False)
    if may_add_tray and len(ordered_tray) == 1 and not any(target[1] == "tray" for target in targets):
        key = ordered_tray[0]
        if key in PARTS:
            tray_instruction = " ".join(clause for clause in clauses if re.search(_TRAY_WORDS, clause))
            rotation = _tray_rotation(fixture[2], key[0], _standing_requested(tray_instruction))
            targets.append((key, "tray", (*TRAY, .004), rotation, 1.5))
            use_fallback = True
    if context is not None:
        context.expected_goals = max(context.expected_goals, len(targets) + len(support))
    source_options = {}
    reserved = [np.asarray(p["source"]) for p in proposals]
    alternatives = len(targets) + len(reserved) > 1
    candidate_lists = []
    tray_slots = sum(target[1] == "tray" for target in targets)
    for key, destination, local, target_rotation, target_score in targets:
        options = key if isinstance(key, list) else [key]
        tray_scores = {}
        if destination == "tray" and "wrist" in reference_cameras and len(options) > 1:
            mask = _goal_mask(reference_before["wrist"], reference_goal["wrist"])
            tray_scores = _tray_candidates(reference_cameras["wrist"], mask, fixture, local, target_rotation,
                                           options, .111 / tray_slots)
        fitted = []
        for option in options:
            if option not in source_options:
                candidate = _fit_source(option, cameras, detections, fixture, reserved, current,
                                        alternatives=alternatives)
                source_options[option] = candidate if alternatives else ([candidate] if candidate else [])
            fitted.extend(source_options[option])
        penalties = _source_affinity(fitted, destination, clauses, fixture) if alternatives else [0.] * len(fitted)
        ranked = sorted(((result[0] - 8. * tray_scores.get(result[1], 0.) + penalty, result)
                         for result, penalty in zip(fitted, penalties) if result[0] < 6.),
                        key=lambda item: item[0])
        candidate_lists.append(ranked[:7] if target_score >= 1.5 else [])

    assigned = _assign_sources(candidate_lists, [source[:2] for source in reserved])
    for (_, destination, local, target_rotation, _), candidate in zip(targets, assigned):
        if candidate is None:
            continue
        score, (kind, size), origin, rotation, pose = candidate
        if destination == "tray" or (destination == "hole" and kind == "washer"):
            if (destination == "tray" and kind == "bolt" and tray_slots == 2
                    and abs(rotation[2, 0]) < .25 and abs(target_rotation[2, 0]) < .25
                    and any(other_dest == "tray" and other_rot[2, 0] < -.85
                            for _, other_dest, _, other_rot, _ in targets)):
                length, _, head = PARTS[(kind, size)]
                # Keep a lying bolt's full length inside the rim while
                # leaving the opposite slot for its upright neighbor.
                limit = max(0., .111 - (length + head) / 2. - .018)
                local = (local[0], float(np.clip(local[1], -limit, limit)), local[2])
            local = (*local[:2], local[2] - (SHAPES[(kind, size)] @ target_rotation.T)[:, 2].min())
        target = transform_fixture(np.array([local]), fixture)[0]
        axis = -rotation[:, 0] if kind == "bolt" else rotation[:, 2]
        target_axis = -target_rotation[:, 0] if kind == "bolt" else target_rotation[:, 2]
        proposals.append({
            "kind": kind, "size": size, "destination": destination, "source": origin.tolist(),
            "target": target.tolist(), "axis": axis.tolist(), "target_axis": target_axis.tolist(),
            "yaw": math.atan2(rotation[1, 0], rotation[0, 0]),
            "target_yaw": math.atan2(target_rotation[1, 0], target_rotation[0, 0]),
            "source_rotation": rotation.tolist(), "target_rotation": target_rotation.tolist(),
            "fixture_yaw": float(fixture[2]), "fixture_center": [float(fixture[0]),float(fixture[1]),TABLE_Z],
            "source_pose": pose, "vision_error": float(score),
        })
    for washer in (p for p in proposals if p["kind"] == "washer" and p["destination"] == "hole"):
        for bolt in (p for p in proposals if p["kind"] == "bolt" and p["destination"] == "hole"):
            if np.linalg.norm(np.asarray(washer["target"][:2]) - bolt["target"][:2]) < .01:
                bolt["target"][2] += PARTS[("washer", washer["size"])][0]
                bolt["support"] = "washer"
    proposals = _ordered_proposals(proposals, instruction, fixture)
    if not scoped_order:
        return proposals
    first = slots[0]
    starts_correctly = bool(proposals and (proposals[0]["kind"], proposals[0]["size"], proposals[0]["destination"])
                            == (first[0], first[1], first[2]))
    missing_or_misordered = use_fallback or not starts_correctly
    if context is None:
        return bind_roles(proposals, slots, fixture, BORES, POCKETS) if missing_or_misordered else proposals
    if context.order_guard is None:
        context.order_guard = missing_or_misordered
    if not context.order_guard:
        return proposals
    context.order_count = len(slots)
    context.expected_goals = max(context.expected_goals, len(slots))
    return bind_roles(proposals, slots, fixture, BORES, POCKETS)

def infer(obs):
    """Return pick and place proposals from an initial observation."""
    return _infer(obs, None)


class Vision:
    """Estimate the initial scene and retain episode calibration for refinement."""

    def __init__(self):
        self.cameras = None
        self.fixture = None
        self.episode = None
        self.expected_goals = 0
        self.order_count = 0
        self.order_guard = None
        self.ordered_tray_washer = False
        self.initial_images = None
        self.goal_images = None

    def infer(self, obs):
        return _infer(obs, self)

    def staged_bolt_moving(self, obs, previous, staging_target):
        if previous is None or self.initial_images is None or self.episode != obs["episode_id"]:
            return False
        region = np.asarray(staging_target) + np.array(
            [[x, y, z] for x in (-.06, .06) for y in (-.06, .06) for z in (-.015, .07)])
        for name in ("left", "right"):
            if name not in previous or name not in obs["images"] or name not in self.cameras:
                return False
            before, after = _decode(previous[name]), _decode(obs["images"][name])
            initial = self.initial_images[name]
            if before is None or after is None or before.shape != after.shape or initial.shape != after.shape:
                return False
            outline = cv2.convexHull(np.round(self.cameras[name].project(region)).astype(np.int32))
            x, y, w, h = cv2.boundingRect(outline)
            x0, x1 = max(0, x), min(after.shape[1], x + w)
            y0, y1 = max(0, y), min(after.shape[0], y + h)
            if x0 >= x1 or y0 >= y1:
                return False
            crop = np.s_[y0:y1, x0:x1]
            before, after, initial = before[crop], after[crop], initial[crop]
            mask = np.zeros(after.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, outline - np.array([x0, y0], np.int32), 1)
            foreground = (_source_masks(before, initial) | _source_masks(after, initial)) & mask
            changed = (cv2.absdiff(before, after).max(axis=2) > 30) & foreground
            count = cv2.countNonZero(changed)
            if count < 170 or 3 * count < cv2.countNonZero(foreground):
                return False
        return True

    def refine_staged_bolt(self, obs, proposal, staging_target):
        if self.fixture is None or self.episode != obs["episode_id"]:
            return None
        cameras = {name: self.cameras[name] for name in ("left", "right") if name in self.cameras}
        if len(cameras) != 2:
            return None
        current = {name: _decode(obs["images"][name]) for name in cameras}
        if any(image is None for image in current.values()):
            return None
        centre = np.asarray(staging_target[:2])
        search = _RecoverySearch(centre, np.asarray(proposal["target"]), proposal["destination"],
                                 "bolt", "table", np.asarray(proposal["target_axis"]), radius=.085)
        detections = _source_regions(cameras, current, self.initial_images, self.fixture)
        fit = _fit_source(("bolt", proposal["size"]), cameras, detections, self.fixture, [], current,
                          search=search, pose_hint="flat", bolt_polarity=True)
        if fit is None:
            return None
        score, _, origin, rotation, pose = fit
        return dict(proposal, source=origin.tolist(), axis=(-rotation[:, 0]).tolist(),
                    yaw=math.atan2(rotation[1, 0], rotation[0, 0]), source_rotation=rotation.tolist(),
                    source_pose=pose, source_floor=TABLE_Z, vision_error=float(score))

    def refine_source(self, obs, proposal):
        native = self._refine_source_native(obs, proposal)
        if ((proposal["kind"], proposal["size"], proposal["destination"]) == ("nut", 30, "pocket")
                and abs(proposal["axis"][2]) < .25):
            from .m30_edge_axis import probe

            estimate = probe(self, obs, proposal)
            if estimate is not None and estimate["guard"]:
                return estimate["proposal"]
        return native

    def _refine_source_native(self, obs, proposal):
        """Update a known part using a closer current wrist observation."""
        if (release_option("RC_DITTO_NUT_POCKET_POSTURE_GUARDED") == "1"
                and proposal["kind"] == "nut" and proposal["size"] != 12
                and proposal["destination"] == "pocket"):
            from .motion import fixture_seat_size
            from .nut_axis_registration import register_nut_axis

            estimate = register_nut_axis(self, obs, proposal)
            if estimate is not None:
                before, after = abs(float(proposal["axis"][2])), abs(float(estimate["axis"][2]))
                shift = np.linalg.norm(np.asarray(estimate["source"][:2]) - proposal["source"][:2])
                # A flat silhouette can match nearby geometry. Require close
                # lateral agreement before replacing an edge estimate with it.
                matching = fixture_seat_size(proposal) == proposal["size"]
                agreement = after < .20 or (not matching and shift < .009)
                if agreement and max(before, after) > .93 and min(before, after) < .20:
                    return estimate

        if (release_option("RC_DITTO_M12_POCKET_POSTURE") == "1" and proposal["kind"] == "nut"
                and int(proposal["size"]) == 12 and proposal["destination"] == "pocket"):
            from .nut_axis_registration import register_nut_axis

            estimate = register_nut_axis(self, obs, proposal)
            if estimate is not None:
                before = abs(float(proposal["axis"][2]))
                after = abs(float(estimate["axis"][2]))
                if max(before, after) > .93 and min(before, after) < .20:
                    return estimate

        if (release_option("RC_DITTO_M20_NUT_AXIS") == "1" and proposal["kind"] == "nut"
                and int(proposal["size"]) == 20 and proposal["destination"] == "pocket"):
            from .nut_axis_registration import register_nut_axis
            corrected = register_nut_axis(self, obs, proposal)
            if corrected is not None:
                return corrected

        key = proposal["kind"], proposal["size"]
        if key[0] == "bolt" and proposal.get("source_pose") != "flat":
            return None
        source = np.asarray(proposal["source"], dtype=float)
        rotation = np.asarray(proposal["source_rotation"], dtype=float)
        model = SHAPES[key]
        camera = wrist_camera(obs["proprio"])
        projected = camera.project(model @ rotation.T + source)
        if (projected.min(axis=0) < [5, 5]).any() or (projected.max(axis=0) > [634, 354]).any():
            return None
        if np.min(np.ptp(projected, axis=0)) < 14.:
            return None
        image = _decode(obs["images"]["wrist"])
        if image is None:
            return None
        x0, y0 = np.maximum([0, 0], np.floor(projected.min(axis=0)).astype(int) - 14)
        x1, y1 = np.minimum([640, 360], np.ceil(projected.max(axis=0)).astype(int) + 15)
        keep = np.zeros(image.shape[:2], np.uint8)
        keep[y0:y1, x0:x1] = 1
        blue, green, red = cv2.split(image.astype(np.int16))
        neutral = (abs(blue - red) < 35) & (abs(blue - green) < 23) & (red > 48)
        profile = np.max(projected @ SUPPORT_DIRS, axis=0)
        trials = []
        for value in (66, 80, 95, 112, 128):
            mask = (neutral & (blue > value) & (green > value - 10)).astype(np.uint8) & keep
            if key[0] == "washer":
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), anchor=(0, 0))
            else:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            for blob in _blobs(mask, keep):
                error = np.sqrt(np.mean((profile - blob[2]) ** 2))
                if error < 13 and _silhouette_similarity(projected, blob[4], key) > .42:
                    trials.append((error, blob))
        if not trials:
            return None
        trials.sort(key=lambda item: item[0])

        def shape(params):
            corrected = yaw_rotation(params[2]) @ rotation
            shifted = source + [params[0], params[1], 0.]
            return corrected, shifted, camera.project(model @ corrected.T + shifted)

        fits = []
        for error, blob in trials[:3]:
            def residual(params):
                _, _, pixels = shape(params)
                return np.r_[_clipped_support(pixels) - blob[2], 1.5 * params[2]]

            angles = (-.30, 0., .30) if key[0] == "nut" else (0.,)
            for angle in angles:
                fit = least_squares(residual, [0., 0., angle],
                                   bounds=([-.015, -.015, -.53], [.015, .015, .53]),
                                   loss="soft_l1", f_scale=1.5, max_nfev=22)
                corrected, shifted, pixels = shape(fit.x)
                similarity = _silhouette_similarity(pixels, blob[4], key)
                refined_error = np.sqrt(np.mean(residual(fit.x) ** 2))
                if similarity > .68 and refined_error < 4.5 and error - refined_error > .3:
                    rank = refined_error + 4. * (1. - similarity)
                    fits.append((rank, shifted, corrected))
        if not fits:
            return None
        score, position, rotation = min(fits, key=lambda item: item[0])
        axis = -rotation[:, 0] if key[0] == "bolt" else rotation[:, 2]
        return dict(proposal, source=position.tolist(), source_rotation=rotation.tolist(),
                    axis=axis.tolist(), yaw=math.atan2(rotation[1, 0], rotation[0, 0]),
                    vision_error=float(score))

    def grasp_status(self, obs, proposal, expected_pos, expected_rotation):
        """Check a lifted grasp using static before/after camera evidence."""
        if self.fixture is None or obs.get("episode_id") != self.episode:
            return None
        key = proposal["kind"], proposal["size"]
        source = np.asarray(proposal["source"])
        centre = np.asarray(expected_pos)
        orientation = np.asarray(expected_rotation)
        if np.linalg.norm(centre - source) < .065:
            return None
        model = SHAPES[key]
        source_shape = model @ np.asarray(proposal["source_rotation"]).T + source
        held_shape = model @ orientation.T + centre
        unchanged, vacated, held = [], [], []
        for name, camera in self.cameras.items():
            if name == "wrist":
                continue
            initial = self.initial_images[name]
            goal = self.goal_images[name]
            current = _decode(obs["images"][name])
            if current is None:
                continue
            source_px = camera.project(source_shape)
            held_px = camera.project(held_shape)
            shape_mask = np.zeros(initial.shape[:2], np.uint8)
            cv2.fillConvexPoly(shape_mask, cv2.convexHull(np.round(source_px).astype(np.int32)), 1)
            source_pixels = shape_mask.astype(bool) & _source_masks(initial, goal).astype(bool)
            if np.count_nonzero(source_pixels) >= 25:
                before = initial[source_pixels].astype(np.int16)
                empty = goal[source_pixels].astype(np.int16)
                after = current[source_pixels].astype(np.int16)
                initial_error = np.mean(abs(after - before), axis=1)
                empty_error = np.mean(abs(after - empty), axis=1)
                unchanged.append(float(np.mean((initial_error < 22.) & (initial_error < .52 * empty_error))))
                vacated.append(float(np.mean((empty_error < 33.) & (empty_error < .65 * initial_error))))

            x0, y0 = np.maximum([0, 0], np.floor(held_px.min(axis=0)).astype(int) - 10)
            x1, y1 = np.minimum([640, 360], np.ceil(held_px.max(axis=0)).astype(int) + 11)
            if x1 <= x0 or y1 <= y0:
                continue
            keep = np.zeros(initial.shape[:2], np.uint8)
            keep[y0:y1, x0:x1] = 1
            blue, green, red = cv2.split(current.astype(np.int16))
            gray = (blue > 70) & (green > 65) & (red > 58) & (abs(blue - red) < 35)
            blobs = _blobs(_source_masks(current, initial), keep & gray.astype(np.uint8))
            candidate = _blob_match(camera, held_shape, blobs)
            if candidate is not None and candidate[0] < 10.:
                held.append(_silhouette_similarity(held_px, candidate[1][4], key))
        if len(unchanged) == 2 and min(unchanged) > .83 and max(held, default=0.) < .38:
            return False
        if vacated and min(vacated) > .61:
            if len(held) == 2 and min(held) > .45:
                return True
            if key[0] in ("nut", "washer"):
                aperture = self.refine_held_wrist(obs, proposal, centre, orientation)
                if aperture is not None:
                    return True
        return None

    def tray_contains_washer(self, obs, proposal, occupied):
        """Verify any contained washer pose from the static views after a drop."""
        if self.fixture is None or obs.get("episode_id") != self.episode:
            return None
        key = ("washer", proposal["size"])
        cameras = {name: view for name, view in self.cameras.items() if name != "wrist"}
        current = {name: _decode(obs["images"][name]) for name in cameras}
        if any(image is None for image in current.values()):
            return None
        regions = _source_regions(cameras, current, self.initial_images, self.fixture)
        target = np.asarray(proposal["target"], dtype=float)
        search = _RecoverySearch(target[:2], target, "tray", key[0], "tray",
                                 np.asarray(proposal["target_axis"]), accept_placed=True)
        result = _fit_source(key, cameras, regions, self.fixture, occupied, current,
                             TABLE_Z + .004, search=search)
        if result is None or result[0] > 1.65:
            return None
        _, _, centre, rotation, _ = result
        local = (SHAPES[key] @ rotation.T + centre - [*self.fixture[:2], TABLE_Z]) @ yaw_rotation(self.fixture[2])
        if (local[:, 0].min() < -.123 or local[:, 0].max() > -.024 or
                np.max(np.abs(local[:, 1])) > .113 or local[:, 2].max() > .028):
            return None
        return centre

    def placement_status(self, obs, proposal):
        """Return a status only when static RGB provides strong seat evidence."""
        if self.fixture is None or obs.get("episode_id") != self.episode:
            return None
        kind, size = proposal["kind"], proposal["size"]
        key = kind, size
        target = np.asarray(proposal["target"])
        rotation = np.asarray(proposal["target_rotation"])
        destination = proposal["destination"]
        model = SHAPES[key]
        if kind == "bolt" and destination == "hole":
            model = model[:12]
        shape = model @ rotation.T + target
        arrived = []
        absent = []
        for name, camera in self.cameras.items():
            if name == "wrist":
                continue
            goal = self.goal_images[name]
            initial = self.initial_images[name]
            current = _decode(obs["images"][name])
            if current is None:
                continue
            points = camera.project(shape)
            mask = np.zeros(goal.shape[:2], np.uint8)
            hull = cv2.convexHull(np.round(points).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
            if kind == "washer":
                inner = {12: .013, 16: .017, 20: .021, 33: .034}[size]
                angle = np.arange(24) * math.tau / 24
                radius = inner * .52
                top = PARTS[key][0] / 2
                xy = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.full(24, top)])
                opening = camera.project(xy @ rotation.T + target)
                cv2.fillConvexPoly(mask, cv2.convexHull(np.round(opening).astype(np.int32)), 0)
            expected_change = _goal_mask(initial, goal) if destination != "bolt" else _source_masks(goal, initial)
            inside = mask.astype(bool) & expected_change.astype(bool)
            count = np.count_nonzero(inside)
            if count < 20:
                continue
            before = initial[inside].astype(np.float32)
            desired = goal[inside].astype(np.float32)
            after = current[inside].astype(np.float32)
            goal_error = np.mean(abs(after - desired), axis=1)
            initial_error = np.mean(abs(after - before), axis=1)
            arrived.append((count, float(np.mean((goal_error < 41.) & (goal_error < .72 * initial_error)))))
            absent.append((count, float(np.mean((initial_error < 28.) & (initial_error < .55 * goal_error)))))
        if not arrived:
            return None
        changed = np.average([v for _, v in arrived], weights=[n for n, _ in arrived])
        unchanged = np.average([v for _, v in absent], weights=[n for n, _ in absent])
        count = sum(n for n, _ in arrived)
        if count >= 28 and changed > .82 and unchanged < .12:
            return True
        if count >= 40 and unchanged > .79 and changed < .11:
            if destination == "tray" and not (kind == "bolt" and proposal["target_axis"][2] > .75):
                # A free tray placement can differ from the illustrated pose.
                return None
            return False
        return None

    def recover(self, obs, proposal, drop_center=None):
        """Reacquire a dropped part near the seat or last observed release point."""
        fixture = self.fixture
        destination = proposal["destination"]
        if fixture is None or obs.get("episode_id") != self.episode:
            return None
        if drop_center is None and destination == "tray":
            return None
        cameras = {name: cam for name, cam in self.cameras.items() if name != "wrist"}
        current = {name: _decode(obs["images"][name]) for name in cameras}
        goal = {name: _decode(obs["goal"][name]) for name in cameras}
        detections = _source_regions(cameras, current, goal, fixture, height=.21)
        deck_detections = _source_regions(cameras, current, self.initial_images, fixture, height=.21)
        key = (proposal["kind"], proposal["size"])
        target = np.asarray(proposal["target"])
        centre = target[:2] if drop_center is None else np.asarray(drop_center)[:2]
        target_axis = np.asarray(proposal["target_axis"])
        floors = [("deck", TABLE_Z + .115)]
        if destination == "pocket":
            floors.extend([("deck", TABLE_Z + .109), ("deck", TABLE_Z + .104)])
        if drop_center is not None:
            floors.extend([("table", TABLE_Z), ("tray", TABLE_Z + .004)])
        candidates = []
        for support, floor in floors:
            search = _RecoverySearch(centre, target, destination, key[0], support, target_axis)
            observed = deck_detections if support == "deck" else detections
            fit = _fit_source(key, cameras, observed, fixture, [], current, floor, search=search)
            if fit is not None and fit[0] < 1.8:
                candidates.append((fit, TABLE_Z + .115 if support == "deck" else floor))
        if not candidates:
            return None
        (score, _, origin, rotation, pose), floor = min(candidates, key=lambda item: item[0][0])
        kind = proposal["kind"]
        axis = -rotation[:, 0] if kind == "bolt" else rotation[:, 2]
        return dict(proposal, source=origin.tolist(), axis=axis.tolist(),
                    yaw=math.atan2(rotation[1, 0], rotation[0, 0]),
                    source_rotation=rotation.tolist(), source_pose=pose,
                    source_floor=floor, vision_error=float(score))

    def refine_held_wrist(self, obs, proposal, expected_pos, expected_rotation):
        """Center a held ring from the base-colored opening visible between jaws."""
        kind, size = proposal["kind"], proposal["size"]
        if kind not in ("nut", "washer"):
            return None
        camera = wrist_camera(obs["proprio"])
        position = np.asarray(expected_pos, dtype=float)
        rotation = np.asarray(expected_rotation, dtype=float)
        thickness = PARTS[(kind, size)][0]
        radius = .00046 * size if kind == "nut" else {12: .0063, 16: .0082, 20: .0103, 33: .0166}[size]
        angles = np.arange(28) * math.tau / 28
        xy = radius * np.column_stack([np.cos(angles), np.sin(angles)])
        circle = np.stack([np.column_stack([xy, np.full(len(xy), offset)])
                           for offset in (-thickness / 2, thickness / 2)])
        circle = circle @ rotation.T

        def polygon(pos):
            pp = camera.project(circle + pos)
            hulls = [cv2.convexHull(points.astype(np.float32)) for points in pp]
            _, overlap = cv2.intersectConvexConvex(*hulls)
            return None if overlap is None else overlap.reshape(-1, 2)

        initial = polygon(position)
        if initial is None or (initial.min(axis=0) < [4, 4]).any() or (initial.max(axis=0) > [635, 355]).any():
            return None
        x0, y0 = np.maximum([0, 0], np.floor(initial.min(axis=0)).astype(int) - 15)
        x1, y1 = np.minimum([640, 360], np.ceil(initial.max(axis=0)).astype(int) + 16)
        image = _decode(obs["images"]["wrist"])
        mask = cyan(image[y0:y1, x0:x1])
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        initial_area = abs(cv2.contourArea(initial.astype(np.float32)))
        initial_support = np.max(initial @ SUPPORT_DIRS, axis=0)
        blobs = []
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if (x <= 0 or y <= 0 or x + width >= mask.shape[1] or y + height >= mask.shape[0]
                    or not max(11., .45 * initial_area) < area < 1.85 * initial_area):
                continue
            py, px = np.nonzero(labels == label)
            points = np.column_stack([px + x0, py + y0])
            support = np.max(points @ SUPPORT_DIRS, axis=0)
            error = np.sqrt(np.mean((support - initial_support) ** 2))
            if error < 20.:
                blobs.append((error, support, points))
        if not blobs:
            return None
        _, observed, _ = min(blobs, key=lambda item: item[0])

        def residual(delta):
            uv = polygon(position + np.r_[delta, 0.] / 1000.)
            if uv is None:
                return np.full(34, 25.)
            difference = np.max(uv @ SUPPORT_DIRS, axis=0) - observed
            return np.r_[difference, .22 * delta]

        def jacobian(delta):
            offsets = .12 * np.eye(2)
            return np.column_stack([(residual(delta + offset) - residual(delta - offset)) / .24
                                    for offset in offsets])

        fit = least_squares(residual, np.zeros(2), jac=jacobian,
                            bounds=([-14., -14.], [14., 14.]),
                            loss="soft_l1", f_scale=1.8, max_nfev=26)
        corrected = position + np.r_[fit.x, 0.] / 1000.
        if np.sqrt(np.mean(residual(fit.x) ** 2)) > 2.65 or np.linalg.norm(fit.x) > 12.:
            return None
        # Do not let uncertain depth set release clearance. The optical fit
        # corrects horizontal alignment while preserving the commanded height.
        return corrected, rotation

    def refine_held(self, obs, proposal, expected_pos, expected_rotation):
        """Fit the visible perimeter of a held part near its kinematic pose."""
        if self.cameras is None or obs.get("episode_id") != self.episode:
            return None
        wrist = self.refine_held_wrist(obs, proposal, expected_pos, expected_rotation)
        if wrist is not None:
            return wrist
        key = (proposal["kind"], proposal["size"])
        model = SHAPES.get(key)
        if model is None:
            return None
        position = np.asarray(expected_pos, dtype=float)
        rotation = np.asarray(expected_rotation, dtype=float)
        if key[0] == "bolt":
            # The pads hold the head. Use both long shank edges and its tip.
            model = model[12:].copy()
            model[12:, 0] -= PARTS[key][0] * .33
        views = []
        for name in ("left", "right"):
            if name not in self.cameras:
                continue
            camera = self.cameras[name]
            uv = camera.project(model @ rotation.T + position)
            if (uv.min(axis=0) < [8, 8]).any() or (uv.max(axis=0) > [631, 351]).any():
                continue
            image = _decode(obs["images"][name])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .6), 22, 54)
            dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            hull = cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
            samples = []
            for a, b in zip(hull, np.roll(hull, -1)):
                length = np.linalg.norm(uv[a] - uv[b])
                if length >= 2:
                    # The cut across the upper third of the shaft has no
                    # boundary in RGB and shouldn't become a correspondence.
                    if key[0] == "bolt" and model[a, 0] == model[b, 0] and model[a, 0] > model[:, 0].min():
                        continue
                    frac = np.linspace(.06, .94, max(3, int(length / 1.8)))[:, None]
                    samples.extend((1 - frac) * model[a] + frac * model[b])
            if len(samples) > 8:
                views.append((camera, np.asarray(samples), dist))
        if len(views) < 2:
            return None

        def pose(delta):
            corrected = Rotation.from_rotvec(.08 * delta[3:]).as_matrix() @ rotation
            return position + .006 * delta[:3], corrected

        def errors(delta):
            shifted, corrected = pose(delta)
            residuals = []
            for camera, samples, dist in views:
                uv = camera.project(samples @ corrected.T + shifted).astype(np.float32)
                values = cv2.remap(dist, uv[:, 0, None], uv[:, 1, None], cv2.INTER_LINEAR)
                residuals.append(values.ravel())
            return residuals

        def cost(delta):
            residuals = errors(delta)
            # Dampen the update when only a few pixels support a correction.
            data = np.mean([np.mean(np.minimum(r, 4.) ** 2) for r in residuals])
            return data + np.sum(delta ** 2 * [.28, .28, .28, 1.15, 1.15, 1.15])

        zero = np.zeros(6)
        result = minimize(cost, zero, method="Powell", bounds=[(-1., 1.)] * 6,
                          options={"maxiter": 5, "xtol": .1})
        initial, fitted = errors(zero), errors(result.x)
        if (min(np.mean(r < 1.2) for r in fitted) < .44
                or cost(zero) - result.fun < .10
                or any(np.mean(np.minimum(a, 4.)) - np.mean(np.minimum(b, 4.)) < -.15
                       for a, b in zip(initial, fitted))):
            return None
        return pose(result.x)
