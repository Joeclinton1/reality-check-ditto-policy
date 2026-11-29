"""Object-relative grasp and placement on the Reality Check arm."""

from dataclasses import dataclass
import math

import numpy as np

from .arm import TABLE, UP, blend_rotation, axis_rotation, frame, unit


@dataclass
class Waypoint:
    phase: str
    position: np.ndarray
    rotation: np.ndarray
    gripper: float
    hold: int = 0


def rotation_between(source, target, alternative):
    cross = np.cross(source, target)
    dot = float(np.clip(source @ target, -1, 1))
    if np.linalg.norm(cross) < 1e-7:
        return np.eye(3) if dot > 0 else axis_rotation(alternative, math.pi)
    return axis_rotation(cross, math.atan2(np.linalg.norm(cross), dot))


def along(yaw):
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


def bolt_dimensions(size):
    return {16: (.050, .010, .024), 24: (.070, .015, .036), 30: (.100, .0187, .046)}[size]


def nut_dimensions(size):
    return {12: (.018, .0108), 16: (.024, .0148), 20: (.030, .018), 24: (.036, .0215),
            30: (.046, .0256), 36: (.055, .031)}[size]


def finger_reach(width):
    # The offset depends on the 4-bar configuration. Values are the forward
    # edge of the collision pads in the palm frame, over 0--126 mm opening.
    return float(np.interp(width, [0, .016, .03, .046, .06, .126],
                           [.1381, .1380, .1375, .1357, .1330, .1140]))


def pad_bottom_offset(rotation, width):
    row = rotation[2]
    reach = finger_reach(width)
    return (reach * min(0., row[2]) + (reach - .065) * max(0., row[2]) -
            abs(row[0]) * .0135 - abs(row[1]) * (width * .5 + .006))


def part_grasp_width(part):
    kind, size = part["kind"], int(part["size"])
    if kind == "bolt":
        axis_z = part["axis"][2]
        if part["destination"] == "hole" and axis_z < .75:
            return bolt_dimensions(size)[2]
        return size / 1000.
    if kind == "nut":
        return nut_dimensions(size)[0]
    return {12: .024, 16: .030, 20: .037, 33: .060}.get(size, .060)


def scene_frames(part):
    source = np.asarray(part["source"], dtype=float)
    target = np.asarray(part["target"], dtype=float)
    axis = unit(part.get("axis", UP))
    destination = part["destination"]
    if part["kind"] == "bolt":
        if destination == "hole":
            destination_axis = -UP
        else:
            destination_axis = unit(part.get("target_axis", along(part.get("fixture_yaw", 0.))))
        source_y = np.cross(UP, axis)
        if np.linalg.norm(source_y) < .2:
            source_y = along(part.get("yaw", 0.) + math.pi / 2)
        source_frame = frame(axis, source_y)
        target_frame = rotation_between(axis, destination_axis, source_frame[:, 1]) @ source_frame
    elif part["kind"] == "washer":
        # The circular part supplies a normal but no physical clocking.
        source_frame = rotation_between(UP, axis, np.array([1., 0., 0.]))
        target_frame = np.eye(3)
    else:
        source_frame = np.asarray(part.get("source_rotation", frame(axis, along(part.get("yaw", 0.) + math.pi / 2))))
        target_rotation = part.get("target_rotation")
        if target_rotation is None:
            target_rotation = axis_rotation(UP, part.get("target_yaw", 0.))
        target_frame = np.asarray(target_rotation)
    return (source, source_frame), (target, target_frame)


def fixture_seat_size(part):
    center = part.get("fixture_center")
    if center is None:
        return int(part["size"])
    yaw = float(part.get("fixture_yaw", -math.pi / 2))
    difference = np.asarray(part["target"][:2]) - np.asarray(center[:2])
    lateral = -math.sin(yaw) * difference[0] + math.cos(yaw) * difference[1]
    if part["destination"] == "hole":
        seats = ((16, .0035), (24, .086), (30, -.0825))
    elif part["destination"] == "pocket":
        seats = ((24, -.0825), (30, .0775), (36, -.005))
    else:
        return int(part["size"])
    return min(seats, key=lambda pair: abs(pair[1] - lateral))[0]


def references(part, heading, variant):
    """Analytical demonstrator used to collect the trajectory library."""
    kind, destination, size = part["kind"], part["destination"], int(part["size"])
    (source, source_frame), (target, target_frame) = scene_frames(part)
    axis = unit(part.get("axis", UP))
    anchor = source.copy()
    turn = target_frame @ source_frame.T
    placed_anchor = target.copy()
    heading_vector = along(heading)
    outward_lean = np.array([0., math.copysign(1., source[1]) * float(part.get("_far_side_pull", 0.)), 0.])
    fixture_normal = part.get("_fixture_edge_normal")
    fixture_lean = float(part.get("_fixture_edge_lean", 0.))
    narrow_edge_nut = (kind == "nut" and size == 30 and destination == "pocket"
                       and abs(axis[2]) < .35 and part.get("_edge_nut_retry") and variant % 4 == 1)
    if fixture_normal is not None:
        fixture_normal = np.asarray(fixture_normal)
        outward_lean -= fixture_lean * fixture_normal
    if kind == "bolt":
        standing_tray = destination == "tray" and target_frame[2, 2] > .85
        length, head, flats = bolt_dimensions(size)
        half = (length + head) / 2
        grip_offset = -half + head / 2 if destination == "hole" else 0.
        if variant == 2 and destination == "hole":
            grip_offset += .004
        width = flats if destination == "hole" else size / 1000.
        if abs(axis[2]) > .75:
            if destination == "hole" and axis[2] < 0:
                # A head-up bolt can stay vertical. Pinch the exposed head
                # while keeping the fingers above the shaft.
                approach = -UP
            elif destination == "stage" and axis[2] > .92:
                approach = -UP
                width = size / 1000.
                grip_offset = half * .45
            elif destination in ("hole", "stage"):
                # A resting head is near the table and inaccessible to a
                # descending gripper. Pinch the exposed shaft and rotate.
                if variant == 2:
                    grip_offset = half * .60
                else:
                    grip_offset = half * .33
                width = size / 1000.
                lean = axis - UP * axis[2]
                steepness = (.34, .24, .50, .13)[variant % 4]
                if np.linalg.norm(lean) >= .20:
                    approach = unit(unit(lean) - steepness * UP)
                    if size >= 24:
                        grip_offset = (.18, .02, .39, .10)[variant % 4] * half
                else:
                    edge_heading = math.atan2(source[1] * 1.6, source[0] - .30)
                    if abs(source[1]) > .38:
                        edge_heading = math.copysign(math.pi / 2, source[1])
                    if fixture_normal is not None:
                        edge_heading = math.atan2(-fixture_normal[1], -fixture_normal[0])
                    offset = (0., .35, -.35, .7)[variant % 4]
                    approach = unit(along(edge_heading + offset) + .10 * UP)
                    grip_offset = half * (.62 if variant in (0, 1) else .47)

            else:
                approach = -UP
                # An upright or leaning bolt can land on its head in the tray.
                # Keeping the anchor above the footprint avoids scraping the rim
                # with a long bolt during a needless 90-degree reorientation.
                vertical = UP if axis[2] > 0 else -UP
                if not standing_tray:
                    placed_anchor[2] += half - flats / 2.
                turn = rotation_between(axis, vertical, heading_vector)
            closing = unit(np.cross(approach, axis)) if abs(float(approach @ axis)) < .95 else heading_vector
        else:
            lead = [0.42, .65, .20, 0.][variant % 4] if destination == "hole" else 0.
            if destination == "hole" and size >= 24 and variant in (0, 2):
                # A shaft hold near the center of mass reduces torque during
                # rotation. The head grasp remains available as the first try.
                grip_offset = -.011 if size == 30 else -.008
                width = size / 1000.
            side_plane = source[1] < -.46 or source[1] > .36
            points_inward = -math.copysign(1., source[1]) * axis[1] > .1
            if destination == "hole" and side_plane and points_inward:
                # Near a side plane, a head grip and a large fore-aft tilt
                # can put the flange out of bounds. Reach the exposed shank
                # from above on the inboard side.
                to_inboard = -math.copysign(1., source[1])
                grip_offset = math.copysign(min(.020, .42 * half), to_inboard * axis[1])
                width = size / 1000.
                lead = (.04, -.15, .13, 0.)[variant % 4]
            cross_fit = destination == "hole" and fixture_seat_size(part) != size
            if cross_fit and size == 24 and part.get("placed_neighbor", False):
                grip_offset = -.009
                width = size / 1000.
                lead = (-.18 if side_plane and points_inward else .38) + (.06, .0, -.07, .13)[variant % 4]
            if standing_tray:
                lead = part.get("_standing_lead", -.6)
            approach = unit(-UP + lead * unit(axis - UP * axis[2]) + outward_lean)
            closing = unit(np.cross(approach, axis))
        anchor += grip_offset * axis
        placed_anchor += grip_offset * target_frame[:, 2]
        reach = finger_reach(width) - (.008 if destination == "hole" and abs(axis[2]) > .84 else .004)
        grasp_rotation = frame(approach, closing)
        if destination == "stage":
            target_axis = target_frame[:, 2]
            turned_approach = turn @ grasp_rotation[:, 2]
            projected = unit(turned_approach - target_axis * (target_axis @ turned_approach))
            turn = rotation_between(projected, -UP, target_axis) @ turn
        elif destination == "hole" or standing_tray or (destination == "tray" and abs(axis[2]) > .75):
            # Bolt roll is unconstrained. Set the outgoing heading independently
            # to keep the back of the wrist and the flange inside the box.
            turned = turn @ grasp_rotation
            if np.linalg.norm(turned[:2, 2]) > .1:
                bearing = math.atan2(turned[1, 2], turned[0, 2])
                outgoing = heading
                if destination == "tray":
                    long_axis = float(part.get("fixture_yaw", -math.pi / 2)) + math.pi / 2
                    outgoing = min((long_axis, long_axis + math.pi),
                                   key=lambda a: abs((a - heading + math.pi) % (2 * math.pi) - math.pi))
                turn = axis_rotation(UP, outgoing - bearing) @ turn
        elif abs(axis[2]) < .25:
            # Keep a lying bolt level during transit. Either tip direction fits.
            s = unit(axis - UP * axis[2])
            t = target_frame[:, 2]
            t = t if s @ t >= 0 else -t
            turn = rotation_between(axis, t, closing)
    elif kind == "nut":
        width, thick = nut_dimensions(size)
        normal = unit(source_frame[:, 2])
        if abs(normal[2]) < .35:
            # Pinch the flat faces of the upright nut. This produces a horizontal
            # palm on flattening, so also allow an oblique corner-safe approach.
            facing = normal if normal @ heading_vector >= 0 else -normal
            lean = float(part.get("_far_side_grip", .42 if narrow_edge_nut else .65))
            approach = unit(-UP - lean * facing)
            closing = unit(np.cross(UP, normal))
            if size == 24 and variant in (0, 2):
                flats = [math.cos(i * math.pi / 3) * source_frame[:, 0] +
                         math.sin(i * math.pi / 3) * source_frame[:, 1] for i in range(3)]
                flats.sort(key=lambda value: abs(value[2]))
                closing = unit(flats[0 if variant == 0 else 1])
                approach = unit(approach - closing * float(approach @ closing))
            if part.get("_far_side_pull"):
                approach = unit(approach + outward_lean - closing * (outward_lean @ closing))
            grasp_rotation = frame(approach, closing)
            flat_choices = []
            for i in range(6):
                candidate = axis_rotation(UP, i * math.pi / 3) @ turn
                flat_choices.append(candidate)
                face_down = axis_rotation(target_frame[:, 0], math.pi) @ candidate
                flat_choices.append(face_down)
            turn = min(flat_choices, key=lambda t: (
                4 * max(0., (t @ approach)[2] + .4) +
                np.linalg.norm((t @ approach)[:2] - heading_vector[:2]) +
                .1 * np.trace(np.eye(3) - t)))

        else:
            approach = -UP
            yaw = float(part.get("yaw", 0.))
            choices = [yaw + i * math.pi / 3 for i in range(6)]
            if size <= 20:
                travel = placed_anchor - anchor
                travel[2] = 0.
                if np.linalg.norm(travel) > .025:
                    heading_vector = unit(travel)
            closing = min((along(a) for a in choices), key=lambda v: np.linalg.norm(v - heading_vector))
            if size <= 20:
                shift = (0., math.pi / 6, -math.pi / 7., math.pi / 3.)[variant % 4]
                closing = axis_rotation(UP, shift) @ closing
            difference = (float(part.get("target_yaw", 0.)) - yaw + math.pi / 6) % (math.pi / 3) - math.pi / 6
            turn = axis_rotation(UP, difference)
        grasp_rotation = frame(approach, closing)
        reach = finger_reach(width) - .003
    else:
        width = {12: .024, 16: .030, 20: .037, 33: .060}.get(size, .060)
        transport = placed_anchor - anchor
        transport[2] = 0.
        precise = size <= 20 or destination in ("hole", "bolt")
        closing = unit(transport) if precise and np.linalg.norm(transport) > .03 else heading_vector
        if size <= 20 and destination in ("hole", "bolt"):
            angle = (0., .29, -.35, .61)[variant % 4]
            closing = axis_rotation(UP, angle) @ closing
        approach = -UP
        if fixture_normal is not None:
            closing = heading_vector
            approach = unit(approach - fixture_lean * fixture_normal)
            closing = unit(closing - approach * float(approach @ closing))
        grasp_rotation = frame(approach, closing)
        reach = finger_reach(width) - (.005 if size <= 20 else .0025)
        turn = np.eye(3)
    grasp = anchor - reach * grasp_rotation[:, 2]
    # Check the lower pad edge at the grasp opening. The closed geometry, rather
    # than the fully-open (shorter) pads, sets the lower stop.
    lowest = (finger_reach(width) * grasp_rotation[2, 2] -
              abs(grasp_rotation[2, 0]) * .0135 - abs(grasp_rotation[2, 1]) * (width / 2 + .006))
    pad_clearance = .0006
    if kind == "washer" and size <= 20:
        pad_clearance = -.0024
        if destination in ("hole", "bolt"):
            pad_clearance = (-.0024, -.0012, -.0039, -.0005)[variant % 4]
    if kind == "nut" and size <= 20:
        pad_clearance = (.0011, .0023, -.0004, .0040)[variant % 4]
    source_floor = float(part.get("source_floor", TABLE))
    grasp[2] = max(grasp[2], source_floor + pad_clearance - lowest)
    takeoff = grasp.copy()
    takeoff[2] += .088 if destination == "hole" else .075
    place_rotation = turn @ grasp_rotation
    if kind == "bolt" and destination == "tray" and abs(axis[2]) < .25 and not standing_tray:
        # Carry the slightly off-centre grasp correction through the final yaw.
        placed_anchor = target.copy()
    place = placed_anchor + turn @ (grasp - anchor)
    if destination == "stage":
        release_gap = .12 if kind == "bolt" and axis[2] > .92 else .035
    elif destination == "tray":
        release_gap = .045 if kind == "bolt" and abs(axis[2]) > .75 else .018
    elif kind == "washer":
        if size <= 20:
            release_gap = (.007, .006, .012, .004)[variant % 4] if destination == "bolt" else (
                .011, .006, .016, .009)[variant % 4]
        else:
            release_gap = .007 if destination == "bolt" else .005
    elif destination == "pocket":
        release_gap = .017 if kind == "nut" and abs(axis[2]) < .35 else .002
    else:
        release_gap = .030 if abs(axis[2]) > .75 else .027
    if destination in ("hole", "pocket"):
        # Keep the pad edges above the fixture while opening. Pre-aligned parts
        # settle under gravity without the side of a pad sweeping the seat lip.
        pad_bottom = pad_bottom_offset(place_rotation, width)
        clearance_gap = -.070 - (place[2] + pad_bottom)
        if kind == "bolt":
            length, _, _ = bolt_dimensions(size)
            if part.get("support") == "washer":
                # As the jaws open, their lower corners sweep outward. Keep
                # that sweep clear of the loose ring while the tip is guided.
                clearance_gap += .011
            release_gap = min(max(release_gap, clearance_gap), length - .005)
        else:
            release_gap = min(max(release_gap, clearance_gap), .022)
    place[2] += release_gap
    above = place.copy()
    above[2] += .080 if destination == "hole" else .050
    transfer_height = max(takeoff[2], above[2], .140 if destination == "hole" else .125)
    # Rotate while clear of the table and fixture.
    takeoff[2] = transfer_height
    above[2] = transfer_height
    before_grasp = grasp.copy()
    before_grasp[2] += .046
    approach_high = before_grasp.copy()
    approach_high[2] = max(approach_high[2], .135)

    withdraw = place.copy()
    withdrawal = []
    horizontal_release = np.linalg.norm(place_rotation[:2, 2]) > .4
    if horizontal_release and ((destination == "hole" and kind == "bolt") or destination == "pocket"):
        # Pull the open jaws away from the shaft before lifting past the
        # wider head, which otherwise catches on the retreating jaw edge.
        away = place - (.042 if kind == "bolt" else .033) * place_rotation[:, 2]
        withdrawal.append(Waypoint("separate", away, place_rotation, 1.))
        withdraw = away.copy()
    withdraw[2] += .063
    withdrawal.append(Waypoint("withdraw", withdraw, place_rotation, 1.))
    gentle = 0.
    if kind == "washer" and (size <= 20 or destination in ("hole", "bolt")):
        gentle = .13 if size <= 20 else .18
        if size <= 20 and destination in ("hole", "bolt"):
            gentle = (.13, .064, .155, .098)[variant % 4]
    if kind == "nut" and size <= 20:
        gentle = (.135, .155, .100, .120)[variant % 4] + .0035 * (size - 12)
    # Shorten the open pad sweep around the edge of the nut.
    aperture = .58 if narrow_edge_nut else 1.
    if kind == "washer" and size <= 20 and destination in ("hole", "bolt"):
        aperture = (.33 + .007 * (size - 12), .63, 1., .55)[variant % 4]
    if kind == "nut" and size <= 20:
        aperture = (.25, .28, .27, .25)[variant % 4] + .004 * (size - 12)
    transfer = [Waypoint("transfer", above, place_rotation, gentle)]
    if kind == "bolt" and part.get("_far_side_pull"):
        midpoint = .5 * (takeoff + above)
        midpoint[2] = max(.19, midpoint[2])
        transfer = [Waypoint("transfer", midpoint, grasp_rotation, gentle), *transfer]
    return [
        Waypoint("approach", approach_high, grasp_rotation, aperture),
        Waypoint("pregrasp", before_grasp, grasp_rotation, aperture),
        Waypoint("grasp", grasp, grasp_rotation, aperture),
        Waypoint("close", grasp, grasp_rotation, gentle, 9),
        Waypoint("lift", takeoff, grasp_rotation, gentle),
        *transfer,
        Waypoint("place", place, place_rotation, gentle),
        Waypoint("release", place, place_rotation, 1., 8 if kind == "bolt" and destination == "hole" else 5),
        *withdrawal,
    ]


def interpolate(left, right, amount):
    return Waypoint(right.phase,
                    left.position + (right.position - left.position) * amount,
                    blend_rotation(left.rotation, right.rotation, amount), right.gripper)



