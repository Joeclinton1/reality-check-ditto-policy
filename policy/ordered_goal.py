"""Bind explicit instruction order to visually grounded placement proposals."""

from itertools import product
import re

import numpy as np


def role_slots(instruction, clauses):
    if not re.search(r"\b(?:then|first|before|after|through)\b", instruction):
        return []
    if (" after " in instruction and "after that" not in instruction and "before" not in instruction
            and "first" not in instruction and not instruction.startswith("after ")):
        clauses = list(reversed(clauses))
    roles = []
    for clause in clauses:
        role = re.search(r"\b(?:(m\d+) +)?(bolt|nut|washer)s?\b", clause)
        if role is None:
            continue
        if re.search(r"\b(?:in|into|to|onto|inside) (?:a |the )?tray\b", clause):
            destination = "tray"
        elif re.search(r"\bpockets?\b", clause):
            destination = "pocket"
        elif re.search(r"\b(?:holes?|bores?|through)\b", clause):
            destination = "hole"
        elif re.search(r"\b(?:standing bolt|upright bolt|shank|bolt head)\b", clause):
            destination = "bolt"
        else:
            continue
        size = int(role.group(1)[1:]) if role.group(1) else None
        seat = re.search(r"\bm(\d+) +(?:holes?|bores?|(?:hex )?pockets?)\b", clause)
        seat_size = int(seat.group(1)) if seat else None
        roles.append((role.group(2), size, destination, seat_size))
    return roles if 2 <= len(roles) <= 4 else []


def bind_roles(proposals, roles, fixture, bores, pockets):
    """Require unique evidence before indexing a partially detected ordered scene."""
    if not roles:
        return proposals
    local_frame = np.array([[np.cos(fixture[2]), -np.sin(fixture[2])],
                            [np.sin(fixture[2]), np.cos(fixture[2])]])
    choices = []
    for kind, size, destination, seat_size in roles:
        locations = bores if destination == "hole" else pockets
        candidates = [None]
        for index, part in enumerate(proposals):
            if part["kind"] != kind or part["destination"] != destination:
                continue
            if size is not None and part["size"] != size:
                continue
            if seat_size is not None and seat_size in locations:
                local = (np.asarray(part["target"][:2]) - fixture[:2]) @ local_frame
                if np.linalg.norm(local - np.asarray(locations[seat_size][:2])) > .038:
                    continue
            candidates.append(index)
        choices.append(candidates)

    assignments = []
    for possible in product(*choices):
        used = [index for index in possible if index is not None]
        if len(set(used)) == len(used):
            assignments.append((len(used), possible))
    maximum = max(count for count, _ in assignments)
    best = [record for count, record in assignments if count == maximum]
    if maximum == len(roles):
        selected = min(best)
    else:
        selected = [indices.pop() if len(indices) == 1 else None
                    for indices in (set(row[slot] for row in best) for slot in range(len(roles)))]
    return [dict(proposals[index], order_slot=slot) for slot, index in enumerate(selected) if index is not None]
