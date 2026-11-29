"""Normalize common instruction paraphrases and compose explicit post goals."""

import re

import numpy as np


def normalize_instruction(text):
    text = re.sub(r"\b((?:hex )?pocket|bore|hole)\s+(?:marked|labelled|labeled)\s+(m\d+)\b",
                  r"\2 \1", text)
    text = re.sub(r"\s*;\s*after that,?\s*", ", then ", text)
    text = re.sub(r"\bas well as\b", "and", text)
    initial_before = re.fullmatch(r"before (?:you )?([^,;]+),\s*(.+)", text)
    if initial_before:
        later = initial_before[1].rstrip(". ")
        earlier = initial_before[2].rstrip(". ")
        text = f"{earlier}, then {later}."
    return text


def post_proposals(clauses, fit, named_sizes):
    """Use two distinct RGB fits when the instruction identifies both rings."""
    names = [named_sizes([clause]).get("washer", set()) for clause in clauses]
    if len(clauses) != 2 or any(len(sizes) != 1 for sizes in names) or names[0] == names[1]:
        return fit(" ".join(clauses))
    proposed = [fit(clause) for clause in clauses]
    if not all(len(p) == 1 for p in proposed):
        return [item for group in proposed for item in group]
    left, right = [group[0] for group in proposed]
    for key in ("source", "target"):
        if np.linalg.norm(np.subtract(left[key][:2], right[key][:2])) < .030:
            return fit(" ".join(clauses))
    return [left, right]
