"""Test plans that agree here but can be separated by one intervention.

An executor supplies distinguish(reference, rival). It returns a Witness
of different outcomes on the same modified input, or None. Values and
interventions belong to the audit trail, never to the learned features.
"""
import math
from typing import NamedTuple

import numpy as np

import goal


class Witness(NamedTuple):
    change: object
    reference: object
    rival: object


class Challenge(NamedTuple):
    relation: object
    delta: int
    demand: float
    alignment: float
    risk: float
    witnesses: tuple


def compare(lexicon, text, path, ties, distinguish, *, learning):
    """Orient both features towards including the disputed occurrence."""
    direction, names, evidence = lexicon
    ids = {r: i for i, r in enumerate(names)}
    scores = evidence(text[::direction])

    def alignment(route):
        columns = [ids[r] for r in route]
        points = goal.locate(scores, columns)
        if not points:
            return -math.inf
        return sum(float(scores[i, j]) for i, j in zip(points, columns))

    base = alignment(path)
    if not math.isfinite(base):
        return
    for tie in ties:
        best = max(map(alignment, tie.paths))
        if not math.isfinite(best):
            continue
        proof = []
        for other in tie.paths:
            # In training the given path is the reference. At inference
            # the challenger must show how the proposed result can fail.
            w = distinguish(path, other) if learning else distinguish(other, path)
            if w is None or w.reference == w.rival:
                break
            proof.append((other, w))
        else:
            # One indistinguishable placement cancels the whole challenge.
            yield tie, math.tanh(tie.delta * (best - base) / 2), tuple(proof)


def examples(lexicon, estimate, text, reference, execute, distinguish):
    """One group per held-out lesson with a checked, executable reference."""
    path = tuple(reference)
    if not path or len(path) > len(text) or not set(path).issubset(lexicon[1]):
        return []
    answer = execute(path)
    if answer is None:
        return []
    scores = estimate(text)

    def ties():
        for delta in (-1, 1):
            for _, r, demand in goal.edits(scores, path, delta):
                same = tuple(p for p in goal.variants(path, r, delta) if p and execute(p) == answer)
                if same:
                    yield goal.Tie(r, delta, demand, same)

    # Deleting from the reference removes a required action. Inserting
    # into it introduces a spare one, even if today's answer is identical.
    pairs = compare(lexicon, text, path, ties(), distinguish, learning=True)
    return [((t.demand, alignment), t.delta < 0) for t, alignment, _ in pairs]


def calibrate(groups):
    """Equal initial mass per question, then equal total mass per direction."""
    blocks = [group for group in groups if group]
    sample = [(x, needed, 1/len(g)) for g in blocks for x, needed in g]
    if len({needed for _, needed, _ in sample}) < 2:
        return None
    weights = np.array([w for _, _, w in sample])
    labels = np.array([needed for _, needed, _ in sample], dtype=bool)
    for mask in (labels, ~labels):
        weights[mask] *= len(blocks) / (2 * weights[mask].sum())
    # goal.calibrate models the probability of the negative class.
    return goal.calibrate(((x, not needed) for x, needed, _ in sample), weights=weights)


def challenger(lexicon, policy):
    if policy is None:
        return None

    def compete(text, path, ties, distinguish):
        for tie, alignment, proof in compare(lexicon, text, path, ties, distinguish, learning=False):
            needed = policy.risk((tie.demand, alignment))
            risk = needed if tie.delta > 0 else 1 - needed
            yield Challenge(tie.relation, tie.delta, tie.demand, alignment, risk, proof)

    return compete
