"""Aggregate the household trial. Never load input text or fit a reader here."""
from collections import Counter, defaultdict
from math import sqrt
from typing import NamedTuple

import numpy as np

from question import Task
from question_proof import Answer


class Result(NamedTuple):
    task: Task
    accepted: bool
    answer: Answer = Answer()
    candidate: bool = True


def pairs(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get("pair"):
            groups[row["pair"]].append(i)
    for indexes in groups.values():
        if len(indexes) != 2:
            raise ValueError("each pair needs exactly two questions")
        i, j = indexes
        if any(rows[i][k] != rows[j][k] for k in ("family", "key", "expected", "proof")):
            raise ValueError("both questions need the same interpretation and proof")
        if rows[i]["key"][1]:
            yield i, j


def understood(row, result):
    return result.task[:3] == tuple(row["key"][:3])


def correct(row, result):
    return (result.accepted and result.task == Task(*row["key"])
            and row["expected"] != "?" and result.answer.state == row["expected"]
            and bool(row["proof"]) and result.answer.evidence == tuple(row["proof"]))


def wilson_upper(failures, n, z=1.959963984540054):
    if not n:
        return 1.
    p = failures / n
    return (p + z*z/(2*n) + z * sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)


def grade(rows, predictions, held):
    """Count the raw reading before abstention, the decision and the proof separately."""
    counts = Counter(issued=0, proved=0, yes=0, no=0, bad_binary=0)
    for row, result in zip(rows, predictions, strict=True):
        gold = Task(*row["key"])
        counts["total"] += 1
        if gold.subject:
            counts["questions"] += 1
            counts["candidate"] += result.candidate
            counts["action"] += result.task.action == gold.action
            counts["subject"] += result.task.subject == gold.subject
            counts["relation"] += result.task.relation == gold.relation
            counts[gold.action] += 1
            counts[gold.action + "_triples"] += understood(row, result)
            if gold.target:
                counts["target"] += result.task.target == gold.target
                counts["sign"] += result.task.sign == gold.sign
            counts["triples"] += understood(row, result)
            counts["full"] += result.task == gold
            counts["accepted_full"] += result.accepted and result.task == gold
            if gold.subject in held:
                counts["held"] += 1
                counts["held_triples"] += understood(row, result)
        else:
            counts["controls"] += 1
            counts[gold.action] += 1
            counts[gold.action + "_correct"] += result.task == gold
            counts["intrusions"] += result.accepted
            counts[gold.action + "_intrusions"] += result.accepted
            if "pair" not in row and "family" in row:
                counts["guard_intrusions"] += result.accepted
        counts["answerable"] += row["expected"] != "?"
        if result.answer.state != "?":
            counts["issued"] += 1
            ok = correct(row, result)
            counts["proved"] += ok
            counts[result.answer.state + "_proved"] += ok
            if result.answer.state in ("yes", "no"):
                counts[result.answer.state] += 1
                counts["bad_binary"] += not ok

    for i, j in pairs(rows):
        counts["pairs"] += 1
        counts["pair_hits"] += all(understood(rows[k], predictions[k]) for k in (i, j))
        full = all(predictions[k].task == Task(*rows[k]["key"]) for k in (i, j))
        counts["pair_full"] += full
        if rows[i].get("novel") or rows[j].get("novel"):
            counts["novel"] += 1
            counts["novel_full"] += full
    return counts


def comparison(rows, baseline, proposed, seed=20261216):
    """Resample complete families with replacement. Keep paired outcomes together."""
    families = defaultdict(list)
    for i, j in pairs(rows):
        def hit(results):
            return int(all(understood(rows[k], results[k]) for k in (i, j)))

        families[rows[i]["family"]].append(hit(proposed) - hit(baseline))
    if not families:
        raise ValueError("empty paired trial")
    groups = [families[k] for k in sorted(families)]
    draws = np.random.default_rng(seed).integers(len(groups), size=(10000, len(groups)))
    totals = np.array(list(map(sum, groups)))[draws].sum(axis=1)
    sizes = np.array(list(map(len, groups)))[draws].sum(axis=1)
    return np.quantile(totals / sizes, [.025, .975]).tolist()


def admission(current, nearest, learned, interval):
    c = learned
    n = c["pairs"]
    if any(a["pairs"] != n for a in (current, nearest)):
        raise ValueError("mismatched denominators")
    return {
        "design": (n == 160 and c["controls"] == 180 and c["questions"] == 320),
        "understanding": c["pair_hits"] * 10 >= n * 6,
        "advantage": (c["pair_hits"] - nearest["pair_hits"]) * 10 >= n,
        "interval": interval[0] > 0,
        "current": c["pair_hits"] >= current["pair_hits"],
        "new_words": c["novel"] >= 32 and c["novel_full"] * 2 >= c["novel"],
        "precision": c["issued"] > 0 and c["proved"] * 20 >= c["issued"] * 19,
        "coverage": c["answerable"] >= 80 and c["proved"] * 10 >= c["answerable"] * 7,
        "binary": c["bad_binary"] == 0,
        "interference": wilson_upper(c["intrusions"], c["controls"]) <= .05,
    }
