"""Blind scoring for the second question trial. Takes no access to the reader."""
from collections import Counter, defaultdict
from itertools import combinations, product

from question import Task
from question_grade import admission, comparison, correct, grade, pairs, understood, wilson_upper


def families(records, masks=None):
    """A frame shared by either form joins the two pairs, transitively.

    With masks, also join pairs with Jaccard similarity >= 4/5 between
    any two sets of content lemmas. Empty sets carry no such evidence.
    """
    items = list(pairs(records))
    ids = list(range(len(items)))

    def join(i, j):
        a, b = ids[i], ids[j]
        if a != b:
            ids[:] = [a if v == b else v for v in ids]

    first = {}
    for n, indexes in enumerate(items):
        for i in indexes:
            frame = records[i]["frame"]
            join(first.setdefault(frame, n), n)
    if masks is not None:
        words = [set(m) - {"@"} for m in masks]
        for a, b in combinations(range(len(items)), 2):
            for i, j in product(items[a], items[b]):
                x, y = words[i], words[j]
                if x and y and 5 * len(x & y) >= 4 * len(x | y):
                    join(a, b)
                    break

    result = list(records)
    for group, indexes in zip(ids, items, strict=True):
        for i in indexes:
            result[i] = dict(records[i], family=group)
    sizes = Counter(ids)
    return result, dict(groups=len(sizes), largest=max(sizes.values(), default=0),
                        sizes=dict(sorted(Counter(sizes.values()).items())))


def failures(records, predictions, ties=()):
    """Assign at most one failure stage to each question with an available proof."""
    out = Counter(missing_candidate=0, tied=0, wrong_choice=0, abstained=0, failed_proof=0)
    for i, (row, pred) in enumerate(zip(records, predictions, strict=True)):
        if row["expected"] == "?" or correct(row, pred):
            continue
        if not pred.candidate:
            out["missing_candidate"] += 1
        elif i in ties:
            out["tied"] += 1
        elif pred.task != Task(*row["key"]):
            out["wrong_choice"] += 1
        elif not pred.accepted:
            out["abstained"] += 1
        else:
            out["failed_proof"] += 1
    return dict(out)


def interference(records, predictions, mentions):
    groups = defaultdict(list)
    for row, pred, known in zip(records, predictions, mentions, strict=True):
        if not row["key"][1]:
            groups[row["control"]].append((pred, known))
    report = {}
    for k, values in groups.items():
        count = sum(p.accepted for p, _ in values)
        report[k] = dict(total=len(values), intrusions=count, upper=wilson_upper(count, len(values)),
                         proposed=sum(bool(p.task.subject) for p, _ in values),
                         named=sum(bool(n) for _, n in values),
                         named_proposed=sum(bool(p.task.subject) for p, n in values if n),
                         named_intrusions=sum(p.accepted for p, n in values if n))
    return report


def control_counts(records, mentions):
    """An absent subject makes an intrusion impossible for the learned gate."""
    named = Counter(r["control"] for r, known in zip(records, mentions, strict=True)
                    if known and not r["key"][1])
    if (named["clarify"] < 20 or named["pass"] < 20 or named["forum"] < 10
            or wilson_upper(0, sum(named.values())) > .05):
        raise ValueError("insufficient controls with recognised subjects")
    return dict(named)


def changes(records, before, after):
    """Count both directions. A zero net change may hide many flips."""
    def difference(left, right):
        data = Counter(zip(left, right, strict=True))
        return dict(gained=data[False, True], lost=data[True, False])

    def indicators(results):
        yield [all(understood(records[i], results[i]) for i in ids) for ids in pairs(records)]
        yield [correct(r, p) for r, p in zip(records, results, strict=True)]
        yield [p.accepted for r, p in zip(records, results, strict=True) if not r["key"][1]]

    return {k: difference(a, b) for k, a, b in
            zip(("pairs", "proofs", "intrusions"), indicators(before), indicators(after), strict=True)}


def score(records, coarse, held, mentions, predictions, ties=None):
    control_counts(records, mentions)
    scores = {}
    for name, results in predictions.items():
        metrics = grade(records, results, held)
        if name == "A":
            del metrics["candidate"]
        else:
            missed = failures(records, results, (ties or {}).get(name, ()))
            if sum(missed.values()) + metrics["proved"] != metrics["answerable"]:
                raise ValueError("failure accounting")
            metrics["failures"] = missed
        groups = interference(records, results, mentions)
        metrics["controls_by_group"] = groups
        n = sum(g["named"] for g in groups.values())
        k = sum(g["named_intrusions"] for g in groups.values())
        metrics["named_controls"] = dict(total=n, intrusions=k, upper=wilson_upper(k, n))
        metrics["upper"] = wilson_upper(metrics["intrusions"], metrics["controls"])
        scores[name] = dict(metrics)

    g = scores["G"]
    contrasts = {}
    for other in ("B", "B_original", "V", "V_base"):
        contrasts[other] = dict(
            pairs=g["pair_hits"] - scores[other]["pair_hits"],
            changes=changes(records, predictions[other], predictions["G"]),
            interval=comparison(records, predictions[other], predictions["G"]),
            coarse_interval=comparison(coarse, predictions[other], predictions["G"]),
        )
    checks = admission(scores["A"], scores["B"], g, contrasts["B"]["interval"])
    checks["original_search"] = (contrasts["B_original"]["pairs"] * 10 >= g["pairs"]
                                  and contrasts["B_original"]["interval"][0] > 0)
    checks["families"] = len({r["family"] for r in records if r["key"][1]}) >= 120
    groups = g["controls_by_group"]
    checks["controls"] = ({k: a["total"] for k, a in groups.items()}
                          == {"clarify": 40, "pass": 40, "forum": 100}
                          and all(a["intrusions"] * 20 <= a["total"] for a in groups.values()))
    effects = {name: changes(records, predictions[name + "_base"], predictions[name])
               for name in ("V", "G")}
    return dict(scores=scores, difference_G_minus=contrasts, added_dialogues=effects,
                criteria=checks, passed=all(checks.values()))
