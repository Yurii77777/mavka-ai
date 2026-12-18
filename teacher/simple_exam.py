"""Offline household readers on short, independently labelled human questions."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import question_exam as first
from question_exam import require
from question_grade import Result, correct, grade, understood, wilson_upper
import selection
import selection_exam as trial
from simple_data import ROOT, PROPERTIES, choose, public_material, validate, verify_source
import dictionary
import playroom
import proof
from proof import Answer, Task
from reference import Reference

LOCK = HERE / "trials/simple/inputs.json"


def signature(packet):
    """Bind both the task and the teachers before the first prediction."""
    paths = [*playroom.REFERENCE, first.BUNDLED_TALK, playroom.CASES,
             HERE / "trials/household/SHA256", HERE / "trials/household/COURSE.sha256",
             HERE / "trials/selection/inputs.json", HERE / "trials/selection/discussions.tsv",
             *(HERE / name for name in ("question.py", "question_exam.py", "question_grade.py",
                                        "selection.py", "selection_exam.py", "selection_data.py",
                                        "simple_data.py", "simple_exam.py", "playroom.py", "overlap.py",
                                        "dictionary.py", "taxonomy.py", "reading.py", "goal.py")),
             *(ROOT / "kb" / p for p in ("proof.py", "reference.py", "typed.py", "pour.py", "alignment.py")),
             ROOT / "results/objects.tsv",
             *(ROOT / "lang/uk" / p for p in ("play.py", "utter.py", "grammar.jsonl", "government.json"))]
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"files": hashes, "agreed": sha256(packet.read_bytes()).hexdigest()}


def training(uk, frozen, forums):
    """Use the historical span index only to reproduce the masked training examples.

    After encoding, neither the historical graph nor its proof keys are
    available to prediction. All inference uses the current course.
    """
    paths = [frozen / p.relative_to(ROOT) for p in playroom.REFERENCE if p.name != "object-handbook.jsonl"]
    first.verify("COURSE.sha256", frozen, paths)
    encoder = SimpleNamespace(uk=uk, reference=Reference(paths, uk.terms, "objects:uk"))
    sets = []
    for name, counts in (("train", (4000, 600)), ("cal", (400, 98))):
        original = first.labelled(encoder, name)
        extra = trial.paired_inputs(encoder, forums[name])
        require((len(original), len(extra)) == counts, "incorrect lesson count")
        sets.append(original + extra)
    return sets


def encoding(rows):
    """Hash every representation, even ambiguous lessons omitted by the reader."""
    fingerprint, unbound = sha256(), Counter()
    for x, task in rows:
        if x.pattern(task) is None:
            unbound[task.action] += 1
        item = (x.vector, list(map(sorted, x.subjects)), list(map(sorted, x.targets)), task)
        fingerprint.update(json.dumps(item, separators=(",", ":")).encode() + b"\n")
    return dict(rows=len(rows), unbound=dict(unbound), sha256=fingerprint.hexdigest())


def proved(book, task):
    _, path = book.inferred.get((task.subject, task.relation), ((), ()))
    return proof.resolve(book, task, proof.partition(book, task.relation, path))


def target_id(course, value):
    """Only a unique full-span match identifies a proposed value. Keep unknown targets."""
    if not value:
        return ""
    words = course.uk.terms(value, any_case=True)
    hits = tuple(first.slots({}, course.reference.targets, words))
    if len(hits) == 1 and (hits[0].start, hits[0].end) == (0, len(words)) and len(hits[0].targets) == 1:
        return next(iter(hits[0].targets))
    return "unmapped"


def key(course, record):
    label = record["first"]
    if label[0] in PROPERTIES:
        rel, subject, action, value, sign = label
        task = Task(action, subject, PROPERTIES[rel], target_id(course, value), sign)
    else:
        task = Task("pass" if label == ["D"] else "clarify")
    answer = proved(course.reference, task)
    return dict(key=task, expected=answer.state, proof=answer.evidence, named=record["named"])


def incumbent(book, text):
    """The current reference path, including live rank exclusions."""
    reading = book.read(text)
    if not reading or not reading.subject:
        return Result(Task("clarify" if reading else "pass"), False)
    target = reading.proposed
    task = Task("check" if target else "get", reading.subject, reading.concept, target, int(bool(target)))
    if reading.status == "answer":
        state = "no" if reading.counter else "yes" if target else "get"
        return Result(task, True, Answer(state, tuple(f for f in reading.evidence if proof.documented(f))))
    if reading.status == "tentative":
        return Result(task, True, Answer("tentative", reading.evidence))
    return Result(task, True)


def predict(course, texts, sets):
    """Do not accept labels, sources, reference answers or the availability of a proof as input."""
    book = course.reference
    examples = first.inputs(course, texts)
    yield "A", [incumbent(book, q) for q in texts], None
    for name, method, relative in (("B", first.nearest, False), ("V", first.trained, False),
                                   ("B_relative", first.nearest, True), ("G", first.trained, True)):
        if relative:
            reader, gate = selection.fit(*sets, search=method is first.nearest)
            encoded = list(map(selection.relative, examples))
        else:
            reader, gate = first.fit(*sets, method)
            encoded = examples
        guesses, candidates = [], []
        for x in encoded:
            ranked = reader.rank(x)
            take = gate.accepts(ranked)
            guesses.append(Result(ranked.task, take, proved(book, ranked.task) if take else Answer()))
            candidates.append({x.bind(p) for p in reader.patterns})
        yield name, guesses, candidates


def interval(k, n):
    if n:
        return [round(1 - wilson_upper(n-k, n), 5), round(wilson_upper(k, n), 5)]


def measure(rows, guesses, candidates, masks):
    if candidates is not None:
        guesses = [r._replace(candidate=row["key"] in pool)
                   for r, row, pool in zip(guesses, rows, candidates, strict=True)]
    counts = grade(rows, guesses, set())
    if candidates is None:
        counts.pop("candidate", None)
    failures, groups = Counter(), defaultdict(list)
    for row, result, mask in zip(rows, guesses, masks, strict=True):
        if row["key"].subject:
            groups[mask].append(understood(row, result))
            if row["expected"] == "?":
                counts["unanswerable"] += 1
                counts["unanswerable_full"] += row["key"] == result.task
            elif not correct(row, result):
                if not result.candidate:
                    failures["not_represented"] += 1
                elif result.task != row["key"]:
                    failures["wrong_reading"] += 1
                elif not result.accepted:
                    failures["rejected"] += 1
                else:
                    failures["proof_mismatch"] += 1
            if correct(row, result) and any(p.startswith("handbook/") for p in result.answer.evidence):
                counts["proved_from_supplement"] += 1
        elif row.get("named"):
            counts["named_controls"] += 1
            counts["named_intrusions"] += result.accepted
        counts["tentative"] += result.answer.state == "tentative"
    require(sum(failures.values()) + counts["proved"] == counts["answerable"], "unreconciled results")
    rates = {k: interval(counts[k], counts[n]) for k, n in
             (("triples", "questions"), ("proved", "answerable"), ("intrusions", "controls"))}
    rates["precision"] = interval(counts["proved"], counts["issued"])
    return dict(counts, losses=dict(failures), wilson95=rates, target_forms=len(groups),
                all_correct_forms=sum(all(v) for v in groups.values()))


def criteria(report):
    """The open single-question thresholds never substitute for the other release checks."""
    v = Counter(report["V"])
    return dict(size=50 <= v["total"] <= 100 and v["questions"] >= 25,
                triples=5*v["triples"] >= 3*v["questions"] > 0,
                baselines=v["triples"] >= max(report["A"].get("triples", 0), report["B"].get("triples", 0)),
                precision=20*v["proved"] >= 19*v["issued"] > 0,
                binary=v["bad_binary"] == 0,
                controls=v["controls"] > 0 and 20*v["intrusions"] <= v["controls"])


def changes(rows, baseline, challenger):
    """Net counts can hide a lost proof or a new intrusion on another question."""
    deltas = {k: dict(gained=0, lost=0) for k in ("triples", "proved", "intrusions")}
    for row, old, new in zip(rows, baseline, challenger, strict=True):
        if row["key"].subject:
            comparisons = (("triples", understood(row, old), understood(row, new)),
                           ("proved", correct(row, old), correct(row, new)))
        else:
            comparisons = (("intrusions", old.accepted, new.accepted),)
        for metric, before, after in comparisons:
            if before != after:
                deltas[metric]["gained" if after else "lost"] += 1
    return deltas


def evaluate(course, sets, sample, prior):
    texts = [r["q"] for r in sample]
    predictions = list(predict(course, texts, sets))
    # Only after all five outputs are fixed may the grader see interpretations.
    keys = [key(course, r) for r in sample]
    seen = {first.inventory(course, q)[0] for q in set(prior)}
    masks = [first.inventory(course, q)[0] for q in texts]
    before = Reference([p for p in playroom.REFERENCE if p.name != "object-handbook.jsonl"],
                       course.uk.terms, "objects:uk")
    old = [proved(before, row["key"]).state != "?" for row in keys]
    new = [row["expected"] != "?" for row in keys]
    output = dict(added=sum(b and not a for a, b in zip(old, new)), lost=sum(a and not b for a, b in zip(old, new)),
                  unmapped=sum(r["key"].target == "unmapped" for r in keys))
    results_by_tag = {tag: results for tag, results, _ in predictions}
    output["changes"] = {f"V_against_{tag}": changes(keys, results_by_tag[tag], results_by_tag["V"])
                         for tag in ("A", "B")}
    slices = {"all": range(len(keys)), "unseen": [i for i, m in enumerate(masks) if m not in seen],
              "familiar": [i for i, m in enumerate(masks) if m in seen]}
    for name, indices in slices.items():
        def subset(items):
            return [items[i] for i in indices] if items is not None else None
        output[name] = {tag: measure(subset(keys), subset(results), subset(pool), subset(masks))
                        for tag, results, pool in predictions}
    checks = criteria(output["all"])
    checks["properties"] = {r["key"].relation for r in keys if r["key"].subject} == set(PROPERTIES.values())
    checks["named_controls"] = any(not r["key"].subject and s["named"] for r, s in zip(keys, sample))
    output["open_checks"] = checks
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "score"))
    parser.add_argument("packet", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--documents", type=Path, help="verify selected excerpts against local previews")
    args = parser.parse_args()
    expected = json.loads(LOCK.read_text(encoding="utf-8"))
    require(signature(args.packet) == expected["signature"], "changed exam inputs")
    reviews = args.packet.with_name("reviews.json")
    require(sha256(reviews.read_bytes()).hexdigest() == expected["reviews"]["sha256"], "changed review record")
    forums, prior = public_material(args.previous, args.panel)
    rows = list(map(json.loads, args.packet.read_text(encoding="utf-8").splitlines()))
    subjects = set(dictionary.catalogue()[0].values()) - {None}
    for row in rows:
        validate(row, subjects)
    sample, info = choose(rows, prior)
    require(info == expected["sample"], "selection differs from registration")
    if args.documents:
        for row in sample:
            path = args.documents / (row["site_id"] + ".html")
            verify_source(row, path.read_text(encoding="utf-8"))
    course = first.Course(talk=first.BUNDLED_TALK)
    sets = training(course.uk, args.frozen, forums)
    report = dict(sample=info, train=encoding(sets[0]), calibration=encoding(sets[1]))
    require([report["train"], report["calibration"]] == expected["historical"], "changed lesson encoding")
    if args.mode == "score":
        report.update(evaluate(course, sets, sample, prior))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
