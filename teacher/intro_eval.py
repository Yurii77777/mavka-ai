"""Reproduce the self-description checks without sending examples to persistent memory."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))
import hear
import introduce
import playroom
import pour


def evaluate(rows, predict):
    counts = Counter()
    exceptions = []
    for i, (expected, question) in enumerate(rows):
        reply = predict(i, question) or {}
        actual = reply.get("topic")
        if expected == "outside":
            if actual:
                outcome = "intercepted"
            elif reply.get("from") == "profile":
                outcome = "extra_clarification"
            else:
                outcome = "passed_through"
        elif expected == actual:
            outcome = "correct"
        elif actual:
            outcome = "wrong_topic"
        elif reply.get("key"):
            outcome = "other_key"
        elif reply.get("clarify") or reply.get("status") == "clarify":
            outcome = "clarified"
        else:
            outcome = "missed"
        counts[outcome] += 1
        if outcome not in ("correct", "passed_through"):
            exceptions.append([i + 1, outcome, actual or reply.get("status"), hear.words(reply or None)])
    return {"counts": counts, "exceptions": exceptions}


def recognize(rows, model):
    counts = Counter()
    for _, row in rows:
        key = row["key"]
        match = model.read(row["question"])
        found = match[0] if match else "outside"
        if key == "outside":
            counts["passed_through" if found == key else "intercepted"] += 1
        else:
            counts["correct" if found == key else ("missed" if not match else "wrong_topic")] += 1
    return counts


def cross_validate(course, rows, contrasts):
    # Deterministic development split. Keep both the labels and the opening
    # phrases of the held-out lessons out of the learner.
    rows = list(rows)
    random.Random(43167).shuffle(rows)
    counts = Counter()
    for fold in range(5):
        train = [r for i, r in enumerate(rows) if i % 5 != fold]
        openings = [r["question"] for _, r in train if r["key"] == "welcome"]
        encode = introduce.uk.Words(course.uk.reader, course.intro.profile, openings)
        test = rows[fold::5]
        withheld = {normalized(r["question"]) for _, r in test}
        other = [row for row in contrasts if normalized(row[1]["question"]) not in withheld]
        model = introduce.Topics(encode, train, other)
        counts.update(recognize(test, model))
    return counts


def normalized(text):
    return " ".join(text.casefold().replace("’", "'").replace("ʼ", "'").rstrip(".?! ").split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ordinary", nargs=2, metavar=("STORE", "TOKENIZER"))
    args = parser.parse_args()
    course = playroom.Course()
    model = course.intro.topics
    lessons = pour.practice([introduce.LESSONS / "intro.jsonl"])
    contrasts = pour.practice([introduce.LESSONS / "uk.jsonl"])
    seen = {normalized(r["question"]) for _, r in lessons}
    if len(seen) != len(lessons):
        raise ValueError("repeated introduction question could leak across folds")
    seen.update(normalized(r["question"]) for _, r in contrasts)
    report = {"training": recognize(lessons, model), "five_fold": cross_validate(course, lessons, contrasts),
              "parameters": course.intro.parameters, "topics": len(model.labels),
              "examples": sum(map(len, model.support.values()))}
    for name in ("dev", "audit"):
        path = ROOT / "results" / ("intro-" + name + ".tsv")
        rows = [s.split("\t") for s in path.read_text(encoding="utf-8").splitlines()]
        for key, text in rows:
            if key not in model.labels or normalized(text) in seen:
                raise ValueError(f"unknown topic or repeated prompt in {path}: {text}")
            seen.add(normalized(text))
        checks = {"sha256": sha256(path.read_bytes()).hexdigest()}
        checks["play"] = evaluate(rows, lambda _, q: playroom.PlaySession(course).hear(q))
        if args.ordinary:
            with closing(hear.hub(*args.ordinary, memory=":memory:")) as hub:
                checks["ordinary"] = evaluate(rows, hub.hear)
        report[name] = checks
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
