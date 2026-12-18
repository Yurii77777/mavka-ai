"""Check routing into the authored questionnaire. This is not a comprehension exam."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))
import hear
import introduce
import playroom
import pour
from overlap import material, partition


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


def normalized(text):
    return " ".join(text.casefold().replace("’", "'").replace("ʼ", "'").rstrip(".?! ").split())


def audit_prompts(encode, paths, counts_only):
    """Check further open sets in order, without loading a predictor or printing text."""
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("use distinct set names for an unambiguous overlap ledger")
    inputs = ((p.stem, p.read_text(encoding="utf-8").splitlines()) for p in paths)
    report = {}
    for name, rows, rejects in partition(encode, material(introduce.LESSONS), inputs):
        report[name] = {"kept": len(rows), "removed": len(rejects),
                        "by_reason": Counter(r[-1] for r in rejects)}
        if not counts_only:
            report[name]["excluded"] = [r[1:] for r in rejects]
    return report


def screened(encode, *, prepare=False):
    root = ROOT / "results"
    original = root / "intro-original"
    inputs = {name: (original / f"intro-{name}.tsv").read_text(encoding="utf-8").splitlines()
              for name in ("dev", "audit")}
    records = ["set\tline\tmatch\treason"]
    outputs, summary, removed = {}, {}, {}
    for name, rows, rejects in partition(encode, material(introduce.LESSONS), inputs.items()):
        records.extend("\t".join(map(str, record)) for record in rejects)
        outputs[root / f"intro-{name}.tsv"] = rows
        removed[name] = [inputs[name][n - 1].split("\t") for _, n, *_ in rejects]
        summary[name] = {"kept": len(rows), "removed": len(rejects),
                         "by_reason": Counter(r[-1] for r in rejects)}
    outputs[original / "excluded.tsv"] = records
    for path, lines in outputs.items():
        expected = "".join(line + "\n" for line in lines)
        if prepare:
            path.write_text(expected, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != expected:
            raise ValueError(f"changed questionnaire split: {path.name}, review before scoring")
    return summary, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary", nargs=2, metavar=("STORE", "TOKENIZER"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="rebuild the split without scoring")
    mode.add_argument("--overlap", type=Path, nargs="+", metavar="SET.tsv",
                      help="only screen prompts in column 2 against lessons and preceding rows")
    parser.add_argument("--counts-only", action="store_true", help="omit individual responses")
    args = parser.parse_args()
    lessons = pour.practice([introduce.LESSONS / "intro.jsonl"])
    openings = [r["question"] for _, r in lessons if r["key"] == "welcome"]
    profile = introduce.Portrait([introduce.LESSONS / "profile.jsonl"])
    encode = introduce.uk.Words(playroom.Reader(), profile, openings)
    if args.overlap:
        print(json.dumps(audit_prompts(encode, args.overlap, args.counts_only), ensure_ascii=False, indent=2))
        return
    split, removed = screened(encode, prepare=args.prepare)
    if args.prepare:
        print(json.dumps(split, indent=2))
        return
    course = playroom.Course()
    model = course.intro.topics
    report = {"task": "questionnaire routing", "split": split, "training": recognize(lessons, model),
              "parameters": course.intro.parameters, "topics": len(model.labels),
              "examples": sum(map(len, model.support.values()))}
    if hasattr(model, "weights"):
        report["coefficients"] = dict(zip(("score", "log_frequency", "cosine", "missing", "outside"),
                                          model.weights.tolist(), strict=True))
        report["margin"] = model.margin
        if hasattr(model, "held"):
            report["held_out"] = {
                name: {"wins": n, "accepted": accepted}
                for name, (n, accepted) in zip(("correct", "incorrect"), model.held, strict=True)
            }
    for name in ("dev", "audit"):
        path = ROOT / "results" / ("intro-" + name + ".tsv")
        rows = [s.split("\t") for s in path.read_text(encoding="utf-8").splitlines()]
        if any(k not in model.labels for k, _ in rows + removed[name]):
            raise ValueError(f"unknown questionnaire topic in {path}")
        checks = {"sha256": sha256(path.read_bytes()).hexdigest()}
        for tag, group in (("kept", rows), ("excluded_regression", removed[name])):
            checks[tag] = {"play": evaluate(group, lambda _, q: playroom.PlaySession(course).hear(q))}
            if args.ordinary:
                with closing(hear.hub(*args.ordinary, memory=":memory:")) as hub:
                    checks[tag]["ordinary"] = evaluate(group, hub.hear)
            if args.counts_only:
                for row in checks[tag].values():
                    del row["exceptions"]
        report[name] = checks
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
