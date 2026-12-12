"""Compare priority policies on the same masked graph. Spend one lookup per directed pair."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research
import reason
import value


def evaluate(answers, defaults, gold):
    rescued = lost = 0
    for key, target in gold.items():
        before = defaults[key] == target
        after = answers[key] == target
        rescued += after and not before
        lost += before and not after
    return dict(correct=sum(answers[k] == v for k, v in gold.items()), rescued=rescued, lost=lost)


def run(rows, contexts, lookup, out, budget, trials):
    refs = reason.index(r for r in rows if r["witness"] == "card")
    graph, gold = research.split(refs)
    questions = set(gold)
    if not questions:
        raise ValueError("no hidden questions for the chosen snapshot")
    research.write(out / "questions.jsonl", (dict(subject=s, predicate=p) for s,p in sorted(questions)))
    research.write(out / "graph.jsonl", (dict(subject=s, predicate=p, value=o,
                   events=reason.check(o, refs[s,p])[1]) for s,p,o in research.triples(graph)))
    defaults, probes = value.alternatives(graph, contexts, questions)
    exercises, keys = value.calibration(graph, contexts)
    stats, training = value.practice(exercises, keys, lookup, budget // 5)
    research.write(out / "practice.jsonl", training)
    result = dict(total=len(gold), original=evaluate(defaults, defaults, gold)["correct"],
                  training=len(training), evidence=stats, policies={})
    for name, seed in [("active", None), ("support", None)] + [(f"random-{i}", i) for i in range(trials)]:
        learning = name != "support"
        answers, log = value.investigate(defaults, probes, stats if learning else None, lookup,
                                         budget-len(training) if learning else budget, seed)
        result["policies"][name] = dict(checks=len(log), **evaluate(answers, defaults, gold))
        research.write(out / f"{name}.jsonl", log)
        if name == "active":
            research.write(out / "answers.jsonl", (dict(subject=s, predicate=p, baseline=defaults[s,p],
                prediction=answers[s,p], expected=gold[s,p]) for s, p in sorted(questions)))
    for name in ("online", "joint"):
        predictions, log = value.online(defaults, probes, lookup, budget, joint=name == "joint")
        result["policies"][name] = dict(checks=len(log), **evaluate(predictions, defaults, gold))
        research.write(out / f"{name}.jsonl", log)
        research.write(out / f"{name}-answers.jsonl", (dict(subject=s, predicate=p, baseline=defaults[s,p],
            prediction=predictions[s,p], expected=gold[s,p]) for s, p in sorted(questions)))
    research.write(out / "metrics.jsonl", [result])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("sources", type=Path)
    parser.add_argument("contexts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, help="create a new reference snapshot at this offset")
    parser.add_argument("--limit", type=int, default=100000)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.budget < 5 or args.trials < 1:
        parser.error("budget >= 5 and trials >= 1 required")
    if args.start is not None:
        if args.start < 0 or args.limit < 1:
            parser.error("need a non-negative start and a positive limit")
        rows = research.snapshot(args.store, args.limit, "card", "wikidata", args.start)
        research.write(args.sources, (r for r in rows if r["witness"] == "card"))
    args.out.mkdir(exist_ok=False, parents=True)
    uri = Path(research.discover.disk.world(args.store)).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        db.execute("begin")
        metrics = run(research.read(args.sources), dict(research.read(args.contexts)),
                      value.Links(db), args.out, args.budget, args.trials)
        print(json.dumps(metrics, ensure_ascii=False))
    finally:
        db.close()
