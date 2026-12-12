"""Answer structured graph questions, keeping link-assisted predictions separate from facts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research
import value


def answer(rows, contexts, questions, lookup, budget, policy="active", practice_log=None):
    graph = defaultdict(dict)
    proofs = {}
    for row in rows:
        slot = row["subject"], row["predicate"]
        if slot in proofs or not row["events"]:
            raise ValueError(f"missing or ambiguous evidence for {slot}")
        graph[slot[0]][slot[1]] = row["value"]
        proofs[slot] = row["events"]
    unanswered = questions - proofs.keys()
    defaults, probes = value.alternatives(graph, contexts, unanswered)
    practice = []
    if policy == "active" and budget >= 5 and probes:
        exercises, keys = value.calibration(graph, contexts)
        stats, practice = value.practice(exercises, keys, lookup, budget // 5)
        predictions, log = value.investigate(defaults, probes, stats, lookup, budget-len(practice))
    else:
        predictions, log = value.online(defaults, probes, lookup, budget, joint=True)
    if practice_log is not None:
        practice_log.extend(practice)
    traces = defaultdict(list)
    for probe in log:
        traces[probe["subject"], probe["predicate"]].append(probe)
    for slot in sorted(questions):
        s, p = slot
        if slot in proofs:
            yield dict(subject=s, predicate=p, value=graph[s][p], status="recorded", events=proofs[slot])
        else:
            result = predictions[slot]
            yield dict(subject=s, predicate=p, value=result, baseline=defaults[slot],
                       status="hypothesis" if result else "unknown", probes=traces[slot])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("graph", type=Path, help="graph.jsonl from research.py")
    parser.add_argument("contexts", type=Path)
    parser.add_argument("questions", type=Path, help='JSONL records with subject and predicate')
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--policy", choices=("active", "joint"), default="active")
    parser.add_argument("--practice-log", type=Path, help="new JSONL file with calibration lookups")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("negative budget")
    questions = {(r["subject"], r["predicate"]) for r in research.read(args.questions)}
    uri = Path(research.discover.disk.world(args.store)).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        db.execute("begin")
        practice = []
        for row in answer(research.read(args.graph), dict(research.read(args.contexts)), questions,
                          value.Links(db), args.budget, args.policy, practice):
            for key in ("subject", "baseline", "value"):
                if row.get(key):
                    name = db.execute("select title from thing where sid=?", (row[key],)).fetchone()
                    if name:
                        row[key + "_title"] = name[0]
            print(json.dumps(row, ensure_ascii=False))
        if args.practice_log:
            research.write(args.practice_log, practice)
    finally:
        db.close()


if __name__ == "__main__":
    main()
