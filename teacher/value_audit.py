"""Independently check the logs, budget and live hyperlinks of one masked experiment."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research
import reason
from audit_research import require


def audit(db, rows, out, budget):
    refs = reason.index(r for r in rows if r["witness"] == "card")
    graph, gold = research.split(refs)
    load = lambda name: list(research.read(out / (name + ".jsonl")))
    metrics, = load("metrics")
    if (out / "graph.jsonl").exists():
        edges = load("graph")
        questions = load("questions")
        require(len(questions) == len(gold) and {(q["subject"], q["predicate"]) for q in questions}
                == gold.keys(), "wrong questions")
        remaining = set(research.triples(graph))
        for edge in edges:
            s, p, o = edge["subject"], edge["predicate"], edge["value"]
            require((s, p, o) in remaining and (s, p) not in gold, "leaked or duplicate edge")
            require(reason.check(o, refs[s, p])[1] == edge["events"], "wrong source")
            remaining.remove((s, p, o))
        require(not remaining, "missing edges")
    originals = load("answers")
    defaults = {(r["subject"], r["predicate"]): r["baseline"] for r in originals}
    require(gold.keys() == defaults.keys() and len(originals) == len(gold) == metrics["total"], "wrong exam")
    before = sum(defaults[q] == answer for q, answer in gold.items())
    require(before == metrics["original"], "baseline differs")
    practice = load("practice")
    require(len(practice) == metrics["training"], "training cost differs")
    require(all(not research.discover.test_subject(r["subject"]) for r in practice), "leaked exam subject")
    # Query incoming links by subject once for all policies. No evidence is fed back to the model.
    cache = {}

    def verify(r):
        s = r["subject"]
        if s not in cache:
            cache[s] = defaultdict(set)
            sql = """select l.src,e.id from link l join event e on e.n=l.ev
                     where l.dst=? and l.n>0 and e.live"""
            for src, eid in db.execute(sql, (s,)):
                cache[s][src].add(eid)
        require(r["alternative"] != s and sorted(cache[s][r["alternative"]]) == r["events"],
                f"unverified link for {s}")

    for row in practice:
        verify(row)
    for policy, expected in metrics["policies"].items():
        log = load(policy)
        training = 0 if policy in ("online", "joint", "support") else len(practice)
        require(len(log) == expected["checks"] and training + len(log) <= budget, "wrong budget")
        counts, topics = defaultdict(Counter), defaultdict(Counter)
        checked, changed = set(), set()
        predictions = defaults.copy()
        for r in log:
            q = r["subject"], r["predicate"]
            page = r["alternative"], r["predicate"]
            require(q in gold and r["default"] == defaults[q] and q not in changed, "invalid slot")
            require((page, q) not in checked and r["alternative"] != defaults[q], "duplicate")
            checked.add((page, q))
            verify(r)
            if policy in ("online", "joint"):
                if policy == "joint":
                    topic = topics[q[1]]
                    require(r["topic_prior"] == dict(topic), "non-causal topic prior")
                    topic["checks"] += 1
                    if r["events"]:
                        topic["links"] += 1
                require(r["prior"] == dict(counts[page]), "non-causal prior")
                counts[page]["checks"] += 1
                if r["events"]:
                    counts[page]["links"] += 1
                require(bool(r["events"]) == r["switch"], "switch differs")
            if r["switch"]:
                require(bool(r["events"]), "no supporting link")
                changed.add(q)
                predictions[q] = r["alternative"]
        if policy in ("online", "joint", "active"):
            records = load(policy + "-answers") if policy != "active" else originals
            require(len(records) == len(gold) and
                    {(r["subject"], r["predicate"]) for r in records} == gold.keys(), "incomplete answers")
            for r in records:
                q = r["subject"], r["predicate"]
                require((r["prediction"], r["expected"]) == (predictions[q], gold[q]), "wrong answer log")
        saved = sum(predictions[q] == gold[q] for q in changed)
        lost = sum(defaults[q] == gold[q] for q in changed)
        require((saved, lost, before+saved-lost) == (expected["rescued"], expected["lost"], expected["correct"]),
                f"wrong score for {policy}")
    return metrics["policies"].get("joint", metrics["policies"]["online"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, default=2000)
    args = parser.parse_args()
    uri = Path(research.discover.disk.world(args.store)).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        db.execute("begin")
        print(audit(db, research.read(args.sources), args.out, args.budget))
    finally:
        db.close()
