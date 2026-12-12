"""Replay the evidence behind a research run, including withdrawals and the holdout."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import research
import reason


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit(root, reference="card", checker="wikidata"):
    load = lambda name: research.read(root / (name + ".jsonl"))
    removed = set(load("withdrawn"))
    sources = {r["event"]: r for r in load("sources") if r["event"] not in removed}
    refs = reason.index(r for r in sources.values() if r["witness"] == reference)
    checks = reason.index(r for r in sources.values() if r["witness"] == checker)
    graph, exam = research.split(refs)
    require(exam == {(r["subject"], r["predicate"]): r["value"] for r in load("exam")}, "exam changed")
    for key in exam:
        checks.pop(key, None)
    asked = set()
    additions = []
    reports = list(load("metrics"))
    for turn, report in enumerate(reports):
        require(len(research.triples(graph)) == report["edges"], "edge count differs")
        require(len(exam) == report["exam"]["total"], "wrong denominator")
        if turn == len(reports)-1:
            break
        batch = list(load(f"questions-{turn}"))
        require(len(batch) == report["asked"], "wrong budget")
        new = []
        for task in batch:
            s, p = slot = task["subject"], task["predicate"]
            require(slot not in asked and p not in graph.get(s, {}), f"repeated question {slot}")
            asked.add(slot)
            for c in task["choices"]:
                for a, relation, b in c.get("proof", []):
                    require(graph.get(a, {}).get(relation) == b, "absent premise")
                status, ids = reason.check(c["value"], checks.get(slot, []))
                require((status, ids) == (c["status"], c["events"]), f"wrong evidence {slot}")
            winner = next((c for c in task["choices"] if c["status"] == "confirmed"), None)
            if winner:
                require(slot not in exam and winner["events"], "leak or no evidence")
                new.append(dict(turn=turn, subject=s, predicate=p, **winner))
        require(len(new) == report["added"], "wrong additions")
        for r in new:
            graph[r["subject"]][r["predicate"]] = r["value"]
        additions.extend(new)
    require(additions == list(load("learned")), "learned log differs")
    final = list(load("graph"))
    expected = set(research.triples(graph))
    require(len(final) == len(expected), "wrong final size")
    for row in final:
        s, p, o = row["subject"], row["predicate"], row["value"]
        require((s, p, o) in expected and (s, p) not in exam, "unexpected edge")
        expected.remove((s, p, o))
        require(bool(row["events"]), "no proof")
        for eid in row["events"]:
            src = sources[eid]
            require((src["subject"], src["predicate"], src["value"], src["sign"]) == (s, p, o, 1),
                    "unrelated source")
    return dict(edges=len(final), exam=len(exam), asked=len(asked), added=len(additions))


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        print(folder, audit(Path(folder)))
