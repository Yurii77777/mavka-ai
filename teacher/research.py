"""Run a reversible discovery experiment in a fresh directory, never in the world DB."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discover
import concepts
import field_checker
import curiosity
import hypothesis
import reason
from graph_vectors import Model, Neighbours
from identity import Identity, normal


def write(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def snapshot(store, limit, reference, checker, start=0, fields=None, means=None):
    uri = Path(discover.disk.world(store)).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        db.execute("begin")
        origins = {w: json.loads(body)["of"] for w, body in db.execute("select name,body from witness")}
        if origins[reference] == origins[checker]:
            raise ValueError("witnesses share an origin")
        identity = Identity.load(db)
        if fields:
            subjects = {s for s, in db.execute(
                "select sid from thing where num >= ? and num < ?", (start, start+limit))}
            kinds = dict(db.execute("select name,kind from concept where kind='name' and not many and not changes"))
        sql = """select c.thing,c.concept,c.obj,c.held,c.sign,c.witness,e.id,e.origin
                 from thing t cross join claim c on c.thing=t.sid
                 join concept k on k.name=c.concept join event e on e.n=c.ev
                 where t.num >= ? and t.num < ? and c.witness in (?,?) and k.kind='name' and not k.many
                   and not k.changes and c.valid_from is null and c.valid_to is null
                   and e.live order by t.num,c.ev"""
        for s, p, obj, held, sign, w, eid, origin in db.execute(sql, (start, start+limit, reference, reference if fields else checker)):
            if not obj and not held:
                continue
            yield dict(subject=s, predicate=p, value=obj or identity.names.get(normal(held)),
                       literal=None if obj else held, sign=sign, witness=w, event=eid,
                       origin=json.loads(origin))
        if fields:
            yield from field_checker.evidence(read(fields), read(means), checker, subjects, kinds)
    finally:
        db.close()


def split(reference):
    graph = reason.graph_of(reference)
    exam = {}
    for s, facts in graph.items():
        if len(facts) >= 2 and discover.test_subject(s):
            options = sorted(facts)
            p = options[int(hashlib.sha256(s.encode()).hexdigest(), 16) % len(options)]
            exam[s, p] = facts.pop(p)
    return graph, exam


def triples(graph):
    return [(s, p, o) for s, facts in graph.items() for p, o in facts.items()]


def evaluate(graph, exam, model, rules, contexts):
    neighbours = Neighbours(graph, contexts)
    common = defaultdict(Counter)
    for s, p, o in triples(graph):
        common[p][o] += 1
    inferred = defaultdict(dict)
    for (s, p, o), rule, _ in concepts.infer(graph, contexts, rules):
        if (s, p) in exam:
            inferred[s, p][o] = max(rule.confidence, inferred[s, p].get(o, 0))
    counts = Counter(total=len(exam))
    for (s, p), answer in exam.items():
        ranked = [o for o, _ in model.rank(s, p)]
        path = sorted(inferred[s, p], key=lambda x: (-inferred[s, p][x], x))
        freq = sorted(common[p], key=lambda x: (-common[p][x], x))
        counts["seen_tail"] += answer in common[p]
        counts["frequent"] += answer in freq[:1]
        counts["vector"] += answer in ranked[:1]
        counts["vector3"] += answer in ranked
        counts["rule_calls"] += bool(path)
        counts["rule"] += answer in path[:1]
        nearby, _ = neighbours.predict(s, p)
        counts["neighbour"] += answer == nearby
        counts["rule_neighbour"] += answer == (path[0] if path else nearby)
        counts["rule_freq"] += answer in (path or freq)[:1]
        counts["combined"] += answer in (path or ranked)[:1]
    return dict(counts)


def run(rows, contexts, out, reference, checker, rounds, budget, minimum, withdrawn=(), available=None):
    ref, source = [], []
    events = {}
    for row in rows:
        eid = row["event"]
        if eid in events:
            raise ValueError(f"duplicate event {eid}")
        events[eid] = row
        if eid in withdrawn:
            continue
        if row["witness"] == reference:
            ref.append(row)
        elif row["witness"] == checker:
            source.append(row)
    if set(withdrawn) - events.keys():
        raise ValueError("withdrawal targets absent from snapshot")
    if not ref or not source or reference == checker:
        raise ValueError("need two different populated witnesses")
    if {r["origin"]["source"] for r in ref} & {r["origin"]["source"] for r in source}:
        raise ValueError("a source cannot verify its own predictions")
    reference_slots = reason.index(ref)
    graph, exam = split(reference_slots)
    # A held-out slot is never available to the checker or used as feedback.
    checks = reason.index(source)
    for slot in exam:
        checks.pop(slot, None)
    known = {key: rows for key, rows in reference_slots.items() if key not in exam}
    write(out / "sources.jsonl", events.values())
    write(out / "withdrawn.jsonl", sorted(withdrawn))
    history = defaultdict(lambda: [0, 0])
    model, control = Model(), Model()
    initial = {s: dict(facts) for s, facts in graph.items()}
    base_rules = concepts.learn(initial, contexts, minimum)
    write(out / "exam.jsonl", (dict(subject=s, predicate=p, value=o) for (s, p), o in exam.items()))
    reports, learned = [], []
    for turn in range(rounds + 1):
        edges = triples(graph)
        model.fit(edges, epochs=8 if turn == 0 else 3)
        control.fit(triples(initial), epochs=8 if turn == 0 else 3)
        rules = concepts.learn(graph, contexts, minimum)
        report = dict(turn=turn, edges=len(edges), rules=len(rules),
                      control=evaluate(initial, exam, control, base_rules, contexts),
                      exam=evaluate(graph, exam, model, rules, contexts))
        reports.append(report)
        write(out / f"rules-{turn}.jsonl", (asdict(r) for r in rules))
        if turn == rounds:
            break
        tasks = hypothesis.candidates(graph, contexts, rules, model, known, Neighbours(graph, contexts))
        if available is not None:
            tasks = (t for t in tasks if t["predicate"] in available)
        selected = list(curiosity.select(tasks, history, budget))
        statuses = Counter()
        for task in selected:
            s, p = task["subject"], task["predicate"]
            rows_for_slot = checks.get((s, p), [])
            winner = reason.verdict(task, rows_for_slot)
            first = task["choices"][0]
            stats = history[p, first["method"]]
            stats[1] += 1
            stats[0] += first["status"] == "confirmed"
            known[s, p] = rows_for_slot
            statuses[first["status"]] += 1
            if winner:
                graph[s][p] = winner["value"]
                learned.append(dict(turn=turn, subject=s, predicate=p, **winner))
        report["methods"] = dict(Counter(r["method"] for r in learned if r["turn"] == turn))
        report.update(asked=len(selected), first=dict(statuses), added=len(triples(graph))-len(edges))
        write(out / f"questions-{turn}.jsonl", selected)
    write(out / "types.jsonl", concepts.signatures(graph, contexts, minimum))
    model.save(out / "vectors.npz")
    write(out / "learned.jsonl", learned)
    write(out / "graph.jsonl", (dict(subject=s, predicate=p, value=o,
                                    events=reason.check(o, known[s, p])[1])
                                for s, p, o in triples(graph)))
    write(out / "metrics.jsonl", reports)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--store")
    src.add_argument("--snapshot", type=Path)
    parser.add_argument("--contexts", type=Path)
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--means", type=Path)
    parser.add_argument("--inventory", type=Path, help="restrict questions to concepts named in a means snapshot")
    parser.add_argument("--reference", default="card")
    parser.add_argument("--checker", default="wikidata")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=50000)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--minimum", type=int, default=8)
    parser.add_argument("--withdraw", action="append", default=[])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if bool(args.fields) != bool(args.means) or (args.fields and not args.store):
        parser.error("--fields and --means require each other and --store")
    if min(args.limit, args.rounds, args.budget, args.minimum) < 1:
        parser.error("positive limit, rounds, budget and minimum required")
    rows = (read(args.snapshot) if args.snapshot else
            snapshot(args.store, args.limit, args.reference, args.checker, args.start, args.fields, args.means))
    contexts = dict(read(args.contexts)) if args.contexts else {}
    available = None
    if args.inventory:
        meanings, _ = field_checker.mappings(read(args.inventory), args.checker)
        available = {v[0][0] for v in meanings.values()}
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "settings.jsonl", [{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}])
    for report in run(rows, contexts, args.out, args.reference, args.checker,
                      args.rounds, args.budget, args.minimum, set(args.withdraw), available):
        print(json.dumps(report))



if __name__ == "__main__":
    main()
