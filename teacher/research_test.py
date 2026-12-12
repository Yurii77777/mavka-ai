"""Run with python3 -I teacher/research_test.py."""
from collections import defaultdict
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import discover
import audit_research
import concepts
import curiosity
import field_checker
from graph_vectors import Model
from identity import Identity
import reason
import research


def event(s, p, o, witness="card", sign=1):
    return dict(subject=s, predicate=p, value=o, literal=None, witness=witness,
                sign=sign, event=f"{s}/{p}/{o}/{witness}/{sign}", origin={"source": witness})


class Research(unittest.TestCase):
    def test_names(self):
        ids = Identity()
        for name in ["Україна", "України", "Ukraine", "Q212"]:
            ids.register(name, "ukwiki:643")
        answers = {("ukwiki:643", "ukwiki:643")}
        self.assertTrue(ids.compare({"text": " україни "}, answers))
        self.assertTrue(ids.compare({"thing": "ukwiki:643"}, {(None, "україна")}))
        self.assertFalse(ids.compare({"thing": "other"}, answers))
        self.assertIsNone(ids.compare({"text": "ukwiki:643"}, answers))
        ids.register("Ukraine", "other")
        self.assertIsNone(ids.compare({"text": "Ukraine"}, answers))

    def test_cells(self):
        import json
        proposed = next(discover.proposals({"x": ("capital", True, 0)}, "source", "wd"))
        cell = dict(type="field", card="source", field="x", thing="a",
                    raw="Paris", values=[dict(said="Paris", thing="b")])
        event = json.loads(discover.typed.event("cell", "source", cell))
        mapping = json.loads(proposed)
        row, = field_checker.evidence([event], [mapping], "wd", {"a"}, {"capital": "name"})
        self.assertEqual((row["subject"], row["predicate"], row["value"]), ("a", "capital", "b"))
        self.assertEqual(row["meaning"], mapping["id"])
        self.assertEqual(row["origin"]["at"], "cell")
        with self.assertRaises(ValueError):
            field_checker.mappings([mapping, mapping], "wd")

    def test_paths(self):
        graph = {}
        for i in range(10):
            a, b, c = f"a{i}", f"b{i}", f"c{i}"
            graph[a] = {"p": b, "direct": c, "alias": b}
            graph[b] = {"q": c, "reverse": a}
        graph["new"] = {"p": "mid"}
        graph["mid"] = {"q": "end"}
        contexts = {s: "group" for s in graph if s.startswith("a")}
        rules = concepts.learn(graph, contexts)
        got = {triple for triple, _, _ in concepts.infer(graph, contexts, rules)}
        self.assertIn(("new", "direct", "end"), got)
        self.assertIn(("mid", "reverse", "new"), got)
        self.assertIn(("new", "alias", "mid"), got)
        local = [r for r in rules if r.context]
        self.assertTrue(local)
        self.assertNotIn(("new", "direct", "end"),
                         [t for t, _, _ in concepts.infer(graph, contexts, local)])

    def test_types_and_parts(self):
        graph = {}
        contexts = {}
        for i in range(12):
            shop, city, state = f"shop-{i}", f"city-{i}", f"state-{i}"
            graph[shop] = {"part": city, "in": state}
            graph[city] = {"part": state}
            contexts[shop], contexts[city], contexts[state] = "shop", "city", "state"
        graph["new"] = {"part": "city-2"}
        self.assertIn(("new", "in", "state-2"), [t for t, _, _ in concepts.infer(
            graph, contexts, concepts.learn(graph, contexts))])
        self.assertTrue(any(r["concept"] == "in" and r["role"] == "object" and
                            r["card"] == "state" and r["count"] == 12
                            for r in concepts.signatures(graph, contexts)))

    def test_vectors(self):
        triples = [(str(i), "p", str(10+i%2)) for i in range(10)]
        before, after = Model(), Model()
        before.fit(triples, epochs=0)
        after.fit(triples)
        self.assertFalse(np.array_equal(before.x, after.x))
        self.assertFalse(np.array_equal(before.r, after.r))
        self.assertEqual({x for x, _ in after.rank("1", "p")}, {"10", "11"})
        self.assertEqual(after.rank("unknown", "p"), [])

    def test_evidence(self):
        row = event("a", "p", "b")
        self.assertEqual(reason.check("b", [row])[0], "confirmed")
        self.assertEqual(reason.check("b", [dict(row, literal="B")])[0], "unknown")
        self.assertEqual(reason.check("b", [row, dict(row, sign=-1)])[0], "conflict")
        self.assertEqual(reason.check("b", [dict(row, value="c")])[0], "different")
        self.assertEqual(reason.check("b", [dict(row, value="c", sign=-1)])[0], "unknown")

    def test_curiosity(self):
        tasks = [dict(subject="s", predicate=p, utility=1, cost=1,
                      choices=[dict(method="vector", strength=1)]) for p in ("p", "q")]
        history = defaultdict(lambda: [0, 0])
        history["p", "vector"] = [0, 10]
        chosen = list(curiosity.select(tasks, history, 1))
        self.assertEqual([x["predicate"] for x in chosen], ["q"])

    def test_cycle_and_withdraw(self):
        rows = []
        for i in range(40):
            for p in ("a", "b"):
                rows.append(event(str(i), p, "obj"+str(i)))
                rows.append(event(str(i), p, "obj"+str(i), "wd"))
        rows.append(event("new", "a", "obj"))
        proof = event("new", "b", "obj", "wd")
        rows.append(proof)
        with tempfile.TemporaryDirectory() as folder:
            for undo in (False, True):
                root = Path(folder) / str(undo)
                root.mkdir()
                metrics = research.run(rows, {}, root, "card", "wd", 2, 1000, 4,
                                       [proof["event"]] if undo else [])
                self.assertEqual(audit_research.audit(root, "card", "wd")["added"], int(not undo))
                final = list(research.read(root / "graph.jsonl"))
                exam = {(r["subject"], r["predicate"]) for r in research.read(root / "exam.jsonl")}
                self.assertTrue(exam)
                self.assertFalse(exam & {(r["subject"], r["predicate"]) for r in final})
                self.assertEqual(metrics[0]["control"], metrics[0]["exam"])
                self.assertEqual(metrics[-1]["edges"], len(final))
                self.assertEqual(any(proof["event"] in r["events"] for r in final), not undo)
                self.assertTrue(all(r["events"] for r in final))
                questions = [r for i in range(2) for r in research.read(root / f"questions-{i}.jsonl")]
                self.assertEqual(len(questions), len({(r["subject"], r["predicate"]) for r in questions}))


if __name__ == "__main__":
    unittest.main()
