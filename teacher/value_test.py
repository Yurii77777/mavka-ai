"""Small contrived cases for the link policy and end-to-end evaluation."""
from pathlib import Path
from contextlib import closing
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import investigate
import research
import value
import value_audit
import value_exam


class Value(unittest.TestCase):
    def test_direction_and_retraction(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                create table event(n,id,live);
                create table link(ev,src,dst,n);
                insert into event values (1,'outgoing',1),(2,'incoming',1),(3,'withdrawn',0);
                insert into link values (1,'a','b',1),(2,'b','a',2),(3,'b','a',4);
            """)
            lookup = value.Links(db)
            q = value.Probe("a", "p", "x", "b", .1)
            self.assertEqual(lookup(q), ["incoming"])
            db.execute("update event set live=0 where n=2")
            self.assertEqual(lookup(q), [])

    def test_budget_and_feedback(self):
        tasks = [value.Probe(s, "p", "other", page, weight)
                 for s, page, weight in [("a","X",.9),("b","Y",.8),("c","X",.7),("a","Z",.6)]]
        baseline = {(t.subject, t.predicate): t.default for t in tasks}
        for linked, expected in [(True, "c"), (False, "b")]:
            visits = []
            def lookup(t):
                visits.append(t.subject)
                return ["event"] if linked else []
            answers, log = value.online(baseline, tasks, lookup, 2, joint=True)
            self.assertEqual(visits, ["a", expected])
            self.assertEqual(log[1]["topic_prior"]["checks"], 1)
            self.assertEqual(answers["a","p"], "X" if linked else "other")
            self.assertEqual(baseline["a","p"], "other")
        _, log = value.online(baseline, tasks, lambda t: ["hit"], 10)
        self.assertEqual(len(log), 3)

    def test_topic_feedback(self):
        tasks = [value.Probe(s, p, "other", s+"-alt", weight)
                 for s, p, weight in [("a","p",.9),("b","other",.8),("c","p",.7)]]
        for joint, expected in [(False, "b"), (True, "c")]:
            _, log = value.online({}, tasks, lambda t: ["hit"], 2, joint=joint)
            self.assertEqual(log[1]["subject"], expected)

    def test_no_guess_for_unknown_and_no_fact_from_link(self):
        rows = [dict(subject=s, predicate=p, value=o, events=["source"])
                for s, p, o in [("a","group","g"),("b","group","g"),("c","group","g"),
                                ("b","p","X"),("c","p","Y")]]
        questions = {("a","p"),("a","group"),("absent","p")}
        result = list(investigate.answer(rows, {}, questions, lambda t: ["link"], 1))
        self.assertEqual([r["status"] for r in result], ["recorded","hypothesis","unknown"])
        self.assertNotEqual(result[1]["baseline"], result[1]["value"])
        self.assertIsNone(result[2]["value"])

    def test_replay_and_tamper(self):
        rows = [dict(subject=str(i), predicate=p, value=o, literal=None, sign=1,
                     event=str(i)+p, witness="card")
                for i in range(200) for p,o in (("group","g"),("p","X" if i%2 else "Y"))]
        with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
            db.executescript("create table event(n,id,live); create table link(ev,src,dst,n);")
            out = Path(folder)
            result = value_exam.run(rows, {}, value.Links(db), out, 10, 1)
            self.assertEqual(value_audit.audit(db, rows, out, 10)["correct"], result["original"])
            self.assertTrue(all(not research.discover.test_subject(t["subject"])
                                for t in research.read(out/"practice.jsonl")))
            log = list(research.read(out/"joint.jsonl"))
            self.assertTrue(log)
            log[0]["events"] = ["invented"]
            (out/"joint.jsonl").rename(out/"original")
            research.write(out/"joint.jsonl", log)
            with self.assertRaisesRegex(ValueError, "unverified link"):
                value_audit.audit(db, rows, out, 10)


if __name__ == "__main__":
    unittest.main()
