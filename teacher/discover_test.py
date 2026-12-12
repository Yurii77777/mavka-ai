"""Run with python3 -I teacher/discover_test.py."""
import io
import json
import csv
from pathlib import Path
import sqlite3
import sys
import unittest
import subprocess
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discover as d
from contexts import contexts


class Discovery(unittest.TestCase):
    def trial(self, constant=False, tie=False, repeat=False):
        rows, refs = [], {}
        for i in range(200):
            subject = str(i)
            value = "city" if constant else "city" + str(i)
            refs[subject] = {"born": {value}, "died": {value if tie else "other"}}
            if d.test_subject(subject):
                refs[subject] = {"born": {"other"}, "died": {value}}
            rows.append(dict(type="field", card="c", field="?", thing=subject,
                             values=[dict(said="a", thing=value)]))
        if repeat:
            rows = rows[:1] * 200
        return d.measure(rows, "c", refs, {"born": "name", "died": "name"})

    def test_blind(self):
        totals, train, test = self.trial()
        predictions = d.predict(totals, train)
        self.assertEqual(predictions["?"], ("born", True, 0))
        self.assertGreater(test["?", "died"].matched, 0)
        self.assertEqual(test["?", "born"].matched, 0)
        self.assertEqual(train["?", "born"].compared + test["?", "born"].compared, 200)
        event, = d.proposals(predictions, "c", "target")
        self.assertEqual(json.loads(event)["record"]["concept"], "born")

    def test_abstentions(self):
        for case in ("constant", "tie", "repeat"):
            totals, train, _ = self.trial(**{case: True})
            self.assertFalse(list(d.proposals(d.predict(totals, train), "c", "target")))

    def test_unseen_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "world").write_text("w.sqlite")
            db = sqlite3.connect(root / "w.sqlite")
            db.executescript("""
                create table concept(name,kind,many);
                insert into concept values ('born','year',0);
                create table claim(thing,concept,held,witness,sign,valid_from,valid_to);
            """)
            with (root / "fields").open("w") as out:
                for i in range(100):
                    year = str(1900 + i)
                    db.execute("insert into claim values (?, 'born', ?, 'ref', 1, null, null)",
                               (str(i), year))
                    cell = dict(type="field", thing=str(i), card="new", field="opaque",
                                raw=year, values=[dict(said=year, date=year)])
                    out.write(d.typed.event(str(i), "new", cell))
            db.commit()
            db.close()
            before = (root / "w.sqlite").read_bytes()
            subprocess.run([sys.executable, "-I", d.__file__, folder, root / "fields",
                            "-", "new", "ref", "--proposals", root / "out"], check=True)
            proposal, = d.records(root / "out")
            self.assertEqual(proposal["concept"], "born")
            self.assertEqual((root / "w.sqlite").read_bytes(), before)

    def test_first_card(self):
        rows = [dict(type="field", thing="a", card=x) for x in ("first", "second")]
        self.assertEqual(dict(contexts(rows)), {"a": "first"})

    def test_challenges(self):
        for case in ("rival", "disagreement", "unknown", "test_only"):
            with self.subTest(case=case):
                audit = d.Challenges({str(i): "group" for i in range(40)})
                for i in range(40):
                    value = str(i)
                    if case == "unknown":
                        audit.observe(value, "p", "other", value, {"x"}, False, False)
                    elif case == "rival":
                        audit.observe(value, "p", "other", value, {value}, True, False)
                    else:
                        audit.observe(value, "p", "leader", value, {"x"}, False, case == "test_only")
                out = io.StringIO()
                original = {"p": ("leader", True, 5)}
                result = audit.review(original, out)
                self.assertTrue(original["p"][1])
                self.assertEqual(result["p"][1], case in ("unknown", "test_only"))
                rows = list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))
                if case in ("rival", "disagreement"):
                    self.assertEqual(rows[0]["reason"], case)
                    self.assertEqual(rows[0]["global_train"], "0/0" if case == "rival" else "0/40")
                    self.assertFalse(list(d.proposals(result, "target", "target")))
                else:
                    self.assertEqual(rows, [])

    def test_reference(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
            create table claim(thing,concept,held,witness,sign,valid_from,valid_to);
            insert into claim values ('a','x','one','ref',1,null,null),
              ('a','x','two','hidden',1,null,null),('b','x','no','ref',-1,null,null),
              ('c','x','old','ref',1,null,'2000');
        """)
        self.assertEqual(d.references(db, "ref"), {"a": {"x": {"one"}}})
        db.close()


if __name__ == "__main__":
    unittest.main()
