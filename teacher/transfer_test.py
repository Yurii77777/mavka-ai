"""Controls for the lessons and for grading their transfer to new stories."""
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from intro_eval import normalized
from playroom import Course, Dynamics, Example, LESSONS, PlaySession, ROOT
from transfer_exam import fingerprint, pairs, predict, score


class Transfer(unittest.TestCase):
    def test_each_exam_has_transfer_outside_the_lessons(self):
        taught = {normalized(json.loads(line)["record"]["question"])
                  for line in (LESSONS / "uk.jsonl").read_text(encoding="utf-8").splitlines()}
        selection = json.loads((LESSONS / "selection.json").read_text(encoding="utf-8"))
        taught.update(normalized(text) for _, text, _ in selection["lessons"])
        for row in json.loads((LESSONS / "follow.json").read_text(encoding="utf-8")):
            taught.update(map(normalized, [*row["setup"], row["question"], row["change"]]))
            taught.update(normalized(text) for text, _ in row["observations"])
        questions = json.loads((LESSONS / "ability.json").read_text(encoding="utf-8"))
        taught.update(normalized(text) for pair in questions["pairs"] for text in pair)
        taught.update(normalized(text) for text, _ in questions["skills"])
        for activity in json.loads((LESSONS / "offers.json").read_text(encoding="utf-8")):
            taught.update(normalized(t) for _, lines, _ in activity["trials"] for t in lines)
        exams = list((ROOT / "results").glob("transfer-*.jsonl"))
        self.assertTrue(exams)
        for path in exams:
            exam = list(pairs(path))
            for name, pair in exam:
                for story, _ in pair:
                    self.assertFalse(taught.intersection(map(normalized, story)), name)
            inputs = (json.dumps(story) for _, pair in exam for story, _ in pair)
            self.assertGreater(score(exam, predict(ROOT, inputs))["pairs"][0], 0, path)

    def test_neither_a_lucky_half_nor_the_wrong_evidence_passes(self):
        pair = [(("x", "?"), ["noted answer", "A", [1]]),
                (("y", "?"), ["noted answer", "B", [1]])]
        exam = [("example", pair)]
        a, b = [[fingerprint(story), *key] for story, key in pair]
        self.assertEqual(score(exam, [a, b])["pairs"], [1, 1])
        for wrong in ([b[0], *a[1:]], [*b[:-1], []], [b[0], "unread answer", *b[2:]]):
            report = score(exam, [a, wrong])
            self.assertEqual(report["stories"], [1, 2])
            self.assertEqual(report["pairs"], [0, 1])
        for rows in ([a], [b, a], [a, b, a], [a, b, None]):
            with self.assertRaises(ValueError):
                score(exam, rows)

    def test_induction_with_new_symbols_and_independent_distractors(self):
        # Rename even the relations and the operator. Only the two
        # demonstrations determine which side and property to read.
        labels = {"imitate": 101, "doing": 102, "want": 103}
        rows = [json.loads(line) for line in (LESSONS / "motions.jsonl").read_text(encoding="utf-8").splitlines()]

        def rename(values):
            return tuple(labels.get(v, v) for v in values)

        a, b = [Example(rename(event), tuple(map(rename, before)), tuple(map(rename, after)))
                for event, before, after in rows if event[0] == "imitate"]
        event = (101, 1, 2)
        scene = {(102, 1): 3, (103, 1): 4, (102, 2): 5}
        for demo in (a, b):
            self.assertEqual(Dynamics([demo] * 10).predict(scene, event).status, "ambiguous")
        other = b._replace(writes=(b.before[0],))
        self.assertEqual(Dynamics([a, other]).predict(scene, event).writes, ((102, 1, 3),))
        rules = Dynamics([b, a])
        for own, want, source, extra in product(range(3, 6), repeat=4):
            state = {(102, 1): own, (103, 1): want, (103, 2): extra}
            self.assertEqual(rules.predict(state, event).status, "missing")
            state[102, 2] = source
            result = rules.predict(state, event)
            self.assertEqual(result.writes, ((102, 1, source),))
            self.assertEqual(result.reads, ((102, 2),))

    def test_origin_and_isolation_after_replay(self):
        course = Course(talk=None)
        a, b = PlaySession(course), PlaySession(course)
        for text in ("Я стрибаю.", "Повтори за мною.", "Я співаю."):
            a.hear(text)
        self.assertEqual(b.hear("Що робиш ти?")["status"], "missing")
        restored = a.fresh().restore(a.state())
        self.assertEqual(restored.hear("Що робиш ти?")["text"], "Стрибаю.")
        proof = restored.hear("Чому?")
        self.assertEqual(proof["by"], (1, 2))
        self.assertEqual([e["depends"] for e in proof["evidence"]], [(), (1,)])


if __name__ == "__main__":
    unittest.main()
