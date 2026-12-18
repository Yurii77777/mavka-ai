"""Controls for the lessons and for grading their transfer to new stories."""
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from intro_eval import normalized
from playroom import Course, Dynamics, Example, LESSONS, PlaySession, ROOT
from transfer_exam import fingerprint, outcome, pairs, predict, score


class Transfer(unittest.TestCase):
    def test_live_grading_distinguishes_source_and_hides_private_details(self):
        row = {"id": "private", "change": "question",
               "turns": ["У коробці дві груші і слива.", ["Скільки груш у коробці?",
                                                           "Скільки слив у коробці?"]],
               "expect": [["play.noted play.answer", "Два.", [1]],
                          ["play.noted play.answer", "Одне.", [2]]],
               "expect_chat": [["talk.told play.answer", "Два.", [1]],
                               ["talk.told play.answer", "Одне.", [2]]]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cases.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            game, chat = list(pairs(path)), list(pairs(path, chat=True))
        prompts = [json.dumps(story) for _, pair in game for story, _ in pair]
        actual = list(predict(ROOT, prompts, live=True))
        self.assertEqual(score(game, actual, summary=True)["pairs"], [1, 1])
        report = score(chat, actual, summary=True)
        self.assertEqual(report, {"pairs": [0, 1], "stories": [0, 2],
                                  "text_only": [2, 2], "final": [2, 2]})
        self.assertEqual(outcome({"from": "talk", "told": 1, "unread": 1}), "talk.incomplete")
        self.assertEqual(outcome({"key": "Два."}), "public.answer")
        self.assertEqual(outcome(None), "none")

    def test_wording_pair_keeps_the_target_and_checks_personal_evidence(self):
        row = {"id": "private", "change": "wording",
               "turns": [["A", "B"], "?"], "expect_chat": [["talk.told talk.answer", "C", ["e3"]]] * 2}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cases.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            exam = list(pairs(path, chat=True))
            outputs = [[fingerprint(story), *key] for _, pair in exam for story, key in pair]
            self.assertEqual(score(exam, outputs)["pairs"], [1, 1])
            outputs[1][-1] = ["e2"]
            self.assertEqual(score(exam, outputs)["pairs"], [0, 1])
            del row["change"]
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                list(pairs(path, chat=True))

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
