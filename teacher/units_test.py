"""Tests on small worlds with arbitrary names and alternative teaching rules."""
from itertools import product
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "teacher"), str(ROOT / "kb")]
from first_lesson import lesson, menu
from units import Learner, Review


class FirstLesson(unittest.TestCase):
    def test_unseen_step_and_competing_units(self):
        a, b, moved = ("x", "red"), ("y", "blue"), ("x", "blue")
        student = Learner(2, [((), "a"), ((a,), "b"), ((a, b), "c")])
        self.assertEqual(student.read((a, moved)).reason, "unknown_step")
        shown = student.teach((a, a), "b")
        reading = shown.read((a, moved))
        self.assertEqual(reading.reason, "ambiguous_unit")
        self.assertEqual(dict(reading.alternatives), {0: "b", 1: "c"})
        self.assertEqual(shown.teach((a, moved), "c").read((b, moved)).word, "b")
        self.assertIsNone(student.read((a, moved)).word)

    def test_repetition_can_change_the_state(self):
        # A different teacher names every sighting, including reappearances.
        student = lesson(lambda scene, _: ("z", "p", "m", "q", "r")[len(scene)])
        item = ("u", "v", "w")
        self.assertEqual(student.read((item,) * 3).word, "q")
        self.assertIsNone(student.read((item,) * 5).word)

    def test_equal_successors_through_an_unnamed_prefix(self):
        a, b, c = ("x",), ("y",), ("z",)
        student = Learner(1, [((a,), 0), ((a, a), 0), ((a, b, c), 7)])
        self.assertIsNone(student.read((a, b)).word)
        self.assertEqual(student.read((a, a, b, c)).word, 7)
        conflict = student.teach((a, a, b, c), 12)
        self.assertEqual(conflict.read((a,)).reason, "conflict")
        self.assertIsNone(conflict.ask([(a,)]))

    def test_new_objects_and_words_in_each_role(self):
        names = ("s", 17, False, "w")
        scenes = tuple(menu())
        for column in range(3):
            def count(scene, _):
                return names[len({row[column] for row in scene})]
            student = lesson(count)
            self.assertEqual([m.column for m in student.models], [column])
            self.assertIsNone(student.ask(scenes))
            reversed_order = Learner(3, reversed(student.lessons))
            for sequence in product(range(3), repeat=5):
                view = tuple(tuple(x if i == column else "same" for i in range(3))
                             for x in sequence)
                for model in (student, reversed_order):
                    self.assertEqual(model.read(view).word, count(view, None))
            self.assertIsNone(student.read([(i, i, i) for i in range(4)]).word)

    def test_question_has_a_guarantee_for_every_compatible_reply(self):
        student = Learner(2, [((), "z"), (((0, 0),), "a"), (((0, 0), (1, 1)), "b")])
        options = [((0, 0), row) for row in product(range(2), repeat=2)]
        pool = [s for s in options if student.read(s).word is None]
        scene, gain = student.ask(options * 3)
        self.assertGreater(gain, 0)
        for reply in (*student.words, "fresh"):
            after = student.teach(scene, reply)
            if after.models:
                self.assertGreaterEqual(sum(after.read(s).word is not None for s in pool), gain)

    def test_one_bad_family_copies_and_withdrawal(self):
        scene = (("new",),)
        good = [((("a",),), "one")]
        bad = [((("b",),), "many")] * 10
        self.assertIsNone(Review(1, {}).read(scene).word)
        self.assertIsNone(Review(1, {"A": bad}).read(scene).word)
        sources = {"A": bad, "B": good}
        self.assertEqual(Review(1, sources).read(scene).reason, "source_disagreement")
        checked = Review(1, {**sources, "C": [((("c",),), "one")]})
        self.assertEqual(checked.read(scene).word, "one")
        self.assertIsNone(Review(1, sources).read(scene).word)
        # A shared error misrepresented as two independent origins can win.
        self.assertEqual(Review(1, {**sources, "C": bad}).read(scene).word, "many")

    def test_missing_marks_are_not_an_identity(self):
        with self.assertRaises(ValueError):
            Learner(2).teach([[1, None]], "ok")
        with self.assertRaises(ValueError):
            Learner(2).read([(1,)])
        with self.assertRaises(ValueError):
            Learner(1).teach([], None)


if __name__ == "__main__":
    unittest.main()
