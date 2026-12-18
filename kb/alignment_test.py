"""Artificial lexicons test which parts of a demonstration are transferable."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment import Alignment


def words(*entries):
    return tuple(((symbol, tag, 0),) for symbol, tag in entries)


class GroundedSpeech(unittest.TestCase):
    def test_move_the_roles_but_keep_each_anchor(self):
        p = words(("i", 0), ("k", 1), ("j", 2))
        f = ("s", "r", "j", "i")
        loose = Alignment([(p, f)], reorder=True)
        other = words(("v", 2), ("z", 0), ("k", 1))
        self.assertFalse(Alignment([(p, f)]).read(other))
        self.assertEqual([m.frame for m in loose.read(other)], [("s", "r", "v", "z")])
        self.assertFalse(loose.read(other[:-1]))
        longer = words(("no", 3)) + other
        self.assertFalse(loose.read(longer))
        self.assertEqual(list(loose.embedded(longer, ("s",))), [f])
        self.assertEqual(list(loose.forms(("s",), ("r", "v", "z")))[0][1].slots, (3, None, 2))

    def test_a_synonym_requires_evidence_for_the_same_relation(self):
        def lesson(action, anchor, label, obj):
            return words((anchor, 1), (obj, 2)), (action, label, obj)
        show = [lesson("s", "k", "r", "a"), lesson("s", "m", "r", "b"),
                (words(("q", 0), ("k", 1), ("x", 2)), ("t", "r", "?", "x"))]
        test = words(("q", 0), ("m", 1), ("y", 2))
        self.assertEqual(Alignment(show).read(test)[0].frame, ("t", "r", "?", "y"))
        self.assertFalse(Alignment(show, transfer=False).read(test))
        self.assertFalse(Alignment([show[0], lesson("s", "m", "other", "b"), show[2]]).read(test))

    def test_no_unbound_answer_or_double_use_of_a_word(self):
        for f in [("v", "r", "y"), ("v", "r", "x", "x")]:
            with self.assertRaises(ValueError):
                Alignment([(words(("x", 0)), f)])
        with self.assertRaises(ValueError):
            Alignment([(((),), ("f", "x"))])

    def test_each_hypothesis_survives_tied_evidence_in_either_order(self):
        model = Alignment([(words(("x", 0)), ("v", "r", "x"))])
        readings = (("a", 0, 0), ("b", 0, 0))
        for word in (readings, readings[::-1]):
            self.assertEqual({m.frame[-1] for m in model.read((word,))}, {"a", "b"})
        self.assertEqual(model.read(((("a", 0, 2), ("b", 0, 0)),))[0].frame[-1], "b")

    def test_tied_lessons_do_not_vote_or_hide_an_alternative(self):
        lessons = [(words(("k", 1), (v, 2)), ("s", relation, v))
                   for relation, v in (("r", "a"), ("r", "b"), ("other", "c"))]
        lessons.append((words(("d", 2), ("k", 1)), ("s", "r", "d")))
        parser = Alignment(lessons, reorder=True)
        q = words(("k", 1), ("x", 2))
        self.assertEqual([m.frame[1] for m in parser.read(q)], ["r", "other"])
        self.assertEqual([m.lesson for m in parser.read(q, by_lesson=True)], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
