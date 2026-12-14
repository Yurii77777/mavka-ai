"""State, scope, dependency and transaction invariants without a language model."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamics import Dynamics, Example
from episode import Scale, Scene
from game import Game
from units import Learner


def show(event, before, writes):
    return Example.of(event.split(), [x.split() for x in before], None if writes is None
                      else [x.split() for x in writes])


def small():
    rules = Dynamics([show("copy x y", ["r x a"], ["r y a"]),
                      show("set x y", [], ["r x y"])])
    return Game(rules, None, (), (), None)


class Scenes(unittest.TestCase):
    def test_evidence_of_current_state_and_historic_participants(self):
        g = small()
        g.play([("fact", "r", "a", "b"), ("seen", "set", "b", "c")])
        self.assertEqual(g.play([("root", "r", "a", "?")]).by, (0, 1))
        g.play([("do", "set", "a", "d")])
        r = g.play([("root", "r", "a", "?")])
        self.assertEqual((r.values, r.by), (("d",), (2,)))
        self.assertEqual(g.play([("last", "set", "?", "c")]).values, ("b",))
        g.play([("fact", "r", "d", "a")])
        self.assertEqual(g.play([("root", "r", "d", "?")]).status, "cycle")

    def test_unknown_effect_supersedes_old_value_only_for_reports(self):
        g = small()
        g.play([("fact", "r", "z", "box")])
        self.assertEqual(g.play([("do", "copy", "x", "z")]).status, "missing")
        self.assertEqual(g.play([("get", "r", "z", "?")]).values, ("box",))
        r = g.play([("seen", "copy", "x", "z")])
        self.assertEqual(r.status, "partial")
        self.assertEqual(g.play([("root", "r", "z", "?")]).status, "missing")
        r = g.play([("all", "r", "?", "box")])
        self.assertEqual((r.status, r.by), ("empty", (0, 1)))
        self.assertEqual(g.play([("all", "r", "?", "other")]).status, "missing")

    def test_interrupted_instruction_leaves_no_prefix_or_stale_proof(self):
        g = small()
        g.play([("fact", "r", "z", "box")])
        start = g.context.scene.copy()
        r = g.play([("do", "set", "z", "a"), ("do", "missing", "x")])
        self.assertEqual((r.status, r.by, g.context.scene), ("rollback", (), start))
        self.assertEqual(g.play([("why", "-")]).status, "missing")

    def test_exit_isolation_even_on_a_failed_transaction(self):
        g = small()
        g.play([("fact", "r", "a", "b")])
        g.play([("open", "k", "a", "toy")])
        g.play([("do", "set", "toy", "c")])
        self.assertEqual(g.play([("get", "r", "a", "?")]).values, ("c",))
        self.assertEqual(g.play([("close", "-"), ("do", "set", "a", "d"),
                                 ("do", "missing", "x")]).status, "rollback")
        self.assertEqual(g.play([("get", "r", "toy", "?")]).values, ("c",))
        g.play([("close", "-")])
        self.assertEqual(g.play([("get", "r", "a", "?")]).values, ("b",))
        self.assertFalse(g.context.scene.known("toy"))

    def test_order_is_taught_instead_of_read_from_words(self):
        units = Learner(3, [((), "large"), ((("i", "x", "r"),), "small")])
        scale = Scale(units, [("small", "mid"), ("mid", "large")])
        self.assertEqual(scale.compare("large", "small"), 1)
        self.assertIsNone(scale.compare("large", "other"))
        with self.assertRaises(ValueError):
            Scale(units, [("x", "y"), ("y", "x")])
        self.assertEqual(Scene().quantity(scale, "r", "unknown").status, "missing")

    def test_constraint_transfers_to_a_new_action_and_checks_plans(self):
        changes = Dynamics([show("r x y z", [], ["r y z"]),
                            show("r x y z", ["w y k"], ["r y z"]),
                            show("r x y z", ["w y x"], None)])
        m = Dynamics([show("a t u v", [], ["r v u", "p t u"])], changes=changes)
        event = ("a", "1", "2", "3")
        state = {("w", "3"): "1"}
        r = m.predict(state, event)
        self.assertEqual((r.status, r.reads, r.writes), ("blocked", (("w", "3"),), ()))
        self.assertFalse(m.plans(state, event, []))
        self.assertTrue(m.plans({("w", "3"): "2"}, event, []))
        self.assertEqual(m.predict(state, event, check=False).status, "ok")


if __name__ == "__main__":
    unittest.main()
