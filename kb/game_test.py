"""State, scope, dependency and transaction invariants without a language model."""
from pathlib import Path
from itertools import permutations, product
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamics import Dynamics, Example
from episode import Scale, Scene
from game import Game
from working import Hint, Question, learn
from units import Learner


def show(event, before, writes):
    return Example.of(event.split(), [x.split() for x in before], None if writes is None
                      else [x.split() for x in writes])


def small():
    rules = Dynamics([show("copy x y", ["r x a"], ["r y a"]),
                      show("set x y", [], ["r x y"])])
    return Game(rules, None, (), (), None)


class Scenes(unittest.TestCase):
    def test_observations_decide_the_operator_on_unseen_labels(self):
        # Same symbol, same objects and same utterance. Only the observed
        # outcome changes. Both models must transfer to completely new labels.
        examples = {0: {7}, 1: {8}, 2: {7}, 3: {8}}
        sample = (("z", ({7},)),)
        before = (0, 1)
        world = dict(a={97}, b={98}, c={97}, d={99}, e={98})
        query = Question.open(("get", "r", None), world)
        def select(*observations):
            models = learn(examples, observations)
            hint = Hint.read(models, (("z", ({97},)),))
            return query.refine(hint, world.get)
        self.assertEqual(select((before, sample, (0,))).live, ("a", "c"))
        self.assertEqual(select((before, sample, (1,))).live, ("b", "d", "e"))
        undecided = select(((0,), sample, (0, 2)))
        self.assertEqual(undecided.live, query.pool)
        self.assertEqual(undecided.issue, "ambiguous")
        with self.assertRaises(ValueError):
            select((before, sample, (0,)), (before, sample, (1,)))

    def test_one_role_any_order_and_only_grounded_partitions(self):
        # Every property alone is insufficient. Neither slot, object nor
        # feature has a linguistic interpretation.
        table = {n: {(i, bit) for i, bit in enumerate(row)}
                 for n, row in enumerate(product((0, 1), repeat=3))}
        for key, features in table.items():
            features.add((3, int(key == 0)))   # a valid but less even partition
        probe = (("x", ({(1, 0)},)),)
        model = learn(table, [((0, 2), probe, (0,))])
        for keys in (tuple(table), tuple(reversed(table))):
            q = Question.between([("get", "r", "anchor", k) for k in keys])
            a, b = q.split(table.get)
            self.assertEqual(sum(a in v for v in table.values()), 4)
            self.assertTrue(all((a in v) != (b in v) for v in table.values()))
            self.assertFalse(q.split(lambda k: [k]))
            for target in keys:
                for order in permutations(range(3)):
                    state = q
                    for i, n in zip(order, (4, 2, 1)):
                        term = {x for x in table[target] if x[0] == i}
                        hint = Hint.read(model, (("x", (term,)),))
                        state = state.refine(hint, table.get)
                        self.assertEqual(len(state.live), n)
                    self.assertEqual(state.fill(state.live[0]), ("get", "r", "anchor", target))
                    self.assertEqual(q.live, keys)
        self.assertIsNone(Question.between([("get", "r", 1), ("do", "r", 2)]))

    def test_a_fill_never_completes_a_command(self):
        g = small()
        g.play([("do", "set", "?", "b")])
        self.assertEqual(g.play([("fill", "-", "a")]).status, "unread")
        self.assertFalse(g.context.scene.facts)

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
