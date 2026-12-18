"""Falsification cases for a learned transition, independent of any utterance."""
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dynamics import Dynamics, Example


class Transitions(unittest.TestCase):
    def test_roles_are_learned_in_both_directions(self):
        for source, dest, bystander in permutations(range(3)):
            def show(args):
                return Example(("f", *args), (), (("p", args[source], args[dest]),))
            examples = [show((1, 2, 3)), show((6, 4, 5))]
            rule = Dynamics(examples)
            for args in permutations("xyz"):
                case = show(args)
                self.assertEqual(rule.predict({}, case.event).writes, case.writes)
                self.assertNotIn(args[bystander], case.writes[0])

    def test_ambiguity_and_contradiction_are_not_votes(self):
        e = Example(("f", 1, 1), (), (("p", 1, 1),))
        self.assertEqual(Dynamics([e] * 10).predict({}, ("f", 2, 3)).status, "ambiguous")
        x = Example(("f", 1, 2), (), (("p", 1, 2),))
        y = Example(("f", 1, 2), (), (("p", 2, 1),))
        self.assertEqual(Dynamics([x] * 10 + [y]).predict({}, x.event).status, "conflict")
        self.assertEqual(Dynamics([x]).predict({}, ("g", 1, 2)).status, "unknown")
        self.assertEqual(Dynamics([x, x._replace(writes=None)]).predict({}, x.event).status,
                         "conflict")

    def test_guard_needs_a_contrasting_success(self):
        x = Example(("f", 1, 2), (), (("p", 1, 2),))
        blocked = Example(x.event, (("r", 1, 2),), None)
        other = Example(x.event, (("r", 1, 3),), x.writes)
        before = Dynamics([x, blocked])
        self.assertEqual(before.predict({("r", 4): 6}, ("f", 4, 5)).status, "ambiguous")
        after = Dynamics([x, other, blocked])
        self.assertEqual(after.predict({("r", 4): 6}, ("f", 4, 5)).status, "ok")
        self.assertEqual(after.predict({("r", 4): 5}, ("f", 4, 5)).status, "blocked")

    def test_prior_state_can_supply_a_value(self):
        old = (("p", 1, 3),)
        model = Dynamics([Example(("f", 1, 2), old, (("p", 2, 3),))])
        r = model.predict({("p", 8): 10}, ("f", 8, 9))
        self.assertEqual((r.writes, r.reads), ((("p", 9, 10),), (("p", 8),)))
        self.assertEqual(model.predict({}, ("f", 8, 9)).missing, (("p", 8),))
        result = model.predict({("p", 9): 8}, ("f", 8, 9), check=False)
        self.assertEqual((result.status, result.invalidates), ("missing", (("p", 9),)))
        self.assertFalse(result.writes)

    def test_existing_objection_takes_priority_over_an_information_gap(self):
        x = Example(("f", 1, 2), (("p", 1, 3),), (("p", 1, 2),))
        y = x._replace(before=x.before + (("q", 1, 4),))
        fail = x._replace(writes=None)
        model = Dynamics([x, y, fail._replace(before=()),
                          fail._replace(before=x.before + (("q", 1, 2),))])
        self.assertEqual(model.predict({}, x.event).missing, (("p", 1),))
        r = model.predict({("q", 1): 2}, x.event)
        self.assertEqual((r.status, r.reads, r.missing), ("blocked", (("q", 1),), ()))

    def test_all_shortest_plans_stay_in_the_permitted_pool(self):
        rows = [Example((op, 1, 2), (), (("p", 2, 1),)) for op in "ab"]
        model = Dynamics(rows + [Example(("c", 1, 2, 3), (("p", 2, 1),), (("p", 2, 3),)),
                                 Example(("c", 1, 2, 3), (("p", 2, 4),), None)])
        state = {("p", 6): 7}
        goal, a, b = ("c", 5, 6, 8), ("a", 5, 6), ("b", 5, 6)
        self.assertFalse(model.plans(state, goal, []))
        self.assertFalse(model.plans(state, goal, [a], limit=1))
        self.assertEqual(model.plans(state, goal, [a, a, b]), ((a, goal), (b, goal)))
        self.assertEqual(model.plans({("p", 6): 5}, goal, [a, b]), ((goal,),))
        self.assertEqual(state, {("p", 6): 7})


if __name__ == "__main__":
    unittest.main()
