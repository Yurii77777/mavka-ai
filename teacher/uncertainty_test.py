"""Small decision problems with an explicit joint distribution."""
import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ground import probabilities
from uncertainty import Question, decide, select


class Decisions(unittest.TestCase):
    def test_incomplete_readings_keep_their_weight(self):
        mass = probabilities((1.,), {"a": (math.log(8),), "b": (0.,)})
        self.assertAlmostEqual(mass["a"], .8)
        self.assertAlmostEqual(mass[None], .1)
        self.assertEqual(decide(mass).subject, "a")
        self.assertIsNone(decide(mass, 5).subject)
        self.assertIsNone(decide(probabilities(None, {"b": (1.,)})).subject)
        self.assertIsNone(decide({0: .5, 1: .5}, .2).subject)
        self.assertEqual(probabilities((1.,), {1: (1e24,), 2: (1e24,)}), {None: 0., 1: .5, 2: .5})

    def test_weight_of_unknown_survives_either_observation(self):
        mass = {None: .1, "a": .3, "b": .4, "c": .2}
        q = Question("district", {"a": 0, "b": 1}, .1)
        check = select(mass, [q])
        self.assertAlmostEqual(check.gain, .2)
        for v in (0, 1):
            after = check.observe(mass, v)
            self.assertEqual((after[None], after["c"]), (.1, .2))
            self.assertAlmostEqual(after["ab"[v]], .7)
            self.assertEqual(decide(after).subject, "ab"[v])
        self.assertEqual(check.observe(mass, "no reply"), mass)
        self.assertEqual(check.observe(mass, None), mass)

    def test_expected_utility_versus_direct_enumeration(self):
        # The teacher answers reliably with chance r. Otherwise it draws a
        # value without looking at the identity. Enumerate every possible
        # strategy (including silent responses) before choosing an attribute.
        prior = {1: .45, 2: .30, 3: .25}
        maps = [{"a": 1}, {1: 0, 2: 1, 3: 1}, {1: 1, 2: 0, 3: 1}, {1: 2, 2: 1, 3: 0}]
        for r, cost, penalty in itertools.product((0., .4, 1.), (.05, .7), (1., 3.)):
            questions = [Question(str(i), m, cost, r) for i, m in enumerate(maps)]
            def payoff(a, b):
                return 0. if b is None else 1. if a == b else -penalty

            def worth(q):
                if not set(prior) <= q.values.keys():
                    return 0.
                n = len(set(q.values.values()))
                def expected(plan):
                    return sum(pa * pb * (r * payoff(a, plan[q.values[a]]) +
                                          (1-r) * payoff(a, plan[q.values[b]]))
                               for a, pa in prior.items() for b, pb in prior.items())
                return max(expected(plan) - cost * sum(a is not None for a in plan)
                           for plan in itertools.product([None, *prior], repeat=n))

            best = max(map(worth, questions))
            actual = select(prior, reversed(questions), penalty)
            self.assertAlmostEqual(actual.gain if actual else 0., best)
            if actual:
                self.assertAlmostEqual(worth(actual.question), best)

    def test_the_menu_need_not_include_the_long_tail(self):
        mass = {i: .01 for i in range(10)}
        mass.update({10: .45, 11: .45})
        check = select(mass, [Question("name", {a: str(a) for a in mass}, .04)])
        self.assertEqual(set(check.choices), {"10", "11"})
        self.assertAlmostEqual(check.gain, .82)
        self.assertAlmostEqual(check.cost, .08)
        self.assertEqual(check.observe(mass, "1"), mass)

    def test_availability_only_changes_the_value_of_an_observation(self):
        p = {1: .80, 2: .15, 3: .05}
        test = Question("symbol", {1: "f", 2: "g", 3: "h"}, .02)
        self.assertIsNone(select(p, [test], can_answer=lambda a: False))
        check = select(p, [test], can_answer=lambda a: a == 2)
        self.assertEqual(check.choices, ("g",))
        self.assertAlmostEqual(check.gain, .13)
        self.assertEqual(decide(check.observe(p, "h")).subject, 1)
        self.assertEqual(decide(check.observe(p, "g")).subject, 2)
        self.assertEqual(p, {1: .80, 2: .15, 3: .05})

    def test_corrupted_replies_cannot_make_the_estimated_gain_optimistic(self):
        # Exhaust all deterministic channels, including silence. Mixtures
        # of the channels cannot be worse than the minimum.
        p = {1: .45, 2: .4, 3: .15}
        test = Question("code", {a: a for a in p}, .03)
        check = select(p, [test], corruption=.2)
        self.assertEqual(set(check.choices), {1, 2})
        for replies in itertools.product([None, *p], repeat=len(p)):
            def value(a, b):
                return 0 if b not in check.choices else 1 if b == a else -1
            actual = sum(p[a]*(.8*value(a, a) + .2*value(a, reply))
                         for a, reply in zip(p, replies)) - check.cost
            self.assertLessEqual(check.gain, actual + 1e-14)
        self.assertIsNone(select(p, [test], corruption=1.))
        self.assertIsNone(select(p, [test], error_cost=4., corruption=.2))
        for risk in (-.2, 1.1, math.nan):
            with self.assertRaises(ValueError):
                select(p, [test], corruption=risk)

    def test_rare_reply_and_roundoff(self):
        p = {1: .9999999999999795, 2: 1.7251256817695293e-15,
             3: 1.8840849917844993e-14, 4: 8.086632276244745e-17}
        for value, _, after in Question("code", {a: a for a in p}, 0.).outcomes(p):
            self.assertEqual(decide(after).subject, value)
            self.assertAlmostEqual(after[value], 1.)

    def test_no_question_when_it_cannot_change_the_decision(self):
        mass = {1: .8, 2: .2}
        never = [Question("same", {1: 0, 2: 0}, 0.),
                 Question("unknown", {1: 1}, 0.),
                 Question("expensive", {1: 0, 2: 1}, .6),
                 Question("noisy", {1: 0, 2: 1}, 0., .2)]
        self.assertIsNone(select(mass, never))
        self.assertIsNone(select({None: 1.}, never))
        self.assertEqual(select(mass, [Question("b", {1: 1, 2: 2}, .1),
                                       Question("a", {1: 1, 2: 2}, .1)]).question.name, "a")

    def test_invalid_inputs(self):
        for bad in [{}, {1: -1., 2: 2.}, {1: float("nan")}, {1: .75}]:
            with self.assertRaises(ValueError):
                decide(bad)
        for cost, prob in [(-1, .3), (0., 1.1), (math.inf, 0.), (1., math.nan)]:
            with self.assertRaises(ValueError):
                select({None: 1.}, [Question("", {}, cost, prob)])


if __name__ == "__main__":
    unittest.main()
