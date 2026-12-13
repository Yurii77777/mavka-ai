"""Executable checks of goal verification without the project store."""
from itertools import combinations, product
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goal_exam as run
import goal
import intent_exam as exam


def words(*items):
    return [exam.Word((), ("pos", None), ("cap", False), ("lemma", w),
                      ("form", w), ("left", None, w), ("right", w, None)) for w in items]


class GoalTest(unittest.TestCase):
    def test_placements_against_exhaustive_search(self):
        rng = np.random.default_rng(12)
        for n in range(1, 6):
            z = rng.normal(size=(n, 3))
            for depth in range(1, min(n, 3) + 1):
                alignments = list(combinations(range(n), depth))

                def weights(path):
                    return np.exp(z[np.array(alignments), list(path)].sum(1))

                for p in product(range(3), repeat=depth):
                    self.assertEqual(goal.locate(z, p), alignments[weights(p).argmax()])
        self.assertEqual(goal.locate(z, [1]*6), ())

    def test_result_can_change_the_decision_with_a_fixed_question_and_route(self):
        # The subject at test time never appeared in the lessons. Both
        # directions use exactly the same operations and arbitrary IDs.
        for direction in (1, -1):
            lessons = []
            for i in range(60):
                for r in range(5):
                    lessons.append((words(i+10, r, "?")[::direction], (r,), [r]))
                    lessons.append((words(i+10, "a", r, "?")[::direction], ("a", r), [r]))
            observe = goal.verifier(lessons)
            route = ("a", 1)

            def case(judge, subject, attributes, path=route):
                q = words(subject, "a", 1, "?")[::direction]
                return judge(q, path, attributes, "value", lambda _: None)

            # Grade disjoint examples, then keep the question and path
            # fixed while varying only the observed result.
            policy = goal.calibrate((case(observe, -i, [r]).signals, r == 1)
                                    for i in range(1, 15) for r in (1, 2))
            verify = goal.verifier(lessons, policy=policy)
            accepted = case(verify, -100, [1])
            self.assertEqual(accepted.reason, "accept")
            self.assertEqual(accepted.tokens, (1, 2)[::direction])
            self.assertEqual(case(verify, -100, [2]).reason, "withhold")
            self.assertEqual(case(verify, -100, []).reason, "accept")
            prefix = case(verify, -100, [1], ("a",))
            self.assertGreater(prefix.signals.pending, accepted.signals.pending)
            for path in [(), ("a", 9), (1,)*5]:
                self.assertEqual(case(verify, -100, [], path).reason, "unaligned")

    def test_one_role_needs_no_fabricated_negative(self):
        observe = goal.verifier([(words(0), ("r",), ())])
        result = observe(words(0), ("r",), (), 0, lambda _: None)
        self.assertEqual(result.reason, "unassessed")
        self.assertIsNone(result.risk)
        self.assertEqual(result.signals.mismatch, 0.0)


class LearningTest(unittest.TestCase):
    def test_risk_fits_conflicting_evidence_and_handles_one_class(self):
        self.assertIsNone(goal.calibrate([]))
        a = goal.Signals(0.3, -0.9, 0, 0)
        b = goal.Signals(0.3, 0.9, 0, 0)
        sample = [(a, True), (b, False)] * 20
        policy = goal.calibrate(sample)
        np.testing.assert_allclose(policy.weights, goal.calibrate(reversed(sample)).weights, atol=1e-12)
        self.assertLess(policy.risk(a), 0.5)
        self.assertGreater(policy.risk(b), 0.5)
        self.assertAlmostEqual(policy.risk(goal.Signals(0.3, 0, 0, 0)), 0.5)
        for correct in (True, False):
            risk = goal.calibrate([(a, correct)]*100).risk(a)
            self.assertTrue(0 < risk < 1)
            self.assertEqual(risk < 0.5, correct)

    def test_cost_changes_only_the_decision_and_ties_keep_the_answer(self):
        lessons = [(words(0), ("x",), ())]
        policy = goal.Policy(0.0, (0.0,)*4)
        for cost in (0.25, 0.5, 1, 2, 4):
            verify = goal.verifier(lessons, policy=policy, error_cost=cost)
            result = verify(words(0), ("x",), (), 1, lambda _: None)
            self.assertEqual(result.risk, 0.5)
            self.assertEqual(result.reason, "withhold" if cost > 1 else "accept")
        for cost in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                goal.verifier(lessons, policy=policy, error_cost=cost)

    def test_single_edits_against_exhaustive_search(self):
        for n in range(5):
            for p in product(range(2), repeat=n):
                for r in range(2):
                    add = {p[:i] + (r,) + p[i:] for i in range(n+1)}
                    remove = {p[:i] + p[i+1:] for i in range(n) if p[i] == r}
                    for delta, expected in [(1, add), (-1, remove)]:
                        self.assertCountEqual(goal.variants(p, r, delta), expected)

    def test_missing_occurrence_requires_a_trial_at_every_distinct_position(self):
        lessons = [(words(i, "a", "a", "b"), ("a", "a", "b")) for i in range(36)]
        lessons += [(words(i, "a", "b"), ("a", "b")) for i in range(36)]
        probe = goal.requirements(lessons)
        path = ("a", "b")
        calls = []

        def execute(p):
            calls.append(p)
            return "same" if p == ("a", "b", "a") else "different"

        q = words(100, "a", "a", "b")
        self.assertEqual(list(probe(q, path, "same", execute)), [])
        self.assertEqual(calls, [("a", "a", "b"), ("a", "b", "a")])
        self.assertEqual(list(probe(q, ("a", "a", "b"), "same", lambda _: self.fail())), [])
        changed, = probe(q, path, "same", lambda _: "other")
        absent, = probe(q, path, "same", lambda _: None)
        self.assertEqual(changed.relation, "a")
        self.assertTrue(changed.executable)
        self.assertFalse(absent.executable)
        extra, = probe(words(100, "a", "b"), ("a", "a", "b"), "same", lambda _: "other")
        self.assertEqual((extra.relation, extra.delta), ("a", -1))
        self.assertEqual(changed.delta, 1)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            create table edge(src, concept, dst, key, val, p, fact, n);
            insert into edge values (1, 'a', 2, '2', '2', 1, 1, 1),
                (2, 'b', 3, '3', '3', 1, 1, 1), (3, 'c', null, 'v', 'v', 1, 1, 1),
                (3, 'd', 1, '1', '1', 0.4, 1, 1);
        """)
        self.kb = SimpleNamespace(graph=lambda: self.db, label=str, name=str,
                                  concept_types=dict, referent=lambda i: ("k", None, None))
        self.route = ("a", "b")
        self.result = exam.follow(self.kb, 1, self.route)

    def test_missing_retracted_broken_and_substituted_proofs_do_not_reach_model(self):
        def forbid(*args):
            self.fail("invalid evidence reached the learned check")

        bad = [dict(self.result, key="4"), dict(self.result, chain=self.result["chain"][1:]),
               dict(self.result, dst=4), dict(self.result, chain=[*self.result["chain"],
                                                                self.result["chain"][0]])]
        cases = [(1, self.route, v) for v in bad] + [(2, self.route, self.result),
                                                     (1, ("a",), self.result)]
        for anchor, route, value in cases:
            self.assertEqual(run.check(self.kb, forbid, [], anchor, route, value),
                             ({}, goal.Decision("invalid_proof")))
        self.db.execute("delete from edge where src=2")
        self.assertEqual(run.check(self.kb, forbid, [], 1, self.route, self.result),
                         ({}, goal.Decision("invalid_proof")))
        stopped = exam.follow(self.kb, 1, self.route)
        self.assertEqual(run.check(self.kb, forbid, [], 1, self.route, stopped),
                         ({}, goal.Decision("no_answer")))

    def test_current_proof_is_necessary_but_does_not_override_the_goal(self):
        seen = []

        def judge(*args):
            seen.append(args)
            return goal.Decision("withhold", 0.8)

        before = self.db.total_changes
        self.assertEqual(run.check(self.kb, judge, ["x"], 1, self.route, self.result),
                         ({}, goal.Decision("withhold", 0.8)))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][:4], (["x"], self.route, (("kind", "k"), ("edge", "c")), "3"))
        self.assertEqual(seen[0][4](("a",)), "2")
        path = self.route + ("c",)
        value = exam.follow(self.kb, 1, path)
        allow = lambda *args: goal.Decision("accept")
        self.assertEqual(run.check(self.kb, allow, [], 1, path, value)[0]["key"], "v")
        self.assertEqual(self.db.total_changes, before)

    def test_subset_only_and_no_answer_column(self):
        self.db.executescript("""
            create table composition(eid, stage, q, steps);
            insert into composition values (1, 'composition-fit', 'x', '[["a",2],["b",3]]'),
                (2, 'composition-fit', 'hidden', 'not json'),
                (3, 'other', 'x', 'not json');
        """)
        rows = run.lessons(self.kb, [("x", ["a", "b"])])
        self.assertEqual(rows, [("x", self.route, (("kind", "k"), ("edge", "c")))])
        for invalid in [[("x", [])], [("z", [])], [("x", [])]*2]:
            with self.assertRaises(ValueError):
                run.lessons(self.kb, invalid)


if __name__ == "__main__":
    unittest.main()
