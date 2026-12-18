"""Checks of pair learning and single-fact interventions, without the store."""
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contrast
import goal
import goal_exam as run
from goal_test import words
import intent_exam as exam


class ContrastTest(unittest.TestCase):
    def test_same_pair_gets_the_same_features_in_both_directions(self):
        for a, b in [("a", "b"), (42, -50)]:
            text = words(a, b)
            lex = (1, [a, b], lambda _: np.array([[2., -4.], [-4., 3.]]))
            short, long = (b,), (a, b)
            estimate = lambda _: {(a, 1): .7, (b, 1): .8}
            run = lambda p: False if p in (short, long) else None
            distinguish = lambda g, p: contrast.Witness(1, False, None)
            for path in (short, long):
                example, = contrast.examples(lex, estimate, text, path, run, distinguish)
                self.assertEqual(example[1], path == long)
                np.testing.assert_allclose(example[0], [.7, np.tanh(1)])
                self.assertEqual(contrast.examples(lex, estimate, text, path, run, lambda *_: None), [])
            self.assertEqual(contrast.examples(lex, estimate, text, ("unknown",), run, distinguish), [])

    def test_a_single_equivalent_placement_spares_the_entire_family(self):
        lex = (1, [0, 1], lambda _: np.eye(2))
        policy = goal.Policy(1, (1, 1))
        challenge = contrast.challenger(lex, policy)
        path = (0,)
        tie = goal.Tie(1, 1, .7, ((1, 0), (0, 1)))
        seen = []

        def distinguish(ref, rival):
            seen.append((ref, rival))
            return contrast.Witness(7, 0, None if ref == (1, 0) else 0)

        self.assertEqual(list(challenge(words(0, 1), path, [tie], distinguish)), [])
        self.assertEqual(seen, [(p, path) for p in tie.paths])

    def test_question_mass_and_missing_comparisons(self):
        pos, neg = ((1., 1.), True), ((0., -1.), False)
        self.assertIsNone(contrast.calibrate([[], [pos]]))
        self.assertIsNone(contrast.challenger(None, None))
        a = contrast.calibrate([[pos], [neg], [pos, neg]])
        b = contrast.calibrate([[pos], [neg], [pos, neg]*20, []])
        np.testing.assert_allclose(a.weights, b.weights)
        self.assertAlmostEqual(a.intercept, b.intercept)
        self.assertLess(a.risk(neg[0]), .5)
        self.assertGreater(a.risk(pos[0]), .5)
        for bad in ([1], [1, -1], [np.nan, 1], [np.inf, 1]):
            with self.assertRaises(ValueError):
                goal.calibrate([pos, neg], weights=bad)

    def test_witness_only_vetoes_and_keeps_ordinary_trials(self):
        lessons = [(words(0, 1, 2), (0, 1, 2), ())]
        lex = (1, [0, 1, 2], lambda _: np.eye(3))
        estimate = lambda _: {(0, 1): 1., (1, 1): .9, (2, 1): .95}
        prefer = contrast.challenger(lex, goal.Policy(2., (0., 0.)))
        verify = goal.verifier(lessons, lexicon=lex, estimate=estimate, compete=prefer,
                               policy=goal.Policy(-1., (0.,)*4))
        run = lambda p: "v" if p == (0, 2) else "different"
        args = (lessons[0][0], (2,), (), "v", run)
        baseline = verify(*args)
        self.assertEqual(baseline.reason, "accept")
        self.assertEqual(verify(*args, distinguish=lambda *_: None), baseline)
        blocked = verify(*args, distinguish=lambda *_: contrast.Witness(0, False, True))
        self.assertEqual(blocked.reason, "withhold")
        self.assertEqual(blocked.signals, baseline.signals)
        self.assertEqual(blocked.trials, baseline.trials)
        self.assertEqual(blocked.trials[0].relation, 1)
        self.assertEqual(blocked.challenges[0].witnesses[0][0], (0, 2))
        self.assertEqual(blocked.risk, blocked.challenges[0].risk)


class InterventionTest(unittest.TestCase):
    def test_hide_one_value_and_keep_independent_edges_in_read_only_graph(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"graph.sqlite"
        db = sqlite3.connect(path)
        db.executescript("""
            create table edge(src, concept, dst, key, val, p, fact, n);
            insert into edge values (1,'a',2,'2','2',1,1,1),
                (2,'b',3,'3','3',1,1,1), (1,'b',3,'3','3',1,1,1),
                (1,'b',4,'4','4',0.9,1,1);
        """)
        db.close()
        original = path.read_bytes()
        graph = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)
        private = sqlite3.connect(":memory:", uri=True)
        self.addCleanup(graph.close)
        self.addCleanup(private.close)
        kb = SimpleNamespace(d=tmp.name, graph=lambda: graph, label=str, name=str, concept_types=dict)
        compare = run.interventions(kb, private)(1)
        short, long = ("b",), ("a", "b")
        self.assertEqual(exam.follow(kb, 1, short)["key"], exam.follow(kb, 1, long)["key"])
        self.assertEqual(compare(short, long), contrast.Witness((1, "b", "3"), (4, None), (3, None)))
        self.assertEqual(compare(long, short), contrast.Witness((1, "a", "2"), None, (3, None)))
        self.assertIsNone(compare(long, long))
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(sqlite3.OperationalError):
            private.execute("delete from original.edge")


if __name__ == "__main__":
    unittest.main()
