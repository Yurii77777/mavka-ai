"""Checks of the math and the experiment protocol, without the shared store."""
from contextlib import closing
from itertools import combinations, product
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intent
import intent_exam as exam


class IntentTest(unittest.TestCase):
    def test_link_loss_and_expected_counts_against_all_labelings(self):
        rng = np.random.default_rng(5)
        lengths = np.array([4, 1, 3])
        words = rng.normal(size=(sum(lengths), 2))
        paths = np.array([[1, 0, 1], [-1, -1, -1], [0, 0, -1]])
        objective = intent.link_objective(lengths, words, paths)
        expected = []
        loss = 0
        weights = []
        for n, z, path in zip(lengths, np.split(words, lengths.cumsum()[:-1]), paths):
            # Enumerate silence and both labels at each word, including a silent plan.
            pairs = list(intent.spans(n))
            w = rng.normal(size=(len(pairs), 3))
            weights.extend(w)
            scores, rows, exact = [], [], []
            for labels in product((-1, 0, 1), repeat=n):
                nodes = [i+1 for i, k in enumerate(labels) if k >= 0]
                edges = set(zip([0]+nodes, nodes+[n+1]))
                used = np.array([[(i, j) in edges,
                                  any(a == i and b > j for a, b in edges),
                                  any(a < i and b == j for a, b in edges)]
                                 for i, j in pairs]) if nodes else np.zeros_like(w)
                rows.append(used)
                exact.append([x for x in labels if x >= 0] == list(path[path >= 0]))
                scores.append((w*used).sum() + sum(z[i, k] for i, k in enumerate(labels) if k >= 0))
            p = np.exp(scores)
            selected = p * exact
            loss += np.log(p.sum()) - np.log(selected.sum())
            expected.extend(np.einsum("n,nij->ij", p/p.sum() - selected/selected.sum(), rows))
        value, grad = objective(np.array(weights))
        self.assertAlmostEqual(loss, value)
        np.testing.assert_allclose(expected, grad, atol=1e-12)
        value, grad = objective(1000*np.array(weights))
        self.assertTrue(np.isfinite(value) and np.isfinite(grad).all())
        with self.assertRaises(ValueError):
            intent.link_objective(lengths, words, np.ones((3, 2), dtype=int))

    def test_completion_covers_each_cue_and_maximizes_the_whole_plan(self):
        rng = np.random.default_rng(33)
        for n in range(1, 7):
            for _ in range(10):
                z = rng.normal(size=(n, 2)) - 0.8
                edges = {ij: rng.normal(size=3) for ij in intent.spans(n)}
                anchors = set(np.flatnonzero(z.max(axis=1) > 0))

                def score(chosen):
                    nodes = (0,) + tuple(i+1 for i in chosen) + (n+1,)
                    total = sum(z[i].max() for i in chosen)
                    for i, j in zip(nodes, nodes[1:]):
                        total += edges[i, j][0]
                        total += sum(edges[i, k][1] + edges[k, j][2] for k in range(i+1, j))
                    return total

                options = (s for k in range(1, n+1) for s in combinations(range(n), k)
                           if anchors.issubset(s))
                want = max(options, key=score) if anchors else ()
                gains = {}
                self.assertEqual(intent.complete(z, edges.values(), gains=gains), want)
                self.assertEqual(set(gains), set(want) - anchors)
                for j, gain in gains.items():
                    without = tuple(k for k in want if k != j)
                    self.assertAlmostEqual(gain, score(want) - score(without))

    def test_links_cannot_make_a_plan_out_of_silence(self):
        scores = np.array([[0., -1.], [-4., -2.]])
        links = np.full((len(list(intent.spans(2))), 3), 1e6)
        self.assertEqual(intent.complete(scores, links), ())

    def test_same_word_can_be_an_argument_or_an_operation(self):
        def text(a):
            return [[(), (w,)] for w in [a, 9]]

        def pair(t, i, j):
            return [tuple(w[1] if w else None for w in (t[i], t[j]))], [0], [1]

        def features(t):
            return sum(t, [])

        lessons = [(text(a), (18, 27) if not a else (a+18,)) for a in range(4)]
        local = intent.fit(lessons, features)
        linked = intent.fit(lessons, features, link_features=pair)
        self.assertEqual(local(text(0))[0], (18,))
        for t, steps in lessons:
            self.assertEqual(linked(t)[0], steps)
            self.assertEqual(linked(t)[1], local(t)[1])
        trace = []
        self.assertEqual(linked(text(0), trace=trace), linked(text(0)))
        self.assertEqual([pos for pos, _, _ in trace], [0, 1])
        self.assertIsNone(trace[0][2])
        self.assertLessEqual(trace[1][1], 0)
        self.assertGreater(trace[1][2], 0)

    def test_phrases_count_once_and_predictions_must_line_up(self):
        keys = [dict(q=str(i), source="s", relation=1, group=(i == 0)) for i in range(4)]
        old = [dict(id=exam.digest(r["q"]), aligned=[1] if not i else []) for i, r in enumerate(keys)]
        new = [dict(id=exam.digest(r["q"]), aligned=[] if not i else [1]) for i, r in enumerate(keys)]
        result = exam.compare(keys, old, new)
        self.assertEqual(result["macro"], dict(base=0.5, trial=0.5))
        self.assertFalse(result["improved"])
        with self.assertRaises(ValueError):
            exam.compare(keys, old, new[::-1])
        with self.assertRaises(ValueError):
            exam.compare(keys, old, new[:-1])

    def test_comparison_distinguishes_correct_refusals_from_missed_steps(self):
        rows = [dict(q="a", steps=[], reading="unsupported"),
                dict(q="b", steps=[(7, None), (7, None)], reading="chain")]
        skipped = [dict(id=exam.digest(r["q"]), aligned=[]) for r in rows]
        issued = [dict(id=r["id"], aligned=[7, 7]) for r in skipped]
        chain = exam.compare(rows, skipped, issued, reading="chain")
        self.assertEqual(chain["paired"], {"abstain->right": 1})
        self.assertIsNone(chain["interval"])
        self.assertFalse(chain["improved"])
        other = exam.compare(rows, skipped, issued, reading="unsupported")
        self.assertEqual(other["paired"], {"right->wrong": 1})

    def test_loss_and_gradient_against_enumeration(self):
        scores = np.random.default_rng(10).normal(size=(9, 3))
        lengths = np.array([4, 2, 3])
        paths = np.array([[1, 1], [2, -1], [-1, -1]])

        def brute(z):
            loss = np.log(1 + np.exp(z).sum(axis=1)).sum()
            for x, path in zip(np.split(z, lengths.cumsum()[:-1]), paths):
                labels = [k for k in path if k >= 0]
                loss -= np.log(sum(np.exp(sum(x[i, k] for i, k in zip(indices, labels)))
                                   for indices in combinations(range(len(x)), len(labels))))
            return loss

        loss, grad = intent.alignment(scores, lengths, paths)
        self.assertAlmostEqual(loss, brute(scores))
        for ij in np.ndindex(scores.shape):
            h = np.zeros_like(scores)
            h[ij] = 1e-5
            self.assertAlmostEqual(grad[ij], (brute(scores+h) - brute(scores-h)) / 2e-5)

    def test_longer_paths_both_orders(self):
        def text(seq):
            return [[(), ("word", w)] for w in (-1, *seq, -2)]

        alphabet = (23, 41, 3, 15, 72, 4)
        for direction in (1, -1):
            def path(seq):
                return tuple(17*w + 521 for w in seq[::direction])
            lessons = [(text(seq), path(seq)) for n in (1, 2)
                       for seq in product(alphabet, repeat=n)]

            def features(words):
                return sum(words, [])

            def endpoints(t, i, j):
                return [(i == 0, j == len(t)-1)], [0], [1]

            for links in (None, endpoints):
                read = intent.fit(lessons, features, link_features=links)
                trace = []
                read(text(alphabet), trace=trace)
                self.assertEqual([pos for pos, _, _ in trace], list(range(1, 7))[::direction])
                for n in (3, 4):
                    for seq in product(alphabet, repeat=n):
                        self.assertEqual(path(seq), read(text(seq))[0])

    def test_split_excludes_each_leak_independently(self):
        def row(q, a, *steps):
            return dict(q=q, anchor=a, steps=[(s, None) for s in steps])
        lessons = [row("Q  A", 1, 4), row("b", 2, 4), row("c", 3, 5, 6),
                   row("d", 4, 6, 5), row("e", 5, 5), row("f", None)]
        held = [row("q a", 2, 5, 6), row("g", 8, 5), row("h", None)]
        self.assertEqual(exam.split(lessons, held), [("d", (6, 5)), ("e", (5,)), ("f", ())])
        self.assertEqual(exam.split(lessons, held, allow_seen_paths=True),
                         [("c", (5, 6)), ("d", (6, 5)), ("e", (5,)), ("f", ())])

        self.assertEqual(exam.fold(lessons[2]), exam.fold(held[0]))
        self.assertEqual(exam.fold(lessons[0]), exam.fold(row("q a", 6, 4)))

    def test_missing_edge_does_not_make_the_prefix_an_answer(self):
        with tempfile.TemporaryDirectory() as d, closing(sqlite3.connect(":memory:", uri=True)) as db:
            with closing(sqlite3.connect(Path(d)/"graph.sqlite")) as store:
                store.executescript("""
                    create table edge(src, concept, dst, key, val, p, fact, n);
                    insert into edge values (1,'a',2,'2','2',1,1,2),
                        (2,'b',3,'3','3',1,1,2), (2,'b',4,'4','4',1,1,2);
                """)
            kb = exam.masked(SimpleNamespace(d=d, label=str, name=str, concept_types=dict), db)
            self.assertEqual(exam.follow(kb, 1, ("a", "b"))["key"], "3")
            db.execute("insert into hidden values (2, 'b')")
            self.assertFalse(exam.follow(kb, 1, ("a", "b"))["key"])
            self.assertEqual(exam.follow(kb, 1, ("a",))["key"], "2")
            self.assertEqual(db.execute("select count(*) from original.edge").fetchone(), (3,))


if __name__ == "__main__":
    unittest.main()
