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
            read = intent.fit(lessons, lambda words: sum(words, []))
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
