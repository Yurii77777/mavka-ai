"""Subject resolution with synthetic names and a private store."""
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goal_exam as run
import goal
import ground


class ChoiceTest(unittest.TestCase):
    def test_omission_removes_the_whole_reference_including_prior_features(self):
        options = {"a": (4.,), "b": (8.,), "c": (1.,)}
        ordinary, absent = ground.examples(options, "a", "a")
        self.assertEqual(ordinary, ({"b": (8., 4., True), "c": (1., 4., True)}, "a"))
        self.assertEqual(absent, ({"b": (8., 0., False), "c": (1., 0., False)}, None))
        _, missing = ground.examples(options, "c", "a")
        self.assertEqual(missing, ({"b": (8., 1., True)}, None))
        self.assertEqual(len(list(ground.examples(options, "b", "absent"))), 1)

    def test_likelihood_includes_unretrieved_subjects(self):
        # With constant features each subject has mass exp(w).
        # The other outcome (no match) has mass 1, even for a long list.
        groups = [({i: (1.,) for i in range(n)}, y)
                  for n, y in [(1, 0), (3, 1), (8, None), (2, 5)]]
        w, = ground.fit(groups)
        def objective(b):
            return sum(np.log1p(len(g) * np.exp(b)) - b*(y in g) for g, y in groups) + b*b/2

        self.assertAlmostEqual(objective(w+1e-5), objective(w-1e-5), places=9)
        self.assertLess(objective(w), objective(0))
        self.assertIsNone(ground.fit([({}, 3), ({2: (1.,)}, 9)]))

    def test_ambiguous_absent_and_costly_choices(self):
        self.assertIsNone(ground.choose(None, {1: (1.,)}))
        self.assertIsNone(ground.choose((1.,), {}))
        self.assertIsNone(ground.choose((1.,), {0: (0.,)}))
        self.assertIsNone(ground.choose((1.,), {1: (9.,), 2: (9.,)}, 0.1))
        option = {0: (np.log(3),)}
        self.assertEqual(ground.choose((1.,), option).subject, 0)
        self.assertAlmostEqual(ground.choose((1.,), option).probability, 0.75)
        self.assertIsNone(ground.choose((1.,), option, 4))
        for cost in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ground.choose((1.,), option, cost)
        for weights in ((), (1., 2.), (float("nan"),), (float("inf"),)):
            with self.assertRaises(ValueError):
                ground.choose(weights, option)

    def test_transfer_to_new_words_and_permuted_identifiers(self):
        describe = ground.encoder(str.split, lambda q: (), str.casefold)

        def pair(noun, x, y):
            return describe("find " + noun, {x: (noun, noun), y: ("n", "n")})

        w = ground.fit((pair(str(i), i, i+1), i) for i in range(16))
        opts = pair("violet", "id-7", "id-9")
        other = pair("violet", "id-9", "id-7")
        self.assertEqual(ground.choose(w, opts).subject, "id-7")
        self.assertEqual(ground.choose(w, dict(reversed(list(other.items())))).subject, "id-9")
        self.assertIsNone(ground.choose(w, dict(opts, twin=opts["id-7"])))

    def test_original_spelling_survives_lemmatization_and_quotes_are_whole(self):
        describe = ground.encoder(str.split, lambda q: ["A B"], lambda w: w.rstrip("s"))
        v = describe("find A B maps", {0: ("map", "A"), 1: ("maps", "A"), 2: ("map", "A B")})
        self.assertNotEqual(v[0], v[1])
        self.assertNotEqual(v[0], v[2])
        self.assertTrue(np.isfinite(describe("", {1: ("", None)})[1]).all())


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            create table composition(eid integer primary key, stage, q, anchor);
            create table edge(src, concept, dst, key, val, p, fact, n);
            insert into edge values (1,'r',null,'old','old',1,1,1), (2,'r',null,'new','new',1,1,1);
        """)
        self.reader = SimpleNamespace(word=lambda w, first: [])
        self.kb = SimpleNamespace(graph=lambda: self.db, name=str, label=str, concept_types=dict,
                                  qterms=lambda q: q, title_candidates=lambda terms: ([2, 1, 2], {}))

    def test_title_ties_follow_distinct_mentions_without_mutating_the_reader(self):
        class Index(dict):
            def n(self, word):
                return len(self[word])

        index = Index({word: [i] for i, word in enumerate("abcd")})
        kb = object.__new__(run.exam.KB)
        kb.titleindex = lambda: (index, list("abcd"), [1]*4)
        kb.idf = lambda term: 1.
        kb._wide, kb._cov = [6], {6: 0.5}
        self.assertEqual(kb.title_candidates(["b", "b", "d", "a", "c"]),
                         ([1, 3, 0], {1: 0.25, 3: 0.25, 0: 0.25}))
        self.assertEqual((kb._wide, kb._cov), ([6], {6: 0.5}))
        self.assertEqual(kb.focus(["b"]), [1])
        self.assertEqual((kb._wide, kb._cov), ([1], {1: 1.}))

    @patch.object(run.exam.compose, "answer", return_value={"thing": 1})
    def test_only_selected_training_subjects_can_teach_the_ranking(self, original):
        items = [("find 2 " + str(j), ("r",), ()) for j in range(10, 20)]
        self.db.executemany("insert into composition(stage, q, anchor) values('composition-fit',?,2)",
                            [(q,) for q, _, _ in items])
        # Neither answer keys nor action sequences exist in this table.
        choose = run.grounding(self.kb, self.reader, items, 1.)
        first = choose("find 2", 1)
        self.assertEqual(first.subject, 2)
        self.db.execute("insert into composition(stage,q,anchor) values('exam','find 2 10',1)")
        self.db.execute("insert into composition(stage,q,anchor) values('composition-fit','find 2',1)")
        again = run.grounding(self.kb, self.reader, items, 1.)
        self.assertEqual(again("find 2", 1), first)
        self.assertIsNone(run.grounding(self.kb, self.reader, [], 1.)("find 2", 1))
        self.assertEqual(original.call_count, 2*len(items))
        options = run.candidates(self.kb, self.reader)
        model = run.subject_model(self.kb, items, options)
        original.reset_mock()
        self.assertEqual(run.grounding(self.kb, self.reader, items, 1., model)("find 2", 1), first)
        with self.assertRaises(ValueError):
            run.grounding(self.kb, self.reader, items[1:], 1., model)
        with self.assertRaises(ValueError):
            run.grounding(self.kb, self.reader, items, 1., {})
        original.assert_not_called()

    def test_new_proof_is_checked_once_selected_and_no_old_value_can_substitute(self):
        plan = lambda text: (("r",), None)
        verify = lambda *args: goal.Decision("accept", 0.1)
        select = lambda q, prior: ground.Choice(2, 0.9)
        with (patch.object(run.exam.utter, "Reader", return_value=self.reader),
              patch.object(run, "lessons", return_value=[]),
              patch.object(run, "policies", return_value=(None, None)),
              patch.object(run, "models", return_value=(plan, verify)),
              patch.object(run, "grounding", return_value=select) as learn,
              patch.object(run.exam.compose, "answer", return_value={"thing": 1, "key": "old"})):
            default = run.train(self.kb)("name")
            self.assertEqual(default["key"], "old")
            self.assertNotIn("grounding", default)
            learn.assert_not_called()
            ask = run.train(self.kb, ground_subject=True)
            result = ask("name")
            self.assertEqual((result["prior"], result["anchor"], result["key"]), (1, 2, "new"))
            self.assertEqual(result["proof"][0]["thing"], 2)
            self.db.execute("delete from edge where src=2")
            lost = ask("name")
            self.assertEqual(lost["reason"], "no_answer")
            self.assertIsNone(lost["key"])
            self.assertIsNone(lost["proof"])


if __name__ == "__main__":
    unittest.main()
