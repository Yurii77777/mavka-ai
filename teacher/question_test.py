"""Counterfactuals for the offline trial. No scoring on a reserved question."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import question_exam as exam
from question import Estimate, Example, Reader, Slot, Task, features, gate, nearest, sparse_softmax, trained
from question_grade import Result, admission, comparison, grade
from proof import Answer, partition, resolve
from reference import Statement


def mention(identity, *features):
    return Example(("bias", *features), (frozenset([identity]),), (frozenset(),))


class Learners(unittest.TestCase):
    def test_one_step_matches_two_opposite_gradients(self):
        rows = [("bias", "signal"), ("bias",)]
        fit = sparse_softmax(rows, np.array([0, 1]), rounds=1)
        # p=1/2, diagonal curvature=1/4 and unit ridge for each branch.
        delta = np.array([.2, -.2])
        np.testing.assert_allclose(fit(rows[0]), -np.log(2) + delta)
        np.testing.assert_allclose(fit(rows[1]), -np.log(2) - delta)
        np.testing.assert_allclose(fit(("unseen",)), fit(rows[1]))

    def test_cosine_normalizes_and_takes_the_best_per_pattern(self):
        fit = nearest([("x",), ("x", "b"), ("z", "x", "y")], np.array([0, 0, 1]), (0, 1))
        np.testing.assert_allclose(fit(("x", "b")), [1, 1 / np.sqrt(6)])

    def test_unseen_participants_and_arbitrary_relations(self):
        for method in (nearest, trained):
            for a, b in (("r1", "r2"), ("r2", "r1")):
                lessons = [(mention("s", "m"), Task("get", "s", a)),
                           (mention("t", "n"), Task("get", "t", b))]
                question = mention("unknown", "m")
                guess = Reader(lessons, method).rank(question)
                self.assertEqual(guess.task, Task("get", "unknown", a))
                self.assertEqual(guess, Reader(reversed(lessons), method).rank(question))
                tied = [(mention(y.subject, "m"), y) for _, y in lessons]
                self.assertEqual(Reader(tied, method).rank(question).task, Task("clarify"))

    def test_roles_are_positions_not_the_identity_of_a_value(self):
        x = Example(("signal",), (set(), {"first"}), ({"value"}, set()))
        pattern = x.pattern(Task("check", "first", "r", "value", -1))
        y = Example(x.vector, (set(), {"second"}), ({"new"}, set()))
        self.assertEqual(y.bind(pattern), Task("check", "second", "r", "new", -1))
        self.assertIsNone(y._replace(targets=({"a", "b"}, set())).bind(pattern))
        self.assertIsNone(y._replace(subjects=()).bind(pattern))

    def test_scope_is_learnable_without_unmasking_names(self):
        def vector(name):
            tokens = ["preface", ",", "before", *name, "between", "right", ".", "after"]
            spans = (Slot(3, 3 + len(name), {"a"}, set()),
                     Slot(4 + len(name), 5 + len(name), set(), {"b"}))
            return tuple(features([((w,), ()) for w in tokens], spans, ""))

        v = vector(["short"])
        self.assertEqual(v, vector(["longer", "name"]))
        self.assertIn(("infix", "between"), v)
        self.assertIn(("local", "before"), v)
        self.assertIn(("lemma", "preface"), v)
        self.assertNotIn(("local", "preface"), v)
        self.assertNotIn(("local", "after"), v)

    def test_calibration_does_not_split_ties_or_treat_missing_as_safe(self):
        x = Estimate(Task("get", "p", "r"), (1., 2., 1.))
        miss = [(x, Task("pass"))]
        self.assertFalse(gate([]).accepts(x))
        self.assertFalse(gate([(x, x.task)] * 18 + miss).accepts(x))
        self.assertTrue(gate([(x, x.task)] * 19 + miss).accepts(x))
        self.assertFalse(gate([(x, x.task)]).accepts(Estimate(Task("pass"), ())))

    def test_no_extrapolation_beyond_coverage_of_a_validated_action(self):
        x = Estimate(Task("get", "p", "r"), (1., .25, .6))
        g = gate([(x, x.task)])
        self.assertTrue(g.accepts(x))
        self.assertFalse(g.accepts(x._replace(signals=(1., .25, .5))))
        self.assertFalse(g.accepts(x._replace(task=Task("check", "p", "r", "t", 1))))

    def test_a_shared_mask_cannot_leak_into_a_development_fold(self):
        rows = [dict(family=str(i // 2)) for i in range(100)]
        masks = [i // 3 for i in range(100)]
        seen = []
        for learn, cal, test in exam.partitions(rows, masks, ""):
            seen.extend(test)
            for left, right in ((learn, cal), (learn, test), (cal, test)):
                self.assertFalse({masks[i] for i in left} & {masks[i] for i in right})
                self.assertFalse({rows[i]["family"] for i in left} & {rows[i]["family"] for i in right})
        self.assertEqual(sorted(seen), list(range(100)))


class Evidence(unittest.TestCase):
    def setUp(self):
        self.rule = dict(source="one", rev="v", path=["f", "c"], relation="r",
                         rank_ids={"a": "id1", "b": "id2"})
        self.task = Task("check", "subject", "r", "b", 1)
        self.origin = (("source", "one"), ("rev", "v"))
        self.first = Statement("i", "parent", "", self.origin, "citation", "subject", "f")
        self.actual = Statement("j", "a", "", self.origin, "citation", "parent", "c")
        self.other = Statement("k", "b", "", self.origin, "citation", "other", "c")
        cells = {(x.subject, x.concept): (x,) for x in (self.first, self.actual, self.other)}
        self.book = SimpleNamespace(cells=cells, inferred={("subject", "r"): ((), (self.first, self.actual))})

    def test_sign_never_overwrites_the_proof(self):
        answer = resolve(self.book, self.task, self.rule)
        self.assertEqual((answer.state, answer.evidence), ("no", ("i", "j", "k")))
        self.assertFalse(answer.agrees(1))
        self.assertTrue(answer.agrees(-1))
        self.assertEqual(answer, resolve(self.book, self.task._replace(sign=-1), self.rule))
        yes = resolve(self.book, self.task._replace(target="a"), self.rule)
        self.assertEqual(yes.state, "yes")
        self.assertFalse(yes.agrees(-1))
        self.assertIsNone(Answer().agrees(-1))

    def test_disjointness_transfers_to_a_new_rank_without_an_enumerated_pair(self):
        first = self.first._replace(witness="source")
        actual = self.actual._replace(witness="source")
        third = self.other._replace(target="unseen", witness="source")
        book = SimpleNamespace(
            cells={(f.subject, f.concept): (f,) for f in (first, actual, third)},
            inferred={("subject", "r"): ((), (first, actual))},
            partitions={"source": ("one", "v", {"f": {"parent": "p"},
                                                  "c": {"a": "11", "b": "20", "unseen": "31"}})})
        rule = partition(book, "r", (first, actual))
        task = self.task._replace(target="unseen")
        self.assertEqual(resolve(book, task, rule).state, "no")
        book.cells[third.subject, third.concept] = (third._replace(witness="other"),)
        self.assertEqual(resolve(book, task, rule), Answer())
        self.assertIsNone(partition(book, "r", (first._replace(witness="other"), actual)))
        del book.partitions["source"][2]["f"]
        self.assertIsNone(partition(book, "r", (first, actual)))

    def test_missing_material_or_a_second_value_cannot_imply_exclusion(self):
        self.book.cells["subject", "material"] = (self.first._replace(concept="material"),)
        self.assertEqual(resolve(self.book, self.task._replace(relation="material"), self.rule), Answer())
        self.assertEqual(resolve(self.book, self.task._replace(target="absent"), self.rule), Answer())
        self.assertEqual(resolve(self.book, self.task, dict(self.rule, rank_ids={"a": "x", "b": "x"})), Answer())
        self.assertEqual(resolve(self.book, self.task), Answer())

    def test_withdrawal_collision_or_mixed_revision_defeats_a_no(self):
        for key in self.book.cells:
            saved = self.book.cells[key]
            self.book.cells[key] = ()
            self.assertEqual(resolve(self.book, self.task, self.rule), Answer())
            self.book.cells[key] = (*saved, saved[0]._replace(target="elsewhere"))
            self.assertEqual(resolve(self.book, self.task, self.rule), Answer())
            self.book.cells[key] = saved
        self.book.cells["other", "c"] = (self.other._replace(origin=(("source", "one"), ("rev", "u"))),)
        self.assertEqual(resolve(self.book, self.task, self.rule), Answer())

    def test_direct_conflict_blocks_a_no_even_if_other_cells_are_intact(self):
        self.book.cells["subject", "r"] = (self.other._replace(subject="subject", concept="r"),)
        self.assertEqual(resolve(self.book, self.task, self.rule), Answer())


class Measurement(unittest.TestCase):
    def setUp(self):
        self.task = Task("check", "s", "r", "v", -1)
        self.answer = Answer("yes", (Statement("id", "v", "", (), "citation", "s", "r"),))
        self.row = dict(family="f", pair="p", key=self.task, expected="yes", proof=("id",))
        self.hit = Result(self.task, True, self.answer)
        self.skip = Result(Task("pass"), False)

    def test_pair_can_be_understood_yet_fail_on_value_or_sign(self):
        for task in (self.task._replace(sign=1), self.task._replace(target="other")):
            measured = grade([self.row] * 2, [self.hit, self.hit._replace(task=task)], {"s"})
            self.assertEqual((measured["pair_hits"], measured["pair_full"]), (1, 0))
            self.assertEqual((measured["proved"], measured["bad_binary"]), (1, 1))
        stale = dict(self.row, proof=("revoked",))
        self.assertEqual(grade([stale] * 2, [self.hit] * 2, ())["proved"], 0)

    def test_abstention_and_spurious_answers_keep_their_denominators(self):
        control = dict(key=Task("pass"), expected="?", proof=())
        rejected = Result(self.task, False)
        c = grade([self.row] * 2 + [control], [rejected, self.hit, self.hit], ())
        self.assertEqual((c["pair_hits"], c["answerable"], c["issued"], c["proved"]), (1, 2, 2, 1))
        self.assertEqual((c["controls"], c["intrusions"], c["bad_binary"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            grade([self.row], [self.hit], ())

    def test_resampling_keeps_related_pairs_together(self):
        rows = [self.row] * 2 + [dict(self.row, pair="z")] * 2
        self.assertEqual(comparison(rows, [self.skip] * 4, [self.hit, self.hit, self.hit, self.skip]), [.5, .5])

    def test_every_admission_boundary_is_conjunctive(self):
        a = Counter(pairs=160, pair_hits=80)
        v = Counter(pairs=160, pair_hits=96, controls=180, questions=320, answerable=80,
                    issued=60, proved=57, novel=32, novel_full=16, intrusions=3, bad_binary=0)
        self.assertTrue(all(admission(a, a, v, [.001, .4]).values()))
        for k, n in dict(pair_hits=95, bad_binary=1, issued=61, answerable=82, novel_full=15,
                         intrusions=4, controls=170).items():
            self.assertFalse(all(admission(a, a, {**v, k: n}, [.01, .2]).values()))
        self.assertFalse(admission(a, dict(a, pair_hits=81), v, [.1, .2])["advantage"])
        self.assertFalse(admission(a, a, v, [0, .2])["interval"])


if __name__ == "__main__":
    unittest.main()
