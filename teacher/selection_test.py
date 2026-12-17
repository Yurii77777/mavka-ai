"""Structural checks for the offline selector. No exam text or stored weights."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "teacher"), str(ROOT / "kb"), str(ROOT)]

from question import Example, Reader, Task, trained
from question_grade import Result
from question_proof import Answer
from selection import Selector, fit, relative
from selection_data import digest, discussion, recover, validate
import selection_exam
from selection_grade import changes, control_counts, failures, families, interference, score


def sample(subjects, targets, feature="context"):
    return Example((("constant",), ("marker", feature)),
                   tuple(map(frozenset, subjects)), tuple(map(frozenset, targets)))


class Roles(unittest.TestCase):
    def test_binding_survives_reordering_and_a_distractor_of_the_other_type(self):
        before = relative(sample(["a", ""], ["", "b"]))
        request = Task("check", "a", "r", "b", -1)
        pattern = before.pattern(request)
        after = relative(sample(["", "x"], ["y", "x"]))
        self.assertEqual(after.bind(pattern), Task("check", "x", "r", "y", -1))
        self.assertEqual(before.bind(pattern), request)
        self.assertIsNone(relative(sample(["x"], ["x"])).bind(pattern))

    def test_ordinal_does_not_skip_ambiguity_or_borrow_a_missing_argument(self):
        task = Task("get", "b", "r")
        example = relative(sample(["a", "", "b"], ["", "u", ""]))
        label = example.pattern(task)
        self.assertEqual(label.subject, 1)
        self.assertIsNone(relative(sample(["a"], [""])).bind(label))
        self.assertIsNone(relative(sample(["a", "xy", "z"], ["", "", ""])).bind(label))
        self.assertIsNone(relative(sample(["b", "b"], ["", ""])).pattern(task))

    def test_learned_and_nearest_rebind_unseen_entities_with_identical_inputs(self):
        x = sample(["a", ""], ["", "b"])
        y = Task("check", "a", "relation", "b", 1)
        new = sample(["c", ""], ["", "d"])
        self.assertEqual(relative(x).vector, relative(new).vector)
        for search in (False, True):
            r, policy = fit([(x, y)], [], search=search)
            guess = r.rank(relative(new))
            self.assertEqual(guess.task, Task("check", "c", "relation", "d", 1))
            self.assertFalse(policy.accepts(guess))

    def test_two_kinds_of_uncertainty_are_distinguishable_with_the_same_top_and_gap(self):
        outside, inside = Task("pass"), Task("get", "p", "b")
        def measure(a, b):
            return Selector.signals(7., 1., .5, {outside: a, inside: b}, [9., 7., a, b])

        self.assertEqual(measure(6., 2.), (7., 1., 5., -2., .5))
        self.assertEqual(measure(2., 6.), (7., 5., 1., -2., .5))
        self.assertEqual(Reader.signals(7., 1., .5, {}, []), (7., 1., .5))

    def test_best_unbound_choice_is_evidence_against_silent_fallback(self):
        x = sample(["a"], [""])
        both = sample(["a", ""], ["", "b"])
        labels = [Task("check", "a", "r", "b", 1), Task("get", "a", "r"), Task("pass")]

        def scores(rows, indices, patterns):
            values = {"check": 8., "get": 4., "pass": 1.}
            return lambda row: [values[p.action] for p in patterns]

        guess = Selector(zip([both, x, x], labels), scores).rank(x)
        self.assertEqual(guess.task, labels[1])
        self.assertEqual(guess.signals, (4., 3., 3., -4., 1.))
        tie = Selector(zip([both, x, x], labels), lambda *args: lambda row: [1.] * 3)
        self.assertEqual(tie.rank(x).task, Task("clarify"))

    def test_legacy_training_budget_unchanged(self):
        x, y = sample(["a"], [""], 1), sample(["b"], [""], 2)
        data = [(x, Task("get", "a", "r")), (y, Task("pass"))]
        original = Reader(data, trained)
        explicit = Reader(data, lambda *args: trained(*args, rounds=100))
        np.testing.assert_array_equal(original.score(x.vector), explicit.score(x.vector))


class Forums(unittest.TestCase):
    def test_fingerprints_cover_the_whole_file_including_its_order(self):
        with TemporaryDirectory() as tmp, patch.object(selection_exam, "DATA", Path(tmp)):
            source = Path(tmp) / "sample.jsonl"
            source.write_text('1\n2\n', encoding="utf-8")
            checksum = digest(source.read_text(encoding="utf-8"))
            (Path(tmp) / "inputs.json").write_text('{"sample":"' + checksum + '"}', encoding="utf-8")
            self.assertEqual(selection_exam.read(Path(tmp), "sample"), [1, 2])
            source.write_text('2\n1\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed sample"):
                selection_exam.read(Path(tmp), "sample")

    def test_sessions_and_pages_do_not_create_new_topics(self):
        first = "https://a.test/showthread.php?s=old&amp;amp;t=005&amp;amp;page=3"
        other = "http://a.test/showthread.php?t=5&s=new"
        self.assertEqual(discussion(first), discussion(other))
        self.assertEqual(discussion(first), discussion("https://www.a.test/?t=5"))
        self.assertEqual(discussion(first), discussion("https://m.a.test./?t=5"))
        self.assertEqual(discussion("https://a.test/index.php/topic,5.msg20.html?PHPSESSID=a"),
                         discussion("https://a.test/index.php/topic,5.10.html?PHPSESSID=b"))
        for invalid in ("https://a.test/?p=5", "https://a.test/?t=1&t=2", "https://a.test/?t=",
                        "https://a.test/?t=1&t="):
            with self.assertRaises(ValueError):
                discussion(invalid)

    def test_recovery_checks_location_content_and_identity(self):
        post = dict(id=2, url="https://a.test/?t=1", sensitive="no", text="абв!")
        host, topic = discussion(post["url"])
        row = dict(site=host, topic=topic, record="2", body=digest("абв!"),
                   sha256=digest("бв"), start="1", length="2")
        self.assertEqual(recover([row], [post]), ["бв"])
        for change in (dict(id=3), dict(sensitive="yes"), dict(text="гбв!"),
                       dict(url="https://a.test/?t=4")):
            with self.assertRaises(ValueError):
                recover([row], [dict(post, **change)])

    def test_repeated_topics_and_shared_sites_fail_closed(self):
        rows = [dict(split=s, record=str(i), topic=str(i), sha256=str(i), site=str(i))
                for i, s in enumerate(("train", "cal", "guard"))]
        validate(rows)
        for field in ("topic", "record", "sha256", "site"):
            with self.assertRaises(ValueError):
                validate([*rows[:-1], dict(rows[-1], **{field: "0"})])
        with self.assertRaises(ValueError):
            validate([*rows[:-1], dict(rows[-1], site="m.0")])


class Scoring(unittest.TestCase):
    def setUp(self):
        self.key = Task("get", "item", "relation")
        self.row = dict(pair="p", family="f", key=self.key, expected="get", proof=["doc"])
        self.hit = Result(self.key, True, Answer("get", (SimpleNamespace(id="doc"),)))
        self.fail = Result(Task("pass"), False)

    def test_shared_constructions_join_whole_pairs_across_both_forms(self):
        rows = [dict(self.row, pair=name, frame=frame) for name, frames in
                [("p", "ab"), ("q", "cd"), ("r", "bc"), ("s", "ef")] for frame in frames]
        grouped, info = families(rows)
        self.assertEqual(info["groups"], 2)
        self.assertEqual(info["largest"], 3)
        self.assertEqual(len({r["family"] for r in grouped[:6]}), 1)
        masks = [("@",)] * 8
        masks[0], masks[7] = tuple("abcd@"), tuple("abcde")
        self.assertEqual(families(rows, masks)[1]["groups"], 1)
        masks[7] = tuple("abcdef")
        self.assertEqual(families(rows, masks)[1]["groups"], 2)

    def test_failure_stages_exclude_unknown_facts_and_do_not_double_count(self):
        guesses = [self.hit, self.fail._replace(candidate=False), self.fail,
                   self.hit._replace(accepted=False), self.hit._replace(answer=Answer()), self.fail]
        rows = [self.row] * 5 + [dict(self.row, expected="?", proof=[])]
        self.assertEqual(failures(rows, guesses),
                         dict(missing_candidate=1, tied=0, wrong_choice=1, abstained=1, failed_proof=1))
        self.assertEqual(failures(rows, guesses, ties={1, 2}),
                         dict(missing_candidate=1, tied=1, wrong_choice=0, abstained=1, failed_proof=1))

    def test_available_controls_exclude_ambiguous_or_unbound_mentions(self):
        one = sample(["x"], [""])
        others = [sample(["xy"], [""]), sample([""], ["y"]), sample(["", "x"], ["y", ""])]
        records = [{"control": "forum"}] * 4 + [{}]

        def count(convert):
            patterns = [convert(one).pattern(task) for task in (Task("pass"), Task("get", "x", "r"))]
            examples = list(map(convert, [one, *others, one]))
            return selection_exam.available_controls(patterns, examples, records)

        self.assertEqual(count(lambda x: x), {"forum": 1})
        self.assertEqual(count(relative), {"forum": 2})

    def test_audit_requires_possible_intrusions_in_each_control_pool(self):
        controls = [dict(control=k, key=Task("pass" if k == "forum" else k)) for k, n in
                    (("clarify", 40), ("pass", 40), ("forum", 100)) for _ in range(n)]

        def known(a, b, c):
            return [i < count for size, count in ((40, a), (40, b), (100, c)) for i in range(size)]

        self.assertEqual(control_counts(controls, known(20, 40, 13)),
                         {"clarify": 20, "pass": 40, "forum": 13})
        for counts in ((20, 40, 12), (40, 40, 9), (19, 40, 80), (40, 19, 80)):
            with self.assertRaises(ValueError):
                control_counts(controls, known(*counts))

    def test_count_both_directions_and_controls_even_if_the_graph_abstains(self):
        second = dict(self.row, pair="q")
        control = dict(key=Task("pass"), expected="?", control="forum")
        intrusion = Result(self.key, True)
        rows = [self.row, self.row, second, second, control, control]
        before = [self.hit, self.hit, self.fail, self.fail, intrusion, self.fail]
        after = [self.hit, self.fail, self.hit, self.hit, self.fail, intrusion]
        self.assertEqual(changes(rows, before, after), dict(
            pairs=dict(gained=1, lost=1), proofs=dict(gained=2, lost=1),
            intrusions=dict(gained=1, lost=1)))
        proposed = after[:4] + [intrusion._replace(accepted=False), intrusion]
        report = interference(rows, proposed, [True] * 5 + [False])["forum"]
        self.assertEqual((report["total"], report["proposed"], report["intrusions"]), (2, 2, 1))
        self.assertEqual((report["named"], report["named_proposed"], report["named_intrusions"]),
                         (1, 1, 0))

    def test_no_pass_by_beating_only_one_baseline_or_pooling_away_intrusions(self):
        # Four intrusions out of 180 fail both checks. Three in one subgroup
        # still pass a pooled Wilson bound but fail the per-group threshold.
        rows = [dict(self.row, pair=str(i), family=i, novel="word")
                for i in range(160) for _ in range(2)]
        rows.extend(dict(key=Task("pass" if k == "forum" else k), control=k, expected="?")
                    for k, n in (("clarify", 40), ("pass", 40), ("forum", 100))
                    for _ in range(n))
        good = [self.hit] * 320 + [self.fail] * 180
        bad = [self.fail] * len(rows)
        guesses = dict(A=bad, B=bad, B_original=good, V=bad, V_base=bad, G_base=bad,
                       G=good.copy())
        guesses["G"][320:323] = [Result(self.key, True)] * 3
        report = score(rows, rows, set(), [True] * len(rows), guesses)
        self.assertFalse(report["passed"])
        self.assertEqual(report["difference_G_minus"]["B"]["changes"]["pairs"],
                         dict(gained=160, lost=0))
        self.assertEqual({k for k, ok in report["criteria"].items() if not ok},
                         {"controls", "original_search"})


if __name__ == "__main__":
    unittest.main()
