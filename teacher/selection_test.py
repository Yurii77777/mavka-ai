"""Structural checks for the offline selector. No exam text or stored weights."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "teacher"), str(ROOT / "kb"), str(ROOT)]

from question import Example, Reader, Task, trained
from selection import Selector, fit, relative
from selection_data import digest, discussion, recover, validate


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
    def test_sessions_and_pages_do_not_create_new_topics(self):
        first = "https://a.test/showthread.php?s=old&amp;amp;t=005&amp;amp;page=3"
        other = "http://a.test/showthread.php?t=5&s=new"
        self.assertEqual(discussion(first), discussion(other))
        self.assertEqual(discussion("https://a.test/index.php/topic,5.msg20.html?PHPSESSID=a"),
                         discussion("https://a.test/index.php/topic,5.10.html?PHPSESSID=b"))
        for invalid in ("https://a.test/?p=5", "https://a.test/?t=1&t=2", "https://a.test/?t="):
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


if __name__ == "__main__":
    unittest.main()
