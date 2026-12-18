"""Counterfactual checks with invented inputs. The archived exam stays outside Git."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simple_data as data
import simple_exam as exam
from proof import Answer, Task
from question_grade import Result
from reference import Reading, Statement


def record(text="Де запис?", doc="1", author="staff", label=("D",)):
    return dict(q=text, sha256=data.digest(text), length=len(text), start=1,
                body=data.digest("\n" + text), author=data.digest(author),
                date="5 липня 2019", url=f"https://naurok.com.ua/test-{doc}.html", site_id=doc,
                first=list(label), second=list(label), named=True)


class Audit(unittest.TestCase):
    def test_excerpt_is_not_a_rewrite_and_has_one_credited_document(self):
        row = record()
        page = ('<a class="tb-lib-author-link" href="staff">a</a>5 липня 2019'
                '<div class="doc-content"><p>Де <b>запис</b>?</p></div>')
        data.validate(row, set())
        data.verify_source(row, page)
        for changed in (dict(start=0), dict(body=data.digest("other")), dict(q="Інший текст?"),
                        dict(author=data.digest("x")), dict(date="5 липня 2018")):
            with self.assertRaises(ValueError):
                data.verify_source(row | changed, page)
        with self.assertRaises(ValueError):
            data.verify_source(row, page + page)

    def test_reject_unproposed_values_disagreements_and_unknown_subjects(self):
        positive = ["K", "s", "check", "запис", 1]
        data.validate(record(label=positive), {"s"})
        for row in (record() | dict(second=["X"]), record(label=("M", "y", "get", "", 0)),
                    record(label=("K", "s", "check", "схема", 1)), record("Де?")):
            with self.assertRaises(ValueError):
                data.validate(row, {"s"})

    def test_selection_uses_no_predictor_and_blocks_repetitions(self):
        rows = [record("Схема є тут?", "11", "a"), record("Синій запис?", "12", "b"),
                record("Який це запис?", "12", "c"), record("Куди піти?", "13", "z"),
                record("Де місце?", "14", "z"), record("Де місце?", "15", "y")]
        chosen, info = data.choose(rows, ["схема є ТУТ!"])
        self.assertEqual(info["repeated"], 1)
        self.assertEqual(len(chosen), len({r["author"] for r in chosen}))
        self.assertEqual(len(chosen), len({r["site_id"] for r in chosen}))
        self.assertEqual(len(chosen), len({r["q"] for r in chosen}))
        self.assertEqual((chosen, info), data.choose(rows[::-1], ["схема є ТУТ!"]))
        self.assertEqual(data.words("з м’яча"), data.words("З М'ЯЧА?"))


class Grading(unittest.TestCase):
    def test_before_abstention_is_not_a_proved_answer(self):
        task = Task("get", "x", "r")
        other = Task("get", "x", "wrong")
        row = dict(key=task, expected="get", proof=("p",))
        guess = Result(task, False)
        report = exam.measure([row]*3, [guess, Result(other, False), Result(other, False)],
                              [{task}, {task}, set()], [("a",), ("a",), ("b",)])
        self.assertEqual((report["triples"], report["proved"], report["answerable"]), (1, 0, 3))
        self.assertEqual(report["losses"], dict(rejected=1, wrong_reading=1, not_represented=1))
        self.assertEqual((report["target_forms"], report["all_correct_forms"]), (2, 0))
        self.assertIsNone(report["wilson95"]["precision"])

    def test_wrong_certainty_and_control_answers_cost_precision(self):
        task = Task("check", "x", "r", "y", -1)
        fact = Statement("p", "y", "entry", (), "definition")
        yes = Result(task, True, Answer("yes", (fact,)))
        keys = [dict(key=task, expected="yes", proof=("p",)), dict(key=task, expected="?", proof=()),
                dict(key=Task("pass"), expected="?", proof=())]
        report = exam.measure(keys, [yes]*3, [{task}]*3, [()] * 3)
        self.assertEqual((report["full"], report["issued"], report["proved"]), (2, 3, 1))
        self.assertEqual((report["intrusions"], report["bad_binary"]), (1, 2))

    def test_baseline_preserves_an_existing_negative_proof(self):
        a = Statement("one", "a", "a", (), "citation")
        b = a._replace(id="two", target="b")
        output = Reading("answer", "item", "role", proposed="b", premises=(a,), counter=b)
        result = exam.incumbent(SimpleNamespace(read=lambda _: output), "q")
        self.assertEqual(result.answer, Answer("no", (a, b)))

    def test_equal_totals_can_hide_the_loss_of_a_proof(self):
        task = Task("get", "x", "r")
        row = dict(key=task, expected="get", proof=("p",))
        hit = Result(task, True, Answer("get", (Statement("p", "v", "x", (), "definition"),)))
        skip = Result(task, False)
        delta = exam.changes([row, row, dict(key=Task("pass"))],
                             [hit, skip, skip], [skip, hit, hit])
        self.assertEqual(delta, dict(triples=dict(gained=0, lost=0), proved=dict(gained=1, lost=1),
                                     intrusions=dict(gained=1, lost=0)))

    def test_a_higher_score_does_not_compensate_for_an_unsafe_answer(self):
        ok = dict(total=65, questions=25, triples=15, controls=40, intrusions=2, proved=19, issued=20)
        def checks(**change):
            return exam.criteria(dict(A={"triples": 14}, B={"triples": 15}, V=ok | change))
        self.assertTrue(all(checks().values()))
        for change in (dict(bad_binary=1), dict(issued=0, proved=0), dict(intrusions=3),
                       dict(proved=18), dict(triples=14), dict(questions=24)):
            self.assertFalse(all(checks(**change).values()))


if __name__ == "__main__":
    unittest.main()
