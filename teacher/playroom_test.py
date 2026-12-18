"""Conversation-level invariants in the real Ukrainian interface. No shared store."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import playroom
import typed
from reading import BUNDLED_TALK, talk_weights


class ReaderWeights(unittest.TestCase):
    def test_clean_checkout_and_unweighted_control_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kb" / "talk.json"
            course = playroom.Course(talk=path)
            self.assertFalse(path.parent.exists())
        self.assertEqual(course.weights, json.loads(BUNDLED_TALK.read_text(encoding="utf-8")))
        self.assertEqual(course.intro.parameters["talk"], 1 + len(course.weights["w"]))
        self.assertNotIn("talk", playroom.Course(talk=None).intro.parameters)

    def test_local_weights_take_precedence_and_errors_are_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "talk.json"
            fit = {"b": 0.5, "w": {"marker": 2.0}}
            path.write_text(json.dumps(fit), encoding="utf-8")
            self.assertEqual(talk_weights(path), fit)
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                talk_weights(path)


class Play(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = playroom.Course(talk=None)

    def setUp(self):
        self.s = playroom.PlaySession(self.course)

    def say(self, *lines):
        for line in lines:
            result = self.s.hear(line)
        return result

    def test_new_predicates_inflect_unseen_values_instead_of_naming_the_lemma(self):
        demos = [
            # Both lessons say «Олега» and ask «Кого». The answer forms
            # diverge on a feminine name because the governors differ.
            ("Ірина боїться Олега.", "Кого боїться Ірина?", "ірина", "олег"),
            ("Ірина зустрічає Олега.", "Кого зустрічає Ірина?", "ірина", "олег"),
            ("Ірина їсть грушу.", "Що їсть Ірина?", "ірина", "груша"),
            ("Ірина довіряє Олегові.", "Кому довіряє Ірина?", "ірина", "олег"),
            ("Олег милується трояндою.", "Чим милується Олег?", "олег", "троянда"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "course.jsonl"
            with path.open("w", encoding="utf-8") as out:
                for i, (fact, question, subject, obj) in enumerate(demos):
                    for mode, line, v in (("fact", fact, obj), ("get", question, "?")):
                        row = dict(type="lesson", stage="play:uk", question=line,
                                   key=f"{mode} r{i} {subject} {v}")
                        out.write(typed.event(f"lesson{i}{mode}", "demo", row))
            course = playroom.Course(paths=[path], talk=None, reference=())
        for fact, question, lemma, expected in [
            ("Марко боїться павука.", "Кого боїться Марко?", "павук", "Павука."),
            ("Марко боїться Оксани.", "Кого боїться Марко?", "оксана", "Оксани."),
            ("Марко зустрічає Оксану.", "Кого зустрічає Марко?", "оксана", "Оксану."),
            ("Олег їсть кашу.", "Що їсть Олег?", "каша", "Кашу."),
            ("Марко довіряє Дарині.", "Кому довіряє Марко?", "дарина", "Дарині."),
            ("Данило милується квіткою.", "Чим милується Данило?", "квітка", "Квіткою."),
        ]:
            with self.subTest(fact=fact):
                self.s = playroom.PlaySession(course)
                answer = self.say(fact, question)
                self.assertEqual((answer["values"], answer["text"]), ((lemma,), expected))

    def test_question_controls_the_case_even_when_the_fact_does_not_change(self):
        self.assertEqual(self.say("Дарина хоче кашу.", "Що хоче Дарина?")["text"], "Кашу.")
        self.assertEqual(self.say("Чого хоче Дарина?")["text"], "Каші.")
        self.assertEqual(self.say("У Дарини книжка.", "У кого книжка?")["text"], "У Дарини.")
        self.assertEqual(self.say("Хто має книжку?")["text"], "Дарина.")
        self.assertEqual(self.say("Де книжка?")["text"], "У Дарини.")

    def test_only_the_open_event_role_uses_the_clause_and_speakers_swap(self):
        self.assertEqual(self.say("Мені сумно.", "Бо іде дощ.", "Чому мені сумно?")["text"],
                         "Бо іде дощ.")
        self.assertEqual(self.say("Як мені?")["text"], "Сумно.")
        self.assertEqual(self.say("Моя черга.", "Чия черга?")["text"], "Твоя черга.")
        self.assertEqual(self.say("Твоя черга.", "Чия черга?")["text"], "Моя черга.")

    def test_actor_roles_and_indirect_reference(self):
        self.assertEqual(self.say("Як тебе звати?")["values"], ("мавка",))
        self.assertEqual(self.say("Тебе звати Дарина.")["status"], "locked")
        self.assertEqual(self.say("Мене звати Петро.", "Як мене звати?")["values"], ("петро",))
        self.assertEqual(self.say("А тебе?")["values"], ("мавка",))
        self.assertEqual(self.say("Петро малює.", "Що я роблю?")["text"], "Малюєш.")
        self.assertEqual(self.say("Чому?")["by"], (1, 2))
        self.assertEqual(self.say("Хто малює?")["values"], ("@player",))

    def test_proactive_questions_depend_on_the_missing_role(self):
        for start, question, answer, check, value in [
            ("Хтось танцює.", "Хто танцює?", "Орися.", "Хто танцює?", "орися"),
            ("Ірина щось хоче.", "Що хоче Ірина?", "Книга.", "Що хоче Ірина?", "книга"),
            ("Візьми сливу.", "Де слива?", "У сумці.", "Де слива?", "сумка"),
            ("Мені сумно.", "Чому тобі сумно?", "Бо надворі дощ.", "Чому мені сумно?", "надворі дощ"),
        ]:
            with self.subTest(start=start):
                self.assertEqual(self.say(start)["text"], question)
                self.assertEqual(self.say(answer, check)["values"], (value,))
                proof = self.say("Чому?")["text"]
                for turn in (start, answer):
                    self.assertIn(turn.rstrip("."), proof)
        self.assertEqual(self.say("Що в тебе є?")["status"], "empty")

    def test_unfinished_or_prohibited_action_has_no_effect(self):
        self.say("Ручка в пеналі.", "Яблуко в кошику.", "Не чіпай яблуко.")
        baseline = self.s.game.context.scene.copy()
        for s in ("Візьми ручку і візьми яблуко.", "Візьми ручку і занотуй погоду.",
                  "Яна не поклала ручку в сумку.", "Чи взяла Яна ручку?"):
            with self.subTest(s=s):
                self.say(s)
                self.assertEqual(self.s.game.context.scene, baseline)
        self.assertEqual(self.say("Візьми яблуко.")["status"], "blocked")
        self.assertIn("Не чіпай", self.say("Чому?")["text"])
        self.say("У тебе яблуко.")
        self.assertEqual(self.say("Дай яблуко мені.")["status"], "blocked")
        self.assertEqual(self.say("Як віддати яблуко мені?")["status"], "blocked")
        self.assertEqual(self.say("У кого яблуко?")["values"], ("@self",))

    def test_both_steps_are_reported_and_evidenced(self):
        self.say("У відрі олівець.", "У відрі яблуко.")
        done = self.say("Візьми олівець і візьми яблуко.")
        self.assertEqual(len(done["values"]), 2)
        self.assertIn("яблуко", done["text"])
        self.assertEqual(done["by"], (1, 2, 3, 4))
        self.assertEqual(self.say("Що у відрі?")["status"], "empty")

    def test_planning_does_not_move_the_object(self):
        self.say("Кубик на столі.")
        plan = self.say("Як покласти кубик в кошик?")
        self.assertEqual([e[0] for e in plan["values"][0]], ["take", "place"])
        self.assertEqual(self.say("Де кубик?")["values"], ("стіл",))
        self.say("Візьми кубик і поклади його в кошик.")
        result = self.say("Де кубик?")
        self.assertEqual(result["values"], ("кошик",))
        self.assertEqual(result["evidence"][-1]["depends"], (1, 2))
        self.assertTrue(all(e["lessons"] for e in result["evidence"]))
        self.assertEqual(self.say("Чому?")["by"], (1, 2, 3))
        self.assertEqual(self.say("У кого кубик?")["status"], "mismatch")

    def test_two_objects_and_a_resolvable_question(self):
        self.say("Синя чашка у шафі.", "Жовта чашка на столі.")
        self.assertEqual(self.say("Де чашка?")["status"], "clarify")
        self.assertEqual(self.say("Жовта чашка.")["values"], ("стіл",))
        self.assertEqual(self.say("Візьми чашку.")["status"], "clarify")
        self.assertEqual(self.say("Що в тебе?")["status"], "empty")
        self.say("Візьми синю чашку.", "Візьми жовту чашку.")
        self.assertEqual(self.say("Скільки у тебе?")["values"], ("two",))
        self.assertEqual(self.say("Що в тебе?", "Де вона?")["status"], "clarify")

    def test_a_counterfactual_never_outlives_its_scope(self):
        self.say("Камінь на столі.", "Уявімо, що камінь — корабель.")
        self.assertEqual(self.say("Де корабель?")["by"], (1, 2))
        self.assertEqual(self.say("Візьми корабель.", "Де камінь?")["values"], ("@self",))
        self.say("Гру завершено.")
        self.assertEqual(self.say("Де камінь?")["values"], ("стіл",))
        self.assertEqual(self.say("Де корабель?")["status"], "missing")

    def test_turn_taking_and_an_attempt_to_repeat(self):
        self.assertEqual(self.say("Пограймо разом!")["text"], "Чия черга?")
        self.say("Моя.", "Я кочу тобі м’яч.")
        self.assertEqual(self.say("Чия черга?")["values"], ("@self",))
        self.assertEqual(self.say("Покоти його мені.")["status"], "done")
        self.assertEqual(self.say("Чия черга?")["values"], ("@player",))
        self.assertEqual(self.say("Покоти м’яч мені.")["status"], "blocked")

    def test_counting_is_scoped_and_order_is_learned(self):
        self.assertEqual(self.say("Скільки предметів у лісі?")["status"], "missing")
        self.say("У кошику груша.", "У кошику груша.", "У кошику лимон.", "У шафі слива.")
        self.assertEqual(self.say("Скільки речей у кошику?")["values"], ("two",))
        r = self.say("Де більше речей, в кошику чи у шафі?")
        self.assertEqual(r["values"], ("кошик", "шафа", 1, "two", "one"))
        self.say("У кошику горіх.", "У кошику яблуко.")
        self.assertEqual(self.say("Скільки речей у кошику?")["status"], "outside")
        self.say("Груша зелена.", "Лимон жовтий.", "Яблуко зелене.")
        self.assertEqual(dict(self.say("Згрупуй за ознакою.")["values"])["зелений"],
                         ("груша", "яблуко"))

    def test_ambiguous_form_and_an_interruption(self):
        self.assertEqual(self.say("Слива у вазі.")["status"], "clarify")
        self.assertFalse(self.s.holds("слива", "at"))
        self.assertEqual(self.say("Ваза.", "Де слива?")["values"], ("ваза",))
        self.say("Візьми лимон.", "Цілком стороння репліка.")
        self.say("На столі.")
        self.assertFalse(self.s.holds("лимон", "at"))

    def test_user_isolation_forget_and_replay(self):
        h = playroom.session.Hub(lambda: self.course, playroom.PlaySession)
        self.addCleanup(h.close)
        h.hear("a", "Мене звати Наталя.")
        h.hear("a", "Хтось танцює.")
        saved = json.loads(json.dumps(h.state("a")))
        self.assertEqual(h.hear("b", "Як мене звати?")["status"], "missing")
        h.forget("a")
        self.assertEqual(h.hear("a", "Як мене звати?")["status"], "missing")
        h.restore("a", saved)
        self.assertEqual(h.hear("a", "Іван.")["status"], "noted")
        self.assertEqual(h.hear("a", "Хто танцює?")["values"], ("іван",))
        before = h.state("a")
        with self.assertRaises(ValueError):
            h.restore("a", ["У шафі сова.", {}])
        self.assertEqual(h.state("a"), before)
        self.assertIsNone(h.knowledge("a"))

    def test_typed_lessons_can_be_changed_or_withdrawn(self):
        def lesson(key):
            return dict(type="lesson", stage="demo", question="a", key=key)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "l.jsonl"
            rows = [typed.event("a", "lab", lesson("x")),
                    typed.event("b", "lab", lesson("y"), op="replace", target="a")]
            path.write_text("".join(rows), encoding="utf-8")
            found = playroom.pour.practice([path])
            self.assertEqual([(o[0], r["key"]) for o, r in found], [("b", "y")])
            rows.append(typed.event("c", "lab", op="withdraw", target="b"))
            path.write_text("".join(rows), encoding="utf-8")
            self.assertFalse(playroom.pour.practice([path]))


if __name__ == "__main__":
    unittest.main()
