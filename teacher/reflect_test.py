"""Change the available evidence without changing the question or the algorithm."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
import typed
from ability import Check, verified
from playroom import Course, Dynamics, Example, LESSONS, Learner, PlaySession


class Measurement(unittest.TestCase):
    def test_age_compounds_use_the_readers_grammar_and_inflected_numerals(self):
        reader = hear.utter.Reader()
        self.assertEqual(reader.years("дворічний"), 2)
        self.assertEqual(reader.years("шестирічний"), 6)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "grammar.jsonl"
            path.write_text(json.dumps({"numbers": reader.num, "phrases": [],
                                        "year_stems": {"двохсот": 200}}), encoding="utf-8")
            extended = hear.utter.Reader(grammar=path)
        self.assertEqual(extended.years("двохсотрічний"), 200)
        self.assertIsNone(extended.years("дворічний"))
        self.assertIsNone(reader.years("двохсотрічний"))

    def test_all_trials_and_all_preceding_levels_are_required(self):
        samples = [Check(n, str(n), str(n)) for n in range(7)]
        self.assertEqual(verified(reversed(samples)), 6)
        self.assertEqual(verified(samples + [Check(3, "3", "4")]), 2)
        self.assertEqual(verified(samples[:4] + samples[5:]), 3)
        self.assertEqual(verified(samples + [Check(0, "0", None)]), 0)
        self.assertEqual(verified([]), 0)

    def test_a_gap_in_learning_lowers_the_bound_even_if_larger_groups_still_pass(self):
        course = Course(talk=None)
        original = course.scale.observer
        for omit, limit, form in ((None, 3, "до трьох"), ("three", 2, "до двох"),
                                  ("two", 1, "до одного"), ("one", 0, None)):
            with self.subTest(omit=omit):
                course.scale.observer = Learner(original.width, [(x, v) for x, v in original.lessons if v != omit])
                course.intro.verify(lambda: PlaySession(course))
                session = PlaySession(course)
                answer = session.hear("До скількох ти можеш рахувати?")
                report = answer["observed"]["skills"]["count"]
                self.assertEqual(report["limit"], limit)
                self.assertFalse(answer["by"])
                self.assertEqual(len(session.game.context.scene.history), 1)
                if form:
                    self.assertIn(form, answer["text"])
                    self.assertIn(form, session.hear("Що ти вмієш?")["text"])
                else:
                    self.assertNotIn("рахувати", session.hear("Що ти вмієш?")["text"])
                if omit == "two":
                    self.assertTrue(any(c.level == 3 and c.observed == c.expected for c in report["checks"]))
                    self.assertEqual(session.hear("Чи вмієш ти порівнювати?")["status"], "unverified")

    def test_a_new_transition_and_a_name_raise_the_bound_without_editing_the_profile(self):
        data = json.loads((LESSONS / "amounts.json").read_text(encoding="utf-8"))
        data["samples"].append([[[x, 1, 1] for x in "abcd"], "next"])
        data["smaller"].append(["three", "next"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "course.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "spoken form"):
                Course(talk=None, amounts=path)
            data["names"]["next"] = "чотири"
            path.write_text(json.dumps(data))
            course = Course(talk=None, amounts=path)
        session = PlaySession(course)
        result = session.hear("До скількох ти вмієш рахувати?")
        self.assertIn("до чотирьох", result["text"])
        self.assertEqual(result["observed"]["skills"]["count"]["limit"], 4)
        session.hear("У шафі чотири яблука.")
        session.hear("У торбі олівець.")
        self.assertEqual(session.hear("Скільки речей у шафі?")["text"], "Чотири.")
        self.assertEqual(session.hear("Де більше речей, у шафі чи в торбі?")["text"],
                         "Шафа (чотири) > торба (одне).")
        other = PlaySession(Course(talk=None))
        other.hear("У шафі чотири яблука.")
        self.assertEqual(other.hear("Скільки речей у шафі?")["status"], "outside")

    def test_new_action_with_no_bundled_verbs_or_rules(self):
        lesson = dict(type="lesson", stage="play:uk", question="Погладь кота.", key="do greet @self кіт")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "novel.jsonl"
            path.write_text(typed.event("novel", "lab", lesson), encoding="utf-8")
            course = Course(paths=[path], talk=None)
        question = "Зможеш погладити пса?"
        self.assertNotEqual(PlaySession(course).hear(question)["status"], "ready")
        course.rules = Dynamics([Example.of(("greet", "x", "y"), [], [("touch", "y", "x")])])
        session = PlaySession(course)
        result = session.hear(question)
        self.assertEqual((result["status"], result["by"]), ("ready", ()))
        self.assertIn("погладити пса", result["text"])
        self.assertIsNone(session.holds("пес", "touch"))
        self.assertEqual(session.hear("Погладь пса.")["status"], "done")
        self.assertEqual(session.holds("пес", "touch"), "@self")
        self.assertNotIn("до трьох", session.hear("Що ти вмієш?")["text"])

    def test_an_unexpressible_question_does_not_accept_an_answer(self):
        lesson = dict(type="lesson", stage="play:uk", question="Візьми ложку.", key="do take @self ложка")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "only-action.jsonl"
            path.write_text(typed.event("isolated", "lab", lesson), encoding="utf-8")
            course = Course(talk=None, paths=[path])
        s = PlaySession(course)
        self.assertEqual(s.ask("Чи можеш взяти ложку?")["status"], "missing")
        self.assertFalse(s.game.context.pending)
        self.assertNotIn("можу запитати", s.hear("Ти можеш взяти ключ?")["text"].lower())

    def test_losing_an_action_does_not_remove_an_independent_question(self):
        course = Course(talk=None)
        course.rules.rules.pop(("take", 3))
        course.intro.verify(lambda: PlaySession(course))
        session = PlaySession(course)
        report = session.hear("Що ти вмієш?")["observed"]["skills"]
        self.assertEqual(report["move"]["limit"], 0)
        self.assertEqual(report["ask"]["limit"], 1)
        self.assertEqual(session.hear("Ти вмієш знаходити речі?")["status"], "answer")
        self.assertEqual(session.hear("Ти можеш брати?")["status"], "unverified")
        self.assertEqual(session.hear("Можеш знайти парасолю?")["status"], "ask")
        self.assertEqual(session.hear("На ґанку.")["status"], "answer")
        self.assertEqual(session.hear("Знаєш, де лежить парасоля?")["values"], ("ґанок",))


class Assessment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = Course(talk=None)

    def setUp(self):
        self.s = PlaySession(self.course)

    def test_only_the_addressee_can_answer_for_itself(self):
        for subject in ("Мавка", "Mavka"):
            self.assertIn("до трьох", self.s.hear(f"Чи вміє {subject} рахувати?")["text"])
            self.assertIn("до трьох", self.s.hear(f"До скількох рахує {subject}?")["text"])
        for question in ("Я можу взяти ключ?", "Чи може Оксана взяти ключ?", "Чи вміє він рахувати?",
                         "«Ти можеш взяти ключ?»", "Ти можеш не взяти ключ?"):
            self.assertIsNone(self.course.intro.questions.read(question))

    def test_statement_or_number_in_the_question_cannot_teach_a_level(self):
        before = self.s.hear("До скількох ти вмієш лічити?")
        self.s.hear("Тепер ти вмієш рахувати до ста.")
        for question in ("Умієш лічити до чотирьох?", "Ти можеш рахувати до 10?", "Ти вмієш множити?"):
            self.assertEqual(self.s.hear(question)["status"], "unverified")
        self.assertEqual(self.s.hear("Чи можеш ти лічити до 2?")["status"], "answer")
        self.assertEqual(self.s.hear("До скількох ти вмієш лічити?"), before)
        why = self.s.hear("Чому?")
        self.assertNotIn("автор", why["text"])
        self.assertEqual(why["observed"]["skills"], before["observed"]["skills"])

    def test_a_question_never_executes_even_after_restoring_a_missing_value(self):
        s = self.s
        self.assertEqual(s.ask("Чи можеш ти взяти каштан?")["status"], "ask")
        self.assertEqual(s.hear("Чому?")["by"], ())
        self.assertIn("Де каштан?", s.hear("Як ти можеш дізнатися?")["text"])
        self.assertIn("Де каштан?", s.hear("Як дізнаєшся?")["text"])
        restored = s.fresh().restore(json.loads(json.dumps(s.state())))
        for chat, line in ((s, "На столі."), (restored, "Каштан на столі.")):
            result = chat.hear(line)
            self.assertEqual((result["status"], result["by"]), ("ready", (1,)))
            self.assertEqual(chat.hear("Чому?")["evidence"], result["evidence"])
            self.assertEqual(chat.holds("каштан", "at"), "стіл")
            self.assertEqual(len(chat.game.context.scene.history), 2)
            self.assertEqual(chat.hear("Візьми каштан.")["status"], "done")

    def test_multiple_missing_inputs_then_a_change_of_turn(self):
        s = self.s
        goal = "Можеш покотити м’яч Марині?"
        self.assertIn("Де м'яч?", s.hear(goal)["text"])
        self.assertIn("Чия черга?", s.hear("У тебе.")["text"])
        self.assertEqual(s.hear("Твоя.")["status"], "ready")
        self.assertEqual(s.holds("м'яч", "at"), "@self")
        s.hear("Моя черга.")
        self.assertEqual(s.hear(goal)["status"], "blocked")
        self.assertEqual(s.hear("Чому?")["by"], (3,))

    def test_method_reopens_only_the_current_gap_and_never_an_instruction(self):
        for question in ("Де олівець?", "Візьми олівець."):
            with self.subTest(question=question):
                s = self.s.fresh()
                s.hear("Де шпилька?")
                s.hear(question)
                self.assertIn("Де олівець?", s.hear("Як дізнаєшся?")["text"])
                restored = s.fresh().restore(s.state())
                self.assertEqual(restored.hear("На лаві.")["text"], "На лаві.")
                self.assertEqual(restored.holds("олівець", "at"), "лава")
                self.assertIsNone(restored.holds("шпилька", "at"))
                self.assertEqual(restored.hear("Де олівець?")["text"], "На лаві.")
                restored.hear("Як ти можеш дізнатися?")
                self.assertFalse(restored.game.context.pending)

    def test_a_preview_changes_the_referent_without_moving_anything(self):
        for question in ("Можеш взяти олівець?", "Знаєш, де олівець?"):
            s = self.s.fresh()
            s.hear("Олівець на столі.")
            s.hear("Ключ у шафі.")
            before = s.game.context.scene.copy()
            s.ask(question)
            s.ask("Чому?")
            s = s.fresh().restore(s.state())
            self.assertEqual(s.game.context.scene, before)
            self.assertEqual(s.hear("Візьми його.")["status"], "done")
            self.assertEqual(s.holds("олівець", "at"), "@self")
            self.assertEqual(s.holds("ключ", "at"), "шафа")

        self.s.hear("У тебе каштан.")
        self.assertEqual(self.s.ask("Можеш покласти каштан у пакет?")["status"], "ready")
        self.assertEqual(self.s.hear("Візьми його.")["status"], "clarify")
        self.assertEqual(self.s.holds("каштан", "at"), "@self")

    def test_distinct_tasks_and_names_do_not_inherit_a_missing_value(self):
        s = self.s
        s.hear("Можеш взяти олівець?")
        s.hear("Чи знаєш, де кубик?")
        self.assertEqual(s.hear("На лаві.")["text"], "На лаві.")
        self.assertIsNone(s.holds("олівець", "at"))
        self.assertEqual(s.hear("Чи можеш повторити за Оксаною?")["status"], "ask")
        self.assertEqual(s.hear("Марія спить.")["status"], "noted")
        self.assertIsNone(s.holds("@self", "doing"))
        self.assertEqual(s.hear("Чи можеш повторити за Оксаною?")["status"], "ask")
        self.assertEqual(s.hear("Оксана малює.")["status"], "ready")
        self.assertIsNone(s.holds("@self", "doing"))

    def test_a_prompt_preserves_the_question_and_checks_the_kind_of_answer(self):
        s = self.s
        self.assertIn("У кого яблуко?", s.ask("Чи знаєш, у кого яблуко?")["text"])
        self.assertIn("У кого яблуко?", s.hear("Чому?")["text"])
        self.assertEqual(s.hear("На столі.")["status"], "mismatch")
        self.assertEqual(s.hear("Де яблуко?")["text"], "На столі.")
        self.assertEqual(s.hear("Ти знаєш, де ключ і парасоля?")["status"], "unread")
        self.assertFalse(s.game.context.pending)

    def test_the_answer_to_a_prompt_retains_the_original_description(self):
        for obj, short in (("синю чашку", "чашку"), ("жовтий олівець", "олівець"), ("білого кота", "кота")):
            with self.subTest(obj=obj):
                s = self.s.fresh()
                self.assertEqual(s.ask(f"Можеш взяти {obj}?")["status"], "ask")
                self.assertEqual(s.hear("На столі.")["text"], f"Так, я можу взяти {obj}.")
                replay = s.fresh().restore(s.state())
                self.assertEqual(replay.hear(f"Візьми {short}.")["text"], f"Взяла {obj}.")

    def test_a_prerequisite_plan_is_not_a_completed_step(self):
        s = self.s
        s.hear("Перо на полиці.")
        before = s.game.context.scene.copy()
        plan = s.ask("Ти можеш покласти перо в коробку?")
        self.assertEqual(plan["status"], "plans")
        self.assertEqual(plan["by"], (1,))
        self.assertEqual([step[0] for step in plan["values"][0]], ["take", "place"])
        self.assertEqual(s.game.context.scene, before)
        limited = self.s.fresh().restore(s.state())
        limited.game.limit = len(before.history) + 1
        self.assertEqual(limited.ask("Можеш покласти перо в коробку?")["status"], "blocked")
        self.assertEqual(limited.game.context.scene, before)
        s.hear("Не бери перо.")
        before = s.game.context.scene.copy()
        self.assertEqual(s.ask("Ти можеш взяти перо?")["status"], "blocked")
        self.assertIn("Не бери перо", s.hear("Чому?")["text"])
        self.assertEqual(s.game.context.scene, before)

    def test_the_assessment_agrees_with_execution_on_an_independent_copy(self):
        actions = (("взяти {}", "Візьми {}."), ("дати {} Тарасові", "Дай {} Тарасові."),
                   ("віддати {} Олені", "Віддай {} Олені."), ("покласти {} в кишеню", "Поклади {} в кишеню."),
                   ("покласти {} на стіл", "Поклади {} на стіл."), ("покотити {} Олені", "Покоти {} Олені."))
        questions = ("Зможеш {}?", "Чи може Мавка {}?", "Чи умієш ти {}?", "Мавко, ти можеш {}?", "{} ти можеш?")
        objects = (("помаранч", "помаранч"), ("літак", "літак"), ("зерно", "зерно"),
                   ("монета", "монету"), ("сувенір", "сувенір"), ("лопатка", "лопатку"))
        setups = ((), ("{0} на стільці.",), ("У тебе {0}.",), ("{0} на стільці.", "Не бери {1}."),
                  ("У тебе {0}.", "Моя черга."), ("У тебе {0}.", "Твоя черга."))
        for (subject, obj), setup in product(objects, setups):
            base = self.s.fresh()
            for statement in setup:
                self.assertEqual(base.hear(statement.format(subject, obj).capitalize())["status"], "noted")
            before = base.game.context.scene.copy()
            for verb, command in actions:
                actual = base.fresh().restore(base.state()).hear(command.format(obj))
                for form in questions:
                    text = form.format(verb.format(obj))
                    with self.subTest(history=base.state(), text=text):
                        trial = base.fresh().restore(base.state())
                        reply = trial.ask(text[:1].upper() + text[1:])
                        self.assertEqual(trial.game.context.scene, before)
                        self.assertEqual(trial.fresh().restore(trial.state()).game.context.scene, before)
                        self.assertTrue(all(0 <= i < len(before.history) for i in reply["by"]))
                        self.assertIn(reply["status"], {"ready", "ask", "plans", "blocked"})
                        self.assertEqual(reply["status"] == "ready", actual["status"] == "done")
                        if reply["status"] == "ready":
                            self.assertEqual(reply["values"], actual["values"])
                        if reply["status"] == "plans":
                            self.assertTrue(reply["values"])
                            for path in reply["values"]:
                                run = base.game.fork().play([("do", *step) for step in path])
                                self.assertEqual(run.status, "done")
                        if reply["status"] == "ask":
                            self.assertTrue(trial.game.context.pending)


@unittest.skipUnless(Path("data/kb/compose.npz").is_file(), "needs the fitted Ukrainian store")
class Conversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hub = hear.hub("data/kb", "data/tok.json", memory=":memory:")
        cls.addClassCleanup(cls.hub.close)

    def test_private_and_public_readings_do_not_supply_scene_facts(self):
        h, u = self.hub, self.id()
        journal = h.knowledge(u)
        self.assertIn("до трьох", h.ask(u, "Що ти вмієш?")["text"])
        self.assertEqual(h.state(u), [])
        h.hear(u, "Мій ключ у шафі.")
        private = h.state(u)
        self.assertEqual(h.ask(u, "Чи можеш взяти ключ?")["status"], "ask")
        self.assertEqual(h.hear(u, "На столі.")["status"], "ready")
        self.assertEqual(h.state(u)["chat"], private)
        self.assertEqual(h.knowledge(u), journal)
        self.assertEqual(h.hear(u, "Де мій ключ?")["key"], "У шафі")
        self.assertEqual(h.ask(u, "Ти можеш назвати столицю Франції?")["key"], "Париж")
        self.assertNotEqual((h.hear(u, "Чи знаєш, де Львів?") or {}).get("from"), "play")

    def test_an_incomplete_task_cannot_authorize_a_move_or_a_public_guess(self):
        h, u = self.hub, self.id()
        journal = h.knowledge(u)
        for q in ("Чи могла б ти знайти рукавицю?", "Чи може Андрій взяти значок?",
                  "Ти можеш не брати перо?"):
            for send in (h.ask, h.hear):
                with self.subTest(q=q, method=send.__name__):
                    r = send(u, q)
                    self.assertEqual(r["status"], "unread")
                    self.assertFalse(r.get("key") or r.get("by"))
                    self.assertEqual(h.state(u), [])
                    self.assertEqual(h.knowledge(u), journal)
        self.assertEqual(h.hear(u, "Ти можеш знайти столицю Франції?")["key"], "Париж")

    def test_a_connected_description_is_available_without_changing_the_private_location(self):
        h, u = self.hub, self.id()
        h.hear(u, "Жовта чашка на полиці.")
        h.hear(u, "Синя чашка на столі.")
        chat = h.state(u)["chat"]
        self.assertEqual(h.hear(u, "Можеш взяти чашку?")["status"], "clarify")
        r = h.ask(u, "Ти можеш взяти синю чашку?")
        self.assertEqual((r["status"], r["by"]), ("ready", (2,)))
        self.assertEqual(h.hear(u, "Чому?")["evidence"], r["evidence"])
        self.assertEqual(h.hear(u, "Де синя чашка?")["text"], "На столі.")
        self.assertEqual(h.state(u)["chat"], chat)

    def test_a_method_can_continue_an_unanswered_scene_query_after_replay(self):
        h, u = self.hub, self.id()
        h.hear(u, "У тебе дзвіночок.")
        self.assertEqual(h.hear(u, "Де медаль?")["status"], "missing")
        h.restore(u, h.state(u))
        self.assertIn("Де медаль?", h.ask(u, "Як ти можеш дізнатися?")["text"])
        h.restore(u, h.state(u))
        self.assertEqual(h.hear(u, "На столі.")["by"], (2,))
        self.assertEqual(h.ask(u, "Де медаль?")["text"], "На столі.")
        self.assertEqual(h.state(u)["chat"], [])

    def test_pending_slots_and_evidence_are_scoped_and_replay_safe(self):
        h = self.hub
        cases = list(zip(product((123, "123"), (1, "1")),
                         ("На столі.", "У сумці.", "На полиці.", "У шухляді."), strict=True))
        def run(case):
            (u, sid), reply = case
            r = h.ask(u, "Ти можеш взяти ключ?", session_id=sid)
            self.assertEqual(r["status"], "ask")
            state = json.loads(json.dumps(h.state(u, session_id=sid)))
            h.forget(u, session_id=sid)
            h.restore(u, state, session_id=sid)
            self.assertEqual(h.hear(u, reply, session_id=sid)["status"], "ready")
            state = h.state(u, session_id=sid)
            h.restore(u, state, session_id=sid)
            self.assertEqual(h.hear(u, "Чому?", session_id=sid)["by"], (1,))
        with ThreadPoolExecutor(len(cases)) as pool:
            list(pool.map(run, cases))
        for (u, sid), reply in cases:
            self.assertEqual(h.ask(u, "Де ключ?", session_id=sid)["text"], reply)
            self.assertEqual(h.state(u, session_id=sid)["state"]["chat"], [])
        self.assertEqual(h.ask(123, "Ти можеш взяти ключ?")["status"], "ask")


if __name__ == "__main__":
    unittest.main()
