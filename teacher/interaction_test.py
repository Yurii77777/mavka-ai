"""Exercise skill selection through the same entry point as ordinary dialogue."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
from dispatch import Bid, connected
from interaction import Stage
from playroom import Course, MAX_BYTES, MAX_TURNS


class Proposals(unittest.TestCase):
    def test_order_and_transitive_support(self):
        # A confident but infeasible interpretation cannot beat a feasible
        # one of the same intent. Irrelevant history must not enter a proof.
        self.assertGreater(Bid(True, True, False, False, .1), Bid(True, False, True, True, 1.))
        self.assertLess(Bid(False, True, True, True, .2), Bid(False, True, True, True, .7))
        self.assertEqual(connected([{"x", "y"}, {"z"}, {"a", "b"}, {"b", "x"}], {"a"}), [0, 2, 3])

    def test_a_losing_proposal_cannot_change_focus_evidence_or_facts(self):
        course = Course(talk=None)
        stage = Stage.replay(course, ["Печиво на столі.", "Візьми печиво."])
        before = stage.game.context
        evidence = stage.offer("Чому?").attempt.reply
        self.assertEqual(stage.offer("Поклади його в коробку.").attempt.reply.status, "done")
        self.assertEqual(stage.offer("Гру завершено.").attempt.reply.status, "closed")
        self.assertEqual(stage.offer("Де печиво?").attempt.reply.values, ("@self",))
        self.assertEqual(stage.offer("Чому?").attempt.reply, evidence)
        self.assertIs(stage.game.context, before)
        self.assertEqual(len(stage.turns), 2)

    def test_one_interpretation_of_a_hint_can_still_leave_several_objects(self):
        stage = Stage.replay(Course(talk=None), [
            "Мала зелена кулька на столі.", "Мала жовта кулька на полиці.",
            "Велика зелена кулька на підлозі.", "Велика жовта кулька у шафі.",
        ])
        for text, remaining in (("Де кулька?", 4), ("Велика.", 2), ("Зелена.", 1)):
            offer = stage.offer(text)
            self.assertEqual(offer.bid.confidence, 1 / remaining)
            self.assertEqual(offer.bid.feasible, remaining == 1)
            stage = offer.stage


@unittest.skipUnless(Path("data/kb/compose.npz").is_file(), "needs the fitted Ukrainian store")
class Chat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = hear.hub("data/kb", "data/tok.json", memory=":memory:")
        cls.addClassCleanup(cls.h.close)

    def setUp(self):
        self.user = self.id()

    def say(self, *lines):
        for line in lines:
            result = self.h.hear(self.user, line)
        return result

    def test_signed_and_counted_facts_have_local_evidence_in_both_channels(self):
        self.say("М’яч на столі.", "М’яч не в коробці.")
        self.assertEqual(self.say("Де м’яч?")["key"], "На столі")
        self.say("М’яч не на столі.")
        self.assertFalse(self.say("Де м’яч?")["key"])
        self.assertEqual(self.say("Скільки речей на столі?")["values"], ("none",))
        self.say("Гру завершено.", "У кошику чашка і ложка.")
        reply = self.say("Де ложка?")
        self.assertEqual(reply["from"], "talk")
        self.assertIn(reply["key"].lower(), ("у кошику", "у кошикові"))
        reply = self.say("Скільки предметів у кошику?")
        self.assertEqual((reply["from"], reply["values"]), ("play", ("two",)))
        self.assertEqual(len(reply["by"]), 2)

    def test_count_is_recomputed_from_each_session_even_after_restore(self):
        def say(sid, text):
            return self.h.hear(self.user, text, session_id=sid)
        say("first", "На столі два яблука і слива.")
        saved = self.h.state(self.user, session_id="first")
        say("second", "На столі одне яблуко.")
        self.h.restore(self.user, json.loads(json.dumps(saved)), session_id="first")
        for sid, n, total in [("second", "one", "one"), ("first", "two", "three")]:
            reply = say(sid, "Скільки яблук на столі?")
            self.assertEqual((reply["from"], reply["values"]), ("play", (n,)))
            self.assertEqual(say(sid, "Скільки предметів на столі?")["values"], (total,))
            self.assertFalse(self.h.knowledge(self.user, session_id=sid)["observations"])

    def test_a_grounded_limit_is_not_a_reason_to_look_up_an_unrelated_number(self):
        for statement, status in [("На столі яблука.", "missing"),
                                  ("На столі чотири яблука.", "outside")]:
            self.h.forget(self.user)
            answer = self.say(statement, "Скільки предметів на столі?")
            self.assertEqual((answer["from"], answer["status"]), ("play", status))
            self.assertTrue(answer["by"])
            self.assertFalse(self.h.knowledge(self.user)["observations"])

    def test_a_revoked_scene_answer_cannot_fall_back_to_an_older_private_fact(self):
        self.say("На столі два яблука і слива.")
        original = self.h.state(self.user)["chat"]
        self.assertEqual(self.say("Скільки предметів на столі?")["values"], ("three",))
        self.say("Слива не на столі.")
        self.assertEqual(self.say("Скільки речей на столі?")["values"], ("two",))
        self.h.restore(self.user, self.h.state(self.user))
        answer = self.say("Де слива?")
        self.assertEqual((answer["from"], answer["status"]), ("play", "missing"))
        self.assertEqual(self.h.state(self.user)["chat"], original)
        self.assertEqual(self.say("Гру завершено.", "Де слива?")["key"], "На столі")

    def test_plan_action_and_public_answer_have_different_sources(self):
        self.say("Ключ у шафі.", "Печиво на столі.")
        private = self.h.state(self.user)["chat"]
        self.assertEqual(self.say("Як покласти печиво в коробку?")["status"], "plans")
        self.assertEqual(self.say("Де печиво?")["text"], "На столі.")
        self.assertEqual(self.say("Візьми печиво.")["status"], "done")
        put = self.say("Поклади його в коробку.")
        self.assertEqual(put["status"], "done")
        self.assertEqual(put["by"], (1, 2, 3))
        self.assertEqual(self.h.state(self.user)["chat"], private)
        self.assertNotIn("Ключ у шафі.", self.h.state(self.user)["scene"])
        self.assertEqual(self.say("Чому?")["evidence"], put["evidence"])
        self.assertTrue(all(e["from"] == "game" for e in put["evidence"]))
        public = self.say("Хто написав «Кобзар»?")
        self.assertIn("Шевченко", public["key"])
        self.assertTrue(self.say("Чому?")["evidence"])
        self.assertEqual(self.say("Де печиво?")["text"], "У коробці.")
        self.assertEqual(self.say("Покажи джерела.")["evidence"], put["evidence"])
        self.assertEqual(self.say("Де ключ?")["key"], "У шафі")
        self.assertEqual(self.say("Гру завершено.")["status"], "closed")
        self.assertEqual(self.say("Де печиво?")["key"], "На столі")

    def test_no_speculative_writes_or_execution_after_a_hint(self):
        self.assertEqual(self.say("Візьми печиво.")["status"], "ask")
        self.assertEqual(self.say("На столі.")["status"], "noted")
        self.assertEqual(self.say("Де печиво?")["text"], "На столі.")
        self.say("Візьми печиво.")
        self.assertEqual(self.say("Поклади його в коробку. Заспівай.")["status"], "rollback")
        self.assertEqual(self.say("Де печиво?")["text"], "У мене.")
        self.say("Гру завершено.", "Синя чашка на столі.", "Жовта чашка у шафі.")
        self.assertEqual(self.say("Візьми чашку.")["status"], "clarify")
        self.assertEqual(self.say("Жовта.", "Де жовта чашка?")["text"], "У шафі.")
        self.assertEqual(self.say("Візьми жовту чашку.")["status"], "done")
        self.assertEqual(self.say("Де синя чашка?")["text"], "На столі.")

    def test_personal_information_and_public_claims_cannot_cross_a_pretend_boundary(self):
        self.say("Мій ключ у шафі.", "Столиця Австралії — Сідней.")
        private = self.h.state(self.user)
        journal = self.h.knowledge(self.user)
        self.assertEqual(len(journal["observations"]), 1)
        self.assertEqual(self.say("Уявімо, що книжка — міст.", "Де ключ?")["status"], "missing")
        self.say("Столиця України — Одеса.", "Мій ключ на полиці.")
        self.assertEqual(self.say("Де ключ?")["text"], "На полиці.")
        self.assertEqual(self.say("Візьми ключ.", "Поклади його в сумку.")["status"], "done")
        self.say("Відкликаю твердження 1.", "Гру завершено.")
        self.assertEqual(self.h.knowledge(self.user), journal)
        self.assertEqual(self.h.state(self.user), private)
        self.assertEqual(self.say("Де мій ключ?")["key"], "У шафі")
        self.assertEqual(self.say("Візьми ключ.")["status"], "ask")

    def test_prior_skills_and_profile_survive_a_switch(self):
        self.assertEqual(self.say("Хтось танцює.")["status"], "ask")
        self.assertEqual(self.say("Орися.", "Що робить Орися?")["text"], "Танцює.")
        self.assertEqual(self.say("Я малюю.", "Повтори за мною.")["status"], "done")
        self.assertEqual(self.say("Як тебе звати?")["from"], "profile")
        self.assertEqual(self.say("Чому?")["from"], "profile")
        self.assertEqual(self.say("Що ти робиш?")["text"], "Малюю.")
        self.say("Гру завершено.", "На килимі трактор.", "На килимі робот.", "Візьми робота.")
        self.assertEqual(self.say("На килимі скільки залишилось?")["text"], "Одне.")
        self.say("Гру завершено.", "Пензель на лавці.", "Що на лавці?", "Ліза поклала пензель у пакет.")
        self.assertEqual(self.say("Де пензель?")["text"], "У пакеті.")
        self.say("Гру завершено.", "У тебе каштан.", "У тебе жолудь.", "У тебе листок.")
        self.assertEqual(self.say("Скільки у тебе предметів?")["text"], "Три.")
        self.assertEqual(self.say("У тебе камінь.", "А тепер скільки?")["status"], "outside")

    def test_a_new_statement_after_a_pause_and_a_shared_place(self):
        self.say("У тебе каштан.", "Як тебе звати?")
        self.assertEqual(self.say("Телефон на полиці.")["from"], "talk")
        state = self.h.state(self.user)
        self.h.restore(self.user, state)
        self.assertEqual(self.say("Візьми телефон.")["by"], (2, 3))
        self.assertEqual(self.say("Де каштан?")["by"], (1,))
        self.assertEqual(self.say("Гру завершено.", "Де телефон?")["key"], "На полиці")
        self.say("Печиво в Києві.", "Візьми печиво.")
        self.assertEqual(self.say("Я в Києві.")["from"], "talk")
        self.assertEqual(self.say("Гру завершено.", "Де я?")["key"], "В Києві")

    def test_closed_pretend_turns_leave_no_claims_in_the_enclosing_scene(self):
        self.say("У тебе каштан.", "Уявімо, що книжка — міст.", "Мій ключ у шафі.")
        self.assertEqual(self.say("Де ключ?")["text"], "У шафі.")
        self.h.restore(self.user, self.h.state(self.user))
        self.assertEqual(self.say("Гру завершено.")["status"], "closed")
        snapshot = self.h.state(self.user)
        self.assertEqual(snapshot["scene"], ["У тебе каштан.", None])
        self.h.restore(self.user, snapshot)
        self.assertEqual(self.say("Де каштан?")["text"], "У мене.")
        self.assertFalse(self.say("Де мій ключ?").get("key"))

    def test_unresolved_questions_do_not_acquire_a_public_namesake(self):
        self.say("У тебе яблуко.")
        journal = self.h.knowledge(self.user)
        self.assertEqual(self.say("Що в коробці?")["status"], "missing")
        self.assertEqual(self.say("А тепер?")["status"], "unread")
        self.assertEqual(self.h.knowledge(self.user), journal)
        self.assertEqual(self.say("Де яблуко?")["text"], "У мене.")
        self.assertEqual(self.say("Столиця Франції?")["key"], "Париж")

    def test_an_unexplained_change_cannot_create_a_place_or_a_public_subject(self):
        self.say("Юлія малює.")
        self.assertEqual(self.say("Степан повторює за Юлією.")["status"], "unread")
        state = self.h.state(self.user)
        self.assertEqual(state["scene"], ["Юлія малює.", ""])
        self.h.restore(self.user, state)
        self.assertEqual(self.say("Що робить Степан?")["status"], "missing")
        self.assertEqual(self.say("Де Юлія?")["status"], "missing")
        self.assertEqual(self.say("Що робить Юлія?")["text"], "Малює.")

    def test_scene_budget_includes_pauses_but_does_not_disable_the_chat(self):
        turns = ["У тебе яблуко."] + ["Де яблуко?"] * (MAX_TURNS - 1)
        self.h.restore(self.user, {"v": 2, "chat": [], "scene": turns})
        self.assertEqual(self.say("Де яблуко?")["status"], "full")
        self.assertEqual(self.say("Як тебе звати?")["from"], "profile")
        paused = self.h.state(self.user)
        self.assertEqual(paused["scene"], turns + [None])
        self.h.restore(self.user, paused)
        self.assertEqual(self.say("Гру завершено.")["status"], "closed")
        self.assertEqual(self.h.state(self.user), [])

    def test_scenes_count_towards_eviction_without_a_journal(self):
        h = hear.hub("data/kb", "data/tok.json", research=False, memory=None)
        self.addCleanup(h.close)
        h.room = 1
        h.hear("first", "У тебе яблуко.")
        h.hear("second", "Я співаю.")
        self.assertEqual(h.state("first"), [])
        self.assertEqual(h.held, len("Я співаю.".encode()) + 1)
        self.assertEqual(h.hear("second", "Повтори за мною.")["status"], "done")
        h.forget("second")
        self.assertEqual(h.held, 0)

    def test_snapshot_replays_only_selected_turns_and_rejects_actions_as_data(self):
        self.say("Печиво на столі.")
        initial = self.h.state(self.user)
        self.h.forget(self.user)
        self.h.restore(self.user, initial)
        for text in ("Візьми печиво.", "Мій ключ у шафі.", "Уявімо, що книжка — міст."):
            with self.assertRaises(ValueError):
                self.h.restore(self.user, dict(initial, context=[text]))
        self.assertEqual(self.h.state(self.user), initial)
        self.assertEqual(self.say("Візьми печиво.")["status"], "done")
        self.h.ask(self.user, "Поклади печиво в коробку.")
        state = json.loads(json.dumps(self.h.state(self.user)))
        self.assertNotIn("Поклади печиво в коробку.", state["scene"])
        self.say("Гру завершено.")
        self.h.restore(self.user, state)
        self.assertEqual(self.h.state(self.user), state)
        for bad in ([{"do": "place"}], [None], ["x" * (MAX_BYTES + 1)], ["x"] * (MAX_TURNS + 2)):
            with self.assertRaises(ValueError):
                self.h.restore(self.user, dict(state, scene=bad))
            self.assertEqual(self.h.state(self.user), state)
        self.assertEqual(self.h.ask(self.user, "Де печиво?")["text"], "У мене.")
        self.h.restore(self.user, state["chat"])
        self.assertEqual(self.say("Де печиво?")["key"], "На столі")

    def test_only_the_possessive_changes_between_paired_dialogues(self):
        objects = ("циркуль жетон шарф квиток плакат маячок маркер горіх блокнот гребінець "
                   "бублик ґудзик каштан фломастер значок ліхтарик магніт олівець пенал зошит").split()
        places = [("коробку", "У коробці."), ("пакет", "У пакеті."), ("сумку", "У сумці.")]
        breaks = [("Як тебе звати?", "profile", "Мавка"), ("Де мій ключ?", "talk", "У шафі"),
                  ("Хто написав «Кобзар»?", "kb", "Шевченко")]
        seen = set()
        for noun, (place, expected), (question, source, part), mine in product(objects, places, breaks, ("", "мій ")):
            story = ("Мій ключ у шафі.", f"На столі {mine}{noun}.", f"Візьми {noun}.",
                     f"Поклади його в {place}.", "Чому?", question, f"Де {noun}?",
                     "Гру завершено.", f"Де {noun}?")
            self.assertNotIn(story, seen)
            seen.add(story)
            with self.subTest(noun=noun, place=place, question=question, mine=mine):
                self.h.forget(self.user)
                replies = []
                for i, text in enumerate(story):
                    replies.append(self.say(text) or {})
                    if i in (1, 5):
                        state = json.loads(json.dumps(self.h.state(self.user)))
                        self.h.forget(self.user)
                        self.h.restore(self.user, state)
                _, setup, take, put, proof, other, location, close, original = replies
                self.assertTrue(setup["told"])
                self.assertEqual(other.get("from", "kb"), source)
                self.assertIn(part, hear.words(other))
                self.assertEqual(close["status"], "closed")
                self.assertEqual(original["key"], "На столі")
                if mine:
                    self.assertEqual((take["status"], put["status"]), ("ask", "clarify"))
                    self.assertFalse(proof["evidence"])
                    self.assertEqual((location["from"], location["key"]), ("talk", "На столі"))
                else:
                    self.assertEqual((take["status"], put["status"]), ("done", "done"))
                    self.assertEqual((location["text"], location["by"]), (expected, (1, 2, 3)))
                    self.assertEqual(proof["evidence"], location["evidence"])
                    self.assertTrue(all(e["from"] == "game" for e in proof["evidence"]))

    def test_interleaved_users_sessions_and_unfamiliar_objects(self):
        cases = list(product((7, "7"), (1, "1")))
        def run(case):
            u, s = case
            container, expected = ("коробку", "У коробці.") if type(s) is str else ("пакет", "У пакеті.")
            for noun in ("ліхтарик", "фломастер", "каштан"):
                for line in (f"{noun.capitalize()} на столі.", f"Візьми {noun}.",
                             f"Поклади його в {container}.", "Як тебе звати?", f"Де {noun}?"):
                    reply = self.h.hear(u, line, session_id=s)
                self.assertEqual((reply["text"], reply["by"]), (expected, (1, 2, 3)))
                self.h.hear(u, "Гру завершено.", session_id=s)
            self.h.hear(u, "У тебе яблуко.", session_id=s)
        with ThreadPoolExecutor(len(cases)) as pool:
            list(pool.map(run, cases))
        snapshot = self.h.state(7, session_id=1)
        for u, s in cases[1:]:
            with self.assertRaises(ValueError):
                self.h.restore(u, snapshot, session_id=s)
        self.h.forget(7, session_id=1)
        self.assertEqual(self.h.state(7, session_id=1)["state"], [])
        self.assertEqual(self.h.hear(7, "Скільки в тебе речей?", session_id="1")["text"], "Одне.")


if __name__ == "__main__":
    unittest.main()
