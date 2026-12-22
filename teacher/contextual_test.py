"""Execution, counterfactual supervision and session boundaries for short questions."""
from copy import deepcopy
from itertools import permutations, product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from playroom import Course, LESSONS, PlaySession, session
from alignment import Alignment
from contextual import BEFORE, NOW, Follow, Scope


class Contextual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = Course(talk=None)

    def setUp(self):
        self.s = PlaySession(self.course)

    def say(self, *turns):
        for text in turns:
            result = self.s.hear(text)
        return result

    def test_one_goal_new_state_different_proof(self):
        first = self.say("У тебе книжка.", "У тебе яблуко.", "Скільки в тебе речей?")
        target = self.s.game.context.previous
        self.assertEqual(target, ("count", "at", "?", "@self"))
        self.assertEqual((first["values"], first["by"]), (("two",), (1, 2)))
        self.assertEqual(self.s.game.context.scope.moment, NOW)
        self.say("Віддай книжку Софії.")
        live = self.s.game.context.scene.copy()
        for q in ("Скільки залишилося?", "А тепер скільки?", "Скільки в тебе залишилось речей?"):
            result = self.say(q)
            scope = self.s.game.context.scope
            self.assertEqual((scope.goal, scope.moment), (target, NOW))
            self.assertEqual((result["values"], result["by"]), (("one",), (1, 2, 3)))
        self.assertEqual(self.say("Скільки було?")["values"], ("two",))
        scope = self.s.game.context.scope
        self.assertEqual((scope.goal, scope.moment), (target, BEFORE))
        self.assertEqual(self.say("Чому?")["by"], (1, 2))
        self.assertEqual(live, self.s.game.context.scene)

    def test_only_the_unspoken_role_is_inherited(self):
        self.say("Петро малює.", "Петро хоче грушу.", "Що хоче Петро?")
        self.assertEqual(self.say("Що тепер робить?")["by"], (1,))
        self.say("Ганна співає.", "Марко співає.", "Хто співає?", "Марко читає.")
        self.assertEqual(self.say("А тепер скільки?")["values"], ("one",))
        self.assertEqual(self.s.game.context.previous, ("count", "doing", "?", "співати"))
        self.assertEqual(self.say("Скільки було?")["by"], (3, 4))

    def test_only_the_latest_change_survives_an_interruption(self):
        self.say("Кулька у шафі.", "Мама поклала кульку на стіл.", "Де була кулька?")
        self.assertEqual(self.say("А як згодом?")["status"], "unread")
        self.assertEqual(self.say("Де була?")["status"], "clarify")
        self.assertEqual(self.say("Де була кулька?")["by"], (1,))
        self.say("Мама поклала кульку у сумку.")
        self.assertEqual(self.say("Де була?")["values"], ("стіл",))
        self.assertEqual(self.say("Де тепер?")["by"], (3,))

    def test_time_survives_an_ambiguous_pronoun(self):
        self.say("У шафі ложка.", "У тебе ручка.", "Мама поклала ручку у шафу.", "Що у шафі?")
        self.assertEqual(self.say("Де була вона?")["status"], "clarify")
        self.assertEqual(self.say("Ручка.")["by"], (2,))
        self.assertEqual(self.say("Де зараз?")["by"], (3,))

    def test_previous_scene_cannot_escape_an_imagined_game(self):
        self.say("Книжка на столі.", "Уявімо, що книжка — міст.", "Книжка на полиці.", "Книжка у шафі.")
        self.assertEqual(self.say("Де була книжка?")["by"], (3,))
        self.assertEqual(self.say("Гру завершено.")["status"], "closed")
        self.assertEqual(self.say("Де була книжка?")["status"], "missing")
        self.assertEqual(self.say("Де книжка?")["by"], (1,))

    def test_new_symbols_transfer_time_and_side_independently(self):
        def words(*keys):
            return tuple(((k, 0, 0),) for k in keys)

        # The first operation teaches two edits. Use them on a different
        # operation, relation and participants, without a prior question.
        goal = (101, 201, "?", 1)
        parser = Alignment([(words(11, 1), goal), (words(12, 2), (102, 202, "?", 2))])
        observed = (((201, 3, 1),), ((201, 3, 4),))
        outcomes = ((3,), ())

        def train(sides, results):
            episodes = [(0, words(11, cue), goal, sides, results, results[t])
                        for t, cue in enumerate((91, 92))]
            return Follow(parser, {101, 102}, episodes)

        reader = train(observed, outcomes)
        reverse = train(observed[::-1], outcomes[::-1])
        scope = Scope(sides=(((202, 5, 6),), ((202, 5, 7),)))
        for cue, t in ((91, BEFORE), (92, NOW)):
            self.assertEqual(reader.read(words(cue, 12), scope), (((102, 202, "?", 6),), t))
            self.assertEqual(reverse.read(words(cue, 12), scope), (((102, 202, "?", 7),), t))
        # A new explicit participant overrides the omitted role. An extra
        # token that cannot bind to any remaining position blocks the read.
        self.assertEqual(reader.read(words(12, 91, 98), scope), (((102, 202, "?", 98),), BEFORE))
        self.assertIsNone(reader.read(words(12, 91, 98, 99), scope))
        self.assertEqual(reader.read(words(12, 91, 92), scope), ((), None))

    def test_transfer_matrix(self):
        people = [("тебе", "тобі", "Дай", "@self"), ("мене", "мені", "Я дав", "@player"),
                  ("Тараса", "Тарасові", "Тарас дав", "тарас"), ("Наталі", "Наталі", "Наталя дала", "наталя")]
        objects = ("ключ", "зошит", "олівець", "мак", "горіх", "яблуко")
        questions = ("А тепер скільки?", "Скільки залишилося?", "Скільки тепер?",
                     "А скільки зараз?", "Скільки тепер залишилось?")
        counts = ("none", "one", "two", "three")
        for giver, receiver in permutations(people, 2):
            for n, m, who in product(range(1, 4), range(1, 4), range(2)):
                focus = (giver, receiver)[who]
                scene = [f"У {giver[0]} {x}." for x in objects[:n]]
                scene.extend(f"У {receiver[0]} {x}." for x in objects[3:3+m])
                scene.append(f"Скільки в {focus[0]} речей?")
                scene.append(f"{giver[2]} ключ {receiver[1]}.")
                for q in (*questions, "Скільки було?"):
                    self.s = PlaySession(self.course)
                    self.say(*scene)
                    live = self.s.game.context.scene.copy()
                    reply = self.say(q)
                    moved = int(q in questions)
                    count = (n - moved, m + moved)[who]
                    ids = list(range(n + 1, n + m + 1)) if who else list(range(1, n + 1))
                    if moved:
                        ids.append(n + m + 1)
                        # Executing a command requires proof of possession.
                        if who and giver[-1] == "@self":
                            ids.insert(0, 1)
                    # Observations still support a refusal when the group
                    # exceeds the taught range. No number is asserted.
                    expected = (("answer", (counts[count],), tuple(ids)) if count < len(counts)
                                else ("outside", (), tuple(ids)))
                    self.assertEqual((reply["status"], reply["values"], reply["by"]), expected, (scene, q))
                    self.assertEqual(self.s.game.context.previous, ("count", "at", "?", focus[-1]))
                    self.assertEqual(live, self.s.game.context.scene)

    def test_changing_only_observations_reverses_the_time_on_another_operation(self):
        demos = json.loads((LESSONS / "follow.json").read_text(encoding="utf-8"))
        demo, = [d for d in demos if len(d["observations"]) == 2]
        flipped = deepcopy(demo)
        a, b = flipped["observations"]
        a[1], b[1] = b[1], a[1]
        same = deepcopy(demo)
        same["change"] = same["setup"][0]
        same["observations"][0][1] = same["observations"][1][1]

        def run(shots):
            self.s = PlaySession(Course(talk=None, demonstrations=shots))
            self.say("У тебе яблуко.", "У тебе ключ.", "Скільки в тебе речей?", "Дай ключ Богдану.")
            replies = [self.say(q) for q in ("А тепер скільки?", "Скільки було?")]
            return [(r["status"], r["values"], r["by"]) for r in replies]

        before = ("answer", ("two",), (1, 2))
        after = ("answer", ("one",), (1, 2, 3))
        self.assertEqual(run([demo]), [after, before])
        self.assertEqual(run([flipped]), [before, after])
        self.assertEqual(run([]), [("unread", (), ())] * 2)
        for shots in ([same], [demo] * 12 + [flipped]):
            self.assertEqual(run(shots), [("ambiguous", (), ())] * 2)

    def test_one_new_demonstration_transfers_from_a_train_to_fruit(self):
        trip = {"setup": ["Потяг у тунелі."], "question": "Де потяг?", "change": "Потяг на станції.",
                "observations": [["Де вранці?", ["тунель"]], ["А де ввечері?", ["станція"]]]}
        for demos in ([], [trip]):
            course = Course(talk=None, demonstrations=demos)
            for text, value in (("Скільки вранці?", "two"), ("А ввечері скільки?", "one"),
                                ("А що ввечері?", "слива")):
                self.s = PlaySession(course)
                self.say("У тебе слива.", "У тебе груша.", "Скільки у тебе речей?", "Дай грушу Орисі.")
                self.assertEqual(self.say(text)["values"], (value,) if demos else ())

    def test_unexplained_words_cannot_authorize_an_answer_or_a_write(self):
        self.assertEqual(self.say("А тепер скільки?")["status"], "clarify")
        self.say("У тебе яблуко.", "У тебе груша.", "Ключ у сумці.")
        before = self.s.game.context.scene.copy()
        for q in ("Скільки яблук зіпсувалося?", "Скільки зараз було?", "Візьми зараз ключ.",
                  "Скільки залишиться завтра?", "А тепер скільки коштує?"):
            self.say("Скільки в тебе речей?")
            self.assertNotIn(self.say(q)["status"], ("answer", "done", "noted"), q)
            self.assertEqual(self.s.game.context.scene, before)
        self.assertEqual(self.say("Віддай яблуко Софії. А тепер скільки?")["status"], "rollback")
        self.assertEqual(self.s.game.context.scene, before)

    def test_time_survives_clarification_and_replay_but_cannot_cross_sessions(self):
        hub = session.Hub(lambda: self.course, PlaySession)
        self.addCleanup(hub.close)
        for text in ("У тебе ключ.", "У Тараса годинник.", "Дай ключ Тарасові.", "Скільки було?"):
            r = hub.hear("user", text, session_id=1)
        self.assertEqual(r["status"], "clarify")
        state = hub.state("user", session_id=1)
        hub.forget("user", session_id=1)
        hub.restore("user", state, session_id=1)
        self.assertEqual(hub.hear("user", "А тепер скільки?", session_id=2)["status"], "clarify")
        self.assertEqual(hub.hear("user", "Тарас.", session_id=1)["by"], (2,))
        self.assertEqual(hub.hear("user", "А тепер скільки?", session_id=1)["by"], (1, 2, 3))
        hub.forget("user", session_id=1)
        self.assertEqual(hub.hear("user", "Скільки залишилося?", session_id=1)["status"], "clarify")


if __name__ == "__main__":
    unittest.main()
