"""Lasting memory of what one person told: the notebook itself, then the real Ukrainian game."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learner
import playroom
import remember
import sleep

DAY = 86400.
# The turns and the expected words are data: the test names no sentence itself.
T = json.loads((HERE / "trials" / "memory" / "turns.json").read_text(encoding="utf-8"))
POLICY = remember.Policy(span=DAY, gain=2., firm=.5)


class Clock:
    def __init__(self, now=1_800_000_000.):
        self.now = now

    def __call__(self):
        return self.now


class Notebook(unittest.TestCase):
    def setUp(self):
        self.book = remember.Notebook(":memory:", POLICY)
        self.addCleanup(self.book.close)
        self.memory = self.book.memory("a")

    def test_a_trace_weakens_with_time_and_is_never_deleted(self):
        self.memory.learn("kind", "x", "bird", "said", [], 0)
        trace, = self.memory.all()
        self.assertEqual(trace.strength(0), 1)
        self.assertAlmostEqual(trace.strength(DAY), .5)
        self.assertLess(trace.strength(30 * DAY), 1e-6)
        self.assertEqual(len(self.memory.all()), 1)

    def test_spaced_repetition_lengthens_memory_more_than_an_echo(self):
        self.memory.learn("kind", "x", "bird", "said", [], 0)
        self.assertEqual(self.memory.learn("kind", "x", "bird", "again", [], 0), "repeated")
        echo, = self.memory.all()
        self.assertEqual((echo.span, echo.told), (DAY, 2))
        self.memory.learn("kind", "x", "bird", "again", [], DAY)
        spaced, = self.memory.all()
        self.assertAlmostEqual(spaced.span, 2 * DAY)
        self.memory.recall(spaced, 3 * DAY)
        recalled, = self.memory.all()
        self.assertAlmostEqual(recalled.span, 2 * DAY * (1 + 2 * .5))
        self.assertEqual((recalled.told, recalled.recalled, recalled.said), (3, 1, "said"))

    def test_a_notebook_of_the_first_version_gains_the_count_of_confirmations(self):
        import sqlite3
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "old.sqlite"
        db = sqlite3.connect(path)
        db.executescript(remember.SCHEMA.replace(", confirmed integer not null default 0", "") +
                         f"pragma application_id={remember.APPLICATION}; pragma user_version=1;")
        db.execute("insert into trace(owner,relation,subject,value,said,mentions,first,last,span) "
                   "values(?,'kind','x','bird','said','[]',0,0,?)", (remember.owner("a"), DAY))
        db.commit()
        db.close()
        notebook = remember.Notebook(path, POLICY)
        self.addCleanup(notebook.close)
        memory = notebook.memory("a")
        trace, = memory.all()
        self.assertEqual(trace.confirmed, 0)
        memory.confirm(trace, DAY)
        trace, = memory.all()
        self.assertEqual((trace.confirmed, trace.told, trace.recalled), (1, 1, 0))
        self.assertAlmostEqual(trace.span, 2 * DAY)

    def test_a_construction_with_two_meanings_or_an_old_sentence_is_not_ready(self):
        import forms
        word = lambda key, pos: ((key, (pos, "nomn", ""), 0),)
        sentence = lambda a, b: (word(a, "NOUN"), (("x", ("PRCL", "", ""), 0),), word(b, "NOUN"))
        book = self.book.forms
        p, q, r = map(remember.owner, "pqr")
        for owner, (a, b) in zip((p, q), (("a", "b"), ("c", "d"))):
            self.assertTrue(book.vote(owner, forms.pair(sentence(a, b), ("fact", "kind", a, b)), 0))
        self.assertEqual(forms.pair(sentence("a", "a"), ("fact", "kind", "a", "a")), None)     # two places for one part
        self.assertEqual(forms.pair(sentence("a", "b"), ("fact", "kind", "a", "z")), None)     # a part is not said
        book.judge(2, [])
        self.assertEqual([(f["people"], f["fillings"], f["status"]) for f in book.all()], [(2, 2, "ready")])
        book.vote(r, forms.pair(sentence("a", "b"), ("fact", "quality", "a", "b")), 0)
        book.judge(2, [])
        self.assertEqual([f["status"] for f in book.all()], ["conflict", "conflict"])
        self.book.memory("r").forget()
        book.judge(2, [])
        self.assertEqual([f["status"] for f in book.all()], ["ready"])
        book.vote(p, forms.pair(sentence("e", "f"), ("fact", "kind", "e", "f")), 1)
        book.judge(2, [sentence("g", "h")])
        self.assertEqual([f["status"] for f in book.all()], ["overlaps"])

    def test_a_hub_lets_its_state_rest_once_when_nobody_talks(self):
        import threading
        import session
        rested, twice = threading.Event(), []
        class State:
            rests = .05
            def fresh(self): return self
            def rest(self): twice.append(1); rested.set()
            def hear(self, text): return text
        hub = session.Hub(lambda: None, lambda kb: State())
        self.addCleanup(hub.close)
        self.assertTrue(rested.wait(5))
        rested.clear()
        self.assertFalse(rested.wait(.3))                      # one rest for one quiet time
        self.assertEqual(hub.hear("a", "x"), "x")
        self.assertTrue(rested.wait(5))
        self.assertEqual(len(twice), 2)

    def test_a_correction_retires_the_old_value_and_keeps_its_history(self):
        self.memory.learn("kind", "x", "bird", "first", [], 0)
        self.assertEqual(self.memory.learn("kind", "x", "fish", "second", [], 5), "revised")
        self.assertEqual([t.value for t in self.memory.all()], ["fish"])
        self.assertTrue(self.memory.deny("kind", "x", "fish", 6))
        self.assertFalse(self.memory.deny("kind", "x", "fish", 7))
        self.assertEqual(self.memory.all(), [])
        self.assertTrue(self.memory.known("x"))
        self.assertEqual([(r["value"], r["reason"]) for r in self.memory.inspect(8)["retired"]],
                         [("bird", "revised"), ("fish", "denied")])

    def test_owners_are_separate_and_one_owner_can_be_forgotten(self):
        other = self.book.memory("b")
        self.memory.learn("kind", "x", "bird", "said", [], 0)
        other.learn("kind", "x", "fish", "said", [], 0)
        self.assertEqual(self.book.memory(("a", "second talk")).all(), self.memory.all())
        self.assertEqual([t.value for t in other.about(["x"])], ["fish"])
        self.memory.forget()
        self.assertEqual((self.memory.all(), self.memory.known("x")), ([], False))
        self.assertEqual(len(other.all()), 1)
        with self.assertRaises(TypeError):
            self.book.memory(1.5)

    def test_the_gap_is_the_property_most_often_known_elsewhere(self):
        self.assertEqual(remember.gap((), ("q", "k"), {}), "q")
        self.assertEqual(remember.gap((), ("q", "k"), {"k": 2, "q": 1}), "k")
        self.assertEqual(remember.gap({"k"}, ("q", "k"), {"k": 2}), "q")
        self.assertIsNone(remember.gap({"k", "q"}, ("q", "k"), {}))

    def test_rest_queues_one_question_and_keeps_a_verdict_beside_the_trace(self):
        self.memory.learn("kind", "x", "bird", "said", [], 0)
        report = remember.rest(self.memory, ("q", "k"), DAY, lambda t: "differs")
        self.assertEqual((report["questions"], report["weak"], report["verdicts"]), (1, 0, {"differs": 1}))
        self.assertEqual(self.memory.wondering(["x"]), ("x", "q"))
        self.assertEqual(remember.rest(self.memory, ("q", "k"), 2 * DAY)["questions"], 0)
        trace, = self.memory.all()
        self.assertEqual((trace.value, trace.checked), ("bird", "differs"))
        self.memory.asked("x", "q", DAY)
        self.assertIsNone(self.memory.wondering(["x"]))

    def test_a_saying_of_a_game_and_a_yes_to_her_proposal_are_no_voices(self):
        for user in ("a", "b"):
            memory = self.book.memory(user)
            memory.learn("kind", "x", "bird", "said", [], 0)
            memory.learn("can", "x", "fly", "her question, yes", [], 0, "agreed")
            memory.world(memory.about(["x"])[0], "play")
        guest = self.book.memory("guest")
        self.assertEqual((self.book.agreed(), guest.common(["x"]), guest.holders("kind", "bird")), ([], [], []))
        # Sleep without the references compares nothing and keeps the world and the verdict.
        self.memory.check(self.memory.about(["x"])[0], "differs")
        remember.rest(self.memory, (), DAY)
        self.assertEqual([(t.checked, t.world, t.origin) for t in self.memory.about(["x"])],
                         [("differs", "play", None), (None, None, "agreed")])
        # Said unasked later, the yes becomes a saying of the person, with the person's words.
        for user in ("a", "b"):
            self.assertEqual(self.book.memory(user).learn("can", "x", "fly", "own words", [], DAY), "repeated")
        self.assertEqual([(c.relation, c.value, c.voices) for c in guest.common(["x"])], [("can", "fly", 2)])
        self.assertEqual(self.memory.about(["x"])[1].said, "own words")

    def test_a_foreign_file_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.sqlite"
            import sqlite3
            db = sqlite3.connect(path)
            db.execute("create table t(x)")
            db.commit()
            db.close()
            with self.assertRaises(ValueError):
                remember.Notebook(path, POLICY)


class Lasting(unittest.TestCase):
    """One notebook file and two courses: the second is a new process after a restart."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "memory.sqlite"
        cls.clock = Clock()
        cls.course = learner.Course(memory=cls.path, clock=cls.clock)
        cls.plain = playroom.Course()

    @classmethod
    def tearDownClass(cls):
        cls.course.close()
        cls.directory.cleanup()

    def talk(self, user, course=None):
        return learner.Learner(course or self.course).bind(user)

    def test_policy_and_relations_come_from_the_lessons(self):
        self.assertEqual(self.course.notebook.policy, POLICY)
        self.assertLessEqual({"at", "doing", "age"}, self.course.changing)
        self.assertEqual(self.course.askable, ("quality", "kind", "ability"))
        self.assertFalse(hasattr(self.plain, "notebook"))

    def test_a_new_thing_is_kept_cited_and_asked_about(self):
        first = self.talk("teller")
        told = first.hear(T["bird"])
        self.assertEqual(told["text"], T["kept_ask"])
        self.assertEqual(told["asks"], {"subject": T["subject"], "relation": "quality"})
        self.assertEqual(first.hear(T["green"])["text"], T["kept"])
        self.assertEqual(first.hear(T["on_table"])["text"], T["scene_only"])
        self.assertEqual(first.hear(T["bird"])["text"], T["again"])

        self.clock.now += DAY / 4
        second = self.talk("teller")
        answer = second.hear(T["what"])
        self.assertEqual(answer["text"], T["bird_cited"])
        self.assertEqual(answer["recalled"][0]["said"], T["bird"])
        self.assertEqual(second.hear(T["what"])["text"], T["bird_plain"])
        self.assertEqual(second.hear(T["which"])["text"], T["green_cited"])
        self.assertEqual(second.hear(T["where"])["status"], "missing")
        self.assertEqual(second.hear(T["why"])["status"], "missing")
        self.assertEqual(self.talk("stranger").hear(T["what"])["status"], "missing")
        self.assertEqual(learner.Learner(self.course).hear(T["what"])["status"], "missing")

    def test_another_process_reads_the_same_notebook(self):
        self.talk("restart").hear(T["cat"])
        course = learner.Course(memory=self.path, clock=self.clock)
        self.addCleanup(course.close)
        self.assertIn(T["cat_cited"], self.talk("restart", course).hear(T["what_cat"])["text"])

    def test_the_lessons_of_this_course_change_no_reading_of_the_plain_game(self):
        import pour
        rows = pour.practice([playroom.LESSONS / "uk.jsonl"])
        self.assertGreater(len(rows), 90)
        for _, row in rows:
            text = row["question"]
            frames = lambda course: sorted(map(repr, (m.frame for m in course.parser.read(course.uk.encode(text)))))
            self.assertEqual(frames(self.course), frames(self.plain), text)
            plain = playroom.PlaySession(self.plain).hear(text)
            mine = learner.Learner(self.course).hear(text)
            self.assertEqual((mine["status"], mine["text"]), (plain["status"], plain["text"]), text)

    def test_a_short_answer_with_an_adjective_keeps_the_adjective(self):
        for user, answer, value in (("blue", "blue", "blue_value"), ("green", "green", "green_value")):
            talk = self.talk(user)
            self.assertEqual(talk.hear(T["bird"])["asks"]["relation"], "quality")
            self.assertEqual(talk.hear(T[answer])["text"], T["kept"])
            kept = {t.relation: t.value for t in talk.memory.about([T["subject"]])}
            self.assertEqual(kept["quality"], T[value])
            self.assertEqual(talk.hear(T["which"])["text"], T[answer])

    def test_a_yes_or_no_question_is_answered_from_what_she_was_told(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        first = self.talk("asker", course)
        first.hear(T["bird"])
        self.assertEqual(first.hear(T["is_bird"])["text"], T["yes"])
        other = first.hear(T["is_fish"])
        self.assertEqual((other["status"], other["text"]), ("missing", T["other_bird"]))
        self.assertEqual(first.hear(T["is_top"])["status"], "unread")       # a thing she was told nothing of
        self.assertEqual(self.talk("stranger", course).hear(T["is_bird"])["status"], "unread")
        clock.now += DAY
        later = self.talk("asker", course)
        self.assertTrue(later.hear(T["is_bird"])["text"].startswith(T["yes_cited_start"]))
        # A no to that answer takes the value back, and the same question is then answered no.
        self.assertEqual(later.hear(T["no"])["text"], T["denied_ask"])
        self.assertEqual(later.hear(T["is_bird"])["text"], T["no"])
        clock.now += DAY
        self.assertEqual(self.talk("asker", course).hear(T["is_bird"])["text"], T["no"])

    def test_a_refusal_with_the_right_value_in_one_turn(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        self.talk("fixer", course).hear(T["bird"])
        clock.now += DAY
        later = self.talk("fixer", course)
        later.hear(T["what"])
        fixed = later.hear(T["no_fish"])
        self.assertEqual((fixed["status"], fixed["text"]), ("noted", T["kept"]))
        self.assertEqual([t.value for t in later.memory.about([T["subject"]]) if t.relation == "kind"],
                         [T["fish_value"]])
        retired, = later.memory.inspect(clock.now)["retired"]
        self.assertEqual((retired["value"], retired["reason"]), (T["bird_value"], "denied"))
        self.assertTrue(later.hear(T["what"])["text"].startswith(T["fish_plain"]))

    def test_a_thing_keeps_every_ability_it_was_told_of(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        self.assertEqual(course.many, {"ability"})
        talk = self.talk("able", course)
        self.assertEqual(talk.hear(T["can_fly"])["text"], T["kept"])
        self.assertEqual(talk.hear(T["can_swim"])["text"], T["kept"])
        self.assertEqual(talk.hear(T["can_fly"])["text"], T["again"])
        self.assertEqual(talk.hear(T["what_can"])["text"], T["fly_swim"])
        self.assertEqual(talk.hear(T["does_fly"])["text"], T["yes"])
        self.assertEqual(talk.hear(T["does_run"])["text"], T["other_fly_swim"])
        self.assertEqual(talk.hear(T["cannot_run"])["status"], "noted")
        self.assertEqual(talk.hear(T["does_run"])["text"], T["no"])
        self.assertEqual(talk.hear(T["who_flies"])["text"], T["subject_named"])
        self.assertNotIn("ability", {r for r, _ in talk.game.context.scene.facts})   # an ability is no fact of the scene
        self.assertEqual(talk.hear(T["i_can_swim"])["status"], "unread")   # a participant is no thing of the world
        talk.hear(T["flies_now"])                                          # doing now is no ability
        self.assertEqual(len(talk.memory.values("ability", T["subject"])), 2)
        self.assertEqual(talk.game.context.scene.facts.get(("doing", T["subject"])), T["abilities"][0])
        clock.now += DAY
        later = self.talk("able", course)
        self.assertTrue(later.hear(T["what_can"])["text"].startswith(T["fly_swim"] + " " + T["from_you_start"]))
        self.assertEqual(later.hear(T["does_run"])["text"], T["no"])
        self.assertEqual(sorted(t.value for t in later.memory.values("ability", T["subject"])), sorted(T["abilities"]))

    def test_she_asks_what_a_thing_can_do_and_takes_the_short_answer(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        talk = self.talk("curious", course)
        talk.hear(T["bird"])
        talk.hear(T["blue"])
        sleep.sleep(course)
        clock.now += DAY
        later = self.talk("curious", course)
        asked = later.hear(T["what"])
        self.assertTrue(asked["text"].endswith(T["what_can"]), asked["text"])
        self.assertEqual(asked["asks"], {"subject": T["subject"], "relation": "ability"})
        self.assertEqual(later.hear(T["fly_short"])["text"], T["kept"])
        self.assertEqual([t.value for t in later.memory.values("ability", T["subject"])], T["abilities"][:1])
        self.assertEqual(later.hear(T["fly_short"])["status"], "unread")        # no open question any more

    def test_she_proposes_an_ability_that_the_things_alike_have(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        talk = self.talk("teacher", course)
        for turn in T["alike"]:
            self.assertEqual(talk.hear(turn)["status"], "noted", turn)
        # Two things of the same kind fly: of a third one she asks whether it flies, at once.
        asked = talk.hear(T["bird"])
        self.assertTrue(asked["text"].endswith(T["does_fly_guess"]), asked["text"])
        self.assertEqual(asked["asks"], {"subject": T["subject"], "relation": "ability"})
        self.assertEqual(talk.memory.guess("ability", T["alike_subject"]), None)   # nothing new for a thing that has it
        self.assertEqual(talk.hear(T["yes"])["text"], T["kept"])
        self.assertEqual([t.value for t in talk.memory.values("ability", T["subject"])], T["abilities"][:1])
        self.assertEqual(talk.memory.guess("ability", T["subject"]), None)
        # One thing alike is not enough: the question stays open-ended or is about another property.
        other = self.talk("single", course)
        for turn in T["alike"][:2]:
            other.hear(turn)
        self.assertFalse(other.hear(T["bird"])["text"].endswith(T["does_fly_guess"]))
        self.assertEqual(other.memory.guess("ability", T["subject"]), None)
        # A proposal with grounds comes before an open question about another property.
        keen = self.talk("keen", course)
        for turn in T["alike_coloured"]:
            keen.hear(turn)
        self.assertTrue(keen.hear(T["bird"])["text"].endswith(T["does_fly_guess"]))

    def test_a_no_to_her_proposal_is_kept_and_not_proposed_again(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        talk = self.talk("teacher", course)
        for turn in T["alike"]:
            talk.hear(turn)
        self.assertTrue(talk.hear(T["bird"])["text"].endswith(T["does_fly_guess"]))
        self.assertEqual(talk.hear(T["no"])["memory"], ["denied"])
        self.assertEqual(talk.memory.values("ability", T["subject"]), [])
        self.assertEqual(talk.memory.guess("ability", T["subject"]), None)
        self.assertEqual(talk.hear(T["does_fly"])["text"], T["no"])
        clock.now += DAY
        self.assertEqual(self.talk("teacher", course).hear(T["does_fly"])["text"], T["no"])

    def test_a_new_way_of_saying_is_gathered_and_waits_in_quarantine(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        book = course.notebook.forms
        def teach(user, lost, known, reply="yes"):
            talk = self.talk(user, course)
            self.assertEqual(talk.hear(T[lost])["status"], "unread", lost)
            asked = talk.hear(T[known])
            self.assertTrue(asked["text"].endswith(T["same_ask"]), asked["text"])
            return talk.hear(T[reply])["text"]
        state = lambda: [(f["people"], f["fillings"], f["status"]) for f in book.all()]
        self.assertEqual(teach("one", "able_fly", "can_fly"), T["learned"])
        sleep.sleep(course)
        self.assertEqual(state(), [(1, 1, "waiting")])
        self.assertEqual(teach("two", "able_fly", "can_fly"), T["learned"])
        sleep.sleep(course)
        self.assertEqual(state(), [(2, 1, "waiting")])           # the same words twice show no rule
        self.assertEqual(teach("four", "able_fly", "can_fly", "no"), T["ok"])
        self.assertEqual(teach("three", "murka_able_swim", "murka_can_swim"), T["learned"])
        sleep.sleep(course)
        self.assertEqual(state(), [(3, 2, "ready")])
        # No words of a person are kept with a way of saying.
        dump = "\n".join(course.notebook.db.iterdump())
        self.assertNotIn(T["able_fly"], dump.replace(T["can_fly"], ""))
        # A capital inside the sentence may name someone: such a sentence is not taken.
        named = self.talk("six", course)
        named.hear(T["able_named"])
        self.assertFalse(named.hear(T["can_fly"])["text"].endswith(T["same_ask"]))
        self.talk("three", course).memory.forget()
        sleep.sleep(course)
        self.assertEqual(state(), [(2, 1, "waiting")])

    def taught(self):
        """A course where two people taught one new way of saying."""
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        for user, lost, known in (("one", "able_fly", "can_fly"), ("two", "murka_able_swim", "murka_can_swim")):
            talk = self.talk(user, course)
            for text in (lost, known, "yes"):
                talk.hear(T[text])
        self.assertEqual([f["status"] for f in course.notebook.forms.all()], ["ready"])
        return course

    def test_a_new_way_of_saying_is_tried_with_a_question(self):
        course = self.taught()
        talk = self.talk("five", course)
        for text in ("able_question", "unable"):        # a question and a denial are not taken for the fact
            self.assertEqual(talk.hear(T[text])["status"], "unread")
        self.assertEqual(talk.hear(T["able_run"])["text"], T["able_run_ask"])
        self.assertEqual(talk.memory.all(), [])         # nothing is kept before the yes
        self.assertTrue(talk.hear(T["yes"])["text"].startswith(T["kept"]))
        self.assertEqual(talk.hear(T["chaplia_can"])["text"], T["run_short"])
        # The fact is kept with the words the person said, and her own reading is no voice for the form.
        self.assertEqual([(t.said, t.origin) for t in talk.memory.all()], [(T["able_run"], None)])
        self.assertEqual([f["people"] for f in course.notebook.forms.all()], [2])
        # The same sentence again is no new trial. After three different ones she asks this person no more.
        for text in (T["able_run"], *T["able_more"]):
            self.assertEqual(talk.hear(text)["status"], "ask", text)
            talk.hear(T["yes"])
        self.assertTrue(talk.hear(T["able_sure"])["text"].startswith(T["kept"]))
        self.assertEqual(talk.hear(T["what_cow"])["text"], T["run_short"])
        self.assertEqual(self.talk("six", course).hear(T["able_sure"])["status"], "ask")

    def test_a_no_to_her_reading_keeps_nothing_and_weakens_the_form(self):
        course = self.taught()
        talk = self.talk("five", course)
        talk.hear(T["able_run"])
        self.assertEqual(talk.hear(T["no"])["text"], T["misread"])
        self.assertEqual(talk.memory.all(), [])
        self.assertEqual(talk.hear(T["able_run"])["status"], "unread")
        # Two voices less one refusal: only those who taught it are still asked.
        self.assertEqual([f["status"] for f in course.notebook.forms.all()], ["waiting"])
        self.assertEqual(self.talk("six", course).hear(T["able_run"])["status"], "unread")
        self.assertEqual(self.talk("one", course).hear(T["able_run"])["status"], "ask")
        # The person's memory erased takes the refusal with it.
        talk.memory.forget()
        sleep.sleep(course)
        self.assertEqual([f["status"] for f in course.notebook.forms.all()], ["ready"])
        # A refusal and the right words may come in one turn. Another turn drops the question.
        other = self.talk("seven", course)
        other.hear(T["able_run"])
        self.assertTrue(other.hear(T["able_run_no"])["text"].startswith(T["kept"]))
        self.assertEqual(other.hear(T["chaplia_can"])["text"], T["swim_short"])

    def test_another_turn_drops_her_question_about_a_reading(self):
        talk = self.talk("five", self.taught())
        talk.hear(T["able_run"])
        talk.hear(T["what_can"])
        talk.hear(T["yes"])
        self.assertEqual(talk.memory.all(), [])

    def test_words_against_a_proof_stay_words_and_ask_for_their_world(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        talk = self.talk("teacher", course)
        asked = talk.hear(T["bear"])
        self.assertEqual(asked["asks"], {"world": True})
        self.assertIn(T["mammals"], asked["text"])
        self.assertNotIn(("kind", T["bear_subject"]), talk.game.context.scene.facts)
        self.assertEqual(talk.hear(T["in_play"])["world"], "play")
        trace = talk.memory.about([T["bear_subject"]])[0]
        self.assertEqual((trace.value, trace.checked, trace.world), (T["bird_value"], "differs", "play"))
        clock.now += DAY
        later = self.talk("teacher", course)
        self.assertNotIn(("kind", T["bear_subject"]), later.game.context.scene.facts)
        self.assertEqual(later.hear(T["bear"])["text"], T["remembered"])      # its world is known: no question again
        # Another value in the references is no proof against the words of a person.
        other = self.talk("other", course)
        self.assertNotIn("world", other.hear(T["bear_animal"]).get("asks", {}))
        # The reply may be about something else: the saying then stays without a world.
        third = self.talk("third", course)
        third.hear(T["bear"])
        third.hear(T["what"])
        self.assertEqual(third.memory.about([T["bear_subject"]])[0].world, None)
        self.assertEqual(third.hear(T["really"]).get("world"), None)

    def test_a_why_after_an_answer_from_memory_shows_the_words(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        talk = self.talk("teacher", course)
        talk.hear(T["bird"])
        clock.now += DAY
        later = self.talk("teacher", course)
        later.hear(T["what"])
        why = later.hear(T["why"])
        self.assertEqual(why["status"], "proof")
        self.assertIn(T["bird"], why["text"])

    def test_a_why_after_an_ability_shows_the_words_and_the_voices(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        self.talk("one", course).hear(T["can_fly"])
        later = self.talk("one", course)
        later.hear(T["what_can"])
        why = later.hear(T["why"])
        self.assertEqual(why["status"], "proof")
        self.assertIn(T["can_fly"], why["text"])
        self.talk("two", course).hear(T["can_fly"])
        guest = self.talk("guest", course)
        guest.hear(T["what_can"])
        self.assertEqual(guest.hear(T["why"])["text"], T["people_two"])

    def test_another_value_in_the_references_is_no_proof_after_sleep(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        talk = self.talk("one", course)
        talk.hear(T["bear_animal"])
        sleep.sleep(course)
        self.assertIsNone(talk.memory.about([T["bear_subject"]])[0].checked)
        self.assertTrue(self.talk("one", course).hear(T["is_bear_animal"])["text"].startswith(T["yes_start"]))

    def test_a_saying_of_a_game_stays_out_of_what_people_tell_alike(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "game.sqlite"
        course = learner.Course(memory=path, clock=Clock())
        for user in ("one", "two"):
            talk = self.talk(user, course)
            talk.hear(T["bear"])
            self.assertEqual(talk.hear(T["in_play"])["world"], "play")
        course.close()
        # The same notebook without the references: sleep has nothing to compare with.
        blind = learner.Course(memory=path, clock=Clock(), reference=None)
        self.addCleanup(blind.close)
        sleep.sleep(blind)
        self.assertEqual(blind.notebook.agreed(), [])
        self.assertFalse(Path(blind.layer).exists())
        self.assertEqual(self.talk("guest", blind).memory.common([T["bear_subject"]]), [])
        self.assertEqual({t.checked for m in blind.notebook.owners() for t in m.all()}, {"differs"})

    def test_a_yes_to_her_own_proposal_is_no_voice_for_other_people(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        for user in ("one", "two"):
            talk = self.talk(user, course)
            for turn in T["alike"]:
                talk.hear(turn)
            self.assertTrue(talk.hear(T["bird"])["text"].endswith(T["does_fly_guess"]))
            talk.hear(T["yes"])
            trace, = talk.memory.values("ability", T["subject"])
            self.assertEqual(trace.origin, "agreed")
            self.assertIn(T["does_fly_guess"], trace.said)          # the grounds name her question
        guest = self.talk("guest", course)
        self.assertEqual([c for c in guest.memory.common([T["subject"]]) if c.relation == "ability"], [])
        self.assertEqual(self.talk("one", course).hear(T["does_fly"])["values"], (T["abilities"][0],))   # it is theirs
        # Said unasked by both, it is told to another person.
        for user in ("one", "two"):
            self.talk(user, course).hear(T["can_fly"])
        self.assertEqual(self.talk("guest", course).hear(T["what_can"])["text"], T["fly_common"])

    def test_a_voice_taken_back_leaves_the_talk_that_goes_on(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        for user in ("one", "two"):
            self.talk(user, course).hear(T["bird"])
        guest = self.talk("guest", course)
        self.assertEqual(guest.hear(T["what"])["text"], T["bird_common"])
        self.talk("two", course).memory.forget()
        self.assertNotIn(T["bird_plain"], guest.hear(T["what"])["text"])       # the same talk, one witness left
        self.assertFalse(guest.hear(T["is_bird"])["text"].startswith(T["yes_start"]))
        self.talk("two", course).hear(T["bird"])
        self.assertEqual(guest.hear(T["what"])["text"], T["bird_common"])

    def test_every_ability_has_its_own_voices(self):
        path = Path(self.directory.name) / "abilities.sqlite"
        course = learner.Course(memory=path, clock=Clock())
        self.addCleanup(course.close)
        for user in ("one", "two"):
            self.talk(user, course).hear(T["can_fly"])
        self.talk("one", course).hear(T["can_swim"])
        guest = self.talk("guest", course)
        self.assertEqual(guest.hear(T["what_can"])["text"], T["fly_common"])
        self.assertEqual(guest.hear(T["does_fly"])["text"], T["yes_common"])
        self.assertEqual(guest.hear(T["who_flies"])["text"], T["subject_named"])
        self.assertEqual(guest.memory.disputed([T["subject"]]), [])     # two abilities are no dispute
        # A person's own refusal of the value comes first for that person.
        guest.hear(T["cannot_fly"])
        self.assertEqual(guest.hear(T["does_fly"])["text"], T["no"])
        sleep.sleep(course)
        rows = [json.loads(line) for line in Path(course.layer).read_text(encoding="utf-8").splitlines()]
        claims = [(r["record"]["concept"], r["record"]["key"], r["origin"]["rev"]) for r in rows
                  if r["record"]["type"] == "claim"]
        self.assertEqual(claims, [("ability", T["abilities"][0], "2")])

    def test_agreement_makes_a_recalled_trace_firmer(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        self.talk("sure", course).hear(T["bird"])
        clock.now += 3 * DAY
        later = self.talk("sure", course)
        self.assertTrue(later.hear(T["what"])["text"].startswith(T["faint_start"]))
        self.assertEqual(later.hear(T["yes"])["text"], T["confirmed"])
        trace, = later.memory.about([T["subject"]])
        self.assertEqual((trace.told, trace.recalled, trace.confirmed), (1, 0, 1))
        self.assertGreater(trace.span, 2 * DAY)
        self.assertEqual(later.hear(T["what"])["text"], T["bird_plain"])
        self.assertEqual(later.hear(T["yes"])["text"], T["confirmed"])
        # A yes that follows no answer from memory is no verdict.
        self.assertEqual(later.hear(T["yes"])["text"], T["unread"])
        self.assertEqual(later.memory.about([T["subject"]])[0].confirmed, 2)

    def test_a_refusal_retires_the_trace_and_asks_what_is_right(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        self.talk("wrong", course).hear(T["bird"])
        clock.now += DAY
        later = self.talk("wrong", course)
        self.assertTrue(later.hear(T["what"])["text"].startswith(T["firm_start"]))
        self.assertEqual(later.hear(T["no"])["text"], T["denied_ask"])
        self.assertEqual(later.memory.about([T["subject"]]), [])
        retired, = later.memory.inspect(clock.now)["retired"]
        self.assertEqual((retired["value"], retired["reason"]), (T["bird_value"], "denied"))
        self.assertEqual(later.hear(T["fish_short"])["text"], T["kept"])
        clock.now += DAY
        self.assertTrue(self.talk("wrong", course).hear(T["what"])["text"].startswith(T["fish_plain"]))

    def test_a_weak_trace_is_an_uncertain_answer_and_a_request_to_repeat(self):
        clock = Clock()
        course = learner.Course(memory=":memory:", clock=clock)
        self.addCleanup(course.close)
        self.talk("weak", course).hear(T["bird"])
        clock.now += 3 * DAY
        later = self.talk("weak", course)
        answer = later.hear(T["what"])
        self.assertTrue(answer["text"].startswith(T["faint_start"]), answer["text"])
        self.assertTrue(answer["text"].endswith(T["faint_end"]), answer["text"])
        trace, = later.memory.about([T["subject"]])
        self.assertEqual((trace.told, trace.recalled), (1, 0))
        self.assertEqual(later.hear(T["bird"])["text"], T["again"])
        trace, = later.memory.about([T["subject"]])
        self.assertEqual(trace.told, 2)
        self.assertGreater(trace.span, 2 * DAY)
        clock.now += DAY
        firm = self.talk("weak", course).hear(T["what"])["text"]
        self.assertTrue(firm.startswith(T["firm_start"]), firm)

    def test_repetition_does_not_make_a_saying_true(self):
        talk = self.talk("troll")
        for _ in range(3):
            talk.hear(T["bear"])
        trace, = talk.memory.about([T["bear_subject"]])
        self.assertEqual(trace.told, 3)
        answer = self.talk("troll").hear(T["what_bear"])
        self.assertTrue(answer["text"].startswith(T["bear_reference"]), answer["text"])
        self.assertEqual(self.talk("other troll").hear(T["what_bear"])["text"],
                         playroom.PlaySession(self.plain).hear(T["what_bear"])["text"])
        # The proof of the references is asked at once, and sleep changes nothing about it.
        self.assertEqual(talk.memory.about([T["bear_subject"]])[0].checked, "differs")
        sleep.sleep(self.course)
        self.assertEqual(talk.memory.about([T["bear_subject"]])[0].checked, "differs")

    def test_a_correction_and_a_denial_reach_the_notebook(self):
        talk = self.talk("fixer")
        talk.hear(T["bird"])
        self.assertEqual(talk.hear(T["fish"])["memory"], ["revised"])
        self.assertIn(T["fish_plain"], self.talk("fixer").hear(T["what"])["text"])
        history = talk.memory.inspect(self.clock.now)["retired"]
        self.assertEqual([(r["value"], r["reason"]) for r in history], [(T["bird_value"], "revised")])

    def test_an_unknown_word_is_asked_about_once(self):
        talk = self.talk("curious")
        asked = talk.hear(T["top"])
        self.assertEqual(asked["text"], T["top_ask"])
        self.assertEqual(talk.hear(T["toy"])["text"], T["toy_ask"])
        self.assertEqual(self.talk("curious").hear(T["top"])["status"], "unread")
        self.assertIn(T["toy"], self.talk("curious").hear(T["what_top"])["text"])

    def test_who_the_person_is_stays_in_the_talk(self):
        talk = self.talk("named")
        talk.hear(T["name"])
        self.assertIn(T["name_plain"], talk.hear(T["my_name"])["text"])
        self.assertEqual(talk.memory.all(), [])
        self.assertNotIn(T["name_plain"], self.talk("named").hear(T["my_name"])["text"])

    def test_what_several_people_tell_alike_is_told_to_another_person(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        self.talk("one", course).hear(T["bird"])
        self.talk("one", course).hear(T["bird"])        # one person is one voice, however often
        self.assertEqual(self.talk("guest", course).hear(T["what"])["status"], "missing")
        self.talk("two", course).hear(T["bird"])
        answer = self.talk("guest", course).hear(T["what"])
        self.assertEqual(answer["text"], T["bird_common"])
        self.assertEqual(answer["common"][0]["voices"], 2)
        self.assertEqual(self.talk("guest", course).memory.all(), [])
        # Two against two is no agreement. A person's own saying comes first.
        for user in ("three", "four"):
            self.talk(user, course).hear(T["fish"])
        self.assertEqual(self.talk("guest", course).hear(T["what"])["status"], "missing")
        self.assertTrue(self.talk("three", course).hear(T["what"])["text"].startswith(T["fish_plain"]))
        # A person who takes the words back is no voice any more.
        self.talk("four", course).memory.forget()
        self.assertEqual(self.talk("guest", course).hear(T["what"])["text"], T["bird_common"])

    def test_people_who_differ_bring_a_question_to_the_next_person(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        self.talk("one", course).hear(T["bird"])
        self.talk("two", course).hear(T["fish"])
        guest = self.talk("guest", course)
        asked = guest.hear(T["what"])
        self.assertEqual(asked["text"], T["disputed_ask"])
        self.assertEqual(asked["asks"], {"subject": T["subject"], "relation": "kind"})
        self.assertEqual(guest.hear(T["what"])["status"], "missing")       # asked once in a talk
        self.assertEqual(self.talk("guest", course).hear(T["what"])["text"], T["disputed_ask"])
        self.assertEqual(guest.hear(T["bird"])["status"], "noted")
        # The third voice ends the dispute for the people who said nothing.
        self.assertEqual(self.talk("late", course).hear(T["what"])["text"], T["bird_common"])
        # A person who said otherwise keeps their own words.
        self.assertTrue(self.talk("two", course).hear(T["what"])["text"].startswith(T["fish_plain"]))

    def test_sleep_writes_the_agreed_sayings_as_events_of_the_store(self):
        import os, stat
        import pour
        path = Path(self.directory.name) / "shared.sqlite"
        course = learner.Course(memory=path, clock=Clock())
        self.addCleanup(course.close)
        layer = Path(course.layer)
        self.assertEqual(layer, Path(f"{path}.common.jsonl"))
        self.talk("one", course).hear(T["bird"])
        sleep.sleep(course)
        self.assertFalse(layer.exists())                       # one voice is no common knowledge
        self.talk("two", course).hear(T["bird"])
        sleep.sleep(course)
        self.assertEqual(stat.S_IMODE(os.stat(layer).st_mode), 0o600)
        text = layer.read_text(encoding="utf-8")
        for private in ("one", "two", T["bird"]):               # no person and no words of a person
            self.assertNotIn(json.dumps(private, ensure_ascii=False), text)
        with pour.classroom([layer], {"thing", "names", "concept", "witness", "claim"}) as school:
            claims = list(school.c.execute("select thing, concept, witness, sign from claim"))
            basis = [json.loads(b).get("basis") for b, in school.c.execute("select body from witness")]
        self.assertEqual((len(claims), claims[0][1:], basis), (1, ("kind", "talk", 1), ["assertion"]))
        row = json.loads(text.splitlines()[-1])
        self.assertEqual((row["record"]["key"], row["origin"]["rev"]), (T["bird_value"], "2"))
        self.assertLess(len(text), 4096)
        # A voice taken back takes the saying out of the file.
        self.talk("two", course).memory.forget()
        sleep.sleep(course)
        self.assertFalse(layer.exists())

    def test_a_saying_against_the_references_is_no_voice(self):
        course = learner.Course(memory=":memory:", clock=Clock())
        self.addCleanup(course.close)
        for user in ("one", "two"):
            self.talk(user, course).hear(T["bear"])
        guest = self.talk("guest", course).memory
        self.assertEqual(guest.common([T["bear_subject"]]), [])          # at once, before any sleep
        sleep.sleep(course)
        self.assertEqual(guest.common([T["bear_subject"]]), [])

    def test_replay_and_inner_games_do_not_write(self):
        talk = self.talk("replayer")
        talk.hear(T["bird"])
        state = talk.state()
        before = talk.memory.inspect(self.clock.now)
        restored = self.talk("replayer")
        restored.restore(state)
        self.assertEqual(restored.memory.inspect(self.clock.now), before)
        self.assertEqual(restored.hear(T["what"])["status"], "answer")

    def test_forgetting_through_the_hub_erases_the_notebook_of_that_user(self):
        hub = learner.hub(memory=Path(self.directory.name) / "hub.sqlite")
        try:
            self.assertIn(T["kept"], hub.hear("gone", T["bird"])["text"])
            self.assertIn(T["from_you"], hub.hear("gone", T["what"], session_id="second")["text"])
            hub.forget("gone")
            self.assertEqual(hub.hear("gone", T["what"])["status"], "missing")
        finally:
            hub.close()

    def test_without_a_notebook_the_game_is_unchanged(self):
        talk = playroom.PlaySession(self.plain)
        self.assertFalse(hasattr(talk, "bind"))
        self.assertEqual(talk.hear(T["bird"])["text"], T["scene_only"])


@unittest.skipUnless(Path("data/kb/compose.npz").is_file(), "needs the fitted Ukrainian store")
class Chat(unittest.TestCase):
    """The chat with the store: every hub is a new process over the same notebook."""

    @classmethod
    def setUpClass(cls):
        import hear
        cls.hear = hear
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "chat.sqlite"

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def hub(self, **options):
        hub = self.hear.hub("data/kb", "data/tok.json", memory=":memory:", **options)
        self.addCleanup(hub.close)
        return hub

    def test_the_chat_remembers_the_scene_and_the_personal_facts_after_a_restart(self):
        first = self.hub(remember=self.path)
        say = lambda hub, user, text: self.hear.words(hub.hear(user, T[text]))
        self.assertEqual(say(first, "a", "bird"), T["kept_ask"])
        self.assertEqual(say(first, "a", "green"), T["kept"])
        self.assertEqual(say(first, "a", "name"), T["kept_talk"])
        self.assertEqual(say(first, "a", "dog"), T["kept_talk"])
        self.assertEqual(say(first, "a", "top"), T["top_ask"])
        self.assertEqual(say(first, "a", "toy"), T["toy_ask"])
        self.assertTrue(say(first, "a", "author").startswith(T["author_start"]))
        first.close()

        second = self.hub(remember=self.path)
        # While the chat was closed she slept, and now asks what she does not know of the thing yet.
        self.assertEqual(say(second, "a", "what"), T["bird_cited"] + " " + T["what_can"])
        self.assertEqual(say(second, "a", "which"), T["green_cited"])
        self.assertEqual(say(second, "a", "what_top"), T["toy_cited"])
        # Who the person is and what the person owns is not kept between the talks.
        self.assertEqual(say(second, "a", "my_name"), T["not_told"])
        self.assertEqual(say(second, "a", "dog_name"), T["not_told"])
        self.assertTrue(say(second, "a", "author").startswith(T["author_start"]))
        self.assertEqual(say(second, "b", "dog_name"), T["not_told"])
        self.assertNotIn(T["from_you"], say(second, "b", "what"))
        second.forget("a")
        self.assertEqual(say(second, "a", "dog_name"), T["not_told"])
        self.assertNotIn(T["from_you"], say(second, "a", "what"))

    def test_the_chat_takes_a_yes_and_a_no_to_what_it_recalled(self):
        clock = Clock()
        hub = self.hub(remember=":memory:", clock=clock)
        say = lambda text, talk: self.hear.words(hub.hear("judge", T[text], session_id=talk))
        say("bird", "one")
        clock.now += 3 * DAY
        self.assertTrue(say("what", "two").startswith(T["faint_start"]))
        self.assertEqual(say("yes", "two"), T["confirmed"])
        clock.now += DAY
        self.assertTrue(say("what", "three").startswith(T["firm_start"]))
        self.assertEqual(say("no", "three"), T["denied_ask"])
        self.assertEqual(say("fish_short", "three"), T["kept"])
        clock.now += DAY
        self.assertTrue(say("what", "four").startswith(T["fish_plain"]))

    def test_the_chat_asks_about_a_dispute_and_tells_what_people_agree_on(self):
        hub = self.hub(remember=":memory:")
        say = lambda user, text: self.hear.words(hub.hear(user, T[text]))
        say("one", "bird")
        say("two", "fish")
        self.assertEqual(say("guest", "what"), T["disputed_ask"])
        self.assertTrue(say("guest", "bird_short").startswith(T["kept"]))
        self.assertEqual(say("late", "what"), T["bird_common"])
        self.assertEqual(say("two", "what"), T["fish_plain"])
        # Two voices against the references reach nobody else, even before sleep.
        say("one", "bear")
        say("two", "bear")
        self.assertEqual(say("late", "what_bear"), T["bear_reference"])

    def test_the_chat_answers_yes_or_no_and_takes_a_correction_in_one_turn(self):
        clock = Clock()
        hub = self.hub(remember=":memory:", clock=clock)
        say = lambda text, talk: self.hear.words(hub.hear("checker", T[text], session_id=talk))
        say("bird", "one")
        self.assertEqual(say("blue", "one"), T["kept"])
        self.assertEqual(say("is_bird", "one"), T["yes"])
        self.assertEqual(say("is_fish", "one"), T["other_bird"])
        clock.now += DAY
        self.assertTrue(say("what", "two").startswith(T["firm_start"]))
        self.assertEqual(say("no_fish", "two"), T["kept"])
        self.assertEqual(say("is_bird", "two"), T["no"])
        self.assertEqual(say("is_fish", "two"), T["yes"])
        # The references keep the first word on a thing they know.
        self.assertTrue(say("is_bear_bird", "two").startswith(T["no"]))

    def test_the_chat_tries_a_new_way_of_saying_with_a_question(self):
        hub = self.hub(remember=":memory:")
        say = lambda user, text: self.hear.words(hub.hear(user, T[text]))
        for user, lost, known in (("one", "able_fly", "can_fly"), ("two", "murka_able_swim", "murka_can_swim")):
            say(user, lost)
            self.assertTrue(say(user, known).endswith(T["same_ask"]))
            self.assertEqual(say(user, "yes"), T["learned"])
        self.assertEqual(say("guest", "able_run"), T["able_run_ask"])
        self.assertTrue(say("guest", "yes").startswith(T["kept"]))
        self.assertEqual(say("guest", "chaplia_can"), T["run_short"])

    def test_the_references_stay_above_a_repeated_saying(self):
        hub = self.hub(remember=":memory:")
        for _ in range(3):
            hub.hear("troll", T["bear"])
        self.assertTrue(hub.hear("troll", T["what_bear"], session_id="next")["text"].startswith(T["bear_reference"]))

    def test_without_a_notebook_the_chat_is_unchanged(self):
        hub = self.hub()
        self.assertEqual(hub.hear("a", T["bird"])["text"], T["scene_only"])
        self.assertEqual(hub.hear("a", T["what"], session_id="next").get("recalled"), None)


if __name__ == "__main__":
    unittest.main()
