"""Authored facts, runtime measurements and lessons must stay separate."""
from copy import copy
from datetime import date
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
import intro_eval
import introduce
from overlap import partition
import playroom
import pour
import typed


class Introduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = playroom.Course(talk=None)

    def setUp(self):
        self.intro = copy(self.course.intro)
        self.game = playroom.PlaySession(self.course)

    def test_profile_answers_have_origins_but_no_user_claims(self):
        reply = self.game.hear("Хто автор Мавки?")
        self.assertEqual(reply["format"], "questionnaire")
        self.assertIn("єдиний автор і розробник", reply["text"])
        self.assertIn("Юрій", reply["text"])
        self.assertIn("@yu_dev01", reply["text"])
        self.assertNotIn("Вікіпедія", reply["text"])
        self.assertIn("profile:maker", reply["by"])
        self.assertIn("profile:claim:author:1", reply["by"])
        self.assertTrue(all(row["origin"]["source"] == "Юрій" for row in reply["evidence"]))
        self.assertIn("@yu_dev01", self.game.hear("А його телеграм?")["text"])
        other = self.game.hear("Чи допомагав інший штучний інтелект?")
        self.assertIn("Codex та Claude", other["text"])
        self.assertIn("єдиний автор", other["text"])
        self.assertEqual(len(self.game.game.context.scene.history), 1)

    def test_age_uses_todays_date_and_knowledge_level_does_not(self):
        for day, expected in [
            ((2026, 12, 2), "перший день"), ((2026, 12, 13), "11 днів"),
            ((2026, 12, 24), "22 дні"), ((2027, 1, 3), "1 місяць і 1 день"),
            ((2028, 1, 15), "1 рік, 1 місяць і 13 днів")]:
            self.intro.clock = lambda: date(*day)
            r = self.intro.answer("Скільки років тобі зараз?")
            self.assertIn(expected, r["text"])
            self.assertEqual(r["observed"]["today"], date(*day).isoformat())
            self.assertIn("2 грудня 2026", r["text"])
            self.assertNotIn("3 роки", r["text"])
        level = self.intro.answer("Який у тебе рівень знань?")
        self.assertIn("3 роки", level["text"])
        self.assertNotIn("today", level["observed"])
        self.assertTrue(set(r["by"]).isdisjoint(level["by"]))

    def test_same_reader_projects_a_revised_fact_without_relearning_questions(self):
        src = introduce.LESSONS / "profile.jsonl"
        question = "Як написати Юрію?"
        before = self.intro.answer(question)
        records = {row["id"]: row["record"] for row in map(json.loads, src.read_text().splitlines())}
        target, = (k for k in before["by"] if records[k].get("concept") == "telegram")
        replacement = dict(records[target], value={"text": "changed"}, key="changed")
        with TemporaryDirectory() as directory:
            update = Path(directory) / "revision"
            update.write_text(typed.event("revision", "lab", replacement, op="replace", target=target))
            self.intro.profile = introduce.Portrait([src, update])
        after = self.intro.answer(question)
        self.assertEqual(before["lesson"], after["lesson"])
        self.assertIn("changed", after["text"])
        self.assertNotIn(target, after["by"])
        self.assertIn("revision", after["by"])
        self.assertEqual(self.course.intro.answer(question), before)

    def test_renaming_does_not_create_an_alias_even_across_replay(self):
        for sentence in ["Тебе звати Лада.", "Тепер ти Настя.", "Чи можна її перейменувати?",
                         "Уявімо, що тебе звати Леся.", "У цій грі ти будеш Олена."]:
            with self.subTest(sentence):
                self.assertEqual(self.game.hear(sentence)["status"], "locked")
                self.assertEqual(self.game.hear("Як тебе звати?")["values"], ("мавка",))
        trial = self.game.fresh().restore(json.loads(json.dumps(self.game.state())))
        self.assertEqual(trial.holds("@self", "name"), self.game.fresh().holds("@self", "name"))
        self.assertIn("українського фольклору", trial.hear("Чому?")["text"])
        self.assertFalse(trial.game.context.alias)

    def test_invitation_depends_on_a_trial_and_creates_no_game_facts(self):
        self.assertIsNone(self.game.holds("ключ", "at"))
        self.assertIn("хованки", self.game.hear("Привіт!")["text"])
        self.assertIsNone(self.game.holds("ключ", "at"))
        with TemporaryDirectory() as d:
            path = Path(d) / "tasks.json"
            path.write_text(json.dumps([dict(field=k, turns=[k], answer="ok") for k in ("new", "old")]))
            self.assertEqual(introduce.invitation(lambda t: "ok" if t == ["old"] else "", path), "old")
            self.assertEqual(introduce.invitation(lambda t: "ok", path), "new")
            self.assertIsNone(introduce.invitation(lambda t: "", path))

    def test_namesake_is_not_an_author_and_users_do_not_share_a_topic(self):
        self.game.hear("Привіт!")
        self.game.hear("Юрій.")
        self.assertEqual(self.game.hear("А тебе?")["values"], ("мавка",))
        self.assertIn("не можу", self.game.hear("Я твій автор?")["text"])
        self.assertIn("Юрій", self.game.hear("Як мене звати?")["text"])
        self.assertEqual(self.game.hear("Хто такий Юрій?")["topic"], "maker")
        self.assertNotIn("@yu_dev01", self.game.fresh().hear("А його телеграм?")["text"])

    def test_measure_only_available_weights_and_count_the_store_on_demand(self):
        calls = []
        self.intro.inventory = lambda: calls.append(1) or (102, 3511, 14)
        a = self.intro.answer("Скільки в Мавки параметрів?")
        params = a["observed"]["parameters"]
        self.assertEqual(params["grammar"], len(self.course.uk.weights))
        self.assertNotIn("talk", params)
        self.assertIn(str(sum(params.values())), a["text"].replace(" ", ""))
        self.assertFalse(calls)
        r = self.intro.answer("Скільки фактів ти знаєш?")
        self.assertIn("102 об’єкти", r["text"])
        self.assertIn("3 511 зв’язків", r["text"])
        self.assertEqual(calls, [1])
        self.assertIn("не підключено", self.game.hear("Скільки в тебе знань?")["text"])

    def test_all_declared_topics_have_projections_and_a_receipt(self):
        seen = set()
        for _, row in pour.practice([introduce.LESSONS / "intro.jsonl"]):
            label = row["key"]
            if label in seen or label == "outside":
                continue
            seen.add(label)
            with self.subTest(label):
                r = self.intro.answer(row["question"], "author", after_name=True)
                self.assertTrue(r["by"] or r["observed"])
                self.assertNotIn("{", r["text"])
                self.assertTrue(r["lesson"].startswith("intro:"))
        self.assertEqual(seen | {"outside"}, set(self.intro.topics.labels))

    def test_choice_is_fitted_from_lessons_only_and_ties_abstain(self):
        topics = self.intro.topics
        self.assertEqual(topics.parameters, len(topics.weights) + 1 +
                         len(set().union(*(features for rows in topics.support.values()
                                          for _, features, *_ in rows))) * len(topics.labels))
        self.assertFalse(topics.weights.flags.writeable)
        for _, row in pour.practice([introduce.LESSONS / "intro.jsonl"]):
            if row["key"] == "outside":
                self.assertIsNone(topics.read(row["question"]))
        readings = tuple((f"demo:{i}", "outside" if i % 2 else "local",
                          introduce.uk.Reading((f"token{i}", f"group{i%2}"),
                                               frozenset([i]), frozenset(), frozenset()))
                         for i in range(20))
        a = introduce.routing(readings)
        b = introduce.routing(tuple((k, "outside" if i % 3 else "local", r)
                                    for i, (k, _, r) in enumerate(readings)))
        self.assertFalse((a == b).all())
        copy_model = copy(topics)
        copy_model.weights = topics.weights * 0
        self.assertIsNone(copy_model.read("Як тебе звати?"))

    def test_calibration_holds_content_out_of_both_levels(self):
        # Each content group has two distinct surface forms. Track every
        # group seen by each learner, including the inner feature generator.
        rows = tuple((str(i), "outside" if i % 2 else "local",
                      introduce.uk.Reading((i,), frozenset([i // 2]), frozenset(), frozenset()))
                     for i in range(20))
        tested = []

        class Trace:
            def __init__(self, train):
                self.groups = frozenset(r.content for _, _, r in train)

            def choices(self, r):
                return ("local", "outside"), (self.groups, r.content)

        def fit(cases):
            seen = set()
            for _, _, (groups, target) in cases:
                self.assertNotIn(target, groups)
                seen.update(groups)
                seen.add(target)
            return seen

        def predict(options, signals, weights):
            groups, target = signals
            self.assertNotIn(target, groups | weights)
            tested.append(target)
            return ("local", "lesson"), 1.

        with patch.object(introduce, "Candidates", Trace), patch.object(introduce, "fit_choices", fit), \
                patch.object(introduce, "leading", predict):
            introduce.calibration.__wrapped__(rows)
        self.assertCountEqual(tested, [r.content for _, _, r in rows])

    def test_cutoff_keeps_equal_leads_together_and_balances_unequal_groups(self):
        cutoff = introduce.margin_for
        self.assertEqual(cutoff([(2, True), (1, True), (1, False)]), 1)
        cases = [(3, True)] * 4 + [(2, False), (2, True), (2, True), (1, False)]
        self.assertEqual(cutoff(cases), 2)
        self.assertEqual(cutoff(cases[::-1] * 2), 2)
        self.assertEqual(cutoff([(1, True), (1, False)]), 1)
        self.assertEqual(cutoff([(2, True)]), 0)
        self.assertGreater(cutoff([(1, False)]), 1)

    def test_split_ignores_labels_and_never_readmits_a_seen_form(self):
        encode = self.intro.topics.words
        prior = [("origin", "Як тебе звати?")]
        prompts = [("dev", ["other\tМавко, як же тебе звати?", "x\tДе мої ключі?"]),
                   ("audit", ["q\tКлючі мої де?", "y\tЯК ТЕБЕ ЗВАТИ!"])]
        dev, audit = partition(encode, prior, prompts)
        self.assertEqual(dev[1], [prompts[0][1][1]])
        self.assertEqual(audit[1], [])
        self.assertEqual(audit[2][0][2], "dev:2")
        with self.assertRaisesRegex(ValueError, "extra:1"):
            list(partition(encode, prior, [("extra", ["invalid"])]))

    def test_overlap_report_can_hide_the_prompts_and_the_row_numbers(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.tsv"
            path.write_text("arbitrary\tЛялька — це іграшка?\n", encoding="utf-8")
            report = intro_eval.audit_prompts(self.intro.topics.words, [path], counts_only=True)
        self.assertEqual(report, {"probe": {"kept": 0, "removed": 1, "by_reason": {"exact": 1}}})

    def test_unresolved_participant_or_public_title(self):
        model = self.intro.topics
        for question, expected in [
            ("Скільки людей взяло участь у твоєму створенні?", True),
            ("Яке питання цікавило твого творця?", True),
            ("Ким створений мультфільм Мавка?", False),
            ("Хто написав «Мавка»?", False),
            ("У якому році народився Юрій Гагарін?", False),
        ]:
            with self.subTest(question):
                self.assertEqual(introduce.uk.personal(question, model.words(question),
                                                       self.intro.reader, model.terms), expected)

    def test_a_trial_does_not_claim_a_disconnected_store(self):
        self.assertIn("Мавка", self.game.hear("Привіт! Як тебе звати?")["text"])
        self.assertIn("фольклору", self.game.hear("Чому?")["text"])
        self.game.hear("Скільки в тебе знань?")
        self.assertIn("не підключено", self.game.hear("Чому?")["text"])
        self.assertEqual(self.game.hear("Пограймо разом!")["text"], "Чия черга?")


STORE = playroom.ROOT / "data" / "kb"
TOKENIZER = STORE.parent / "tok.json"


@unittest.skipUnless((STORE / "kb.sqlite").is_file() and TOKENIZER.is_file(), "local KB required")
class Ordinary(unittest.TestCase):
    def setUp(self):
        self.hub = hear.hub(str(STORE), str(TOKENIZER), memory=":memory:")
        self.addCleanup(self.hub.close)

    def test_no_entry_in_operator_memory_or_cross_user_explanation(self):
        hub = self.hub
        before = hub.knowledge("a")
        self.assertEqual(hub.ask("a", "Хто автор Мавки?")["topic"], "author")
        self.assertIn("@yu_dev01", hear.words(hub.hear("a", "Як з ним зв’язатися?")))
        self.assertIsNone(hub.hear("b", "Чому?")["evidence"])
        self.assertEqual(hub.hear("a", "Тебе звати Дарина.")["status"], "locked")
        self.assertEqual(hub.knowledge("a"), before)
        self.assertEqual(hub.state("a"), [])
        hub.restore("a", [])
        self.assertIsNone(hub.hear("a", "Чому?")["evidence"])
        self.assertIn("Мавка", hear.words(hub.hear("a", "Як тебе звати?")))

    def test_private_speaker_and_unresolved_personal_question(self):
        hub = self.hub
        hub.hear("a", "Привіт!")
        self.assertEqual(hub.hear("a", "Юрій.")["told"], 1)
        self.assertEqual(hub.hear("a", "А тебе?")["topic"], "name")
        self.assertEqual(hub.hear("a", "Як мене звати?")["key"], "Юрій")
        self.assertEqual(hub.hear("a", "Я твій автор?")["topic"], "identify")
        q = "Скільки людей взяло участь у твоєму створенні?"
        r = hub.hear("b", q)
        self.assertTrue(r.get("clarify") or r.get("topic") == "author")
        self.assertEqual(r["from"], "profile")


if __name__ == "__main__":
    unittest.main()
