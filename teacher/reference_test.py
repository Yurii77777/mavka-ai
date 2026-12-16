"""Counterfactuals for the reference course, separate from its source audit."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
import playroom
from reference import Reference
import typed


class Reading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = playroom.Course()

    def fit(self, *extra, omit=()):
        questions = [row for row in self.course.intro.examples if row[0][0] not in omit]
        return Reference((*playroom.REFERENCE, *extra), self.course.uk.terms, "objects:uk",
                         self.course.uk.questions(questions))

    def test_transfer_depends_on_both_language_examples_and_the_actual_edge(self):
        query = "Навіщо мило?"
        answer = self.course.reference.read(query)
        self.assertEqual(answer.values, ("умивання рук",))
        direct, shared, short = answer.lessons
        self.assertEqual(self.course.reference.read("Для чого потрібне мило?").lessons, (direct,))
        self.assertIsNone(self.fit(omit=[shared]).read(query))
        no_short = self.fit(omit=[short])
        self.assertIsNone(no_short.read(query))
        self.assertEqual(no_short.read("Для чого мило?").values, answer.values)
        with TemporaryDirectory() as folder:
            file = Path(folder) / "withdraw.jsonl"
            file.write_text(typed.event("withdraw-use", "fixture", op="withdraw",
                                        target=answer.claims[0].id), encoding="utf8")
            trial = self.fit(file)
            self.assertEqual(trial.read(query).status, "missing")
            self.assertEqual(trial.read("Що таке мило?").values, ("мийний засіб",))
            self.assertEqual(trial.read("Навіщо праска?").values, ("прасування",))

    def test_ambiguity_in_the_other_course_blocks_only_that_transfer(self):
        examples = [*self.course.intro.examples,
                    (("alternate", {}), {"question": "Навіщо ти людям?", "key": "other"})]
        ref = Reference(playroom.REFERENCE, self.course.uk.terms, "objects:uk",
                        self.course.uk.questions(examples))
        self.assertIsNone(ref.read("Навіщо ліхтар?"))
        self.assertEqual(ref.read("Для чого ліхтар?").values, ("освітлення",))

    def test_no_relation_from_topic_alone_or_from_a_fragment(self):
        book = self.course.reference
        for q in ("Кому потрібне мило?", "Чому мило?", "Чим їмо суп?", "Що їсть песик?",
                  "Що таке моє мило?", "Що таке мило і ложка?", "Що таке не мило?",
                  "Мило на столі. Що таке мило?", "Поклади мило у коробку."):
            with self.subTest(q=q):
                self.assertIsNone(book.read(q))
        for q in ("З чого зроблений стіл?", "Що таке песик?", "Що таке пірамідка?"):
            with self.subTest(q=q):
                self.assertEqual(book.read(q).status, "missing")
                self.assertFalse(book.read(q).claims)

    def test_a_mention_in_an_oblique_case_does_not_authorize_an_answer(self):
        book = self.course.reference
        for q in ("Яке призначення мила?", "Які частини є у комп’ютера?", "З чого роблять пляшку?"):
            with self.subTest(q=q):
                self.assertIsNone(book.read(q))
                self.assertEqual(book.unresolved(q).status, "unread")
        self.assertIsNone(book.unresolved("Коли народився Альберт Ейнштейн?"))
        self.assertEqual(book.unresolved("З чого зроблені ложка і чашка?").status, "ambiguous")

    def test_all_words_of_a_name_can_change_number_together(self):
        book = self.course.reference
        for singular, plural in (("пральна машина", "пральні машини"),
                                 ("газова плита", "газові плити"),
                                 ("електрична плита", "електричні плити"),
                                 ("дитяча іграшка", "дитячі іграшки")):
            with self.subTest(plural=plural):
                first = book.read(f"Що таке {singular}?")
                self.assertTrue(first.subject)
                self.assertEqual(first, book.read(f"Що таке {plural}?"))
        self.assertIsNone(book.read("Що таке пральний порошок?"))
        self.assertIsNone(book.read("Що таке дитячі ігри?"))

    def test_a_different_relation_and_identifiers_need_only_events(self):
        # An artificial graph confined to this test. No predicate name is
        # present in the question or the lesson key.
        def row(event_id, record_type, **kw):
            return typed.event(event_id, "fixture", dict(type=record_type, **kw))

        batch = [row("r", "concept", concept="r17", kind="name", many=True)]
        for i, name in enumerate(("один", "два", "море", "ліс")):
            batch.append(row(f"n{i}", "thing", thing=f"id{i}", title=name))
        for i, term in enumerate(("альфа", "бета")):
            batch.append(row(f"a{i}", "names", thing=f"id{i}", names={term: 1}))
            batch.append(row(f"f{i}", "claim", thing=f"id{i}", concept="r17",
                             value={"thing": f"id{i+2}"}, key=("море", "ліс")[i],
                             stage="demo", witness="teacher"))
        batch.append(row("show", "lesson", question="Що позначає альфа?", key="море", stage="demo"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.jsonl"

            def read():
                path.write_text("".join(batch), encoding="utf8")
                return Reference([path, path], self.course.uk.terms, "demo").read("Що позначає бета?")

            self.assertEqual(read().values, ("ліс",))
            batch.append(row("alias", "names", thing="id0", names={"бета": 1}))
            self.assertEqual(read().status, "ambiguous")
            batch.append(typed.event("remove", "fixture", op="withdraw", target="alias"))
            self.assertEqual(read().concept, "r17")
            # Two predicates can explain the demonstration. The test subject
            # still has just one edge, so guessing from its degree would pass.
            batch.append(row("s", "concept", concept="r18", kind="name", many=True))
            batch.append(row("extra", "claim", thing="id0", concept="r18",
                             value={"thing": "id2"}, key="море", stage="demo", witness="teacher"))
            self.assertIsNone(read())
            batch.append(typed.event("resolve", "fixture", op="withdraw", target="extra"))
            self.assertEqual(read().values, ("ліс",))
            batch.append(typed.event("unlearn", "fixture", op="withdraw", target="f0"))
            self.assertIsNone(read())


class Dialogue(unittest.TestCase):
    def check_hub(self, hub):
        with closing(hub):
            def say(text, session="a"):
                return hub.hear("one", text, session_id=session)

            cup = say("Що таке чашка?")
            self.assertEqual(say("Що таке філіжанка?")["by"], cup["by"])
            self.assertEqual(say("Навіщо пральна машина?")["values"], ("прання",))
            multi = say("З чого зроблене морозиво?")
            self.assertEqual(set(multi["values"]), {"вершки", "молоко", "цукор"})
            self.assertEqual(set(multi["by"]), {row["id"] for row in multi["evidence"]})
            self.assertNotEqual((say("Чому?", "b") or {}).get("from"), "reference")
            source = multi["evidence"][0]["origin"]["doc"]
            multi["evidence"][0]["origin"]["doc"] = "modified by caller"
            proof = say("Звідки ти це знаєш?")
            self.assertIn(source, proof["text"])
            self.assertEqual(proof["by"], multi["by"])
            self.assertEqual(say("Що таке ложка?")["values"], ("столові прибори",))
            self.assertNotIn("столові прибори", say("Що в тебе є?")["text"])
            say("Уявімо, що лялька — фрукт.")
            self.assertEqual(say("Що таке лялька?")["values"], ("фрукт",))
            self.assertEqual(say("Що таке лялька?", "b")["values"], ("іграшка",))
            say("Гру завершено.")
            say("Лялька — це фрукт.")
            different = say("Що таке лялька?")
            self.assertEqual(different["values"], ("іграшка",))
            self.assertEqual(different["scene"]["value"], "фрукт")
            self.assertNotIn("scene", say("Що таке лялька?", "b"))
            say("Ведмідь — це тварина.")
            local = say("Що таке ведмідь?")
            self.assertFalse(local["key"] or local["by"])
            self.assertEqual(local["scene"]["value"], "тварина")
            self.assertNotIn("тварина", say("Що таке ведмідь?", "b")["text"])
            self.assertEqual(say("Як тебе звати?")["from"], "profile")
            self.assertNotEqual(say("Чому?")["from"], "reference")

    def test_play(self):
        self.check_hub(playroom.hub())

    @unittest.skipUnless(Path("data/kb/compose.npz").is_file(), "needs the fitted Ukrainian store")
    def test_chat(self):
        self.check_hub(hear.hub("data/kb", "data/tok.json", memory=":memory:"))

    @unittest.skipUnless(Path("data/kb/compose.npz").is_file(), "needs the fitted Ukrainian store")
    def test_unsupported_guess_cannot_leave_a_public_answer_in_history(self):
        with TemporaryDirectory() as folder:
            journal = Path(folder) / "memory.sqlite"
            with closing(hear.hub("data/kb", "data/tok.json", memory=journal)) as hub:
                self.check_history(hub, journal)

    def check_history(self, hub, journal):
        with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as db:
            def counts():
                return db.execute("select (select count(*) from proof), (select count(*) from inference)").fetchone()

            for q in ("Що їсть песик?", "Яке призначення мила?", "З чого складається автомобіль?",
                      "Скільки людей купили мило?"):
                with self.subTest(q=q):
                    reply = hub.hear("one", q)
                    self.assertFalse(reply.get("key") or reply.get("by"))
                    self.assertEqual(hub.state("one"), [])
                    self.assertEqual(counts(), (0, 0))
            self.assertEqual(hub.hear("one", "Хто виробляє автомобіль «Таврія»?")["key"], "ЗАЗ")
            hub.forget("one")
            self.assertEqual(hub.hear("one", "Коли народився Альберт Ейнштейн?")["key"], "1879")
            self.assertGreater(counts()[0], 0)


if __name__ == "__main__":
    unittest.main()
