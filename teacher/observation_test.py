"""The same evidence must survive different word orders, sessions and readers."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import playroom
from own import Own, concepts
from talk import Talk


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = playroom.Course()
        cls.concepts = concepts(playroom.ROOT / "lang/uk/talk-concepts.jsonl")

    def setUp(self):
        self.reset_session()

    def reset_session(self):
        self.s = playroom.PlaySession(self.course)
        self.talk = Talk(Own(self.concepts, lambda _: False), w=self.course.weights)

    def both(self, text):
        return self.s.hear(text), self.talk.hear(self.course.read(text))

    def test_negation_excludes_only_its_object_and_never_restores_an_older_position(self):
        for text, place in [
            ("М'яч не в коробці.", None),
            ("М'яч у коробці.", "коробка"),
            ("М'яч не лежить у коробці.", None),
            ("М’яч на столі.", "стіл"),
            ("М’яч не в коробці.", "стіл"),
            ("М’яч у коробці.", "коробка"),
            ("М’яч не в коробці.", None),
            ("М’яч у коробці.", "коробка"),
            ("У коробці немає м’яча.", None),
        ]:
            with self.subTest(text=text):
                self.both(text)
                game, personal = self.both("Де м’яч?")
                self.assertEqual(game["values"], (place,) if place else ())
                self.assertEqual([v["label"] for v in personal.get("values", ())],
                                 [place] if place else [])
        claim = self.talk.own.event(self.talk.own.log[-1])["record"]
        self.assertEqual(claim["sign"], -1)
        self.assertIn("немає", claim["said"])

    def test_incomplete_scope_cannot_license_a_move_or_an_arbitrary_subset(self):
        for text in ("Іра не поклала зошит у шафу.", "У шафі зошит або листівка.",
                     "На столі не два зошити.", "У шафі склянка й фжзрп.",
                     "Зошит на дивані і стілець у саду."):
            with self.subTest(text=text):
                self.reset_session()
                self.both("Зошит у шафі.")
                scene = self.s.game.context.scene.copy()
                before = self.talk.holds()
                self.both(text)
                self.assertEqual(self.s.game.context.scene, scene)
                self.assertEqual(self.talk.holds(), before)
        self.assertEqual(self.s.hear("Не бери зошит.")["status"], "noted")
        self.assertNotEqual(self.s.hear("Візьми зошит.")["status"], "done")

    def test_connective_transfers_to_new_objects_order_and_position(self):
        for a, b in (("книжка", "груша"), ("ложка", "чашка"), ("монета", "стрічка"),
                     ("ніж", "виделка")):
            for phrase in (f"У кошику {a} і {b}.", f"{b.capitalize()} й {a} у кошику.",
                           f"У кошику {a} та {b}.", f"У кошику {a}. У кошику {b}."):
                with self.subTest(phrase=phrase):
                    self.reset_session()
                    self.both(phrase)
                    for obj in a, b:
                        game, personal = self.both(f"Де {obj}?")
                        self.assertEqual(game["values"], ("кошик",))
                        self.assertEqual(personal["values"][0]["label"], "кошик")
                    self.assertSetEqual(set(self.s.hear("Що в кошику?")["values"]), {a, b})
                    self.assertEqual(self.s.hear("Скільки речей у кошику?")["values"], ("two",))

    def test_no_assumed_meaning_for_a_connective_without_demonstrations(self):
        reader = playroom.Reader()
        reader.selections = ({},)
        course = playroom.Course(reader=reader, demonstrations=())
        s = playroom.PlaySession(course)
        self.assertEqual(s.hear("У кошику чашка і ложка.")["status"], "unread")
        self.assertEqual(s.hear("Де ложка?")["status"], "missing")
        self.assertEqual(s.hear("Чашка у кошику.")["status"], "noted")
        self.assertEqual(s.hear("Де чашка?")["values"], ("кошик",))

    def test_number_binds_one_part_of_the_sentence_and_survives_replay(self):
        phrase = "На столі два яблука і слива."
        self.both(phrase)
        self.assertEqual(self.s.hear("Що на столі?")["text"], "Два яблука, слива.")
        self.assertFalse(any(k == "вік" for _, k, _ in self.talk.holds()))
        expected = [("Скільки яблук на столі?", "two", (1,)),
                    ("Скільки слив на столі?", "one", (2,)),
                    ("Скільки речей на столі?", "three", (1, 2))]
        restored = self.s.fresh().restore(json.loads(json.dumps(self.s.state())))
        for game in self.s, restored:
            for q, number, proof in expected:
                result = game.hear(q)
                self.assertEqual((result["values"], result["by"]), ((number,), proof))
            self.assertEqual(game.hear("Чому?")["text"].count(phrase[:-1]), 1)
            game.hear("Слива не на столі.")
            self.assertEqual(game.hear("Скільки предметів на столі?")["values"], ("two",))
        self.assertEqual(self.s.fresh().hear(expected[-1][0])["status"], "missing")

    def test_small_groups_obey_the_same_observer_and_are_not_unbounded_lists(self):
        self.s.hear("Груші в кошику.")
        self.assertEqual(self.s.hear("Скільки речей у кошику?")["status"], "missing")
        for phrase, size in [("Дві груші в кошику.", "two"), ("У кошику 2 груші.", "two"),
                             ("У кошику три груші.", "three"), ("У кошику одна груша.", "one")]:
            self.s.hear(phrase)
            self.assertEqual(self.s.hear("Скільки речей у кошику?")["values"], (size,))
        self.s.hear("У кошику 999999999 груш.")
        self.assertEqual(self.s.hear("Скільки речей у кошику?")["status"], "outside")
        # One pear is taken out of the group. The rest stays, however many.
        self.assertEqual(self.s.hear("Візьми грушу.")["status"], "done")
        self.assertEqual(self.s.hear("Скільки груш у тебе?")["values"], ("one",))
        self.assertEqual(self.s.hear("Скільки груш у кошику?")["status"], "outside")

    def tale(self, *turns):
        s = self.s.fresh()
        for text, expected in turns:
            r = s.hear(text)
            if type(expected) is tuple:
                self.assertEqual(r["values"], expected, text)
            else:
                self.assertEqual(r["status"], expected, text)
        return s

    def test_a_part_of_a_group_moves_and_the_rest_stays(self):
        s = self.tale(("На столі три ґудзики.", "noted"), ("Я поклав один ґудзик у кошик.", "noted"),
                      ("Скільки ґудзиків на столі?", ("two",)), ("Скільки ґудзиків у кошику?", ("one",)),
                      ("Де ґудзики?", ("стіл", "кошик")), ("Я поклала ґудзик у кошик.", "noted"),
                      ("Скільки ґудзиків на столі?", ("one",)), ("Скільки ґудзиків у кошику?", ("two",)))
        self.assertEqual(s.hear("Що у кошику?")["text"], "Два ґудзики.")
        # The history of words alone rebuilds the same scene.
        again = s.fresh().restore(s.state())
        self.assertEqual(again.hear("Скільки ґудзиків у кошику?")["values"], ("two",))
        self.tale(("У тебе п'ять ложок.", "noted"), ("Віддай дві ложки Софії.", "done"),
                  ("Скільки ложок у тебе?", ("three",)), ("Скільки ложок у Софії?", ("two",)))

    def test_what_happened_to_a_group_is_not_guessed(self):
        ate = "Марко сховав одну сливу."
        self.tale(("На столі три сливи.", "noted"), (ate, "unsure"), ("Скільки слив на столі?", "missing"),
                  ("На столі дві сливи.", "noted"), ("Скільки слив на столі?", ("two",)))
        self.tale(("На столі три сливи.", "noted"), ("Марко не сховав сливу.", "unread"),
                  ("Скільки слив на столі?", ("three",)))
        # Seen elsewhere: they can be the same ones or others.
        self.tale(("На столі три сливи.", "noted"), ("Дві сливи у кошику.", "noted"),
                  ("Скільки слив у кошику?", ("two",)), ("Скільки слив на столі?", "missing"))
        # More than there are cannot be taken.
        self.tale(("У тебе дві сливи.", "noted"), ("Віддай три сливи Софії.", "ambiguous"),
                  ("Скільки слив у тебе?", ("two",)))

    def test_counted_objects_and_ages_compete_for_different_roles(self):
        self.both("Дівчинці три роки.")
        self.both("Дві книжки на столі.")
        self.assertIn(["дівчинка", "вік", "3"], self.talk.holds())
        self.assertEqual(self.s.hear("Скільки книжок на столі?")["values"], ("two",))
        clause, = self.course.read("У саду п'ять груш.")
        fruit, = [m for m in clause["spoken"] if "груша" in m["names"]]
        self.assertEqual((fruit["said"], fruit["agree"]["number"]), ("груш", ["pl"]))

    def test_number_belongs_only_to_the_live_observation(self):
        for statement, number in [("Два яблука на столі.", "two"),
                                  ("Яблуко не в сумці.", "two"),
                                  ("На столі нуль яблук.", "none"),
                                  ("На столі яблуко.", "one")]:
            self.s.hear(statement)
            self.assertEqual(self.s.hear("Скільки яблук на столі?")["values"], (number,), statement)

    def test_excluding_one_kind_does_not_empty_an_unknown_container(self):
        self.s.hear("У кошику немає яблук.")
        self.assertEqual(self.s.hear("Скільки предметів у кошику?")["status"], "missing")
        self.assertEqual(self.s.hear("Скільки яблук у кошику?")["values"], ("none",))
        self.s.hear("У кошику слива.")
        self.assertEqual(self.s.hear("Скільки речей у кошику?")["values"], ("one",))

    def test_correction_is_an_independent_sentence(self):
        self.both("Камінь на столі.")
        self.both("Вибач, не на стіл. Камінь у саду.")
        game, personal = self.both("Де камінь?")
        self.assertEqual(game["values"], ("сад",))
        self.assertEqual(personal["values"][0]["label"], "сад")


if __name__ == "__main__":
    unittest.main()
