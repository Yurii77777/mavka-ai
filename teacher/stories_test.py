"""What a verb does to a counted group is learned from lessons, not written in the reader."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import playroom
import stories

PATH = playroom.LESSONS / "stories.json"


class Stories(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = playroom.Course()
        cls.lessons = json.loads(PATH.read_text(encoding="utf-8"))

    def tell(self, *lines, lessons=None):
        course = self.course
        if lessons:
            course = copy.copy(course)
            course.stories = stories.Stories(course, lessons)
        game = course.game()
        for line in lines:
            reply = course.attempt(game, line).reply
        return reply

    def test_came_went_and_how_many_are_left(self):
        self.assertEqual(self.tell("На паркані сиділи три коти.", "Один кіт утік.",
                                   "Скільки котів залишилося на паркані?").values, ("two",))
        self.assertEqual(self.tell("На паркані сидів один кіт, прибіг ще один. Скільки стало котів?").values, ("two",))
        self.assertEqual(self.tell("У тебе три яблука, одне яблуко я у тебе забрав. "
                                   "Скільки яблук у тебе залишилося?").values, ("two",))
        self.assertEqual(self.tell("У Марка одна монета, а в Олі дві монети.", "Скільки монет у них разом?").values, ("three",))

    def test_the_basket_carries_what_is_in_it(self):
        self.assertEqual(self.tell("на столі стоїть кошик і лежить три камінчика. я поклав один камінчик у кошик. "
                                   "кошик поставив на підлогу. скільки камінчиків залишилося на столі?").values, ("two",))
        self.assertEqual(self.tell("На гілці дві синички.", "Одна синичка відлетіла. Скільки синичок залишилося?").values, ("one",))

    def test_a_verb_is_known_by_its_lessons_alone(self):
        tale = ("На столі три монети.", "Марко загубив одну монету.", "Скільки монет на столі?")
        self.assertEqual(self.tell(*tale).values, ("two",))
        fewer = dict(self.lessons, changes=[r for r in self.lessons["changes"] if "загубила" not in r[0]])
        self.assertEqual(self.tell(*tale, lessons=fewer).status, "missing")
        # One shown sentence teaches a new verb. No code is changed.
        hidden = ("На столі три монети.", "Марко сховав одну монету.", "Скільки монет на столі?")
        self.assertEqual(self.tell(*hidden).status, "missing")
        more = dict(self.lessons, changes=[*self.lessons["changes"], ["Дарина сховала одну стрічку.", 3, 2]])
        self.assertEqual(self.tell(*hidden, lessons=more).values, ("two",))

    def test_a_prefix_is_learned_from_several_verbs_and_only_for_motion(self):
        does = self.course.stories.does
        self.assertEqual((does({"приповзти"}), does({"відповзти"})), ("more", "less"))
        self.assertIsNone(does({"прибрати"}))
        self.assertIsNone(does({"виснути"}))
        self.assertIsNone(does({"сховати"}))

    def test_a_denied_or_wished_change_does_not_happen(self):
        three = "На столі три монети."
        self.assertEqual(self.tell(three, "Марко не загубив монету.", "Скільки монет на столі?").values, ("three",))
        self.assertNotEqual(self.tell(three, "Марко хотів забрати одну монету.", "Скільки монет на столі?").values, ("two",))
        self.assertEqual(self.tell("На столі дві монети.", "Марко забрав три монети.", "Скільки монет на столі?").status, "missing")

    def test_lessons_that_disagree_are_refused(self):
        bad = dict(self.lessons, changes=[*self.lessons["changes"], ["Дарина з'їла один кавун.", 2, 3]])
        with self.assertRaises(ValueError):
            stories.Stories(self.course, bad)


if __name__ == "__main__":
    unittest.main()
