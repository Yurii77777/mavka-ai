"""The chat as an application uses it: the whole talk comes with every turn, and the process may die between turns."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chat
import hear

T = json.loads((HERE / "trials" / "memory" / "turns.json").read_text(encoding="utf-8"))


@unittest.skipUnless(Path("data/kb/compose.npz").is_file(), "needs the fitted Ukrainian store")
class Application(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "memory.sqlite"
        self.lines, self.now = {}, 0.
        self.start()

    def start(self):
        """A new process over the same notebook."""
        self.hub = hear.hub("data/kb", "data/tok.json", memory=":memory:", remember=self.path)
        self.addCleanup(self.hub.close)
        self.chat = chat.Chat(self.hub, clock=lambda: self.now)

    def say(self, talk, text):
        lines = self.lines.setdefault(talk, [])
        lines.append(T.get(text, text))
        return self.chat.reply(talk, lines)

    def traces(self):
        import sqlite3
        db = sqlite3.connect(self.path)
        try:
            return db.execute("select relation, value, told, reason from trace order by id").fetchall()
        finally:
            db.close()

    def test_a_new_talk_and_a_new_process_know_the_person_and_hear_nothing_twice(self):
        for text in ("bird", "on_table"):
            self.assertTrue(self.say("one", text).startswith(T["kept"]))
        self.assertTrue(self.say("two", "what").startswith(T["bird_plain"]))
        self.assertTrue(self.say("two", "no_fish").startswith(T["kept"]))
        self.assertEqual(self.say("one", "where"), T["on_table_said"])       # the first talk went on
        before = self.traces()
        self.hub.close()
        self.start()
        # The first talk said a bird, but the person took it back in the second.
        self.assertTrue(self.say("one", "what").startswith(T["fish_plain"]))
        self.assertEqual(self.say("one", "where"), T["on_table_said"])
        self.assertNotIn(T["on_table_said"].rstrip("."), self.say("three", "where"))    # where a thing is belongs to its talk
        self.assertEqual(self.traces(), before)

    def test_a_counted_group_is_divided_and_unread_sentences_are_named(self):
        self.say("one", "На столі три камінчики.")
        self.say("one", "Я поклав один камінчик у кошик.")
        self.assertEqual(self.say("one", "Скільки камінчиків на столі?"), "Два.")
        self.assertEqual(self.say("one", "Скільки камінчиків у кошику?"), "Одне.")
        self.hub.close()
        self.start()
        self.assertEqual(self.say("one", "Скільки камінчиків на столі?"), "Два.")
        # A lost question is said to be lost.
        self.assertIn("«скільки камінчиків залишилося на столі?»",
                      self.say("two", "На столі стоїть кошик. Скільки камінчиків залишилося на столі?").lower())

    def test_a_story_is_counted_in_the_chat_with_its_memory(self):
        self.assertEqual(self.say("one", "у тебе три яблука, одне яблуко я у тебе забрав. "
                                         "скільки яблук у тебе залишилося?"), "Два.")
        for text in ("У кошику три сливи.", "Я з'їв одну."):
            self.assertTrue(self.say("two", text).startswith("Запам"))
        self.assertEqual(self.say("two", "Скільки слив залишилося?"), "Два.")
        # A question about our own things takes no number from the public store.
        self.assertEqual(self.say("three", "Скільки яблук у тебе залишилося?"), "Ще не знаю.")

    def test_edited_lines_and_a_long_pause_make_the_talk_anew(self):
        self.say("one", "on_table")
        self.now += chat.PAUSE + 1
        self.assertTrue(self.say("one", "where").startswith(T["on_table_said"].rstrip(".")))
        self.lines["one"] = []
        self.assertNotIn(T["on_table_said"].rstrip("."), self.say("one", "where"))
        text = self.say("one", "count")
        self.assertEqual(self.chat.reply("one", self.lines["one"]), text)      # the same lines again are no new turn
        with self.assertRaises(ValueError):
            self.chat.reply("one", [])

    def test_a_new_way_of_saying_outlives_the_talk(self):
        for text in ("able_fly", "can_fly", "yes"):
            self.say("one", text)
        self.hub.close()
        self.start()
        self.assertEqual(self.say("two", "able_run"), T["able_run_ask"])
        self.assertTrue(self.say("two", "yes").startswith(T["kept"]))
        self.assertEqual(self.say("three", "chaplia_can").split(".")[0] + ".", T["run_short"])

    def test_the_end_of_a_talk_is_not_the_wish_to_be_forgotten(self):
        self.say("one", "bird")
        self.hub.forget("me", session_id="one")
        self.assertTrue(self.say("two", "what").startswith(T["bird_plain"]))
        self.hub.forget("me")
        self.assertFalse(self.say("three", "what").startswith(T["bird_plain"]))
        self.assertFalse(self.say("two", "what").startswith(T["bird_plain"]))

    def test_she_counts_aloud_as_far_as_she_proved_and_says_what_she_cannot(self):
        self.assertEqual(self.say("one", "count"), T["count_all"])
        self.assertEqual(self.say("one", "count_two"), T["count_two_said"])
        for text in T["count_ten"]:
            self.assertEqual(self.say("one", text), T["count_ten_said"], text)
        self.assertNotEqual(self.say("one", "count_ask"), T["count_all"])
        for text in ("draw", "sing"):       # an unknown word in a request is no reason to ask what it is
            self.assertEqual(self.say("one", text), T["unable_to"])
        self.say("one", "on_table")
        self.assertEqual(self.say("one", "draw"), T["unable_to"])

    def test_words_against_a_proof_may_be_an_invention(self):
        self.say("one", "bear")
        self.assertEqual(self.say("one", "invent"), T["invented"])

    def test_a_misspelled_word_is_asked_about_once_and_kept(self):
        self.assertEqual(self.say("one", "typo"), T["typo_ask"])
        self.assertEqual(self.say("one", "yes"), T["typo_said"])
        self.hub.close()
        self.start()
        self.assertEqual(self.say("two", "typo_again"), T["typo_again_said"])
        # The mistake of one person is not taken for a habit of another.
        self.assertEqual(self.hub.hear("other", T["typo"])["text"], T["typo_ask"])
        self.hub.forget("me")
        self.assertEqual(self.say("three", "typo"), T["typo_ask"])

    def test_a_no_drops_the_guess_and_two_likely_words_are_both_named(self):
        self.say("one", "typo")
        self.assertEqual(self.say("one", "typo_right"), T["typo_again_said"])
        self.assertNotEqual(self.say("one", "typo"), T["typo_ask"])
        asked = self.say("two", "typo_two")
        self.assertIn(T["typo_two_word"].lower(), asked)
        self.assertTrue(self.say("two", "typo_two_word").startswith(T["author_start"]))

    def test_a_new_word_is_no_mistake_and_a_thing_told_of_is_meant_first(self):
        self.assertTrue(self.say("one", "bird").startswith(T["kept"]))
        self.assertEqual(self.say("one", "typo_own"), T["typo_own_ask"])
        self.assertTrue(self.say("one", "yes").startswith(T["bird_plain"]))
        self.assertNotIn("«", self.say("two", "typo_none"))


if __name__ == "__main__":
    unittest.main()
