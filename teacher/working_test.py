"""Open questions are private to one conversation, including across a replay."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
import playroom

STORE = Path("data/kb")
SCENE = ("Мала зелена кулька на столі.", "Мала жовта кулька на полиці.",
         "Велика зелена кулька на підлозі.", "Велика жовта кулька у шафі.")


class Conversation:
    def say(self, *lines):
        for line in lines:
            result = self.h.hear("me", line, session_id="here")
        return result

    def choices(self, n, *lines):
        r = self.say(*lines)
        self.assertTrue(r.get("clarify") or r.get("status") == "clarify", r)
        self.assertEqual(len(r.get("of", r.get("values"))), n)
        return r

    def test_progress_reconsideration_correction_and_origin(self):
        prompt = hear.words(self.choices(4, *SCENE, "Де кулька?"))
        self.assertEqual(len(prompt.split(" чи ")), 2)
        self.choices(2, "Жовту.")
        self.choices(2, "Фіолетову.")
        self.choices(2, "Жовта кулька.")
        self.choices(4, "Зелена.")
        self.choices(2, "Малу.")
        self.assertIn("На полиці", hear.words(self.say("Не зелену.")))
        self.assertIn("На столі", hear.words(self.say("Ні, мала зелена.")))
        result = self.say("А велика жовта?")
        self.assertIn("У шафі", hear.words(result))
        self.assertIn(SCENE[-1].rstrip("."), hear.words(self.say("Чому?")))

    def test_interruption_and_changed_world(self):
        self.choices(2, *SCENE[:2], "Де кулька?")
        self.assertEqual(self.say("Як тебе звати?")["from"], "profile")
        self.assertNotIn("На полиці", hear.words(self.say("Жовта.")))
        self.choices(2, "Де кулька?")
        self.say("Мала жовта кулька у шафі.")
        answer = hear.words(self.say("Де кулька?", "Жовта."))
        self.assertNotIn("На полиці", answer)
        self.assertIn("У шафі", answer)

    def test_transfer_of_joint_choices_and_corrections(self):
        # No object, modifier or location comes from the selection lessons.
        traits = (("М’яка", "Тверда"), ("Тепла", "Холодна"), ("Рожева", "Руда"))
        places = ("на столі", "на полиці", "у шафі", "на підлозі",
                  "на ліжку", "під столом", "у коробці", "у відрі")
        rows = list(product(*traits))
        for row, place in zip(rows, places):
            self.say(" ".join(row).capitalize() + " іграшка " + place + ".")
        self.choices(8, "Де іграшка?")
        start = self.h.state("me", session_id="here")
        for place, (x, y, z), (u, v, w) in zip(places, rows, reversed(rows)):
            for a, b, opposite in ((y, z, v), (z, y, w)):
                for sizes, lines in [
                    ((4,), (x, f"{a} та {b.lower()}.")),
                    ((4,), (x, f"Не {opposite.lower()}, а {b.lower()}.")),
                    ((4, 3, 2), (x, f"{a} чи {b.lower()}?", f"Не {opposite.lower()}.", b)),
                    ((4, 2), (u, f"Ні, {x.lower()} й {a.lower()}.", b)),
                ]:
                    with self.subTest(lines=lines):
                        self.h.restore("me", start, session_id="here")
                        for size, line in zip(sizes, lines[:-1], strict=True):
                            self.choices(size, line)
                        self.assertIn(place.capitalize(), hear.words(self.say(lines[-1])))

    def test_no_guess_of_precedence_or_new_assertion(self):
        self.choices(2, *SCENE, "Де кулька?", "Мала.")
        self.choices(2, "Жовта чи зелена і мала?")
        self.assertIn("На полиці", hear.words(self.say("Жовта.")))
        self.choices(4, "Де кулька?")
        self.say("Книжка не зелена.")
        self.assertNotIn("На полиці", hear.words(self.say("Мала жовта.")))

    def test_attachment_without_its_head(self):
        self.choices(2, "Ключ від гаража на полиці.", "Ключ від квартири у шафі.", "Де ключ?")
        self.assertIn("На полиці", hear.words(self.say("Від гаража.")))
        self.assertIn("У шафі", hear.words(self.say("А ключ від квартири?")))

    def test_naming_and_position_have_separate_sources(self):
        self.choices(2, "Малий пес на полиці.", "Великий пес у шафі.",
                     "Малого пса звати Рекс.", "Великого пса звати Грім.", "Де пес?")
        answer = self.say("Грім.")
        self.assertEqual(len(answer["by"]), 2)
        proof = hear.words(self.say("Чому?"))
        self.assertIn("Великого пса звати Грім", proof)
        self.assertIn("Великий пес у шафі", proof)
        self.assertNotIn("Рекс", proof)

    def test_interleaved_sessions_with_colliding_names_and_identifiers(self):
        ids = [(1, 1), ("1", 1), (1, "1"), ("a:b", "c"), ("a", "b:c"), ("a", "c")]
        def call(i, op, *args):
            user, sid = ids[i]
            return getattr(self.h, op)(user, *args, session_id=sid)
        def start(i):
            places = ("на столі", "у шафі")[::1 if i % 2 else -1]
            for item, place in zip(("Білий ґудзик", "Чорний ґудзик"), places):
                call(i, "hear", f"{item} {place}.")
            call(i, "hear", "Де ґудзик?")
            return json.loads(json.dumps(call(i, "state")))
        def finish(i):
            with self.assertRaises(ValueError):
                call(i, "restore", snapshots[i-1])
            if i % 2:
                call(i, "forget")
                self.assertFalse(call(i, "state")["state"])
                call(i, "restore", snapshots[i])
            self.assertEqual(call(i, "state"), snapshots[i])
            r = call(i, "hear", "Чорний.")
            self.assertIn(("На столі", "У шафі")[i % 2], hear.words(r))
        with ThreadPoolExecutor(len(ids)) as workers:
            snapshots = list(workers.map(start, range(len(ids))))
            list(workers.map(finish, range(len(ids))))
        with self.assertRaises(TypeError):
            self.h.state(True, session_id=1)
        with self.assertRaises(TypeError):
            self.h.state(1, session_id=True)

    def test_absent_session_cannot_evict_active_question(self):
        self.h.most = 1
        self.choices(2, *SCENE[:2], "Де кулька?")
        self.h.forget("me", session_id="elsewhere")
        empty = self.h.state("me", session_id="elsewhere")
        self.h.knowledge("me", session_id="elsewhere")
        empty["state"] = {"v": -1}
        with self.assertRaises(ValueError):
            self.h.restore("me", empty, session_id="elsewhere")
        self.assertIn("На полиці", hear.words(self.say("Жовта.")))
        self.h.hear("me", "Ключ на столі.", session_id="elsewhere")
        self.assertFalse(self.h.state("me", session_id="here")["state"])


class Play(Conversation, unittest.TestCase):
    def setUp(self):
        self.h = playroom.hub()
        self.addCleanup(self.h.close)

    def test_a_question_about_focus_can_resume_but_an_action_cannot(self):
        self.choices(2, "У тебе книжка.", "У тебе ложка.", "Що в тебе?", "Де вона?")
        self.assertEqual(self.say("Ложка.")["by"], (2,))
        self.choices(2, *SCENE[:2], "Візьми кульку.")
        self.say("Жовту.")
        self.assertEqual(self.say("Де мала жовта кулька?")["values"], ("полиця",))


@unittest.skipUnless((STORE / "compose.npz").is_file(), "needs the fitted Ukrainian store")
class Chat(Conversation, unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "private.sqlite"
        self.open()

    def open(self):
        self.h = hear.hub(str(STORE), "data/tok.json", memory=self.path)
        self.addCleanup(self.h.close)

    def test_snapshot_is_a_subset_of_live_things_and_failure_is_atomic(self):
        self.choices(2, *SCENE, "Де кулька?", "Велика.")
        saved = self.h.state("me", session_id="here")
        self.h.forget("me", session_id="here")
        self.h.restore("me", saved, session_id="here")
        data = saved["state"]["talk"]["choice"]
        data["command"] = ["do", "set", "?", "b"]
        with self.assertRaises(ValueError):
            self.h.restore("me", saved, session_id="here")
        del data["command"]
        data["live"].append("own:missing")
        with self.assertRaises(ValueError):
            self.h.restore("me", saved, session_id="here")
        self.assertIn("На підлозі", hear.words(self.say("Зелена.")))
        self.assertEqual(self.h.state("me", session_id="here")["state"]["own"], saved["state"]["own"])
        self.assertFalse(self.h.knowledge("me", session_id="here")["observations"])

    def test_journal_scope_survives_restart_and_targeted_forget(self):
        self.h.hear("a", "Столиця Австралії — Сідней.", session_id=1)
        self.h.hear("a", "Столиця України — Київ.", session_id="1")
        self.h.close()
        self.open()
        self.assertFalse(self.h.knowledge('["a",1]')["observations"])
        self.assertFalse(self.h.knowledge("a")["observations"])
        self.assertEqual(len(self.h.knowledge("a", session_id=1)["observations"]), 1)
        self.h.forget("a", session_id=1)
        self.assertFalse(self.h.knowledge("a", session_id=1)["observations"])
        kept = self.h.knowledge("a", session_id="1")["observations"]
        self.assertEqual([e["utterance"] for e in kept], ["Столиця України — Київ."])

    def test_public_choice_rechecks_the_path_and_never_becomes_a_fact(self):
        self.choices(2, "Де народився режисер фільму «Зодіак» 2007 року?")
        old = self.h.knowledge("me", session_id="here")
        self.assertTrue(self.say("2007.")["clarify"])
        result = self.say("Де народився?")
        proof = result["research"]
        self.assertEqual(proof["status"], "supported")
        self.assertEqual(len(proof["steps"]), 2)
        self.assertIn("2007", proof["steps"][0]["title"])
        self.assertEqual(proof["steps"][-1]["key"], result["key"])
        self.assertEqual(self.say("Чому?")["evidence"], proof)
        self.assertEqual(self.h.knowledge("me", session_id="here"), old)

    def test_short_relation_keeps_the_subject_but_a_named_question_changes_it(self):
        query = "Яка область охоплює місто, в якому народився режисер фільму «Сорок перший» 1956 року?"
        for session_id, follow in enumerate(("Яка область?", "Яка столиця Франції?")):
            def ask(text):
                return self.h.ask("user", text, session_id=session_id)
            self.assertTrue(ask(query)["clarify"])
            prior = ask("1956.")["research"]
            self.assertEqual(prior["status"], "relation")
            answer = ask(follow)
            if session_id == 0:
                proof = answer["research"]
                self.assertEqual(proof["status"], "supported")
                self.assertEqual(proof["steps"][:-1], prior["steps"])
                self.assertEqual(proof["steps"][-1]["subject"], prior["steps"][-1]["object"])
            else:
                self.assertEqual(answer["key"], "Париж")

    def test_a_conflict_between_sources_is_not_a_choice_of_referent(self):
        self.choices(2, "У якому році народився батько акторки Лів Тайлер?")
        r = self.say("Стівен.")
        self.assertFalse(r.get("key") or r.get("research"))

    def test_repeating_the_requested_class_does_not_choose_a_namesake(self):
        self.choices(2, "Де народився композитор фільму «Доктор Живаго» 1965 року?")
        self.choices(2, "Фільм.")
        self.choices(2, "Не фільм.")
        reply = self.say("1965.")
        self.assertIn("1965", reply["research"]["steps"][0]["title"])


if __name__ == "__main__":
    unittest.main()
