"""Offline contract tests plus optional conversation tests on the installed Ukrainian store."""
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
from dialog_research import Investigator

L = hear.language
BIRTH = "місце народження"
BIO = "Орися (також Орися Синя) (2 травня 1900, Луки — 1 березня 1952, Зорі) — майстриня."


class Store:
    def __init__(self):
        self.t = sqlite3.connect(":memory:")
        self.g = sqlite3.connect(":memory:")
        self.g.execute("create table edge(src, concept, dst, key, who, p, fact)")
        self.t.executescript("""
            create table thing(sid, num, title, p0, np);
            create view art as select sid, num as id, title, p0, np from thing;
            create table name(name, art, n);
            create table event(n integer primary key, id, live, thing);
            create table passage(id, ev, thing, ord);
            create table claim(ev, thing, concept, obj, held, sign, witness, valid_from, valid_to);
            create table link(ev, src, dst, n);
            insert into event values(1,'text/1',1,'s1');
            insert into passage values(1,1,'s1',0);
        """)
        self.t.executemany("insert into thing values(?,?,?,?,?)",
                           [(f"s{i}", i, title, 0, int(i == 1))
                            for i, title in enumerate(["Орися", "Луки", "Зорі", "Долина", "Поле"], 1)])
        self.sentences = [BIO]

    def graph(self):
        return self.g

    def name(self, a):
        return self.t.execute("select title from thing where num=?", (a,)).fetchone()[0]

    label = name

    def sents(self, i):
        return self.sentences

    def school(self):
        return None, {k: "name" for k in [BIRTH, "країна", "столиця", "чоловік", "автор"]}

    def event(self, key, live=1):
        return self.t.execute("insert into event(id,live) values(?,?)", (key, live)).lastrowid

    def claim(self, a, f, b, sign=1, live=1):
        n = self.event(f"{a}/{f}/{b}", live)
        self.t.execute("insert into claim values(?,?,?,?,?,?, 'card',null,null)",
                       (n, f"s{a}", f, f"s{b}", None, sign))

    def edge(self, a, f, b):
        self.g.execute("insert into edge values(?,?,?,?, 'card',.99,1)", (a, f, b, self.name(b)))

    def link(self, a, b, live=1):
        self.t.execute("insert into link values(?,?,?,1)",
                       (self.event(f"link/{a}/{b}", live), f"s{a}", f"s{b}"))


class Research(unittest.TestCase):
    def setUp(self):
        self.kb = Store()
        self.addCleanup(self.kb.t.close)
        self.addCleanup(self.kb.g.close)

    def lookup(self, *hops, **limits):
        changes = self.kb.t.total_changes, self.kb.g.total_changes
        r = Investigator(L, **limits).run(self.kb, "?", 1, hops)
        self.assertEqual(changes, (self.kb.t.total_changes, self.kb.g.total_changes))
        self.assertIsNone(r["confirmed"])
        return r

    def test_repair_before_following_rest_of_question(self):
        for a, f, b in [(2, "країна", 4), (4, "столиця", 5)]:
            self.kb.claim(a, f, b)
            self.kb.edge(a, f, b)
        r = self.lookup(BIRTH, "країна", "столиця")
        self.assertEqual((r["key"], r["level"]), ("Поле", "doubt"))
        steps = r["research"]["steps"]
        self.assertEqual([s["via"] for s in steps], ["passage", "graph", "graph"])
        self.assertEqual(steps[0]["events"], ["text/1"])
        self.assertIn(steps[0]["quote"], BIO)
        self.assertEqual(steps[1]["events"], ["2/країна/4"])
        self.assertEqual([s["object"] for s in steps[:-1]], [s["subject"] for s in steps[1:]])

    def test_intermediate_is_never_the_answer(self):
        r = self.lookup(BIRTH, "країна")
        self.assertFalse(r["key"])
        self.assertEqual(r["research"]["gap"]["title"], "Луки")
        self.kb.t.executemany("insert into name values('луки',?,?)", [(2, 5), (4, 5)])
        r = self.lookup(BIRTH, "країна")
        self.assertEqual((r["key"], r["research"]["status"]), ("", "unlinked"))

    def test_withdrawn_passage_and_stale_edge(self):
        self.kb.t.execute("update event set live=0")
        self.kb.claim(1, BIRTH, 2, live=0)
        self.kb.edge(1, BIRTH, 2)
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "unknown")

    def test_competing_live_claim_and_explicit_denial(self):
        self.kb.claim(1, BIRTH, 3)
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "conflict")
        self.kb.claim(1, BIRTH, 2, sign=-1)
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "denied")

    def test_inverse_only_live_and_unambiguous(self):
        self.kb.claim(4, "дружина", 1, live=0)
        self.kb.claim(2, "дружина", 1)
        r = self.lookup("чоловік")
        self.assertEqual((r["key"], r["research"]["steps"][0]["via"]), ("Луки", "inverse"))
        self.kb.claim(3, "дружина", 1)
        self.assertEqual(self.lookup("чоловік")["research"]["status"], "conflict")

    def test_neighbours_propose_reverse_links_do_not_prove(self):
        for a in range(1, 6):
            self.kb.claim(a, "серія", 9)
            if a != 1:
                self.kb.claim(a, "автор", 4 if a < 4 else 5)
        self.kb.link(5, 1, live=0)
        self.assertFalse(self.lookup("автор")["key"])
        self.kb.link(4, 1)
        r = self.lookup("автор")
        self.assertEqual((r["key"], r["research"]["status"], r["dst"]), ("Долина", "hypothesis", None))
        self.assertEqual(r["research"]["steps"][0]["events"], ["link/4/1"])
        self.assertFalse(self.lookup("автор", "країна")["key"])
        self.assertEqual(self.lookup("автор", probes=1)["research"]["status"], "budget")
        self.kb.link(5, 1)
        self.assertEqual(self.lookup("автор")["research"]["status"], "conflict")

    def test_deadline_does_not_poison_next_turn(self):
        self.assertEqual(self.lookup(BIRTH, seconds=0)["research"]["status"], "budget")
        for db in (self.kb.t, self.kb.g):
            db.execute("with recursive t(i) as (values(0) union all select i+1 from t where i<5000) select sum(i) from t").fetchone()
        self.assertEqual(self.lookup(BIRTH)["key"], "Луки")

    def test_reader_limits(self):
        for s in ["Мати Орисі народилася 2 травня 1900, Луки.", "Орися (1900 — 1952)",
                  "Орися (2 травня 1952, Луки — 1 березня 1900, Зорі)"]:
            self.assertFalse(list(L.extracts(BIRTH, s, True)))
        self.assertFalse(list(L.extracts(BIRTH, BIO, False)))
        self.assertFalse(list(L.extracts("автор", "Твір не письменника Гната.", True)))
        self.assertFalse(L.supported("У якому місті він жив у 1920 році?"))
        self.assertFalse(L.asks_why("Чому сонце світить?"))

    def test_title_in_another_article_needs_all_words_in_order(self):
        title = L.quoted_title("Хто автор «Хатини дядька Тома»?")
        self.assertTrue(L.mentions(title, "Опубліковано роман «Хатина дядька Тома»."))
        self.assertFalse(L.mentions(title, "Дядько Тома має хатину."))
        self.assertTrue(L.mentions("Броненосець „Потьомкін“", "Броненосець «Потьомкін» (фільм)"))

    def test_missing_outer_predicate_does_not_return_partial_chain(self):
        self.kb._paths = []
        self.kb.asked = lambda q, a: (None, 0)
        stopped = {"key": "", "level": "none"}
        r = Investigator(L).run(self.kb, "?", 1, [BIRTH, None], "?", stopped)
        self.assertIs(r, stopped)

    def test_sql_error_is_not_evidence(self):
        self.kb.g.execute("drop table edge")
        r = self.lookup(BIRTH)
        self.assertEqual((r["key"], r["research"]["status"]), ("", "unavailable"))

    def test_protect_answers_and_ask_for_ambiguous_name(self):
        review = Investigator(L).review
        name = [(1, 4), (4, 4)]
        alone = SimpleNamespace(named=1, unique=False, name_info=("ні", name, name))
        args = self.kb, "Де народилася Орися?", alone, {"kind": "alone"}, .99, .8
        r = {"level": "sure", "key": "Луки"}
        self.assertIs(review(*args, r), r)
        self.assertEqual(review(*args, None)["of"], ["Орися", "Долина"])


@unittest.skipUnless(Path("data/kb/compose.npz").exists() and Path("data/tok.json").exists(),
                     "requires the fitted Ukrainian store")
class Conversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = hear.hub("data/kb", "data/tok.json", memory=":memory:")
        cls.addClassCleanup(cls.h.close)

    def setUp(self):
        self.h.forget("me")
        self.h.forget("other")

    def say(self, q):
        return self.h.hear("me", q)

    def test_evidence_is_private_and_does_not_advance_frame(self):
        r = self.say("Де народився Альберт Ейнштейн?")
        self.assertEqual(r["key"], "Ульм")
        state = self.h.state("me")
        r["research"]["steps"].clear()
        proof = self.say("Звідки ти це знаєш?")["evidence"]
        self.assertIn("Ульм", proof["steps"][0]["quote"])
        proof.clear()
        self.assertTrue(self.say("Чому?")["evidence"])
        self.assertEqual(self.h.state("me"), state)
        self.assertIsNone(self.h.hear("other", "Чому?")["evidence"])
        self.assertEqual(self.say("А де він помер?")["key"], "Принстон")
        self.assertEqual(self.say("А коли?")["key"], "1955")
        self.h.restore("me", state)
        self.assertIsNone(self.say("Чому?")["evidence"])

    def test_complete_chain_and_forget(self):
        r = self.say("Яка столиця країни, де народився Ейнштейн?")
        self.assertEqual((r["key"], r["level"]), ("Берлін", "doubt"))
        steps = self.say("Джерело?")["evidence"]["steps"]
        self.assertEqual([s["key"] for s in steps], ["Ульм", "Німеччина", "Берлін"])
        self.assertTrue(all(s["events"] for s in steps))
        self.h.forget("me")
        self.assertIsNone(self.say("Чому?")["evidence"])

    def test_talk_has_priority(self):
        self.say("Де народився Альберт Ейнштейн?")
        self.assertTrue(self.say("Іра поклала ключ у шухляду.")["told"])
        self.assertIsNone(self.say("Чому?")["evidence"])
        r = self.say("Де ключ?")
        self.assertEqual(r["from"], "talk")
        self.assertIn("шухляді", r["key"])
        self.assertFalse((self.h.hear("other", "Де ключ?") or {}).get("key"))

    def test_wrong_relation_and_missing_knowledge(self):
        r = self.say("Де народився Чарлз Дікенс?")
        self.assertEqual((r["key"], r["dst"]), ("Лендпорт", None))
        r = self.say("Яка столиця Атлантиди?")
        self.assertEqual((r["key"], r["research"]["status"]), ("", "unknown"))
        self.assertTrue(self.say("Якого кольору кіт Ейнштейна?").get("clarify"))

    def test_strong_answer_and_legacy_switch(self):
        r = self.say("Яка столиця України?")
        self.assertEqual((r["key"], r["level"]), ("Київ", "sure"))
        self.assertNotIn("research", r)
        legacy = hear.hub("data/kb", "data/tok.json", research=False)
        self.addCleanup(legacy.close)
        q = "У якому році помер композитор опери «Кармен»?"
        self.assertFalse((legacy.hear("me", q) or {}).get("key"))
        self.h.forget("me")
        self.assertEqual(self.say(q)["key"], "1875")


if __name__ == "__main__":
    unittest.main()
