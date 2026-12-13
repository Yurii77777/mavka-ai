"""Offline contract tests plus optional conversation tests on the installed Ukrainian store."""
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
import compose
from common import stems
from dialog_research import Investigator, requested

L = hear.language
BIRTH = "місце народження"


class Store:
    def __init__(self):
        self.t = sqlite3.connect(":memory:")
        self.g = sqlite3.connect(":memory:")
        self.g.execute("create table edge(src, concept, dst, key, who, p, fact)")
        self.g.execute("create table stageoff(name text primary key)")
        self.t.executescript("""
            create table thing(sid, num, title, p0, np);
            create view art as select sid, num as id, title, p0, np from thing;
            create table name(name, art, n);
            create table event(n integer primary key, id, live, thing,
                origin text default '{"source":"ukwiki"}', type text default 'claim', digest blob default X'00');
            create table other(ev integer primary key, body text);
            create table claim(ev, thing, concept, obj, held, sign, witness, valid_from, valid_to, stage);
            create table link(ev, src, dst, n);
        """)
        self.t.executemany("insert into thing values(?,?,?,?,?)",
                           [(f"s{i}", i, title, 0, int(i == 1))
                            for i, title in enumerate(["Орися", "Луки", "Зорі", "Долина", "Поле"], 1)])
        self.claim(1, BIRTH, 2)
        self.edge(1, BIRTH, 2)

    def graph(self):
        return self.g

    def name(self, a):
        return self.t.execute("select title from thing where num=?", (a,)).fetchone()[0]

    label = name

    def titleindex(self):
        index = {}
        for n, title in self.t.execute("select num, title from thing"):
            for term in stems(title):
                index.setdefault(term, []).append(n)
        return index, None, None

    def sents(self, i):
        raise AssertionError("a research turn cannot read raw articles")

    def concept_types(self):
        return {k: "name" for k in [BIRTH, "країна", "столиця", "чоловік", "автор"]}

    def event(self, key, live=1):
        return self.t.execute("insert into event(id,live) values(?,?)", (key, live)).lastrowid

    def claim(self, a, f, b, sign=1, live=1):
        n = self.event(f"{a}/{f}/{b}", live)
        self.t.execute("insert into claim values(?,?,?,?,?,?, 'card',null,null,'cells')",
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
        self.assertEqual([s["via"] for s in steps], ["graph"] * 3)
        self.assertEqual(steps[0]["events"], [f"1/{BIRTH}/2"])
        self.assertEqual(steps[1]["events"], ["2/країна/4"])
        self.assertEqual([s["object"] for s in steps[:-1]], [s["subject"] for s in steps[1:]])

    def test_intermediate_is_never_the_answer(self):
        r = self.lookup(BIRTH, "країна")
        self.assertFalse(r["key"])
        self.assertEqual(r["research"]["gap"]["title"], "Луки")
        self.kb.t.execute("update claim set obj=null,held='луки' where ev=1")
        self.kb.g.execute("update edge set dst=null where src=1")
        r = self.lookup(BIRTH, "країна")
        self.assertEqual((r["key"], r["research"]["status"]), ("", "unlinked"))

    def test_withdrawn_claim_and_stale_edge(self):
        self.kb.t.execute("update event set live=0")
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "unknown")

    def test_competing_live_claim_and_explicit_denial(self):
        self.kb.claim(1, BIRTH, 3)
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "conflict")
        self.kb.claim(1, BIRTH, 2, sign=-1)
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "denied")

    def test_reverse_claim_is_not_a_forward_fact(self):
        self.kb.claim(2, "дружина", 1)
        self.assertEqual(self.lookup("чоловік")["research"]["status"], "unknown")

    def test_neighbours_propose_reverse_links_do_not_prove(self):
        for a in range(1, 6):
            self.kb.claim(a, "серія", 9)
            if a != 1:
                self.kb.claim(a, "автор", 4 if a < 4 else 5)
        self.kb.link(5, 1, live=0)
        self.assertFalse(self.lookup("автор")["key"])
        self.kb.link(4, 1)
        r = self.lookup("автор")
        self.assertEqual((r["key"], r["research"]["status"], r["dst"]), ("", "unknown", None))
        self.assertFalse(self.lookup("автор", "країна")["key"])
        self.kb.link(5, 1)
        self.assertFalse(self.lookup("автор")["key"])

    def test_truncated_evidence_does_not_count_as_consensus(self):
        for _ in range(16):
            self.kb.claim(1, BIRTH, 2)
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "budget")

    def test_deadline_does_not_poison_next_turn(self):
        self.assertEqual(self.lookup(BIRTH, seconds=0)["research"]["status"], "budget")
        for db in (self.kb.t, self.kb.g):
            db.execute("with recursive t(i) as (values(0) union all select i+1 from t where i<5000) select sum(i) from t").fetchone()
        self.assertEqual(self.lookup(BIRTH)["key"], "Луки")

    def test_untyped_text_cannot_fill_a_gap(self):
        self.kb.t.execute("delete from claim")
        self.assertEqual(self.lookup(BIRTH)["research"]["status"], "unknown")
        self.assertFalse(L.asks_why("Чому сонце світить?"))

    def test_missing_outer_predicate_does_not_return_partial_chain(self):
        self.kb._paths = []
        self.kb.asked = lambda q, a: (None, 0)
        stopped = {"key": "", "level": "none"}
        r = Investigator(L).run(self.kb, "?", 1, [BIRTH, None], "?", stopped)
        self.assertIs(r, stopped)

    def test_class_can_qualify_a_name_but_can_hide_a_hop_above_a_chain(self):
        self.kb._runs = {"class": [(("class",), (), (), (("kind",), "group"))],
                         "hop": [(("hop",), (), ("relation",), None)]}
        for words, expected in (("hop class name", True), ("class hop name", False)):
            memo = {1: None, 2: (3, [(1, 1)], 1)}
            [(_, _, hops, _, complete)] = compose.lay(self.kb, words.split(), 0, memo)
            self.assertEqual((hops, complete), (("relation",), expected))

    def test_class_belongs_to_the_name_before_following_any_edges(self):
        from dialog_research import grounded
        self.kb.label = lambda a: "Лад"
        context = dict(title="Лад", cls="лот", complete=True, named=1, anchors=[1])
        for a, title in enumerate(("Лад — лот", "ящик: Лад", "лот 2 / Лад"), 1):
            self.kb.t.execute("update thing set title=? where num=?", (title, a))
            self.assertEqual(grounded(self.kb, context, 1), a != 3)
        self.assertEqual(compose.qualified(self.kb, "Лад", "ящик"), [2])

    def test_outer_term_must_cover_the_whole_request(self):
        self.kb.asked = lambda q, a: ("столиця", .99)
        self.kb.forms = lambda q: [("яка", [("ask",)])]
        self.kb._paths = [dict(concept="столиця", word=stems("столиця")[0], v=.99)]
        self.assertEqual(requested(self.kb, "Яка столиця", 1), "столиця")
        self.assertIsNone(requested(self.kb, "Яка столиця країни", 1))

    def test_sql_error_is_not_evidence(self):
        self.kb.g.execute("drop table edge")
        r = self.lookup(BIRTH)
        self.assertEqual((r["key"], r["research"]["status"]), ("", "unavailable"))

    def test_protect_answers_abstentions_and_questions_without_a_plan(self):
        review = Investigator(L).review
        args = self.kb, "Де народилася Орися?", SimpleNamespace(named=1), {"kind": "alone"}, .99, .8
        for r in (None, {"clarify": True}, {"cannot": "time"}, {"level": "sure", "key": "Луки"},
                  {"level": "none", "key": "Луки"}, {"level": "doubt", "key": "Зорі"}):
            self.assertIs(review(*args, r), r)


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
        r = self.say("Яка столиця Австралії?")
        self.assertEqual(r["key"], "Канберра")
        state = self.h.state("me")
        proof = self.say("Звідки ти це знаєш?")["evidence"]
        self.assertEqual(proof["steps"][0]["key"], "Канберра")
        proof.clear()
        self.assertTrue(self.say("Чому?")["evidence"])
        self.assertEqual(self.h.state("me"), state)
        self.assertIsNone(self.h.hear("other", "Чому?")["evidence"])
        self.h.restore("me", state)
        self.assertIsNone(self.say("Чому?")["evidence"])

    def test_talk_has_priority(self):
        self.say("Де народився Альберт Ейнштейн?")
        self.assertTrue(self.say("Іра поклала ключ у шухляду.")["told"])
        self.assertIsNone(self.say("Чому?")["evidence"])
        r = self.say("Де ключ?")
        self.assertEqual(r["from"], "talk")
        self.assertIn("шухляді", r["key"])
        self.assertFalse((self.h.hear("other", "Де ключ?") or {}).get("key"))

    def test_public_question_keeps_its_frame_without_creating_private_things(self):
        plain = hear.hub("data/kb", "data/tok.json", research=False)
        self.addCleanup(plain.close)
        for q in ("Яка столиця України?", "Де народився Чарлз Дікенс?",
                  "Яка столиця Атлантиди?", "Якого кольору кіт Ейнштейна?",
                  "У якому році помер композитор опери «Кармен»?"):
            with self.subTest(q=q):
                self.h.forget("me")
                plain.forget("me")
                self.assertEqual(self.say(q), plain.hear("me", q))
                before = plain.state("me")
                # Without private entries the public frame list is the entire state.
                self.assertEqual(self.h.state("me"), before["frames"] if isinstance(before, dict) else before)
        self.assertIsNone(plain.knowledge("me"))

    def test_a_named_work_can_resolve_an_unbound_noun_but_not_a_private_one(self):
        r = self.say("Де народився автор роману «Воно»?")
        self.assertTrue(r["key"])
        steps = self.say("Чому?")["evidence"]["steps"]
        self.assertEqual([(s["title"], s["concept"]) for s in steps],
                         [("Воно (роман)", "автор"), ("Стівен Кінг", BIRTH)])
        self.assertEqual(steps[0]["object"], steps[1]["subject"])
        self.assertTrue(all(s["origins"] for s in steps))
        self.assertFalse((self.say("Де мій телефон?") or {}).get("key"))
        self.assertIsNone(self.say("Чому?")["evidence"])


if __name__ == "__main__":
    unittest.main()
