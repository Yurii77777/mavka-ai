"""Integration tests for learning across turns, source revisions, and restarts."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialog_research_test import Store, BIRTH, L
import hear
from critical import Critical
from learning import Journal


class World(Store):
    def __init__(self):
        super().__init__()
        self.t.executescript("""
            alter table event add column origin text default '{"source":"ukwiki"}';
            alter table event add column type text default 'claim';
            alter table event add column digest blob default X'00';
            update event set type='text' where n=1;
        """)

    def evidence(self, a, f, b, source, sign=1, witness="card"):
        eid = self.event(f"{source}/{a}/{f}/{b}")
        self.t.execute("update event set origin=? where n=?", (json.dumps(dict(source=source)), eid))
        self.t.execute("insert into claim values(?,?,?,?,?,?,?,null,null)",
                       (eid, f"s{a}", f, f"s{b}", None, sign, witness))
        return eid

    def pair(self, a, f, b):
        self.edge(a, f, b)
        self.evidence(a, f, b, "ukwiki")
        return self.evidence(a, f, b, "wikidata", witness="wikidata")


class Learning(unittest.TestCase):
    def setUp(self):
        self.kb = World()
        self.addCleanup(self.kb.t.close)
        self.addCleanup(self.kb.g.close)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "journal.sqlite"
        self.start()

    def start(self, families=None):
        self.agent = Critical(L, Journal(self.path, families)).bind("a")
        self.addCleanup(self.agent.close)
        self.agent.refresh(self.kb)
        self.memory = self.agent.memory

    def say(self, text):
        self.agent.refresh(self.kb)
        return self.agent.statement(self.kb, text)

    def learn(self, *hops):
        self.agent.refresh(self.kb)
        r = self.agent.run(self.kb, "?", 1, hops)
        self.agent.commit(self.kb, "?", r)
        return r

    def test_withdrawal_reaches_all_paths_but_not_other_proofs(self):
        self.kb.pair(2, "країна", 4)
        self.kb.pair(4, "столиця", 5)
        self.assertEqual(self.learn(BIRTH)["key"], "Луки")
        self.assertEqual(self.learn(BIRTH, "країна")["key"], "Долина")
        self.assertEqual(self.learn(BIRTH, "країна", "столиця")["key"], "Поле")
        self.assertEqual(len(self.memory.inspect()["proofs"]), 3)
        self.kb.t.execute("update event set live=0 where n=1")
        self.assertEqual(self.agent.refresh(self.kb)["invalidated"], 3)
        state = self.memory.inspect()
        self.assertFalse(any(i["active"] for i in state["conclusions"]))
        self.assertEqual(sum(p["retired"] is None for p in state["proofs"]), 2)
        self.assertFalse(self.learn(BIRTH)["key"])

    def test_new_disagreement_invalidates_old_support_and_trust(self):
        self.kb.pair(2, "столиця", 4)
        self.assertEqual(self.say("Столиця Луки — Долина.")["assessment"]["verdict"], "accepted")
        self.learn(BIRTH, "столиця")
        self.kb.evidence(2, "столиця", 5, "third")
        self.agent.refresh(self.kb)
        state = self.memory.inspect()
        self.assertEqual(state["observations"][0]["verdict"], "uncertain")
        self.assertFalse(state["conclusions"][0]["active"])
        self.assertEqual(state["trust"]["географія"]["checked"], 0)

    def test_source_replacement_regrades_original_statement(self):
        self.kb.pair(2, "столиця", 4)
        self.assertEqual(self.say("Столиця Луки — Поле.")["assessment"]["verdict"], "rejected")
        self.kb.t.execute("update event set live=0 where type='claim'")
        self.kb.g.execute("delete from edge")
        self.kb.pair(2, "столиця", 5)
        self.agent.close()
        self.start()
        state = self.memory.inspect()
        self.assertEqual(state["observations"][0]["verdict"], "accepted")
        self.assertEqual([e["verdict"] for e in state["observations"][0]["history"]],
                         ["rejected", "accepted"])
        self.assertEqual(state["trust"]["географія"]["right"], 1)
        self.assertIsNotNone(state["proofs"][0]["retired"])
        self.assertEqual(state["proofs"][-1]["payload"]["object"], "s5")

    def test_rederive_follows_corrected_intermediate_to_different_destination(self):
        self.kb.pair(2, "країна", 4)
        self.kb.pair(4, "столиця", 5)
        self.assertEqual(self.learn(BIRTH, "країна", "столиця")["key"], "Поле")
        self.kb.t.execute("update event set live=0 where id like '%/2/країна/4'")
        self.kb.g.execute("delete from edge where src=2")
        self.kb.pair(2, "країна", 3)
        self.kb.pair(3, "столиця", 2)
        status = self.agent.refresh(self.kb)
        self.assertEqual((status["invalidated"], status["rebuilt"]), (1, 1))
        paths = self.memory.inspect()["conclusions"]
        self.assertEqual([(p["answer"], p["active"]) for p in paths], [("Поле", 0), ("Луки", 1)])

    def test_ten_mirrors_are_one_vote(self):
        self.agent.close()
        self.start({f"mirror{i}": "original" for i in range(10)})
        self.kb.edge(2, "столиця", 4)
        for i in range(10):
            self.kb.evidence(2, "столиця", 4, f"mirror{i}")
        r = self.say("Столиця Луки — Долина.")
        self.assertEqual(r["assessment"]["verdict"], "uncertain")
        step = r["research"]["steps"][0]
        self.assertEqual(step["roots"], ["original"])
        self.assertEqual(len(step["origins"]), 10)
        self.assertFalse(self.memory.inspect()["comparisons"])

    def test_high_measured_dependence_collapses_families(self):
        self.kb.g.executescript("""create table copies(a,b,dep,ab,ba);
            insert into copies values('wikidata','ukwiki',.99,.85,0);""")
        self.kb.pair(2, "столиця", 4)
        result = self.say("Столиця Луки — Долина.")
        self.assertEqual(result["assessment"]["verdict"], "uncertain")
        self.assertEqual(len(result["research"]["steps"][0]["roots"]), 1)

    def test_echo_of_mavkas_research_never_trains_trust(self):
        self.kb.pair(2, "країна", 4)
        self.learn(BIRTH, "країна")
        r = self.say("Країна Луки — Долина.")
        self.assertEqual(r["assessment"]["trust"]["checked"], 0)
        self.assertTrue(self.memory.inspect()["observations"][0]["exposed"])

    def test_foreign_file_refused_before_schema_writes(self):
        path = Path(self.tmp.name) / "other.sqlite"
        db = sqlite3.connect(path)
        db.execute("create table other(x)")
        db.close()
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            Journal(path)
        self.assertEqual(before, path.read_bytes())

    def test_untrusted_teacher_and_self_cannot_confirm(self):
        self.kb.edge(2, "столиця", 4)
        self.kb.evidence(2, "столиця", 4, "teacher", witness="teacher")
        self.kb.evidence(2, "столиця", 4, "ukwiki", witness="mavka")
        r = self.say("Столиця Луки — Долина.")
        self.assertEqual(r["assessment"]["verdict"], "uncertain")
        self.assertFalse(r["key"])
        self.assertFalse(self.memory.inspect()["proofs"])

    def test_recall_and_hypotheses_are_not_sources(self):
        r = self.learn(BIRTH)
        for _ in range(5):
            second = self.learn(BIRTH)
            self.assertTrue(second["research"]["steps"][0]["recalled"])
        r["research"]["status"] = "hypothesis"
        self.agent.commit(self.kb, "another question", r)
        state = self.memory.inspect()
        self.assertEqual(len(state["conclusions"]), 1)
        self.assertEqual(len(state["proofs"]), 1)
        self.assertEqual(state["proofs"][0]["payload"]["roots"], ["ukwiki"])
        self.assertFalse(state["trust"])

    def test_imported_source_needs_two_other_independent_families(self):
        self.agent.close()
        self.start({"ukwiki": "a", "wikidata": "b", "paper": "c"})
        self.kb.pair(2, "столиця", 4)
        self.kb.evidence(2, "столиця", 5, "paper")
        self.say("Столиця Луки — Поле.")
        state = self.memory.inspect()
        self.assertEqual(state["sources"]["географія"], {"c": dict(right=0, checked=1, rate=1/3)})
        self.assertFalse(state["proofs"])
        self.assertEqual(self.memory.sources("біографія", ("", "")), {})

    def test_no_unverified_value_can_be_promoted_by_repetition(self):
        for i in range(10):
            r = self.say(f"Столиця Луки — Поле (джерело — сайт {i}).")
            self.assertEqual(r["assessment"]["verdict"], "uncertain")
        self.assertFalse(self.memory.inspect()["proofs"])
        self.assertEqual(self.memory.inspect()["observations"][9]["basis"], "сайт 9")
        self.assertFalse(self.learn(BIRTH, "столиця")["key"])

    def test_pending_report_gains_support_only_after_independent_import(self):
        self.assertEqual(self.say("Столиця Луки — Долина.")["assessment"]["verdict"], "uncertain")
        self.kb.pair(2, "столиця", 4)
        self.agent.refresh(self.kb)
        note = self.memory.inspect()["observations"][0]
        self.assertEqual([e["verdict"] for e in note["history"]], ["uncertain", "accepted"])
        self.assertEqual(self.learn(BIRTH, "столиця")["key"], "Долина")
        self.assertEqual(self.memory.inspect()["trust"]["географія"]["checked"], 1)

    def test_denial_prevents_reuse_even_after_agreement(self):
        self.kb.pair(2, "столиця", 4)
        self.say("Столиця Луки — Долина.")
        self.kb.evidence(2, "столиця", 4, "third", sign=-1)
        self.agent.refresh(self.kb)
        self.assertIsNone(self.memory.recall(self.kb, "s2", "столиця"))
        self.assertEqual(self.memory.inspect()["observations"][0]["detail"]["status"], "denied")

    def test_text_and_reverse_claim_must_agree_even_without_forward_edge(self):
        self.kb.sentences = ["Чоловік — Луки."]
        self.kb.evidence(4, "дружина", 1, "ukwiki")
        result = self.say("Чоловік Орися — це Луки.")
        self.assertEqual(result["research"]["status"], "conflict")
        self.assertFalse(self.memory.inspect()["proofs"])

    def test_withdrawal_does_not_remove_independent_evidence(self):
        self.kb.pair(2, "столиця", 4)
        self.say("Столиця Луки — Долина.")
        self.assertTrue(self.say("Відкликаю твердження №1.")["withdrawn"])
        self.assertEqual(self.memory.inspect()["trust"]["географія"]["checked"], 0)
        self.assertEqual(self.memory.recall(self.kb, "s2", "столиця")["key"], "Долина")

    def test_atomic_failure_while_recording(self):
        self.kb.pair(2, "столиця", 4)
        self.agent.refresh(self.kb)
        with patch.object(self.memory, "assess", side_effect=sqlite3.OperationalError("disk full")):
            with self.assertRaises(sqlite3.OperationalError):
                self.say("Столиця Луки — Долина.")
        for t in ("observation", "assessment", "proof"):
            self.assertEqual(self.memory.db.execute("select count(*) from " + t).fetchone()[0], 0)

    def test_personal_and_time_qualified_inputs_are_not_ingested(self):
        for text in ("Ключ у шухляді.", "Яка столиця України?", "Столиця Франції не Париж.",
                     "Колишня столиця Франції — Ліон.", "Столиця України у 1920 році — Харків."):
            self.assertIsNone(self.say(text))
        self.assertEqual(self.memory.inspect()["observations"], [])


@unittest.skipUnless(Path("data/kb/compose.npz").exists(), "needs the fitted Ukrainian store")
class Live(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.sqlite"
        self.start()

    def start(self):
        self.h = hear.hub("data/kb", "data/tok.json", memory=self.path)
        self.addCleanup(self.h.close)

    def test_operator_is_fallible_and_history_is_private(self):
        for _ in range(3):
            r = self.h.hear("a", "Столиця Австралії — Сідней.")
            self.assertEqual((r["assessment"]["verdict"], r["key"]), ("rejected", "Канберра"))
            self.assertIn("На чому", hear.words(r))
        self.assertEqual(self.h.hear("a", "Яка столиця Австралії?")["key"], "Канберра")
        self.assertEqual(self.h.hear("a", "Чому?")["evidence"]["steps"][0]["roots"], ["ukwiki", "wikidata"])
        self.h.close()
        self.start()
        state = self.h.knowledge("a")
        self.assertEqual(len(state["observations"]), 3)
        self.assertEqual(state["trust"]["географія"]["rate"], 1/3)
        self.assertTrue(state["observations"][0]["at"])
        self.assertEqual(len(state["proofs"]), 1)
        self.assertFalse(self.h.knowledge("b")["observations"])
        self.assertFalse(self.h.hear("b", "Відкликаю твердження №1.")["withdrawn"])
        self.assertTrue(self.h.hear("a", "Відкликаю твердження №1.")["withdrawn"])
        self.h.forget("a")
        self.assertFalse(self.h.knowledge("a")["proofs"])

    def test_follow_up_citation_keeps_speaker_and_is_not_a_new_vote(self):
        self.h.hear("a", "Столиця Австралії — Сідней.")
        self.h.hear("a", "Чому?")
        r = self.h.hear("a", "Джерело — учорашня розмова.")
        self.assertTrue(r["citation"])
        self.assertEqual(r["assessment"]["verdict"], "rejected")
        self.assertEqual(len(r["research"]["steps"][0]["roots"]), 2)
        state = self.h.knowledge("a")
        self.assertEqual(state["observations"][0]["citations"][0]["body"], "учорашня розмова.")
        self.assertEqual(state["trust"]["географія"]["checked"], 1)
        self.h.knowledge(1)
        with self.assertRaises(TypeError):
            self.h.knowledge(True)

    def test_trust_is_per_domain_and_excludes_the_current_question(self):
        for x in ("Столиця України — Київ.", "Париж — столиця Франції."):
            self.assertEqual(self.h.hear("a", x)["assessment"]["verdict"], "accepted")
        r = self.h.hear("a", "Столиця Австралії — Сідней.")
        self.assertEqual(r["assessment"]["prior"]["rate"], .75)
        self.assertEqual(r["assessment"]["verdict"], "challenged")
        r = self.h.hear("a", "Альберт Ейнштейн народився у 1920 році.")
        self.assertEqual(r["assessment"]["prior"]["rate"], .5)
        self.assertNotEqual(r["assessment"]["verdict"], "accepted")

    def test_new_inference_after_restart_without_reading_passages_again(self):
        self.h.hear("a", "Іра поклала ключ у шухляду.")
        self.assertEqual(self.h.hear("a", "Де народився Альберт Ейнштейн?")["key"], "Ульм")
        self.h.close()
        self.start()
        with patch("dialog_research.Search.passages", side_effect=AssertionError("read twice")):
            r = self.h.hear("a", "Яка столиця країни, де народився Ейнштейн?")
        self.assertEqual((r["key"], r["level"]), ("Берлін", "doubt"))
        self.assertTrue(r["research"]["steps"][0]["recalled"])
        self.assertEqual(self.h.hear("a", "Чому?")["evidence"]["steps"][0]["proof"], 1)
        self.assertNotIn("шухляд", json.dumps(self.h.knowledge("a"), ensure_ascii=False))
        self.assertEqual(self.h.hear("a", "Перевір знання.")["invalidated"], 0)


if __name__ == "__main__":
    unittest.main()
