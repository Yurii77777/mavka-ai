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
        self.t.execute("create table witness(name text primary key, body text, ev integer)")
        for name, publisher in (("card","ukwiki"), ("lead","ukwiki"), ("wikidata","wikidata")):
            self.register(name, publisher)

    def register(self, name, publisher, origin=None):
        n = self.event("witness/" + name)
        self.t.execute("update event set origin=?,type='witness' where n=?", (json.dumps(dict(source=publisher)), n))
        self.t.execute("insert into witness values(?,?,?)", (name, json.dumps({"of":origin or name}), n))

    def evidence(self, a, f, b, source, sign=1, witness="card"):
        eid = self.event(f"{source}/{a}/{f}/{b}")
        self.t.execute("update event set origin=? where n=?", (json.dumps(dict(source=source)), eid))
        self.t.execute("insert into claim values(?,?,?,?,?,?,?,null,null,'cells')",
                       (eid, f"s{a}", f, f"s{b}", None, sign, witness))
        return eid

    def pair(self, a, f, b):
        self.edge(a, f, b)
        self.evidence(a, f, b, "ukwiki")
        return self.evidence(a, f, b, "wikidata", witness="wikidata")


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = hear.utter.Reader()

    def setUp(self):
        self.kb = World()
        self.addCleanup(self.kb.t.close)
        self.addCleanup(self.kb.g.close)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "journal.sqlite"
        self.start()

    def start(self, families=None):
        self.agent = Critical(L, Journal(self.path, families), self.reader).bind("a")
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

    def test_restart_can_verify_a_saved_derivation_without_rediscovering_it(self):
        self.kb.g.execute("delete from edge")
        self.kb.evidence(1, BIRTH, 2, "wikidata", witness="wikidata")
        self.kb.pair(2, "країна", 4)
        self.kb.pair(4, "столиця", 5)
        proof = self.learn(BIRTH, "країна")["research"]["steps"][0]["proof"]
        self.agent.close()
        with patch("dialog_research.Search.corroborated", return_value=None) as search:
            self.start()
            result = self.learn(BIRTH, "країна", "столиця")
            self.assertEqual(result["key"], "Поле")
            self.assertEqual(result["research"]["steps"][0]["proof"], proof)
            search.assert_not_called()
            self.kb.t.execute("update event set live=0 where n=1")
            self.assertEqual(self.agent.refresh(self.kb)["invalidated"], 2)
            self.assertIsNone(self.memory.current("s1", BIRTH))

    def test_revalidation_checks_local_addresses_labels_and_the_whole_support(self):
        self.kb.g.execute("delete from edge")
        self.kb.evidence(1, BIRTH, 2, "wikidata", witness="wikidata")
        self.learn(BIRTH)
        # An identical pair of stable IDs can have new local addresses or labels.
        self.kb.t.execute("update thing set num=12,title='Лани' where sid='s2'")
        self.kb.t.execute("update thing set num=2 where sid='s3'")
        self.agent.refresh(self.kb)
        step = self.memory.recall(self.kb, "s1", BIRTH)
        self.assertEqual((step["dst"], step["key"]), (12, "Лани"))
        self.kb.register("surveyor", "survey")
        self.kb.evidence(1, BIRTH, 2, "survey", witness="surveyor")
        self.agent.refresh(self.kb)
        self.assertEqual(len(self.memory.recall(self.kb, "s1", BIRTH)["origins"]), 3)
        self.start({"survey": "one", "ukwiki": "one", "wikidata": "one"})
        self.assertIsNone(self.memory.current("s1", BIRTH))

    def test_new_graph_and_new_witness_overrule_prior_derivation(self):
        self.kb.g.execute("delete from edge")
        self.kb.evidence(1, BIRTH, 2, "wikidata", witness="wikidata")
        self.learn(BIRTH)
        self.kb.edge(1, BIRTH, 3)
        self.agent.refresh(self.kb)
        self.assertIsNone(self.memory.current("s1", BIRTH))
        self.kb.g.execute("delete from edge")
        self.learn(BIRTH)
        self.kb.evidence(1, BIRTH, 3, "ukwiki", witness="lead")
        self.agent.refresh(self.kb)
        self.assertIsNone(self.memory.current("s1", BIRTH))

    def test_revision_cannot_count_the_same_proof_twice(self):
        relation = "автор"
        for a, b in [(1, 2), (2, 3), (3, 4)]:
            self.kb.pair(a, relation, b)
        self.learn(relation, relation, relation)
        self.assertEqual(len(self.memory.active_paths()), 1)
        self.kb.t.execute("""update event set live=0 where n in
            (select ev from claim where thing='s2' and concept=?)""", (relation,))
        self.kb.g.execute("delete from edge where src=2 and concept=?", (relation,))
        self.kb.pair(2, relation, 1)
        report = self.agent.refresh(self.kb)
        self.assertEqual((report["invalidated"], report["rebuilt"]), (1, 0))
        self.assertFalse(self.memory.active_paths())
        self.assertIsNotNone(self.memory.current("s1", relation))
        fresh = self.learn(relation, relation, relation)
        self.assertNotIn("inference", fresh["research"])
        self.assertFalse(self.memory.active_paths())

    def test_withdrawal_reaches_all_paths_but_not_other_proofs(self):
        self.kb.pair(2, "країна", 4)
        self.kb.pair(4, "столиця", 5)
        self.assertEqual(self.learn(BIRTH)["key"], "Луки")
        self.assertFalse(self.memory.active_paths())
        self.assertEqual(self.learn(BIRTH, "країна")["key"], "Долина")
        self.assertEqual(self.learn(BIRTH, "країна", "столиця")["key"], "Поле")
        self.assertEqual(len(self.memory.inspect()["proofs"]), 3)
        self.kb.t.execute("update event set live=0 where n=1")
        self.assertEqual(self.agent.refresh(self.kb)["invalidated"], 2)
        state = self.memory.inspect()
        self.assertFalse(any(i["active"] for i in state["conclusions"]))
        self.assertEqual(sum(p["retired"] is None for p in state["proofs"]), 2)
        self.assertFalse(self.learn(BIRTH)["key"])

    def test_rendered_chain_does_not_pass_for_a_source(self):
        answer = dict(source="Орися", answer="Орися → Луки", key="Луки", bond=BIRTH, thing=1, dst=2)
        self.kb.claim(1, BIRTH, 3)
        receipt = self.agent.commit(self.kb, "?", answer)
        self.assertEqual(receipt["status"], "conflict")
        self.assertNotIn("quote", receipt)
        self.assertFalse(self.memory.inspect()["proofs"])

    def test_valid_path_about_another_person_is_not_a_conclusion(self):
        self.kb.pair(2, "країна", 4)
        chain = [dict(thing=1, concept=BIRTH, dst=2), dict(thing=2, concept="країна", dst=4)]
        answer = dict(chain=chain, key="Долина", bond="країна")
        for named, title in [(1, "Зорі"), (3, "Орися")]:
            context = dict(complete=True, named=named, title=title)
            report = self.agent.commit(self.kb, f"Країна народження «{title}»?", answer, context)
            self.assertEqual(report["status"], "unverified")
            self.assertFalse(self.memory.active_paths())
        self.agent.commit(self.kb, "Країна народження «Орися»?", answer,
                          dict(complete=True, named=1, title="Орися"))
        self.assertEqual(len(self.memory.active_paths()), 1)

    def test_quoted_identifier_outweighs_a_fragment_only_with_unique_full_name(self):
        from dialog_research import grounded
        self.kb.t.execute("update thing set title='Гама/А' where num=1")
        context = dict(complete=True, named=3, anchors=[1], title="Гама/А")
        self.assertFalse(grounded(self.kb, context, 1))
        self.kb.t.execute("insert into name values('гама/а',1,10)")
        self.assertTrue(grounded(self.kb, context, 1))
        self.assertTrue(grounded(self.kb, dict(context, named=None), 1))
        self.assertTrue(grounded(self.kb, dict(context, anchors=[1, 3]), 1))
        for change in (dict(cls="твір"), dict(anchors=[3, 1]), dict(complete=False)):
            self.assertFalse(grounded(self.kb, dict(context, **change), 1))
        self.kb.t.execute("update thing set title='Гама/А' where num=3")
        self.assertFalse(grounded(self.kb, context, 1))
        self.kb.t.execute("update thing set title='Гама' where num=3")
        self.kb.t.execute("insert into name values('гама/а',3,1)")
        self.assertFalse(grounded(self.kb, context, 1))

    def test_graph_availability_cannot_select_a_namesake(self):
        self.kb.pair(2, "країна", 4)
        self.kb.t.execute("update thing set title='Орися (повість)' where num=3")
        chain = [dict(thing=1, concept=BIRTH, dst=2), dict(thing=2, concept="країна", dst=4)]
        answer = dict(chain=chain, key="Долина", bond="країна")
        context = dict(complete=True, named=1, anchors=[3, 1], written="Орисі")
        report = self.agent.commit(self.kb, "Країна народження Орисі?", answer, context)
        self.assertEqual(report["status"], "unverified")
        self.assertFalse(self.memory.active_paths())
        context.update(written="Орися")
        self.agent.commit(self.kb, "У якій країні народилася Орися?", answer, context)
        self.assertEqual(len(self.memory.active_paths()), 1)

    def test_new_disagreement_invalidates_old_support_and_trust(self):
        self.kb.pair(2, "столиця", 4)
        self.assertEqual(self.say("Столиця Луки — Долина.")["assessment"]["verdict"], "accepted")
        self.learn(BIRTH, "столиця")
        self.kb.evidence(2, "столиця", 5, "third")
        self.agent.refresh(self.kb)
        state = self.memory.inspect()
        self.assertEqual(state["observations"][0]["verdict"], "uncertain")
        self.assertFalse(state["conclusions"][0]["active"])
        self.assertEqual(state["trust"]["столиця"]["checked"], 0)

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
        self.assertEqual(state["trust"]["столиця"]["right"], 1)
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

    def report(self, publisher, upstream=None, *, base=None, value=4):
        witness = "reader-" + publisher
        self.kb.register(witness, publisher, base)
        n = self.kb.evidence(2, "столиця", value, publisher, witness=witness)
        cell = self.kb.event("field-" + publisher)
        parent = dict(source=publisher)
        if upstream is not None:
            parent["derived_from"] = upstream
        field = dict(thing="s2", card="index", field="f", values=[dict(thing=f"s{value}", said="label")])
        self.kb.t.execute("update event set type='field',origin=? where n=?", (json.dumps(parent), cell))
        self.kb.t.execute("insert into other values(?,?)", (cell, json.dumps(field)))
        origin = dict(source=publisher, by="kb/bonds.py", at="field-" + publisher)
        self.kb.t.execute("update event set origin=? where n=?", (json.dumps(origin), n))
        return cell

    def test_two_originals_and_their_summary_survive_renaming(self):
        self.report("lab-a")
        b = self.report("lab-b")
        self.report("digest", ["lab-a", "lab-b"])
        r = self.say("Столиця Луки — Долина.")
        self.assertEqual(r["assessment"]["verdict"], "accepted")
        self.assertEqual(r["research"]["steps"][0]["roots"], ["lab-a", "lab-b"])
        self.assertFalse(self.memory.inspect()["comparisons"])
        self.kb.t.execute("update event set live=0 where n=?", (b,))
        self.agent.refresh(self.kb)
        self.assertEqual(self.memory.inspect()["observations"][0]["verdict"], "uncertain")

    def test_one_upstream_report_cannot_complete_a_missing_edge(self):
        self.report("agency", ["bulletin"])
        self.report("paper", ["agency"])
        self.report("news", ["bulletin"])
        self.report("anonymous", [])
        self.report("echo", ["user"])
        r = self.say("Столиця Луки — Долина.")
        self.assertEqual(r["assessment"]["verdict"], "uncertain")
        self.assertFalse(self.memory.inspect()["proofs"])
        self.assertFalse(self.memory.inspect()["comparisons"])

    def test_registration_joins_readers_of_the_same_origin_and_rejects_spoofing(self):
        self.report("alpha", base="archive")
        self.report("beta", base="archive")
        self.kb.evidence(2, "столиця", 4, "forged", witness="reader-alpha")
        self.kb.edge(2, "столиця", 4)
        r = self.say("Столиця Луки — Долина.")
        self.assertEqual(r["assessment"]["verdict"], "uncertain")
        self.assertEqual(len(r["research"]["steps"][0]["origins"]), 2)
        self.assertEqual(len(r["research"]["steps"][0]["roots"]), 1)

    def test_unresolved_qualification_prevents_reuse_of_a_stale_edge(self):
        cell = self.report("lab-a")
        self.report("lab-b")
        self.kb.edge(2, "столиця", 4)
        self.assertEqual(self.say("Столиця Луки — Долина.")["assessment"]["verdict"], "accepted")
        self.kb.t.execute("""update other set body=json_set(body, '$.values[0].qualifiers',json_array('scope'))
                             where ev=?""", (cell,))
        self.agent.refresh(self.kb)
        self.assertFalse(any(p["retired"] is None for p in self.memory.inspect()["proofs"]))

    def test_independent_controls_cannot_be_replaced_by_copies(self):
        self.report("archive")
        self.report("index", ["archive"])
        self.report("survey", value=5)
        self.say("Столиця Луки — Поле.")
        self.assertFalse(self.memory.inspect()["comparisons"])
        self.report("census")
        self.say("Столиця Луки — Поле.")
        grades = self.memory.sources("столиця", ("", ""))
        self.assertEqual(grades, {"survey": dict(right=0, checked=1, rate=1/3)})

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

    def test_shared_errors_do_not_have_to_identify_the_copier(self):
        import belief
        self.kb.register("north", "station")
        self.kb.register("south", "dispatch")
        self.kb.edge(2, "столиця", 4)
        self.kb.evidence(2, "столиця", 4, "station", witness="north")
        self.kb.evidence(2, "столиця", 4, "dispatch", witness="south")
        self.kb.g.execute("create table copies(a,b,dep,ab,ba)")
        dep, ab, ba, _ = belief.copying(belief.watched({(.9, .9, .001): 10}, 100), .5)
        self.assertTrue(max(ab, ba) < .5 < ab + ba)
        self.kb.g.execute("insert into copies values('north','south',?,?,?)", (dep, ab, ba))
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
        self.assertEqual(state["conclusions"], [])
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
        self.assertEqual(state["sources"]["столиця"], {"c": dict(right=0, checked=1, rate=1/3)})
        self.assertFalse(state["proofs"])
        self.assertEqual(self.memory.sources(BIRTH, ("", "")), {})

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
        self.assertEqual(self.memory.inspect()["trust"]["столиця"]["checked"], 1)

    def test_denial_prevents_reuse_even_after_agreement(self):
        self.kb.pair(2, "столиця", 4)
        self.say("Столиця Луки — Долина.")
        self.kb.evidence(2, "столиця", 4, "third", sign=-1)
        self.agent.refresh(self.kb)
        self.assertIsNone(self.memory.recall(self.kb, "s2", "столиця"))
        self.assertEqual(self.memory.inspect()["observations"][0]["detail"]["status"], "denied")

    def test_absent_edge_needs_concordant_independent_imports(self):
        self.kb.evidence(2, "столиця", 4, "ukwiki")
        self.kb.evidence(2, "столиця", 4, "ukwiki", witness="lead")
        self.assertFalse(self.learn(BIRTH, "столиця")["key"])
        self.kb.evidence(2, "столиця", 4, "wikidata", witness="wikidata")
        r = self.learn(BIRTH, "столиця")
        self.assertEqual((r["key"], r["research"]["steps"][-1]["via"]), ("Долина", "claims"))
        self.kb.evidence(2, "столиця", 3, "third")
        self.assertEqual(self.say("Столиця Луки — Долина.")["research"]["status"], "conflict")
        self.assertFalse(self.memory.inspect()["conclusions"][0]["active"])

    def test_disabled_stage_cannot_repair_its_own_missing_edge(self):
        self.kb.pair(2, "країна", 4)
        self.assertEqual(self.learn(BIRTH, "країна")["key"], "Долина")
        self.kb.g.execute("insert into stageoff values('cells')")
        self.assertIsNone(self.memory.recall(self.kb, "s1", BIRTH))
        self.assertEqual(self.agent.refresh(self.kb)["invalidated"], 1)
        self.assertFalse(self.learn(BIRTH, "країна")["key"])
        self.kb.g.execute("delete from stageoff")
        self.assertEqual(self.learn(BIRTH, "країна")["key"], "Долина")

    def parent(self, *items):
        cell = self.kb.event("cell")
        self.kb.t.execute("update event set type='field' where n=?", (cell,))
        values = [dict(thing=f"s{i}", said=self.kb.name(i)) for i in items]
        field = dict(thing="s1", card="card", field="f", values=values)
        self.kb.t.execute("insert into other values(?,?)", (cell, json.dumps(field)))
        self.kb.t.execute("update event set origin=? where n=1",
                          (json.dumps(dict(source="ukwiki", by="kb/bonds.py", at="cell")),))
        return cell

    def test_first_value_of_a_field_cannot_decide_a_chain_or_vote_for_the_speaker(self):
        self.parent(2, 3)
        self.kb.pair(2, "країна", 4)
        report = self.learn(BIRTH, "країна")["research"]
        self.assertEqual(report["status"], "multiple")
        self.assertCountEqual(report["gap"]["alternatives"], ["Луки", "Зорі"])
        self.assertFalse(self.memory.inspect()["proofs"])
        self.kb.evidence(1, BIRTH, 2, "wikidata", witness="wikidata")
        r = self.say("Місце народження «Орися» — Луки.")
        self.assertEqual(r["assessment"]["verdict"], "uncertain")
        self.assertEqual(r["research"]["steps"][0]["roots"], ["wikidata"])

    def test_same_label_for_two_places_cannot_verify_the_operator(self):
        self.kb.pair(2, "столиця", 4)
        self.kb.t.execute("update thing set title='Долина' where num=5")
        note = self.say("Столиця Луки — Долина.")["assessment"]
        self.assertEqual((note["verdict"], note["trust"]["checked"]), ("uncertain", 0))

    def test_interrogative_and_unit_agree_and_consume_all_the_words(self):
        forms = [("якому", [("ask",)]), ("якій", [("ask",)])]
        question = "У якому році померла"
        self.assertEqual(L.complement(self.reader, question, forms, {}), "дата смерті")
        for text in ("У якій році померла", "У якому місті померла", question + " чи народилася"):
            self.assertIsNone(L.complement(self.reader, text, forms, {}))

    def test_nominal_relation_must_agree_with_an_attested_construction(self):
        forms = [("якій", [("ask",)]), ("якої", [("ask",)])]
        constructions = {"області": [(("області", "в", "якій", "лежить"), (), ("область",), None)]}
        self.assertEqual(L.complement(self.reader, "У якій області", forms, constructions), "область")
        for q in ("У якої області", "Біля якої області", "В якій області раніше", "У якій країні"):
            self.assertIsNone(L.complement(self.reader, q, forms, constructions))

    def test_a_question_can_lose_its_subject_without_losing_the_facts(self):
        self.kb.label = lambda a: "Лад" if a in (1, 3) else self.kb.name(a)
        self.kb.t.execute("update thing set title='Лад — лот' where num=1")
        self.kb.pair(2, "країна", 4)
        chain = [dict(thing=1, concept=BIRTH, dst=2), dict(thing=2, concept="країна", dst=4)]
        answer = dict(chain=chain, key="Долина", bond="країна")
        context = dict(complete=True, title="Лад", cls="лот")
        for who, title in [(3, "лот 22: Лад"), (1, "Лад — ящик")]:
            self.kb.t.execute("update thing set title='Зорі' where num=3")
            self.agent.refresh(self.kb)
            self.agent.commit(self.kb, "Країна народження лота «Лад»?", answer, context)
            self.assertEqual(len(self.memory.active_paths()), 1)
            self.kb.t.execute("update thing set title=? where num=?", (title, who))
            report = self.agent.refresh(self.kb)
            self.assertEqual((report["invalidated"], report["rebuilt"]), (1, 0))
            self.assertFalse(self.memory.active_paths())
            self.assertIsNotNone(self.memory.current("s1", BIRTH))
            self.assertIsNotNone(self.memory.current("s2", "країна"))

    def test_nested_quotes_do_not_make_an_ambiguous_title_unique(self):
        from dialog_research import grounded
        context = dict(complete=True, title="Ліхтар „Коло“", cls="балет")
        self.kb.label = lambda a: "Ліхтар «Коло»" if a == 1 else "Ліхтар „Коло“"
        self.kb.t.execute("update thing set title='Ліхтар «Коло» (балет)' where num=1")
        self.assertTrue(grounded(self.kb, context, 1))
        self.kb.t.execute("update thing set title='Ліхтар „Коло“ (балет)' where num=2")
        for subject in (1, 2):
            self.assertFalse(grounded(self.kb, context, subject))

    def test_repeated_cell_value_is_one_choice_but_unrelated_cell_is_no_support(self):
        self.parent(2, 2)
        self.assertEqual(self.learn(BIRTH)["key"], "Луки")
        self.kb.t.execute("update other set body=replace(body,'s2','s3')")
        self.assertIsNone(self.memory.recall(self.kb, "s1", BIRTH))
        self.assertFalse(self.learn(BIRTH)["key"])

    def test_withdrawn_parent_invalidates_even_a_stale_live_claim(self):
        cell = self.parent(2)
        self.kb.evidence(1, BIRTH, 2, "wikidata", witness="wikidata")
        self.kb.pair(2, "країна", 4)
        self.assertEqual(self.learn(BIRTH, "країна")["key"], "Долина")
        self.kb.t.execute("update event set live=0 where n=?", (cell,))
        self.assertIsNone(self.memory.recall(self.kb, "s1", BIRTH))
        review = self.agent.refresh(self.kb)
        self.assertEqual((review["invalidated"], review["rebuilt"]), (1, 0))
        self.assertFalse(self.learn(BIRTH)["key"])
        # Once the derived claim is gone, the remaining source can be checked again.
        self.kb.t.execute("update event set live=0 where n=1")
        self.assertEqual(self.learn(BIRTH)["key"], "Луки")

    def test_old_text_proof_never_survives_a_restart_as_a_source(self):
        self.learn(BIRTH)
        payload = self.memory.inspect()["proofs"][0]["payload"]
        payload.update(via="passage", events=["text/1"])
        with self.memory.db:
            # Legacy journals could store single-step paths.
            self.memory.db.execute("""insert into inference(owner,question,answer,path)
                values(?, 'old question', 'old key', '[1]')""", (self.memory.owner,))
            self.memory.db.execute("insert into premise values(last_insert_rowid(),1)")
            self.memory.db.execute("pragma user_version=1")
            self.memory.db.execute("update proof set payload=?", (json.dumps(payload),))
            self.memory.db.execute("update generation set revision='old reader'")
        self.agent.close()
        self.kb.t.execute("update event set live=0 where n=1")
        self.start()
        self.assertEqual(self.memory.db.execute("pragma user_version").fetchone()[0], 5)
        self.assertIsNone(self.memory.recall(self.kb, "s1", BIRTH))
        self.assertFalse(self.memory.inspect()["conclusions"][0]["active"])

    def test_legacy_path_needs_the_question_read_again_even_with_valid_sources(self):
        self.kb.pair(2, "країна", 4)
        self.learn(BIRTH, "країна")
        self.assertTrue(self.memory.active_paths())
        self.memory.db.executescript("""drop view conclusions;
            alter table inference drop column checked_plan;
            alter table inference drop column binding;
            pragma user_version=1;""")
        self.agent.close()
        self.start()
        self.assertFalse(self.memory.active_paths())
        self.assertIsNotNone(self.memory.recall(self.kb, "s1", BIRTH))
        self.learn(BIRTH, "країна")
        self.assertEqual(len(self.memory.active_paths()), 1)
        for version in (2, 3, 4):
            self.memory.db.execute(f"pragma user_version={version}")
            self.agent.close()
            self.start()
            self.assertFalse(self.memory.active_paths())
            self.learn(BIRTH, "країна")
        self.agent.close()
        self.start()
        self.assertEqual(len(self.memory.active_paths()), 1)

    def test_first_request_reports_what_the_review_changed(self):
        self.kb.pair(2, "країна", 4)
        self.learn(BIRTH, "країна")
        self.assertEqual(len(self.memory.active_paths()), 1)
        self.agent.close()

        class Reopened(World):
            d = self.tmp.name

            def close(self):
                self.t.close()
                self.g.close()

        def start(kb):
            agent = Critical(L, Journal(self.path), self.reader)
            return hear.session.Session(kb, reader=self.reader, investigator=agent)

        hub = hear.session.Hub(Reopened, start)  # a new store lacks the second step
        self.addCleanup(hub.close)
        self.assertEqual(hub.hear("a", "Перевір знання.")["invalidated"], 1)
        self.assertEqual(hub.hear("a", "Перевір знання.")["invalidated"], 0)

    def test_restart_observes_withdrawal_still_in_sqlite_wal(self):
        self.kb.pair(2, "країна", 4)
        self.kb.t.commit()
        path = Path(self.tmp.name) / "world.sqlite"
        writer = sqlite3.connect(path)
        self.addCleanup(writer.close)
        self.kb.t.backup(writer)
        writer.execute("pragma journal_mode=wal")
        writer.execute("pragma wal_autocheckpoint=0")
        self.kb.t = sqlite3.connect(path)
        self.addCleanup(self.kb.t.close)
        self.learn(BIRTH, "країна")
        self.assertEqual(len(self.memory.active_paths()), 1)
        self.agent.close()
        self.kb.t.close()
        with writer:
            writer.execute("update event set live=0 where n=1")
        self.kb.t = sqlite3.connect(path)
        self.addCleanup(self.kb.t.close)
        self.start()
        self.assertFalse(self.memory.active_paths())
        self.assertIsNone(self.agent.refresh(self.kb))

    def test_withdrawal_does_not_remove_independent_evidence(self):
        self.kb.pair(2, "столиця", 4)
        self.say("Столиця Луки — Долина.")
        self.assertTrue(self.say("Відкликаю твердження №1.")["withdrawn"])
        self.assertEqual(self.memory.inspect()["trust"]["столиця"]["checked"], 0)
        self.assertEqual(self.memory.recall(self.kb, "s2", "столиця")["key"], "Долина")

    def test_atomic_failure_while_recording(self):
        self.kb.pair(2, "столиця", 4)
        self.agent.refresh(self.kb)
        with patch.object(self.memory, "assess", side_effect=sqlite3.OperationalError("disk full")):
            with self.assertRaises(sqlite3.OperationalError):
                self.say("Столиця Луки — Долина.")
        for t in ("observation", "assessment", "proof"):
            self.assertEqual(self.memory.db.execute("select count(*) from " + t).fetchone()[0], 0)

    def test_first_person_requires_a_grammatical_reading(self):
        self.assertTrue(self.reader.needs_speaker("Як мене записали?"))
        self.assertTrue(self.reader.needs_speaker("Яка тепер адреса моя?"))
        self.assertFalse(self.reader.needs_speaker("Хто запропонував назву театру?"))
        self.assertFalse(self.reader.needs_speaker("Де побудували мережу каналів?"))

    def test_personal_and_time_qualified_inputs_are_not_ingested(self):
        for text in ("Ключ у шухляді.", "Яка столиця України?", "Столиця Франції не Париж.",
                     "Колишня столиця Франції — Ліон.", "Столиця України у 1920 році — Харків."):
            self.assertIsNone(self.say(text))
        self.assertEqual(self.memory.inspect()["observations"], [])

    def test_each_spelling_is_read_at_its_own_position(self):
        self.kb.t.execute("update thing set title='Лот/07' where num=2")
        self.kb.t.execute("update thing set title='Лот / 07' where num=4")
        self.kb.pair(2, "столиця", 4)
        for q in ("Столиця «Лот/07» — «Лот / 07».", "«Лот / 07» — столиця «Лот/07»."):
            self.assertEqual(self.say(q)["assessment"]["verdict"], "accepted")
            note = self.memory.inspect()["observations"][-1]
            self.assertEqual((note["subject"], note["object"]), ("s2", "s4"))
        self.kb.t.execute("update thing set title='Лот — 07' where num=2")
        self.say("Столиця «Лот — 07» — «Де?» (джерело — каталог).")
        note = self.memory.inspect()["observations"][-1]
        self.assertEqual((note["subject"], note["proposed"], note["basis"]), ("s2", "Де?", "каталог"))
        for malformed in ("Столиця «Лот — 07 — Дуб.", "Столиця «Лот — 07» — « ».",
                          "Столиця «Лот — 07» — «Дуб»?", "Столиця «Лот — 07» — «Дуб» або «Луг»."):
            self.assertIsNone(self.say(malformed))

    def test_exact_titles_in_quotes_preserve_spaces_and_punctuation(self):
        self.kb.t.execute("update thing set title='Луки (село)' where num=2")
        self.kb.pair(2, "столиця", 4)
        result = self.say("Столиця «Луки (село)» — «Поле».")
        self.assertEqual(result["assessment"]["verdict"], "rejected")
        note = self.memory.inspect()["observations"][0]
        self.assertEqual((note["subject"], note["object"]), ("s2", "s5"))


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

    def test_unresolved_speaker_is_not_a_world_lookup(self):
        self.h.hear("a", "Мені двадцять сім років.")
        for q in ("Я з якого міста?", "Який мій псевдонім?", "На якому березі працюю?"):
            with self.subTest(q=q):
                r = self.h.hear("a", q)
                self.assertEqual((r.get("from"), r.get("key")), ("talk", ""))
                self.assertTrue(r.get("clarify"))
        self.assertEqual(self.h.hear("a", "Скільки мені років?")["key"], "27")
        self.assertFalse(self.h.knowledge("a")["proofs"])

    def test_recipient_and_quoted_pronoun_do_not_make_a_question_private(self):
        for q in ("Хто написав роман «Ми»?", "Підкажи мені столицю Франції?"):
            with self.subTest(q=q):
                r = self.h.hear("a", q)
                self.assertNotEqual(r.get("from"), "talk")
                self.assertTrue(r.get("key"))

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
        self.assertEqual(state["trust"]["столиця"]["rate"], 1/3)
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
        self.assertEqual(state["trust"]["столиця"]["checked"], 1)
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

    def test_public_place_is_not_a_personal_fact_in_the_same_turn_or_after_restart(self):
        r = self.h.hear("a", "Альберт Ейнштейн народився у Києві.")
        self.assertNotEqual(r["assessment"]["verdict"], "accepted")
        self.assertEqual(r["assessment"]["concept"], BIRTH)
        self.assertFalse(self.h.state("a"))
        for _ in range(2):
            answer = self.h.hear("a", "Де народився Альберт Ейнштейн?") or {}
            self.assertNotEqual(answer.get("from"), "talk")
            self.assertNotIn("Києві", answer.get("key", ""))
            self.h.close()
            self.start()

    def test_operator_does_not_supply_a_premise_after_restart(self):
        self.h.hear("a", "Іра поклала ключ у шухляду.")
        for _ in range(10):
            r = self.h.hear("a", "Столиця Австралії — Сідней.")
            self.assertEqual(r["assessment"]["verdict"], "rejected")
        self.h.close()
        self.start()
        r = self.h.hear("a", "Яка столиця Австралії?")
        self.assertEqual(r["key"], "Канберра")
        response = self.h.hear("a", "Чому?")
        proof = response["evidence"]["steps"][0]
        self.assertTrue(proof["recalled"])
        self.assertEqual({s["cell"]["origin"]["source"] for s in proof["origins"]}, {"ukwiki", "wikidata"})
        for origin in proof["origins"]:
            cell = origin["cell"]
            self.assertIn(cell["origin"]["doc"], hear.words(response))
            self.assertIn(cell["field"], hear.words(response))
        state = self.h.knowledge("a")
        self.assertEqual(state["trust"]["столиця"]["checked"], 1)
        self.assertNotIn("шухляд", json.dumps(state, ensure_ascii=False))
        self.assertEqual(self.h.hear("a", "Перевір знання.")["invalidated"], 0)


if __name__ == "__main__":
    unittest.main()
