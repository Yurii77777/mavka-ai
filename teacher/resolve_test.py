"""Changes to a private graph must not rewrite the question."""
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goal_exam as run
import goal
import meaning
import resolve
from uncertainty import decide


class ReadingTest(unittest.TestCase):
    def test_new_objects_and_renamed_actions(self):
        def pair(left, right):
            return {left: meaning.Candidate((1.,), "", frozenset(["m"])),
                    right: meaning.Candidate((1.,), "", frozenset(["n"]))}

        rank = meaning.fit((action, pair(i, i+1), i+j) for i in range(20)
                           for j, action in enumerate(["op", "inverse"]))
        other = pair("new", "other")
        self.assertEqual(decide(rank("op", other)).subject, "new")
        self.assertEqual(decide(rank("inverse", other)).subject, "other")
        self.assertIsNone(decide(rank("unseen", other)).subject)
        self.assertEqual(rank("op", other), rank("op", dict(reversed(other.items()))))
        self.assertEqual(meaning.fit([])("op", other), {None: 1.})

    def setUp(self):
        self.db = db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            create table composition(eid integer primary key, stage, q, anchor);
            create table edge(src, concept, dst, key, val, p, fact, n);
            create table name(name, art, n);
            create table many(concept);
            insert into name values ('луна',1,8), ('луна',2,8);
            insert into edge values (1,'f',3,'t','t',1,1,1), (2,'f',4,'t','t',1,1,1),
                                     (3,'g',null,'v','v',1,1,1), (4,'g',null,'v','v',1,1,1);
        """)
        self.kb = SimpleNamespace(graph=lambda: db, names=lambda: db, qterms=str,
                                  title_scores=lambda terms: ({}, {}), concept_types=dict,
                                  name=lambda a: f"Луна {a}", label=lambda a: "Луна",
                                  referent=lambda a: None)
        self.q = "Де Луна?"
        self.path = ("f", "g")
        self.reader = SimpleNamespace(word=lambda w, first: [])

    def reader_for(self, p, price=None):
        # Fix only the learned predictions. Use real retrieval, execution,
        # proof recheck and decision code. An answer-based prior is forbidden.
        def rank(operation, pool):
            self.assertEqual(set(pool), {1, 2})
            return {1: p, 2: 1.-p, None: 0.}
        verify = lambda *args: goal.Decision("accept", .1)
        plan = lambda text: (self.path, None)
        self.enterContext(patch.object(run.exam.compose, "answer", side_effect=AssertionError))
        with (patch.object(run.exam.utter, "Reader", return_value=self.reader),
              patch.object(run, "lessons", return_value=[]),
              patch.object(run, "policies", return_value=(None, None)),
              patch.object(run, "models", return_value=(plan, verify)),
              patch.object(meaning, "fit", return_value=rank)):
            return run.train(self.kb, resolve_subject=True, ask_cost=price)

    def test_withdraw_and_restore_a_premise_with_an_identical_rival_answer(self):
        ask = self.reader_for(.85)
        first = ask(self.q)
        self.assertEqual(first["key"], "v")
        self.db.execute("delete from edge where src=3")
        gap = ask(self.q)
        for k in ("anchor", "hypotheses", "route", "outside"):
            self.assertEqual(gap[k], first[k])
        self.assertEqual(gap["gap"], dict(thing=3, concept="g", reason="missing", alternatives=0))
        self.assertIsNone(gap["proof"])
        self.assertIsNone(gap["key"])
        self.db.execute("insert into edge values (3,'g',null,'fresh','fresh',1,1,1)")
        self.assertEqual(ask(self.q)["key"], "fresh")

    def test_competing_values_duplicates_and_loss_of_a_link(self):
        ask = self.reader_for(.9)
        self.db.execute("insert into edge select * from edge where src=1")
        self.assertEqual(ask(self.q)["key"], "v")
        self.db.execute("insert into edge values (1,'f',5,'t','t',1,1,1)")
        self.assertEqual(ask(self.q)["gap"]["reason"], "conflict")
        self.db.execute("insert into many values ('f')")
        self.assertEqual(ask(self.q)["gap"]["reason"], "multiple")
        self.db.execute("delete from edge where dst=5")
        self.db.execute("update edge set p=0.5 where src=1")
        self.assertEqual(ask(self.q)["gap"]["reason"], "weak")
        self.db.execute("update edge set p=1, dst=null where src=1")
        self.assertEqual(ask(self.q)["gap"]["reason"], "unlinked")

    def test_clarify_only_if_a_reply_can_help_and_never_remember_it_as_a_fact(self):
        ask = self.reader_for(.5, .05)
        before = self.db.total_changes
        pending = ask(self.q)
        self.assertEqual(pending["reason"], "clarify")
        self.assertEqual(pending["clarification"]["choices"], ["Луна 1", "Луна 2"])
        self.assertEqual(ask(self.q, reply="Луна 2")["proof"][0]["thing"], 2)
        self.assertEqual(ask(self.q, reply="v"), pending)
        self.assertEqual(ask(self.q), pending)
        self.assertEqual(self.db.total_changes, before)
        self.db.execute("delete from edge where src=3")
        remaining = ask(self.q)
        self.assertEqual(remaining["clarification"]["choices"], ["Луна 2"])
        self.assertEqual(remaining["hypotheses"], pending["hypotheses"])
        self.assertIsNone(remaining["anchor"])
        self.db.execute("delete from edge where src=4")
        self.assertEqual(ask(self.q)["reason"], "unresolved_subject")
        self.path = ()
        self.assertEqual(ask(self.q)["reason"], "no_plan")

    def test_names_and_descriptions_are_read_again(self):
        search = resolve.index(self.kb, run.descriptions(self.reader))
        before = search(self.q)
        self.db.execute("delete from name where art=1")
        self.db.execute("insert into edge values (2,?,null,'u',null,null,0,1)", (resolve.IS,))
        after = search(self.q)
        self.assertEqual(set(after), {2})
        self.assertEqual(after[2].descriptors, frozenset(["u"]))
        self.assertNotEqual(after[2].features, before[2].features)

    def test_title_index_order_does_not_break_ties(self):
        scores = {1: 2., 2: 2.}
        self.kb.title_scores = lambda terms: (scores, {})
        search = resolve.index(self.kb, run.descriptions(self.reader))
        first = search(self.q)
        scores = {2: 2., 1: 2.}
        self.assertEqual(first, search(self.q))
        self.assertEqual(first[1], first[2])
        tied = [(i, 1.) for i in range(run.exam.compose.POOL + 1)]
        self.assertEqual(resolve.shortlist(tied), [])
        self.assertEqual(resolve.shortlist([("lead", 2.)] + tied), [("lead", 2.)])

    def test_a_quoted_mention_uses_the_whole_name(self):
        seen = []
        def lookup(name):
            seen.append(name)
            return [(7, 1)]
        phrase = "А Б В Г Д Е Є Ж З"
        self.assertIn(7, resolve.mentions(f"де «{phrase}»?", lookup))
        self.assertEqual(seen, [phrase.lower()])


if __name__ == "__main__":
    unittest.main()
