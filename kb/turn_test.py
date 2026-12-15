"""A turn may reuse reads, never a previous user's state or a failed query."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turn
from kb import KB


class Database(sqlite3.Connection):
    queries = 0
    interrupt = False
    allow_version = True

    def execute(self, sql, parameters=()):
        if sql == "pragma data_version" and not self.allow_version:
            raise sqlite3.DatabaseError("pragma disabled")
        if "bm25" in sql:
            self.queries += 1
            if self.interrupt:
                self.interrupt = False
                raise sqlite3.OperationalError("interrupted")
        return super().execute(sql, parameters)


class Reuse(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.name = Path(directory.name) / "test.sqlite"
        self.kb = KB.__new__(KB)
        self.db = self.kb.t = sqlite3.connect(self.name, factory=Database)
        self.addCleanup(self.db.close)
        self.db.execute("create virtual table f using fts5(title, body)")
        with self.db:
            self.db.execute("insert into f values('red','green')")

    def test_error_retried_empty_hit_retained_and_query_parameters_separate(self):
        @turn.scoped
        def query():
            self.db.interrupt = True
            self.assertEqual(self.kb.search(["red"]), [])
            a = self.kb.search(["red"])
            self.assertTrue(a)
            a.clear()
            self.assertTrue(self.kb.search(["red"]))
            self.assertEqual(self.kb.search(["red"], col="body"), [])
            self.assertEqual(self.kb.search(["red"], col="body"), [])
            self.assertEqual(self.kb.search(["red"], require=["blue"]), [])
            self.assertEqual(self.kb.search(["red"], n=0), [])
            self.assertEqual(self.db.queries, 5)
        query()

    def test_writes_here_and_on_another_connection_invalidate_reads(self):
        other = sqlite3.connect(self.name)
        self.addCleanup(other.close)

        @turn.scoped
        def query():
            self.assertEqual(self.kb.count(["red"]), [0])
            with other:
                other.execute("insert into f values('red','blue')")
            self.assertEqual(self.kb.count(["red"]), [0, 1])
            self.db.execute("delete from f")
            self.assertEqual(self.kb.count(["red"]), [])
            self.db.rollback()
            self.assertEqual(self.kb.count(["red"]), [0, 1])
            with self.db:
                self.db.execute("delete from f")
            self.assertEqual(self.kb.count(["red"]), [])
        query()

    def test_no_version_means_no_reuse(self):
        self.db.allow_version = False

        @turn.scoped
        def query():
            self.assertTrue(self.kb.search(["red"]))
            self.assertTrue(self.kb.search(["red"]))
            self.assertEqual(self.db.queries, 2)
        query()

    def test_nested_reads_copy_results_and_failure_ends_the_turn(self):
        self.kb.title_candidates = Mock(side_effect=lambda *a, **kw: ([2, 1], {1: .5}))

        @turn.scoped
        def nested():
            self.assertEqual(self.kb.focus(["red"]), [2, 1])
            self.assertEqual(self.kb._cov, {1: .5})
            self.kb._wide.clear()
            self.kb._cov.clear()

        @turn.scoped
        def aborted():
            nested()
            nested()
            raise ValueError("cancelled")

        with self.assertRaises(ValueError):
            aborted()
        self.assertEqual(self.kb.title_candidates.call_count, 1)
        nested()
        self.assertEqual(self.kb.title_candidates.call_count, 2)
        self.kb.focus(["red"])
        self.kb.focus(["red"])
        self.assertEqual(self.kb.title_candidates.call_count, 4)


if __name__ == "__main__":
    unittest.main()
