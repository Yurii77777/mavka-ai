from datetime import date
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portrait import Portrait, elapsed
import typed


class Records(unittest.TestCase):
    def test_paths_follow_ids_and_withdrawal(self):
        def label(key, name):
            return {"type": "thing", "thing": key, "title": name, "label": name}

        def field(key, value):
            return {"type": "claim", "thing": "@self", "concept": key,
                    "value": value, "key": str(next(iter(value.values()))),
                    "stage": "example", "witness": "teacher"}

        rows = [typed.event("a", "lab", label("@self", "same")),
                typed.event("b", "lab", label("b", "same")),
                typed.event("c", "lab", {"type": "concept", "concept": "parent", "kind": "name"}),
                typed.event("d", "lab", field("parent", {"thing": "b"}))]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "profile.jsonl"

            def read(*extra):
                path.write_text("".join([*rows, *extra]))
                return Portrait([path])

            p = read()
            self.assertEqual(p.read("parent.name").by, ("d", "b"))
            self.assertEqual(p.one("name"), p.one("parent.name"))
            q = read(typed.event("e", "lab", label("b", "second"), op="replace", target="b"))
            self.assertEqual(q.one("parent.name"), "second")
            self.assertEqual(p.one("parent.name"), "same")
            self.assertEqual(q.read("parent.name").by, ("d", "e"))
            q.source("e").clear()
            self.assertEqual(q.source("e")["source"], "lab")
            with self.assertRaises(KeyError):
                read(typed.event("f", "lab", op="withdraw", target="d")).read("parent.name")
            with self.assertRaises(ValueError):
                read(typed.event("g", "lab", field("parent", {"thing": "@self"})))

    def test_calendar_months_and_anniversaries(self):
        for start, end, expected in [
                ("2026-12-02", "2026-12-02", (0, 0, 0)),
                ("2026-12-02", "2026-12-15", (0, 0, 13)),
                ("2026-12-02", "2027-01-01", (0, 0, 30)),
                ("2026-12-02", "2027-12-01", (0, 11, 29)),
                ("2026-12-02", "2027-12-02", (1, 0, 0)),
                ("2000-02-29", "2001-02-28", (1, 0, 0)),
                ("2024-01-31", "2024-03-01", (0, 1, 1))]:
            self.assertEqual(elapsed(date.fromisoformat(start), date.fromisoformat(end)), expected)
        with self.assertRaises(ValueError):
            elapsed(date(2027, 1, 1), date(2026, 12, 31))


if __name__ == "__main__":
    unittest.main()
