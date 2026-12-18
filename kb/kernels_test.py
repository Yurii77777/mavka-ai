"""Exercise the same contracts with MAVKA_KERNELS=python, c and check."""
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disk
import kernels
import spread
from kb import KB


class NumericKernels(unittest.TestCase):
    def test_sparse_ids_reconstruct_the_original_sequence(self):
        rng = np.random.default_rng(143)
        alphabet = [0, 1, 255, 256, 65536, 2**24, 2**31 - 1]
        for n in (0, 1, 34, 10009):
            ids = np.asarray(rng.choice(alphabet, n), np.int32)
            for numbers in (ids, ids[::-2], ids.astype(">i4"), ids.astype(np.int64) + 2**32):
                cols, inverse = kernels.columns(numbers)
                self.assertEqual(cols.dtype, np.int64)
                self.assertEqual(cols.tolist(), sorted(set(numbers.tolist())))
                np.testing.assert_array_equal(cols[inverse], numbers)

    def test_order_and_duplicate_contributions_in_both_passes(self):
        calls = []
        class Graph:
            def step(self, a):
                calls.append(a)
                weights = [1e16] if a == 7 else [1., 1.]
                return np.full(len(weights), 3, np.int32), np.array(weights)

        first = [(0, 0, "", 1., [(7, 1.), (8, 1.)])]
        second = [(0, 0, "", 1., [(8, 1.), (7, 1.)])]
        plan = spread._Projection(Graph(), first, [7, 7, 8])
        self.assertEqual(plan.cols.tolist(), [3, 7, 8])
        self.assertEqual(plan.extra.tolist(), [1, 1, 2])
        self.assertEqual(plan.light(first)[1].tolist(), [[1e16, 0., 0.]])
        self.assertEqual(plan.light(second)[1].tolist(), [[1e16 + 2., 0., 0.]])
        self.assertEqual(calls, [7, 8])
        self.assertEqual(spread.Spread.light(Graph(), [], [7])[1].shape, (0, 0))

    def test_packed_sets_keep_exact_bytes_and_repeated_rows(self):
        items = ["коло", "é", "é", "東京"]
        a, b = ("\0".join(group).encode() for group in (items[:3], items[3:]))
        buf = np.frombuffer(a + b, np.uint8)
        offsets = np.array([0, len(a), len(buf), len(buf)], np.uint64)
        mask = np.ones(3, np.uint8)
        rows = np.array([1, 0, 2, 1], np.int32)
        query = {items[i].encode() for i in (0, 1, 3)}
        counts = kernels.overlaps(rows, offsets, mask, buf, query)
        self.assertEqual(counts.tolist(), [[1, 0], [2, 1], [0, 0], [1, 0]])
        self.assertEqual(kernels.overlaps(rows, offsets, mask, buf, set()).tolist(),
                         [[0, 1], [0, 3], [0, 0], [0, 1]])

    def test_unusable_packed_rows_request_ordinary_lookup(self):
        ids = np.array([0], np.int32)
        off = np.array([0, 1], np.uint64)
        live = np.ones(1, np.uint8)
        data = np.frombuffer(b"x", np.uint8)
        for row, offsets, present, terms in [
            (ids - 1, off, live, {b"x"}), (ids + 1, off, live, {b"x"}),
            (ids, off[:1], live, {b"x"}), (ids, off + 1, live, {b"x"}),
            (ids, off[::-1].copy(), live, {b"x"}), (ids, off, live - 1, {b"x"}),
            (ids, off, live, {b"x\0y"}), (ids, off.view(np.int64), live, {b"x"})
        ]:
            self.assertIsNone(kernels.overlaps(row, offsets, present, data, terms))

    def test_automatic_fallback_and_explicit_native_request(self):
        for problem in (OSError("missing"), AttributeError("incompatible")):
            with patch.object(kernels.ct, "CDLL", side_effect=problem):
                self.assertIsNone(kernels._load("auto"))
                with self.assertRaises(RuntimeError):
                    kernels._load("c")
        with self.assertRaises(ValueError):
            kernels._load("typo")

    def test_check_rejects_silent_fallback_on_supported_inputs(self):
        lib = Mock()
        lib.mavka_columns_v1.return_value = lib.mavka_overlaps_v1.return_value = 0
        rows = np.array([0], np.int32)
        with patch.object(kernels, "_LIB", lib), patch.object(kernels, "MODE", "check"):
            self.assertEqual(kernels.columns(rows - 1)[0].tolist(), [-1])
            with self.assertRaises(ArithmeticError):
                kernels.columns(rows)
            with self.assertRaises(ArithmeticError):
                kernels.overlaps(rows, np.array([0, 1], np.uint64), np.ones(1, np.uint8),
                                 np.frombuffer(b"x", np.uint8), {b"x"})


class TitleSelection(unittest.TestCase):
    def test_disk_and_plain_index_agree_on_scores_order_and_coverage(self):
        titles = {0: "якір", 3: "якір ліс", 6: "ліс сніг якір", 7: "ліс ліс", 9: "ліс гори"}
        with tempfile.TemporaryDirectory() as d:
            db = sqlite3.connect(str(Path(d) / "kb.sqlite"))
            self.addCleanup(db.close)
            db.execute("create table art(id integer primary key, title text, np integer)")
            db.executemany("insert into art values(?,?,1)", titles.items())
            db.commit()
            disk.make_titles(d, str.split, str.lower, re.compile(r"\w+"))
            handle, index, stems, counts = disk.titles(d)
            self.addCleanup(handle.close)
            model = KB.__new__(KB)
            model.idf = lambda token: 0.7 if token == "ліс" else 1.2
            unpacked = {i: tuple(dict.fromkeys(t.split())) for i, t in titles.items()}
            for ordered in (False, True):
                args = ["ліс", "якір", "ліс"]
                model._ti = (index, unpacked, counts)
                ref = model.title_scores(args, ordered=ordered)
                model._ti = (index, stems, counts)
                got = model.title_scores(args, ordered=ordered)
                self.assertEqual(set(got[0]), {0, 3, 6, 7})
                for a, b in zip(ref, got):
                    self.assertEqual(list(a.items()), list(b.items()))


if __name__ == "__main__":
    unittest.main()
