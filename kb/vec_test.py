"""The threshold must not affect which words win a tie at the cutoff."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vec


class Neighbors(unittest.TestCase):
    def test_same_indices_as_sorting_every_word(self):
        rng = np.random.default_rng(194)
        scores = [[], [0.8], [1, 0.9, 0.9, 0.1], [np.nan, -np.inf, np.inf, 0.72, -0.0, 0.0]]
        for n in (7, 32, 1031):
            row = rng.uniform(-1, 1, n)
            scores.extend([row, row.round(1), [0.72] * n])
        for row in scores:
            v = np.asarray(row, np.float32)
            order = np.argsort(-v)
            for k in (0, 1, 3, 8, len(v) + 1):
                for tau in (0.72, 0.72000003, 1.5, -np.inf, 0.0):
                    def kept(indices):
                        return [i for i in indices if v[i] >= tau]
                    self.assertEqual(kept(vec._neighbors(v, k, tau)), kept(order[:k + 1]))

    def test_skip_query_and_respect_the_requested_vocabulary(self):
        model = vec.Vec.__new__(vec.Vec)
        model.words = ["self", "a", "b"]
        model.d = None
        model.wv = np.array([[1.], [.75], [.875]], np.float32)
        model.word = lambda w: (model.wv[0], 1.)
        with patch.object(vec.disk, "unit_rows", lambda d, w, n, fn: w[:n]):
            self.assertEqual(model.close("SELF", k=1, top=2), [("a", .75)])
            self.assertEqual(model.close("SELF", k=1, top=3), [("b", .875)])
            self.assertEqual(model.close("self", k=2, top=2), [("a", .75)])


if __name__ == "__main__":
    unittest.main()
