import unittest
import numpy as np
from detectors import TrackSearch, matches
from predict import threshold, passing
from generate import inject


class SearchTest(unittest.TestCase):
    def test_both_drift_directions(self):
        search = TrackSearch()
        for slope in (-12, -3, 0, 8, 14):
            x = np.random.default_rng(73).normal(size=(16, 128)).astype("f4")
            x[np.arange(16), 54 + np.rint(np.arange(16) * slope / 15).astype(int)] += 12
            features, coords = search.candidates(x)
            idx = features[:, 0].argmax()
            self.assertTrue(matches(*coords[idx], 54, slope))

    def test_match_requires_both_ends(self):
        self.assertFalse(matches(40.0, 11.0, 40.0, 0.0))
        self.assertTrue(matches(42.0, -2.0, 40.0, 0.0))

    def test_ties_keep_exact_budget(self):
        s = np.ones(1000)
        ids = np.array([f"x{i:04}" for i in range(len(s))])
        g = threshold(s, ids)
        self.assertEqual(passing(s, ids, g).sum(), 10)

    def test_intermit_duty(self):
        x = np.random.default_rng(62).normal(size=(16, 128)).astype("f4")
        old = x.copy()
        inject(x, np.random.default_rng(5), "intermittent")
        self.assertEqual(((x - old).max(axis=1) > 0).sum(), 8)


if __name__ == "__main__":
    unittest.main()
