"""Independent reconstruction of the published operating point from sorted controls."""

import json
import unittest
import numpy as np
from fetch import ROOT
from score import load
from predict import METHODS


class ReleasedScoresTest(unittest.TestCase):
    def test_equal_budget_and_endpoint_matches(self):
        d = load()
        expected = json.loads((ROOT / "results/summary.json").read_text())
        self.assertEqual(len(d), 3584)
        for name in METHODS:
            ordered = d.sort_values(
                [name + "_score", "id"], ascending=[False, True]
            ).reset_index(drop=True)
            boundary = ordered.index[ordered.family == "control"][16]
            picked = ordered.loc[:boundary]
            self.assertEqual(int((picked.family == "control").sum()), 17)
            close = (picked.start - picked[name + "_start"]).abs().le(3) & (
                picked.start
                + picked.drift
                - picked[name + "_start"]
                - picked[name + "_drift"]
            ).abs().le(3)
            self.assertEqual(int(close.sum()), expected["matched"][name]["total"])

    def test_disjoint_targets_and_frequency(self):
        scans = json.loads((ROOT / "data/scans.json").read_text())
        inputs = json.loads((ROOT / "data/receipts.json").read_text())
        self.assertEqual(len(scans), len(set(s["target"] for s in scans)))
        ranges = {}
        for s in scans:
            entry = inputs[s["target"]]
            ranges.setdefault(s["split"], set()).update(
                (f + 32767 * entry["df_mhz"], f) for f in entry["first_mhz"]
            )
        for a, b in [("train", "cal"), ("train", "test"), ("cal", "test")]:
            for lo, hi in ranges[a]:
                self.assertTrue(all(hi < bot or top < lo for bot, top in ranges[b]))
