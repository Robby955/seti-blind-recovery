"""Three track rankings from identical, anonymous single-scan data."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from turbo_seti.find_doppler.kernels import Kernels
from turbo_seti.find_doppler.helper_functions import comp_stats
from fetch import STEPS, WIDTH

DRIFTS = np.arange(1 - STEPS, STEPS)
STARTS = np.arange(WIDTH)
VALID = (
    (STARTS[None, :] >= 3)
    & (STARTS[None, :] <= WIDTH - 4)
    & (STARTS[None, :] + DRIFTS[:, None] >= 3)
    & (STARTS[None, :] + DRIFTS[:, None] <= WIDTH - 4)
)
TOP = 14


class TrackSearch:
    def __init__(self):
        self.kernels = Kernels(precision=1)
        self.rows = [self.kernels.bitrev(i, 4) for i in range(STEPS)]

    def bank(self, data):
        def forward(values):
            padded = np.pad(values, ((0, 0), (STEPS, STEPS))).flatten()
            transformed = self.kernels.tt.flt(padded, STEPS).reshape(STEPS, -1)
            return transformed[self.rows, STEPS : STEPS + WIDTH]

        return np.concatenate([forward(data[:, ::-1])[:0:-1, ::-1], forward(data)])

    def candidates(self, patch):
        center = np.median(patch)
        sigma = 1.4826 * np.median(np.abs(patch - center))
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError("Degenerate patch")
        x = (patch - center) / sigma
        bank = self.bank(x)
        med, sd = comp_stats(x.sum(axis=0))
        if sd <= 0:
            raise ValueError("No variance in the integrated spectrum")
        standard = (bank - med) / sd
        # A fixed template bank for width and intermittency. The Taylor paths stay
        # anchored to the first time bin even when only half the times contribute.
        channels = [bank / np.sqrt(STEPS)]
        for first in (0, 4, 8):
            sub = np.zeros_like(x)
            sub[first : first + 8] = x[first : first + 8]
            channels.append(self.bank(sub) / np.sqrt(8))
        channels = np.stack(channels)
        broad = uniform_filter1d(channels, size=3, axis=-1, mode="nearest") * np.sqrt(3)
        evidence = np.concatenate([channels, broad])
        multi = evidence.max(axis=0)

        # Select separated proposals from BOTH searches. Include both winners.
        def proposals(scores):
            scores = np.where(VALID, scores, -np.inf).copy()
            peaks = []
            for _ in range(TOP // 2):
                d, f = np.unravel_index(scores.argmax(), scores.shape)
                peaks.append((d, f))
                near_start = np.abs(STARTS - f) <= 2
                near_end = (
                    np.abs(STARTS[None, :] + DRIFTS[:, None] - (f + DRIFTS[d])) <= 3
                )
                scores[near_start[None, :] & near_end] = -np.inf
            return peaks

        main = proposals(standard)
        auxiliary = proposals(multi)
        # A repeated proposal has the same features and score. Keep fixed array shapes.
        pair = np.array(main + auxiliary)
        di, f = pair.T
        drift = DRIFTS[di]
        path = np.rint(
            f[:, None] + drift[:, None] * np.arange(STEPS) / (STEPS - 1)
        ).astype(int)
        power = x[np.arange(STEPS), path]
        # Features share information about width, persistence and outlier dominance.
        # Omit frequency, drift, source, split, sample ID, and signal-truth information.
        features = np.column_stack(
            [
                standard[di, f],
                evidence[:, di, f].T,
                np.median(power, axis=1),
                power.max(axis=1),
                power.std(axis=1),
                (power > 1).mean(axis=1),
            ]
        )
        return features.astype(np.float32), np.column_stack([f, drift]).astype(np.int16)


def model():
    return HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=12,
        min_samples_leaf=80,
        learning_rate=0.075,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=406,
    )


def matches(start, drift, true_start, true_drift):
    return (np.abs(start - true_start) <= 3) & (
        np.abs(start + drift - true_start - true_drift) <= 3
    )
