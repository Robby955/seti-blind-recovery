"""Fit on labeled training patches and issue predictions without the blind key."""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from detectors import TrackSearch, matches, model
from fetch import CACHE, ROOT
from generate import digest

METHODS = ("turbo", "templates", "learned")


def batch_features(patches):
    search = TrackSearch()
    return [search.candidates(p) for p in patches]


def generate_features(arr, workers):
    batches = np.array_split(arr, max(1, (len(arr) + 95) // 96))
    with ProcessPoolExecutor(workers) as pool:
        result = [v for block in pool.map(batch_features, batches) for v in block]
    features, candidates = zip(*result)
    return np.array(features), np.array(candidates)


def threshold(scores, ids, budget=0.01):
    # Return a deterministic decision boundary even when the fitted model produces ties.
    n = int(np.floor(len(ids) * budget))
    if n < 1:
        raise ValueError("Budget needs at least one control alert")
    order = np.lexsort((np.asarray(ids), -np.asarray(scores)))
    k = order[n - 1]
    return float(scores[k]), str(ids[k])


def passing(scores, ids, gate):
    score, last_id = gate
    return (scores > score) | ((scores == score) & (ids <= last_id))


def run(workers=None):
    workers = int(os.environ.get("SETI_WORKERS", "4")) if workers is None else workers
    clf = model()
    for split in ("train", "cal", "test"):
        with np.load(CACHE / (split + ".npz")) as samples:
            ids = samples["ids"]
            x, coords = generate_features(samples["x"], workers)
        if split == "train":
            labels = pd.read_csv(CACHE / "train-key.csv").set_index("id").loc[ids]
            good = matches(
                coords[:, :, 0],
                coords[:, :, 1],
                labels.start.to_numpy()[:, None],
                labels.drift.to_numpy()[:, None],
            )
            with threadpool_limits(limits=1):
                clf.fit(x.reshape(-1, x.shape[-1]), good.ravel())
            continue
        predictions = pd.DataFrame({"id": ids})
        with threadpool_limits(limits=1):
            probability = clf.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(
                x.shape[:2]
            )
        for name, score in zip(
            METHODS, [x[:, :, 0], x[:, :, 1:9].max(axis=2), probability]
        ):
            ix = np.argmax(score, axis=1)
            row = np.arange(len(ix))
            predictions[name + "_score"] = score[row, ix].astype(float)
            predictions[name + "_start"] = coords[row, ix, 0]
            predictions[name + "_drift"] = coords[row, ix, 1]
        predictions.to_csv(
            ROOT / "results" / (split + "-predictions.csv"),
            index=False,
            lineterminator="\n",
        )
        if split == "cal":
            cal = pd.read_csv(CACHE / "cal-key.csv").set_index("id").loc[ids]
            neg = cal.family.to_numpy() == "control"
            gates = {
                m: threshold(predictions[m + "_score"].to_numpy()[neg], ids[neg])
                for m in METHODS
            }
            (ROOT / "results/calibration.json").write_text(
                json.dumps(gates, indent=2) + "\n"
            )
    names = [
        "cal-predictions.csv",
        "test-predictions.csv",
        "calibration.json",
        "key-commitments.json",
    ]
    (ROOT / "results/prediction-commitments.json").write_text(
        json.dumps({f: digest(ROOT / "results" / f) for f in names}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
