"""Build disjoint train/calibration/test waterfalls and seal the test answer key."""

import argparse
import hashlib
import json
import secrets
import numpy as np
import pandas as pd
from fetch import CACHE, ROOT, SCANS, STEPS, WIDTH


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inject(patch, rng, family):
    # Amplitudes are peak power in robust single-pixel noise units before exposure smearing.
    delta = rng.uniform(-14, 14)
    f0 = rng.uniform(4 + max(-delta, 0), WIDTH - 5 - max(delta, 0))
    width = rng.uniform(0.4, 1.1)
    amplitude = rng.uniform(0.8, 3.2)
    times = np.arange(STEPS)
    if family == "intermittent":
        start = rng.integers(0, STEPS // 2 + 1)
        visible = (times >= start) & (times < start + STEPS // 2)
    else:
        visible = np.ones(STEPS, bool)
    noise = 1.4826 * np.median(np.abs(patch - np.median(patch)))
    if noise <= 0:
        raise ValueError("Degenerate telescope patch")
    profile = np.zeros_like(patch, dtype=float)
    for sub in (np.arange(7) + 0.5) / 7 - 0.5:
        center = f0 + delta * (times + sub) / (STEPS - 1)
        offset = (np.arange(WIDTH)[None, :] - center[:, None]) / width
        profile += np.exp(-0.5 * offset**2) / 7
    patch += np.asarray(
        profile * visible[:, None] * amplitude * noise, dtype=np.float32
    )
    return dict(start=f0, drift=delta, sigma_bins=width, amplitude=amplitude)


def generate(seed=None):
    sealed = CACHE / "sealed"
    sealed.mkdir(exist_ok=True, parents=True)
    seedfile = sealed / "seed.txt"
    if seed is None:
        seed = int(seedfile.read_text()) if seedfile.exists() else secrets.randbits(128)
    seedfile.write_text(str(seed) + "\n")
    scans = json.loads(SCANS.read_text())
    commitments = {}
    for name, code in [("train", 1725), ("cal", 8173), ("test", seed)]:
        rng = np.random.default_rng(code)
        rows = []
        patches = []
        for scan in [s for s in scans if s["split"] == name]:
            block = np.load(CACHE / (scan["target"] + ".npy"))
            # Each physical background is used exactly once, including controls.
            tiles = block.reshape(len(block), STEPS, -1, WIDTH).transpose(0, 2, 1, 3)
            for band in range(len(tiles)):
                order = rng.permutation(tiles.shape[1])
                for j, idx in enumerate(order):
                    patch = tiles[band, idx].copy()
                    family = ("control", "control", "steady", "intermittent")[j % 4]
                    row = dict(
                        id=rng.bytes(12).hex(),
                        target=scan["target"],
                        band=band,
                        tile=int(idx),
                        family=family,
                    )
                    if family != "control":
                        row.update(inject(patch, rng, family))
                    patches.append(patch)
                    rows.append(row)
        order = rng.permutation(len(rows))
        key = pd.DataFrame([rows[i] for i in order])
        if key.id.duplicated().any():
            raise ValueError("Duplicate sample ID")
        np.savez(
            CACHE / (name + ".npz"),
            ids=key.id.to_numpy(dtype="U24"),
            x=np.stack([patches[i] for i in order]),
        )
        keyfile = (sealed if name == "test" else CACHE) / (name + "-key.csv")
        key.to_csv(keyfile, index=False, float_format="%.10g", lineterminator="\n")
        commitments[name] = digest(keyfile)
    (ROOT / "results/key-commitments.json").write_text(
        json.dumps(commitments, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int)
    generate(p.parse_args().seed)
