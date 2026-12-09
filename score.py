"""Unblind frozen predictions, tally correctly localized injections and plot recovery."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fetch import ROOT, CACHE
from generate import digest
from detectors import matches
from predict import METHODS, passing

RESULTS = ROOT / "results"
NAMES = {
    "turbo": "turboSETI kernel",
    "templates": "Fixed templates",
    "learned": "Learned reranker",
}
COLORS = {"turbo": "#346399", "templates": "#96753a", "learned": "#187a6e"}


def load():
    frozen = json.loads((RESULTS / "prediction-commitments.json").read_text())
    for name, value in frozen.items():
        if digest(RESULTS / name) != value:
            raise ValueError(f"Changed since prediction freeze: {name}")
    key = RESULTS / "test-key.csv"
    if (
        digest(key)
        != json.loads((RESULTS / "key-commitments.json").read_text())["test"]
    ):
        raise ValueError("Test key does not match commitment")
    truth = pd.read_csv(key)
    pred = pd.read_csv(RESULTS / "test-predictions.csv", float_precision="round_trip")
    df = pred.merge(truth, on="id", validate="one_to_one")
    if len(df) != len(truth) or len(df) != len(pred):
        raise ValueError("Missing prediction or answer")
    return df


def rank(df, m):
    return np.lexsort((df.id.to_numpy(), -df[m + "_score"].to_numpy()))


def localized(df, m):
    return matches(df[m + "_start"], df[m + "_drift"], df.start, df.drift).to_numpy()


def compute(df):
    gates = json.loads((RESULTS / "calibration.json").read_text())
    neg = df.family.to_numpy() == "control"
    pos = ~neg
    n = int(neg.sum())
    k = n // 100
    targets, target_id = np.unique(df.target, return_inverse=True)
    if k < 1:
        raise ValueError("Insufficient controls")
    accepted = {}
    ranks = {}
    located = {}
    counts = {}
    perstar = {}
    fixed = {}
    for m in METHODS:
        order = rank(df, m)
        ranks[m] = order
        found = localized(df, m)
        located[m] = found
        boundary = np.flatnonzero(neg[order])[k - 1]
        accepted[m] = np.zeros(len(df), bool)
        accepted[m][order[: boundary + 1]] = True
        assert sum(neg & accepted[m]) == k
        recovered = found & accepted[m]
        fixed_alert = passing(df[m + "_score"].to_numpy(), df.id.to_numpy(), gates[m])
        fixed[m] = {
            "false_alerts": int(sum(neg & fixed_alert)),
            "recovered": int(sum(found & fixed_alert)),
        }
        counts[m] = {
            f: int(sum(recovered & (df.family == f)))
            for f in ("steady", "intermittent")
        }
        counts[m].update(
            total=int(recovered.sum()), wrong_track=int(sum(accepted[m] & pos & ~found))
        )
        perstar[m] = [
            int(sum(recovered & (target_id == i))) for i in range(len(targets))
        ]

    def wins(a, b):
        x = located[a] & accepted[a]
        y = located[b] & accepted[b]
        return dict(
            only_first=int(sum(x & ~y)),
            only_second=int(sum(y & ~x)),
            both=int(sum(x & y)),
            neither=int(sum(pos & ~x & ~y)),
        )

    rng = np.random.default_rng(8217)
    boot = {m: [] for m in METHODS}
    for _ in range(2000):
        multiplicity = np.bincount(
            rng.integers(len(targets), size=len(targets)), minlength=len(targets)
        )
        w = multiplicity[target_id]
        budget = (w @ neg) // 100
        for m in METHODS:
            o = ranks[m]
            boundary = np.searchsorted(np.cumsum((w * neg)[o]), budget)
            # Duplicate controls at the boundary cannot change acceptance of a positive with a different ID.
            boot[m].append(float((w * located[m])[o[: boundary + 1]].sum() / (w @ pos)))
    ci = {
        m: np.percentile(
            100 * (np.array(boot["learned"]) - np.array(boot[m])), [2.5, 97.5]
        ).tolist()
        for m in ("turbo", "templates")
    }
    summary = dict(
        controls=n,
        injected=int(pos.sum()),
        false_alerts=k,
        targets=targets.tolist(),
        family_sizes={
            f: int((df.family == f).sum()) for f in ("steady", "intermittent")
        },
        matched=counts,
        calibration_thresholds_on_test=fixed,
        paired={m: wins("learned", m) for m in ("turbo", "templates")},
        paired_ci_percentage_points=ci,
        by_target=perstar,
    )
    return summary


def plot(s, path):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#263849",
            "xtick.color": "#3b4d5d",
            "ytick.color": "#3b4d5d",
        }
    )
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 5.8), gridspec_kw={"width_ratios": [1.55, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.74, bottom=0.23, wspace=0.28)
    fig.text(
        0.075,
        0.923,
        "Which search recovered the hidden radio signals?",
        fontsize=22,
        weight="bold",
        color="#203347",
    )
    fig.text(
        0.076,
        0.855,
        f"Green Bank Telescope  ·  {len(s['targets'])} held-out stars  ·  {s['injected']:,} planted signals  ·  {s['false_alerts']} false alerts per method",
        fontsize=12,
        color="#4e6170",
    )
    for j, m in enumerate(METHODS):
        rec = s["matched"][m]
        heights = [100 * rec["total"] / s["injected"]] + [
            100 * rec[k] / s["family_sizes"][k] for k in ("steady", "intermittent")
        ]
        bars = ax.bar(
            np.arange(3) + (j - 1) * 0.255,
            heights,
            0.235,
            color=COLORS[m],
            label=NAMES[m],
        )
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9, color="#273b4c")
    ax.set(
        xticks=range(3),
        xticklabels=["All signals", "Steady", "Intermittent"],
        ylabel="Correctly located (%)",
        ylim=(0, 105),
    )
    ax.set_title(
        "Recovery at the same false-alarm budget",
        fontsize=12,
        loc="left",
        weight="bold",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    gain = (
        100
        * (np.array(s["by_target"]["learned"]) - np.array(s["by_target"]["turbo"]))
        / (s["injected"] / len(s["targets"]))
    )
    ax2.axvline(0, lw=1, color="#76838a")
    ax2.hlines(np.arange(len(gain)), 0, gain, color="#b3c8c9", lw=2)
    ax2.scatter(gain, np.arange(len(gain)), s=40, color=COLORS["learned"], zorder=2)
    ax2.set(
        yticks=np.arange(len(gain)),
        yticklabels=s["targets"],
        xlabel="Recovery difference (percentage points)",
    )
    ax2.set_ylim(-0.7, len(gain) - 0.3)
    ax2.invert_yaxis()
    ax2.margins(x=0.2)
    ax2.set_title(
        "Learned minus turboSETI, by star", fontsize=12, loc="left", weight="bold"
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.065, 0.069),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.075,
        0.043,
        f"Each search flagged {s['false_alerts']} of {s['controls']:,} untouched windows. Recovery requires a match at both ends of the planted track.",
        fontsize=9,
        color="#46596b",
    )
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    summary = compute(load())
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(summary, RESULTS / "blind-recovery.png")
    print(json.dumps(summary, indent=2))
