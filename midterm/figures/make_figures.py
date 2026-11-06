"""Figures for the midterm report, built only from committed metric JSONs in results/.

    python midterm/figures/make_figures.py      # run from the repo root, b2txt25 env

Writes midterm/figures/exp1_wer_by_corpus.pdf and exp1_wer_by_session.pdf.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

# categorical slots 1-4 of the validated default palette (light mode), fixed order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def wer_by_corpus() -> None:
    systems = [
        ("uniform 1-gram", "exp1_1gram"),
        ("3-gram (clean)", "exp1_owt2_3gram_1pct_clean"),
        ("3-gram (clean) + OPT", "exp1_owt2_3gram_1pct_clean_opt-int8"),
        ("released predictions", "exp1_upstream_reference_csv"),
    ]
    corpora = ["Freq words", "Switchboard", "Openwebtext", "Harvard", "Random"]
    data = [load(f) for _, f in systems]
    n = [data[0]["by_corpus"][c]["n_trials"] for c in corpora]

    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    width = 0.19
    x = np.arange(len(corpora))
    for i, ((label, _), d) in enumerate(zip(systems, data)):
        vals = [100 * d["by_corpus"][c]["wer"] for c in corpora]
        ax.bar(x + (i - 1.5) * (width + 0.01), vals, width, color=COLORS[i], label=label,
               edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks(x, [f"{c}\n(n={k})" for c, k in zip(corpora, n)])
    ax.set_ylabel("WER (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=7, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "exp1_wer_by_corpus.pdf", bbox_inches="tight")


def wer_by_session() -> None:
    d = load("exp1_owt2_3gram_1pct_clean_opt-int8")["by_session"]
    sessions = sorted(d)
    dates = [date(*map(int, s.split(".")[1:4])) for s in sessions]
    days = np.array([(t - dates[0]).days for t in dates])
    wer = np.array([100 * d[s]["wer"] for s in sessions])
    n = np.array([d[s]["n_trials"] for s in sessions])

    fig, ax = plt.subplots(figsize=(5.5, 1.9))
    ax.scatter(days, wer, s=8 + n * 0.6, color=COLORS[2], edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(100 * load("exp1_owt2_3gram_1pct_clean_opt-int8")["overall"]["wer"], color=MUTED,
               linewidth=0.8, linestyle="--", zorder=2)
    ax.text(days.max(), 100 * 0.0809 + 0.6, "overall 8.09%", color=MUTED, ha="right", va="bottom", fontsize=7)
    ax.set_xlabel(f"days since first val session ({sessions[0].removeprefix('t15.')}); marker area $\\propto$ trials")
    ax.set_ylabel("WER (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "exp1_wer_by_session.pdf", bbox_inches="tight")


if __name__ == "__main__":
    wer_by_corpus()
    wer_by_session()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
