"""Experiment 4 LM figure for the final report, built only from committed summaries in results/exp4/.

    python experiments/exp4_electrode_degradation/make_figures.py      # from the repo root, needs matplotlib

Writes final/figures/exp4_lm_gain.pdf (report style, as final/figures/make_figures.py) and
experiments/exp4_electrode_degradation/figures/exp4_lm_gain.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "exp4"
OUT_PDF = ROOT / "final" / "figures"
OUT_PNG = Path(__file__).resolve().parent / "figures"

# same palette and inks as final/figures/make_figures.py
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def lm_gain() -> None:
    lm3 = pd.read_csv(RES / "lm3" / "summary_by_level.csv")
    gpt2 = pd.read_csv(RES / "gpt2" / "summary_by_level.csv")
    dead = lm3[lm3.failure == "kill"].sort_values("n")
    noisy = lm3[lm3.failure == "corrupt"].sort_values("n")
    g = gpt2[gpt2.failure == "kill"].sort_values("n")

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.3))
    kw = dict(marker="o", markersize=3, linewidth=1.2, zorder=3)
    a.plot(dead.n, dead.WER_noLM, color=COLORS[1], label="no LM", **kw)
    a.plot(dead.n, dead.WER_LM, color=COLORS[0], label="3-gram", **kw)
    a.plot(g.n, g.WER_gpt2, color=COLORS[2], label="3-gram + GPT-2", **kw)
    a.plot(dead.n, dead.PER, color=MUTED, linestyle="--", linewidth=0.9, label="greedy PER", zorder=2)
    a.set_xlabel("dead electrodes (of 256)")
    a.set_ylabel("error rate (%)")
    a.set_xticks([0, 32, 64, 96, 128, 192])
    a.set_ylim(0, 100)
    a.legend(loc="upper left", fontsize=7, handlelength=1.5)

    b.plot(dead.PER, dead.LM_gain, color=COLORS[0], label="dead (zeroed)", **kw)
    b.plot(noisy.PER, noisy.LM_gain, color=COLORS[3], label="noisy (30% + noise)", **kw)
    b.set_xlabel("greedy PER (%)")
    b.set_ylabel("LM gain (WER points)")
    b.set_ylim(0, 35)
    b.legend(loc="lower left", fontsize=7, handlelength=1.5)
    for ax in (a, b):
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    fig.tight_layout(w_pad=2.0)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF / "exp4_lm_gain.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / "exp4_lm_gain.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    lm_gain()
    print("wrote", OUT_PDF / "exp4_lm_gain.pdf", "and", OUT_PNG / "exp4_lm_gain.png")
