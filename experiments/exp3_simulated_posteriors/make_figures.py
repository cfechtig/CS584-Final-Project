"""Figures for the LM-override metrics and Experiment 3, built only from committed metric JSONs in results/.

    python experiments/exp3_simulated_posteriors/make_figures.py      # from the repo root, needs matplotlib

Writes each figure twice to experiments/exp3_simulated_posteriors/figures/:
<name>.pdf for the report (midterm figure style) and <name>.png for slides (larger sans-serif text).
There are no titles in the images; the caption or slide title carries them.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

# same palette and inks as midterm/figures/make_figures.py
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"

BASE = {
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
}
# scale multiplies line widths and marker sizes; size is (width, height) in inches per figure
STYLES = {
    "pdf": {"rc": {"font.family": "serif", "font.size": 8}, "scale": 1.0,
            "size": {"exp3_wer_by_variant": (5.5, 2.2), "override_helped_hurt": (5.5, 2.3),
                     "exp3_wer_by_confidence": (4.0, 2.2), "exp3_simulator_diagram": (5.5, 2.6)}},
    "png": {"rc": {"font.family": "sans-serif", "font.size": 17}, "scale": 2.0,
            "size": {"exp3_wer_by_variant": (12, 5.6), "override_helped_hurt": (12, 5.6),
                     "exp3_wer_by_confidence": (10, 5.6), "exp3_simulator_diagram": (13, 6.15)}},
}

REAL = "exp1_owt2_3gram_1pct_clean_override"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def wer_by_variant(ax, scale: float) -> None:
    """3-gram WER of each simulated version against the real RNN output. All have the same PER (10.18%)."""
    rows = [
        ("(a) random swaps", "exp3_sim_a_3gram_clean", ORANGE),
        ("(b) RNN's own swaps", "exp3_sim_b_3gram_clean", ORANGE),
        ("(a) random swaps", "exp3_sim_a_rc_3gram_clean", BLUE),
        ("(b) RNN's own swaps", "exp3_sim_b_rc_3gram_clean", BLUE),
        ("(c) RNN's swaps, deletions\nand insertions", "exp3_sim_c_rc_3gram_clean", BLUE),
    ]
    y = np.array([0, 1, 2.5, 3.5, 4.5])
    wer = [100 * load(f"exp3/{f}")["overall"]["wer"] for _, f, _ in rows]
    real = 100 * load(REAL)["overall"]["wer"]
    ax.barh(y, wer, 0.62, color=[c for *_, c in rows], zorder=3)
    for yi, w, (*_, color) in zip(y, wer, rows):  # inside the bars, clear of the reference line
        ax.text(w - 0.25, yi, f"{w:.1f}%", va="center_baseline", ha="right", zorder=5,
                color="white" if color == BLUE else INK)
    ax.axvline(real, color=INK, linewidth=1.0 * scale, linestyle="--", zorder=4)
    ax.text(real, -0.62, f"real RNN output: {real:.1f}%", ha="center", va="bottom")
    ax.set_yticks(y, [label for label, *_ in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(5.0, -0.6)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("WER (%), 3-gram decoder")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6 * scale, zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE)]
    ax.legend(handles, ["only the error rate matches", "+ recoverable, clustered errors"],
              ncol=2, loc="lower center", bbox_to_anchor=(0.36, 1.08), handlelength=1.0, handleheight=1.0)


def helped_hurt(ax, scale: float) -> None:
    """Share of trials each decoder moved toward (helped) or away from (hurt) the true phonemes."""
    rows = [
        ("1-gram", "exp1_1gram_override"),
        ("1-gram + OPT", "exp1_1gram_opt-int8_override"),
        ("3-gram", REAL),
        ("3-gram + OPT", "exp1_owt2_3gram_1pct_clean_opt-int8_override"),
    ]
    data = [load(f)["override"]["overall"] for _, f in rows]
    x, width = np.arange(len(rows)), 0.3
    for key, label, color, dx in (("helped_rate", "helped (closer to the truth)", BLUE, -0.16),
                                  ("hurt_rate", "hurt (farther from the truth)", ORANGE, 0.16)):
        vals = [100 * d[key] for d in data]
        ax.bar(x + dx, vals, width, color=color, label=label, zorder=3)
        for xi, v in zip(x + dx, vals):
            ax.text(xi, v + 0.8, f"{v:.0f}%", ha="center", va="bottom")
    ax.set_xticks(x, [f"{label}\n({100 * d['drift']:.1f}% changed)" for (label, _), d in zip(rows, data)])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 20, 40])  # every bar is labeled; a line at 60 would cross the 55% label
    ax.set_xlabel("decoder (share of the RNN's phonemes it changed)")
    ax.set_ylabel("trials (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6 * scale, zorder=0)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, handleheight=1.0)


def wer_by_confidence(ax, scale: float) -> None:
    """3-gram WER in quarters of trials sorted by mean entropy (each file's own quartiles)."""
    x = np.arange(4)
    for label, name, color, marker in (("real RNN output", REAL, INK, "o"),
                                       ("simulated (c) with both fixes", "exp3/exp3_sim_c_rc_3gram_clean", BLUE, "s")):
        q = load(name)["override"]["by_entropy_quartile"]
        vals = [100 * q[f"Q{i}"]["wer"] for i in range(1, 5)]
        ax.plot(x, vals, color=color, linewidth=1.5 * scale, marker=marker, markersize=5 * scale,
                markeredgecolor="white", markeredgewidth=0.8 * scale, label=label, zorder=3, clip_on=False)
        ax.text(x[-1] + 0.1, vals[-1], f"{vals[-1]:.1f}%", ha="left", va="center")
        above = vals[0] > 7  # the two lines start close together: label the higher one above, the other below
        ax.text(x[0], vals[0] + (0.9 if above else -0.9), f"{vals[0]:.1f}%", ha="center",
                va="bottom" if above else "top", zorder=2,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5 * scale})
    ax.set_xticks(x, ["most\nconfident", "2nd", "3rd", "least\nconfident"])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_xlim(-0.3, 3.45)
    ax.set_ylim(0, 21)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("trials grouped by confidence (quarters)")
    ax.set_ylabel("WER (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6 * scale, zorder=0)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.48, 1.0), handlelength=1.8, columnspacing=1.2)


def simulator_diagram(ax, scale: float) -> None:
    """Real and simulated paths into the same decoder. The example is illustrative (T->D is a common RNN swap)."""
    size = plt.rcParams["font.size"]
    blue_tint, gray_tint = "#e6f0fb", "#f3f3f3"

    def box(x, y, w, h, title, body="", edge=MUTED, face="white"):
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", edgecolor=edge, facecolor=face,
            linewidth=0.9 * scale, zorder=2))
        lines = body.count("\n") + 1 if body else 0
        ax.text(x + w / 2, y + h / 2 + 1.75 * lines, title, ha="center", va="center", weight="bold",
                fontsize=0.9 * size, zorder=3)
        if body:
            ax.text(x + w / 2, y + h / 2 - 1.9, body, ha="center", va="center", fontsize=0.8 * size,
                    linespacing=1.25, zorder=3)

    def arrow(x0, y0, x1, y1, color=MUTED):
        ax.annotate("", (x1, y1), (x0, y0), zorder=1, arrowprops={
            "arrowstyle": "-|>", "color": color, "linewidth": 1.1 * scale, "mutation_scale": 8 * scale,
            "shrinkA": 0, "shrinkB": 0})

    real = 100 * load(REAL)["overall"]["wer"]
    sim = 100 * load("exp3/exp3_sim_c_rc_3gram_clean")["overall"]["wer"]

    ax.text(0, 58.2, "Real", weight="bold", va="bottom")
    box(0, 45, 25, 12, "Brain signals", "person tries to\nspeak a sentence")
    box(31, 45, 25, 12, "RNN", "pretrained, frozen")
    box(62, 45, 25, 12, "Real RNN output", "phoneme scores\nover time")

    box(31, 24, 56, 13, "", face=gray_tint)
    ax.text(59, 34.0, "Measured from the real output", ha="center", va="center", weight="bold",
            fontsize=0.9 * size, zorder=3)
    ax.text(43.5, 28.6, "error rate, mix-ups,\nhow errors cluster", ha="center", va="center",
            fontsize=0.8 * size, linespacing=1.25, zorder=3)
    ax.text(74.5, 28.6, "timing, how close the\nright phoneme stays", ha="center", va="center",
            fontsize=0.8 * size, linespacing=1.25, zorder=3)

    ax.text(0, 17.2, "Simulated (no brain signals)", weight="bold", va="bottom")
    box(0, 1, 25, 15, "True sentence", "\"the cat\"\nDH AH | K AE T", BLUE, blue_tint)
    box(31, 1, 25, 15, "Add errors", "T becomes D\nDH AH | K AE D", BLUE, blue_tint)
    box(62, 1, 25, 15, "Simulated output", "same format as\nthe real RNN's", BLUE, blue_tint)

    box(94, 24, 24, 13, "Same decoder", "3-gram\nlanguage model", face=gray_tint)
    box(94, 45, 24, 12, "Real WER", f"{real:.1f}%")
    box(94, 1, 24, 15, "Simulated WER", f"{sim:.1f}%, version (c)", BLUE, blue_tint)
    for y, color in ((51, MUTED), (8.5, BLUE)):
        arrow(25, y, 31, y, color)
        arrow(56, y, 62, y, color)
    arrow(74.5, 45, 74.5, 37)
    arrow(43.5, 24, 43.5, 16)
    arrow(74.5, 24, 74.5, 16)
    arrow(87, 47, 94, 35)
    arrow(87, 14, 94, 26, BLUE)
    arrow(106, 37, 106, 45)
    arrow(106, 24, 106, 16, BLUE)
    ax.set_xlim(-0.5, 118.5)
    ax.set_ylim(0, 62)
    ax.axis("off")


FIGURES = {"exp3_wer_by_variant": wer_by_variant, "override_helped_hurt": helped_hurt,
           "exp3_wer_by_confidence": wer_by_confidence, "exp3_simulator_diagram": simulator_diagram}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for ext, style in STYLES.items():
        with plt.rc_context({**BASE, **style["rc"], "axes.linewidth": 0.8 * style["scale"]}):
            for name, draw in FIGURES.items():
                fig, ax = plt.subplots(figsize=style["size"][name])
                draw(ax, style["scale"])
                fig.tight_layout()
                fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=200,
                            metadata={"CreationDate": None} if ext == "pdf" else None)
                plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.iterdir()))
