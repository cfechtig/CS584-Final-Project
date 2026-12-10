"""Summarize the LM-weight sweeps (results/lm/*.csv) into tables and figures.

Weight selection is 2-fold over trials (even/odd): pick (lm_weight, word_score) on one half,
score the other half, then pool. Reported WERs are never scored on the trials they were tuned on.

  WER_noLM   lexicon-only decode (lm_weight 0, word_score tuned)
  WER_LM     best lm_weight and word_score
  LM_gain    WER_noLM - WER_LM  (the language model's contribution)

Run: python lm_summary.py   ->  results/lm/summary*.csv, figures/fig3-5*.png
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results" / "lm", ROOT / "figures"
TAG = re.compile(r"(kill|corrupt)_(random|clustered)_n(\d+)_([sa])(\d+)")


def wer(df):
    return 100 * df.word_err.sum() / df.n_words.sum()


def tune(df, weights=None):
    """2-fold selection. Returns per-trial rows at the held-out choice, and the chosen lm_weights."""
    if weights is not None:
        df = df[df.lm_weight.isin(weights)]
    half = df.trial % 2
    picked, chosen = [], []
    for h in (0, 1):
        train, test = df[half != h], df[half == h]
        g = train.groupby(["lm_weight", "word_score"])
        w, s = (g.word_err.sum() / g.n_words.sum()).idxmin()
        chosen.append(w)
        picked.append(test[(test.lm_weight == w) & (test.word_score == s)])
    return pd.concat(picked), chosen


def summarize_tag(tag, df):
    m = TAG.fullmatch(tag)
    first = df.drop_duplicates("trial")
    best, ws = tune(df)
    nolm, _ = tune(df, [0.0])
    row = dict(tag=tag, failure=m[1], selection=m[2], n=int(m[3]), rep=f"{m[4]}{m[5]}",
               PER=100 * first.phon_err.sum() / first.n_phon.sum(),
               entropy=first.entropy.mean(), OOV=100 * first.oov.sum() / first.n_words.sum(),
               WER_noLM=wer(nolm), WER_LM=wer(best),
               best_lm_weight=float(np.mean(ws)), weight_folds=f"{ws[0]:g}/{ws[1]:g}",
               at_grid_edge=max(ws) == df.lm_weight.max())
    row["LM_gain"] = row["WER_noLM"] - row["WER_LM"]

    corp = []
    for c in sorted(first.corpus.unique()):
        corp.append(dict(tag=tag, failure=m[1], selection=m[2], n=int(m[3]), corpus=c,
                         n_trials=int((first.corpus == c).sum()),
                         WER_noLM=wer(nolm[nolm.corpus == c]), WER_LM=wer(best[best.corpus == c])))
    # Full-set curve over lm_weight (word_score re-tuned per weight): shape only, in-sample.
    g = df.groupby(["lm_weight", "word_score"])
    curve = (100 * g.word_err.sum() / g.n_words.sum()).groupby("lm_weight").min()
    return row, corp, curve


def by_level(t):
    """Average over seeds / arrays; the clean run (n=0) is the x=0 point of every curve."""
    clean = t[t.n == 0]
    out = []
    for (f, s), grp in t[t.n > 0].groupby(["failure", "selection"]):
        grp = pd.concat([clean.assign(failure=f, selection=s), grp])
        agg = grp.groupby("n").agg(PER=("PER", "mean"), WER_noLM=("WER_noLM", "mean"),
                                   WER_LM=("WER_LM", "mean"), LM_gain=("LM_gain", "mean"),
                                   best_lm_weight=("best_lm_weight", "mean"),
                                   w_min=("best_lm_weight", "min"), w_max=("best_lm_weight", "max"),
                                   entropy=("entropy", "mean"), runs=("tag", "count"))
        out.append(agg.reset_index().assign(failure=f, selection=s))
    return pd.concat(out)


# ---- figures: same style as figures/make_figures.py (dataviz reference palette, light) ----
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]   # ordinal, step 250 up
plt.rcParams.update({
    "font.family": ["DejaVu Sans"], "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2, "legend.frameon": False,
})
NOTE = "Validation split; LibriSpeech 3-gram LM + CMUdict lexicon (not the repo's 5-gram/OPT pipeline)."


def line(ax, x, y, color, label=None, **kw):
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
            markeredgewidth=1.5, label=label, zorder=3, **kw)


def end_labels(ax, x, items, fmt):
    """Direct labels at line ends, nudged apart so they never overlap. items: [(y, text)]."""
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    placed = []
    for y, text in sorted(items):
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.text(x, y, fmt(text), color=INK_2, fontsize=9, va="center")


def fig_curves(curves, t):
    """WER vs lm_weight, one line per damage level (dead, random)."""
    sel = t[(t.selection == "random") & ((t.failure == "kill") | (t.n == 0))]
    levels = sorted(sel.n.unique())
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ends = []
    for color, n in zip(RAMP[-len(levels):] if len(levels) <= len(RAMP) else RAMP * 9, levels):
        c = pd.concat([curves[tag] for tag in sel[sel.n == n].tag], axis=1).mean(axis=1)
        line(ax, c.index, c.values, color)
        k = c.idxmin()
        ax.plot(k, c[k], marker="D", color=color, markersize=8, markeredgecolor=INK, zorder=4)
        ends.append((c.values[-1], n))
        last_x = c.index[-1]
    ax.set_xlabel("Language model weight")
    ax.set_ylabel("Word error rate (%)")
    ax.set_title("Word error vs language model weight, by electrodes lost", loc="left")
    ax.set_xlim(right=ax.get_xlim()[1] + 0.9)
    end_labels(ax, last_x + 0.15, ends, lambda n: f"{n} dead")
    fig.text(0.01, 0.01, "Diamond = best weight. Mean of random electrode sets; in-sample curve.\n"
             + NOTE, color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig3_wer_vs_lm_weight.png", dpi=200)
    plt.close(fig)


def fig_optimal(lv):
    fig, ax = plt.subplots(figsize=(7, 4))
    for f, color, name in [("kill", BLUE, "Dead (zeroed)"), ("corrupt", ORANGE, "Noisy (30% + noise)")]:
        d = lv[(lv.failure == f) & (lv.selection == "random")]
        if d.empty:
            continue
        ax.fill_between(d.n, d.w_min, d.w_max, color=color, alpha=0.15, linewidth=0, zorder=2)
        line(ax, d.n, d.best_lm_weight, color, name)
    ax.set_xlabel("Electrodes affected (of 256), chosen at random")
    ax.set_ylabel("Best language model weight")
    ax.set_title("Does the optimal language model weight climb as channels die?", loc="left")
    ax.legend(loc="upper left")
    fig.text(0.01, 0.01, "Weight chosen on held-out half (2-fold). Band = min-max across runs and "
             "folds.\n" + NOTE, color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig4_optimal_lm_weight.png", dpi=200)
    plt.close(fig)


def fig_per_wer(lv):
    panels = [("kill", "Dead (zeroed)"), ("corrupt", "Noisy (30% signal + noise)")]
    panels = [p for p in panels if not lv[(lv.failure == p[0]) & (lv.selection == "random")].empty]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), sharey=True,
                             squeeze=False)
    for ax, (f, title) in zip(axes[0], panels):
        d = lv[(lv.failure == f) & (lv.selection == "random")]
        cols = [("PER", BLUE, "Phoneme error (greedy)"), ("WER_noLM", ORANGE, "Word error, no LM"),
                ("WER_LM", AQUA, "Word error, best LM")]
        for col, color, name in cols:
            line(ax, d.n, d[col], color, name)
        ax.set_ylim(bottom=0, top=lv[["PER", "WER_noLM"]].max().max() * 1.08)
        end_labels(ax, d.n.iloc[-1] + 5, [(d[c].iloc[-1], d[c].iloc[-1]) for c, _, _ in cols],
                   lambda v: f"{v:.0f}%")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Electrodes affected (of 256)")
        ax.set_xlim(right=d.n.max() + 30)
    axes[0][0].set_ylabel("Error rate (%)")
    axes[0][0].legend(loc="upper left")
    fig.suptitle("Phoneme vs word error: the gap between orange and aqua is the LM's contribution",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, "Held-out (2-fold) weights. " + NOTE, color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig5_per_vs_wer.png", dpi=200)
    plt.close(fig)


def main():
    global RES, FIG, NOTE
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    ap.add_argument("--fig", default=str(FIG))
    ap.add_argument("--lm_name", default="LibriSpeech pruned 3-gram LM")
    a = ap.parse_args()
    NOTE = f"Validation split; {a.lm_name} + CMUdict lexicon (not the repo's 5-gram/OPT pipeline)."
    RES, FIG = Path(a.res), Path(a.fig)
    FIG.mkdir(parents=True, exist_ok=True)
    rows, corps, curves = [], [], {}
    for path in sorted(RES.glob("*.csv")):
        if not TAG.fullmatch(path.stem):
            continue
        row, corp, curve = summarize_tag(path.stem, pd.read_csv(path, keep_default_na=False))
        rows.append(row); corps += corp; curves[path.stem] = curve
        print(f"{path.stem:<28} PER {row['PER']:6.2f}  WER noLM {row['WER_noLM']:6.2f}  "
              f"LM {row['WER_LM']:6.2f}  w* {row['weight_folds']}", flush=True)
    t = pd.DataFrame(rows).sort_values(["failure", "selection", "n", "rep"])
    lv = by_level(t)
    corp = pd.DataFrame(corps)
    corp_lv = corp.groupby(["failure", "selection", "n", "corpus"])[["WER_noLM", "WER_LM"]].mean()
    corp_lv["LM_gain"] = corp_lv.WER_noLM - corp_lv.WER_LM

    t.to_csv(RES / "summary_runs.csv", index=False)
    lv.to_csv(RES / "summary_by_level.csv", index=False)
    corp_lv.to_csv(RES / "summary_by_corpus.csv")

    pd.set_option("display.width", 160)
    print("\n== By level (mean over runs) ==\n", lv.round(2).to_string(index=False))
    print("\n== By corpus (negative LM_gain = LM made it worse, i.e. override) ==\n",
          corp_lv.round(2).to_string())
    if t.at_grid_edge.any():
        print("\nWARNING: best lm_weight hit the top of the grid for:",
              ", ".join(t[t.at_grid_edge].tag), "-> extend LM_WEIGHTS in lm_sweep.py")

    fig_curves(curves, t)
    fig_optimal(lv)
    fig_per_wer(lv)
    print("wrote", RES / "summary_*.csv", "and figures/fig3-5")


if __name__ == "__main__":
    main()
