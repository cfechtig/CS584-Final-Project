"""Summarize GPT-2 rescoring (results/gpt2/*.csv) against the n-gram-only answers.

Per file: final choice maximizes pass1 + alpha * gpt2 + beta * n_words; (alpha, beta) are
picked on one half of the trials and scored on the other (2-fold), as in lm_summary.py.

Reported per damage level (mean over electrode sets):
  WER_noLM, WER_3gram   from results/lm3/summary_runs.csv (held-out tuned)
  WER_ngram_top1        pass-1 best sentence (fixed n-gram weight) = GPT-2 weight 0
  WER_gpt2              after GPT-2 rescoring
  WER_oracle            best of the K candidates (ceiling for any rescorer)
  changed / helped / hurt  % of sentences where GPT-2 picked a different sentence than the
                        n-gram, and whether that lowered or raised its word errors.

Run: python rescore_summary.py  ->  results/gpt2/summary_*.csv, figures/gpt2/fig6_gpt2.png
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lm_summary as LS   # shares the figure style

RES, FIG = Path("results/gpt2"), Path("figures/gpt2")
TAG = re.compile(r"(kill|corrupt)_(random|clustered)_n(\d+)_([sa])(\d+)")
ALPHAS = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
BETAS = [0, 0.5, 1, 2, 3, 4]


def choose(df, alpha, beta):
    """Row chosen per trial for one (alpha, beta)."""
    score = df.pass1 + alpha * df.gpt2 + beta * df.n_hyp
    return df.loc[score.groupby(df.trial).idxmax()]


def held_out(df):
    picked, chosen = [], []
    half = df.trial % 2
    for h in (0, 1):
        train, test = df[half != h], df[half == h]
        best = min(((a, b) for a in ALPHAS for b in BETAS),
                   key=lambda ab: choose(train, *ab).word_err.sum())
        chosen.append(best)
        picked.append(choose(test, *best))
    return pd.concat(picked).sort_values("trial"), chosen


def summarize(tag, df, lm3):
    m = TAG.fullmatch(tag)
    top1 = df[df["rank"] == 0].sort_values("trial").set_index("trial")
    pick, chosen = held_out(df)
    pick = pick.set_index("trial")
    nw = top1.n_words.sum()
    changed = pick.hyp != top1.hyp
    diff = pick.word_err - top1.word_err
    row = dict(tag=tag, failure=m[1], n=int(m[3]),
               PER=100 * top1.phon_err.sum() / top1.n_phon.sum(),
               WER_noLM=lm3.loc[tag, "WER_noLM"], WER_3gram=lm3.loc[tag, "WER_LM"],
               WER_ngram_top1=100 * top1.word_err.sum() / nw,
               WER_gpt2=100 * pick.word_err.sum() / nw,
               WER_oracle=100 * df.groupby("trial").word_err.min().sum() / nw,
               alpha=np.mean([c[0] for c in chosen]), beta=np.mean([c[1] for c in chosen]),
               changed=100 * changed.mean(), helped=100 * (diff < 0).mean(),
               hurt=100 * (diff > 0).mean())
    corp = []
    for c, g in top1.groupby("corpus"):
        idx = g.index
        d = diff.loc[idx]
        corp.append(dict(tag=tag, failure=m[1], n=int(m[3]), corpus=c, trials=len(idx),
                         WER_ngram=100 * g.word_err.sum() / g.n_words.sum(),
                         WER_gpt2=100 * pick.loc[idx].word_err.sum() / g.n_words.sum(),
                         changed=100 * changed.loc[idx].mean(),
                         helped=100 * (d < 0).mean(), hurt=100 * (d > 0).mean()))
    return row, corp


def figure(lv, cl):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    d = lv[lv.failure == "kill"]
    series = [("WER_noLM", LS.ORANGE, "No LM"), ("WER_3gram", LS.BLUE, "3-gram"),
              ("WER_gpt2", LS.AQUA, "3-gram + GPT-2")]
    for col, color, name in series:
        LS.line(ax, d.n, d[col], color, name)
    ax.plot(d.n, d.WER_oracle, color=LS.INK_2, linewidth=1.2, linestyle=(0, (4, 3)),
            label="Best of 10 candidates", zorder=2)
    ax.set_ylim(0, d[["WER_noLM"]].max().max() * 1.08)
    LS.end_labels(ax, d.n.iloc[-1] + 5, [(d[c].iloc[-1], d[c].iloc[-1]) for c, _, _ in series],
                  lambda v: f"{v:.0f}%")
    ax.set_xlim(right=d.n.max() + 35)
    ax.set_xlabel("Dead electrodes (of 256)")
    ax.set_ylabel("Word error rate (%)")
    ax.set_title("Word error by decoder", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    c = cl[cl.failure == "kill"]
    rnd = c[c.corpus == "Random"].groupby("n").hurt.mean()
    oth = c[c.corpus != "Random"].groupby("n").hurt.mean()
    LS.line(ax, rnd.index, rnd.values, LS.ORANGE, "Random-word sentences")
    LS.line(ax, oth.index, oth.values, LS.BLUE, "Other corpora")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Dead electrodes (of 256)")
    ax.set_ylabel("Sentences GPT-2 made worse (%)")
    ax.set_title("Sentences GPT-2 changed for the worse", loc="left")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.01, "Validation split, mean of 3 electrode sets. GPT-2 (124M) rescores the "
             "top 10 sentences of a LibriSpeech 3-gram beam search; weights tuned on held-out\n"
             "halves. Random-word sentences: n = 39 per run.", color=LS.MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig6_gpt2.png", dpi=200)
    plt.close(fig)


def main():
    lm3 = pd.read_csv("results/lm3/summary_runs.csv").set_index("tag")
    rows, corps = [], []
    for path in sorted(RES.glob("*.csv")):
        if TAG.fullmatch(path.stem):
            r, c = summarize(path.stem, pd.read_csv(path, keep_default_na=False), lm3)
            rows.append(r); corps += c
    t = pd.DataFrame(rows)
    num = [c for c in t.columns if c not in ("tag", "failure", "n")]
    lv = t.groupby(["failure", "n"])[num].mean().reset_index()
    cl = pd.DataFrame(corps)
    cl_lv = cl.groupby(["failure", "n", "corpus"])[["WER_ngram", "WER_gpt2", "changed",
                                                    "helped", "hurt"]].mean()
    t.to_csv(RES / "summary_runs.csv", index=False)
    lv.to_csv(RES / "summary_by_level.csv", index=False)
    cl_lv.to_csv(RES / "summary_by_corpus.csv")
    pd.set_option("display.width", 180)
    print("== By level ==\n", lv.round(2).to_string(index=False))
    print("\n== By corpus ==\n", cl_lv.round(2).to_string())
    figure(lv, cl)
    print("wrote", RES / "summary_*.csv", "and", FIG / "fig6_gpt2.png")


if __name__ == "__main__":
    main()
