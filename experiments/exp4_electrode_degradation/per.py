"""Phoneme error rate and posterior entropy from cached logits."""
import argparse
import numpy as np


def greedy_phonemes(logits):
    """argmax, drop CTC blank (index 0), collapse repeats."""
    ids, out, prev = logits.argmax(-1), [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]

def mean_entropy(logits):
    z = logits.astype(np.float32)
    z -= z.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    return float(-(p * np.log(p + 1e-9)).sum(-1).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache")
    a = p.parse_args()

    recs = np.load(a.cache, allow_pickle=True)
    groups = {}
    for r in recs:
        hyp, ref = greedy_phonemes(r["logits"]), list(r["true_phonemes"])
        e, n, h = edit_distance(hyp, ref), len(ref), mean_entropy(r["logits"])
        for key in ("ALL", r["corpus"]):
            g = groups.setdefault(key, [0, 0, [], 0])
            g[0] += e; g[1] += n; g[2].append(h); g[3] += 1

    for key, (err, n, ents, cnt) in sorted(groups.items()):
        print(f"{key:<14} PER {100*err/n:6.2f}%   entropy {np.mean(ents):.3f}   n={cnt}")


if __name__ == "__main__":
    main()
