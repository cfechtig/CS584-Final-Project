"""Build the phoneme lexicon for the language-model decoder.

Lexicon = CMUdict words that are also in the n-gram LM's vocabulary, stress digits removed,
each spelling ending in the word-boundary token "|". Validation sentences are NOT used,
so reference words missing from CMUdict/LM count as unavoidable errors (OOV rate is reported).

Run: python build_lexicon.py --arpa lm/3-gram.pruned.1e-7.arpa --out lm/lexicon.txt
"""
import argparse
import re
import cmudict

from lm_common import PHONEMES


def arpa_unigrams(path):
    words, in_1grams = set(), False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line == "\\1-grams:":
                in_1grams = True
                continue
            if in_1grams:
                if line.startswith("\\"):
                    break
                parts = line.split("\t")
                if len(parts) >= 2:
                    words.add(parts[1])
    return words


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arpa", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    # Match case-insensitively but write the LM's own spelling, so KenLM finds the word.
    vocab = {}
    for w in arpa_unigrams(a.arpa):
        vocab.setdefault(w.upper(), w)
    valid = set(PHONEMES)
    n_lines, written, words = 0, set(), set()
    with open(a.out, "w") as f:
        for word, prons in sorted(cmudict.dict().items()):
            key = word.upper()
            if not re.fullmatch(r"[A-Z']+", key):
                continue
            # Some LMs store contractions without the apostrophe (DONT for DON'T).
            w = vocab.get(key) or vocab.get(key.replace("'", ""))
            if w is None:
                continue
            for pron in prons:
                ph = tuple(re.sub(r"\d", "", x) for x in pron)
                if (w, ph) in written or not set(ph) <= valid:
                    continue
                written.add((w, ph))
                words.add(w)
                f.write(f"{w}\t{' '.join(ph)} |\n")
                n_lines += 1
    n_words = len(words)
    print(f"LM vocab {len(vocab)}; lexicon {n_words} words, {n_lines} spellings -> {a.out}")


if __name__ == "__main__":
    main()
