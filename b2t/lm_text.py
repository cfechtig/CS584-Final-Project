"""Text normalization for n-gram LM training corpora.

`clean_text` is copied verbatim from upstream
`language_model/examples/speech/s0/local/format_lm_data.py` (that file runs argparse at import time, so it
can't be imported). Keeping it identical means our LMs see text normalized exactly like the paper's.
"""
from __future__ import annotations

import re

import nltk


def join_abbreviation(text):
    # Join abbreviations like "A.B.C." into "ABC"
    # Replace 'A.B' or 'a.b' with 'AB'
    text = re.sub(r'\b([a-zA-Z]\.){2,}', lambda x: ''.join(x.group(0).split('.')).upper(), text)
    return text


def handle_links(text):
    # Remove punctuation from links and hashtags, duplicating the characters so that it can not be recognized as a word
    text = re.sub(r'(http\S+|www\S+|https\S+|\S+@\S+|#\S+|@\S+|\b\w+://\S+|\b(\w+\.)+\w{2,})', lambda x: re.sub(r'[^\w]', '', x.group(0)) * 2, text)
    return text


def formalize_punctuation(text):
    conversion_dict = {
        '“': '"',
        '”': '"',
        '‘': "'",
        '’': "'",
        '…': '...',
        '–': '-',
        '—': '-',
        ' +': ' ',
        ' .': '.',
        ' ,': ',',
        ', ': ',',
    }
    for key, value in conversion_dict.items():
        text = text.replace(key, value)
    return text


def clean_text(text):
    for sent in nltk.sent_tokenize(text):
        sent = sent.strip()
        if not sent:
            continue

        sent = handle_links(sent)
        sent = join_abbreviation(sent)
        sent = formalize_punctuation(sent)

        sent = re.sub(r'\:', ' ', sent)  # Replace ':' with space

        # Remove all punctuation using re.sub
        sent = re.sub(r"[^a-zA-Z\s']", " ", sent)

        # Remove all numbers (including float: 1.1 and numbers: 1,000 with comma) using re.sub
        sent = re.sub(r"\d+([\.,]\d+)?", " ", sent)

        # Remove apostrophes from the beginning and end of words (that are incorrectly used as quotes)
        sent = re.sub(r'(?:(?:^|\s)\')|\'$|\s\'\s|([^s])\'\s', r'\1 ', sent.strip()).strip()

        # Remove extra spaces
        sent = re.sub(r'\s+', ' ', sent)

        sent = sent.strip().lower()

        # check for sigle character words that are not 'i' or 'a'
        if any([len(word) == 1 and word not in ['i', 'a'] for word in sent.split()]):
            continue

        if not sent:
            continue

        yield sent


def clean_document(doc: str):
    """Upstream's per-line loop: split a document on newlines, then clean each line into sentences."""
    for line in re.split(r'\n+', doc):
        line = line.strip()
        if line:
            yield from clean_text(line)


def match_key(sentence: str) -> str:
    """Loose form used to decide whether two sentences are 'the same' (case, punctuation, spacing ignored)."""
    return " ".join(re.sub(r"[^a-z' ]", " ", sentence.lower()).split())
