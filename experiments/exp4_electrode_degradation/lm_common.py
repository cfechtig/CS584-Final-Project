"""Shared pieces for the language-model decoding experiments."""
import re

# Output classes of the pretrained T15 RNN, in logit order (LOGIT_TO_PHONEME in the repo,
# with BLANK renamed "-" and the word-boundary token " | " renamed "|").
PHONEMES = ["-", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
            "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R",
            "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH", "|"]
assert len(PHONEMES) == 41
BLANK, SIL = "-", "|"


def normalize(sentence):
    """Letters only, hyphens split words. Apostrophes are dropped (DON'T == DONT) because some
    n-gram LMs store contractions without them; references and hypotheses get the same rule."""
    s = sentence.upper().replace("-", " ")
    s = re.sub(r"[^A-Z ]", "", s)
    return s.split()
