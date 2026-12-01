"""Lexical features computed on the registrable label (e.g. 'google')."""
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

_CONS_RUN = re.compile(r"[bcdfghjklmnpqrstvwxyz]+")
_VOWELS = set("aeiou")
COMMON_TLDS = {"com", "net", "org", "edu", "gov", "io", "co", "uk", "de", "jp", "fr",
               "it", "nl", "ru", "br", "au", "ca", "in", "es", "us"}


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


class NGramModel:
    """Character n-gram model with add-one smoothing.

    score(s) = mean log2 P(char | previous n-1 chars). Real words score close
    to 0; random strings score much lower.
    """

    def __init__(self, n: int = 3):
        self.n = n
        self.counts = defaultdict(Counter)
        self.vocab = set("$")

    def _pad(self, s):
        return "^" * (self.n - 1) + s + "$"

    def fit(self, labels):
        for s in labels:
            p = self._pad(s)
            self.vocab.update(s)
            for i in range(self.n - 1, len(p)):
                self.counts[p[i - self.n + 1:i]][p[i]] += 1
        self.V = len(self.vocab)
        self.totals = {ctx: sum(c.values()) for ctx, c in self.counts.items()}
        return self

    def score(self, s: str) -> float:
        p = self._pad(s)
        lp = []
        for i in range(self.n - 1, len(p)):
            ctx = p[i - self.n + 1:i]
            num = self.counts.get(ctx, {}).get(p[i], 0) + 1
            den = self.totals.get(ctx, 0) + self.V
            lp.append(math.log2(num / den))
        return float(np.mean(lp))


class WordCoverage:
    """Share of the label covered by dictionary words of length >= 3 (greedy, longest first)."""

    def __init__(self, words, min_len: int = 3):
        self.words = {w for w in words if len(w) >= min_len and w.isalpha()}
        self.max_len = max((len(w) for w in self.words), default=0)

    @classmethod
    def from_file(cls, path: Path = C.WORDLIST):
        path = Path(path)
        if not path.exists():
            print(f"No word list at {path}; word_coverage will be 0.")
            return cls([])
        return cls(w.strip().lower() for w in path.read_text(errors="ignore").splitlines())

    def __call__(self, s: str) -> float:
        if not s or not self.words:
            return 0.0
        i, covered = 0, 0
        while i < len(s):
            for L in range(min(self.max_len, len(s) - i), 2, -1):
                if s[i:i + L] in self.words:
                    covered += L
                    i += L
                    break
            else:
                i += 1
        return covered / len(s)


FEATURES = ["length", "entropy", "digit_ratio", "vowel_ratio", "consonant_run",
            "hyphens", "distinct_ratio", "ngram_score", "word_coverage"]


def feature_names():
    return FEATURES + (["tld_common"] if C.USE_TLD_FEATURE else [])


def extract(df: pd.DataFrame, ngram: NGramModel, words: WordCoverage) -> pd.DataFrame:
    """df needs columns 'sld' (registrable label) and 'tld'."""
    s = df["sld"].astype(str)
    letters = s.str.count(r"[a-z]").clip(lower=1)
    out = pd.DataFrame(index=df.index)
    out["length"] = s.str.len()
    out["entropy"] = s.map(shannon_entropy)
    out["digit_ratio"] = s.str.count(r"[0-9]") / out["length"].clip(lower=1)
    out["vowel_ratio"] = s.map(lambda x: sum(ch in _VOWELS for ch in x)) / letters
    out["consonant_run"] = s.map(lambda x: max(map(len, _CONS_RUN.findall(x)), default=0))
    out["hyphens"] = s.str.count("-")
    out["distinct_ratio"] = s.map(lambda x: len(set(x)) / max(len(x), 1))
    out["ngram_score"] = s.map(ngram.score)
    out["word_coverage"] = s.map(words)
    if C.USE_TLD_FEATURE:
        out["tld_common"] = df["tld"].astype(str).map(
            lambda t: int(t.split(".")[-1] in COMMON_TLDS))
    return out
