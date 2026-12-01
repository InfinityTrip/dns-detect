"""Generate fake Tranco + UMUDGA-style inputs to smoke-test the pipeline.

Not real data: benign = pronounceable syllable words, DGA = several styles
(random letters, hex, letters+digits, word concatenation).
"""
import random
import string
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
rng = random.Random(0)
syl = ["ba", "ko", "ri", "net", "sh", "op", "mail", "cloud", "go", "pla", "ster", "tion",
       "ing", "ma", "lo", "web", "da", "te", "news", "app", "vi", "deo", "store", "line"]
words = ["apple", "river", "stone", "light", "green", "house", "music", "money", "table",
         "paper", "water", "night", "world", "power", "glass", "plant", "smart", "quick"]
tlds = ["com"] * 6 + ["net", "org", "de", "io", "co.uk", "ru", "info", "biz", "top"]


def benign():
    return "".join(rng.choice(syl) for _ in range(rng.randint(1, 4)))


root.mkdir(parents=True, exist_ok=True)
seen = set()
with open(root / "tranco.csv", "w") as f:
    r = 1
    while r <= 200_000:
        d = f"{benign()}{rng.choice(['', '', '', str(rng.randint(1, 99))])}.{rng.choice(tlds)}"
        if d not in seen:
            seen.add(d)
            f.write(f"{r},{d}\n")
            r += 1

styles = {
    "randletters": lambda: "".join(rng.choices(string.ascii_lowercase, k=rng.randint(10, 20))),
    "hexfam": lambda: "".join(rng.choices("0123456789abcdef", k=16)),
    "alnum": lambda: "".join(rng.choices(string.ascii_lowercase + string.digits, k=12)),
    "suppobox": lambda: rng.choice(words) + rng.choice(words),
    "shortrand": lambda: "".join(rng.choices(string.ascii_lowercase, k=rng.randint(6, 9))),
    "consonant": lambda: "".join(rng.choices("bcdfghjklmnpqrstvwxz", k=12)),
}
for fam, gen in styles.items():
    d = root / "umudga" / "fqdn" / fam / "list"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "1000.txt", "w") as f:
        for _ in range(1200):
            f.write(f"{gen()}.{rng.choice(['com', 'net', 'org', 'info', 'top', 'ru'])}\n")
(root / "words.txt").write_text("\n".join(words + ["mail", "cloud", "store", "news", "video"]))
print("synthetic data written to", root)
