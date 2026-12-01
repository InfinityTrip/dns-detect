"""Load public data, sample it, label it, and make the evaluation splits."""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .domains import clean, is_valid_hostname, split_domain

# Folder names that describe the archive layout rather than a malware family.
_GENERIC = {"umudga", "fqdn", "fqdns", "list", "lists", "domains", "data", "dataset",
            "txt", "csv", "raw", "dga", "families", "family", "agd", "agds"}
_DOMAIN_RE = re.compile(r"([a-z0-9][a-z0-9.-]*\.[a-z]{2,63})")


# ---------------------------------------------------------------- Tranco
def load_tranco(path: Path = C.TRANCO_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["rank", "domain"])
    df["domain"] = df["domain"].map(clean)
    return df[df["domain"].map(is_valid_hostname)].reset_index(drop=True)


# ---------------------------------------------------------------- UMUDGA
def _family_for(path: Path, root: Path) -> str:
    """Pick the most specific folder name that is not generic or numeric."""
    parts = list(path.relative_to(root).parts[:-1])
    for part in reversed(parts):
        p = part.lower()
        if p not in _GENERIC and not p.isdigit():
            return p
    return path.stem.lower()


def load_umudga(root: Path = C.UMUDGA_DIR, n_per_family: int = C.N_PER_FAMILY,
                seed: int = C.SEED) -> pd.DataFrame:
    """Read domain lists, one family per folder, capping reads per family.

    Skips feature files (ARFF/CSV of features) and reads small files first,
    so a family is usually satisfied from its smallest list.
    """
    root = Path(root)
    files = [f for f in root.rglob("*")
             if f.is_file() and f.suffix.lower() in {".txt", ".csv", ".list", ""}
             and "feature" not in str(f).lower() and "arff" not in str(f).lower()]
    # UMUDGA keeps domain lists in <family>/list/; the archive also has .txt
    # wordlists and docs elsewhere. If list/ folders exist, read only those.
    in_list = [f for f in files if f.parent.name.lower() == "list"]
    if in_list:
        files = in_list
    files = [f for f in files if _family_for(f, root) not in C.EXCLUDE_FAMILIES]
    files.sort(key=lambda f: f.stat().st_size)
    cap = n_per_family * 3
    seen = defaultdict(set)
    for f in files:
        fam = _family_for(f, root)
        if len(seen[fam]) >= cap:
            continue
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                m = _DOMAIN_RE.search(line.strip().lower())
                if m:
                    seen[fam].add(m.group(1))
                    if len(seen[fam]) >= cap:
                        break
    rng = np.random.default_rng(seed)
    rows = []
    for fam, doms in sorted(seen.items()):
        doms = sorted(doms)
        take = rng.choice(len(doms), size=min(n_per_family, len(doms)), replace=False)
        rows += [(doms[i], fam) for i in take]
    df = pd.DataFrame(rows, columns=["domain", "family"])
    print(f"UMUDGA: {df['family'].nunique()} families, {len(df):,} domains")
    print(df["family"].value_counts().to_string())
    return df


# ---------------------------------------------------------------- dataset
def build_dataset(tranco: pd.DataFrame, dga: pd.DataFrame, seed: int = C.SEED):
    """Return (labeled dataset, ngram_fit_labels, allowlist labels).

    - n-gram fit set and benign sample are disjoint (no leakage).
    - one row per registrable label per class; labels found in both classes
      are dropped so a label can never sit in train and test with two labels.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tranco))
    fit_part = tranco.iloc[idx[:C.N_NGRAM_FIT]]
    benign = tranco.iloc[idx[C.N_NGRAM_FIT:C.N_NGRAM_FIT + C.N_BENIGN]].copy()

    benign["label"], benign["family"] = 0, "benign"
    dga = dga.copy()
    dga["label"], dga["rank"] = 1, np.nan
    df = pd.concat([benign[["domain", "rank", "label", "family"]],
                    dga[["domain", "rank", "label", "family"]]], ignore_index=True)

    parts = df["domain"].map(split_domain)
    df["sub"] = parts.map(lambda p: p[0])
    df["sld"] = parts.map(lambda p: p[1])
    df["tld"] = parts.map(lambda p: p[2])
    df = df[df["sld"].str.len() > 0]
    df = df.drop_duplicates(subset=["sld", "label"])
    both = set(df.loc[df.label == 0, "sld"]) & set(df.loc[df.label == 1, "sld"])
    df = df[~df["sld"].isin(both)]
    # reindex so families emptied entirely by the overlap step show up as 0
    sizes = (df.loc[df.label == 1, "family"].value_counts()
             .reindex(dga["family"].unique(), fill_value=0))
    small = sorted(sizes[sizes < C.MIN_FAMILY_SIZE].index)
    if small:
        print(f"Dropped families with < {C.MIN_FAMILY_SIZE} distinct labels "
              f"(randomness is in the subdomain): "
              + ", ".join(f"{f} ({sizes[f]})" for f in small))
    df = df[~df["family"].isin(small)].reset_index(drop=True)

    ngram_fit = [split_domain(d)[1] for d in fit_part["domain"]]
    allow = set(split_domain(d)[1] for d in
                tranco.sort_values("rank").head(C.ALLOWLIST_TOP)["domain"])
    print(f"Dataset: {(df.label == 0).sum():,} benign, {(df.label == 1).sum():,} DGA, "
          f"{len(both)} overlapping labels dropped")
    return df, ngram_fit, allow


def make_splits(df: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Add 'split' (train/val/test, stratified by family) and 'holdout' flag."""
    df = df.copy()
    train, rest = train_test_split(df.index, test_size=0.30, random_state=seed,
                                   stratify=df["family"])
    val, test = train_test_split(rest, test_size=0.50, random_state=seed,
                                 stratify=df.loc[rest, "family"])
    df.loc[train, "split"], df.loc[val, "split"], df.loc[test, "split"] = "train", "val", "test"

    fams = sorted(df.loc[df.label == 1, "family"].unique())
    hold = [f for f in C.HOLDOUT_FAMILIES if f in fams]
    rng = np.random.default_rng(seed)
    extra = [f for f in rng.permutation(fams) if f not in hold]
    hold += extra[: max(0, C.N_HOLDOUT - len(hold))]
    df["holdout"] = df["family"].isin(hold)
    print("Held-out families:", ", ".join(hold))
    return df
