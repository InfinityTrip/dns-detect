"""Project-wide settings. Change values here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
DB_PATH = DATA_PROC / "dns.duckdb"

# Raw inputs (put the downloads here)
TRANCO_CSV = DATA_RAW / "tranco.csv"          # "rank,domain", no header (zip also works)
UMUDGA_DIR = DATA_RAW / "umudga"              # extracted UMUDGA archive
WORDLIST = DATA_RAW / "words.txt"             # optional, one English word per line

SEED = 42
N_BENIGN = 50_000          # Tranco domains used as benign samples
N_PER_FAMILY = 1_000       # DGA domains sampled per malware family
N_NGRAM_FIT = 100_000      # Tranco domains used ONLY to fit the 3-gram model
ALLOWLIST_TOP = 10_000     # Tranco top-N treated as always benign by the allowlist detector

# UMUDGA folders that are not malware: 'legit' holds benign domains.
EXCLUDE_FAMILIES = {"legit"}

# Families with fewer distinct registrable labels than this (after dedup) are
# dropped. These are DGAs that randomize the *subdomain* under a dynamic-DNS
# provider (e.g. corebot/symmi -> *.ddns.net), which label-only features
# cannot see. They are printed and reported as a limitation.
MIN_FAMILY_SIZE = 100

# Families held out entirely for the generalization test. Names that are not
# present in the data are ignored; if fewer than N_HOLDOUT remain, random
# families are added (fixed seed) and printed.
# Chosen from families with a single variant in UMUDGA, so no sibling variant
# (e.g. suppobox_2 vs suppobox_1) leaks the generator into training.
# Two word-based (matsnu, pizd) and three random-character ones.
HOLDOUT_FAMILIES = ["matsnu", "pizd", "qakbot", "necurs", "ramdo"]
N_HOLDOUT = 5

# Alert threshold: chosen on validation so that this share of benign
# domains is flagged (0.001 = 1 in 1,000).
TARGET_FPR = 0.001

# Realistic base rates for reporting precision (malicious share of domains).
PREVALENCES = [0.01, 0.001]

USE_TLD_FEATURE = True     # set False for the TLD ablation run
