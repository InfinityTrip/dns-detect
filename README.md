# DNS Analytics and Malicious Domain Detection

CS 462 final project. Detects algorithmically generated (DGA) domains from the
domain name alone, compares a simple entropy threshold with machine learning,
tests generalization to malware families never seen in training, and shows the
results in a Streamlit dashboard. Optionally scores a real DNS capture to count
false alarms.

## Results

| Detector | PR-AUC (random split) | PR-AUC (family holdout) | Recall at 0.1% FPR | Precision at 1% prevalence |
| --- | --- | --- | --- | --- |
| Entropy threshold | 0.754 | 0.278 | 0.059 | 0.355 |
| Allowlist + entropy | 0.755 | 0.279 | 0.059 | 0.355 |
| Random Forest | **0.967** | **0.685** | **0.390** | **0.829** |
| Isolation Forest | 0.803 | 0.320 | 0.022 | 0.294 |

From `python run_pipeline.py evaluate`. Recall and precision columns are for the
random split, at the threshold that flags 0.1% of benign validation names.
At 0.1% prevalence the Random Forest's precision drops to 0.324.

- **Held-out families (Random Forest recall):** qakbot 0.55, necurs 0.44,
  ramdo 0.41, and 0.00 for the word-based matsnu and pizd.
- **Word-based DGAs are the failure case:** matsnu, pizd, suppobox 1-3 and the
  four gozi variants have 0% recall even in the random split.
- **Strongest features** (permutation importance): `ngram_score` (0.234),
  then `length` (0.074).
- **TLD ablation** (`USE_TLD_FEATURE = False`): Random Forest PR-AUC 0.964
  (random) and 0.703 (holdout), so the model does not rely on the TLD.

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data (not in the repo)

Put these in `data/raw/`:

| File | Source |
| --- | --- |
| `tranco.csv` | Tranco top 1M list, https://tranco-list.eu/ (unzipped, `rank,domain`) |
| `umudga/` | UMUDGA dataset, https://data.mendeley.com/datasets/y8ph45msv8 (extracted; the loader finds the per-family domain lists) |
| `words.txt` | English word list, one word per line: https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english-no-swears.txt |

**Tranco list used:** ID `N2V3W` (generated 2026-11-30), https://tranco-list.eu/list/N2V3W/1000000

## Run

```bash
python run_pipeline.py all                    # build dataset + train + evaluate
python run_pipeline.py live --pcap my.pcapng  # optional: score your own DNS capture
streamlit run app.py                          # dashboard
```

Outputs: `data/processed/dns.duckdb` (tables `dataset`, `metrics`, `test_scores`,
`family_recall`, `feature_importance`, `live_*`) and plots in `results/`.

## Method

- **Features** are computed on the registrable label (`example` in
  `cdn.example.co.uk`): length, character entropy, digit ratio, vowel ratio,
  longest consonant run, hyphens, distinct-character ratio, character 3-gram
  log-likelihood, dictionary-word coverage, and whether the TLD is common.
- **The 3-gram model** is fit on 100k Tranco domains that are never used for
  training or testing.
- **Detectors:** entropy threshold; Tranco top-10k allowlist + entropy; Random
  Forest; Isolation Forest trained on benign names only.
- **Thresholds** are set on the validation set so 0.1% of benign names are flagged.
- **Evaluation:** a stratified 70/15/15 split, and a family-holdout split where
  5 malware families are absent from training. Precision is also reported at
  realistic malicious shares of 1% and 0.1%.

## Privacy

Raw captures never leave your machine: `data/` and `*.pcap*` are git-ignored,
client IPs are salted-hashed at parse time (set `DNS_SALT`), and only aggregate
results are published.

## Project layout

```
run_pipeline.py      one command, pipeline steps
app.py               Streamlit dashboard
src/config.py        all settings
src/data.py          loading, sampling, splits
src/domains.py       hostname -> (subdomain, label, suffix)
src/features.py      lexical features, 3-gram model, word coverage
src/models.py        the four detectors and thresholding
src/evaluate.py      experiments, metrics, plots
src/live.py          pcap parsing, live scoring, false-positive summary
src/storage.py       DuckDB (CSV fallback)
tests/make_synthetic.py  fake inputs for a smoke test
```
