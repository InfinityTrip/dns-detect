"""One command from raw downloads to results.

    python run_pipeline.py data              # sample + split + features -> DuckDB
    python run_pipeline.py evaluate          # train detectors, metrics, plots
    python run_pipeline.py live --pcap capture.pcapng   # optional, your traffic
    python run_pipeline.py all               # data + evaluate
"""
import argparse
import os

import joblib
import pandas as pd

from src import config as C
from src import data, evaluate, features, live
from src.storage import load_table, save_table

ARTIFACTS = C.RESULTS / "artifacts.joblib"


def step_data():
    tranco = data.load_tranco()
    dga = data.load_umudga()
    df, ngram_fit, allow = data.build_dataset(tranco, dga)
    df = data.make_splits(df)
    ngram = features.NGramModel(3).fit(ngram_fit)
    words = features.WordCoverage.from_file()
    X = features.extract(df, ngram, words)
    save_table(pd.concat([df, X], axis=1), "dataset")
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(ngram=ngram, words=words, allow=allow), ARTIFACTS)
    print(f"Saved {len(df):,} rows with {X.shape[1]} features")


def step_evaluate():
    full = load_table("dataset")
    art = joblib.load(ARTIFACTS)
    cols = features.feature_names()
    df = full.drop(columns=[c for c in full.columns if c in features.FEATURES + ["tld_common"]])
    df["holdout"] = df["holdout"].astype(bool)
    X = full[cols]
    metrics, scores, fam, fitted = evaluate.run(df, X, art["allow"])
    save_table(metrics, "metrics")
    save_table(scores, "test_scores")
    save_table(fam, "family_recall")
    evaluate.plot_pr_curves(scores, C.RESULTS / "pr_curves.png")
    rf = fitted["Random Forest"][0]
    val = (df.split == "val").to_numpy()
    imp = evaluate.plot_importance(rf, X[val], df.label[val], C.RESULTS / "feature_importance.png")
    save_table(imp, "feature_importance")
    art["detectors"] = fitted
    joblib.dump(art, ARTIFACTS)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(metrics.to_string(index=False))


def step_live(pcap):
    art = joblib.load(ARTIFACTS)
    packets = live.parse_pcap(pcap, salt=os.environ.get("DNS_SALT", "change-me"))
    summary = live.summarize(packets)
    scored = live.score_live(packets, art["detectors"], art["ngram"], art["words"])
    fp = live.false_positive_table(scored, summary["hours"])
    save_table(packets, "live_packets")
    save_table(scored, "live_scores")
    save_table(fp, "live_false_positives")
    save_table(pd.DataFrame([summary]), "live_summary")
    print(summary)
    print(fp.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["data", "evaluate", "live", "all"])
    ap.add_argument("--pcap", help="path to a .pcap/.pcapng capture (live step)")
    a = ap.parse_args()
    if a.step in ("data", "all"):
        step_data()
    if a.step in ("evaluate", "all"):
        step_evaluate()
    if a.step == "live":
        if not a.pcap:
            ap.error("live needs --pcap")
        step_live(a.pcap)
