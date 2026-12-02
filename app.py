"""Streamlit dashboard:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src import config as C
from src.features import feature_names
from src.storage import has_table, load_table

st.set_page_config(page_title="DNS Malicious Domain Detection", layout="wide")


@st.cache_data
def table(name):
    return load_table(name) if has_table(name) else None


page = st.sidebar.radio("Page", ["Overview", "Detections & models"])
st.sidebar.caption("Data: Tranco (benign), UMUDGA (DGA), optional live capture")

dataset = table("dataset")
if dataset is None:
    st.error("No data yet. Run `python run_pipeline.py all` first.")
    st.stop()

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("DNS data overview")
    live_pk = table("live_packets")
    if live_pk is not None:
        st.subheader("Your network")
        summ = table("live_summary").iloc[0]
        c = st.columns(4)
        c[0].metric("DNS queries", f"{int(summ.queries):,}")
        c[1].metric("Unique names", f"{int(summ.unique_names):,}")
        c[2].metric("Queries / min", f"{summ.queries_per_min:.1f}")
        c[3].metric("NXDOMAIN share", f"{summ.nxdomain_ratio:.1%}")
        q = live_pk[live_pk.is_response == 0].copy()
        q["time"] = pd.to_datetime(q.ts, unit="s").dt.floor("5min")
        st.caption("Queries per 5 minutes")
        st.line_chart(q.groupby("time").size().rename("queries"))
        left, right = st.columns(2)
        left.caption("Most queried names")
        left.dataframe(q.qname.value_counts().head(15).rename("queries"), use_container_width=True)
        right.caption("Query types")
        right.bar_chart(q.qtype.value_counts().rename("queries"))
        r = live_pk[live_pk.is_response == 1]
        if len(r):
            right.caption("Response codes")
            right.dataframe(r.rcode.value_counts().rename("responses"), use_container_width=True)
        st.divider()

    st.subheader("Training data")
    c = st.columns(3)
    c[0].metric("Benign domains (Tranco)", f"{(dataset.label == 0).sum():,}")
    c[1].metric("DGA domains (UMUDGA)", f"{(dataset.label == 1).sum():,}")
    c[2].metric("Malware families", dataset.loc[dataset.label == 1, "family"].nunique())
    feat = st.selectbox("Compare a feature: benign vs DGA", feature_names(), index=1)
    d = dataset.assign(cls=dataset.label.map({0: "benign", 1: "DGA"}))
    bins = pd.cut(d[feat], 30)
    hist = d.groupby([bins, "cls"], observed=False).size().unstack(fill_value=0)
    hist = hist.div(hist.sum()).set_index(hist.index.map(lambda i: round(i.mid, 2)))
    st.bar_chart(hist)
    st.caption("Share of each class per bin")

# ------------------------------------------------------------------ Detections
else:
    st.title("Detections and model comparison")
    metrics = table("metrics")
    if metrics is None:
        st.error("Run `python run_pipeline.py evaluate` first.")
        st.stop()
    st.subheader("Results")
    show = metrics[["experiment", "detector", "pr_auc", "recall", "fpr", "f1",
                    *[f"precision_at_{p:g}" for p in C.PREVALENCES]]]
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns[2:]}),
                 use_container_width=True, hide_index=True)
    st.caption(f"Thresholds chosen on validation so {C.TARGET_FPR:.1%} of benign names are flagged. "
               "precision_at_p = precision if p of all names were malicious.")
    a, b = st.columns(2)
    if (C.RESULTS / "pr_curves.png").exists():
        a.image(str(C.RESULTS / "pr_curves.png"))
    if (C.RESULTS / "feature_importance.png").exists():
        b.image(str(C.RESULTS / "feature_importance.png"))

    fam = table("family_recall")
    if fam is not None:
        st.subheader("Recall on held-out families")
        h = fam[fam.experiment == "Family holdout"].pivot(index="family", columns="detector",
                                                          values="recall")
        st.dataframe(h.style.format("{:.2f}"), use_container_width=True)

    det = st.selectbox("Detector", metrics.detector.unique(), index=2)
    live_s = table("live_scores")
    if live_s is not None:
        st.subheader("Flagged in your traffic (all are false positives)")
        fp = table("live_false_positives")
        st.dataframe(fp, use_container_width=True, hide_index=True)
        flagged = live_s[live_s[f"flag::{det}"]].sort_values(f"score::{det}", ascending=False)
        st.dataframe(flagged[["qname", "queries", "category", f"score::{det}"]],
                     use_container_width=True, hide_index=True)
        st.bar_chart(flagged.category.value_counts().rename("flagged names"))

    st.subheader("Highest-scoring test domains")
    sc = table("test_scores")
    top = sc[(sc.detector == det) & (sc.experiment == "Random split")]
    top = top.sort_values("score", ascending=False).head(200)
    st.dataframe(top[["domain", "family", "label", "score", "flagged"]],
                 use_container_width=True, hide_index=True)
    pick = st.selectbox("Drill down on a domain", top.domain.head(50))
    row = dataset[dataset.domain == pick]
    if len(row):
        detail = row[["domain", "family", "sld", "tld", *feature_names()]].iloc[0]
        detail = detail.map(lambda v: f"{v:.3f}" if isinstance(v, float) else str(v))
        st.table(detail.rename("value"))
