"""Train and evaluate every detector on two experiments, save metrics and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve

from . import config as C
from .models import make_detectors, threshold_at_fpr

# Fixed categorical order: one color per detector, never reassigned.
COLORS = {"Entropy threshold": "#257de0", "Allowlist + entropy": "#f47230",
          "Random Forest": "#00b894", "Isolation Forest": "#f2a600"}
INK, MUTED, GRID, AXIS = "#1f1f1f", "#5c5c5c", "#e7e7e7", "#c2c2c2"


def precision_at_prevalence(tpr, fpr, prev):
    denom = tpr * prev + fpr * (1 - prev)
    return tpr * prev / denom if denom > 0 else float("nan")


def experiment_masks(df):
    """Rows used for train / val / test in each experiment."""
    benign_test = (df.split == "test") & (df.label == 0)
    return {
        "Random split": dict(
            train=df.split == "train", val=df.split == "val", test=df.split == "test"),
        "Family holdout": dict(
            train=(df.split == "train") & ~df.holdout,
            val=(df.split == "val") & ~df.holdout,
            test=benign_test | ((df.split == "test") & df.holdout)),
    }


def run(df, X, allow):
    y = df["label"].to_numpy()
    metrics, scores, fam_rows, fitted = [], [], [], {}
    for exp, m in experiment_masks(df).items():
        for det in make_detectors(allow):
            det.fit(X[m["train"]], y[m["train"]], df[m["train"]])
            val_s = det.score(X[m["val"]], df[m["val"]])
            thr = threshold_at_fpr(val_s[y[m["val"]] == 0])
            s = det.score(X[m["test"]], df[m["test"]])
            yt = y[m["test"]]
            flag = s > thr
            tpr = flag[yt == 1].mean()
            fpr = flag[yt == 0].mean()
            prec = flag[yt == 1].sum() / max(flag.sum(), 1)
            finite = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1)
            row = dict(experiment=exp, detector=det.name, pr_auc=average_precision_score(yt, finite),
                       threshold=thr, recall=tpr, fpr=fpr, precision_balanced=prec,
                       f1=2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0)
            for p in C.PREVALENCES:
                row[f"precision_at_{p:g}"] = precision_at_prevalence(tpr, fpr, p)
            metrics.append(row)
            t = df.loc[m["test"], ["domain", "sld", "family", "label"]].copy()
            t["experiment"], t["detector"], t["score"], t["flagged"] = exp, det.name, finite, flag
            scores.append(t)
            for fam, g in t[t.label == 1].groupby("family"):
                fam_rows.append(dict(experiment=exp, detector=det.name, family=fam,
                                     recall=g["flagged"].mean(), n=len(g)))
            if exp == "Random split":
                fitted[det.name] = (det, thr)
    return (pd.DataFrame(metrics), pd.concat(scores, ignore_index=True),
            pd.DataFrame(fam_rows), fitted)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def plot_pr_curves(scores, path):
    exps = list(scores["experiment"].unique())
    fig, axes = plt.subplots(1, len(exps), figsize=(11, 4.5), sharey=True)
    for ax, exp in zip(np.atleast_1d(axes), exps):
        sub = scores[scores.experiment == exp]
        for name, color in COLORS.items():
            g = sub[sub.detector == name]
            if g.empty:
                continue
            p, r, _ = precision_recall_curve(g["label"], g["score"])
            ax.plot(r, p, color=color, linewidth=2, label=name)
        ax.set_title(exp, color=INK, loc="left", fontsize=12)
        ax.set_xlabel("Recall", color=MUTED)
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.02)
        _style(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Precision", color=MUTED)
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=9.5, labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_importance(rf, X_val, y_val, path):
    res = permutation_importance(rf.model, X_val, y_val, n_repeats=5,
                                 random_state=C.SEED, scoring="average_precision", n_jobs=-1)
    imp = pd.Series(res.importances_mean, index=X_val.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(imp.index, imp.values, color=COLORS["Random Forest"], height=0.6)
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled", color=MUTED)
    ax.set_title("Random Forest: permutation importance", color=INK, loc="left", fontsize=12)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return imp.rename("importance").reset_index().rename(columns={"index": "feature"})
