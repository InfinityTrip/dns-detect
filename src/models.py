"""The four detectors. Each exposes fit(...) and score(X, df) -> higher = more suspicious."""
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from . import config as C


class EntropyBaseline:
    name = "Entropy threshold"

    def fit(self, X, y, df=None):
        return self

    def score(self, X, df=None):
        return X["entropy"].to_numpy()


class AllowlistEntropy:
    """Never flag a label in the Tranco top-N; otherwise use entropy."""
    name = "Allowlist + entropy"

    def __init__(self, allow):
        self.allow = allow

    def fit(self, X, y, df=None):
        return self

    def score(self, X, df):
        s = X["entropy"].to_numpy().astype(float)
        s[df["sld"].isin(self.allow).to_numpy()] = -np.inf
        return s


class RandomForestDetector:
    name = "Random Forest"

    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                            n_jobs=-1, random_state=C.SEED)

    def fit(self, X, y, df=None):
        self.model.fit(X, y)
        return self

    def score(self, X, df=None):
        return self.model.predict_proba(X)[:, 1]


class IsolationForestDetector:
    """Unsupervised: learns what benign names look like, scores distance from that."""
    name = "Isolation Forest"

    def __init__(self):
        self.model = IsolationForest(n_estimators=300, random_state=C.SEED, n_jobs=-1)

    def fit(self, X, y, df=None):
        self.model.fit(X[y == 0])          # benign only
        return self

    def score(self, X, df=None):
        return -self.model.score_samples(X)


def make_detectors(allow):
    return [EntropyBaseline(), AllowlistEntropy(allow),
            RandomForestDetector(), IsolationForestDetector()]


def threshold_at_fpr(benign_scores, target_fpr=C.TARGET_FPR):
    """Score above which only target_fpr of benign validation domains fall."""
    finite = benign_scores[np.isfinite(benign_scores)]
    return float(np.quantile(finite, 1 - target_fpr)) if len(finite) else np.inf
