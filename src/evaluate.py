"""Metrics: rating error (MSE/RMSE) and 'will the user enjoy it?' classification."""
import numpy as np
from sklearn.metrics import roc_auc_score

LIKE_THRESHOLD = 4.0  # a rating of 4 or higher means the user enjoyed the movie


def predict_df(model, df):
    return model.predict(df["u"].to_numpy(), df["i"].to_numpy())


def mse(pred, y):
    return float(np.mean((pred - y) ** 2))


def classification(pred, y, thr=LIKE_THRESHOLD):
    p, t = pred >= thr, y >= thr
    tp = np.sum(p & t)
    prec = tp / max(p.sum(), 1)
    rec = tp / max(t.sum(), 1)
    return {
        "accuracy": float(np.mean(p == t)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
    }


def all_metrics(pred, y):
    out = {"mse": mse(pred, y), "rmse": float(np.sqrt(mse(pred, y)))}
    out.update(classification(pred, y))
    # threshold-free check: how well do predicted ratings rank liked above not-liked?
    out["auc"] = float(roc_auc_score(y >= LIKE_THRESHOLD, pred))
    return out


def bootstrap_ci(pred, y, metric, n_boot=1000, seed=0):
    """95% bootstrap confidence interval over test ratings."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(metric(pred[idx], y[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_bootstrap_diff(pred_a, pred_b, y, n_boot=1000, seed=0):
    """Bootstrap CI for MSE(a) - MSE(b) on the same resampled test ratings."""
    rng = np.random.default_rng(seed)
    ea, eb = (pred_a - y) ** 2, (pred_b - y) ** 2
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(ea[idx].mean() - eb[idx].mean())
    return float(np.mean(ea - eb)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
