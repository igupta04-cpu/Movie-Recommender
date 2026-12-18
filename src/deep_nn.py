"""Follow-up 2 (TA feedback): is the neural network just too small?

The original NN had two hidden layers (64-32). Here we search deeper and wider
MLPs (4-5 hidden layers, up to 1024 units, optional batch norm), with and
without genre features, using the same validation-set random search, the same
training loop and the same 3 seeds as every other model.
"""
import json
import os

import numpy as np
import pandas as pd

from . import evaluate as ev
from . import models, recommend
from .nn_followup import genre_matrix

N_SAMPLES = 24

DEEP_SPACE = {
    "lr": [1e-3, 3e-3],
    "k": [64, 128],
    "reg": [0.01, 0.03, 0.1],
    "dropout": [0.2, 0.3, 0.5],
    "hidden": ["512-256-128-64", "1024-512-256-128", "256-256-128-128-64", "512-512-256-256-128"],
    "weight_decay": [0.0, 0.01],
    "batchnorm": [False, True],
}


def _configs(n, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = {k: v[rng.integers(len(v))] for k, v in DEEP_SPACE.items()}
        out.append({k: (bool(v) if isinstance(v, (bool, np.bool_)) else
                        float(v) if isinstance(v, (float, np.floating)) else
                        int(v) if isinstance(v, (int, np.integer)) else str(v))
                    for k, v in c.items()})
    return out


def n_params(model):
    return sum(p.numel() for n, p in model.net.named_parameters() if n.startswith("mlp"))


def run(train, val, test, movies, movie_ids, nu, ni, seeds, results_dir, reference):
    """reference: list of (name, cls, params, extra) for the existing models to re-score
    on top-10 lists alongside the deep ones."""
    G, _ = genre_matrix(movies, movie_ids)
    configs = _configs(N_SAMPLES)
    variants = {"Deep NN": {}, "Deep NN + genres": {"genre_matrix": G}}
    y = test["rating"].to_numpy()
    tuning, rows, fitted = [], [], {}
    for name, extra in variants.items():
        best, best_val = None, np.inf
        for c in configs:
            m = models.NeuralRecommender(nu, ni, **c, **extra).fit(train, val)
            v = ev.mse(ev.predict_df(m, val), val["rating"].to_numpy())
            tuning.append({"variant": name, **c, "val_mse": v, "epochs": len(m.history["train"]),
                           "mlp_params": n_params(m)})
            if v < best_val:
                best, best_val = c, v
        print(f"  {name}: best val MSE {best_val:.4f} with {best}")
        mets, preds = [], []
        for s in seeds:
            m = models.NeuralRecommender(nu, ni, **best, **extra, seed=s).fit(train, val)
            p = ev.predict_df(m, test)
            preds.append(p)
            mets.append(ev.all_metrics(p, y))
            if s == seeds[0]:
                fitted[name] = m
        met = pd.DataFrame(mets)
        rows.append({"model": name, **met.mean().to_dict(),
                     "mse_seed_sd": float(met["mse"].std(ddof=1)), "best_val_mse": best_val,
                     "mlp_params": n_params(fitted[name]), "params": json.dumps(best),
                     "_pred": preds[0]})
        print(f"    test MSE {rows[-1]['mse']:.4f}  acc {rows[-1]['accuracy']:.3f}  AUC {rows[-1]['auc']:.3f}")
    pd.DataFrame(tuning).to_csv(os.path.join(results_dir, "tuning_deep_nn.csv"), index=False)

    # reference models (same seeds) so the table is self-contained
    for name, cls, params, extra in reference:
        mets, preds = [], []
        for s in seeds:
            m = cls(nu, ni, **params, **extra, seed=s).fit(train, val)
            p = ev.predict_df(m, test)
            preds.append(p)
            mets.append(ev.all_metrics(p, y))
            if s == seeds[0]:
                fitted[name] = m
        met = pd.DataFrame(mets)
        rows.append({"model": name, **met.mean().to_dict(),
                     "mse_seed_sd": float(met["mse"].std(ddof=1)), "best_val_mse": np.nan,
                     "mlp_params": n_params(fitted[name]) if hasattr(fitted[name].net, "mlp") else 0,
                     "params": json.dumps(params), "_pred": preds[0]})
    out = pd.DataFrame(rows)

    # paired comparisons on the seed-0 predictions
    P = dict(zip(out.model, out._pred))
    comps = []
    for a, b in [("Deep NN", "Neural network (original)"),
                 ("Deep NN + genres", "NN + genres (follow-up 1)"),
                 ("Deep NN + genres", "MF + genres"),
                 ("Deep NN", "Matrix factorization")]:
        if a in P and b in P:
            d, lo, hi = ev.paired_bootstrap_diff(P[a], P[b], y)
            comps.append({"model_a": a, "model_b": b, "mse_a_minus_b": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(comps).to_csv(os.path.join(results_dir, "paired_comparisons_deep_nn.csv"), index=False)

    # top-10 hit rate for every model, ranked by predicted rating and blended with popularity
    alpha_rows = []
    hit = {}
    for name in out.model:
        m = fitted[name]
        a, _ = recommend.tune_alpha(m, train, val, nu, ni)
        res, _ = recommend.evaluate_lists(
            [recommend.ModelScorer("rating", m, ni),
             recommend.PopularityBlend("blend", m, ni, train, a)], train, val, test, nu)
        hit[name] = (res["hit_rate@10"].iloc[0], res["hit_rate@10"].iloc[1], a)
        alpha_rows.append({"model": name, "alpha": a})
    out["hit_rate@10_by_rating"] = [hit[n][0] for n in out.model]
    out["hit_rate@10_with_popularity"] = [hit[n][1] for n in out.model]
    out["popularity_alpha"] = [hit[n][2] for n in out.model]
    out = out.drop(columns="_pred")
    out.to_csv(os.path.join(results_dir, "test_results_deep_nn.csv"), index=False)
    print(out[["model", "mse", "accuracy", "auc", "hit_rate@10_by_rating",
               "hit_rate@10_with_popularity", "mlp_params"]].round(4).to_string(index=False))
    return out
