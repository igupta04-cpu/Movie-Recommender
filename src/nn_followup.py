"""Follow-up experiment: can the neural network catch matrix factorization?

Two changes to the NN, tested separately and together:
  1. a wider hyperparameter search (random search over learning rate, embedding
     size, L2 strength, dropout, hidden layers and weight decay)
  2. genre features for each movie (multi-hot vector -> learned embedding)

To keep the comparison fair, MF also gets the genre features, with its own
small search. The original results in test_results.csv are left untouched.
"""
import json
import os

import numpy as np
import pandas as pd

from . import evaluate as ev
from . import models

N_SAMPLES = 30   # random-search budget per NN variant

NN_SPACE = {
    "lr": [1e-3, 3e-3, 5e-3],
    "k": [32, 64, 128],
    "reg": [0.003, 0.01, 0.03, 0.1],
    "dropout": [0.0, 0.2, 0.5],
    "hidden": ["64-32", "128-64", "256-128-64"],
    "weight_decay": [0.0, 0.01, 0.1],
}
MF_GENRE_GRID = [{"k": k, "reg": r} for k in (64, 128, 256) for r in (0.05, 0.1, 0.2)]


def genre_matrix(movies, movie_ids):
    """Multi-hot (n_movies x n_genres) matrix in the same order as movie_ids."""
    mv = movies.set_index("movieId").loc[movie_ids]
    genres = sorted({g for gl in mv["genre_list"] for g in gl if g != "(no genres listed)"})
    G = np.zeros((len(movie_ids), len(genres)), dtype=np.float32)
    col = {g: j for j, g in enumerate(genres)}
    for r, gl in enumerate(mv["genre_list"]):
        for g in gl:
            if g in col:
                G[r, col[g]] = 1.0
    return G, genres


def sample_configs(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({k: v[rng.integers(len(v))] for k, v in NN_SPACE.items()})
    return out


def _fmt(c):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else
                int(v) if isinstance(v, (np.integer, int)) else v) for k, v in c.items()}


def run(train, val, test, movies, movie_ids, nu, ni, seeds, results_dir, original_preds):
    G, genres = genre_matrix(movies, movie_ids)
    print(f"  {len(genres)} genres; every variant searched with the same {N_SAMPLES} configs")
    configs = [_fmt(c) for c in sample_configs(N_SAMPLES)]

    variants = {
        "NN, wider tuning": (models.NeuralRecommender, configs, {}),
        "NN + genres, wider tuning": (models.NeuralRecommender, configs, {"genre_matrix": G}),
        "MF + genres": (models.MatrixFactorization, MF_GENRE_GRID, {"genre_matrix": G}),
    }
    y = test["rating"].to_numpy()
    rows, preds, tuning_rows = [], {}, []
    for name, (cls, grid, extra) in variants.items():
        best, best_val = None, np.inf
        for c in grid:
            m = cls(nu, ni, **c, **extra).fit(train, val)
            v = ev.mse(ev.predict_df(m, val), val["rating"].to_numpy())
            tuning_rows.append({"variant": name, **c, "val_mse": v,
                                "epochs": len(m.history["train"])})
            if v < best_val:
                best, best_val = c, v
        print(f"  {name}: best val MSE {best_val:.4f} with {best}")
        seed_preds, mets = [], []
        for s in seeds:
            m = cls(nu, ni, **best, **extra, seed=s).fit(train, val)
            p = ev.predict_df(m, test)
            seed_preds.append(p)
            mets.append(ev.all_metrics(p, y))
        met = pd.DataFrame(mets)
        preds[name] = seed_preds[0]
        rows.append({"model": name, **met.mean().to_dict(),
                     "mse_seed_sd": float(met["mse"].std(ddof=1)),
                     "best_val_mse": best_val, "params": json.dumps(best)})
        print(f"    test MSE {rows[-1]['mse']:.4f}  acc {rows[-1]['accuracy']:.3f}  AUC {rows[-1]['auc']:.3f}")

    pd.DataFrame(tuning_rows).to_csv(os.path.join(results_dir, "tuning_followup.csv"), index=False)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(results_dir, "test_results_followup.csv"), index=False)

    all_preds = {**original_preds, **preds}
    comps = []
    for a, b in [("NN, wider tuning", "Neural network"),
                 ("NN + genres, wider tuning", "Neural network"),
                 ("NN + genres, wider tuning", "Matrix factorization"),
                 ("NN, wider tuning", "Matrix factorization"),
                 ("MF + genres", "Matrix factorization"),
                 ("NN + genres, wider tuning", "MF + genres")]:
        d, lo, hi = ev.paired_bootstrap_diff(all_preds[a], all_preds[b], y)
        comps.append({"model_a": a, "model_b": b, "mse_a_minus_b": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(comps).to_csv(os.path.join(results_dir, "paired_comparisons_followup.csv"), index=False)

    # error by how many training ratings the movie has: genres should help rare movies
    cnt = train.groupby("i").size()
    n_movie = test["i"].map(cnt).fillna(0).to_numpy()
    bins = [(0, 1, "0 (unseen)"), (1, 5, "1-4"), (5, 20, "5-19"), (20, np.inf, "20+")]
    pop = []
    for name in ["Matrix factorization", "Neural network", "NN + genres, wider tuning"]:
        e = (all_preds[name] - y) ** 2
        for lo, hi, lab in bins:
            m = (n_movie >= lo) & (n_movie < hi)
            pop.append({"model": name, "bucket": lab, "mse": float(e[m].mean()), "n_test": int(m.sum())})
    pop = pd.DataFrame(pop)
    pop.to_csv(os.path.join(results_dir, "error_by_movie_popularity_followup.csv"), index=False)
    return out, pop
