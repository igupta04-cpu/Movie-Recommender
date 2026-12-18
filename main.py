"""Reproduce every number and figure:   python main.py

Runs the whole analysis twice:
  * chronological split (main results)  -> results/,              figures/
  * random split (comparison)           -> results/random_split/, figures/random_split/
then draws figures/fig6_split_comparison.png. Use --split time|random to run one.

Steps
 1. download + clean MovieLens Small, split each user's ratings 80/10/10
 2. tune each model's hyperparameters on the validation set
 3. retrain the chosen settings, evaluate once on the test set
 3b. follow-up: wider NN tuning and genre features (does the NN catch MF?)
 3c. follow-up 2: deeper/wider neural networks (TA feedback)
 5. turn predictions into top-10 recommendation lists and evaluate them
 6. write results/ (tables) and figures/ (PNGs)
"""
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src import data, deep_nn, evaluate as ev, models, nn_followup, plots, recommend

SEED = 0
FINAL_SEEDS = [0, 1, 2]          # neural models are retrained with 3 seeds
ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")          # set per split in main()
SPLITS = {"time": "", "random": "random_split"}  # split mode -> output subfolder

GRIDS = {
    "bias": {"reg": [0, 1, 2, 5, 10, 20, 50]},
    "svd": {"k": [1, 2, 5, 10, 20, 50, 100, 200]},
    "mf": {"k": [8, 32, 64, 128], "reg": [0.05, 0.1, 0.2]},
    "nn": {"k": [16, 32, 64], "reg": [0.01, 0.1], "dropout": [0.2, 0.5]},
}


def val_mse(model, val):
    return ev.mse(ev.predict_df(model, val), val["rating"].to_numpy())


def grid_search(name, cls, grid, train, val, nu, ni):
    rows = []
    keys = list(grid)
    for combo in itertools.product(*grid.values()):
        params = dict(zip(keys, combo))
        m = cls(nu, ni, **params).fit(train, val)
        row = {**params, "val_mse": val_mse(m, val)}
        if hasattr(m, "history"):
            row["epochs"] = len(m.history["train"])
        rows.append(row)
        print(f"  {name} {params} -> val MSE {row['val_mse']:.4f}")
    df = pd.DataFrame(rows).sort_values("val_mse")
    df.to_csv(os.path.join(RESULTS, f"tuning_{name}.csv"), index=False)
    best = df.iloc[0][keys].to_dict()
    # pandas turns ints into floats; put them back
    best = {k: (int(v) if float(v).is_integer() and k == "k" else float(v)) for k, v in best.items()}
    return best, df


def run_deep_nn(train, val, test, movies, movie_ids, nu, ni, best, follow):
    print("[3c] Follow-up 2: deeper neural networks")
    G, _ = nn_followup.genre_matrix(movies, movie_ids)
    fparams = follow.set_index("model")["params"].map(json.loads)
    ref = [("Neural network (original)", models.NeuralRecommender, best["nn"], {}),
           ("NN + genres (follow-up 1)", models.NeuralRecommender,
            fparams["NN + genres, wider tuning"], {"genre_matrix": G}),
           ("Matrix factorization", models.MatrixFactorization, best["mf"], {}),
           ("MF + genres", models.MatrixFactorization, fparams["MF + genres"], {"genre_matrix": G})]
    deep = deep_nn.run(train, val, test, movies, movie_ids, nu, ni, FINAL_SEEDS, RESULTS, ref)
    plots.deep_nn_comparison(deep)


def main(split_mode="time"):
    global RESULTS
    RESULTS = os.path.join(ROOT, "results", SPLITS[split_mode])
    plots.FIG_DIR = os.path.join(ROOT, "figures", SPLITS[split_mode])
    print(f"===== {split_mode} split -> {os.path.relpath(RESULTS, ROOT)} =====")
    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    np.random.seed(SEED)
    os.makedirs(RESULTS, exist_ok=True)

    # 1. data -----------------------------------------------------------------
    print("[1] Data")
    data.download()
    ratings, movies = data.load()
    ratings, user_ids, movie_ids = data.encode(ratings)
    nu, ni = len(user_ids), len(movie_ids)
    sp = data.split(ratings, seed=SEED, mode=split_mode)
    train, val, test = sp["train"], sp["val"], sp["test"]
    print(f"  users={nu} movies={ni} train={len(train)} val={len(val)} test={len(test)}")
    cold = ~test["i"].isin(train["i"])
    print(f"  {cold.mean():.1%} of test ratings are for movies never seen in training")
    plots.data_overview(ratings, train)

    # 2. tuning on validation -----------------------------------------------
    print("[2] Hyperparameter tuning (validation set)")
    best = {}
    best["bias"], _ = grid_search("bias", models.BiasBaseline, GRIDS["bias"], train, val, nu, ni)
    best["svd"], svd_tab = grid_search("svd", models.TruncatedSVD, GRIDS["svd"], train, val, nu, ni)
    best["mf"], _ = grid_search("mf", models.MatrixFactorization, GRIDS["mf"], train, val, nu, ni)
    best["nn"], _ = grid_search("nn", models.NeuralRecommender, GRIDS["nn"], train, val, nu, ni)
    best["svd"]["bias_reg"] = best["bias"]["reg"]
    print("  chosen:", best)

    # Visual 1: train/val MSE vs k (fixed 30 epochs, no early stopping, so
    # overfitting is visible rather than hidden by stopping early)
    print("[2b] Latent-dimension sweep")
    curve = []
    for reg, label in [(0.01, "weak L2 (λ=0.01)"), (best["mf"]["reg"], f"tuned L2 (λ={best['mf']['reg']:g})")]:
        for k in [1, 2, 4, 8, 16, 32, 64, 128]:
            m = models.MatrixFactorization(nu, ni, k=k, reg=reg, epochs=30,
                                           early_stopping=False).fit(train, val)
            curve.append({"k": k, "reg": reg, "reg_label": label,
                          "train_mse": m.history["train"][-1], "val_mse": m.history["val"][-1]})
            print(f"  λ={reg} k={k}: train {curve[-1]['train_mse']:.3f} val {curve[-1]['val_mse']:.3f}")
    curve = pd.DataFrame(curve)
    curve.to_csv(os.path.join(RESULTS, "latent_dimension_sweep.csv"), index=False)
    plots.dimension_curve(curve)

    # 3. final models, evaluated once on test ---------------------------------
    print("[3] Final evaluation (test set)")
    y = test["rating"].to_numpy()
    specs = [
        ("Global mean", models.GlobalMean, {}, [SEED]),
        ("User + movie bias", models.BiasBaseline, best["bias"], [SEED]),
        ("Truncated SVD", models.TruncatedSVD, best["svd"], [SEED]),
        ("Matrix factorization", models.MatrixFactorization, best["mf"], FINAL_SEEDS),
        ("Neural network", models.NeuralRecommender, best["nn"], FINAL_SEEDS),
    ]
    rows, preds, fitted = [], {}, {}
    for name, cls, params, seeds in specs:
        seed_preds, seed_metrics = [], []
        for s in seeds:
            kw = dict(params, seed=s) if cls in (models.MatrixFactorization, models.NeuralRecommender) else params
            m = cls(nu, ni, **kw).fit(train, val)
            p = ev.predict_df(m, test)
            seed_preds.append(p)
            seed_metrics.append(ev.all_metrics(p, y))
            if s == SEED:
                fitted[name] = m
        p = seed_preds[0]   # seed-0 predictions for bootstrap intervals and plots
        preds[name] = p
        met = pd.DataFrame(seed_metrics)
        row = {"model": name, **met.mean().to_dict(),
               "mse_seed_sd": float(met["mse"].std(ddof=1)) if len(seeds) > 1 else 0.0,
               "acc_seed_sd": float(met["accuracy"].std(ddof=1)) if len(seeds) > 1 else 0.0,
               "n_seeds": len(seeds), "params": json.dumps(params)}
        # 95% bootstrap interval from the seed-0 predictions, re-centred on the
        # seed-averaged value so the bar and its interval line up
        p0 = seed_metrics[0]
        for key, short, fn, nb in [
                ("mse", "mse", ev.mse, 1000),
                ("accuracy", "acc", lambda a, b: ev.classification(a, b)["accuracy"], 1000),
                ("auc", "auc", lambda a, b: roc_auc_score(b >= ev.LIKE_THRESHOLD, a), 300)]:
            lo, hi = ev.bootstrap_ci(p, y, fn, n_boot=nb)
            row[f"{short}_lo"] = row[key] - (p0[key] - lo)
            row[f"{short}_hi"] = row[key] + (hi - p0[key])
        rows.append(row)
        print(f"  {name:22s} MSE {row['mse']:.4f}  acc {row['accuracy']:.3f}  AUC {row['auc']:.3f}")
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULTS, "test_results.csv"), index=False)
    majority_acc = float(np.mean(y < ev.LIKE_THRESHOLD))

    # Is the improvement real? paired bootstrap on the same test ratings
    comps = []
    for a, b in [("Matrix factorization", "User + movie bias"),
                 ("Neural network", "User + movie bias"),
                 ("Neural network", "Matrix factorization"),
                 ("Truncated SVD", "User + movie bias")]:
        d, lo, hi = ev.paired_bootstrap_diff(preds[a], preds[b], y)
        comps.append({"model_a": a, "model_b": b, "mse_a_minus_b": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(comps).to_csv(os.path.join(RESULTS, "paired_comparisons.csv"), index=False)
    plots.model_comparison(summary, majority_acc)

    # error by user activity
    n_train = train.groupby("u").size()
    bins = [0, 30, 100, 300, np.inf]
    labels = ["<30", "30-99", "100-299", "300+"]
    bucket = pd.cut(test["u"].map(n_train), bins=bins, labels=labels, right=False)
    act = []
    for name in ["User + movie bias", "Matrix factorization", "Neural network"]:
        e = (preds[name] - y) ** 2
        for b in labels:
            msk = (bucket == b).to_numpy()
            act.append({"model": name, "bucket": b, "mse": float(e[msk].mean()),
                        "n_test": int(msk.sum()), "n_users": int(test.loc[msk, "u"].nunique())})
    act = pd.DataFrame(act)
    act.to_csv(os.path.join(RESULTS, "error_by_user_activity.csv"), index=False)
    plots.error_by_activity(act)

    # Follow-up: wider NN tuning + genre features (original results above are unchanged)
    print("[3b] Follow-up: can the neural network catch matrix factorization?")
    follow, pop = nn_followup.run(train, val, test, movies, movie_ids, nu, ni,
                                  FINAL_SEEDS, RESULTS, preds)
    plots.followup_comparison(summary, follow, pop)

    # Follow-up 2 (TA feedback): deeper / wider neural networks, chronological split only
    # (about 35 minutes on a laptop CPU)
    if split_mode == "time":
        run_deep_nn(train, val, test, movies, movie_ids, nu, ni, best, follow)

    # Visual 2: PCA of the MF movie embeddings
    print("[4] Embedding PCA")
    mf = fitted["Matrix factorization"]
    Q = mf.item_embeddings()
    counts = train.groupby("i").size().reindex(range(ni), fill_value=0).to_numpy()
    keep = np.where(counts >= 20)[0]
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(Q[keep])
    mv = movies.set_index("movieId").loc[movie_ids[keep]]
    genres = ["Children", "Horror", "War"]
    def label(gl):
        hit = [g for g in genres if g in gl]
        return hit[0] if len(hit) == 1 else "Other"
    glab = np.array([label(g) for g in mv["genre_list"]])
    titles = mv["title"].to_numpy()
    plots.embedding_pca(coords, glab, genres, titles, [], pca.explained_variance_ratio_)
    pd.DataFrame({"movieId": movie_ids[keep], "title": titles, "pc1": coords[:, 0],
                  "pc2": coords[:, 1], "genre_group": glab}).to_csv(
        os.path.join(RESULTS, "movie_embedding_pca.csv"), index=False)

    # extra: SVD rank curve
    svd_curve = svd_tab.sort_values("k")
    mf_tab = pd.read_csv(os.path.join(RESULTS, "tuning_mf.csv"))
    bias_tab = pd.read_csv(os.path.join(RESULTS, "tuning_bias.csv"))
    plots.svd_rank_curve(svd_curve, mf_tab.val_mse.min(), bias_tab.val_mse.min())

    # 5. from predicted ratings to top-10 recommendations --------------------
    print("[5] Top-10 recommendations")
    mf = fitted["Matrix factorization"]
    alpha, alpha_tab = recommend.tune_alpha(mf, train, val, nu, ni)
    alpha_tab.to_csv(os.path.join(RESULTS, "topn_alpha_tuning.csv"), index=False)
    print(f"  popularity weight alpha chosen on validation: {alpha}")
    nng_params = json.loads(follow.set_index("model").loc["NN + genres, wider tuning", "params"])
    G, _ = nn_followup.genre_matrix(movies, movie_ids)
    nng = models.NeuralRecommender(nu, ni, **nng_params, genre_matrix=G, seed=SEED).fit(train, val)
    scorers = [
        recommend.Popularity().fit(train, ni),
        recommend.ModelScorer("User + movie bias", fitted["User + movie bias"], ni),
        recommend.ModelScorer("NN + genres", nng, ni),
        recommend.ModelScorer("Matrix factorization", mf, ni),
        recommend.ModelScorer("MF, movies with 20+ ratings", mf, ni, train, min_count=20),
        recommend.PopularityBlend(f"MF + popularity (α={alpha:g})", mf, ni, train, alpha),
    ]
    topn, hits = recommend.evaluate_lists(scorers, train, val, test, nu)
    names = [s.name for s in scorers]
    rng = np.random.default_rng(SEED)
    lo_hi = {}
    for name in names:   # bootstrap over users for the hit rate
        h = hits[name]
        b = [h[rng.integers(0, len(h), len(h))].mean() for _ in range(1000)]
        lo_hi[name] = np.percentile(b, [2.5, 97.5])
    topn["hit_lo"] = [lo_hi[nm][0] for nm in topn.model]
    topn["hit_hi"] = [lo_hi[nm][1] for nm in topn.model]
    topn.to_csv(os.path.join(RESULTS, "topn_results.csv"), index=False)
    print(topn.round(4).to_string(index=False))
    plots.topn_comparison(topn)

    best_rec = scorers[-1]
    n_train = train.groupby("u").size()
    order = n_train.sort_values()
    examples = [int(order.index[int(q * (len(order) - 1))]) for q in (0.25, 0.5, 0.9)]
    with open(os.path.join(RESULTS, "example_recommendations.md"), "w") as f:
        f.write("# Example recommendations\n\n"
                f"Three users (few, typical and many ratings). Model: {best_rec.name}. "
                "Movies already rated are never recommended.\n\n")
        for u in examples:
            f.write(recommend.describe_user(best_rec, u, train, val, movies, user_ids, movie_ids) + "\n")

    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump({"split": split_mode, "best_hyperparameters": best, "majority_class_accuracy": majority_acc,
                   "cold_start_test_fraction": float(cold.mean()),
                   "n_users": nu, "n_movies": ni,
                   "n_train": len(train), "n_val": len(val), "n_test": len(test),
                   "topn_alpha": alpha,
                   "runtime_seconds": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["time", "random", "both"], default="both")
    args = ap.parse_args()
    modes = ["time", "random"] if args.split == "both" else [args.split]
    for mode in modes:
        main(mode)
    if args.split == "both":
        plots.FIG_DIR = os.path.join(ROOT, "figures")
        plots.split_comparison(
            pd.read_csv(os.path.join(ROOT, "results", "test_results.csv")),
            pd.read_csv(os.path.join(ROOT, "results", "random_split", "test_results.csv")))
