"""Figures. Every function saves a PNG into figures/."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, OTHER = "#191919", "#666666", "#e6e6e6", "#cfcfcf"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "text.color": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  saved {os.path.relpath(path)}")


def data_overview(ratings, train):
    """Rating distribution and how many ratings each user / movie has."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    ax = axes[0]
    counts = ratings["rating"].value_counts().sort_index()
    colors = [BLUE if r >= 4 else OTHER for r in counts.index]
    ax.bar(counts.index, counts.values, width=0.4, color=colors)
    ax.set_title("Ratings given")
    ax.set_xlabel("Rating (stars)")
    ax.set_ylabel("Number of ratings")
    ax.set_xticks(np.arange(0.5, 5.01, 0.5))
    ax.text(0.5, counts.max() * 0.85, f"{(ratings.rating >= 4).mean():.0%} of ratings are 4+\n(blue = 'enjoyed')",
            ha="left", color=TEXT2, fontsize=9)
    ax.grid(axis="x", visible=False)

    for ax, col, title in [(axes[1], "u", "Ratings per user"),
                           (axes[2], "i", "Ratings per movie")]:
        c = train.groupby(col).size().to_numpy()
        bins = np.logspace(0, np.log10(c.max()) + 0.05, 30)
        ax.hist(c, bins=bins, color=BLUE, edgecolor="white", linewidth=1)
        ax.set_xscale("log")
        ax.set_title(title + " (train)")
        ax.set_xlabel("Number of ratings (log scale)")
        ax.set_ylabel("Count")
        ax.axvline(np.median(c), color=TEXT, lw=1, ls="--")
        ax.text(np.median(c) * 1.1, ax.get_ylim()[1] * 0.9, f"median {int(np.median(c))}",
                color=TEXT2, fontsize=9)

    n_u, n_i = ratings.u.nunique(), ratings.i.nunique()
    fig.suptitle(f"{len(ratings):,} ratings from {n_u} users on {n_i:,} movies; "
                 f"only {len(ratings) / (n_u * n_i):.1%} of the user x movie matrix is filled",
                 x=0.01, ha="left", fontsize=12, color=TEXT2, y=1.03)
    _save(fig, "fig0_data_overview.png")


def dimension_curve(curve):
    """Visual 1: train/val MSE vs number of latent factors k.

    curve: DataFrame with columns k, reg_label, train_mse, val_mse.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    labels = list(dict.fromkeys(curve["reg_label"]))
    colors = [ORANGE, BLUE]
    for (lab, c), dy in zip(zip(labels, colors), [14, -26]):
        d = curve[curve.reg_label == lab].sort_values("k")
        ax.plot(d.k, d.val_mse, color=c, lw=2, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label=f"{lab}: validation")
        ax.plot(d.k, d.train_mse, color=c, lw=2, ls="--", label=f"{lab}: train")
        best = d.loc[d.val_mse.idxmin()]
        at_left = best.k == d.k.min()
        ax.annotate(f"best val k={int(best.k)}\nMSE {best.val_mse:.3f}",
                    (best.k, best.val_mse), textcoords="offset points",
                    xytext=(8 if at_left else -8, dy), ha="left" if at_left else "right",
                    fontsize=9, color=TEXT)
    ax.set_xscale("log", base=2)
    ks = sorted(curve.k.unique())
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of latent factors k (embedding dimension)")
    ax.set_ylabel("Mean squared error")
    ax.set_title("More latent factors always fit the training ratings better;\n"
                 "with weak regularization, validation error gets worse first")
    ax.legend(loc="center left", fontsize=9, bbox_to_anchor=(1.0, 0.5))
    _save(fig, "fig1_mse_vs_latent_factors.png")


def svd_rank_curve(svd_curve, mf_best_val, bias_val):
    """Validation MSE vs rank for truncated SVD, with MF and bias as references."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(svd_curve.k, svd_curve.val_mse, color=BLUE, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(bias_val, color=TEXT2, lw=1, ls="--")
    ax.text(svd_curve.k.max(), bias_val, "  bias-only baseline", va="center", color=TEXT2, fontsize=9)
    ax.axhline(mf_best_val, color=TEXT, lw=1, ls=":")
    ax.text(svd_curve.k.max(), mf_best_val, "  best matrix factorization", va="center", color=TEXT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(svd_curve.k)
    ax.set_xticklabels([str(k) for k in svd_curve.k])
    ax.set_xlabel("Rank k of the SVD approximation")
    ax.set_ylabel("Validation MSE")
    ax.set_title("Truncated SVD (missing ratings filled with 0)")
    _save(fig, "fig_extra_svd_rank.png")


def embedding_pca(coords, genre_labels, genres, titles, highlight, var_ratio):
    """Visual 2: movie embeddings projected to 2D with PCA, colored by genre."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    other = genre_labels == "Other"
    ax.scatter(coords[other, 0], coords[other, 1], s=14, color=OTHER, alpha=0.6,
               linewidths=0, label="Other / several of these")
    for g, c in zip(genres, [BLUE, ORANGE, AQUA]):
        m = genre_labels == g
        ax.scatter(coords[m, 0], coords[m, 1], s=30, color=c, alpha=0.9,
                   edgecolors="white", linewidths=0.8, label=f"{g} (n={m.sum()})")
        cx, cy = coords[m].mean(axis=0)
        ax.scatter([cx], [cy], s=260, marker="X", color=c, edgecolors=TEXT, linewidths=1.2, zorder=5)
    for t in highlight:
        idx = np.where(titles == t)[0]
        if len(idx):
            x, y = coords[idx[0]]
            ax.annotate(t.rsplit(" (", 1)[0], (x, y), xytext=(5, 4),
                        textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.0%} of variance)")
    ax.set_title("Movie embeddings learned by matrix factorization (PCA to 2D)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.text(0, -0.17, "The model never saw genres; it only saw who rated what. Large X = genre average.\n"
                      "Movies with 20+ training ratings shown.",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    _save(fig, "fig2_movie_embeddings_pca.png")


def model_comparison(summary, majority_acc):
    """Visual 3: test MSE and 'enjoy' accuracy for every model."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    names = summary["model"].tolist()
    best_mse = summary["mse"].idxmin()
    best_acc = summary["accuracy"].idxmax()
    best_auc = summary["auc"].idxmax()
    y = np.arange(len(names))
    for ax, col, lo, hi, title, best in [
        (axes[0], "mse", "mse_lo", "mse_hi", "Test MSE (lower is better)", best_mse),
        (axes[1], "accuracy", "acc_lo", "acc_hi", "Accuracy: will the user rate it 4+?", best_acc),
        (axes[2], "auc", "auc_lo", "auc_hi", "AUC: ranking liked above not-liked", best_auc),
    ]:
        vals = summary[col].to_numpy()
        err = np.vstack([vals - summary[lo], summary[hi] - vals])
        colors = [BLUE if k == best else "#9dbfe9" for k in summary.index]
        ax.barh(y, vals, height=0.6, color=colors, xerr=err,
                error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 3})
        for yi, v, h in zip(y, vals, summary[hi]):
            ax.text(h, yi, f"  {v:.3f}", va="center", ha="left", fontsize=9, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(names if ax is axes[0] else [])
        ax.set_xlim(right=summary[hi].max() * 1.08 if col == "mse" else None)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("Mean squared error (stars²)")
    axes[1].set_xlabel("Accuracy")
    axes[1].axvline(majority_acc, color=TEXT2, lw=1, ls="--")
    for ax in axes:
        ax.set_ylim(len(names) - 0.1, -0.5)
    axes[1].text(majority_acc, len(names) - 0.2, f" always say 'no' = {majority_acc:.3f}",
                 color=TEXT2, fontsize=9, va="bottom")
    lo_acc = min(summary["acc_lo"].min(), majority_acc)
    axes[1].set_xlim(lo_acc - 0.03, summary["acc_hi"].max() + 0.03)
    axes[2].axvline(0.5, color=TEXT2, lw=1, ls="--")
    axes[2].text(0.5, len(names) - 0.2, " random = 0.5", color=TEXT2, fontsize=9, va="bottom")
    axes[2].set_xlim(0.45, summary["auc_hi"].max() + 0.04)
    axes[2].set_xlabel("ROC AUC")
    fig.text(0.01, -0.04, "Error bars: 95% bootstrap interval over test ratings "
                         "(bars for MF and NN are the mean of 3 training seeds).",
             fontsize=9, color=TEXT2)
    _save(fig, "fig3_model_comparison.png")


def error_by_activity(table):
    """Test MSE grouped by how many training ratings the user has."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    buckets = list(dict.fromkeys(table["bucket"]))
    models = list(dict.fromkeys(table["model"]))
    w = 0.8 / len(models)
    x = np.arange(len(buckets))
    for j, (m, c) in enumerate(zip(models, [OTHER, BLUE, ORANGE])):
        d = table[table.model == m].set_index("bucket").loc[buckets]
        ax.bar(x + (j - (len(models) - 1) / 2) * w, d["mse"], width=w - 0.02,
               color=c, label=m)
    n = table.drop_duplicates("bucket").set_index("bucket").loc[buckets, "n_users"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n({k} users)" for b, k in zip(buckets, n)])
    ax.set_xlabel("Number of ratings the user has in the training set")
    ax.set_ylabel("Test MSE")
    ax.set_title("Test error by how many ratings the user has")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig4_error_by_user_activity.png")


def followup_comparison(summary, follow, pop):
    """Follow-up: original models vs the improved neural networks."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})

    ax = axes[0]
    orig = summary[summary.model.isin(["User + movie bias", "Matrix factorization", "Neural network"])]
    tab = pd.concat([orig[["model", "mse"]].assign(kind="original"),
                     follow[["model", "mse"]].assign(kind="follow-up")], ignore_index=True)
    order = ["User + movie bias", "Neural network", "NN, wider tuning",
             "NN + genres, wider tuning", "Matrix factorization", "MF + genres"]
    tab = tab.set_index("model").loc[order].reset_index()
    y = np.arange(len(tab))
    colors = [BLUE if k == "follow-up" else OTHER for k in tab.kind]
    ax.barh(y, tab.mse, height=0.6, color=colors)
    for yi, v in zip(y, tab.mse):
        ax.text(v, yi, f"  {v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(tab.model)
    ax.set_ylim(len(tab) - 0.4, -0.6)
    lo = tab.mse.min()
    ax.set_xlim(lo - 0.03, tab.mse.max() + 0.012)
    ax.set_xlabel("Test MSE (mean of 3 seeds; axis does not start at 0)")
    ax.set_title("Follow-up: more tuning vs. adding genre features")
    ax.grid(axis="y", visible=False)
    ax.text(0, -0.2, "gray = original run, blue = follow-up", transform=ax.transAxes,
            fontsize=9, color=TEXT2)

    ax = axes[1]
    buckets = list(dict.fromkeys(pop.bucket))
    names = ["Matrix factorization", "Neural network", "NN + genres, wider tuning"]
    w = 0.8 / len(names)
    x = np.arange(len(buckets))
    for j, (m, c) in enumerate(zip(names, [OTHER, ORANGE, BLUE])):
        d = pop[pop.model == m].set_index("bucket").loc[buckets]
        ax.bar(x + (j - 1) * w, d.mse, width=w - 0.02, color=c, label=m)
    n = pop.drop_duplicates("bucket").set_index("bucket").loc[buckets, "n_test"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={k:,})" for b, k in zip(buckets, n)])
    ax.set_xlabel("Training ratings the movie has (n = test ratings in group)")
    ax.set_ylabel("Test MSE")
    ax.set_title("Test error by how many ratings the movie has")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, "fig5_nn_followup.png")


def split_comparison(time_res, random_res):
    """Test MSE of each model under the random vs the chronological split."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = ["Global mean", "User + movie bias", "Truncated SVD",
             "Matrix factorization", "Neural network"]
    t = time_res.set_index("model").loc[names, "mse"]
    r = random_res.set_index("model").loc[names, "mse"]
    y = np.arange(len(names))
    h = 0.38
    ax.barh(y - h / 2, r, height=h - 0.03, color=OTHER, label="Random split")
    ax.barh(y + h / 2, t, height=h - 0.03, color=BLUE, label="Chronological split")
    for yi, v in zip(y - h / 2, r):
        ax.text(v, yi, f"  {v:.3f}", va="center", fontsize=9, color=TEXT2)
    for yi, v in zip(y + h / 2, t):
        ax.text(v, yi, f"  {v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, max(t.max(), r.max()) * 1.15)
    ax.set_xlabel("Test MSE (lower is better)")
    ax.set_title("Predicting a user's future ratings is harder than random held-out ones")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    _save(fig, "fig6_split_comparison.png")


def topn_comparison(topn):
    """Top-10 lists: how often does the list contain a movie the user later liked?"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    names = topn["model"].tolist()
    y = np.arange(len(names))
    best = topn["hit_rate@10"].idxmax()
    ax = axes[0]
    vals = topn["hit_rate@10"].to_numpy()
    colors = [BLUE if k == best else ("#9dbfe9" if k else OTHER) for k in topn.index]
    err = np.vstack([vals - topn.hit_lo, topn.hit_hi - vals])
    ax.barh(y, vals, height=0.6, color=colors, xerr=err,
            error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 3})
    for yi, v, h in zip(y, vals, topn.hit_hi):
        ax.text(h, yi, f"  {v:.1%}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, topn.hit_hi.max() * 1.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Users whose top-10 list contains a movie they later rated 4+")
    ax.set_title("Hit rate@10 on each user's future ratings")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    cov = topn["catalog_coverage"].to_numpy()
    ax.barh(y, cov, height=0.6, color=OTHER)
    for yi, v in zip(y, cov):
        ax.text(v, yi, f"  {v:,}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, cov.max() * 1.2)
    ax.set_xlabel("Different movies recommended across all users")
    ax.set_title("Catalog coverage (variety)")
    ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.04, "Error bars: 95% bootstrap interval over users. "
                         "Gray bar = no personalization.", fontsize=9, color=TEXT2)
    _save(fig, "fig7_top10_recommendations.png")


def deep_nn_comparison(deep):
    """Follow-up 2: does a deeper network help, for rating error and for top-10 lists?"""
    order = ["Neural network (original)", "Deep NN", "NN + genres (follow-up 1)",
             "Deep NN + genres", "Matrix factorization", "MF + genres"]
    d = deep.set_index("model").loc[[o for o in order if o in set(deep.model)]].reset_index()
    labels = [f"{m}\n({p:,} MLP weights)" if p else m for m, p in zip(d.model, d.mlp_params)]
    colors = [BLUE if m.startswith("Deep") else OTHER for m in d.model]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    y = np.arange(len(d))
    for ax, col, title, fmt in [
            (axes[0], "mse", "Test MSE (lower is better)", "{:.3f}"),
            (axes[1], "hit_rate@10_with_popularity", "Top-10 hit rate (model + popularity)", "{:.1%}")]:
        v = d[col].to_numpy()
        ax.barh(y, v, height=0.6, color=colors)
        for yi, x in zip(y, v):
            ax.text(x, yi, "  " + fmt.format(x), va="center", fontsize=9, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [])
        ax.set_ylim(len(d) - 0.4, -0.6)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    lo = d.mse.min()
    axes[0].set_xlim(lo - 0.03, d.mse.max() + 0.012)
    axes[0].set_xlabel("Test MSE (mean of 3 seeds; axis does not start at 0)")
    axes[1].set_xlim(0, d["hit_rate@10_with_popularity"].max() * 1.2)
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].set_xlabel("Users whose top 10 contains a movie they later rated 4+")
    fig.suptitle("Follow-up 2: making the neural network deeper (blue) vs the earlier models (gray)",
                 x=0.01, ha="left", fontsize=12, color=TEXT2, y=1.02)
    _save(fig, "fig8_deep_nn.png")
