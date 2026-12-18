"""Get top-N movie recommendations for any MovieLens user.

    python recommend_for_user.py --user 414
    python recommend_for_user.py --user 414 --n 20

Uses the matrix factorization model with the hyperparameters and popularity
weight chosen by main.py (results/summary.json), trained on the chronological
training split, so the list is what the model would have recommended
"at that point in time". Prints the user's favourite past movies, their
recommendations, and which recommended movies they really went on to rate.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from src import data, models, recommend

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", type=int, required=True, help="MovieLens userId (1-610)")
    ap.add_argument("--n", type=int, default=10, help="number of recommendations")
    args = ap.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    summary_path = os.path.join(ROOT, "results", "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summ = json.load(f)
        mf_params, alpha = summ["best_hyperparameters"]["mf"], summ.get("topn_alpha", 0.3)
    else:
        mf_params, alpha = {"k": 128, "reg": 0.1}, 0.3

    data.download()
    ratings, movies = data.load()
    ratings, user_ids, movie_ids = data.encode(ratings)
    if args.user not in set(user_ids):
        raise SystemExit(f"userId {args.user} not found; valid ids are {user_ids.min()}-{user_ids.max()}")
    u = int(np.searchsorted(user_ids, args.user))
    sp = data.split(ratings, mode="time")
    train, val, test = sp["train"], sp["val"], sp["test"]
    nu, ni = len(user_ids), len(movie_ids)

    print(f"Training matrix factorization {mf_params} ...")
    mf = models.MatrixFactorization(nu, ni, **mf_params, seed=0).fit(train, val)
    scorer = recommend.PopularityBlend(f"MF + popularity (α={alpha:g})", mf, ni, train, alpha)
    print()
    print(recommend.describe_user(scorer, u, train, val, movies, user_ids, movie_ids, n=args.n))

    # what did the user actually watch next?
    seen = recommend.seen_items(train, val, nu)
    recs = recommend.top_n(scorer, u, seen, args.n)
    fut = test[test["u"] == u].set_index("i")["rating"]
    hits = [(movies.set_index("movieId").loc[movie_ids[i], "title"], fut[i]) for i in recs if i in fut.index]
    print(f"Of these {args.n}, the user later rated {len(hits)} "
          f"(their test set has {len(fut)} ratings):")
    for t, r in hits:
        print(f"  {t}: {r}")


if __name__ == "__main__":
    main()
