"""Download, load, clean and split the MovieLens Small dataset."""
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DIR = os.path.join(DATA_DIR, "ml-latest-small")


def download(data_dir=DATA_DIR):
    """Download and unzip ml-latest-small into data/ if it isn't there yet."""
    if os.path.exists(os.path.join(RAW_DIR, "ratings.csv")):
        return
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(data_dir)


def load():
    """Return (ratings, movies) data frames after basic cleaning.

    One row of `ratings` is one (user, movie, rating, timestamp) observation.
    """
    ratings = pd.read_csv(os.path.join(RAW_DIR, "ratings.csv"))
    movies = pd.read_csv(os.path.join(RAW_DIR, "movies.csv"))

    n0 = len(ratings)
    ratings = ratings.dropna()
    # A user should rate a movie once; keep the latest rating if not.
    ratings = (ratings.sort_values("timestamp")
                      .drop_duplicates(["userId", "movieId"], keep="last"))
    ratings = ratings[ratings["rating"].between(0.5, 5.0)]
    print(f"Ratings: {n0} rows, {len(ratings)} after cleaning")

    # Only keep movies that appear in the ratings file.
    movies = movies[movies["movieId"].isin(ratings["movieId"])].copy()
    movies["genre_list"] = movies["genres"].str.split("|")
    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


def encode(ratings):
    """Map raw user/movie ids to contiguous 0..n-1 integer indices."""
    ratings = ratings.copy()
    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = np.sort(ratings["movieId"].unique())
    user_index = {u: i for i, u in enumerate(user_ids)}
    movie_index = {m: i for i, m in enumerate(movie_ids)}
    ratings["u"] = ratings["userId"].map(user_index)
    ratings["i"] = ratings["movieId"].map(movie_index)
    return ratings, user_ids, movie_ids


def split(ratings, frac=(0.8, 0.1, 0.1), seed=0, mode="time"):
    """Per-user split into train / validation / test.

    mode="time":   each user's ratings are sorted by timestamp; the earliest
                   80% are train, the next 10% validation, the latest 10% test.
                   We predict a user's future ratings from their past ones.
    mode="random": each user's ratings are shuffled before splitting.

    Splitting inside each user guarantees every user has training ratings,
    so we test "predict an unseen movie for a known user", which is the
    recommendation setting. Movies may still be missing from train.
    """
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for _, grp in ratings.groupby("u"):
        if mode == "time":
            # ties (several ratings in the same second) broken by movie id
            idx = grp.sort_values(["timestamp", "movieId"], kind="stable").index.to_numpy()
            idx = idx[::-1]          # latest first, so val/test take the newest ratings
        elif mode == "random":
            idx = rng.permutation(grp.index.to_numpy())
        else:
            raise ValueError(mode)
        n = len(idx)
        n_val = max(1, int(round(frac[1] * n)))
        n_test = max(1, int(round(frac[2] * n)))
        if mode == "time":
            parts["test"].append(idx[:n_test])
            parts["val"].append(idx[n_test:n_test + n_val])
            parts["train"].append(idx[n_test + n_val:])
        else:
            parts["val"].append(idx[:n_val])
            parts["test"].append(idx[n_val:n_val + n_test])
            parts["train"].append(idx[n_val + n_test:])
    return {k: ratings.loc[np.concatenate(v)].reset_index(drop=True)
            for k, v in parts.items()}
