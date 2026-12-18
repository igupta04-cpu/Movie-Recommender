"""Turn rating predictions into top-N movie recommendations, and evaluate them.

A recommendation list for a user is the N movies with the highest score among
movies the user has not rated yet (in train or validation). We check the lists
against what the user actually did next: the movies in their chronological
test set that they rated 4 or higher.
"""
import numpy as np
import pandas as pd

from . import evaluate as ev

TOP_N = 10


class Popularity:
    """Recommend the movies with the most training ratings (no personalization)."""
    name = "Most popular"

    def fit(self, train, n_items):
        self.count = np.bincount(train["i"].to_numpy(), minlength=n_items).astype(float)
        return self

    def score_user(self, u):
        return self.count


class ModelScorer:
    """Score every movie for a user with a fitted rating model.

    min_count > 0 only lets movies with at least that many training ratings be
    recommended, a common guard against recommending obscure movies whose
    predicted rating rests on one or two ratings.
    """

    def __init__(self, name, model, n_items, train=None, min_count=0):
        self.name, self.model, self.n_items = name, model, n_items
        self.mask = np.zeros(n_items, dtype=bool)
        if min_count:
            cnt = np.bincount(train["i"].to_numpy(), minlength=n_items)
            self.mask = cnt < min_count

    def score_user(self, u):
        items = np.arange(self.n_items)
        s = self.model.predict(np.full(self.n_items, u), items).astype(float)
        s[self.mask] = -np.inf
        return s


def seen_items(train, val, n_users):
    seen = [set() for _ in range(n_users)]
    for df in (train, val):
        for u, i in zip(df["u"].to_numpy(), df["i"].to_numpy()):
            seen[u].add(i)
    return seen


def top_n(scorer, u, seen, n=TOP_N):
    s = scorer.score_user(u).copy()
    s[list(seen[u])] = -np.inf
    idx = np.argpartition(-s, n)[:n]
    return idx[np.argsort(-s[idx])]


def evaluate_lists(scorers, train, val, test, n_users, n=TOP_N):
    """precision@n, recall@n, hit rate@n and NDCG@n over users with a liked test movie."""
    seen = seen_items(train, val, n_users)
    liked = test[test["rating"] >= ev.LIKE_THRESHOLD].groupby("u")["i"].apply(set)
    users = liked.index.to_numpy()
    discounts = 1.0 / np.log2(np.arange(2, n + 2))
    rows, per_user = [], {}
    for sc in scorers:
        prec, rec, hit, ndcg, covered = [], [], [], [], set()
        for u in users:
            recs = top_n(sc, u, seen, n)
            covered.update(recs.tolist())
            rel = np.array([i in liked[u] for i in recs], dtype=float)
            k = rel.sum()
            prec.append(k / n)
            rec.append(k / len(liked[u]))
            hit.append(float(k > 0))
            ideal = discounts[:min(len(liked[u]), n)].sum()
            ndcg.append(float((rel * discounts).sum() / ideal))
        per_user[sc.name] = np.array(hit)
        rows.append({"model": sc.name, f"precision@{n}": np.mean(prec),
                     f"recall@{n}": np.mean(rec), f"hit_rate@{n}": np.mean(hit),
                     f"ndcg@{n}": np.mean(ndcg), "catalog_coverage": len(covered),
                     "n_users": len(users)})
    return pd.DataFrame(rows), per_user


def describe_user(scorer, u, train, val, movies, user_ids, movie_ids, n=TOP_N):
    """Markdown block: a user's favourite past movies next to their recommendations."""
    seen = seen_items(train, val, len(user_ids))
    past = pd.concat([train, val])
    past = past[past["u"] == u].sort_values(["rating", "timestamp"], ascending=False)
    mv = movies.set_index("movieId")
    fav = past.head(8).merge(movies, on="movieId")[["title", "genres", "rating"]]
    recs = top_n(scorer, u, seen, n)
    rec = mv.loc[movie_ids[recs], ["title", "genres"]].reset_index(drop=True)
    rec.insert(0, "rank", np.arange(1, n + 1))
    if hasattr(scorer, "model"):   # show the model's predicted stars, not the blended score
        rec["predicted rating"] = np.round(scorer.model.predict(np.full(len(recs), u), recs), 2)
    out = [f"### User {user_ids[u]} ({len(past)} past ratings)\n",
           "**Favourite past movies**\n", fav.to_markdown(index=False), "",
           f"**Top {n} recommendations ({scorer.name})**\n", rec.to_markdown(index=False), ""]
    return "\n".join(out)


class PopularityBlend(ModelScorer):
    """Predicted rating + alpha * log(1 + number of training ratings).

    A rating model answers "how much would you like it if you watched it?";
    popularity answers "how likely are you to watch it at all?". A top-10 list
    needs both. alpha is chosen on the validation set.
    """

    def __init__(self, name, model, n_items, train, alpha):
        super().__init__(name, model, n_items)
        self.alpha = alpha
        self.logcount = np.log1p(np.bincount(train["i"].to_numpy(), minlength=n_items))

    def score_user(self, u):
        return super().score_user(u) + self.alpha * self.logcount


ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]


def tune_alpha(model, train, val, n_users, n_items, n=TOP_N):
    """Pick alpha by NDCG@n on validation (seen = train, relevant = liked val movies)."""
    scorers = [PopularityBlend(f"a={a}", model, n_items, train, a) for a in ALPHAS]
    res, _ = evaluate_lists(scorers, train, val.iloc[:0], val, n_users, n)
    res["alpha"] = ALPHAS
    return float(res.loc[res[f"ndcg@{n}"].idxmax(), "alpha"]), res
