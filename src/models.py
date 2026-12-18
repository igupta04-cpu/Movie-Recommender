"""Rating prediction models: baselines, low-rank methods and a neural network.

Every model has the same interface:
    model.fit(train_df, val_df=None)
    model.predict(u_array, i_array) -> predicted ratings (clipped to [0.5, 5])
"""
import numpy as np
import torch
import torch.nn as nn

R_MIN, R_MAX = 0.5, 5.0


def _clip(x):
    return np.clip(x, R_MIN, R_MAX)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class GlobalMean:
    """Predict the average training rating for everything."""
    name = "Global mean"

    def __init__(self, n_users, n_items):
        pass

    def fit(self, train, val=None):
        self.mu = train["rating"].mean()
        return self

    def predict(self, u, i):
        return np.full(len(u), self.mu)


class BiasBaseline:
    """r_hat = mu + b_user + b_movie  (the 'average user and movie rating' model).

    Biases are fit by alternating ridge-regularized averages, so a movie with
    only 1-2 ratings gets pulled toward the global mean instead of trusting a
    single 5-star rating.
    """
    name = "User + movie bias"

    def __init__(self, n_users, n_items, reg=5.0, n_iter=15):
        self.n_users, self.n_items = n_users, n_items
        self.reg, self.n_iter = reg, n_iter

    def fit(self, train, val=None):
        u = train["u"].to_numpy()
        i = train["i"].to_numpy()
        r = train["rating"].to_numpy()
        self.mu = r.mean()
        self.bu = np.zeros(self.n_users)
        self.bi = np.zeros(self.n_items)
        cnt_u = np.bincount(u, minlength=self.n_users)
        cnt_i = np.bincount(i, minlength=self.n_items)
        for _ in range(self.n_iter):
            res = r - self.mu - self.bu[u]
            self.bi = np.bincount(i, res, self.n_items) / (cnt_i + self.reg)
            res = r - self.mu - self.bi[i]
            self.bu = np.bincount(u, res, self.n_users) / (cnt_u + self.reg)
        return self

    def predict(self, u, i):
        return _clip(self.mu + self.bu[u] + self.bi[i])


# ---------------------------------------------------------------------------
# Classic low-rank approximation: truncated SVD of the (filled-in) matrix
# ---------------------------------------------------------------------------
class TruncatedSVD:
    """Rank-k SVD of the residual matrix after removing biases.

    Missing entries are filled with 0 (i.e. 'no information beyond the
    biases'), then the best rank-k approximation (Eckart-Young) is used.
    This is the textbook low-rank approximation from class; its weakness is
    that it treats the ~98% missing entries as real zeros.
    """
    name = "Truncated SVD"

    def __init__(self, n_users, n_items, k=20, bias_reg=5.0):
        self.n_users, self.n_items, self.k = n_users, n_items, k
        self.bias = BiasBaseline(n_users, n_items, reg=bias_reg)

    def fit(self, train, val=None):
        self.bias.fit(train)
        u = train["u"].to_numpy()
        i = train["i"].to_numpy()
        res = train["rating"].to_numpy() - self.bias.predict(u, i)
        M = np.zeros((self.n_users, self.n_items))
        M[u, i] = res
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        self.U = U[:, :self.k] * s[:self.k]
        self.Vt = Vt[:self.k]
        return self

    def predict(self, u, i):
        low_rank = np.einsum("nk,kn->n", self.U[u], self.Vt[:, i])
        return _clip(self.bias.predict(u, i) + low_rank)


# ---------------------------------------------------------------------------
# PyTorch models trained only on observed ratings
# ---------------------------------------------------------------------------
class GenreItemMixin:
    """Optional genre side information for movies.

    The movie vector becomes q_i + W g_i, where g_i is the movie's multi-hot
    genre vector, and a genre bias w . g_i is added. Movies with few ratings
    then borrow strength from other movies of the same genres.
    """

    def _init_genres(self, genre_matrix, k):
        self.use_genres = genre_matrix is not None
        if self.use_genres:
            self.register_buffer("G", torch.tensor(genre_matrix, dtype=torch.float32))
            n_g = self.G.shape[1]
            self.W = nn.Linear(n_g, k, bias=False)
            nn.init.normal_(self.W.weight, std=0.01)
            self.gbias = nn.Linear(n_g, 1, bias=False)
            nn.init.zeros_(self.gbias.weight)

    def _item(self, i):
        q = self.Q(i)
        b = self.bi(i).squeeze(-1)
        if self.use_genres:
            g = self.G[i]
            q = q + self.W(g)
            b = b + self.gbias(g).squeeze(-1)
        return q, b


class MFNet(GenreItemMixin, nn.Module):
    """r_hat = mu + b_u + b_i + p_u . q_i"""

    def __init__(self, n_users, n_items, k, mu, genre_matrix=None):
        super().__init__()
        self.P = nn.Embedding(n_users, k)
        self.Q = nn.Embedding(n_items, k)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, std=0.1)
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)
        self.mu = mu
        self._init_genres(genre_matrix, k)

    def forward(self, u, i):
        p = self.P(u)
        q, bi = self._item(i)
        out = self.mu + self.bu(u).squeeze(-1) + bi + (p * q).sum(-1)
        params = [p, self.Q(i), self.bu(u), self.bi(i)]
        return out, params


class NeuralNet(GenreItemMixin, nn.Module):
    """r_hat = mu + b_u + b_i + MLP([p_u, q_i])   (NCF-style)

    The MLP can learn nonlinear user-movie interactions that a dot
    product cannot express.
    """

    def __init__(self, n_users, n_items, k, mu, hidden=(64, 32), dropout=0.2,
                 genre_matrix=None, batchnorm=False):
        super().__init__()
        self.P = nn.Embedding(n_users, k)
        self.Q = nn.Embedding(n_items, k)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, std=0.1)
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)
        layers, d = [], 2 * k
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batchnorm:   # helps deeper stacks train stably
                layers.append(nn.BatchNorm1d(h))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)
        self.mu = mu
        self._init_genres(genre_matrix, k)

    def forward(self, u, i):
        p = self.P(u)
        q, bi = self._item(i)
        inter = self.mlp(torch.cat([p, q], dim=-1)).squeeze(-1)
        out = self.mu + self.bu(u).squeeze(-1) + bi + inter
        params = [p, self.Q(i), self.bu(u), self.bi(i)]
        return out, params


class TorchRecommender:
    """Shared training loop so MF and the NN get identical treatment:
    same optimizer, batch size, L2 penalty form and early stopping on val."""

    def __init__(self, n_users, n_items, k=32, reg=0.05, lr=5e-3,
                 epochs=60, batch_size=1024, patience=5, seed=0,
                 early_stopping=True, weight_decay=0.0, **net_kwargs):
        self.n_users, self.n_items = n_users, n_items
        self.k, self.reg, self.lr = k, reg, lr
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.seed, self.early_stopping = seed, early_stopping
        self.weight_decay = weight_decay   # extra decay on all weights (e.g. the MLP)
        self.net_kwargs = net_kwargs
        self.history = {"train": [], "val": []}

    def build(self, mu):
        raise NotImplementedError

    @staticmethod
    def _tensors(df):
        return (torch.tensor(df["u"].to_numpy(), dtype=torch.long),
                torch.tensor(df["i"].to_numpy(), dtype=torch.long),
                torch.tensor(df["rating"].to_numpy(), dtype=torch.float32))

    def _mse(self, u, i, r):
        self.net.eval()
        with torch.no_grad():
            pred = self.net(u, i)[0].clamp(R_MIN, R_MAX)
        return float(((pred - r) ** 2).mean())

    def fit(self, train, val=None):
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        u, i, r = self._tensors(train)
        self.net = self.build(float(r.mean()))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        has_val = val is not None
        if has_val:
            vu, vi, vr = self._tensors(val)
        best, best_state, bad = np.inf, None, 0
        n = len(r)
        for epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, generator=gen)
            for s in range(0, n, self.batch_size):
                b = perm[s:s + self.batch_size]
                pred, params = self.net(u[b], i[b])
                loss = ((pred - r[b]) ** 2).mean()
                loss = loss + self.reg * sum((p ** 2).sum(-1).mean() for p in params)
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.history["train"].append(self._mse(u, i, r))
            if has_val:
                v = self._mse(vu, vi, vr)
                self.history["val"].append(v)
                if self.early_stopping:
                    if v < best - 1e-4:
                        best, bad = v, 0
                        best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= self.patience:
                            break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, u, i):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(np.asarray(u), dtype=torch.long),
                           torch.tensor(np.asarray(i), dtype=torch.long))[0]
        return _clip(out.numpy())


class MatrixFactorization(TorchRecommender):
    name = "Matrix factorization"

    def build(self, mu):
        return MFNet(self.n_users, self.n_items, self.k, mu, **self.net_kwargs)

    def item_embeddings(self):
        return self.net.Q.weight.detach().numpy()


class NeuralRecommender(TorchRecommender):
    name = "Neural network"

    def build(self, mu):
        kw = dict(self.net_kwargs)
        if "hidden" in kw and isinstance(kw["hidden"], str):   # "128-64" -> (128, 64)
            kw["hidden"] = tuple(int(h) for h in kw["hidden"].split("-"))
        return NeuralNet(self.n_users, self.n_items, self.k, mu, **kw)
