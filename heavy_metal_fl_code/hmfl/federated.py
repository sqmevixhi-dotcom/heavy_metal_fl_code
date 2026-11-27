"""Training procedures: local, centralised, FedAvg/FedProx, personalisation,
federated temperature scaling, and the centralised GBDT reference (Sections 2.3-2.7)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from . import mlp
from .config import TRAIN as CFG


# ------------------------------------------------------------- standardisation (Eq. 2)
class Standardizer:
    def __init__(self, mu, sd):
        self.mu, self.sd = mu, np.where(sd > 1e-8, sd, 1.0)

    def __call__(self, X):
        return (X - self.mu) / self.sd

    @classmethod
    def federated(cls, train_sets):
        """Global mean/SD from per-site sums only: each site sends n_k, sum x, sum x^2."""
        n = sum(len(d["X"]) for d in train_sets)
        s1 = sum(d["X"].sum(0) for d in train_sets)
        s2 = sum((d["X"] ** 2).sum(0) for d in train_sets)
        mu = s1 / n
        return cls(mu, np.sqrt(np.maximum(s2 / n - mu ** 2, 0)))


def _std(d, z):
    return dict(X=z(d["X"]), tier=d["tier"], metal=d["metal"])


# ------------------------------------------------------------- single-dataset training
def train_with_early_stopping(train, val, rng, hidden=CFG["hidden"]):
    """Local-only and centralised MLPs: train up to local_max_epochs, keep best validation loss."""
    p = mlp.init_params(train["X"].shape[1], hidden, rng)
    opt = None
    best, best_loss, wait = mlp.copy(p), np.inf, 0
    for _ in range(CFG["local_max_epochs"]):
        p, opt = mlp.train_epochs(p, train["X"], train["tier"], train["metal"], 1, rng,
                                  lr=CFG["lr"], batch=CFG["batch"], lam=CFG["lam"],
                                  eta=CFG["weight_decay"], opt=opt)
        L = mlp.data_loss(p, val["X"], val["tier"], val["metal"], CFG["lam"])
        if L < best_loss - 1e-5:
            best, best_loss, wait = mlp.copy(p), L, 0
        else:
            wait += 1
            if wait >= CFG["local_patience"]:
                break
    return best


# ------------------------------------------------------------- federated training (Eqs. 4-5)
def federated_train(sites, rng, mu=CFG["mu"], hidden=CFG["hidden"], rounds=None,
                    local_epochs=None, monitor=None):
    """sites: list of dicts with standardised "train" and "val". mu=0 gives FedAvg.
    Returns the global parameters of the round with the lowest sample-weighted validation loss,
    plus the per-round history. monitor(params) -> value is recorded each round (e.g. test AUROC)."""
    rounds = rounds or CFG["rounds"]
    local_epochs = local_epochs or CFG["local_epochs"]
    n_in = sites[0]["train"]["X"].shape[1]
    theta = mlp.init_params(n_in, hidden, rng)
    n_k = np.array([len(s["train"]["tier"]) for s in sites], float)
    w = n_k / n_k.sum()
    nv = np.array([len(s["val"]["tier"]) for s in sites], float)
    best, best_loss, best_round, hist = mlp.copy(theta), np.inf, 0, []
    for r in range(1, rounds + 1):
        updates = []
        for s in sites:
            p = mlp.copy(theta)
            p, _ = mlp.train_epochs(p, s["train"]["X"], s["train"]["tier"], s["train"]["metal"],
                                    local_epochs, rng, lr=CFG["lr"], batch=CFG["batch"], lam=CFG["lam"],
                                    eta=CFG["weight_decay"], prox=theta if mu > 0 else None, mu=mu)
            updates.append(p)
        theta = {k: sum(wk * u[k] for wk, u in zip(w, updates)) for k in theta}
        L = sum(nvk * mlp.data_loss(theta, s["val"]["X"], s["val"]["tier"], s["val"]["metal"], CFG["lam"])
                for nvk, s in zip(nv, sites)) / nv.sum()
        hist.append(dict(round=r, val_loss=L, monitor=monitor(theta) if monitor else None))
        if L < best_loss:
            best, best_loss, best_round = mlp.copy(theta), L, r
    return best, dict(best_round=best_round, history=hist)


def personalise(theta, site, rng):
    """Freeze the trunk; fine-tune both heads for up to pers_epochs; keep best local val epoch (0 included)."""
    p = mlp.copy(theta)
    best = mlp.copy(p)
    best_loss = mlp.data_loss(p, site["val"]["X"], site["val"]["tier"], site["val"]["metal"], CFG["lam"])
    opt = None
    for _ in range(CFG["pers_epochs"]):
        p, opt = mlp.train_epochs(p, site["train"]["X"], site["train"]["tier"], site["train"]["metal"], 1, rng,
                                  lr=CFG["pers_lr"], batch=CFG["batch"], lam=CFG["lam"],
                                  eta=CFG["weight_decay"], keys=mlp.HEADS, opt=opt)
        L = mlp.data_loss(p, site["val"]["X"], site["val"]["tier"], site["val"]["metal"], CFG["lam"])
        if L < best_loss:
            best, best_loss = mlp.copy(p), L
    return best


def federated_temperature(theta, sites):
    """Eq. 6: each site returns validation NLL on the 51-value grid; the server takes the argmin of the sum."""
    lo, hi, step = CFG["temp_grid"]
    grid = np.round(np.arange(lo, hi + step / 2, step), 4)
    total = np.zeros(len(grid))
    for s in sites:
        zt, _ = mlp.forward(theta, s["val"]["X"])
        t = s["val"]["tier"]
        for i, T in enumerate(grid):                    # only these 51 numbers leave the site
            z = zt / T
            z = z - z.max(1, keepdims=True)
            logp = z - np.log(np.exp(z).sum(1, keepdims=True))
            total[i] += -logp[np.arange(len(t)), t].sum()
    return float(grid[total.argmin()])


# ------------------------------------------------------------- GBDT reference
class GBDT:
    """Centralised histogram gradient boosting: one tier classifier + one metal classifier (confirmed cases)."""

    def __init__(self, seed):
        kw = dict(max_iter=CFG["gbdt_iter"], early_stopping=False, random_state=seed)
        self.tier = HistGradientBoostingClassifier(**kw)
        self.metal = HistGradientBoostingClassifier(**kw)

    def fit(self, X, t, m):
        self.tier.fit(X, t)
        c = t >= 1
        self.metal.fit(X[c], m[c])
        return self

    def predict(self, X):
        pt = np.zeros((len(X), 3)); pt[:, self.tier.classes_] = self.tier.predict_proba(X)
        pm = np.zeros((len(X), 4)); pm[:, self.metal.classes_] = self.metal.predict_proba(X)
        return pt, pm
