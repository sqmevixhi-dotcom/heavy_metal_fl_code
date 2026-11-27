"""Multi-task MLP in NumPy (Section 2.4): shared ReLU trunk + tier head (3) + metal head (4).

With hidden=(64, 32) and 28 inputs the model has 4,167 parameters. hidden=() gives the
multinomial logistic comparator. Loss (Eq. 3):
  L = mean[-log p(t|x) - lam * 1[t>=1] log q(m|x)] + eta/2 ||W||^2  (+ mu/2 ||theta - theta_r||^2 for FedProx)
"""
import numpy as np

HEADS = ("Wt", "bt", "Wm", "bm")


def init_params(n_in, hidden, rng, n_tier=3, n_metal=4):
    p, d = {}, n_in
    for i, h in enumerate(hidden):
        p[f"W{i}"] = rng.normal(0, np.sqrt(2.0 / d), (d, h)); p[f"b{i}"] = np.zeros(h); d = h
    p["Wt"] = rng.normal(0, np.sqrt(1.0 / d), (d, n_tier)); p["bt"] = np.zeros(n_tier)
    p["Wm"] = rng.normal(0, np.sqrt(1.0 / d), (d, n_metal)); p["bm"] = np.zeros(n_metal)
    return p


def n_params(p):
    return int(sum(v.size for v in p.values()))


def copy(p):
    return {k: v.copy() for k, v in p.items()}


def _n_hidden(p):
    return sum(1 for k in p if k.startswith("W") and k[1:].isdigit())


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def forward(p, X, keep=False):
    h, cache = X, [X]
    for i in range(_n_hidden(p)):
        h = np.maximum(h @ p[f"W{i}"] + p[f"b{i}"], 0.0)
        cache.append(h)
    zt = h @ p["Wt"] + p["bt"]
    zm = h @ p["Wm"] + p["bm"]
    return (zt, zm, cache) if keep else (zt, zm)


def predict(p, X, T=1.0):
    zt, zm = forward(p, X)
    return _softmax(zt / T), _softmax(zm)


def data_loss(p, X, t, m, lam=1.0):
    zt, zm = forward(p, X)
    pt, pm = _softmax(zt), _softmax(zm)
    n = len(t)
    lt = -np.log(pt[np.arange(n), t] + 1e-12)
    mask = t >= 1
    lm = np.zeros(n)
    lm[mask] = -np.log(pm[mask, m[mask]] + 1e-12)
    return float(np.mean(lt + lam * lm))


def grads(p, X, t, m, lam, eta, prox=None, mu=0.0):
    zt, zm, cache = forward(p, X, keep=True)
    n = len(t)
    dzt = _softmax(zt); dzt[np.arange(n), t] -= 1; dzt /= n
    dzm = _softmax(zm)
    mask = t >= 1
    dzm[mask, np.where(mask, m, 0)[mask]] -= 1
    dzm[~mask] = 0.0
    dzm *= lam / n
    h = cache[-1]
    g = {"Wt": h.T @ dzt, "bt": dzt.sum(0), "Wm": h.T @ dzm, "bm": dzm.sum(0)}
    dh = dzt @ p["Wt"].T + dzm @ p["Wm"].T
    for i in reversed(range(_n_hidden(p))):
        dh = dh * (cache[i + 1] > 0)
        g[f"W{i}"] = cache[i].T @ dh
        g[f"b{i}"] = dh.sum(0)
        if i > 0:
            dh = dh @ p[f"W{i}"].T
    for k in g:
        if k.startswith("W"):
            g[k] += eta * p[k]                       # weight decay on weights only
        if prox is not None and mu > 0:
            g[k] += mu * (p[k] - prox[k])            # FedProx proximal term
    return g


class Adam:
    def __init__(self, p, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}

    def step(self, p, g, keys):
        self.t += 1
        for k in keys:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def train_epochs(p, X, t, m, epochs, rng, lr=1e-3, batch=64, lam=1.0, eta=1e-4,
                 prox=None, mu=0.0, keys=None, opt=None):
    keys = list(keys or p.keys())
    opt = opt or Adam(p, lr)
    n = len(t)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s:s + batch]
            g = grads(p, X[b], t[b], m[b], lam, eta, prox, mu)
            opt.step(p, g, keys)
    return p, opt
