"""Permutation-sampling Shapley values (Eq. 8) and the faithfulness test (Section 2.8)."""
import numpy as np
from scipy.stats import wilcoxon
from . import mlp


def shapley(f, x, background, rng, P=100):
    """f: batch function R^{n x d} -> R^n. x: (d,). background: (B, d). Returns phi (d,)."""
    d = len(x)
    phi = np.zeros(d)
    rows = np.empty((P, d + 1, d))
    perms = []
    for p in range(P):
        pi = rng.permutation(d)
        z = background[rng.integers(len(background))].copy()
        rows[p, 0] = z
        for j_pos, j in enumerate(pi):
            z = z.copy(); z[j] = x[j]
            rows[p, j_pos + 1] = z
        perms.append(pi)
    vals = f(rows.reshape(-1, d)).reshape(P, d + 1)
    for p, pi in enumerate(perms):
        phi[pi] += vals[p, 1:] - vals[p, :-1]
    return phi / P


def explain_sites(models, temps, sites, rng, n_per_site=40, n_background=100, P=100):
    """models/temps: per-site personalised params and temperature; sites: standardised splits.
    Returns detection Shapley values, metal Shapley values (true metal, confirmed cases) and faithfulness."""
    det_phi, det_X, met_phi, met_lab, faith_top, faith_rand = [], [], [], [], [], []
    for k, s in enumerate(sites):
        p, T = models[k], temps[k]
        bg = s["train"]["X"][rng.choice(len(s["train"]["X"]), n_background, replace=False)]
        mean_row = s["train"]["X"].mean(0)
        f_det = lambda Z: 1.0 - mlp.predict(p, Z, T)[0][:, 0]
        idx = rng.choice(len(s["test"]["X"]), n_per_site, replace=False)
        for i in idx:
            x = s["test"]["X"][i]
            phi = shapley(f_det, x, bg, rng, P)
            det_phi.append(phi); det_X.append(x)
            top = np.argsort(-np.abs(phi))[:5]
            rnd = rng.choice(len(x), 5, replace=False)
            base = f_det(x[None])[0]
            for cols, store in ((top, faith_top), (rnd, faith_rand)):
                z = x.copy(); z[cols] = mean_row[cols]
                store.append(abs(base - f_det(z[None])[0]))
            if s["test"]["tier"][i] >= 1:
                m = s["test"]["metal"][i]
                f_met = lambda Z, m=m: mlp.predict(p, Z, T)[1][:, m]
                met_phi.append(shapley(f_met, x, bg, rng, P)); met_lab.append(m)
    w = wilcoxon(faith_top, faith_rand)
    return dict(det_phi=np.array(det_phi), det_X=np.array(det_X), met_phi=np.array(met_phi),
                met_lab=np.array(met_lab), faith_top=float(np.mean(faith_top)),
                faith_rand=float(np.mean(faith_rand)), faith_p=float(w.pvalue))
