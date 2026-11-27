"""Simulated multi-institution cohort (Section 2.1) with scenario overrides (Section 2.9)."""
import numpy as np
from . import config as C


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p):
    return np.log(p / (1 - p))


def simulate_site(site_id, rng, scenario=None):
    sc = scenario or {}
    bg_scale = sc.get("symptom_bg_scale", 1.0)
    eff_scale = sc.get("effect_scale", 1.0)
    off_scale = sc.get("lab_offset_scale", 1.0)

    S = C.SITES[site_id]
    n = S["n"]
    paed = S["age"][1] <= 18
    X = {}

    # demographics
    X["age"] = rng.uniform(*S["age"], size=n)
    X["sex_male"] = rng.binomial(1, 0.5, size=n).astype(float)

    # exposure and metal (single metal per patient; co-exposure not modelled)
    exposed = rng.random(n) < S["p_exposed"]
    metal = np.where(exposed, rng.choice(4, size=n, p=S["metal_mix"]), -1)
    s = np.where(exposed, np.exp(rng.normal(C.EXPOSURE_LOGNORMAL["mu"], C.EXPOSURE_LOGNORMAL["sd"], n)), 0.0)
    dose = np.log1p(s) * eff_scale                       # metal effects scale with ln(1+s)
    lo, hi = C.TIER_CUTS
    tier = np.where(s >= hi, 2, np.where(s >= lo, 1, 0))

    def metal_effect(table, feat):
        e = np.zeros(n)
        for k, m in enumerate(C.METALS):
            e += (metal == k) * table[m].get(feat, 0.0)
        return e * dose

    # exposure history
    for f in C.EXPOSURE:
        base = S["history_base"][f]
        boost = np.zeros(n)
        for k, m in enumerate(C.METALS):
            boost += (metal == k) * C.HISTORY_BOOST[m].get(f, 0.0)
        if f == "fish_meals_per_week":
            X[f] = rng.poisson(base + boost).astype(float)
        else:
            X[f] = (rng.random(n) < np.clip(base + boost, 0, 0.98)).astype(float)
    if paed:
        X["smoking"][:] = 0.0
        X["occupational_metal_work"][:] = 0.0

    # symptoms: background rate + metal effect on the log-odds scale
    for f in C.SYMPTOMS:
        p0 = np.clip(C.SYMPTOM_BACKGROUND[f] * bg_scale, 1e-3, 0.9)
        X[f] = (rng.random(n) < _sigmoid(_logit(p0) + metal_effect(C.SYMPTOM_EFFECT, f))).astype(float)

    # laboratory values
    for f in C.LABS:
        if f == "basophilic_stippling":
            p = _sigmoid(_logit(C.STIPPLING_BACKGROUND) + metal_effect(C.LAB_EFFECT, f))
            X[f] = (rng.random(n) < p).astype(float)
            continue
        mu, sd = C.LAB_BASE[f]
        if paed and f in C.LAB_PAED_MEAN:
            mu = C.LAB_PAED_MEAN[f]
        v = rng.normal(mu, sd, n) + metal_effect(C.LAB_EFFECT, f)
        v += S["lab_offset"].get(f, 0.0) * off_scale
        if f == "systolic_bp" and not paed:
            v += 0.3 * (X["age"] - 45)
        if f in ("urine_protein", "creatinine", "alt"):
            v = np.maximum(v, 0.01)
        X[f] = v

    feats = [f for f in C.FEATURES if f not in sc.get("drop_features", [])]
    Xm = np.column_stack([X[f] for f in feats])
    return dict(X=Xm, tier=tier, metal=metal, s=s, features=feats, site=site_id)


def split_site(d, rng, fracs=C.TRAIN["split"]):
    """70/15/15 split, stratified by tier."""
    idx = {"train": [], "val": [], "test": []}
    for t in np.unique(d["tier"]):
        ii = rng.permutation(np.where(d["tier"] == t)[0])
        a = int(round(fracs[0] * len(ii)))
        b = a + int(round(fracs[1] * len(ii)))
        idx["train"] += list(ii[:a]); idx["val"] += list(ii[a:b]); idx["test"] += list(ii[b:])
    out = {}
    for k, ii in idx.items():
        ii = np.sort(np.array(ii, dtype=int))
        out[k] = dict(X=d["X"][ii], tier=d["tier"][ii], metal=d["metal"][ii])
    out["all"] = dict(X=d["X"], tier=d["tier"], metal=d["metal"])
    return out


def simulate_cohort(seed, scenario=None):
    """Return {site_id: {"train","val","test","all"}} and the feature names."""
    rng = np.random.default_rng(seed)
    cohort, feats = {}, None
    for sid in C.SITES:
        d = simulate_site(sid, rng, scenario)
        feats = d["features"]
        cohort[sid] = split_site(d, rng)
    return cohort, feats
