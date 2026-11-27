"""One replicate of every experiment in the paper."""
import numpy as np
from . import mlp
from .config import SITES, TRAIN as CFG, METALS
from .generator import simulate_cohort
from .federated import (Standardizer, train_with_early_stopping, federated_train, personalise,
                        federated_temperature, GBDT, _std)
from .metrics import evaluate, metal_confusion
from sklearn.metrics import roc_auc_score

SITE_IDS = list(SITES)

ALL_MODELS = ["local", "fedavg_logistic", "fedavg", "fedprox_uncal", "fedprox",
              "fedavg_pers_cal", "proposed", "central_mlp", "gbdt"]
SENS_MODELS = ["local", "proposed", "gbdt"]


def _pool(preds, tests):
    t = np.concatenate([d["tier"] for d in tests])
    m = np.concatenate([d["metal"] for d in tests])
    pt = np.concatenate([p[0] for p in preds])
    pm = np.concatenate([p[1] for p in preds])
    return t, m, pt, pm


def run_replicate(rep, seed, scenario=None, models=ALL_MODELS, loso=True, explain=False, quick=False):
    if quick:
        CFG.update(rounds=15, local_max_epochs=20, local_patience=5)
    cohort, feats = simulate_cohort(seed, scenario)
    rng = np.random.default_rng(seed + 1_000_003)
    raw = [cohort[s] for s in SITE_IDS]
    z = Standardizer.federated([c["train"] for c in raw])
    sites = [{k: _std(c[k], z) for k in ("train", "val", "test", "all")} for c in raw]
    tests = [s["test"] for s in sites]
    records, extras = [], {"features": feats}

    def record(model, preds):
        t, m, pt, pm = _pool(preds, tests)
        records.append(dict(rep=rep, model=model, scope="pooled", **evaluate(t, m, pt, pm)))
        for sid, d, p in zip(SITE_IDS, tests, preds):
            records.append(dict(rep=rep, model=model, scope=sid, **evaluate(d["tier"], d["metal"], *p)))

    def pooled_auroc(theta):
        t, _, pt, _ = _pool([mlp.predict(theta, d["X"]) for d in tests], tests)
        return roc_auc_score(t >= 1, 1 - pt[:, 0])

    # ---- local-only MLPs (each site standardises with its own statistics)
    local_models = {}
    if "local" in models or loso:
        preds = []
        for sid, c in zip(SITE_IDS, raw):
            zl = Standardizer.federated([c["train"]])
            p = train_with_early_stopping(_std(c["train"], zl), _std(c["val"], zl), rng)
            local_models[sid] = (p, zl)
            preds.append(mlp.predict(p, zl(c["test"]["X"])))
        record("local", preds)

    # ---- federated logistic (FedAvg, no hidden layer)
    if "fedavg_logistic" in models:
        th, _ = federated_train(sites, rng, mu=0.0, hidden=())
        record("fedavg_logistic", [mlp.predict(th, d["X"]) for d in tests])

    # ---- FedAvg MLP and its personalised + calibrated variant (new ablation)
    if {"fedavg", "fedavg_pers_cal"} & set(models):
        th_avg, info = federated_train(sites, rng, mu=0.0, monitor=pooled_auroc if rep == 1 else None)
        extras["fedavg_info"] = info
        if "fedavg" in models:
            record("fedavg", [mlp.predict(th_avg, d["X"]) for d in tests])
        if "fedavg_pers_cal" in models:
            T = federated_temperature(th_avg, sites)
            record("fedavg_pers_cal", [mlp.predict(personalise(th_avg, s, rng), s["test"]["X"], T) for s in sites])

    # ---- FedProx (uncalibrated, calibrated) and the proposed model
    if {"fedprox_uncal", "fedprox", "proposed"} & set(models):
        th_px, info = federated_train(sites, rng, mu=CFG["mu"], monitor=pooled_auroc if rep == 1 else None)
        extras["fedprox_info"] = info
        T = federated_temperature(th_px, sites)
        extras["T_star"] = T
        if "fedprox_uncal" in models:
            record("fedprox_uncal", [mlp.predict(th_px, d["X"]) for d in tests])
        if "fedprox" in models:
            record("fedprox", [mlp.predict(th_px, d["X"], T) for d in tests])
        if "proposed" in models:
            pers = [personalise(th_px, s, rng) for s in sites]
            preds = [mlp.predict(p, s["test"]["X"], T) for p, s in zip(pers, sites)]
            record("proposed", preds)
            extras["confusion"] = {sid: metal_confusion(d["metal"], p[1], d["tier"]).tolist()
                                   for sid, d, p in zip(SITE_IDS, tests, preds)}
            t, m, pt, pm = _pool(preds, tests)
            extras["confusion"]["pooled"] = metal_confusion(m, pm, t).tolist()
            extras["n_params"] = mlp.n_params(th_px)
            if explain:
                from .explain import explain_sites
                extras["explain"] = explain_sites(pers, [T] * len(sites), sites, rng)

    # ---- centralised references (pooled data; privacy-violating)
    if "central_mlp" in models:
        cat = lambda key: dict(X=np.concatenate([s[key]["X"] for s in sites]),
                               tier=np.concatenate([s[key]["tier"] for s in sites]),
                               metal=np.concatenate([s[key]["metal"] for s in sites]))
        p = train_with_early_stopping(cat("train"), cat("val"), rng)
        record("central_mlp", [mlp.predict(p, d["X"]) for d in tests])
    if "gbdt" in models:
        g = GBDT(seed).fit(np.concatenate([c["train"]["X"] for c in raw]),
                           np.concatenate([c["train"]["tier"] for c in raw]),
                           np.concatenate([c["train"]["metal"] for c in raw]))
        record("gbdt", [g.predict(c["test"]["X"]) for c in raw])

    # ---- leave-one-site-out (Table 3)
    if loso:
        for k, sid in enumerate(SITE_IDS):
            others = [c for j, c in enumerate(raw) if j != k]
            zk = Standardizer.federated([c["train"] for c in others])
            tr = [{key: _std(c[key], zk) for key in ("train", "val")} for c in others]
            th, _ = federated_train(tr, rng, mu=CFG["mu"])
            T = federated_temperature(th, tr)
            held = raw[k]["all"]                                 # all patients of the held-out site
            r = evaluate(held["tier"], held["metal"], *mlp.predict(th, zk(held["X"]), T))
            records.append(dict(rep=rep, model="loso_federated", scope=sid, **r))
            singles = []
            for j, sj in enumerate(SITE_IDS):
                if j == k:
                    continue
                p, zl = local_models[sj]
                singles.append(evaluate(held["tier"], held["metal"], *mlp.predict(p, zl(held["X"]))))
            records.append(dict(rep=rep, model="loso_single_site_mean", scope=sid,
                                **{m: np.mean([s[m] for s in singles]) for m in singles[0]}))
    return records, extras
