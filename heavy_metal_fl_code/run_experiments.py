"""Run the experiments and write every table in the revised manuscript.

  python run_experiments.py main        --reps 10 --jobs 4 --out results   # Tables 1-3, ablation, Holm, Shapley
  python run_experiments.py sensitivity --reps 10 --jobs 4 --out results   # Table 4
  python run_experiments.py table-s1                       --out results   # Supplementary Table S1
  python run_experiments.py all         --reps 10 --jobs 4 --out results
Add --quick for a fast smoke test (fewer rounds/epochs; numbers are not for reporting).
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from hmfl import config as C
from hmfl.experiments import run_replicate, ALL_MODELS, SENS_MODELS, SITE_IDS
from hmfl.stats import paired_t, holm, fmt_p, mean_sd

BASE_SEED = 20260101
METRICS = ["AUROC", "AUPRC", "Sens90", "SevereAUROC", "TierF1", "MetalF1", "ECE", "Brier"]
LABEL = {
    "local": "Local MLPs", "fedavg_logistic": "FedAvg logistic", "fedavg": "FedAvg MLP",
    "fedprox_uncal": "FedProx MLP, uncalibrated", "fedprox": "FedProx MLP",
    "fedavg_pers_cal": "FedAvg + personalised heads + federated calibration",
    "proposed": "Proposed: FedProx + personalised heads + federated calibration",
    "central_mlp": "Centralised MLP †", "gbdt": "Centralised GBDT †",
}


def _job(args):
    rep, scenario_name, models, loso, explain, quick = args
    seed = BASE_SEED + 1000 * rep + (0 if scenario_name == "base" else 0)   # same cohorts across scenarios
    t0 = time.time()
    recs, extras = run_replicate(rep, seed, C.SCENARIOS[scenario_name], models, loso, explain, quick)
    for r in recs:
        r["scenario"] = scenario_name
    print(f"  [{scenario_name}] replicate {rep} done in {time.time() - t0:.0f}s", flush=True)
    return recs, extras


def _run(jobs, n_jobs):
    if n_jobs == 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(_job, jobs))


def _md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join(out)


def _vals(df, model, scope, metric):
    d = df[(df.model == model) & (df.scope == scope)].sort_values("rep")
    return d[metric].values


# ------------------------------------------------------------------ main experiment
def main_experiment(reps, n_jobs, out, quick):
    print(f"Main experiment: {reps} replicates")
    res = _run([(r, "base", ALL_MODELS, True, r == 1, quick) for r in range(1, reps + 1)], n_jobs)
    df = pd.DataFrame([x for recs, _ in res for x in recs])
    df.to_csv(os.path.join(out, "records_main.csv"), index=False)
    ex1 = res[0][1]
    report = ["# Results – main experiment", f"Replicates: {reps}. Mean ± SD over replicates (%). "
              "p-values: two-sided paired t-tests over replicates (exact, 4 dp); Holm-adjusted within each family.", ""]

    # Table 1
    rows = []
    for m in ALL_MODELS:
        rows.append([LABEL[m]] + [mean_sd(_vals(df, m, "pooled", k)) for k in METRICS])
    t1 = pd.DataFrame(rows, columns=["Model", "AUROC", "AUPRC", "Sens. at 90% Spec.", "Severe AUROC",
                                     "Tier F1", "Metal F1", "ECE", "Brier"])
    t1.to_csv(os.path.join(out, "table1.csv"), index=False)
    report += ["## Table 1 – pooled test performance", _md(t1), ""]

    # Family 1: pooled comparisons (Section 3.2) incl. the new ablation
    comps = [("proposed", "local", k) for k in ["AUROC", "AUPRC", "SevereAUROC", "MetalF1", "Brier"]]
    comps += [("proposed", "fedavg", k) for k in ["AUROC", "MetalF1"]]
    comps += [("proposed", "central_mlp", k) for k in ["AUROC", "SevereAUROC", "AUPRC", "TierF1", "MetalF1"]]
    comps += [("proposed", "fedprox", "ECE"), ("proposed", "local", "ECE")]
    comps += [("proposed", "fedavg_pers_cal", k) for k in ["AUROC", "MetalF1"]]     # new ablation
    pv = [paired_t(_vals(df, a, "pooled", k), _vals(df, b, "pooled", k)) for a, b, k in comps]
    adj = holm(pv)
    fam1 = pd.DataFrame([[LABEL[a].split(":")[0], LABEL[b], k,
                          f"{np.mean(_vals(df, a, 'pooled', k) - _vals(df, b, 'pooled', k)):+.2f}",
                          fmt_p(p), fmt_p(q)] for (a, b, k), p, q in zip(comps, pv, adj)],
                        columns=["Model", "vs", "Metric", "Mean diff", "p", "p (Holm)"])
    fam1.to_csv(os.path.join(out, "comparisons_pooled.csv"), index=False)
    report += [f"## Pooled comparisons (Holm family of {len(comps)})", _md(fam1), ""]

    # Table 2 (family 2)
    rows, pv, cells = [], [], []
    for sid in SITE_IDS:
        for k in ["AUROC", "MetalF1"]:
            pv.append(paired_t(_vals(df, "proposed", sid, k), _vals(df, "local", sid, k)))
    adj = holm(pv)
    for i, sid in enumerate(SITE_IDS):
        S = C.SITES[sid]
        prev = 100 * S["p_exposed"] * 0.666
        rows.append([f"{sid} {S['name']}", f"{S['n']:,}", f"{prev:.1f}",
                     mean_sd(_vals(df, "local", sid, "AUROC")), mean_sd(_vals(df, "proposed", sid, "AUROC")),
                     f"{fmt_p(pv[2 * i])} ({fmt_p(adj[2 * i])})",
                     mean_sd(_vals(df, "local", sid, "MetalF1")), mean_sd(_vals(df, "proposed", sid, "MetalF1")),
                     f"{fmt_p(pv[2 * i + 1])} ({fmt_p(adj[2 * i + 1])})"])
    t2 = pd.DataFrame(rows, columns=["Institution", "n", "Prevalence", "Local AUROC", "Proposed AUROC",
                                     "p (Holm)", "Local metal F1", "Proposed metal F1", "p (Holm)"])
    t2.to_csv(os.path.join(out, "table2.csv"), index=False)
    site_mean = np.mean([np.mean(_vals(df, "proposed", s, "MetalF1")) for s in SITE_IDS])
    report += ["## Table 2 – per-institution performance", _md(t2),
               f"Mean of per-site proposed metal F1: {site_mean:.2f}% "
               f"(pooled: {np.mean(_vals(df, 'proposed', 'pooled', 'MetalF1')):.2f}%).", ""]

    # Table 3 (LOSO)
    rows = []
    for sid in SITE_IDS:
        rows.append([f"{sid} {C.SITES[sid]['name']}",
                     mean_sd(_vals(df, "loso_single_site_mean", sid, "AUROC")),
                     mean_sd(_vals(df, "loso_federated", sid, "AUROC")),
                     mean_sd(_vals(df, "local", sid, "AUROC")),
                     mean_sd(_vals(df, "loso_single_site_mean", sid, "MetalF1")),
                     mean_sd(_vals(df, "loso_federated", sid, "MetalF1")),
                     mean_sd(_vals(df, "local", sid, "MetalF1")),
                     mean_sd(_vals(df, "loso_federated", sid, "ECE"))])
    mean_over = lambda model, k: np.mean([_vals(df, model, s, k) for s in SITE_IDS], axis=0)
    rows.append(["Mean"] + [mean_sd(mean_over(m, k)) for m, k in [
        ("loso_single_site_mean", "AUROC"), ("loso_federated", "AUROC"), ("local", "AUROC"),
        ("loso_single_site_mean", "MetalF1"), ("loso_federated", "MetalF1"), ("local", "MetalF1"),
        ("loso_federated", "ECE")]])
    t3 = pd.DataFrame(rows, columns=["Held-out site", "Single-site AUROC", "Federated AUROC", "Own local AUROC",
                                     "Single-site metal F1", "Federated metal F1", "Own local metal F1",
                                     "Federated ECE"])
    t3.to_csv(os.path.join(out, "table3.csv"), index=False)
    p_a = paired_t(mean_over("loso_federated", "AUROC"), mean_over("loso_single_site_mean", "AUROC"))
    p_m = paired_t(mean_over("loso_federated", "MetalF1"), mean_over("loso_single_site_mean", "MetalF1"))
    report += ["## Table 3 – leave-one-institution-out", _md(t3),
               f"Federated vs single-site (mean over sites): AUROC p = {fmt_p(p_a)}; metal F1 p = {fmt_p(p_m)}.", ""]

    # Convergence, communication, temperature, confusion matrices
    n_par = ex1["n_params"]
    rounds = C.TRAIN["rounds"]
    br = lambda key: [e[1][key]["best_round"] for e in res]
    report += ["## Convergence and communication",
               f"Parameters: {n_par:,}; update size: {n_par * 4 / 1000:.1f} kB (float32); "
               f"{rounds}-round run, 5 sites, up + down: {2 * 5 * rounds * n_par * 4 / 1e6:.1f} MB "
               f"(upload only: {5 * rounds * n_par * 4 / 1e6:.1f} MB).",
               f"Selected round, median: FedAvg {np.median(br('fedavg_info')):.0f}, "
               f"FedProx {np.median(br('fedprox_info')):.0f}. "
               f"T* range: {min(e[1]['T_star'] for e in res):.2f}–{max(e[1]['T_star'] for e in res):.2f}.", ""]
    hist = pd.DataFrame({"round": [h["round"] for h in ex1["fedprox_info"]["history"]],
                         "fedavg_test_auroc": [h["monitor"] for h in ex1["fedavg_info"]["history"]],
                         "fedprox_test_auroc": [h["monitor"] for h in ex1["fedprox_info"]["history"]]})
    hist.to_csv(os.path.join(out, "convergence_rep1.csv"), index=False)
    cm = {k: np.sum([np.array(e[1]["confusion"][k]) for e in res], axis=0).tolist() for k in ex1["confusion"]}
    json.dump(cm, open(os.path.join(out, "confusion_matrices_proposed.json"), "w"), indent=1)
    report += ["## Metal confusion matrices (proposed model, confirmed test cases, summed over replicates)",
               "Rows = true metal, columns = predicted metal, order " + ", ".join(C.METALS) + "."]
    for k, M in cm.items():
        report += [f"**{k}**", _md(pd.DataFrame(M, index=C.METALS, columns=C.METALS).reset_index()
                                      .rename(columns={"index": "true \\ pred"})), ""]

    # Shapley (replicate 1)
    e = ex1.get("explain")
    if e is not None:
        feats = ex1["features"]
        imp = pd.Series(np.abs(e["det_phi"]).mean(0), index=feats).sort_values(ascending=False)
        imp.to_csv(os.path.join(out, "shapley_detection_mean_abs.csv"), header=["mean_abs_phi"])
        met = pd.DataFrame({C.METALS[k]: e["met_phi"][e["met_lab"] == k].mean(0) for k in range(4)
                            if (e["met_lab"] == k).any()}, index=feats)
        met.to_csv(os.path.join(out, "shapley_metal_mean.csv"))
        report += ["## Explanations (replicate 1, 200 test cases)",
                   "Top detection features (mean |φ|): " + ", ".join(f"{k} {v:.3f}" for k, v in imp.head(8).items()),
                   "Top metal features (mean φ for true metal): " + "; ".join(
                       f"{m}: " + ", ".join(f"{k} {v:+.2f}" for k, v in met[m].sort_values(ascending=False).head(3).items())
                       for m in met.columns),
                   f"Faithfulness: top-5 replacement changed P(poisoning) by {e['faith_top']:.3f} vs "
                   f"{e['faith_rand']:.3f} for 5 random features (Wilcoxon p = {fmt_p(e['faith_p'])}).", ""]
    open(os.path.join(out, "results_main.md"), "w").write("\n".join(report))
    print("\n".join(report[:12]))


# ------------------------------------------------------------------ sensitivity analysis (Table 4)
def sensitivity(reps, n_jobs, out, quick):
    print(f"Sensitivity analysis: {len(C.SCENARIOS)} scenarios x {reps} replicates")
    jobs = [(r, s, SENS_MODELS, False, False, quick) for s in C.SCENARIOS for r in range(1, reps + 1)]
    res = _run(jobs, n_jobs)
    df = pd.DataFrame([x for recs, _ in res for x in recs])
    df.to_csv(os.path.join(out, "records_sensitivity.csv"), index=False)
    rows = []
    for s in C.SCENARIOS:
        d = df[df.scenario == s]
        v = lambda m, k: _vals(d, m, "pooled", k)
        rows.append([s, mean_sd(v("local", "AUROC")), mean_sd(v("proposed", "AUROC")), mean_sd(v("gbdt", "AUROC")),
                     mean_sd(v("local", "MetalF1")), mean_sd(v("proposed", "MetalF1")), mean_sd(v("gbdt", "MetalF1")),
                     f"{np.mean(v('proposed', 'AUROC') - v('local', 'AUROC')):+.2f}",
                     f"{np.mean(v('proposed', 'MetalF1') - v('local', 'MetalF1')):+.2f}",
                     fmt_p(paired_t(v("proposed", "MetalF1"), v("local", "MetalF1")))])
    t4 = pd.DataFrame(rows, columns=["Scenario", "Local AUROC", "Proposed AUROC", "GBDT AUROC", "Local metal F1",
                                     "Proposed metal F1", "GBDT metal F1", "Δ AUROC (prop−local)",
                                     "Δ metal F1 (prop−local)", "p metal F1"])
    t4.to_csv(os.path.join(out, "table4.csv"), index=False)
    md = ["# Table 4 – sensitivity to simulator assumptions", _md(t4)]
    open(os.path.join(out, "results_sensitivity.md"), "w").write("\n".join(md))
    print("\n".join(md))


# ------------------------------------------------------------------ Supplementary Table S1
def table_s1(out):
    rows = [("Exposure", "ln s ~ Normal", "mu, sd", f"{C.EXPOSURE_LOGNORMAL['mu']}, {C.EXPOSURE_LOGNORMAL['sd']}"),
            ("Exposure", "Tier cut-offs on s", "t=1, t=2", f"{C.TIER_CUTS[0]}, {C.TIER_CUTS[1]}")]
    for sid, S in C.SITES.items():
        rows += [(f"Site {sid}", "n; age range", "", f"{S['n']}; {S['age'][0]}–{S['age'][1]}"),
                 (f"Site {sid}", "P(exposed)", "", S["p_exposed"]),
                 (f"Site {sid}", "Metal mix among exposed", "Pb, As, Hg, Cd", ", ".join(map(str, S["metal_mix"])))]
        rows += [(f"Site {sid}", "Exposure-history base rate", f, v) for f, v in S["history_base"].items()]
        rows += [(f"Site {sid}", "Laboratory offset", f, v) for f, v in S["lab_offset"].items()]
    for m, d in C.HISTORY_BOOST.items():
        rows += [(f"Metal {m}", "Exposure-history boost", f, v) for f, v in d.items()]
    rows += [("All", "Symptom background rate", f, v) for f, v in C.SYMPTOM_BACKGROUND.items()]
    for m, d in C.SYMPTOM_EFFECT.items():
        rows += [(f"Metal {m}", "Symptom log-odds per ln(1+s)", f, v) for f, v in d.items()]
    rows += [("All", "Lab mean, SD (adults)", f, f"{a}, {b}") for f, (a, b) in C.LAB_BASE.items()
             if f != "basophilic_stippling"]
    rows += [("Paediatric", "Lab mean", f, v) for f, v in C.LAB_PAED_MEAN.items()]
    rows += [("All", "Basophilic stippling background rate", "", C.STIPPLING_BACKGROUND)]
    for m, d in C.LAB_EFFECT.items():
        rows += [(f"Metal {m}", "Lab shift per ln(1+s)", f, v) for f, v in d.items()]
    t = pd.DataFrame(rows, columns=["Scope", "Parameter", "Feature / detail", "Value"])
    t.to_csv(os.path.join(out, "supplementary_table_s1.csv"), index=False)
    print(f"Wrote {len(t)} rows to {out}/supplementary_table_s1.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["main", "sensitivity", "table-s1", "all"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="fast smoke test; numbers not for reporting")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.quick:
        C.TRAIN.update(rounds=15, local_max_epochs=20, local_patience=5)
    if a.task in ("table-s1", "all"):
        table_s1(a.out)
    if a.task in ("main", "all"):
        main_experiment(a.reps, a.jobs, a.out, a.quick)
    if a.task in ("sensitivity", "all"):
        sensitivity(a.reps, a.jobs, a.out, a.quick)
