# Federated deep learning for triage-time prediction of heavy metal poisoning (in silico)

Code for the revised manuscript (IJMTFM A86). It simulates a five-institution cohort, trains
local, federated and centralised models, and writes every table in the paper, including the
revision's new analyses:

| Output | Manuscript item |
|---|---|
| `table1.csv` | Table 1, including the new **FedAvg + personalised heads + federated calibration** ablation row |
| `comparisons_pooled.csv` | Section 3.2 p-values: paired t-tests (exact, 4 dp) and Holm-adjusted values |
| `table2.csv` | Table 2 with Holm-adjusted p in parentheses |
| `table3.csv` | Table 3 (leave-one-site-out), including the federated ECE for each held-out site |
| `table4.csv` | **Table 4**: sensitivity analysis (Sections 2.9 and 3.6) |
| `supplementary_table_s1.csv` | **Supplementary Table S1**: all generator parameters |
| `confusion_matrices_proposed.json` | Per-site and pooled metal confusion matrices (reviewer comment 3) |
| `convergence_rep1.csv` | Figure 3a data |
| `shapley_*.csv` | Figures 5 and 6 data, plus the faithfulness test |
| `results_main.md`, `results_sensitivity.md` | Everything above as Markdown |

## Requirements

Python ≥ 3.9 with `numpy`, `scipy`, `scikit-learn` and `pandas` (`pip install -r requirements.txt`).
No deep-learning framework is needed: the 4,167-parameter network, Adam, FedProx and
backpropagation are written in NumPy (`hmfl/mlp.py`, with a gradient check below).

## Running

```bash
python run_experiments.py table-s1    --out results                     # seconds
python run_experiments.py main        --reps 10 --jobs 4 --out results  # Tables 1–3, ablation, Holm, Shapley
python run_experiments.py sensitivity --reps 10 --jobs 4 --out results  # Table 4 (7 scenarios × 10 replicates)
python run_experiments.py all         --reps 10 --jobs 4 --out results
```

Add `--quick` for a smoke test with fewer rounds and epochs (these numbers are not for reporting).
`--jobs` runs replicates in parallel, one per CPU core.

## Structure

```
hmfl/config.py       every simulator and training parameter (the source of Table S1) and the scenarios
hmfl/generator.py    simulated cohort (Section 2.1) and 70/15/15 tier-stratified split
hmfl/mlp.py          multi-task MLP in NumPy: forward, backprop, weight decay, FedProx term, Adam
hmfl/federated.py    federated standardisation (Eq. 2), FedAvg/FedProx (Eqs. 4–5), personalised heads,
                     federated temperature scaling (Eq. 6), local/centralised training, GBDT
hmfl/metrics.py      AUROC, AUPRC, sensitivity at 90% specificity, severe AUROC, macro-F1, ECE (Eq. 7), Brier
hmfl/stats.py        paired t-tests and Holm–Bonferroni
hmfl/explain.py      permutation-sampling Shapley values (Eq. 8) and the faithfulness test
hmfl/experiments.py  one replicate of every experiment
run_experiments.py   command-line entry point and table writer
```

## Implementation notes (match the Methods)

- Each replicate regenerates the cohort with seed `20260101 + 1000 × rep`. The sensitivity scenarios reuse the
  same seeds, so each scenario is a paired comparison with the base case.
- Local-only models standardise with their own site's statistics. All federated models use federated
  statistics computed from per-site sums only.
- Federated training: 80 rounds, one local epoch, Adam (lr 10⁻³, batch 64), μ = 0.01 (μ = 0 is FedAvg).
  The round with the lowest sample-weighted validation loss is kept.
- Temperature T* is chosen on the global model and then applied to the personalised models. This is the order
  implied by Section 3.2, where personalisation raises the ECE.
- Personalisation freezes the trunk and fine-tunes both heads for up to 5 epochs (lr 5 × 10⁻⁴). It keeps the best
  local validation epoch, and epoch 0 (no fine-tuning) counts as a candidate.
- Metal F1 is computed among confirmed cases (t ≥ 1) only.
- Leave-one-site-out: the federated model and the four single-site models are evaluated on all patients of the
  held-out site. The site's own local model is evaluated on its test split, as described in Section 2.7.
- Holm families: 16 pooled comparisons (the 14 in the original Section 3.2 plus the 2 for the new ablation) and
  10 per-institution comparisons.
- Communication cost: 4,167 float32 parameters = 16.7 kB per update.

## Check the gradients

```bash
python -c "
from hmfl import mlp; import numpy as np
p=mlp.init_params(28,(64,32),np.random.default_rng(0)); print('params', mlp.n_params(p))
rng=np.random.default_rng(1); X=rng.normal(size=(20,28)); t=rng.integers(0,3,20); m=rng.integers(0,4,20)
g=mlp.grads(p,X,t,m,1.0,0.0)
for k in ['W0','b1','Wt','Wm']:
    q=mlp.copy(p); q[k].flat[0]+=1e-5; r=mlp.copy(p); r[k].flat[0]-=1e-5
    print(k, (mlp.data_loss(q,X,t,m)-mlp.data_loss(r,X,t,m))/2e-5, g[k].flat[0])"
```

## Licence and data

No real patient data are used. Deposit this folder (with `results/`) in a public repository such as
Zenodo or GitHub, and cite its DOI in the Data and Code availability statements.
