"""Paired t-tests across replicates and Holm-Bonferroni adjustment (Section 2.3)."""
import numpy as np
from scipy import stats


def paired_t(a, b):
    """Two-sided paired t-test on replicate-level values (df = n_replicates - 1). Returns exact p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a - b, 0):
        return 1.0
    return float(stats.ttest_rel(a, b).pvalue)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def mean_sd(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.2f} ± {np.nanstd(x, ddof=1):.2f}" if len(x) > 1 else f"{np.nanmean(x):.2f}"
