"""Evaluation metrics (Sections 2.6-2.7)."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve, confusion_matrix


def ece(y, p, bins=10):
    """Expected calibration error over equal-width bins (Eq. 7)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            e += s.mean() * abs(y[s].mean() - p[s].mean())
    return e


def sens_at_spec(y, score, spec=0.90):
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= 1 - spec].max())


def evaluate(tier, metal, p_tier, p_metal):
    """All Table 1 metrics, in %. Metal F1 is computed among confirmed cases (t>=1) only."""
    y = (tier >= 1).astype(int)
    score = 1.0 - p_tier[:, 0]                                   # Eq. 1
    conf = tier >= 1
    out = dict(
        AUROC=roc_auc_score(y, score),
        AUPRC=average_precision_score(y, score),
        Sens90=sens_at_spec(y, score),
        SevereAUROC=roc_auc_score((tier == 2).astype(int), p_tier[:, 2]) if (tier == 2).any() else np.nan,
        TierF1=f1_score(tier, p_tier.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0),
        MetalF1=f1_score(metal[conf], p_metal[conf].argmax(1), average="macro", labels=[0, 1, 2, 3],
                         zero_division=0) if conf.any() else np.nan,
        ECE=ece(y, score),
        Brier=np.mean((score - y) ** 2),
    )
    return {k: 100 * v for k, v in out.items()}


def metal_confusion(metal, p_metal, tier):
    conf = tier >= 1
    return confusion_matrix(metal[conf], p_metal[conf].argmax(1), labels=[0, 1, 2, 3])
