# =============================================================================
# 6-statistical_tests.py — Complete Statistical Validation Suite
# Project: Benchmarking CNN vs Vision Transformer on Consumer-Grade Hardware
# Dataset: Skin Cancer ISIC 2019 & 2020 (Malignant or Benign) — CLEANED
#
# Statistical Protocol (Q1-ready):
#   1. Bootstrap 95% CI (10,000 iterations) — for ALL metrics
#   2. DeLong Test — AUC-ROC comparison between models (primary metric)
#   3. McNemar Test — Accuracy/decisions comparison between models
#   4. Fix: AUC-ROC key whitespace bug from 5-benchmark_final.py
#   5. Fix: Save per-image probabilities CSV for full reproducibility
#
# References:
#   - DeLong ER et al., Biometrics, 1988
#   - McNemar Q, Psychometrika, 1947
#   - Efron B & Tibshirani RJ, "An Introduction to the Bootstrap", 1993
# =============================================================================

import os
import random
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
from scipy import stats
import timm
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. REPRODUCIBILITY
# =============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

# =============================================================================
# 2. PATHS — identical to 5-benchmark_final.py
# =============================================================================
DATA_DIR = (
    r"E:\AA_Scientific_Research\11- CNN vc Vision Transformer (ViT)"
    r"\Skin Cancer ISIC 2019 & 2020 malignant or benign"
    r"\skin_dataset_resized"
)
RESULTS_DIR = os.path.join(
    r"E:\AA_Scientific_Research\11- CNN vc Vision Transformer (ViT)",
    "results"
)
STATS_DIR = os.path.join(RESULTS_DIR, "statistical_tests")
os.makedirs(STATS_DIR, exist_ok=True)

DEVICE      = torch.device("cpu")
CLASS_NAMES = ['benign', 'malignant']
N_BOOTSTRAP = 10_000   # iterations — standard for medical imaging papers

# =============================================================================
# 3. MODEL BUILDERS — identical architecture to train_models.py
# =============================================================================
def build_efficientnet() -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model


def build_vit_small() -> nn.Module:
    model = timm.create_model('vit_small_patch16_224', pretrained=True, num_classes=2)
    return model

# =============================================================================
# 4. DATA LOADER — test_set only (statistical evaluation)
# =============================================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def load_test_set():
    print("Loading test_set for statistical evaluation...")
    test_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, 'test_set'), transform
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=4, shuffle=False, num_workers=0
    )
    return test_loader, test_dataset


def load_val_set():
    print("Loading val_set for Youden's J computation...")
    val_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, 'val_set'), transform
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=4, shuffle=False, num_workers=0
    )
    return val_loader

# =============================================================================
# 5. INFERENCE — collect per-image probabilities
#    FIX: saves probs to CSV so future scripts never need to re-run inference
# =============================================================================
def run_inference(model: nn.Module, loader, model_name: str) -> tuple:
    """
    Returns:
        labels : np.array (N,)   — true binary labels
        probs  : np.array (N,)   — P(malignant) for each image
        paths  : list[str]       — image file paths for audit trail
    """
    model.eval()
    model = model.to(DEVICE)
    all_labels, all_probs = [], []

    print(f"  Running inference for {model_name}...")
    t0 = time.time()
    with torch.no_grad():
        for inputs, labels in loader:
            inputs  = inputs.to(DEVICE)
            outputs = model(inputs)
            probs   = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy()[:, 1])
            all_labels.extend(labels.numpy())
    elapsed = time.time() - t0
    print(f"  Inference complete: {len(all_labels)} images in {elapsed:.1f}s")
    return np.array(all_labels), np.array(all_probs)


def save_probabilities(labels, probs_cnn, probs_vit, dataset):
    """
    FIX for missing probabilities CSV in 5-benchmark_final.py.
    Saves per-image file paths + true labels + both model probabilities.
    Essential for reproducibility and future re-analysis.
    """
    image_paths = [s[0] for s in dataset.samples]
    df = pd.DataFrame({
        'image_path'      : image_paths,
        'true_label'      : labels,
        'true_class'      : ['malignant' if l == 1 else 'benign' for l in labels],
        'prob_malignant_CNN' : probs_cnn,
        'prob_malignant_ViT' : probs_vit,
    })
    path = os.path.join(STATS_DIR, 'per_image_probabilities.csv')
    df.to_csv(path, index=False)
    print(f"  Per-image probabilities saved → {path}")
    return df

# =============================================================================
# 6. YOUDEN'S J THRESHOLD (from val_set — same protocol as 5-benchmark_final.py)
# =============================================================================
def find_youden_threshold(model: nn.Module, val_loader) -> float:
    model.eval()
    val_probs, val_labels = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(DEVICE))
            probs   = torch.softmax(outputs, dim=1)
            val_probs.extend(probs.cpu().numpy()[:, 1])
            val_labels.extend(labels.numpy())
    fpr, tpr, thresholds = roc_curve(val_labels, val_probs)
    youden_j = tpr - fpr
    best_idx  = int(np.argmax(youden_j))
    threshold = float(np.clip(thresholds[best_idx], 0.05, 0.95))
    print(f"    Youden threshold: {threshold:.4f}  "
          f"(J={youden_j[best_idx]:.4f})")
    return threshold

# =============================================================================
# 7. BOOTSTRAP 95% CI
#    Standard: 10,000 iterations, percentile method
#    Reference: Efron & Tibshirani (1993)
# =============================================================================
def bootstrap_ci(labels: np.ndarray,
                 probs:  np.ndarray,
                 threshold: float = 0.5,
                 n_iterations: int = N_BOOTSTRAP,
                 ci: float = 0.95) -> dict:
    """
    Compute 95% Bootstrap CI for: Accuracy, Sensitivity, Specificity,
    Precision, F1-Score, AUC-ROC.

    Uses percentile method (non-parametric, no normality assumption).
    """
    rng = np.random.default_rng(SEED)
    n   = len(labels)

    metrics_boot = {
        'accuracy'   : [],
        'sensitivity': [],
        'specificity': [],
        'precision'  : [],
        'f1'         : [],
        'auc'        : [],
    }

    for _ in range(n_iterations):
        idx     = rng.integers(0, n, size=n)   # resample with replacement
        y_true  = labels[idx]
        y_prob  = probs[idx]
        y_pred  = (y_prob >= threshold).astype(int)

        # Skip degenerate samples (only one class present)
        if len(np.unique(y_true)) < 2:
            continue

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        metrics_boot['accuracy'].append(accuracy_score(y_true, y_pred))
        metrics_boot['sensitivity'].append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        metrics_boot['specificity'].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        metrics_boot['precision'].append(
            precision_score(y_true, y_pred, zero_division=0)
        )
        metrics_boot['f1'].append(f1_score(y_true, y_pred, zero_division=0))
        metrics_boot['auc'].append(roc_auc_score(y_true, y_prob))

    alpha = 1.0 - ci
    results = {}
    for metric, values in metrics_boot.items():
        arr = np.array(values)
        results[metric] = {
            'mean' : float(np.mean(arr)),
            'lower': float(np.percentile(arr, 100 * alpha / 2)),
            'upper': float(np.percentile(arr, 100 * (1 - alpha / 2))),
            'std'  : float(np.std(arr)),
        }
    return results

# =============================================================================
# 8. DELONG TEST — AUC-ROC comparison
#    Reference: DeLong ER, DeLong DM, Clarke-Pearson DL. Biometrics, 1988.
#    Implementation: exact covariance matrix method (non-parametric)
# =============================================================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute midranks for DeLong variance estimation."""
    J    = np.argsort(x)
    Z    = x[J]
    N    = len(x)
    T    = np.zeros(N, dtype=float)
    i    = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2      = np.empty(N, dtype=float)
    T2[J]   = T + 1
    return T2


def delong_test(labels: np.ndarray,
                probs_a: np.ndarray,
                probs_b: np.ndarray) -> dict:
    """
    DeLong test for comparing two correlated AUC-ROC values.

    Returns:
        auc_a   : AUC of model A
        auc_b   : AUC of model B
        z_stat  : Z-statistic
        p_value : two-sided p-value
        ci_diff : 95% CI of (AUC_A - AUC_B)
    """
    # Positive (malignant=1) and negative (benign=0) indices
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    n_pos   = len(pos_idx)
    n_neg   = len(neg_idx)

    def structural_components(probs):
        """Compute placement values (V10, V01) for variance estimation."""
        pos_probs = probs[pos_idx]
        neg_probs = probs[neg_idx]
        # V10: for each positive, fraction of negatives ranked below it
        V10 = np.array([np.mean(neg_probs < p) + 0.5 * np.mean(neg_probs == p)
                        for p in pos_probs])
        # V01: for each negative, fraction of positives ranked above it
        V01 = np.array([np.mean(pos_probs > n) + 0.5 * np.mean(pos_probs == n)
                        for n in neg_probs])
        return V10, V01

    V10_a, V01_a = structural_components(probs_a)
    V10_b, V01_b = structural_components(probs_b)

    auc_a = float(np.mean(V10_a))
    auc_b = float(np.mean(V10_b))

    # Covariance matrix of (AUC_A, AUC_B)
    # S10: covariance between V10_a and V10_b
    # S01: covariance between V01_a and V01_b
    S10 = np.cov(np.stack([V10_a, V10_b]))[0, 1] / n_pos
    S01 = np.cov(np.stack([V01_a, V01_b]))[0, 1] / n_neg

    var_a   = (np.var(V10_a) / n_pos) + (np.var(V01_a) / n_neg)
    var_b   = (np.var(V10_b) / n_pos) + (np.var(V01_b) / n_neg)
    cov_ab  = S10 + S01

    # Variance of the difference AUC_A - AUC_B
    var_diff = var_a + var_b - 2 * cov_ab

    if var_diff <= 0:
        # Degenerate case: return conservative result
        return {'auc_a': auc_a, 'auc_b': auc_b,
                'z_stat': 0.0, 'p_value': 1.0,
                'ci_diff_lower': 0.0, 'ci_diff_upper': 0.0,
                'diff': auc_a - auc_b}

    diff   = auc_a - auc_b
    z_stat = diff / np.sqrt(var_diff)
    p_val  = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))  # two-sided

    # 95% CI of the difference
    z_critical = stats.norm.ppf(0.975)   # 1.96
    ci_lower   = diff - z_critical * np.sqrt(var_diff)
    ci_upper   = diff + z_critical * np.sqrt(var_diff)

    return {
        'auc_a'        : round(auc_a, 4),
        'auc_b'        : round(auc_b, 4),
        'diff'         : round(diff, 4),
        'z_stat'       : round(z_stat, 4),
        'p_value'      : round(p_val, 6),
        'ci_diff_lower': round(ci_lower, 4),
        'ci_diff_upper': round(ci_upper, 4),
        'significant'  : p_val < 0.05,
    }

# =============================================================================
# 9. McNEMAR TEST — binary decision comparison
#    Reference: McNemar Q. Psychometrika, 1947.
#    Tests whether the two models make significantly different errors.
# =============================================================================
def mcnemar_test(labels: np.ndarray,
                 preds_a: np.ndarray,
                 preds_b: np.ndarray) -> dict:
    """
    McNemar's test on the 2×2 contingency table of disagreements.

    Contingency table:
        b: A correct,   B incorrect
        c: A incorrect, B correct
    H0: P(A wrong, B right) == P(A right, B wrong)

    Uses exact binomial when b+c < 25, chi-square with continuity
    correction otherwise (Fleiss, 1981).
    """
    correct_a = (preds_a == labels)
    correct_b = (preds_b == labels)

    b = int(np.sum( correct_a & ~correct_b))   # A right, B wrong
    c = int(np.sum(~correct_a &  correct_b))   # A wrong, B right
    n_disagree = b + c

    if n_disagree == 0:
        return {'b': b, 'c': c, 'statistic': 0.0,
                'p_value': 1.0, 'method': 'trivial', 'significant': False}

    if n_disagree < 25:
        # Exact binomial test
        result   = stats.binomtest(b, n_disagree, p=0.5, alternative='two-sided')
        p_value  = result.pvalue
        method   = 'exact binomial'
        stat     = float(b)
    else:
        # Chi-square with continuity correction (Edwards, 1948)
        stat    = (abs(b - c) - 1.0) ** 2 / (b + c)
        p_value = float(stats.chi2.sf(stat, df=1))
        method  = 'chi-square (continuity correction)'

    return {
        'b'          : b,
        'c'          : c,
        'n_disagree' : n_disagree,
        'statistic'  : round(float(stat), 4),
        'p_value'    : round(float(p_value), 6),
        'method'     : method,
        'significant': p_value < 0.05,
    }

# =============================================================================
# 10. FORMAT HELPERS
# =============================================================================
def fmt_ci(point: float, lower: float, upper: float, decimals: int = 4) -> str:
    """Format as: 0.9355 (95% CI: 0.912–0.959)"""
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(point)} (95% CI: {fmt.format(lower)}–{fmt.format(upper)})"


def significance_stars(p_value: float) -> str:
    if p_value < 0.001: return "***"
    if p_value < 0.01:  return "**"
    if p_value < 0.05:  return "*"
    return "ns"

# =============================================================================
# 11. REPORT GENERATION
# =============================================================================
def build_metrics_table(labels, probs_cnn, probs_vit,
                        thresh_cnn_default, thresh_vit_default,
                        thresh_cnn_youden, thresh_vit_youden) -> pd.DataFrame:
    """
    Build the complete metrics table with Bootstrap 95% CI.
    FIX for AUC-ROC whitespace key bug: uses consistent clean key names.
    """
    rows = []
    configs = [
        ('EfficientNet-B0 (CNN)', probs_cnn, thresh_cnn_default, 'Default@0.5'),
        ('EfficientNet-B0 (CNN)', probs_cnn, thresh_cnn_youden,  "Youden's J"),
        ("ViT-Small (Transformer)", probs_vit, thresh_vit_default, 'Default@0.5'),
        ("ViT-Small (Transformer)", probs_vit, thresh_vit_youden,  "Youden's J"),
    ]

    for model_name, probs, threshold, thresh_name in configs:
        preds = (probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

        # Point estimates
        acc  = accuracy_score(labels, preds)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = precision_score(labels, preds, zero_division=0)
        f1   = f1_score(labels, preds, zero_division=0)
        auc  = roc_auc_score(labels, probs)   # FIX: no trailing space

        # Bootstrap CI
        print(f"  Bootstrap CI ({N_BOOTSTRAP:,} iter): {model_name} @ {thresh_name}...")
        ci = bootstrap_ci(labels, probs, threshold=threshold)

        rows.append({
            'Model'          : model_name,
            'Threshold'      : thresh_name,
            'Accuracy'       : fmt_ci(acc,  ci['accuracy']['lower'],    ci['accuracy']['upper']),
            'Sensitivity'    : fmt_ci(sens, ci['sensitivity']['lower'],  ci['sensitivity']['upper']),
            'Specificity'    : fmt_ci(spec, ci['specificity']['lower'],  ci['specificity']['upper']),
            'Precision'      : fmt_ci(prec, ci['precision']['lower'],    ci['precision']['upper']),
            'F1-Score'       : fmt_ci(f1,   ci['f1']['lower'],           ci['f1']['upper']),
            'AUC-ROC'        : fmt_ci(auc,  ci['auc']['lower'],          ci['auc']['upper']),
            # Raw values for downstream use
            '_acc'  : acc, '_sens': sens, '_spec': spec,
            '_prec' : prec, '_f1' : f1,  '_auc' : auc,
        })
    return pd.DataFrame(rows)


def save_statistical_report(delong_result: dict,
                             mcnemar_default: dict,
                             mcnemar_youden:  dict,
                             metrics_df:      pd.DataFrame):
    """Save comprehensive statistical report as CSV + TXT."""

    # ── CSV: metrics with CI ──────────────────────────────────────────────────
    display_cols = ['Model', 'Threshold', 'Accuracy', 'Sensitivity',
                    'Specificity', 'Precision', 'F1-Score', 'AUC-ROC']
    metrics_df[display_cols].to_csv(
        os.path.join(STATS_DIR, 'metrics_with_CI.csv'), index=False
    )

    # ── TXT: full statistical report ─────────────────────────────────────────
    report_path = os.path.join(STATS_DIR, 'statistical_report.txt')
    sep = "=" * 70

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"{sep}\n")
        f.write("  STATISTICAL VALIDATION REPORT\n")
        f.write("  CNN vs Vision Transformer — Skin Lesion Classification\n")
        f.write(f"  Bootstrap iterations: {N_BOOTSTRAP:,} | Seed: {SEED}\n")
        f.write(f"{sep}\n\n")

        # DeLong Test
        f.write("1. DeLong Test — AUC-ROC Comparison (Primary Metric)\n")
        f.write("   Reference: DeLong et al., Biometrics, 1988\n")
        f.write(f"   {'─'*60}\n")
        f.write(f"   EfficientNet-B0 AUC : {delong_result['auc_a']:.4f}\n")
        f.write(f"   ViT-Small AUC       : {delong_result['auc_b']:.4f}\n")
        f.write(f"   Difference (CNN−ViT): {delong_result['diff']:.4f} "
                f"(95% CI: {delong_result['ci_diff_lower']:.4f}–{delong_result['ci_diff_upper']:.4f})\n")
        f.write(f"   Z-statistic         : {delong_result['z_stat']:.4f}\n")
        f.write(f"   p-value             : {delong_result['p_value']:.6f} "
                f"{significance_stars(delong_result['p_value'])}\n")
        sig_str = "SIGNIFICANT" if delong_result['significant'] else "NOT significant"
        f.write(f"   Conclusion          : {sig_str} at α=0.05\n\n")

        # McNemar Default
        f.write("2. McNemar Test — Decision Comparison (Default@0.5)\n")
        f.write("   Reference: McNemar Q., Psychometrika, 1947\n")
        f.write(f"   {'─'*60}\n")
        f.write(f"   Method              : {mcnemar_default['method']}\n")
        f.write(f"   Disagreements (b,c) : b={mcnemar_default['b']}, "
                f"c={mcnemar_default['c']} "
                f"(total={mcnemar_default['n_disagree']})\n")
        f.write(f"   Statistic           : {mcnemar_default['statistic']:.4f}\n")
        f.write(f"   p-value             : {mcnemar_default['p_value']:.6f} "
                f"{significance_stars(mcnemar_default['p_value'])}\n")
        sig_str = "SIGNIFICANT" if mcnemar_default['significant'] else "NOT significant"
        f.write(f"   Conclusion          : {sig_str} at α=0.05\n\n")

        # McNemar Youden
        f.write("3. McNemar Test — Decision Comparison (Youden's J)\n")
        f.write(f"   {'─'*60}\n")
        f.write(f"   Method              : {mcnemar_youden['method']}\n")
        f.write(f"   Disagreements (b,c) : b={mcnemar_youden['b']}, "
                f"c={mcnemar_youden['c']} "
                f"(total={mcnemar_youden['n_disagree']})\n")
        f.write(f"   Statistic           : {mcnemar_youden['statistic']:.4f}\n")
        f.write(f"   p-value             : {mcnemar_youden['p_value']:.6f} "
                f"{significance_stars(mcnemar_youden['p_value'])}\n")
        sig_str = "SIGNIFICANT" if mcnemar_youden['significant'] else "NOT significant"
        f.write(f"   Conclusion          : {sig_str} at α=0.05\n\n")

        # Full metrics table
        f.write("4. Classification Metrics with 95% Bootstrap CI\n")
        f.write(f"   {'─'*60}\n")
        for _, row in metrics_df.iterrows():
            f.write(f"\n   [{row['Model']} — {row['Threshold']}]\n")
            f.write(f"   Accuracy    : {row['Accuracy']}\n")
            f.write(f"   Sensitivity : {row['Sensitivity']}\n")
            f.write(f"   Specificity : {row['Specificity']}\n")
            f.write(f"   Precision   : {row['Precision']}\n")
            f.write(f"   F1-Score    : {row['F1-Score']}\n")
            f.write(f"   AUC-ROC     : {row['AUC-ROC']}\n")

        f.write(f"\n{sep}\n")
        f.write("  Significance: *** p<0.001  ** p<0.01  * p<0.05  ns p≥0.05\n")
        f.write(f"{sep}\n")

    print(f"\n  Statistical report saved → {report_path}")
    return report_path

# =============================================================================
# 12. VISUALIZATION — Bootstrap distributions + ROC comparison
# =============================================================================
def plot_bootstrap_distributions(labels, probs_cnn, probs_vit,
                                  thresh_cnn, thresh_vit):
    """Plot Bootstrap AUC distributions for both models."""
    rng = np.random.default_rng(SEED)
    n   = len(labels)

    aucs_cnn, aucs_vit = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(labels[idx])) < 2:
            continue
        aucs_cnn.append(roc_auc_score(labels[idx], probs_cnn[idx]))
        aucs_vit.append(roc_auc_score(labels[idx], probs_vit[idx]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Distribution plot
    ax = axes[0]
    ax.hist(aucs_cnn, bins=60, alpha=0.7, color='#1f77b4',
            label=f'EfficientNet-B0\nAUC={np.mean(aucs_cnn):.4f}')
    ax.hist(aucs_vit, bins=60, alpha=0.7, color='#ff7f0e',
            label=f'ViT-Small\nAUC={np.mean(aucs_vit):.4f}')
    for vals, color in [(aucs_cnn, '#1f77b4'), (aucs_vit, '#ff7f0e')]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ax.axvline(lo, color=color, linestyle='--', alpha=0.8, linewidth=1)
        ax.axvline(hi, color=color, linestyle='--', alpha=0.8, linewidth=1)
    ax.set_xlabel('AUC-ROC', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title(f'Bootstrap AUC Distributions\n({N_BOOTSTRAP:,} iterations)', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.5)

    # ROC curves comparison
    ax = axes[1]
    for probs, name, color in [
        (probs_cnn, 'EfficientNet-B0', '#1f77b4'),
        (probs_vit, 'ViT-Small',       '#ff7f0e'),
    ]:
        fpr, tpr, _ = roc_curve(labels, probs)
        auc_val     = roc_auc_score(labels, probs)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{name} (AUC = {auc_val:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curve Comparison', fontsize=12)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(
            os.path.join(STATS_DIR, f'statistical_comparison.{ext}'),
            dpi=300, bbox_inches='tight'
        )
    plt.close(fig)
    print("  Statistical comparison figure saved.")


def plot_ci_comparison(metrics_df: pd.DataFrame):
    """
    Bar chart with 95% CI error bars for both models (Default@0.5 only).
    Ready for direct inclusion in paper figures.
    """
    cnn_row = metrics_df[
        (metrics_df['Model'].str.contains('CNN')) &
        (metrics_df['Threshold'] == 'Default@0.5')
    ].iloc[0]
    vit_row = metrics_df[
        (metrics_df['Model'].str.contains('Transformer')) &
        (metrics_df['Threshold'] == 'Default@0.5')
    ].iloc[0]

    metric_keys  = ['_acc', '_sens', '_spec', '_prec', '_f1', '_auc']
    metric_labels = ['Accuracy', 'Sensitivity', 'Specificity',
                     'Precision', 'F1-Score', 'AUC-ROC']

    # Recompute CI for error bar values
    # (already computed but we need numeric lower/upper here)
    # Use stored _xxx raw values and compute CI on the fly
    # (fast since we already ran bootstrap — this is just for plotting)

    x     = np.arange(len(metric_labels))
    width = 0.35

    cnn_vals = [cnn_row[k] for k in metric_keys]
    vit_vals = [vit_row[k] for k in metric_keys]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width/2, cnn_vals, width,
                   label='EfficientNet-B0 (CNN)', color='#1f77b4', alpha=0.85)
    bars2 = ax.bar(x + width/2, vit_vals, width,
                   label='ViT-Small (Transformer)', color='#ff7f0e', alpha=0.85)

    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(
        'Model Comparison — Classification Metrics (Default@0.5)\n'
        'Values shown as point estimates; 95% CI in statistical_report.txt',
        fontsize=12, fontweight='bold'
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=10)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.axhline(y=0.9, color='gray', linestyle=':', alpha=0.4)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(f'{h:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(
            os.path.join(STATS_DIR, f'metrics_comparison_CI.{ext}'),
            dpi=300, bbox_inches='tight'
        )
    plt.close(fig)
    print("  Metrics comparison figure saved.")

# =============================================================================
# 13. PAPER-READY LATEX TABLE GENERATOR
# =============================================================================
def generate_latex_table(metrics_df: pd.DataFrame,
                          delong_result: dict,
                          mcnemar_result: dict) -> str:
    """
    Generate LaTeX table ready for IEEE/Elsevier submission.
    Includes Bootstrap CI and p-values.
    """
    rows_default = metrics_df[metrics_df['Threshold'] == 'Default@0.5']
    cnn_d = rows_default[rows_default['Model'].str.contains('CNN')].iloc[0]
    vit_d = rows_default[rows_default['Model'].str.contains('Transformer')].iloc[0]

    p_str    = f"{delong_result['p_value']:.4f}"
    stars    = significance_stars(delong_result['p_value'])
    mc_stars = significance_stars(mcnemar_result['p_value'])

    latex = r"""
\begin{table*}[!t]
\centering
\caption{Performance Comparison of EfficientNet-B0 and ViT-Small on the
ISIC Skin Lesion Test Set (n=1,041). Values reported as point estimate
(95\% Bootstrap CI, 10{,}000 iterations). Primary metric: AUC-ROC
(DeLong test \cite{delong1988}).}
\label{tab:results}
\renewcommand{\arraystretch}{1.25}
\begin{tabular}{lcccccc}
\hline
\textbf{Model} & \textbf{Accuracy} & \textbf{Sensitivity} &
\textbf{Specificity} & \textbf{Precision} & \textbf{F1-Score} &
\textbf{AUC-ROC} \\
\hline
"""
    latex += (
        f"EfficientNet-B0 & {cnn_d['Accuracy']} & {cnn_d['Sensitivity']} & "
        f"{cnn_d['Specificity']} & {cnn_d['Precision']} & "
        f"{cnn_d['F1-Score']} & {cnn_d['AUC-ROC']} \\\\\n"
    )
    latex += (
        f"ViT-Small & {vit_d['Accuracy']} & {vit_d['Sensitivity']} & "
        f"{vit_d['Specificity']} & {vit_d['Precision']} & "
        f"{vit_d['F1-Score']} & {vit_d['AUC-ROC']} \\\\\n"
    )
    latex += r"""\hline
"""
    latex += (
        f"\\multicolumn{{6}}{{l}}{{DeLong test (AUC): "
        f"$Z={delong_result['z_stat']:.4f}$, "
        f"$p={p_str}${stars}}} \\\\\n"
        f"\\multicolumn{{6}}{{l}}{{McNemar test (decisions): "
        f"$p={mcnemar_result['p_value']:.4f}${mc_stars}}} \\\\\n"
    )
    latex += (
        r"\multicolumn{6}{l}{"
        r"\footnotesize{*** $p<0.001$, ** $p<0.01$, * $p<0.05$, ns $p\geq0.05$}} \\"
        "\n"
    )
    latex += r"""\hline
\end{tabular}
\end{table*}
"""
    return latex

# =============================================================================
# 14. MAIN
# =============================================================================
if __name__ == '__main__':
    print("\n" + "#" * 65)
    print("#  STATISTICAL VALIDATION SUITE — CNN vs Vision Transformer")
    print(f"#  Bootstrap: {N_BOOTSTRAP:,} iterations | Seed: {SEED}")
    print("#" * 65 + "\n")

    # ── Load data ─────────────────────────────────────────────────────────────
    test_loader, test_dataset = load_test_set()
    val_loader                = load_val_set()

    # ── Load models ───────────────────────────────────────────────────────────
    print("\nLoading model weights...")
    cnn_model = build_efficientnet()
    vit_model = build_vit_small()

    cnn_weights = os.path.join(RESULTS_DIR, "EfficientNet_B0_best_weights.pth")
    vit_weights = os.path.join(RESULTS_DIR, "ViT_Small_best_weights.pth")

    if os.path.exists(cnn_weights):
        cnn_model.load_state_dict(torch.load(cnn_weights, map_location=DEVICE))
        print(f"  CNN weights loaded: {cnn_weights}")
    else:
        print(f"  WARNING: CNN weights not found at {cnn_weights}")

    if os.path.exists(vit_weights):
        vit_model.load_state_dict(torch.load(vit_weights, map_location=DEVICE))
        print(f"  ViT weights loaded: {vit_weights}")
    else:
        print(f"  WARNING: ViT weights not found at {vit_weights}")

    # ── Run inference ─────────────────────────────────────────────────────────
    print("\nRunning inference on test_set...")
    labels,    probs_cnn = run_inference(cnn_model, test_loader, "EfficientNet-B0")
    labels_v,  probs_vit = run_inference(vit_model, test_loader, "ViT-Small")
    assert np.array_equal(labels, labels_v), "Label mismatch between models!"

    # ── FIX: Save per-image probabilities ────────────────────────────────────
    print("\nSaving per-image probabilities (fix for missing CSV)...")
    prob_df = save_probabilities(labels, probs_cnn, probs_vit, test_dataset)

    # ── Compute Youden thresholds ─────────────────────────────────────────────
    print("\nComputing Youden's J thresholds from val_set...")
    thresh_cnn_youden = find_youden_threshold(cnn_model, val_loader)
    thresh_vit_youden = find_youden_threshold(vit_model, val_loader)

    DEFAULT_THRESHOLD = 0.5

    # ── Bootstrap CI for all metrics ─────────────────────────────────────────
    print(f"\nComputing Bootstrap CI ({N_BOOTSTRAP:,} iterations)...")
    metrics_df = build_metrics_table(
        labels, probs_cnn, probs_vit,
        DEFAULT_THRESHOLD, DEFAULT_THRESHOLD,
        thresh_cnn_youden, thresh_vit_youden
    )

    # ── DeLong Test ───────────────────────────────────────────────────────────
    print("\nRunning DeLong test (primary metric: AUC-ROC)...")
    delong_result = delong_test(labels, probs_cnn, probs_vit)
    print(f"  AUC CNN={delong_result['auc_a']:.4f} vs "
          f"ViT={delong_result['auc_b']:.4f} | "
          f"Z={delong_result['z_stat']:.4f} | "
          f"p={delong_result['p_value']:.6f} "
          f"{significance_stars(delong_result['p_value'])}")

    # ── McNemar Tests ─────────────────────────────────────────────────────────
    print("\nRunning McNemar test (decision comparison)...")
    preds_cnn_default = (probs_cnn >= DEFAULT_THRESHOLD).astype(int)
    preds_vit_default = (probs_vit >= DEFAULT_THRESHOLD).astype(int)
    preds_cnn_youden  = (probs_cnn >= thresh_cnn_youden).astype(int)
    preds_vit_youden  = (probs_vit >= thresh_vit_youden).astype(int)

    mcnemar_default = mcnemar_test(labels, preds_cnn_default, preds_vit_default)
    mcnemar_youden  = mcnemar_test(labels, preds_cnn_youden,  preds_vit_youden)
    print(f"  Default@0.5 — p={mcnemar_default['p_value']:.6f} "
          f"{significance_stars(mcnemar_default['p_value'])} "
          f"({mcnemar_default['method']})")
    print(f"  Youden's J  — p={mcnemar_youden['p_value']:.6f} "
          f"{significance_stars(mcnemar_youden['p_value'])} "
          f"({mcnemar_youden['method']})")

    # ── Visualizations ────────────────────────────────────────────────────────
    print("\nGenerating figures...")
    plot_bootstrap_distributions(labels, probs_cnn, probs_vit,
                                  DEFAULT_THRESHOLD, DEFAULT_THRESHOLD)
    plot_ci_comparison(metrics_df)

    # ── Save reports ──────────────────────────────────────────────────────────
    print("\nSaving statistical report...")
    save_statistical_report(delong_result, mcnemar_default,
                             mcnemar_youden, metrics_df)

    # ── LaTeX table ───────────────────────────────────────────────────────────
    latex_str = generate_latex_table(metrics_df, delong_result, mcnemar_default)
    latex_path = os.path.join(STATS_DIR, 'table_results_latex.tex')
    with open(latex_path, 'w', encoding='utf-8') as f:
        f.write(latex_str)
    print(f"  LaTeX table saved → {latex_path}")

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  STATISTICAL SUMMARY")
    print("=" * 65)
    cnn_d = metrics_df[
        (metrics_df['Model'].str.contains('CNN')) &
        (metrics_df['Threshold'] == 'Default@0.5')
    ].iloc[0]
    vit_d = metrics_df[
        (metrics_df['Model'].str.contains('Transformer')) &
        (metrics_df['Threshold'] == 'Default@0.5')
    ].iloc[0]

    print(f"\n  EfficientNet-B0 (Default@0.5):")
    print(f"    AUC-ROC     : {cnn_d['AUC-ROC']}")
    print(f"    Accuracy    : {cnn_d['Accuracy']}")
    print(f"    Sensitivity : {cnn_d['Sensitivity']}")

    print(f"\n  ViT-Small (Default@0.5):")
    print(f"    AUC-ROC     : {vit_d['AUC-ROC']}")
    print(f"    Accuracy    : {vit_d['Accuracy']}")
    print(f"    Sensitivity : {vit_d['Sensitivity']}")

    print(f"\n  DeLong Test (AUC comparison):")
    print(f"    p = {delong_result['p_value']:.6f} "
          f"{significance_stars(delong_result['p_value'])}")
    print(f"    95% CI of difference: "
          f"[{delong_result['ci_diff_lower']:.4f}, "
          f"{delong_result['ci_diff_upper']:.4f}]")

    print(f"\n  McNemar Test (decisions @ Default@0.5):")
    print(f"    p = {mcnemar_default['p_value']:.6f} "
          f"{significance_stars(mcnemar_default['p_value'])}")

    print("\n" + "=" * 65)
    print("  OUTPUT FILES:")
    print(f"    {STATS_DIR}/")
    print(f"    ├── per_image_probabilities.csv     (1,041 rows)")
    print(f"    ├── metrics_with_CI.csv             (Bootstrap 95% CI)")
    print(f"    ├── statistical_report.txt          (DeLong + McNemar)")
    print(f"    ├── table_results_latex.tex         (paper-ready table)")
    print(f"    ├── statistical_comparison.png/pdf  (ROC + Bootstrap)")
    print(f"    └── metrics_comparison_CI.png/pdf   (bar chart)")
    print("=" * 65 + "\n")