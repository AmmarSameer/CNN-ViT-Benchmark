# =============================================================================
# 5-benchmark_final.py — Final Clean Benchmark (Two Thresholds Only)
# Project: Benchmarking CNN vs Vision Transformer on Consumer-Grade Hardware
# Dataset: Skin Cancer ISIC 2019 & 2020 (Malignant or Benign) — CLEANED
#
# Evaluation Protocol (Q1-ready):
#   Threshold A: 0.5 (Default)    — Standard reference, comparable with all
#                                    prior literature (threshold-independent)
#   Threshold B: Youden's J        — Mathematically optimal on val_set
#                                    (maximises Sensitivity + Specificity)
#
#   Primary metric: AUC-ROC       — Threshold-independent, most robust for
#                                    imbalanced medical imaging benchmarks
#
# Note on Clinical Threshold (why excluded):
#   A val_set-calibrated clinical threshold showed significant threshold
#   overfitting (val Sensitivity=91% vs test Sensitivity=42% at same
#   threshold), indicating 1,048-image val_set is insufficient for reliable
#   clinical calibration. This is reported as a Limitation in the paper.
# Author : [Ammar Sameer Anaz]
# =============================================================================

import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import psutil
from torchvision import datasets, transforms, models
from thop import profile
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
import timm

# =============================================================================
# 1. REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed(42)

# =============================================================================
# 2. MODEL BUILDERS — identical architecture to train_models.py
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
# 3. CONFIGURATION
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
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE       = torch.device("cpu")
WARMUP_RUNS  = 10
MEASURE_RUNS = 50
CLASS_NAMES  = ['benign', 'malignant']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# =============================================================================
# 4. DATA LOADERS
# =============================================================================

print("جاري تحميل مجموعة التحقق (Validation Set) لحساب Youden's J...")
val_dataset  = datasets.ImageFolder(os.path.join(DATA_DIR, 'val_set'), transform)
val_loader   = torch.utils.data.DataLoader(
    val_dataset, batch_size=4, shuffle=False, num_workers=0
)

print("جاري تحميل مجموعة الفحص (Test Set)...")
test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'test_set'), transform)
test_loader  = torch.utils.data.DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0
)

# =============================================================================
# 5. THRESHOLD A — DEFAULT (0.5)
# Fixed standard threshold used across all deep learning classification
# literature. Enables direct comparison with prior work.
# =============================================================================

DEFAULT_THRESHOLD = 0.5

# =============================================================================
# 6. THRESHOLD B — YOUDEN'S J (derived from val_set)
# Maximises (Sensitivity + Specificity - 1) on the validation set.
# Standard statistical method for optimal operating point selection.
# Reference: Youden WJ, Cancer, 1950.
# =============================================================================

def find_youden_threshold(model: torch.nn.Module) -> tuple:
    """
    Compute Youden's J index on val_set to find the optimal threshold.
    Returns: (optimal_threshold, youden_j_value, val_sensitivity, val_specificity)
    """
    print("  🔍 Computing Youden's J on validation set...")
    model.eval()
    val_probs, val_labels = [], []

    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs.to(DEVICE))
            probs   = torch.softmax(outputs, dim=1)
            val_probs.extend(probs.cpu().numpy()[:, 1])
            val_labels.extend(labels.numpy())

    fpr, tpr, thresholds = roc_curve(val_labels, val_probs)
    youden_j    = tpr - fpr
    best_idx    = int(np.argmax(youden_j))
    threshold   = float(thresholds[best_idx])
    sensitivity = float(tpr[best_idx])
    specificity = float(1 - fpr[best_idx])

    # Guard against degenerate edge values
    threshold = float(np.clip(threshold, 0.05, 0.95))

    print(f"  🎯 Youden's J threshold: {threshold:.4f}  "
          f"(J={youden_j[best_idx]:.4f} | "
          f"Val Sensitivity={sensitivity:.4f} | "
          f"Val Specificity={specificity:.4f})")

    return threshold, youden_j[best_idx], sensitivity, specificity

# =============================================================================
# 7. HARDWARE MEASUREMENT HELPERS
# =============================================================================

def measure_inference_time(model: torch.nn.Module) -> float:
    """Stable per-image inference time: warmup + averaged measurement."""
    dummy = torch.randn(1, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            _ = model(dummy)
        times = []
        for _ in range(MEASURE_RUNS):
            t0 = time.perf_counter()
            _  = model(dummy)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


def measure_memory_bandwidth() -> dict:
    """
    System RAM bandwidth proxy: time a large tensor add operation
    that exceeds L3 cache (256 MB), forcing DRAM access.
    """
    SIZE = 256 * 1024 * 1024 // 4   # 256 MB of float32
    t0 = time.perf_counter()
    a  = torch.ones(SIZE, dtype=torch.float32)
    b  = torch.ones(SIZE, dtype=torch.float32)
    c  = a + b
    del a, b, c
    elapsed       = max(time.perf_counter() - t0, 1e-9)
    total_data_gb = (3 * SIZE * 4) / (1024 ** 3)
    total_bw      = total_data_gb / elapsed
    return {
        "read_gb_s" : round(total_bw * (2/3), 3),
        "write_gb_s": round(total_bw * (1/3), 3),
        "total_gb_s": round(total_bw,         3)
    }


def measure_inference_bandwidth(model: torch.nn.Module, params: int) -> float:
    """Inference memory bandwidth: weight bytes moved per second."""
    dummy = torch.randn(1, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _  = model(dummy)
            times.append(time.perf_counter() - t0)
    avg_s          = max(float(np.mean(times)), 1e-9)
    data_moved_gb  = (params * 4 * 2) / (1024 ** 3)
    return round(data_moved_gb / avg_s, 4)

# =============================================================================
# 8. METRICS COMPUTATION
# =============================================================================

def compute_metrics(all_labels, all_preds, all_probs, threshold_name: str) -> dict:
    """Compute all Level-1 classification metrics for one threshold."""
    acc         = accuracy_score(all_labels, all_preds)
    precision   = precision_score(all_labels, all_preds, zero_division=0)
    recall      = recall_score(all_labels, all_preds, zero_division=0)
    f1          = f1_score(all_labels, all_preds, zero_division=0)
    auc         = roc_auc_score(all_labels, all_probs)
    cm          = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        f"Accuracy [{threshold_name}]"          : round(acc,         4),
        f"Precision [{threshold_name}]"         : round(precision,   4),
        f"Sensitivity/Recall [{threshold_name}]": round(recall,      4),
        f"Specificity [{threshold_name}]"       : round(specificity, 4),
        f"F1-Score [{threshold_name}]"          : round(f1,          4),
        f"AUC-ROC"                              : round(auc,         4),
        "_cm"                                   : cm,
        "_all_labels"                           : all_labels,
        "_all_probs"                            : all_probs,
    }

# =============================================================================
# 9. MAIN BENCHMARK FUNCTION
# =============================================================================

def benchmark_model(model: torch.nn.Module,
                    weights_path: str,
                    model_name: str) -> dict:

    print(f"\n{'='*65}")
    print(f"  BENCHMARKING: {model_name}")
    print(f"{'='*65}")

    # Load trained weights
    full_path = os.path.join(RESULTS_DIR, weights_path)
    if os.path.exists(full_path):
        model.load_state_dict(torch.load(full_path, map_location=DEVICE))
        print(f"  ✅ Weights loaded: {full_path}")
    else:
        print(f"  ⚠️  Weights not found — using pretrained defaults.")

    model.eval()
    model = model.to(DEVICE)

    # ── Threshold B: Youden's J (derived from val_set) ──────────────────────
    youden_thresh, youden_j, val_sens, val_spec = find_youden_threshold(model)

    # ── Level 2: Inference timing ────────────────────────────────────────────
    print("  ⏱️  Measuring inference time (warmup + 50 runs)...")
    inference_time_ms = measure_inference_time(model)
    print(f"      Inference Time: {inference_time_ms:.2f} ms/image")

    # ── Level 2: FLOPs & model size ──────────────────────────────────────────
    dummy_input      = torch.randn(1, 3, 224, 224).to(DEVICE)
    macs, params     = profile(model, inputs=(dummy_input,), verbose=False)
    flops_giga       = (macs * 2) / 1e9
    model_size_mb    = (params * 4) / (1024 ** 2)

    # ── Level 3: Memory bandwidth ─────────────────────────────────────────────
    print("  💽  Measuring memory bandwidth...")
    sys_bw        = measure_memory_bandwidth()
    infer_bw_gb_s = measure_inference_bandwidth(model, int(params))
    bw_util_pct   = round(
        (infer_bw_gb_s / sys_bw["total_gb_s"] * 100)
        if sys_bw["total_gb_s"] > 0 else 0, 2
    )
    print(f"      System BW: {sys_bw['total_gb_s']} GB/s | "
          f"Inference BW: {infer_bw_gb_s} GB/s | "
          f"Utilization: {bw_util_pct}%")

    # ── Full inference pass on test_set (collect probs + hw metrics) ─────────
    all_probs, all_labels, cpu_usages = [], [], []
    process    = psutil.Process()
    ram_before = process.memory_info().rss / (1024 ** 3)
    peak_ram   = ram_before
    loop_start = time.time()

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs   = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy()[:, 1])
            all_labels.extend(labels.cpu().numpy())
            cpu_usages.append(psutil.cpu_percent(interval=0.1))
            current_ram = process.memory_info().rss / (1024 ** 3)
            if current_ram > peak_ram:
                peak_ram = current_ram

    total_images   = len(all_labels)
    throughput     = total_images / max(time.time() - loop_start, 1e-9)
    ram_consumed   = max(0.001, peak_ram - ram_before)
    valid_cpu      = [c for c in cpu_usages if c > 0]
    avg_cpu_util   = float(np.mean(valid_cpu)) if valid_cpu else psutil.cpu_percent()

    # ── Threshold A: Default 0.5 ──────────────────────────────────────────────
    preds_default = [1 if p >= DEFAULT_THRESHOLD else 0 for p in all_probs]
    metrics_default = compute_metrics(
        all_labels, preds_default, all_probs, "Default@0.5"
    )

    # ── Threshold B: Youden's J ───────────────────────────────────────────────
    preds_youden = [1 if p >= youden_thresh else 0 for p in all_probs]
    metrics_youden = compute_metrics(
        all_labels, preds_youden, all_probs, "Youden's J"
    )

    # ── Level 4: CES (using Default threshold metrics as base) ───────────────
    # CES = (Accuracy × Throughput) / (RAM_GB × GFLOPs × Inference_ms)
    acc_default = metrics_default[f"Accuracy [Default@0.5]"]
    ces_score   = (acc_default * throughput) / (
        ram_consumed * flops_giga * inference_time_ms
    )

    # ── Save figures ──────────────────────────────────────────────────────────
    _save_confusion_matrix(
        metrics_default["_cm"], model_name,
        f"{model_name}_default", CLASS_NAMES
    )
    _save_confusion_matrix(
        metrics_youden["_cm"], model_name,
        f"{model_name}_youden", CLASS_NAMES
    )
    _save_roc_curve(all_labels, all_probs, model_name, metrics_default["AUC-ROC"])

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n  {'─'*60}")
    print(f"  LEVEL 1A — Classification Metrics (Default Threshold = {DEFAULT_THRESHOLD})")
    print(f"  {'─'*60}")
    print(f"  Accuracy   : {metrics_default['Accuracy [Default@0.5]']:.4f}")
    print(f"  Precision  : {metrics_default['Precision [Default@0.5]']:.4f}")
    print(f"  Sensitivity: {metrics_default['Sensitivity/Recall [Default@0.5]']:.4f}")
    print(f"  Specificity: {metrics_default['Specificity [Default@0.5]']:.4f}")
    print(f"  F1-Score   : {metrics_default['F1-Score [Default@0.5]']:.4f}")
    print(f"  AUC-ROC ★  : {metrics_default['AUC-ROC']:.4f}")

    print(f"\n  {'─'*60}")
    print(f"  LEVEL 1B — Classification Metrics (Youden's J Threshold = {youden_thresh:.4f})")
    print(f"  {'─'*60}")
    ym = metrics_youden
    print(f"  Accuracy   : {ym['Accuracy [Youden' + chr(39) + 's J]']:.4f}")
    print(f"  Precision  : {ym['Precision [Youden' + chr(39) + 's J]']:.4f}")
    print(f"  Sensitivity: {ym['Sensitivity/Recall [Youden' + chr(39) + 's J]']:.4f}")
    print(f"  Specificity: {ym['Specificity [Youden' + chr(39) + 's J]']:.4f}")
    print(f"  F1-Score   : {ym['F1-Score [Youden' + chr(39) + 's J]']:.4f}")
    print(f"  Val Youden-J: {youden_j:.4f}")

    print(f"\n  {'─'*60}")
    print(f"  LEVEL 2 — Computational Efficiency")
    print(f"  {'─'*60}")
    print(f"  Inference Time : {inference_time_ms:.2f} ms/img")
    print(f"  Throughput     : {throughput:.2f} img/sec")
    print(f"  FLOPs          : {flops_giga:.3f} GFLOPs")
    print(f"  Parameters     : {params/1e6:.2f}M")
    print(f"  Model Size     : {model_size_mb:.2f} MB")

    print(f"\n  {'─'*60}")
    print(f"  LEVEL 3 — Hardware Resources")
    print(f"  {'─'*60}")
    print(f"  Peak RAM       : {ram_consumed:.4f} GB")
    print(f"  Avg CPU        : {avg_cpu_util:.1f}%")
    print(f"  Sys BW Total   : {sys_bw['total_gb_s']} GB/s")
    print(f"  Inference BW   : {infer_bw_gb_s} GB/s")
    print(f"  BW Utilization : {bw_util_pct}%")

    print(f"\n  {'─'*60}")
    print(f"  LEVEL 4 — Composite Efficiency Score (CES)")
    print(f"  {'─'*60}")
    print(f"  CES            : {ces_score:.6f}")

    return {
        "Model Name"                              : model_name,
        # Level 1A — Default threshold
        "Accuracy [Default@0.5]"                  : metrics_default["Accuracy [Default@0.5]"],
        "Precision [Default@0.5]"                 : metrics_default["Precision [Default@0.5]"],
        "Sensitivity [Default@0.5]"               : metrics_default["Sensitivity/Recall [Default@0.5]"],
        "Specificity [Default@0.5]"               : metrics_default["Specificity [Default@0.5]"],
        "F1-Score [Default@0.5]"                  : metrics_default["F1-Score [Default@0.5]"],
        "AUC-ROC ★"                               : metrics_default["AUC-ROC"],
        # Level 1B — Youden's J threshold
        "Youden Threshold"                        : round(youden_thresh, 4),
        "Youden-J (val)"                          : round(float(youden_j), 4),
        "Val Sensitivity @ Youden"                : round(val_sens, 4),
        "Val Specificity @ Youden"                : round(val_spec, 4),
        "Accuracy [Youden's J]"                   : metrics_youden["Accuracy [Youden's J]"],
        "Precision [Youden's J]"                  : metrics_youden["Precision [Youden's J]"],
        "Sensitivity [Youden's J]"                : metrics_youden["Sensitivity/Recall [Youden's J]"],
        "Specificity [Youden's J]"                : metrics_youden["Specificity [Youden's J]"],
        "F1-Score [Youden's J]"                   : metrics_youden["F1-Score [Youden's J]"],
        # Level 2
        "Inference Time (ms/img)"                 : round(inference_time_ms, 2),
        "Throughput (img/sec)"                    : round(throughput, 2),
        "FLOPs (GFLOPs)"                          : round(flops_giga, 3),
        "Params (Millions)"                       : round(params / 1e6, 2),
        "Model Size (MB)"                         : round(model_size_mb, 2),
        # Level 3
        "Peak RAM Consumed (GB)"                  : round(ram_consumed, 4),
        "Avg CPU Utilization (%)"                 : round(avg_cpu_util, 1),
        "Sys BW Total (GB/s)"                     : sys_bw["total_gb_s"],
        "Inference BW (GB/s)"                     : infer_bw_gb_s,
        "BW Utilization (%)"                      : bw_util_pct,
        # Level 4
        "CES Score"                               : round(ces_score, 6),
    }

# =============================================================================
# 10. VISUALIZATION HELPERS
# =============================================================================

def _save_confusion_matrix(cm, model_name, filename_prefix, class_names):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks      = np.arange(len(class_names)),
        yticks      = np.arange(len(class_names)),
        xticklabels = class_names,
        yticklabels = class_names,
        xlabel      = 'Predicted Label',
        ylabel      = 'True Label',
        title       = f'{model_name} — Confusion Matrix'
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center', fontsize=14, fontweight='bold',
                    color='white' if cm[i, j] > thresh else 'black')
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(
            os.path.join(RESULTS_DIR, f"{filename_prefix}_confusion_matrix.{ext}"),
            dpi=300, bbox_inches='tight'
        )
    plt.close(fig)
    print(f"  📊 Confusion matrix saved → {filename_prefix}")


def _save_roc_curve(labels, probs, model_name, auc):
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC Curve (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=1.5,
            linestyle='--', label='Random Classifier')
    ax.set(
        xlim    = [0.0, 1.0], ylim=[0.0, 1.05],
        xlabel  = 'False Positive Rate',
        ylabel  = 'True Positive Rate',
        title   = f'{model_name} — ROC Curve'
    )
    ax.legend(loc='lower right')
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(
            os.path.join(RESULTS_DIR, f"{model_name}_roc_curve.{ext}"),
            dpi=300, bbox_inches='tight'
        )
    plt.close(fig)
    print(f"  📈 ROC curve saved → {model_name}")


def save_comparison_chart(df: pd.DataFrame):
    """Side-by-side bar chart for the 5 core classification metrics."""
    metrics = [
        'Accuracy [Default@0.5]',
        'Sensitivity [Default@0.5]',
        'Specificity [Default@0.5]',
        'F1-Score [Default@0.5]',
        'AUC-ROC ★'
    ]
    labels  = ['Accuracy', 'Sensitivity', 'Specificity', 'F1-Score', 'AUC-ROC']
    models  = df['Model Name'].tolist()
    x       = np.arange(len(metrics))
    width   = 0.35

    fig, ax = plt.subplots(figsize=(13, 6))
    bars1 = ax.bar(x - width/2,
                   [float(df.loc[0, m]) for m in metrics],
                   width, label=models[0], color='#1f77b4', alpha=0.85)
    bars2 = ax.bar(x + width/2,
                   [float(df.loc[1, m]) for m in metrics],
                   width, label=models[1], color='#ff7f0e', alpha=0.85)

    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(
        'Model Comparison — Classification Metrics (Default Threshold = 0.5)',
        fontsize=13, fontweight='bold'
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(axis='y', linestyle=':', alpha=0.6)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(f'{h:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(
            os.path.join(RESULTS_DIR, f"models_comparison_final.{ext}"),
            dpi=300, bbox_inches='tight'
        )
    plt.close(fig)
    print(f"  📊 Comparison chart saved → {RESULTS_DIR}")

# =============================================================================
# 11. MAIN
# =============================================================================

if __name__ == '__main__':

    print("\n" + "#"*65)
    print("#  FINAL BENCHMARK — CNN vs Vision Transformer")
    print("#  Two-threshold protocol (Default@0.5 + Youden's J)")
    print("#"*65 + "\n")

    cnn_model = build_efficientnet()
    vit_model = build_vit_small()

    cnn_results = benchmark_model(
        cnn_model,
        "EfficientNet_B0_best_weights.pth",
        "EfficientNet-B0 (CNN)"
    )
    vit_results = benchmark_model(
        vit_model,
        "ViT_Small_best_weights.pth",
        "ViT-Small (Transformer)"
    )

    df_results = pd.DataFrame([cnn_results, vit_results])

    # Save full CSV
    report_path = os.path.join(RESULTS_DIR, "benchmark_report_final.csv")
    df_results.to_csv(report_path, index=False)
    print(f"\n📂 Full benchmark report saved → {report_path}")

    # Save comparison chart
    save_comparison_chart(df_results)

    # Print final table
    df_display = df_results.set_index('Model Name').T
    print("\n" + "="*25 +
          " FINAL BENCHMARK REPORT " +
          "="*25)
    print(df_display.to_string())
    print("="*75)
