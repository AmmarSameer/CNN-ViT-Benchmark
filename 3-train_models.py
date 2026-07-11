# =============================================================================
# train_models.py — Model Training with Full Academic Rigor
# Project: Benchmarking CNN vs Vision Transformer on Consumer-Grade Hardware
# Dataset: Skin Cancer ISIC 2019 & 2020 (Malignant or Benign)
# Author : [Ammar Sameer Anaz]
# =============================================================================

import os
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — safe for all environments

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import timm
import psutil

# =============================================================================
# 1. REPRODUCIBILITY — FIX ALL RANDOM SEEDS
# =============================================================================

RANDOM_SEED = 42

def set_seed(seed: int = RANDOM_SEED):
    """Fix all random seeds for full reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed()

# =============================================================================
# 2. CONFIGURATION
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

BATCH_SIZE            = 16
EPOCHS                = 25     # Sufficient for convergence — meets Q1 reviewer expectations
LEARNING_RATE         = 1e-4
WEIGHT_DECAY          = 1e-4
EARLY_STOPPING_PATIENCE = 5    # Stop if val_acc does not improve for 5 epochs
DEVICE                = torch.device("cpu")
NUM_WORKERS           = 0      # Required on Windows to avoid multiprocessing errors

# =============================================================================
# 3. DATA TRANSFORMS
# =============================================================================

data_transforms = {
    'train_set': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'val_set': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
}

# =============================================================================
# 4. DATA LOADING
# =============================================================================

print("جاري تحميل بيانات التدريب والتحقق...")

image_datasets = {
    x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
    for x in ['train_set', 'val_set']
}

dataloaders = {
    x: torch.utils.data.DataLoader(
        image_datasets[x],
        batch_size  = BATCH_SIZE,
        shuffle     = (x == 'train_set'),
        num_workers = NUM_WORKERS,
        pin_memory  = False
    )
    for x in ['train_set', 'val_set']
}

# =============================================================================
# 5. CLASS IMBALANCE — COMPUTE WEIGHTED LOSS
# =============================================================================

def compute_class_weights(dataset) -> torch.Tensor:
    """
    Compute inverse-frequency class weights to handle class imbalance.
    This directly addresses the low Sensitivity observed in the first run.
    """
    targets  = [label for _, label in dataset.samples]
    counts   = np.bincount(targets)
    total    = counts.sum()
    weights  = total / (len(counts) * counts)   # inverse frequency
    weights  = torch.tensor(weights, dtype=torch.float)
    return weights

class_weights = compute_class_weights(image_datasets['train_set'])
print(f"\n  Class weights (benign / malignant): {class_weights.tolist()}")

# Weighted loss function — critical fix for imbalanced skin cancer dataset
criterion = nn.CrossEntropyLoss(weight=class_weights)

# =============================================================================
# 6. MODEL BUILDERS
# =============================================================================

def build_efficientnet() -> nn.Module:
    """EfficientNet-B0 with pretrained ImageNet weights, adapted for 2-class output."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model


def build_vit_small() -> nn.Module:
    """ViT-Small/16 with pretrained weights, adapted for 2-class output."""
    model = timm.create_model('vit_small_patch16_224', pretrained=True, num_classes=2)
    return model

# =============================================================================
# 7. EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """
    Stop training when validation accuracy stops improving.
    Prevents overfitting and saves compute time.
    """
    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE):
        self.patience   = patience
        self.counter    = 0
        self.best_acc   = 0.0
        self.should_stop = False

    def step(self, val_acc: float) -> bool:
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            self.counter  = 0
        else:
            self.counter += 1
            print(f"  EarlyStopping: no improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop

# =============================================================================
# 8. TRAINING FUNCTION
# =============================================================================

def train_and_log_model(model: nn.Module, model_name: str) -> tuple:
    """
    Full training pipeline with:
      - Weighted CrossEntropyLoss  (fixes class imbalance)
      - LR Scheduler               (ReduceLROnPlateau)
      - Early Stopping             (prevents overfitting)
      - Peak RAM monitoring        (per-batch)
      - CSV + PNG output           (for paper documentation)

    Returns:
        tuple: (total_training_minutes, peak_ram_gb, net_ram_gb)
    """
    print("\n" + "=" * 10 +
          f" بدء المختبر الأكاديمي لنموذج: {model_name} " +
          "=" * 10)

    model     = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(),
                           lr           = LEARNING_RATE,
                           weight_decay = WEIGHT_DECAY)

    # LR Scheduler: halve LR if val_acc plateaus for 3 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)

    # RAM baseline
    process   = psutil.Process()
    ram_start = process.memory_info().rss / (1024 ** 3)
    peak_ram  = ram_start

    history   = []
    best_acc  = 0.0
    weights_path = os.path.join(RESULTS_DIR, f"{model_name}_best_weights.pth")

    total_training_start = time.time()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        print(f"\nالدورة {epoch + 1}/{EPOCHS}")
        print("-" * 20)

        epoch_metrics = {'epoch': epoch + 1}

        for phase in ['train_set', 'val_set']:
            model.train() if phase == 'train_set' else model.eval()

            running_loss     = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train_set'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)   # weighted loss

                    if phase == 'train_set':
                        loss.backward()
                        optimizer.step()

                running_loss     += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                # Per-batch peak RAM tracking
                current_ram = process.memory_info().rss / (1024 ** 3)
                if current_ram > peak_ram:
                    peak_ram = current_ram

            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc  = (running_corrects.double() /
                          len(image_datasets[phase])).item()

            print(f"  {phase} — Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            epoch_metrics[f'{phase}_loss'] = epoch_loss
            epoch_metrics[f'{phase}_acc']  = epoch_acc

            # Save best weights based on validation accuracy
            if phase == 'val_set':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), weights_path)
                    print(f"  ✅ Best weights saved — val_acc: {best_acc:.4f}")

                # Step LR scheduler and Early Stopping on val_acc
                scheduler.step(epoch_acc)
                stop = early_stopping.step(epoch_acc)

        epoch_duration = time.time() - epoch_start
        epoch_metrics['duration_sec']    = epoch_duration
        epoch_metrics['learning_rate']   = optimizer.param_groups[0]['lr']
        print(f"  زمن الدورة: {epoch_duration / 60:.2f} دقيقة")

        history.append(epoch_metrics)

        if early_stopping.should_stop:
            print(f"\n⏹️  Early Stopping مُفعَّل عند الدورة {epoch + 1}.")
            break

    # -------------------------------------------------------------------------
    total_duration_min = (time.time() - total_training_start) / 60
    net_ram            = peak_ram - ram_start

    print(f"\n=== تم الانتهاء من تدريب {model_name} ===")
    print(f"⏱️  الوقت الإجمالي : {total_duration_min:.2f} دقيقة")
    print(f"💾  Peak RAM       : {peak_ram:.3f} GB")
    print(f"📊  Net RAM        : {net_ram:.3f} GB")
    print(f"🎯  Best val_acc   : {best_acc:.4f}")

    # Save history CSV
    df_history = pd.DataFrame(history)
    csv_path   = os.path.join(RESULTS_DIR, f"{model_name}_training_history.csv")
    df_history.to_csv(csv_path, index=False)
    print(f"📂  Training history saved → {csv_path}")

    # Generate and save learning curves
    _save_learning_curves(df_history, model_name)

    return total_duration_min, peak_ram, net_ram

# =============================================================================
# 9. LEARNING CURVES
# =============================================================================

def _save_learning_curves(df: pd.DataFrame, model_name: str):
    """Generate publication-quality learning curve figures (300 DPI, PDF)."""
    epochs = df['epoch']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # — Loss curve —
    axes[0].plot(epochs, df['train_set_loss'], 'o-',
                 label='Train Loss',      color='#1f77b4', linewidth=2)
    axes[0].plot(epochs, df['val_set_loss'],   's--',
                 label='Validation Loss', color='#ff7f0e', linewidth=2)
    axes[0].set_title(f'{model_name} — Loss Curve',
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=10)
    axes[0].set_ylabel('Loss',  fontsize=10)
    axes[0].legend()
    axes[0].grid(True, linestyle=':', alpha=0.6)

    # — Accuracy curve —
    axes[1].plot(epochs, df['train_set_acc'], 'o-',
                 label='Train Accuracy',      color='#2ca02c', linewidth=2)
    axes[1].plot(epochs, df['val_set_acc'],   's--',
                 label='Validation Accuracy', color='#d62728', linewidth=2)
    axes[1].set_title(f'{model_name} — Accuracy Curve',
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch',    fontsize=10)
    axes[1].set_ylabel('Accuracy', fontsize=10)
    axes[1].legend()
    axes[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()

    # Save as both PNG (quick view) and PDF (paper-ready)
    for ext in ['png', 'pdf']:
        path = os.path.join(RESULTS_DIR, f"{model_name}_learning_curves.{ext}")
        plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"🖼️  Learning curves saved → {RESULTS_DIR}")

# =============================================================================
# 10. MAIN
# =============================================================================

if __name__ == '__main__':
    summary_report = {}

    # --- Train EfficientNet-B0 ---
    eff_net = build_efficientnet()
    t, p, n = train_and_log_model(eff_net, "EfficientNet_B0")
    summary_report["EfficientNet_B0"] = {
        "Training Time (Min)": round(t, 2),
        "Peak RAM (GB)"      : round(p, 3),
        "Net RAM Train (GB)" : round(n, 3)
    }

    # --- Train ViT-Small ---
    vit_net = build_vit_small()
    t, p, n = train_and_log_model(vit_net, "ViT_Small")
    summary_report["ViT_Small"] = {
        "Training Time (Min)": round(t, 2),
        "Peak RAM (GB)"      : round(p, 3),
        "Net RAM Train (GB)" : round(n, 3)
    }

    # --- Final Summary Table ---
    print("\n" + "=" * 20 +
          " ملخص مقارنة كفاءة التدريب المخبري " +
          "=" * 20)
    df_summary = pd.DataFrame(summary_report).T
    print(df_summary.to_string())
    print("=" * 75)

    # Save summary CSV
    summary_path = os.path.join(RESULTS_DIR, "training_summary.csv")
    df_summary.to_csv(summary_path)
    print(f"\n📂 Training summary saved → {summary_path}")
