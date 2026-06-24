"""
train_ann.py
============
Script Fase 5 — Training ANN Murni NumPy untuk Image Classification

Cara Menjalankan
----------------
1. Pastikan pipeline preprocessing (Tahap 1–5) sudah selesai dan folder
   5_randomized/ sudah terbuat dengan train/, val/, test/ di dalamnya.

2. Jalankan dari root folder proyek:

    # Dengan argumen lengkap:
    python train_ann.py \
        --dataset /path/ke/5_randomized \
        --hidden 128 64 \
        --epochs 100 \
        --lr 0.01 \
        --batch 32 \
        --momentum 0.9 \
        --l2 0.0001 \
        --activation relu \
        --save output/model.npy

    # Dengan nilai default (dataset di folder saat ini):
    python train_ann.py

3. Setelah selesai, window Matplotlib akan muncul menampilkan:
   - Kurva train loss & val loss per epoch
   - Kurva train accuracy & val accuracy per epoch
   - Confusion matrix heatmap

Penempatan File
---------------
    ImagePreprocessingTool/
    ├── train_ann.py          ← FILE INI (root proyek, sejajar main.py)
    ├── ann/                  ← Modul ANN (Fase 5)
    │   ├── __init__.py
    │   ├── activations.py
    │   ├── layers.py
    │   ├── losses.py
    │   ├── metrics.py
    │   └── network.py
    └── ...

Urutan Running Lengkap
-----------------------
    1. python main.py          ← Jalankan GUI, selesaikan 5 tahap preprocessing
    2. python train_ann.py     ← Training ANN dari hasil preprocessing
    3. Opsional: python -m pytest tests/ -v  ← Unit test Fase 6

Output yang Dihasilkan
-----------------------
    output/
    ├── model.npy              ← Model tersimpan (bisa dimuat ulang)
    ├── training_curves.png    ← Plot loss & accuracy
    ├── confusion_matrix.png   ← Heatmap confusion matrix
    ├── evaluation_report.txt  ← Laporan teks lengkap
    └── evaluation.json        ← Ringkasan metrik untuk integrasi GUI (Baru)
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
# ── Backend matplotlib: otomatis pilih yang tersedia (cross-platform) ───────
try:
    matplotlib.use("TkAgg")   # Windows / Linux dengan Tkinter
except Exception:
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        matplotlib.use("Agg")  # Headless fallback (simpan ke file, tidak popup)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Pastikan root proyek ada di sys.path ──────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ann.network import NeuralNetwork
from ann.metrics import per_class_metrics


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def load_split(split_folder: str, split_name: str) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Load satu split (train/val/test) dari folder 5_randomized/{split_name}/.
    """
    npy_path = os.path.join(split_folder, split_name, f"{split_name}.npy")
    npz_path = os.path.join(split_folder, split_name, f"{split_name}.npz")

    if os.path.exists(npy_path):
        data        = np.load(npy_path, allow_pickle=True).item()
        X           = data["X"].astype(np.float64)   # Konversi ke float64 untuk presisi
        y           = data["y"].astype(np.int32)
        class_names = data.get("classes", [])
    elif os.path.exists(npz_path):
        data        = np.load(npz_path, allow_pickle=True)
        X           = data["X"].astype(np.float64)
        y           = data["y"].astype(np.int32)
        class_names = data["classes"].tolist() if "classes" in data else []
    else:
        raise FileNotFoundError(
            f"File tidak ditemukan: {npy_path} / {npz_path}\n"
            f"Pastikan preprocessing Tahap 4 & 5 sudah dijalankan lebih dulu."
        )

    print(f"  [{split_name.upper():>5}] {X.shape[0]:>5} sampel × {X.shape[1]} fitur")
    return X, y, class_names


def load_dataset(dataset_folder: str) -> dict:
    """
    Load semua split dan kembalikan sebagai dict.
    """
    print("\n[1] Memuat dataset dari:", dataset_folder)

    X_train, y_train, class_names = load_split(dataset_folder, "train")
    X_val,   y_val,   _           = load_split(dataset_folder, "val")
    X_test,  y_test,  _           = load_split(dataset_folder, "test")

    n_features = X_train.shape[1]
    n_classes  = len(np.unique(np.concatenate([y_train, y_val, y_test])))

    print(f"\n  Fitur    : {n_features} (gambar biner {_feature_dim_str(n_features)})")
    print(f"  Kelas    : {n_classes} ({', '.join(class_names)})")
    print(f"  Total    : {X_train.shape[0] + X_val.shape[0] + X_test.shape[0]} sampel")

    total = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]
    per_class_approx = total // n_classes if n_classes > 0 else 0
    baseline_acc = 100.0 / n_classes if n_classes > 0 else 0
    MIN_RECOMMENDED = 100  # minimal per kelas untuk ANN konvergen

    if per_class_approx < MIN_RECOMMENDED:
        print(f"\n  ⚠  BUG #4 PERINGATAN — Dataset sangat kecil!")
        print(f"     ~{per_class_approx} sampel/kelas (rekomendasi: {MIN_RECOMMENDED}+)")
        print(f"     Baseline random = {baseline_acc:.1f}% untuk {n_classes} kelas")
        print(f"     Model kemungkinan tidak akan belajar dengan data sebanyak ini.")
        if X_test.shape[0] < 20:
            print(f"     Test set hanya {X_test.shape[0]} sampel → metrik tidak representatif!")
        print(f"     SOLUSI: Tambah ≥{MIN_RECOMMENDED} gambar per kelas sebelum training.\n")

    return {
        "X_train"     : X_train,
        "y_train"     : y_train,
        "X_val"       : X_val,
        "y_val"       : y_val,
        "X_test"      : X_test,
        "y_test"      : y_test,
        "class_names" : class_names,
        "n_features"  : n_features,
        "n_classes"   : n_classes,
    }


def _feature_dim_str(n_features: int) -> str:
    sq = int(n_features ** 0.5)
    for h in range(sq, 0, -1):
        if n_features % h == 0:
            return f"≈ {h}×{n_features // h} piksel"
    return f"{n_features} piksel"


# =============================================================================
# 2. MODEL BUILDING
# =============================================================================

def build_model(
    n_features  : int,
    n_classes   : int,
    hidden_sizes: list[int],
    activation  : str   = "relu",
    lr          : float = 0.001,
    momentum    : float = 0.9,
    l2_lambda   : float = 1e-4,
) -> NeuralNetwork:
    """
    Bangun model ANN sesuai arsitektur yang diminta.
    """
    layer_sizes = [n_features] + hidden_sizes + [n_classes]

    model = NeuralNetwork(
        layer_sizes = layer_sizes,
        hidden_act  = activation,
        loss_fn     = "cross_entropy",
        lr          = lr,
        momentum    = momentum,
        l2_lambda   = l2_lambda,
        seed        = 42,
    )

    print("\n[2] Arsitektur Model:")
    print(model.summary())

    return model


# =============================================================================
# 3. TRAINING
# =============================================================================

def train_model(
    model      : NeuralNetwork,
    data       : dict,
    epochs     : int = 100,
    batch_size : int = 32,
    lr_decay   : float = 0.001,
) -> dict:
    """
    Jalankan training loop dan kembalikan history.
    """
    print(f"\n[3] Memulai Training ({epochs} epoch, batch={batch_size}) ...")
    if lr_decay > 0:
        print(f"    LR decay aktif: LR = {model.lr:.5f} / (1 + {lr_decay} * epoch)")
    print("=" * 70)

    history = model.fit(
        X_train    = data["X_train"],
        y_train    = data["y_train"],
        X_val      = data["X_val"],
        y_val      = data["y_val"],
        epochs     = epochs,
        batch_size = batch_size,
        verbose    = True,
        lr_decay   = lr_decay,
    )

    print("=" * 70)
    print("[3] Training selesai.")
    return history


# =============================================================================
# 4. EVALUASI
# =============================================================================

def evaluate_model(model: NeuralNetwork, data: dict) -> dict:
    """
    Evaluasi model di test set dan tampilkan laporan lengkap.
    """
    print("\n[4] Evaluasi di Test Set:")
    print("-" * 50)

    result = model.evaluate(
        X           = data["X_test"],
        y           = data["y_test"],
        class_names = data["class_names"],
    )

    print(f"  Test Loss     : {result['loss']:.6f}")
    print(f"  Test Accuracy : {result['accuracy']*100:.2f}%")
    print()
    print("  Per-Class Metrics:")
    print(f"  {'Kelas':<20} {'Precision':>9} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("  " + "-" * 58)
    for m in result["per_class"]:
        print(
            f"  {m['class']:<20} {m['precision']:>9.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} {m['support']:>8}"
        )

    return result


# =============================================================================
# 5. VISUALISASI
# =============================================================================

def plot_training_curves(history: dict, save_path: str | None = None):
    """
    Plot 4 kurva dalam 1 figure (Full curves & Last 30% Zoom).
    """
    epochs     = list(range(1, len(history["train_loss"]) + 1))
    train_loss = history["train_loss"]
    val_loss   = history["val_loss"]
    train_acc  = [a * 100 for a in history["train_acc"]]
    val_acc    = [a * 100 for a in history["val_acc"]]

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("ANN Training Curves — Vision Prep", fontsize=14, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)

    # ── Loss curve (full) ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, train_loss, label="Train Loss", color="#2196F3", linewidth=1.5)
    ax1.plot(epochs, val_loss,   label="Val Loss",   color="#FF5722", linewidth=1.5,
             linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (Cross-Entropy)")
    ax1.set_title("Loss per Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Accuracy curve (full) ───────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(epochs, train_acc, label="Train Acc", color="#4CAF50", linewidth=1.5)
    ax2.plot(epochs, val_acc,   label="Val Acc",   color="#FF9800", linewidth=1.5,
             linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_ylim(0, 105)
    ax2.axhline(y=100, color="gray", linestyle=":", alpha=0.5)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # ── Loss zoom (last 30%) ─────────────────────────────────────────────────
    n_zoom = max(1, len(epochs) // 3)
    ax3 = fig.add_subplot(gs[0, 1])
    ax3.plot(epochs[-n_zoom:], train_loss[-n_zoom:], color="#2196F3", linewidth=1.5,
             label="Train Loss")
    ax3.plot(epochs[-n_zoom:], val_loss[-n_zoom:],   color="#FF5722", linewidth=1.5,
             linestyle="--", label="Val Loss")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Loss")
    ax3.set_title(f"Loss (last {n_zoom} epochs — zoom)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # ── Accuracy zoom ────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(epochs[-n_zoom:], train_acc[-n_zoom:], color="#4CAF50", linewidth=1.5,
             label="Train Acc")
    ax4.plot(epochs[-n_zoom:], val_acc[-n_zoom:],   color="#FF9800", linewidth=1.5,
             linestyle="--", label="Val Acc")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Accuracy (%)")
    ax4.set_title(f"Accuracy (last {n_zoom} epochs — zoom)")
    ax4.set_ylim(0, 105)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Plot disimpan: {save_path}")

    plt.show(block=False)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: str | None = None):
    """
    Visualisasi confusion matrix sebagai heatmap dengan anotasi nilai.
    """
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.5),
                                    max(5, len(class_names) * 1.4)))

    cm_norm = cm.astype(float)
    row_sum = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.where(row_sum > 0, cm / row_sum, 0.0)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall per kelas")

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)",
                ha="center", va="center",
                fontsize=9, color=color, fontweight="bold" if i == j else "normal",
            )

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    ax.set_title("Confusion Matrix — ANN Vision Prep", fontsize=12, fontweight="bold")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Confusion matrix disimpan: {save_path}")

    plt.show(block=False)


# =============================================================================
# 6. SIMPAN LAPORAN & EXPORT DATA METRIK GUI
# =============================================================================

def save_evaluation_report(
    result      : dict,
    history     : dict,
    model       : NeuralNetwork,
    args,
    output_dir  : str,
    class_names : list[str],
):
    """
    Simpan laporan evaluasi sebagai file .txt dan split_info sebagai .json.
    Menambahkan export JSON otomatis berisi metrik agregat global untuk GUI.
    """
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "evaluation_report.txt")
    json_path   = os.path.join(output_dir, "evaluation.json")

    # ── A. PEMBUATAN LAPORAN TEKS (.txt) ──────────────────────────────────────
    lines = []
    lines.append("=" * 60)
    lines.append("ANN EVALUATION REPORT — Vision Prep Fase 5")
    lines.append("=" * 60)
    lines.append(f"Dataset folder  : {args.dataset}")
    lines.append(f"Epochs          : {args.epochs}")
    lines.append(f"Batch size      : {args.batch}")
    lines.append(f"Learning rate   : {args.lr}")
    lines.append(f"LR decay        : {args.lr_decay} (BUG #3 fix)")
    lines.append(f"Momentum        : {args.momentum}")
    lines.append(f"L2 lambda       : {args.l2}")
    lines.append(f"Activation      : {args.activation}")
    lines.append(f"Hidden layers   : {args.hidden}")
    lines.append("")
    lines.append(model.summary())
    lines.append("")
    lines.append("-" * 60)
    lines.append("HASIL TEST SET:")
    lines.append(f"  Loss            : {result['loss']:.6f}")
    lines.append(f"  Accuracy        : {result['accuracy']*100:.2f}%")
    lines.append("")
    lines.append("PER-CLASS METRICS:")
    lines.append(f"  {'Kelas':<20} {'Precision':>9} {'Recall':>8} {'F1':>8} {'Support':>8}")
    lines.append("  " + "-" * 58)
    
    total_support = 0
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0

    for m in result["per_class"]:
        lines.append(
            f"  {m['class']:<20} {m['precision']:>9.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} {m['support']:>8}"
        )
        # Kalkulasi manual weighted metrics untuk akurasi export JSON
        sup = m['support']
        total_support += sup
        weighted_precision += m['precision'] * sup
        weighted_recall += m['recall'] * sup
        weighted_f1 += m['f1'] * sup

    # Normalisasi jika total support valid
    if total_support > 0:
        avg_precision = weighted_precision / total_support
        avg_recall = weighted_recall / total_support
        avg_f1 = weighted_f1 / total_support
    else:
        avg_precision = avg_recall = avg_f1 = 0.0

    lines.append("")
    lines.append("-" * 60)
    lines.append("TRAINING SUMMARY (epoch terakhir):")

    if history["train_loss"]:
        lines.append(f"  Final Train Loss : {history['train_loss'][-1]:.6f}")
        lines.append(f"  Final Val Loss   : {history['val_loss'][-1]:.6f}")
        lines.append(f"  Final Train Acc  : {history['train_acc'][-1]*100:.2f}%")
        lines.append(f"  Final Val Acc    : {history['val_acc'][-1]*100:.2f}%")

    lines.append("")
    lines.append("CONFUSION MATRIX (baris=true, kolom=pred):")
    cm = result["confusion_matrix"]
    header = "       " + "  ".join(f"{n[:6]:>6}" for n in class_names)
    lines.append(header)
    for i, row in enumerate(cm):
        row_str = f"{class_names[i][:6]:>6} " + "  ".join(f"{v:>6}" for v in row)
        lines.append(row_str)

    lines.append("=" * 60)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Laporan teks disimpan: {report_path}")

    # ── B. EXPORT JSON UNTUK DITAMPILKAN DI GUI (.json) ─────────────────────
    evaluation = {
        "accuracy": float(result["accuracy"]),
        "precision": float(avg_precision),
        "recall": float(avg_recall),
        "f1": float(avg_f1)
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=4)
    print(f"  Metrik JSON GUI disimpan: {json_path}")


# =============================================================================
# 7. ARGUMENT PARSER
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fase 5 — Training ANN murni NumPy untuk Vision Prep",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", type=str, default="5_randomized",
        help="Path ke folder 5_randomized/ (output Tahap 5 preprocessing)"
    )
    parser.add_argument(
        "--hidden", type=int, nargs="+", default=[128, 64],
        help="Ukuran hidden layer(s). Contoh: --hidden 128 64  → 2 hidden layer"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Jumlah epoch training"
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help=(
            "Learning rate. "
            "BUG #3 FIX: Default diubah 0.01 -> 0.001. "
            "Rekomendasi: 0.001 (stabil) atau 0.0005 (dataset sangat kecil)."
        )
    )
    parser.add_argument(
        "--batch", type=int, default=32,
        help="Ukuran mini-batch"
    )
    parser.add_argument(
        "--momentum", type=float, default=0.9,
        help="Koefisien momentum untuk SGD"
    )
    parser.add_argument(
        "--l2", type=float, default=1e-4,
        help="Koefisien regularisasi L2 (weight decay)"
    )
    parser.add_argument(
        "--activation", type=str, default="relu",
        choices=["relu", "sigmoid"],
        help="Fungsi aktivasi hidden layer"
    )
    parser.add_argument(
        "--save", type=str, default="output/model.npy",
        help="Path untuk menyimpan model hasil training"
    )
    parser.add_argument(
        "--output", type=str, default="output",
        help="Folder untuk menyimpan plot, laporan evaluasi, dan berkas metrik JSON"
    )
    parser.add_argument(
        "--lr-decay", type=float, default=0.001,
        help=(
            "BUG #3 FIX: Learning rate decay per epoch. "
            "LR aktual = lr / (1 + lr_decay * epoch)."
        )
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Nonaktifkan tampilan plot (berguna di server headless)"
    )
    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("  FASE 5 — ANN TRAINING | Vision Prep Image Preprocessing Tool")
    print("  Implementasi: Feedforward Neural Network murni NumPy")
    print("=" * 70)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    data = load_dataset(args.dataset)

    # ── 2. Bangun model ───────────────────────────────────────────────────────
    model = build_model(
        n_features   = data["n_features"],
        n_classes    = data["n_classes"],
        hidden_sizes = args.hidden,
        activation   = args.activation,
        lr           = args.lr,
        momentum     = args.momentum,
        l2_lambda    = args.l2,
    )

    # ── 3. Training ───────────────────────────────────────────────────────────
    history = train_model(model, data, epochs=args.epochs, batch_size=args.batch, lr_decay=args.lr_decay)

    # ── 4. Evaluasi ───────────────────────────────────────────────────────────
    result = evaluate_model(model, data)

    # ── 5. Simpan model ───────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    model.save(args.save)
    print(f"\n[5] Model disimpan: {args.save}")

    # ── 6. Simpan laporan (Mencakup pembuatan file txt & json metrik) ─────────
    save_evaluation_report(
        result      = result,
        history     = history,
        model       = model,
        args        = args,
        output_dir  = args.output,
        class_names = data["class_names"],
    )

    # ── 7. Visualisasi ────────────────────────────────────────────────────────
    if not args.no_plot:
        print("\n[6] Menampilkan visualisasi ...")

        curves_path = os.path.join(args.output, "training_curves.png")
        cm_path     = os.path.join(args.output, "confusion_matrix.png")

        os.makedirs(args.output, exist_ok=True)

        plot_training_curves(history, save_path=curves_path)
        plot_confusion_matrix(
            result["confusion_matrix"],
            data["class_names"],
            save_path=cm_path,
        )

        print("\nTutup semua window plot untuk keluar.")
        plt.show(block=True)

    print("\n" + "=" * 70)
    print("  FASE 5 SELESAI ✓")
    print(f"  Test Accuracy: {result['accuracy']*100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()