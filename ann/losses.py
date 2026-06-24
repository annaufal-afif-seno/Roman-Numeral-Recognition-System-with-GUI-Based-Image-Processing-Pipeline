"""
ann/losses.py
=============
Fungsi loss dan gradiennya — implementasi numerically stable murni NumPy.

Dasar Matematika
----------------

1. **Categorical Cross-Entropy Loss** (digunakan dengan Softmax output)

   L = - (1/N) Σ_i Σ_k y_ik · log(ŷ_ik)

   Di mana:
       N   = jumlah sampel dalam batch
       K   = jumlah kelas
       y   = one-hot encoded ground truth  (N, K), nilai 0 atau 1
       ŷ   = output softmax (probabilitas)  (N, K), nilai (0, 1)

   Numerically stable: tambahkan epsilon kecil sebelum log
   untuk mencegah log(0) = -∞.

   **Gradien gabungan Softmax + Cross-Entropy:**
   Secara matematis terbukti bahwa:

       ∂L/∂z_k = (1/N)(ŷ_k - y_k)

   Ini adalah penyederhanaan elegantnya: gradien = selisih prediksi - label.
   Diimplementasikan langsung di `cross_entropy_loss()` untuk efisiensi.

2. **Mean Squared Error** (MSE) — alternatif untuk output binary/regresi

   L = (1/N) · (1/D) · Σ_i Σ_j (ŷ_ij - y_ij)²

   Gradien: ∂L/∂ŷ = (2/N·D) · (ŷ - y)

   Catatan: MSE lebih lambat konvergen dibanding cross-entropy untuk
   klasifikasi, karena gradiennya kecil saat output mendekati 0 atau 1
   (saturasi sigmoid).
"""

import numpy as np

_EPS = 1e-12   # epsilon kecil untuk numerical stability di log


def cross_entropy_loss(
    y_pred: np.ndarray,
    y_true_onehot: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Categorical cross-entropy loss + gradien gabungan softmax.

    Parameters
    ----------
    y_pred         : np.ndarray  shape (N, K)  — output softmax (prediksi probabilitas)
    y_true_onehot  : np.ndarray  shape (N, K)  — label one-hot encoded

    Returns
    -------
    loss : float        — nilai loss rata-rata per sampel
    grad : np.ndarray   shape (N, K) — gradien dL/dz (langsung ke pre-activation softmax)
    """
    N = y_pred.shape[0]

    # ── Loss ──────────────────────────────────────────────────────────────────
    # Clip untuk numerical stability (hindari log(0))
    y_clipped = np.clip(y_pred, _EPS, 1.0 - _EPS)
    loss = -np.sum(y_true_onehot * np.log(y_clipped)) / N

    # ── Gradien gabungan softmax + cross-entropy ─────────────────────────────
    # ∂L/∂z = (1/N)(ŷ - y)   — terbukti dari substitusi Jacobian softmax
    grad = (y_pred - y_true_onehot) / N

    return float(loss), grad


def mse_loss(
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Mean Squared Error loss.

    Parameters
    ----------
    y_pred : np.ndarray  shape (N, D)  — prediksi (output layer linear/sigmoid)
    y_true : np.ndarray  shape (N, D)  — target (bisa one-hot atau float)

    Returns
    -------
    loss : float
    grad : np.ndarray  shape (N, D)
    """
    N, D  = y_pred.shape
    diff  = y_pred - y_true
    loss  = float(np.mean(diff ** 2))
    grad  = (2.0 / (N * D)) * diff
    return loss, grad


def one_hot_encode(y: np.ndarray, n_classes: int) -> np.ndarray:
    """
    Konversi vektor label integer ke matriks one-hot.

    Parameters
    ----------
    y         : np.ndarray  shape (N,)   — label integer [0, n_classes)
    n_classes : int

    Returns
    -------
    np.ndarray  shape (N, n_classes)  dtype float64
    """
    N = y.shape[0]
    one_hot = np.zeros((N, n_classes), dtype=np.float64)
    one_hot[np.arange(N), y.astype(int)] = 1.0
    return one_hot
