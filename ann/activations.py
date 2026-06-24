"""
ann/activations.py
==================
Fungsi aktivasi dan turunannya — implementasi numerically stable murni NumPy.

Dasar Matematika & Numerik
---------------------------

1. **Sigmoid**  σ(z) = 1 / (1 + e^{-z})
   - Output range: (0, 1)  → cocok untuk output probabilitas biner
   - Turunan: σ'(z) = σ(z) · (1 − σ(z))
   - Masalah: vanishing gradient untuk |z| besar; pakai ReLU di hidden layer.
   - Numerically stable version: hindari overflow di e^{-z} untuk z negatif besar.

2. **ReLU** (Rectified Linear Unit)  f(z) = max(0, z)
   - Output range: [0, ∞)
   - Turunan: f'(z) = 1 jika z > 0, else 0
   - Keunggulan: tidak ada vanishing gradient untuk z > 0; komputasi cepat.
   - Kelemahan: "dying ReLU" — neuron yang selalu negatif tidak pernah update.

3. **Softmax**  σ(z)_k = e^{z_k} / Σ_j e^{z_j}
   - Output range: (0, 1), total = 1 → distribusi probabilitas multi-kelas.
   - Numerically stable: kurangi max(z) sebelum exp untuk cegah overflow.
     σ(z)_k = e^{z_k - max(z)} / Σ_j e^{z_j - max(z)}
   - Turunan: Jacobian matriks (n_out × n_out), namun dalam praktik
     digabung langsung dengan cross-entropy loss → gradien = softmax - y_onehot.
     Ini diimplementasikan di losses.py.

4. **Linear** (Identity)  f(z) = z
   - Digunakan di output layer untuk regresi.
   - Turunan: f'(z) = 1 (secara element-wise)
"""

import numpy as np


# ── Sigmoid ───────────────────────────────────────────────────────────────────

def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid numerically stable.
    Untuk z >= 0: σ(z) = 1 / (1 + e^{-z})
    Untuk z < 0 : σ(z) = e^z / (1 + e^z)  ← hindari overflow e^{-z} besar
    Nilai di-clip ke (ε, 1-ε) agar selalu ketat dalam (0, 1).
    """
    _EPS = 1e-7
    pos = z >= 0
    result = np.empty_like(z, dtype=np.float64)
    # Hitung secara terpisah untuk setiap cabang — hindari warning overflow
    z_pos = z[pos]
    z_neg = z[~pos]
    result[pos]  = 1.0 / (1.0 + np.exp(-z_pos))
    exp_neg      = np.exp(z_neg)
    result[~pos] = exp_neg / (1.0 + exp_neg)
    return np.clip(result, _EPS, 1.0 - _EPS)


def sigmoid_grad(z: np.ndarray) -> np.ndarray:
    """Turunan sigmoid: σ'(z) = σ(z) · (1 - σ(z))."""
    s = sigmoid(z)
    return s * (1.0 - s)


# ── ReLU ──────────────────────────────────────────────────────────────────────

def relu(z: np.ndarray) -> np.ndarray:
    """ReLU: f(z) = max(0, z)."""
    return np.maximum(0.0, z)


def relu_grad(z: np.ndarray) -> np.ndarray:
    """
    Turunan ReLU: 1 jika z > 0, 0 jika z <= 0.
    (Subgradient di z=0 didefinisikan sebagai 0 sesuai konvensi umum.)
    """
    return (z > 0).astype(np.float64)


# ── Softmax ───────────────────────────────────────────────────────────────────

def softmax(z: np.ndarray) -> np.ndarray:
    """
    Softmax row-wise, numerically stable.
    Untuk batch input (batch_size, n_out).
    """
    # Kurangi max per baris untuk numerical stability (log-sum-exp trick)
    z_shifted = z - z.max(axis=1, keepdims=True)
    exp_z     = np.exp(z_shifted)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def softmax_grad(z: np.ndarray) -> np.ndarray:
    """
    Placeholder — turunan softmax sesungguhnya adalah Jacobian matriks.
    Dalam praktik, gradien softmax + cross-entropy dihitung langsung di
    losses.py (softmax_output - y_onehot), sehingga fungsi ini tidak
    dipanggil oleh DenseLayer.backward() saat activation='softmax'.
    """
    # Ini tidak dipanggil saat digunakan dengan cross-entropy loss
    return np.ones_like(z)


# ── Linear ────────────────────────────────────────────────────────────────────

def linear(z: np.ndarray) -> np.ndarray:
    """Identity activation untuk output layer regresi."""
    return z.copy()


def linear_grad(z: np.ndarray) -> np.ndarray:
    """Turunan identity = 1 (scalar broadcast)."""
    return np.ones_like(z)


# ── Registry ──────────────────────────────────────────────────────────────────

_ACTIVATION_MAP = {
    "sigmoid" : (sigmoid,  sigmoid_grad),
    "relu"    : (relu,     relu_grad),
    "softmax" : (softmax,  softmax_grad),
    "linear"  : (linear,   linear_grad),
}


def get_activation(name: str):
    """
    Kembalikan tuple (fn, grad_fn) untuk nama aktivasi yang diberikan.

    Parameters
    ----------
    name : str  — 'relu', 'sigmoid', 'softmax', 'linear'

    Returns
    -------
    (fn, grad_fn) — keduanya callable(np.ndarray) -> np.ndarray
    """
    name = name.lower()
    if name not in _ACTIVATION_MAP:
        raise ValueError(
            f"Aktivasi '{name}' tidak dikenal. Pilihan: {list(_ACTIVATION_MAP.keys())}"
        )
    return _ACTIVATION_MAP[name]


def list_activations() -> list[str]:
    """Kembalikan daftar nama aktivasi yang tersedia."""
    return list(_ACTIVATION_MAP.keys())
