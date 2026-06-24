"""
ann/layers.py
=============
Implementasi Layer Dense (Fully Connected) murni NumPy.

Dasar Matematika
----------------
Sebuah layer dense dengan n_in input dan n_out output mendefinisikan
transformasi affine diikuti fungsi aktivasi:

    z = X @ W + b          ← linear transform (pre-activation)
    a = f(z)               ← aktivasi non-linear

Di mana:
    X : (batch_size, n_in)    — input batch
    W : (n_in, n_out)         — weight matrix
    b : (1, n_out)            — bias vector (broadcast ke batch)
    z : (batch_size, n_out)   — pre-activation
    a : (batch_size, n_out)   — output (post-activation)

Inisialisasi Weight
-------------------
Inisialisasi yang baik kritis untuk konvergensi. Dua metode diimplementasikan:

1. **He Initialization** (default untuk ReLU)
   Diusulkan oleh He et al. (2015) untuk jaringan dengan ReLU:
       W ~ N(0, sqrt(2 / n_in))
   Menjaga varians sinyal saat forward pass dan gradien saat backward pass.

2. **Xavier/Glorot Initialization** (default untuk Sigmoid/Tanh)
   Diusulkan oleh Glorot & Bengio (2010):
       W ~ U(-sqrt(6 / (n_in + n_out)), +sqrt(6 / (n_in + n_out)))
   Menjaga varians di kedua arah.

Backward Pass (Backpropagation)
--------------------------------
Diberikan gradien dari layer berikutnya (dL/da), backward pass menghitung:

    dL/dz = dL/da ⊙ f'(z)          ← chain rule melalui aktivasi
    dL/dW = X^T @ dL/dz             ← gradien terhadap weight
    dL/db = sum(dL/dz, axis=0)      ← gradien terhadap bias
    dL/dX = dL/dz @ W^T             ← gradien yang diteruskan ke layer sebelumnya

Gradient Clipping
-----------------
Untuk mencegah exploding gradients, gradien di-clip ke range [-clip, +clip]
sebelum diakumulasi ke buffer update.
"""

import numpy as np
from .activations import get_activation


class DenseLayer:
    """
    Fully-connected (dense) layer dengan aktivasi yang bisa dipilih.

    Parameters
    ----------
    n_in         : int    — jumlah neuron input
    n_out        : int    — jumlah neuron output (unit layer ini)
    activation   : str    — nama fungsi aktivasi: 'relu', 'sigmoid', 'softmax', 'linear'
    init_method  : str    — metode inisialisasi: 'he', 'xavier', 'random'
    seed         : int | None
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        activation: str = "relu",
        init_method: str = "he",
        seed: int | None = None,
    ):
        self.n_in       = n_in
        self.n_out      = n_out
        self.activation = activation

        rng = np.random.default_rng(seed)

        # ── Inisialisasi Weight & Bias ────────────────────────────────────────
        if init_method == "he":
            # He initialization: baik untuk ReLU (preserves variance)
            std = np.sqrt(2.0 / n_in)
            self.W = rng.normal(0.0, std, size=(n_in, n_out)).astype(np.float64)
        elif init_method == "xavier":
            # Xavier/Glorot uniform initialization: baik untuk sigmoid/tanh
            limit = np.sqrt(6.0 / (n_in + n_out))
            self.W = rng.uniform(-limit, limit, size=(n_in, n_out)).astype(np.float64)
        else:
            # Random kecil (fallback)
            self.W = rng.normal(0.0, 0.01, size=(n_in, n_out)).astype(np.float64)

        # Bias diinisialisasi nol (standar)
        self.b = np.zeros((1, n_out), dtype=np.float64)

        # ── Aktivasi function & turunannya ───────────────────────────────────
        self._act_fn, self._act_grad = get_activation(activation)

        # ── Cache untuk backward pass ─────────────────────────────────────────
        self._X_cache = None   # input batch (digunakan oleh backward)
        self._z_cache = None   # pre-activation output

        # ── Akumulator gradien (untuk minibatch) ─────────────────────────────
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    # ── Forward Pass ──────────────────────────────────────────────────────────

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Hitung output layer: a = f(X @ W + b).

        Parameters
        ----------
        X        : np.ndarray  shape (batch_size, n_in)
        training : bool        — True saat training (aktifkan cache)

        Returns
        -------
        np.ndarray  shape (batch_size, n_out)
        """
        if X.shape[1] != self.n_in:
            raise ValueError(
                f"Layer menerima {X.shape[1]} fitur, tapi dikonfigurasi untuk {self.n_in}"
            )

        z = X @ self.W + self.b    # (batch_size, n_out)
        a = self._act_fn(z)        # aktivasi element-wise (atau softmax row-wise)

        if training:
            self._X_cache = X.copy()
            self._z_cache = z.copy()

        return a

    # ── Backward Pass ─────────────────────────────────────────────────────────

    def backward(
        self,
        dL_da: np.ndarray,
        clip_value: float = 5.0,
    ) -> np.ndarray:
        """
        Backpropagation melalui layer ini.

        Parameters
        ----------
        dL_da      : np.ndarray  shape (batch_size, n_out)
                     Gradien loss terhadap output layer ini.
        clip_value : float       Gradient clipping threshold.

        Returns
        -------
        dL_dX : np.ndarray  shape (batch_size, n_in)
                Gradien loss terhadap input layer ini (diteruskan ke layer sebelumnya).

        Side effects
        ------------
        Mengakumulasi self.dW dan self.db untuk update optimizer.
        """
        if self._X_cache is None or self._z_cache is None:
            raise RuntimeError("Panggil forward(training=True) sebelum backward().")

        batch_size = self._X_cache.shape[0]

        # ── Chain rule melalui fungsi aktivasi ───────────────────────────────
        # Untuk softmax, turunannya digabung langsung dengan cross-entropy loss
        # sehingga gradient-nya sudah dihitung di loss function (simplifikasi umum).
        # Untuk aktivasi lain, gunakan hadamard product.
        if self.activation == "softmax":
            # Asumsi: dL_da sudah merupakan (softmax - one_hot) dari cross_entropy_loss
            dL_dz = dL_da
        else:
            dL_dz = dL_da * self._act_grad(self._z_cache)   # ⊙ hadamard

        # ── Gradien terhadap W dan b ─────────────────────────────────────────
        dW = self._X_cache.T @ dL_dz           # (n_in, n_out)
        db = dL_dz.sum(axis=0, keepdims=True)  # (1, n_out)

        # Normalisasi per batch agar gradien tidak bergantung ukuran batch
        dW /= batch_size
        db /= batch_size

        # ── Gradient clipping (mencegah exploding gradients) ─────────────────
        dW = np.clip(dW, -clip_value, clip_value)
        db = np.clip(db, -clip_value, clip_value)

        # ── Akumulasi ─────────────────────────────────────────────────────────
        self.dW += dW
        self.db += db

        # ── Gradien yang diteruskan ke layer sebelumnya ───────────────────────
        dL_dX = dL_dz @ self.W.T              # (batch_size, n_in)

        return dL_dX

    def zero_grad(self):
        """Reset akumulator gradien ke nol (panggil sebelum setiap batch)."""
        self.dW[:] = 0.0
        self.db[:] = 0.0

    def get_params(self) -> dict:
        """Kembalikan parameter layer untuk serialisasi / checkpoint."""
        return {
            "W"          : self.W.copy(),
            "b"          : self.b.copy(),
            "n_in"       : self.n_in,
            "n_out"      : self.n_out,
            "activation" : self.activation,
        }

    def set_params(self, params: dict):
        """Muat parameter dari checkpoint (misalnya model tersimpan)."""
        self.W = params["W"].copy()
        self.b = params["b"].copy()

    def __repr__(self):
        return (f"DenseLayer(n_in={self.n_in}, n_out={self.n_out}, "
                f"activation='{self.activation}')")
