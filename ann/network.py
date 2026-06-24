"""
ann/network.py
==============
Kelas NeuralNetwork — orkestrasi layer, optimizer, dan training loop.

Arsitektur ANN yang Diimplementasikan
--------------------------------------
Feedforward Neural Network (FNN) / Multi-Layer Perceptron (MLP):

    Input Layer  →  Hidden Layer 1  →  [Hidden Layer 2]  →  Output Layer
        (D)            (H₁, ReLU)         (H₂, ReLU)         (K, Softmax)

Di mana:
    D = jumlah fitur (dimensi gambar yang di-flatten, misal 32×32 = 1024)
    H₁, H₂ = jumlah neuron di hidden layer (dikonfigurasi user)
    K = jumlah kelas

Optimizer: Stochastic Gradient Descent (SGD) + Momentum
---------------------------------------------------------
Update rule dengan momentum:

    v_t = β · v_{t-1} + (1 - β) · ∇L         ← velocity update
    W   = W - lr · v_t                         ← weight update

Di mana:
    lr  = learning rate (step size)
    β   = momentum coefficient (biasanya 0.9)
    v   = velocity (exponential moving average of gradients)

Momentum membantu:
    1. Mempercepat konvergensi di dimensi yang konsisten arahnya
    2. Mengurangi osilasi di dimensi yang sering berubah arah gradien

Opsi tambahan: L2 Regularization (Weight Decay)
-------------------------------------------------
Tambahkan penalti ke loss: L_reg = L + (λ/2) · Σ ||W||²
Gradien tambahan: ∂L_reg/∂W = ∂L/∂W + λ·W

Efek: weight kecil yang tidak berguna akan "mati" (shrink ke nol),
mencegah overfitting.

Mini-Batch Gradient Descent
-----------------------------
Dibanding full-batch GD (lambat) dan SGD murni (sangat noise),
mini-batch (batch_size = 32–256) memberikan keseimbangan optimal:
- Estimasi gradien lebih akurat dari satu sampel
- Update lebih sering dari full-batch
- Paralelisasi mudah di NumPy (operasi matriks)
"""

import numpy as np
from .layers  import DenseLayer
from .losses  import cross_entropy_loss, mse_loss, one_hot_encode
from .metrics import accuracy, confusion_matrix_np


class NeuralNetwork:
    """
    Feedforward Neural Network multi-layer murni NumPy.

    Parameters
    ----------
    layer_sizes   : list[int]   — [D, H1, H2, ..., K] ukuran tiap layer
                                   D = input dim, K = jumlah kelas output
    hidden_act    : str         — aktivasi hidden layer: 'relu' atau 'sigmoid'
    loss_fn       : str         — 'cross_entropy' atau 'mse'
    lr            : float       — learning rate
    momentum      : float       — koefisien momentum (0 = SGD biasa)
    l2_lambda     : float       — koefisien regularisasi L2 (0 = tanpa reg.)
    seed          : int | None  — seed untuk reproduktibilitas

    Contoh
    ------
    >>> model = NeuralNetwork(
    ...     layer_sizes=[1024, 128, 64, 3],  # 3 kelas, 2 hidden layer
    ...     hidden_act='relu',
    ...     lr=0.01,
    ...     momentum=0.9,
    ... )
    >>> history = model.fit(X_train, y_train, X_val, y_val, epochs=50)
    """

    def __init__(
        self,
        layer_sizes : list[int],
        hidden_act  : str   = "relu",
        loss_fn     : str   = "cross_entropy",
        lr          : float = 0.01,
        momentum    : float = 0.9,
        l2_lambda   : float = 1e-4,
        seed        : int   = 42,
    ):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes harus memiliki minimal 2 elemen [input, output].")

        self.layer_sizes = layer_sizes
        self.hidden_act  = hidden_act
        self.loss_fn     = loss_fn
        self.lr          = lr
        self.momentum    = momentum
        self.l2_lambda   = l2_lambda

        # ── Bangun layer ─────────────────────────────────────────────────────
        self.layers: list[DenseLayer] = []
        n_layers = len(layer_sizes)

        init_method = "he" if hidden_act == "relu" else "xavier"

        for i in range(n_layers - 1):
            n_in  = layer_sizes[i]
            n_out = layer_sizes[i + 1]

            if i < n_layers - 2:
                # Hidden layer
                act = hidden_act
            else:
                # Output layer
                act = "softmax" if loss_fn == "cross_entropy" else "sigmoid"

            self.layers.append(DenseLayer(
                n_in        = n_in,
                n_out       = n_out,
                activation  = act,
                init_method = init_method if act != "softmax" else "xavier",
                seed        = seed + i,
            ))

        # ── Momentum velocity buffers ────────────────────────────────────────
        self._velocity_W = [np.zeros_like(l.W) for l in self.layers]
        self._velocity_b = [np.zeros_like(l.b) for l in self.layers]

        # ── History training ─────────────────────────────────────────────────
        self.history: dict = {
            "train_loss": [],
            "val_loss"  : [],
            "train_acc" : [],
            "val_acc"   : [],
        }

    # ── Forward Pass ──────────────────────────────────────────────────────────

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        """Propagasi X maju melalui semua layer."""
        out = X
        for layer in self.layers:
            out = layer.forward(out, training=training)
        return out   # (batch_size, n_classes) — output softmax

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train      : np.ndarray,
        y_train      : np.ndarray,
        X_val        : np.ndarray,
        y_val        : np.ndarray,
        epochs       : int   = 100,
        batch_size   : int   = 32,
        verbose      : bool  = True,
        log_callback = None,
        progress_callback = None,
        lr_decay     : float = 0.0,   # BUG #3 FIX: learning rate decay per epoch
    ) -> dict:
        """
        Training loop dengan mini-batch gradient descent + momentum.

        Parameters
        ----------
        X_train, y_train : data training  (y sebagai integer label)
        X_val,   y_val   : data validasi  (untuk early stopping / monitoring)
        epochs           : int   — jumlah epoch
        batch_size       : int   — ukuran mini-batch
        verbose          : bool  — print progress ke terminal
        log_callback     : callable(str) | None  — untuk GUI log panel
        progress_callback: callable(epoch, epochs) | None
        lr_decay         : float — BUG #3 FIX: faktor decay LR per epoch.
                           LR baru = LR_awal / (1 + lr_decay * epoch).
                           Contoh: lr_decay=0.01 → LR turun ~50% di epoch 100.
                           Set 0.0 untuk tanpa decay (default).

        Returns
        -------
        dict history — {'train_loss': [...], 'val_loss': [...], ...}
        """
        n_samples = X_train.shape[0]
        n_classes = self.layers[-1].n_out
        lr_init   = self.lr   # simpan LR awal untuk decay calculation

        # Encode label ke one-hot untuk loss computation
        y_train_oh = one_hot_encode(y_train, n_classes)

        rng = np.random.default_rng(seed=42)

        for epoch in range(1, epochs + 1):

            # ── BUG #3 FIX: Learning Rate Decay ─────────────────────────────
            # Turunkan LR secara bertahap agar training stabil di awal
            # tapi masih bisa fine-tune di akhir training.
            if lr_decay > 0.0:
                self.lr = lr_init / (1.0 + lr_decay * epoch)

            # ── Shuffle data di setiap epoch (mencegah bias urutan) ──────────
            perm = rng.permutation(n_samples)
            X_shuffled = X_train[perm]
            y_shuffled = y_train[perm]
            y_oh_shuffled = y_train_oh[perm]

            epoch_loss = 0.0
            n_batches  = 0

            # ── Mini-batch loop ───────────────────────────────────────────────
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)

                X_batch    = X_shuffled[start:end]
                y_batch    = y_shuffled[start:end]
                y_oh_batch = y_oh_shuffled[start:end]

                # Zero gradients
                for layer in self.layers:
                    layer.zero_grad()

                # Forward pass
                y_pred = self.forward(X_batch, training=True)

                # Compute loss + gradien awal
                if self.loss_fn == "cross_entropy":
                    batch_loss, grad = cross_entropy_loss(y_pred, y_oh_batch)
                else:
                    batch_loss, grad = mse_loss(y_pred, y_oh_batch)

                # Tambahkan L2 regularization ke loss (untuk monitoring)
                if self.l2_lambda > 0:
                    l2_term = sum(
                        float(np.sum(l.W ** 2)) for l in self.layers
                    )
                    batch_loss += 0.5 * self.l2_lambda * l2_term

                epoch_loss += batch_loss
                n_batches  += 1

                # ── Backward pass (backpropagation) ──────────────────────────
                delta = grad
                for layer in reversed(self.layers):
                    delta = layer.backward(delta)

                # ── Parameter update (SGD + Momentum + L2 reg) ───────────────
                self._update_params()

            # ── Epoch metrics ─────────────────────────────────────────────────
            avg_train_loss = epoch_loss / n_batches

            # Evaluasi pada seluruh train set (tanpa gradient)
            y_train_pred = self.forward(X_train, training=False)
            train_acc    = accuracy(y_train_pred, y_train)

            # Evaluasi pada validation set
            y_val_pred = self.forward(X_val, training=False)
            y_val_oh   = one_hot_encode(y_val, n_classes)

            if self.loss_fn == "cross_entropy":
                val_loss, _ = cross_entropy_loss(y_val_pred, y_val_oh)
            else:
                val_loss, _ = mse_loss(y_val_pred, y_val_oh)

            val_acc = accuracy(y_val_pred, y_val)

            # Simpan ke history
            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            # Log
            lr_info = f" | LR: {self.lr:.6f}" if lr_decay > 0.0 else ""
            msg = (
                f"Epoch [{epoch:>4}/{epochs}] "
                f"Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}%"
                f"{lr_info}"
            )
            if verbose:
                print(msg)
            if log_callback:
                log_callback(f"[ANN] {msg}")
            if progress_callback:
                progress_callback(epoch, epochs)

        # Restore LR ke nilai awal setelah training selesai
        self.lr = lr_init

        return self.history

    # ── Prediksi ──────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Kembalikan probabilitas per kelas (N, K)."""
        return self.forward(X, training=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Kembalikan prediksi kelas (N,) sebagai integer."""
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_names: list[str] | None = None,
    ) -> dict:
        """
        Evaluasi model di split yang diberikan.

        Returns
        -------
        dict {
            'loss': float, 'accuracy': float,
            'confusion_matrix': np.ndarray,
            'per_class': list[dict]
        }
        """
        from .metrics import per_class_metrics

        n_classes  = self.layers[-1].n_out
        y_pred     = self.predict_proba(X)
        y_oh       = one_hot_encode(y, n_classes)

        if self.loss_fn == "cross_entropy":
            loss, _ = cross_entropy_loss(y_pred, y_oh)
        else:
            loss, _ = mse_loss(y_pred, y_oh)

        acc = accuracy(y_pred, y)
        cm  = confusion_matrix_np(y_pred, y, n_classes)
        pc  = per_class_metrics(cm, class_names)

        return {
            "loss"            : round(loss, 6),
            "accuracy"        : round(acc,  6),
            "confusion_matrix": cm,
            "per_class"       : pc,
        }

    # ── Serialisasi ───────────────────────────────────────────────────────────

    def save(self, path: str):
        """
        Simpan semua parameter model ke file .npy.
        Menggunakan np.save dengan allow_pickle untuk menyimpan list-of-dict.
        """
        params = {
            "layer_sizes" : self.layer_sizes,
            "hidden_act"  : self.hidden_act,
            "loss_fn"     : self.loss_fn,
            "lr"          : self.lr,
            "momentum"    : self.momentum,
            "l2_lambda"   : self.l2_lambda,
            "layers"      : [l.get_params() for l in self.layers],
            "history"     : self.history,
        }
        np.save(path, params, allow_pickle=True)

    @classmethod
    def load(cls, path: str) -> "NeuralNetwork":
        """Muat model dari file .npy yang disimpan oleh save()."""
        params = np.load(path, allow_pickle=True).item()
        model  = cls(
            layer_sizes = params["layer_sizes"],
            hidden_act  = params["hidden_act"],
            loss_fn     = params["loss_fn"],
            lr          = params["lr"],
            momentum    = params["momentum"],
            l2_lambda   = params["l2_lambda"],
        )
        for layer, lp in zip(model.layers, params["layers"]):
            layer.set_params(lp)
        model.history = params.get("history", model.history)
        return model

    # ── Internal ──────────────────────────────────────────────────────────────

    def _update_params(self):
        """SGD + Momentum + L2 regularization update."""
        for i, layer in enumerate(self.layers):
            # Tambahkan L2 gradient ke gradien weight
            if self.l2_lambda > 0:
                layer.dW += self.l2_lambda * layer.W

            # Momentum velocity update
            self._velocity_W[i] = (
                self.momentum * self._velocity_W[i] + (1 - self.momentum) * layer.dW
            )
            self._velocity_b[i] = (
                self.momentum * self._velocity_b[i] + (1 - self.momentum) * layer.db
            )

            # Parameter update
            layer.W -= self.lr * self._velocity_W[i]
            layer.b -= self.lr * self._velocity_b[i]

    def summary(self) -> str:
        """Ringkasan arsitektur model."""
        lines = ["=" * 55, "NeuralNetwork Architecture", "=" * 55]
        total_params = 0
        for i, layer in enumerate(self.layers):
            n_params  = layer.W.size + layer.b.size
            total_params += n_params
            lines.append(
                f"Layer {i+1}: Dense({layer.n_in} → {layer.n_out}) "
                f"| act={layer.activation} | params={n_params:,}"
            )
        lines.append("-" * 55)
        lines.append(f"Total parameters: {total_params:,}")
        lines.append(f"Loss function   : {self.loss_fn}")
        lines.append(f"Learning rate   : {self.lr}")
        lines.append(f"Momentum        : {self.momentum}")
        lines.append(f"L2 lambda       : {self.l2_lambda}")
        lines.append("=" * 55)
        return "\n".join(lines)
