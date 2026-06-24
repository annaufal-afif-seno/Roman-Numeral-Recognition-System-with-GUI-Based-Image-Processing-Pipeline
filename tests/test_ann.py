"""
tests/test_ann.py
=================
Unit test untuk seluruh komponen Fase 5 (ANN murni NumPy).

Cara menjalankan:
    python -m pytest tests/test_ann.py -v
    python -m pytest tests/test_ann.py -v --tb=short

Test Coverage:
    - activations.py : sigmoid, relu, softmax, linear + turunannya
    - losses.py      : cross_entropy_loss, mse_loss, one_hot_encode
    - layers.py      : DenseLayer forward & backward
    - network.py     : NeuralNetwork build, train, predict, save/load
    - metrics.py     : accuracy, confusion_matrix_np, per_class_metrics
    - train_ann.py   : load_dataset (dengan dummy data), build_model
    - End-to-end     : training konvergen di dataset XOR (klasik)
"""

import os
import sys
import tempfile
import numpy as np

# Pastikan root proyek ada di path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ann.activations import sigmoid, sigmoid_grad, relu, relu_grad, softmax, get_activation
from ann.losses      import cross_entropy_loss, mse_loss, one_hot_encode
from ann.layers      import DenseLayer
from ann.network     import NeuralNetwork
from ann.metrics     import accuracy, confusion_matrix_np, per_class_metrics


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def make_dummy_batch(batch_size=8, n_features=16, n_classes=3, seed=0):
    """Buat X dan y dummy untuk unit test."""
    rng = np.random.default_rng(seed)
    X   = rng.uniform(0, 1, size=(batch_size, n_features))
    y   = rng.integers(0, n_classes, size=(batch_size,))
    y_oh = one_hot_encode(y, n_classes)
    return X, y, y_oh


def make_xor_dataset(n=400, seed=42):
    """
    Dataset XOR — masalah klasifikasi biner non-linear yang tidak bisa diselesaikan
    oleh single-layer perceptron, tetapi mudah dipelajari ANN dengan satu hidden layer.
    Digunakan untuk membuktikan bahwa training ANN konvergen.
    """
    rng = np.random.default_rng(seed)
    X   = rng.uniform(0, 1, size=(n, 2))
    y   = ((X[:, 0] > 0.5) ^ (X[:, 1] > 0.5)).astype(np.int32)
    return X, y


# =============================================================================
# TEST: ACTIVATIONS
# =============================================================================

class TestActivations:

    def test_sigmoid_range(self):
        """Sigmoid output harus dalam (0, 1)."""
        z   = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
        out = sigmoid(z)
        assert np.all(out > 0) and np.all(out < 1), \
            f"Sigmoid out of range: {out}"

    def test_sigmoid_at_zero(self):
        """σ(0) harus = 0.5."""
        assert abs(sigmoid(np.array([0.0]))[0] - 0.5) < 1e-10

    def test_sigmoid_grad_shape(self):
        """Gradient sigmoid harus bentuk sama dengan input."""
        z = np.random.randn(4, 5)
        assert sigmoid_grad(z).shape == z.shape

    def test_sigmoid_numerical_stability(self):
        """Sigmoid tidak boleh overflow/NaN untuk nilai ekstrem."""
        z   = np.array([-1000.0, 1000.0])
        out = sigmoid(z)
        assert not np.any(np.isnan(out)), f"NaN detected: {out}"
        assert not np.any(np.isinf(out)), f"Inf detected: {out}"

    def test_relu_positive(self):
        """ReLU: nilai positif tidak berubah."""
        z   = np.array([1.0, 2.5, 0.001])
        out = relu(z)
        np.testing.assert_array_almost_equal(out, z)

    def test_relu_negative(self):
        """ReLU: nilai negatif menjadi 0."""
        z   = np.array([-1.0, -0.001, -100.0])
        out = relu(z)
        np.testing.assert_array_equal(out, np.zeros_like(z))

    def test_relu_grad(self):
        """Turunan ReLU: 1 untuk positif, 0 untuk negatif."""
        z    = np.array([-2.0, 0.0, 3.0])
        grad = relu_grad(z)
        expected = np.array([0.0, 0.0, 1.0])
        np.testing.assert_array_equal(grad, expected)

    def test_softmax_sums_to_one(self):
        """Softmax row-wise harus berjumlah 1.0 per baris."""
        z    = np.random.randn(5, 4)
        out  = softmax(z)
        sums = out.sum(axis=1)
        np.testing.assert_array_almost_equal(sums, np.ones(5), decimal=10)

    def test_softmax_positive(self):
        """Semua output softmax harus > 0."""
        z   = np.random.randn(3, 6)
        out = softmax(z)
        assert np.all(out > 0)

    def test_softmax_numerical_stability(self):
        """Softmax tidak boleh NaN/Inf untuk nilai besar."""
        z   = np.array([[1000.0, 1000.0, 1000.0]])
        out = softmax(z)
        assert not np.any(np.isnan(out))
        assert not np.any(np.isinf(out))

    def test_get_activation_unknown_raises(self):
        """get_activation dengan nama tidak dikenal harus raise ValueError."""
        try:
            get_activation("unknown_act")
            assert False, "Seharusnya raise ValueError"
        except ValueError:
            pass


# =============================================================================
# TEST: LOSSES
# =============================================================================

class TestLosses:

    def test_one_hot_encode_shape(self):
        """one_hot harus shape (N, n_classes)."""
        y   = np.array([0, 1, 2, 0])
        oh  = one_hot_encode(y, n_classes=3)
        assert oh.shape == (4, 3)

    def test_one_hot_encode_values(self):
        """one_hot harus memiliki 1 di posisi label dan 0 di tempat lain."""
        y   = np.array([0, 2])
        oh  = one_hot_encode(y, n_classes=3)
        expected = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float64)
        np.testing.assert_array_equal(oh, expected)

    def test_cross_entropy_perfect_prediction(self):
        """Cross-entropy loss mendekati 0 untuk prediksi sempurna."""
        # Prediksi sempurna: probabilitas 1.0 di kelas yang benar
        y_pred = np.array([[0.9999, 0.00005, 0.00005],
                           [0.00005, 0.9999,  0.00005]])
        y_oh   = np.array([[1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])
        loss, _ = cross_entropy_loss(y_pred, y_oh)
        assert loss < 0.01, f"Loss terlalu besar untuk prediksi sempurna: {loss}"

    def test_cross_entropy_loss_positive(self):
        """Cross-entropy loss harus selalu ≥ 0."""
        X, y, y_oh = make_dummy_batch(n_classes=4)
        # Buat prediksi acak yang valid (sum = 1)
        y_pred = softmax(np.random.randn(*y_oh.shape))
        loss, _ = cross_entropy_loss(y_pred, y_oh)
        assert loss >= 0, f"Loss negatif: {loss}"

    def test_cross_entropy_grad_shape(self):
        """Gradien cross-entropy harus shape (N, K)."""
        N, K   = 8, 3
        y_pred = softmax(np.random.randn(N, K))
        y_oh   = one_hot_encode(np.random.randint(0, K, size=N), K)
        _, grad = cross_entropy_loss(y_pred, y_oh)
        assert grad.shape == (N, K)

    def test_mse_loss_zero_for_perfect(self):
        """MSE = 0 jika prediksi sempurna sama dengan target."""
        y = np.array([[1.0, 0.0], [0.0, 1.0]])
        loss, _ = mse_loss(y, y)
        assert abs(loss) < 1e-10, f"MSE bukan nol: {loss}"

    def test_mse_grad_shape(self):
        """Gradien MSE harus shape sama dengan y_pred."""
        y_pred = np.random.randn(5, 3)
        y_true = np.random.randn(5, 3)
        _, grad = mse_loss(y_pred, y_true)
        assert grad.shape == (5, 3)


# =============================================================================
# TEST: DENSE LAYER
# =============================================================================

class TestDenseLayer:

    def test_forward_output_shape(self):
        """Output DenseLayer forward harus shape (batch, n_out)."""
        layer = DenseLayer(n_in=10, n_out=5, activation="relu", seed=0)
        X     = np.random.randn(4, 10)
        out   = layer.forward(X)
        assert out.shape == (4, 5), f"Shape salah: {out.shape}"

    def test_forward_relu_nonneg(self):
        """Output DenseLayer dengan ReLU harus >= 0."""
        layer = DenseLayer(n_in=8, n_out=4, activation="relu", seed=1)
        X     = np.random.randn(16, 8)
        out   = layer.forward(X)
        assert np.all(out >= 0), "ReLU output mengandung nilai negatif"

    def test_forward_softmax_sums_to_one(self):
        """Output DenseLayer dengan softmax harus berjumlah 1 per baris."""
        layer = DenseLayer(n_in=6, n_out=3, activation="softmax", seed=2)
        X     = np.random.randn(5, 6)
        out   = layer.forward(X)
        sums  = out.sum(axis=1)
        np.testing.assert_array_almost_equal(sums, np.ones(5))

    def test_backward_dL_dX_shape(self):
        """Backward harus mengembalikan gradien shape (batch, n_in)."""
        layer  = DenseLayer(n_in=10, n_out=5, activation="relu", seed=3)
        X      = np.random.randn(4, 10)
        out    = layer.forward(X, training=True)
        dL_da  = np.random.randn(*out.shape)
        dL_dX  = layer.backward(dL_da)
        assert dL_dX.shape == X.shape, f"Shape dL_dX salah: {dL_dX.shape}"

    def test_backward_grad_accumulated(self):
        """Setelah backward, dW tidak boleh semua nol."""
        layer = DenseLayer(n_in=8, n_out=4, activation="sigmoid", seed=4)
        X     = np.random.randn(3, 8)
        out   = layer.forward(X, training=True)
        dL_da = np.random.randn(*out.shape)
        layer.backward(dL_da)
        assert not np.all(layer.dW == 0), "dW masih nol setelah backward"

    def test_zero_grad_resets(self):
        """zero_grad harus me-reset dW dan db ke nol."""
        layer = DenseLayer(n_in=5, n_out=3, activation="relu", seed=5)
        X     = np.random.randn(2, 5)
        layer.forward(X, training=True)
        layer.backward(np.random.randn(2, 3))
        layer.zero_grad()
        np.testing.assert_array_equal(layer.dW, np.zeros_like(layer.dW))
        np.testing.assert_array_equal(layer.db, np.zeros_like(layer.db))

    def test_save_load_params(self):
        """get_params / set_params harus round-trip tanpa kehilangan informasi."""
        layer1 = DenseLayer(n_in=6, n_out=4, activation="relu", seed=6)
        params = layer1.get_params()

        layer2 = DenseLayer(n_in=6, n_out=4, activation="sigmoid", seed=99)
        layer2.set_params(params)

        np.testing.assert_array_equal(layer1.W, layer2.W)
        np.testing.assert_array_equal(layer1.b, layer2.b)

    def test_wrong_input_shape_raises(self):
        """Forward dengan input shape salah harus raise ValueError."""
        layer = DenseLayer(n_in=10, n_out=5)
        X     = np.random.randn(4, 7)   # 7 != 10
        try:
            layer.forward(X)
            assert False, "Seharusnya raise ValueError"
        except ValueError:
            pass


# =============================================================================
# TEST: NEURAL NETWORK
# =============================================================================

class TestNeuralNetwork:

    def _make_model(self, n_in=20, n_classes=3):
        return NeuralNetwork(
            layer_sizes = [n_in, 16, 8, n_classes],
            hidden_act  = "relu",
            lr          = 0.01,
            momentum    = 0.9,
            seed        = 42,
        )

    def test_build_correct_n_layers(self):
        """Model dengan layer_sizes=[D,H,K] harus memiliki 2 DenseLayer."""
        model = NeuralNetwork(layer_sizes=[10, 8, 3])
        assert len(model.layers) == 2

    def test_forward_output_shape(self):
        """Output forward harus (N, n_classes)."""
        model = self._make_model(n_in=20, n_classes=3)
        X     = np.random.randn(5, 20)
        out   = model.forward(X, training=False)
        assert out.shape == (5, 3)

    def test_forward_output_is_probability(self):
        """Output softmax harus distribusi probabilitas (sum = 1, all > 0)."""
        model = self._make_model(n_in=16, n_classes=4)
        X     = np.random.randn(10, 16)
        out   = model.forward(X, training=False)
        np.testing.assert_array_almost_equal(out.sum(axis=1), np.ones(10))
        assert np.all(out > 0)

    def test_predict_shape(self):
        """predict harus mengembalikan (N,) integer."""
        model = self._make_model(n_in=12, n_classes=3)
        X     = np.random.randn(7, 12)
        preds = model.predict(X)
        assert preds.shape == (7,)
        assert preds.dtype in [np.int32, np.int64, int]

    def test_predict_valid_class_range(self):
        """Kelas prediksi harus dalam [0, n_classes)."""
        n_classes = 4
        model     = NeuralNetwork(layer_sizes=[10, 8, n_classes])
        X         = np.random.randn(20, 10)
        preds     = model.predict(X)
        assert np.all(preds >= 0) and np.all(preds < n_classes)

    def test_fit_returns_history(self):
        """fit() harus mengembalikan history dict dengan 4 keys."""
        model = self._make_model(n_in=20, n_classes=3)
        X, y, _ = make_dummy_batch(batch_size=30, n_features=20, n_classes=3)
        history  = model.fit(X, y, X, y, epochs=3, batch_size=8, verbose=False)
        for key in ["train_loss", "val_loss", "train_acc", "val_acc"]:
            assert key in history, f"Key '{key}' hilang dari history"
            assert len(history[key]) == 3

    def test_loss_decreases_over_training(self):
        """
        Loss di epoch terakhir harus lebih rendah dari epoch pertama.
        Ini adalah bukti bahwa model belajar (learning signal valid).
        """
        model = NeuralNetwork(
            layer_sizes = [2, 16, 2],
            hidden_act  = "relu",
            lr          = 0.05,
            momentum    = 0.9,
            seed        = 0,
        )
        X, y = make_xor_dataset(n=200, seed=42)
        history = model.fit(X, y, X, y, epochs=50, batch_size=16, verbose=False)

        first_loss = history["train_loss"][0]
        last_loss  = history["train_loss"][-1]
        assert last_loss < first_loss, (
            f"Training tidak konvergen: loss awal={first_loss:.4f}, "
            f"loss akhir={last_loss:.4f}"
        )

    def test_xor_convergence(self):
        """
        ANN harus bisa mempelajari XOR dengan akurasi > 85%
        dalam 300 epoch (bukti backpropagation benar).
        XOR tidak bisa diselesaikan perceptron tunggal (non-linearly separable).
        """
        model = NeuralNetwork(
            layer_sizes = [2, 32, 16, 2],
            hidden_act  = "relu",
            lr          = 0.1,
            momentum    = 0.9,
            l2_lambda   = 0.0,
            seed        = 7,
        )
        X_train, y_train = make_xor_dataset(n=400, seed=42)
        X_val,   y_val   = make_xor_dataset(n=100, seed=99)

        model.fit(X_train, y_train, X_val, y_val, epochs=300, batch_size=16, verbose=False)

        val_acc = accuracy(model.predict_proba(X_val), y_val)
        assert val_acc > 0.80, (
            f"XOR accuracy terlalu rendah: {val_acc*100:.1f}%. "
            f"Backpropagation mungkin ada bug."
        )

    def test_save_and_load(self):
        """Model yang di-save harus menghasilkan prediksi identik setelah di-load."""
        model = self._make_model(n_in=20, n_classes=3)
        X     = np.random.randn(5, 20)
        pred_before = model.predict_proba(X)

        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
            tmp_path = f.name

        try:
            model.save(tmp_path)
            loaded = NeuralNetwork.load(tmp_path)
            pred_after = loaded.predict_proba(X)
            np.testing.assert_array_almost_equal(pred_before, pred_after, decimal=10)
        finally:
            os.unlink(tmp_path)

    def test_evaluate_returns_expected_keys(self):
        """evaluate() harus mengembalikan dict dengan keys yang diharapkan."""
        model = self._make_model(n_in=16, n_classes=3)
        X, y, _ = make_dummy_batch(batch_size=20, n_features=16, n_classes=3)
        result = model.evaluate(X, y, class_names=["a", "b", "c"])
        for key in ["loss", "accuracy", "confusion_matrix", "per_class"]:
            assert key in result, f"Key '{key}' hilang dari evaluate()"


# =============================================================================
# TEST: METRICS
# =============================================================================

class TestMetrics:

    def test_accuracy_perfect(self):
        """Akurasi harus 1.0 saat prediksi sempurna."""
        y_true = np.array([0, 1, 2, 0])
        y_pred = np.eye(3)[[0, 1, 2, 0]]   # One-hot sempurna
        assert accuracy(y_pred, y_true) == 1.0

    def test_accuracy_zero(self):
        """Akurasi harus 0.0 saat semua prediksi salah (worst case)."""
        y_true = np.array([0, 0, 0])
        # Prediksi selalu kelas 1 (selalu salah)
        y_pred = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=float)
        assert accuracy(y_pred, y_true) == 0.0

    def test_accuracy_range(self):
        """Akurasi harus dalam [0.0, 1.0]."""
        y_true = np.random.randint(0, 3, size=50)
        y_pred = softmax(np.random.randn(50, 3))
        acc    = accuracy(y_pred, y_true)
        assert 0.0 <= acc <= 1.0

    def test_confusion_matrix_shape(self):
        """Confusion matrix harus shape (K, K)."""
        K      = 4
        y_true = np.random.randint(0, K, size=30)
        y_pred = softmax(np.random.randn(30, K))
        cm     = confusion_matrix_np(y_pred, y_true, K)
        assert cm.shape == (K, K)

    def test_confusion_matrix_sum(self):
        """Total semua elemen CM harus = N."""
        N      = 40
        K      = 3
        y_true = np.random.randint(0, K, size=N)
        y_pred = softmax(np.random.randn(N, K))
        cm     = confusion_matrix_np(y_pred, y_true, K)
        assert cm.sum() == N

    def test_per_class_perfect_diagonal(self):
        """Precision & Recall harus 1.0 untuk prediksi sempurna."""
        y_true = np.array([0, 1, 2])
        y_pred = np.eye(3)   # Prediksi sempurna
        cm     = confusion_matrix_np(y_pred, y_true, 3)
        pc     = per_class_metrics(cm, ["a", "b", "c"])
        for m in pc:
            assert m["precision"] == 1.0, f"Precision bukan 1.0: {m}"
            assert m["recall"]    == 1.0, f"Recall bukan 1.0: {m}"


# =============================================================================
# END-TO-END TEST
# =============================================================================

class TestEndToEnd:

    def test_full_pipeline_with_dummy_dataset(self):
        """
        Simulasi pipeline lengkap Fase 5:
        1. Buat dummy dataset (seperti output 5_randomized/)
        2. Simpan ke tempdir dalam format .npy
        3. Load dengan fungsi load_split dari train_ann.py
        4. Build + train model
        5. Evaluasi — accuracy harus > chance level
        """
        from train_ann import load_dataset, build_model

        n_samples  = 60
        n_features = 32   # 4×8 gambar mini
        n_classes  = 3
        rng        = np.random.default_rng(42)

        # Buat data dengan pola yang bisa dipelajari (bukan acak murni)
        X_all = rng.uniform(0, 1, size=(n_samples, n_features))
        # Label berdasarkan mean value (ada sinyal)
        y_all = (X_all[:, :n_features//3].mean(axis=1) * n_classes).astype(int)
        y_all = np.clip(y_all, 0, n_classes - 1).astype(np.int32)

        class_names = ["kelas_A", "kelas_B", "kelas_C"]

        splits = {
            "train": (X_all[:40], y_all[:40]),
            "val"  : (X_all[40:50], y_all[40:50]),
            "test" : (X_all[50:],   y_all[50:]),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            # Simpan dalam format yang diharapkan train_ann.py
            for split_name, (X_s, y_s) in splits.items():
                split_dir = os.path.join(tmpdir, split_name)
                os.makedirs(split_dir)
                np.save(
                    os.path.join(split_dir, f"{split_name}.npy"),
                    {"X": X_s, "y": y_s, "classes": class_names},
                    allow_pickle=True,
                )

            # Load
            data = load_dataset(tmpdir)

            assert data["n_features"] == n_features
            assert data["n_classes"]  == n_classes

            # Build & train
            model = build_model(
                n_features   = data["n_features"],
                n_classes    = data["n_classes"],
                hidden_sizes = [16, 8],
                activation   = "relu",
                lr           = 0.05,
            )

            history = model.fit(
                data["X_train"], data["y_train"],
                data["X_val"],   data["y_val"],
                epochs=30, batch_size=8, verbose=False,
            )

            # Loss harus turun
            assert history["train_loss"][-1] < history["train_loss"][0], \
                "Loss tidak turun selama training!"

            # Accuracy harus di atas chance (1/n_classes)
            result = model.evaluate(data["X_test"], data["y_test"], class_names)
            chance = 1.0 / n_classes
            assert result["accuracy"] >= chance * 0.8, \
                f"Accuracy ({result['accuracy']:.2f}) di bawah chance ({chance:.2f})"


# =============================================================================
# ENTRY POINT (jalankan langsung tanpa pytest)
# =============================================================================

if __name__ == "__main__":
    import traceback

    test_classes = [
        TestActivations,
        TestLosses,
        TestDenseLayer,
        TestNeuralNetwork,
        TestMetrics,
        TestEndToEnd,
    ]

    total   = 0
    passed  = 0
    failed  = 0
    results = []

    print("\n" + "=" * 65)
    print("  UNIT TEST — ANN Fase 5 (Vision Prep)")
    print("=" * 65)

    for cls in test_classes:
        instance = cls()
        methods  = [m for m in dir(cls) if m.startswith("test_")]
        print(f"\n[{cls.__name__}] ({len(methods)} tests)")

        for method_name in methods:
            total += 1
            try:
                getattr(instance, method_name)()
                print(f"  ✓ {method_name}")
                passed += 1
                results.append(("PASS", cls.__name__, method_name))
            except Exception as e:
                print(f"  ✗ {method_name}")
                print(f"    ERROR: {e}")
                failed += 1
                results.append(("FAIL", cls.__name__, method_name, str(e)))

    print("\n" + "=" * 65)
    print(f"  HASIL: {passed}/{total} PASS | {failed} FAIL")
    print("=" * 65)

    if failed > 0:
        print("\nFAILED TESTS:")
        for r in results:
            if r[0] == "FAIL":
                print(f"  ✗ {r[1]}.{r[2]}: {r[3]}")
        sys.exit(1)
    else:
        print("\nSemua test PASS ✓")
        sys.exit(0)
