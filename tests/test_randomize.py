"""
tests/test_randomize.py
=======================
Unit test untuk core/randomize.py
"""

import sys, os, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.randomize import randomize_split, process_randomize_folder


def make_dataset(n=100, d=64, n_classes=2, seed=0):
    """Buat dataset dummy (X, y)."""
    rng = np.random.default_rng(seed)
    X   = rng.random((n, d), dtype=np.float32)
    y   = rng.integers(0, n_classes, size=n, dtype=np.int32)
    return X, y


class TestRandomizeSplit:

    def test_total_samples_preserved(self):
        """Jumlah total sampel harus tetap sama setelah split."""
        X, y = make_dataset(100)
        (X_tr, y_tr), (X_v, y_v), (X_te, y_te) = randomize_split(
            X, y, 0.7, 0.15, 0.15
        )
        total = X_tr.shape[0] + X_v.shape[0] + X_te.shape[0]
        assert total == 100

    def test_no_data_overlap(self):
        """Tidak boleh ada sampel yang muncul di lebih dari satu subset."""
        X, y = make_dataset(100, d=8)
        (X_tr, _), (X_v, _), (X_te, _) = randomize_split(
            X, y, 0.7, 0.15, 0.15
        )
        # Gunakan tuple row sebagai hash identity
        set_tr = set(map(tuple, X_tr.tolist()))
        set_v  = set(map(tuple, X_v.tolist()))
        set_te = set(map(tuple, X_te.tolist()))

        assert len(set_tr & set_v)  == 0, "Overlap train-val!"
        assert len(set_tr & set_te) == 0, "Overlap train-test!"
        assert len(set_v  & set_te) == 0, "Overlap val-test!"

    def test_train_size_approximately_correct(self):
        """Train set harus ≈ 70% dari total (±5%)."""
        X, y = make_dataset(200)
        (X_tr, _), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15)
        ratio = X_tr.shape[0] / 200
        assert abs(ratio - 0.7) < 0.05

    def test_reproducibility_with_same_seed(self):
        """Seed yang sama → split identik."""
        X, y = make_dataset(50)
        result1 = randomize_split(X, y, 0.7, 0.15, 0.15, seed=42)
        result2 = randomize_split(X, y, 0.7, 0.15, 0.15, seed=42)
        for (X1, y1), (X2, y2) in zip(result1, result2):
            np.testing.assert_array_equal(X1, X2)
            np.testing.assert_array_equal(y1, y2)

    def test_different_seeds_give_different_splits(self):
        """Seed berbeda → split berbeda (kecuali kebetulan sama)."""
        X, y = make_dataset(100, d=8)
        (X_tr1, _), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15, seed=1)
        (X_tr2, _), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15, seed=99)
        assert not np.array_equal(X_tr1, X_tr2)

    def test_stratified_preserves_class_ratio(self):
        """
        Stratified split: rasio kelas di train harus mendekati
        rasio di dataset penuh (±10%).
        """
        # Dataset imbalanced: 80% kelas 0, 20% kelas 1
        n = 200
        y_all = np.array([0]*160 + [1]*40, dtype=np.int32)
        X_all = np.random.rand(n, 16).astype(np.float32)

        (X_tr, y_tr), _, _ = randomize_split(
            X_all, y_all, 0.7, 0.15, 0.15,
            stratified=True, seed=42
        )

        train_ratio_cls0 = np.sum(y_tr == 0) / len(y_tr)
        assert abs(train_ratio_cls0 - 0.8) < 0.1

    def test_raises_on_invalid_ratio_sum(self):
        X, y = make_dataset(50)
        with pytest.raises(ValueError):
            randomize_split(X, y, 0.6, 0.2, 0.3)   # sum = 1.1

    def test_raises_on_negative_ratio(self):
        X, y = make_dataset(50)
        with pytest.raises(ValueError):
            randomize_split(X, y, 0.8, -0.1, 0.3)

    def test_raises_on_empty_dataset(self):
        X = np.zeros((0, 10), dtype=np.float32)
        y = np.zeros((0,), dtype=np.int32)
        with pytest.raises(ValueError):
            randomize_split(X, y, 0.7, 0.15, 0.15)

    def test_80_10_10_split(self):
        X, y = make_dataset(100)
        (X_tr, _), (X_v, _), (X_te, _) = randomize_split(
            X, y, 0.8, 0.1, 0.1
        )
        assert X_tr.shape[0] + X_v.shape[0] + X_te.shape[0] == 100

    def test_y_and_x_aligned(self):
        """y dari setiap subset harus sesuai dengan X yang sama."""
        X, y = make_dataset(80, d=4)
        (X_tr, y_tr), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15)
        # Verifikasi bahwa setiap baris X_tr ada di X dengan label y yang benar
        for xi, yi in zip(X_tr, y_tr):
            matches = np.where(np.all(X == xi, axis=1))[0]
            assert len(matches) > 0
            assert y[matches[0]] == yi


class TestProcessRandomizeFolder:

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def _create_dummy_npy(self, folder, n=50, d=64, n_classes=3):
        """Buat dataset.npy dummy."""
        os.makedirs(folder, exist_ok=True)
        rng   = np.random.default_rng(0)
        X     = rng.random((n, d), dtype=np.float32)
        y     = rng.integers(0, n_classes, size=n, dtype=np.int32)
        classes = [f"class_{i}" for i in range(n_classes)]
        np.save(
            os.path.join(folder, "dataset.npy"),
            {"X": X, "y": y, "classes": classes},
            allow_pickle=True
        )
        return n

    def test_output_folders_created(self):
        self._create_dummy_npy(self.tmpdir)
        out = os.path.join(self.tmpdir, "5_randomized")
        process_randomize_folder(self.tmpdir, out, 0.7, 0.15, 0.15)
        for split in ["train", "val", "test"]:
            assert os.path.isdir(os.path.join(out, split))

    def test_npy_files_saved(self):
        self._create_dummy_npy(self.tmpdir)
        out = os.path.join(self.tmpdir, "5_randomized")
        process_randomize_folder(self.tmpdir, out, 0.7, 0.15, 0.15)
        for split in ["train", "val", "test"]:
            npy = os.path.join(out, split, f"{split}.npy")
            assert os.path.exists(npy), f"{npy} tidak ditemukan"

    def test_csv_files_saved(self):
        self._create_dummy_npy(self.tmpdir)
        out = os.path.join(self.tmpdir, "5_randomized")
        process_randomize_folder(self.tmpdir, out, 0.7, 0.15, 0.15)
        for split in ["train", "val", "test"]:
            csv = os.path.join(out, split, f"{split}.csv")
            assert os.path.exists(csv), f"{csv} tidak ditemukan"

    def test_split_info_json_saved(self):
        self._create_dummy_npy(self.tmpdir)
        out = os.path.join(self.tmpdir, "5_randomized")
        process_randomize_folder(self.tmpdir, out, 0.7, 0.15, 0.15)
        assert os.path.exists(os.path.join(out, "split_info.json"))

    def test_result_n_total_correct(self):
        n = self._create_dummy_npy(self.tmpdir)
        out = os.path.join(self.tmpdir, "5_randomized")
        res = process_randomize_folder(self.tmpdir, out, 0.7, 0.15, 0.15)
        assert res["n_train"] + res["n_val"] + res["n_test"] == n

    def test_raises_if_npy_missing(self):
        out = os.path.join(self.tmpdir, "out")
        empty = os.path.join(self.tmpdir, "empty")
        os.makedirs(empty)
        with pytest.raises(FileNotFoundError):
            process_randomize_folder(empty, out, 0.7, 0.15, 0.15)
