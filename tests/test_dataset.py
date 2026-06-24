"""
tests/test_dataset.py
=====================
Unit test untuk core/dataset.py
"""

import sys, os, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import matplotlib.pyplot as plt
from core.dataset import create_dataset, process_dataset_folder


def _create_dummy_binary_images(folder, n_images=5, h=8, w=8):
    """
    Buat gambar biner dummy (.jpg) di folder.
    Piksel random 0 atau 255.
    """
    os.makedirs(folder, exist_ok=True)
    for i in range(n_images):
        img = np.random.choice([0, 255], size=(h, w)).astype(np.uint8)
        path = os.path.join(folder, f"img_{i:03d}.jpg")
        plt.imsave(path, img, cmap="gray", vmin=0, vmax=255)


class TestCreateDataset:

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def test_single_class_flat(self):
        """Semua gambar di root → 1 kelas, label default 0."""
        _create_dummy_binary_images(self.tmpdir, n_images=5, h=8, w=8)
        X, y, classes = create_dataset(self.tmpdir, labels_map={"default": 0})
        assert X.shape == (5, 8 * 8)
        assert y.shape == (5,)
        assert np.all(y == 0)

    def test_multi_class_subfolders(self):
        """2 kelas di subfolder → label 0 dan 1."""
        folder_a = os.path.join(self.tmpdir, "kucing")
        folder_b = os.path.join(self.tmpdir, "anjing")
        _create_dummy_binary_images(folder_a, n_images=4, h=8, w=8)
        _create_dummy_binary_images(folder_b, n_images=6, h=8, w=8)

        labels_map = {"kucing": 0, "anjing": 1}
        X, y, classes = create_dataset(self.tmpdir, labels_map=labels_map)

        assert X.shape[0] == 10          # 4 + 6 = 10 sampel
        assert X.shape[1] == 64          # 8*8
        assert set(np.unique(y)) == {0, 1}
        assert np.sum(y == 0) == 4
        assert np.sum(y == 1) == 6

    def test_x_values_normalized(self):
        """X harus dinormalisasi ke [0,1]."""
        _create_dummy_binary_images(self.tmpdir, n_images=3, h=8, w=8)
        X, _, _ = create_dataset(self.tmpdir, labels_map={"default": 0})
        assert X.min() >= 0.0
        assert X.max() <= 1.0

    def test_x_dtype_float32(self):
        _create_dummy_binary_images(self.tmpdir, n_images=3, h=8, w=8)
        X, _, _ = create_dataset(self.tmpdir, labels_map={"default": 0})
        assert X.dtype == np.float32

    def test_y_dtype_int32(self):
        _create_dummy_binary_images(self.tmpdir, n_images=3, h=8, w=8)
        _, y, _ = create_dataset(self.tmpdir, labels_map={"default": 0})
        assert y.dtype == np.int32

    def test_class_names_returned(self):
        folder_a = os.path.join(self.tmpdir, "A")
        folder_b = os.path.join(self.tmpdir, "B")
        _create_dummy_binary_images(folder_a, n_images=2, h=8, w=8)
        _create_dummy_binary_images(folder_b, n_images=2, h=8, w=8)
        _, _, classes = create_dataset(
            self.tmpdir, labels_map={"A": 0, "B": 1}
        )
        assert set(classes) == {"A", "B"}

    def test_raises_on_empty_folder(self):
        empty = os.path.join(self.tmpdir, "empty")
        os.makedirs(empty)
        with pytest.raises((FileNotFoundError, RuntimeError)):
            create_dataset(empty, labels_map={"default": 0})


class TestProcessDatasetFolder:

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def test_saves_npy_and_csv(self):
        folder_a = os.path.join(self.tmpdir, "cat")
        folder_b = os.path.join(self.tmpdir, "dog")
        _create_dummy_binary_images(folder_a, n_images=3, h=6, w=6)
        _create_dummy_binary_images(folder_b, n_images=3, h=6, w=6)

        output_dir = os.path.join(self.tmpdir, "4_dataset")
        result = process_dataset_folder(
            self.tmpdir, output_dir,
            labels_map={"cat": 0, "dog": 1}
        )

        assert os.path.exists(os.path.join(output_dir, "dataset.npy"))
        assert os.path.exists(os.path.join(output_dir, "dataset.csv"))
        assert os.path.exists(os.path.join(output_dir, "metadata.json"))

    def test_result_dict_keys(self):
        flat_folder = os.path.join(self.tmpdir, "default")
        _create_dummy_binary_images(flat_folder, n_images=5, h=4, w=4)
        output_dir = os.path.join(self.tmpdir, "out")
        result = process_dataset_folder(
            self.tmpdir, output_dir, labels_map={"default": 0}
        )
        for key in ["success", "n_samples", "n_features", "n_classes", "class_names"]:
            assert key in result, f"Key '{key}' hilang dari result"

    def test_npy_loadable(self):
        """dataset.npy harus bisa dimuat kembali dengan benar."""
        folder_a = os.path.join(self.tmpdir, "classA")
        _create_dummy_binary_images(folder_a, n_images=3, h=8, w=8)

        output_dir = os.path.join(self.tmpdir, "out")
        process_dataset_folder(
            self.tmpdir, output_dir, labels_map={"classA": 0}
        )

        data = np.load(
            os.path.join(output_dir, "dataset.npy"), allow_pickle=True
        ).item()
        assert "X" in data and "y" in data and "classes" in data
        assert data["X"].shape[0] == 3
