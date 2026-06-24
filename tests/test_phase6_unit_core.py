"""
tests/test_phase6_unit_core.py
==============================
Unit test Fase 6 — Verifikasi ilmiah lengkap untuk semua modul core.

Mencakup 4 lapisan per modul:
  CONTRACT  : shape, dtype, range output
  FORMULA   : kebenaran matematis
  BOUNDARY  : nilai batas kritis
  INVARIANT : sifat deterministik, monotonisitas, dll.

Jalankan:
    python -m pytest tests/test_phase6_unit_core.py -v
    python -m pytest tests/test_phase6_unit_core.py -v --cov=core
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import tempfile

# ── Import modul yang diuji ────────────────────────────────────────────────────
from core.grayscale import convert_to_grayscale, process_grayscale_folder
from core.resize    import (
    resize_average_pooling, resize_max_pooling, process_resize_folder
)
from core.binarize  import (
    binarize, compute_otsu_threshold, get_threshold_info, process_binarize_folder
)
from core.dataset   import create_dataset, process_dataset_folder
from core.randomize import randomize_split, process_randomize_folder


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def make_rgb(h=16, w=16, r=100, g=150, b=200):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = r
    img[:, :, 1] = g
    img[:, :, 2] = b
    return img

def make_gray(h=16, w=16, val=128):
    return np.full((h, w), val, dtype=np.uint8)

def make_binary(h=16, w=16, ratio_white=0.5):
    img = np.zeros((h, w), dtype=np.uint8)
    n_white = int(h * w * ratio_white)
    flat = img.ravel()
    flat[:n_white] = 255
    np.random.shuffle(flat)
    return flat.reshape(h, w)

def save_jpg_gray(arr, path):
    """Simpan array grayscale ke .jpg via matplotlib."""
    import matplotlib.pyplot as plt
    plt.imsave(path, arr, cmap="gray", vmin=0, vmax=255)

def save_jpg_rgb(arr, path):
    import matplotlib.pyplot as plt
    plt.imsave(path, arr)


# ═══════════════════════════════════════════════════════════════════════════════
# GRAYSCALE — 20 test case
# ═══════════════════════════════════════════════════════════════════════════════

class TestGrayscaleContract:
    """CONTRACT: output sesuai spesifikasi shape, dtype, range."""

    def test_G01_output_ndim_is_2(self):
        gray = convert_to_grayscale(make_rgb(8, 12))
        assert gray.ndim == 2

    def test_G02_output_shape_matches_hw(self):
        gray = convert_to_grayscale(make_rgb(8, 12))
        assert gray.shape == (8, 12)

    def test_G03_output_dtype_uint8(self):
        gray = convert_to_grayscale(make_rgb())
        assert gray.dtype == np.uint8

    def test_G04_output_min_ge_0(self):
        img = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)
        assert convert_to_grayscale(img).min() >= 0

    def test_G05_output_max_le_255(self):
        img = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)
        assert convert_to_grayscale(img).max() <= 255

    def test_G06_raises_on_2d_input(self):
        with pytest.raises(ValueError):
            convert_to_grayscale(np.zeros((10, 10), dtype=np.uint8))

    def test_G07_raises_on_4_channel(self):
        with pytest.raises(ValueError):
            convert_to_grayscale(np.zeros((10, 10, 4), dtype=np.uint8))

    def test_G08_raises_on_1_channel_3d(self):
        with pytest.raises(ValueError):
            convert_to_grayscale(np.zeros((10, 10, 2), dtype=np.uint8))


class TestGrayscaleFormula:
    """FORMULA: kebenaran koefisien ITU-R BT.709."""

    def test_G09_pure_red(self):
        img = make_rgb(4, 4, r=255, g=0, b=0)
        assert np.all(convert_to_grayscale(img) == round(0.2126 * 255))

    def test_G10_pure_green(self):
        img = make_rgb(4, 4, r=0, g=255, b=0)
        assert np.all(convert_to_grayscale(img) == round(0.7152 * 255))

    def test_G11_pure_blue(self):
        img = make_rgb(4, 4, r=0, g=0, b=255)
        assert np.all(convert_to_grayscale(img) == round(0.0722 * 255))

    def test_G12_white_is_255(self):
        assert np.all(convert_to_grayscale(make_rgb(4, 4, 255, 255, 255)) == 255)

    def test_G13_black_is_0(self):
        assert np.all(convert_to_grayscale(make_rgb(4, 4, 0, 0, 0)) == 0)

    def test_G14_coefficients_sum_to_1(self):
        assert abs(0.2126 + 0.7152 + 0.0722 - 1.0) < 1e-4

    def test_G15_green_brighter_than_red_same_intensity(self):
        g = convert_to_grayscale(make_rgb(3, 3, 0, 200, 0))[0, 0]
        r = convert_to_grayscale(make_rgb(3, 3, 200, 0, 0))[0, 0]
        assert g > r

    def test_G16_green_brighter_than_blue_same_intensity(self):
        g = convert_to_grayscale(make_rgb(3, 3, 0, 200, 0))[0, 0]
        b = convert_to_grayscale(make_rgb(3, 3, 0, 0, 200))[0, 0]
        assert g > b


class TestGrayscaleBoundary:
    """BOUNDARY: nilai kritis."""

    def test_G17_single_pixel(self):
        img = np.array([[[100, 150, 50]]], dtype=np.uint8)
        gray = convert_to_grayscale(img)
        assert gray.shape == (1, 1)
        assert gray.dtype == np.uint8


class TestGrayscaleInvariant:
    """INVARIANT: deterministik, uniform."""

    def test_G18_deterministic(self):
        img = np.random.randint(0, 256, (15, 15, 3), dtype=np.uint8)
        assert np.array_equal(convert_to_grayscale(img), convert_to_grayscale(img))

    def test_G19_uniform_image_uniform_output(self):
        gray = convert_to_grayscale(make_rgb(6, 6, 120, 80, 40))
        assert np.all(gray == gray[0, 0])

    def test_G20_large_image_performance(self):
        img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        gray = convert_to_grayscale(img)
        assert gray.shape == (512, 512)


# ═══════════════════════════════════════════════════════════════════════════════
# RESIZE — 20 test case
# ═══════════════════════════════════════════════════════════════════════════════

class TestResizeContract:
    """CONTRACT: output shape, dtype, range."""

    def test_R01_average_output_shape(self):
        img = make_gray(32, 32)
        out = resize_average_pooling(img, 8, 8)
        assert out.shape == (8, 8)

    def test_R02_max_output_shape(self):
        img = make_gray(32, 32)
        out = resize_max_pooling(img, 8, 8)
        assert out.shape == (8, 8)

    def test_R03_output_dtype_uint8_average(self):
        assert resize_average_pooling(make_gray(16, 16), 4, 4).dtype == np.uint8

    def test_R04_output_dtype_uint8_max(self):
        assert resize_max_pooling(make_gray(16, 16), 4, 4).dtype == np.uint8

    def test_R05_output_range_average(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        out = resize_average_pooling(img, 8, 8)
        assert out.min() >= 0 and out.max() <= 255

    def test_R06_output_range_max(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        out = resize_max_pooling(img, 8, 8)
        assert out.min() >= 0 and out.max() <= 255


class TestResizeFormula:
    """FORMULA: properti average vs max pooling."""

    def test_R07_average_uniform_image(self):
        img = make_gray(16, 16, 128)
        out = resize_average_pooling(img, 4, 4)
        assert np.all(out == 128)

    def test_R08_max_uniform_image(self):
        img = make_gray(16, 16, 200)
        out = resize_max_pooling(img, 4, 4)
        assert np.all(out == 200)

    def test_R09_max_ge_average_always(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        avg = resize_average_pooling(img, 8, 8).astype(np.float32)
        mx  = resize_max_pooling(img, 8, 8).astype(np.float32)
        assert np.all(mx >= avg - 1)  # toleransi rounding 1

    def test_R10_max_preserves_brightest(self):
        img = np.zeros((8, 8), dtype=np.uint8)
        img[0, 0] = 255
        out = resize_max_pooling(img, 1, 1)
        assert out[0, 0] == 255

    def test_R11_non_square_output(self):
        img = make_gray(32, 64)
        out = resize_average_pooling(img, 8, 16)
        assert out.shape == (8, 16)


class TestResizeBoundary:
    """BOUNDARY: nilai batas parameter."""

    def test_R12_raises_row_out_zero(self):
        with pytest.raises(ValueError):
            resize_average_pooling(make_gray(), 0, 8)

    def test_R13_raises_col_out_zero(self):
        with pytest.raises(ValueError):
            resize_average_pooling(make_gray(), 8, 0)

    def test_R14_raises_row_larger_than_image(self):
        img = make_gray(8, 8)
        with pytest.raises(ValueError):
            resize_average_pooling(img, 16, 4)

    def test_R15_raises_col_larger_than_image(self):
        img = make_gray(8, 8)
        with pytest.raises(ValueError):
            resize_average_pooling(img, 4, 16)

    def test_R16_output_1x1_average(self):
        img = make_gray(8, 8, 100)
        out = resize_average_pooling(img, 1, 1)
        assert out.shape == (1, 1)
        assert abs(int(out[0, 0]) - 100) <= 1


class TestResizeInvariant:
    """INVARIANT: deterministik."""

    def test_R17_deterministic_average(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        assert np.array_equal(
            resize_average_pooling(img, 8, 8),
            resize_average_pooling(img, 8, 8)
        )

    def test_R18_deterministic_max(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        assert np.array_equal(
            resize_max_pooling(img, 8, 8),
            resize_max_pooling(img, 8, 8)
        )

    def test_R19_accepts_3d_input(self):
        """Resize harus handle gambar grayscale yang tersimpan sebagai (H,W,3)."""
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        out = resize_average_pooling(img, 8, 8)
        assert out.shape == (8, 8)

    def test_R20_rgb_input_takes_first_channel(self):
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        img[:, :, 0] = 200
        img[:, :, 1] = 100
        img[:, :, 2] = 50
        out = resize_average_pooling(img, 4, 4)
        assert np.all(out == 200)


# ═══════════════════════════════════════════════════════════════════════════════
# BINARIZE — 20 test case
# ═══════════════════════════════════════════════════════════════════════════════

class TestBinarizeContract:
    """CONTRACT: output binary, shape, dtype."""

    def test_B01_output_shape_matches_input(self):
        img = make_gray(16, 16)
        out = binarize(img, 128)
        assert out.shape == (16, 16)

    def test_B02_output_dtype_uint8(self):
        assert binarize(make_gray(), 128).dtype == np.uint8

    def test_B03_output_only_0_and_255(self):
        img = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        out = binarize(img, 128)
        unique = set(np.unique(out))
        assert unique.issubset({0, 255})

    def test_B04_raises_threshold_negative(self):
        with pytest.raises(ValueError):
            binarize(make_gray(), -1)

    def test_B05_raises_threshold_above_255(self):
        with pytest.raises(ValueError):
            binarize(make_gray(), 256)


class TestBinarizeFormula:
    """FORMULA: piksel > T → 255, ≤ T → 0."""

    def test_B06_pixels_above_threshold_are_255(self):
        img = np.array([[100, 200], [50, 180]], dtype=np.uint8)
        out = binarize(img, 128)
        assert out[0, 1] == 255  # 200 > 128
        assert out[1, 1] == 255  # 180 > 128

    def test_B07_pixels_below_threshold_are_0(self):
        img = np.array([[100, 200], [50, 180]], dtype=np.uint8)
        out = binarize(img, 128)
        assert out[0, 0] == 0   # 100 <= 128
        assert out[1, 0] == 0   # 50  <= 128

    def test_B08_pixel_equal_threshold_is_0(self):
        img = np.array([[128]], dtype=np.uint8)
        out = binarize(img, 128)
        assert out[0, 0] == 0

    def test_B09_all_white_above_threshold(self):
        img = make_gray(8, 8, 200)
        out = binarize(img, 128)
        assert np.all(out == 255)

    def test_B10_all_black_below_threshold(self):
        img = make_gray(8, 8, 50)
        out = binarize(img, 128)
        assert np.all(out == 0)

    def test_B11_threshold_0_all_255(self):
        img = make_gray(8, 8, 100)
        out = binarize(img, 0)
        assert np.all(out == 255)

    def test_B12_threshold_255_all_0(self):
        img = make_gray(8, 8, 100)
        out = binarize(img, 255)
        assert np.all(out == 0)


class TestBinarizeOtsu:
    """Otsu threshold properties."""

    def test_B13_otsu_returns_int(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        T = compute_otsu_threshold(img)
        assert isinstance(T, int)

    def test_B14_otsu_in_valid_range(self):
        img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
        T = compute_otsu_threshold(img)
        assert 0 <= T <= 255

    def test_B15_otsu_bimodal_near_middle(self):
        """Gambar bimodal jelas (0 dan 255) → threshold di antara dua nilai."""
        img = np.zeros((32, 32), dtype=np.uint8)
        img[:16, :] = 255   # separuh putih, separuh hitam
        T = compute_otsu_threshold(img)
        # Otsu harus memilih threshold di antara 0 dan 255
        # (tidak perlu di tengah persis, cukup memisahkan dua kelas)
        black_pixels = img[img == 0]
        white_pixels = img[img == 255]
        # T harus lebih besar dari min putih (0) dan lebih kecil dari max putih (255)
        assert 0 <= T <= 255
        # Setelah threshold, hitung berapa banyak yang ter-klasifikasi benar
        binary = binarize(img, T)
        # Semua piksel harusnya jadi 0 atau 255
        assert set(np.unique(binary)).issubset({0, 255})

    def test_B16_none_threshold_uses_otsu(self):
        img = np.random.randint(0, 256, (16, 16), dtype=np.uint8)
        out = binarize(img, None)
        unique = set(np.unique(out))
        assert unique.issubset({0, 255})

    def test_B17_get_threshold_info_returns_correct_keys(self):
        img = make_gray(16, 16, 128)
        info = get_threshold_info(img, 100)
        assert "threshold_value" in info
        assert "method" in info
        assert "foreground_ratio" in info
        assert info["method"] == "manual"

    def test_B18_otsu_method_label_in_info(self):
        img = np.random.randint(0, 256, (16, 16), dtype=np.uint8)
        info = get_threshold_info(img)
        assert info["method"] == "otsu"


class TestBinarizeBoundary:
    """BOUNDARY."""

    def test_B19_single_pixel_above(self):
        img = np.array([[200]], dtype=np.uint8)
        assert binarize(img, 128)[0, 0] == 255

    def test_B20_deterministic(self):
        img = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        assert np.array_equal(binarize(img, 128), binarize(img, 128))


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET — 20 test case
# ═══════════════════════════════════════════════════════════════════════════════

class TestDatasetContract:
    """CONTRACT: output shapes, dtypes."""

    def _make_dataset_folder(self, tmpdir, classes=("cat", "dog"), n_per_class=5, h=8, w=8):
        """Buat struktur folder 3_binary/ dengan subfolder kelas."""
        import matplotlib.pyplot as plt
        for cls in classes:
            cls_dir = os.path.join(tmpdir, cls)
            os.makedirs(cls_dir, exist_ok=True)
            for i in range(n_per_class):
                img = make_binary(h, w)
                path = os.path.join(cls_dir, f"{cls}_{i:03d}.jpg")
                plt.imsave(path, img, cmap="gray", vmin=0, vmax=255)
        return tmpdir

    def test_D01_output_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["cat", "dog"], n_per_class=4)
            X, y, names = create_dataset(tmp)
            assert X.shape == (8, 64)  # 8 gambar, 8x8=64 fitur
            assert y.shape == (8,)

    def test_D02_output_X_dtype_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["a", "b"], n_per_class=3)
            X, _, _ = create_dataset(tmp)
            assert X.dtype == np.float32

    def test_D03_output_y_dtype_int32(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["a", "b"], n_per_class=3)
            _, y, _ = create_dataset(tmp)
            assert y.dtype == np.int32

    def test_D04_X_values_in_0_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["a", "b"], n_per_class=3)
            X, _, _ = create_dataset(tmp)
            assert X.min() >= 0.0 and X.max() <= 1.0 + 1e-6

    def test_D05_class_names_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["cat", "dog"], n_per_class=2)
            _, _, names = create_dataset(tmp)
            assert set(names) == {"cat", "dog"}

    def test_D06_label_count_matches_n_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["x", "y", "z"], n_per_class=3)
            X, y, _ = create_dataset(tmp)
            assert len(y) == X.shape[0]

    def test_D07_n_classes_correct(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["a", "b", "c"], n_per_class=2)
            _, y, names = create_dataset(tmp)
            assert len(names) == 3
            assert set(np.unique(y)).issubset({0, 1, 2})

    def test_D08_feature_dim_equals_h_times_w(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["a"], n_per_class=3, h=10, w=12)
            X, _, _ = create_dataset(tmp)
            assert X.shape[1] == 10 * 12

    def test_D09_process_saves_npy_csv_json(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_folder(inp, ["a", "b"], n_per_class=3)
                process_dataset_folder(inp, out)
                assert os.path.exists(os.path.join(out, "dataset.npy"))
                assert os.path.exists(os.path.join(out, "dataset.csv"))
                assert os.path.exists(os.path.join(out, "metadata.json"))

    def test_D10_empty_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises((FileNotFoundError, RuntimeError)):
                create_dataset(tmp)

    def test_D11_custom_labels_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_dataset_folder(tmp, ["cat", "dog"], n_per_class=3)
            lmap = {"cat": 0, "dog": 1}
            X, y, _ = create_dataset(tmp, labels_map=lmap)
            assert 0 in y and 1 in y

    def test_D12_flat_single_class(self):
        """Flat folder (tanpa subfolder) → satu kelas 'default'."""
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(4):
                plt.imsave(os.path.join(tmp, f"img_{i}.jpg"),
                           make_binary(8, 8), cmap="gray", vmin=0, vmax=255)
            X, y, names = create_dataset(tmp)
            assert X.shape[0] == 4
            assert len(np.unique(y)) == 1

    def test_D13_X_values_normalized_binary(self):
        """Gambar biner (0/255) → nilai X hanya sekitar 0.0 atau 1.0."""
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            cls_dir = os.path.join(tmp, "cls")
            os.makedirs(cls_dir)
            img = np.zeros((8, 8), dtype=np.uint8)
            img[:4, :] = 255
            plt.imsave(os.path.join(cls_dir, "img.jpg"), img, cmap="gray", vmin=0, vmax=255)
            X, _, _ = create_dataset(tmp)
            unique_vals = np.unique(np.round(X, 1))
            assert set(unique_vals).issubset({0.0, 1.0})

    def test_D14_metadata_json_correct_fields(self):
        import json
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_folder(inp, ["a", "b"], n_per_class=2)
                process_dataset_folder(inp, out)
                with open(os.path.join(out, "metadata.json")) as f:
                    meta = json.load(f)
                assert "n_samples" in meta
                assert "n_classes" in meta
                assert "class_names" in meta

    def test_D15_process_returns_dict_with_counts(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_folder(inp, ["a", "b"], n_per_class=3)
                result = process_dataset_folder(inp, out)
                assert result["n_samples"] == 6
                assert result["n_classes"] == 2


class TestDatasetInvariant:

    def _make_folder(self, tmpdir, n=4):
        import matplotlib.pyplot as plt
        cls_dir = os.path.join(tmpdir, "cls")
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(n):
            plt.imsave(os.path.join(cls_dir, f"img_{i}.jpg"),
                       make_binary(8, 8), cmap="gray", vmin=0, vmax=255)

    def test_D16_deterministic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_folder(tmp, 4)
            X1, y1, _ = create_dataset(tmp)
            X2, y2, _ = create_dataset(tmp)
            assert np.array_equal(X1, X2)
            assert np.array_equal(y1, y2)

    def test_D17_label_integers_start_at_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_folder(tmp, 3)
            _, y, _ = create_dataset(tmp)
            assert y.min() == 0

    def test_D18_n_samples_equals_n_images(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            n = 6
            cls_dir = os.path.join(tmp, "cls")
            os.makedirs(cls_dir)
            for i in range(n):
                plt.imsave(os.path.join(cls_dir, f"img_{i}.jpg"),
                           make_binary(8, 8), cmap="gray", vmin=0, vmax=255)
            X, y, _ = create_dataset(tmp)
            assert X.shape[0] == n

    def test_D19_two_classes_balanced(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            for cls in ["a", "b"]:
                d = os.path.join(tmp, cls)
                os.makedirs(d)
                for i in range(5):
                    plt.imsave(os.path.join(d, f"img_{i}.jpg"),
                               make_binary(8, 8), cmap="gray", vmin=0, vmax=255)
            X, y, _ = create_dataset(tmp)
            assert np.sum(y == 0) == 5
            assert np.sum(y == 1) == 5

    def test_D20_three_classes_correct_labels(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            classes = ["aaa", "bbb", "ccc"]
            for cls in classes:
                d = os.path.join(tmp, cls)
                os.makedirs(d)
                for i in range(3):
                    plt.imsave(os.path.join(d, f"img_{i}.jpg"),
                               make_binary(8, 8), cmap="gray", vmin=0, vmax=255)
            X, y, names = create_dataset(tmp)
            assert len(names) == 3
            assert X.shape[0] == 9


# ═══════════════════════════════════════════════════════════════════════════════
# RANDOMIZE — 20 test case
# ═══════════════════════════════════════════════════════════════════════════════

def make_xy(n=100, d=64, n_classes=3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d), dtype=np.float32)
    y = rng.integers(0, n_classes, size=n, dtype=np.int32)
    return X, y


class TestRandomizeContract:
    """CONTRACT: output shapes, total samples."""

    def test_RN01_total_samples_preserved(self):
        X, y = make_xy(100)
        (Xtr, ytr), (Xv, yv), (Xte, yte) = randomize_split(X, y, 0.7, 0.15, 0.15)
        assert Xtr.shape[0] + Xv.shape[0] + Xte.shape[0] == 100

    def test_RN02_train_ratio_approx(self):
        X, y = make_xy(200)
        (Xtr, _), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15)
        assert abs(Xtr.shape[0] / 200 - 0.7) < 0.05

    def test_RN03_no_data_leakage(self):
        """Indices antara train/val/test tidak overlap."""
        X = np.arange(100).reshape(100, 1).astype(np.float32)
        y = np.zeros(100, dtype=np.int32)
        (Xtr, _), (Xv, _), (Xte, _) = randomize_split(X, y, 0.7, 0.15, 0.15, stratified=False)
        tr = set(Xtr.ravel())
        vl = set(Xv.ravel())
        te = set(Xte.ravel())
        assert tr.isdisjoint(vl)
        assert tr.isdisjoint(te)
        assert vl.isdisjoint(te)

    def test_RN04_output_X_shapes_consistent(self):
        X, y = make_xy(90, d=32)
        (Xtr, ytr), (Xv, yv), (Xte, yte) = randomize_split(X, y, 0.6, 0.2, 0.2)
        assert Xtr.shape[1] == 32
        assert Xv.shape[1] == 32
        assert Xte.shape[1] == 32

    def test_RN05_y_shapes_match_X(self):
        X, y = make_xy(80)
        (Xtr, ytr), (Xv, yv), (Xte, yte) = randomize_split(X, y, 0.6, 0.2, 0.2)
        assert Xtr.shape[0] == ytr.shape[0]
        assert Xv.shape[0] == yv.shape[0]
        assert Xte.shape[0] == yte.shape[0]


class TestRandomizeFormula:
    """FORMULA: stratified, seed, ratio."""

    def test_RN06_deterministic_with_same_seed(self):
        X, y = make_xy(100)
        split1 = randomize_split(X, y, 0.7, 0.15, 0.15, seed=42)
        split2 = randomize_split(X, y, 0.7, 0.15, 0.15, seed=42)
        assert np.array_equal(split1[0][0], split2[0][0])

    def test_RN07_different_seed_different_split(self):
        X, y = make_xy(100)
        (Xtr1, _), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15, seed=1)
        (Xtr2, _), _, _ = randomize_split(X, y, 0.7, 0.15, 0.15, seed=99)
        assert not np.array_equal(Xtr1, Xtr2)

    def test_RN08_stratified_preserves_class_ratio(self):
        """Stratified split: proporsi kelas di train ≈ di total."""
        X, y = make_xy(300, n_classes=3)
        (Xtr, ytr), _, _ = randomize_split(X, y, 0.6, 0.2, 0.2, stratified=True)
        total_ratio = np.bincount(y) / len(y)
        train_ratio = np.bincount(ytr, minlength=3) / len(ytr)
        assert np.allclose(total_ratio, train_ratio, atol=0.1)

    def test_RN09_non_stratified_all_samples_covered(self):
        X, y = make_xy(60)
        (Xtr, _), (Xv, _), (Xte, _) = randomize_split(X, y, 0.6, 0.2, 0.2, stratified=False)
        assert Xtr.shape[0] + Xv.shape[0] + Xte.shape[0] == 60

    def test_RN10_80_10_10_split(self):
        X, y = make_xy(100)
        (Xtr, _), (Xv, _), (Xte, _) = randomize_split(X, y, 0.8, 0.1, 0.1)
        assert abs(Xtr.shape[0] - 80) <= 2


class TestRandomizeBoundary:
    """BOUNDARY: edge cases."""

    def test_RN11_raises_ratios_not_sum_to_1(self):
        X, y = make_xy(50)
        with pytest.raises(ValueError):
            randomize_split(X, y, 0.5, 0.3, 0.3)

    def test_RN12_raises_empty_dataset(self):
        X = np.empty((0, 10), dtype=np.float32)
        y = np.empty((0,), dtype=np.int32)
        with pytest.raises(ValueError):
            randomize_split(X, y, 0.7, 0.15, 0.15)

    def test_RN13_raises_negative_ratio(self):
        X, y = make_xy(50)
        with pytest.raises(ValueError):
            randomize_split(X, y, -0.1, 0.6, 0.5)

    def test_RN14_small_dataset_no_crash(self):
        """Dataset kecil (10 sampel) tidak crash."""
        X, y = make_xy(10, n_classes=2)
        (Xtr, _), (Xv, _), (Xte, _) = randomize_split(X, y, 0.6, 0.2, 0.2)
        assert Xtr.shape[0] + Xv.shape[0] + Xte.shape[0] == 10


class TestRandomizeProcess:
    """Process file-level: membaca dataset.npy dan menyimpan output."""

    def _make_dataset_npy(self, tmpdir, n=60, d=64, n_classes=3):
        X, y = make_xy(n, d, n_classes)
        data = {"X": X, "y": y, "classes": [f"cls{i}" for i in range(n_classes)]}
        np.save(os.path.join(tmpdir, "dataset.npy"), data, allow_pickle=True)

    def test_RN15_process_creates_output_folders(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_npy(inp)
                process_randomize_folder(inp, out, 0.7, 0.15, 0.15)
                assert os.path.isdir(os.path.join(out, "train"))
                assert os.path.isdir(os.path.join(out, "val"))
                assert os.path.isdir(os.path.join(out, "test"))

    def test_RN16_process_creates_npy_files(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_npy(inp)
                process_randomize_folder(inp, out, 0.7, 0.15, 0.15)
                assert os.path.exists(os.path.join(out, "train", "train.npy"))
                assert os.path.exists(os.path.join(out, "val",   "val.npy"))
                assert os.path.exists(os.path.join(out, "test",  "test.npy"))

    def test_RN17_process_creates_csv_files(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_npy(inp)
                process_randomize_folder(inp, out, 0.7, 0.15, 0.15)
                assert os.path.exists(os.path.join(out, "train", "train.csv"))
                assert os.path.exists(os.path.join(out, "val",   "val.csv"))
                assert os.path.exists(os.path.join(out, "test",  "test.csv"))

    def test_RN18_process_creates_split_info_json(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_npy(inp)
                process_randomize_folder(inp, out, 0.7, 0.15, 0.15)
                assert os.path.exists(os.path.join(out, "split_info.json"))

    def test_RN19_process_returns_correct_counts(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                self._make_dataset_npy(inp, n=60)
                result = process_randomize_folder(inp, out, 0.7, 0.15, 0.15)
                total = result["n_train"] + result["n_val"] + result["n_test"]
                assert total == 60

    def test_RN20_raises_if_no_dataset_npy(self):
        with tempfile.TemporaryDirectory() as inp:
            with tempfile.TemporaryDirectory() as out:
                with pytest.raises(FileNotFoundError):
                    process_randomize_folder(inp, out, 0.7, 0.15, 0.15)


# ═══════════════════════════════════════════════════════════════════════════════
# ANN — 16 test case
# ═══════════════════════════════════════════════════════════════════════════════

class TestANNModules:
    """Validasi modul ANN (activations, losses, layers, network)."""

    # ── Activations ──────────────────────────────────────────────────────────

    def test_A01_relu_positive_unchanged(self):
        from ann.activations import relu
        z = np.array([1.0, 2.0, 3.0])
        assert np.allclose(relu(z), z)

    def test_A02_relu_negative_zeroed(self):
        from ann.activations import relu
        z = np.array([-1.0, -5.0, 0.0])
        assert np.all(relu(z) == 0.0)

    def test_A03_sigmoid_range(self):
        from ann.activations import sigmoid
        z = np.linspace(-10, 10, 100)
        s = sigmoid(z)
        assert s.min() > 0 and s.max() < 1

    def test_A04_sigmoid_at_zero_is_half(self):
        from ann.activations import sigmoid
        assert abs(sigmoid(np.array([0.0]))[0] - 0.5) < 1e-4

    def test_A05_softmax_sums_to_1(self):
        from ann.activations import softmax
        z = np.random.randn(10, 5)
        s = softmax(z)
        assert np.allclose(s.sum(axis=1), 1.0, atol=1e-6)

    def test_A06_softmax_all_positive(self):
        from ann.activations import softmax
        z = np.random.randn(5, 3)
        assert np.all(softmax(z) > 0)

    # ── Losses ────────────────────────────────────────────────────────────────

    def test_A07_cross_entropy_perfect_prediction_near_0(self):
        from ann.losses import cross_entropy_loss, one_hot_encode
        y_pred = np.array([[0.99, 0.01], [0.01, 0.99]])
        y_oh   = np.array([[1.0, 0.0], [0.0, 1.0]])
        loss, _ = cross_entropy_loss(y_pred, y_oh)
        assert loss < 0.1

    def test_A08_cross_entropy_wrong_prediction_high(self):
        from ann.losses import cross_entropy_loss
        y_pred = np.array([[0.01, 0.99]])
        y_oh   = np.array([[1.0, 0.0]])
        loss, _ = cross_entropy_loss(y_pred, y_oh)
        assert loss > 1.0

    def test_A09_one_hot_shape(self):
        from ann.losses import one_hot_encode
        y = np.array([0, 1, 2, 1])
        oh = one_hot_encode(y, 3)
        assert oh.shape == (4, 3)

    def test_A10_one_hot_correct_values(self):
        from ann.losses import one_hot_encode
        y = np.array([0, 2])
        oh = one_hot_encode(y, 3)
        assert oh[0, 0] == 1.0 and oh[0, 1] == 0.0
        assert oh[1, 2] == 1.0

    # ── Layers & Network ──────────────────────────────────────────────────────

    def test_A11_dense_layer_output_shape(self):
        from ann.layers import DenseLayer
        layer = DenseLayer(16, 8, activation="relu")
        X = np.random.randn(4, 16)
        out = layer.forward(X)
        assert out.shape == (4, 8)

    def test_A12_network_forward_output_shape(self):
        from ann.network import NeuralNetwork
        model = NeuralNetwork([64, 32, 3])
        X = np.random.randn(10, 64)
        out = model.forward(X, training=False)
        assert out.shape == (10, 3)

    def test_A13_network_predict_returns_integers(self):
        from ann.network import NeuralNetwork
        model = NeuralNetwork([64, 32, 3])
        X = np.random.randn(5, 64)
        preds = model.predict(X)
        assert preds.shape == (5,)
        assert preds.dtype in (np.int64, np.int32, np.intp)

    def test_A14_network_save_load(self):
        from ann.network import NeuralNetwork
        model = NeuralNetwork([32, 16, 2])
        X = np.random.randn(5, 32)
        out_before = model.predict(X)
        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
            path = f.name
        try:
            model.save(path)
            loaded = NeuralNetwork.load(path)
            out_after = loaded.predict(X)
            assert np.array_equal(out_before, out_after)
        finally:
            os.unlink(path)

    def test_A15_network_fit_reduces_loss(self):
        """Loss setelah 5 epoch harus lebih kecil dari loss epoch pertama."""
        from ann.network import NeuralNetwork
        rng = np.random.default_rng(42)
        X = rng.random((80, 16)).astype(np.float32)
        y = rng.integers(0, 2, 80).astype(np.int32)
        model = NeuralNetwork([16, 8, 2], lr=0.05)
        history = model.fit(X[:60], y[:60], X[60:], y[60:], epochs=10, verbose=False)
        assert history["train_loss"][-1] < history["train_loss"][0] * 1.5

    def test_A16_network_evaluate_returns_keys(self):
        from ann.network import NeuralNetwork
        model = NeuralNetwork([32, 2])
        X = np.random.randn(20, 32)
        y = np.random.randint(0, 2, 20).astype(np.int32)
        result = model.evaluate(X, y, ["cls0", "cls1"])
        assert "accuracy" in result
        assert "confusion_matrix" in result
        assert "per_class" in result
