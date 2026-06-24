"""
tests/test_binarize.py
======================
Unit test untuk core/binarize.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.binarize import binarize, compute_otsu_threshold, get_threshold_info


def make_gray(h=10, w=10, fill=128):
    return np.full((h, w), fill, dtype=np.uint8)


class TestBinarize:

    def test_output_shape(self):
        img = make_gray(15, 20)
        out = binarize(img, threshold=128)
        assert out.shape == (15, 20)

    def test_output_dtype_uint8(self):
        img = make_gray()
        out = binarize(img, threshold=100)
        assert out.dtype == np.uint8

    def test_output_only_0_and_255(self):
        """Output hanya boleh berisi nilai 0 dan 255."""
        img = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        out = binarize(img, threshold=127)
        unique_vals = set(np.unique(out))
        assert unique_vals <= {0, 255}, f"Ditemukan nilai lain: {unique_vals}"

    def test_all_above_threshold_becomes_255(self):
        """Semua piksel di atas threshold → semua 255."""
        img = np.full((10, 10), 200, dtype=np.uint8)
        out = binarize(img, threshold=100)
        assert np.all(out == 255)

    def test_all_below_threshold_becomes_0(self):
        """Semua piksel di bawah threshold → semua 0."""
        img = np.full((10, 10), 50, dtype=np.uint8)
        out = binarize(img, threshold=100)
        assert np.all(out == 0)

    def test_equal_to_threshold_becomes_0(self):
        """Piksel SAMA DENGAN threshold → 0 (strictly greater than)."""
        img = np.full((5, 5), 128, dtype=np.uint8)
        out = binarize(img, threshold=128)
        assert np.all(out == 0)

    def test_one_above_threshold(self):
        """Piksel = threshold+1 → 255."""
        img = np.full((5, 5), 129, dtype=np.uint8)
        out = binarize(img, threshold=128)
        assert np.all(out == 255)

    def test_manual_threshold_0(self):
        """Threshold=0: semua piksel > 0 → 255, hanya piksel 0 → 0."""
        img = np.array([[0, 1, 255]], dtype=np.uint8)
        out = binarize(img, threshold=0)
        expected = np.array([[0, 255, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(out, expected)

    def test_manual_threshold_255(self):
        """Threshold=255: tidak ada piksel > 255, semua → 0."""
        img = np.random.randint(0, 256, (10, 10), dtype=np.uint8)
        out = binarize(img, threshold=255)
        assert np.all(out == 0)

    def test_raises_on_threshold_above_255(self):
        img = make_gray()
        with pytest.raises(ValueError):
            binarize(img, threshold=256)

    def test_raises_on_negative_threshold(self):
        img = make_gray()
        with pytest.raises(ValueError):
            binarize(img, threshold=-1)


class TestOtsuThreshold:

    def test_returns_int(self):
        img = np.random.randint(0, 256, (30, 30), dtype=np.uint8)
        T = compute_otsu_threshold(img)
        assert isinstance(T, int)

    def test_threshold_in_range(self):
        img = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        T = compute_otsu_threshold(img)
        assert 0 <= T <= 255

    def test_bimodal_distribution(self):
        """
        Gambar bimodal dengan dua kelompok jelas (0-50 dan 200-255)
        harus menghasilkan threshold di antara kedua kelompok.
        """
        img = np.zeros((100, 100), dtype=np.uint8)
        img[:50, :] = np.random.randint(0, 50, (50, 100), dtype=np.uint8)
        img[50:, :] = np.random.randint(200, 255, (50, 100), dtype=np.uint8)
        T = compute_otsu_threshold(img)
        # Otsu mengembalikan indeks histogram; nilai tepat di batas (49/50) adalah valid
        assert 40 <= T <= 210, f"Threshold {T} tidak di antara dua kelompok"

    def test_uniform_image_threshold_is_stable(self):
        """Gambar seragam → threshold deterministik (tidak error)."""
        img = make_gray(20, 20, fill=100)
        T = compute_otsu_threshold(img)
        assert isinstance(T, int)

    def test_otsu_auto_mode(self):
        """binarize tanpa threshold → Otsu dipakai, output valid."""
        img = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        out = binarize(img, threshold=None)
        unique_vals = set(np.unique(out))
        assert unique_vals <= {0, 255}


class TestGetThresholdInfo:

    def test_returns_dict_with_required_keys(self):
        img = make_gray(10, 10, fill=100)
        info = get_threshold_info(img, threshold=128)
        required_keys = {
            "threshold_value", "method", "pixel_mean",
            "pixel_std", "foreground_ratio"
        }
        assert required_keys.issubset(set(info.keys()))

    def test_method_manual(self):
        img = make_gray()
        info = get_threshold_info(img, threshold=100)
        assert info["method"] == "manual"
        assert info["threshold_value"] == 100

    def test_method_otsu(self):
        img = make_gray()
        info = get_threshold_info(img, threshold=None)
        assert info["method"] == "otsu"

    def test_foreground_ratio_range(self):
        img = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        info = get_threshold_info(img, threshold=127)
        assert 0.0 <= info["foreground_ratio"] <= 1.0

    def test_all_black_foreground_ratio_0(self):
        img = make_gray(10, 10, fill=0)
        info = get_threshold_info(img, threshold=128)
        assert info["foreground_ratio"] == 0.0

    def test_all_white_foreground_ratio_1(self):
        img = make_gray(10, 10, fill=255)
        info = get_threshold_info(img, threshold=128)
        assert info["foreground_ratio"] == 1.0
