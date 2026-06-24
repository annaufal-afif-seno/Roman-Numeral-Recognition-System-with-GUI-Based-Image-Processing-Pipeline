"""
tests/test_grayscale.py
=======================
Unit test untuk core/grayscale.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.grayscale import convert_to_grayscale


class TestConvertToGrayscale:

    def _make_rgb(self, h=10, w=10, r=100, g=150, b=200):
        """Buat gambar RGB solid dengan warna tertentu."""
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = r
        img[:, :, 1] = g
        img[:, :, 2] = b
        return img

    # ── Shape & dtype ────────────────────────────────────────────────────────

    def test_output_shape_is_hw(self):
        img = self._make_rgb(8, 12)
        gray = convert_to_grayscale(img)
        assert gray.shape == (8, 12), f"Expected (8,12), got {gray.shape}"

    def test_output_dtype_is_uint8(self):
        img = self._make_rgb()
        gray = convert_to_grayscale(img)
        assert gray.dtype == np.uint8

    def test_output_values_in_range(self):
        img = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)
        gray = convert_to_grayscale(img)
        assert gray.min() >= 0
        assert gray.max() <= 255

    # ── Kebenaran formula Rec.709 ────────────────────────────────────────────

    def test_pure_red_channel(self):
        """Pure red (255,0,0) → Y = 0.2126*255 ≈ 54."""
        img = self._make_rgb(5, 5, r=255, g=0, b=0)
        gray = convert_to_grayscale(img)
        expected = round(0.2126 * 255)
        assert np.all(gray == expected), f"Expected {expected}, got {gray[0,0]}"

    def test_pure_green_channel(self):
        """Pure green (0,255,0) → Y = 0.7152*255 ≈ 182."""
        img = self._make_rgb(5, 5, r=0, g=255, b=0)
        gray = convert_to_grayscale(img)
        expected = round(0.7152 * 255)
        assert np.all(gray == expected), f"Expected {expected}, got {gray[0,0]}"

    def test_pure_blue_channel(self):
        """Pure blue (0,0,255) → Y = 0.0722*255 ≈ 18."""
        img = self._make_rgb(5, 5, r=0, g=0, b=255)
        gray = convert_to_grayscale(img)
        expected = round(0.0722 * 255)
        assert np.all(gray == expected), f"Expected {expected}, got {gray[0,0]}"

    def test_white_is_255(self):
        """Pure white (255,255,255) → Y = 255."""
        img = self._make_rgb(4, 4, r=255, g=255, b=255)
        gray = convert_to_grayscale(img)
        assert np.all(gray == 255)

    def test_black_is_0(self):
        """Pure black (0,0,0) → Y = 0."""
        img = self._make_rgb(4, 4, r=0, g=0, b=0)
        gray = convert_to_grayscale(img)
        assert np.all(gray == 0)

    def test_green_brighter_than_blue(self):
        """Green harus lebih terang dari blue dengan intensitas sama."""
        green_img = self._make_rgb(3, 3, r=0, g=200, b=0)
        blue_img  = self._make_rgb(3, 3, r=0, g=0,   b=200)
        g_gray    = convert_to_grayscale(green_img)
        b_gray    = convert_to_grayscale(blue_img)
        assert g_gray[0, 0] > b_gray[0, 0]

    def test_rec709_sum_to_255_for_white(self):
        """Koefisien Rec.709 harus menjumlahkan ke ~1.0."""
        coeff_sum = 0.2126 + 0.7152 + 0.0722
        assert abs(coeff_sum - 1.0) < 1e-4

    # ── Validasi input ───────────────────────────────────────────────────────

    def test_raises_on_2d_input(self):
        """Gambar grayscale (H,W) tanpa channel harus raise ValueError."""
        img_2d = np.zeros((10, 10), dtype=np.uint8)
        with pytest.raises(ValueError):
            convert_to_grayscale(img_2d)

    def test_raises_on_wrong_channel(self):
        """Gambar dengan 2 channel harus raise ValueError."""
        img_2ch = np.zeros((10, 10, 2), dtype=np.uint8)
        with pytest.raises(ValueError):
            convert_to_grayscale(img_2ch)

    def test_rgba_raises(self):
        """RGBA (4 channel) harus raise ValueError."""
        img_rgba = np.zeros((5, 5, 4), dtype=np.uint8)
        with pytest.raises(ValueError):
            convert_to_grayscale(img_rgba)

    # ── Konsistensi ──────────────────────────────────────────────────────────

    def test_same_input_same_output(self):
        """Output deterministik — input sama → output sama."""
        img = np.random.randint(0, 256, (15, 15, 3), dtype=np.uint8)
        assert np.array_equal(
            convert_to_grayscale(img),
            convert_to_grayscale(img),
        )

    def test_uniform_image_is_uniform(self):
        """Gambar dengan warna seragam → output grayscale juga seragam."""
        img = self._make_rgb(6, 6, r=120, g=80, b=40)
        gray = convert_to_grayscale(img)
        assert np.all(gray == gray[0, 0])

    def test_large_image(self):
        """Test dengan gambar besar (1080p)."""
        img = np.random.randint(0, 256, (1080, 1920, 3), dtype=np.uint8)
        gray = convert_to_grayscale(img)
        assert gray.shape == (1080, 1920)
        assert gray.dtype == np.uint8
