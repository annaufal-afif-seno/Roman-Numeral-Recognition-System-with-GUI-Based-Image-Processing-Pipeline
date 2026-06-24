"""
tests/test_resize.py
====================
Unit test untuk core/resize.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.resize import resize_average_pooling, resize_max_pooling


def make_gray(h, w, fill=128):
    return np.full((h, w), fill, dtype=np.uint8)


def make_gradient(h, w):
    """Gambar dengan gradient horizontal 0-255."""
    row = np.linspace(0, 255, w, dtype=np.uint8)
    return np.tile(row, (h, 1))


class TestAveragePooling:

    def test_output_shape(self):
        img = make_gray(64, 64)
        out = resize_average_pooling(img, 8, 8)
        assert out.shape == (8, 8)

    def test_output_dtype_uint8(self):
        img = make_gray(32, 32)
        out = resize_average_pooling(img, 4, 4)
        assert out.dtype == np.uint8

    def test_uniform_image_unchanged_value(self):
        """Gambar seragam → semua piksel output bernilai sama."""
        img = make_gray(40, 40, fill=100)
        out = resize_average_pooling(img, 5, 5)
        assert np.all(out == 100)

    def test_2x2_known_values(self):
        """
        Gambar 4×4 → 2×2 dengan pooling 2×2.
        Blok kiri atas: [[0,0],[0,0]] → mean=0
        Blok kanan atas: [[100,100],[100,100]] → mean=100
        Blok kiri bawah: [[200,200],[200,200]] → mean=200
        Blok kanan bawah: [[255,255],[255,255]] → mean=255
        """
        img = np.array([
            [  0,   0, 100, 100],
            [  0,   0, 100, 100],
            [200, 200, 255, 255],
            [200, 200, 255, 255],
        ], dtype=np.uint8)
        out = resize_average_pooling(img, 2, 2)
        expected = np.array([[0, 100], [200, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(out, expected)

    def test_average_is_mean(self):
        """Average pooling harus menghasilkan rata-rata blok."""
        img = np.array([
            [10, 20, 30, 40],
            [10, 20, 30, 40],
        ], dtype=np.uint8)
        # Resize ke (1, 2): blok 2×2 kiri dan kanan
        out = resize_average_pooling(img, 1, 2)
        expected_left  = round((10+20+10+20) / 4)   # = 15
        expected_right = round((30+40+30+40) / 4)   # = 35
        assert out[0, 0] == expected_left
        assert out[0, 1] == expected_right

    def test_asymmetric_output(self):
        img = make_gray(80, 60)
        out = resize_average_pooling(img, 10, 6)
        assert out.shape == (10, 6)

    def test_output_in_range(self):
        img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        out = resize_average_pooling(img, 8, 8)
        assert out.min() >= 0
        assert out.max() <= 255


class TestMaxPooling:

    def test_output_shape(self):
        img = make_gray(64, 64)
        out = resize_max_pooling(img, 8, 8)
        assert out.shape == (8, 8)

    def test_output_dtype_uint8(self):
        img = make_gray(32, 32)
        out = resize_max_pooling(img, 4, 4)
        assert out.dtype == np.uint8

    def test_uniform_image(self):
        img = make_gray(30, 30, fill=77)
        out = resize_max_pooling(img, 3, 3)
        assert np.all(out == 77)

    def test_max_picks_largest(self):
        """
        Gambar 2×4 → 1×2. Blok kiri [[0,0],[255,0]]: max=255
        """
        img = np.array([
            [  0,   0, 50, 50],
            [255,   0, 50, 50],
        ], dtype=np.uint8)
        out = resize_max_pooling(img, 1, 2)
        assert out[0, 0] == 255
        assert out[0, 1] == 50

    def test_max_ge_average(self):
        """Max pooling harus >= average pooling untuk setiap blok."""
        img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        avg = resize_average_pooling(img, 8, 8)
        mx  = resize_max_pooling(img, 8, 8)
        assert np.all(mx >= avg)

    def test_single_pixel_output(self):
        """Resize ke 1×1 → max dari seluruh gambar."""
        img = np.random.randint(0, 200, (20, 20), dtype=np.uint8)
        img[10, 10] = 254   # piksel maksimum
        out = resize_max_pooling(img, 1, 1)
        assert out[0, 0] == img[:20, :20].max()


class TestValidation:

    def test_raises_on_zero_row(self):
        img = make_gray(32, 32)
        with pytest.raises(ValueError):
            resize_average_pooling(img, 0, 8)

    def test_raises_on_negative_col(self):
        img = make_gray(32, 32)
        with pytest.raises(ValueError):
            resize_max_pooling(img, 8, -1)

    def test_raises_row_larger_than_height(self):
        img = make_gray(10, 20)
        with pytest.raises(ValueError):
            resize_average_pooling(img, 15, 4)

    def test_raises_col_larger_than_width(self):
        img = make_gray(20, 10)
        with pytest.raises(ValueError):
            resize_max_pooling(img, 4, 15)

    def test_3d_rgb_input_handled(self):
        """3D array (H,W,3) grayscale harus diterima (channel 0 dipakai)."""
        img_3d = np.zeros((32, 32, 3), dtype=np.uint8)
        img_3d[:, :, 0] = 128
        img_3d[:, :, 1] = 128
        img_3d[:, :, 2] = 128
        out = resize_average_pooling(img_3d, 4, 4)
        assert out.shape == (4, 4)

    def test_same_size_output_equals_input(self):
        """Resize ke dimensi yang sama = kernel 1×1 = output identik."""
        img = np.random.randint(0, 256, (8, 8), dtype=np.uint8)
        avg = resize_average_pooling(img, 8, 8)
        mx  = resize_max_pooling(img, 8, 8)
        np.testing.assert_array_equal(avg, img)
        np.testing.assert_array_equal(mx,  img)
