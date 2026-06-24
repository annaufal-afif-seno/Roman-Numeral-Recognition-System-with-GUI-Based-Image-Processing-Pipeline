"""
core/resize.py
==============
Tahap 2 — Resize via Spatial Pooling

Dasar Ilmiah
------------
Resize di sini bukan interpolasi bilinear/bicubic, melainkan
*spatial pooling* — teknik yang populer dalam arsitektur CNN (ConvNet)
untuk downsampling feature map sambil mempertahankan informasi spasial.

Dua mode yang diimplementasikan:

1. **Average Pooling (Mean Pooling)**
   Setiap blok piksel berukuran (kH × kW) digantikan oleh nilai rata-rata
   semua piksel di blok tersebut.
   
       out[i, j] = mean( in[i·kH : (i+1)·kH, j·kW : (j+1)·kW] )
   
   Karakteristik: smooth, mengurangi noise, tetap merepresentasikan
   distribusi intensitas keseluruhan blok.

2. **Max Pooling**
   Setiap blok digantikan oleh nilai maksimum (piksel paling terang).
   
       out[i, j] = max( in[i·kH : (i+1)·kH, j·kW : (j+1)·kW] )
   
   Karakteristik: mempertahankan fitur lokal paling dominan (tepi, titik
   cerah), lebih tajam namun lebih sensitif terhadap noise.

Ukuran Kernel (kH, kW)
----------------------
User memberikan target dimensi output (Row_out, Col_out).
Kernel dihitung sebagai:

    kH = floor(H_in / Row_out)
    kW = floor(W_in / Col_out)

Gambar di-crop secara simetris ke (kH·Row_out) × (kW·Col_out) sebelum
pooling agar pembagian blok selalu sempurna (tidak ada sisa piksel).

Validasi
--------
- Row_out dan Col_out harus positif.
- Row_out ≤ H_in dan Col_out ≤ W_in (tidak bisa upsample dengan pooling).
- Kernel minimal 1×1 (berarti output = input, tidak ada perubahan).

Input  : np.ndarray shape (H, W), dtype uint8, nilai [0, 255]   ← grayscale
Output : np.ndarray shape (Row_out, Col_out), dtype uint8

Pipeline I/O Fase 3
-------------------
  Input  folder : <root>/1_grayscale/
  Output folder : <root>/2_resized/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# ── Core functions ───────────────────────────────────────────────────────────

def resize_average_pooling(
    img_gray: np.ndarray,
    row_out: int,
    col_out: int,
) -> np.ndarray:
    """
    Resize gambar grayscale dengan Average Pooling.

    Parameters
    ----------
    img_gray : np.ndarray  shape (H, W), dtype uint8
    row_out  : int  — jumlah baris output
    col_out  : int  — jumlah kolom output

    Returns
    -------
    np.ndarray  shape (row_out, col_out), dtype uint8

    Raises
    ------
    ValueError  jika dimensi tidak valid.
    """
    img_gray = _validate_and_prepare(img_gray, row_out, col_out)
    h, w     = img_gray.shape
    kH       = h // row_out
    kW       = w // col_out

    # Crop agar habis dibagi kernel
    img_cropped = img_gray[: kH * row_out, : kW * col_out]

    # Reshape ke (row_out, kH, col_out, kW) lalu mean atas axis kernel
    # Tidak ada loop Python — murni operasi NumPy vectorized
    blocks = img_cropped.reshape(row_out, kH, col_out, kW)
    result = blocks.mean(axis=(1, 3))

    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def resize_max_pooling(
    img_gray: np.ndarray,
    row_out: int,
    col_out: int,
) -> np.ndarray:
    """
    Resize gambar grayscale dengan Max Pooling.

    Parameters
    ----------
    img_gray : np.ndarray  shape (H, W), dtype uint8
    row_out  : int  — jumlah baris output
    col_out  : int  — jumlah kolom output

    Returns
    -------
    np.ndarray  shape (row_out, col_out), dtype uint8

    Raises
    ------
    ValueError  jika dimensi tidak valid.
    """
    img_gray = _validate_and_prepare(img_gray, row_out, col_out)
    h, w     = img_gray.shape
    kH       = h // row_out
    kW       = w // col_out

    img_cropped = img_gray[: kH * row_out, : kW * col_out]

    # Sama dengan average pooling, tetapi ambil max bukan mean
    blocks = img_cropped.reshape(row_out, kH, col_out, kW)
    result = blocks.max(axis=(1, 3))

    return result.astype(np.uint8)


# ── Pipeline file-level ──────────────────────────────────────────────────────

def process_resize_folder(
    input_folder: str,
    output_folder: str,
    row_out: int,
    col_out: int,
    mode: str = "average",          # "average" | "max"
    progress_callback=None,
    log_callback=None,
) -> dict:
    """
    Baca semua .jpg dari input_folder (1_grayscale/),
    resize dengan pooling yang dipilih, simpan ke output_folder (2_resized/).

    Parameters
    ----------
    mode : str  "average" untuk Average Pooling, "max" untuk Max Pooling.

    Returns
    -------
    dict  { "success": int, "failed": int, "output_folder": str }
    """
    os.makedirs(output_folder, exist_ok=True)

    pool_fn = (
        resize_average_pooling if mode.lower() == "average"
        else resize_max_pooling
    )
    mode_label = "Average Pooling" if mode.lower() == "average" else "Max Pooling"

    jpg_files = sorted([
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".jpg", ".jpeg"))
    ])

    total   = len(jpg_files)
    success = 0
    failed  = 0

    for idx, filename in enumerate(jpg_files, start=1):
        src_path = os.path.join(input_folder, filename)
        dst_path = os.path.join(output_folder, filename)

        try:
            img_gray = _read_grayscale_jpg(src_path)
            resized  = pool_fn(img_gray, row_out, col_out)
            plt.imsave(dst_path, resized, cmap="gray", vmin=0, vmax=255)

            success += 1
            h_in, w_in = img_gray.shape
            if log_callback:
                log_callback(
                    f"[Resize/{mode_label}] ✓ {filename} "
                    f"({h_in}×{w_in} → {row_out}×{col_out})"
                )

        except Exception as exc:
            failed += 1
            if log_callback:
                log_callback(f"[Resize] ✗ {filename} — {exc}")

        if progress_callback:
            progress_callback(idx, total)

    return {
        "success"       : success,
        "failed"        : failed,
        "output_folder" : output_folder,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────

def _validate_and_prepare(
    img_gray: np.ndarray,
    row_out: int,
    col_out: int,
) -> np.ndarray:
    """Validasi shape, dtype, dan parameter output sebelum pooling."""
    # Jika array 3D (grayscale yang disimpan sebagai RGB), ambil satu channel
    if img_gray.ndim == 3:
        if img_gray.shape[2] in (3, 4):
            img_gray = img_gray[:, :, 0]   # semua channel identik (grayscale)
        else:
            raise ValueError(f"Shape tidak dikenali: {img_gray.shape}")

    if img_gray.ndim != 2:
        raise ValueError(
            f"Input harus grayscale (H, W), diterima shape {img_gray.shape}"
        )

    h, w = img_gray.shape

    if row_out <= 0 or col_out <= 0:
        raise ValueError(
            f"row_out ({row_out}) dan col_out ({col_out}) harus > 0"
        )
    if row_out > h:
        raise ValueError(
            f"row_out ({row_out}) > tinggi gambar ({h}). "
            f"Pooling tidak bisa melakukan upsample."
        )
    if col_out > w:
        raise ValueError(
            f"col_out ({col_out}) > lebar gambar ({w}). "
            f"Pooling tidak bisa melakukan upsample."
        )

    if img_gray.dtype != np.uint8:
        img_gray = np.clip(img_gray, 0, 255).astype(np.uint8)

    return img_gray


def _read_grayscale_jpg(path: str) -> np.ndarray:
    """Baca .jpg dan pastikan hasilnya (H, W) uint8."""
    img = mpimg.imread(path)

    if img.dtype != np.uint8:
        img = np.clip(img * 255, 0, 255).astype(np.uint8)

    if img.ndim == 3:
        # Konversi ke grayscale via Rec.709 jika masih RGB
        gray = (
            0.2126 * img[:, :, 0].astype(np.float64) +
            0.7152 * img[:, :, 1].astype(np.float64) +
            0.0722 * img[:, :, 2].astype(np.float64)
        )
        return np.clip(np.round(gray), 0, 255).astype(np.uint8)

    return img   # sudah (H, W)
