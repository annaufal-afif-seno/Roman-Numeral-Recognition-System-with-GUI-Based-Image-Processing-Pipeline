"""
core/binarize.py
================
Tahap 3 — Binarisasi (Thresholding)

Dasar Ilmiah
------------
Binarisasi mengubah gambar grayscale menjadi gambar biner dua nilai:
piksel di atas threshold → 255 (putih / foreground)
piksel di bawah/sama threshold → 0   (hitam / background)

    B(x,y) = 255  jika G(x,y) > T
    B(x,y) = 0    jika G(x,y) ≤ T

Di mana T adalah nilai threshold yang dipilih.

**Mode 1: Manual Threshold**
User memasukkan nilai T ∈ [0, 255] secara eksplisit.
Sederhana namun efektif untuk gambar dengan kondisi pencahayaan seragam.

**Mode 2: Otsu's Method (otomatis, default)**
Algoritma Otsu (1979) mencari threshold T* yang memaksimalkan
*between-class variance* (varians antar kelas) dari distribusi histogram:

    σ²_B(T) = w₀(T) · w₁(T) · [μ₀(T) - μ₁(T)]²

Di mana:
  - w₀, w₁  = probabilitas kelas background dan foreground
  - μ₀, μ₁  = rata-rata intensitas tiap kelas

Minimisasi *within-class variance* ekuivalen dengan maksimisasi
*between-class variance*, sehingga:

    T* = argmax_T σ²_B(T)

Implementasi menggunakan histogram 256-bin (NumPy) — tidak ada loop
Python per-piksel, hanya iterasi atas 256 nilai T yang mungkin.

Referensi: Otsu, N. (1979). "A threshold selection method from gray-level
histograms." IEEE Trans. Sys., Man., Cyber. 9(1): 62–66.

Input  : np.ndarray shape (H, W), dtype uint8, nilai [0, 255]
Output : np.ndarray shape (H, W), dtype uint8, nilai {0, 255}

Pipeline I/O Fase 3
-------------------
  Input  folder : <root>/2_resized/
  Output folder : <root>/3_binary/
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# ── Core functions ───────────────────────────────────────────────────────────

def compute_otsu_threshold(img_gray: np.ndarray) -> int:
    """
    Hitung threshold optimal menggunakan metode Otsu.

    Parameters
    ----------
    img_gray : np.ndarray  shape (H, W), dtype uint8

    Returns
    -------
    int  Threshold T* ∈ [0, 255]
    """
    img_gray = _ensure_grayscale_uint8(img_gray)

    # Hitung histogram 256-bin
    hist, _ = np.histogram(img_gray.ravel(), bins=256, range=(0, 255))

    total_pixels = img_gray.size
    hist_norm    = hist / total_pixels   # probabilitas per intensitas

    # Precompute cumulative sums dan cumulative means
    cum_sum  = np.cumsum(hist_norm)                          # w₀(T)
    cum_mean = np.cumsum(hist_norm * np.arange(256))         # w₀·μ₀

    global_mean = cum_mean[-1]                               # μ_total

    # Between-class variance untuk semua T sekaligus (vectorized)
    w0 = cum_sum                                             # P(background)
    w1 = 1.0 - w0                                           # P(foreground)
    mu0 = np.divide(cum_mean, w0, out=np.zeros_like(cum_mean), where=w0 > 0)
    mu1 = np.divide(global_mean - cum_mean, w1, out=np.zeros_like(cum_mean), where=w1 > 0)

    sigma_b_squared = w0 * w1 * (mu0 - mu1) ** 2            # σ²_B(T)

    # T* = argmax σ²_B
    optimal_threshold = int(np.argmax(sigma_b_squared))

    return optimal_threshold


def binarize(
    img_gray: np.ndarray,
    threshold: int | None = None,
) -> np.ndarray:
    """
    Binarisasi gambar grayscale.

    Parameters
    ----------
    img_gray  : np.ndarray  shape (H, W), dtype uint8
    threshold : int | None
        Nilai threshold [0, 255].
        Jika None, threshold dihitung otomatis dengan metode Otsu.

    Returns
    -------
    np.ndarray  shape (H, W), dtype uint8, nilai hanya {0, 255}

    Raises
    ------
    ValueError  jika threshold di luar [0, 255].
    """
    img_gray = _ensure_grayscale_uint8(img_gray)

    if threshold is None:
        T = compute_otsu_threshold(img_gray)
    else:
        T = int(threshold)
        if not (0 <= T <= 255):
            raise ValueError(
                f"Threshold harus berada di [0, 255], diterima {T}"
            )

    # Thresholding: piksel > T → 255, sisanya → 0
    # Menggunakan np.where — fully vectorized, tanpa loop Python
    binary = np.where(img_gray > T, np.uint8(255), np.uint8(0))

    return binary


def get_threshold_info(img_gray: np.ndarray, threshold: int | None = None) -> dict:
    """
    Kembalikan info threshold yang digunakan beserta statistik gambar.

    Returns
    -------
    dict {
        "threshold_value": int,
        "method": "otsu" | "manual",
        "pixel_mean": float,
        "pixel_std": float,
        "foreground_ratio": float,   ← rasio piksel putih setelah binarisasi
    }
    """
    img_gray = _ensure_grayscale_uint8(img_gray)
    method   = "manual" if threshold is not None else "otsu"
    T        = threshold if threshold is not None else compute_otsu_threshold(img_gray)

    binary         = binarize(img_gray, T)
    fg_ratio       = float(np.sum(binary == 255)) / binary.size

    return {
        "threshold_value" : T,
        "method"          : method,
        "pixel_mean"      : float(np.mean(img_gray)),
        "pixel_std"       : float(np.std(img_gray)),
        "foreground_ratio": fg_ratio,
    }


# ── Pipeline file-level ──────────────────────────────────────────────────────

def process_binarize_folder(
    input_folder: str,
    output_folder: str,
    threshold: int | None = None,       # None = Otsu otomatis
    progress_callback=None,
    log_callback=None,
) -> dict:
    """
    Baca semua .jpg dari input_folder (2_resized/),
    binarisasi, simpan ke output_folder (3_binary/).

    Parameters
    ----------
    threshold : int | None
        Jika None, setiap gambar mendapatkan threshold Otsu-nya sendiri
        (adaptive per-image). Jika int, semua gambar pakai threshold sama.

    Returns
    -------
    dict {
        "success": int, "failed": int,
        "output_folder": str,
        "thresholds_used": list[dict]   ← info threshold per file
    }
    """
    os.makedirs(output_folder, exist_ok=True)

    jpg_files = sorted([
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".jpg", ".jpeg"))
    ])

    total          = len(jpg_files)
    success        = 0
    failed         = 0
    thresholds_log = []

    for idx, filename in enumerate(jpg_files, start=1):
        src_path = os.path.join(input_folder, filename)
        dst_path = os.path.join(output_folder, filename)

        try:
            img_gray = _read_grayscale_jpg(src_path)
            info     = get_threshold_info(img_gray, threshold)
            binary   = binarize(img_gray, info["threshold_value"])

            plt.imsave(dst_path, binary, cmap="gray", vmin=0, vmax=255)

            thresholds_log.append({
                "file"     : filename,
                **info,
            })
            success += 1

            if log_callback:
                method_str = (
                    f"Otsu T={info['threshold_value']}"
                    if info["method"] == "otsu"
                    else f"Manual T={info['threshold_value']}"
                )
                log_callback(
                    f"[Binarize] ✓ {filename} [{method_str}] "
                    f"FG={info['foreground_ratio']:.1%}"
                )

        except Exception as exc:
            failed += 1
            if log_callback:
                log_callback(f"[Binarize] ✗ {filename} — {exc}")

        if progress_callback:
            progress_callback(idx, total)

    return {
        "success"         : success,
        "failed"          : failed,
        "output_folder"   : output_folder,
        "thresholds_used" : thresholds_log,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────

def _ensure_grayscale_uint8(img: np.ndarray) -> np.ndarray:
    """Pastikan array adalah (H, W) uint8."""
    if img.ndim == 3:
        if img.shape[2] in (3, 4):
            img = img[:, :, 0]   # semua channel sama (sudah grayscale)
        else:
            raise ValueError(f"Shape tidak dikenali: {img.shape}")
    if img.ndim != 2:
        raise ValueError(f"Input harus (H, W), diterima {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _read_grayscale_jpg(path: str) -> np.ndarray:
    """Baca .jpg, kembalikan (H, W) uint8."""
    img = mpimg.imread(path)
    if img.dtype != np.uint8:
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        gray = (
            0.2126 * img[:, :, 0].astype(np.float64) +
            0.7152 * img[:, :, 1].astype(np.float64) +
            0.0722 * img[:, :, 2].astype(np.float64)
        )
        return np.clip(np.round(gray), 0, 255).astype(np.uint8)
    return img
