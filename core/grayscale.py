"""
core/grayscale.py
=================
Tahap 1 — Konversi RGB → Grayscale

Dasar Ilmiah
------------
Formula yang digunakan adalah standar luminance ITU-R BT.709 (Rec. 709),
yaitu standar yang dipakai di HDTV dan ruang warna sRGB modern:

    Y = 0.2126·R + 0.7152·G + 0.0722·B

Koefisien ini mencerminkan sensitivitas relatif mata manusia terhadap
panjang gelombang cahaya:
  - Hijau (G) mendapat bobot terbesar (~71.5%) karena sel cone L dan M
    pada retina paling sensitif terhadap hijau.
  - Merah (R) ~21.3%
  - Biru (B) paling kecil (~7.2%) karena luminositas biru rendah.

Dibandingkan formula rata-rata sederhana (R+G+B)/3, formula Rec.709
menghasilkan persepsi kecerahan yang jauh lebih akurat secara perceptual.

Input  : np.ndarray shape (H, W, 3), dtype uint8, nilai [0, 255]
Output : np.ndarray shape (H, W),    dtype uint8, nilai [0, 255]

Pipeline I/O Fase 3
-------------------
  Input  folder : <root_folder>/          (file .jpg asli user)
  Output folder : <root_folder>/1_grayscale/
"""

import os
import numpy as np
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


# ── Koefisien ITU-R BT.709 ──────────────────────────────────────────────────
_REC709_R = 0.2126
_REC709_G = 0.7152
_REC709_B = 0.0722


def convert_to_grayscale(img_rgb: np.ndarray) -> np.ndarray:
    """
    Konversi array gambar RGB ke grayscale menggunakan Rec.709.

    Parameters
    ----------
    img_rgb : np.ndarray
        Array gambar RGB, shape (H, W, 3), dtype uint8 atau float32 [0,1].
        Jika float32 [0,1], hasil dikembalikan dalam [0,1] float32.
        Jika uint8 [0,255], hasil dikembalikan sebagai uint8.

    Returns
    -------
    np.ndarray
        Array grayscale, shape (H, W).
        dtype mengikuti input: uint8 jika input uint8, float32 jika float.

    Raises
    ------
    ValueError
        Jika input bukan 3-channel atau dimensi tidak valid.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(
            f"Input harus berupa array (H, W, 3), "
            f"tetapi diterima shape {img_rgb.shape}"
        )

    is_uint8 = img_rgb.dtype == np.uint8

    # Konversi ke float64 untuk perhitungan presisi
    img_float = img_rgb.astype(np.float64)

    # Aplikasi formula luminance Rec.709
    # Menggunakan operasi vektor NumPy — tidak ada loop Python
    gray_float = (
        _REC709_R * img_float[:, :, 0] +   # channel R
        _REC709_G * img_float[:, :, 1] +   # channel G
        _REC709_B * img_float[:, :, 2]     # channel B
    )

    if is_uint8:
        # Clip ke [0,255] lalu konversi kembali ke uint8
        # np.clip + round menghindari floating point drift
        return np.clip(np.round(gray_float), 0, 255).astype(np.uint8)
    else:
        # Float input → float output, clip ke [0,1]
        return np.clip(gray_float / 255.0, 0.0, 1.0).astype(np.float32)


# ── Pipeline file-level (digunakan oleh GUI worker) ─────────────────────────

def process_grayscale_folder(
    input_folder: str,
    output_folder: str,
    progress_callback=None,
    log_callback=None,
) -> dict:
    """
    Baca semua .jpg dari input_folder, konversi ke grayscale,
    simpan ke output_folder.

    Parameters
    ----------
    input_folder     : str  — Folder sumber berisi file .jpg
    output_folder    : str  — Folder tujuan (dibuat otomatis jika belum ada)
    progress_callback: callable(current: int, total: int) | None
    log_callback     : callable(message: str) | None

    Returns
    -------
    dict  { "success": int, "failed": int, "output_folder": str }
    """
    os.makedirs(output_folder, exist_ok=True)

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
            # Baca .jpg via matplotlib (diizinkan di spec) → ndarray uint8
            img_rgb = _read_jpg(src_path)

            gray = convert_to_grayscale(img_rgb)

            # Simpan sebagai grayscale .jpg
            # Matplotlib imsave dengan cmap='gray' agar single-channel
            # tersimpan benar tanpa perlu PIL
            plt.imsave(dst_path, gray, cmap="gray", vmin=0, vmax=255)

            success += 1
            if log_callback:
                log_callback(f"[Grayscale] ✓ {filename}")

        except Exception as exc:
            failed += 1
            if log_callback:
                log_callback(f"[Grayscale] ✗ {filename} — {exc}")

        if progress_callback:
            progress_callback(idx, total)

    return {
        "success"       : success,
        "failed"        : failed,
        "output_folder" : output_folder,
    }


def _read_jpg(path: str) -> np.ndarray:
    """
    Baca file .jpg menggunakan matplotlib.image.imread().
    Jika hasilnya float [0,1], konversi ke uint8 [0,255].
    Jika sudah RGBA (4 channel), ambil 3 channel pertama.
    """
    img = mpimg.imread(path)

    # JPEG umumnya langsung uint8, tetapi beberapa file bisa float
    if img.dtype != np.uint8:
        img = np.clip(img * 255, 0, 255).astype(np.uint8)

    # Jika RGBA, buang channel alpha
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    # Jika sudah grayscale (H,W), expand ke (H,W,3) agar konsisten
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=2)

    return img
