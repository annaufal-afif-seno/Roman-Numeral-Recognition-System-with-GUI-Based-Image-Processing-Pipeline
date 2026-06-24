"""
utils/validator.py
==================
Validasi semua parameter input user sebelum pipeline dijalankan.

Prinsip
-------
- Validasi terpusat: semua rule ada di satu tempat, mudah di-maintain.
- Return ValidationResult (namedtuple) — bukan raise Exception — agar
  GUI bisa menampilkan pesan yang ramah user tanpa try/except di mana-mana.
- Setiap validator mengembalikan (is_valid: bool, message: str).

Validator yang tersedia
-----------------------
- validate_input_folder  : folder ada + mengandung .jpg
- validate_resize_params : row_out, col_out valid (int > 0)
- validate_binarize_params: threshold valid (int 0–255) atau kosong (Otsu)
- validate_dataset_params : minimal 1 label kelas, nama tidak kosong
- validate_split_ratios  : train+val+test = 100, semua > 0
"""

import os
from typing import NamedTuple


class ValidationResult(NamedTuple):
    """Hasil validasi parameter."""
    is_valid: bool
    message : str


# ── Validator per tahap ───────────────────────────────────────────────────────

def validate_input_folder(folder: str) -> ValidationResult:
    """
    Validasi folder input:
    - Harus ada dan merupakan direktori.
    - Harus mengandung minimal 1 file .jpg/.jpeg.
    """
    if not folder or not folder.strip():
        return ValidationResult(False, "Folder belum dipilih.")

    if not os.path.exists(folder):
        return ValidationResult(False, f"Folder tidak ditemukan:\n{folder}")

    if not os.path.isdir(folder):
        return ValidationResult(False, f"Path bukan folder:\n{folder}")

    jpg_count = sum(
        1 for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg"))
    )
    if jpg_count == 0:
        return ValidationResult(
            False,
            f"Folder tidak mengandung file .jpg:\n{folder}\n\n"
            f"Pastikan gambar sudah ada sebelum memulai proses."
        )

    return ValidationResult(True, f"OK — {jpg_count} file .jpg ditemukan.")


def validate_step_input_folder(folder: str, step_name: str) -> ValidationResult:
    """
    Validasi folder output dari tahap sebelumnya sebagai input tahap ini.
    Digunakan untuk Tahap 2-5.

    Khusus 4_dataset (input Tahap 5): cek dataset.npy / dataset.csv,
    bukan .jpg karena output Tahap 4 adalah file numpy/csv/json.
    """
    if not os.path.exists(folder):
        return ValidationResult(
            False,
            f"Folder output tahap sebelumnya tidak ditemukan:\n{folder}\n\n"
            f"Jalankan tahap {step_name} terlebih dahulu."
        )

    # Khusus folder 4_dataset: cek keberadaan dataset.npy / dataset.npz
    if os.path.basename(folder) == "4_dataset":
        if os.path.exists(os.path.join(folder, "dataset.npy")):
            return ValidationResult(True, "OK -- dataset.npy ditemukan.")
        if os.path.exists(os.path.join(folder, "dataset.npz")):
            return ValidationResult(True, "OK -- dataset.npz ditemukan.")
        if os.path.exists(os.path.join(folder, "dataset.csv")):
            return ValidationResult(True, "OK -- dataset.csv ditemukan.")
        return ValidationResult(
            False,
            f"Folder '4_dataset' ditemukan tapi dataset.npy/npz tidak ada.\n"
            f"Jalankan Create Dataset (Tahap 4) terlebih dahulu."
        )
    if os.path.basename(folder) == "5_randomized":
        def _has_subset(name):
            return (
                os.path.exists(os.path.join(folder, name, f"{name}.npy")) or
                os.path.exists(os.path.join(folder, name, f"{name}.npz"))
            )

        if all(_has_subset(n) for n in ("train", "val", "test")):
            return ValidationResult(
                True,
                "OK -- train, val, dan test (npy/npz) ditemukan."
            )

        return ValidationResult(
            False,
            "Folder '5_randomized' ditemukan tetapi file split tidak lengkap.\n"
            "Jalankan Randomize (Tahap 5) terlebih dahulu."
        )

    jpg_count = sum(
        1 for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg"))
    )

    # Untuk Tahap 4 (dataset), input folder mungkin berisi subfolder kelas
    if jpg_count == 0:
        # Cek apakah ada subfolder dengan .jpg
        subdir_jpg = 0
        for entry in os.scandir(folder):
            if entry.is_dir():
                subdir_jpg += sum(
                    1 for f in os.listdir(entry.path)
                    if f.lower().endswith((".jpg", ".jpeg"))
                )
        if subdir_jpg == 0:
            return ValidationResult(
                False,
                f"Folder '{os.path.basename(folder)}' kosong atau tidak mengandung .jpg."
            )
        return ValidationResult(True, f"OK -- {subdir_jpg} file .jpg di subfolder kelas.")

    return ValidationResult(True, f"OK — {jpg_count} file .jpg ditemukan.")


def validate_resize_params(row_str: str, col_str: str) -> ValidationResult:
    """
    Validasi parameter resize:
    - row_out dan col_out harus bilangan bulat positif.
    - Nilai minimal = 1.
    """
    try:
        row = int(row_str.strip())
    except (ValueError, AttributeError):
        return ValidationResult(
            False, f"Nilai Row '{row_str}' bukan bilangan bulat valid."
        )

    try:
        col = int(col_str.strip())
    except (ValueError, AttributeError):
        return ValidationResult(
            False, f"Nilai Col '{col_str}' bukan bilangan bulat valid."
        )

    if row <= 0:
        return ValidationResult(False, f"Row harus > 0, diterima {row}.")
    if col <= 0:
        return ValidationResult(False, f"Col harus > 0, diterima {col}.")

    return ValidationResult(True, f"OK — target output {row}×{col} piksel.")


def validate_binarize_params(threshold_str: str) -> ValidationResult:
    """
    Validasi parameter binarisasi:
    - Boleh kosong → Otsu otomatis.
    - Jika diisi, harus integer 0–255.
    """
    if not threshold_str or not threshold_str.strip():
        return ValidationResult(True, "OK — Otsu otomatis (threshold tidak diisi).")

    try:
        t = int(threshold_str.strip())
    except (ValueError, AttributeError):
        return ValidationResult(
            False,
            f"Threshold '{threshold_str}' bukan bilangan bulat.\n"
            f"Isi nilai 0–255 atau kosongkan untuk Otsu otomatis."
        )

    if not (0 <= t <= 255):
        return ValidationResult(
            False,
            f"Threshold harus 0–255, diterima {t}.\n"
            f"Kosongkan field untuk Otsu otomatis."
        )

    return ValidationResult(True, f"OK — threshold manual T={t}.")


def validate_dataset_params(labels: list[str]) -> ValidationResult:
    """
    Validasi daftar label kelas:
    - Minimal 1 label.
    - Setiap label tidak boleh kosong atau hanya spasi.
    - Nama label tidak boleh duplikat.
    """
    if not labels:
        return ValidationResult(
            False, "Minimal 1 label kelas harus ditentukan."
        )

    stripped = [lb.strip() for lb in labels]

    empties = [i + 1 for i, lb in enumerate(stripped) if not lb]
    if empties:
        return ValidationResult(
            False,
            f"Label kelas ke-{empties} kosong. Isi nama kelas atau hapus label tersebut."
        )

    seen = set()
    for lb in stripped:
        if lb.lower() in seen:
            return ValidationResult(
                False, f"Label '{lb}' duplikat. Nama kelas harus unik."
            )
        seen.add(lb.lower())

    return ValidationResult(
        True,
        f"OK — {len(stripped)} kelas: {', '.join(stripped)}."
    )


def validate_split_ratios(
    train_str: str,
    val_str: str,
    test_str: str,
) -> ValidationResult:
    """
    Validasi rasio train/val/test:
    - Semua harus bilangan bulat ≥ 1.
    - Totalnya harus tepat 100.
    """
    def parse_int(s: str, name: str):
        try:
            v = int(s.strip())
        except (ValueError, AttributeError):
            raise ValueError(f"Rasio {name} '{s}' bukan bilangan bulat.")
        return v

    try:
        train = parse_int(train_str, "Train")
        val   = parse_int(val_str,   "Val")
        test  = parse_int(test_str,  "Test")
    except ValueError as exc:
        return ValidationResult(False, str(exc))

    if train < 1 or val < 1 or test < 1:
        return ValidationResult(
            False,
            f"Setiap rasio harus minimal 1%.\n"
            f"Diterima: train={train}, val={val}, test={test}."
        )

    total = train + val + test
    if total != 100:
        return ValidationResult(
            False,
            f"Total rasio harus 100%, saat ini {total}%.\n"
            f"(train={train} + val={val} + test={test} = {total})"
        )

    return ValidationResult(
        True,
        f"OK — train={train}% / val={val}% / test={test}%."
    )
