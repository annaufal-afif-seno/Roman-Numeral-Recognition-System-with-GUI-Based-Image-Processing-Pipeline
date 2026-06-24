"""
utils/file_io.py
================
Utilitas I/O file untuk ImagePreprocessingTool.

Tanggung Jawab
--------------
- Enumerasi file .jpg valid dari folder
- Pembuatan direktori output secara aman
- Kalkulasi path subfolder output (1_grayscale/, dst.)
- Validasi folder sebelum pipeline dimulai
"""

import os


# ── Konstanta nama subfolder output ──────────────────────────────────────────
STEP_SUBFOLDERS = {
    1: "1_grayscale",
    2: "2_resized",
    3: "3_binary",
    4: "4_dataset",
    5: "5_randomized",
}


def list_jpg_files(folder: str) -> list[str]:
    """
    Daftar semua file .jpg / .jpeg di dalam folder (tidak rekursif).

    Parameters
    ----------
    folder : str  — Path folder yang akan di-scan.

    Returns
    -------
    list[str]  — Daftar nama file (bukan path penuh), diurutkan alfabet.

    Raises
    ------
    FileNotFoundError  jika folder tidak ada.
    NotADirectoryError jika path bukan folder.
    """
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder tidak ditemukan: {folder}")
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Path bukan folder: {folder}")

    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg"))
    ])


def ensure_dir(path: str) -> str:
    """
    Buat direktori beserta parent-nya jika belum ada.

    Parameters
    ----------
    path : str  — Path direktori yang akan dibuat.

    Returns
    -------
    str  — Path yang sama (untuk chaining).
    """
    os.makedirs(path, exist_ok=True)
    return path


def get_step_output_folder(root_folder: str, step: int) -> str:
    """
    Bangun path folder output untuk tahap tertentu.

    Parameters
    ----------
    root_folder : str  — Folder sumber gambar (dipilih user).
    step        : int  — Nomor tahap (1–5).

    Returns
    -------
    str  — Path absolut folder output tahap tersebut.

    Examples
    --------
    >>> get_step_output_folder("C:/images", 1)
    'C:/images/1_grayscale'
    >>> get_step_output_folder("C:/images", 4)
    'C:/images/4_dataset'
    """
    if step not in STEP_SUBFOLDERS:
        raise ValueError(f"step harus 1–5, diterima {step}")
    return os.path.join(root_folder, STEP_SUBFOLDERS[step])


def count_jpg_files(folder: str) -> int:
    """
    Hitung jumlah file .jpg di folder. Kembalikan 0 jika folder tidak ada.
    """
    try:
        return len(list_jpg_files(folder))
    except (FileNotFoundError, NotADirectoryError):
        return 0


def get_sample_jpg(folder: str, n: int = 3) -> list[str]:
    """
    Ambil hingga `n` path gambar .jpg pertama dari folder untuk preview.

    Returns
    -------
    list[str]  — List path absolut (kosong jika folder tidak ada/kosong).
    """
    try:
        files = list_jpg_files(folder)
        return [os.path.join(folder, f) for f in files[:n]]
    except (FileNotFoundError, NotADirectoryError):
        return []
