"""
core/randomize.py
=================
Tahap 5 — Randomize & Split Dataset

Dasar Ilmiah
------------
Pemisahan dataset (train/val/test split) adalah prosedur kritis dalam
machine learning untuk mencegah **data leakage** dan memungkinkan
evaluasi model yang tidak bias.

**Stratified vs Random Split**
Implementasi ini mendukung dua mode:

1. **Random Shuffle** (default)
   Semua sampel diacak secara global menggunakan PRNG (Pseudo-Random
   Number Generator) NumPy, kemudian dipotong sesuai rasio.
   
   Cocok untuk dataset besar dan seimbang.

2. **Stratified Shuffle**
   Shuffle dan split dilakukan *per kelas*, sehingga rasio kelas
   terjaga di setiap subset. Contoh: jika 70% kucing dan 30% anjing
   di dataset total, maka train/val/test juga memiliki rasio yang sama.
   
   Sangat penting untuk dataset imbalanced (kelas tidak seimbang).
   Diaktifkan dengan `stratified=True`.

**Rasio Split**
User memasukkan rasio train/val/test sebagai persentase integer yang
totalnya harus 100. Contoh: 70/15/15, 80/10/10, 60/20/20.

Konversi ke indeks potong:
    n_train = floor(N * train_ratio)
    n_val   = floor(N * val_ratio)
    n_test  = N - n_train - n_val     ← sisa agar totalnya persis N

**Seed Reproduktibilitas**
Seed NumPy yang sama menghasilkan split yang identik antar run.
Default seed = 42 (konvensi umum dalam riset ML).

Pipeline I/O Fase 3
-------------------
  Input  folder : <root>/4_dataset/  (dataset.npy + dataset.csv)
  Output folder : <root>/5_randomized/
    ├── train/
    │   ├── train.npy
    │   └── train.csv
    ├── val/
    │   ├── val.npy
    │   └── val.csv
    └── test/
        ├── test.npy
        └── test.csv
"""

import os
import csv
import json
import numpy as np


# ── Core function ─────────────────────────────────────────────────────────────

def randomize_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    stratified: bool = True,
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],   # (X_train, y_train)
    tuple[np.ndarray, np.ndarray],   # (X_val,   y_val)
    tuple[np.ndarray, np.ndarray],   # (X_test,  y_test)
]:
    """
    Shuffle dan split dataset menjadi train/val/test.

    Parameters
    ----------
    X           : np.ndarray  shape (N, D)   — feature matrix
    y           : np.ndarray  shape (N,)     — label vector
    train_ratio : float  ∈ (0, 1)
    val_ratio   : float  ∈ (0, 1)
    test_ratio  : float  ∈ (0, 1)
    stratified  : bool   — jika True, pertahankan distribusi kelas per split
    seed        : int    — seed PRNG untuk reproduktibilitas

    Returns
    -------
    (X_train, y_train), (X_val, y_val), (X_test, y_test)

    Raises
    ------
    ValueError  jika rasio tidak valid atau data kosong.
    """
    _validate_ratios(train_ratio, val_ratio, test_ratio)

    if X.shape[0] == 0:
        raise ValueError("Dataset kosong (0 sampel).")

    rng = np.random.default_rng(seed)   # Generator baru yang reproducible

    if stratified:
        return _stratified_split(X, y, train_ratio, val_ratio, test_ratio, rng)
    else:
        return _random_split(X, y, train_ratio, val_ratio, test_ratio, rng)


# ── Pipeline file-level ──────────────────────────────────────────────────────

def process_randomize_folder(
    input_folder: str,
    output_folder: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    stratified: bool = True,
    seed: int = 42,
    progress_callback=None,
    log_callback=None,
    output_formats: list[str] | None = None,
) -> dict:
    """
    Baca dataset dari 4_dataset/ (dataset.npy atau dataset.npz), split,
    simpan ke 5_randomized/.

    Parameters
    ----------
    train_ratio, val_ratio, test_ratio : float  nilainya antara 0 dan 1,
        totalnya harus = 1.0 (contoh: 0.70, 0.15, 0.15).

    output_formats : list[str] | None
        Format file subset yang akan disimpan. Pilihan: "npy", "npz", "csv".
        Jika None, default = ["npy", "csv"] (perilaku lama).

    Returns
    -------
    dict {
        "n_train": int, "n_val": int, "n_test": int,
        "output_folder": str,
        "split_info": dict
    }
    """
    if output_formats is None:
        output_formats = ["npy", "csv"]
    output_formats = [f.lower() for f in output_formats]

    # ── Load dataset (dataset.npy atau dataset.npz) ─────────────────────────────
    npy_path = os.path.join(input_folder, "dataset.npy")
    npz_path = os.path.join(input_folder, "dataset.npz")

    if os.path.exists(npy_path):
        if log_callback:
            log_callback(f"[Randomize] Memuat dataset dari {npy_path} ...")
        data        = np.load(npy_path, allow_pickle=True).item()
        X           = data["X"]
        y           = data["y"]
        class_names = data.get("classes", [])
        image_shape = data.get("shape")
    elif os.path.exists(npz_path):
        if log_callback:
            log_callback(f"[Randomize] Memuat dataset dari {npz_path} ...")
        data        = np.load(npz_path, allow_pickle=True)
        X           = data["X"]
        y           = data["y"]
        class_names = data["classes"].tolist() if "classes" in data else []
        image_shape = tuple(data["shape"].tolist()) if "shape" in data else None
    else:
        raise FileNotFoundError(
            f"dataset.npy / dataset.npz tidak ditemukan di {input_folder}"
        )

    if log_callback:
        log_callback(
            f"[Randomize] Dataset dimuat: {X.shape[0]} sampel × {X.shape[1]} fitur, "
            f"{len(np.unique(y))} kelas"
        )

    if progress_callback:
        progress_callback(1, 4)

    # ── Split ─────────────────────────────────────────────────────────────────
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = randomize_split(
        X, y, train_ratio, val_ratio, test_ratio,
        stratified=stratified, seed=seed,
    )

    if progress_callback:
        progress_callback(2, 4)

    # ── Simpan subset ─────────────────────────────────────────────────────────
    subsets = {
        "train": (X_train, y_train),
        "val"  : (X_val,   y_val),
        "test" : (X_test,  y_test),
    }

    for subset_name, (X_sub, y_sub) in subsets.items():
        subset_dir = os.path.join(output_folder, subset_name)
        os.makedirs(subset_dir, exist_ok=True)

        saved_files = []

        # .npy
        if "npy" in output_formats:
            npy_out = os.path.join(subset_dir, f"{subset_name}.npy")
            np.save(npy_out, {"X": X_sub, "y": y_sub, "classes": class_names, "shape": image_shape},
                    allow_pickle=True)
            saved_files.append(f"{subset_name}.npy")

        # .npz
        if "npz" in output_formats:
            npz_out = os.path.join(subset_dir, f"{subset_name}.npz")
            np.savez_compressed(
                npz_out, X=X_sub, y=y_sub,
                classes=np.array(class_names, dtype=object),
                shape=np.array(image_shape if image_shape else (0, 0), dtype=np.int64),
            )
            saved_files.append(f"{subset_name}.npz")

        # .csv
        if "csv" in output_formats:
            csv_out = os.path.join(subset_dir, f"{subset_name}.csv")
            _save_csv(csv_out, X_sub, y_sub)
            saved_files.append(f"{subset_name}.csv")

        if log_callback:
            log_callback(
                f"[Randomize] ✓ {subset_name}: {X_sub.shape[0]} sampel "
                f"→ {subset_dir} ({', '.join(saved_files)})"
            )

    if progress_callback:
        progress_callback(3, 4)

    # ── Simpan split info ─────────────────────────────────────────────────────
    split_info = {
        "seed"        : seed,
        "stratified"  : stratified,
        "train_ratio" : train_ratio,
        "val_ratio"   : val_ratio,
        "test_ratio"  : test_ratio,
        "output_formats": output_formats,
        "n_total"     : int(X.shape[0]),
        "n_train"     : int(X_train.shape[0]),
        "n_val"       : int(X_val.shape[0]),
        "n_test"      : int(X_test.shape[0]),
        "class_names" : class_names,
        "class_dist"  : _class_distribution(y_train, y_val, y_test, class_names),
    }

    info_path = os.path.join(output_folder, "split_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    if progress_callback:
        progress_callback(4, 4)

    if log_callback:
        log_callback(
            f"[Randomize] ✅ Split selesai: "
            f"train={X_train.shape[0]}, val={X_val.shape[0]}, "
            f"test={X_test.shape[0]}"
        )

    return {
    "success": int(X.shape[0]),  # total data berhasil diproses
    "failed": 0,

    "n_train": int(X_train.shape[0]),
    "n_val": int(X_val.shape[0]),
    "n_test": int(X_test.shape[0]),

    "output_folder": output_folder,
    "split_info": split_info,
    }


# ── Internal split functions ──────────────────────────────────────────────────

def _random_split(X, y, train_r, val_r, test_r, rng):
    """Global shuffle lalu potong sesuai rasio."""
    N = X.shape[0]
    indices = rng.permutation(N)

    n_train = int(np.floor(N * train_r))
    n_val   = int(np.floor(N * val_r))
    # n_test = N - n_train - n_val (sisa)

    idx_train = indices[:n_train]
    idx_val   = indices[n_train : n_train + n_val]
    idx_test  = indices[n_train + n_val :]

    return (
        (X[idx_train], y[idx_train]),
        (X[idx_val],   y[idx_val]),
        (X[idx_test],  y[idx_test]),
    )


def _stratified_split(X, y, train_r, val_r, test_r, rng):
    """Split per kelas, lalu gabungkan dan shuffle kembali."""
    classes = np.unique(y)

    all_train = []
    all_val   = []
    all_test  = []

    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        cls_indices = rng.permutation(cls_indices)   # shuffle per kelas
        n_cls       = len(cls_indices)

        n_train = max(1, int(np.floor(n_cls * train_r)))
        n_val   = max(1, int(np.floor(n_cls * val_r)))
        # Pastikan sisa untuk test
        if n_train + n_val >= n_cls:
            n_val = max(0, n_cls - n_train - 1)

        all_train.append(cls_indices[:n_train])
        all_val.append(cls_indices[n_train : n_train + n_val])
        all_test.append(cls_indices[n_train + n_val :])

    def _gather(idx_lists):
        idxs = np.concatenate(idx_lists)
        perm = rng.permutation(len(idxs))
        idxs = idxs[perm]               # shuffle final agar kelas tidak berurutan
        return X[idxs], y[idxs]

    return _gather(all_train), _gather(all_val), _gather(all_test)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _validate_ratios(train_r, val_r, test_r):
    total = train_r + val_r + test_r
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio harus = 1.0, "
            f"tetapi totalnya {total:.4f}"
        )
    for name, r in [("train", train_r), ("val", val_r), ("test", test_r)]:
        if r < 0:
            raise ValueError(f"{name}_ratio tidak boleh negatif: {r}")


def _class_distribution(y_train, y_val, y_test, class_names):
    """Hitung distribusi kelas di setiap subset untuk split_info.json."""
    dist = {}
    for split_name, y_split in [("train", y_train), ("val", y_val), ("test", y_test)]:
        split_dist = {}
        for cls_idx, cls_name in enumerate(class_names):
            count = int(np.sum(y_split == cls_idx))
            split_dist[cls_name] = count
        dist[split_name] = split_dist
    return dist


def _save_csv(csv_path: str, X: np.ndarray, y: np.ndarray):
    """Tulis subset CSV dengan header label,pixel_0,..."""
    n_features = X.shape[1]
    header = ["label"] + [f"pixel_{i}" for i in range(n_features)]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for feat_row, label in zip(X, y):
            row = [int(label)] + [f"{v:.6f}" for v in feat_row]
            writer.writerow(row)
