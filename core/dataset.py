"""
core/dataset.py
===============
Tahap 4 — Create Dataset

Dasar Ilmiah
------------
Setelah binarisasi, setiap gambar direpresentasikan sebagai matriks biner
(H × W) dengan nilai {0, 255}. Untuk pelatihan model klasifikasi (ANN, SVM,
dll.), gambar ini di-**flatten** menjadi vektor 1D:

    x = [p₀, p₁, p₂, ..., p_{H·W-1}]

sehingga satu gambar (H=32, W=32) menjadi vektor berdimensi 1024.
Normalisasi ke [0,1] dilakukan dengan membagi 255:

    x_norm = x / 255.0

Dataset akhir disusun sebagai matriks:

    X  : shape (N, H·W)       — feature matrix (float32, [0,1])
    y  : shape (N,)            — label vector   (int, kode kelas)

Di mana N = total gambar dari semua kelas.

Format Penyimpanan
------------------
1. **dataset.npy** (binary NumPy)
   Menyimpan dict: {"X": X, "y": y, "classes": [...], "shape": (H, W)}
   Menggunakan np.save(..., allow_pickle=True) karena menyimpan dict.
   Loading cepat, ideal untuk training ANN.

2. **dataset.csv** (teks)
   Header: label,pixel_0,pixel_1,...,pixel_{H·W-1}
   Setiap baris: satu sampel.
   Readable oleh spreadsheet, mudah diinspeksi manual.

3. **metadata.json** (teks)
   Informasi kelas, dimensi, jumlah sampel — berguna untuk Fase 5.

Struktur Input (3_binary/)
--------------------------
CARA TERBAIK — Gambar diorganisir per subfolder kelas:
    3_binary/
    ├── rock/       ← label kelas 0
    │   ├── img_001.jpg
    │   └── ...
    ├── paper/      ← label kelas 1
    │   └── ...
    └── scissors/   ← label kelas 2
        └── ...

CARA ALTERNATIF — Flat (semua .jpg di root 3_binary/):
    Nama file harus mengandung nama kelas, contoh:
        rock_001.jpg, paper_002.jpg, scissors_003.jpg
    Jika nama file tidak mengandung nama kelas (misal UUID),
    file akan dibagi rata ke semua kelas secara round-robin
    dan peringatan akan ditampilkan.

Pipeline I/O Fase 3
-------------------
  Input  folder : <root>/3_binary/
  Output folder : <root>/4_dataset/
    ├── dataset.npy
    ├── dataset.csv
    └── metadata.json
"""

import os
import csv
import json
import numpy as np
import matplotlib.image as mpimg


# ── Core function ─────────────────────────────────────────────────────────────

def create_dataset(
    binary_folder: str,
    labels_map: dict | None = None,
    progress_callback=None,
    log_callback=None,
) -> tuple:
    """
    Baca semua gambar biner dari binary_folder, flatten, buat dataset.

    Parameters
    ----------
    binary_folder : str
        Path ke folder 3_binary/.
        Bisa berisi subfolder per kelas, atau .jpg langsung di root.

    labels_map : dict[str, int] | None
        Mapping nama_subfolder → kode_integer.
        Jika None, dibuat otomatis berdasarkan nama subfolder
        (diurutkan alfabetis → 0, 1, 2, ...).

    Returns
    -------
    X          : np.ndarray  shape (N, D)     float32, nilai [0,1]
    y          : np.ndarray  shape (N,)       int32
    class_names: list[str]   nama kelas sesuai kode label
    """
    # ── Deteksi struktur folder ──────────────────────────────────────────────
    subfolders = _find_class_subfolders(binary_folder)

    if not subfolders:
        # ── FLAT MODE: semua .jpg ada langsung di root folder ────────────────
        jpg_files_flat = sorted([
            f for f in os.listdir(binary_folder)
            if f.lower().endswith((".jpg", ".jpeg"))
        ])

        if labels_map is not None and len(labels_map) > 1:
            # Multi-kelas flat: coba cocokkan nama file ke nama kelas
            grouped: dict = {k: [] for k in labels_map}
            unmatched = []

            for fname in jpg_files_flat:
                stem = fname.lower().rsplit(".", 1)[0]
                matched = False
                for cls_name in labels_map:
                    if cls_name.lower() in stem:
                        grouped[cls_name].append(fname)
                        matched = True
                        break
                if not matched:
                    unmatched.append(fname)

            # ── BUG #1 FIX: Jika SEMUA file tidak cocok (nama file UUID/random),
            #         JANGAN bagi rata secara round-robin — itu menghasilkan label acak!
            #         Lempar error yang jelas dan minta user menyusun subfolder per kelas.
            if unmatched and all(len(v) == 0 for v in grouped.values()):
                class_list = list(labels_map.keys())
                raise ValueError(
                    f"[Dataset] ❌ ERROR: Semua {len(unmatched)} file memiliki nama "
                    f"yang tidak mengandung label kelas manapun "
                    f"({', '.join(class_list)}).\n"
                    f"Nama file UUID/random tidak bisa diberi label otomatis.\n\n"
                    f"SOLUSI: Susun gambar ke subfolder per kelas sebelum preprocessing:\n"
                    f"  dataset/\n"
                    f"  ├── rock/      ← isi gambar batu\n"
                    f"  ├── paper/     ← isi gambar kertas\n"
                    f"  └── scissors/  ← isi gambar gunting\n\n"
                    f"Kemudian jalankan ulang preprocessing dari Tahap 1."
                )

            # Sisa unmatched (sebagian file tidak cocok) → masuk kelas pertama
            if unmatched and labels_map:
                first_cls = next(iter(labels_map))
                if log_callback:
                    log_callback(
                        f"[Dataset] ⚠ {len(unmatched)} file tidak cocok kelas manapun, "
                        f"dimasukkan ke '{first_cls}'"
                    )
                for fname in unmatched:
                    grouped[first_cls].append(fname)

            # Susun all_files_flat dari grouped
            all_files_flat = []
            for cls_name, fnames in grouped.items():
                label = labels_map[cls_name]
                for fname in sorted(fnames):
                    all_files_flat.append((
                        os.path.join(binary_folder, fname), label, cls_name
                    ))

            class_names_flat = [
                name for name, _ in sorted(labels_map.items(), key=lambda x: x[1])
            ]

            if log_callback:
                counts = {k: len(v) for k, v in grouped.items()}
                log_callback(
                    f"[Dataset] Flat multi-kelas: {len(jpg_files_flat)} file, "
                    f"{len(labels_map)} kelas — distribusi: "
                    + ", ".join(f"{k}={v}" for k, v in counts.items())
                )

            # Baca semua file dan bangun X, y
            total = len(all_files_flat)
            if total == 0:
                raise FileNotFoundError(
                    f"Tidak ditemukan file .jpg di {binary_folder}"
                )

            samples_X = []
            samples_y = []
            expected_dim = None

            for idx, (filepath, label, cls_name) in enumerate(all_files_flat, start=1):
                try:
                    img = _read_binary_jpg(filepath)
                    if expected_dim is None:
                        expected_dim = img.size
                    elif img.size != expected_dim:
                        if log_callback:
                            log_callback(
                                f"[Dataset] ⚠ {os.path.basename(filepath)}: "
                                f"dimensi berbeda, dilewati."
                            )
                        continue
                    samples_X.append(img.ravel().astype(np.float32) / 255.0)
                    samples_y.append(label)
                    if log_callback:
                        log_callback(
                            f"[Dataset] ✓ [{cls_name}:{label}] "
                            f"{os.path.basename(filepath)}"
                        )
                except Exception as exc:
                    if log_callback:
                        log_callback(
                            f"[Dataset] ✗ {os.path.basename(filepath)} — {exc}"
                        )
                if progress_callback:
                    progress_callback(idx, total)

            if not samples_X:
                raise RuntimeError("Tidak ada gambar yang berhasil dimuat ke dataset.")

            return (
                np.stack(samples_X, axis=0),
                np.array(samples_y, dtype=np.int32),
                class_names_flat,
            )

        else:
            # Single-kelas / tanpa labels_map
            if labels_map is None:
                if log_callback:
                    log_callback(
                        "[Dataset] Flat mode: semua file di root = 1 kelas 'default'"
                    )
                subfolders = {"default": binary_folder}
                labels_map = {"default": 0}
            else:
                single_class = next(iter(labels_map.keys()))
                if log_callback:
                    log_callback(
                        f"[Dataset] Flat mode: semua file di root = "
                        f"1 kelas '{single_class}'"
                    )
                subfolders = {single_class: binary_folder}

    # ── SUBFOLDER MODE ───────────────────────────────────────────────────────
    # Buat labels_map jika belum ada
    if labels_map is None:
        sorted_names = sorted(subfolders.keys())
        labels_map   = {name: idx for idx, name in enumerate(sorted_names)}

    class_names = [
        name for name, _ in sorted(labels_map.items(), key=lambda x: x[1])
    ]

    # Baca semua gambar dari subfolder
    samples_X: list = []
    samples_y: list = []

    all_files = []
    for class_name, class_folder in subfolders.items():
        if class_name not in labels_map:
            if log_callback:
                log_callback(
                    f"[Dataset] ⚠ Subfolder '{class_name}' "
                    f"tidak ada di labels_map, dilewati."
                )
            continue
        label = labels_map[class_name]
        jpgs  = sorted([
            f for f in os.listdir(class_folder)
            if f.lower().endswith((".jpg", ".jpeg"))
        ])
        for jpg in jpgs:
            all_files.append((os.path.join(class_folder, jpg), label, class_name))

    total = len(all_files)
    if total == 0:
        raise FileNotFoundError(
            f"Tidak ditemukan file .jpg di {binary_folder}"
        )

    expected_dim = None   # akan di-set dari gambar pertama

    for idx, (filepath, label, class_name) in enumerate(all_files, start=1):
        try:
            img = _read_binary_jpg(filepath)

            if expected_dim is None:
                expected_dim = img.size   # H * W dari gambar pertama
            elif img.size != expected_dim:
                if log_callback:
                    log_callback(
                        f"[Dataset] ⚠ {os.path.basename(filepath)}: "
                        f"dimensi {img.size} ≠ expected {expected_dim}. Dilewati."
                    )
                continue

            flat = img.ravel().astype(np.float32) / 255.0  # normalisasi [0,1]
            samples_X.append(flat)
            samples_y.append(label)

            if log_callback:
                log_callback(
                    f"[Dataset] ✓ [{class_name}:{label}] "
                    f"{os.path.basename(filepath)} dim={img.shape}"
                )

        except Exception as exc:
            if log_callback:
                log_callback(f"[Dataset] ✗ {os.path.basename(filepath)} — {exc}")

        if progress_callback:
            progress_callback(idx, total)

    if not samples_X:
        raise RuntimeError("Tidak ada gambar yang berhasil dimuat ke dataset.")

    X = np.stack(samples_X, axis=0)           # (N, D) float32
    y = np.array(samples_y, dtype=np.int32)   # (N,)   int32

    # ── BUG #2 FIX: Verifikasi normalisasi sebelum return ────────────────────
    _verify_normalization(X, log_callback)

    return X, y, class_names


# ── Pipeline file-level ──────────────────────────────────────────────────────

def process_dataset_folder(
    input_folder: str,
    output_folder: str,
    labels_map: dict | None = None,
    progress_callback=None,
    log_callback=None,
    output_formats: list[str] | None = None,
) -> dict:
    """
    Buat dataset dari 3_binary/ dan simpan ke 4_dataset/.

    Parameters
    ----------
    output_formats : list[str] | None
        Format file yang akan disimpan. Pilihan: "npy", "npz", "csv".
        Jika None, default = ["npy", "csv"] (perilaku lama).

    Returns
    -------
    dict {
        "success": int, "failed": int,
        "output_folder": str,
        "n_samples": int,
        "n_features": int,
        "n_classes": int,
        "class_names": list[str],
    }
    """
    if output_formats is None:
        output_formats = ["npy", "csv"]
    output_formats = [f.lower() for f in output_formats]
    os.makedirs(output_folder, exist_ok=True)

    X, y, class_names = create_dataset(
        input_folder, labels_map, progress_callback, log_callback
    )

    n_samples, n_features = X.shape
    n_classes             = len(class_names)

    # ── Deteksi dimensi gambar (H, W) untuk keperluan validasi/visualisasi ───
    image_shape = _detect_image_shape(input_folder, n_features)

    # ── BUG #4 CHECK: Periksa jumlah sampel minimum per kelas ───────────────
    # ANN membutuhkan minimal 100-200 sampel per kelas untuk bisa generalisasi.
    # Dengan <50 sampel total untuk 3 kelas, model hanya bisa menebak acak
    # (baseline = 33.3% untuk 3 kelas), bahkan lebih buruk dari random.
    MIN_SAMPLES_PER_CLASS = 100
    CRITICAL_MIN = 30   # di bawah ini, training tidak akan menghasilkan apapun

    samples_per_class = {}
    for cls_idx, cls_name in enumerate(class_names):
        count = int(np.sum(y == cls_idx))
        samples_per_class[cls_name] = count

    total_samples_per_class = n_samples // n_classes if n_classes > 0 else 0
    min_class_count = min(samples_per_class.values()) if samples_per_class else 0

    if log_callback:
        log_callback(f"[Dataset] Distribusi sampel per kelas: " +
                     ", ".join(f"{k}={v}" for k, v in samples_per_class.items()))

    if min_class_count < CRITICAL_MIN:
        msg = (
            f"[Dataset] ❌ BUG #4 — DATASET TERLALU KECIL!\n"
            f"  Kelas dengan sampel terkecil: {min_class_count} sampel.\n"
            f"  Minimal KRITIS: {CRITICAL_MIN} sampel/kelas.\n"
            f"  Dengan {n_samples} total sampel untuk {n_classes} kelas, "
            f"model TIDAK BISA belajar — hasilnya setara tebakan acak "
            f"(baseline {100.0/n_classes:.1f}% untuk {n_classes} kelas).\n"
            f"  SOLUSI: Tambah gambar ke minimal {MIN_SAMPLES_PER_CLASS} per kelas "
            f"(idealnya 200+)."
        )
        if log_callback:
            log_callback(msg)
        else:
            print(msg)
    elif min_class_count < MIN_SAMPLES_PER_CLASS:
        msg = (
            f"[Dataset] ⚠ BUG #4 PERINGATAN — Dataset kecil!\n"
            f"  Sampel per kelas: {samples_per_class}.\n"
            f"  Rekomendasi minimal: {MIN_SAMPLES_PER_CLASS} sampel/kelas untuk ANN.\n"
            f"  Akurasi mungkin tidak representatif dengan data ini."
        )
        if log_callback:
            log_callback(msg)
        else:
            print(msg)

    # ── Simpan dataset.npy ───────────────────────────────────────────────────
    saved_files = []
    if "npy" in output_formats:
        npy_path = os.path.join(output_folder, "dataset.npy")
        np.save(npy_path, {"X": X, "y": y, "classes": class_names, "shape": image_shape},
                allow_pickle=True)
        saved_files.append("dataset.npy")

    # ── Simpan dataset.npz ───────────────────────────────────────────────────
    if "npz" in output_formats:
        npz_path = os.path.join(output_folder, "dataset.npz")
        np.savez_compressed(
            npz_path, X=X, y=y,
            classes=np.array(class_names, dtype=object),
            shape=np.array(image_shape, dtype=np.int64),
        )
        saved_files.append("dataset.npz")

    # ── Simpan dataset.csv ───────────────────────────────────────────────────
    if "csv" in output_formats:
        csv_path = os.path.join(output_folder, "dataset.csv")
        _save_csv(csv_path, X, y, n_features)
        saved_files.append("dataset.csv")

    # ── Simpan metadata.json ─────────────────────────────────────────────────
    meta_path = os.path.join(output_folder, "metadata.json")
    metadata  = {
        "n_samples"  : int(n_samples),
        "n_features" : int(n_features),
        "n_classes"  : int(n_classes),
        "class_names": class_names,
        "labels_map" : {c: int(i) for i, c in enumerate(class_names)},
        "shape"      : list(image_shape),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if log_callback:
        log_callback(
            f"[Dataset] ✅ Selesai: {n_samples} sampel × {n_features} fitur, "
            f"{n_classes} kelas."
        )
        log_callback(f"[Dataset] Format disimpan: {', '.join(saved_files)}")
        log_callback(f"[Dataset] Disimpan ke: {output_folder}")

    return {
        "success"           : n_samples,
        "failed"            : 0,
        "output_folder"     : output_folder,
        "n_samples"         : int(n_samples),
        "n_features"        : int(n_features),
        "n_classes"         : int(n_classes),
        "class_names"       : class_names,
        "samples_per_class" : samples_per_class,   # BUG #4 info
        "output_formats"    : output_formats,
        "saved_files"       : saved_files,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────

def _detect_image_shape(binary_folder: str, n_features: int) -> tuple:
    """
    Deteksi dimensi (H, W) gambar dari folder 3_binary/ untuk disimpan
    bersama dataset (dibutuhkan saat reshape vektor fitur kembali
    menjadi gambar, mis. pada Tahap 7 — Validasi Model).

    Strategi
    --------
    1. Cari .jpg pertama (subfolder atau root) dan baca shape-nya.
    2. Jika gagal / tidak ditemukan, fallback ke faktorisasi mendekati
       persegi dari n_features (mis. 1024 → 32×32).
    """
    try:
        for entry in sorted(os.scandir(binary_folder), key=lambda e: e.name):
            if entry.is_dir():
                for f in sorted(os.listdir(entry.path)):
                    if f.lower().endswith((".jpg", ".jpeg")):
                        img = _read_binary_jpg(os.path.join(entry.path, f))
                        return (int(img.shape[0]), int(img.shape[1]))
            elif entry.is_file() and entry.name.lower().endswith((".jpg", ".jpeg")):
                img = _read_binary_jpg(entry.path)
                return (int(img.shape[0]), int(img.shape[1]))
    except Exception:
        pass

    # Fallback: faktorisasi mendekati persegi
    sq = int(n_features ** 0.5)
    for h in range(sq, 0, -1):
        if n_features % h == 0:
            return (h, n_features // h)
    return (1, n_features)


def _find_class_subfolders(root: str) -> dict:
    """
    Cari subfolder di dalam root. Kembalikan {nama_subfolder: path_absolut}.
    Jika tidak ada subfolder, kembalikan dict kosong.
    """
    subfolders = {}
    for entry in os.scandir(root):
        if entry.is_dir():
            subfolders[entry.name] = entry.path
    return subfolders


def _save_csv(csv_path: str, X: np.ndarray, y: np.ndarray, n_features: int):
    """Tulis dataset.csv dengan header label,pixel_0,...,pixel_N."""
    header = ["label"] + [f"pixel_{i}" for i in range(n_features)]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for feat_row, label in zip(X, y):
            # Simpan float dengan 6 desimal untuk efisiensi ruang
            row = [int(label)] + [f"{v:.6f}" for v in feat_row]
            writer.writerow(row)


def _read_binary_jpg(path: str) -> np.ndarray:
    """
    Baca gambar biner .jpg, kembalikan (H, W) uint8.
    Gambar biner valid memiliki piksel ≈ {0, 255}.

    BUG #2 FIX: Normalisasi eksplisit ke uint8 {0, 255} terlepas dari
    format file asli. matplotlib.image.imread mengembalikan float32 [0,1]
    untuk PNG dan uint8 [0,255] untuk JPEG — kita pastikan selalu uint8.
    """
    img = mpimg.imread(path)

    # ── Normalisasi dtype ke uint8 ────────────────────────────────────────────
    # mpimg.imread:
    #   - JPEG/BMP → uint8 [0, 255]  ✓ tidak perlu konversi
    #   - PNG      → float32 [0, 1]  ← PERLU dikalikan 255 dulu
    if img.dtype == np.float32 or img.dtype == np.float64:
        # Nilai float [0,1] → uint8 [0,255]
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        # Tipe lain (uint16, dll) → rescale ke uint8
        img = np.clip(img.astype(np.float64) / img.max() * 255, 0, 255).astype(np.uint8)

    if img.ndim == 3:
        img = img[:, :, 0]   # ambil satu channel saja (gambar sudah grayscale/biner)

    # ── BUG #2 VERIFICATION: Pastikan nilai piksel adalah {0, 255} ──────────
    # Gambar biner yang valid hanya boleh memiliki 2 nilai unik.
    # Karena kompresi JPEG bisa memperkenalkan artefak, kita threshold ulang.
    unique_vals = np.unique(img)
    if len(unique_vals) > 2:
        # Re-threshold: piksel > 127 → 255, lainnya → 0
        img = np.where(img > 127, np.uint8(255), np.uint8(0))

    return img


def _verify_normalization(X: np.ndarray, log_callback=None) -> bool:
    """
    BUG #2 FIX: Verifikasi bahwa nilai X setelah normalisasi adalah {0.0, 1.0}.
    
    Setelah dibagi 255, nilai harus berkisar antara 0.0 dan 1.0.
    Jika masih {0.0, 255.0}, artinya normalisasi gagal.
    
    Returns True jika valid, False jika ada masalah.
    """
    x_min = float(X.min())
    x_max = float(X.max())

    if x_max > 1.0:
        msg = (
            f"[Dataset] ❌ NORMALISASI GAGAL: nilai piksel X masih dalam range "
            f"[{x_min:.1f}, {x_max:.1f}] — seharusnya [0.0, 1.0].\n"
            f"Kemungkinan bug: pembagian /255.0 tidak diterapkan."
        )
        if log_callback:
            log_callback(msg)
        else:
            print(msg)
        return False

    if x_min < 0.0:
        msg = f"[Dataset] ⚠ Nilai piksel negatif ditemukan: min={x_min:.4f}"
        if log_callback:
            log_callback(msg)
        else:
            print(msg)

    unique_approx = set(np.round(np.unique(X), 4).tolist())
    if log_callback:
        log_callback(
            f"[Dataset] ✓ Normalisasi OK: X range=[{x_min:.4f}, {x_max:.4f}], "
            f"nilai unik (sample): {sorted(list(unique_approx))[:5]}"
        )
    return True