# IMAGE PREPROCESSING TOOL — Panduan Proyek Lengkap

---

## STRUKTUR FOLDER PROYEK (Source Code)

```
ImagePreprocessingTool/
│
├── main.py                          ← ENTRY POINT — jalankan ini untuk membuka GUI
├── train_ann.py                     ← Script training ANN murni NumPy (Fase 5)
├── requirements.txt                 ← Dependencies: numpy, matplotlib, pyinstaller
├── README.md                        ← Dokumentasi singkat (1 halaman)
│
├── core/                            ← LOGIKA IMAGE PROCESSING (tanpa GUI)
│   ├── __init__.py
│   ├── grayscale.py                 ← convert_to_grayscale(img_array)
│   ├── resize.py                    ← resize_average_pooling() / resize_max_pooling()
│   ├── binarize.py                  ← binarize(img_array, threshold)
│   ├── dataset.py                   ← create_dataset(folder, labels_map)
│   └── randomize.py                 ← randomize_split(dataset, train_r, val_r, test_r, seed)
│
├── gui/                             ← ANTARMUKA TKINTER
│   ├── __init__.py
│   ├── app.py                       ← AppController — layout window + routing event
│   └── panels/
│       ├── __init__.py
│       ├── step_panel.py            ← Panel navigasi 5 tahap (kiri)
│       ├── param_panel.py           ← Panel parameter dinamis per tahap (kanan atas)
│       └── log_panel.py             ← Panel log real-time + progressbar (kanan bawah)
│
├── utils/                           ← UTILITAS (file I/O, logging, validasi, threading)
│   ├── __init__.py
│   ├── file_io.py                   ← list_jpg_files(), ensure_dir(), save/load image
│   ├── logger.py                    ← Logger ke GUI widget + file .txt sekaligus
│   ├── validator.py                 ← Validasi parameter sebelum proses dimulai
│   └── worker.py                    ← ProcessingWorker(threading.Thread) + queue.Queue()
│
├── tests/                           ← UNIT TESTS (Fase 6)
│   ├── test_grayscale.py
│   ├── test_resize.py
│   ├── test_binarize.py
│   ├── test_dataset.py
│   └── test_randomize.py
│
└── dist/                            ← OUTPUT BUILD (dibuat otomatis saat PyInstaller)
    └── ImagePreprocessingTool.exe   ← Executable Windows 11
```

---

## STRUKTUR FOLDER OUTPUT (saat aplikasi dijalankan)

```
[folder_gambar_dipilih_user]/        ← Folder sumber .jpg input (dipilih via Browse)
│
├── 1_grayscale/                     ← OUTPUT TAHAP 1
│   ├── img_001.jpg                  ← Gambar grayscale
│   ├── img_002.jpg
│   └── ...
│
├── 2_resized/                       ← OUTPUT TAHAP 2
│   ├── img_001.jpg                  ← Gambar hasil resize (pooling)
│   ├── img_002.jpg
│   └── ...
│
├── 3_binary/                        ← OUTPUT TAHAP 3
│   ├── [kelas_1]/                   ← Subfolder per kelas (untuk labeling Tahap 4)
│   │   ├── img_001.jpg              ← Gambar biner (piksel 0 atau 255)
│   │   └── ...
│   └── [kelas_2]/
│       └── ...
│
├── 4_dataset/                       ← OUTPUT TAHAP 4
│   ├── dataset.csv                  ← [label, pixel_0, pixel_1, ..., pixel_N]
│   └── dataset.npy                  ← Format binary NumPy untuk loading cepat
│
├── 5_randomized/                    ← OUTPUT TAHAP 5
│   ├── train/
│   │   ├── train.csv
│   │   └── train.npy
│   ├── val/
│   │   ├── val.csv
│   │   └── val.npy
│   └── test/
│       ├── test.csv
│       └── test.npy
│
└── preprocessing_log.txt            ← Log seluruh aktivitas (timestamp + status)
```

---

## ALUR RUNNING — PANDUAN STEP BY STEP

### A. Prerequisites

| Item | Versi | Keterangan |
|------|-------|------------|
| Python | 3.10+ | Download dari python.org |
| pip | latest | Biasanya sudah termasuk bersama Python |
| OS | Windows 11 64-bit | Untuk build .exe; development bisa di OS lain |

---

### B. Setup Pertama Kali (Instalasi Dependencies)

```bash
# 1. Clone atau ekstrak folder proyek
cd ImagePreprocessingTool/

# 2. Install dependencies (pilih salah satu cara)
pip install numpy matplotlib pyinstaller

# Atau gunakan requirements.txt
pip install -r requirements.txt
```

**Isi requirements.txt:**
```
numpy>=1.24.0
matplotlib>=3.7.0
pyinstaller>=5.13.0
```

---

### C. Menjalankan Aplikasi (Mode Development)

```bash
# Pastikan berada di root folder proyek
cd ImagePreprocessingTool/

# Jalankan aplikasi
python main.py
```

**Yang terjadi:**
1. Window GUI Tkinter terbuka (1100×720 px)
2. Klik **Browse...** → pilih folder berisi gambar .jpg
3. Counter menampilkan jumlah file .jpg yang ditemukan
4. Ikuti alur 5 tahap dari sidebar kiri:
   - [1] Grayscale → klik Start
   - [2] Resize → pilih pooling + isi Row/Col → klik Start  
   - [3] Binarize → atur threshold → klik Start
   - [4] Create Dataset → definisikan label kelas → klik Start
   - [5] Randomize → isi rasio train/val/test → klik Start
5. Cek hasil di subfolder output yang terbuat otomatis

---

### D. Menjalankan Unit Test

```bash
# Install pytest jika belum ada
pip install pytest

# Jalankan semua test
python -m pytest tests/ -v

# Jalankan test spesifik
python -m pytest tests/test_grayscale.py -v
python -m pytest tests/test_resize.py -v
python -m pytest tests/test_binarize.py -v

# Dengan laporan coverage
pip install pytest-cov
python -m pytest tests/ -v --cov=core
```

---

### E. Menjalankan Training ANN (Fase 5)

```bash
# Setelah Tahap 5 selesai dan dataset sudah ter-split
python train_ann.py --dataset /path/ke/5_randomized/ --epochs 100 --lr 0.01 --hidden 64

# Atau dengan argumen default
python train_ann.py
```

**Output yang dihasilkan:**
- Plot kurva loss & akurasi (Matplotlib window)
- Confusion matrix sederhana
- Laporan akurasi per epoch di terminal

---

### F. Build Executable .exe (Fase 7)

```bash
# Build single .exe untuk distribusi Windows 11
pyinstaller --onefile --windowed --name ImagePreprocessingTool main.py

# Output: dist/ImagePreprocessingTool.exe
# File ini bisa dijalankan di Windows 11 tanpa Python terinstal
```

**Catatan build:**
- Proses build memakan ~5-10 menit pertama kali
- File .exe ukurannya ~50-100 MB (NumPy + Matplotlib ter-bundle)
- Uji .exe di mesin Windows 11 yang bersih (tanpa Python) sebelum distribusi

---

## ALUR PIPELINE PREPROCESSING (Ringkasan)

```
[Input: folder .jpg]
        │
        ▼
┌─────────────────┐
│  TAHAP 1        │  core/grayscale.py
│  Grayscale      │  Y = 0.2126R + 0.7152G + 0.0722B
│  (otomatis)     │  Output → /1_grayscale/
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TAHAP 2        │  core/resize.py
│  Resize         │  Average Pooling ATAU Max Pooling (NumPy)
│  [Row, Col]     │  Output → /2_resized/
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TAHAP 3        │  core/binarize.py
│  Binarize       │  Piksel > threshold → 255, ≤ threshold → 0
│  [threshold]    │  Output → /3_binary/
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TAHAP 4        │  core/dataset.py
│  Create Dataset │  Flatten 1D + labeling → dataset.csv & dataset.npy
│  [label kelas]  │  Output → /4_dataset/
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TAHAP 5        │  core/randomize.py
│  Randomize      │  Shuffle + split train/val/test
│  [rasio split]  │  Output → /5_randomized/train/ val/ test/
└────────┬────────┘
         │
         ▼
[Output: Dataset siap untuk training ANN]
```

---

## FASE DEVELOPMENT (Roadmap)

| Fase | Fokus | Deliverable |
|------|-------|-------------|
| ✅ Fase 1 | Requirements & Analisis | Dokumen FR/NFR + Tech Stack |
| ✅ Fase 2 | Arsitektur & UI/UX | Arsitektur modul + Mockup GUI |
| 🔲 Fase 3 | Core Processing | core/*.py + unit test |
| 🔲 Fase 4 | GUI Tkinter | gui/app.py + semua panel |
| 🔲 Fase 5 | Training ANN | train_ann.py + kurva training |
| 🔲 Fase 6 | Testing & QA | Test report + edge case |
| 🔲 Fase 7 | Build & Packaging | .exe + README + user guide |
| 🔲 Fase 8 | Demo & Handoff | Presentasi + serah terima |

---

*Dokumen ini merupakan panduan referensi untuk seluruh tim development. Versi: 1.0 | Fase 1 & 2 selesai.*
