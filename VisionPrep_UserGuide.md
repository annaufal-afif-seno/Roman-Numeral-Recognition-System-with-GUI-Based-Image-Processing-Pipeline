# Vision Prep — Panduan Pengguna
## Image Preprocessing & Dataset Builder  |  Versi 1.0

---

## Tentang Vision Prep

**Vision Prep** adalah aplikasi desktop Windows 11 untuk mempersiapkan dataset gambar secara ilmiah bagi pelatihan model Computer Vision berbasis Artificial Neural Network (ANN). Seluruh operasi pemrosesan citra diimplementasi murni menggunakan NumPy tanpa library eksternal tambahan, sehingga hasil yang dihasilkan transparan, reproducible, dan dapat diaudit secara matematis.

### Spesifikasi Teknis

| Aspek | Keterangan |
|---|---|
| Platform | Windows 11 (64-bit) |
| Format gambar input | `.jpg` / `.jpeg` |
| Library inti | Python 3.10+, NumPy ≥ 1.24, Matplotlib ≥ 3.7 |
| GUI Framework | Tkinter (Python stdlib) |
| Distribusi | Single executable `.exe` (PyInstaller) |
| Instalasi Python | Tidak diperlukan di mesin pengguna |

---

## Instalasi

### Opsi A — Menggunakan Installer (Direkomendasikan)

1. Unduh file `VisionPrep_v1.0_Setup.exe`
2. Klik dua kali untuk menjalankan installer
3. Ikuti wizard instalasi:
   - Pilih direktori instalasi (default: `C:\Program Files\Vision Prep\`)
   - Centang "Buat shortcut di Desktop" jika diinginkan
   - Klik **Install**
4. Setelah selesai, klik **Finish** — Vision Prep akan terbuka otomatis

> **Catatan keamanan:** Jika Windows SmartScreen memblokir installer, klik "More info" → "Run anyway". Ini adalah false-positive umum pada aplikasi baru yang belum memiliki code signing certificate.

### Opsi B — Langsung dari Executable

1. Unduh file `VisionPrep.exe`
2. Letakkan di folder mana pun (misalnya `C:\Tools\VisionPrep\`)
3. Klik dua kali untuk menjalankan — tidak perlu instalasi

---

## Antarmuka Pengguna

```
┌─────────────────────────────────────────────────────────────┐
│  ◈ Vision Prep  v1.0      [⊞ Browse Folder]  /path/folder   │  ← Top Bar
├────────────────┬────────────────────────────────────────────┤
│                │                                            │
│  ① Grayscale  │   PARAMETER PANEL                          │
│  ② Resize     │   (berubah sesuai tahap yang dipilih)      │  ← Content
│  ③ Binarize   │                                            │
│  ④ Dataset    │                                            │
│  ⑤ Randomize  │                                            │
│                ├────────────────────────────────────────────┤
│  [▶ Start]    │   LOG & PROGRESS                           │  ← Log Panel
└────────────────┴────────────────────────────────────────────┘
```

**Panel Kiri — Navigasi Tahap:** Klik salah satu dari 5 tahap untuk memilihnya. Ikon ✓ hijau muncul setelah tahap berhasil diselesaikan.

**Panel Kanan Atas — Parameter:** Menampilkan input yang relevan untuk tahap yang sedang aktif.

**Panel Kanan Bawah — Log:** Menampilkan pesan status real-time berwarna dan progress bar per file.

---

## Alur Kerja: 5 Tahap Pipeline

### Tahap 1 — Grayscale

**Tujuan:** Konversi gambar RGB menjadi grayscale untuk mengurangi dimensi data dari 3 channel menjadi 1 channel.

**Dasar ilmiah:** Formula luminance ITU-R BT.709 (standar HDTV):

```
Y = 0.2126·R + 0.7152·G + 0.0722·B
```

Koefisien mencerminkan sensitivitas mata manusia: sel cone L dan M pada retina paling sensitif terhadap hijau (~71.5%), merah (~21.3%), dan biru paling rendah (~7.2%). Formula ini menghasilkan persepsi kecerahan yang lebih akurat dibanding rata-rata sederhana `(R+G+B)/3`.

**Input:** Folder gambar `.jpg` yang dipilih via tombol Browse
**Output:** Folder `1_grayscale/` — satu file `.jpg` grayscale per gambar input
**Parameter user:** Tidak ada (otomatis)

**Cara pakai:**
1. Klik Browse, pilih folder berisi gambar `.jpg`
2. Pilih **Grayscale** di panel kiri
3. Klik **▶ Start**
4. Pantau progress di panel log

---

### Tahap 2 — Resize

**Tujuan:** Menyeragamkan ukuran semua gambar menjadi dimensi yang sama (prerequisit untuk flattening ke vektor 1D pada tahap dataset).

**Dasar ilmiah:** Dua metode pooling tersedia:

**Average Pooling:**
Gambar dibagi menjadi blok non-overlapping berukuran `(H_in/Row) × (W_in/Col)`. Nilai output setiap blok adalah rata-rata aritmetik:

```
P_out(i,j) = (1 / (kH·kW)) · Σ P_in(i·kH + m, j·kW + n)
```

Menghasilkan gambar yang lebih halus (smooth), cocok untuk tekstur gradual.

**Max Pooling:**
Nilai output adalah nilai maksimum dalam setiap blok:

```
P_out(i,j) = max{ P_in(i·kH + m, j·kW + n) | 0≤m<kH, 0≤n<kW }
```

Mempertahankan fitur terang/dominan, cocok untuk deteksi tepi dan tekstur tajam.

**Input:** Folder `1_grayscale/`
**Output:** Folder `2_resized/`
**Parameter user:**
- **Metode:** Average Pooling / Max Pooling (RadioButton)
- **Row:** Jumlah baris pixel output (bilangan bulat positif)
- **Col:** Jumlah kolom pixel output (bilangan bulat positif)

> **Contoh:** Input 640×480 px, Row=32, Col=32 → kernel size 20×15, output 32×32 px

---

### Tahap 3 — Binarize

**Tujuan:** Konversi gambar grayscale menjadi gambar biner (nilai piksel 0 atau 1) untuk menyederhanakan representasi data dan menonjolkan objek dari latar belakang.

**Dasar ilmiah:** Global thresholding:

```
B(x,y) = 1  jika  I(x,y) ≥ T
          0  jika  I(x,y) < T
```

di mana `T` adalah nilai threshold yang diinput pengguna (0–255). Nilai T optimal bervariasi per dataset:
- **T rendah (< 100):** Mempertahankan lebih banyak piksel sebagai foreground
- **T tinggi (> 150):** Hanya piksel sangat terang yang menjadi foreground
- **T = 128:** Titik tengah — titik awal yang baik untuk eksplorasi

Sebagai referensi, **Otsu's method** menghitung T optimal secara otomatis dengan memaksimalkan variansi antar-kelas, namun Vision Prep memberi kontrol penuh kepada pengguna agar parameter dapat disesuaikan dengan karakteristik dataset.

**Input:** Folder `2_resized/`
**Output:** Folder `3_binary/`
**Parameter user:**
- **Threshold:** Nilai integer 0–255 (default: 128)

---

### Tahap 4 — Create Dataset

**Tujuan:** Mengorganisir semua gambar biner beserta labelnya menjadi format dataset yang dapat dibaca oleh model ANN.

**Proses:**
1. Baca semua file `.jpg` dari `3_binary/`
2. Flatten setiap gambar `(H × W)` menjadi vektor 1D `(H·W,)`
3. Pasangkan setiap vektor dengan label kelas yang diinput pengguna
4. Simpan ke dua format:
   - `dataset.csv` — untuk inspeksi manual dan kompatibilitas universal
   - `dataset.npy` — format NumPy biner, loading lebih cepat untuk training

**Format CSV:**
```
label,pixel_0,pixel_1,...,pixel_N
kucing,0,1,0,0,1,...
anjing,1,0,0,1,0,...
```

**Format NPY:** Dictionary dengan keys `X` (array float32) dan `y` (array string label).

**Input:** Folder `3_binary/`
**Output:** Folder `4_dataset/dataset.csv` dan `4_dataset/dataset.npy`
**Parameter user:**
- **Label kelas:** Daftar nama label (tombol + untuk menambah, − untuk hapus)

> **Penting:** Jumlah label harus sesuai dengan jumlah subkelas dalam dataset Anda. Pastikan gambar per kelas diletakkan dalam subfolder bernama sama dengan labelnya.

---

### Tahap 5 — Randomize

**Tujuan:** Mengacak urutan dataset dan membaginya menjadi subset train, validation, dan test untuk memastikan generalisasi model yang baik.

**Dasar ilmiah:** Pembagian dataset (stratified split) penting untuk:
- **Mencegah data leakage:** Model tidak melihat data test selama training
- **Evaluasi jujur:** Test set yang tidak tersentuh memberikan estimasi performa generalisasi
- **Hyperparameter tuning:** Validation set digunakan untuk pemilihan hyperparameter tanpa bias terhadap test set

**Proses:**
1. Muat `dataset.npy`
2. Acak indeks dengan `numpy.random.shuffle()` (random seed reproducible)
3. Potong sesuai rasio
4. Simpan ke subfolder terpisah

**Input:** Folder `4_dataset/`
**Output:**
```
5_randomized/
├── train/   (misal 70% data)
├── val/     (misal 15% data)
└── test/    (misal 15% data)
```

**Parameter user:**
- **Train %:** Persentase data training (default: 70)
- **Val %:** Persentase validasi (default: 15)
- **Test %:** Persentase test (default: 15)

> **Aturan:** Train + Val + Test harus berjumlah tepat 100%.

---

## Struktur Folder Output

Setelah menjalankan semua 5 tahap, folder kerja akan memiliki struktur:

```
📁 [Folder Input Anda]/
│
├── 📁 1_grayscale/          ← Output Tahap 1
│   ├── image_001.jpg        (grayscale, ukuran asli)
│   └── ...
│
├── 📁 2_resized/            ← Output Tahap 2
│   ├── image_001.jpg        (grayscale, ukuran seragam Row×Col)
│   └── ...
│
├── 📁 3_binary/             ← Output Tahap 3
│   ├── image_001.jpg        (nilai piksel 0 atau 255)
│   └── ...
│
├── 📁 4_dataset/            ← Output Tahap 4
│   ├── dataset.csv          (label + vektor piksel, dapat dibuka Excel)
│   └── dataset.npy          (format NumPy, untuk training ANN)
│
├── 📁 5_randomized/         ← Output Tahap 5
│   ├── 📁 train/
│   │   └── dataset_train.npy
│   ├── 📁 val/
│   │   └── dataset_val.npy
│   └── 📁 test/
│       └── dataset_test.npy
│
└── preprocessing_log.txt    ← Log lengkap semua sesi
```

---

## Menggunakan Dataset untuk Training ANN

Setelah pipeline selesai, gunakan `train_ann.py` yang disertakan untuk melatih model ANN murni NumPy:

```bash
python train_ann.py --data ./5_randomized --epochs 50 --lr 0.01 --hidden 64 32
```

Output training mencakup:
- Kurva loss dan akurasi per epoch (Matplotlib)
- Confusion matrix pada test set
- Model tersimpan sebagai `model_weights.npy`

---

## Troubleshooting

| Masalah | Penyebab | Solusi |
|---|---|---|
| Aplikasi tidak mau terbuka | Windows SmartScreen | Klik kanan → "Run as administrator" atau "More info → Run anyway" |
| Error saat Resize | Row/Col lebih besar dari gambar | Gunakan nilai Row/Col lebih kecil dari dimensi gambar input |
| Folder kosong setelah proses | Input folder tahap sebelumnya belum dibuat | Jalankan tahap secara berurutan (1→2→3→4→5) |
| Preview tidak muncul | Matplotlib backend error | Pastikan tidak ada versi Matplotlib lain terinstall |
| Dataset.npy tidak terbaca ANN | Label tidak cocok | Periksa konsistensi label di Tahap 4 |

---

## Informasi Teknis

**Versi:** 1.0.0  
**Platform:** Windows 11 64-bit  
**Python:** 3.10+ (ter-bundle, tidak perlu diinstall terpisah)  
**NumPy:** ≥ 1.24  
**Matplotlib:** ≥ 3.7  
**Build tool:** PyInstaller 5.13+

---

*Vision Prep — Ilmiah. Transparan. Reproducible.*
