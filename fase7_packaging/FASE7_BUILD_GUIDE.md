# FASE 7 — Build & Packaging Guide
## Vision Prep v1.0

---

## Ringkasan

Fase 7 mengemas Vision Prep menjadi executable tanpa Python.

| Script | Platform | Output |
|--------|----------|--------|
| `build_windows.bat` | Windows 10/11 64-bit | `dist/VisionPrep.exe` |
| `build_unix.sh` | macOS / Linux | `dist/VisionPrep` |

---

## A. Prerequisites

| Item | Versi Minimal | Cek |
|------|--------------|-----|
| Python | 3.10+ | `python --version` |
| pip | latest | `pip --version` |
| PyInstaller | 5.13.0+ | `pyinstaller --version` |
| Tkinter | bawaan Python | `python -c "import tkinter"` |

---

## B. Cara Build

### Windows 11

```bat
cd "Vision Prep"
fase7_packaging\build_windows.bat
```

### macOS / Linux

```bash
cd "Vision Prep"
bash fase7_packaging/build_unix.sh
```

### Manual (semua platform)

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
pyinstaller VisionPrep.spec --clean --noconfirm
```

---

## C. Troubleshooting

### ModuleNotFoundError: No module named 'tkinter'
- Linux: `sudo apt-get install python3-tk`
- macOS: Reinstall Python dari python.org

### Antivirus memblokir .exe
Tambahkan `dist/VisionPrep.exe` ke whitelist. UPX sudah dinonaktifkan di spec file.

### macOS: "developer cannot be verified"
```bash
xattr -cr dist/VisionPrep
```

### Startup lambat (>10 detik)
Ubah `EXE_ONEFILE = False` di `VisionPrep.spec` untuk folder-mode.

---

## D. Konfigurasi VisionPrep.spec

| Opsi | Nilai | Deskripsi |
|------|-------|-----------|
| `EXE_ONEFILE` | `True` | Single file executable |
| `console` | `False` | Tanpa console window |
| `STRIP_DEBUG` | `True` | Hapus debug symbols |
| `UPX_COMPRESS` | `False` | UPX off (cegah false positive AV) |

---

## E. Checklist Distribusi

- [ ] `python -m pytest tests/ -v` semua PASS
- [ ] `python -m pytest tests/test_phase6_unit_core.py -v` semua PASS
- [ ] Build sukses tanpa error
- [ ] .exe berjalan di mesin tanpa Python
- [ ] 5 tahap pipeline berfungsi end-to-end
- [ ] Preview gambar muncul (Matplotlib)
- [ ] Log dan progress bar berfungsi
- [ ] Training ANN berjalan setelah pipeline selesai

---

*Versi: 2.0 | Fase 7 & 8 lengkap.*
