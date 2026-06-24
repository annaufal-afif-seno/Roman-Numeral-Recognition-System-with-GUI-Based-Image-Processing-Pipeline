# -*- mode: python ; coding: utf-8 -*-
# =============================================================================
# VisionPrep.spec
# =============================================================================
# PyInstaller spec file untuk Vision Prep v1.0
#
# Digunakan oleh PyInstaller untuk menghasilkan distributable Windows .exe.
# Lebih ekspresif & reproducible dibanding one-liner CLI karena:
#   - Semua hidden import dan data files dikontrol secara eksplisit
#   - Mudah di-commit ke version control
#   - Mendukung CI/CD pipeline
#
# Cara build:
#   pyinstaller VisionPrep.spec
#
# Output:
#   dist/VisionPrep/VisionPrep.exe   (--onedir, default)
#   dist/VisionPrep.exe              (--onefile, aktifkan EXE_ONEFILE=True)
#
# Referensi:
#   https://pyinstaller.org/en/stable/spec-files.html
# =============================================================================

import sys
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# ── Konfigurasi ───────────────────────────────────────────────────────────────
APP_NAME      = "VisionPrep"
APP_VERSION   = "1.0.0"
ENTRY_SCRIPT  = "main.py"
EXE_ONEFILE   = True    # True  → single .exe (lebih portabel, boot lebih lambat)
                         # False → folder dist/ (boot lebih cepat, mudah debug)
STRIP_DEBUG   = True     # Hapus simbol debug untuk ukuran lebih kecil
UPX_COMPRESS  = False    # UPX sering ditandai antivirus; matikan secara default

# ── Analisis source ───────────────────────────────────────────────────────────
a = Analysis(
    [ENTRY_SCRIPT],
    pathex=["."],          # Root proyek Vision Prep

    # Binaries tambahan (DLL pihak ketiga)
    binaries=[],

    # Data files non-Python yang perlu disertakan dalam bundle
    # Format: (source_path, dest_folder_dalam_bundle)
    datas=[
        # Sertakan semua submodul proyek sebagai data agar path relatif berfungsi
        # (sudah di-handle oleh pathex, tapi eksplisit lebih aman)
    ],

    # Hidden imports: modul yang tidak terdeteksi otomatis oleh PyInstaller
    # karena di-import secara dinamis atau via string.
    hiddenimports=[
        # ── NumPy internals ──────────────────────────────────────────────────
        # PyInstaller kadang melewatkan modul internal NumPy pada versi baru
        "numpy",
        "numpy.core",
        "numpy.core._multiarray_umath",
        "numpy.core._multiarray_tests",
        "numpy.lib",
        "numpy.lib.stride_tricks",
        "numpy.linalg",
        "numpy.fft",
        "numpy.random",
        "numpy.random._bounded_integers",
        "numpy.random._common",
        "numpy.random._generator",
        "numpy.random._mt19937",
        "numpy.random._pcg64",
        "numpy.random._philox",
        "numpy.random._sfc64",
        "numpy.random.mtrand",

        # ── Matplotlib internals ─────────────────────────────────────────────
        "matplotlib",
        "matplotlib.pyplot",
        "matplotlib.image",
        "matplotlib.figure",
        "matplotlib.backends",
        "matplotlib.backends.backend_tkagg",   # Backend Tkinter — WAJIB
        "matplotlib.backends.backend_agg",
        "matplotlib.backends._backend_tk",
        "matplotlib.font_manager",
        "matplotlib.colors",
        "matplotlib.cm",
        "matplotlib.patches",
        "matplotlib.ticker",

        # ── Tkinter (stdlib) ─────────────────────────────────────────────────
        "tkinter",
        "tkinter.ttk",
        "tkinter.filedialog",
        "tkinter.messagebox",
        "tkinter.scrolledtext",

        # ── Stdlib lainnya ───────────────────────────────────────────────────
        "csv",
        "json",
        "os",
        "shutil",
        "random",
        "threading",
        "queue",
        "logging",
        "datetime",
        "pathlib",

        # ── Modul proyek Vision Prep ─────────────────────────────────────────
        "core",
        "core.grayscale",
        "core.resize",
        "core.binarize",
        "core.dataset",
        "core.randomize",
        "gui",
        "gui.app",
        "gui.panels",
        "gui.panels.step_panel",
        "gui.panels.param_panel",
        "gui.panels.log_panel",
        "utils",
        "utils.file_io",
        "utils.logger",
        "utils.validator",
        "utils.worker",
        "ann",
        "ann.activations",
        "ann.layers",
        "ann.losses",
        "ann.metrics",
        "ann.network",
    ],

    # Exclude modul besar yang tidak digunakan untuk memperkecil ukuran bundle
    excludes=[
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "wx",
        "scipy",
        "pandas",
        "sklearn",
        "tensorflow",
        "torch",
        "IPython",
        "jupyter",
        "notebook",
        "setuptools",
        "pip",
        "unittest",    # Ganti dengan: tests tidak di-bundle dalam distribusi
        "test",
        "pytest",
        "doctest",
    ],

    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# ── PYZ archive (kumpulan bytecode .pyc terkompresi) ─────────────────────────
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=None,
)

# ── EXE configuration ─────────────────────────────────────────────────────────
exe = EXE(
    pyz,
    a.scripts,
    # Sertakan semua file jika --onefile, kosong jika --onedir
    a.binaries   if EXE_ONEFILE else [],
    a.zipfiles   if EXE_ONEFILE else [],
    a.datas      if EXE_ONEFILE else [],

    name           = APP_NAME,          # Output: VisionPrep.exe
    debug          = False,
    bootloader_ignore_signals = False,
    strip          = STRIP_DEBUG,
    upx            = UPX_COMPRESS,
    upx_exclude    = [],
    runtime_tmpdir = None,

    # --windowed: tidak ada console window saat .exe dijalankan
    # Ubah ke console=True selama debugging untuk melihat traceback
    console        = False,
    windowed       = True,

    # Icon file (opsional — uncomment jika file .ico tersedia)
    # icon           = "assets/visionprep.ico",

    # Metadata Windows PE (muncul di Properties > Details)
    version_file   = None,              # Gunakan version_info dict di bawah
)

# ── COLLECT (hanya relevan jika EXE_ONEFILE = False) ─────────────────────────
# Mengemas semua file ke folder dist/VisionPrep/ untuk distribusi folder-mode
if not EXE_ONEFILE:
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip          = STRIP_DEBUG,
        upx            = UPX_COMPRESS,
        upx_exclude    = [],
        name           = APP_NAME,
    )

# =============================================================================
# CATATAN TEKNIS FASE 7
# =============================================================================
# 1. UKURAN BUNDLE
#    --onefile: ~35–60 MB (tergantung versi NumPy/Matplotlib)
#    --onedir : ~80–120 MB total folder
#
# 2. WAKTU STARTUP
#    --onefile boot lebih lambat (~3–8 detik) karena ekstraksi ke temp dir.
#    --onedir  boot ~1–2 detik.
#    Untuk distribusi profesional, gunakan Inno Setup dengan --onedir agar
#    startup lebih cepat dan antivirus lebih sedikit bermasalah.
#
# 3. ANTIVIRUS FALSE POSITIVE
#    PyInstaller bootloader sering ditandai antivirus (Defender, AVG, dsb).
#    Solusi:
#    a) Rebuild bootloader PyInstaller dari source (--clean flag)
#    b) Submit ke VirusTotal → whitelist
#    c) Sign .exe dengan code signing certificate
#
# 4. DPI SCALING WINDOWS 11
#    Tambahkan manifest file atau set DPI awareness via ctypes:
#       import ctypes
#       ctypes.windll.shcore.SetProcessDpiAwareness(1)
#    sebelum tk.Tk() diinisialisasi.
#
# 5. MATPLOTLIB BACKEND
#    Wajib: matplotlib.backends.backend_tkagg masuk hiddenimports.
#    Tanpa ini, plot preview tidak akan muncul di .exe.
# =============================================================================
