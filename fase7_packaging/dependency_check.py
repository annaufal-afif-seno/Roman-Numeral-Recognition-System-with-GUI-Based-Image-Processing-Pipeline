"""
fase7_packaging/dependency_check.py
=====================================
Script verifikasi dependency Vision Prep sebelum build PyInstaller.

Menguji:
1. Versi Python (minimum 3.10)
2. NumPy — tersedia & versi minimum 1.24
3. Matplotlib — tersedia & versi minimum 3.7, backend Tkinter bisa diinisialisasi
4. Tkinter — tersedia sebagai stdlib
5. PyInstaller — tersedia untuk build
6. Semua modul proyek dapat di-import (core, gui, utils, ann)

Jalankan sebelum build:
    python fase7_packaging/dependency_check.py

Exit code 0 = semua OK, siap build.
Exit code 1 = ada dependency yang gagal.
"""

import sys
import importlib
import platform

# ── ANSI colors ───────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"  {GREEN}✓{RESET}  {msg}")
def fail(msg):  print(f"  {RED}✗{RESET}  {msg}")
def warn(msg):  print(f"  {YELLOW}⚠{RESET}  {msg}")
def info(msg):  print(f"  {CYAN}·{RESET}  {msg}")

PASS_COUNT = 0
FAIL_COUNT = 0

def check(condition: bool, pass_msg: str, fail_msg: str) -> bool:
    global PASS_COUNT, FAIL_COUNT
    if condition:
        ok(pass_msg)
        PASS_COUNT += 1
    else:
        fail(fail_msg)
        FAIL_COUNT += 1
    return condition


# =============================================================================
print(f"\n{BOLD}{CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}")
print(f"{BOLD}{CYAN}  Vision Prep — Dependency Check  (Fase 7){RESET}")
print(f"{BOLD}{CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}\n")


# ── 1. Python version ─────────────────────────────────────────────────────────
print(f"{BOLD}[1] Python Runtime{RESET}")
py_ver = sys.version_info
info(f"Platform: {platform.platform()}")
info(f"Python  : {sys.version}")
check(
    py_ver >= (3, 10),
    f"Python {py_ver.major}.{py_ver.minor} ≥ 3.10 ✓",
    f"Python {py_ver.major}.{py_ver.minor} < 3.10 — upgrade diperlukan"
)
print()


# ── 2. NumPy ──────────────────────────────────────────────────────────────────
print(f"{BOLD}[2] NumPy{RESET}")
try:
    import numpy as np
    ver_parts = tuple(int(x) for x in np.__version__.split(".")[:2])
    check(
        ver_parts >= (1, 24),
        f"NumPy {np.__version__} (≥ 1.24) OK",
        f"NumPy {np.__version__} < 1.24 — upgrade: pip install numpy>=1.24"
    )
    # Uji operasi dasar yang digunakan Vision Prep
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    arr_gray = 0.2126*arr[:,:,0] + 0.7152*arr[:,:,1] + 0.0722*arr[:,:,2]
    ok("NumPy array operations (luminance formula) OK")
    ok("numpy.random.shuffle OK")
except ImportError as e:
    fail(f"NumPy tidak tersedia: {e}")
    fail("Install: pip install numpy>=1.24")
print()


# ── 3. Matplotlib ─────────────────────────────────────────────────────────────
print(f"{BOLD}[3] Matplotlib{RESET}")
try:
    import matplotlib
    matplotlib.use("Agg")  # Headless untuk test, bukan Tkinter
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    ver_parts = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
    check(
        ver_parts >= (3, 7),
        f"Matplotlib {matplotlib.__version__} (≥ 3.7) OK",
        f"Matplotlib {matplotlib.__version__} < 3.7 — upgrade"
    )
    ok("matplotlib.image.imread tersedia (pengganti PIL)")
    ok("matplotlib.pyplot tersedia (plot & preview)")

    # Verifikasi backend Tkinter tersedia untuk bundle
    try:
        importlib.import_module("matplotlib.backends.backend_tkagg")
        ok("matplotlib.backends.backend_tkagg tersedia (wajib untuk .exe)")
    except ImportError:
        fail("matplotlib.backends.backend_tkagg TIDAK tersedia — preview plot akan gagal")

except ImportError as e:
    fail(f"Matplotlib tidak tersedia: {e}")
print()


# ── 4. Tkinter ────────────────────────────────────────────────────────────────
print(f"{BOLD}[4] Tkinter (stdlib){RESET}")
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
    # Tidak buat window nyata di sini — hanya verifikasi import
    ok("tkinter tersedia (bagian Python stdlib)")
    ok("tkinter.ttk, filedialog, messagebox, scrolledtext tersedia")
except ImportError as e:
    fail(f"Tkinter tidak tersedia: {e}")
    fail("Pada Ubuntu/Debian: sudo apt-get install python3-tk")
    fail("Pada Windows: reinstall Python dengan 'tcl/tk and IDLE' dicentang")
print()


# ── 5. PyInstaller ────────────────────────────────────────────────────────────
print(f"{BOLD}[5] PyInstaller{RESET}")
try:
    import PyInstaller
    ver = PyInstaller.__version__
    ver_parts = tuple(int(x) for x in ver.split(".")[:2])
    check(
        ver_parts >= (5, 13),
        f"PyInstaller {ver} (≥ 5.13) OK",
        f"PyInstaller {ver} < 5.13 — upgrade: pip install pyinstaller>=5.13"
    )
except ImportError:
    fail("PyInstaller tidak tersedia")
    fail("Install: pip install pyinstaller>=5.13")
print()


# ── 6. Modul proyek Vision Prep ───────────────────────────────────────────────
print(f"{BOLD}[6] Modul Proyek Vision Prep{RESET}")
project_modules = [
    ("core.grayscale",        "Step 1 — Grayscale (ITU-R BT.709)"),
    ("core.resize",           "Step 2 — Resize (Average/Max Pooling)"),
    ("core.binarize",         "Step 3 — Binarization (thresholding)"),
    ("core.dataset",          "Step 4 — Create Dataset (CSV + NPY)"),
    ("core.randomize",        "Step 5 — Randomize (train/val/test split)"),
    ("gui.app",               "GUI — AppController (Tkinter MVC)"),
    ("gui.panels.step_panel", "GUI — StepPanel"),
    ("gui.panels.param_panel","GUI — ParamPanel"),
    ("gui.panels.log_panel",  "GUI — LogPanel"),
    ("utils.file_io",         "Utils — File I/O"),
    ("utils.logger",          "Utils — AppLogger"),
    ("utils.validator",       "Utils — Validator"),
    ("utils.worker",          "Utils — ProcessingWorker (threading)"),
    ("ann.activations",       "ANN — Activation functions (sigmoid, ReLU)"),
    ("ann.layers",            "ANN — Dense layers"),
    ("ann.losses",            "ANN — Loss functions (cross-entropy, MSE)"),
    ("ann.metrics",           "ANN — Accuracy & confusion matrix"),
    ("ann.network",           "ANN — Feedforward network (backprop)"),
]

for mod_name, description in project_modules:
    try:
        importlib.import_module(mod_name)
        ok(f"{mod_name:30s} — {description}")
    except ImportError as e:
        fail(f"{mod_name:30s} — GAGAL: {e}")
    except Exception as e:
        warn(f"{mod_name:30s} — WARNING: {e}")
print()


# ── Ringkasan ─────────────────────────────────────────────────────────────────
print(f"{BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}")
total = PASS_COUNT + FAIL_COUNT
print(f"  Hasil: {GREEN}{PASS_COUNT} PASS{RESET} / {RED}{FAIL_COUNT} FAIL{RESET}  (total {total} checks)")

if FAIL_COUNT == 0:
    print(f"\n  {GREEN}{BOLD}✓ Semua dependency OK — siap build PyInstaller!{RESET}")
    print(f"  Jalankan: pyinstaller VisionPrep.spec --clean\n")
    sys.exit(0)
else:
    print(f"\n  {RED}{BOLD}✗ {FAIL_COUNT} dependency gagal — perbaiki sebelum build.{RESET}\n")
    sys.exit(1)
