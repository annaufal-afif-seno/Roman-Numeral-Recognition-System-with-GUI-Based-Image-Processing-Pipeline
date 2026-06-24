#!/bin/bash
# =============================================================================
# build_unix.sh  —  Vision Prep v1.0  (Fase 7 Build Script untuk macOS/Linux)
# =============================================================================
# Jalankan dari root folder proyek:
#     cd "Vision Prep"
#     bash fase7_packaging/build_unix.sh
#
# Hasil: dist/VisionPrep  (single executable, siap distribusi)
# =============================================================================

APP_NAME="VisionPrep"
APP_VERSION="1.0.0"
PYTHON="${PYTHON:-python3}"
PIP="${PIP:-pip3}"

echo ""
echo "============================================================"
echo "  $APP_NAME  v$APP_VERSION  --  Fase 7 Build Script"
echo "  Platform: $(uname -s)"
echo "============================================================"
echo ""

# ── 1. Cek Python ────────────────────────────────────────────────────────────
if ! command -v $PYTHON &> /dev/null; then
    echo "[ERROR] $PYTHON tidak ditemukan. Install Python 3.10+"
    exit 1
fi
echo "[OK] Python: $($PYTHON --version)"

# ── 2. Install dependencies ──────────────────────────────────────────────────
echo ""
echo "[STEP 1/5] Menginstall dependencies..."
$PIP install "numpy>=1.24.0" "matplotlib>=3.7.0" "pyinstaller>=5.13.0" -q
if [ $? -ne 0 ]; then
    echo "[ERROR] Gagal install dependencies."
    exit 1
fi
echo "[OK] Dependencies terinstall."

# ── 3. Jalankan unit test ────────────────────────────────────────────────────
echo ""
echo "[STEP 2/5] Menjalankan unit test..."
$PYTHON -m pytest tests/ -q --tb=short 2>/dev/null
if [ $? -ne 0 ]; then
    echo "[WARN] Beberapa test gagal. Build tetap dilanjutkan."
else
    echo "[OK] Semua test lulus."
fi

# ── 4. Bersihkan build lama ──────────────────────────────────────────────────
echo ""
echo "[STEP 3/5] Membersihkan build lama..."
rm -rf dist/$APP_NAME dist/${APP_NAME}.exe build/
echo "[OK] Build lama dibersihkan."

# ── 5. Jalankan PyInstaller ──────────────────────────────────────────────────
echo ""
echo "[STEP 4/5] Menjalankan PyInstaller (5-10 menit)..."
$PYTHON -m PyInstaller VisionPrep.spec --clean --noconfirm
if [ $? -ne 0 ]; then
    echo "[ERROR] PyInstaller gagal."
    exit 1
fi

# ── 6. Verifikasi output ─────────────────────────────────────────────────────
echo ""
echo "[STEP 5/5] Memverifikasi output..."
if [ -f "dist/$APP_NAME" ]; then
    SIZE=$(du -sh "dist/$APP_NAME" | cut -f1)
    echo "[OK] Build berhasil!"
    echo "     File : dist/$APP_NAME"
    echo "     Size : $SIZE"
    chmod +x "dist/$APP_NAME"
    echo ""
    echo "============================================================"
    echo "  BUILD SELESAI: dist/$APP_NAME siap distribusi"
    echo "============================================================"
elif [ -d "dist/$APP_NAME" ]; then
    echo "[OK] Build berhasil! (folder mode)"
    echo "     Folder: dist/$APP_NAME/"
    echo "============================================================"
    echo "  BUILD SELESAI: dist/$APP_NAME/ siap distribusi"
    echo "============================================================"
else
    echo "[ERROR] File output tidak ditemukan di dist/"
    exit 1
fi

echo ""
echo "Catatan:"
echo "  - Pada macOS, mungkin perlu: xattr -cr dist/$APP_NAME"
echo "  - Pada Linux, pastikan Tkinter terinstall: sudo apt-get install python3-tk"
echo ""
