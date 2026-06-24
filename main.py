"""
main.py
=======
Entry point untuk Vision Prep — Image Preprocessing & Dataset Builder.

Vision Prep adalah aplikasi desktop Windows 11 untuk preprocessing citra
secara ilmiah: Grayscale → Resize → Binarize → Create Dataset → Randomize.
Pipeline dirancang untuk menghasilkan dataset siap-latih bagi model ANN
berbasis NumPy murni.

Cara menjalankan (development)
-------------------------------
    cd VisionPrep/
    python main.py

Build ke distributable .exe (Fase 7)
--------------------------------------
    # Menggunakan spec file (direkomendasikan):
    pyinstaller VisionPrep.spec

    # Atau one-liner sederhana:
    pyinstaller --onefile --windowed --name VisionPrep main.py

Catatan
-------
- Tidak ada dependency pihak ketiga selain NumPy & Matplotlib.
- Tkinter adalah bagian dari Python stdlib, bukan third-party.
- Semua operasi I/O gambar menggunakan matplotlib.image.imread().
"""

import sys
import os

# ── Path bootstrap ─────────────────────────────────────────────────────────────
# Pastikan root proyek ada di sys.path agar semua import relatif bekerja,
# baik saat dijalankan sebagai script maupun sebagai .exe PyInstaller.
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── PyInstaller runtime hook ───────────────────────────────────────────────────
# Saat dikompilasi menjadi .exe, PyInstaller menyimpan file sementara di
# sys._MEIPASS. Kita perlu memastikan path tersebut juga termasuk dalam
# sys.path agar hidden imports (numpy, matplotlib) dapat ditemukan.
if getattr(sys, "frozen", False):
    # Kita berjalan di dalam bundle PyInstaller
    BUNDLE_DIR = sys._MEIPASS  # type: ignore[attr-defined]
    if BUNDLE_DIR not in sys.path:
        sys.path.insert(0, BUNDLE_DIR)

from gui.app import AppController


APP_NAME    = "Vision Prep"
APP_VERSION = "1.0.0"
APP_AUTHOR  = "Vision Prep Team"


def main() -> None:
    """Inisialisasi dan jalankan aplikasi Vision Prep."""
    app = AppController()
    app.run()


if __name__ == "__main__":
    main()
