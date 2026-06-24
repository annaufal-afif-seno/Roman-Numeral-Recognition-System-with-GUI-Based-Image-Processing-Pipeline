"""
utils/logger.py
===============
Logger ganda: menulis ke widget Tkinter ScrolledText sekaligus ke file .txt.

Desain
------
- Callback-based: Logger tidak mengimpor Tkinter secara langsung sehingga
  bisa diuji tanpa display (headless unit test).
- Thread-safe: GUI callback dijadwalkan via `root.after(0, ...)` oleh caller
  (worker.py), sehingga tidak ada race condition pada widget Tkinter.
- File log: setiap sesi diberi timestamp, append ke preprocessing_log.txt
  di root_folder yang dipilih user.

Penggunaan
----------
    logger = AppLogger(text_widget=scrolled_text, log_file="path/to/log.txt")
    logger.info("Proses dimulai")
    logger.error("File tidak valid")
    logger.success("Tahap selesai")
"""

import os
import datetime


# ── Level warna untuk tag Tkinter ────────────────────────────────────────────
LOG_TAGS = {
    "INFO"   : "log_info",
    "WARN"   : "log_warn",
    "ERROR"  : "log_error",
    "OK"     : "log_ok",
    "HEADER" : "log_header",
}


class AppLogger:
    """
    Logger yang mengirim pesan ke ScrolledText widget dan/atau file .txt.

    Parameters
    ----------
    widget_callback : callable(msg: str, tag: str) | None
        Fungsi yang dipanggil dengan string pesan dan nama tag warna.
        Biasanya: lambda msg, tag: text_widget.insert(END, msg + "\\n", tag)
    log_file        : str | None
        Path ke file .txt untuk logging persisten. Jika None, tidak ada file.
    """

    def __init__(
        self,
        widget_callback=None,
        log_file: str | None = None,
    ):
        self._callback = widget_callback
        self._log_file = log_file

        # Tulis header sesi ke file
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True) if os.path.dirname(log_file) else None
            with open(log_file, "a", encoding="utf-8") as f:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"\n{'='*60}\n")
                f.write(f"  Sesi dimulai: {ts}\n")
                f.write(f"{'='*60}\n")

    # ── Public API ────────────────────────────────────────────────────────────

    def info(self, msg: str):
        """Log pesan informasi umum."""
        self._log("INFO", msg)

    def warn(self, msg: str):
        """Log peringatan (non-fatal)."""
        self._log("WARN", f"⚠  {msg}")

    def error(self, msg: str):
        """Log error."""
        self._log("ERROR", f"✗  {msg}")

    def success(self, msg: str):
        """Log pesan keberhasilan."""
        self._log("OK", f"✓  {msg}")

    def header(self, msg: str):
        """Log judul tahap yang sedang berjalan."""
        separator = "─" * 50
        self._log("HEADER", f"\n{separator}")
        self._log("HEADER", f"  {msg}")
        self._log("HEADER", f"{separator}")

    def raw(self, msg: str):
        """Log tanpa prefix level — untuk output mentah."""
        self._log("INFO", msg)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _log(self, level: str, msg: str):
        ts         = datetime.datetime.now().strftime("%H:%M:%S")
        full_msg   = f"[{ts}] {msg}"
        tag        = LOG_TAGS.get(level, "log_info")

        # Kirim ke widget
        if self._callback:
            try:
                self._callback(full_msg, tag)
            except Exception:
                pass  # Jangan crash karena GUI error

        # Tulis ke file
        if self._log_file:
            try:
                with open(self._log_file, "a", encoding="utf-8") as f:
                    f.write(full_msg + "\n")
            except Exception:
                pass


def configure_log_tags(text_widget):
    """
    Daftarkan tag warna ke ScrolledText widget.
    Dipanggil sekali saat widget dibuat.

    Parameters
    ----------
    text_widget : tk.Text / ScrolledText  — Widget yang akan dikonfigurasi.
    """
    text_widget.tag_configure("log_info",   foreground="#D4D4D4")
    text_widget.tag_configure("log_warn",   foreground="#FFD700")
    text_widget.tag_configure("log_error",  foreground="#FF6B6B")
    text_widget.tag_configure("log_ok",     foreground="#69DB7C")
    text_widget.tag_configure("log_header", foreground="#74C0FC", font=("Consolas", 9, "bold"))
