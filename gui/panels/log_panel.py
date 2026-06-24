"""
gui/panels/log_panel.py
=======================
LogPanel — Panel bawah: log real-time + ProgressBar.

Tanggung Jawab
--------------
- ScrolledText dengan tag warna (INFO, OK, WARN, ERROR, HEADER).
- ttk.Progressbar yang di-update per file oleh worker.
- Tombol "Clear Log" dan "Simpan Log".
- Label status ringkas ("Idle", "Processing...", "Done").

Layout
------
┌──────────────────────────────────────────────────────────────────┐
│  LOG OUTPUT                          [Clear]  [Simpan Log]       │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │ [08:42:01] ✓  img_001.jpg → 1_grayscale/                 │    │
│  │ [08:42:01] ✓  img_002.jpg → 1_grayscale/                 │    │
│  │ ...                                                       │    │
│  └──────────────────────────────────────────────────────────┘    │
│  ████████████████░░░░░░░░░░░  18/42 files   [Selesai]            │
└──────────────────────────────────────────────────────────────────┘
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog
import datetime

from utils.logger import configure_log_tags


# ── Visual constants ──────────────────────────────────────────────────────────
_BG         = "#1A1A2E"
_PANEL_BG   = "#16213E"
_TEXT_BG    = "#0D0D1A"
_TEXT_FG    = "#D4D4D4"
_FONT_LOG   = ("Consolas", 9)
_STATUS_FG  = {
    "idle"       : "#888",
    "running"    : "#74C0FC",
    "done"       : "#69DB7C",
    "error"      : "#FF6B6B",
}


class LogPanel(tk.Frame):
    """
    Panel log dan progress di bagian bawah window utama.

    Parameters
    ----------
    parent : tk.Widget  — Parent widget.
    height : int        — Tinggi panel dalam piksel.
    """

    def __init__(self, parent, height: int = 200, **kwargs):
        super().__init__(parent, bg=_PANEL_BG, height=height, **kwargs)
        self.pack_propagate(False)

        self._total_files  = 0
        self._current_file = 0
        self._status       = "idle"

        self._build_ui()

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        """Bangun seluruh layout panel log."""
        # ── Header bar ─────────────────────────────────────────────────────
        header = tk.Frame(self, bg=_PANEL_BG, pady=4)
        header.pack(fill=tk.X, padx=6)

        tk.Label(
            header,
            text="LOG OUTPUT",
            font=("Segoe UI", 8, "bold"),
            bg=_PANEL_BG,
            fg="#666",
        ).pack(side=tk.LEFT, padx=(4, 0))

        # Status label
        self._status_var = tk.StringVar(value="● Idle")
        self._status_lbl = tk.Label(
            header,
            textvariable=self._status_var,
            font=("Segoe UI", 8, "bold"),
            bg=_PANEL_BG,
            fg=_STATUS_FG["idle"],
        )
        self._status_lbl.pack(side=tk.LEFT, padx=12)

        # Tombol kanan
        btn_style = dict(
            font=("Segoe UI", 8), bg="#2A2A3E", fg="#CCC",
            relief=tk.FLAT, cursor="hand2", padx=6, pady=2,
        )
        tk.Button(
            header, text="Simpan Log", command=self._save_log, **btn_style
        ).pack(side=tk.RIGHT, padx=4)
        tk.Button(
            header, text="Clear", command=self.clear, **btn_style
        ).pack(side=tk.RIGHT)

        # ── ScrolledText ───────────────────────────────────────────────────
        text_frame = tk.Frame(self, bg=_PANEL_BG)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=6)

        self._text = scrolledtext.ScrolledText(
            text_frame,
            font=_FONT_LOG,
            bg=_TEXT_BG,
            fg=_TEXT_FG,
            insertbackground=_TEXT_FG,
            relief=tk.FLAT,
            borderwidth=0,
            state=tk.DISABLED,
            wrap=tk.WORD,
        )
        self._text.pack(fill=tk.BOTH, expand=True)

        # Konfigurasi tag warna
        configure_log_tags(self._text)

        # ── Progress bar ───────────────────────────────────────────────────
        prog_frame = tk.Frame(self, bg=_PANEL_BG, pady=4)
        prog_frame.pack(fill=tk.X, padx=6)

        self._progress_var = tk.IntVar(value=0)
        self._progressbar  = ttk.Progressbar(
            prog_frame,
            variable=self._progress_var,
            maximum=100,
            mode="determinate",
            length=400,
        )
        self._progressbar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        self._progress_lbl = tk.Label(
            prog_frame,
            text="0 / 0",
            font=("Segoe UI", 8),
            bg=_PANEL_BG,
            fg="#888",
            width=12,
            anchor=tk.W,
        )
        self._progress_lbl.pack(side=tk.LEFT)

    # ── Public API ────────────────────────────────────────────────────────────

    def append(self, msg: str, tag: str = "log_info"):
        """
        Tambahkan baris teks ke log.
        Thread-safe hanya jika dipanggil dari main thread.
        (Worker menggunakan queue; LogPanel.append dipanggil dari _poll.)
        """
        self._text.config(state=tk.NORMAL)
        self._text.insert(tk.END, msg + "\n", tag)
        self._text.see(tk.END)        # Auto-scroll ke bawah
        self._text.config(state=tk.DISABLED)

    # ── Shortcut log methods ─────────────────────────────────────────────────

    def log_info(self, msg: str):
        self.append(msg, "log_info")

    def log_warn(self, msg: str):
        self.append(msg, "log_warn")

    def log_error(self, msg: str):
        self.append(msg, "log_error")

    def log_success(self, msg: str):
        self.append(msg, "log_ok")

    def set_progress(self, current: int, total: int):
        """Update ProgressBar dan label hitungan file."""
        self._current_file = current
        self._total_files  = total

        if total > 0:
            pct = int((current / total) * 100)
            self._progress_var.set(pct)
            self._progress_lbl.config(text=f"{current} / {total} files")
        else:
            self._progress_var.set(0)
            self._progress_lbl.config(text="─")

    def set_status(self, status: str, label: str = ""):
        """
        Update status label.

        Parameters
        ----------
        status : "idle" | "running" | "done" | "error"
        label  : str  — Teks opsional (jika kosong, gunakan default).
        """
        self._status = status
        defaults = {
            "idle"   : "● Idle",
            "running": "⟳  Processing...",
            "done"   : "✓  Selesai",
            "error"  : "✗  Error",
        }
        text = label if label else defaults.get(status, status)
        self._status_var.set(text)
        self._status_lbl.config(fg=_STATUS_FG.get(status, "#888"))

    def reset_progress(self):
        """Reset ProgressBar ke 0."""
        self._progress_var.set(0)
        self._progress_lbl.config(text="0 / 0")

    def clear(self):
        """Hapus semua konten log."""
        self._text.config(state=tk.NORMAL)
        self._text.delete("1.0", tk.END)
        self._text.config(state=tk.DISABLED)
        self.reset_progress()
        self.set_status("idle")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _save_log(self):
        """Simpan isi log ke file .txt yang dipilih user."""
        ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"preprocessing_log_{ts}.txt"

        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=filename,
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            title="Simpan Log",
        )
        if not path:
            return

        content = self._text.get("1.0", tk.END)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self.append(f"[Log disimpan ke: {path}]", "log_ok")
        except Exception as exc:
            self.append(f"[Gagal menyimpan log: {exc}]", "log_error")
