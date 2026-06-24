"""
utils/worker.py
===============
ProcessingWorker — thread latar belakang untuk menjalankan pipeline
image processing tanpa membekukan (freeze) GUI Tkinter.

Arsitektur Thread-Safe
----------------------
Tkinter tidak thread-safe: widget hanya boleh dimodifikasi dari main thread
(UI thread). Pola yang digunakan di sini:

    Main Thread (UI)          Worker Thread
    ─────────────────         ─────────────────
    Worker.start()       →    _run() dipanggil
                         ←    queue.put(Message)   [non-blocking]
    _poll_queue() setiap        ...proses berlanjut...
    50ms via root.after()←    queue.put(Message)
    update widget             ...selesai...
                         ←    queue.put(DONE/ERROR)
    hentikan polling

Tipe Pesan (Message)
--------------------
- ("LOG",      str, str)       → (teks, tag_warna) untuk ScrolledText
- ("PROGRESS", int, int)       → (current, total) untuk ProgressBar
- ("DONE",     dict)           → hasil dict dari fungsi process_*
- ("ERROR",    str)            → pesan error

Penggunaan
----------
    def my_task(progress_cb, log_cb):
        log_cb("Memulai ...")
        progress_cb(0, 10)
        # ... kerja ...
        progress_cb(10, 10)
        return {"success": 10, "failed": 0}

    worker = ProcessingWorker(root, task_fn=my_task, on_done=handle_done)
    worker.start()
"""

import queue
import threading
from typing import Callable, Any


# ── Tipe pesan queue (konstanta) ──────────────────────────────────────────────
_MSG_LOG      = "LOG"
_MSG_PROGRESS = "PROGRESS"
_MSG_DONE     = "DONE"
_MSG_ERROR    = "ERROR"

_POLL_INTERVAL_MS = 50   # interval polling GUI (ms) — cukup responsif, tidak boros CPU


class ProcessingWorker:
    """
    Thread latar belakang yang menjalankan satu task pipeline dan
    mengkomunikasikan progress + log ke GUI via queue.Queue.

    Parameters
    ----------
    root          : tk.Tk | tk.Toplevel  — Root window untuk root.after()
    task_fn       : callable(progress_callback, log_callback) → dict
        Fungsi yang dijalankan di thread terpisah.
        Harus menerima dua parameter: progress_callback dan log_callback.
        Harus mengembalikan dict hasil (diteruskan ke on_done).
    on_done       : callable(result: dict)   — dipanggil di main thread saat selesai
    on_error      : callable(msg: str)       — dipanggil di main thread saat error
    on_log        : callable(msg: str, tag: str) — update ScrolledText
    on_progress   : callable(current: int, total: int) — update ProgressBar
    """

    def __init__(
        self,
        root,
        task_fn        : Callable,
        on_done        : Callable[[dict], None]       = None,
        on_error       : Callable[[str], None]        = None,
        on_log         : Callable[[str, str], None]   = None,
        on_progress    : Callable[[int, int], None]   = None,
    ):
        self._root        = root
        self._task_fn     = task_fn
        self._on_done     = on_done
        self._on_error    = on_error
        self._on_log      = on_log
        self._on_progress = on_progress

        self._queue   : queue.Queue = queue.Queue()
        self._thread  : threading.Thread | None = None
        self._running : bool = False

    # ── Public ────────────────────────────────────────────────────────────────

    def start(self):
        """Jalankan task di background thread dan mulai polling GUI."""
        if self._running:
            return  # Cegah double-start

        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._poll()  # Mulai polling loop di main thread

    def is_running(self) -> bool:
        """True jika worker masih berjalan."""
        return self._running

    # ── Internal: worker thread ───────────────────────────────────────────────

    def _run(self):
        """Dijalankan di background thread."""
        def progress_cb(current: int, total: int):
            self._queue.put((_MSG_PROGRESS, current, total))

        def log_cb(msg: str, tag: str = "log_info"):
            self._queue.put((_MSG_LOG, msg, tag))

        try:
            result = self._task_fn(progress_cb, log_cb)
            self._queue.put((_MSG_DONE, result))
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            self._queue.put((_MSG_ERROR, f"{exc}\n\nTraceback:\n{tb}"))

    # ── Internal: GUI polling ─────────────────────────────────────────────────

    def _poll(self):
        """
        Polling queue setiap _POLL_INTERVAL_MS ms di main thread.
        Semua update widget terjadi di sini — thread-safe.
        """
        try:
            while True:
                msg = self._queue.get_nowait()
                kind = msg[0]

                if kind == _MSG_LOG:
                    _, text, tag = msg
                    if self._on_log:
                        self._on_log(text, tag)

                elif kind == _MSG_PROGRESS:
                    _, current, total = msg
                    if self._on_progress:
                        self._on_progress(current, total)

                elif kind == _MSG_DONE:
                    _, result = msg
                    self._running = False
                    if self._on_done:
                        self._on_done(result)
                    return   # Hentikan polling

                elif kind == _MSG_ERROR:
                    _, err_msg = msg
                    self._running = False
                    if self._on_error:
                        self._on_error(err_msg)
                    return   # Hentikan polling

        except queue.Empty:
            pass  # Tidak ada pesan baru — normal

        # Jadwalkan polling berikutnya jika masih berjalan
        if self._running:
            self._root.after(_POLL_INTERVAL_MS, self._poll)


# ── Helper: buat log_callback untuk core/processing functions ─────────────────

def make_log_callback(queue_ref: queue.Queue):
    """
    Buat log_callback kompatibel dengan signature core/processing.py
    (menerima satu argumen: pesan string).

    Core functions memanggil: log_callback("pesan")
    Worker thread perlu:      queue.put(("LOG", "pesan", tag))

    Tag ditentukan otomatis berdasarkan isi pesan.
    """
    def _cb(msg: str):
        tag = _infer_tag(msg)
        queue_ref.put((_MSG_LOG, msg, tag))
    return _cb


def _infer_tag(msg: str) -> str:
    """Tebak tag warna berdasarkan konten pesan log."""
    m = msg.lower()
    if "✓" in msg or "✅" in msg or "selesai" in m or "berhasil" in m:
        return "log_ok"
    if "✗" in msg or "error" in m or "gagal" in m:
        return "log_error"
    if "⚠" in msg or "warn" in m or "dilewati" in m:
        return "log_warn"
    if "─" in msg or "===" in msg:
        return "log_header"
    return "log_info"
