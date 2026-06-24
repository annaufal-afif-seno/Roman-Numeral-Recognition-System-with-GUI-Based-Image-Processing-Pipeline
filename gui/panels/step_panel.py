"""
gui/panels/step_panel.py
========================
StepPanel — Panel navigasi kiri: daftar 6 tahap (5 preprocessing + ANN Training).
"""

import tkinter as tk
from tkinter import ttk


_PANEL_BG       = "#1E1E2E"
_BTN_NORMAL_BG  = "#2A2A3E"
_BTN_ACTIVE_BG  = "#4A90D9"
_BTN_HOVER_BG   = "#3A3A55"
_BTN_DONE_BG    = "#1E5C3A"
_BTN_FG         = "#D4D4D4"
_BTN_ACTIVE_FG  = "#FFFFFF"
_BTN_FONT       = ("Segoe UI", 10)
_BTN_FONT_BOLD  = ("Segoe UI", 10, "bold")
_TITLE_FONT     = ("Segoe UI", 12, "bold")
_PANEL_WIDTH    = 200


STEP_LABELS = {
    1: ("1", "Grayscale",      "Konversi RGB → Grayscale\n(ITU-R BT.709)"),
    2: ("2", "Resize",         "Downscale via Pooling\n(Average / Max)"),
    3: ("3", "Binarize",       "Thresholding\n(Manual / Otsu)"),
    4: ("4", "Create Dataset", "Flatten + Labeling\n(CSV + NPY)"),
    5: ("5", "Randomize",      "Shuffle + Split\n(Train / Val / Test)"),
    6: ("6", "Train ANN",      "Training ANN murni NumPy\n(MLP + SGD + Momentum)"),
    7: ("7", "Validasi Model", "Cek prediksi model\nberdasarkan indeks sampel"),
}


class StepPanel(tk.Frame):

    def __init__(self, parent, on_step_select=None, **kwargs):
        super().__init__(parent, bg=_PANEL_BG, width=_PANEL_WIDTH, **kwargs)
        self.pack_propagate(False)

        self._on_step_select = on_step_select
        self._active_step    = 1
        self._step_buttons   : dict[int, tk.Button] = {}
        self._step_done      : set[int] = set()
        self._enabled        = False

        self._build_ui()

    def _build_ui(self):
        title_frame = tk.Frame(self, bg=_PANEL_BG, pady=15)
        title_frame.pack(fill=tk.X)

        tk.Label(
            title_frame, text="🖼  IMAGE PREP",
            font=_TITLE_FONT, bg=_PANEL_BG, fg="#74C0FC",
        ).pack(padx=12)

        tk.Label(
            title_frame, text="Preprocessing Tool",
            font=("Segoe UI", 8), bg=_PANEL_BG, fg="#888",
        ).pack()

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=4)

        tk.Label(
            self, text="TAHAP PREPROCESSING",
            font=("Segoe UI", 7, "bold"), bg=_PANEL_BG, fg="#666",
        ).pack(anchor=tk.W, padx=14, pady=(6, 2))

        for step_num, (num, name, tooltip) in STEP_LABELS.items():
            # Garis pemisah sebelum tahap 6
            if step_num == 6:
                ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=4)
                tk.Label(
                    self, text="ANN TRAINING",
                    font=("Segoe UI", 7, "bold"), bg=_PANEL_BG, fg="#666",
                ).pack(anchor=tk.W, padx=14, pady=(2, 2))
            self._build_step_button(step_num, num, name, tooltip)

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=8)

        self._counter_var = tk.StringVar(value="Belum ada folder dipilih")
        self._counter_label = tk.Label(
            self, textvariable=self._counter_var,
            font=("Segoe UI", 8), bg=_PANEL_BG, fg="#888",
            wraplength=_PANEL_WIDTH - 20, justify=tk.LEFT,
        )
        self._counter_label.pack(padx=12, anchor=tk.W, pady=(0, 8))

        self._refresh_buttons()

    def _build_step_button(self, step_num, num, name, tooltip):
        btn = tk.Button(
            self, text=f"  {num}  {name}",
            font=_BTN_FONT, bg=_BTN_NORMAL_BG, fg=_BTN_FG,
            relief=tk.FLAT, anchor=tk.W, padx=10, pady=8,
            cursor="hand2",
            command=lambda s=step_num: self._on_click(s),
        )
        btn.pack(fill=tk.X, padx=8, pady=2)

        btn.bind("<Enter>", lambda e, b=btn, s=step_num: self._on_hover(b, s, True))
        btn.bind("<Leave>", lambda e, b=btn, s=step_num: self._on_hover(b, s, False))
        self._bind_tooltip(btn, tooltip)
        self._step_buttons[step_num] = btn

    def set_enabled(self, enabled: bool):
        self._enabled = enabled
        self._refresh_buttons()

    def set_active_step(self, step: int):
        self._active_step = step
        self._refresh_buttons()

    def mark_step_done(self, step: int):
        self._step_done.add(step)
        self._refresh_buttons()

    def update_file_counter(self, count: int, folder: str = ""):
        if count == 0:
            self._counter_var.set("⚠  Tidak ada .jpg\nditemukan")
            self._counter_label.config(fg="#FFD700")
        else:
            short = (folder[-28:] if len(folder) > 28 else folder)
            self._counter_var.set(f"📂  {count} file .jpg\n{short}")
            self._counter_label.config(fg="#69DB7C")

    def _on_click(self, step: int):
        if not self._enabled:
            return
        self._active_step = step
        self._refresh_buttons()
        if self._on_step_select:
            self._on_step_select(step)

    def _on_hover(self, btn, step, entering):
        if not self._enabled:
            return
        if step == self._active_step:
            return
        if entering:
            btn.config(bg=_BTN_HOVER_BG)
        else:
            btn.config(bg=_BTN_DONE_BG if step in self._step_done else _BTN_NORMAL_BG)

    def _refresh_buttons(self):
        for step, btn in self._step_buttons.items():
            if step == self._active_step:
                btn.config(bg=_BTN_ACTIVE_BG, fg=_BTN_ACTIVE_FG,
                           font=_BTN_FONT_BOLD, state=tk.NORMAL)
            elif step in self._step_done:
                btn.config(bg=_BTN_DONE_BG, fg="#A3E9B5", font=_BTN_FONT,
                           state=tk.NORMAL if self._enabled else tk.DISABLED)
            else:
                btn.config(bg=_BTN_NORMAL_BG,
                           fg=_BTN_FG if self._enabled else "#555",
                           font=_BTN_FONT,
                           state=tk.NORMAL if self._enabled else tk.DISABLED)

    @staticmethod
    def _bind_tooltip(widget, text):
        tip = None
        def show(e):
            nonlocal tip
            tip = tk.Toplevel(widget)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{e.x_root + 15}+{e.y_root + 10}")
            tk.Label(tip, text=text, justify=tk.LEFT, bg="#FFFFCC",
                     relief=tk.SOLID, borderwidth=1,
                     font=("Segoe UI", 8), padx=6, pady=4).pack()
        def hide(e):
            nonlocal tip
            if tip:
                tip.destroy()
                tip = None
        widget.bind("<Enter>", show, add="+")
        widget.bind("<Leave>", hide, add="+")
