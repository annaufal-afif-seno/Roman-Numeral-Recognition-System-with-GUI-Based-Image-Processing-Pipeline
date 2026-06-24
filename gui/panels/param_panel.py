"""
gui/panels/param_panel.py
=========================
ParamPanel — Panel kanan: parameter dinamis per tahap + tombol aksi.
Tahap 6 (ANN Training) ditambahkan dengan input parameter lengkap.
"""

import os
import json
import tkinter as tk
from tkinter import ttk, messagebox
import threading

import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

from utils.validator import (
    validate_input_folder,
    validate_step_input_folder,
    validate_resize_params,
    validate_binarize_params,
    validate_dataset_params,
    validate_split_ratios,
)
from utils.file_io import get_step_output_folder, get_sample_jpg


_BG           = "#16213E"
_FRAME_BG     = "#1E1E2E"
_ENTRY_BG     = "#2A2A3E"
_ENTRY_FG     = "#E0E0E0"
_LABEL_FG     = "#AAAACC"
_ACCENT       = "#4A90D9"
_FONT_LABEL   = ("Segoe UI", 9)
_FONT_BOLD    = ("Segoe UI", 9, "bold")
_FONT_ENTRY   = ("Consolas", 10)
_FONT_INFO    = ("Segoe UI", 8)
_BTN_START_BG = "#2E7D32"
_BTN_STOP_BG  = "#C62828"
_BTN_PREV_BG  = "#37474F"


class ParamPanel(tk.Frame):

    def __init__(self, parent, on_start=None, root_folder_var=None, **kwargs):
        super().__init__(parent, bg=_FRAME_BG, **kwargs)

        self._on_start        = on_start
        self._root_folder_var = root_folder_var or tk.StringVar()
        self._active_step     = 1
        self._processing      = False
        self._frames          : dict[int, tk.Frame] = {}

        # ── Variabel parameter tahap 1-5 ──────────────────────────────────────
        self._pooling_mode  = tk.StringVar(value="average")
        self._row_var       = tk.StringVar(value="32")
        self._col_var       = tk.StringVar(value="32")
        self._threshold_var = tk.StringVar(value="")
        self._train_var     = tk.StringVar(value="70")
        self._val_var       = tk.StringVar(value="15")
        self._test_var      = tk.StringVar(value="15")
        self._ratio_sum_var = tk.StringVar(value="Total: 100%  ✓")
        self._class_labels  : list[str] = []

        # ── Variabel format output (Tahap 4 & 5) ───────────────────────────────
        self._fmt_npy_var = tk.BooleanVar(value=True)
        self._fmt_npz_var = tk.BooleanVar(value=False)
        self._fmt_csv_var = tk.BooleanVar(value=True)

        # ── Variabel Tahap 7: Validasi Model ────────────────────────────────────
        self._val_split_var = tk.StringVar(value="test")
        self._val_index_var = tk.StringVar(value="0")
        self._val_result_var = tk.StringVar(value="")

        # ── Variabel parameter tahap 6 (ANN) ──────────────────────────────────
        self._ann_epochs_var    = tk.StringVar(value="100")
        self._ann_lr_var        = tk.StringVar(value="0.001")
        self._ann_batch_var     = tk.StringVar(value="32")
        self._ann_momentum_var  = tk.StringVar(value="0.9")
        self._ann_l2_var        = tk.StringVar(value="0.0001")
        self._ann_lrdecay_var   = tk.StringVar(value="0.001")
        self._ann_hidden1_var   = tk.StringVar(value="128")
        self._ann_hidden2_var   = tk.StringVar(value="64")
        self._ann_activation    = tk.StringVar(value="relu")
        self._ann_hidden2_on    = tk.BooleanVar(value=True)

        self._build_ui()

    # ── Build layout utama ────────────────────────────────────────────────────

    def _build_ui(self):
        hdr = tk.Frame(self, bg=_FRAME_BG, pady=8)
        hdr.pack(fill=tk.X, padx=12)

        self._step_title_var = tk.StringVar(value="Tahap 1 — Grayscale")
        tk.Label(hdr, textvariable=self._step_title_var,
                 font=("Segoe UI", 11, "bold"), bg=_FRAME_BG, fg="#74C0FC").pack(side=tk.LEFT)

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=(0, 8))

        self._content = tk.Frame(self, bg=_FRAME_BG)
        self._content.pack(fill=tk.BOTH, expand=True, padx=12)

        self._frames[1] = self._build_step1(self._content)
        self._frames[2] = self._build_step2(self._content)
        self._frames[3] = self._build_step3(self._content)
        self._frames[4] = self._build_step4(self._content)
        self._frames[5] = self._build_step5(self._content)
        self._frames[6] = self._build_step6(self._content)
        self._frames[7] = self._build_step7(self._content)

        for f in self._frames.values():
            f.place(relx=0, rely=0, relwidth=1, relheight=1)

        self._build_action_buttons()
        self.show_step(1)

    # ── Tahap 1: Grayscale ────────────────────────────────────────────────────

    def _build_step1(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)
        self._info_label(f, "Formula Luminance ITU-R BT.709", is_title=True)
        self._info_label(f, "Y  =  0.2126·R  +  0.7152·G  +  0.0722·B", is_code=True)
        self._info_label(f, "")
        self._info_label(f, "Tidak ada parameter yang perlu diisi.")
        self._info_label(f, "Klik ▶ Start untuk memulai konversi.")
        self._info_label(f, "")
        self._info_label(f, "Input  : folder gambar .jpg yang dipilih")
        self._info_label(f, "Output : subfolder 1_grayscale/")
        return f

    # ── Tahap 2: Resize ───────────────────────────────────────────────────────

    def _build_step2(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)
        self._info_label(f, "Mode Pooling", is_title=True)
        self._radio(f, "Average Pooling  (mean per blok)", self._pooling_mode, "average")
        self._radio(f, "Max Pooling      (max per blok)",  self._pooling_mode, "max")
        self._spacer(f)
        self._info_label(f, "Dimensi Output (piksel)", is_title=True)
        for label, var in [("Row (tinggi) :", self._row_var), ("Col (lebar)  :", self._col_var)]:
            row = tk.Frame(f, bg=_FRAME_BG)
            row.pack(anchor=tk.W, pady=2)
            tk.Label(row, text=label, font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG, width=16, anchor=tk.W).pack(side=tk.LEFT)
            self._entry(row, var, width=8).pack(side=tk.LEFT)
            tk.Label(row, text=" px", font=_FONT_LABEL, bg=_FRAME_BG, fg="#666").pack(side=tk.LEFT)
        self._spacer(f)
        self._info_label(f, "Input  : 1_grayscale/  →  Output : 2_resized/")
        return f

    # ── Tahap 3: Binarize ─────────────────────────────────────────────────────

    def _build_step3(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)
        self._info_label(f, "Nilai Threshold (0 – 255)", is_title=True)
        thr_frame = tk.Frame(f, bg=_FRAME_BG)
        thr_frame.pack(anchor=tk.W, pady=4)
        tk.Label(thr_frame, text="Threshold  T =", font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG, width=16, anchor=tk.W).pack(side=tk.LEFT)
        self._entry(thr_frame, self._threshold_var, width=8).pack(side=tk.LEFT)
        tk.Label(thr_frame, text="  (kosongkan → Otsu otomatis)", font=_FONT_INFO, bg=_FRAME_BG, fg="#888").pack(side=tk.LEFT)
        self._spacer(f)
        self._info_label(f, "Metode Otsu (1979)", is_title=True)
        self._info_label(f, "Memaksimalkan between-class variance σ²_B(T)")
        self._info_label(f, "= w₀·w₁·(μ₀ − μ₁)²  untuk semua T ∈ [0,255]")
        self._info_label(f, "")
        self._info_label(f, "Input  : 2_resized/  →  Output : 3_binary/")
        return f

    # ── Tahap 4: Create Dataset ───────────────────────────────────────────────

    def _build_step4(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)
        self._info_label(f, "Label Kelas", is_title=True)
        self._info_label(f, "Setiap kelas = subfolder di dalam 3_binary/")
        lb_frame = tk.Frame(f, bg=_FRAME_BG)
        lb_frame.pack(fill=tk.X, pady=4)
        self._label_listbox = tk.Listbox(lb_frame, font=_FONT_ENTRY, bg=_ENTRY_BG, fg=_ENTRY_FG,
                                          selectbackground=_ACCENT, height=5, relief=tk.FLAT, exportselection=False)
        self._label_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        sb = ttk.Scrollbar(lb_frame, command=self._label_listbox.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._label_listbox.config(yscrollcommand=sb.set)
        add_frame = tk.Frame(f, bg=_FRAME_BG)
        add_frame.pack(fill=tk.X, pady=(4, 2))
        self._new_label_var = tk.StringVar()
        entry_add = self._entry(add_frame, self._new_label_var, width=18)
        entry_add.pack(side=tk.LEFT)
        entry_add.bind("<Return>", lambda e: self._add_label())
        tk.Button(add_frame, text="+ Tambah", font=_FONT_INFO, bg=_ACCENT, fg="white",
                  relief=tk.FLAT, cursor="hand2", padx=6, pady=2,
                  command=self._add_label).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(add_frame, text="− Hapus", font=_FONT_INFO, bg="#555", fg="white",
                  relief=tk.FLAT, cursor="hand2", padx=6, pady=2,
                  command=self._remove_label).pack(side=tk.LEFT, padx=4)
        self._spacer(f)
        self._build_format_checkboxes(f)
        self._spacer(f)
        self._info_label(f, "Input  : 3_binary/  →  Output : 4_dataset/")
        self._info_label(f, "(dataset.csv + dataset.npy + metadata.json)")
        return f

    # ── Tahap 5: Randomize ────────────────────────────────────────────────────

    def _build_step5(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)
        self._info_label(f, "Rasio Split Dataset (%)", is_title=True)
        for label, var in [("Train  :", self._train_var), ("Val    :", self._val_var), ("Test   :", self._test_var)]:
            row = tk.Frame(f, bg=_FRAME_BG)
            row.pack(anchor=tk.W, pady=2)
            tk.Label(row, text=label, font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG, width=10, anchor=tk.W).pack(side=tk.LEFT)
            e = self._entry(row, var, width=6)
            e.pack(side=tk.LEFT)
            tk.Label(row, text=" %", font=_FONT_LABEL, bg=_FRAME_BG, fg="#666").pack(side=tk.LEFT)
            var.trace_add("write", self._update_ratio_sum)
        self._spacer(f)
        self._ratio_lbl = tk.Label(f, textvariable=self._ratio_sum_var, font=_FONT_BOLD, bg=_FRAME_BG, fg="#69DB7C")
        self._ratio_lbl.pack(anchor=tk.W, pady=2)
        self._stratified_var = tk.BooleanVar(value=True)
        tk.Checkbutton(f, text="Stratified split (pertahankan proporsi kelas)",
                       variable=self._stratified_var, font=_FONT_INFO,
                       bg=_FRAME_BG, fg=_LABEL_FG, selectcolor=_ENTRY_BG,
                       activebackground=_FRAME_BG).pack(anchor=tk.W, pady=(4, 0))
        self._spacer(f)
        self._build_format_checkboxes(f)
        self._spacer(f)
        self._info_label(f, "Input  : 4_dataset/  →  Output : 5_randomized/")
        self._info_label(f, "(train/ val/ test/ + split_info.json)")
        return f

    # ── Tahap 6: ANN Training ─────────────────────────────────────────────────

    def _build_step6(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)

        # Canvas + scrollbar agar muat semua parameter
        canvas = tk.Canvas(f, bg=_FRAME_BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(f, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=_FRAME_BG)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Arsitektur ────────────────────────────────────────────────────────
        self._info_label(inner, "Arsitektur Hidden Layer", is_title=True)

        h1_row = tk.Frame(inner, bg=_FRAME_BG)
        h1_row.pack(anchor=tk.W, pady=2)
        tk.Label(h1_row, text="Hidden Layer 1 :", font=_FONT_LABEL, bg=_FRAME_BG,
                 fg=_LABEL_FG, width=18, anchor=tk.W).pack(side=tk.LEFT)
        self._entry(h1_row, self._ann_hidden1_var, width=7).pack(side=tk.LEFT)
        tk.Label(h1_row, text=" neuron", font=_FONT_INFO, bg=_FRAME_BG, fg="#666").pack(side=tk.LEFT)

        h2_row = tk.Frame(inner, bg=_FRAME_BG)
        h2_row.pack(anchor=tk.W, pady=2)
        self._h2_entry_var = tk.StringVar()  # placeholder
        tk.Checkbutton(h2_row, text="Hidden Layer 2 :", variable=self._ann_hidden2_on,
                       font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG,
                       selectcolor=_ENTRY_BG, activebackground=_FRAME_BG,
                       width=16, anchor=tk.W).pack(side=tk.LEFT)
        self._h2_entry = self._entry(h2_row, self._ann_hidden2_var, width=7)
        self._h2_entry.pack(side=tk.LEFT)
        tk.Label(h2_row, text=" neuron", font=_FONT_INFO, bg=_FRAME_BG, fg="#666").pack(side=tk.LEFT)
        self._ann_hidden2_on.trace_add("write", self._toggle_h2)

        act_row = tk.Frame(inner, bg=_FRAME_BG)
        act_row.pack(anchor=tk.W, pady=4)
        tk.Label(act_row, text="Aktivasi       :", font=_FONT_LABEL, bg=_FRAME_BG,
                 fg=_LABEL_FG, width=18, anchor=tk.W).pack(side=tk.LEFT)
        for val, lbl in [("relu", "ReLU"), ("sigmoid", "Sigmoid")]:
            tk.Radiobutton(act_row, text=lbl, variable=self._ann_activation, value=val,
                           font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG,
                           selectcolor=_ENTRY_BG, activebackground=_FRAME_BG).pack(side=tk.LEFT, padx=4)

        self._spacer(inner)

        # ── Optimizer ─────────────────────────────────────────────────────────
        self._info_label(inner, "Optimizer (SGD + Momentum)", is_title=True)

        params_cfg = [
            ("Epochs          :", self._ann_epochs_var,   "iterasi training"),
            ("Learning Rate   :", self._ann_lr_var,       "mis. 0.001"),
            ("Batch Size      :", self._ann_batch_var,    "mis. 32"),
            ("Momentum        :", self._ann_momentum_var, "mis. 0.9"),
            ("L2 Lambda       :", self._ann_l2_var,       "mis. 0.0001"),
            ("LR Decay        :", self._ann_lrdecay_var,  "mis. 0.001 (0=konstan)"),
        ]
        for label, var, hint in params_cfg:
            row = tk.Frame(inner, bg=_FRAME_BG)
            row.pack(anchor=tk.W, pady=2)
            tk.Label(row, text=label, font=_FONT_LABEL, bg=_FRAME_BG,
                     fg=_LABEL_FG, width=18, anchor=tk.W).pack(side=tk.LEFT)
            self._entry(row, var, width=9).pack(side=tk.LEFT)
            tk.Label(row, text=f"  {hint}", font=_FONT_INFO, bg=_FRAME_BG, fg="#666").pack(side=tk.LEFT)

        self._spacer(inner)
        self._info_label(inner, "Input  : 5_randomized/  →  Output : output/")
        self._info_label(inner, "(model.npy + training_curves.png + confusion_matrix.png)")

        return f

    # ── Tahap 7: Validasi Model ────────────────────────────────────────────────

    def _build_step7(self, parent):
        f = tk.Frame(parent, bg=_FRAME_BG)

        self._info_label(f, "Cek Prediksi Model", is_title=True)
        self._info_label(f, "Pilih subset data & masukkan indeks sampel,")
        self._info_label(f, "model akan menebak kelasnya dan gambar")
        self._info_label(f, "akan ditampilkan untuk dibandingkan.")
        self._spacer(f)

        # Pilih subset
        split_row = tk.Frame(f, bg=_FRAME_BG)
        split_row.pack(anchor=tk.W, pady=2)
        tk.Label(split_row, text="Subset Data :", font=_FONT_LABEL, bg=_FRAME_BG,
                 fg=_LABEL_FG, width=14, anchor=tk.W).pack(side=tk.LEFT)
        for val, lbl in [("train", "Train"), ("val", "Val"), ("test", "Test")]:
            tk.Radiobutton(split_row, text=lbl, variable=self._val_split_var, value=val,
                           font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG,
                           selectcolor=_ENTRY_BG, activebackground=_FRAME_BG).pack(side=tk.LEFT, padx=4)

        # Index input
        idx_row = tk.Frame(f, bg=_FRAME_BG)
        idx_row.pack(anchor=tk.W, pady=4)
        tk.Label(idx_row, text="Indeks Sampel :", font=_FONT_LABEL, bg=_FRAME_BG,
                 fg=_LABEL_FG, width=14, anchor=tk.W).pack(side=tk.LEFT)
        idx_entry = self._entry(idx_row, self._val_index_var, width=8)
        idx_entry.pack(side=tk.LEFT)
        idx_entry.bind("<Return>", lambda e: self._on_validate_click())
        tk.Label(idx_row, text=" (0-based)", font=_FONT_INFO, bg=_FRAME_BG, fg="#666").pack(side=tk.LEFT)

        self._spacer(f, 4)

        self._validate_btn = tk.Button(
            f, text="🔍  Cek Prediksi",
            font=("Segoe UI", 10, "bold"), bg=_BTN_START_BG, fg="white",
            relief=tk.FLAT, cursor="hand2", padx=16, pady=6,
            command=self._on_validate_click,
        )
        self._validate_btn.pack(anchor=tk.W, pady=(4, 8))

        self._spacer(f)
        self._val_result_lbl = tk.Label(
            f, textvariable=self._val_result_var, font=("Segoe UI", 10, "bold"),
            bg=_FRAME_BG, fg="#69DB7C", justify=tk.LEFT, anchor=tk.W, wraplength=380,
        )
        self._val_result_lbl.pack(anchor=tk.W, pady=2, fill=tk.X)

        self._spacer(f)
        self._info_label(f, "Input  : 5_randomized/{subset}/ + output/model.npy")
        self._info_label(f, "(jalankan Tahap 6 terlebih dahulu)")

        return f

    # ── Tombol aksi ───────────────────────────────────────────────────────────

    def _build_action_buttons(self):
        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=6)
        btn_frame = tk.Frame(self, bg=_FRAME_BG, pady=6)
        btn_frame.pack(fill=tk.X, padx=12)

        self._start_btn = tk.Button(
            btn_frame, text="▶  Start",
            font=("Segoe UI", 10, "bold"), bg=_BTN_START_BG, fg="white",
            relief=tk.FLAT, cursor="hand2", padx=16, pady=6,
            command=self._on_start_click,
        )
        self._start_btn.pack(side=tk.LEFT, padx=(0, 8))

        self._view_input_btn = tk.Button(
            btn_frame, text="👁  Lihat Input",
            font=_FONT_LABEL, bg=_BTN_PREV_BG, fg="#CCC",
            relief=tk.FLAT, cursor="hand2", padx=10, pady=6,
            command=self._preview_input,
        )
        self._view_input_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._view_output_btn = tk.Button(
            btn_frame, text="👁  Lihat Output",
            font=_FONT_LABEL, bg=_BTN_PREV_BG, fg="#CCC",
            relief=tk.FLAT, cursor="hand2", padx=10, pady=6,
            command=self._preview_output,
        )
        self._view_output_btn.pack(side=tk.LEFT)

    # ── Public API ────────────────────────────────────────────────────────────

    def show_step(self, step: int):
        self._active_step = step
        titles = {
            1: "Tahap 1 — Grayscale",
            2: "Tahap 2 — Resize (Pooling)",
            3: "Tahap 3 — Binarize",
            4: "Tahap 4 — Create Dataset",
            5: "Tahap 5 — Randomize & Split",
            6: "Tahap 6 — ANN Training",
            7: "Tahap 7 — Validasi Model",
        }
        self._step_title_var.set(titles.get(step, f"Tahap {step}"))
        if step in self._frames:
            self._frames[step].tkraise()

        # Tahap 6 & 7 tidak membutuhkan Lihat Input/Output gambar
        show_preview = step < 6
        state = tk.NORMAL if show_preview else tk.DISABLED
        self._view_input_btn.config(state=state)
        self._view_output_btn.config(state=state)

        # Tahap 7 punya tombol aksinya sendiri ("Cek Prediksi") — sembunyikan
        # tombol Start global.
        if step == 7:
            self._start_btn.pack_forget()
        else:
            if not self._start_btn.winfo_ismapped():
                self._start_btn.pack(side=tk.LEFT, padx=(0, 8), before=self._view_input_btn)

    def set_processing(self, processing: bool):
        self._processing = processing
        state = tk.DISABLED if processing else tk.NORMAL
        self._start_btn.config(
            state=state,
            text="⟳  Processing..." if processing else "▶  Start",
            bg="#455A64" if processing else _BTN_START_BG,
        )

    def get_params(self) -> dict:
        step = self._active_step
        params = {"step": step}

        if step == 2:
            params["pooling_mode"] = self._pooling_mode.get()
            params["row_out"]      = self._row_var.get()
            params["col_out"]      = self._col_var.get()
        elif step == 3:
            thr = self._threshold_var.get().strip()
            params["threshold"] = int(thr) if thr else None
        elif step == 4:
            params["labels"] = list(self._class_labels)
            params["output_formats"] = self._get_selected_formats()
        elif step == 5:
            params["train_pct"]  = self._train_var.get()
            params["val_pct"]    = self._val_var.get()
            params["test_pct"]   = self._test_var.get()
            params["stratified"] = self._stratified_var.get()
            params["output_formats"] = self._get_selected_formats()
        elif step == 6:
            hidden = [self._ann_hidden1_var.get()]
            if self._ann_hidden2_on.get():
                hidden.append(self._ann_hidden2_var.get())
            params["hidden"]     = hidden
            params["epochs"]     = self._ann_epochs_var.get()
            params["lr"]         = self._ann_lr_var.get()
            params["batch"]      = self._ann_batch_var.get()
            params["momentum"]   = self._ann_momentum_var.get()
            params["l2"]         = self._ann_l2_var.get()
            params["lr_decay"]   = self._ann_lrdecay_var.get()
            params["activation"] = self._ann_activation.get()

        return params

    def _get_selected_formats(self) -> list[str]:
        fmts = []
        if self._fmt_npy_var.get():
            fmts.append("npy")
        if self._fmt_npz_var.get():
            fmts.append("npz")
        if self._fmt_csv_var.get():
            fmts.append("csv")
        return fmts

    def set_labels_from_folder(self, binary_folder: str):
        if not os.path.isdir(binary_folder):
            return
        subfolders = sorted([
            d for d in os.listdir(binary_folder)
            if os.path.isdir(os.path.join(binary_folder, d))
        ])
        if subfolders and not self._class_labels:
            for sf in subfolders:
                if sf not in self._class_labels:
                    self._class_labels.append(sf)
                    self._label_listbox.insert(tk.END, f"  [{len(self._class_labels)-1}]  {sf}")

    # ── Internal: label management ────────────────────────────────────────────

    def _add_label(self):
        name = self._new_label_var.get().strip()
        if not name:
            return
        if name in self._class_labels:
            messagebox.showwarning("Duplikat", f"Label '{name}' sudah ada.")
            return
        self._class_labels.append(name)
        self._label_listbox.insert(tk.END, f"  [{len(self._class_labels)-1}]  {name}")
        self._new_label_var.set("")

    def _remove_label(self):
        sel = self._label_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        self._label_listbox.delete(idx)
        self._class_labels.pop(idx)
        self._label_listbox.delete(0, tk.END)
        for i, lb in enumerate(self._class_labels):
            self._label_listbox.insert(tk.END, f"  [{i}]  {lb}")

    def _toggle_h2(self, *_):
        state = tk.NORMAL if self._ann_hidden2_on.get() else tk.DISABLED
        self._h2_entry.config(state=state)

    # ── Internal: ratio sum ───────────────────────────────────────────────────

    def _update_ratio_sum(self, *_):
        try:
            total = int(self._train_var.get() or 0) + \
                    int(self._val_var.get()   or 0) + \
                    int(self._test_var.get()  or 0)
        except ValueError:
            total = -1
        if total == 100:
            self._ratio_sum_var.set("Total: 100%  ✓")
            if hasattr(self, "_ratio_lbl"):
                self._ratio_lbl.config(fg="#69DB7C")
        else:
            self._ratio_sum_var.set(f"Total: {total}%  ✗  (harus 100%)")
            if hasattr(self, "_ratio_lbl"):
                self._ratio_lbl.config(fg="#FF6B6B")

    # ── Internal: start click ─────────────────────────────────────────────────

    def _on_start_click(self):
        if self._processing:
            return

        root_folder = self._root_folder_var.get()
        step        = self._active_step
        params      = self.get_params()

        vr = validate_input_folder(root_folder)
        if not vr.is_valid:
            messagebox.showerror("Folder Tidak Valid", vr.message)
            return

        step_prereq = {
            2: ("1_grayscale", "Grayscale (Tahap 1)"),
            3: ("2_resized",   "Resize (Tahap 2)"),
            4: ("3_binary",    "Binarize (Tahap 3)"),
            5: ("4_dataset",   "Create Dataset (Tahap 4)"),
            6: ("5_randomized","Randomize (Tahap 5)"),
        }
        if step in step_prereq:
            subfolder, step_name = step_prereq[step]
            prev_folder = os.path.join(root_folder, subfolder)
            vr = validate_step_input_folder(prev_folder, step_name)
            if not vr.is_valid:
                messagebox.showerror(
                    f"Tahap {step-1} Belum Selesai",
                    f"Folder input untuk tahap ini tidak ditemukan atau kosong:\n"
                    f"{prev_folder}\n\nJalankan {step_name} terlebih dahulu."
                )
                return

        if step == 2:
            vr = validate_resize_params(params["row_out"], params["col_out"])
            if not vr.is_valid:
                messagebox.showerror("Parameter Resize Tidak Valid", vr.message)
                return
        elif step == 3:
            vr = validate_binarize_params(self._threshold_var.get().strip())
            if not vr.is_valid:
                messagebox.showerror("Parameter Binarize Tidak Valid", vr.message)
                return
        elif step == 4:
            vr = validate_dataset_params(self._class_labels)
            if not vr.is_valid:
                messagebox.showerror("Label Tidak Valid", vr.message)
                return
            if not params["output_formats"]:
                messagebox.showerror("Format Output Tidak Valid",
                                      "Pilih minimal satu format output (.npy / .npz / .csv).")
                return
        elif step == 5:
            vr = validate_split_ratios(params["train_pct"], params["val_pct"], params["test_pct"])
            if not vr.is_valid:
                messagebox.showerror("Rasio Split Tidak Valid", vr.message)
                return
            if not params["output_formats"]:
                messagebox.showerror("Format Output Tidak Valid",
                                      "Pilih minimal satu format output (.npy / .npz / .csv).")
                return
        elif step == 6:
            err = self._validate_ann_params(params)
            if err:
                messagebox.showerror("Parameter ANN Tidak Valid", err)
                return

        if self._on_start:
            self._on_start(step, params)

    def _validate_ann_params(self, params) -> str | None:
        """Validasi parameter ANN, return pesan error atau None jika valid."""
        try:
            epochs = int(params["epochs"])
            if epochs <= 0:
                return "Epochs harus bilangan bulat positif."
        except (ValueError, TypeError):
            return "Epochs harus bilangan bulat."

        try:
            lr = float(params["lr"])
            if lr <= 0:
                return "Learning Rate harus > 0."
        except (ValueError, TypeError):
            return "Learning Rate harus berupa angka desimal."

        try:
            batch = int(params["batch"])
            if batch <= 0:
                return "Batch Size harus bilangan bulat positif."
        except (ValueError, TypeError):
            return "Batch Size harus bilangan bulat."

        try:
            m = float(params["momentum"])
            if not (0 <= m < 1):
                return "Momentum harus antara 0 dan 1."
        except (ValueError, TypeError):
            return "Momentum harus berupa angka desimal."

        try:
            float(params["l2"])
        except (ValueError, TypeError):
            return "L2 Lambda harus berupa angka desimal."

        try:
            float(params["lr_decay"])
        except (ValueError, TypeError):
            return "LR Decay harus berupa angka desimal."

        for h in params["hidden"]:
            try:
                v = int(h)
                if v <= 0:
                    return "Jumlah neuron hidden layer harus > 0."
            except (ValueError, TypeError):
                return "Jumlah neuron hidden layer harus bilangan bulat."

        return None

    # ── Internal: validasi prediksi (Tahap 7) ─────────────────────────────────

    def _on_validate_click(self):
        root_folder = self._root_folder_var.get()
        if not root_folder:
            messagebox.showerror("Vision Prep", "Pilih folder input terlebih dahulu.")
            return

        split_name = self._val_split_var.get()
        idx_str    = self._val_index_var.get().strip()

        try:
            idx = int(idx_str)
            if idx < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Indeks Tidak Valid", "Indeks harus bilangan bulat ≥ 0.")
            return

        model_path = os.path.join(root_folder, "output", "model.npy")
        meta_path  = os.path.join(root_folder, "output", "model_meta.json")
        split_dir  = os.path.join(root_folder, "5_randomized", split_name)
        npy_path   = os.path.join(split_dir, f"{split_name}.npy")
        npz_path   = os.path.join(split_dir, f"{split_name}.npz")

        if not os.path.exists(model_path):
            messagebox.showerror(
                "Model Tidak Ditemukan",
                f"File model tidak ditemukan:\n{model_path}\n\n"
                f"Jalankan Tahap 6 (Train ANN) terlebih dahulu."
            )
            return

        if os.path.exists(npy_path):
            data = np.load(npy_path, allow_pickle=True).item()
            X, y = data["X"], data["y"]
            classes = data.get("classes", [])
            shape   = data.get("shape")
        elif os.path.exists(npz_path):
            data = np.load(npz_path, allow_pickle=True)
            X, y = data["X"], data["y"]
            classes = data["classes"].tolist() if "classes" in data else []
            shape   = tuple(data["shape"].tolist()) if "shape" in data else None
        else:
            messagebox.showerror(
                "Data Tidak Ditemukan",
                f"File {split_name}.npy / {split_name}.npz tidak ditemukan di:\n{split_dir}\n\n"
                f"Jalankan Tahap 5 (Randomize) terlebih dahulu."
            )
            return

        n_samples = X.shape[0]
        if idx >= n_samples:
            messagebox.showerror(
                "Indeks Di Luar Rentang",
                f"Indeks {idx} di luar rentang. Subset '{split_name}' "
                f"hanya memiliki {n_samples} sampel (0–{n_samples - 1})."
            )
            return

        # Fallback metadata kelas dari model_meta.json jika tidak ada di data
        if not classes and os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                classes = meta.get("class_names", classes)
                shape   = shape or meta.get("image_shape")
            except Exception:
                pass

        try:
            import sys
            ROOT_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            if ROOT_PATH not in sys.path:
                sys.path.insert(0, ROOT_PATH)
            from ann.network import NeuralNetwork
            model = NeuralNetwork.load(model_path)
        except Exception as exc:
            messagebox.showerror("Vision Prep", f"Gagal memuat model:\n{exc}")
            return

        x_sample = X[idx:idx + 1]
        y_true   = int(y[idx])

        try:
            proba = model.predict_proba(x_sample)[0]
        except Exception as exc:
            messagebox.showerror("Vision Prep", f"Gagal melakukan prediksi:\n{exc}")
            return

        y_pred = int(np.argmax(proba))
        confidence = float(proba[y_pred]) * 100.0

        true_label = classes[y_true] if classes and y_true < len(classes) else str(y_true)
        pred_label = classes[y_pred] if classes and y_pred < len(classes) else str(y_pred)
        is_correct = (y_pred == y_true)

        result_text = (
            f"{'✅ BENAR' if is_correct else '❌ SALAH'}  —  "
            f"Prediksi: {pred_label}  (confidence {confidence:.1f}%)\n"
            f"Label Asli: {true_label}   |   Subset: {split_name}   |   Indeks: {idx}"
        )
        self._val_result_var.set(result_text)
        self._val_result_lbl.config(fg="#69DB7C" if is_correct else "#FF6B6B")

        # ── Tampilkan gambar ──────────────────────────────────────────────────
        self._show_validation_image(
            x_sample[0], shape, true_label, pred_label, confidence, is_correct, split_name, idx
        )

    def _show_validation_image(self, x_flat, shape, true_label, pred_label,
                                 confidence, is_correct, split_name, idx):
        def _show():
            n_features = x_flat.shape[0]
            if shape and shape[0] * shape[1] == n_features:
                h, w = int(shape[0]), int(shape[1])
            else:
                sq = int(n_features ** 0.5)
                h = w = sq
                for hh in range(sq, 0, -1):
                    if n_features % hh == 0:
                        h, w = hh, n_features // hh
                        break

            img = (x_flat.reshape(h, w) * 255.0).clip(0, 255).astype(np.uint8)

            fig, ax = plt.subplots(figsize=(4, 4.5))
            fig.patch.set_facecolor("#F5F5F5")
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            status = "✅ BENAR" if is_correct else "❌ SALAH"
            ax.set_title(
                f"{status}\nPrediksi: {pred_label} ({confidence:.1f}%)\n"
                f"Label Asli: {true_label}",
                fontsize=10,
                color="#1B5E20" if is_correct else "#B71C1C",
            )
            ax.set_xlabel(f"Subset: {split_name}  |  Indeks: {idx}", fontsize=8, color="#666")
            ax.set_xticks([]); ax.set_yticks([])
            plt.tight_layout()
            plt.show()
        threading.Thread(target=_show, daemon=True).start()

    # ── Internal: preview ─────────────────────────────────────────────────────

    def _preview_input(self):
        step = self._active_step
        if step >= 6:
            return
        root = self._root_folder_var.get()
        folder = root if step == 1 else get_step_output_folder(root, step - 1)
        self._open_preview_window(folder, f"Input Tahap {step}")

    def _preview_output(self):
        step = self._active_step
        if step >= 6:
            return
        root = self._root_folder_var.get()
        folder = get_step_output_folder(root, step)
        self._open_preview_window(folder, f"Output Tahap {step}")

    def _open_preview_window(self, folder: str, title: str):
        def _show():
            paths = get_sample_jpg(folder, n=6)
            if not paths:
                self.after(0, lambda: messagebox.showinfo(
                    "Preview", f"Tidak ada gambar .jpg ditemukan di:\n{folder}"))
                return
            n = len(paths)
            cols = min(n, 3)
            rows = (n + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
            fig.suptitle(title, fontsize=11, color="#333")
            fig.patch.set_facecolor("#F5F5F5")
            if n == 1:
                axes = [axes]
            elif rows == 1:
                axes = list(axes)
            else:
                axes = [ax for row in axes for ax in row]
            for path, ax in zip(paths, axes):
                try:
                    img = mpimg.imread(path)
                    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
                    ax.set_title(os.path.basename(path), fontsize=7)
                except Exception as exc:
                    ax.set_title(f"Error: {exc}", fontsize=7)
                ax.axis("off")
            for ax in axes[n:]:
                ax.set_visible(False)
            plt.tight_layout()
            plt.show()
        threading.Thread(target=_show, daemon=True).start()

    # ── Widget helpers ────────────────────────────────────────────────────────

    def _info_label(self, parent, text, is_title=False, is_code=False):
        font = _FONT_BOLD if is_title else ("Consolas", 9) if is_code else _FONT_INFO
        fg   = "#E0E0E0" if is_title else "#A0D4FF" if is_code else "#888"
        tk.Label(parent, text=text, font=font, bg=_FRAME_BG, fg=fg, anchor=tk.W).pack(anchor=tk.W, pady=1)

    def _radio(self, parent, text, var, value):
        tk.Radiobutton(parent, text=text, variable=var, value=value,
                       font=_FONT_LABEL, bg=_FRAME_BG, fg=_LABEL_FG,
                       selectcolor=_ENTRY_BG, activebackground=_FRAME_BG).pack(anchor=tk.W, pady=1)

    def _entry(self, parent, var, width=10):
        return tk.Entry(parent, textvariable=var, width=width,
                        font=_FONT_ENTRY, bg=_ENTRY_BG, fg=_ENTRY_FG,
                        insertbackground=_ENTRY_FG, relief=tk.FLAT)

    def _spacer(self, parent, height=8):
        tk.Frame(parent, bg=_FRAME_BG, height=height).pack()

    def _build_format_checkboxes(self, parent):
        """Checkbox grup format output: NPY / NPZ / CSV (shared step 4 & 5)."""
        self._info_label(parent, "Format Output", is_title=True)
        row = tk.Frame(parent, bg=_FRAME_BG)
        row.pack(anchor=tk.W, pady=2)
        for text, var in [
            (".npy", self._fmt_npy_var),
            (".npz", self._fmt_npz_var),
            (".csv", self._fmt_csv_var),
        ]:
            tk.Checkbutton(row, text=text, variable=var, font=_FONT_LABEL,
                           bg=_FRAME_BG, fg=_LABEL_FG, selectcolor=_ENTRY_BG,
                           activebackground=_FRAME_BG).pack(side=tk.LEFT, padx=(0, 10))
