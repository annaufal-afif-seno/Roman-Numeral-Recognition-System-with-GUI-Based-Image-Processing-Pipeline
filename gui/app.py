"""
gui/app.py
==========
AppController — Kelas utama GUI Tkinter untuk Vision Prep.
Versi ini mendukung:
1. Preview 3 foto input-output secara dinamis.
2. Menyembunyikan PreviewPanel secara otomatis saat masuk ke Tahap 6 (ANN).
3. Menampilkan EvaluationPanel hanya pada Tahap 6 dengan validasi grafik lengkap.
"""

import os
import sys
import json
import glob
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Self
from unittest import result

from gui.panels.step_panel  import StepPanel
from gui.panels.param_panel import ParamPanel
from gui.panels.log_panel   import LogPanel

from utils.worker  import ProcessingWorker
from utils.file_io import get_step_output_folder, count_jpg_files

from core.grayscale  import process_grayscale_folder
from core.resize     import process_resize_folder
from core.binarize   import process_binarize_folder
from core.dataset    import process_dataset_folder
from core.randomize  import process_randomize_folder

from gui.panels.preview_panel import PreviewPanel
from gui.panels.evaluation_panel import EvaluationPanel


_WIN_TITLE  = "Vision Prep  v1.1"
_WIN_W      = 1200
_WIN_H      = 760
_WIN_MIN_W  = 900
_WIN_MIN_H  = 600
_BG_MAIN    = "#121220"


class AppController:

    def __init__(self):
        self._root        = tk.Tk()
        self._root.title(_WIN_TITLE)
        self._root.geometry(f"{_WIN_W}x{_WIN_H}")
        self._root.minsize(_WIN_MIN_W, _WIN_MIN_H)
        self._root.configure(bg=_BG_MAIN)

        self._root_folder : str | None = None
        self._active_step : int        = 1
        self._worker      : ProcessingWorker | None = None

        self._build_ui()

    def _build_ui(self):
        # --- Top Bar ---
        top = tk.Frame(self._root, bg="#1A1A2E", height=48)
        top.pack(fill="x", side="top")
        top.pack_propagate(False)

        tk.Label(top, text="◈  Vision Prep", bg="#1A1A2E",
                 fg="#7EB8F7", font=("Consolas", 12, "bold")).pack(side="left", padx=(16, 0), pady=10)
        tk.Label(top, text="v1.1", bg="#1A1A2E",
                 fg="#555577", font=("Consolas", 8)).pack(side="left", padx=(4, 20), pady=14)

        self._btn_browse = tk.Button(
            top, text="⊞  Browse Folder",
            bg="#2A2A4A", fg="#A0C4FF",
            activebackground="#3A3A5A", activeforeground="#FFFFFF",
            relief="flat", padx=12, pady=6, font=("Consolas", 9),
            command=self._on_browse,
        )
        self._btn_browse.pack(side="left", padx=4, pady=8)

        self._var_folder = tk.StringVar(value="")
        self._lbl_folder = tk.Label(
            top, text="— Pilih folder gambar input —",
            bg="#1A1A2E", fg="#6A6A9A", font=("Consolas", 8), anchor="w",
        )
        self._lbl_folder.pack(side="left", padx=8, fill="x", expand=True)

        # --- Content Area ---
        content = tk.Frame(self._root, bg=_BG_MAIN)
        content.pack(fill="both", expand=True)

        # Left Column: Step Navigation
        self._step_panel = StepPanel(content, on_step_select=self._on_step_select)
        self._step_panel.pack(side="left", fill="y", padx=(8, 0), pady=8)

        # Right Column: Main Workspace
        self._right_frame = tk.Frame(content, bg=_BG_MAIN)
        self._right_frame.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        
        # Grid Configuration untuk Workspace Utama
        self._right_frame.grid_columnconfigure(0, weight=1)       # Kolom Parameter (Flexible)
        self._right_frame.grid_columnconfigure(1, weight=0, minsize=400) # Kolom Preview (Fix)
        self._right_frame.grid_rowconfigure(0, weight=1)          # Atas (Param & Preview)
        self._right_frame.grid_rowconfigure(1, weight=0)          # Bawah (Log & Eval)

        # 1. ParamPanel (Kiri Atas)
        self._param_panel = ParamPanel(
            self._right_frame, 
            on_start=self._on_start_step,
            root_folder_var=self._var_folder
        )
        self._param_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=(0, 5))

        # 2. PreviewPanel (Kanan Atas)
        self.preview_panel = PreviewPanel(self._right_frame)
        self.preview_panel.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=(0, 5))

        # 3. Bottom Container (Untuk Log Output & Evaluation Panel)
        self._bottom_area = tk.Frame(self._right_frame, bg=_BG_MAIN)
        self._bottom_area.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        # 4. LogPanel (Berada di dalam bottom container)
        self._log_panel = LogPanel(self._bottom_area)
        self._log_panel.pack(fill="x", ipady=6, pady=(0, 5))

        # 5. EvaluationPanel (Berada di bawah LogPanel)
        self.evaluation_panel = EvaluationPanel(self._bottom_area)
        # Jangan langsung di-pack secara permanen, biarkan dikontrol lewat _on_step_select
        self.evaluation_panel.pack_forget()

    def _on_browse(self):
        folder = filedialog.askdirectory(title="Pilih Folder Gambar Input")
        if not folder:
            return
        count = count_jpg_files(folder)
        self._step_panel.update_file_counter(count, folder)
        if count == 0:
            messagebox.showwarning("Vision Prep", f"Folder tidak mengandung file .jpg:\n{folder}")
            self._log_panel.append(f"⚠  Tidak ada .jpg di: {folder}", "log_warn")
            self._step_panel.set_enabled(False)
            self._root_folder = None
            self._var_folder.set("")
            self._lbl_folder.config(text="— Pilih folder gambar input —")
        else:
            self._root_folder = folder
            self._var_folder.set(folder)
            self._lbl_folder.config(text=folder)
            self._log_panel.append(f"[Browse] Folder dipilih: {folder}  ({count} file .jpg)", "log_info")
            self._step_panel.set_enabled(True)

    def _on_step_select(self, step: int):
        self._active_step = step
        self._param_panel.show_step(step)

        # KONDISIONAL LAYOUT JIKA MEMBUKA PAGE TRAIN ANN (TAHAP 6)
        if step == 6:
            # 1. Sembunyikan Grid Preview Panel agar area kosong tidak terlihat pincang
            self.preview_panel.grid_remove()
            # 2. Lebarkan ParamPanel agar mengambil porsi grid secara penuh ke kanan
            self._param_panel.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=0, pady=(0, 5))
            # 3. Munculkan EvaluationPanel di area bawah
            self.evaluation_panel.pack(fill="x", pady=(5, 0))
        else:
            # Kembalikan ke susunan normal berdampingan untuk Tahap 1 - 5
            self._param_panel.grid(row=0, column=0, columnspan=1, sticky="nsew", padx=(0, 5), pady=(0, 5))
            self.preview_panel.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=(0, 5))
            # Sembunyikan EvaluationPanel karena tidak relevan di pemrosesan gambar awal
            self.evaluation_panel.pack_forget()

    def _on_start_step(self, step: int, params: dict):
        if self._root_folder is None:
            messagebox.showerror("Vision Prep", "Pilih folder input terlebih dahulu.")
            return
        if self._worker and self._worker.is_running():
            messagebox.showinfo("Vision Prep", "Proses sedang berjalan. Tunggu hingga selesai.")
            return

        task_fn = self._build_task_fn(step, params)
        if task_fn is None:
            return

        self._log_panel.reset_progress()
        self._log_panel.set_status("running")
        self._param_panel.set_processing(True)

        self._worker = ProcessingWorker(
            root=self._root,
            task_fn=task_fn,
            on_done=self._on_task_done,
            on_error=self._on_task_error,
            on_log=lambda msg, tag: self._log_panel.append(msg, tag),
            on_progress=lambda cur, tot: self._log_panel.set_progress(cur, tot),
        )
        self._worker.start()

    def _build_task_fn(self, step: int, params: dict):
        rf = self._root_folder

        if step == 1:
            inp = rf
            out = get_step_output_folder(rf, 1)
            return lambda pcb, lcb: process_grayscale_folder(inp, out, pcb, lcb)

        elif step == 2:
            try:
                rows = int(params.get("row_out", "32"))
                cols = int(params.get("col_out", "32"))
                if rows <= 0 or cols <= 0:
                    raise ValueError
            except (ValueError, TypeError):
                messagebox.showerror("Vision Prep", "Row dan Col harus bilangan bulat positif.")
                return None
            method = params.get("pooling_mode", "average")
            inp = get_step_output_folder(rf, 1)
            out = get_step_output_folder(rf, 2)
            return lambda pcb, lcb: process_resize_folder(inp, out, rows, cols, method, pcb, lcb)

        elif step == 3:
            thr = params.get("threshold")
            inp = get_step_output_folder(rf, 2)
            out = get_step_output_folder(rf, 3)
            return lambda pcb, lcb: process_binarize_folder(inp, out, thr, pcb, lcb)

        elif step == 4:
            labels = params.get("labels", [])
            output_formats = params.get("output_formats") or ["npy", "csv"]
            inp = get_step_output_folder(rf, 3)
            out = get_step_output_folder(rf, 4)
            import os as _os
            has_subfolders = any(
                _os.path.isdir(_os.path.join(inp, e)) for e in _os.listdir(inp)
            ) if _os.path.isdir(inp) else False
            labels_map = {name: idx for idx, name in enumerate(labels)} if labels else None
            if has_subfolders and not labels:
                messagebox.showerror("Vision Prep", "Minimal satu label kelas harus diisi.")
                return None
            return lambda pcb, lcb: process_dataset_folder(
                inp, out, labels_map, pcb, lcb, output_formats=output_formats)

        elif step == 5:
            try:
                train = float(params.get("train_pct", "70"))
                val   = float(params.get("val_pct",   "15"))
                test  = float(params.get("test_pct",  "15"))
                if abs(train + val + test - 100.0) > 0.01:
                    raise ValueError("Rasio tidak berjumlah 100%")
            except (ValueError, TypeError) as e:
                messagebox.showerror("Vision Prep", str(e))
                return None
            output_formats = params.get("output_formats") or ["npy", "csv"]
            inp = get_step_output_folder(rf, 4)
            out = get_step_output_folder(rf, 5)
            stratified = params.get("stratified", True)
            return lambda pcb, lcb: process_randomize_folder(
                inp, out, train / 100, val / 100, test / 100, stratified, 42, pcb, lcb,
                output_formats=output_formats)

        elif step == 6:
            return self._build_ann_task(rf, params)

        return None

    def _build_ann_task(self, rf: str, params: dict):
        """Bangun task function untuk ANN Training (Tahap 6)."""
        try:
            hidden_sizes = [int(h) for h in params["hidden"]]
            epochs       = int(params["epochs"])
            lr           = float(params["lr"])
            batch_size   = int(params["batch"])
            momentum     = float(params["momentum"])
            l2_lambda    = float(params["l2"])
            lr_decay     = float(params["lr_decay"])
            activation   = params["activation"]
        except (ValueError, TypeError) as e:
            messagebox.showerror("Vision Prep", f"Parameter ANN tidak valid: {e}")
            return None

        dataset_folder = get_step_output_folder(rf, 5)
        output_dir     = os.path.join(rf, "output")

        def _ann_task(progress_cb, log_cb):
            import numpy as np
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec

            ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if ROOT_PATH not in sys.path:
                sys.path.insert(0, ROOT_PATH)

            from ann.network  import NeuralNetwork
            from ann.metrics  import per_class_metrics
            from ann.losses   import one_hot_encode

            os.makedirs(output_dir, exist_ok=True)

            # Load dataset
            log_cb("[ANN] Memuat dataset dari 5_randomized/ ...")
            progress_cb(0, 10)

            def _load(split_name):
                npy_path = os.path.join(dataset_folder, split_name, f"{split_name}.npy")
                npz_path = os.path.join(dataset_folder, split_name, f"{split_name}.npz")
                if os.path.exists(npy_path):
                    d = np.load(npy_path, allow_pickle=True).item()
                    return (d["X"].astype(np.float64), d["y"].astype(np.int32),
                            d.get("classes", []), d.get("shape"))
                if os.path.exists(npz_path):
                    d = np.load(npz_path, allow_pickle=True)
                    classes = d["classes"].tolist() if "classes" in d else []
                    shape   = tuple(d["shape"].tolist()) if "shape" in d else None
                    return d["X"].astype(np.float64), d["y"].astype(np.int32), classes, shape
                raise FileNotFoundError(
                    f"File tidak ditemukan: {npy_path} / {npz_path}\n"
                    "Pastikan Tahap 5 (Randomize) sudah dijalankan."
                )

            X_train, y_train, classes, image_shape = _load("train")
            X_val,   y_val,   _,       _           = _load("val")
            X_test,  y_test,  _,       _           = _load("test")

            n_features = X_train.shape[1]
            n_classes  = len(classes) if classes else len(np.unique(np.concatenate([y_train, y_val, y_test])))

            log_cb(f"[ANN] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
            log_cb(f"[ANN] Fitur: {n_features} | Kelas: {n_classes} ({', '.join(classes)})")
            progress_cb(1, 10)

            # Bangun model
            layer_sizes = [n_features] + hidden_sizes + [n_classes]
            log_cb(f"[ANN] Arsitektur: {' → '.join(map(str, layer_sizes))}")
            model = NeuralNetwork(
                layer_sizes=layer_sizes, hidden_act=activation,
                loss_fn="cross_entropy", lr=lr, momentum=momentum,
                l2_lambda=l2_lambda, seed=42,
            )
            progress_cb(2, 10)

            # Training
            log_cb(f"[ANN] Memulai training {epochs} epoch, batch={batch_size} ...")
            def _progress_epoch(epoch, total_epochs):
                p = 2 + int(6 * epoch / total_epochs)
                progress_cb(p, 10)

            history = model.fit(
                X_train, y_train, X_val, y_val,
                epochs=epochs, batch_size=batch_size,
                verbose=False,
                log_callback=log_cb,
                progress_callback=_progress_epoch,
                lr_decay=lr_decay,
            )
            progress_cb(8, 10)

            # Evaluasi
            log_cb("[ANN] Evaluasi di test set ...")
            result = model.evaluate(X_test, y_test, class_names=classes)
            log_cb(f"[ANN] ✓ Test Accuracy : {result['accuracy']*100:.2f}%")
            log_cb(f"[ANN] ✓ Test Loss     : {result['loss']:.6f}")
            progress_cb(9, 10)

            # Simpan model & Metadata
            model_path = os.path.join(output_dir, "model.npy")
            model.save(model_path)
            meta_path = os.path.join(output_dir, "model_meta.json")
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump({
                    "class_names" : classes,
                    "n_features"  : int(n_features),
                    "n_classes"   : int(n_classes),
                    "image_shape" : list(image_shape) if image_shape else None,
                    "dataset_folder": dataset_folder,
                }, mf, indent=2, ensure_ascii=False)

            # Plot Kurva Evaluasi
            ep_list    = list(range(1, len(history["train_loss"]) + 1))
            train_loss = history["train_loss"]
            val_loss   = history["val_loss"]
            train_acc  = [a * 100 for a in history["train_acc"]]
            val_acc    = [a * 100 for a in history["val_acc"]]

            fig = plt.figure(figsize=(12, 5))
            gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.3)
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.plot(ep_list, train_loss, label="Train Loss", color="#2196F3")
            ax1.plot(ep_list, val_loss,   label="Val Loss",   color="#FF5722", linestyle="--")
            ax1.legend(); ax1.grid(True, alpha=0.3)

            ax2 = fig.add_subplot(gs[0, 1])
            ax2.plot(ep_list, train_acc, label="Train Acc", color="#4CAF50")
            ax2.plot(ep_list, val_acc,   label="Val Acc",   color="#FF9800", linestyle="--")
            ax2.set_ylim(0, 105); ax2.legend(); ax2.grid(True, alpha=0.3)

            curves_path = os.path.join(output_dir, "training_curves.png")
            fig.savefig(curves_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            # Confusion matrix
            cm      = result["confusion_matrix"]
            fig2, ax = plt.subplots()
            ax.imshow(cm, cmap="Blues")
            cm_path = os.path.join(output_dir, "confusion_matrix.png")
            fig2.savefig(cm_path, dpi=150, bbox_inches="tight")
            plt.close(fig2)

            progress_cb(10, 10)
            return {"success": 1, "failed": 0, "accuracy": result["accuracy"]}

        return _ann_task

    def _on_task_done(self, result: dict):
        self._param_panel.set_processing(False)
        self._log_panel.set_status("done")

        # JIKA SELESAI TRANING ANN (TAHAP 6)
        if self._active_step == 6:
            acc = result.get("accuracy", 0)
            self._log_panel.append(
                f"✓ ANN Training selesai — Test Accuracy: {acc*100:.2f}% "
                f"| Memuat grafik validasi otomatis...",
                "log_ok"
            )
            # CEK VALIDASI DI SERTAI GAMBAR SECARA OTOMATIS
            self.evaluation_panel.load_images()
        
        # JIKA SELESAI TAHAP 1 - 5 (PEMROSESAN GAMBAR)
        else:
            success = result.get("success", 0)
            failed  = result.get("failed", 0)
            self._log_panel.append(f"✓ Selesai — {success} berhasil, {failed} gagal", "log_ok")

            # MENGAMBIL MINIMAL 3 FOTO INPUT-OUTPUT SECARA DINAMIS
            input_imgs  = sorted(glob.glob(os.path.join(self._root_folder, "*.jpg")))
            output_folder = get_step_output_folder(self._root_folder, self._active_step)
            output_imgs = sorted(glob.glob(os.path.join(output_folder, "*.jpg")))

            if input_imgs and output_imgs:
                # Mengirimkan list 3 pasang gambar teratas ke PreviewPanel
                max_preview = min(3, len(input_imgs), len(output_imgs))
                selected_inputs  = input_imgs[:max_preview]
                selected_outputs = output_imgs[:max_preview]
                
                # Mengirimkan list data foto ke modul preview panel Anda
                self.preview_panel.load_preview(selected_inputs, selected_outputs)

        self._step_panel.mark_step_done(self._active_step)

    def _on_task_error(self, err_msg: str):
        self._param_panel.set_processing(False)
        self._log_panel.set_status("error")
        self._log_panel.append(f"✗ Error: {err_msg}", "log_error")
        messagebox.showerror("Vision Prep — Error", err_msg[:300])

    def run(self):
        self._root.mainloop()