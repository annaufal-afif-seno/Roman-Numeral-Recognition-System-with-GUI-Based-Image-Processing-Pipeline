"""
gui/panels/preview_panel.py
===========================
Panel untuk menampilkan preview gambar Input dan Output secara berpasangan.
Mendukung penampilan hingga 3 pasang foto sekaligus dengan ukuran adaptif.
"""

import os
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

_BG_PANEL   = "#1A1A2E"
_BG_HEADER  = "#222240"
_TXT_MAIN   = "#E0E0FF"
_TXT_MUTED  = "#8A8A9F"
_BORDER_CLR = "#3A3A5A"


class PreviewPanel(tk.Frame):

    def __init__(self, parent):
        super().__init__(parent, bg=_BG_PANEL, highlightbackground=_BORDER_CLR, highlightthickness=1)
        
        # Header Panel
        self._header = tk.Frame(self, bg=_BG_HEADER, height=32)
        self._header.pack(fill="x", side="top")
        self._header.pack_propagate(False)
        
        tk.Label(
            self._header, text="👁  Live Preview (3 Samples)", 
            bg=_BG_HEADER, fg="#7EB8F7", font=("Consolas", 9, "bold")
        ).pack(side="left", padx=10, pady=6)

        # Container Utama untuk Grid Gambar
        self._grid_container = tk.Frame(self, bg=_BG_PANEL)
        self._grid_container.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Konfigurasi 3 Kolom agar seimbang
        for i in range(3):
            self._grid_container.grid_columnconfigure(i, weight=1, uniform="equal")
            
        self._input_labels = []
        self._output_labels = []
        self._image_cache = []  # Mencegah Garbage Collection Tkinter

        self._build_empty_slots()

    def _build_empty_slots(self):
        """Membuat placeholder kosong untuk 3 pasang gambar input-output."""
        # Bersihkan container jika ada widget lama
        for widget in self._grid_container.winfo_children():
            widget.destroy()
            
        self._input_labels.clear()
        self._output_labels.clear()

        # Dimensi kotak placeholder default
        box_w, box_h = 100, 100

        for col in range(3):
            # Frame Wrapper per Kolom Gambar Pasangan
            col_frame = tk.Frame(self._grid_container, bg=_BG_PANEL)
            col_frame.grid(row=0, column=col, padx=4, sticky="nsew")
            
            # Sub-header nomor sampel
            tk.Label(
                col_frame, text=f"Sample {col+1}", 
                bg=_BG_PANEL, fg=_TXT_MUTED, font=("Consolas", 8)
            ).pack(anchor="center", pady=(0, 2))

            # Bagian Input
            tk.Label(col_frame, text="Input", bg=_BG_PANEL, fg="#A0C4FF", font=("Consolas", 7)).pack(anchor="w")
            in_lbl = tk.Label(col_frame, text="No Image", bg="#121220", fg=_TXT_MUTED, width=12, height=5, relief="solid", bd=1)
            in_lbl.pack(fill="both", expand=True, pady=(0, 5))
            self._input_labels.append(in_lbl)

            # Bagian Output
            tk.Label(col_frame, text="Output", bg=_BG_PANEL, fg="#FFB3BA", font=("Consolas", 7)).pack(anchor="w")
            out_lbl = tk.Label(col_frame, text="No Image", bg="#121220", fg=_TXT_MUTED, width=12, height=5, relief="solid", bd=1)
            out_lbl.pack(fill="both", expand=True)
            self._output_labels.append(out_lbl)

    def load_preview(self, input_folder: str, output_folder: str):
        """
        Memuat otomatis hingga 3 file gambar .jpg dari folder input dan output.
        Ukuran gambar otomatis disesuaikan secara dinamis mengikuti ruang widget.
        """
        import glob
        
        if not input_folder or not output_folder:
            return

        # Ambil list file gambar valid
        in_files = sorted(glob.glob(os.path.join(input_folder, "*.jpg")))
        out_files = sorted(glob.glob(os.path.join(output_folder, "*.jpg")))

        if not in_files or not out_files:
            return

        # Reset cache gambar agar memori bersih
        self._image_cache.clear()
        
        # Tentukan batas maksimal sampel yang mau diambil (maksimal 3)
        num_samples = min(3, len(in_files), len(out_files))
        
        # Hitung ukuran bounding box gambar yang ideal secara dinamis
        # Mengambil lebar komponen dikurangi padding dibagi jumlah kolom
        panel_width = self._grid_container.winfo_width()
        if panel_width < 100:  # Antisipasi jika widget belum dirender sempurna
            img_w = 105
        else:
            img_w = max(90, int((panel_width - 32) / 3))
        img_h = img_w  # Buat aspek rasio kotak 1:1 atau sesuaikan kebutuhan

        for i in range(num_samples):
            try:
                # 1. Render Gambar Input
                img_in = Image.open(in_files[i])
                img_in = img_in.resize((img_w, img_h), Image.Resampling.LANCZOS)
                tk_in = ImageTk.PhotoImage(img_in)
                self._image_cache.append(tk_in)
                
                self._input_labels[i].config(image=tk_in, text="")
                
                # 2. Render Gambar Output
                img_out = Image.open(out_files[i])
                img_out = img_out.resize((img_w, img_h), Image.Resampling.LANCZOS)
                tk_out = ImageTk.PhotoImage(img_out)
                self._image_cache.append(tk_out)
                
                self._output_labels[i].config(image=tk_out, text="")
                
            except Exception as e:
                print(f"Gagal memuat preview gambar ke-{i}: {e}")