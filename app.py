"""
app.py — Interactive Desktop GUI for Live Lab Demo & Real-Time DIP Parameter Tuning
Course: CEN 444 (Digital Image Processing Lab) — Bahria University Islamabad (H-11)
Student: Haris Mehmood (01-134232-246) | BSCS-7A

Features:
  - Load any of the 40 benchmark test images across 4 lighting/noise conditions
  - Upload any custom camera photograph or scan (.png, .jpg, .jpeg, .bmp)
  - Built-in Freehand Drawing Pad to write mathematical expressions live during Demo!
  - Live DIP Parameter Tuning Sidebar (Color Space, Filter & Kernel Size, Contrast/CLAHE,
    Threshold Method/Block Size/C/Global T, Morphology Operation/Shape/Kernels, Edge Map)
  - Real-time 6-Panel Stage-by-Stage Visualization + Segmented 28x28 Patches + Metrics
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageTk

from config import DEFAULT_CONFIG, PipelineConfig
from dataset.generate_dataset import generate_benchmark_dataset
from src.engine import ExpressionRecognitionEngine, PipelineRunResult
from src.visualizer import save_stage_progression_figure


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


class FreehandDrawDialog(tk.Toplevel):
    """Popup white-paper drawing canvas so the instructor/student can write math live."""

    def __init__(self, parent: "DIPMathApp"):
        super().__init__(parent)
        self.parent_app = parent
        self.title("Write Handwritten Mathematical Expression Live")
        self.geometry("760x320")
        self.configure(bg="#EEF3F8")
        self.resizable(False, False)

        self.canvas_w = 720
        self.canvas_h = 200
        self.pil_img = Image.new("RGB", (self.canvas_w, self.canvas_h), (245, 245, 242))
        self.pil_draw = ImageDraw.Draw(self.pil_img)
        self._last_xy = None

        lbl = tk.Label(
            self,
            text="Draw any single-line expression (digits 0-9 and +  -  *  /  (  )  =) using mouse/pen:",
            font=("Segoe UI", 10, "bold"),
            bg="#EEF3F8",
            fg="#1F4E79",
        )
        lbl.pack(pady=(10, 4))

        self.tk_canvas = tk.Canvas(
            self, width=self.canvas_w, height=self.canvas_h,
            bg="#F5F5F2", highlightthickness=2, highlightbackground="#1F4E79", cursor="pencil"
        )
        self.tk_canvas.pack(padx=16, pady=4)
        self.tk_canvas.bind("<ButtonPress-1>", self._on_press)
        self.tk_canvas.bind("<B1-Motion>", self._on_drag)
        self.tk_canvas.bind("<ButtonRelease-1>", self._on_release)

        btn_row = tk.Frame(self, bg="#EEF3F8")
        btn_row.pack(pady=10)

        self.pen_width = tk.IntVar(value=5)
        tk.Label(btn_row, text="Pen Width:", bg="#EEF3F8", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Spinbox(btn_row, from_=3, to=10, textvariable=self.pen_width, width=4).pack(side=tk.LEFT, padx=(0, 16))

        tk.Button(
            btn_row, text="Clear Pad", command=self._clear,
            bg="#D9534F", fg="white", font=("Segoe UI", 9, "bold"), padx=12, pady=4, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            btn_row, text="Run DIP Pipeline on Drawing", command=self._submit,
            bg="#1F4E79", fg="white", font=("Segoe UI", 10, "bold"), padx=16, pady=4, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=6)

    def _on_press(self, event):
        self._last_xy = (event.x, event.y)

    def _on_drag(self, event):
        if self._last_xy is not None:
            w = int(self.pen_width.get())
            x0, y0 = self._last_xy
            self.tk_canvas.create_line(
                x0, y0, event.x, event.y,
                width=w, fill="#1C1E21", capstyle=tk.ROUND, smooth=True
            )
            self.pil_draw.line([(x0, y0), (event.x, event.y)], fill=(28, 30, 33), width=w)
        self._last_xy = (event.x, event.y)

    def _on_release(self, _event):
        self._last_xy = None

    def _clear(self):
        self.tk_canvas.delete("all")
        self.pil_img = Image.new("RGB", (self.canvas_w, self.canvas_h), (245, 245, 242))
        self.pil_draw = ImageDraw.Draw(self.pil_img)

    def _submit(self):
        rgb = np.array(self.pil_img, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.parent_app.load_custom_array(bgr, label="Live Freehand Drawing")
        self.destroy()


class DIPMathApp(tk.Tk):
    """Main desktop interface for CEN 444 Handwritten Math Expression Recognition."""

    def __init__(self):
        super().__init__()
        self.title("CEN 444 DIP Lab — Handwritten Mathematical Expression Recognition (Haris Mehmood | 01-134232-246)")
        self.geometry("1360x830")
        self.minsize(1180, 740)
        self.configure(bg="#F2F6FA")

        csv_path = os.path.join(ROOT_DIR, "dataset", "ground_truth.csv")
        if not os.path.exists(csv_path):
            generate_benchmark_dataset()
        self.gt_df = pd.read_csv(csv_path)

        self.engine = ExpressionRecognitionEngine()
        self.current_bgr: Optional[np.ndarray] = None
        self.current_ref_mask: Optional[np.ndarray] = None
        self.current_label: str = ""
        self.current_gt_note: str = ""
        self.last_result: Optional[PipelineRunResult] = None
        self._photo_refs = []

        self._init_vars()
        self._build_layout()
        self._load_dataset_sample(0)

    def _init_vars(self):
        c = DEFAULT_CONFIG
        self.var_sample = tk.StringVar()
        self.var_color = tk.StringVar(value=c.color_space)
        self.var_filter = tk.StringVar(value=c.filter_type)
        self.var_ksize = tk.IntVar(value=c.filter_kernel_size)
        self.var_contrast = tk.StringVar(value=c.contrast_method)
        self.var_clip = tk.DoubleVar(value=c.clahe_clip_limit)
        self.var_thresh = tk.StringVar(value=c.threshold_method)
        self.var_glob_t = tk.IntVar(value=c.global_threshold_val)
        self.var_block = tk.IntVar(value=c.adaptive_block_size)
        self.var_c = tk.IntVar(value=c.adaptive_c)
        self.var_morph = tk.StringVar(value=c.morph_operation)
        self.var_mshape = tk.StringVar(value=c.morph_kernel_shape)
        self.var_open_k = tk.IntVar(value=c.open_kernel_size)
        self.var_close_k = tk.IntVar(value=c.close_kernel_size)
        self.var_edge = tk.StringVar(value=c.edge_method)
        self.var_show_edges = tk.BooleanVar(value=False)

    def _build_layout(self):
        # Top Header Banner
        hdr = tk.Frame(self, bg="#1F4E79", height=54)
        hdr.pack(side=tk.TOP, fill=tk.X)
        tk.Label(
            hdr,
            text="Handwritten Mathematical Expression Recognition Using Digital Image Processing",
            font=("Segoe UI", 14, "bold"),
            bg="#1F4E79",
            fg="white",
        ).pack(side=tk.LEFT, padx=16, pady=10)
        tk.Label(
            hdr,
            text="CEN 444 | Bahria University Islamabad (H-11) | Haris Mehmood (01-134232-246)",
            font=("Segoe UI", 9),
            bg="#1F4E79",
            fg="#D9EAF7",
        ).pack(side=tk.RIGHT, padx=16)

        # Toolbar for Image Input Selection
        tbar = tk.Frame(self, bg="#D9EAF7", pady=6, padx=12)
        tbar.pack(side=tk.TOP, fill=tk.X)

        tk.Label(tbar, text="Test Dataset Sample:", bg="#D9EAF7", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        sample_items = [
            f"#{int(r['id']):02d} [{r['condition']}]  {r['expression']}  (Ans: {r['expected_value']})"
            for _, r in self.gt_df.iterrows()
        ]
        self.cmb_sample = ttk.Combobox(tbar, textvariable=self.var_sample, values=sample_items, width=44, state="readonly")
        self.cmb_sample.current(0)
        self.cmb_sample.pack(side=tk.LEFT, padx=8)
        self.cmb_sample.bind("<<ComboboxSelected>>", lambda _e: self._load_dataset_sample(self.cmb_sample.current()))

        tk.Button(
            tbar, text="Upload Image...", command=self._browse_image,
            bg="#2B6CB0", fg="white", font=("Segoe UI", 9, "bold"), padx=10, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            tbar, text="Draw Expression Live", command=lambda: FreehandDrawDialog(self),
            bg="#2F855A", fg="white", font=("Segoe UI", 9, "bold"), padx=10, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            tbar, text="Reset Default DIP Params", command=self._reset_defaults,
            bg="#4A5568", fg="white", font=("Segoe UI", 9), padx=10, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            tbar, text="Export 6-Panel Figure", command=self._export_figure,
            bg="#1F4E79", fg="white", font=("Segoe UI", 9, "bold"), padx=10, relief=tk.FLAT
        ).pack(side=tk.RIGHT, padx=5)

        # Main Content Area: Left Sidebar (Controls) + Right Stage Grid & Results
        body = tk.Frame(self, bg="#F2F6FA")
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Left Parameter Sidebar
        side = tk.LabelFrame(
            body, text=" Live DIP Parameter Tuning ", font=("Segoe UI", 10, "bold"),
            bg="white", fg="#1F4E79", padx=10, pady=8, width=290
        )
        side.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        side.pack_propagate(False)

        self._add_combo(side, "1. Color-Space Channel:", self.var_color, ["grayscale", "lab_l", "hsv_v"])
        self._add_combo(side, "2. Spatial Noise Filter:", self.var_filter, ["gaussian", "median", "bilateral", "none"])
        self._add_scale(side, "Filter Kernel Size (odd):", self.var_ksize, 3, 9, res=2)
        self._add_combo(side, "3. Contrast Enhancement:", self.var_contrast, ["clahe", "hist_eq", "none"])
        self._add_scale(side, "CLAHE Clip Limit:", self.var_clip, 0.5, 6.0, res=0.5)
        self._add_combo(side, "4. Thresholding Method:", self.var_thresh, ["adaptive_gaussian", "adaptive_mean", "otsu", "global"])
        self._add_scale(side, "Adaptive Block Size (odd):", self.var_block, 7, 39, res=2)
        self._add_scale(side, "Adaptive Offset (C):", self.var_c, 1, 20, res=1)
        self._add_scale(side, "Global Fixed Threshold (T):", self.var_glob_t, 40, 220, res=5)
        self._add_combo(side, "5. Morphology Operation:", self.var_morph, ["open_close", "opening", "closing", "erosion", "dilation", "none"])
        self._add_combo(side, "Structuring Element Shape:", self.var_mshape, ["rect", "cross", "ellipse"])
        self._add_scale(side, "Opening / Closing Kernel:", self.var_close_k, 1, 7, res=1)

        chk = tk.Checkbutton(
            side, text="Show Edge Map (Canny/Sobel) in Panel (d)",
            variable=self.var_show_edges, command=self.run_current,
            bg="white", font=("Segoe UI", 8, "bold"), fg="#1F4E79"
        )
        chk.pack(anchor="w", pady=(6, 2))
        self._add_combo(side, "Edge Detector:", self.var_edge, ["canny", "sobel", "laplacian"])

        tk.Button(
            side, text="Apply & Re-Run Pipeline", command=self.run_current,
            bg="#1F4E79", fg="white", font=("Segoe UI", 10, "bold"), pady=6, relief=tk.FLAT
        ).pack(fill=tk.X, pady=(10, 2))

        # Right Visualization & Output Area
        right = tk.Frame(body, bg="#F2F6FA")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 3x2 Stage Visualization Grid
        grid_frame = tk.Frame(right, bg="#F2F6FA")
        grid_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.panel_titles = []
        self.panel_imgs = []
        for idx in range(6):
            r, c = divmod(idx, 3)
            grid_frame.grid_rowconfigure(r, weight=1)
            grid_frame.grid_columnconfigure(c, weight=1)
            card = tk.Frame(grid_frame, bg="white", bd=1, relief=tk.SOLID)
            card.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
            tl = tk.Label(card, text=f"Stage {idx + 1}", font=("Segoe UI", 9, "bold"), bg="#EAF2F8", fg="#1F4E79", pady=3)
            tl.pack(side=tk.TOP, fill=tk.X)
            il = tk.Label(card, bg="white")
            il.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=4)
            self.panel_titles.append(tl)
            self.panel_imgs.append(il)

        # Bottom Evaluation & Solver Result Dashboard
        res_box = tk.Frame(right, bg="white", bd=1, relief=tk.SOLID, padx=14, pady=10)
        res_box.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=(4, 0))

        self.lbl_expr = tk.Label(res_box, text="Recognized Expression: —", font=("Consolas", 15, "bold"), bg="white", fg="#10253F")
        self.lbl_expr.pack(anchor="w")

        self.lbl_ans = tk.Label(res_box, text="Evaluated Result: —", font=("Segoe UI", 14, "bold"), bg="white", fg="#C53030")
        self.lbl_ans.pack(anchor="w", pady=(2, 2))

        self.lbl_status = tk.Label(res_box, text="Compiler Check: —", font=("Segoe UI", 9, "bold"), bg="white", fg="#2F855A")
        self.lbl_status.pack(anchor="w")

        self.lbl_metrics = tk.Label(res_box, text="Metrics: —", font=("Consolas", 9), bg="white", fg="#4A5568")
        self.lbl_metrics.pack(anchor="w", pady=(2, 0))

    def _add_combo(self, parent, label_txt, var, values):
        tk.Label(parent, text=label_txt, bg="white", font=("Segoe UI", 8, "bold"), fg="#2D3748").pack(anchor="w", pady=(4, 0))
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        cb.pack(fill=tk.X, pady=(1, 2))
        cb.bind("<<ComboboxSelected>>", lambda _e: self.run_current())

    def _add_scale(self, parent, label_txt, var, frm, to, res=1):
        row = tk.Frame(parent, bg="white")
        row.pack(fill=tk.X, pady=(3, 0))
        tk.Label(row, text=label_txt, bg="white", font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Label(row, textvariable=var, bg="white", font=("Consolas", 8, "bold"), fg="#1F4E79").pack(side=tk.RIGHT)
        sc = tk.Scale(
            parent, variable=var, from_=frm, to=to, resolution=res,
            orient=tk.HORIZONTAL, showvalue=False, bg="white", highlightthickness=0,
            length=240, sliderlength=14, command=lambda _v: self.run_current()
        )
        sc.pack(fill=tk.X)

    def _collect_config(self) -> PipelineConfig:
        k_close = int(self.var_close_k.get())
        return PipelineConfig(
            color_space=self.var_color.get(),
            filter_type=self.var_filter.get(),
            filter_kernel_size=int(self.var_ksize.get()),
            contrast_method=self.var_contrast.get(),
            clahe_clip_limit=float(self.var_clip.get()),
            threshold_method=self.var_thresh.get(),
            global_threshold_val=int(self.var_glob_t.get()),
            adaptive_block_size=int(self.var_block.get()),
            adaptive_c=int(self.var_c.get()),
            morph_operation=self.var_morph.get(),
            morph_kernel_shape=self.var_mshape.get(),
            open_kernel_size=k_close,
            close_kernel_size=k_close,
            edge_method=self.var_edge.get(),
        )

    def _reset_defaults(self):
        c = DEFAULT_CONFIG
        self.var_color.set(c.color_space)
        self.var_filter.set(c.filter_type)
        self.var_ksize.set(c.filter_kernel_size)
        self.var_contrast.set(c.contrast_method)
        self.var_clip.set(c.clahe_clip_limit)
        self.var_thresh.set(c.threshold_method)
        self.var_glob_t.set(c.global_threshold_val)
        self.var_block.set(c.adaptive_block_size)
        self.var_c.set(c.adaptive_c)
        self.var_morph.set(c.morph_operation)
        self.var_mshape.set(c.morph_kernel_shape)
        self.var_close_k.set(c.close_kernel_size)
        self.var_edge.set(c.edge_method)
        self.var_show_edges.set(False)
        self.run_current()

    def _load_dataset_sample(self, idx: int):
        row = self.gt_df.iloc[idx]
        img_path = os.path.join(ROOT_DIR, "dataset", "test_images", row["filename"])
        msk_path = os.path.join(ROOT_DIR, "dataset", "clean_masks", row["filename"])
        self.current_bgr = cv2.imread(img_path)
        self.current_ref_mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(msk_path) else None
        self.current_label = row["filename"]
        self.current_gt_note = f"Ground Truth: {row['expression']}  (Expected: {row['expected_value']})"
        self.run_current()

    def load_custom_array(self, bgr: np.ndarray, label: str = "Custom Image"):
        self.current_bgr = bgr
        self.current_ref_mask = None
        self.current_label = label
        self.current_gt_note = f"Source: {label}"
        self.run_current()

    def _browse_image(self):
        fpath = filedialog.askopenfilename(
            title="Select Handwritten Mathematical Expression Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not fpath:
            return
        bgr = cv2.imread(fpath)
        if bgr is None:
            messagebox.showerror("Read Error", f"Could not load image:\n{fpath}")
            return
        self.load_custom_array(bgr, label=os.path.basename(fpath))

    @staticmethod
    def _to_photo(arr: np.ndarray, max_w: int = 330, max_h: int = 195) -> ImageTk.PhotoImage:
        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(max_w / float(max(w, 1)), max_h / float(max(h, 1)))
        nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
        pil = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        return ImageTk.PhotoImage(pil)

    @staticmethod
    def _build_patches_strip(res: PipelineRunResult) -> np.ndarray:
        if not res.regions:
            blank = np.full((120, 360, 3), 245, dtype=np.uint8)
            cv2.putText(blank, "No symbols segmented", (65, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 120, 120), 2)
            return blank
        tiles = []
        for reg, sym, conf in zip(res.regions, res.predicted_symbols, res.confidences):
            p_u8 = np.clip(reg.patch_28x28 * 255.0, 0, 255).astype(np.uint8)
            big = cv2.resize(p_u8, (56, 56), interpolation=cv2.INTER_NEAREST)
            tile = np.full((88, 64, 3), 250, dtype=np.uint8)
            tile[4:60, 4:60] = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(tile, (4, 4), (60, 60), (31, 78, 121), 1)
            cv2.putText(tile, f"{sym} ({int(conf*100)}%)", (4, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 55, 95), 1, cv2.LINE_AA)
            tiles.append(tile)
        return np.hstack(tiles)

    def run_current(self):
        if self.current_bgr is None:
            return
        cfg = self._collect_config()
        res = self.engine.process_image(self.current_bgr, cfg=cfg, clean_reference_mask=self.current_ref_mask)
        self.last_result = res

        panel4_img = res.dip.edge_map if self.var_show_edges.get() else res.dip.binary_clean
        panel4_title = (
            f"(d) Edge Map: {cfg.edge_method.upper()}"
            if self.var_show_edges.get()
            else f"(d) Morphology: {cfg.morph_operation} ({cfg.morph_kernel_shape} {cfg.close_kernel_size}x{cfg.close_kernel_size})"
        )

        stages = [
            (f"(a) Raw Input ({self.current_label})", res.dip.resized_bgr),
            (f"(b) {cfg.color_space.upper()} + {cfg.filter_type.title()}({cfg.filter_kernel_size}) + {cfg.contrast_method.upper()}", res.dip.enhanced),
            (f"(c) {res.dip.threshold_info}", res.dip.binary_raw),
            (panel4_title, panel4_img),
            (f"(e) Contour Detection & Recognition ({len(res.regions)} tokens)", res.segmented_overlay_bgr),
            ("(f) Normalized 28x28 Patches & Confidence", self._build_patches_strip(res)),
        ]

        self._photo_refs.clear()
        for idx, (title_txt, arr) in enumerate(stages):
            self.panel_titles[idx].config(text=title_txt)
            ph = self._to_photo(arr)
            self._photo_refs.append(ph)
            self.panel_imgs[idx].config(image=ph)

        expr_txt = res.solver.cleaned_expression or res.solver.raw_expression or "(none)"
        self.lbl_expr.config(text=f"Recognized Expression:  {expr_txt}      [{self.current_gt_note}]")
        self.lbl_ans.config(text=f"Evaluated Result:  {res.solver.formatted_value}")
        self.lbl_status.config(
            text=f"Compiler Validation:  {res.solver.status_message}",
            fg="#2F855A" if res.solver.is_valid else "#C53030",
        )

        q = res.quality_metrics
        m_str = f"MSE: {q['mse']:.2f}  |  PSNR: {q['psnr_db']:.2f} dB  |  SSIM: {q['ssim']:.4f}"
        if "iou" in q:
            m_str += f"  |  Mask IoU: {q['iou']:.4f}  |  Dice: {q['dice']:.4f}"
        m_str += f"  |  Pipeline Latency: {res.total_time_ms:.1f} ms"
        self.lbl_metrics.config(text=m_str)

    def _export_figure(self):
        if self.last_result is None:
            return
        default_out = os.path.join(ROOT_DIR, "results", "exported_gui_progression.png")
        fpath = filedialog.asksaveasfilename(
            title="Save 6-Panel Stage Progression Figure",
            initialdir=os.path.join(ROOT_DIR, "results"),
            initialfile=os.path.basename(default_out),
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if not fpath:
            return
        save_stage_progression_figure(self.last_result, self._collect_config(), fpath, title_prefix=self.current_gt_note)
        messagebox.showinfo("Saved", f"6-panel stage progression figure saved to:\n{fpath}")


if __name__ == "__main__":
    app = DIPMathApp()
    app.mainloop()
