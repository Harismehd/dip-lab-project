"""
config.py — Centralized Digital Image Processing (DIP) Parameters
Course: CEN 444 (Digital Image Processing Lab) — Bahria University Islamabad (H-11)
Student: Haris Mehmood (01-134232-246) | BSCS-7A

LIVE LAB DEMO / VIVA NOTE:
Modify any parameter below (or tune interactively in app.py / via CLI flags in main.py)
to observe real-time effects on preprocessing, segmentation, and recognition accuracy.
"""

from dataclasses import dataclass


@dataclass
class PipelineConfig:
    # ------------------------------------------------------------------
    # STAGE 1 & 2: Resizing & Color-Space Transformation
    # Options for color_space: "grayscale" | "lab_l" | "hsv_v"
    # ------------------------------------------------------------------
    target_max_width: int = 900
    target_min_height: int = 180
    color_space: str = "grayscale"

    # ------------------------------------------------------------------
    # STAGE 3A: Spatial Filtering (Noise Reduction)
    # Options for filter_type: "gaussian" | "median" | "bilateral" | "none"
    # Kernel size must be a positive odd integer (e.g., 3, 5, 7)
    # ------------------------------------------------------------------
    filter_type: str = "gaussian"
    filter_kernel_size: int = 3
    gaussian_sigma: float = 0.85
    bilateral_sigma_color: float = 55.0
    bilateral_sigma_space: float = 55.0

    # ------------------------------------------------------------------
    # STAGE 3B: Contrast Enhancement
    # Options for contrast_method: "clahe" | "hist_eq" | "none"
    # ------------------------------------------------------------------
    contrast_method: str = "clahe"
    clahe_clip_limit: float = 1.6
    clahe_tile_grid: int = 8

    # ------------------------------------------------------------------
    # STAGE 4: Foreground Binarization (Thresholding)
    # Options for threshold_method:
    #   "adaptive_gaussian" | "adaptive_mean" | "otsu" | "global"
    # ------------------------------------------------------------------
    threshold_method: str = "adaptive_gaussian"
    global_threshold_val: int = 127
    adaptive_block_size: int = 25   # Odd integer >= 3 (spans full stroke width cleanly)
    adaptive_c: int = 14            # Constant subtracted from weighted local mean

    # ------------------------------------------------------------------
    # STAGE 5: Morphological Post-Processing & Edge Inspection
    # Options for morph_operation:
    #   "open_close" | "opening" | "closing" | "erosion" | "dilation" | "none"
    # Options for morph_kernel_shape: "rect" | "cross" | "ellipse"
    # Options for edge_method: "canny" | "sobel" | "laplacian"
    # ------------------------------------------------------------------
    morph_operation: str = "open_close"
    morph_kernel_shape: str = "rect"
    open_kernel_size: int = 3       # 3x3 Opening removes background texture speckles
    close_kernel_size: int = 3      # 3x3 Closing bridges micro-gaps in handwritten strokes
    morph_iterations: int = 1
    edge_method: str = "canny"
    canny_low: int = 50
    canny_high: int = 150

    # ------------------------------------------------------------------
    # ADVANCED DOCUMENT DIP STAGES (Deskew, Ruled-Line Removal, Splitting)
    # ------------------------------------------------------------------
    auto_deskew: bool = False         # Projection-variance baseline deskewing
    remove_ruled_lines: bool = False  # 45x1 directional opening + vertical stitch
    split_touching: bool = True       # Vertical projection valley splitter for touching chars
    multiline_mode: bool = True       # Horizontal row clustering & projection profile

    # ------------------------------------------------------------------
    # STAGE 6: Contour Segmentation & 28x28 Patch Normalization
    # ------------------------------------------------------------------
    min_contour_area: int = 20
    min_box_width: int = 3
    min_box_height: int = 3
    max_border_span_ratio: float = 0.88
    patch_size: int = 28
    inner_symbol_size: int = 20


DEFAULT_CONFIG = PipelineConfig()
