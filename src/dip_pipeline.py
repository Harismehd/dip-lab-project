"""
src/dip_pipeline.py — Multi-Stage Digital Image Processing Pipeline
Implements Stages 1 to 5 + Advanced Document DIP Operations:
  1. Image Acquisition & Aspect-Preserving Spatial Normalization
  2. Color-Space Transformation (RGB -> Luminance Grayscale, CIE LAB L*, HSV V)
  3. Spatial Filtering (Gaussian, Median, Bilateral) & Contrast Enhancement (CLAHE, HistEq)
  4. Foreground Binarization (Adaptive Gaussian, Adaptive Mean, Otsu, Fixed Global)
  5. Directional Ruled-Notebook Line Removal (45x1 Horizontal Opening + 1x3 Intersection Repair)
  6. Automatic Baseline Skew Estimation & Affine Deskewing (Projection Variance Maximization)
  7. Morphological Post-Processing (Opening, Closing, Open+Close, Erosion, Dilation) & Edge Map
  8. Gray-Level Intensity Histograms (Raw vs. Enhanced + Otsu Threshold T*) & Row Projections
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import PipelineConfig


@dataclass
class DIPStageOutputs:
    original_bgr: np.ndarray
    resized_bgr: np.ndarray
    color_channel: np.ndarray
    denoised: np.ndarray
    enhanced: np.ndarray
    binary_raw: np.ndarray
    ruled_lines_mask: Optional[np.ndarray]
    binary_clean: np.ndarray
    edge_map: np.ndarray
    threshold_info: str
    otsu_threshold_val: float
    deskew_angle_deg: float
    ruled_lines_removed_px: int
    illumination_mean: float
    hist_raw_64: List[int] = field(default_factory=list)
    hist_enhanced_64: List[int] = field(default_factory=list)
    horiz_projection: List[int] = field(default_factory=list)
    stage_times_ms: Dict[str, float] = field(default_factory=dict)


def _ensure_odd(val: int, minimum: int = 3) -> int:
    v = max(int(val), minimum)
    return v if (v % 2 == 1) else (v + 1)


def resize_preserve_aspect(
    bgr_img: np.ndarray,
    max_width: int = 900,
    min_height: int = 180,
) -> np.ndarray:
    """Resizes high-res or tiny images proportionally so stroke width stays consistent."""
    h, w = bgr_img.shape[:2]
    scale = 1.0
    if w > max_width:
        scale = max_width / float(w)
    elif h < min_height:
        scale = min_height / float(h)

    if abs(scale - 1.0) < 1e-3:
        return bgr_img.copy()

    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(bgr_img, (new_w, new_h), interpolation=interp)


def convert_color_space(bgr_img: np.ndarray, mode: str = "grayscale") -> Tuple[np.ndarray, float]:
    """
    Extracts single-channel intensity representation from 3-channel BGR input:
      - 'grayscale': ITU-R BT.601 luminance Y = 0.299R + 0.587G + 0.114B
      - 'lab_l': CIE L*a*b* perceptual lightness channel L*
      - 'hsv_v': HSV Value channel V = max(R, G, B)
    """
    if bgr_img.ndim == 2:
        return bgr_img.copy(), float(np.mean(bgr_img))

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    illum_mean = float(np.mean(hsv[:, :, 2]))

    m = mode.lower().strip()
    if m == "lab_l":
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        channel = lab[:, :, 0]
    elif m == "hsv_v":
        channel = hsv[:, :, 2]
    else:
        channel = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return channel, illum_mean


def apply_spatial_filter(gray_img: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Applies spatial noise suppression while preserving symbol stroke boundaries."""
    ftype = cfg.filter_type.lower().strip()
    if ftype == "none":
        return gray_img.copy()

    k = _ensure_odd(cfg.filter_kernel_size, minimum=3)
    if ftype == "median":
        return cv2.medianBlur(gray_img, k)
    if ftype == "bilateral":
        return cv2.bilateralFilter(
            gray_img,
            d=k,
            sigmaColor=float(cfg.bilateral_sigma_color),
            sigmaSpace=float(cfg.bilateral_sigma_space),
        )
    return cv2.GaussianBlur(gray_img, (k, k), sigmaX=float(cfg.gaussian_sigma))


def apply_contrast_enhancement(gray_img: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Enhances ink-vs-paper contrast globally (HistEq) or locally (CLAHE)."""
    cmethod = cfg.contrast_method.lower().strip()
    if cmethod == "none":
        return gray_img.copy()
    if cmethod == "hist_eq":
        return cv2.equalizeHist(gray_img)

    grid = max(2, int(cfg.clahe_tile_grid))
    clahe = cv2.createCLAHE(
        clipLimit=max(0.5, float(cfg.clahe_clip_limit)),
        tileGridSize=(grid, grid),
    )
    return clahe.apply(gray_img)


def apply_thresholding(enh_img: np.ndarray, cfg: PipelineConfig) -> Tuple[np.ndarray, str, float]:
    """
    Separates dark ink strokes (output = 255) from brighter paper background (output = 0).
    Also computes the Otsu reference cut value T* for live histogram diagnostics.
    """
    border_pixels = np.concatenate([
        enh_img[0, :], enh_img[-1, :], enh_img[:, 0], enh_img[:, -1]
    ])
    working = enh_img if np.median(border_pixels) >= 100 else (255 - enh_img)

    otsu_val, _ = cv2.threshold(working, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    tmethod = cfg.threshold_method.lower().strip()
    if tmethod == "global":
        t_val = int(np.clip(cfg.global_threshold_val, 1, 254))
        _, mask = cv2.threshold(working, t_val, 255, cv2.THRESH_BINARY_INV)
        info = f"Global Fixed (T={t_val})"
        cut_val = float(t_val)
    elif tmethod == "otsu":
        _, mask = cv2.threshold(working, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        info = f"Otsu Global (T*={otsu_val:.0f})"
        cut_val = float(otsu_val)
    elif tmethod == "adaptive_mean":
        b = _ensure_odd(cfg.adaptive_block_size, minimum=3)
        mask = cv2.adaptiveThreshold(
            working, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV, b, int(cfg.adaptive_c)
        )
        info = f"Adaptive Mean (b={b}, C={cfg.adaptive_c})"
        cut_val = float(otsu_val)
    else:
        b = _ensure_odd(cfg.adaptive_block_size, minimum=3)
        mask = cv2.adaptiveThreshold(
            working, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, b, int(cfg.adaptive_c)
        )
        info = f"Adaptive Gaussian (b={b}, C={cfg.adaptive_c})"
        cut_val = float(otsu_val)

    return mask, info, cut_val


def remove_ruled_notebook_lines(
    binary_mask: np.ndarray,
    resized_bgr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Hybrid Directional Morphology + HSV Photometric Ruled-Line Removal:
      1. Bridges narrow halo gaps with (25 x 1) closing to locate full-width horizontal ruled lines
         via a wide (max(90, W//5) x 1) horizontal opening kernel.
      2. Protects true dark handwriting ink at line intersections using HSV Value/Saturation gating
         (pen ink has low V < 95, whereas blue/gray ruled lines have mid-high V >= 95 or thin <=3px cross-section).
    """
    h, w = binary_mask.shape[:2]
    bridged_horiz = cv2.morphologyEx(
        binary_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    )
    horiz_len = max(90, w // 5)
    k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    detected_lines = cv2.morphologyEx(bridged_horiz, cv2.MORPH_OPEN, k_horiz, iterations=1)

    if int(np.count_nonzero(detected_lines)) == 0:
        return binary_mask, detected_lines, 0

    lines_band = cv2.dilate(detected_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1)

    # Photometric + Morphological ink protection mask
    if resized_bgr is not None and resized_bgr.ndim == 3:
        hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
        # Dark pen/pencil ink has low Value V < 95 and low chromatic saturation S < 45
        dark_ink_mask = ((hsv[:, :, 2] < 95) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
    else:
        # Monochrome fallback: protect strokes thicker than 4px vertically
        dark_ink_mask = cv2.morphologyEx(
            binary_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        )

    erase_zone = cv2.bitwise_and(lines_band, cv2.bitwise_not(dark_ink_mask))
    erase_zone = cv2.bitwise_and(erase_zone, binary_mask)

    without_lines = cv2.bitwise_and(binary_mask, cv2.bitwise_not(erase_zone))
    k_vert_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    bridged = cv2.morphologyEx(without_lines, cv2.MORPH_CLOSE, k_vert_bridge, iterations=1)
    repaired = np.where(erase_zone > 0, bridged, without_lines).astype(np.uint8)
    return repaired, erase_zone, int(np.count_nonzero(erase_zone))


def estimate_and_deskew(
    binary_mask: np.ndarray,
    enhanced_gray: np.ndarray,
    resized_bgr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Estimates dominant text-line skew angle in [-20, +20] deg by maximizing the variance
    of the horizontal row projection profile P_theta(y), then applies affine rotation.
    """
    h, w = binary_mask.shape[:2]
    if np.count_nonzero(binary_mask) < 60:
        return binary_mask, enhanced_gray, resized_bgr, 0.0

    # Downsample 2x for fast (<2 ms) projection variance angle search
    small = cv2.resize(binary_mask, (max(64, w // 2), max(32, h // 2)), interpolation=cv2.INTER_NEAREST)
    sh, sw = small.shape[:2]
    center_s = (sw / 2.0, sh / 2.0)

    def _proj_score(ang: float) -> float:
        M = cv2.getRotationMatrix2D(center_s, ang, 1.0)
        rot = cv2.warpAffine(small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = np.sum(rot > 0, axis=1, dtype=np.float32)
        return float(np.var(row_sums))

    # Coarse search (-18 to +18 step 2 deg), then fine search (+/- 2.0 step 0.5 deg)
    coarse_angles = np.arange(-18.0, 18.5, 2.0)
    best_coarse = max(coarse_angles, key=_proj_score)
    fine_angles = np.arange(best_coarse - 2.0, best_coarse + 2.1, 0.5)
    best_angle = float(max(fine_angles, key=_proj_score))

    # Only rotate if skew exceeds 1.8 degrees and materially improves horizontal alignment
    base_score = _proj_score(0.0)
    best_score = _proj_score(best_angle)
    if abs(best_angle) < 1.8 or best_score < base_score * 1.06:
        return binary_mask, enhanced_gray, resized_bgr, 0.0

    center = (w / 2.0, h / 2.0)
    M_full = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    deskew_bin = cv2.warpAffine(binary_mask, M_full, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    deskew_enh = cv2.warpAffine(
        enhanced_gray, M_full, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    deskew_bgr = cv2.warpAffine(
        resized_bgr, M_full, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return deskew_bin, deskew_enh, deskew_bgr, round(best_angle, 2)


def _make_structuring_element(shape_name: str, ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    sname = shape_name.lower().strip()
    if sname == "cross":
        mshape = cv2.MORPH_CROSS
    elif sname == "ellipse":
        mshape = cv2.MORPH_ELLIPSE
    else:
        mshape = cv2.MORPH_RECT
    return cv2.getStructuringElement(mshape, (k, k))


def apply_morphology(binary_mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Applies morphological cleanup to remove background speckles and repair broken strokes."""
    op = cfg.morph_operation.lower().strip()
    if op == "none":
        return binary_mask.copy()

    iters = max(1, int(cfg.morph_iterations))
    k_open = _make_structuring_element(cfg.morph_kernel_shape, cfg.open_kernel_size)
    k_close = _make_structuring_element(cfg.morph_kernel_shape, cfg.close_kernel_size)

    if op == "opening":
        return cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k_open, iterations=iters)
    if op == "closing":
        return cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, k_close, iterations=iters)
    if op == "erosion":
        return cv2.erode(binary_mask, k_open, iterations=iters)
    if op == "dilation":
        return cv2.dilate(binary_mask, k_close, iterations=iters)

    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k_open, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close, iterations=iters)
    return closed


def compute_edge_map(enh_img: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Computes Canny, Sobel, or Laplacian edge map for boundary analysis & stage visualization."""
    em = cfg.edge_method.lower().strip()
    if em == "sobel":
        gx = cv2.Sobel(enh_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(enh_img, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        max_m = float(np.max(mag))
        return np.clip((mag / max(max_m, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
    if em == "laplacian":
        lap = np.abs(cv2.Laplacian(enh_img, cv2.CV_32F, ksize=3))
        max_l = float(np.max(lap))
        return np.clip((lap / max(max_l, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.Canny(enh_img, int(cfg.canny_low), int(cfg.canny_high))


def _compute_hist_64(gray_img: np.ndarray) -> List[int]:
    hist, _ = np.histogram(gray_img, bins=64, range=(0, 256))
    return [int(v) for v in hist]


def run_dip_frontend(bgr_img: np.ndarray, cfg: PipelineConfig) -> DIPStageOutputs:
    """Executes DIP Stages 1-5 + Optional Ruled-Line Removal, Deskewing & Histograms."""
    times: Dict[str, float] = {}

    t0 = time.perf_counter()
    resized = resize_preserve_aspect(bgr_img, cfg.target_max_width, cfg.target_min_height)
    channel, illum = convert_color_space(resized, cfg.color_space)
    times["preprocess_ms"] = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    contrasted = apply_contrast_enhancement(channel, cfg)
    denoised = apply_spatial_filter(contrasted, cfg)
    enhanced = denoised
    times["enhancement_ms"] = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    binary_raw, thresh_info, otsu_t = apply_thresholding(enhanced, cfg)
    times["threshold_ms"] = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    working_bin = binary_raw
    ruled_mask = None
    removed_px = 0
    if cfg.remove_ruled_lines:
        working_bin, ruled_mask, removed_px = remove_ruled_notebook_lines(working_bin, resized)

    deskew_deg = 0.0
    if cfg.auto_deskew:
        working_bin, enhanced, resized, deskew_deg = estimate_and_deskew(working_bin, enhanced, resized)

    binary_clean = apply_morphology(working_bin, cfg)
    edge_map = compute_edge_map(enhanced, cfg)
    times["morphology_ms"] = (time.perf_counter() - t3) * 1000.0

    # Compact 64-bin gray histograms & downsampled horizontal row projection for DIP diagnostics
    hist_raw = _compute_hist_64(channel)
    hist_enh = _compute_hist_64(enhanced)
    row_proj = np.sum(binary_clean > 0, axis=1).tolist()

    return DIPStageOutputs(
        original_bgr=bgr_img,
        resized_bgr=resized,
        color_channel=channel,
        denoised=denoised,
        enhanced=enhanced,
        binary_raw=binary_raw,
        ruled_lines_mask=ruled_mask,
        binary_clean=binary_clean,
        edge_map=edge_map,
        threshold_info=thresh_info,
        otsu_threshold_val=otsu_t,
        deskew_angle_deg=deskew_deg,
        ruled_lines_removed_px=removed_px,
        illumination_mean=illum,
        hist_raw_64=hist_raw,
        hist_enhanced_64=hist_enh,
        horiz_projection=[int(v) for v in row_proj],
        stage_times_ms=times,
    )
