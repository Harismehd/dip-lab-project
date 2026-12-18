"""
src/visualizer.py — Stage-by-Stage DIP Progression Figure Generator
Saves 6-panel high-resolution Matplotlib visual progression screenshots for
single images and comparative thresholding experiments.
"""

import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PipelineConfig
from src.engine import PipelineRunResult


def save_stage_progression_figure(
    res: PipelineRunResult,
    cfg: PipelineConfig,
    out_path: str,
    title_prefix: str = "",
) -> str:
    """Renders and saves a 6-panel stage-by-stage DIP progression PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(12, 8.2), dpi=140)
    if title_prefix:
        fig.suptitle(title_prefix, fontsize=13, fontweight="bold", color="#1F4E79", y=0.98)

    # (a) Original BGR -> RGB
    orig_rgb = cv2.cvtColor(res.dip.resized_bgr, cv2.COLOR_BGR2RGB)
    axes[0, 0].imshow(orig_rgb)
    axes[0, 0].set_title(
        f"(a) Raw Input ({orig_rgb.shape[1]}x{orig_rgb.shape[0]}, Mean V={res.dip.illumination_mean:.0f})",
        fontsize=10, fontweight="bold", color="#1F4E79"
    )
    axes[0, 0].axis("off")

    # (b) Color-Space + Spatial Filter + Contrast Enhancement
    axes[0, 1].imshow(res.dip.enhanced, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title(
        f"(b) {cfg.color_space.upper()} + {cfg.filter_type.title()} ({cfg.filter_kernel_size}x{cfg.filter_kernel_size}) + {cfg.contrast_method.upper()}",
        fontsize=10, fontweight="bold", color="#1F4E79"
    )
    axes[0, 1].axis("off")

    # (c) Raw Binarization Mask
    axes[1, 0].imshow(res.dip.binary_raw, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title(
        f"(c) Binarization: {res.dip.threshold_info}",
        fontsize=10, fontweight="bold", color="#1F4E79"
    )
    axes[1, 0].axis("off")

    # (d) Morphological Post-Processing
    axes[1, 1].imshow(res.dip.binary_clean, cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title(
        f"(d) Morphology: {cfg.morph_operation} ({cfg.morph_kernel_shape} {cfg.close_kernel_size}x{cfg.close_kernel_size})",
        fontsize=10, fontweight="bold", color="#1F4E79"
    )
    axes[1, 1].axis("off")

    # (e) External Contour Localization & Classification Overlay
    seg_rgb = cv2.cvtColor(res.segmented_overlay_bgr, cv2.COLOR_BGR2RGB)
    axes[2, 0].imshow(seg_rgb)
    axes[2, 0].set_title(
        f"(e) Contour Segmentation & Recognition ({len(res.regions)} symbols)",
        fontsize=10, fontweight="bold", color="#1F4E79"
    )
    axes[2, 0].axis("off")

    # (f) Normalized 28x28 Patches Strip + Solver Result Summary
    axes[2, 1].set_facecolor("#F4F8FC")
    axes[2, 1].set_xticks([])
    axes[2, 1].set_yticks([])
    for spine in axes[2, 1].spines.values():
        spine.set_edgecolor("#1F4E79")
        spine.set_linewidth(1.5)

    expr_disp = res.solver.cleaned_expression or res.solver.raw_expression or "(none)"
    val_disp = res.solver.formatted_value
    psnr = res.quality_metrics.get("psnr_db", 0.0)
    ssim = res.quality_metrics.get("ssim", 0.0)
    iou_str = f"  |  IoU: {res.quality_metrics['iou']:.3f}" if "iou" in res.quality_metrics else ""

    summary_lines = (
        f"Expression :  {expr_disp}\n"
        f"Validation :  {res.solver.status_message[:44]}\n"
        f"Result     :  {val_disp}\n\n"
        f"PSNR: {psnr:.1f} dB | SSIM: {ssim:.3f}{iou_str}\n"
        f"Runtime: {res.total_time_ms:.1f} ms"
    )
    axes[2, 1].text(
        0.05, 0.50, summary_lines,
        transform=axes[2, 1].transAxes,
        fontsize=9.8,
        verticalalignment="center",
        fontfamily="monospace",
        color="#10253F",
    )
    axes[2, 1].set_title(
        "(f) Lexical / Syntax / Semantic Check & Evaluated Output",
        fontsize=10, fontweight="bold", color="#1F4E79"
    )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
