"""
main.py — Command-Line Interface (CLI) for Handwritten Mathematical Expression Recognition
Supports single unseen test images, live parameter tuning flags, and stage figure export.

Examples:
  python main.py --sample 11
  python main.py --image dataset/test_images/sample_11_shadow.png --threshold otsu
  python main.py --image my_photo.jpg --filter median --kernel 5 --color-space lab_l
"""

import argparse
import os
import sys
import cv2
import pandas as pd

from config import PipelineConfig
from dataset.generate_dataset import generate_benchmark_dataset
from src.engine import ExpressionRecognitionEngine
from src.visualizer import save_stage_progression_figure


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CEN 444 — Handwritten Mathematical Expression Recognition Using DIP"
    )
    p.add_argument("--image", type=str, default="", help="Path to input handwritten expression image.")
    p.add_argument("--sample", type=int, default=1, help="Benchmark sample ID (1..40) if --image is omitted.")
    p.add_argument("--out", type=str, default="", help="Optional path to save 6-panel stage progression PNG.")

    # Live DIP Parameter Overrides (for quick terminal tuning during Lab Demo)
    p.add_argument("--color-space", choices=["grayscale", "lab_l", "hsv_v"], default="grayscale")
    p.add_argument("--filter", choices=["gaussian", "median", "bilateral", "none"], default="gaussian")
    p.add_argument("--kernel", type=int, default=3, help="Spatial filter kernel size (odd integer: 3, 5, 7).")
    p.add_argument("--contrast", choices=["clahe", "hist_eq", "none"], default="clahe")
    p.add_argument("--clip-limit", type=float, default=1.6, help="CLAHE clip limit.")
    p.add_argument("--threshold", choices=["adaptive_gaussian", "adaptive_mean", "otsu", "global"], default="adaptive_gaussian")
    p.add_argument("--global-t", type=int, default=127, help="Global fixed threshold value (1..254).")
    p.add_argument("--block-size", type=int, default=25, help="Adaptive threshold block size (odd >= 3).")
    p.add_argument("--c-offset", type=int, default=14, help="Adaptive threshold constant C.")
    p.add_argument("--morph", choices=["open_close", "opening", "closing", "erosion", "dilation", "none"], default="open_close")
    p.add_argument("--morph-shape", choices=["rect", "cross", "ellipse"], default="rect")
    p.add_argument("--open-k", type=int, default=3, help="Opening structuring element size.")
    p.add_argument("--close-k", type=int, default=3, help="Closing structuring element size.")
    p.add_argument("--edge", choices=["canny", "sobel", "laplacian"], default="canny")
    return p


def main() -> None:
    args = build_parser().parse_args()

    csv_path = os.path.join(ROOT_DIR, "dataset", "ground_truth.csv")
    if not os.path.exists(csv_path):
        generate_benchmark_dataset()

    ref_mask = None
    title_note = ""
    if args.image:
        img_path = args.image
        if not os.path.exists(img_path):
            print(f"[Error] File not found: {img_path}")
            sys.exit(1)
        title_note = f"Input Image: {os.path.basename(img_path)}"
    else:
        gt_df = pd.read_csv(csv_path)
        sid = max(1, min(len(gt_df), int(args.sample)))
        row = gt_df[gt_df["id"] == sid].iloc[0]
        img_path = os.path.join(ROOT_DIR, "dataset", "test_images", row["filename"])
        msk_path = os.path.join(ROOT_DIR, "dataset", "clean_masks", row["filename"])
        if os.path.exists(msk_path):
            ref_mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        title_note = f"Sample #{sid:02d} ({row['subset']}) — GT: {row['expression']} = {row['expected_value']}"

    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"[Error] Could not decode image: {img_path}")
        sys.exit(1)

    cfg = PipelineConfig(
        color_space=args.color_space,
        filter_type=args.filter,
        filter_kernel_size=args.kernel,
        contrast_method=args.contrast,
        clahe_clip_limit=args.clip_limit,
        threshold_method=args.threshold,
        global_threshold_val=args.global_t,
        adaptive_block_size=args.block_size,
        adaptive_c=args.c_offset,
        morph_operation=args.morph,
        morph_kernel_shape=args.morph_shape,
        open_kernel_size=args.open_k,
        close_kernel_size=args.close_k,
        edge_method=args.edge,
    )

    engine = ExpressionRecognitionEngine()
    res = engine.process_image(bgr, cfg=cfg, clean_reference_mask=ref_mask)

    out_fig = args.out or os.path.join(
        ROOT_DIR, "results", f"cli_output_{os.path.splitext(os.path.basename(img_path))[0]}.png"
    )
    save_stage_progression_figure(res, cfg, out_fig, title_prefix=title_note)

    print("=" * 72)
    print(" CEN 444 — HANDWRITTEN MATHEMATICAL EXPRESSION RECOGNITION PIPELINE")
    print("=" * 72)
    print(f" Input Image          : {img_path}")
    print(f" Active DIP Settings  : color={cfg.color_space}, filter={cfg.filter_type}({cfg.filter_kernel_size}x{cfg.filter_kernel_size}), "
          f"contrast={cfg.contrast_method}, thresh={res.dip.threshold_info}, morph={cfg.morph_operation}")
    print(f" Segmented Symbols    : {len(res.regions)} -> {res.predicted_symbols}")
    print(f" Recognized Expr      : {res.solver.cleaned_expression or res.solver.raw_expression}")
    print(f" Compiler Validation  : {res.solver.status_message}")
    print(f" Calculated Result    : {res.solver.formatted_value}")
    print("-" * 72)
    q = res.quality_metrics
    m_line = f" MSE: {q['mse']:.2f}  |  PSNR: {q['psnr_db']:.2f} dB  |  SSIM: {q['ssim']:.4f}"
    if "iou" in q:
        m_line += f"  |  IoU: {q['iou']:.4f}  |  Dice: {q['dice']:.4f}"
    print(m_line)
    print(f" End-to-End Runtime   : {res.total_time_ms:.2f} ms  { {k: round(v, 2) for k, v in res.dip.stage_times_ms.items()} }")
    print(f" Stage Visual Saved   : {out_fig}")
    print("=" * 72)


if __name__ == "__main__":
    main()
