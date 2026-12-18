"""
evaluate.py — Quantitative Multi-Configuration DIP Benchmark & Ablation Evaluator
Evaluates all 40 test images across 5 preprocessing configurations:
  1. Raw Grayscale + Fixed Global Thresholding (T=127)
  2. Gaussian (3x3) + Otsu Automatic Thresholding
  3. Median (3x3) + Adaptive Mean Thresholding
  4. Proposed: Gaussian (3x3) + CLAHE + Adaptive Gaussian + Morphology (Open 2x2, Close 3x3)
  5. Bilateral (5x5) + CLAHE + Adaptive Gaussian + Morphology (Open 2x2, Close 3x3)

Outputs CSV tables and stage-by-stage visual progression figures into results/.
"""

import os
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

from config import PipelineConfig
from dataset.generate_dataset import generate_benchmark_dataset
from src.engine import ExpressionRecognitionEngine
from src.metrics import compute_symbol_prf1, summarize_prf1
from src.visualizer import save_stage_progression_figure


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_ablation_configs() -> List[Tuple[str, PipelineConfig]]:
    return [
        (
            "1. Raw Grayscale + Fixed Global (T=127)",
            PipelineConfig(
                filter_type="none",
                contrast_method="none",
                threshold_method="global",
                global_threshold_val=127,
                morph_operation="none",
            ),
        ),
        (
            "2. Gaussian (3x3) + Otsu Global",
            PipelineConfig(
                filter_type="gaussian",
                filter_kernel_size=3,
                contrast_method="none",
                threshold_method="otsu",
                morph_operation="opening",
                open_kernel_size=2,
            ),
        ),
        (
            "3. Median (3x3) + Adaptive Mean",
            PipelineConfig(
                filter_type="median",
                filter_kernel_size=3,
                contrast_method="none",
                threshold_method="adaptive_mean",
                adaptive_block_size=25,
                adaptive_c=14,
                morph_operation="open_close",
                open_kernel_size=3,
                close_kernel_size=3,
            ),
        ),
        (
            "4. Proposed: Gaussian (3x3) + CLAHE + Adaptive Gaussian + Morph",
            PipelineConfig(
                color_space="grayscale",
                filter_type="gaussian",
                filter_kernel_size=3,
                contrast_method="clahe",
                clahe_clip_limit=1.6,
                threshold_method="adaptive_gaussian",
                adaptive_block_size=25,
                adaptive_c=14,
                morph_operation="open_close",
                open_kernel_size=3,
                close_kernel_size=3,
            ),
        ),
        (
            "5. Bilateral (5x5) + CLAHE + Adaptive Gaussian + Morph",
            PipelineConfig(
                color_space="lab_l",
                filter_type="bilateral",
                filter_kernel_size=5,
                contrast_method="clahe",
                clahe_clip_limit=1.6,
                threshold_method="adaptive_gaussian",
                adaptive_block_size=25,
                adaptive_c=14,
                morph_operation="open_close",
                open_kernel_size=3,
                close_kernel_size=3,
            ),
        ),
    ]


def _normalize_expr_for_match(expr_compact: str) -> str:
    return expr_compact.rstrip("=").strip()


def run_full_evaluation() -> Tuple[pd.DataFrame, pd.DataFrame]:
    csv_path = os.path.join(ROOT_DIR, "dataset", "ground_truth.csv")
    if not os.path.exists(csv_path):
        generate_benchmark_dataset()

    gt_df = pd.read_csv(csv_path)
    img_dir = os.path.join(ROOT_DIR, "dataset", "test_images")
    msk_dir = os.path.join(ROOT_DIR, "dataset", "clean_masks")
    res_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(res_dir, exist_ok=True)

    engine = ExpressionRecognitionEngine()
    print(f"[Model] Loaded 16-class symbol recognizer: {engine.model_meta}")

    ablation_rows: List[Dict] = []
    proposed_per_sample: List[Dict] = []

    for cfg_name, cfg in get_ablation_configs():
        mses, psnrs, ssims, ious, dices, times = [], [], [], [], [], []
        tp_sum, pred_sum, gt_sum = 0, 0, 0
        exact_matches = 0
        is_proposed = cfg_name.startswith("4.")

        for idx, row in gt_df.iterrows():
            img_path = os.path.join(img_dir, row["filename"])
            msk_path = os.path.join(msk_dir, row["filename"])
            bgr = cv2.imread(img_path)
            ref_mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)

            out = engine.process_image(bgr, cfg=cfg, clean_reference_mask=ref_mask)

            gt_clean = _normalize_expr_for_match(str(row["compact_tokens"]))
            pred_clean = _normalize_expr_for_match("".join(out.predicted_symbols))
            gt_syms = list(gt_clean)
            pr_syms = list(pred_clean)

            tp, n_pred, n_gt = compute_symbol_prf1(gt_syms, pr_syms)
            tp_sum += tp
            pred_sum += n_pred
            gt_sum += n_gt

            matched = (pred_clean == gt_clean) and (
                str(out.solver.formatted_value) == str(row["expected_value"])
            )
            if matched:
                exact_matches += 1

            mses.append(out.quality_metrics["mse"])
            psnrs.append(out.quality_metrics["psnr_db"])
            ssims.append(out.quality_metrics["ssim"])
            ious.append(out.quality_metrics["iou"])
            dices.append(out.quality_metrics["dice"])
            times.append(out.total_time_ms)

            if is_proposed:
                proposed_per_sample.append({
                    "id": int(row["id"]),
                    "filename": row["filename"],
                    "subset": row["subset"],
                    "gt_expression": row["expression"],
                    "pred_expression": out.solver.cleaned_expression or "".join(out.predicted_symbols),
                    "expected_value": row["expected_value"],
                    "predicted_value": out.solver.formatted_value,
                    "correct": matched,
                    "tp_symbols": tp,
                    "pred_symbols": n_pred,
                    "gt_symbols": n_gt,
                    "mse": round(out.quality_metrics["mse"], 2),
                    "psnr_db": round(out.quality_metrics["psnr_db"], 2),
                    "ssim": round(out.quality_metrics["ssim"], 4),
                    "iou": round(out.quality_metrics["iou"], 4),
                    "dice": round(out.quality_metrics["dice"], 4),
                    "time_ms": round(out.total_time_ms, 2),
                })

                # Save representative stage-by-stage visual figures across the 4 subsets
                if int(row["id"]) in {1, 11, 23, 33}:
                    fig_out = os.path.join(res_dir, f"stage_progression_{row['filename']}")
                    save_stage_progression_figure(
                        out, cfg, fig_out,
                        title_prefix=f"{row['subset']} — Ground Truth: {row['expression']} (Ans: {row['expected_value']})"
                    )

        prf = summarize_prf1(tp_sum, pred_sum, gt_sum)
        n_total = len(gt_df)
        ablation_rows.append({
            "Configuration": cfg_name,
            "MSE": round(float(np.mean(mses)), 2),
            "PSNR_dB": round(float(np.mean(psnrs)), 2),
            "SSIM": round(float(np.mean(ssims)), 3),
            "Mask_IoU": round(float(np.mean(ious)), 3),
            "Dice": round(float(np.mean(dices)), 3),
            "Symbol_Precision_%": round(prf["precision"] * 100.0, 2),
            "Symbol_Recall_%": round(prf["recall"] * 100.0, 2),
            "Symbol_F1_%": round(prf["f1"] * 100.0, 2),
            "Expr_Accuracy_%": round((exact_matches / n_total) * 100.0, 2),
            "Matched": f"{exact_matches}/{n_total}",
            "Avg_Time_ms": round(float(np.mean(times)), 2),
        })

    ablation_df = pd.DataFrame(ablation_rows)
    sample_df = pd.DataFrame(proposed_per_sample)

    # Compute Subset-wise breakdown for Proposed configuration
    subset_rows = []
    for subset_name, grp in sample_df.groupby("subset", sort=False):
        prf = summarize_prf1(int(grp["tp_symbols"].sum()), int(grp["pred_symbols"].sum()), int(grp["gt_symbols"].sum()))
        corr = int(grp["correct"].sum())
        cnt = len(grp)
        subset_rows.append({
            "Subset": subset_name,
            "Images": cnt,
            "Total_Symbols": int(grp["gt_symbols"].sum()),
            "Precision_%": round(prf["precision"] * 100.0, 2),
            "Recall_%": round(prf["recall"] * 100.0, 2),
            "F1_%": round(prf["f1"] * 100.0, 2),
            "Expr_Accuracy_%": round((corr / cnt) * 100.0, 2),
            "Correct_Count": f"{corr}/{cnt}",
            "Avg_PSNR_dB": round(float(grp["psnr_db"].mean()), 2),
            "Avg_SSIM": round(float(grp["ssim"].mean()), 3),
            "Avg_Time_ms": round(float(grp["time_ms"].mean()), 2),
        })
    subset_df = pd.DataFrame(subset_rows)

    ablation_df.to_csv(os.path.join(res_dir, "ablation_comparison.csv"), index=False)
    subset_df.to_csv(os.path.join(res_dir, "subset_breakdown.csv"), index=False)
    sample_df.to_csv(os.path.join(res_dir, "per_sample_predictions.csv"), index=False)

    print("\n================ ABLATION COMPARISON ACROSS 40 TEST IMAGES ================")
    print(ablation_df.to_string(index=False))
    print("\n================ PROPOSED PIPELINE SUBSET-WISE BREAKDOWN ==================")
    print(subset_df.to_string(index=False))
    print(f"\n[Saved] CSV reports and stage progression figures saved to: {res_dir}")
    return ablation_df, subset_df


if __name__ == "__main__":
    run_full_evaluation()
