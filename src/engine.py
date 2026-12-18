"""
src/engine.py — End-to-End Handwritten Mathematical Expression Recognition Orchestrator
Supports both Single-Line Expressions and Multi-Line Handwritten Worksheets!
Connects:
  Stages 1-5: DIP Frontend + Auto-Deskew + Ruled-Line Removal + Histograms (src/dip_pipeline.py)
  Stage 6:    Contour Segmentation, '÷'/'=' Topology, Touching Split & Row Clustering (src/segmentation.py)
  Stage 7:    16-Class Symbol Classification (src/recognizer.py)
  Stage 8:    Per-Line Lexical / Syntax / Semantic Validation & AST Evaluation (src/solver.py)
  Metrics:    MSE, PSNR, SSIM, IoU, Dice, Execution Time (src/metrics.py)
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import cv2
import numpy as np

from config import DEFAULT_CONFIG, PipelineConfig
from src.dip_pipeline import DIPStageOutputs, resize_preserve_aspect, run_dip_frontend
from src.metrics import compute_iou_and_dice, compute_mse, compute_psnr, compute_ssim
from src.recognizer import MathSymbolRecognizer
from src.segmentation import SymbolRegion, draw_segmented_overlay, segment_symbols
from src.solver import SolverResult, validate_and_solve


@dataclass
class LineEvaluation:
    line_number: int
    symbols: List[str]
    display_expression: str
    solver: SolverResult


@dataclass
class PipelineRunResult:
    dip: DIPStageOutputs
    regions: List[SymbolRegion]
    predicted_symbols: List[str]
    confidences: List[float]
    segmented_overlay_bgr: np.ndarray
    solver: SolverResult
    line_results: List[LineEvaluation] = field(default_factory=list)
    total_time_ms: float = 0.0
    quality_metrics: Dict[str, float] = field(default_factory=dict)


class ExpressionRecognitionEngine:
    """Main facade used by Web Workbench (web_app.py), CLI (main.py), Evaluator (evaluate.py), and GUI (app.py)."""

    def __init__(self, recognizer: Optional[MathSymbolRecognizer] = None):
        self.recognizer = recognizer or MathSymbolRecognizer()
        self.model_meta = self.recognizer.load_or_train()

    def process_image(
        self,
        bgr_img: np.ndarray,
        cfg: PipelineConfig = DEFAULT_CONFIG,
        clean_reference_mask: Optional[np.ndarray] = None,
    ) -> PipelineRunResult:
        t_start = time.perf_counter()

        # Stages 1 - 5: DIP Frontend (includes optional Ruled-Line Removal & Auto-Deskew)
        dip_out = run_dip_frontend(bgr_img, cfg)

        # Stage 6: Contour Segmentation, '÷'/'=' Grouping, Touching Split & Multi-Line Clustering
        t_seg = time.perf_counter()
        regions = segment_symbols(dip_out.binary_clean, cfg)
        dip_out.stage_times_ms["segmentation_ms"] = (time.perf_counter() - t_seg) * 1000.0

        # Stage 7: Symbol Classification
        t_rec = time.perf_counter()
        pred_syms, confs = self.recognizer.predict_regions(regions)
        dip_out.stage_times_ms["recognition_ms"] = (time.perf_counter() - t_rec) * 1000.0

        # Stage 8: Per-Line & Overall Compiler-Style Validation & Evaluation
        t_sol = time.perf_counter()
        line_evals: List[LineEvaluation] = []
        if regions:
            max_line = max(r.line_index for r in regions)
            for l_idx in range(max_line + 1):
                l_syms = [s for r, s in zip(regions, pred_syms) if r.line_index == l_idx]
                l_disp_tokens = [
                    "÷" if r.is_obelus_divide else s
                    for r, s in zip(regions, pred_syms)
                    if r.line_index == l_idx
                ]
                if not l_syms:
                    continue
                l_sol = validate_and_solve("".join(l_syms))
                disp_str = l_sol.cleaned_expression if l_sol.cleaned_expression else " ".join(l_disp_tokens)
                line_evals.append(
                    LineEvaluation(
                        line_number=l_idx + 1,
                        symbols=l_syms,
                        display_expression=disp_str,
                        solver=l_sol,
                    )
                )

        if len(line_evals) == 1:
            primary_solver = line_evals[0].solver
        elif len(line_evals) > 1:
            # Aggregate multi-line summary while preserving first/combined status
            all_valid = all(le.solver.is_valid for le in line_evals)
            valid_cnt = sum(1 for le in line_evals if le.solver.is_valid)
            combined_expr = "  |  ".join(f"Q{le.line_number}: {le.display_expression}" for le in line_evals)
            combined_ans = "  |  ".join(f"Q{le.line_number} = {le.solver.formatted_value}" for le in line_evals)
            primary_solver = SolverResult(
                raw_expression=combined_expr,
                cleaned_expression=combined_expr,
                tokens=pred_syms,
                lexical_ok=all(le.solver.lexical_ok for le in line_evals),
                syntax_ok=all(le.solver.syntax_ok for le in line_evals),
                semantic_ok=all(le.solver.semantic_ok for le in line_evals),
                is_valid=all_valid,
                value=line_evals[0].solver.value,
                formatted_value=combined_ans,
                status_message=f"MULTI-LINE WORKSHEET: {valid_cnt}/{len(line_evals)} questions valid & solved.",
            )
        else:
            primary_solver = validate_and_solve("")

        dip_out.stage_times_ms["solver_ms"] = (time.perf_counter() - t_sol) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        overlay = draw_segmented_overlay(dip_out.enhanced, regions, pred_syms, confs)

        q_metrics: Dict[str, float] = {}
        if clean_reference_mask is not None:
            ref_resized = resize_preserve_aspect(
                clean_reference_mask, cfg.target_max_width, cfg.target_min_height
            )
            if ref_resized.shape[:2] != dip_out.binary_clean.shape[:2]:
                ref_resized = cv2.resize(
                    clean_reference_mask,
                    (dip_out.binary_clean.shape[1], dip_out.binary_clean.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            ref_sheet = np.where(ref_resized > 127, 20, 240).astype(np.uint8)
            proc_sheet = np.where(dip_out.binary_clean > 127, 20, 240).astype(np.uint8)
            q_metrics["mse"] = compute_mse(ref_sheet, proc_sheet)
            q_metrics["psnr_db"] = compute_psnr(ref_sheet, proc_sheet)
            q_metrics["ssim"] = compute_ssim(ref_sheet, proc_sheet)
            iou, dice = compute_iou_and_dice(ref_resized, dip_out.binary_clean)
            q_metrics["iou"] = iou
            q_metrics["dice"] = dice
        else:
            q_metrics["mse"] = compute_mse(dip_out.color_channel, dip_out.denoised)
            q_metrics["psnr_db"] = compute_psnr(dip_out.color_channel, dip_out.denoised)
            q_metrics["ssim"] = compute_ssim(dip_out.color_channel, dip_out.enhanced)

        return PipelineRunResult(
            dip=dip_out,
            regions=regions,
            predicted_symbols=pred_syms,
            confidences=confs,
            segmented_overlay_bgr=overlay,
            solver=primary_solver,
            line_results=line_evals,
            total_time_ms=total_ms,
            quality_metrics=q_metrics,
        )
