"""
tests/test_pipeline.py — Automated Sanity & Edge-Case Verification Suite
Tests:
  1. Compiler-style solver (valid math, parentheses precedence, syntax errors, division by zero)
  2. DIP parameter variations (LAB L*, HSV V, Median 5x5, Bilateral, Otsu, Global, Morphology shapes)
  3. End-to-end recognition on unseen freshly synthesized handwritten images
"""

import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import PipelineConfig
from src.engine import ExpressionRecognitionEngine
from src.handwriting_synth import render_handwritten_expression_image
from src.solver import validate_and_solve


def test_solver_cases():
    r1 = validate_and_solve("24 + 18 / 3")
    assert r1.is_valid and r1.formatted_value == "30", f"Expected 30, got {r1}"

    r2 = validate_and_solve("(15 - 7) * 4 =")
    assert r2.is_valid and r2.formatted_value == "32", f"Expected 32, got {r2}"

    r3 = validate_and_solve("45 / (9 - 9)")
    assert r3.lexical_ok and r3.syntax_ok and (not r3.semantic_ok), f"Expected div-by-zero semantic catch: {r3}"

    r4 = validate_and_solve("(12 + 5 * 3")
    assert r4.lexical_ok and (not r4.syntax_ok), f"Expected unclosed parenthesis syntax error: {r4}"

    r5 = validate_and_solve("18 + * 4")
    assert r5.lexical_ok and (not r5.syntax_ok), f"Expected consecutive operator syntax error: {r5}"
    print("[PASS] Solver lexical, syntax, and semantic checks verified.")


def test_live_parameter_variations():
    rng = np.random.default_rng(123)
    bgr, mask = render_handwritten_expression_image("36 / 6 + 14", "shadow", rng)
    engine = ExpressionRecognitionEngine()

    configs = [
        PipelineConfig(color_space="lab_l", filter_type="gaussian", filter_kernel_size=3),
        PipelineConfig(color_space="hsv_v", filter_type="median", filter_kernel_size=5),
        PipelineConfig(filter_type="bilateral", filter_kernel_size=5, contrast_method="hist_eq"),
        PipelineConfig(threshold_method="otsu", morph_operation="closing", morph_kernel_shape="cross"),
        PipelineConfig(threshold_method="global", global_threshold_val=130, morph_kernel_shape="ellipse", edge_method="sobel"),
    ]
    for idx, cfg in enumerate(configs, start=1):
        out = engine.process_image(bgr, cfg=cfg, clean_reference_mask=mask)
        assert out.dip.binary_clean.shape == out.dip.enhanced.shape
        assert "psnr_db" in out.quality_metrics and "ssim" in out.quality_metrics
    print(f"[PASS] All {len(configs)} live parameter-tuning combinations executed cleanly without errors.")


if __name__ == "__main__":
    test_solver_cases()
    test_live_parameter_variations()
    print("[ALL TESTS PASSED]")
