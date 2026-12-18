"""
dataset/generate_dataset.py — Generates 40 Realistic Handwritten Math Expression Test Images
Creates:
  - dataset/test_images/sample_01.png .. sample_40.png (24-bit BGR captures)
  - dataset/clean_masks/sample_01.png .. sample_40.png (aligned binary ground-truth masks)
  - dataset/ground_truth.csv (filename, subset, condition, expression, expected_result)
"""

import csv
import os
import sys
import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.handwriting_synth import get_available_fonts, render_handwritten_expression_image
from src.solver import validate_and_solve


BENCHMARK_SPECS = [
    # Subset A: Clean & Uniform (10 images)
    ("Subset A: Clean & Uniform", "clean", "24 + 18 / 3"),
    ("Subset A: Clean & Uniform", "clean", "45 - 19"),
    ("Subset A: Clean & Uniform", "clean", "12 * 6 + 8"),
    ("Subset A: Clean & Uniform", "clean", "90 / 5 - 4"),
    ("Subset A: Clean & Uniform", "clean", "(14 + 6) * 3"),
    ("Subset A: Clean & Uniform", "clean", "72 - 8 * 4"),
    ("Subset A: Clean & Uniform", "clean", "36 / (9 - 3)"),
    ("Subset A: Clean & Uniform", "clean", "50 + 25 - 13"),
    ("Subset A: Clean & Uniform", "clean", "8 * 7 + 14"),
    ("Subset A: Clean & Uniform", "clean", "100 - 48 / 6"),

    # Subset B: Uneven Illumination / Directional Shadow (12 images)
    ("Subset B: Uneven Illumination", "shadow", "(15 - 7) * 4"),
    ("Subset B: Uneven Illumination", "shadow", "63 / 9 + 21"),
    ("Subset B: Uneven Illumination", "shadow", "34 + 28 - 16"),
    ("Subset B: Uneven Illumination", "shadow", "18 * 3 - 20"),
    ("Subset B: Uneven Illumination", "shadow", "84 / 4 + 19"),
    ("Subset B: Uneven Illumination", "shadow", "(22 + 8) / 5"),
    ("Subset B: Uneven Illumination", "shadow", "49 - 21 / 7"),
    ("Subset B: Uneven Illumination", "shadow", "9 * (11 - 5)"),
    ("Subset B: Uneven Illumination", "shadow", "56 / 8 + 33"),
    ("Subset B: Uneven Illumination", "shadow", "75 - 15 * 2"),
    ("Subset B: Uneven Illumination", "shadow", "40 + 32 / 8"),
    ("Subset B: Uneven Illumination", "shadow", "(30 - 12) / 3"),

    # Subset C: Noisy / Faint Pencil (10 images)
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "27 + 13 * 2"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "64 / 8 + 15"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "95 - 37"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "(16 + 4) * 5"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "42 / 6 + 29"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "11 * 4 - 18"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "81 / 9 + 40"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "53 - (12 + 8)"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "6 * 8 - 14"),
    ("Subset C: Noisy / Faint Pencil", "noisy_pencil", "70 / 7 + 26"),

    # Subset D: Tight Spacing, Multi-Bar '=', & Tilt (8 images)
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "24 + 6 ="),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "(18 - 6) * 2 ="),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "48 / 4 + 7 ="),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "35 - 12 + 9"),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "15 * 2 - 8 ="),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "60 / (3 + 2)"),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "29 + 11 * 3"),
    ("Subset D: Tight Spacing & Tilt", "tight_tilt", "96 / 8 - 5 ="),
]


def generate_benchmark_dataset(seed: int = 2026) -> str:
    rng = np.random.default_rng(seed)
    fonts = get_available_fonts()

    ds_dir = os.path.join(ROOT_DIR, "dataset")
    img_dir = os.path.join(ds_dir, "test_images")
    msk_dir = os.path.join(ds_dir, "clean_masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)

    csv_path = os.path.join(ds_dir, "ground_truth.csv")
    rows = []

    for idx, (subset_name, cond, expr) in enumerate(BENCHMARK_SPECS, start=1):
        fname = f"sample_{idx:02d}_{cond}.png"
        bgr, clean_mask = render_handwritten_expression_image(expr, cond, rng, fonts)
        cv2.imwrite(os.path.join(img_dir, fname), bgr)
        cv2.imwrite(os.path.join(msk_dir, fname), clean_mask)

        solved = validate_and_solve(expr)
        compact_gt = "".join(ch for ch in expr if not ch.isspace())
        rows.append({
            "id": idx,
            "filename": fname,
            "subset": subset_name,
            "condition": cond,
            "expression": expr,
            "compact_tokens": compact_gt,
            "expected_value": solved.formatted_value,
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "filename", "subset", "condition", "expression", "compact_tokens", "expected_value"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Dataset] Generated {len(rows)} handwritten test images & clean reference masks in: {ds_dir}")
    return csv_path


if __name__ == "__main__":
    generate_benchmark_dataset()
