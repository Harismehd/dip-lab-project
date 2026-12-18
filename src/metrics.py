"""
src/metrics.py — Quantitative Digital Image Processing & Recognition Metrics
Implements:
  - Mean Squared Error (MSE)
  - Peak Signal-to-Noise Ratio (PSNR in dB)
  - Structural Similarity Index Measure (SSIM)
  - Binary Foreground Intersection-over-Union (IoU) & Dice Coefficient
  - Symbol-level Precision, Recall, and F1-Score
"""

from collections import Counter
from typing import Dict, List, Tuple
import numpy as np
from scipy.ndimage import uniform_filter


def compute_mse(ref_img: np.ndarray, proc_img: np.ndarray) -> float:
    """Computes Mean Squared Error between two aligned uint8 grayscale/binary images."""
    a = ref_img.astype(np.float64)
    b = proc_img.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in MSE: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def compute_psnr(ref_img: np.ndarray, proc_img: np.ndarray, max_val: float = 255.0) -> float:
    """Computes Peak Signal-to-Noise Ratio (dB) from MSE."""
    mse = compute_mse(ref_img, proc_img)
    if mse < 1e-10:
        return 60.0
    return float(10.0 * np.log10((max_val ** 2) / mse))


def compute_ssim(ref_img: np.ndarray, proc_img: np.ndarray, win_size: int = 7) -> float:
    """
    Computes Structural Similarity Index (SSIM) over local windows:
      SSIM(x, y) = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x^2 + mu_y^2 + C1)*(sigma_x^2 + sigma_y^2 + C2))
    """
    x = ref_img.astype(np.float64)
    y = proc_img.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_x = uniform_filter(x, size=win_size)
    mu_y = uniform_filter(y, size=win_size)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, uniform_filter(x * x, size=win_size) - mu_x2)
    sigma_y2 = np.maximum(0.0, uniform_filter(y * y, size=win_size) - mu_y2)
    sigma_xy = uniform_filter(x * y, size=win_size) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def compute_iou_and_dice(gt_mask: np.ndarray, pred_mask: np.ndarray) -> Tuple[float, float]:
    """Computes foreground Intersection-over-Union (IoU) and Dice score on binary masks."""
    gt_fg = gt_mask > 127
    pr_fg = pred_mask > 127
    inter = float(np.logical_and(gt_fg, pr_fg).sum())
    union = float(np.logical_or(gt_fg, pr_fg).sum())
    total = float(gt_fg.sum() + pr_fg.sum())
    iou = inter / union if union > 0 else 1.0
    dice = (2.0 * inter) / total if total > 0 else 1.0
    return float(iou), float(dice)


def compute_symbol_prf1(gt_symbols: List[str], pred_symbols: List[str]) -> Tuple[int, int, int]:
    """
    Returns (true_positives, predicted_total, ground_truth_total) using multiset/bag overlap
    penalized by sequence LCS alignment so order swaps are also penalized accurately.
    """
    m, n = len(gt_symbols), len(pred_symbols)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if gt_symbols[i] == pred_symbols[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])
    tp = dp[m][n]
    return tp, n, m


def summarize_prf1(tp: int, pred_count: int, gt_count: int) -> Dict[str, float]:
    precision = (tp / pred_count) if pred_count > 0 else 0.0
    recall = (tp / gt_count) if gt_count > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
