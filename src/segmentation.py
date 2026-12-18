"""
src/segmentation.py — Stage 6: Contour Localization, Topology Grouping, Splitting & Multi-Line Rows
Capabilities:
  1. External contour extraction & border-frame rejection
  2. Multi-part topological symbol grouping:
       - Obelus division '÷' = [upper dot + horizontal bar + lower dot]
       - Equals '='          = [two vertically aligned parallel horizontal bars]
       - Split stroke caps   = [closely stacked vertical fragments]
  3. Vertical projection valley splitting for accidentally touching characters
  4. Multi-line worksheet row clustering (Line 1, Line 2, Line 3...) + L->R ordering
  5. Aspect-preserving 28x28 square padding & topological hole counting
"""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np

from config import PipelineConfig


@dataclass
class SymbolRegion:
    bbox: Tuple[int, int, int, int]   # (x, y, w, h)
    crop_mask: np.ndarray             # raw cropped binary foreground
    patch_28x28: np.ndarray           # centered aspect-preserving 28x28 float32 in [0, 1]
    aspect_ratio: float               # w / h
    extent: float                     # fg_pixels / (w * h)
    solidity: float                   # contour_area / convex_hull_area
    num_holes: int                    # topological interior holes
    rel_height: float                 # h / median_symbol_height
    is_two_bar_equals: bool = False   # True if merged from two parallel horizontal bars
    is_obelus_divide: bool = False    # True if merged from [dot + bar + dot] -> '÷' ('/')
    line_index: int = 0               # 0-based horizontal expression row index


def _horizontal_overlap_ratio(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, _, w1, _ = b1
    x2, _, w2, _ = b2
    inter = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    min_w = max(1, min(w1, w2))
    return inter / float(min_w)


def _merge_boxes(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    nx = min(x1, x2)
    ny = min(y1, y2)
    nw = max(x1 + w1, x2 + w2) - nx
    nh = max(y1 + h1, y2 + h2) - ny
    return (nx, ny, nw, nh)


def _count_interior_holes(crop_mask: np.ndarray) -> int:
    """Counts interior background holes enclosed inside foreground strokes using RETR_CCOMP."""
    padded = cv2.copyMakeBorder(crop_mask, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    holes = 0
    min_hole_area = max(4.0, 0.012 * crop_mask.shape[0] * crop_mask.shape[1])
    for idx, h_info in enumerate(hierarchy[0]):
        if h_info[3] != -1 and cv2.contourArea(contours[idx]) >= min_hole_area:
            holes += 1
    return holes


def normalize_to_patch(
    crop_mask: np.ndarray,
    patch_size: int = 28,
    inner_size: int = 20,
) -> np.ndarray:
    """Centers an arbitrary-aspect symbol crop into an aspect-preserving 28x28 patch in [0, 1]."""
    h, w = crop_mask.shape[:2]
    side = max(h, w, 1)
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off:y_off + h, x_off:x_off + w] = crop_mask

    interp = cv2.INTER_AREA if side >= inner_size else cv2.INTER_LINEAR
    resized = cv2.resize(square, (inner_size, inner_size), interpolation=interp)

    canvas = np.zeros((patch_size, patch_size), dtype=np.uint8)
    pad = (patch_size - inner_size) // 2
    canvas[pad:pad + inner_size, pad:pad + inner_size] = resized
    return canvas.astype(np.float32) / 255.0


def _try_split_touching_box(
    binary_clean: np.ndarray,
    box: Tuple[int, int, int, int],
    median_h: float,
    min_rel_area: float,
) -> List[Tuple[int, int, int, int]]:
    """
    Splits an abnormally wide tall bounding box containing two lightly touching symbols
    by locating the minimum-ink vertical projection valley across the interior bridge.
    """
    x, y, w, h = box
    if h < 0.62 * median_h or w < max(1.48 * median_h, 1.42 * h):
        return [box]

    crop = binary_clean[y:y + h, x:x + w]
    col_profile = np.sum(crop > 0, axis=0)
    left_margin = max(6, int(0.24 * w))
    right_margin = min(w - 6, int(0.76 * w))
    if right_margin <= left_margin + 4:
        return [box]

    interior = col_profile[left_margin:right_margin]
    rel_min_idx = int(np.argmin(interior))
    cut_x = left_margin + rel_min_idx
    min_bridge = int(col_profile[cut_x])
    peak_col = int(np.max(col_profile))

    # Only split if bridge is genuinely thin (<= 4 px and <= 24% of peak vertical stroke height)
    if min_bridge > 4 or min_bridge > 0.24 * peak_col:
        return [box]

    # Shave 2px on either side of the minimum-ink bridge cut so bridge stubs don't distort '1' into '+'
    left_crop = crop[:, :max(1, cut_x - 2)]
    right_crop = crop[:, min(w - 1, cut_x + 3):]
    min_half_fg = max(25.0, 0.45 * min_rel_area)
    if np.count_nonzero(left_crop) < min_half_fg or np.count_nonzero(right_crop) < min_half_fg:
        return [box]

    out_boxes: List[Tuple[int, int, int, int]] = []
    for sub_crop, x_offset in [(left_crop, x), (right_crop, x + cut_x + 1)]:
        ys, xs = np.where(sub_crop > 0)
        if len(xs) > 0:
            sx = x_offset + int(xs.min())
            sy = y + int(ys.min())
            sw = int(xs.max() - xs.min() + 1)
            sh = int(ys.max() - ys.min() + 1)
            out_boxes.append((sx, sy, sw, sh))
    return out_boxes if len(out_boxes) == 2 else [box]


def _assign_multiline_rows(
    items: List[Tuple[Tuple[int, int, int, int], bool, bool]],
    median_h: float,
    enable_multiline: bool,
) -> List[Tuple[Tuple[int, int, int, int], bool, bool, int]]:
    """Clusters bounding boxes into horizontal expression lines (0, 1, 2...) and sorts each L->R."""
    if not items:
        return []
    if not enable_multiline:
        sorted_lr = sorted(items, key=lambda it: it[0][0] + it[0][2] * 0.5)
        return [(b, eq, dv, 0) for (b, eq, dv) in sorted_lr]

    # Sort by vertical midpoint y_c = y + h / 2
    by_y = sorted(items, key=lambda it: it[0][1] + it[0][3] * 0.5)
    lines: List[List[Tuple[Tuple[int, int, int, int], bool, bool]]] = []
    line_y_centers: List[float] = []

    thresh_dy = max(24.0, 0.85 * median_h)
    for it in by_y:
        b = it[0]
        yc = b[1] + b[3] * 0.5
        placed = False
        for l_idx, l_yc in enumerate(line_y_centers):
            if abs(yc - l_yc) <= thresh_dy:
                lines[l_idx].append(it)
                # Update running mean vertical center of the row
                line_y_centers[l_idx] = float(
                    np.mean([x[0][1] + x[0][3] * 0.5 for x in lines[l_idx]])
                )
                placed = True
                break
        if not placed:
            lines.append([it])
            line_y_centers.append(yc)

    # Order rows strictly top-to-bottom, and tokens within each row strictly left-to-right
    paired = sorted(zip(line_y_centers, lines), key=lambda p: p[0])
    ordered: List[Tuple[Tuple[int, int, int, int], bool, bool, int]] = []
    for row_idx, (_, row_items) in enumerate(paired):
        row_lr = sorted(row_items, key=lambda it: it[0][0] + it[0][2] * 0.5)
        for (b, eq, dv) in row_lr:
            ordered.append((b, eq, dv, row_idx))
    return ordered


def segment_symbols(binary_clean: np.ndarray, cfg: PipelineConfig) -> List[SymbolRegion]:
    """
    Locates external contours, performs topological grouping ('÷', '=', split caps),
    optional touching-character valley splitting, multi-line row clustering, and 28x28 normalization.
    """
    img_h, img_w = binary_clean.shape[:2]
    contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Keep small dot candidates alive during the topology pass so '÷' dots are not prematurely dropped!
    raw_boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        fg_pixels = int(np.count_nonzero(binary_clean[y:y + h, x:x + w]))
        if w > cfg.max_border_span_ratio * img_w or h > 0.96 * img_h:
            continue
        if fg_pixels < 6 or (w < 2 and h < 2):
            continue
        raw_boxes.append((x, y, w, h))

    if not raw_boxes:
        return []

    raw_boxes.sort(key=lambda b: b[0])
    used = [False] * len(raw_boxes)
    grouped: List[Tuple[Tuple[int, int, int, int], bool, bool]] = []  # (box, is_eq, is_div)

    # PASS 1: Detect 3-component Obelus Division '÷' = [top_dot + horizontal_bar + bottom_dot]
    for i, b in enumerate(raw_boxes):
        if used[i]:
            continue
        bx, by, bw, bh = b
        bar_ar = bw / float(max(bh, 1))
        if bw < 11 or bar_ar < 1.55:
            continue

        top_dot_idx = -1
        bot_dot_idx = -1
        best_top_dist = 1e9
        best_bot_dist = 1e9
        max_dot_dist = max(28.0, 1.65 * bw)

        for j, d in enumerate(raw_boxes):
            if j == i or used[j]:
                continue
            dx, dy, dw, dh = d
            d_ar = dw / float(max(dh, 1))
            # Dot should be smaller than bar width and roughly compact
            if dw > 0.72 * bw or dh > 1.15 * bw or d_ar > 2.4 or d_ar < 0.35:
                continue
            d_xc = dx + dw * 0.5
            if not (bx - 0.2 * bw <= d_xc <= bx + 1.2 * bw):
                continue

            # Candidate dot above bar
            if dy + dh <= by + 4:
                dist = by - (dy + dh)
                if -4 <= dist <= max_dot_dist and dist < best_top_dist:
                    best_top_dist = dist
                    top_dot_idx = j
            # Candidate dot below bar
            elif dy >= by + bh - 4:
                dist = dy - (by + bh)
                if -4 <= dist <= max_dot_dist and dist < best_bot_dist:
                    best_bot_dist = dist
                    bot_dot_idx = j

        if top_dot_idx != -1 and bot_dot_idx != -1:
            merged_div = _merge_boxes(b, raw_boxes[top_dot_idx])
            merged_div = _merge_boxes(merged_div, raw_boxes[bot_dot_idx])
            used[i] = True
            used[top_dot_idx] = True
            used[bot_dot_idx] = True
            grouped.append((merged_div, False, True))

    # PASS 2: Detect 2-bar '=' and small vertically disconnected digit stroke caps
    for i in range(len(raw_boxes)):
        if used[i]:
            continue
        cur = raw_boxes[i]
        is_eq = False
        for j in range(i + 1, len(raw_boxes)):
            if used[j]:
                continue
            other = raw_boxes[j]
            ov = _horizontal_overlap_ratio(cur, other)
            if ov >= 0.55:
                _, y1, w1, h1 = cur
                _, y2, w2, h2 = other
                v_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                ar1 = w1 / float(max(h1, 1))
                ar2 = w2 / float(max(h2, 1))
                if ar1 >= 1.8 and ar2 >= 1.8 and v_gap <= max(h1, h2) * 3.2 + 14:
                    cur = _merge_boxes(cur, other)
                    used[j] = True
                    is_eq = True
                elif v_gap <= 9:
                    cur = _merge_boxes(cur, other)
                    used[j] = True
        used[i] = True
        grouped.append((cur, is_eq, False))

    heights = [b[3] for (b, _, _) in grouped if b[3] > 12]
    median_h = float(np.median(heights)) if heights else 40.0
    min_rel_area = max(float(cfg.min_contour_area), 0.035 * (median_h ** 2))

    # PASS 3: Noise speck filtering + optional touching-symbol valley splitting
    cleaned_items: List[Tuple[Tuple[int, int, int, int], bool, bool]] = []
    for (box, is_eq, is_div) in grouped:
        x, y, w, h = box
        crop = binary_clean[y:y + h, x:x + w]
        fg_count = float(np.count_nonzero(crop))
        ar = w / float(max(h, 1))
        is_valid_minus = (ar >= 2.0 and w >= max(10.0, 0.25 * median_h))
        is_tall_slender_one = (h >= 0.55 * median_h and fg_count >= max(24.0, 0.018 * (median_h ** 2)))

        if (not is_eq) and (not is_div) and (not is_valid_minus) and (not is_tall_slender_one):
            if fg_count < min_rel_area or (h < 0.24 * median_h and w < 0.24 * median_h):
                continue

        if cfg.split_touching and (not is_eq) and (not is_div) and (not is_valid_minus):
            sub_boxes = _try_split_touching_box(binary_clean, box, median_h, min_rel_area)
            for sb in sub_boxes:
                cleaned_items.append((sb, False, False))
        else:
            cleaned_items.append((box, is_eq, is_div))

    # PASS 4: Multi-line worksheet row assignment & left-to-right spatial sorting
    ordered_items = _assign_multiline_rows(cleaned_items, median_h, cfg.multiline_mode)

    regions: List[SymbolRegion] = []
    for (x, y, w, h), is_eq, is_div, line_idx in ordered_items:
        crop = binary_clean[y:y + h, x:x + w].copy()
        patch = normalize_to_patch(crop, cfg.patch_size, cfg.inner_symbol_size)
        ar = w / float(max(h, 1))
        fg_count = float(np.count_nonzero(crop))
        extent = fg_count / float(max(w * h, 1))

        cnts, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            all_pts = np.vstack(cnts)
            hull = cv2.convexHull(all_pts)
            hull_area = max(float(cv2.contourArea(hull)), 1.0)
            solidity = min(1.0, fg_count / hull_area)
        else:
            solidity = extent

        holes = _count_interior_holes(crop)
        rel_h = h / max(median_h, 1.0)

        regions.append(
            SymbolRegion(
                bbox=(x, y, w, h),
                crop_mask=crop,
                patch_28x28=patch,
                aspect_ratio=ar,
                extent=extent,
                solidity=solidity,
                num_holes=holes,
                rel_height=rel_h,
                is_two_bar_equals=is_eq,
                is_obelus_divide=is_div,
                line_index=line_idx,
            )
        )

    return regions


def draw_segmented_overlay(
    base_bgr_or_gray: np.ndarray,
    regions: List[SymbolRegion],
    labels: List[str],
    confidences: List[float],
) -> np.ndarray:
    """Draws color-coded bounding boxes, symbol tags, and multi-line Q1/Q2 row indicators."""
    if base_bgr_or_gray.ndim == 2:
        vis = cv2.cvtColor(base_bgr_or_gray, cv2.COLOR_GRAY2BGR)
    else:
        vis = base_bgr_or_gray.copy()

    if not regions:
        return vis

    max_line = max(r.line_index for r in regions)
    if max_line >= 1:
        # Draw subtle left-margin Q1 / Q2 / Q3 row brackets for multi-line worksheets
        line_palette = [(155, 75, 25), (55, 130, 35), (140, 45, 115), (30, 105, 180)]
        for l_idx in range(max_line + 1):
            l_regs = [r for r in regions if r.line_index == l_idx]
            if not l_regs:
                continue
            y_min = min(r.bbox[1] for r in l_regs)
            y_max = max(r.bbox[1] + r.bbox[3] for r in l_regs)
            col = line_palette[l_idx % len(line_palette)]
            cv2.line(vis, (8, y_min), (8, y_max), col, 4)
            cv2.putText(
                vis, f"Q{l_idx + 1}", (14, (y_min + y_max) // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA
            )

    for reg, lbl, _ in zip(regions, labels, confidences):
        x, y, w, h = reg.bbox
        disp_lbl = "div" if reg.is_obelus_divide else lbl
        is_op = lbl in "+-*/()="
        color = (30, 125, 235) if is_op else (45, 160, 65)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(disp_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty = max(th + 6, y - 4)
        cv2.rectangle(vis, (x, ty - th - 5), (x + tw + 8, ty + 2), color, -1)
        cv2.putText(
            vis, disp_lbl, (x + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA
        )
    return vis
