"""
src/handwriting_synth.py — Procedural & Multi-Font Handwritten Symbol / Expression Generator
Used for:
  1. Training the 16-class supervised math symbol classifier (digits 0-9 & + - * / ( ))
     with diverse human handwriting variations (open/closed '4', serif/plain '1',
     asterisk/star '*', tilted '/', curved parentheses, varying pen thickness & slant).
  2. Generating the 40-image realistic DIP benchmark dataset across 4 imaging conditions:
     - Subset A: Clean & Uniform Lighting
     - Subset B: Uneven Directional Shadow & Warm Illumination Cast
     - Subset C: Noisy / Faint Pencil on Textured Paper
     - Subset D: Tight Character Spacing, Multi-Bar '=', & Slight Camera Tilt
"""

import os
from typing import List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SYMBOL_CLASSES: List[str] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "+", "-", "*", "/", "(", ")",
]

CANDIDATE_FONTS = [
    r"C:\Windows\Fonts\segoepr.ttf",
    r"C:\Windows\Fonts\segoeprb.ttf",
    r"C:\Windows\Fonts\inkfree.ttf",
    r"C:\Windows\Fonts\comic.ttf",
    r"C:\Windows\Fonts\comicbd.ttf",
    r"C:\Windows\Fonts\mvboli.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\cambria.ttf",
    r"C:\Windows\Fonts\trebuc.ttf",
    r"C:\Windows\Fonts\verdana.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def get_available_fonts() -> List[str]:
    return [p for p in CANDIDATE_FONTS if os.path.exists(p)]


def _jit(rng: np.random.Generator, val: float, scale: float = 2.5) -> int:
    return int(round(val + rng.normal(0.0, scale)))


def draw_vector_glyph(sym: str, rng: np.random.Generator, size: int = 84) -> np.ndarray:
    """
    Draws a single handwritten symbol onto a binary mask (uint8, 0 or 255) using
    randomized human stroke archetypes so freehand drawings and camera photos recognize reliably.
    """
    canvas = np.zeros((size, size), dtype=np.uint8)
    thick = int(rng.integers(3, 7))
    j = lambda v, s=2.2: _jit(rng, v, s)

    if sym == "0":
        cx, cy = j(42, 2), j(42, 2)
        rx, ry = int(rng.integers(14, 20)), int(rng.integers(23, 28))
        ang = float(rng.uniform(-10, 10))
        cv2.ellipse(canvas, (cx, cy), (rx, ry), ang, 0, 360, 255, thick, cv2.LINE_AA)

    elif sym == "1":
        variant = int(rng.integers(0, 3))
        x_top = j(43, 3)
        x_bot = j(42, 3)
        cv2.line(canvas, (x_top, j(15)), (x_bot, j(69)), 255, thick, cv2.LINE_AA)
        if variant >= 1:
            cv2.line(canvas, (x_top - j(10, 1.5), j(24)), (x_top, j(15)), 255, max(2, thick - 1), cv2.LINE_AA)
        if variant == 2:
            cv2.line(canvas, (x_bot - 11, j(69)), (x_bot + 11, j(69)), 255, max(2, thick - 1), cv2.LINE_AA)

    elif sym == "2":
        if rng.random() < 0.58:
            # Standard flat-base handwritten '2'
            pts = np.array([
                [j(25), j(26)], [j(36), j(16)], [j(53), j(18)],
                [j(56), j(32)], [j(44), j(47)], [j(24), j(67)], [j(59), j(67)]
            ], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, thick, cv2.LINE_AA)
        else:
            # Cursive bottom-left looped handwritten '2'
            pts = np.array([
                [j(25), j(26)], [j(38), j(16)], [j(54), j(19)],
                [j(55), j(34)], [j(42), j(50)], [j(27), j(64)],
                [j(21), j(60)], [j(26), j(53)], [j(38), j(58)], [j(60), j(65)]
            ], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, thick, cv2.LINE_AA)

    elif sym == "3":
        cv2.ellipse(canvas, (j(40), j(28)), (int(rng.integers(14, 18)), int(rng.integers(12, 15))), 0, -115, 105, 255, thick, cv2.LINE_AA)
        cv2.ellipse(canvas, (j(41), j(54)), (int(rng.integers(15, 20)), int(rng.integers(13, 16))), 0, -95, 125, 255, thick, cv2.LINE_AA)

    elif sym == "4":
        if rng.random() < 0.55:
            # Open-top handwritten '4'
            cv2.line(canvas, (j(27), j(17)), (j(24), j(47)), 255, thick, cv2.LINE_AA)
            cv2.line(canvas, (j(24), j(47)), (j(59), j(47)), 255, thick, cv2.LINE_AA)
            cv2.line(canvas, (j(49), j(17)), (j(48), j(69)), 255, thick, cv2.LINE_AA)
        else:
            # Closed-top triangle '4'
            cv2.line(canvas, (j(49), j(16)), (j(22), j(49)), 255, thick, cv2.LINE_AA)
            cv2.line(canvas, (j(22), j(49)), (j(60), j(49)), 255, thick, cv2.LINE_AA)
            cv2.line(canvas, (j(49), j(16)), (j(49), j(69)), 255, thick, cv2.LINE_AA)

    elif sym == "5":
        cv2.line(canvas, (j(56), j(17)), (j(28), j(17)), 255, thick, cv2.LINE_AA)
        cv2.line(canvas, (j(28), j(17)), (j(26), j(40)), 255, thick, cv2.LINE_AA)
        cv2.ellipse(canvas, (j(40), j(52)), (int(rng.integers(16, 20)), int(rng.integers(14, 17))), 0, -120, 130, 255, thick, cv2.LINE_AA)

    elif sym == "6":
        pts = np.array([[j(51), j(16)], [j(34), j(28)], [j(25), j(48)], [j(27), j(58)]], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, 255, thick, cv2.LINE_AA)
        cv2.ellipse(canvas, (j(41), j(54)), (int(rng.integers(14, 17)), int(rng.integers(12, 15))), 0, 0, 360, 255, thick, cv2.LINE_AA)

    elif sym == "7":
        cv2.line(canvas, (j(24), j(18)), (j(59), j(18)), 255, thick, cv2.LINE_AA)
        cv2.line(canvas, (j(59), j(18)), (j(35), j(69)), 255, thick, cv2.LINE_AA)
        if rng.random() < 0.25:
            cv2.line(canvas, (j(33), j(43)), (j(53), j(43)), 255, max(2, thick - 1), cv2.LINE_AA)

    elif sym == "8":
        cv2.ellipse(canvas, (j(42), j(28)), (int(rng.integers(13, 16)), int(rng.integers(11, 14))), float(rng.uniform(-6, 6)), 0, 360, 255, thick, cv2.LINE_AA)
        cv2.ellipse(canvas, (j(42), j(54)), (int(rng.integers(15, 18)), int(rng.integers(13, 15))), float(rng.uniform(-6, 6)), 0, 360, 255, thick, cv2.LINE_AA)

    elif sym == "9":
        cv2.ellipse(canvas, (j(41), j(29)), (int(rng.integers(14, 17)), int(rng.integers(12, 15))), 0, 0, 360, 255, thick, cv2.LINE_AA)
        if rng.random() < 0.5:
            cv2.line(canvas, (j(55), j(28)), (j(46), j(69)), 255, thick, cv2.LINE_AA)
        else:
            pts = np.array([[j(55), j(28)], [j(53), j(52)], [j(42), j(67)], [j(29), j(66)]], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, thick, cv2.LINE_AA)

    elif sym == "+":
        cv2.line(canvas, (j(22), j(42)), (j(62), j(42)), 255, thick, cv2.LINE_AA)
        cv2.line(canvas, (j(42), j(22)), (j(42), j(62)), 255, thick, cv2.LINE_AA)

    elif sym == "-":
        w_half = int(rng.integers(16, 24))
        cv2.line(canvas, (42 - w_half, j(42, 1.5)), (42 + w_half, j(42, 1.5)), 255, thick, cv2.LINE_AA)

    elif sym == "*":
        # Support 3 human multiplication styles: (1) 6-spoke asterisk '*', (2) diagonal cross 'x', (3) 5-point star
        cx, cy = j(42, 1.5), j(42, 1.5)
        r = int(rng.integers(14, 19))
        style_pick = float(rng.random())
        if style_pick < 0.45:
            # 6-spoke / 5-spoke asterisk
            cv2.line(canvas, (cx - r, cy - r), (cx + r, cy + r), 255, max(2, thick - 1), cv2.LINE_AA)
            cv2.line(canvas, (cx + r, cy - r), (cx - r, cy + r), 255, max(2, thick - 1), cv2.LINE_AA)
            cv2.line(canvas, (cx, cy - r - 2), (cx, cy + r + 2), 255, max(2, thick - 1), cv2.LINE_AA)
        elif style_pick < 0.78:
            # Diagonal multiplication cross '×'
            cv2.line(canvas, (cx - r, cy - r), (cx + r, cy + r), 255, thick, cv2.LINE_AA)
            cv2.line(canvas, (cx + r, cy - r), (cx - r, cy + r), 255, thick, cv2.LINE_AA)
        else:
            # 5-point continuous pentagram star '☆'
            angles = [np.deg2rad(-90 + k * 144) for k in range(6)]
            star_pts = np.array([
                [int(round(cx + (r + 3) * np.cos(a))), int(round(cy + (r + 3) * np.sin(a)))]
                for a in angles
            ], dtype=np.int32)
            cv2.polylines(canvas, [star_pts], False, 255, max(2, thick - 1), cv2.LINE_AA)

    elif sym == "/":
        cv2.line(canvas, (j(57, 2.5), j(15, 2)), (j(27, 2.5), j(69, 2)), 255, thick, cv2.LINE_AA)

    elif sym == "(":
        cv2.ellipse(canvas, (j(52, 2), j(42, 2)), (int(rng.integers(13, 18)), int(rng.integers(27, 32))), 0, 112, 248, 255, thick, cv2.LINE_AA)

    elif sym == ")":
        cv2.ellipse(canvas, (j(32, 2), j(42, 2)), (int(rng.integers(13, 18)), int(rng.integers(27, 32))), 0, -68, 68, 255, thick, cv2.LINE_AA)

    return canvas


def draw_font_glyph(sym: str, font_path: str, rng: np.random.Generator, size: int = 96) -> np.ndarray:
    """Renders a symbol using a system font and applies realistic handwriting affine warp."""
    fsize = int(rng.integers(44, 62))
    pil_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(font_path, fsize)
    bbox = draw.textbbox((0, 0), sym, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (size - tw) // 2 - bbox[0]
    ty = (size - th) // 2 - bbox[1]
    draw.text((tx, ty), sym, fill=255, font=font)
    arr = np.array(pil_img, dtype=np.uint8)

    # Apply random rotation, slant/shear, and aspect jitter
    angle = float(rng.uniform(-11.0, 11.0))
    if sym in "-/":
        angle = float(rng.uniform(-6.0, 6.0))
    scale_x = float(rng.uniform(0.88, 1.14))
    scale_y = float(rng.uniform(0.88, 1.14))
    shear = float(rng.uniform(-0.16, 0.16))

    M_rot = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, 1.0)
    M_rot[0, 0] *= scale_x
    M_rot[0, 1] += shear
    M_rot[1, 1] *= scale_y
    warped = cv2.warpAffine(arr, M_rot, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)

    _, binary = cv2.threshold(warped, 100, 255, cv2.THRESH_BINARY)
    # Random stroke thickness variation (dilation or slight erosion)
    if rng.random() < 0.45:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        binary = cv2.dilate(binary, k, iterations=1)
    return binary


def render_handwritten_expression_image(
    expression: str,
    condition: str,
    rng: np.random.Generator,
    fonts: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Renders a full single-line handwritten expression into:
      1. degraded_bgr: realistic 24-bit BGR camera/scan image under `condition`
         ('clean', 'shadow', 'noisy_pencil', 'tight_tilt')
      2. clean_mask: aligned ground-truth binary foreground mask (uint8 {0, 255})
         for exact MSE, PSNR, SSIM, IoU, and Dice evaluation!
    """
    fonts = fonts or get_available_fonts()
    use_vector = (rng.random() < 0.55) or (not fonts)
    chosen_font = fonts[int(rng.integers(0, len(fonts)))] if fonts else ""

    tokens = [ch for ch in expression if not ch.isspace()]
    tight = (condition == "tight_tilt")

    glyph_masks: List[np.ndarray] = []
    for ch in tokens:
        if ch == "=":
            g = np.zeros((84, 84), dtype=np.uint8)
            th = int(rng.integers(3, 6))
            cv2.line(g, (22, 34), (62, 34), 255, th, cv2.LINE_AA)
            cv2.line(g, (22, 50), (62, 50), 255, th, cv2.LINE_AA)
        elif ch == "÷":
            g = np.zeros((84, 84), dtype=np.uint8)
            th = int(rng.integers(3, 6))
            cv2.line(g, (20, 42), (64, 42), 255, th, cv2.LINE_AA)
            cv2.circle(g, (42, 23), int(rng.integers(4, 6)), 255, -1, cv2.LINE_AA)
            cv2.circle(g, (42, 61), int(rng.integers(4, 6)), 255, -1, cv2.LINE_AA)
        elif use_vector or ch == "*":
            g = draw_vector_glyph(ch, rng, size=84)
        else:
            g = draw_font_glyph(ch, chosen_font, rng, size=92)

        ys, xs = np.where(g > 40)
        if len(xs) == 0:
            continue
        crop = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        glyph_masks.append((ch, crop))

    # Compose onto horizontal paper strip
    H = 220
    pad_left = 42
    x_cursor = pad_left
    placements = []
    for idx, (ch, crop) in enumerate(glyph_masks):
        gh, gw = crop.shape
        # Baseline jitter
        y_center = H // 2 + int(rng.integers(-6, 7))
        y0 = max(14, min(H - gh - 14, y_center - gh // 2))
        placements.append((x_cursor, y0, crop, ch))
        prev_is_digit = ch.isdigit()
        next_is_digit = (idx + 1 < len(glyph_masks)) and glyph_masks[idx + 1][0].isdigit()
        if tight:
            gap = int(rng.integers(6, 11)) if (prev_is_digit and next_is_digit) else int(rng.integers(10, 16))
        else:
            gap = int(rng.integers(11, 18)) if (prev_is_digit and next_is_digit) else int(rng.integers(18, 28))
        x_cursor += gw + gap

    W = max(560, x_cursor + 45)
    clean_mask = np.zeros((H, W), dtype=np.uint8)
    for (x0, y0, crop, _) in placements:
        gh, gw = crop.shape
        region = clean_mask[y0:y0 + gh, x0:x0 + gw]
        clean_mask[y0:y0 + gh, x0:x0 + gw] = np.maximum(region, (crop > 110).astype(np.uint8) * 255)

    # Optional slight tilt for Subset D
    if condition == "tight_tilt":
        tilt_deg = float(rng.uniform(-4.2, 4.2))
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), tilt_deg, 1.0)
        clean_mask = cv2.warpAffine(clean_mask, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)

    # Synthesize realistic paper & ink grayscale intensity before condition degradations
    paper_base = float(rng.uniform(232, 246))
    ink_darkness = float(rng.uniform(24, 48))
    if condition == "noisy_pencil":
        paper_base = float(rng.uniform(222, 236))
        ink_darkness = float(rng.uniform(82, 112))  # faint graphite pencil contrast

    soft_stroke = cv2.GaussianBlur(clean_mask.astype(np.float32) / 255.0, (3, 3), 0.55)
    gray = paper_base * (1.0 - soft_stroke) + ink_darkness * soft_stroke

    # Apply condition-specific real-world degradations
    xx, yy = np.meshgrid(np.linspace(0.0, 1.0, W), np.linspace(0.0, 1.0, H))
    if condition == "clean":
        gray += rng.normal(0.0, 2.5, (H, W))
        rgb = np.stack([gray * 0.99, gray * 1.0, gray * 1.0], axis=-1)

    elif condition == "shadow":
        # Strong lateral or diagonal desk-lamp shadow + warm indoor tungsten cast
        dir_x = 1.0 if rng.random() < 0.5 else -1.0
        ramp = 0.42 + 0.58 * (0.72 * (xx if dir_x > 0 else (1.0 - xx)) + 0.28 * (1.0 - yy))
        gray = gray * ramp + rng.normal(0.0, 5.0, (H, W))
        # BGR warm cast (lower Blue, slightly higher Red)
        rgb = np.stack([gray * 0.89, gray * 0.97, gray * 1.04], axis=-1)

    elif condition == "noisy_pencil":
        # Paper texture + Gaussian sensor noise + mild salt-and-pepper speckles
        texture = cv2.GaussianBlur(rng.normal(0.0, 11.0, (H, W)).astype(np.float32), (5, 5), 1.2)
        gray = gray + texture + rng.normal(0.0, 9.5, (H, W))
        sp = rng.random((H, W))
        gray[sp < 0.0035] = rng.uniform(35, 70)
        gray[sp > 0.996] = 250.0
        rgb = np.stack([gray * 0.96, gray * 0.98, gray * 0.99], axis=-1)

    else:  # tight_tilt
        ramp = 0.72 + 0.28 * xx
        gray = gray * ramp + rng.normal(0.0, 4.2, (H, W))
        # Occasional 1-px micro break in a stroke to test morphological closing
        rgb = np.stack([gray * 0.95, gray * 0.99, gray * 1.01], axis=-1)

    bgr = np.clip(rgb, 0, 255).astype(np.uint8)
    return bgr, clean_mask


def generate_dip_showcase_images(out_dir: str) -> list:
    """
    Generates 4 advanced DIP Showcase test images demonstrating:
      S1: 3-Question Multi-Line Handwritten Worksheet (with '÷' and '=')
      S2: Ruled Blue-Lined Register Paper (tests Directional 58x1 Line Subtraction)
      S3: Heavily Skewed (-12.5 deg) Smartphone Capture (tests Auto-Deskewing)
      S4: Obelus '÷', Cross '×', & Touching Digits Bridge (tests Valley Splitting)
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(777)
    fonts = get_available_fonts()

    presets = []

    # S1: Multi-Line 3-Question Worksheet on ONE continuous shadowed paper sheet (no hard seam!)
    _, m1 = render_handwritten_expression_image("24 + 18 ÷ 3 =", "clean", rng, fonts)
    _, m2 = render_handwritten_expression_image("(15 - 7) * 4 =", "clean", rng, fonts)
    _, m3 = render_handwritten_expression_image("60 ÷ 5 + 12 =", "clean", rng, fonts)
    max_w = max(m1.shape[1], m2.shape[1], m3.shape[1])

    def _pad_mask_w(im, w_target):
        if im.shape[1] >= w_target:
            return im
        return np.hstack([im, np.zeros((im.shape[0], w_target - im.shape[1]), dtype=np.uint8)])

    full_mask = np.vstack([
        _pad_mask_w(m1, max_w)[30:190],
        _pad_mask_w(m2, max_w)[30:190],
        _pad_mask_w(m3, max_w)[30:190],
    ])
    sh_h, sh_w = full_mask.shape
    xx, yy = np.meshgrid(np.linspace(0.0, 1.0, sh_w), np.linspace(0.0, 1.0, sh_h))
    soft_s1 = cv2.GaussianBlur(full_mask.astype(np.float32) / 255.0, (3, 3), 0.55)
    base_s1 = (240.0 * (1.0 - soft_s1) + 32.0 * soft_s1) * (0.62 + 0.38 * (0.65 * xx + 0.35 * (1.0 - yy)))
    base_s1 += rng.normal(0.0, 3.5, (sh_h, sh_w))
    sheet = np.clip(np.stack([base_s1 * 0.94, base_s1 * 0.98, base_s1 * 1.02], axis=-1), 0, 255).astype(np.uint8)
    p_s1 = os.path.join(out_dir, "showcase_01_multiline_worksheet.png")
    cv2.imwrite(p_s1, sheet)
    presets.append({
        "key": "showcase_01",
        "filename": os.path.basename(p_s1),
        "label": "★ DIP Showcase 1: Multi-Line Worksheet (3 Questions + ÷)",
        "recommended_flags": {"multiline_mode": True, "auto_deskew": False, "remove_ruled_lines": False, "split_touching": True},
    })

    # S2: Ruled Register Notebook Paper (thin 1-2px blue ruled lines across strokes)
    bgr_r, _ = render_handwritten_expression_image("36 ÷ 4 + 15 =", "clean", rng, fonts)
    hr, wr = bgr_r.shape[:2]
    for y_line in range(34, hr - 15, 38):
        cv2.line(bgr_r, (0, y_line), (wr - 1, y_line), (185, 130, 90), 1)
    # Red vertical margin rule on far left
    p_s2 = os.path.join(out_dir, "showcase_02_ruled_notebook.png")
    cv2.imwrite(p_s2, bgr_r)
    presets.append({
        "key": "showcase_02",
        "filename": os.path.basename(p_s2),
        "label": "★ DIP Showcase 2: Ruled Register Paper (36 ÷ 4 + 15 = 24)",
        "recommended_flags": {"multiline_mode": True, "auto_deskew": False, "remove_ruled_lines": True, "split_touching": True},
    })

    # S3: Tilted / Skewed Camera Capture (-12 deg)
    bgr_sk, _ = render_handwritten_expression_image("(18 + 6) ÷ 3 =", "shadow", rng, fonts)
    hs, ws = bgr_sk.shape[:2]
    pad_sk = cv2.copyMakeBorder(bgr_sk, 75, 75, 40, 40, cv2.BORDER_REPLICATE)
    hp, wp = pad_sk.shape[:2]
    M_sk = cv2.getRotationMatrix2D((wp / 2.0, hp / 2.0), -12.0, 1.0)
    tilted_bgr = cv2.warpAffine(pad_sk, M_sk, (wp, hp), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p_s3 = os.path.join(out_dir, "showcase_03_skewed_12deg.png")
    cv2.imwrite(p_s3, tilted_bgr)
    presets.append({
        "key": "showcase_03",
        "filename": os.path.basename(p_s3),
        "label": "★ DIP Showcase 3: 12° Tilted Camera Photo (Auto-Deskew)",
        "recommended_flags": {"multiline_mode": True, "auto_deskew": True, "remove_ruled_lines": False, "split_touching": True},
    })

    # S4: Obelus '÷' + Touching Digits ('48 ÷ 6 + 15' with thin bridge between 1 and 5)
    canvas_s4 = np.full((220, 620, 3), 238, dtype=np.uint8)
    # Draw '48 ÷ 6 + 15' where '1' and '5' touch via a 2-px horizontal ink bridge
    cv2.line(canvas_s4, (52, 74), (48, 114), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.line(canvas_s4, (48, 114), (84, 114), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.line(canvas_s4, (74, 74), (74, 142), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.ellipse(canvas_s4, (118, 92), (14, 13), 0, 0, 360, (32, 32, 35), 5, cv2.LINE_AA)
    cv2.ellipse(canvas_s4, (118, 122), (16, 15), 0, 0, 360, (32, 32, 35), 5, cv2.LINE_AA)
    # '÷'
    cv2.line(canvas_s4, (170, 108), (212, 108), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.circle(canvas_s4, (191, 88), 5, (32, 32, 35), -1, cv2.LINE_AA)
    cv2.circle(canvas_s4, (191, 128), 5, (32, 32, 35), -1, cv2.LINE_AA)
    # '6'
    pts6 = np.array([[268, 75], [250, 90], [243, 115], [245, 126]], dtype=np.int32)
    cv2.polylines(canvas_s4, [pts6], False, (32, 32, 35), 5, cv2.LINE_AA)
    cv2.ellipse(canvas_s4, (258, 124), (15, 14), 0, 0, 360, (32, 32, 35), 5, cv2.LINE_AA)
    # '+'
    cv2.line(canvas_s4, (308, 108), (344, 108), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.line(canvas_s4, (326, 90), (326, 126), (32, 32, 35), 5, cv2.LINE_AA)
    # Touching '2' and '5' ('25') connected by a realistic 2-px contact bridge at bottom/mid stroke
    pts2 = np.array([[372, 84], [386, 74], [404, 77], [406, 94], [390, 114], [372, 138], [412, 138]], dtype=np.int32)
    cv2.polylines(canvas_s4, [pts2], False, (32, 32, 35), 5, cv2.LINE_AA)
    cv2.line(canvas_s4, (412, 136), (424, 132), (32, 32, 35), 2, cv2.LINE_AA)  # realistic accidental pen drag bridge!
    cv2.line(canvas_s4, (462, 76), (426, 76), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.line(canvas_s4, (426, 76), (425, 105), (32, 32, 35), 5, cv2.LINE_AA)
    cv2.ellipse(canvas_s4, (443, 121), (19, 16), 0, -115, 128, (32, 32, 35), 5, cv2.LINE_AA)
    p_s4 = os.path.join(out_dir, "showcase_04_obelus_touching.png")
    cv2.imwrite(p_s4, canvas_s4)
    presets.append({
        "key": "showcase_04",
        "filename": os.path.basename(p_s4),
        "label": "★ DIP Showcase 4: Obelus ÷ & Touching Digits (48 ÷ 6 + 25 = 33)",
        "recommended_flags": {"multiline_mode": True, "auto_deskew": False, "remove_ruled_lines": False, "split_touching": True},
    })

    return presets
