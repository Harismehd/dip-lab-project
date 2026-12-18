"""
src/recognizer.py — Stage 7: 16-Class Handwritten Mathematical Symbol Classifier
Extracts hybrid DIP visual features from each segmented SymbolRegion:
  - 28x28 normalized pixel intensity patch + 14x14 spatial zoning grid
  - OpenCV HOG (Histogram of Oriented Gradients) stroke-direction descriptors
  - Horizontal & vertical stroke projection profiles
  - Topological & geometric shape descriptors (aspect ratio, extent, solidity, Euler holes)
Classifies symbols across digits (0-9) and operators (+, -, *, /, (, )) using a
calibrated MLP + RBF-SVM soft-voting ensemble with geometric disambiguation rules.
"""

import os
from typing import List, Tuple
import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DEFAULT_CONFIG
from src.handwriting_synth import (
    SYMBOL_CLASSES,
    draw_font_glyph,
    draw_vector_glyph,
    get_available_fonts,
)
from src.segmentation import SymbolRegion, segment_symbols


DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "symbol_classifier.joblib",
)

def _compute_hog_28x28(patch_f32: np.ndarray) -> np.ndarray:
    """
    Computes a 9-bin Histogram of Oriented Gradients (HOG) directly from Sobel derivatives
    over a 4x4 grid of 7x7-pixel cells with 2x2-cell L2-Hys block normalization (324 dims).
    Compatible across all OpenCV 4.x and 5.x releases.
    """
    gx = cv2.Sobel(patch_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch_f32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0  # Unsigned orientation [0, 180)

    nbins = 9
    bin_width = 180.0 / nbins
    cell_hists = np.zeros((4, 4, nbins), dtype=np.float32)

    for cy in range(4):
        for cx in range(4):
            m_cell = mag[cy * 7:(cy + 1) * 7, cx * 7:(cx + 1) * 7].reshape(-1)
            a_cell = ang[cy * 7:(cy + 1) * 7, cx * 7:(cx + 1) * 7].reshape(-1)
            b_float = a_cell / bin_width
            b0 = np.floor(b_float).astype(np.int32) % nbins
            b1 = (b0 + 1) % nbins
            w1 = b_float - np.floor(b_float)
            w0 = 1.0 - w1
            hist = np.bincount(b0, weights=m_cell * w0, minlength=nbins) + np.bincount(
                b1, weights=m_cell * w1, minlength=nbins
            )
            cell_hists[cy, cx] = hist.astype(np.float32)

    # 3x3 overlapping 2x2-cell blocks -> 9 * (4 * 9) = 324 features
    blocks = []
    for by in range(3):
        for bx in range(3):
            blk = cell_hists[by:by + 2, bx:bx + 2].reshape(-1)
            norm = float(np.linalg.norm(blk)) + 1e-5
            blk = np.clip(blk / norm, 0.0, 0.2)
            blk = blk / (float(np.linalg.norm(blk)) + 1e-5)
            blocks.append(blk)
    return np.concatenate(blocks).astype(np.float32)


def extract_symbol_features(reg: SymbolRegion) -> np.ndarray:
    """Computes a discriminative feature vector combining HOG, zoning, projections & topology."""
    # 1. Sobel-based HOG orientation features (324 dims)
    hog_vec = _compute_hog_28x28(reg.patch_28x28)

    # 2. 14x14 pooled spatial zoning (196 dims)
    zoning_14 = cv2.resize(reg.patch_28x28, (14, 14), interpolation=cv2.INTER_AREA).reshape(-1)

    # 3. Horizontal & Vertical projection profiles (28 + 28 = 56 dims)
    h_proj = np.mean(reg.patch_28x28, axis=1)
    v_proj = np.mean(reg.patch_28x28, axis=0)

    # 4. Geometric & Topological descriptors (10 dims)
    ar_clipped = float(np.clip(reg.aspect_ratio, 0.1, 5.0)) / 5.0
    inv_ar = float(np.clip(1.0 / max(reg.aspect_ratio, 0.08), 0.1, 5.0)) / 5.0
    holes_norm = min(float(reg.num_holes), 3.0) / 3.0
    rel_h_norm = float(np.clip(reg.rel_height, 0.1, 2.0)) / 2.0

    # Center vs outer density & central cross density (distinguishes '+', '*', '0', '8', '-')
    center_box = float(np.mean(reg.patch_28x28[10:18, 10:18]))
    horiz_mid = float(np.mean(reg.patch_28x28[12:16, 4:24]))
    vert_mid = float(np.mean(reg.patch_28x28[4:24, 12:16]))
    diag1 = float(np.mean(np.diag(reg.patch_28x28)))
    diag2 = float(np.mean(np.diag(np.fliplr(reg.patch_28x28))))

    geom = np.array([
        ar_clipped,
        inv_ar,
        float(reg.extent),
        float(reg.solidity),
        holes_norm,
        rel_h_norm,
        center_box,
        horiz_mid,
        vert_mid,
        diag1,
        diag2,
        diag2 - diag1,
    ], dtype=np.float32)

    return np.concatenate([hog_vec, zoning_14, h_proj, v_proj, geom]).astype(np.float32)


class MathSymbolRecognizer:
    """Supervised 16-class handwritten mathematical symbol recognizer."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.pipeline: Pipeline = None

    def load_or_train(self, samples_per_class: int = 420, force_retrain: bool = False) -> dict:
        if (not force_retrain) and os.path.exists(self.model_path):
            try:
                saved = joblib.load(self.model_path)
                pipe = saved["model"]
                fdim = int(saved.get("meta", {}).get("feature_dim", 588))
                # Smoke-test loaded estimator across Python / scikit-learn versions
                _ = pipe.predict_proba(np.zeros((1, fdim), dtype=np.float32))
                self.pipeline = pipe
                return saved.get("meta", {})
            except Exception as exc:
                print(f"[Model] Rebuilding classifier natively for current runtime ({exc})...")
        return self.train_and_save(samples_per_class=samples_per_class)

    def train_and_save(self, samples_per_class: int = 420, seed: int = 42) -> dict:
        rng = np.random.default_rng(seed)
        fonts = get_available_fonts()
        cfg = DEFAULT_CONFIG

        X_list: List[np.ndarray] = []
        y_list: List[str] = []

        for sym in SYMBOL_CLASSES:
            collected = 0
            attempts = 0
            while collected < samples_per_class and attempts < samples_per_class * 4:
                attempts += 1
                # Mix 55% vector freehand stroke archetypes + 45% warped system fonts
                if (rng.random() < 0.55) or (not fonts) or (sym == "*"):
                    mask = draw_vector_glyph(sym, rng, size=84)
                else:
                    fpath = fonts[int(rng.integers(0, len(fonts)))]
                    mask = draw_font_glyph(sym, fpath, rng, size=92)

                regs = segment_symbols(mask, cfg)
                if not regs:
                    continue
                # Pick largest segmented region
                reg = max(regs, key=lambda r: r.bbox[2] * r.bbox[3])
                # Randomize rel_height realistically according to symbol type
                if sym == "-":
                    reg.rel_height = float(rng.uniform(0.10, 0.28))
                elif sym in "+*":
                    reg.rel_height = float(rng.uniform(0.48, 0.78))
                elif sym in "()":
                    reg.rel_height = float(rng.uniform(1.02, 1.32))
                else:
                    reg.rel_height = float(rng.uniform(0.85, 1.15))

                X_list.append(extract_symbol_features(reg))
                y_list.append(sym)
                collected += 1

        X = np.vstack(X_list)
        y = np.array(y_list)

        # Stratified 85/15 train-validation split to verify classifier accuracy
        perm = rng.permutation(len(y))
        X, y = X[perm], y[perm]
        split = int(0.85 * len(y))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        svm_clf = CalibratedClassifierCV(
            SVC(C=6.0, kernel="rbf", gamma="scale", random_state=seed),
            cv=3,
        )
        mlp_clf = MLPClassifier(
            hidden_layer_sizes=(192, 96),
            activation="relu",
            max_iter=220,
            early_stopping=True,
            random_state=seed,
        )
        ensemble = VotingClassifier(
            estimators=[("svm", svm_clf), ("mlp", mlp_clf)],
            voting="soft",
            weights=[1.2, 1.0],
        )
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", ensemble),
        ])
        pipe.fit(X_train, y_train)
        val_acc = float(pipe.score(X_val, y_val))

        # Refit on full data for maximum deployment accuracy
        pipe.fit(X, y)
        self.pipeline = pipe

        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        meta = {
            "classes": SYMBOL_CLASSES,
            "total_samples": int(len(y)),
            "val_accuracy": round(val_acc * 100.0, 2),
            "feature_dim": int(X.shape[1]),
        }
        joblib.dump({"model": pipe, "meta": meta}, self.model_path, compress=3)
        return meta

    def predict_regions(self, regions: List[SymbolRegion]) -> Tuple[List[str], List[float]]:
        """Predicts class labels and confidence scores for an ordered list of SymbolRegions."""
        if not regions:
            return [], []
        if self.pipeline is None:
            self.load_or_train()

        feats = np.vstack([extract_symbol_features(r) for r in regions])
        probs = self.pipeline.predict_proba(feats)
        classes = list(self.pipeline.named_steps["clf"].classes_)

        labels: List[str] = []
        confs: List[float] = []

        for reg, prob_vec in zip(regions, probs):
            # Deterministic topological rules for multi-component symbols
            if reg.is_obelus_divide:
                labels.append("/")
                confs.append(0.99)
                continue

            if reg.is_two_bar_equals:
                labels.append("=")
                confs.append(0.99)
                continue

            # Unmistakable wide horizontal bar -> '-'
            if reg.aspect_ratio >= 2.35 and reg.num_holes == 0 and reg.rel_height <= 0.45:
                labels.append("-")
                confs.append(0.98)
                continue

            best_idx = int(np.argmax(prob_vec))
            pred = str(classes[best_idx])
            conf = float(prob_vec[best_idx])

            # Topological hole consistency check: '8' vs '+' / '*' or '0' vs '(' / ')'
            if reg.num_holes >= 2 and pred in {"+", "*", "3"}:
                idx8 = classes.index("8")
                if prob_vec[idx8] > 0.12:
                    pred, conf = "8", float(prob_vec[idx8])
            elif reg.num_holes == 1 and pred in {"(", ")", "1", "/"}:
                idx0 = classes.index("0")
                if prob_vec[idx0] > 0.15:
                    pred, conf = "0", float(prob_vec[idx0])

            labels.append(pred)
            confs.append(conf)

        return labels, confs
