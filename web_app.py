"""
web_app.py — Deployable FastAPI Web Workbench for CEN 444 DIP Lab Project
Course: CEN 444 (Digital Image Processing Lab) — Bahria University Islamabad (H-11)
Student: Haris Mehmood (01-134232-246) | BSCS-7A

Supports:
  - 40 Benchmark Test Samples + 4 Interactive DIP Showcase Scenarios
    (Multi-Line Worksheet, Ruled Register Paper, 12-deg Skewed Photo, Obelus ÷ & Touching Digits)
  - Image Upload, Live Multi-Line Freehand Canvas, and Browser Webcam Snapshot
  - Live Gray-Level Intensity Histograms (Raw vs. CLAHE + Otsu Cut T*) & Horizontal Row Projections
"""

import base64
import os
import webbrowser
from threading import Timer
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import DEFAULT_CONFIG, PipelineConfig
from dataset.generate_dataset import generate_benchmark_dataset
from src.engine import ExpressionRecognitionEngine, PipelineRunResult
from src.handwriting_synth import generate_dip_showcase_images
from src.visualizer import save_stage_progression_figure

# Register ZeroGPU hook when running on Hugging Face ZeroGPU Spaces
try:
    import spaces  # type: ignore

    @spaces.GPU
    def _hf_zerogpu_ready() -> str:
        return "ready"
except Exception:
    pass


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT_DIR, "static")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
SHOWCASE_DIR = os.path.join(ROOT_DIR, "dataset", "showcase")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(SHOWCASE_DIR, exist_ok=True)

csv_path = os.path.join(ROOT_DIR, "dataset", "ground_truth.csv")
if not os.path.exists(csv_path):
    generate_benchmark_dataset()

GT_DF = pd.read_csv(csv_path)
SHOWCASE_PRESETS = generate_dip_showcase_images(SHOWCASE_DIR)
SHOWCASE_BY_KEY = {p["key"]: p for p in SHOWCASE_PRESETS}
ENGINE: Optional[ExpressionRecognitionEngine] = None


def get_engine() -> ExpressionRecognitionEngine:
    global ENGINE
    if ENGINE is None:
        ENGINE = ExpressionRecognitionEngine()
    return ENGINE


app = FastAPI(
    title="CEN 444 DIP Lab — Handwritten Mathematical Expression Recognition",
    version="2.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class DIPParamsPayload(BaseModel):
    color_space: str = DEFAULT_CONFIG.color_space
    filter_type: str = DEFAULT_CONFIG.filter_type
    filter_kernel_size: int = DEFAULT_CONFIG.filter_kernel_size
    contrast_method: str = DEFAULT_CONFIG.contrast_method
    clahe_clip_limit: float = DEFAULT_CONFIG.clahe_clip_limit
    threshold_method: str = DEFAULT_CONFIG.threshold_method
    global_threshold_val: int = DEFAULT_CONFIG.global_threshold_val
    adaptive_block_size: int = DEFAULT_CONFIG.adaptive_block_size
    adaptive_c: int = DEFAULT_CONFIG.adaptive_c
    morph_operation: str = DEFAULT_CONFIG.morph_operation
    morph_kernel_shape: str = DEFAULT_CONFIG.morph_kernel_shape
    morph_kernel_size: int = DEFAULT_CONFIG.close_kernel_size
    edge_method: str = DEFAULT_CONFIG.edge_method
    show_edges: bool = False
    auto_deskew: bool = False
    remove_ruled_lines: bool = False
    split_touching: bool = True
    multiline_mode: bool = True


class ProcessRequest(BaseModel):
    source_type: str = "sample"          # "sample" | "showcase" | "base64"
    sample_id: int = 11
    showcase_key: str = "showcase_01"
    image_base64: Optional[str] = None
    source_label: str = ""
    params: DIPParamsPayload = DIPParamsPayload()


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode PNG buffer.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_b64_image(data_uri: str) -> np.ndarray:
    raw = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    img_bytes = base64.b64decode(raw)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image bytes.")
    return bgr


def _to_cfg(p: DIPParamsPayload) -> PipelineConfig:
    k = max(1, int(p.morph_kernel_size))
    return PipelineConfig(
        color_space=p.color_space,
        filter_type=p.filter_type,
        filter_kernel_size=int(p.filter_kernel_size),
        contrast_method=p.contrast_method,
        clahe_clip_limit=float(p.clahe_clip_limit),
        threshold_method=p.threshold_method,
        global_threshold_val=int(p.global_threshold_val),
        adaptive_block_size=int(p.adaptive_block_size),
        adaptive_c=int(p.adaptive_c),
        morph_operation=p.morph_operation,
        morph_kernel_shape=p.morph_kernel_shape,
        open_kernel_size=k,
        close_kernel_size=k,
        edge_method=p.edge_method,
        auto_deskew=bool(p.auto_deskew),
        remove_ruled_lines=bool(p.remove_ruled_lines),
        split_touching=bool(p.split_touching),
        multiline_mode=bool(p.multiline_mode),
    )


def _load_input_source(req: ProcessRequest):
    ref_mask = None
    gt_expr = None
    gt_ans = None

    if req.source_type == "base64" and req.image_base64:
        try:
            bgr = _decode_b64_image(req.image_base64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        note = req.source_label or "Custom / Live Input"
    elif req.source_type == "showcase":
        preset = SHOWCASE_BY_KEY.get(req.showcase_key, SHOWCASE_PRESETS[0])
        bgr = cv2.imread(os.path.join(SHOWCASE_DIR, preset["filename"]))
        note = preset["label"]
    else:
        sid = max(1, min(len(GT_DF), int(req.sample_id)))
        row = GT_DF[GT_DF["id"] == sid].iloc[0]
        img_path = os.path.join(ROOT_DIR, "dataset", "test_images", row["filename"])
        msk_path = os.path.join(ROOT_DIR, "dataset", "clean_masks", row["filename"])
        bgr = cv2.imread(img_path)
        if os.path.exists(msk_path):
            ref_mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        gt_expr = str(row["expression"])
        gt_ans = str(row["expected_value"])
        note = f"Sample #{sid:02d} — {row['subset']}"
    return bgr, ref_mask, note, gt_expr, gt_ans


def _serialize_result(
    res: PipelineRunResult,
    cfg: PipelineConfig,
    show_edges: bool,
    source_note: str,
    gt_expr: Optional[str] = None,
    gt_ans: Optional[str] = None,
) -> Dict[str, Any]:
    patches_payload: List[Dict[str, Any]] = []
    for idx, (reg, sym, conf) in enumerate(zip(res.regions, res.predicted_symbols, res.confidences)):
        p_u8 = np.clip(reg.patch_28x28 * 255.0, 0, 255).astype(np.uint8)
        big = cv2.resize(p_u8, (56, 56), interpolation=cv2.INTER_NEAREST)
        disp_sym = "÷" if reg.is_obelus_divide else sym
        patches_payload.append({
            "index": idx + 1,
            "symbol": disp_sym,
            "line": reg.line_index + 1,
            "confidence": round(conf * 100.0, 1),
            "holes": reg.num_holes,
            "aspect_ratio": round(reg.aspect_ratio, 2),
            "image": _encode_png_b64(big),
        })

    lines_payload = [
        {
            "line_number": le.line_number,
            "expression": le.display_expression,
            "result": le.solver.formatted_value,
            "is_valid": le.solver.is_valid,
            "status": le.solver.status_message,
        }
        for le in res.line_results
    ]

    stage_d_img = res.dip.edge_map if show_edges else res.dip.binary_clean
    extra_tags = []
    if res.dip.ruled_lines_removed_px > 0:
        extra_tags.append("Lines Subtracted")
    if abs(res.dip.deskew_angle_deg) > 0.1:
        extra_tags.append(f"Deskew {res.dip.deskew_angle_deg:+.1f}°")
    tag_suffix = (" • " + ", ".join(extra_tags)) if extra_tags else ""

    stage_d_title = (
        f"Edge Map ({cfg.edge_method.upper()})"
        if show_edges
        else f"{cfg.morph_operation} ({cfg.morph_kernel_shape} {cfg.close_kernel_size}x{cfg.close_kernel_size}){tag_suffix}"
    )

    q = res.quality_metrics
    return {
        "source_note": source_note,
        "gt_expression": gt_expr,
        "gt_answer": gt_ans,
        "recognized_expression": res.solver.cleaned_expression or res.solver.raw_expression or "—",
        "raw_tokens": res.predicted_symbols,
        "evaluated_result": res.solver.formatted_value,
        "is_valid": res.solver.is_valid,
        "status_message": res.solver.status_message,
        "line_count": max(1, len(lines_payload)),
        "lines": lines_payload,
        "symbol_count": len(res.regions),
        "illumination_mean": round(res.dip.illumination_mean, 1),
        "threshold_info": res.dip.threshold_info,
        "total_time_ms": round(res.total_time_ms, 2),
        "diagnostics": {
            "otsu_threshold": round(res.dip.otsu_threshold_val, 1),
            "deskew_angle_deg": res.dip.deskew_angle_deg,
            "ruled_lines_removed_px": res.dip.ruled_lines_removed_px,
            "hist_raw_64": res.dip.hist_raw_64,
            "hist_enhanced_64": res.dip.hist_enhanced_64,
            "horiz_projection": res.dip.horiz_projection,
        },
        "metrics": {
            "mse": round(q["mse"], 2),
            "psnr_db": round(q["psnr_db"], 2),
            "ssim": round(q["ssim"], 4),
            "iou": round(q["iou"], 4) if "iou" in q else None,
            "dice": round(q["dice"], 4) if "dice" in q else None,
        },
        "stages": {
            "a_raw": {
                "title": f"Raw Input ({res.dip.original_bgr.shape[1]}x{res.dip.original_bgr.shape[0]})",
                "subtitle": f"Mean V = {res.dip.illumination_mean:.0f}",
                "image": _encode_png_b64(res.dip.original_bgr),
            },
            "b_enhanced": {
                "title": f"{cfg.color_space.upper()} + {cfg.filter_type.title()} ({cfg.filter_kernel_size}x{cfg.filter_kernel_size})",
                "subtitle": f"Contrast: {cfg.contrast_method.upper()}",
                "image": _encode_png_b64(res.dip.enhanced),
            },
            "c_binary": {
                "title": "Foreground Binarization",
                "subtitle": res.dip.threshold_info,
                "image": _encode_png_b64(res.dip.binary_raw),
            },
            "d_morph": {
                "title": "Morphological & Document Cleanup" if not show_edges else "Gradient / Edge Detection",
                "subtitle": stage_d_title,
                "image": _encode_png_b64(stage_d_img),
            },
            "e_contours": {
                "title": "Contour & Row Localization",
                "subtitle": f"{len(res.regions)} symbols across {max(1, len(lines_payload))} row(s)",
                "image": _encode_png_b64(res.segmented_overlay_bgr),
            },
        },
        "patches": patches_payload,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = os.path.join(STATIC_DIR, "index.html")
    with open(html_file, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/samples")
def list_samples() -> JSONResponse:
    items = []
    for _, r in GT_DF.iterrows():
        items.append({
            "id": int(r["id"]),
            "filename": str(r["filename"]),
            "subset": str(r["subset"]),
            "condition": str(r["condition"]),
            "expression": str(r["expression"]),
            "expected_value": str(r["expected_value"]),
            "label": f"#{int(r['id']):02d} [{r['condition']}]  {r['expression']}  (Ans: {r['expected_value']})",
        })
    return JSONResponse({
        "showcases": SHOWCASE_PRESETS,
        "samples": items,
        "defaults": DIPParamsPayload().model_dump(),
    })


@app.post("/api/process")
def process_pipeline(req: ProcessRequest) -> JSONResponse:
    cfg = _to_cfg(req.params)
    bgr, ref_mask, note, gt_expr, gt_ans = _load_input_source(req)
    res = get_engine().process_image(bgr, cfg=cfg, clean_reference_mask=ref_mask)
    return JSONResponse(
        _serialize_result(res, cfg, req.params.show_edges, note, gt_expr=gt_expr, gt_ans=gt_ans)
    )


@app.post("/api/export")
def export_report_figure(req: ProcessRequest) -> FileResponse:
    cfg = _to_cfg(req.params)
    bgr, ref_mask, note, gt_expr, gt_ans = _load_input_source(req)
    title_note = f"{note} — GT: {gt_expr} = {gt_ans}" if gt_ans else note
    res = get_engine().process_image(bgr, cfg=cfg, clean_reference_mask=ref_mask)
    out_file = os.path.join(RESULTS_DIR, "workbench_exported_6panel.png")
    save_stage_progression_figure(res, cfg, out_file, title_prefix=title_note)
    return FileResponse(out_file, media_type="image/png", filename="dip_6panel_progression.png")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    is_hf_space = bool(os.environ.get("SPACE_ID"))

    if is_hf_space:
        # On Hugging Face ZeroGPU (Gradio 6), keep the ZeroGPU event hidden and render
        # our full-viewport Stitch Precision Workbench directly via /workbench iframe!
        import gradio as gr  # type: ignore
        import spaces  # type: ignore

        @spaces.GPU
        def _zerogpu_ping() -> str:
            return "CEN 444 DIP Workbench Ready"

        fullbleed_css = """
        footer { display: none !important; }
        .gradio-container { max-width: 100% !important; padding: 0 !important; margin: 0 !important; overflow: hidden !important; }
        html, body { margin: 0 !important; padding: 0 !important; overflow: hidden !important; background: #f8fafc !important; }
        """

        with gr.Blocks(title="CEN 444 DIP Workbench", css=fullbleed_css) as demo:
            gr.HTML(
                '<iframe src="/workbench" allow="camera; clipboard-write" '
                'style="position:fixed; top:0; left:0; width:100vw; height:100vh; border:none; margin:0; padding:0; z-index:999999; background:#f8fafc;"></iframe>'
            )
            _out = gr.Textbox(visible=False)
            gr.Button("Ping", visible=False).click(fn=_zerogpu_ping, outputs=_out)

        _, _, _ = demo.launch(
            server_name="0.0.0.0",
            server_port=port,
            prevent_thread_lock=True,
        )

        # Register FastAPI endpoints on Gradio's underlying FastAPI app (demo.app / demo.server_app)
        for target_app in {getattr(demo, "app", None), getattr(demo, "server_app", None)}:
            if target_app is not None:
                target_app.add_api_route("/workbench", index, methods=["GET"], response_class=HTMLResponse)
                target_app.add_api_route("/api/samples", list_samples, methods=["GET"])
                target_app.add_api_route("/api/process", process_pipeline, methods=["POST"])
                target_app.add_api_route("/api/export", export_report_figure, methods=["POST"])

        demo.block_thread()
    else:
        import uvicorn
        if os.environ.get("NO_BROWSER") != "1":
            Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
        print(f"\n[Workbench Ready] Listening on http://127.0.0.1:{port}\n")
        uvicorn.run(app, host="0.0.0.0", port=port)
