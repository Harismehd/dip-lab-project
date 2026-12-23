"""
web_app.py — Deployable FastAPI Web Workbench for Combined DIP + ADBMS Lab Project
Courses: Digital Image Processing Lab + Advanced Database Management Systems (ADBMS) Lab
University: Bahria University Islamabad (H-11 Campus) — BSCS 7th Semester (Section A)
Student: Haris Mehmood (01-134232-246)
"""

import base64
import json
import os
import webbrowser
from dataclasses import asdict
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
from src.adbms_engine import DistributedADBMSEngine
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
DB_DIR = os.path.join(ROOT_DIR, "database")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(SHOWCASE_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

csv_path = os.path.join(ROOT_DIR, "dataset", "ground_truth.csv")
if not os.path.exists(csv_path):
    generate_benchmark_dataset()

GT_DF = pd.read_csv(csv_path)
SHOWCASE_PRESETS = generate_dip_showcase_images(SHOWCASE_DIR)
SHOWCASE_BY_KEY = {p["key"]: p for p in SHOWCASE_PRESETS}
ENGINE: Optional[ExpressionRecognitionEngine] = None
ADBMS = DistributedADBMSEngine(DB_DIR)
_SEEDED = False


def get_engine() -> ExpressionRecognitionEngine:
    global ENGINE, _SEEDED
    if ENGINE is None:
        ENGINE = ExpressionRecognitionEngine()
    if not _SEEDED:
        _SEEDED = True
        _seed_distributed_cluster_if_empty(ENGINE)
    return ENGINE


def _seed_distributed_cluster_if_empty(eng: ExpressionRecognitionEngine) -> None:
    """Seeds all 3 horizontal shards on initial boot so distributed queries have rich data immediately."""
    overview = ADBMS.get_cluster_overview()
    if overview["total_runs_across_cluster"] > 0:
        return

    # Seed representative samples across Clean (Node 1), Shadow/Noisy (Node 2), and Multi-Line (Node 3)
    seed_ids = [1, 2, 3, 5, 7, 11, 12, 14, 15, 23, 24, 26, 33, 34]
    cfg = DEFAULT_CONFIG
    for sid in seed_ids:
        row = GT_DF[GT_DF["id"] == sid].iloc[0]
        bgr = cv2.imread(os.path.join(ROOT_DIR, "dataset", "test_images", row["filename"]))
        msk = cv2.imread(os.path.join(ROOT_DIR, "dataset", "clean_masks", row["filename"]), cv2.IMREAD_GRAYSCALE)
        res = eng.process_image(bgr, cfg=cfg, clean_reference_mask=msk)
        toks = [
            {
                "symbol": "÷" if r.is_obelus_divide else s,
                "line": r.line_index + 1,
                "confidence": round(c * 100.0, 1),
                "holes": r.num_holes,
                "aspect_ratio": round(r.aspect_ratio, 2),
            }
            for r, s, c in zip(res.regions, res.predicted_symbols, res.confidences)
        ]
        ADBMS.record_pipeline_transaction(
            source_label=f"Sample #{sid:02d} ({row['condition']})",
            color_space=cfg.color_space,
            filter_type=cfg.filter_type,
            threshold_method=cfg.threshold_method,
            morph_op=cfg.morph_operation,
            line_count=max(1, len(res.line_results)),
            recognized_expr=res.solver.cleaned_expression or res.solver.raw_expression,
            evaluated_result=res.solver.formatted_value,
            is_valid=res.solver.is_valid,
            illum_mean=res.dip.illumination_mean,
            mse=res.quality_metrics["mse"],
            psnr_db=res.quality_metrics["psnr_db"],
            ssim=res.quality_metrics["ssim"],
            latency_ms=res.total_time_ms,
            tokens_meta=toks,
        )

    # Also seed Node 3 (Multi-Line Worksheet shard) with Showcase 1
    s1_bgr = cv2.imread(os.path.join(SHOWCASE_DIR, SHOWCASE_PRESETS[0]["filename"]))
    res_ml = eng.process_image(s1_bgr, cfg=cfg)
    toks_ml = [
        {
            "symbol": "÷" if r.is_obelus_divide else s,
            "line": r.line_index + 1,
            "confidence": round(c * 100.0, 1),
            "holes": r.num_holes,
            "aspect_ratio": round(r.aspect_ratio, 2),
        }
        for r, s, c in zip(res_ml.regions, res_ml.predicted_symbols, res_ml.confidences)
    ]
    ADBMS.record_pipeline_transaction(
        source_label="Showcase #01 (Multi-Line Worksheet)",
        color_space=cfg.color_space,
        filter_type=cfg.filter_type,
        threshold_method=cfg.threshold_method,
        morph_op=cfg.morph_operation,
        line_count=max(1, len(res_ml.line_results)),
        recognized_expr=res_ml.solver.cleaned_expression or res_ml.solver.raw_expression,
        evaluated_result=res_ml.solver.formatted_value,
        is_valid=res_ml.solver.is_valid,
        illum_mean=res_ml.dip.illumination_mean,
        mse=res_ml.quality_metrics["mse"],
        psnr_db=res_ml.quality_metrics["psnr_db"],
        ssim=res_ml.quality_metrics["ssim"],
        latency_ms=res_ml.total_time_ms,
        tokens_meta=toks_ml,
    )


app = FastAPI(
    title="DIP + ADBMS Lab Workbench — Handwritten Math Recognition & Distributed Storage",
    version="2.5.0",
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
    log_to_adbms: bool = True
    params: DIPParamsPayload = DIPParamsPayload()


class DistributedQueryRequest(BaseModel):
    preset: str = "global_union_all"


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
    log_to_adbms: bool = True,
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

    line_cnt = max(1, len(lines_payload))
    expr_str = res.solver.cleaned_expression or res.solver.raw_expression or "—"
    q = res.quality_metrics

    adbms_receipt = None
    if log_to_adbms:
        tx = ADBMS.record_pipeline_transaction(
            source_label=source_note,
            color_space=cfg.color_space,
            filter_type=cfg.filter_type,
            threshold_method=cfg.threshold_method,
            morph_op=cfg.morph_operation,
            line_count=line_cnt,
            recognized_expr=expr_str,
            evaluated_result=res.solver.formatted_value,
            is_valid=res.solver.is_valid,
            illum_mean=res.dip.illumination_mean,
            mse=q["mse"],
            psnr_db=q["psnr_db"],
            ssim=q["ssim"],
            latency_ms=res.total_time_ms,
            tokens_meta=patches_payload,
        )
        adbms_receipt = asdict(tx)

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

    return {
        "source_note": source_note,
        "gt_expression": gt_expr,
        "gt_answer": gt_ans,
        "recognized_expression": expr_str,
        "raw_tokens": res.predicted_symbols,
        "evaluated_result": res.solver.formatted_value,
        "is_valid": res.solver.is_valid,
        "status_message": res.solver.status_message,
        "line_count": line_cnt,
        "lines": lines_payload,
        "symbol_count": len(res.regions),
        "illumination_mean": round(res.dip.illumination_mean, 1),
        "threshold_info": res.dip.threshold_info,
        "total_time_ms": round(res.total_time_ms, 2),
        "adbms_tx": adbms_receipt,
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
                "subtitle": f"{len(res.regions)} symbols across {line_cnt} row(s)",
                "image": _encode_png_b64(res.segmented_overlay_bgr),
            },
        },
        "patches": patches_payload,
    }


def _build_adbms_full_state() -> Dict[str, Any]:
    get_engine()
    overview = ADBMS.get_cluster_overview()
    optimizer = ADBMS.compare_index_vs_fullscan()
    overview["optimizer_benchmark"] = optimizer
    return overview


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = os.path.join(STATIC_DIR, "index.html")
    with open(html_file, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/samples")
def list_samples() -> JSONResponse:
    get_engine()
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
        _serialize_result(
            res, cfg, req.params.show_edges, note,
            log_to_adbms=req.log_to_adbms, gt_expr=gt_expr, gt_ans=gt_ans
        )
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


@app.get("/api/adbms/overview")
def adbms_overview() -> JSONResponse:
    return JSONResponse(_build_adbms_full_state())


@app.post("/api/adbms/query")
def adbms_query(req: DistributedQueryRequest) -> JSONResponse:
    get_engine()
    return JSONResponse(ADBMS.execute_distributed_query(req.preset))


@app.post("/api/adbms/rollback")
def adbms_rollback() -> JSONResponse:
    get_engine()
    res = ADBMS.simulate_atomic_rollback()
    res["updated_overview"] = _build_adbms_full_state()
    return JSONResponse(res)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    is_hf_space = bool(os.environ.get("SPACE_ID"))

    if is_hf_space:
        import html as html_lib
        import threading
        import time as time_mod
        import gradio as gr  # type: ignore
        import spaces  # type: ignore
        from starlette.routing import Mount

        @spaces.GPU
        def _zerogpu_ping() -> str:
            return "DIP + ADBMS Workbench Ready"

        def _gr_samples() -> str:
            get_engine()
            items = [
                {
                    "id": int(r["id"]),
                    "filename": str(r["filename"]),
                    "subset": str(r["subset"]),
                    "condition": str(r["condition"]),
                    "expression": str(r["expression"]),
                    "expected_value": str(r["expected_value"]),
                    "label": f"#{int(r['id']):02d} [{r['condition']}]  {r['expression']}  (Ans: {r['expected_value']})",
                }
                for _, r in GT_DF.iterrows()
            ]
            return json.dumps({
                "showcases": SHOWCASE_PRESETS,
                "samples": items,
                "defaults": DIPParamsPayload().model_dump(),
            })

        def _gr_process(req_json: str) -> str:
            req = ProcessRequest(**json.loads(req_json))
            cfg = _to_cfg(req.params)
            bgr, ref_mask, note, gt_expr, gt_ans = _load_input_source(req)
            res = get_engine().process_image(bgr, cfg=cfg, clean_reference_mask=ref_mask)
            return json.dumps(
                _serialize_result(
                    res, cfg, req.params.show_edges, note,
                    log_to_adbms=req.log_to_adbms, gt_expr=gt_expr, gt_ans=gt_ans
                )
            )

        def _gr_export(req_json: str) -> str:
            req = ProcessRequest(**json.loads(req_json))
            cfg = _to_cfg(req.params)
            bgr, ref_mask, note, gt_expr, gt_ans = _load_input_source(req)
            title_note = f"{note} — GT: {gt_expr} = {gt_ans}" if gt_ans else note
            res = get_engine().process_image(bgr, cfg=cfg, clean_reference_mask=ref_mask)
            out_file = os.path.join(RESULTS_DIR, "workbench_exported_6panel.png")
            save_stage_progression_figure(res, cfg, out_file, title_prefix=title_note)
            with open(out_file, "rb") as f:
                b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
            return json.dumps({"png_base64": b64})

        def _gr_adbms_overview() -> str:
            return json.dumps(_build_adbms_full_state())

        def _gr_adbms_query(preset_str: str) -> str:
            get_engine()
            return json.dumps(ADBMS.execute_distributed_query(preset_str))

        def _gr_adbms_rollback() -> str:
            get_engine()
            res = ADBMS.simulate_atomic_rollback()
            res["updated_overview"] = _build_adbms_full_state()
            return json.dumps(res)

        with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
            raw_html = f.read().replace("<head>", '<head><base href="/wb/">', 1)
        escaped_srcdoc = html_lib.escape(raw_html, quote=True)

        fullbleed_css = """
        footer, .built-with { display: none !important; }
        .gradio-container, .main, .wrap, .contain { max-width: 100vw !important; width: 100vw !important; padding: 0 !important; margin: 0 !important; }
        #wb-frame-wrap { position: fixed !important; inset: 0 !important; width: 100vw !important; height: 100vh !important; z-index: 2147483647 !important; background: #f8fafc !important; }
        """

        with gr.Blocks(title="CEN 444 DIP + ADBMS Workbench") as demo:
            gr.HTML(
                f"<style>{fullbleed_css}</style>"
                f'<div id="wb-frame-wrap"><iframe srcdoc="{escaped_srcdoc}" allow="camera; clipboard-write" '
                'style="width:100%; height:100%; border:none; margin:0; padding:0; display:block; background:#f8fafc;"></iframe></div>'
            )
            with gr.Row(visible=False):
                _t_in = gr.Textbox()
                _t_out = gr.Textbox()
                gr.Button("Ping").click(fn=_zerogpu_ping, outputs=_t_out, api_name="ping")
                gr.Button("Samples").click(fn=_gr_samples, outputs=_t_out, api_name="samples")
                gr.Button("Process").click(fn=_gr_process, inputs=_t_in, outputs=_t_out, api_name="process")
                gr.Button("Export").click(fn=_gr_export, inputs=_t_in, outputs=_t_out, api_name="export_png")
                gr.Button("DbOverview").click(fn=_gr_adbms_overview, outputs=_t_out, api_name="adbms_overview")
                gr.Button("DbQuery").click(fn=_gr_adbms_query, inputs=_t_in, outputs=_t_out, api_name="adbms_query")
                gr.Button("DbRollback").click(fn=_gr_adbms_rollback, outputs=_t_out, api_name="adbms_rollback")

        def _bg_mount_routes() -> None:
            for _ in range(150):
                srv = getattr(demo, "server_app", None) or getattr(demo, "app", None)
                if srv is not None and hasattr(srv, "router"):
                    srv.router.routes.insert(0, Mount("/wb", app=app))
                    return
                time_mod.sleep(0.1)

        threading.Thread(target=_bg_mount_routes, daemon=True).start()
        demo.launch(server_name="0.0.0.0", server_port=port)
    else:
        import uvicorn
        if os.environ.get("NO_BROWSER") != "1":
            Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
        print(f"\n[DIP + ADBMS Workbench Ready] Listening on http://127.0.0.1:{port}\n")
        uvicorn.run(app, host="0.0.0.0", port=port)
