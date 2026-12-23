---
title: Handwritten Math Expression Recognition (DIP Lab)
emoji: 📐
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
app_file: web_app.py
pinned: false
license: mit
---

# Handwritten Mathematical Expression Recognition Using Digital Image Processing

**Live Cloud Workbench Demo:** [https://huggingface.co/spaces/harisawan246/diplabproject](https://huggingface.co/spaces/harisawan246/diplabproject)  
**GitHub Repository:** [https://github.com/Harismehd/dip-lab-project](https://github.com/Harismehd/dip-lab-project)  
**University & Campus:** Bahria University, Islamabad (H-11 Campus)  
**Department & Semester:** Department of Computer Science — Fall 2026, BSCS 7th Semester (Section A)  
**Course:** CEN 444 — Digital Image Processing Lab  
**Lab Instructor:** Mr. Ihtisham Ullah  
**Student:** Haris Mehmood (`01-134232-246`)

---

## 1. Project Overview
This repository implements an end-to-end **Digital Image Processing (DIP)** pipeline in Python & OpenCV that accepts photographs, scans, or live freehand drawings of single-line handwritten mathematical expressions, restores stroke quality under uneven lighting and noise, segments individual symbol contours, classifies digits (`0–9`) and operators (`+`, `-`, `*`, `/`, `(`, `)`), performs compiler-style lexical/syntax/semantic checks, and computes the evaluated numerical result.

### Multi-Stage DIP Architecture
1. **Image Acquisition & Aspect-Preserving Resize** (`src/dip_pipeline.py` -> `resize_preserve_aspect`)
2. **Color-Space Transformation** (`grayscale` ITU-R BT.601 luminance, CIE `lab_l` perceptual lightness $L^*$, `hsv_v` Value channel)
3. **Spatial Denoising & Contrast Enhancement** (`Gaussian`, `Median`, `Bilateral` filtering + `CLAHE` / Global `Histogram Equalization`)
4. **Foreground Binarization** (`Adaptive Gaussian`, `Adaptive Mean`, `Otsu`, Fixed `Global` thresholding)
5. **Document-Level DIP Restoration** (`remove_ruled_notebook_lines` via directional `W/5×1` morphological opening + HSV dark-ink intersection protection; `estimate_and_deskew` via horizontal projection-profile variance maximization)
6. **Morphological Post-Processing & Edge Inspection** (`Opening`, `Closing`, `Open+Close`, `Erosion`, `Dilation` with `rect`/`cross`/`ellipse` structuring elements + `Canny`/`Sobel`/`Laplacian` edge maps)
7. **Topological Grouping, Valley Splitting & Multi-Line Slicing** (`src/segmentation.py` -> fuses `[dot + bar + dot] → ÷` and `[bar + bar] → =`, splits lightly touching characters via vertical projection valley cuts, clusters multi-question worksheets into rows `Q1..Qn`, and centers aspect-preserving `28x28` patches)
8. **16-Class Supervised Symbol Classifier & Solver** (`src/recognizer.py` & `src/solver.py` -> Sobel 9-bin HOG + spatial zoning + Euler hole topology supporting looped `2`, `×`, `☆`, `*`, `÷`; per-question compiler validation & evaluation)

---

## 2. Repository Structure
```text
├── config.py                     # Centralized DIP parameters for quick live-demo editing
├── app.py                        # Interactive Desktop GUI (live sliders, 6-panel stages, drawing pad)
├── main.py                       # CLI runner for single images & parameter flags
├── evaluate.py                   # Full 40-image quantitative ablation evaluator (MSE/PSNR/SSIM/IoU/F1)
├── requirements.txt              # Python package dependencies
├── src/
│   ├── dip_pipeline.py           # Stages 1-5: Resize, Color Space, Filtering, CLAHE, Threshold, Morphology
│   ├── segmentation.py           # Stage 6: Contour extraction, '=' bar merging, 28x28 normalization
│   ├── recognizer.py             # Stage 7: HOG + zoning + topology 16-class SVM+MLP recognizer
│   ├── solver.py                 # Stage 8: Lexical, syntax, semantic checks & safe AST evaluator
│   ├── metrics.py                # MSE, PSNR, SSIM, Binary Mask IoU, Dice, Symbol Precision/Recall/F1
│   ├── engine.py                 # End-to-end orchestrator with per-stage latency profiling
│   ├── visualizer.py             # 6-panel high-resolution Matplotlib stage progression saver
│   └── handwriting_synth.py      # Multi-font & vector freehand handwriting synthesis
├── dataset/
│   ├── generate_dataset.py       # Generates 40 test images across 4 lighting/noise subsets
│   ├── ground_truth.csv          # Verified expressions & expected numerical answers
│   ├── test_images/              # 40 input test images (Clean, Shadow, Noisy Pencil, Tight/Tilt)
│   └── clean_masks/              # Aligned clean binary foreground reference masks
├── models/
│   └── symbol_classifier.joblib  # Pre-trained 16-class symbol recognition model
└── results/                      # Exported CSV evaluation tables & stage-by-stage PNG figures
```

---

## 3. Quick Start & Execution Instructions

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2A: Launch Modern Web Workbench (Recommended for Live Demo & Cloud Deployment)
```bash
python web_app.py
```
- Automatically opens **`http://127.0.0.1:7860`** in your browser with the **Precision Workbench** academic UI:
  - Select any of the **40 benchmark samples**, **Upload Image**, or open the **Live Draw Pad** canvas to write math expressions freehand.
  - Tune **Color Space, Spatial Filter, Kernel Size, CLAHE Clip Limit, Threshold Method, Structuring Element, and Edge Maps** in real time (`~14 ms` response).
  - Click any stage card to zoom in for pixel-level Viva inspection, or click **Export 6-Panel PNG**.
- **Cloud Deployment (Hugging Face Spaces / Render / Railway)**: Includes a ready-to-deploy `Dockerfile` exposing port `7860`.

### Step 2B: Launch Classic Offline Desktop GUI (`tkinter`)
```bash
python app.py
```

### Step 3: Run via Command-Line Interface (Unseen Image or Live Flags)
```bash
# Run on a shadowy smartphone-style test sample (Sample #11: "(15 - 7) * 4")
python main.py --sample 11

# Run on any custom unseen image file
python main.py --image dataset/test_images/sample_23_noisy_pencil.png

# Override DIP parameters directly from terminal
python main.py --sample 11 --color-space lab_l --filter median --kernel 3 --threshold adaptive_gaussian --block-size 19
```

### Step 4: Reproduce Quantitative Benchmark & Ablation Tables
```bash
python evaluate.py
```
Outputs `results/ablation_comparison.csv`, `results/subset_breakdown.csv`, `results/per_sample_predictions.csv`, and representative 6-panel progression figures in `results/`.

---

## 5. Advanced Database Management Systems (ADBMS) Architecture
Implemented in `src/adbms_engine.py` and accessible interactively via the **`ADBMS Cluster`** button in the web workbench:

1. **Distributed DBMS — Horizontal Fragmentation & Global Query Coordinator**:
   - Physically partitions pipeline telemetry & segmented symbol relations across **3 separate SQLite shard nodes** managed by a **Global Data Dictionary (`global_catalog.db`)**, satisfying **Completeness, Disjointness, and Reconstruction ($R = F_1 \cup F_2 \cup F_3$)**:
     - **Node 1 (`node1_clean.db`)**: $\sigma_1: (\text{lines} = 1) \land (\text{PSNR} \ge 28.5\text{ dB}) \land (\bar{V} \ge 175)$
     - **Node 2 (`node2_degraded.db`)**: $\sigma_2: (\text{lines} = 1) \land (\text{PSNR} < 28.5\text{ dB} \lor \bar{V} < 175)$
     - **Node 3 (`node3_worksheet.db`)**: $\sigma_3: (\text{lines} > 1)$
   - Supports **Location Transparency**, **Fragment Elimination (Shard Pruning)** (scanning `1/3` shards when predicates isolate a single fragment), and **Parallel Multi-Node `UNION ALL` / Map-Reduce `GROUP BY`** (`ThreadPoolExecutor` across all 3 shards).
2. **4 KB Storage Block Management, WAL Journaling & B-Tree Query Optimization**:
   - Configures fixed **4096-byte (4 KB) storage blocks** (`PRAGMA page_size = 4096`) and **Write-Ahead Logging (`WAL`)** for non-blocking concurrent reads/writes, exposing live active/free block counts.
   - Benchmarks **Unindexed Full Table Scan** vs. **Composite B-Tree Index (`idx_runs_valid_psnr`)** using `EXPLAIN QUERY PLAN`.
3. **ACID Multi-Table Transactions, SQL `AFTER INSERT` Triggers & Rollback Recovery**:
   - Commits parent `expression_runs` and child `symbol_tokens` atomically (`BEGIN IMMEDIATE ... COMMIT`), firing a native SQL `AFTER INSERT` trigger (`trg_after_insert_run`) to maintain materialized per-shard KPI rollups, plus an interactive **Fault-Injected Atomic `ROLLBACK` Simulator** proving zero orphan tuples persist on constraint failure.
- **Change default kernel sizes, thresholding method, structuring element, or color space in code:** open `config.py` (`PipelineConfig` lines 16–67).
- **Inspect pixel-level filtering, CLAHE, thresholding, and morphology functions:** open `src/dip_pipeline.py` (`convert_color_space`, `apply_spatial_filter`, `apply_contrast_enhancement`, `apply_thresholding`, `apply_morphology`).
- **Inspect contour bounding-box filtering, `=` merging, and 28×28 aspect-preserving padding:** open `src/segmentation.py` (`segment_symbols`, `normalize_to_patch`).
