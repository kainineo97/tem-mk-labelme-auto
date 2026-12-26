---
name: tem-mk-labelme-auto
description: >-
  End-to-end human-in-the-loop TEM organelle QC screening, pre-annotation, multimodal
  literature triage, zero-GUI HTML/PDF audit reporting (with chat-driven JSON editing
  and optional LabelMe 6.1 review), and calibrated physical morphometrics for
  megakaryocytes (MK). Supports magnification-stratified annotation (5k Cyto/Nu/DMS
  and 15k+ Mito/aGr/dGr/V/MVB/Ly/DMS/ER/GA/Gly), remote GPU SAM2.1 + DINOv2-ViT-B/14
  training/inference, dual-panel VLM audit cards, GraphPad Prism tables, and
  print/PDF-ready Microsoft YaHei + Arial plain-Chinese HTML review reports.
---

# TEM Megakaryocyte Auto-Annotation & HTML/PDF Audit Workflow (`tem-mk-labelme-auto`)

Use this skill whenever the user wants to screen TEM image quality, pre-annotate, benchmark, visually audit via HTML/PDF (without having to open `labelme`), apply conversational review adjustments, or quantify megakaryocyte (MK) transmission electron microscopy (TEM) images (e.g., Hitachi HT7800 16-bit `.tif` + `.txt` sidecars).

## Core Principles & Hard Guardrails

1. **Always screen image quality before annotation (`00_qc_screen_tem.py`)**: Run objective TEM QC (SHA256 deduplication across subdirectories, dynamic range/exposure, focus/sharpness, tissue coverage, dark artifact blocks) + visual contact-sheet audit BEFORE running GPU inference. Exclude duplicates, severe out-of-focus fields, nucleus-only high-mag views, and apoptotic/lysed/ruptured necrotic cells, recording every exclusion with thumbnail evidence in `qc_audit.csv/json`.
2. **Deliver into a dedicated subfolder under the raw data directory — never inside the Skill repository**: Keep raw `.tif`, `.txt`, and existing manual `.json` files completely untouched, and place all batch deliverables (`labelme_json/`, `report/`, `qc/`, `vlm_cards/`) inside `<RAW_TEM_DIR>/AI_annotation_delivery/` (with relative `imagePath` inside `labelme_json/` pointing back to the untouched `.tif` files so `labelme` opens them in place without duplicating gigabytes of TIFFs). Put ephemeral downsampled staging PNGs only in `%TEMP%` (or server scratch) and clean up after sync so the Skill/code repository (`LABEL auto`) stays 100% free of data or deliverables.
3. **Always honor 16-bit dynamic range and exclude the microscope info bar**: Normalize 16-bit TIFFs strictly on the active imaging area (`y < active_height`, default `3840` on `5120×4005` HT7800 images) using `0.5–99.5%` percentile stretch, and map output polygons back to original `(5120, 4005)` coordinates so every `.json` remains 100% compatible with `labelme 6.1`.
4. **Never hallucinate pixel-accurate polygons with a pure VLM**: Obtain mask boundaries from `SAM2.1` + `DINOv2-ViT-B/14` + physical descriptors; reserve multimodal VLM inspection strictly for **QC visual screening** and **semantic triage / literature-grounded differential diagnosis** on dual-panel review cards (`vlm_cards/`).
5. **Scientific honesty on 2D ultrastructure**:
   - Split demarcation membrane system into `DMS` (high-confidence labyrinthine smooth membrane domain) vs `DMS_candidate` (putative domain; mandatory when a single 2D 5,000× slice cannot prove 3D plasma-membrane continuity).
   - Split secretory granules into `aGr` (α-granules) vs `dGr` (δ-dense granules) on high-mag predictions (`≥ 10,000×`), while mapping `aGr/dGr -> Gr` and `DMS_candidate -> DMS` when benchmarking against historical `Gr`/`DMS` ground truth.
   - Exclude partially annotated images (`< 10` shapes on high-mag) from cross-validation and negative background sampling.
6. **Zero-GUI plain-Chinese HTML/PDF report first, LabelMe optional**: Deliver every annotated batch as a concise, self-contained **Microsoft YaHei + Arial**, zero-middle-dot Chinese HTML audit report with plain-Chinese notes (NEVER expose raw `ai|conf=...` or internal JSON keys in report tables/chips), `@media print` pagination, `--export-pdf` headless Edge/Chrome PDF export, QC exclusion gallery, group comparison plots, concise priority-only triage table, and 1-based `#1, #2, ...` numbered overlays matching the `.json` shape order. Apply user adjustments conversationally via `07_apply_review_edits.py` without requiring `labelme` GUI; retain `05_launch_labelme.py` only when fine vertex-level polygon redrawing is requested.
7. **Privacy before GitHub push**: Never commit raw `.tif`, `.sdf`, `.zip`, `work/`, `models/`, or unpublished `.json` files. Verify `.gitignore` and `git status` before every push.

## Reference Guides (Read On Demand)

- MK organelle & DMS differential diagnosis criteria (Eckly/Schulze/Heijnen): [references/mk_ultrastructure_guide.md](references/mk_ultrastructure_guide.md)
- HTML / PDF report writing, typography (Microsoft YaHei + Arial), and plain-Chinese QA rules: [references/html_report_standards.md](references/html_report_standards.md)
- LabelMe 6.1 JSON schema, color palette, and confidence conventions: [references/labelme_conventions.md](references/labelme_conventions.md)
- Domain profile & physical scale table: [profiles/mk_tem.yaml](profiles/mk_tem.yaml)

## Standard 7-Stage SOP

### Stage 0 — Pre-Annotation Image QC & Exclusion Log (`scripts/00_qc_screen_tem.py`)

Screen all candidate `.tif` files, detect cross-directory SHA256 duplicates, compute objective focus/contrast/tissue/artifact metrics, render 5×4 contact sheets (`qc_sheets/`), visually audit flagged and sampled sheets, and lock final decisions via `--decisions-json`:

```bash
python -B scripts/00_qc_screen_tem.py \
  --input-dir "<RAW_TEM_DIR>" \
  --output-dir "%TEMP%/tem_qc_<BATCH_NAME>" \
  --only-unannotated \
  --decisions-json "%TEMP%/tem_qc_<BATCH_NAME>/qc_decisions.json"
```

Outputs `qc_audit.csv`, `qc_audit.json`, `qc_summary.md`, `qc_thumbs/`, and `qc_include_list.txt` (containing only `PASS` and `PASS_WITH_CAVEAT` images), which are archived into `<RAW_TEM_DIR>/AI_annotation_delivery/qc/` upon delivery.

### Stage 1 — Ingest & Calibration (`scripts/01_ingest_tem.py`)

Stage only QC-approved images using `--include-list` (with Hitachi HT7800 `.txt` sidecar parsing + filename-regex fallback) into ephemeral `%TEMP%` `2560×1920` normalized 8-bit PNGs (cleaned up after GPU sync):

```bash
python -B scripts/01_ingest_tem.py \
  --input-dir "<RAW_TEM_DIR>" \
  --output-dir "%TEMP%/tem_staging_<BATCH_NAME>" \
  --include-list "%TEMP%/tem_qc_<BATCH_NAME>/qc_include_list.txt" \
  --downsample 2
```

### Stage 2 — Train & Cross-Validate Benchmark Models (Remote GPU Preferred)

Sync `profiles/`, `scripts/`, and `%TEMP%/tem_staging_<BENCH_BATCH>` to your Linux GPU host (e.g., `<gpu-host>:/path/to/tem-mk-labelme-auto/`) via `tar + scp` (never pipe binary `tar` through Windows PowerShell text pipes). Run inside the CUDA environment from the project directory (never from the parent directory of a `sam2` git checkout):

- **Low-mag (`5.0k`, `Cyto` / `Nu` / `DMS` / `DMS_candidate`) — 5-fold image-level CV**:
  ```bash
  python -B scripts/02_train_eval_lowmag.py \
    --data-dir data/<BENCH_BATCH> \
    --output-dir outputs/bench_lowmag \
    --model-out models/lowmag_model.joblib \
    --sam2-ckpt models/sam2.1_hiera_base_plus.pt \
    --folds 5
  ```
- **High-mag (`15.0k+`, instances `Mito`/`Gr`/`V`/`MVB`/`Ly` + domains `ER`/`GA`/`Gly`/`DMS_candidate`) — image-level LOOCV**:
  ```bash
  python -B scripts/03_train_eval_highmag.py \
    --data-dir data/<BENCH_BATCH> \
    --output-dir outputs/bench_highmag \
    --model-out models/highmag_model.joblib \
    --sam2-ckpt models/sam2.1_hiera_base_plus.pt \
    --folds 11
  ```

Inspect `lowmag_cv_summary.md`, `highmag_cv_summary.md`, and `oof_overlays/` before trusting predictions on new batches.

### Stage 3 — Batch Pre-Annotation (`scripts/04_predict_batch.py`)

Run inference on newly staged batches (`--split-granules` splits `Gr` into `aGr`/`dGr` using calibrated core density & halo contrast):

```bash
python -B scripts/04_predict_batch.py \
  --staged-dir data/<NEW_BATCH> \
  --output-dir outputs/<NEW_BATCH> \
  --lowmag-model models/lowmag_model.joblib \
  --highmag-model models/highmag_model.joblib \
  --sam2-ckpt models/sam2.1_hiera_base_plus.pt \
  --split-granules
```

All exported polygons are automatically rescaled to original `5120×4005` coordinates with `"imageData": null` and relative `"imagePath": "<orig>.tif"`.

### Stage 4 — Multimodal VLM Literature Triage (Hard Cases)

Inspect `outputs/<NEW_BATCH>/overlays/` and every dual-panel card in `outputs/<NEW_BATCH>/vlm_cards/` (`vlm_triage_manifest.json`), focusing on `DMS`, `DMS_candidate`, `MVB`, `Ly`, `GA`, `ER`, and borderline `aGr`/`dGr`:
- Verify against [references/mk_ultrastructure_guide.md](references/mk_ultrastructure_guide.md).
- Update misclassified labels, set `flags.needs_review` and `flags.vlm_audited = true`, and append concise Chinese morphological rationale (`|vlm=...`) to `description`.

### Stage 5 — Zero-GUI HTML/PDF Audit Report & Morphometrics (`scripts/06_quantify_report.py`)

Follow every rule in [references/html_report_standards.md](references/html_report_standards.md):
- **Typography**: **Microsoft YaHei (`微软雅黑`)** for Chinese + curly quotes and **Arial** for English, digits, units, SVG charts, and pure CSS `.eq-display` formulas; **zero middle-dot connectors (`·`)**.
- **Plain Chinese ("说人话")**: Translate all labels, QC exclusion reasons, and review rationales into concise plain Chinese (`#1 α颗粒（aGr） 190 nm`); **strictly forbid** leaking raw `ai|conf=...`, `shape_index=...`, `source_path=...`, `duplicate_of_...`, or raw VLM manifest dumps into the HTML/PDF.
- **Concise layout**: Keep Section 04 focused strictly on high-priority items (`DMS`/`DMS_candidate`, VLM/human-audited objects, `Ly`, `GA`, boundary anomalies, top 12 `MVB`, and at most 18 prioritized dual-panel cards — full per-object rows stay in Excel `Per_Object`). Render Section 05 per-image objects as compact single-line colored chips matching the 1-based `#1, #2, ...` overlay numbers, with `white-space: nowrap` on numeric/ID table columns.
- **Self-contained & PDF-ready**: Embed compressed JPEG base64 visuals (`--thumb-width 680` to `760`), render Arial vector group comparison charts (two-sided Mann-Whitney U for 2 groups, Kruskal-Wallis omnibus test for 3+ groups), include an interactive filter bar +「打印 / 导出 PDF」button + `@media print` A4 pagination, and export `review_report.pdf` via `--export-pdf` (headless Edge/Chrome).

```bash
python -B scripts/06_quantify_report.py \
  --input-dir "<RAW_TEM_DIR>/AI_annotation_delivery/labelme_json" \
  --images-root "<RAW_TEM_DIR>" \
  --qc-audit "<RAW_TEM_DIR>/AI_annotation_delivery/qc/qc_audit.json" \
  --vlm-cards-dir "<RAW_TEM_DIR>/AI_annotation_delivery/vlm_cards" \
  --output-dir "<RAW_TEM_DIR>/AI_annotation_delivery/report" \
  --title "<Batch Review & Morphometrics Report>" \
  --thumb-width 760 \
  --export-pdf
```

Before delivery, run a static check confirming **0 leaked machine tokens and 0 middle dots**, confirm `Microsoft YaHei` + `Arial` declarations, and visually inspect headless Chrome/Edge screenshots of Section 04 (focus table) and Section 05 (gallery chips).

### Stage 6 — Conversational Review Edits (Zero-LabelMe) or Optional `labelme` Launch

Apply user-requested deletions, relabels, confirmations, or image exclusions directly to `<RAW_TEM_DIR>/AI_annotation_delivery/labelme_json` and `qc_decisions.json` without opening `labelme`, then re-run Stage 5:

```bash
python -B scripts/07_apply_review_edits.py \
  --json-dir "<RAW_TEM_DIR>/AI_annotation_delivery/labelme_json" \
  --edits-json "%TEMP%/edits.json" \
  --qc-decisions "<RAW_TEM_DIR>/AI_annotation_delivery/qc/qc_decisions.json"
```

If fine manual polygon vertex redrawing is needed on specific frames, optionally launch local `labelme` directly on `<RAW_TEM_DIR>/AI_annotation_delivery/labelme_json/<GROUP>` (relative `imagePath` opens the untouched raw `.tif` in place):

```bash
python -B scripts/05_launch_labelme.py \
  --target-dir "<RAW_TEM_DIR>/AI_annotation_delivery/labelme_json/<GROUP>" \
  --work-config-dir "%TEMP%/tem_labelme_cfg"
```
