# LabelMe 6.1 Conventions & Schema Specification

## 1. JSON Format (`labelme 6.1.1`)

All generated annotations follow standard `labelme` JSON format without embedding base64 image blobs:

```json
{
  "version": "6.1.1",
  "flags": {},
  "shapes": [
    {
      "label": "aGr",
      "points": [[1240.5, 812.0], [1310.2, 825.4], "..."],
      "group_id": null,
      "description": "ai|conf=0.82|d=212.8nm|gr_conf=0.82|subtype_conf=0.82|note=uniform granule",
      "shape_type": "polygon",
      "mask": null,
      "flags": {
        "ai_generated": true,
        "needs_review": false
      }
    }
  ],
  "imagePath": "KP457-2_x15.0k_0293.tif",
  "imageData": null,
  "imageHeight": 4005,
  "imageWidth": 5120,
  "tem_metadata": {
    "pixel_size_nm": 0.9933,
    "magnification": 15000.0,
    "active_height": 3840,
    "group": "KP457-2",
    "scale_source": "sidecar",
    "downsample": 2
  }
}
```

### Delivery Path & Coordinate Guarantees
- Always deliver batch outputs into `<RAW_TEM_DIR>/AI_annotation_delivery/` (`labelme_json/`, `report/`, `qc/`, `vlm_cards/`) — **never** inside the Skill/code repository (`LABEL auto`).
- Inside `labelme_json/<GROUP>/*.json`, `imagePath` uses a POSIX relative path pointing directly back to the untouched raw `.tif` (e.g. `"../../../KP457/KP-_x15.0k_0003.tif"`), so `labelme` opens the raw 16-bit image in place without duplicating `.tif` files or overwriting pre-existing manual `.json` files.
- `imageWidth` and `imageHeight` always match the original raw `.tif` (`5120 × 4005`).
- Inference runs on `y < active_height` (`3840`), excluding the `165 px` Hitachi HT7800 info bar; predicted polygons are mapped back via exact ingest scale factors (`sx = width / scaled_width`, `sy = active_height / scaled_height`) and clipped to `[0, width-1] × [0, active_height-1]`.
- `imageData` is always `null`, matching `with_image_data: false` in `labelmerc.yaml` so `.json` files stay lightweight (`25–100 KB` instead of `> 50 MB`).

## 2. Structured `description` & `flags` Protocol

- `description` encodes pipe-delimited provenance for instant inspection in LabelMe's polygon list:
  - `ai|conf=<0..1>|d=<eq_diam_nm>nm|note=<summary>`
  - After multimodal VLM triage, an audit suffix is appended: `|vlm=<Chinese ultrastructural rationale>`.
- `flags`:
  - `ai_generated`: `true` for pre-annotated drafts.
  - `needs_review`: `true` automatically for hard/ambiguous classes (`DMS`, `DMS_candidate`, `MVB`, `Ly`, `GA`, `ER`), borderline granule subtypes, or shapes below `review_confidence_threshold` (`0.80`).
  - `vlm_audited`: `true` once inspected via dual-panel `vlm_cards/`.

## 3. Reproducible LabelMe Launch (`scripts/05_launch_labelme.py`)

`05_launch_labelme.py` writes `work/labelme/labelmerc.yaml` (`shape_color: manual`, fixed RGB `label_colors` from `profiles/mk_tem.yaml`, `auto_save: true`, `with_image_data: false`) and `work/labelme/labels.txt`, then invokes:

```bash
labelme --config work/labelme/labelmerc.yaml --labels work/labelme/labels.txt --validate-label exact <TARGET_DIR>
```

## 4. Active-Learning Feedback Loop

Once a new batch is reviewed and saved in `labelme`:
1. Re-run `01_ingest_tem.py --only-annotated` on the expanded gold-standard dataset.
2. Re-run `02_train_eval_lowmag.py` and `03_train_eval_highmag.py` to refresh CV metrics and retrained `.joblib` weights.
3. Re-run `06_quantify_report.py` on the reviewed folder to produce final publication-ready Excel/Prism tables and the self-contained HTML review report.
