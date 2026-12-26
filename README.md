# tem-mk-labelme-auto

Human-in-the-loop automated TEM organelle pre-annotation, multimodal ultrastructural triage, LabelMe 6.1 review launcher, and calibrated physical morphometrics workflow for megakaryocyte (MK) electron microscopy.

Packaged as a portable **Agent Skill** (`SKILL.md`) compatible with Antigravity, Claude Code, and Codex, and customizable to other cell types by replacing `profiles/mk_tem.yaml`.

## Workflow Architecture

```mermaid
flowchart LR
    A["16-bit TEM TIFF + HT7800 TXT"] --> Q["00_qc_screen_tem.py\nDedup, focus/contrast QC,\n5x4 contact sheets & exclusion log"]
    Q --> B["01_ingest_tem.py\nScale calibration, bar crop,\n2560x1920 normalized staging"]
    B --> C1["02_train_eval_lowmag.py\nDINOv2-ViT-B/14 dense + SAM2.1\nCyto / Nu / DMS / DMS_candidate"]
    B --> C2["03_train_eval_highmag.py\nSAM2.1 tiled AIS + DINOv2 + 18 phys\nMito / aGr / dGr / V / MVB / Ly\n+ ER / GA / Gly / DMS_candidate"]
    C1 & C2 --> D["04_predict_batch.py\nFull-res LabelMe 6.1 JSON\n+ dual-panel VLM cards"]
    D --> E["Multimodal VLM Triage\nMK literature criteria\n(Eckly / Schulze / Heijnen)"]
    E --> G["06_quantify_report.py\nSelf-contained HTML + PDF,\nQC exclusion gallery, Excel & Prism"]
    G --> H["07_apply_review_edits.py\nZero-GUI chat edits\n(or optional 05_launch_labelme.py)"]
```

## Out-of-Fold Cross-Validation Benchmark (Internal MK Dataset, Zero Leakage)

Evaluated strictly image-grouped out-of-fold on 16 low-mag (`5,000×`, `2.98 nm/px`) and 11 exhaustively annotated high-mag (`15,000×`, `0.9933 nm/px`) Hitachi HT7800 TEM images using **SAM2.1-hiera-base-plus** + frozen **DINOv2-ViT-B/14** on an NVIDIA RTX 4090 D:

### Low-Magnification (5-Fold OOF, 16 Images)
| Compartment | Dice | IoU | Precision | Recall | Area Pearson r |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Cyto` | **0.982** | **0.964** | 0.978 | 0.986 | **0.994** (MAE `1.00 μm²`) |
| `Nu` | **0.913** | **0.847** | 0.862 | 0.980 | **0.932** (`N/C` r = `0.892`) |

### High-Magnification (11-Fold LOOCV, 10 Training Images/Fold)
| Organelle | Stage-1 Proposal Recall (IoU ≥ 0.5) | Instance Precision | Instance Recall | Instance F1 | Semantic Dice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `V` (Vacuoles/Vesicles) | 98.0% (`98/100`) | 0.624 | 0.730 | **0.673** | 0.595 |
| `Mito` (Mitochondria) | 95.9% (`117/122`) | 0.534 | 0.582 | **0.557** | 0.572 |
| `Gr` (Secretory Granules) | 94.4% (`134/142`) | 0.534 | 0.549 | **0.542** | 0.469 |
| `GA` (Golgi Domain) | — (dense patch head) | — | — | — | **0.531** |

> **Honest small-sample boundary**: Ultra-rare classes (`MVB` n=18, `Ly` n=5, `Gly` n=6, high-mag `DMS` n=1) are automatically routed through dual-panel `vlm_cards/` for multimodal literature triage and flagged `needs_review: true` in LabelMe rather than over-claiming autonomous accuracy.

## Repository Layout

```text
tem-mk-labelme-auto/
├── SKILL.md                           # Agent Skill entrypoint & 7-stage SOP
├── README.md
├── LICENSE
├── .gitignore                         # Blocks all raw .tif/.sdf/.zip/work/models
├── profiles/
│   └── mk_tem.yaml                    # Label schema, fixed RGB palette, HT7800 scales
├── references/
│   ├── mk_ultrastructure_guide.md     # Literature-based MK & DMS identification atlas
│   ├── html_report_standards.md       # Microsoft YaHei + Arial plain-Chinese HTML/PDF report rules
│   └── labelme_conventions.md         # LabelMe 6.1 JSON & review flag protocol
├── scripts/
│   ├── tem_io.py                      # 16-bit TIFF + sidecar parser, polygon & JSON I/O
│   ├── vision_backbone.py             # DINOv2-ViT-B/14, SAM2.1, 18-dim physics & aGr/dGr split
│   ├── 00_qc_screen_tem.py            # Pre-annotation dedup, focus/contrast QC & contact sheets
│   ├── 01_ingest_tem.py               # Stage QC-approved normalized PNGs + manifest
│   ├── 02_train_eval_lowmag.py        # Low-mag CV benchmark & refit
│   ├── 03_train_eval_highmag.py       # High-mag LOOCV benchmark & refit
│   ├── 04_predict_batch.py            # Batch inference -> LabelMe JSON + VLM cards
│   ├── 05_launch_labelme.py           # Optional fixed-palette LabelMe launcher
│   ├── 06_quantify_report.py          # Calibrated Excel/Prism + print/PDF-ready HTML report
│   └── 07_apply_review_edits.py       # Zero-GUI conversational JSON & QC revision script
└── tests/
    └── test_tem_io.py                 # Synthetic unit & CLI integration tests
```

## Quick Start

### 1. Local Environment (Review + Ingestion + Quantification)
```bash
# Requires labelme >= 6.0, numpy, scipy, pillow, scikit-image, pyyaml (optional: openpyxl)
python -B -m unittest discover -s tests -v
```

### 2. GPU Environment (Training & Batch Inference)
Requires PyTorch + CUDA, `SAM-2` (`sam2.1_hiera_base_plus.pt`), `DINOv2-ViT-B/14`, `scikit-learn`, `xgboost`, `scipy`, `scikit-image`, `joblib`.

### 3. End-to-End Commands
```bash
# Step 0: Screen raw 16-bit TEM folder for duplicates, blur, and necrotic cells
python -B scripts/00_qc_screen_tem.py \
  --input-dir /path/to/raw_tem \
  --output-dir /tmp/tem_qc_batch1 \
  --only-unannotated

# Step 1: Stage QC-approved images into normalized 2560x1920 PNGs (raw files untouched)
python -B scripts/01_ingest_tem.py \
  --input-dir /path/to/raw_tem \
  --output-dir /tmp/tem_staging_batch1 \
  --include-list /tmp/tem_qc_batch1/qc_include_list.txt \
  --downsample 2

# Step 2: Run GPU inference -> full-res LabelMe 6.1 JSONs + dual-panel VLM cards
python -B scripts/04_predict_batch.py \
  --staged-dir data/batch1 \
  --output-dir outputs/batch1 \
  --lowmag-model models/lowmag_model.joblib \
  --highmag-model models/highmag_model.joblib \
  --sam2-ckpt models/sam2.1_hiera_base_plus.pt \
  --split-granules

# Step 3: Generate self-contained HTML/PDF report (Microsoft YaHei + Arial) + Excel/Prism tables
# Deliver directly into <RAW_TEM_DIR>/AI_annotation_delivery/ (never inside the Skill repo)
python -B scripts/06_quantify_report.py \
  --input-dir /path/to/raw_tem/AI_annotation_delivery/labelme_json \
  --images-root /path/to/raw_tem \
  --qc-audit /path/to/raw_tem/AI_annotation_delivery/qc/qc_audit.json \
  --vlm-cards-dir /path/to/raw_tem/AI_annotation_delivery/vlm_cards \
  --output-dir /path/to/raw_tem/AI_annotation_delivery/report \
  --thumb-width 680 \
  --export-pdf

# Step 4: Apply zero-GUI conversational edits (or optionally launch LabelMe)
python -B scripts/07_apply_review_edits.py \
  --json-dir /path/to/raw_tem/AI_annotation_delivery/labelme_json \
  --edits-json /tmp/edits.json \
  --qc-decisions /path/to/raw_tem/AI_annotation_delivery/qc/qc_decisions.json
```

## Data Privacy Notice

This repository contains **code, configuration profiles, and literature guides only**. All raw microscopy images (`*.tif`), archive files (`*.zip`, `*.sdf`), trained weights (`*.joblib`, `*.pt`), and working outputs (`work/`, `data/`, `models/`, `outputs/`) are excluded via `.gitignore`.

## Key Ultrastructural References
1. Eckly A, Heijnen H, Pertuy F, et al. Biogenesis of the demarcation membrane system (DMS) in megakaryocytes. *Blood*. 2014;123(6):921–930.
2. Schulze H, Korpal M, Hurov J, et al. Characterization of the megakaryocyte demarcation membrane system and its role in thrombopoiesis. *Blood*. 2006;107(10):3868–3875.
3. Heijnen HFG, Debili N, Vainchencker W, Breton-Gorius J, Geuze HJ, Sixma JJ. Multivesicular bodies are an intermediate stage in the formation of platelet α-granules. *Blood*. 1998;91(7):2313–2325.
