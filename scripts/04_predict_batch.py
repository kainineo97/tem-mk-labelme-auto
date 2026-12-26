"""Route staged TEM images to fitted models and export full-resolution LabelMe drafts."""
import argparse
import importlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import vision_backbone as vb
from tem_io import load_profile, make_shape, polygon_equiv_diam_nm, write_labelme_json

low = importlib.import_module("02_train_eval_lowmag")
high = importlib.import_module("03_train_eval_highmag")
REVIEW = {"DMS", "DMS_candidate", "MVB", "Ly", "GA", "ER"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("staged-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Optional local raw TIFF root for existence check")
    parser.add_argument("--lowmag-model", type=Path, help="Required for low_mag rows")
    parser.add_argument("--highmag-model", type=Path, help="Required for high_mag rows")
    parser.add_argument("--sam2-ckpt", type=Path, default=vb.SAM_CKPT)
    parser.add_argument("--profile", type=Path, default=vb.DEFAULT_PROFILE)
    parser.add_argument("--split-granules", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def check_paths(args, rows):
    root = args.raw_dir.resolve() if args.raw_dir else None
    out = args.output_dir.resolve()
    if root is not None and (out.is_relative_to(root) or root.is_relative_to(out)):
        raise ValueError("Keep raw and output trees separate")
    seen = set()
    for row in rows:
        source = Path(row["source_path"])
        if (source.is_absolute() or ".." in source.parts or source.name != row["filename"]
                or source.suffix.lower() not in (".tif", ".tiff")):
            raise ValueError(f"Invalid TIFF path {source}")
        if root is not None and not (root / source).is_file():
            raise FileNotFoundError(root / source)
        dest = source.with_suffix(".json")
        if (dest.as_posix().casefold() in seen or dest.as_posix() == "vlm_triage_manifest.json"
                or not (out / dest).resolve().is_relative_to(out)):
            raise ValueError(f"Unsafe or duplicate output {dest}")
        seen.add(dest.as_posix().casefold())


def card(path, field, overview, box):
    """Keep the left crop unmarked. Mark the target on the right overview."""
    x, y, u, v = box
    cx, cy = (x+u)/2, (y+v)/2
    side = max(128, int(1.75*max(u-x, v-y)))
    left = min(max(0, round(cx-side/2)), max(0, field.width-side))
    top = min(max(0, round(cy-side/2)), max(0, field.height-side))
    crop_box = (left, top, min(field.width, left+side), min(field.height, top+side))
    crop = ImageOps.contain(field.crop(crop_box), (768, 768), Image.Resampling.LANCZOS)
    right = overview.copy()
    sx, sy = right.width/field.width, right.height/field.height
    draw = ImageDraw.Draw(right)
    draw.rectangle((max(0, x*sx-4), max(0, y*sy-4), min(right.width-1, u*sx+4),
                    min(right.height-1, v*sy+4)), outline="red", width=3)
    canvas = Image.new("RGB", (768+right.width, 768), "#181818")
    canvas.paste(crop, ((768-crop.width)//2, (768-crop.height)//2))
    canvas.paste(right, (768, (768-right.height)//2))
    canvas.save(path, quality=95, subsampling=0)
    return crop_box


def export(row, gray, regions, out, profile, split):
    name = Path(row["image_path"]).stem
    dest = Path(row["source_path"]).with_suffix(".json")
    width, height = row["width"], row["height"]
    # Ingest crops the footer before downsampling. Undo the two exact ingest scales.
    scale = np.array([width/gray.shape[1], row["active_height"]/gray.shape[0]])
    threshold = profile["review_confidence_threshold"]
    field = Image.fromarray(gray)
    overview = ImageOps.contain(field, (1024, 768), Image.Resampling.LANCZOS).convert("RGB")
    shapes, cards = [], []
    for r in regions:
        note = "instance" if r.label in high.INST else "region"
        if r.label == "DMS_candidate":
            note = "template + bright ridges" if row["tier"] == "high_mag" else "intermediate DMS score"
        review = r.label in REVIEW
        extra = {}
        if split and r.label == "Gr":
            px = vb.pixel_nm(row)
            desc = r.describe(gray, px)
            d = 2*math.sqrt(r.area/math.pi)*px
            r.label, sub, review, note = vb.classify_granule_subtype(desc, d)
            extra = dict(gr_conf=round(r.score, 4), subtype_conf=sub)
            r.score = min(r.score, sub)
        review = review or r.score < threshold
        for poly in r.polygons():
            xy = np.clip(poly * scale, 0, [width-1, row["active_height"]-1])
            diameter = polygon_equiv_diam_nm(xy, row["pixel_size_nm"])
            if diameter <= 0:
                continue
            shape = make_shape(r.label, xy, confidence=r.score, note=note, needs_review=review,
                               extra_meta=dict(eq_d_nm=round(diameter, 2), **extra))
            shapes.append(shape)
            if r.label in REVIEW or (r.label in ("aGr", "dGr") and review):
                item = len(shapes)
                path = Path("vlm_cards") / f"{name}__{item:04d}_{r.label}.jpg"
                crop = card(out / path, field, overview, r.box)
                cards.append(dict(card=path.as_posix(), json=dest.as_posix(),
                                  source_path=row["source_path"], object_id=item,
                                  shape_index=item-1, label=r.label, confidence=r.score,
                                  description=shape["description"], eq_d_nm=diameter,
                                  tier=row["tier"], scaled_pixel_size_nm=vb.pixel_nm(row),
                                  bbox_staged_xyxy=list(r.box), crop_staged_xyxy=list(crop),
                                  bbox_original_xyxy=(np.array(r.box)*np.tile(scale, 2)).tolist()))
    meta = {k: row[k] for k in ("pixel_size_nm", "magnification", "active_height", "group",
                                "scale_source", "downsample")}
    write_labelme_json(out / dest, row["filename"], width, height, shapes, version="6.1.1",
                       tem_metadata=meta)
    vb.overlay(out / "overlays" / (name+".jpg"), gray, regions, profile)
    vb.log(f"  {dest}: {len(shapes)} shapes, {len(cards)} cards")
    return cards


def main():
    args = parse_args()
    import joblib
    profile = load_profile(args.profile)
    rows = vb.read_manifest(args.staged_dir, profile)
    check_paths(args, rows)
    models = {}
    for tier, path in (("low_mag", args.lowmag_model), ("high_mag", args.highmag_model)):
        if any(r["tier"] == tier for r in rows):
            if not path:
                raise ValueError(f"Missing model for {tier}")
            model = joblib.load(path)
            if model["tier"] != tier:
                raise ValueError(f"Wrong model for {tier}: {path}")
            models[tier] = model
    out = args.output_dir
    (out / "vlm_cards").mkdir(exist_ok=True, parents=True)
    dino = vb.DinoFeatureExtractor()
    sam = (vb.Sam2Helper(args.sam2_ckpt) if "high_mag" in models or
           models.get("low_mag", {}).get("refine") else None)
    cards = []
    for i, row in enumerate(rows, 1):
        vb.log(f"[{i}/{len(rows)}] {row['tier']} {row['image_path']}")
        gray = vb.read_frame(args.staged_dir, row)
        px, model = vb.pixel_nm(row), models[row["tier"]]
        if row["tier"] == "low_mag":
            pred = low.predict_low(gray, px, model, vb.dense_features(dino, gray),
                                   sam if model["refine"] else None)
        else:
            frame = high.extract_frame(gray, px, dino, sam)
            pred = high.predict_high(gray, px, model, frame)
            del frame
        cards.extend(export(row, gray, pred, out, profile, args.split_granules))
    vb.write_json(out / "vlm_triage_manifest.json", cards)
    vb.log(f"Saved {len(rows)} annotations and {len(cards)} review cards to {out}")


if __name__ == "__main__":
    main()
