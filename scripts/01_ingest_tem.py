"""Export a calibrated image batch without writing into the acquisition tree."""
import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from tem_io import (DEFAULT_PROFILE, batch_dirs, image_group, image_tier, load_profile,
                    load_tem_16bit_normalized, parse_tem_metadata, read_labelme_json,
                    write_csv, write_labelme_json)


def include_names(spec):
    if not spec:
        return None
    if "," not in spec and Path(spec).is_file():
        spec = Path(spec).read_text(encoding="utf-8-sig")
    return {item.strip().casefold() for line in spec.splitlines()
            for item in line.split(",") if item.strip()}


def export_image(path, root, output, name, profile, factor):
    meta = parse_tem_metadata(path, profile)
    tier = image_tier(meta["magnification"], profile)
    if not meta["pixel_size_nm"]:
        raise ValueError(f"Missing calibration for {path}")
    group = image_group(path, root)
    annotation = path.with_suffix(".json")
    gt = read_labelme_json(annotation) if annotation.is_file() else None
    shapes = gt["shapes"] if gt is not None else []
    status = "unlabeled"
    if gt is not None:
        status = "partial_gt" if tier == "high_mag" and len(shapes) < 10 else "complete_gt"

    with Image.open(path) as source:
        width, height = source.size
    active = min(height, profile["active_height"])
    if gt and (gt.get("imageWidth", width) != width or
               gt.get("imageHeight", height) not in (height, active)):
        raise ValueError(f"Annotation dimensions do not match {path}")
    pixels = load_tem_16bit_normalized(path, active, downsample=factor)
    h, w = pixels.shape
    png = output / "images" / f"{name}.png"
    scaled_gt = output / "gt_scaled" / f"{name}.json"
    Image.fromarray(pixels).save(png)
    sx, sy = w / width, h / active
    pixel = meta["pixel_size_nm"]
    scaled_meta = dict(magnification=meta["magnification"], group=group,
                       pixel_size_nm=pixel / sx, pixel_size_y_nm=pixel / sy,
                       scale_source=meta["scale_source"], active_height=h)
    if gt is not None:
        for shape in shapes:
            shape["points"] = [[x * sx, y * sy] for x, y in shape["points"]]
        write_labelme_json(scaled_gt, f"../images/{png.name}", w, h, shapes,
                           flags=gt.get("flags"), tem_metadata=scaled_meta)
    return dict(filename=path.name, source_path=path.relative_to(root).as_posix(),
                group=group, tier=tier, annotation_status=status, shape_count=len(shapes),
                magnification=meta["magnification"], pixel_size_nm=pixel,
                scale_source=meta["scale_source"], date=meta["date"],
                sample_name=meta["sample_name"], accelerating_voltage=meta["accelerating_voltage"],
                width=width, height=height, active_height=active, downsample=factor,
                scaled_width=w, scaled_height=h, scaled_pixel_size_nm=pixel / sx,
                scaled_pixel_size_y_nm=pixel / sy, image_path=png.relative_to(output).as_posix(),
                gt_path=scaled_gt.relative_to(output).as_posix() if gt is not None else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--only-annotated", action="store_true")
    parser.add_argument("--include-list", help="Comma-separated filenames or UTF-8 list file")
    parser.add_argument("--downsample", type=int, default=2)
    args = parser.parse_args()
    if args.downsample < 1:
        parser.error("--downsample must be positive")
    root, output = batch_dirs(args)
    profile = load_profile(args.profile)
    include = include_names(args.include_list)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".tif", ".tiff")
                   and p.is_file() and (not args.only_annotated or p.with_suffix(".json").is_file())
                   and (include is None or p.name.casefold() in include or p.stem.casefold() in include
                        or any(prefix + p.relative_to(root).as_posix().casefold() in include for prefix in ("", "./"))))
    if not paths:
        parser.error("No matching TIFF files")
    for subdir in ("images", "gt_scaled"):
        (output / subdir).mkdir(exist_ok=True)
    counts = Counter(p.stem.casefold() for p in paths)
    names = [p.stem if counts[p.stem.casefold()] == 1 else
             "__".join(p.relative_to(root).parts) for p in paths]
    if len(set(n.casefold() for n in names)) != len(paths):
        parser.error("Colliding output names")
    rows = [export_image(p, root, output, n, profile, args.downsample)
            for p, n in zip(paths, names)]
    (output / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output / "manifest.csv", rows, rows[0].keys())
    print(f"Exported {len(rows)} images to {output}")


if __name__ == "__main__":
    main()
