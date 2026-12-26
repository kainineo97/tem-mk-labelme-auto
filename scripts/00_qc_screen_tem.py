"""Screen TEM TIFFs, then apply optional review decisions keyed by POSIX relative path.

Area and clipping fractions are in [0, 1]. Sharpness ranks are in (0, 100].
Only the active field is sampled. Each TIFF is hashed in full, including its footer.
"""
import argparse
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import fft, ndimage as ndi

from tem_io import (DEFAULT_PROFILE, batch_dirs, image_group, image_tier,
                    load_profile, parse_tem_metadata, write_csv)

DEFAULT_STATUS = {"AUTO_PASS": "PASS", "REVIEW_BORDERLINE": "REVIEW_NEEDED",
                  "AUTO_EXCLUDE": "EXCLUDE"}
INCLUDED = {"PASS", "PASS_WITH_CAVEAT"}
COLORS = {"EXCLUDE": "#da4141", "REVIEW_NEEDED": "#f69b26",
          "PASS_WITH_CAVEAT": "#f69b26", "PASS": "#21ac72"}
THUMB_WIDTH = 480
MIN_LAP_VAR = 0.1  # Review only, on the normalized variance x 1000 scale.


def calibration(path, profile):
    try:
        meta = parse_tem_metadata(path, profile)
    except ValueError:
        # Invalid/nonpositive calibration is not a reason to abort the batch.
        meta = dict(magnification=None, pixel_size_nm=None, scale_source="unknown")
    mag = meta["magnification"]
    tier = "unknown"
    if mag and 3000 <= mag <= 30000 and meta["pixel_size_nm"]:
        try:
            tier = image_tier(mag, profile)
        except ValueError:
            pass  # Between the two configured tiers.
    return dict(magnification=mag, pixel_size_nm=meta["pixel_size_nm"],
                scale_source=meta["scale_source"], tier=tier)


def sample_field(data, active_height):
    with Image.open(io.BytesIO(data)) as image:
        w, h = image.width, min(active_height, image.height)
        if min(w, h) < 4 or not image.mode.startswith("I;16"):
            raise ValueError("Expected a 16-bit grayscale field of at least 4 x 4")
        # Nearest-neighbor sampling preserves sensor values for clipping counts.
        small = image.resize((w // 4, h // 4), Image.Resampling.NEAREST,
                             box=(0, 0, w, h))
        return np.asarray(small, dtype=np.uint16)


def raw_metrics(raw):
    # One uint16 histogram supplies exact linear percentiles and both tails.
    cdf = np.bincount(raw.ravel(), minlength=65536).cumsum()
    positions = np.array([.005, .01, .5, .99, .995]) * (raw.size - 1)
    left = cdf.searchsorted(np.floor(positions), side="right")
    right = cdf.searchsorted(np.ceil(positions), side="right")
    lo, p01, p50, p99, hi = (left + (right - left) * (positions % 1)).tolist()
    metrics = dict(raw_p01=p01, raw_p50=p50, raw_p99=p99, contrast_span=p99 - p01,
                   clip_black_pct=int(cdf[1]) / raw.size,
                   clip_white_pct=(raw.size - int(cdf[65529])) / raw.size)
    if hi <= lo:
        lo, hi = int(raw.min()), int(raw.max())
    if hi == lo:
        lo, hi = 0, 65535
    norm = raw.astype(np.float32)
    norm -= lo
    norm /= hi - lo
    np.clip(norm, 0, 1, out=norm)
    return metrics, norm


@lru_cache(maxsize=4)
def frequency_weights(h, w):
    # Mirror non-DC/non-Nyquist columns of the real FFT. Ignore the DC bin.
    weights = np.full((h, w // 2 + 1), 2, dtype=np.float32)
    weights[:, 0] = 1
    if w % 2 == 0:
        weights[:, -1] = 1
    weights[0, 0] = 0
    radius_sq = fft.fftfreq(h)[:, None] ** 2 + fft.rfftfreq(w) ** 2
    return weights, radius_sq >= .25 ** 2  # cycles per sampled pixel


def focus_metrics(norm):
    if norm.min() == norm.max():
        return dict(lap_var=0., grad_p90=0., hf_energy=0.)
    lap = float(ndi.laplace(norm).var()) * 1000
    gx, gy = ndi.sobel(norm, axis=1), ndi.sobel(norm, axis=0)
    np.hypot(gx, gy, out=gx)
    grad = float(np.percentile(gx, 90, overwrite_input=True))
    weights, high = frequency_weights(*norm.shape)
    power = np.abs(fft.rfft2(norm - norm.mean()))
    power *= power
    power *= weights
    total = power.sum(dtype=np.float64)
    hf = float(power.sum(where=high, dtype=np.float64) / total) if total else 0.
    return dict(lap_var=lap, grad_p90=grad, hf_energy=hf)


def main_cell(tissue):
    labels, count = ndi.label(tissue)
    if not count:
        return 0., 0.
    sizes = np.bincount(labels.ravel())[1:]
    index = sizes.argmax()
    mask = labels == index + 1
    # Count unit grid edges, including edges shared with the field boundary.
    touch = sum(np.count_nonzero(edge) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    perimeter = (touch + np.count_nonzero(mask[1:] != mask[:-1])
                 + np.count_nonzero(mask[:, 1:] != mask[:, :-1]))
    return int(sizes[index]) / mask.size, touch / perimeter


def field_metrics(norm, tier):
    mean = ndi.uniform_filter(norm, 9)
    variance = ndi.uniform_filter(norm * norm, 9) - mean * mean
    resin = ndi.grey_closing((norm > .78) & (variance < .045 ** 2), size=(3, 3))
    resin_pct = float(resin.mean())
    labels, _ = ndi.label(norm < .06)
    sizes = np.bincount(labels.ravel())[1:]
    dark = int(sizes[sizes >= .015 * norm.size].sum()) / norm.size
    area, touch = main_cell(~resin) if tier == "low_mag" else (None, None)
    return dict(resin_pct=resin_pct, tissue_pct=1 - resin_pct, dark_block_pct=dark,
                main_cell_area_pct=area, border_touch_ratio=touch)


def scan_image(path, root, output, profile, only_unannotated):
    rel = path.relative_to(root).as_posix()
    annotated = path.with_suffix(".json").is_file()
    skip = only_unannotated and annotated
    if skip:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return dict(rel_path=rel, annotated=True, sha256=digest)

    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        raw = sample_field(data, profile["active_height"])
    except (OSError, ValueError) as exc:
        raise ValueError(f"{rel}: {exc}") from exc
    del data
    meta = calibration(path, profile)
    metrics, norm = raw_metrics(raw)
    metrics.update(focus_metrics(norm))
    metrics.update(field_metrics(norm, meta["tier"]))
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)[:60]
    suffix = hashlib.sha256(rel.encode()).hexdigest()[:16]
    thumb = f"qc_thumbs/{stem}_{suffix}.jpg"
    height = max(1, round(THUMB_WIDTH * norm.shape[0] / norm.shape[1]))
    image = Image.fromarray(np.rint(norm * 255).astype(np.uint8))
    image.resize((THUMB_WIDTH, height), Image.Resampling.LANCZOS).save(output / thumb, quality=92)
    return dict(rel_path=rel, group=image_group(path, root), annotated=annotated,
                has_sidecar=path.with_suffix(".txt").is_file(), sha256=digest,
                **meta, **metrics, thumb_relpath=thumb)


def duplicates(scans):
    groups = defaultdict(list)
    for row in scans:
        groups[row["sha256"]].append(row)
    reasons = {}
    for copies in groups.values():
        if len(copies) < 2:
            continue
        # Input order is deterministic. Prefer calibration, then a grouped path.
        kept = max(copies, key=lambda r: (r["annotated"], r.get("has_sidecar", False),
                                         "/" in r["rel_path"]))
        kind = "annotated" if kept["annotated"] else "unannotated"
        for row in copies:
            if not row["annotated"] and row is not kept:
                reasons[row["rel_path"]] = f"duplicate_of_{kind}:{kept['rel_path']}"
    return reasons


def rank_sharpness(rows):
    """Average two within-tier percentile ranks, sharing the midrank of ties."""
    tiers = defaultdict(list)
    for row in rows:
        tiers[row["tier"]].append(row)
    for cohort in tiers.values():
        ranks = []
        for key in ("lap_var", "grad_p90"):
            values = np.array([r[key] for r in cohort])
            ordered = np.sort(values)
            first = ordered.searchsorted(values, side="left") + 1
            last = ordered.searchsorted(values, side="right")
            ranks.append((first + last) * 50. / len(values))
        for row, score in zip(cohort, np.mean(ranks, axis=0)):
            row["sharpness_pct_in_tier"] = float(score)


def classify(row, duplicate=None):
    exclude = [duplicate] if duplicate else []
    if row["tier"] == "unknown":
        exclude.append("uncalibrated_or_unsupported_mag")
    if row["contrast_span"] < 3500:
        exclude.append("low_contrast")
    if row["clip_black_pct"] > .25:
        exclude.append("black_clipping")
    if row["clip_white_pct"] > .45:
        exclude.append("white_clipping")
    if row["tissue_pct"] < .06:
        exclude.append("empty_field")
    if row["dark_block_pct"] > .28:
        exclude.append("severe_dark_block")
    if exclude:
        return "AUTO_EXCLUDE", exclude

    review = []
    if row["sharpness_pct_in_tier"] <= 12:
        review.append("low_sharpness_in_tier")
    if row["lap_var"] < MIN_LAP_VAR:
        review.append("very_low_lap_var")
    if row["tier"] == "low_mag":
        if row["tissue_pct"] < .12:
            review.append("low_tissue")
        if row["border_touch_ratio"] > .30:
            review.append("border_touch")
        if row["main_cell_area_pct"] < .08:
            review.append("small_main_cell")
    elif row["tissue_pct"] < .25:
        review.append("excess_resin")
    if row["dark_block_pct"] > .10:
        review.append("moderate_dark_block")
    if not row["has_sidecar"]:
        review.append("missing_sidecar")
    return ("REVIEW_BORDERLINE" if review else "AUTO_PASS"), review


def read_decisions(path, available):
    if path is None:
        return {}
    decisions = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(decisions, dict):
        raise ValueError("Expected decisions keyed by relative path")
    for rel, item in decisions.items():
        if rel not in available:
            raise ValueError(f"Decision for unknown or skipped image: {rel}")
        if (not isinstance(item, dict) or item.get("final_status") not in
                ("PASS", "PASS_WITH_CAVEAT", "EXCLUDE")
                or not isinstance(item.get("final_reason"), str)):
            raise ValueError(f"Invalid decision for {rel}")
    return decisions


def finalize(rows, duplicate_reasons, decisions):
    rank_sharpness(rows)
    for row in rows:
        rel = row["rel_path"]
        status, reasons = classify(row, duplicate_reasons.get(rel))
        decision = decisions.get(rel, {})
        row.update(auto_status=status, auto_reasons=reasons,
                   final_status=decision.get("final_status", DEFAULT_STATUS[status]),
                   final_reason=decision.get("final_reason", "; ".join(reasons)))


def sheet_order(row):
    priority = {"EXCLUDE": 0, "REVIEW_NEEDED": 1, "PASS_WITH_CAVEAT": 2, "PASS": 3}
    rel = row["rel_path"]
    return (priority[row["final_status"]], row["group"].casefold(),
            Path(rel).name.casefold(), rel)


def fit_text(text, font, limit):
    text = " ".join(text.split())
    if font.getlength(text) <= limit:
        return text
    # Keep both the group and the frame number on long paths.
    left, right = 0, len(text) // 2
    while left < right:
        n = (left + right + 1) // 2
        if font.getlength(text[:n] + "..." + text[-n:]) <= limit:
            left = n
        else:
            right = n - 1
    return text[:left] + "..." + text[-left:] if left else "..."


def draw_sheets(output, rows, cols, lines):
    folder = output / "qc_sheets"
    folder.mkdir(exist_ok=True)
    try:
        font = ImageFont.truetype("msyh.ttc", 15)
    except OSError:
        font = ImageFont.load_default(size=15)
    w, h, header = THUMB_WIDTH + 12, 360 + 76, 70
    per_page = cols * lines
    ordered = sorted(rows, key=sheet_order)
    pages = 0
    for start in range(0, len(ordered), per_page):
        pages += 1
        page = Image.new("RGB", (cols * w, lines * h), "#14191e")
        draw = ImageDraw.Draw(page)
        for i, row in enumerate(ordered[start:start + per_page]):
            x, y = (i % cols) * w, (i // cols) * h
            status = row["final_status"]
            color = COLORS[status]
            draw.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=4)
            mag = f"{row['magnification']:g}x" if row["magnification"] else "?x"
            labels = (f"#{start + i + 1:03d}  {row['rel_path']}",
                      f"{mag}   T={row['tissue_pct']:.0%}  S={row['lap_var']:.2f}  "
                      f"D={row['dark_block_pct']:.0%}",
                      f"{status}  {row['final_reason']}")
            for line, label in enumerate(labels):
                draw.text((x + 9, y + 6 + line * 20), fit_text(label, font, w - 18),
                          font=font, fill=color if line == 2 else "white")
            with Image.open(output / row["thumb_relpath"]) as thumb:
                thumb.thumbnail((THUMB_WIDTH, 360), Image.Resampling.LANCZOS)
                page.paste(thumb, (x + (w - thumb.width) // 2,
                                   y + header + (360 - thumb.height) // 2))
        page.save(folder / f"sheet_{pages:02d}.jpg", quality=92, subsampling=0)
    # Rerunning with more tiles per page must not leave obsolete review pages.
    for path in folder.glob("sheet_*.jpg"):
        match = re.fullmatch(r"sheet_(\d{2,})\.jpg", path.name)
        if match and int(match[1]) > pages and path.is_file():
            path.unlink()


COLUMNS = ("rel_path group annotated has_sidecar sha256 magnification pixel_size_nm "
           "scale_source tier raw_p01 raw_p50 raw_p99 contrast_span clip_black_pct "
           "clip_white_pct lap_var grad_p90 hf_energy resin_pct tissue_pct dark_block_pct "
           "main_cell_area_pct border_touch_ratio sharpness_pct_in_tier auto_status "
           "auto_reasons final_status final_reason thumb_relpath").split()


def write_reports(output, scans, rows, duplicate_count):
    (output / "qc_audit.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    csv_rows = (dict(r, auto_reasons="; ".join(r["auto_reasons"])) for r in rows)
    write_csv(output / "qc_audit.csv", csv_rows, COLUMNS)

    counts = Counter(Path(r["rel_path"]).name.casefold() for r in scans)
    included = []
    for row in rows:
        if row["final_status"] in INCLUDED:
            rel = row["rel_path"]
            # Disambiguate a root file from the ingest CLI's legacy basename filter.
            if "/" not in rel and counts[rel.casefold()] > 1:
                rel = "./" + rel
            included.append(rel + "\n")
    (output / "qc_include_list.txt").write_text("".join(included), encoding="utf-8")

    auto = Counter(r["auto_status"] for r in rows)
    final = Counter(r["final_status"] for r in rows)
    causes = Counter()
    for row in rows:
        if row["final_status"] == "EXCLUDE":
            if row["auto_status"] == "AUTO_EXCLUDE":
                causes.update(reason.partition(":")[0] for reason in row["auto_reasons"])
            else:
                causes["review_exclusion"] += 1
    summary = ["# TEM 初审汇总", "", "| 项目 | 张数 |", "|---|---:|",
               f"| 扫描总计 | {len(scans)} |", f"| 跳过已标注 | {len(scans) - len(rows)} |",
               f"| 初审总计 | {len(rows)} |", f"| 重复副本 | {duplicate_count} |",
               f"| 最终纳入 | {len(included)} |"]
    summary.extend(f"| {key} | {auto[key]} |" for key in DEFAULT_STATUS)
    summary.extend(f"| {key} | {final[key]} |" for key in COLORS)
    summary.extend(["", "最终剔除图的初判原因可重叠。复核新增剔除单独计数。", "",
                    "| 剔除类别 | 张数 |", "|---|---:|"])
    summary.extend(f"| {key} | {value} |" for key, value in sorted(causes.items()))
    summary.extend(["", "拼图中 T 为组织占比，S 为拉普拉斯方差 × 1000，D 为大暗块占比。"])
    (output / "qc_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--only-unannotated", action="store_true")
    parser.add_argument("--decisions-json", type=Path)
    parser.add_argument("--sheet-cols", type=int, default=5)
    parser.add_argument("--sheet-rows", type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.sheet_cols, args.sheet_rows) < 1:
        parser.error("Sheet dimensions must be positive")
    root, output = batch_dirs(args)
    profile = load_profile(args.profile)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".tif", ".tiff")
                   and p.is_file())
    available = {p.relative_to(root).as_posix() for p in paths
                 if not args.only_unannotated or not p.with_suffix(".json").is_file()}
    decisions = read_decisions(args.decisions_json, available)
    (output / "qc_thumbs").mkdir(exist_ok=True)

    def scan(path):
        return scan_image(path, root, output, profile, args.only_unannotated)

    # Bound memory: one full-resolution decode per worker, no retained image arrays.
    with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        scans = list(pool.map(scan, paths))
    rows = [row for row in scans if row["rel_path"] in available]
    reasons = duplicates(scans)
    finalize(rows, reasons, decisions)
    draw_sheets(output, rows, args.sheet_cols, args.sheet_rows)
    write_reports(output, scans, rows, len(reasons))
    print(f"Screened {len(rows)} of {len(paths)} TIFFs ({len(reasons)} duplicates) -> {output}")


if __name__ == "__main__":
    main()
