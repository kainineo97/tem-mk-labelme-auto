"""Quantify annotated TEM fields and write an offline Chinese review report."""
import argparse
import base64
import io
import math
import os
import re
import shutil
import statistics as stats
import subprocess
import tempfile
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tem_io import (DEFAULT_PROFILE, batch_dirs, image_group, image_tier, load_profile,
                    load_tem_16bit_normalized, parse_tem_metadata, polygon_area_px,
                    read_labelme_json, write_csv)

IDENTITY = ["image", "group", "tier"]
IMAGE_FIELDS = IDENTITY + ["magnification", "pixel_size_nm", "pixel_size_y_nm", "scale_source"]
OBJECT_FIELDS = IDENTITY + ["object_id", "label", "area_px", "area_um2", "eq_d_nm",
                            "confidence", "needs_review", "description"]
LOW = {"Cyto_area_um2": "细胞面积 (μm²)", "Nu_area_um2": "核总面积 (μm²)",
       "Nu_count": "核叶数", "cytoplasm_area_um2": "胞质面积 (μm²)",
       "nc_ratio": "核质比 N/C", "nu_cyto_ratio": "核 / 细胞面积",
       "DMS_area_um2": "DMS 面积 (μm²)", "DMS_cytoplasm_pct": "DMS 占胞质 (%)",
       "DMS_candidate_area_um2": "候选 DMS 面积 (μm²)",
       "DMS_candidate_cytoplasm_pct": "候选 DMS 占胞质 (%)"}
HIGH = {"count": "数量", "density_per_10um2": "密度 (个 / 10 μm²)",
        "area_um2": "总面积 (μm²)", "area_pct": "面积占比 (%)",
        "eq_d_median_nm": "等效直径中位数 (nm)", "eq_d_mean_nm": "等效直径均值 (nm)"}


def metric_names(profile):
    names = {**LOW, "field_area_um2": "有效视野面积 (μm²)"}
    for label in profile["tiers"]["high_mag"]["labels"]:
        names.update({f"{label}_{key}": f"{label} {unit}" for key, unit in HIGH.items()})
    return names


def clip_polygon(points, width, height):
    """Sutherland-Hodgman clipping in continuous pixel coordinates."""
    for axis, edge, sign in ((0, 0, 1), (1, 0, 1), (0, width, -1), (1, height, -1)):
        if not points:
            break
        result = []
        a = points[-1]
        for b in points:
            inside_a = (a[axis] - edge) * sign >= 0
            inside_b = (b[axis] - edge) * sign >= 0
            if inside_a != inside_b:
                t = (edge - a[axis]) / (b[axis] - a[axis])
                result.append([a[k] + t * (b[k] - a[k]) for k in (0, 1)])
            if inside_b:
                result.append(b)
            a = b
        points = result
    return points


def measure_objects(shapes, identity, width, height, px, py):
    for index, shape in enumerate(shapes, 1):
        points = shape["points"]
        kind = shape.get("shape_type", "polygon")
        if kind == "rectangle":
            (x, y), (u, v) = points
            points = [(x, y), (u, y), (u, v), (x, v)]
        elif kind != "polygon":
            raise ValueError(f"{identity['image']} #{index}: unsupported shape {kind}")
        points = clip_polygon(points, width, height)
        area = polygon_area_px(points) if len(points) >= 3 else 0
        area_nm2 = area * px * py
        desc = shape.get("description") or ""
        match = re.search(r"(?:^|\|)conf=(\d*\.?\d+)(?:\||$)", desc)
        confidence = float(match[1]) if match else shape.get("confidence")
        if confidence is not None:
            confidence = float(confidence)
        flags = shape.get("flags") or {}
        if flags.get("reviewed"):
            desc += "|已人工复核"
        if not area:
            desc += "|有效视野内无面积，未计入定量"
        yield dict(**identity, object_id=index, label=shape["label"], area_px=area,
                   area_um2=area_nm2 / 1e6, eq_d_nm=2 * math.sqrt(area_nm2 / math.pi),
                   confidence=confidence, needs_review=bool(flags.get("needs_review") or not area),
                   description=desc), points


def quantify(objects, tier, field, profile):
    by_label = defaultdict(list)
    for obj in objects:
        if obj["area_px"] > 0:
            by_label[obj["label"]].append(obj)

    def total(label):
        return math.fsum(item["area_um2"] for item in by_label[label])

    if tier == "low_mag":
        cell, nucleus = total("Cyto"), total("Nu")
        cytoplasm = cell - nucleus
        row = dict(Cyto_area_um2=cell, Nu_area_um2=nucleus, Nu_count=len(by_label["Nu"]),
                   cytoplasm_area_um2=cytoplasm if cytoplasm > 0 else None,
                   nc_ratio=nucleus / cytoplasm if cytoplasm > 0 else None,
                   nu_cyto_ratio=nucleus / cell if cell > 0 else None)
        for label in ("DMS", "DMS_candidate"):
            row[label + "_area_um2"] = total(label)
            row[label + "_cytoplasm_pct"] = total(label) * 100 / cytoplasm if cytoplasm > 0 else None
        return row

    row = dict(field_area_um2=field)
    for label in profile["tiers"]["high_mag"]["labels"]:
        diameters = [obj["eq_d_nm"] for obj in by_label[label]]
        area = total(label)
        values = dict(count=len(diameters), density_per_10um2=10 * len(diameters) / field,
                      area_um2=area, area_pct=100 * area / field,
                      eq_d_median_nm=stats.median(diameters) if diameters else None,
                      eq_d_mean_nm=stats.fmean(diameters) if diameters else None)
        row.update({f"{label}_{key}": value for key, value in values.items()})
    return row


def summary_rows(images, names):
    groups = defaultdict(list)
    for row in images:
        groups[row["tier"], row["group"]].append(row)
    columns = ["tier", "metric", "group", "n", "mean", "sd", "median"]
    # Each replicate column corresponds to the same field across metrics within a group.
    replicates = [f"image_{i + 1}" for i in range(max(map(len, groups.values())))]
    result = []
    for tier in sorted({row["tier"] for row in images}):
        for metric in names:
            for (level, group), rows in sorted(groups.items()):
                if tier != level or metric not in rows[0]:
                    continue
                observations = [r[metric] for r in rows]
                values = [v for v in observations if v is not None]
                result.append(dict(tier=tier, metric=metric, group=group, n=len(values),
                                   mean=stats.fmean(values) if values else None,
                                   sd=stats.stdev(values) if len(values) > 1 else None,
                                   median=stats.median(values) if values else None,
                                   **dict(zip(replicates, observations))))
    return result, columns + replicates


def exports(output, images, objects, names):
    summary, columns = summary_rows(images, names)
    tables = [("morphometrics_per_image", images, IMAGE_FIELDS + list(names)),
              ("morphometrics_per_object", objects, OBJECT_FIELDS),
              ("prism_group_summary", summary, columns)]
    for stem, rows, keys in tables:
        write_csv(output / (stem + ".csv"), rows, keys)
    try:
        from openpyxl import Workbook
    except ImportError:
        print("openpyxl unavailable; CSV exports only (no XLSX).")
    else:
        book = Workbook(write_only=True)
        for stem, rows, keys in tables:
            sheet = book.create_sheet(stem)
            sheet.freeze_panes = "A2"
            sheet.append(keys)
            for row in rows:
                sheet.append([row.get(k) for k in keys])
        book.save(output / "morphometrics_summary.xlsx")
    return summary


def manifest_scales(root):
    directory = root.parent if root.name == "images" else root
    manifest = directory / "manifest.json"
    if not manifest.is_file() or not (directory / "images").is_dir():
        return {}
    return {directory / r["image_path"]: dict(
                pixel_size_nm=r["scaled_pixel_size_nm"], pixel_size_y_nm=r["scaled_pixel_size_y_nm"],
                magnification=r["magnification"], active_height=r["scaled_height"],
                group=r["group"], scale_source="manifest")
            for r in read_labelme_json(manifest)}


class ImageSources:
    """Keep the image used for rendering separate from the calibration source."""
    def __init__(self, root, external):
        self.root = root
        self.external = external.resolve(strict=True) if external else None
        self.scales = manifest_scales(root)
        if self.external:
            self.scales.update(manifest_scales(self.external))
        self.index = None

    def resolve(self, path, data):
        rel = path.relative_to(self.root)
        original = Path((data.get("imagePath") or path.name).replace("\\", "/")).name
        suffixes = [".tif", ".tiff", ".png"]
        preferred = Path(original).suffix.lower()
        if preferred in suffixes:
            suffixes.insert(0, suffixes.pop(suffixes.index(preferred)))
        names = list(dict.fromkeys(p.with_suffix(ext).name for p in (rel, Path(original))
                                   for ext in suffixes))
        directories = [path.parent]
        if self.external:
            directories = [self.external / rel.parent, self.external, *directories]
        if path.parent.name == "gt_scaled":
            directories.append(path.parent.parent / "images")
        candidates = [d / n for d in directories for n in names]
        image = next((p for p in candidates if p.is_file()), None)
        preview = None
        if self.external:
            preview = next((p for n in names if n.endswith(".png")
                            if (p := self.external / "images" / n).is_file()), None)
            if not image and not preview:
                if self.index is None:
                    self.index = defaultdict(list)
                    for item in self.external.rglob("*"):
                        if item.suffix.lower() in suffixes and item.is_file():
                            self.index[item.name.casefold()].append(item)
                for name in names:
                    matches = self.index[name.casefold()]
                    if len(matches) > 1:
                        raise ValueError(f"Ambiguous imagePath for {path}: {name}")
                    if matches:
                        image = matches[0]
                        break
        if not (image or preview):
            raise FileNotFoundError(f"No matching image for {path}")
        source = image or preview
        side = next((p for p in [source, *candidates] if p.with_suffix(".txt").is_file()), source)
        return source, preview or source, side


def jpeg(canvas, quality=80):
    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def numbered(canvas, shapes, palette, width, height):
    draw = ImageDraw.Draw(canvas, "RGBA")
    size = max(11, min(28, round(canvas.width / 54)))
    try:
        font = ImageFont.truetype("arialbd.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    anchors = []
    for obj, points in shapes:
        color = tuple(palette.get(obj["label"], {}).get("color", [255, 255, 255]))
        xy = [(x * (canvas.width - 1) / width, y * (canvas.height - 1) / height)
              for x, y in points]
        if len(xy) >= 3:
            draw.polygon(xy, fill=color + (32,))
            draw.line(xy + [xy[0]], fill="black", width=max(3, size // 5 + 2))
            draw.line(xy + [xy[0]], fill=color, width=max(2, size // 5))
        anchors.append((xy[0] if xy else (0, 0), "#" + str(obj["object_id"]), color))

    # Place labels after all outlines. Link displaced labels to their original vertex.
    boxes = []
    for (x, y), text, color in anchors:
        left, top, right, bottom = font.getbbox(text)
        w, h = right - left + 8, bottom - top + 7
        def position(dx, dy):
            return (max(0, min(canvas.width - w, round(x + dx * w))),
                    max(0, min(canvas.height - h, round(y + dy * h))))
        a, b = position(0, 0)
        for radius in range(0, 15):
            options = (position(i, j) for i in range(-radius, radius + 1)
                       for j in range(-radius, radius + 1) if max(abs(i), abs(j)) == radius)
            found = next(((u, v) for u, v in options if all(
                u + w < l or u > r or v + h < t or v > d for l, t, r, d, *_ in boxes)), None)
            if found:
                a, b = found
                break
        if not (a <= x <= a + w and b <= y <= b + h):
            draw.line((x, y, a + w / 2, b + h / 2), fill=color, width=2)
        boxes.append((a, b, a + w, b + h, text, color, left, top))
    for a, b, r, d, text, color, left, top in boxes:
        draw.rectangle((a, b, r, d), fill="black", outline=color)
        draw.text((a + 4 - left, b + 3 - top), text, fill="white", font=font)


def process_image(path, data, sources, profile, thumb_width):
    source, render, side = sources.resolve(path, data)
    with Image.open(render) as src:
        rw, rh = src.size
    width = data.get("imageWidth") or rw
    full = data.get("imageHeight") or rh
    meta = parse_tem_metadata(side, profile)
    embedded = data.get("tem_metadata") or {}
    if not side.with_suffix(".txt").is_file():
        if (width, full) == (rw, rh):
            meta.update(sources.scales.get(render, {}))
        meta.update(embedded)
    height = min(full, embedded.get("active_height") or data.get("active_height")
                 or meta.get("active_height") or profile["active_height"])
    if side.with_suffix(".txt").is_file() and meta["width"] == width:
        height = min(height, meta["height"])
    scaled = render.suffix.lower() == ".png" and (render.parent.name == "images"
                                                or sources.external is not None)
    if (width != rw or rh not in (height, full) and min(rh, profile["active_height"]) != height) and not scaled:
        raise ValueError(f"Image and annotation dimensions disagree: {path}")
    px = meta["pixel_size_nm"]
    py = meta.get("pixel_size_y_nm", px)
    if not px or not py or min(px, py, width, height) <= 0:
        raise ValueError(f"Missing or invalid calibration: {source}")
    tier = image_tier(meta["magnification"], profile)
    rel = path.relative_to(sources.root)
    ext = Path(data.get("imagePath") or "").suffix.lower()
    if ext not in (".tif", ".tiff", ".png") or not sources.external:
        ext = source.suffix
    identity = dict(image=rel.with_suffix(ext).as_posix(),
                    group=meta.get("group") or embedded.get("group") or
                    image_group(path.with_name(source.name), sources.root), tier=tier)
    shapes = list(measure_objects(data["shapes"], identity, width, height, px, py))
    objects = [s[0] for s in shapes]
    row = dict(**identity, magnification=meta["magnification"], pixel_size_nm=px,
               pixel_size_y_nm=py, scale_source=meta["scale_source"])
    row.update(quantify(objects, tier, width * height * px * py / 1e6, profile))
    if render.suffix.lower() == ".png":
        with Image.open(render) as src:
            canvas = src.crop((0, 0, rw, height if rw == width and rh == full else rh)).convert("RGB")
    else:
        canvas = Image.fromarray(load_tem_16bit_normalized(render, height)).convert("RGB")
    canvas = canvas.resize((thumb_width, max(1, round(thumb_width * height / width))),
                           Image.Resampling.LANCZOS)
    numbered(canvas, shapes, profile["labels"], width, height)
    return row, objects, jpeg(canvas)


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.5g}" if isinstance(value, float) else escape(str(value))


def table(headers, rows):
    head = "".join(f"<th>{escape(k)}</th>" for k in headers)
    body = "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>" for row in rows)
    if not body:
        return "<p>本批次无此类记录。</p>"
    return f'<div class="box"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def image_tag(encoded, alt):
    return f'<img alt="{escape(alt)}" tabindex="0" src="data:image/jpeg;base64,{encoded}">'


def asset(folder, filename):
    path = folder / Path(filename.replace("\\", "/")).name
    if path.is_file() and path.resolve().is_relative_to(folder.resolve()):
        with Image.open(path) as src:
            src.thumbnail((960, 640), Image.Resampling.LANCZOS)
            return image_tag(jpeg(src, quality=78), path.name)
    return '<span class="danger">未找到缩略图</span>'


LABEL_CN = {
    "Cyto": "细胞外轮廓", "Nu": "细胞核", "DMS": "分界膜系统",
    "DMS_candidate": "疑似分界膜系统", "Mito": "线粒体", "aGr": "α颗粒",
    "dGr": "δ致密颗粒", "Gr": "分泌颗粒", "V": "透亮空泡", "MVB": "多泡体",
    "Ly": "溶酶体/致密体", "ER": "内质网", "GA": "高尔基体", "Gly": "糖原团",
}

NOTE_CN = {
    "atypical granule": "颗粒内部灰度偏不均，建议确认是否为α颗粒",
    "dense core with high contrast": "致密核心伴周围亮晕，疑似δ致密颗粒",
    "uniform granule": "基质均匀致密，符合典型α颗粒",
    "intermediate DMS score": "胞质内局部膜性管网，建议人工确认是否为DMS",
    "template + bright ridges": "高倍疑似平滑管网结构，建议人工核实",
    "instance": "",
    "region": "",
}


def human_qc_reason(reason):
    text = str(reason or "").strip()
    if text.startswith("duplicate_of_unannotated:"):
        target = text.split(":", 1)[1]
        return f"重复文件（与 {target} 完全一致，已保留子目录版本）"
    if text.startswith("duplicate_of_annotated:"):
        target = text.split(":", 1)[1]
        return f"重复文件（对应原图 {target} 已有手工标注，避免重复）"
    return text.replace("\u00b7", "，")


def human_note(obj, verbose=False):
    """Convert raw pipe-delimited AI metadata into concise, plain Chinese notes."""
    desc = str(obj.get("description") or "").strip()
    notes = []
    vlm_notes = []
    raw_note = ""
    for part in desc.split("|"):
        p = part.strip()
        if not p or p.lower() == "ai":
            continue
        if p.startswith(("conf=", "d=", "gr_conf=", "subtype_conf=")):
            continue
        if p.startswith("vlm="):
            vlm_notes.append(p[4:].strip())
        elif p.startswith("note="):
            val = p[5:].strip()
            mapped = NOTE_CN.get(val.lower(), val)
            if mapped:
                raw_note = mapped
        elif p in ("已人工复核", "有效视野内无面积，未计入定量"):
            notes.append(p)
        elif not re.match(r"^[a-zA-Z_]+=", p):
            notes.append(p)
    if vlm_notes:
        return "；".join(vlm_notes + notes)
    if raw_note:
        return "；".join([raw_note] + notes)
    if notes:
        return "；".join(notes)
    if verbose:
        lbl = obj.get("label", "")
        if lbl == "DMS_candidate":
            return "疑似分界膜系统区域，单张二维切片建议人工确认"
        if lbl == "DMS":
            return "典型分界膜系统区域"
        if lbl == "MVB":
            return "多泡体候选（含腔内小泡），建议复核"
        if lbl == "Ly":
            return "溶酶体或自噬致密体候选，建议复核"
        if lbl == "GA":
            return "高尔基体片层区候选"
        if obj.get("confidence") is not None and obj["confidence"] < 0.60:
            return "模型把握一般，建议结合图像核对"
        return LABEL_CN.get(lbl, lbl)
    return ""


def fmt_area_size(obj):
    if obj["area_um2"] >= 1.0:
        return f'{obj["area_um2"]:.2f} μm²'
    return f'{round(obj["eq_d_nm"])} nm'


def qc_section(path, rows):
    counts = Counter(r["final_status"] for r in rows)
    dropped = [r for r in rows if r["final_status"] == "EXCLUDE"]
    duplicate = sum(any(s.startswith("duplicate_of_") for s in r.get("auto_reasons", []))
                    for r in dropped)
    manual = sum(r.get("auto_status") != "AUTO_EXCLUDE" for r in dropped)
    summary = path.with_name("qc_summary.md")
    totals = {}
    if summary.is_file():
        totals = dict(re.findall(r"\|\s*(扫描总计|跳过已标注)\s*\|\s*(\d+)", summary.read_text(encoding="utf-8")))
    parts = [table(["扫描总计", "已标跳过", "本次初审", "重复剔除", "自动剔除", "视觉复核剔除",
                    "附注纳入", "正常纳入", "待复核"],
                   [[totals.get("扫描总计", "未记录"), totals.get("跳过已标注", "未记录"), len(rows),
                     duplicate, len(dropped) - duplicate - manual, manual,
                     counts["PASS_WITH_CAVEAT"], counts["PASS"], counts["REVIEW_NEEDED"]]]),
             '<h3>已剔除图像清单</h3><p>T 为有效组织占比，S 为对焦清晰度（数值越低越模糊），D 为大暗块遮挡占比。</p>',
             '<div class="gallery">']
    for r in dropped:
        parts.append(f'<article>{asset(path.parent / "qc_thumbs", r.get("thumb_relpath", ""))}'
                     f'<div class="meta-line"><strong>{fmt(r["rel_path"])}</strong>（{fmt(r.get("magnification"))}×）</div>'
                     f'<div class="metrics-line">组织占比 {r["tissue_pct"]:.0%}　清晰度 {r["lap_var"]:.1f}　暗块 {r["dark_block_pct"]:.0%}</div>'
                     f'<div class="danger">{fmt(human_qc_reason(r["final_reason"]))}</div></article>')
    parts.append('</div><h3>附注纳入清单（可正常定量，判读时请留意备注）</h3>'
                 '<p>此类图像整体可用，但存在边缘轻度裁切、无核切面或背景细折痕等情况，请在解读核质比时留意。</p>')
    parts.append(table(["图像路径", "倍率", "附注说明"], (
        (r["rel_path"], f'{fmt(r.get("magnification"))}×', human_qc_reason(r["final_reason"])) for r in rows
        if r["final_status"] == "PASS_WITH_CAVEAT")))
    return "".join(parts)


COLORS = ("#146e79", "#b05632", "#514d88", "#5e7835", "#99517c")
TIERS = {"low_mag": "低倍", "high_mag": "高倍"}


def quartiles(values):
    if len(values) == 1:
        return values * 3
    return stats.quantiles(values, n=4, method="inclusive")


def mann_whitney(a, b):
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        # Two-sided normal approximation with tie and continuity corrections.
        m, n = len(a), len(b)
        population = Counter(a + b)
        first = Counter(a)
        less = u = ties = 0
        for value, count in sorted(population.items()):
            second = count - first[value]
            u += first[value] * (less + second / 2)
            less += second
            ties += count ** 3 - count
        variance = m * n / 12 * (m + n + 1 - ties / ((m+n) * (m+n-1)))
        z = max(0, abs(u - m*n/2) - .5)
        return math.erfc(z / math.sqrt(2 * variance)) if variance > 0 else 1.
    return mannwhitneyu(a, b, alternative="two-sided").pvalue


def kruskal_wallis(groups):
    try:
        from scipy.stats import kruskal
        return float(kruskal(*groups).pvalue)
    except ValueError:
        return 1.0
    except ImportError:
        return None


def panels_for(rows, groups, low):
    if low:
        metrics = [("Cyto_area_um2", "Cyto (µm²)"), ("Nu_area_um2", "Nu (µm²)"),
                   ("nc_ratio", "N/C")]
    else:
        abundance = Counter()
        for row in rows:
            abundance.update({k[:-6]: v for k, v in row.items()
                              if k.endswith("_count") and v > 0})
        labels = [label for label, _ in abundance.most_common(3)] or ["Mito", "aGr", "Gr"]
        metrics = [(label + key, label + unit) for key, unit in
                   [("_density_per_10um2", " (/10 µm²)"), ("_area_pct", " (%)")] for label in labels]
    panels = []
    for key, title in metrics:
        values = [[r[key] for r in rows if r["group"] == group and r.get(key) is not None]
                  for group in groups]
        non_empty = [v for v in values if v]
        if len(non_empty) == 2:
            p = mann_whitney(*non_empty)
            title += f"   p = {p:.3g}"
        elif len(non_empty) >= 3:
            p = kruskal_wallis(non_empty)
            if p is not None:
                title += f"   KW p = {p:.3g}"
        panels.append((key, title, values))
    return panels


def offsets(n):
    return [0.34 * ((i * .61803398875) % 1 - .5) if n > 1 else 0 for i in range(n)]


def vector_chart(panels, columns):
    """Standalone SVG fallback, using inclusive quartiles and 1.5 IQR whiskers."""
    width = max(300, 75 + len(panels[0][2]) * 43)
    parts = [f'<svg role="img" viewBox="0 0 {columns * width} {250 * (len(panels) // columns)}" '
             'xmlns="http://www.w3.org/2000/svg" font-family="Arial, sans-serif" font-size="14" text-anchor="middle" fill="#17394b">']
    for i, (_, title, groups) in enumerate(panels):
        maximum = max((max(v) for v in groups if v), default=0) or 1
        parts.append(f'<g transform="translate({i % columns * width} {i // columns * 250})">'
                     f'<text x="{width / 2}" y="23" font-size="16">{escape(title)}</text>')
        def y(value):
            return 210 - 164 * value / maximum
        for tick in range(5):
            value = maximum * tick / 4
            parts.append(f'<path d="M65 {y(value)}H{width - 10}" stroke="#dbe4e6"/>'
                         f'<text x="60" text-anchor="end" y="{y(value)+5}">{value:.3g}</text>')
        for j, v in enumerate(groups):
            x = 65 + (j + .5) * (width - 75) / len(groups)
            color = COLORS[j % len(COLORS)]
            parts.append(f'<text x="{x}" y="234">G{j+1}</text>')
            if not v:
                continue
            q1, mid, q3 = quartiles(v)
            delta = (q3 - q1) * 1.5
            lo = min(a for a in v if a >= q1 - delta)
            hi = max(a for a in v if a <= q3 + delta)
            parts.append(f'<path stroke="{color}" d="M{x} {y(lo)}V{y(hi)} M{x-7} {y(lo)}h14 M{x-7} {y(hi)}h14"/>'
                         f'<rect x="{x-14}" y="{y(q3)}" width="28" height="{y(q1)-y(q3)}" '
                         f'fill="white" stroke="{color}"/><path stroke="{color}" stroke-width="3" '
                         f'd="M{x-14} {y(mid)}h28"/>')
            for point, dx in zip(v, offsets(len(v))):
                parts.append(f'<circle cx="{x+dx*65}" cy="{y(point)}" r="3" fill="{color}" opacity=".72"/>')
        parts.append("</g>")
    return "".join(parts) + "</svg>"


def chart(panels, columns, tier):
    try:
        import matplotlib as mpl
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_svg import FigureCanvasSVG
    except ImportError:
        return vector_chart(panels, columns)
    rows = len(panels) // columns
    with mpl.rc_context({"svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 12, "svg.hashsalt": tier}):
        fig = Figure(figsize=(columns * max(3.65, len(panels[0][2]) * .52 + 1), rows * 3.1),
                     layout="constrained")
        canvas = FigureCanvasSVG(fig)
        for ax, (_, title, groups) in zip(fig.subplots(rows, columns, squeeze=False).flat, panels):
            ax.set_title(title, fontsize=13, pad=10)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="y", color="#dbe4e6")
            ax.set_axisbelow(True)
            for j, values in enumerate(groups):
                if not values:
                    continue
                color = COLORS[j % len(COLORS)]
                ax.boxplot(values, positions=[j], widths=.54, showfliers=False,
                           patch_artist=True, boxprops=dict(facecolor=color+"20", edgecolor=color),
                           medianprops=dict(color=color, linewidth=2),
                           whiskerprops=dict(color=color), capprops=dict(color=color))
                ax.scatter([j + dx for dx in offsets(len(values))], values,
                           color=color, alpha=.75, s=23, edgecolors="white", linewidths=.4, zorder=3)
            ax.set_xticks(range(len(groups)), [f"G{i+1}" for i in range(len(groups))])
            ax.set_xlim(-.55, len(groups) - .45)
            ax.set_ylim(0, 1.12 * (max((max(v) for v in groups if v), default=0) or 1))
        buf = io.StringIO()
        canvas.print_svg(buf, metadata={"Date": None})
        svg = buf.getvalue()
        return re.sub(r'<metadata>.*?</metadata>', '', svg[svg.index("<svg"):], flags=re.S)


def comparisons(images, names):
    parts = ['<p>按视野统计。箱体覆盖第 25 至 75 百分位，中线为中位数，须线延至 1.5 倍四分位距内最远的观测值。空组不绘点。</p>']
    for number, (tier, name) in enumerate(TIERS.items(), 1):
        rows = [r for r in images if r["tier"] == tier]
        if not rows:
            continue
        low = tier == "low_mag"
        groups = sorted({r["group"] for r in rows})
        panels = panels_for(rows, groups, low)
        if len(groups) >= 2:
            heading = "细胞面积、核面积与核质比" if low else "主要细胞器密度与面积占比"
            legend = "".join(f'<span style="color:{COLORS[j % len(COLORS)]}">● G{j+1} {fmt(g)}</span>　'
                             for j, g in enumerate(groups))
            key, _, values = panels[-1 if low else 0]
            medians = "，".join(f"G{j+1} 为 {stats.median(v):.3g}" for j, v in enumerate(values) if v)
            conclusion = f"{names[key]}中位数，{medians}。" if medians else "分母无效，无法比较核质比。"
            stat_note = ("多组总体比较采用 Kruskal-Wallis 检验（KW p 值，未经两两多重校正），详细两两比较请使用 Prism 汇总表执行 Dunn 检验。"
                         if len(groups) >= 3 else
                         "双侧 Mann-Whitney U 检验用于两组比较，p 值未经多重校正。")
            guide = [
                ("坐标与图例", "横轴为分组，纵轴见各面板标题。彩色点各代表一张图。"),
                ("读图步骤", "先看细胞与核面积，再比较 N/C 的中线和离散程度。" if low else
                 "按总标注数选取至多三类。先横向比较上排每 10 μm² 的数量，再看下排同类面积占比。"),
                ("核心结论", conclusion),
                ("留意边界", stat_note + ("重复视野可能相关。" if low else
                 "密度按视野面积归一化，区域标注计多边形数，切面方向和取景均可影响结果。"))]
            parts.extend([f'<figure class="fig-block"><h3>图 {number}　{name}{heading}</h3>',
                          legend, chart(panels, len(panels) if low else len(panels)//2, tier),
                          '<figcaption class="fig-guide">'])
            for label, text in guide:
                parts.append(f'<div><b>{label}</b>　{escape(text)}</div>')
            parts.append('</figcaption></figure>')
        summary = []
        for key, _, values in panels:
            for group, v in zip(groups, values):
                q1, median, q3 = quartiles(v) if v else (None, None, None)
                summary.append((names[key], group, len(v), median, q1, q3,
                                q3 - q1 if v else None))
        parts.append(f"<h3>{name}分组汇总</h3>" + table(
            ["指标", "组别", "有效图数", "中位数", "Q1", "Q3", "四分位距"], summary))
    return "".join(parts)


def image_key(value):
    return Path(str(value).replace("\\", "/")).with_suffix("").as_posix().casefold()


def vlm_records(folder):
    if not folder:
        return []
    manifest = folder / "vlm_triage_manifest.json"
    data = read_labelme_json(manifest) if manifest.exists() else []
    records, known = [], set()

    def visit(item, image="", card=""):
        if isinstance(item, list):
            for child in item:
                visit(child, image, card)
            return
        if not isinstance(item, dict):
            return
        def first(keys):
            return next((str(item[k]) for k in keys if isinstance(item.get(k), (str, int))), "")
        image = first(("rel_path", "source_path", "image", "image_path", "image_name",
                       "image_stem", "stem", "json_path", "imagePath")) or image
        card = first(("card", "card_path", "card_relpath", "card_file", "card_filename",
                      "vlm_card", "filename")) or card
        card = Path(card.replace("\\", "/")).name if card else ""
        number = first(("shape_id", "object_id", "shape_no"))
        if not number and type(item.get("shape_index")) is int:
            number = str(item["shape_index"] + 1)
        label = first(("label",))
        conf = item.get("confidence") if isinstance(item.get("confidence"), (int, float)) else None
        # Only capture genuine human/VLM audit notes, never raw JSON metadata keys.
        custom_note = first(("vlm_note", "audit_note", "note"))
        if custom_note and (custom_note.startswith("ai|") or custom_note.lower() in NOTE_CN):
            custom_note = ""
        if card or number or (image and custom_note):
            records.append(dict(image=image, number=number.lstrip("#"), card=card,
                                label=label, confidence=conf, note=custom_note))
            if card:
                known.add(card)
        for key, value in item.items():
            if isinstance(value, (dict, list)):
                visit(value, key if key.lower().endswith((".tif", ".png", ".json")) else image, card)

    visit(data)
    for path in sorted((folder / "vlm_cards").glob("*.jpg")):
        if path.name not in known:
            records.append(dict(image="", number="", card=path.name, label="", confidence=None, note=""))
    return records


SPECIAL = {"DMS", "DMS_candidate", "MVB", "Ly", "GA"}
PRIO_ORDER = {"DMS": 0, "DMS_candidate": 1, "Ly": 2, "GA": 3, "MVB": 4}


def is_priority_item(o):
    """High-leverage items for Section 04 executive triage (no 1,500-row routine dump)."""
    desc = str(o.get("description") or "")
    if o["label"] in ("DMS", "DMS_candidate", "Ly", "GA"):
        return True
    if "vlm=" in desc or "已人工复核" in desc or "未计入定量" in desc or o.get("vlm_note"):
        return True
    return False


def review_section(objects, folder, records):
    priority = [o for o in objects if is_priority_item(o)]
    mvbs = sorted([o for o in objects if o["label"] == "MVB" and o not in priority],
                  key=lambda x: -(x["confidence"] or 0))[:12]
    selected = priority + mvbs
    selected.sort(key=lambda o: (PRIO_ORDER.get(o["label"], 5), -(o["confidence"] or 0), o["image"], o["object_id"]))

    rows = []
    for o in selected:
        lbl_txt = f'{LABEL_CN.get(o["label"], o["label"])}（{o["label"]}）'
        conf_txt = "—" if o["confidence"] is None else f'{o["confidence"]:.2f}'
        size_txt = fmt_area_size(o)
        note_txt = o.get("vlm_note") or human_note(o, verbose=True)
        rows.append((o["image"], f'#{o["object_id"]}', lbl_txt, conf_txt, size_txt, note_txt))

    parts = [
        '<p>本表仅聚焦需要重点确认的关键结构（全部 DMS 候选、已复核修正项、溶酶体、高尔基体及高置信多泡体），其余常规线粒体与颗粒可在下方图册直接看编号，完整明细见 Excel 汇总表。</p>',
        '<h3>专题复核清单（共 ' + str(len(rows)) + ' 项）</h3>',
        table(["图像路径", "编号", "类别", "把握度", "尺寸", "中文判读说明"], rows),
    ]
    if records and folder:
        ranked = sorted(
            [r for r in records if r["card"] and (folder / "vlm_cards" / r["card"]).is_file()],
            key=lambda r: (PRIO_ORDER.get(r["label"], 9), 0 if r["note"] else 1, -(r["confidence"] or 0))
        )
        shown, cards_html = set(), []
        for r in ranked:
            if r["card"] in shown or len(shown) >= 18:
                continue
            shown.add(r["card"])
            lbl = LABEL_CN.get(r["label"], r["label"]) if r["label"] else "难例"
            head = f'{fmt(r["image"] or r["card"])}　#{fmt(r["number"])}　{fmt(lbl)}' if r["number"] else fmt(r["card"])
            sub = f'<div class="card-note">{fmt(r["note"])}</div>' if r["note"] else ""
            cards_html.append(f'<article>{asset(folder / "vlm_cards", r["card"])}<div class="meta-line"><strong>{head}</strong></div>{sub}</article>')
        if cards_html:
            parts.append('<h3>重点难例双视图核查（左：局部高清放大，右：全图红框定位）</h3>'
                         '<p>已优先展示全部 DMS 候选、溶酶体、高尔基体及代表性多泡体，点击可放大细看。</p>'
                         '<div class="gallery">' + "".join(cards_html) + '</div>')
    return "".join(parts)


def gallery(profile, fields, focus, caveats):
    parts = ['<p>点击任意图片可全屏放大查看。下方编号与图上彩色框数字一一对应，橙色徽章提示建议留意复核。</p><div class="legend-bar">']
    for label, info in profile["labels"].items():
        color = "#%02x%02x%02x" % tuple(info["color"])
        cn = LABEL_CN.get(label, label)
        parts.append(f'<span class="legend"><i style="background:{color}"></i>{escape(cn)}（{escape(label)}）</span>')
    parts.append('</div>')
    for row, items, encoded in fields:
        path = row["image"]
        group = fmt(row["group"])
        mag = f'{row["magnification"]:g}'
        flags = [flag for flag, enabled in (
            ("review", any(is_priority_item(o) for o in items)),
            ("dms", any(o["label"] in ("DMS", "DMS_candidate") for o in items)),
            ("note", path in caveats)) if enabled]
        parts.append(f'<article class="field" data-group="{group}" data-mag="{mag}" data-flags="{" ".join(flags)}">'
                     f'<div class="field-head"><h3>{fmt(path)}</h3>'
                     f'<span class="field-meta">{group}　{TIERS[row["tier"]]} {mag}×　'
                     f'{row["pixel_size_nm"]:.2f} nm/px　共 {len(items)} 个对象</span></div>')
        if path in caveats:
            parts.append(f'<div class="alert-bar">质控提示：{fmt(human_qc_reason(caveats[path]))}</div>')
        parts.append(image_tag(encoded, path))
        parts.append('<div class="chip-grid">')
        special_notes = []
        for o in items:
            color = "#%02x%02x%02x" % tuple(profile["labels"].get(o["label"], {}).get("color", [120, 120, 120]))
            cn = LABEL_CN.get(o["label"], o["label"])
            size_txt = fmt_area_size(o)
            highlight = is_priority_item(o) or o["label"] == "MVB"
            cls = ' class="chip chip-warn"' if highlight else ' class="chip"'
            parts.append(f'<span{cls}><i style="background:{color}"></i>'
                         f'<b>#{o["object_id"]} {escape(cn)}</b>（{escape(o["label"])}） {size_txt}</span>')
            note = o.get("vlm_note") or human_note(o, verbose=False)
            if note and (highlight or "vlm=" in str(o.get("description") or "") or "未计入定量" in note or "人工" in note):
                special_notes.append(f'<li><b>#{o["object_id"]} {escape(cn)}：</b>{fmt(note)}</li>')
        parts.append('</div>')
        if special_notes:
            parts.append('<ul class="note-list">' + "".join(special_notes) + '</ul>')
        parts.append('</article>')
    return "".join(parts)


STYLE = """
@font-face{font-family:"ReportCJK";src:local("Microsoft YaHei"),local("微软雅黑"),local("PingFang SC");
 unicode-range:U+2018-2019, U+201C-201D, U+2014, U+2026, U+3000-303F, U+4E00-9FFF, U+FF00-FFEF}
@font-face{font-family:"ReportLatin";src:local("Arial"),local("Helvetica Neue"),local("Liberation Sans");
 unicode-range:U+0000-00FF, U+0100-024F, U+2013, U+2200-22FF}
:root{--font-main:"ReportCJK","ReportLatin","Arial","Microsoft YaHei","微软雅黑",sans-serif;
 --ink:#1d2b36;--muted:#526471;--sea:#0f766e;--line:#d8e2e6;scroll-padding-top:86px}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f4f7f8;font:15px/1.65 var(--font-main)}
.layout{max-width:1420px;margin:auto;display:grid;grid-template-columns:210px minmax(0,1fr);gap:28px;padding:0 28px 60px}
nav{align-self:start;position:sticky;top:24px;border-left:2px solid var(--line);padding-left:14px}
nav a{display:block;padding:8px 0;font-size:14px;text-decoration:none;color:var(--ink)}
nav a:hover,b,h2{color:var(--sea)}
header{background:#123846;color:#fff;padding:24px 28px;border-top:5px solid #2dd4bf;border-radius:6px}
header .sub{font-size:13px;opacity:.85;letter-spacing:.03em}
h1,h2,h3{line-height:1.35;margin:0 0 8px}
h1{font-size:26px;margin-top:6px;font-weight:700}
h2{font-size:20px;margin:32px 0 12px;border-bottom:2px solid var(--line);padding-bottom:6px}
h3{font-size:16px;margin:14px 0 8px}p{margin:6px 0}
.toolbar{position:sticky;top:0;z-index:3;background:#f4f7f8;display:flex;align-items:center;
 gap:8px;flex-wrap:wrap;padding:10px 0;font-size:14px;border-bottom:1px solid var(--line)}
button,select{font:inherit;border:1px solid var(--line);border-radius:5px;padding:6px 10px;background:#fff;color:var(--ink)}
button{background:var(--sea);color:#fff;border-color:var(--sea);cursor:pointer;font-weight:600}
.kpi,.gallery,.fig-guide{display:grid;gap:12px;margin:12px 0}
.kpi{grid-template-columns:repeat(auto-fit,minmax(130px,1fr))}
.gallery{grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}
.kpi div,.guide,article,figure,.box,.equations{background:#fff;border:1px solid var(--line);padding:14px 16px;border-radius:8px;margin:10px 0}
.kpi div{font-size:13px;color:var(--muted)}
.kpi b{display:block;font-size:26px;margin-top:4px;color:var(--sea)}
.guide{background:#ecfdf5;border-left:4px solid var(--sea)}
.guide h3,article h3,figure h3{margin-top:0}
.cmd-list{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.cmd-list span{background:#fff;border:1px solid #a7f3d0;padding:4px 10px;border-radius:5px;font-size:13.5px}
.field-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:6px}
.field-meta{font-size:13.5px;color:var(--muted)}
.meta-line{font-size:13.5px;margin-top:6px;word-break:break-word}
.metrics-line{font-size:12.5px;color:var(--muted);margin:2px 0}
.card-note{font-size:13px;color:#9a3412;margin-top:4px}
.alert-bar{background:#fff7ed;border-left:4px solid #ea580c;color:#9a3412;padding:6px 10px;border-radius:4px;font-size:13.5px;margin:6px 0}
.danger{color:#b91c1c;font-size:13px;font-weight:600;margin-top:4px}
.legend-bar{display:flex;flex-wrap:wrap;gap:8px 14px;margin:8px 0 12px;font-size:13.5px}
.legend{display:inline-flex;align-items:center}
.legend i,.chip i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;flex-shrink:0}
.chip-grid{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chip{display:inline-flex;align-items:center;font-size:13px;padding:3px 9px;border-radius:999px;background:#f8fafc;border:1px solid var(--line);white-space:nowrap}
.chip-warn{background:#fff7ed;border-color:#fdba74;color:#9a3412}
.chip-warn b{color:#9a3412}
.note-list{margin:8px 0 0;padding-left:20px;font-size:13.5px;color:#334155}
.note-list li{margin:3px 0}
.box{overflow-x:auto;padding:0}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#e6f4f1;font-weight:600;white-space:nowrap}
tbody tr:nth-child(even){background:#f8fafb}
td:not(:last-child){white-space:nowrap}
td:last-child{min-width:220px}
img,svg{display:block;width:100%;height:auto;margin:8px auto;border-radius:4px}
svg text{font-family:var(--font-main)!important}
img{cursor:zoom-in}
.fig-guide{font-size:14px;grid-template-columns:1fr 1fr;border-top:1px solid var(--line);padding-top:10px}
.equations{display:flex;flex-wrap:wrap;justify-content:space-around;gap:18px;font-size:14.5px}
.eq-display{display:flex;align-items:center;gap:8px}.eq-var{font-style:italic}
.eq-frac{display:inline-grid;text-align:center}.eq-frac span:first-child{border-bottom:1px solid}
dialog{padding:0;background:#0b1f29;max-width:none;max-height:none;width:100vw;height:100vh;border:0}
dialog img{height:100%;object-fit:contain;margin:0}dialog img.zoom{width:180%;height:auto;cursor:zoom-out}
dialog button{position:fixed;top:12px;right:24px;z-index:5}
@media(max-width:860px){
.layout{display:block;padding:0 14px 40px}nav{position:static;margin-top:12px}nav a{display:inline-block;margin-right:12px}
.fig-guide{display:block}.toolbar{position:static}
}
@page{size:A4;margin:12mm 11mm}
@media print{
*{print-color-adjust:exact;-webkit-print-color-adjust:exact}
body{background:#fff;font-size:9.5pt}.layout,main{display:block;width:100%;padding:0}
nav,.toolbar,button,dialog,dialog::backdrop{display:none!important}
.field.filtered,.field{display:block!important}.filtered{visibility:visible}
h2,h3{break-after:avoid}article,table,tr,figure,.guide{break-inside:avoid}
.box{overflow:visible}table,.fig-guide,.note-list{font-size:8.5pt}th,td{padding:4px 6px}
.chip{font-size:8pt;padding:2px 6px}
.kpi{grid-template-columns:repeat(5,1fr)}.gallery{grid-template-columns:1fr 1fr}
article img{max-height:135mm;object-fit:contain}
header,article,figure,.kpi div{padding:8px 10px}h2{margin-top:14px}
}
@media screen{
.filtered{display:none}
}
"""

SCRIPT = """
const fields = [...document.querySelectorAll('.field')];
const filters = [...document.querySelectorAll('.toolbar select')];
function filterGallery(){
  let count = 0;
  for (const field of fields) {
    const [group, mag, flag] = filters.map(x => x.value);
    const keep = (!group || group === field.dataset.group) && (!mag || mag === field.dataset.mag)
      && (!flag || field.dataset.flags.split(' ').includes(flag));
    field.classList.toggle('filtered', !keep);
    if (keep) count++;
  }
  document.querySelector('output').textContent = count + ' / ' + fields.length + ' 张';
}
filters.forEach(x => x.addEventListener('change',filterGallery));
filterGallery();
const light = document.querySelector('dialog');
const enlarged = light.querySelector('img');
for (const img of document.querySelectorAll('main img')){
  img.onclick = () => {
    enlarged.src = img.src;
    enlarged.alt = img.alt;
    enlarged.className = '';
    light.showModal();
    light.scrollTo(0,0);
  };
  img.onkeydown = e => { if(e.key === 'Enter') img.click(); };
}
enlarged.onclick = () => enlarged.classList.toggle('zoom');
light.querySelector('button').onclick = () => light.close();
"""


EQUATIONS = """
<div class="equations">
<div class="eq-display"><span class="eq-var">N/C</span> =
<span class="eq-frac"><span>核总面积</span><span>细胞面积 − 核总面积</span></span></div>
<div class="eq-display">面积占比 =
<span class="eq-frac"><span>同类总面积</span><span>有效视野面积</span></span> × 100%</div>
<div class="eq-display">密度 =
<span class="eq-frac"><span>同类数量</span><span>有效视野面积</span></span> × 10 μm²</div>
</div>
"""

GUIDE = """
<div class="guide"><h3>如何在对话中直接调整标注（不用打开 labelme）</h3>
<p>看到需要增删改的框，直接把图片名和图上的 #编号 发给我即可，例如：</p>
<div class="cmd-list"><span>删除 KP-_x15.0k_0003 #4</span><span>将 NC/nc-_x5.0k_0099 #3 改为 DMS</span><span>确认 KP-_x15.0k_0003 #2</span><span>剔除 NC/nc-_x5.0k_0078</span></div>
<p>我会自动改好底层标注并重新生成新版 HTML、PDF 和 Excel 汇总表。</p></div>
"""

REFERENCES = """
<p><b>DMS 判读边界：</b>单张 5,000× 二维切片难以证实膜网三维连续性，证据不足时统一归入“疑似分界膜系统”（DMS_candidate），统计时与确诊 DMS 分开列示。</p>
<p><b>颗粒判读边界：</b>多泡体（MVB）看腔内小泡，溶酶体（Ly）看杂乱致密或髓鞘样膜卷；仅凭形态不能替代免疫电镜分子定位。</p>
<table><thead><tr><th>文献</th><th>核心依据</th><th>出处</th></tr></thead><tbody>
<tr><td>Eckly 2014</td><td>巨核细胞 DMS 的核周起源、质膜连续性与三维网络特征</td><td>Blood，PMID 24152908</td></tr>
<tr><td>Schulze 2006</td><td>DMS 膜脂富集特征与血小板膜储备机制</td><td>Blood，PMID 16434494</td></tr>
<tr><td>Heijnen 1998</td><td>多泡体（MVB I / II）成熟为血小板 α 颗粒的形态谱系</td><td>Blood，PMID 9516129</td></tr>
</tbody></table>
<p><b>下一步建议：</b>先浏览第 02 节剔除画廊和第 04 节专题复核表，若需恢复、剔除或改标，直接发给我即可一键更新。</p>
"""


def match_audit(fields, rows, records):
    # Never transfer an unqualified note to multiple images sharing a basename.
    by_path = {image_key(r["image"]): (r["image"], objects) for r, objects, _ in fields}
    by_name = defaultdict(list)
    for key in by_path:
        by_name[Path(key).name].append(key)

    def find(image):
        key = image_key(image)
        candidates = by_name[Path(key).name]
        if key not in by_path and len(candidates) == 1:
            key = candidates[0]
        return by_path.get(key, (None, []))

    caveats = {}
    for row in rows:
        if row["final_status"] == "PASS_WITH_CAVEAT":
            name, _ = find(row["rel_path"])
            if name:
                caveats[name] = row["final_reason"]
    for rec in records:
        image, number, note = rec["image"], rec["number"], rec["note"]
        if image and number.isdecimal() and note:
            _, objects = find(image)
            if 1 <= int(number) <= len(objects):
                objects[int(number) - 1]["vlm_note"] = note
    return caveats


def report(output, args, profile, fields, names):
    images = [row for row, _, _ in fields]
    objects = [o for _, items, _ in fields for o in items]
    rows = read_labelme_json(args.qc_audit) if args.qc_audit else []
    records = vlm_records(args.vlm_cards_dir)
    caveats = match_audit(fields, rows, records)
    threshold = profile["review_confidence_threshold"]

    def focus(o):
        return o["needs_review"] or ("|已人工复核" not in o["description"] and
            (o["label"] in SPECIAL or o["confidence"] is not None and o["confidence"] < threshold))

    priority_count = sum(1 for o in objects if is_priority_item(o)) + min(
        12, sum(1 for o in objects if o["label"] == "MVB" and not is_priority_item(o)))

    sections = [("summary", "核心结论与调整指南"), ("qc", "图像初审与剔除记录"),
                ("groups", "分组定量形态学对比"), ("focus", "重点难例与 DMS 复核"),
                ("gallery", "逐图编号标注图册"), ("methods", "判读边界与参考文献")]
    nav, headings = [], {}
    for n, (anchor, name) in enumerate(sections, 1):
        if anchor == "qc" and not args.qc_audit:
            continue
        nav.append(f'<a href="#{anchor}">{n:02d}　{name}</a>')
        headings[anchor] = f'<h2 id="{anchor}">{n:02d}　{name}</h2>'
    title = fmt(args.title)
    parts = [f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
             f'<meta name="viewport" content="width=device-width,initial-scale=1">'
             f'<title>{title}</title><style>{STYLE}</style></head><body><div class="layout">'
             '<nav><b>TEM / MK 审校目录</b>', *nav, '</nav><main>',
             '<div class="toolbar"><button onclick="window.print()">打印 / 导出 PDF</button>图册筛选：']
    for label, values in [("分组", sorted({r["group"] for r in images})),
                          ("倍率", sorted({r["magnification"] for r in images}))]:
        parts.append(f'<select aria-label="{label}"><option value="">全部{label}</option>')
        for value in values:
            display = fmt(value) if label == "分组" else f"{value:g}"
            parts.append(f'<option value="{display}">{display}</option>')
        parts.append("</select>")
    parts.append('<select aria-label="仅看"><option value="">全部图像</option>'
                 '<option value="review">仅看含重点难例图</option><option value="dms">仅看含 DMS 候选图</option>'
                 '<option value="note">仅看带质控附注图</option></select><output></output></div>'
                 f'<header><div class="sub">巨核细胞透射电镜　形态学定量与人工审校</div><h1>{title}</h1></header>')
    cards = [("初审总图", len(rows) if args.qc_audit else "—"),
             ("质控剔除", sum(r["final_status"] == "EXCLUDE" for r in rows) if args.qc_audit else "—"),
             ("纳入标注", len(images)), ("识别对象总数", len(objects)), ("专题复核项", priority_count)]
    counts = Counter(o["label"] for o in objects)
    ratios = [r["nc_ratio"] for r in images if r.get("nc_ratio") is not None]
    parts.extend([headings["summary"], '<div class="kpi">',
                  *(f'<div>{k}<b>{v}</b></div>' for k, v in cards), '</div>',
                  f'<p><b>低倍全细胞概览：</b>共 {len(ratios)} 个有效有核视野，核质比（N/C）中位数为 {fmt(round(stats.median(ratios), 3) if ratios else None)}。</p>',
                  f'<p><b>膜系统检出：</b>确诊 DMS {counts["DMS"]} 处，疑似 DMS 候选 {counts["DMS_candidate"]} 处；高优先级难例已单独汇总于第 04 节。</p>', GUIDE])
    if args.qc_audit:
        parts.extend([headings["qc"], qc_section(args.qc_audit, rows)])
    parts.extend([headings["groups"], EQUATIONS,
                  '<p>注：面积与等效直径均按各图实测比例尺（nm/px）换算，未检出类别计零；完整逐对象原始明细见配套 Excel 工作簿。</p>',
                  comparisons(images, names), headings["focus"], review_section(objects, args.vlm_cards_dir, records),
                  headings["gallery"], gallery(profile, fields, focus, caveats),
                  headings["methods"], REFERENCES, '</main></div>',
                  '<dialog><button>关闭（Esc）</button><img alt="放大查看"></dialog>',
                  f'<script>{SCRIPT}</script></body></html>'])
    document = "\n".join(parts).replace("\u00b7", "，")
    (output / "review_report.html").write_text(document, encoding="utf-8")


def browsers():
    for executable, vendor in (("msedge.exe", "Microsoft/Edge"), ("chrome.exe", "Google/Chrome")):
        found = shutil.which(executable)
        if found:
            yield Path(found)
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if key in os.environ:
                path = Path(os.environ[key]) / vendor / "Application" / executable
                if path.is_file():
                    yield path


def export_pdf(output):
    pdf = output / "review_report.pdf"
    error = "找不到 Edge 或 Chrome"
    for browser in dict.fromkeys(browsers()):
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
                before = pdf.stat().st_mtime_ns if pdf.exists() else None
                result = subprocess.run([str(browser), "--headless=new", "--disable-gpu",
                    "--no-pdf-header-footer", "--no-first-run", f"--user-data-dir={temp}",
                    f"--print-to-pdf={pdf}", (output / "review_report.html").as_uri()],
                    capture_output=True, timeout=180)
                if not result.returncode and pdf.is_file() and pdf.stat().st_mtime_ns != before:
                    with pdf.open("rb") as stream:
                        if stream.read(5) == b"%PDF-":
                            print(f"PDF: {pdf}")
                            return
                error = f"{browser.name} 未生成有效 PDF（退出码 {result.returncode}）"
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
    print(f"PDF 导出失败，{error}。请打开 review_report.html 点击“打印 / 导出 PDF”。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--title", default="巨核细胞 TEM 形态学审校报告")
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--qc-audit", type=Path)
    parser.add_argument("--vlm-cards-dir", type=Path)
    parser.add_argument("--export-pdf", action="store_true")
    parser.add_argument("--thumb-width", type=int, default=960)
    args = parser.parse_args()
    if args.thumb_width < 1:
        parser.error("--thumb-width must be positive")
    root, output = batch_dirs(args)
    profile = load_profile(args.profile)
    names = metric_names(profile)
    sources = ImageSources(root, args.images_root)
    fields = []
    for path in sorted(root.rglob("*.json")):
        if "_excluded_jsons" in path.relative_to(root).parts or path.name.lower() in (
                "manifest.json", "vlm_triage_manifest.json", "qc_audit.json"):
            continue
        data = read_labelme_json(path)
        if isinstance(data, dict) and isinstance(data.get("shapes"), list):
            fields.append(process_image(path, data, sources, profile, args.thumb_width))
    if not fields:
        parser.error("No LabelMe annotations found")
    images = [row for row, _, _ in fields]
    objects = [o for _, items, _ in fields for o in items]
    exports(output, images, objects, names)
    report(output, args, profile, fields, names)
    print(f"Quantified {len(images)} fields, {len(objects)} objects: {output}")
    if args.export_pdf:
        export_pdf(output)


if __name__ == "__main__":
    main()
