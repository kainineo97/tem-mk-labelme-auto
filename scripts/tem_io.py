"""Shared TEM calibration, image conversion and LabelMe polygon I/O (x, y order)."""
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / "profiles" / "mk_tem.yaml"


def load_profile(path=DEFAULT_PROFILE):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def batch_dirs(args):
    root, output = args.input_dir.resolve(), args.output_dir.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Input and output directories must be separate, non-nested trees")
    output.mkdir(parents=True, exist_ok=True)
    return root, output


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _sidecar(path):
    if not path.exists():
        return {}
    data = path.read_bytes()
    encodings = ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else (
        "utf-8-sig", "gb18030", "cp932", "latin1"
    )
    for encoding in encodings:
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Cannot decode {path}")
    fields = {}
    for line in text.splitlines():
        pair = re.match(r"^\s*\$?(\w+)\s*(?:=|:|\t)\s*(.*?)\s*$", line)
        if pair:
            fields[pair[1].lower()] = pair[2].strip('"')
    return fields


def _number(value):
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
                      value.replace(",", ""))
    if match:
        return float(match[0])
    return None


def parse_tem_metadata(tif_path, profile):
    """Prefer sidecar calibration. Never interpolate an unlisted magnification."""
    path = Path(tif_path)
    if not isinstance(profile, dict):
        profile = load_profile(profile)
    fields = _sidecar(path.with_suffix(".txt"))
    mag_text = fields.get("magnification", "").lower()
    mag = _number(mag_text)
    if mag is not None:
        mag *= 1000 if "k" in mag_text else 1
    else:
        match = re.search(r"_x([0-9.]+)k(?:_|$)", path.stem, re.I)
        if match:
            mag = float(match[1]) * 1000
    if mag is not None and mag <= 0:
        raise ValueError(f"Invalid Magnification for {path}")

    px_text = fields.get("pixelsize", "").lower()
    pixel = _number(px_text)
    source = "sidecar"
    if pixel is None:
        pixel = profile["pixel_size_nm_by_mag"].get(mag)
        source = "profile" if pixel is not None else "unknown"
    elif re.search(r"[µμu]m", px_text):
        pixel *= 1000
    elif "pm" in px_text:
        pixel /= 1000
    if pixel is not None and (not math.isfinite(pixel) or pixel <= 0):
        raise ValueError(f"Invalid PixelSize for {path}")

    size = re.findall(r"\d+", fields.get("datasize", ""))
    width, height = (map(int, size[:2]) if len(size) >= 2 else
                     (profile["full_width"], profile["full_height"]))
    return dict(pixel_size_nm=pixel, magnification=mag, scale_source=source,
                data_size=[width, height], width=width, height=height,
                date=fields.get("date", ""), sample_name=fields.get("samplename", ""),
                accelerating_voltage=fields.get("acceleratingvoltage", ""))


def image_tier(mag, profile):
    tiers = profile["tiers"]
    if mag and mag <= tiers["low_mag"]["max_mag"]:
        return "low_mag"
    if mag and mag >= tiers["high_mag"]["min_mag"]:
        return "high_mag"
    raise ValueError(f"Missing or unclassified magnification: {mag}")


def image_group(path, root):
    path = Path(path)
    # Prefer an explicit sample identifier, including replicates such as KP457-2.
    for name in (path.parent.name, path.stem):
        match = re.match(r"(NC|KP\d+)(-\d+)?(?=[_\s.-]|$)", name, re.I)
        if match:
            return match[0].upper()
    if path.parent != Path(root):
        return path.parent.name
    return re.split(r"[_\s]", path.stem)[0] or path.parent.name


def load_tem_16bit_normalized(tif_path, active_height=3840, p_low=0.5, p_high=99.5,
                              downsample=1):
    """Return the cropped active field as a uint8 array, in (height, width) order."""
    if not (0 <= p_low < p_high <= 100) or active_height < 1:
        raise ValueError("Invalid percentile bounds or active height")
    if not isinstance(downsample, int) or downsample < 1:
        raise ValueError("downsample must be a positive integer")
    with Image.open(tif_path) as image:
        height = min(image.height, active_height)
        width = image.width
        pixels = np.asarray(image.crop((0, 0, width, height)))
    if pixels.ndim != 2:
        raise ValueError(f"Expected grayscale image: {tif_path}")
    low, high = np.percentile(pixels, (p_low, p_high))
    if high <= low:
        low, high = pixels.min(), pixels.max()
    scaled = pixels.astype(np.float32)
    scaled -= float(low)
    scaled *= 255.0 / max(1e-12, float(high) - float(low))
    result = np.rint(scaled.clip(0, 255)).astype(np.uint8)
    if downsample == 1:
        return result
    size = (width // downsample, height // downsample)
    if min(size) < 1:
        raise ValueError("downsample exceeds image size")
    return np.asarray(Image.fromarray(result).resize(size, Image.Resampling.BOX))


def read_labelme_json(json_path):
    return json.loads(Path(json_path).read_text(encoding="utf-8-sig"))


def write_labelme_json(json_path, image_path, width, height, shapes, version="6.1.1",
                       flags=None, *, tem_metadata=None):
    data = dict(version=version, flags=flags or {}, shapes=shapes,
                imagePath=str(image_path).replace("\\", "/"), imageData=None,
                imageHeight=int(height), imageWidth=int(width))
    if tem_metadata is not None:
        # LabelMe preserves additional top-level fields as otherData.
        data["tem_metadata"] = tem_metadata
    path = Path(json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def _vertices(points):
    xy = np.asarray(points, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
        raise ValueError("Expected at least three finite (x, y) vertices")
    return xy


def make_shape(label, points, confidence=None, source="ai", note="", needs_review=False,
               extra_meta=None):
    parts = [source]
    if confidence is not None:
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        parts.append(f"conf={confidence:.2f}")
    meta = dict(extra_meta or {})
    diameter = meta.pop("eq_d_nm", None)
    if diameter is not None:
        parts.append(f"d={diameter:g}nm")
    parts.extend(f"{key}={value}" for key, value in meta.items())
    if note:
        parts.append(f"note={note}")
    return dict(label=label, points=_vertices(points).tolist(), group_id=None,
                description="|".join(parts), shape_type="polygon", mask=None,
                flags=dict(ai_generated=source.lower() == "ai", needs_review=bool(needs_review)))


def polygon_area_px(points):
    x, y = _vertices(points).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def polygon_equiv_diam_nm(points, pixel_size_nm):
    return 2 * math.sqrt(polygon_area_px(points) / math.pi) * pixel_size_nm


def rasterize_polygon(points, width, height):
    canvas = Image.new("1", (width, height))
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in _vertices(points)], fill=1)
    return np.asarray(canvas, dtype=bool)


def simplify_polygon(points, epsilon=2.0, max_points=120, min_points=6):
    """Simplify a closed boundary; LabelMe closes the last edge implicitly."""
    from skimage.measure import approximate_polygon

    xy = _vertices(points)
    if epsilon < 0 or max_points < 3 or min_points < 3:
        raise ValueError("Invalid polygon simplification settings")
    if np.array_equal(xy[0], xy[-1]):
        xy = xy[:-1]
    if len(xy) < 3:
        raise ValueError("Degenerate polygon")
    minimum = min(min_points, max_points, len(xy))
    closed = np.vstack((xy, xy[0]))
    reduced = approximate_polygon(closed, tolerance=epsilon)[:-1]
    if len(reduced) < 3:
        reduced = xy
    if len(reduced) > max_points:
        reduced = reduced[np.linspace(0, len(reduced), max_points, endpoint=False, dtype=int)]
    # Subdivide long edges to preserve corners when Douglas-Peucker yields few points.
    while len(reduced) < minimum:
        ends = np.roll(reduced, -1, axis=0)
        i = np.argmax(np.sum((ends - reduced) ** 2, axis=1))
        reduced = np.insert(reduced, i + 1, (reduced[i] + ends[i]) / 2, axis=0)
    return reduced.tolist()


def mask_to_polygons(binary_mask, scale=1.0, min_area_px=30, epsilon=2.0, max_points=120):
    """Filter components in mask pixels and return scaled external boundaries."""
    from scipy import ndimage
    from skimage.measure import find_contours

    mask = np.asarray(binary_mask, dtype=bool)
    if mask.ndim != 2 or scale <= 0:
        raise ValueError("Expected a 2D mask and a positive scale")
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    polygons = []
    for index, region in enumerate(ndimage.find_objects(labels), 1):
        if sizes[index] < min_area_px:
            continue
        tile = np.pad(labels[region] == index, 1)
        contours = find_contours(tile, 0.5)
        outer = max(contours, key=polygon_area_px)
        xy = outer[:, ::-1] + [region[1].start - 1, region[0].start - 1]
        xy = np.clip(xy, 0, np.array(mask.shape[::-1]) - 1)
        polygon = simplify_polygon(xy * scale, epsilon=epsilon, max_points=max_points)
        if polygon_area_px(polygon) > 0:
            polygons.append(polygon)
    return polygons
