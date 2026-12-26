"""Offline GPU backbones, compact masks and shared TEM training/IO utilities."""
import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import perimeter
from skimage.morphology import convex_hull_image

from tem_io import (DEFAULT_PROFILE, image_tier, load_profile, mask_to_polygons,
                    rasterize_polygon, read_labelme_json)

SAM_CKPT = Path(os.environ.get("SAM2_CKPT", "models/sam2.1_hiera_base_plus.pt"))
HUB = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch"))) / "hub"
DINO_REPO = HUB / "facebookresearch_dinov2_main"
DINO_WEIGHTS = HUB / "checkpoints" / "dinov2_vitb14_pretrain.pth"
DESC_NAMES = ("log_eq_d_nm area_um2 aspect_ratio solidity circularity extent mean_i "
              "std_i p05_i p10_i p25_i p50_i p75_i p90_i rim_minus_core ring_diff "
              "grad_mean grad_std").split()


def log(message):
    print(message, flush=True)


def gpu_device(device):
    import torch
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the imageprocess environment and GPU access.")
    return torch.device(device)


def tile_slices(h, w, th, tw):
    for y in (0, h - th):
        for x in (0, w - tw):
            yield slice(y, y + th), slice(x, x + tw)


def resize(gray, h, w, method=Image.Resampling.BILINEAR):
    return np.asarray(Image.fromarray(gray).resize((w, h), method))


def gradient(a):
    return np.hypot(ndi.sobel(a, axis=0), ndi.sobel(a, axis=1)) / 8


def patch_stats(gray, gh, gw):
    scaled = resize(gray, gh * 14, gw * 14).astype(np.float32) / 255

    def blocks(a):
        return a.reshape(gh, 14, gw, 14).transpose(0, 2, 1, 3).reshape(gh, gw, -1)

    b = blocks(scaled)
    p10, p90 = np.percentile(b, (10, 90), axis=-1)
    return np.stack([b.mean(-1), b.std(-1), p10, p90, blocks(gradient(scaled)).mean(-1),
                     (b >= .72).mean(-1)], axis=-1).astype(np.float32)


class DinoFeatureExtractor:
    def __init__(self, device="cuda"):
        import torch
        self.device = gpu_device(device)
        torch.hub.set_dir(str(HUB))
        log(f"Loading DINOv2 B/14 on {self.device}")
        if DINO_REPO.is_dir():
            self.model = torch.hub.load(str(DINO_REPO), "dinov2_vitb14", source="local").to(self.device).eval()
        else:
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(self.device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    def _forward(self, batch, key):
        import torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16,
                                                    enabled=self.device.type == "cuda"):
            x = torch.tensor(batch, device=self.device).float()[:, None] / 255
            # Broadcasting the one grayscale channel against the 3 ImageNet means.
            out = self.model.forward_features((x - self.mean) / self.std)
            return out[key].float().cpu().numpy()

    def extract_dense_grid(self, gray_u8, target_h=672, target_w=896, tiled=False):
        if target_h % 14 or target_w % 14 or min(target_h, target_w) < 14:
            raise ValueError("DINO dimensions must be positive multiples of 14")
        th, tw = target_h // 14, target_w // 14
        gh, gw = (th * 3 // 2, tw * 3 // 2) if tiled else (th, tw)
        frame = resize(gray_u8, gh * 14, gw * 14)
        feats = np.zeros((gh, gw, 768), np.float32)
        counts = np.zeros((gh, gw, 1), np.float32)
        windows = tile_slices(gh, gw, th, tw) if tiled else [(slice(0, gh), slice(0, gw))]
        for y, x in windows:
            tile = frame[y.start * 14:y.stop * 14, x.start * 14:x.stop * 14]
            tokens = self._forward(tile[None], "x_norm_patchtokens")
            feats[y, x] += tokens.reshape(th, tw, 768)
            counts[y, x] += 1
        return feats / counts, patch_stats(gray_u8, gh, gw)

    def extract_roi_embeddings(self, gray_u8, bboxes_xyxy, batch_size=64):
        """Half-open xyxy boxes. Limit each GPU pass to batch_size crops."""
        import torch
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        h, w = gray_u8.shape

        def crop(box, factor):
            x, y, u, v = box
            if u <= x or v <= y:
                raise ValueError(f"Empty ROI {box}")
            dx, dy = (u - x) * (factor - 1) / 2, (v - y) * (factor - 1) / 2
            region = gray_u8[max(0, math.floor(y - dy)):min(h, math.ceil(v + dy)),
                             max(0, math.floor(x - dx)):min(w, math.ceil(u + dx))]
            return resize(region, 224, 224)

        out = np.empty((2 * len(bboxes_xyxy), 768), np.float32)
        start = 0
        while start < len(out):
            stop = min(start + batch_size, len(out))
            batch = np.stack([crop(bboxes_xyxy[i // 2], (1.15, 2.2)[i % 2])
                              for i in range(start, stop)])
            try:
                out[start:stop] = self._forward(batch, "x_norm_clstoken")
                start = stop
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                log(f"Retrying DINO with {batch_size} crops")
                torch.cuda.empty_cache()
        return out.reshape(len(bboxes_xyxy), 1536)


class Sam2Helper:
    def __init__(self, ckpt_path=SAM_CKPT, device="cuda"):
        if (Path.cwd() / "sam2").is_dir() and not (Path.cwd() / "scripts").is_dir():
            raise RuntimeError("Launch outside the sam2 git checkout parent directory so Python imports the installed sam2 package")
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(ckpt_path)
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        self.device = gpu_device(device)
        log(f"Loading SAM2.1 {ckpt_path} on {self.device}")
        model = build_sam2("configs/sam2.1/sam2.1_hiera_b+.yaml", str(ckpt_path),
                           device=self.device)
        self.predictor = SAM2ImagePredictor(model)
        # Decode one RLE at a time. Filter small components on CPU after decoding.
        self.generator = SAM2AutomaticMaskGenerator(
            model, points_per_side=28, points_per_batch=16, pred_iou_thresh=.70,
            stability_score_thresh=.75, output_mode="uncompressed_rle")

    def proposals(self, gray):
        import torch
        from sam2.utils.amg import rle_to_mask
        h, w = gray.shape
        with torch.inference_mode():
            for i, (y, x) in enumerate(tile_slices(h, w, math.ceil(.58*h), math.ceil(.58*w)), 1):
                log(f"  SAM tile {i}/4")
                rgb = np.repeat(gray[y, x, None], 3, axis=2)
                while True:
                    try:
                        records = self.generator.generate(rgb)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if self.generator.points_per_batch <= 1:
                            raise
                        self.generator.predictor.reset_predictor()
                        self.generator.points_per_batch //= 2
                        log(f"  retrying SAM with {self.generator.points_per_batch} points/batch")
                        torch.cuda.empty_cache()
                for ann in records:
                    if ann["area"] >= 80:
                        yield rle_to_mask(ann["segmentation"]), x.start, y.start, float(ann["predicted_iou"])
                del records

    def refine_mask_with_sam2(self, rgb_u8, coarse_mask, neg_mask=None, min_iou_keep=.60,
                              *, image_ready=False):
        return refine_mask_with_sam2(self.predictor, rgb_u8, coarse_mask, neg_mask,
                                     min_iou_keep, image_ready=image_ready)


def refine_mask_with_sam2(predictor, rgb_u8, coarse_mask, neg_mask=None, min_iou_keep=.60,
                          *, image_ready=False):
    """Set image_ready only after set_image on this exact frame."""
    import torch
    coarse = np.asarray(coarse_mask, bool)
    if not coarse.any():
        return coarse
    y, x = ndi.find_objects(coarse.astype(np.uint8))[0]
    box = np.array([x.start, y.start, x.stop - 1, y.stop - 1], np.float32)
    dist = ndi.distance_transform_edt(np.pad(coarse[y, x], 1))[1:-1, 1:-1]
    py, px = np.unravel_index(dist.argmax(), dist.shape)
    pts = [[px + x.start, py + y.start]]
    h, w = coarse.shape
    pad = max(5, int(.12 * max(dist.shape)))
    for u, v in ((x.start-pad, y.start+py), (x.stop+pad, y.start+py),
                 (x.start+px, y.start-pad), (x.start+px, y.stop+pad)):
        u, v = min(w-1, max(0, u)), min(h-1, max(0, v))
        if not coarse[v, u] and (neg_mask is None or neg_mask[v, u]):
            pts.append([u, v])
    if len(pts) == 1:
        bg = ~coarse if neg_mask is None else ~coarse & neg_mask
        if bg.any():
            v, u = np.unravel_index(bg.argmax(), bg.shape)
            pts.append([u, v])
    with torch.inference_mode():
        if not image_ready:
            predictor.set_image(rgb_u8)
        masks, _, _ = predictor.predict(point_coords=np.array(pts, np.float32),
                                        point_labels=np.array([1] + [0]*(len(pts)-1), np.int32),
                                        box=box, multimask_output=True)
    best, threshold = coarse, min_iou_keep
    for mask in masks:
        mask = mask.astype(bool)
        overlap = (coarse & mask).sum() / (coarse | mask).sum()
        if overlap >= threshold:
            best, threshold = mask, overlap
    return best


def compute_mask_descriptors(gray_u8, mask, pixel_size_nm):
    """Return ordered float32 descriptors. Intensities use [0,1], rim is internal."""
    m = np.asarray(mask, bool)
    if m.shape != gray_u8.shape or not m.any() or not pixel_size_nm > 0:
        raise ValueError("Need a nonempty mask matching the calibrated grayscale image")
    y, x = ndi.find_objects(m.astype(np.uint8))[0]
    h, w = gray_u8.shape
    roi = (slice(max(y.start-4, 0), min(y.stop+4, h)),
           slice(max(x.start-4, 0), min(x.stop+4, w)))
    a, m = gray_u8[roi].astype(np.float32) / 255, m[roi]
    values = a[m]
    area = len(values)
    diameter = 2 * math.sqrt(area / math.pi) * pixel_size_nm
    coords = np.column_stack(np.nonzero(m))
    centered = coords - coords.mean(0)
    minor, major = np.linalg.eigvalsh(centered.T @ centered / area) + 1/12
    solidity = area / max(area, int(convex_hull_image(m).sum()))
    length = perimeter(m)
    extent = area / ((y.stop - y.start) * (x.stop - x.start))
    depth = ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    core = depth >= .55 * depth.max()
    rim = m & ~core
    ring = ndi.binary_dilation(m, iterations=3) & ~m
    grad = gradient(a)[m]
    return np.array([math.log(diameter), area * pixel_size_nm**2 / 1e6,
                     math.sqrt(major / minor), solidity,
                     min(1., 4*math.pi*area / max(1, length**2)), extent,
                     values.mean(), values.std(), *np.percentile(values, [5, 10, 25, 50, 75, 90]),
                     a[rim].mean() - a[core].mean() if rim.any() else 0.,
                     a[ring].mean() - values.mean() if ring.any() else 0.,
                     grad.mean(), grad.std()], np.float32)


def classify_granule_subtype(desc, eq_d_nm):
    """Heuristic scores for triage only. The size gate applies to both contrasts."""
    d = desc if isinstance(desc, dict) else dict(zip(DESC_NAMES, desc))
    dark = d["p05_i"] <= .16 + 1e-7 and d["mean_i"] <= .36 + 1e-7
    halo = d["rim_minus_core"] >= .07 - 1e-7 or d["p90_i"] - d["p10_i"] >= .30 - 1e-7
    if dark and halo and eq_d_nm <= 340:
        strong = d["p05_i"] < .13 and d["mean_i"] < .32 and eq_d_nm < 315
        return "dGr", .86 if strong else .62, not strong, "dense core with high contrast"
    uncertain = dark or halo or d["mean_i"] > .55
    return "aGr", .55 if uncertain else .82, uncertain, "atypical granule" if uncertain else "uniform granule"


@dataclass
class Region:
    """Cropped boolean mask at (x,y). Never allocate a full frame per proposal."""
    x: int
    y: int
    mask: np.ndarray
    label: str = ""
    score: float = 0.

    def __post_init__(self):
        h, w = self.mask.shape
        self.box = (self.x, self.y, self.x+w, self.y+h)
        self.roi = (slice(self.y, self.y+h), slice(self.x, self.x+w))
        self.area = int(self.mask.sum())

    def describe(self, gray, px):
        x, y, u, v = self.box
        left, top = max(0, x-4), max(0, y-4)
        tile = gray[top:v+4, left:u+4]
        m = np.zeros(tile.shape, bool)
        m[y-top:v-top, x-left:u-left] = self.mask
        return compute_mask_descriptors(tile, m, px)

    def polygons(self):
        # Padding preserves subpixel boundaries of tight bounding boxes.
        for poly in mask_to_polygons(np.pad(self.mask, 1), min_area_px=1, epsilon=1.1,
                                     max_points=320):
            yield np.asarray(poly) + [self.x-1, self.y-1]


def components(mask, label="", score=0., minimum=1, maximum=math.inf, x0=0, y0=0):
    labels, n = ndi.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    for i, (y, x) in enumerate(ndi.find_objects(labels), 1):
        if minimum <= sizes[i] <= maximum:
            yield Region(x0+x.start, y0+y.start, labels[y, x] == i, label, score)


def union(regions, shape, *names):
    out = np.zeros(shape, bool)
    for r in regions:
        if not names or r.label in names:
            out[r.roi] |= r.mask
    return out


def mask_iou(a, b):
    x, y = max(a.x, b.x), max(a.y, b.y)
    u, v = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    if u <= x or v <= y:
        return 0.
    inter = int(np.count_nonzero(a.mask[y-a.y:v-a.y, x-a.x:u-a.x] &
                                 b.mask[y-b.y:v-b.y, x-b.x:u-b.x]))
    return inter / (a.area + b.area - inter)


def nms(regions, threshold):
    kept = []
    for r in sorted(regions, key=lambda a: -a.score):
        if not any(mask_iou(r, k) >= threshold for k in kept
                   if min(r.area, k.area) >= threshold * max(r.area, k.area)):
            kept.append(r)
    return kept


def read_gt(root, row):
    data = read_labelme_json(root / row["gt_path"])
    w, h = row["scaled_width"], row["scaled_height"]
    if (data["imageWidth"], data["imageHeight"]) != (w, h):
        raise ValueError(f"Wrong GT dimensions: {row['gt_path']}")
    regions = []
    for s in data["shapes"]:
        pts = np.asarray(s["points"], float)
        kind = s.get("shape_type", "polygon")
        if kind == "rectangle":
            (x, y), (u, v) = pts
            pts = np.array([[x, y], [u, y], [u, v], [x, v]])
        elif kind != "polygon":
            raise ValueError(f"Unsupported GT type {kind} in {row['gt_path']}")
        x, y = np.maximum(0, np.floor(pts.min(0)).astype(int))
        u, v = np.minimum([w, h], np.ceil(pts.max(0)).astype(int)+1)
        if x >= u or y >= v:
            continue
        m = rasterize_polygon(pts - [x, y], int(u-x), int(v-y))
        name = s["label"].strip()
        if m.any():
            regions.append(Region(int(x), int(y), m, "Gr" if name in ("aGr", "dGr") else name, 1.))
    return regions


def read_manifest(root, profile):
    if not isinstance(profile.get("labels"), dict) or not (
            0 <= profile["review_confidence_threshold"] <= 1):
        raise ValueError("Expected a label palette and review_confidence_threshold in [0,1]")
    rows = read_labelme_json(root / "manifest.json")
    if not rows:
        raise ValueError("Empty manifest")
    for key in ("image_path", "source_path"):
        if len({r[key].casefold() for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in manifest")
    for r in rows:
        if image_tier(r["magnification"], profile) != r["tier"]:
            raise ValueError(f"Tier mismatch: {r['image_path']}")
        if (r["width"] // r["downsample"], r["active_height"] // r["downsample"]) != (
                r["scaled_width"], r["scaled_height"]):
            raise ValueError(f"Downsample mismatch: {r['image_path']}")
        if not np.isfinite(pixel_nm(r)) or pixel_nm(r) <= 0:
            raise ValueError(f"Invalid calibration: {r['image_path']}")
    return rows


def pixel_nm(row):
    return math.sqrt(row["scaled_pixel_size_nm"] * row["scaled_pixel_size_y_nm"])


def read_frame(root, row):
    with Image.open(root / row["image_path"]) as im:
        if im.size != (row["scaled_width"], row["scaled_height"]):
            raise ValueError(f"Wrong staged dimensions: {row['image_path']}")
        return np.asarray(im.convert("L"))


def dense_features(dino, gray):
    grid, stats = dino.extract_dense_grid(gray, target_h=672, target_w=896, tiled=True)
    return np.concatenate([grid, stats], axis=-1)


def coverage(mask, grid):
    h, w = grid.shape[:2]
    return resize(mask.astype(np.float32), h, w, Image.Resampling.BOX)


def fit_patches(samples, names):
    """Each sample is (grid, {class: target grid with -1 outside training domain})."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    heads = {}
    for name in names:
        y = np.concatenate([targets[name].ravel() for _, targets in samples])
        y = y[y >= 0]
        log(f"  {name}: {y.sum()}/{len(y)} positive patches")
        if len(np.unique(y)) < 2:
            heads[name] = float(y[0]) if len(y) else 0.
            continue
        x = np.concatenate([grid[t[name] >= 0] for grid, t in samples])
        heads[name] = make_pipeline(StandardScaler(copy=False),
                                    LogisticRegression(C=.002, class_weight="balanced",
                                                       max_iter=250, tol=5e-4)).fit(x, y)
        del x
    return heads


def probability(head, grid, shape):
    if isinstance(head, float):
        return np.full(shape, head, np.float32)
    # Scaler(copy=False) must never mutate cached or shared feature arrays.
    x = grid.reshape(-1, grid.shape[-1]).copy()
    p = head.predict_proba(x)[:, 1].reshape(grid.shape[:2])
    return resize(ndi.gaussian_filter(p, .65).astype(np.float32), *shape)


def split_holes(r):
    """Cut area labels through holes so LabelMe exterior polygons exclude their interiors."""
    holes = ndi.binary_fill_holes(r.mask) & ~r.mask
    rows = np.flatnonzero(holes.any(axis=1))
    if not len(rows):
        yield r
        return
    cut = int(rows[len(rows)//2])
    for y, piece in ((r.y, r.mask[:cut]), (r.y+cut, r.mask[cut:])):
        for child in components(piece, r.label, x0=r.x, y0=y):
            yield from split_holes(child)


def extracellular_resin_mask(gray_u8):
    """Detect large uniform bright resin regions touching the image border."""
    a = gray_u8.astype(np.float32) / 255.0
    h, w = a.shape
    a_s = resize(a, h // 4, w // 4)
    mean = ndi.uniform_filter(a_s, size=9)
    mean_sq = ndi.uniform_filter(a_s * a_s, size=9)
    std = np.sqrt(np.maximum(0.0, mean_sq - mean * mean))
    bright_flat = (a_s > 0.78) & (std < 0.045)
    bright_flat = ndi.binary_closing(bright_flat, iterations=3)
    labels, n = ndi.label(bright_flat)
    if n == 0:
        return np.zeros((h, w), dtype=bool)
    border_ids = set(np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
    ]))) - {0}
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    min_px = int(0.015 * a_s.size)
    resin_s = np.zeros_like(bright_flat)
    for cid in border_ids:
        if sizes[cid] >= min_px:
            resin_s |= (labels == cid)
    resin_s = ndi.binary_dilation(resin_s, iterations=2)
    return resize(resin_s.astype(np.float32), h, w) > 0.5


def is_tile_seam_clipped(region, shape):
    """Check if a proposal mask ends abruptly on an internal 2x2 SAM2 tile seam."""
    h, w = shape
    th, tw = math.ceil(0.58 * h), math.ceil(0.58 * w)
    seam_xs = {tw, w - tw}
    seam_ys = {th, h - th}
    x, y, u, v = region.box
    mh, mw = region.mask.shape
    if x in seam_xs and region.mask[:, 0].sum() >= max(8, 0.35 * mh):
        return True
    if u in seam_xs and region.mask[:, -1].sum() >= max(8, 0.35 * mh):
        return True
    if y in seam_ys and region.mask[0, :].sum() >= max(8, 0.35 * mw):
        return True
    if v in seam_ys and region.mask[-1, :].sum() >= max(8, 0.35 * mw):
        return True
    return False


def containment_nms(regions, iou_threshold=0.40, contain_threshold=0.72, shape=None):
    """Suppress IoU duplicates and smaller boxes mostly contained in a higher-scoring mask."""
    def sort_key(r):
        clipped = 1 if (shape is not None and is_tile_seam_clipped(r, shape)) else 0
        return (clipped, -r.score)

    kept = []
    for r in sorted(regions, key=sort_key):
        drop = False
        for k in kept:
            x, y = max(r.x, k.x), max(r.y, k.y)
            u, v = min(r.box[2], k.box[2]), min(r.box[3], k.box[3])
            if u <= x or v <= y:
                continue
            inter = int(np.count_nonzero(
                r.mask[y - r.y:v - r.y, x - r.x:u - r.x] &
                k.mask[y - k.y:v - k.y, x - k.x:u - k.x]
            ))
            if inter == 0:
                continue
            iou = inter / (r.area + k.area - inter)
            contain = inter / max(1, min(r.area, k.area))
            if iou >= iou_threshold or contain >= contain_threshold:
                drop = True
                break
        if not drop:
            kept.append(r)
    return kept


def scored_components(mask, name, prob, minimum):
    for r in components(mask, name, minimum=minimum):
        # Domain polygons (ER/GA/Gly/DMS) should be clean filled envelopes like manual annotations.
        if name not in ("Cyto", "Nu"):
            r.mask = ndi.binary_fill_holes(r.mask)
            r.area = int(r.mask.sum())
        r.score = float(prob[r.roi][r.mask].mean())
        yield r


def train_args(doc, low):
    parser = argparse.ArgumentParser(description=doc)
    for key in ("data-dir", "output-dir", "model-out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sam2-ckpt", type=Path, default=SAM_CKPT)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--folds", type=int, default=5 if low else 11)
    if low:
        parser.add_argument("--no-sam2-refine", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    return args, load_profile(args.profile)


def folds(rows, count):
    from sklearn.model_selection import KFold
    if not 2 <= count <= len(rows):
        raise ValueError(f"Need 2..{len(rows)} image folds, got {count}")
    return list(KFold(count, shuffle=True, random_state=42).split(rows))


def overlay(path, gray, regions, profile):
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.fromarray(gray).convert("RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")
    for i, r in enumerate(regions, 1):
        color = tuple(profile["labels"].get(r.label, {}).get("color", [255, 215, 0])[:3])
        for poly in r.polygons():
            xy = list(map(tuple, poly))
            draw.polygon(xy, fill=color+(44,))
            draw.line(xy+[xy[0]], fill=color, width=2)
        draw.text((r.x, r.y), f"{i} {r.label} {r.score:.2f}", fill=color,
                  stroke_width=1, stroke_fill="black")
    canvas.save(path, quality=92)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def table(rows):
    columns = list(next(iter(rows.values())))
    lines = ["| Class | " + " | ".join(columns) + " |", "|" + "---|"*(1+len(columns))]
    for name, row in rows.items():
        cells = ["—" if row[k] is None else f"{row[k]:.5g}" for k in columns]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return "\n".join(lines)


def report(args, prefix, records, sections, note):
    data = dict(folds=args.folds, images=len(records), notes=note, **sections, oof=records)
    write_json(args.output_dir / f"{prefix}_cv_metrics.json", data)
    lines = [f"# {prefix} · {args.folds} folds · {len(records)} OOF images", note]
    for key, rows in sections.items():
        lines.extend(["## " + key, table(rows)])
    (args.output_dir / f"{prefix}_cv_summary.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
    log(lines[0] + "\n" + "\n".join(lines[2:]))
