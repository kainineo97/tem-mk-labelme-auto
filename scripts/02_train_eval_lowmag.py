"""Image-grouped low-magnification TEM segmentation and OOF morphometry."""
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import vision_backbone as vb

HEADS = ("Cyto", "Nu", "DMS")


def training_sample(grid, gt, shape):
    cell, nu = [vb.union(gt, shape, label) for label in HEADS[:2]]
    cyto = vb.coverage(cell, grid) >= .5
    nucleus = vb.coverage(nu, grid) >= .5
    dms = vb.coverage(vb.union(gt, shape, "DMS", "DMS_candidate"), grid) >= .25
    inside = vb.coverage(cell & ~nu, grid) >= .75
    return grid, dict(Cyto=cyto.astype(np.int8), Nu=np.where(cyto, nucleus, -1),
                      DMS=np.where(inside & ~nucleus, dms, -1))


def main_cell(binary):
    h, w = binary.shape

    def rank(r):
        _, _, u, v = r.box
        d2 = ((r.x+u)/w - 1)**2 + ((r.y+v)/h - 1)**2
        return r.area * math.exp(-2.5*d2)

    best = max(vb.components(binary), key=rank, default=None)
    if best is None:
        return np.zeros_like(binary)
    best.mask = ndi.binary_fill_holes(best.mask)
    return vb.union([best], binary.shape)


def predict_low(gray, px, model, grid, sam=None):
    heads = model["heads"]
    shape = gray.shape
    prob = vb.probability(heads["Cyto"], grid, shape)
    cell = main_cell(prob >= .50)
    if not cell.any():
        return []
    if sam is not None:
        rgb = np.repeat(gray[..., None], 3, axis=2)
        cell = main_cell(sam.refine_mask_with_sam2(rgb, cell))
    regions = list(vb.scored_components(cell, "Cyto", prob, 1))
    prob = vb.probability(heads["Nu"], grid, shape)
    minimum = max(math.pi * (600 / px)**2, 3.2e6 / px**2)
    nuc = np.zeros(shape, bool)
    for leaf in vb.components((prob >= .56) & cell, minimum=minimum):
        vals = prob[leaf.roi][leaf.mask]
        if float(vals.mean()) < .70 or float(np.quantile(vals, .90)) < .84:
            continue
        if sam is None:
            nuc[leaf.roi] |= leaf.mask
        else:
            coarse = vb.union([leaf], shape)
            refined = sam.refine_mask_with_sam2(rgb, coarse, image_ready=True)
            nuc |= refined & cell
    if sam is not None:
        sam.predictor.reset_predictor()
    leaves = [lv for lv in vb.scored_components(nuc, "Nu", prob, minimum) if lv.score >= .62]
    regions.extend(leaves)
    nuc = vb.union(leaves, shape)
    allowed = cell & ~ndi.binary_dilation(nuc, iterations=max(1, round(120/px)))
    prob = vb.probability(heads["DMS"], grid, shape)
    min_dms_px = .30e6 / px**2
    for comp in vb.components((prob >= .36) & allowed, minimum=min_dms_px):
        comp.mask = ndi.binary_fill_holes(comp.mask)
        comp.area = int(comp.mask.sum())
        vals = prob[comp.roi][comp.mask]
        hi_frac = float(np.mean(vals >= .76))
        p90 = float(np.quantile(vals, .90))
        comp.label = "DMS" if (p90 >= .76 and hi_frac >= .12) else "DMS_candidate"
        comp.score = float(np.mean(vals))
        regions.append(comp)
    return regions


def scores(truth, prediction):
    n, m = int(truth.sum()), int(prediction.sum())
    tp = int(np.count_nonzero(truth & prediction))
    return dict(Dice=2*tp/(n+m) if n+m else 1., IoU=tp/(n+m-tp) if n+m else 1.,
                Precision=tp/m if m else float(n == 0), Recall=tp/n if n else float(m == 0))


def measurements(regions, shape, px):
    cell, nu = [int(vb.union(regions, shape, label).sum())*px**2/1e6 for label in HEADS[:2]]
    return dict(Cyto_area_um2=cell, Nu_area_um2=nu, nc_ratio=nu/(cell-nu) if cell > nu else None)


def evaluate(row, fold, pred, gt, shape):
    semantic = {}
    for key, labels in (("Cyto", ["Cyto"]), ("Nu", ["Nu"]),
                        ("DMS_inclusive", ["DMS", "DMS_candidate"]), ("DMS_high", ["DMS"])):
        truth = ["DMS", "DMS_candidate"] if key.startswith("DMS") else labels
        semantic[key] = scores(vb.union(gt, shape, *truth), vb.union(pred, shape, *labels))
    px = vb.pixel_nm(row)
    return dict(image=row["image_path"], fold=fold, semantic=semantic,
                truth=measurements(gt, shape, px), predicted=measurements(pred, shape, px))


def summarize(records):
    semantic = {name: {k: float(np.mean([r["semantic"][name][k] for r in records]))
                       for k in values} for name, values in records[0]["semantic"].items()}
    stats = {}
    for key in records[0]["truth"]:
        pairs = [(r["truth"][key], r["predicted"][key]) for r in records]
        valid = [p for p in pairs if None not in p]
        mae = corr = None
        if valid:
            x, y = np.array(valid).T
            mae = float(np.abs(x-y).mean())
            if np.ptp(x) and np.ptp(y):
                corr = float(np.corrcoef(x, y)[0, 1])
        stats[key] = dict(MAE=mae, Pearson_r=corr, valid_pairs=len(valid))
    return dict(mean_semantic=semantic, morphometry=stats)


def main():
    args, profile = vb.train_args(__doc__, low=True)
    import joblib
    from threadpoolctl import threadpool_limits
    rows = [r for r in vb.read_manifest(args.data_dir, profile)
            if r["tier"] == "low_mag" and r["gt_path"]]
    splits = vb.folds(rows, args.folds)
    dino = vb.DinoFeatureExtractor()
    samples = []
    for i, row in enumerate(rows, 1):
        vb.log(f"[low {i}/{len(rows)}] {row['image_path']}")
        gray = vb.read_frame(args.data_dir, row)
        samples.append(training_sample(vb.dense_features(dino, gray),
                                       vb.read_gt(args.data_dir, row), gray.shape))
    del dino
    sam = None if args.no_sam2_refine else vb.Sam2Helper(args.sam2_ckpt)
    records = []

    def fit(train):
        with threadpool_limits(limits=4):
            heads = vb.fit_patches(train, HEADS)
        return dict(tier="low_mag", heads=heads, refine=sam is not None)

    for fold, (train, val) in enumerate(splits, 1):
        vb.log(f"[low fold {fold}/{args.folds}] train={len(train)}, validation={len(val)}")
        model = fit([samples[i] for i in train])
        for i in val:
            row = rows[i]
            gray = vb.read_frame(args.data_dir, row)
            pred = predict_low(gray, vb.pixel_nm(row), model, samples[i][0], sam)
            records.append(evaluate(row, fold, pred, vb.read_gt(args.data_dir, row), gray.shape))
            vb.overlay(args.output_dir / "oof_overlays" / (Path(row["image_path"]).stem+".jpg"),
                       gray, pred, profile)
    vb.report(args, "lowmag", records, summarize(records),
              f"SAM2 refinement = {sam is not None}. Image means. Both masks empty score 1, "
              "one empty scores 0. DMS truth includes candidate. N/C = Nu / (Cyto − Nu). "
              "Missing ratios excluded pairwise. Undefined correlation shown as —.")
    vb.log(f"Refitting all {len(rows)} low-mag fields")
    joblib.dump(fit(samples), args.model_out)
    vb.log(f"Saved {args.model_out}")


if __name__ == "__main__":
    main()
