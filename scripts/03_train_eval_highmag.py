"""High-magnification TEM proposals, instance classification and region LOOCV."""
import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

import vision_backbone as vb

INST = ("Mito", "Gr", "V", "MVB", "Ly")
AREAS = ("ER", "GA", "Gly")
LABELS = INST + AREAS + ("DMS",)
CACHE_VERSION = "tem-dino-sam-v1"


def proposal_masks(gray, px, sam):
    """Per-tile RLE masks and local bright/dark blobs, pooled before mask NMS."""
    minimum, maximum = [math.pi*(d/px/2)**2 for d in (75, 2200)]

    def filtered(mask, x, y, score, min_area):
        for r in vb.components(mask, minimum=max(min_area, minimum), maximum=maximum,
                               x0=x, y0=y, score=score):
            if r.area / r.mask.size < .1:
                continue
            hull = vb.convex_hull_image(r.mask)
            if r.area >= .45 * hull.sum():
                yield r

    candidates = []
    for mask, x, y, score in sam.proposals(gray):
        candidates.extend(filtered(mask, x, y, score, 80))
    a = ndi.gaussian_filter(gray.astype(np.float32)/255, 1.2)
    local = ndi.uniform_filter(a, size=max(9, round(450/px) | 1))
    for mask in ((a > .68) & (a-local > .085), (a < .38) & (local-a > .085)):
        mask = ndi.binary_closing(mask, iterations=2)
        candidates.extend(filtered(ndi.binary_fill_holes(mask), 0, 0, .50, 8))
    keep = vb.nms(candidates, .65)
    vb.log(f"  proposals {len(candidates)} -> {len(keep)}")
    return keep


def instance_features(gray, px, regions, dino):
    if not regions:
        return np.empty((0, 1554), np.float32)
    embeddings = dino.extract_roi_embeddings(gray, [r.box for r in regions])
    phys = np.stack([r.describe(gray, px) for r in regions])
    return np.concatenate((embeddings, phys), axis=1)


def extract_frame(gray, px, dino, sam):
    proposals = proposal_masks(gray, px, sam)
    return dict(proposals=proposals, features=instance_features(gray, px, proposals, dino),
                grid=vb.dense_features(dino, gray))


def instance_targets(frame, gt, gt_features):
    """Ignore ambiguous overlaps, including background proposals on annotated regions."""
    known = [r for r in gt if r.label in INST]
    labels, indices = [], []
    for i, prop in enumerate(frame["proposals"]):
        best, label = max(((vb.mask_iou(prop, g), g.label) for g in gt), default=(0., "BG"))
        if best < .15:
            label = "BG"
        elif best < .45 or label not in INST:
            continue
        indices.append(i)
        labels.append(label)
    return np.vstack((frame["features"][indices], gt_features)), np.array(
        labels + [r.label for r in known], dtype=str)


def area_targets(grid, gt, shape):
    targets = {name: (vb.coverage(vb.union(gt, shape, name), grid) >= .20).astype(np.int8)
               for name in AREAS}
    dms = vb.coverage(vb.union(gt, shape, "DMS", "DMS_candidate"), grid)
    template = None
    if dms.max() > 0:
        template = np.average(grid[..., :768].reshape(-1, 768), axis=0, weights=dms.ravel())
    return targets, template


def _split_l2_dino_phys(x, phys_scaler=None, phys_weight=2.2):
    """L2-normalize tight/context DINOv2 halves independently and combine with scaled physical descriptors."""
    d1 = x[:, :768].astype(np.float32)
    d2 = x[:, 768:1536].astype(np.float32)
    d1 = d1 / np.maximum(1e-8, np.linalg.norm(d1, axis=1, keepdims=True))
    d2 = d2 / np.maximum(1e-8, np.linalg.norm(d2, axis=1, keepdims=True))
    phys = x[:, 1536:].astype(np.float32)
    if phys_scaler is not None:
        phys = phys_scaler.transform(phys)
    return np.hstack((d1, d2, phys * phys_weight))


def fit_model(samples, extra=()):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits
    from xgboost import XGBClassifier

    train = [s["train"] for s in samples] + list(extra)
    x = np.vstack([a for a, _ in train])
    y = np.concatenate([b for _, b in train])
    names, counts = np.unique(y, return_counts=True)
    vb.log(f"  instance training {dict(zip(names.tolist(), counts.tolist()))}")
    if len(names) < 2 or "BG" not in names:
        raise ValueError("Instance training requires foreground and background samples")

    with threadpool_limits(limits=4):
        phys_scaler = StandardScaler().fit(x[:, 1536:])
        z_full = _split_l2_dino_phys(x, phys_scaler, phys_weight=2.0)

        # Stage 2A: Calibrated binary Foreground vs Background ensemble
        y_fg = (y != "BG").astype(np.int32)
        fg_lr = LogisticRegression(C=0.45, class_weight={0: 1.0, 1: 1.35}, max_iter=500).fit(z_full, y_fg)
        pca_fg = PCA(n_components=min(48, len(y) - 1), svd_solver="randomized", random_state=42)
        z_xgb_fg = np.column_stack((pca_fg.fit_transform(x[:, :1536]), phys_scaler.transform(x[:, 1536:])))
        fg_xgb = XGBClassifier(
            n_estimators=220, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5, scale_pos_weight=1.35,
            reg_lambda=2.0, eval_metric="logloss", n_jobs=4, random_state=42,
        ).fit(z_xgb_fg, y_fg)

        # Stage 2B: Multi-class organelle classifier on Foreground samples only (mild sqrt weights!)
        fg_mask = y != "BG"
        x_fg, y_cls = x[fg_mask], y[fg_mask]
        cls_names, cls_counts = np.unique(y_cls, return_counts=True)
        cls_to_idx = {c: i for i, c in enumerate(cls_names.tolist())}
        y_idx = np.array([cls_to_idx[c] for c in y_cls], dtype=np.int32)
        max_c = float(cls_counts.max())
        w_map = {cls_to_idx[c]: (max_c / cnt) ** 0.30 for c, cnt in zip(cls_names, cls_counts)}
        sw = np.array([w_map[i] for i in y_idx], dtype=np.float32)

        z_cls_full = _split_l2_dino_phys(x_fg, phys_scaler, phys_weight=2.4)
        cls_lr = LogisticRegression(C=1.0, max_iter=500).fit(z_cls_full, y_idx, sample_weight=sw)
        cls_svc = SVC(kernel="rbf", C=2.8, gamma="scale", probability=True, random_state=42).fit(
            z_cls_full, y_idx, sample_weight=sw
        )
        pca_cls = PCA(n_components=min(48, len(y_idx) - 1), svd_solver="randomized", random_state=42)
        z_xgb_cls = np.column_stack((pca_cls.fit_transform(x_fg[:, :1536]), phys_scaler.transform(x_fg[:, 1536:])))
        cls_xgb = XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
            eval_metric="mlogloss", n_jobs=4, random_state=42,
        ).fit(z_xgb_cls, y_idx, sample_weight=sw)

        heads = vb.fit_patches([(s["grid"], s["targets"]) for s in samples], AREAS)
    templates = [s["template"] for s in samples if s["template"] is not None]
    return dict(
        tier="high_mag",
        phys_scaler=phys_scaler,
        fg_lr=fg_lr, pca_fg=pca_fg, fg_xgb=fg_xgb,
        cls_names=cls_names.tolist(),
        cls_lr=cls_lr, cls_svc=cls_svc, pca_cls=pca_cls, cls_xgb=cls_xgb,
        heads=heads,
        template=np.mean(templates, axis=0) if templates else None,
    )


def predict_instances(frame, model, gray=None):
    x = frame["features"]
    if not len(x):
        return []
    resin = vb.extracellular_resin_mask(gray) if gray is not None else None
    shape = gray.shape if gray is not None else None

    phys_scaler = model["phys_scaler"]
    z_full = _split_l2_dino_phys(x, phys_scaler, phys_weight=2.0)
    z_xgb_fg = np.column_stack((model["pca_fg"].transform(x[:, :1536]), phys_scaler.transform(x[:, 1536:])))
    p_fg = 0.50 * model["fg_lr"].predict_proba(z_full)[:, 1] + 0.50 * model["fg_xgb"].predict_proba(z_xgb_fg)[:, 1]

    z_cls_full = _split_l2_dino_phys(x, phys_scaler, phys_weight=2.4)
    z_xgb_cls = np.column_stack((model["pca_cls"].transform(x[:, :1536]), phys_scaler.transform(x[:, 1536:])))
    p_cls = (
        0.35 * model["cls_lr"].predict_proba(z_cls_full) +
        0.40 * model["cls_svc"].predict_proba(z_cls_full) +
        0.25 * model["cls_xgb"].predict_proba(z_xgb_cls)
    )
    cls_names = model["cls_names"]
    # Descriptor index 3 is solidity; index 6 is mean_i
    solidities = x[:, 1536 + 3]

    min_joint = {"Mito": 0.36, "Gr": 0.36, "V": 0.36, "MVB": 0.30, "Ly": 0.28}
    min_solid = {"Mito": 0.58, "Gr": 0.66, "V": 0.65, "MVB": 0.56, "Ly": 0.62}

    objects = []
    for i, r in enumerate(frame["proposals"]):
        if resin is not None and float(resin[r.roi][r.mask].mean()) > 0.45:
            continue
        if p_fg[i] < 0.46:
            continue
        k = int(np.argmax(p_cls[i]))
        label = str(cls_names[k])
        joint = float(p_fg[i] * p_cls[i, k])
        if joint < min_joint.get(label, 0.35):
            continue
        if solidities[i] < min_solid.get(label, 0.58):
            continue
        objects.append(replace(r, label=label, score=joint))
    return vb.containment_nms(objects, iou_threshold=0.40, contain_threshold=0.72, shape=shape)


def dms_candidates(gray, px, grid, template):
    if template is None:
        return []
    from skimage.filters import sato
    dino = grid[..., :768]
    cosine = (dino @ template) / np.maximum(1e-8, np.linalg.norm(dino, axis=-1) *
                                            np.linalg.norm(template))
    threshold = max(.72, float(np.quantile(cosine, .97)))
    if cosine.max() < threshold:
        return []
    # Bright tubular ridges on a reduced frame, then local length density per patch.
    a = vb.resize(gray, max(1, gray.shape[0]//2), max(1, gray.shape[1]//2))
    tubes = sato(a.astype(np.float32)/255, sigmas=(1, 2, 4), black_ridges=False)
    bright = (a > 150) & (tubes > max(.025, float(np.quantile(tubes, .92))))
    density = vb.coverage(bright, grid)
    selected = (cosine >= threshold) & (density >= .12)
    score = np.where(selected, .6*cosine + .4*density, 0).astype(np.float32)
    p = vb.resize(score, *gray.shape)
    return list(vb.scored_components(p >= .42, "DMS_candidate", p, .10e6 / px**2))


def predict_high(gray, px, model, frame):
    regions = predict_instances(frame, model, gray=gray)
    grid = frame["grid"]
    resin = vb.extracellular_resin_mask(gray)
    area_cfg = {
        "ER":  (0.70, 0.040e6 / px**2),
        "GA":  (0.68, 0.040e6 / px**2),
        "Gly": (0.48, 0.025e6 / px**2),
    }
    for name, head in model["heads"].items():
        p = vb.probability(head, grid, gray.shape)
        if name == "Gly":
            # Glycogen rosettes exhibit intense dark speckles (low p10, high local std)
            a = gray.astype(np.float32) / 255.0
            a_s = vb.resize(a, gray.shape[0] // 4, gray.shape[1] // 4)
            m1 = ndi.uniform_filter(a_s, size=9)
            m2 = ndi.uniform_filter(a_s * a_s, size=9)
            std_s = np.sqrt(np.maximum(0.0, m2 - m1 * m1))
            dark_s = ndi.uniform_filter((a_s < 0.22).astype(np.float32), size=9)
            gly_cue = vb.resize(((std_s > 0.16) & (dark_s > 0.08)).astype(np.float32), *gray.shape)
            p = np.clip(0.70 * p + 0.30 * gly_cue, 0.0, 1.0)
        thr, min_px = area_cfg.get(name, (0.65, 0.035e6 / px**2))
        regions.extend(vb.scored_components((p >= thr) & ~resin, name, p, min_px))
    regions.extend(dms_candidates(gray, px, grid, model["template"]))
    return regions


def evaluate(row, fold, shape, gt, frame, pred, has_template):
    counts = {}
    for name in LABELS:
        labels = (name, "DMS_candidate") if name == "DMS" else (name,)
        refs = [r for r in gt if r.label in labels]
        out = [r for r in pred if r.label in labels]
        truth, mask = vb.union(refs, shape), vb.union(out, shape)
        c = dict(true_px=int(truth.sum()), pred_px=int(mask.sum()),
                 intersection=int(np.count_nonzero(truth & mask)))
        if name in INST:
            hits = sum(any(vb.mask_iou(g, r) >= .5 for r in frame["proposals"]) for g in refs)
            tp = 0
            if refs and out:
                edges = csr_matrix([[vb.mask_iou(g, r) >= .5 for r in out] for g in refs])
                tp = int((maximum_bipartite_matching(edges, perm_type="column") >= 0).sum())
            c.update(gt=len(refs), predicted=len(out), tp=tp, proposal_hits=hits)
        counts[name] = c
    return dict(image=row["image_path"], fold=fold, proposals=len(frame["proposals"]),
                has_train_dms_template=has_template, counts=counts)


def summarize(records):
    proposal, instance, semantic = {}, {}, {}
    for name in LABELS:
        c = {k: sum(r["counts"][name][k] for r in records) for k in records[0]["counts"][name]}
        s, inter = c["true_px"]+c["pred_px"], c["intersection"]
        semantic[name] = dict(Dice=2*inter/s if s else None,
                              IoU=inter/(s-inter) if s else None,
                              gt_px=c["true_px"], predicted_px=c["pred_px"])
        if name in INST:
            g, p, tp = c["gt"], c["predicted"], c["tp"]
            proposal[name] = dict(Recall=c["proposal_hits"]/g if g else None,
                                  hits=c["proposal_hits"], gt=g)
            instance[name] = dict(Precision=tp/p if p else (0. if g else None),
                                  Recall=tp/g if g else None, F1=2*tp/(g+p) if g+p else None,
                                  tp=tp, fp=p-tp, fn=g-tp)
    return dict(proposal_recall=proposal, instance=instance, semantic=semantic)


def cached(path, compute):
    import joblib
    if path.is_file():
        vb.log(f"  cache hit {path.name}")
        return joblib.load(path)
    data = compute()
    tmp = path.with_suffix(".tmp")
    joblib.dump(data, tmp)
    tmp.replace(path)
    return data


def model_stamp(path):
    stat = path.stat()
    return str((path.resolve(), stat.st_size, stat.st_mtime_ns))


def main():
    args, profile = vb.train_args(__doc__, low=False)
    import joblib
    rows = [r for r in vb.read_manifest(args.data_dir, profile) if r["tier"] == "high_mag"]
    complete, partial = [[r for r in rows if r["annotation_status"] == status]
                         for status in ("complete_gt", "partial_gt")]
    splits = vb.folds(complete, args.folds)
    vb.log(f"{len(complete)} complete, {len(partial)} partial (refit positives only)")
    cache = args.output_dir / "cache"
    cache.mkdir(exist_ok=True)
    stamp = CACHE_VERSION + model_stamp(args.sam2_ckpt) + model_stamp(vb.DINO_WEIGHTS)
    dino = sam = None

    def load_sample(row, positive_only=False):
        gray = vb.read_frame(args.data_dir, row)
        px = vb.pixel_nm(row)
        gt = vb.read_gt(args.data_dir, row)
        positives = [r for r in gt if r.label in INST]
        digest = hashlib.sha256(f"{stamp}/{gray.shape}/{px}".encode())
        digest.update(gray.tobytes())
        key = digest.hexdigest()[:24]
        digest.update((args.data_dir / row["gt_path"]).read_bytes())
        gt_key = digest.hexdigest()[:24]

        def get_dino():
            nonlocal dino
            if dino is None:
                dino = vb.DinoFeatureExtractor()
            return dino

        def get_frame():
            nonlocal sam
            if sam is None:
                sam = vb.Sam2Helper(args.sam2_ckpt)
            return extract_frame(gray, px, get_dino(), sam)

        features = cached(cache / f"positive_{gt_key}.joblib",
                          lambda: instance_features(gray, px, positives, get_dino()))
        if positive_only:
            return features, np.asarray([r.label for r in positives], dtype=str)
        frame = cached(cache / f"frame_{key}.joblib", get_frame)
        targets, template = area_targets(frame["grid"], gt, gray.shape)
        return dict(**frame, train=instance_targets(frame, gt, features), gt=gt,
                    targets=targets, template=template)

    samples = []
    for i, row in enumerate(complete, 1):
        vb.log(f"[high {i}/{len(complete)}] {row['image_path']}")
        samples.append(load_sample(row))
    sam = None
    records = []
    for fold, (train, val) in enumerate(splits, 1):
        vb.log(f"[high fold {fold}/{args.folds}] train={len(train)}, validation={len(val)}")
        model = fit_model([samples[i] for i in train])
        for i in val:
            row, sample = complete[i], samples[i]
            gray = vb.read_frame(args.data_dir, row)
            frame = {k: sample[k] for k in ("grid", "features", "proposals")}
            pred = predict_high(gray, vb.pixel_nm(row), model, frame)
            records.append(evaluate(row, fold, gray.shape, sample["gt"], frame, pred,
                                    model["template"] is not None))
            vb.overlay(args.output_dir / "oof_overlays" / (Path(row["image_path"]).stem+".jpg"),
                       gray, pred, profile)
    vb.report(args, "highmag", records, summarize(records),
              "Complete GT only. Pooled OOF counts. Proposal and one-to-one instance matching "
              "use mask IoU ≥ 0.5. Semantic scores pool pixels. DMS includes candidates, with "
              "no predictions in folds lacking a training template. — indicates no support.")
    vb.log(f"Refitting all {len(complete)} complete fields + positives from {len(partial)} partial fields")
    extra = [load_sample(r, positive_only=True) for r in partial]
    joblib.dump(fit_model(samples, extra), args.model_out)
    vb.log(f"Saved {args.model_out}")


if __name__ == "__main__":
    main()
