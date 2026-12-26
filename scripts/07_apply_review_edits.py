"""Apply a JSON batch of review decisions. All IDs refer to the pre-edit shapes list.

Example:
{"delete":[{"image":"NC/a.tif","shape_ids":[2]}],
 "relabel":[{"image":"NC/a.tif","shape_id":3,"new_label":"DMS","note":"复核"}],
 "confirm":[{"image":"NC/a.tif","shape_ids":[1]}],"exclude_images":["KP/b.tif"]}
"""
import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from tem_io import load_profile, read_labelme_json


def relative_name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a relative image name")
    path = Path(value.replace("\\", "/"))
    if path.anchor or ".." in path.parts or not path.name or ":" in value:
        raise ValueError(f"Invalid relative image name: {value}")
    return path


def stem_path(path):
    return path.with_suffix("") if path.suffix.lower() in {".json", ".tif", ".tiff", ".png"} else path


def annotation_lookup(root, reserved):
    exact, short = defaultdict(set), defaultdict(set)
    for path in root.rglob("*.json"):
        if path in reserved or "_excluded_jsons" in path.relative_to(root).parts:
            continue
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            continue
        data = read_labelme_json(path)
        if not isinstance(data, dict) or not isinstance(data.get("shapes"), list) or not data.get("imagePath"):
            continue
        rel = path.relative_to(root)
        original = Path(data["imagePath"].replace("\\", "/")).name
        for name in (rel.with_suffix(""), stem_path(rel.parent / original)):
            exact[name].add(path)
            short[name.name].add(path)

    def lookup(image):
        name = stem_path(relative_name(image))
        matches = exact[name] if len(name.parts) > 1 or image.startswith("./") else short[name.name]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous image: {image} (use a unique relative path)")
        return next(iter(matches))
    return lookup


def edited_data(path, operations, labels, counts):
    data = read_labelme_json(path)
    shapes = data["shapes"]
    seen, deleted = set(), set()
    for action, item in operations:
        ids = [item.get("shape_id")] if action == "relabel" else item.get("shape_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Expected nonempty shape_ids for {path}")
        for number in ids:
            if type(number) is not int or not 1 <= number <= len(shapes) or number in seen:
                raise ValueError(f"Invalid or conflicting original shape ID: {path} #{number}")
            seen.add(number)
            counts[action] += 1
            if action == "delete":
                deleted.add(number)
                continue
            shape = shapes[number - 1]
            if action == "relabel":
                label, note = item.get("new_label"), item.get("note", "")
                if not isinstance(label, str) or label not in labels:
                    raise ValueError(f"Unknown new_label: {label}")
                if not isinstance(note, str):
                    raise ValueError("Expected a text note")
                shape["label"] = label
                if note:
                    shape["description"] = ((shape.get("description") or "") + "|note=" + note).lstrip("|")
            shape["flags"] = dict(shape.get("flags") or {}, needs_review=False, reviewed=True)
    data["shapes"] = [s for i, s in enumerate(shapes, 1) if i not in deleted]
    data["version"] = "6.1.1"
    data.setdefault("flags", {})
    data.setdefault("imageData", None)
    return data


def apply_edits(root, spec, qc_path=None):
    root = root.resolve(strict=True)
    spec = spec.resolve(strict=True)
    qc_path = qc_path.resolve() if qc_path else None
    if not root.is_dir() or spec == qc_path:
        raise ValueError("Check --json-dir and --qc-decisions")
    edits = read_labelme_json(spec)
    actions = ("delete", "relabel", "confirm", "exclude_images")
    if not isinstance(edits, dict) or set(edits).difference(actions):
        raise ValueError(f"Expected a JSON object with keys from {actions}")
    lookup = annotation_lookup(root, {spec, qc_path})
    pending, exclusions = defaultdict(list), {}
    for action in actions:
        items = edits.get(action, [])
        if isinstance(items, dict) and action != "exclude_images":
            items = [items]
        if not isinstance(items, list):
            raise ValueError(f"Expected an array for {action}")
        for item in items:
            if action == "exclude_images":
                path = lookup(item)
                if path in pending or path in exclusions:
                    raise ValueError(f"Conflicting exclusion: {item}")
                exclusions[path] = relative_name(item)
            elif isinstance(item, dict):
                pending[lookup(item.get("image"))].append((action, item))
            else:
                raise ValueError(f"Invalid {action} entry")

    # Validate the whole batch, including move destinations, before touching any source.
    counts = Counter(exclude_images=len(exclusions))
    labels = load_profile()["labels"]
    writes = {p: edited_data(p, ops, labels, counts) for p, ops in pending.items()}
    moves = {}
    decisions = {}
    if qc_path and exclusions and qc_path.exists():
        decisions = read_labelme_json(qc_path)
        if not isinstance(decisions, dict) or "shapes" in decisions:
            raise ValueError("Expected QC decisions keyed by relative image path")
    for path, name in exclusions.items():
        dest = root / "_excluded_jsons" / path.relative_to(root)
        if not dest.resolve().is_relative_to(root) or dest.exists() or dest == qc_path:
            raise ValueError(f"Unsafe or occupied destination: {dest}")
        moves[path] = dest
        if qc_path:
            if name.suffix.lower() not in (".tif", ".tiff", ".png"):
                original = Path(read_labelme_json(path)["imagePath"].replace("\\", "/")).name
                name = path.relative_to(root).parent / original
            decisions[name.as_posix()] = dict(final_status="EXCLUDE", final_reason="对话审校剔除")
            writes[qc_path] = decisions

    staged = {}
    try:
        for path, data in writes.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
                staged[path] = Path(stream.name)
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        for path, dest in moves.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)
        for path, temp in staged.items():
            temp.replace(path)
    finally:
        for temp in staged.values():
            temp.unlink(missing_ok=True)
    return {key: counts[key] for key in actions}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json-dir", type=Path, required=True)
    parser.add_argument("--edits-json", type=Path, required=True)
    parser.add_argument("--qc-decisions", type=Path)
    args = parser.parse_args()
    try:
        counts = apply_edits(args.json_dir, args.edits_json, args.qc_decisions)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
