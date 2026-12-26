"""Generate a reproducible manual palette and launch LabelMe."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from tem_io import DEFAULT_PROFILE, load_profile


def find_labelme():
    candidates = []
    if os.environ.get("LABELME_EXE"):
        candidates.append(Path(os.environ["LABELME_EXE"]))
    py_dir = Path(sys.executable).parent
    candidates.extend([
        py_dir / "Scripts" / "labelme.exe",
        py_dir / "labelme.exe",
        py_dir / "labelme",
    ])
    for path in candidates:
        if path.is_file():
            return str(path)
    return shutil.which("labelme") or "labelme"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--labelme-exe", default=find_labelme())
    parser.add_argument("--tier", choices=["all", "low", "high"], default="all")
    parser.add_argument("--work-config-dir", type=Path,
                        default=Path(tempfile.gettempdir()) / "tem_labelme_cfg")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    target = args.target_dir.resolve()
    if not target.is_dir():
        parser.error(f"Directory does not exist: {target}")
    profile = load_profile(args.profile)
    palette = profile["labels"]
    names = list(palette) if args.tier == "all" else profile["tiers"][args.tier + "_mag"]["labels"]
    directory = args.work_config_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "labelmerc.yaml"
    labels = directory / "labels.txt"
    settings = dict(shape_color="manual", label_colors={n: palette[n]["color"] for n in names},
                    auto_save=True, with_image_data=False)
    config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    labels.write_text("\n".join(names) + "\n", encoding="utf-8")
    command = [args.labelme_exe, "--config", str(config), "--labels", str(labels),
               "--validate-label", "exact", str(target)]
    print(f"Config: {config}\nLabels: {labels}\n{subprocess.list2cmdline(command)}")
    if not args.dry_run:
        subprocess.Popen(command)


if __name__ == "__main__":
    main()
