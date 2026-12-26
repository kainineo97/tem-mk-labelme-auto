"""Unit tests for TEM screening, shared I/O, ingest, LabelMe and reporting."""
import base64
import csv
import io
import os
import re
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import tem_io  # noqa: E402

qc = importlib.import_module("00_qc_screen_tem")


def _make_synthetic_tem(path: Path, with_sidecar: bool = True, mag: int = 15000,
                        px_nm: float = 0.9933, seed: int = 42):
    # 512x400 synthetic 16-bit image; bottom 40px simulates bright/dark info bar
    rng = np.random.default_rng(seed)
    arr = rng.integers(30000, 50000, size=(400, 512), dtype=np.uint16)
    arr[360:, :] = 0  # black info bar
    arr[370:390, 400:480] = 65535  # bright white scale text
    Image.fromarray(arr).save(path)
    if with_sidecar:
        path.with_suffix(".txt").write_text(
            f"[TemImageFile]\nMagnification={mag}\nPixelSize={px_nm}\n"
            f"DataSize=512x360\nDate=12/22/2026\nSampleName=TEST\nAcceleratingVoltage=80000\n",
            encoding="utf-8",
        )


class TestTemFoundation(unittest.TestCase):
    def setUp(self):
        self.profile = tem_io.load_profile()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_metadata_sidecar_and_fallback(self):
        p1 = self.root / "NC_x15.0k_0001.tif"
        _make_synthetic_tem(p1, with_sidecar=True, mag=15000, px_nm=0.9933)
        m1 = tem_io.parse_tem_metadata(p1, self.profile)
        self.assertEqual(m1["scale_source"], "sidecar")
        self.assertAlmostEqual(m1["pixel_size_nm"], 0.9933, places=4)
        self.assertEqual(tem_io.image_tier(m1["magnification"], self.profile), "high_mag")

        p2 = self.root / "nc-_x5.0k_0056.tif"
        _make_synthetic_tem(p2, with_sidecar=False)
        m2 = tem_io.parse_tem_metadata(p2, self.profile)
        self.assertEqual(m2["scale_source"], "profile")
        self.assertAlmostEqual(m2["pixel_size_nm"], 2.9800, places=4)
        self.assertEqual(tem_io.image_tier(m2["magnification"], self.profile), "low_mag")

    def test_16bit_normalization_excludes_bar(self):
        p = self.root / "NC_x15.0k_0002.tif"
        _make_synthetic_tem(p)
        img = tem_io.load_tem_16bit_normalized(p, active_height=360, downsample=2)
        self.assertEqual(img.shape, (180, 256))
        self.assertEqual(img.dtype, np.uint8)
        # Active body [30000..50000] stretches across ~0..255 (without bar exclusion it would stay in ~117..195)
        img1 = tem_io.load_tem_16bit_normalized(p, active_height=360, downsample=1)
        self.assertEqual(int(img1.min()), 0)
        self.assertEqual(int(img1.max()), 255)
        self.assertLess(int(img.min()), 30)
        self.assertGreater(int(img.max()), 225)

    def test_labelme_json_roundtrip_and_polygons(self):
        mask = np.zeros((100, 120), dtype=bool)
        mask[20:60, 30:80] = True
        polys = tem_io.mask_to_polygons(mask, scale=2.0, min_area_px=20, epsilon=1.0)
        self.assertEqual(len(polys), 1)
        shape = tem_io.make_shape("aGr", polys[0], confidence=0.91, note="uniform_dense", extra_meta={"eq_d_nm": 210})
        self.assertTrue(shape["flags"]["ai_generated"])
        self.assertIn("conf=0.91", shape["description"])

        jp = self.root / "sample.json"
        tem_io.write_labelme_json(jp, "sample.tif", 240, 200, [shape])
        loaded = tem_io.read_labelme_json(jp)
        self.assertIsNone(loaded["imageData"])
        self.assertEqual(loaded["shapes"][0]["label"], "aGr")
        self.assertGreater(tem_io.polygon_area_px(loaded["shapes"][0]["points"]), 1000)

    def test_cli_ingest_launch_and_quantify(self):
        raw = self.root / "raw" / "NC"
        raw.mkdir(parents=True)
        tif = raw / "nc-_x5.0k_0001.tif"
        _make_synthetic_tem(tif, with_sidecar=True, mag=5000, px_nm=2.98)
        shapes = [
            tem_io.make_shape("Cyto", [[50, 40], [450, 40], [450, 320], [50, 320]], confidence=0.95),
            tem_io.make_shape("Nu", [[150, 100], [320, 100], [320, 240], [150, 240]], confidence=0.92),
            tem_io.make_shape("DMS_candidate", [[330, 120], [420, 120], [420, 220], [330, 220]], confidence=0.65, needs_review=True),
        ]
        tem_io.write_labelme_json(tif.with_suffix(".json"), tif.name, 512, 400, shapes)

        staged = self.root / "staged"
        subprocess.run(
            [sys.executable, "-B", str(SCRIPTS_DIR / "01_ingest_tem.py"),
             "--input-dir", str(self.root / "raw"), "--output-dir", str(staged), "--downsample", "2"],
            check=True,
        )
        manifest = json.loads((staged / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 1)
        self.assertEqual(manifest[0]["tier"], "low_mag")

        cfg_dir = self.root / "cfg"
        res = subprocess.run(
            [sys.executable, "-B", str(SCRIPTS_DIR / "05_launch_labelme.py"),
             "--target-dir", str(raw), "--work-config-dir", str(cfg_dir), "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertTrue((cfg_dir / "labelmerc.yaml").is_file())
        self.assertIn("--labels", res.stdout)

        rep = self.root / "report"
        subprocess.run(
            [sys.executable, "-B", str(SCRIPTS_DIR / "06_quantify_report.py"),
             "--input-dir", str(self.root / "raw"), "--output-dir", str(rep)],
            check=True,
        )
        self.assertTrue((rep / "morphometrics_per_image.csv").is_file())
        self.assertTrue((rep / "prism_group_summary.csv").is_file())
        self.assertTrue((rep / "review_report.html").is_file())


class TestTemScreen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.raw = self.work / "raw"
        self.out = self.work / "qc"
        self.group = self.raw / "KP457"
        self.group.mkdir(parents=True)
        self.profile = self.work / "test.yaml"
        self.profile.write_text(yaml.safe_dump(dict(tem_io.load_profile(), active_height=360)),
                                encoding="utf-8")

    def screen(self, *extra):
        subprocess.run(
            [sys.executable, "-B", str(SCRIPTS_DIR / "00_qc_screen_tem.py"),
             "--input-dir", str(self.raw), "--output-dir", str(self.out),
             "--profile", str(self.profile), *map(str, extra)], check=True)
        data = json.loads((self.out / "qc_audit.json").read_text(encoding="utf-8"))
        with (self.out / "qc_audit.csv").open(encoding="utf-8-sig", newline="") as stream:
            csv_rows = list(csv.DictReader(stream))
        self.assertEqual([(r["rel_path"], r["final_status"], r["final_reason"]) for r in data],
                         [(r["rel_path"], r["final_status"], r["final_reason"]) for r in csv_rows])
        return {r["rel_path"]: r for r in data}

    def ingest(self, spec):
        staged = self.work / "staged"
        subprocess.run([sys.executable, "-B", str(SCRIPTS_DIR / "01_ingest_tem.py"),
                        "--input-dir", str(self.raw), "--output-dir", str(staged),
                        "--profile", str(self.profile), "--include-list", str(spec)], check=True)
        return [r["source_path"] for r in json.loads(
            (staged / "manifest.json").read_text(encoding="utf-8"))]

    def test_cross_directory_duplicates_and_ingest(self):
        annotated = self.raw / "nc-_x5.0k_0056.tif"
        _make_synthetic_tem(annotated, mag=5000, px_nm=2.98)
        annotated.with_suffix(".json").write_text("{}", encoding="utf-8")
        nc = self.raw / "NC"
        nc.mkdir()
        (nc / annotated.name).write_bytes(annotated.read_bytes())
        grouped = self.group / "KP-_x15.0k_0058.tif"
        _make_synthetic_tem(grouped, seed=12)
        root_copy = self.raw / grouped.name
        root_copy.write_bytes(grouped.read_bytes())
        _make_synthetic_tem(nc / grouped.name, with_sidecar=False, seed=12)
        kept = "KP457/" + grouped.name

        rows = self.screen("--only-unannotated")
        self.assertNotIn(annotated.name, rows)
        self.assertEqual(len(rows), 4)
        duplicate = rows["NC/" + annotated.name]
        self.assertEqual(duplicate["auto_reasons"], ["duplicate_of_annotated:" + annotated.name])
        self.assertEqual(duplicate["final_status"], "EXCLUDE")
        for rel in (grouped.name, "NC/" + grouped.name):
            self.assertEqual(rows[rel]["sha256"], rows[kept]["sha256"])
            self.assertEqual(rows[rel]["auto_status"], "AUTO_EXCLUDE")
            self.assertEqual(rows[rel]["auto_reasons"], ["duplicate_of_unannotated:" + kept])
        self.assertEqual(rows[kept]["final_status"], "PASS")
        self.assertEqual(rows[kept]["clip_black_pct"], 0)
        self.assertEqual(rows[kept]["clip_white_pct"], 0)
        self.assertEqual(len({r["thumb_relpath"] for r in rows.values()}), 4)
        for row in rows.values():
            with Image.open(self.out / row["thumb_relpath"]) as thumb:
                self.assertEqual(thumb.size, (480, 338))
        self.assertIn("| 重复副本 | 3 |", (self.out / "qc_summary.md").read_text(encoding="utf-8"))
        include = self.out / "qc_include_list.txt"
        self.assertEqual(include.read_text(encoding="utf-8").splitlines(), [kept])
        self.assertEqual(self.ingest(include), [kept])
        self.assertEqual(len(self.ingest(grouped.stem)), 3)

        decisions = self.work / "decisions.json"
        decisions.write_text(json.dumps({
            kept: dict(final_status="EXCLUDE", final_reason="手动剔除"),
            grouped.name: dict(final_status="PASS_WITH_CAVEAT", final_reason="保留根目录副本")
        }), encoding="utf-8")
        rows = self.screen("--only-unannotated", "--decisions-json", decisions)
        self.assertEqual(rows[grouped.name]["auto_status"], "AUTO_EXCLUDE")
        self.assertEqual(rows[grouped.name]["final_status"], "PASS_WITH_CAVEAT")
        self.assertEqual(rows[grouped.name]["final_reason"], "保留根目录副本")
        self.assertEqual(rows[kept]["final_status"], "EXCLUDE")
        self.assertEqual(include.read_text(encoding="utf-8").splitlines(), ["./" + grouped.name])
        self.assertEqual(self.ingest(include), [grouped.name])

    def test_sheet_order_overrides_and_pagination(self):
        _make_synthetic_tem(self.raw / "a.tif")
        _make_synthetic_tem(self.raw / "b_x15.0k_1.TIF", with_sidecar=False, seed=3)
        _make_synthetic_tem(self.raw / "c.tif", mag=8000, seed=4)
        rows = self.screen("--sheet-rows", 1, "--sheet-cols", 1)
        self.assertEqual(rows["a.tif"]["auto_status"], "AUTO_PASS")
        missing = rows["b_x15.0k_1.TIF"]
        self.assertEqual(missing["scale_source"], "profile")
        self.assertEqual(missing["auto_reasons"], ["missing_sidecar"])
        self.assertEqual(missing["final_status"], "REVIEW_NEEDED")
        self.assertEqual(rows["c.tif"]["tier"], "unknown")
        self.assertEqual(rows["c.tif"]["auto_reasons"], ["uncalibrated_or_unsupported_mag"])
        for i, color in enumerate(((218, 65, 65), (246, 155, 38), (33, 172, 114)), 1):
            with Image.open(self.out / f"qc_sheets/sheet_{i:02d}.jpg") as page:
                np.testing.assert_allclose(page.getpixel((1, 1)), color, atol=12)
        decisions = self.work / "decisions.json"
        decisions.write_text(json.dumps({missing["rel_path"]: dict(
            final_status="PASS", final_reason="confirmed")}), encoding="utf-8")
        rows = self.screen("--decisions-json", decisions)
        self.assertEqual(rows[missing["rel_path"]]["final_status"], "PASS")
        self.assertEqual(len(list((self.out / "qc_sheets").glob("*.jpg"))), 1)
        self.assertEqual((self.out / "qc_include_list.txt").read_text().splitlines(),
                         ["a.tif", missing["rel_path"]])

    def test_calibration_and_guards(self):
        profile = tem_io.load_profile()
        for mag in (2500, 9000, 31000):
            path = self.raw / f"bad_{mag}.tif"
            _make_synthetic_tem(path, mag=mag)
            self.assertEqual(qc.calibration(path, profile)["tier"], "unknown")
        self.assertEqual(qc.calibration(self.raw / "no_scale.tif", profile)["tier"], "unknown")
        with self.assertRaises(ValueError):
            qc.main(["--input-dir", str(self.raw), "--output-dir", str(self.raw / "bad")])
        self.assertFalse((self.raw / "bad").exists())
        decisions = self.work / "bad.json"
        for key, status in [("unknown", "PASS"), ("a", "MAYBE")]:
            decisions.write_text(json.dumps({key: dict(final_status=status, final_reason="x")}))
            with self.assertRaises(ValueError):
                qc.read_decisions(decisions, {"a"})

    def test_intensity_focus_and_field_geometry(self):
        raw = np.array([[0, 1, 2, 100, 6000], [65529, 65530, 65000, 21000, 65535]], np.uint16)
        metrics, norm = qc.raw_metrics(raw)
        np.testing.assert_allclose([metrics[k] for k in ("raw_p01", "raw_p50", "raw_p99")],
                                   np.percentile(raw, [1, 50, 99]))
        self.assertAlmostEqual(metrics["clip_black_pct"], .2)
        self.assertAlmostEqual(metrics["clip_white_pct"], .2)
        self.assertEqual((norm.min(), norm.max()), (0., 1.))
        rng = np.random.default_rng(9)
        sharp = rng.random((120, 161), dtype=np.float32)
        blurry = qc.ndi.gaussian_filter(sharp, 3)
        a, b = qc.focus_metrics(sharp), qc.focus_metrics(blurry)
        for key in ("lap_var", "grad_p90", "hf_energy"):
            self.assertGreater(a[key], b[key])
        self.assertTrue(0 < a["hf_energy"] <= 1)
        blank = np.ones((100, 100), np.float32)
        self.assertEqual(qc.field_metrics(blank, "low_mag")["tissue_pct"], 0)
        self.assertEqual(qc.focus_metrics(blank)["hf_energy"], 0)
        blank[:30] = 0
        blank[70:75, 80:90] = 0  # Too small to count as an obstruction.
        field = qc.field_metrics(blank, "low_mag")
        self.assertAlmostEqual(field["dark_block_pct"], .30)
        self.assertAlmostEqual(field["tissue_pct"] + field["resin_pct"], 1)
        self.assertGreater(field["border_touch_ratio"], .30)
        mask = np.zeros((100, 100), bool)
        mask[:20, :30] = True
        mask[60:70, 60:70] = True
        self.assertEqual(qc.main_cell(mask), (.06, .5))

    def test_tier_ranks_thresholds_and_precedence(self):
        rows = [dict(tier="high_mag", lap_var=i, grad_p90=i) for i in range(1, 11)]
        rows.append(dict(tier="low_mag", lap_var=.1, grad_p90=.1))
        qc.rank_sharpness(rows)
        self.assertEqual(rows[0]["sharpness_pct_in_tier"], 10)
        self.assertEqual(rows[-1]["sharpness_pct_in_tier"], 100)
        base = dict(rows[1], contrast_span=3500, clip_black_pct=.25, clip_white_pct=.45,
                    tissue_pct=.25, dark_block_pct=.10, has_sidecar=True)
        self.assertEqual(qc.classify(base), ("AUTO_PASS", []))
        for key, value in dict(contrast_span=3499, clip_black_pct=.251, clip_white_pct=.451,
                               tissue_pct=.059, dark_block_pct=.281).items():
            with self.subTest(key=key):
                self.assertEqual(qc.classify(dict(base, **{key: value}, has_sidecar=False))[0],
                                 "AUTO_EXCLUDE")
        for key, value in dict(lap_var=.001, sharpness_pct_in_tier=12, tissue_pct=.249,
                               dark_block_pct=.28, has_sidecar=False).items():
            with self.subTest(key=key):
                self.assertEqual(qc.classify(dict(base, **{key: value}))[0], "REVIEW_BORDERLINE")
        low = dict(base, tier="low_mag", main_cell_area_pct=.08, border_touch_ratio=.30,
                   tissue_pct=.12)
        self.assertEqual(qc.classify(low)[0], "AUTO_PASS")
        for key, value in dict(main_cell_area_pct=.079, border_touch_ratio=.301, tissue_pct=.06).items():
            self.assertEqual(qc.classify(dict(low, **{key: value}))[0], "REVIEW_BORDERLINE")


class TestReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.raw, self.pred, self.out = [self.work / p for p in ("raw", "pred", "out")]
        self.pred.mkdir()
        self.raw.mkdir()
        self.edits = self.work / "edits.json"
        self.decisions = self.work / "decisions.json"
        self.report = importlib.import_module("06_quantify_report")
        self.editor = importlib.import_module("07_apply_review_edits")

    def sample(self, group="NC", mag=5000, name="a", original=None):
        folder = self.raw / group
        folder.mkdir(exist_ok=True)
        image = folder / ((original or name) + ".tif")
        _make_synthetic_tem(image, mag=mag, px_nm=2.0)
        labels = ["Cyto", "Nu", "DMS_candidate"] if mag == 5000 else ["Mito", "MVB", "Ly"]
        shapes = [tem_io.make_shape(label, [[10, 10], [300-i*80, 10], [180, 200]],
                                    confidence=.65 if i else .98, needs_review=i == 2)
                  for i, label in enumerate(labels)]
        path = self.pred / group / (name + ".json")
        tem_io.write_labelme_json(path, image.name, 512, 400, shapes,
                                  tem_metadata={"active_height": 360})
        return path

    def generate(self, *extra):
        cmd = [sys.executable, "-B", str(SCRIPTS_DIR / "06_quantify_report.py"),
               "--input-dir", self.pred, "--images-root", self.raw,
               "--output-dir", self.out, "--thumb-width", "384", *extra]
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8",
                                env=dict(os.environ, PYTHONIOENCODING="utf-8", MPLCONFIGDIR=str(self.work / "mpl")))
        self.assertEqual(result.returncode, 0, result.stderr)
        return (self.out / "review_report.html").read_text(encoding="utf-8")

    def test_multigroup_qc_vlm_html_audit(self):
        for group in ("NC", "KP457"):
            self.sample(group)
            self.sample(group, 15000, "b")
        (self.raw / "images").mkdir()
        Image.new("L", (128, 90), 65).save(self.raw / "images/a.png")
        thumbs = self.work / "qc_thumbs"
        thumbs.mkdir()
        Image.new("L", (120, 90)).save(thumbs / "x.jpg")
        audit = self.work / "qc_audit.json"
        audit.write_text(json.dumps([
            dict(rel_path="NC/a.tif", final_status="PASS_WITH_CAVEAT", final_reason="边缘·截断"),
            dict(rel_path="x.tif", final_status="EXCLUDE", auto_status="AUTO_EXCLUDE",
                 auto_reasons=["duplicate_of_annotated:NC/a.tif"], final_reason="重复图",
                 thumb_relpath="qc_thumbs/x.jpg", magnification=5000,
                 tissue_pct=.21, dark_block_pct=.18, lap_var=.123)]), encoding="utf-8")
        (self.work / "qc_summary.md").write_text("| 扫描总计 | 3 |\n| 跳过已标注 | 1 |", encoding="utf-8")
        cards = self.pred / "vlm_cards"
        cards.mkdir()
        records = []
        for i in range(25):
            card = f"card{i:02}.jpg"
            Image.new("RGB", (200, 100)).save(cards / card)
            records.append(dict(image="NC/b.tif", shape_id=2, card_path="vlm_cards/" + card,
                                note="小泡<复查>" if not i else "复核"))
        (self.pred / "vlm_triage_manifest.json").write_text(json.dumps(records), encoding="utf-8")
        html = self.generate("--title", "测试·报告", "--qc-audit", audit, "--vlm-cards-dir", self.pred)
        self.assertNotIn("\u00b7", html)
        for bad in ("ai|conf=", "shape_index=", "source_path=", "scaled_pixel_size_nm="):
            self.assertNotIn(bad, html)
        for token in ("Microsoft YaHei", "Arial", "重复图", "边缘，截断", "组织占比 21%", "清晰度 0.1", "暗块 18%",
                      'data-flags="review dms note"', "小泡&lt;复查&gt;", "Mann-Whitney U", "p = ",
                      "疑似分界膜系统", 'class="eq-display"', "window.print()", "showModal()", "@media print"):
            self.assertIn(token, html)
        self.assertEqual(html.count("<svg"), 2)
        self.assertEqual(html.count('class="fig-guide"'), 2)
        images = re.findall(r'src="data:image/jpeg;base64,([^"]+)"', html)
        self.assertEqual(len(images), 4 + 1 + 18)
        with Image.open(io.BytesIO(base64.b64decode(images[-2]))) as overlay:
            self.assertEqual(overlay.size, (384, 270))
            self.assertEqual(overlay.getpixel((360, 230)), (65, 65, 65))
        with (self.out / "morphometrics_per_object.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertAlmostEqual(float(rows[0]["area_um2"]), 290 * 190 / 2 * 4e-6)
        self.assertTrue((self.out / "prism_group_summary.csv").exists())

    def test_svg_fallback_and_pdf_failure(self):
        data = [dict(group=g, Cyto_area_um2=1, Nu_area_um2=.5, nc_ratio=1) for g in ("A", "B")]
        panels = self.report.panels_for(data, ["A", "B"], True)
        with mock.patch.dict(sys.modules, {"matplotlib": None}):
            svg = self.report.chart(panels, 3, "low_mag")
        self.assertIn("<svg", svg)
        self.assertEqual(svg.count("<circle"), 6)
        with mock.patch.object(self.report, "browsers", return_value=[]), mock.patch("builtins.print") as output:
            self.report.export_pdf(self.out)
        self.assertIn("PDF 导出失败", output.call_args.args[0])

    def test_external_basename_and_clipped_ids(self):
        path = self.sample(original="raw_name")
        (self.raw / "NC").rename(self.raw / "different")
        data = tem_io.read_labelme_json(path)
        data["shapes"][0]["points"] = [[10, 370], [80, 370], [80, 390]]
        path.write_text(json.dumps(data), encoding="utf-8")
        html = self.generate()
        self.assertIn("#1 细胞外轮廓", html)
        self.assertIn("未计入定量", html)
        self.assertIn("#2 细胞核", html)
        with (self.out / "morphometrics_per_image.csv").open(encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(float(row["Cyto_area_um2"]), 0)
        self.assertEqual(row["scale_source"], "sidecar")

    def test_review_batch_uses_original_ids_and_excludes(self):
        path = self.sample()
        other = self.sample("KP457", 15000, "b")
        edits = dict(delete=[dict(image="NC/a.tif", shape_ids=[1])],
                     relabel=[dict(image="a", shape_id=2, new_label="DMS", note="人工改标")],
                     confirm=[dict(image="NC/a.json", shape_ids=[3])],
                     exclude_images=["KP457/b.tif"])
        self.edits.write_text(json.dumps(edits), encoding="utf-8")
        self.decisions.write_text('{"old.tif":{"final_status":"PASS","final_reason":"ok"}}')
        result = subprocess.run([sys.executable, "-B", SCRIPTS_DIR / "07_apply_review_edits.py",
                                 "--json-dir", self.pred, "--edits-json", self.edits,
                                 "--qc-decisions", self.decisions], check=True, capture_output=True)
        self.assertEqual(json.loads(result.stdout), dict.fromkeys(edits, 1))
        data = tem_io.read_labelme_json(path)
        self.assertEqual(data["version"], "6.1.1")
        self.assertEqual(data["tem_metadata"]["active_height"], 360)
        self.assertEqual([s["label"] for s in data["shapes"]], ["DMS", "DMS_candidate"])
        self.assertIn("人工改标", data["shapes"][0]["description"])
        self.assertFalse(data["shapes"][1]["flags"]["needs_review"])
        self.assertFalse(other.exists())
        self.assertTrue((self.pred / "_excluded_jsons/KP457/b.json").is_file())
        decisions = qc.read_decisions(self.decisions, {"old.tif", "KP457/b.tif"})
        self.assertEqual(decisions["KP457/b.tif"]["final_status"], "EXCLUDE")
        html = self.generate()
        self.assertNotIn("KP457/b.tif", html)
        self.assertIn('data-flags="review dms"', html)

    def test_invalid_batch_leaves_files_intact(self):
        path = self.sample()
        sibling = self.sample("KP457")
        before = path.read_bytes()
        for bad in (dict(relabel=[dict(image="KP457/a", shape_id=1, new_label="unknown")]),
                    dict(confirm=[dict(image="NC/a", shape_ids=[0])]),
                    dict(confirm=[dict(image="NC/a", shape_ids=[1])]),
                    dict(exclude_images=["../bad.tif"]), dict(exclude_images=["a"])):
            self.edits.write_text(json.dumps(dict(delete=[dict(image="NC/a", shape_ids=[1])], **bad)))
            with self.assertRaises(ValueError):
                self.editor.apply_edits(self.pred, self.edits)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(sibling.exists())


if __name__ == "__main__":
    unittest.main()
