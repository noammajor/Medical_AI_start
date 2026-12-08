"""Tests for B4: src/seg_qa.py, src/patch_stats.py and their gates, on a fully synthetic job_dir.

The fixture fakes what TRIDENT + inventory would produce for 6 slides (5 readable):
  A1, A2  IDH+  same patient, clean tissue rectangle (A2 has no mpp -> objective-power fallback)
  B1      IDH-  blue pen mark inside the mask + 12 tiny fragments            -> Q2.3 flags
  C1      IDH-  mask = whole slide, mostly white glass inside                -> Q2.1 flags
  D1      test  tissue outside the mask                                      -> Q2.2 flag
  E1      unreadable slide (excluded everywhere)
Slide files are junk bytes, so the patch-image step must skip gracefully. A separate test writes a
real tiled TIFF that openslide can open (only if openslide + tifffile are installed).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

h5py = pytest.importorskip("h5py")
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H, THUMB = 20000, 15000, (400, 300)      # level-0 size and thumbnail size (scale 0.02)
PINK, BLUE, GLASS = (210, 120, 180), (30, 110, 200), (242, 242, 240)

SLIDES = {
    "TCGA-AA-0001-01Z-00-DX1": dict(split="train", label=1, mpp=0.25, n=100),
    "TCGA-AA-0001-01Z-00-DX2": dict(split="train", label=1, mpp=np.nan, n=80),
    "TCGA-BB-0002-01Z-00-DX1": dict(split="train", label=0, mpp=0.25, n=50),
    "TCGA-CC-0003-01Z-00-DX1": dict(split="train", label=0, mpp=0.25, n=30),
    "TCGA-DD-0004-01Z-00-DX1": dict(split="test", label=None, mpp=0.25, n=10),
}
UNREADABLE = "TCGA-EE-0005-01Z-00-DX1"


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def write_geojson(path: Path, polys):
    feats = [{"type": "Feature", "properties": {"tissue_id": i},
              "geometry": {"type": "Polygon", "coordinates": p}} for i, p in enumerate(polys)]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


def thumb_box(x0, y0, x1, y1):
    s = THUMB[0] / W
    return [x0 * s, y0 * s, x1 * s, y1 * s]


def write_h5(path: Path, n: int, rng, ps=256, ps0=512):
    coords = rng.integers(0, 4000, size=(n, 2)).astype(np.int64)
    with h5py.File(path, "w") as f:
        d = f.create_dataset("coords", data=coords.reshape(-1, 2))
        for k, v in dict(patch_size=ps, patch_size_level0=ps0, level0_magnification=40,
                         target_magnification=20, overlap=0, name=path.stem,
                         level0_width=W, level0_height=H).items():
            d.attrs[k] = v


def make_fixture(tmp: Path) -> dict:
    data, job, res = tmp / "data", tmp / "job", tmp / "results"
    for d in (data, job / "contours_geojson", job / "contours", job / "thumbnails",
              job / "20x_256px_0px_overlap" / "patches", res):
        d.mkdir(parents=True, exist_ok=True)
    cfg = tmp / "config.env"
    cfg.write_text(f"NAME=test\nDATA_DIR={data}\nWORK_ROOT={tmp}\nJOB_DIR={job}\nRESULTS={res}\n"
                   "ENCODER=uni_v1\nMAG=20\nPATCH=256\nOVERLAP=0\nSEED=0\n")
    rng = np.random.default_rng(0)
    tissue = (4000, 3000, 16000, 12000)
    rows = []
    for sid, s in list(SLIDES.items()) + [(UNREADABLE, dict(split="train", label=1, mpp=0.25, n=0))]:
        (data / f"{sid}.svs").write_bytes(b"not a real slide")
        lab = "" if s["label"] is None else s["label"]
        rows.append(dict(slide_id=sid, slide_file=f"{sid}.svs", case_id=sid[:12], split=s["split"],
                         label=lab, label_name={1: "IDH+", 0: "IDH-"}.get(s["label"], ""),
                         mpp=s["mpp"], width=W, height=H, objective_power=40,
                         readable=sid != UNREADABLE))
        if sid == UNREADABLE:
            continue
        img = Image.new("RGB", THUMB, GLASS)
        d = ImageDraw.Draw(img)
        polys = [[rect(*tissue)]]
        d.rectangle(thumb_box(*tissue), fill=PINK)
        if sid.startswith("TCGA-BB"):                       # pen mark + debris specks
            d.rectangle(thumb_box(5000, 4000, 8000, 7000), fill=BLUE)
            polys += [[rect(17000 + 150 * i, 13000, 17100 + 150 * i, 13100)] for i in range(12)]
        if sid.startswith("TCGA-CC"):                       # whole slide called tissue
            polys = [[rect(0, 0, W, H)]]
        if sid.startswith("TCGA-DD"):                       # right part of tissue missed
            polys = [[rect(4000, 3000, 10000, 12000)]]
            d.rectangle(thumb_box(11000, 3000, 16000, 12000), fill=PINK)
        write_geojson(job / "contours_geojson" / f"{sid}.geojson", polys)
        img.save(job / "thumbnails" / f"{sid}.jpg", quality=95)
        con = img.copy()
        for p in polys:
            ImageDraw.Draw(con).line([tuple(np.array(q) * THUMB[0] / W) for q in p[0]],
                                     fill=(0, 255, 0), width=2)
        con.save(job / "contours" / f"{sid}.jpg", quality=95)
        write_h5(job / "20x_256px_0px_overlap" / "patches" / f"{sid}_patches.h5", s["n"], rng)
    pd.DataFrame(rows).to_csv(res / "manifest.csv", index=False)
    return dict(cfg=cfg, data=data, job=job, res=res)


def run(script: str, cfg: Path, *args) -> subprocess.CompletedProcess:
    env = {**os.environ, "IDH_CONFIG": str(cfg), "MPLBACKEND": "Agg"}
    for k in ("JOB_DIR", "RESULTS", "DATA_DIR", "WORK_ROOT"):   # config file must win in tests
        env.pop(k, None)
    return subprocess.run([sys.executable, str(ROOT / script), *args], env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.fixture
def fx(tmp_path):
    return make_fixture(tmp_path)


def test_seg_qa_and_gate(fx):
    r = run("src/seg_qa.py", fx["cfg"])
    assert r.returncode == 0, r.stdout + r.stderr
    out = fx["res"] / "seg_qa"
    df = pd.read_csv(out / "seg_qa.csv").set_index("slide_id")
    assert len(df) == 5 and UNREADABLE not in df.index
    a1 = df.loc["TCGA-AA-0001-01Z-00-DX1"]
    # 12000 x 9000 px at 0.25 um/px = 3000 x 2250 um = 6.75 mm^2
    assert a1["tissue_area_mm2"] == pytest.approx(6.75, rel=1e-6)
    assert a1["tissue_fraction"] == pytest.approx(0.36, rel=1e-6)
    a2 = df.loc["TCGA-AA-0001-01Z-00-DX2"]
    assert a2["mpp_source"] == "objective_power" and a2["tissue_area_mm2"] == pytest.approx(6.75)
    assert pd.isna(a1["flags"]) or a1["flags"] == ""
    flags = {s: set(str(f).split(";")) for s, f in df["flags"].fillna("").items()}
    assert {"pen_colour_in_mask", "many_tiny_fragments"} <= flags["TCGA-BB-0002-01Z-00-DX1"]
    assert df.loc["TCGA-BB-0002-01Z-00-DX1", "n_tiny_polygons"] == 12
    assert {"white_in_mask", "touches_border", "very_high_tissue"} <= flags["TCGA-CC-0003-01Z-00-DX1"]
    assert "possible_missed_tissue" in flags["TCGA-DD-0004-01Z-00-DX1"]

    fl = pd.read_csv(out / "flagged_slides.csv")
    assert "slide_id" in fl.columns and "TCGA-AA-0001-01Z-00-DX1" not in set(fl["slide_id"])
    assert (out / "contact_sheet_01.jpg").exists()
    assert (out / "tissue_area_by_label.png").exists()
    assert "Q2.1" in (out / "seg_qa_summary.md").read_text()

    # idempotent: a second run rebuilds the folder and gives the same table
    (out / "stale.txt").write_text("x")
    assert run("src/seg_qa.py", fx["cfg"]).returncode == 0
    assert not (out / "stale.txt").exists()

    g = run("checks/check_seg_qa.py", fx["cfg"])
    assert g.returncode == 0, g.stdout + g.stderr
    assert "GATE PASS" in (fx["res"] / "checks" / "R3_seg_qa.txt").read_text()


def test_seg_qa_gate_fails_on_missing_geojson(fx):
    (fx["job"] / "contours_geojson" / "TCGA-DD-0004-01Z-00-DX1.geojson").unlink()
    assert run("src/seg_qa.py", fx["cfg"]).returncode == 0
    g = run("checks/check_seg_qa.py", fx["cfg"])
    assert g.returncode == 1
    assert "FAIL no NaN in area columns" in g.stdout


def test_patch_stats_and_gate(fx):
    assert run("src/seg_qa.py", fx["cfg"]).returncode == 0      # gives tissue_area_mm2
    r = run("src/patch_stats.py", fx["cfg"])
    assert r.returncode == 0, r.stdout + r.stderr
    out = fx["res"] / "patches"
    ps = pd.read_csv(out / "patch_counts_per_slide.csv")
    pc = pd.read_csv(out / "patch_counts_per_case.csv")
    assert len(ps) == 5 and ps["n_patches"].sum() == 270 == pc["n_patches"].sum()
    aa = pc.set_index("case_id").loc["TCGA-AA-0001"]
    assert aa["n_slides"] == 2 and aa["n_patches"] == 180 and aa["label_name"] == "IDH+"
    a1 = ps.set_index("slide_id").loc["TCGA-AA-0001-01Z-00-DX1"]
    assert a1["patches_per_mm2"] == pytest.approx(100 / 6.75)
    assert (out / "patch_count_hist.png").exists()
    st = json.loads((out / "patch_examples_status.json").read_text())
    assert st["grids"] == [] and st["skipped"]              # junk slides -> skipped, no crash
    assert json.loads((out / "label_vs_count.json").read_text())["n_pos"] == 2

    g = run("checks/check_patch_stats.py", fx["cfg"])
    assert g.returncode == 0, g.stdout + g.stderr
    assert "INFO no example patch grids" in g.stdout


def test_patch_gate_fails_on_zero_patches(fx):
    rng = np.random.default_rng(1)
    write_h5(fx["job"] / "20x_256px_0px_overlap" / "patches" / "TCGA-CC-0003-01Z-00-DX1_patches.h5",
             0, rng)
    assert run("src/patch_stats.py", fx["cfg"]).returncode == 0
    g = run("checks/check_patch_stats.py", fx["cfg"])
    assert g.returncode == 1
    assert "FAIL every slide has n_patches > 0" in g.stdout and "TCGA-CC-0003" in g.stdout


def _openslide_ok() -> bool:
    try:
        import openslide  # noqa: F401
        import tifffile  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _openslide_ok(), reason="needs openslide + tifffile")
def test_patch_examples_with_real_tiff(fx):
    """Replace the junk slides with tiled TIFFs openslide can read -> example grids are produced."""
    import tifffile
    rng = np.random.default_rng(2)
    arr = rng.integers(0, 255, size=(4608, 4608, 3), dtype=np.uint8)
    tif = fx["data"] / "real.tiff"
    tifffile.imwrite(tif, arr, tile=(256, 256), photometric="rgb")
    man = pd.read_csv(fx["res"] / "manifest.csv")
    man["slide_file"] = str(tif)                            # absolute path is accepted too
    man.to_csv(fx["res"] / "manifest.csv", index=False)
    r = run("src/patch_stats.py", fx["cfg"])
    assert r.returncode == 0, r.stdout + r.stderr
    out = fx["res"] / "patches"
    st = json.loads((out / "patch_examples_status.json").read_text())
    assert len(st["grids"]) == 5, st                       # 4 example slides + lowcount
    assert (out / "patch_examples_lowcount.jpg").exists()
    im = Image.open(out / "patch_examples_TCGA-AA-0001-01Z-00-DX1.jpg") if (
        out / "patch_examples_TCGA-AA-0001-01Z-00-DX1.jpg").exists() else None
    assert im is None or im.size[0] == 4 * 160
    assert run("checks/check_patch_stats.py", fx["cfg"]).returncode == 0
