"""Tests for checks/check_trident.py on a fake TRIDENT job dir (no TRIDENT, no slides needed).

The fake outputs mimic TRIDENT 0.3.x exactly where the gate reads them:
  wsi_states/<stem>__<hash>.json  (schema_version 2, trident/State.py)
  contours_geojson/, contours/, thumbnails/
  20x_256px_0px_overlap/patches/<stem>_patches.h5   coords (n,2) + attrs (trident/IO.py coords_to_h5)
  20x_256px_0px_overlap/features_<enc>/<stem>.h5    features (n,d) + coords
Each test runs the gate as a subprocess (it calls sys.exit) with IDH_CONFIG -> a temp config.env,
so the gate file is written into the temp RESULTS/checks/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "checks" / "check_trident.py"
SLIDES = ["TCGA-AA-0001-01Z-00-DX1", "TCGA-AA-0002-01Z-00-DX1", "TCGA-BB-0003-01Z-00-DX1"]
CDIR = "20x_256px_0px_overlap"
CONFIG_KEYS = ["NAME", "DATA_DIR", "WORK_ROOT", "JOB_DIR", "RESULTS", "VENV", "TRIDENT_SRC", "ENCODER",
               "MAG", "PATCH", "OVERLAP", "SEGMENTER", "GPUS", "BATCH_SIZE", "LABELS_CSV", "SEED", "N_FOLDS"]


# ---------------------------------------------------------------------------------------------
# fake job dir builders
# ---------------------------------------------------------------------------------------------
def write_state(job: Path, stem: str, task: str, status: str, reason=None, message=None, duration=12.5):
    sdir = job / "wsi_states"
    sdir.mkdir(parents=True, exist_ok=True)
    fp = sdir / f"{stem}__0123456789ab.json"
    st = json.loads(fp.read_text()) if fp.exists() else {
        "schema_version": 2, "trident_version": "0.3.2",
        "slide": {"id": f"{stem}.svs__0123456789ab", "name": stem, "ext": ".svs",
                  "abs_path": f"/data/train/{stem}.svs", "rel_path": None, "reader_type": "OpenSlideWSI"},
        "meta": {"mpp": 0.25, "mag": 40}, "tasks": {}, "summary": {}, "resume": {},
        "updated_at": "2026-12-08T10:00:00+0000"}
    st["tasks"][task] = {
        "status": status, "reason": reason, "message": message, "outputs": {}, "_active_attempt_id": None,
        "attempts": [{"attempt_id": "abc", "started_at": "x", "started_epoch": 0.0, "finished_at": "y",
                      "finished_epoch": duration, "duration_s": duration,
                      "result": status, "error": message if status == "error" else None}]}
    fp.write_text(json.dumps(st, indent=2, sort_keys=True))


def write_seg(job: Path, stem: str, n_polys: int = 1):
    for d in ("contours_geojson", "contours", "thumbnails"):
        (job / d).mkdir(parents=True, exist_ok=True)
    feats = [{"type": "Feature", "properties": {"tissue_id": i},
              "geometry": {"type": "Polygon",
                           "coordinates": [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]}}
             for i in range(n_polys)]
    (job / "contours_geojson" / f"{stem}.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}))
    (job / "contours" / f"{stem}.jpg").write_bytes(b"\xff\xd8fakejpg")
    (job / "thumbnails" / f"{stem}.jpg").write_bytes(b"\xff\xd8fakejpg")
    write_state(job, stem, "segmentation", "completed", message="Tissue segmented.")


def coords_attrs(patch_size=256, mag=20, overlap=0, stem="x"):
    return {"patch_size": patch_size, "patch_size_level0": patch_size * 40 // mag, "level0_magnification": 40,
            "target_magnification": mag, "overlap": overlap, "name": stem, "savetodir": "/job",
            "level0_width": 10000, "level0_height": 8000}


def write_coords(job: Path, stem: str, n: int = 50, shape=None, **attr_kw):
    pdir = job / CDIR / "patches"
    pdir.mkdir(parents=True, exist_ok=True)
    arr = np.zeros(shape if shape else (n, 2), dtype=np.int64)
    with h5py.File(pdir / f"{stem}_patches.h5", "w") as f:
        ds = f.create_dataset("coords", data=arr)
        for k, v in coords_attrs(stem=stem, **attr_kw).items():
            ds.attrs[k] = v
    write_state(job, stem, f"coords:{CDIR}", "completed", message="Patch coords generated.")


def write_feats(job: Path, stem: str, n: int = 50, d: int = 1024, enc: str = "uni_v1", nan=False):
    fdir = job / CDIR / f"features_{enc}"
    fdir.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(0).standard_normal((n, d)).astype(np.float32)
    if nan and n:
        x[n - 1, 3] = np.nan
    with h5py.File(fdir / f"{stem}.h5", "w") as f:
        ds = f.create_dataset("features", data=x)
        ds.attrs["encoder"] = enc
        ds.attrs["name"] = stem
        f.create_dataset("coords", data=np.zeros((n, 2), dtype=np.int64))
    write_state(job, stem, f"patch_features:{enc}:{CDIR}", "completed", message="Patch features extracted.")


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def env(tmp_path):
    """Temp config + wsi list; returns dict with paths and a run() helper."""
    work = tmp_path / "work"
    job = work / "trident_job"
    res = work / "results"
    res.mkdir(parents=True)
    job.mkdir(parents=True)
    cfg = tmp_path / "config.env"
    cfg.write_text("\n".join([
        "NAME=tester", f"DATA_DIR={tmp_path}/data", f"WORK_ROOT={work}",
        "JOB_DIR=${WORK_ROOT}/trident_job", "RESULTS=${WORK_ROOT}/results", "VENV=${WORK_ROOT}/.venv",
        f"TRIDENT_SRC={tmp_path}/TRIDENT", "ENCODER=uni_v1   # 1024-d", "MAG=20", "PATCH=256", "OVERLAP=0",
        "SEGMENTER=auto", "GPUS=auto", "BATCH_SIZE=64", "LABELS_CSV=", "SEED=0", "N_FOLDS=5", ""]))
    lst = res / "wsi_list_all.csv"
    lst.write_text("wsi,mpp\n" + "".join(
        f"{'train/IDH+' if i < 2 else 'test'}/{s}.svs,0.25\n" for i, s in enumerate(SLIDES)))

    def run(stage, *extra, overrides=None):
        e = {k: v for k, v in os.environ.items() if k not in CONFIG_KEYS}
        e["IDH_CONFIG"] = str(cfg)
        e.update(overrides or {})
        p = subprocess.run([sys.executable, str(GATE), "--stage", stage, *extra],
                           capture_output=True, text=True, env=e, cwd=str(tmp_path))
        return p.returncode, p.stdout + p.stderr

    return {"job": job, "res": res, "list": lst, "run": run, "cfg": cfg}


def full_job(job: Path, upto: str = "feats"):
    for s in SLIDES:
        write_seg(job, s)
        if upto in ("coords", "feats"):
            write_coords(job, s, n=40 + SLIDES.index(s))
        if upto == "feats":
            write_feats(job, s, n=40 + SLIDES.index(s))


def fail_lines(out: str) -> list[str]:
    return [l for l in out.splitlines() if l.startswith("FAIL")]


# ---------------------------------------------------------------------------------------------
# seg
# ---------------------------------------------------------------------------------------------
def test_seg_pass_writes_gate_file(env):
    full_job(env["job"], "seg")
    rc, out = env["run"]("seg")
    assert rc == 0, out
    assert not fail_lines(out)
    gate = env["res"] / "checks" / "R2_seg.txt"
    assert gate.is_file() and gate.read_text().rstrip().endswith("GATE PASS")
    assert "segmentation time" in out


def test_seg_missing_geojson_and_jpg(env):
    full_job(env["job"], "seg")
    (env["job"] / "contours_geojson" / f"{SLIDES[0]}.geojson").unlink()
    (env["job"] / "contours" / f"{SLIDES[1]}.jpg").unlink()
    rc, out = env["run"]("seg")
    assert rc == 1
    fails = fail_lines(out)
    assert any("geojson" in l and SLIDES[0] in l for l in fails), out
    assert any("contours/<id>.jpg" in l and SLIDES[1] in l for l in fails), out
    assert (env["res"] / "checks" / "R2_seg.txt").read_text().rstrip().endswith("GATE FAIL")


def test_seg_errored_slide_listed_with_reason(env):
    full_job(env["job"], "seg")
    write_state(env["job"], SLIDES[2], "segmentation", "error", message="ERROR: OpenSlideError: corrupt tile")
    rc, out = env["run"]("seg")
    assert rc == 1
    assert any("errored" in l and SLIDES[2] in l for l in fail_lines(out)), out
    assert "corrupt tile" in out


def test_seg_empty_tissue(env):
    full_job(env["job"], "seg")
    write_seg(env["job"], SLIDES[1], n_polys=0)
    write_state(env["job"], SLIDES[1], "segmentation", "completed", reason="empty_geodataframe",
                message="Segmentation returned an empty GeoDataFrame (no tissue detected).")
    rc, out = env["run"]("seg")
    assert rc == 1
    assert any("tissue" in l and SLIDES[1] in l for l in fail_lines(out)), out


def test_seg_stale_lock(env):
    full_job(env["job"], "seg")
    (env["job"] / "contours" / f"{SLIDES[0]}.jpg.lock").write_text("{}")
    rc, out = env["run"]("seg")
    assert rc == 1 and any(".lock" in l for l in fail_lines(out)), out


def test_duplicate_stems_fail(env):
    full_job(env["job"], "seg")
    env["list"].write_text(env["list"].read_text() + f"test/{SLIDES[0]}.svs,0.25\n")
    rc, out = env["run"]("seg")
    assert rc == 1 and any("unique" in l for l in fail_lines(out)), out


def test_missing_list_fails(env):
    env["list"].unlink()
    rc, out = env["run"]("seg")
    assert rc == 1 and any("list exists" in l for l in fail_lines(out)), out


def test_custom_job_dir_list_and_node(env, tmp_path):
    other = tmp_path / "trident_job_penmarks"
    write_seg(other, SLIDES[0])
    sub = tmp_path / "sub.csv"
    sub.write_text(f"wsi,mpp\ntrain/IDH+/{SLIDES[0]}.svs,0.25\n")
    rc, out = env["run"]("seg", "--job_dir", str(other), "--list", str(sub), "--node", "R3x_seg_penmarks")
    assert rc == 0, out
    assert (env["res"] / "checks" / "R3x_seg_penmarks.txt").is_file()
    assert not (env["res"] / "checks" / "R2_seg.txt").exists()


# ---------------------------------------------------------------------------------------------
# coords
# ---------------------------------------------------------------------------------------------
def test_coords_pass(env):
    full_job(env["job"], "coords")
    rc, out = env["run"]("coords")
    assert rc == 0, out
    assert "total patches: 123 over 3 slides" in out
    assert (env["res"] / "checks" / "R4_coords.txt").read_text().rstrip().endswith("GATE PASS")


def test_coords_missing_h5_reports_state_reason(env):
    full_job(env["job"], "coords")
    (env["job"] / CDIR / "patches" / f"{SLIDES[2]}_patches.h5").unlink()
    write_state(env["job"], SLIDES[2], f"coords:{CDIR}", "skipped", reason="empty_geodataframe",
                message="Tissue GeoDataFrame is empty; no coordinates to extract.")
    rc, out = env["run"]("coords")
    assert rc == 1
    assert any("_patches.h5 per slide" in l and SLIDES[2] in l for l in fail_lines(out)), out
    assert "empty_geodataframe" in out


def test_coords_zero_patches(env):
    full_job(env["job"], "coords")
    write_coords(env["job"], SLIDES[0], n=0)
    rc, out = env["run"]("coords")
    assert rc == 1 and any("n_patches > 0" in l and SLIDES[0] in l for l in fail_lines(out)), out


def test_coords_bad_shape(env):
    full_job(env["job"], "coords")
    write_coords(env["job"], SLIDES[0], shape=(10, 3))
    rc, out = env["run"]("coords")
    assert rc == 1 and any("(n, 2)" in l and SLIDES[0] in l for l in fail_lines(out)), out


def test_coords_attr_mismatch(env):
    full_job(env["job"], "coords")
    write_coords(env["job"], SLIDES[1], patch_size=512)
    rc, out = env["run"]("coords")
    assert rc == 1 and any("attrs match config" in l and SLIDES[1] in l for l in fail_lines(out)), out
    assert "patch_size=512" in out


def test_coords_errored_state(env):
    full_job(env["job"], "coords")
    write_state(env["job"], SLIDES[1], f"coords:{CDIR}", "error", message="ERROR: boom")
    rc, out = env["run"]("coords")
    assert rc == 1 and any("errored" in l and SLIDES[1] in l for l in fail_lines(out)), out


# ---------------------------------------------------------------------------------------------
# feats
# ---------------------------------------------------------------------------------------------
def test_feats_pass(env):
    full_job(env["job"], "feats")
    rc, out = env["run"]("feats")
    assert rc == 0, out
    assert "total patches embedded: 123; d = 1024" in out
    assert (env["res"] / "checks" / "R5_feats.txt").read_text().rstrip().endswith("GATE PASS")


def test_feats_missing_file(env):
    full_job(env["job"], "feats")
    (env["job"] / CDIR / "features_uni_v1" / f"{SLIDES[0]}.h5").unlink()
    write_state(env["job"], SLIDES[0], f"patch_features:uni_v1:{CDIR}", "skipped", reason="coords_not_found")
    rc, out = env["run"]("feats")
    assert rc == 1 and any("per slide" in l and SLIDES[0] in l for l in fail_lines(out)), out
    assert "coords_not_found" in out


def test_feats_inconsistent_dim(env):
    full_job(env["job"], "feats")
    write_feats(env["job"], SLIDES[1], n=41, d=768)
    rc, out = env["run"]("feats")
    fails = fail_lines(out)
    assert rc == 1
    assert any("same embedding dim" in l for l in fails), out
    assert any("d == 1024" in l for l in fails), out


def test_feats_wrong_expected_dim_all_slides(env):
    full_job(env["job"], "seg")
    for s in SLIDES:
        write_coords(env["job"], s, n=5)
        write_feats(env["job"], s, n=5, d=512)
    rc, out = env["run"]("feats")
    fails = fail_lines(out)
    assert rc == 1
    assert not any("same embedding dim" in l for l in fails)      # consistent ...
    assert any("d == 1024" in l for l in fails), out                # ... but not UNI's 1024


def test_feats_unknown_encoder_only_consistency(env):
    full_job(env["job"], "seg")
    for s in SLIDES:
        write_coords(env["job"], s, n=5)
        write_feats(env["job"], s, n=5, d=1536, enc="virchow2")
    rc, out = env["run"]("feats", overrides={"ENCODER": "virchow2"})
    assert rc == 0, out
    assert "no known dim" in out


def test_feats_n_mismatch_with_coords(env):
    full_job(env["job"], "feats")
    write_feats(env["job"], SLIDES[2], n=7)
    rc, out = env["run"]("feats")
    assert rc == 1 and any("coords n" in l and SLIDES[2] in l for l in fail_lines(out)), out


def test_feats_nan(env):
    full_job(env["job"], "feats")
    write_feats(env["job"], SLIDES[0], n=40, nan=True)
    rc, out = env["run"]("feats")
    assert rc == 1 and any("NaN" in l and SLIDES[0] in l for l in fail_lines(out)), out


def test_feats_empty(env):
    full_job(env["job"], "feats")
    write_coords(env["job"], SLIDES[0], n=0)
    write_feats(env["job"], SLIDES[0], n=0)
    rc, out = env["run"]("feats")
    assert rc == 1 and any(">0 feature rows" in l and SLIDES[0] in l for l in fail_lines(out)), out


def test_nan_check_is_chunked(env, monkeypatch):
    """Large matrix spanning several chunks: NaN in the last chunk is still found."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_trident_under_test", GATE)
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    monkeypatch.setattr(ct, "NAN_CHUNK", 7)
    fp = env["job"] / "big.h5"
    x = np.ones((50, 4), dtype=np.float32)
    x[49, 0] = np.inf
    with h5py.File(fp, "w") as f:
        f.create_dataset("features", data=x)
    with h5py.File(fp, "r") as f:
        assert ct._finite_in_chunks(f["features"]) is False
    x[49, 0] = 1.0
    with h5py.File(fp, "w") as f:
        f.create_dataset("features", data=x)
    with h5py.File(fp, "r") as f:
        assert ct._finite_in_chunks(f["features"]) is True
