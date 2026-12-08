"""B7 tests: the deliverable notebook executes on pipeline outputs and passes its gate (R9_notebook).

Two synthetic projects (no slides, no TRIDENT):
  * full    - B5's make_project (manifest + feature h5) plus fake TRIDENT seg/coords outputs
              (geojson, thumbnails, contour jpgs, patch h5 - helpers from test_qa_stats), a few log
              files; then the real pipeline scripts: seg_qa, patch_stats, aggregate_tsne, LR,
              ABMIL (2 epochs), predict_test.
  * partial - only aggregate_tsne, LR and predict_test: no seg QA, no patch stats, no ABMIL.
The notebook is executed with `jupyter nbconvert --execute` and IDH_CONFIG pointing at the temp
config; IDH_NB_STRICT=1 makes the notebook's `guarded` blocks re-raise, so any bug becomes an error.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("nbconvert")
h5py = pytest.importorskip("h5py")

from test_classifier import env_for, feats_dir, make_project, run  # noqa: E402
from test_qa_stats import rect, write_geojson, write_h5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebook" / "IDH_pipeline.ipynb"
PINK, BLUE, GLASS = (210, 120, 180), (30, 110, 200), (242, 242, 240)


def add_trident_outputs(root: Path) -> None:
    """Fake R2/R4 outputs for every slide of make_project's manifest (level 0 = 1000 x 1000 px)."""
    man = pd.read_csv(root / "results" / "manifest.csv", dtype={"slide_id": str})
    job = root / "job"
    pdir = job / "20x_256px_0px_overlap" / "patches"
    for d in ("contours_geojson", "contours", "thumbnails"):
        (job / d).mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, sid in enumerate(man.slide_id):
        img = Image.new("RGB", (200, 200), GLASS)
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 160, 160], fill=PINK)
        polys = [[rect(200, 200, 800, 800)]]
        if i % 5 == 0:                                   # pen mark inside the mask -> Q2.3 flag
            draw.rectangle([50, 50, 90, 90], fill=BLUE)
        if i % 7 == 0:                                   # mask covers glass too -> Q2.1 flags
            polys = [[rect(0, 0, 1000, 1000)]]
        write_geojson(job / "contours_geojson" / f"{sid}.geojson", polys)
        img.save(job / "thumbnails" / f"{sid}.jpg")
        con = img.copy()
        ImageDraw.Draw(con).line([tuple(np.array(q) / 5) for q in polys[0][0]], fill=(0, 255, 0), width=2)
        con.save(job / "contours" / f"{sid}.jpg")
        with h5py.File(feats_dir(root) / f"{sid}.h5", "r") as f:
            n = int(f["features"].shape[0])
        write_h5(pdir / f"{sid}_patches.h5", n, rng)


def add_logs(root: Path) -> None:
    res = root / "results"
    (res / "logs").mkdir(parents=True, exist_ok=True)
    (res / "logs" / "02_segment.log").write_text(
        "[2026-12-08 10:00:00] GPUS=0  SEGMENTER=hest  ENCODER=fake_enc  MAG=20  PATCH=256  OVERLAP=0\n"
        "===== 2026-12-08 10:00:01 =====\n"
        "cmd: python /x/TRIDENT/run_batch_of_slides.py --task seg --segmenter hest --gpus 0\n")
    (res / "logs" / "lr.log").write_text("cmd: python src/train_classifier.py --n_perm 5\n")
    (res / "trident_commit.txt").write_text("0123abc\n")
    (res / "env_report.txt").write_text("python 3.12 | torch x | (fake env report)\n")


def execute(cfg: Path, out_dir: Path) -> Path:
    env = env_for(cfg)
    env.pop("MPLBACKEND", None)
    env["IDH_NB_STRICT"] = "1"
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                        "--ExecutePreprocessor.timeout=600", "--ExecutePreprocessor.kernel_name=python3",
                        "--output-dir", str(out_dir), str(NB)],
                       env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, f"notebook execution failed:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
    out = out_dir / NB.name
    assert out.exists()
    return out


def gate(cfg: Path, *args: str) -> subprocess.CompletedProcess:
    return run("checks/check_notebook.py", cfg, *args, check=False)


def outputs_text(nb) -> str:
    parts = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            parts.append(o.get("text", "") if isinstance(o.get("text", ""), str) else "".join(o["text"]))
            parts.append(str((o.get("data") or {}).get("text/plain", "")))
            parts.append(str((o.get("data") or {}).get("text/markdown", "")))
    return "\n".join(parts)


def test_committed_notebook_matches_generator(tmp_path):
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, str(ROOT / "notebook" / "build_notebook.py"), str(out)], check=True,
                   capture_output=True)
    a = nbformat.read(str(out), as_version=4)
    b = nbformat.read(str(NB), as_version=4)
    assert [c.source for c in a.cells] == [c.source for c in b.cells], \
        "notebook/IDH_pipeline.ipynb is out of date: run python notebook/build_notebook.py"


def test_structure_gate_passes_and_fails_without_heading(tmp_path):
    cfg = make_project(tmp_path)
    r = gate(cfg, "--checks_dir", str(tmp_path / "checks"))
    assert r.returncode == 0, r.stdout + r.stderr
    nb = nbformat.read(str(NB), as_version=4)
    for c in nb.cells:
        if c.cell_type == "markdown":
            c.source = c.source.replace("## Q9.3", "## Something else")
    bad = tmp_path / "bad.ipynb"
    nbformat.write(nb, str(bad))
    r = gate(cfg, "--notebook", str(bad), "--checks_dir", str(tmp_path / "checks"))
    assert r.returncode == 1 and "FAIL heading for Q9.3" in r.stdout


def test_notebook_executes_on_full_results(tmp_path):
    cfg = make_project(tmp_path)
    add_trident_outputs(tmp_path)
    add_logs(tmp_path)
    run("src/seg_qa.py", cfg)
    run("src/patch_stats.py", cfg)
    run("src/aggregate_tsne.py", cfg)
    run("src/train_classifier.py", cfg, "--n_perm", "5", "--n_boot", "200")
    run("src/train_abmil.py", cfg, "--epochs", "2", "--max_patches", "64")
    run("src/predict_test.py", cfg)

    out = execute(cfg, tmp_path / "nb_out")
    r = gate(cfg, "--executed", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "GATE PASS" in (tmp_path / "results" / "checks" / "R9_notebook.txt").read_text()
    assert "TODO(observe) placeholders still to fill in" in r.stdout

    text = outputs_text(nbformat.read(str(out), as_version=4))
    assert "segmenter actually used: hest" in text
    assert "train_classifier.py --n_perm 5" in text          # command read from the log
    assert "ABMIL - grouped CV" in text and "kNN agreement" in text
    assert "NOT AVAILABLE: model selection" not in text


def test_notebook_executes_without_optional_artifacts(tmp_path):
    cfg = make_project(tmp_path)
    run("src/aggregate_tsne.py", cfg)
    run("src/train_classifier.py", cfg, "--n_perm", "3", "--n_boot", "100")
    run("src/predict_test.py", cfg)
    assert not (tmp_path / "results" / "seg_qa").exists()
    assert not (tmp_path / "results" / "model_abmil").exists()

    out = execute(cfg, tmp_path / "nb_out")
    r = gate(cfg, "--executed", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    text = outputs_text(nbformat.read(str(out), as_version=4))
    assert "NOT AVAILABLE: seg_qa.csv" in text
    assert "bash scripts/run_all.sh --only abmil" in text
    assert "NOT AVAILABLE: patch_counts_per_slide.csv" in text
