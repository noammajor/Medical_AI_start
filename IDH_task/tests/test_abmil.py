"""Tests for R7b (src/train_abmil.py + checks/check_abmil.py) on tiny synthetic bags.

Run: python -m pytest -q tests/test_abmil.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

N_TRAIN, N_TEST, D = 16, 4, 32


# ---------------------------------------------------------------------------------------------
# Unit: model
# ---------------------------------------------------------------------------------------------
def test_forward_shape_and_attention_sums_to_one():
    from train_abmil import GatedABMIL
    torch.manual_seed(0)
    model = GatedABMIL(in_dim=D, hidden=16, attn_dim=8, dropout=0.0).eval()
    for n in (1, 7, 300):
        x = torch.randn(n, D)
        logit, alpha = model(x)
        assert logit.shape == torch.Size([])
        assert alpha.shape == (n,)
        assert (alpha >= 0).all()
        assert torch.isclose(alpha.sum(), torch.tensor(1.0), atol=1e-5)
    logit3, alpha3 = model(x.unsqueeze(0))            # (1, n, d) accepted too
    assert torch.allclose(logit3, logit) and torch.allclose(alpha3, alpha)


def test_chunked_prediction_equals_full_forward():
    from train_abmil import GatedABMIL
    torch.manual_seed(0)
    model = GatedABMIL(in_dim=D, hidden=16, attn_dim=8, dropout=0.0).eval()
    x = torch.randn(1000, D)
    with torch.no_grad():
        logit, alpha = model(x)
    p, a = model.predict_bag(x, chunk=64)
    assert abs(p - torch.sigmoid(logit).item()) < 1e-5
    assert np.allclose(a, alpha.numpy(), atol=1e-6)


# ---------------------------------------------------------------------------------------------
# End-to-end on a fake project
# ---------------------------------------------------------------------------------------------
@pytest.fixture()
def fake_project(tmp_path):
    """Temp config.env + manifest + feature h5 files. IDH+ bags have a planted signal in ~10% of
    their patches (shifted first 4 dims); the rest of every bag is pure noise — the MIL setting."""
    rng = np.random.default_rng(0)
    work = tmp_path / "work"
    cfg = tmp_path / "config.env"
    cfg.write_text(
        f"NAME=test\nDATA_DIR={tmp_path}/data\nWORK_ROOT={work}\nJOB_DIR={work}/trident_job\n"
        f"RESULTS={work}/results\nENCODER=fake_enc\nMAG=20\nPATCH=256\nOVERLAP=0\n"
        "SEED=0\nN_FOLDS=4\n")
    env = {**os.environ, "IDH_CONFIG": str(cfg)}
    for k in ("NAME", "DATA_DIR", "WORK_ROOT", "JOB_DIR", "RESULTS", "ENCODER", "MAG", "PATCH",
              "OVERLAP", "SEED", "N_FOLDS"):
        env.pop(k, None)

    feats = work / "trident_job" / "20x_256px_0px_overlap" / "features_fake_enc"
    thumbs = work / "trident_job" / "thumbnails"
    feats.mkdir(parents=True)
    thumbs.mkdir(parents=True)
    results = work / "results"
    results.mkdir(parents=True)

    # 16 train slides from 12 patients (patients 0-3 have 2 slides -> exercises grouping), 4 test.
    slides = [(f"TCGA-AA-{p:04d}", f"TCGA-AA-{p:04d}-01Z-00-DX{dx}", "train", p % 2)
              for p in range(12) for dx in ((1, 2) if p < 4 else (1,))]
    slides += [(f"TCGA-BB-{p:04d}", f"TCGA-BB-{p:04d}-01Z-00-DX1", "test", np.nan) for p in range(N_TEST)]
    assert len(slides) == N_TRAIN + N_TEST
    rows = []
    for i, (case, sid, split, label) in enumerate(slides):
        n = int(rng.integers(40, 300))
        x = rng.normal(size=(n, D)).astype(np.float32)
        is_pos = label == 1 if split == "train" else bool(i % 2)
        if is_pos:
            k = max(2, n // 10)
            x[rng.choice(n, k, replace=False), :4] += 3.0
        grid = np.stack(np.meshgrid(np.arange(20), np.arange(20)), -1).reshape(-1, 2)[:n] * 512
        with h5py.File(feats / f"{sid}.h5", "w") as f:
            f.create_dataset("features", data=x)
            c = f.create_dataset("coords", data=grid.astype(np.int64))
            c.attrs["patch_size_level0"] = 512
        if split == "train":
            from PIL import Image
            Image.new("RGB", (100, 100), (230, 200, 220)).save(thumbs / f"{sid}.jpg")
        rows.append(dict(slide_id=sid, slide_file=f"{sid}.svs", case_id=case, split=split,
                         label=label, label_name="", mpp=0.5, width=10240, height=10240,
                         objective_power=20, readable=True))
    pd.DataFrame(rows).to_csv(results / "manifest.csv", index=False)
    return {"env": env, "results": results, "tmp": tmp_path}


def _run(script: str, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / script), *args], env=env, cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def test_end_to_end_train_then_check(fake_project):
    env, results = fake_project["env"], fake_project["results"]

    # Pretend R7 already ran: write its folds.csv so the "same folds as LR" path is exercised.
    from common import load_manifest, make_grouped_folds
    man = load_manifest(results / "manifest.csv")
    tr = man[man["split"] == "train"]
    (results / "model").mkdir()
    make_grouped_folds(tr, 4, 0).to_csv(results / "model" / "folds.csv", index=False)

    r = _run("src/train_abmil.py", env, "--epochs", "2", "--max_patches", "64",
             "--device", "cpu", "--hidden", "32", "--attn_dim", "16")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "folds identical to" in r.stdout

    out = results / "model_abmil"
    for name in ("cv_predictions.csv", "cv_metrics.json", "model_final.pt",
                 "test_predictions.csv", "training_curves.png"):
        assert (out / name).exists(), name
    assert len(list((out / "attention_examples").glob("*_attention.png"))) == 2

    c = _run("checks/check_abmil.py", env)
    assert c.returncode == 0, c.stdout + c.stderr
    assert "GATE PASS" in c.stdout
    assert (results / "checks" / "R7b_abmil.txt").exists()

    # Negative control: corrupt one fold assignment -> the gate must FAIL.
    cvp = pd.read_csv(out / "cv_predictions.csv")
    cvp.loc[0, "fold"] = (cvp.loc[0, "fold"] + 1) % 4
    cvp.to_csv(out / "cv_predictions.csv", index=False)
    bad = _run("checks/check_abmil.py", env)
    assert bad.returncode == 1
    assert "FAIL folds equal make_grouped_folds" in bad.stdout


def test_train_refuses_folds_that_differ_from_lr(fake_project):
    env, results = fake_project["env"], fake_project["results"]
    from common import load_manifest, make_grouped_folds
    man = load_manifest(results / "manifest.csv")
    folds = make_grouped_folds(man[man["split"] == "train"], 4, 0)
    folds["fold"] = (folds["fold"] + 1) % 4               # same partition, different numbering
    (results / "model").mkdir()
    folds.to_csv(results / "model" / "folds.csv", index=False)
    r = _run("src/train_abmil.py", env, "--epochs", "1", "--device", "cpu")
    assert r.returncode != 0
    assert "folds differ" in r.stderr
