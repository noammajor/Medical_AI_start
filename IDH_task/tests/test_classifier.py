"""B5 tests: aggregate_tsne -> train_classifier -> predict_test -> the three gates, on synthetic data.

The fixture writes a fake project in a temp dir (its own config.env, selected via IDH_CONFIG):
24 train slides from 20 patients (4 patients have 2 slides), 6 test slides, d=64 features with
an IDH signal planted in the first few dimensions. Every script runs as a subprocess, exactly as
on the remote machine.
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

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
D = 64
COLS = ["slide_id", "slide_file", "case_id", "split", "label", "label_name",
        "mpp", "width", "height", "objective_power", "readable"]
CFG_KEYS = ["NAME", "DATA_DIR", "WORK_ROOT", "JOB_DIR", "RESULTS", "ENCODER", "MAG", "PATCH",
            "OVERLAP", "SEED", "N_FOLDS"]


def write_config(root: Path) -> Path:
    cfg = root / "config.env"
    cfg.write_text(
        "NAME=test\n"
        f"DATA_DIR={root}/data\n"
        f"WORK_ROOT={root}\n"
        "JOB_DIR=${WORK_ROOT}/job\n"
        "RESULTS=${WORK_ROOT}/results\n"
        "ENCODER=fake_enc\nMAG=20\nPATCH=256\nOVERLAP=0\nSEED=0\nN_FOLDS=5\n")
    return cfg


def env_for(cfg: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in CFG_KEYS}
    env.update(IDH_CONFIG=str(cfg), MPLBACKEND="Agg", PYTHONHASHSEED="0")
    return env


def feats_dir(root: Path) -> Path:
    return root / "job" / "20x_256px_0px_overlap" / "features_fake_enc"


def make_project(root: Path, seed: int = 0) -> Path:
    """Manifest + one features h5 per slide. Returns the config path."""
    import h5py
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(20):                         # 10 IDH+ and 10 IDH- patients
        lab = p % 2
        case = f"TCGA-{'AB' if p < 10 else 'CD'}-{p:04d}"
        for s in range(2 if p < 4 else 1):      # patients 0..3 have two slides
            rows.append((f"{case}-01Z-00-DX{s + 1}", case, "train", lab))
    for t in range(6):
        case = f"TCGA-EF-{100 + t:04d}"
        rows.append((f"{case}-01Z-00-DX1", case, "test", None))
    man = pd.DataFrame([{
        "slide_id": sid, "slide_file": f"{sid}.svs", "case_id": case, "split": split,
        "label": "" if lab is None else lab,
        "label_name": "" if lab is None else ("IDH+" if lab else "IDH-"),
        "mpp": 0.5, "width": 1000, "height": 1000, "objective_power": 20, "readable": True,
    } for sid, case, split, lab in rows], columns=COLS)
    (root / "results").mkdir(parents=True, exist_ok=True)
    man.to_csv(root / "results" / "manifest.csv", index=False)

    fd = feats_dir(root)
    fd.mkdir(parents=True, exist_ok=True)
    for sid, case, split, lab in rows:
        n = int(rng.integers(30, 200))
        shift = np.zeros(D, dtype=np.float32)
        y = lab if lab is not None else int(rng.integers(0, 2))
        shift[:4] = 1.5 * (1 if y == 1 else -1)  # planted IDH signal
        feats = rng.normal(0, 1, (n, D)).astype(np.float32) + shift
        with h5py.File(fd / f"{sid}.h5", "w") as f:
            f.create_dataset("features", data=feats)
            f.create_dataset("coords", data=rng.integers(0, 1000, (n, 2)))
    return write_config(root)


def run(script: str, cfg: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run([PY, str(ROOT / script), *args], env=env_for(cfg), cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    if check and r.returncode != 0:
        raise AssertionError(f"{script} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    return r


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    cfg = make_project(root)
    run("src/aggregate_tsne.py", cfg)
    run("src/train_classifier.py", cfg, "--n_perm", "5", "--n_boot", "200")
    run("src/predict_test.py", cfg)
    return root, cfg


def test_pipeline_outputs_and_gates_pass(project):
    root, cfg = project
    res = root / "results"
    z = np.load(res / "slide_embeddings_fake_enc.npz")
    assert z["X"].shape == (30, D) and z["X"].dtype == np.float32
    assert (z["label"][z["split"] == "test"] == -1).all()
    assert (res / "tsne_fake_enc.png").exists() and (res / "tsne_fake_enc_coords.csv").exists()
    for f in ["folds.csv", "cv_predictions.csv", "cv_metrics.json", "model.joblib", "roc_cv.png",
              "confusion_cv.png", "test_predictions.csv", "train_metrics.json"]:
        assert (res / "model" / f).exists(), f
    m = json.loads((res / "model" / "cv_metrics.json").read_text())
    assert m["model"] == "logreg" and m["permutation_test"]["n_perm"] == 5
    assert m["cv"]["auc"] > 0.8, m["cv"]           # planted signal is strong
    assert m["train_resubstitution"]["auc"] >= m["cv"]["auc"] - 1e-9
    assert abs(m["baseline_majority"]["auc"] - 0.5) < 1e-9
    pred = pd.read_csv(res / "predictions_test.csv")
    assert list(pred.columns) == ["slide_id", "case_id", "prob_idh_mutant", "pred_label"]
    assert list(pred.slide_id) == sorted(pred.slide_id)
    assert json.loads((res / "model_selection.json").read_text())["choice"] == "logreg"

    for script, extra in [("checks/check_embeddings.py", []), ("checks/check_classifier.py", []),
                          ("checks/check_predictions.py", ["--expect_n", "6"])]:
        r = run(script, cfg, *extra, check=False)
        assert r.returncode == 0, f"{script}\n{r.stdout}\n{r.stderr}"
        assert "GATE PASS" in r.stdout
    for node in ["R6_embeddings", "R7_classifier", "R8_predictions"]:
        assert (res / "checks" / f"{node}.txt").exists()


def test_check_predictions_expect_n_mismatch_fails(project):
    _, cfg = project
    r = run("checks/check_predictions.py", cfg, "--expect_n", "25", check=False)
    assert r.returncode == 1 and "FAIL exactly 25 rows" in r.stdout


def test_check_classifier_fails_when_case_spans_two_folds(project):
    root, cfg = project
    fp = root / "results" / "model" / "folds.csv"
    original = fp.read_text()
    try:
        folds = pd.read_csv(fp)
        twice = folds.case_id.value_counts()
        case = twice[twice > 1].index[0]
        idx = folds.index[folds.case_id == case][0]
        folds.loc[idx, "fold"] = (folds.loc[idx, "fold"] + 1) % folds.fold.nunique()
        folds.to_csv(fp, index=False)
        r = run("checks/check_classifier.py", cfg, check=False)
        assert r.returncode == 1, r.stdout
        assert "FAIL no case_id in more than one fold" in r.stdout and case in r.stdout
    finally:
        fp.write_text(original)


def test_check_embeddings_fails_on_missing_slide(tmp_path):
    cfg = make_project(tmp_path)
    victim = sorted(feats_dir(tmp_path).glob("*.h5"))[0]
    victim.unlink()
    r = run("src/aggregate_tsne.py", cfg)
    assert "WARN missing features" in r.stdout
    r = run("checks/check_embeddings.py", cfg, check=False)
    assert r.returncode == 1 and victim.stem in r.stdout


def test_test_rows_never_enter_training(project, tmp_path):
    """Poison the TEST rows (garbage features AND fake 0/1 labels) and retrain: every CV output
    must be bit-identical, because only split=='train' rows may be fitted or scored."""
    root, _ = project
    clean = root / "results"
    cfg2 = write_config(tmp_path)
    res2 = tmp_path / "results"
    res2.mkdir(parents=True)
    z = dict(np.load(clean / "slide_embeddings_fake_enc.npz"))
    te = z["split"] == "test"
    rng = np.random.default_rng(123)
    z["X"] = z["X"].copy()
    z["X"][te] = rng.normal(0, 1e3, z["X"][te].shape).astype(np.float32)
    z["label"] = z["label"].copy()
    z["label"][te] = rng.integers(0, 2, te.sum())
    np.savez(res2 / "slide_embeddings_fake_enc.npz", **z)
    run("src/train_classifier.py", cfg2, "--n_perm", "5", "--n_boot", "200")

    a = pd.read_csv(clean / "model" / "cv_predictions.csv")
    b = pd.read_csv(res2 / "model" / "cv_predictions.csv")
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(pd.read_csv(clean / "model" / "folds.csv"),
                                  pd.read_csv(res2 / "model" / "folds.csv"))
    ma = json.loads((clean / "model" / "cv_metrics.json").read_text())
    mb = json.loads((res2 / "model" / "cv_metrics.json").read_text())
    for k in ["cv", "per_fold", "chosen_C", "train_resubstitution", "permutation_test",
              "patch_count_only", "baseline_majority"]:
        assert ma[k] == mb[k], k
    assert set(b.slide_id).isdisjoint(set(z["slide_id"][te]))
