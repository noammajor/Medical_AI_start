"""Lead integration gate: the edges between nodes, on synthetic data (no slides, no TRIDENT).

R6 aggregate -> R7 LR (writes folds.csv) -> R7b ABMIL (must accept LR's folds) -> R8 selection
-> every gate + collect_checks. Proves the contracts B5 and B6 were built against actually meet.
"""
from __future__ import annotations

import json

import pandas as pd

from test_classifier import make_project, run


def test_lr_abmil_predict_edges(tmp_path):
    cfg = make_project(tmp_path)
    run("src/aggregate_tsne.py", cfg)
    run("checks/check_embeddings.py", cfg)
    run("src/train_classifier.py", cfg, "--n_perm", "5", "--n_boot", "200")
    run("checks/check_classifier.py", cfg)
    run("src/train_abmil.py", cfg, "--epochs", "2", "--max_patches", "64")   # asserts folds == LR folds
    run("checks/check_abmil.py", cfg)
    run("src/predict_test.py", cfg)
    run("checks/check_predictions.py", cfg, "--expect_n", "6")

    res = tmp_path / "results"
    sel = json.loads((res / "model_selection.json").read_text())
    assert "abmil" in json.dumps(sel).lower(), "selection must have considered ABMIL"
    lr_f = pd.read_csv(res / "model" / "folds.csv").set_index("slide_id")["fold"]
    ab_f = pd.read_csv(res / "model_abmil" / "cv_predictions.csv").set_index("slide_id")["fold"]
    assert (lr_f.sort_index() == ab_f.sort_index()).all()

    r = run("checks/collect_checks.py", cfg, check=False)
    table = (res / "checks_summary.md").read_text()
    for node in ["R6_embeddings", "R7_classifier", "R7b_abmil", "R8_predictions"]:
        assert f"| {node} | **gate** | pass |" in table, node
    assert "| R0_env | (gate file missing) | unresolved |" in table   # missing evidence stays visible
    assert r.returncode == 1
