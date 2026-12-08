"""Gate R7b_abmil — verifies results/model_abmil/ written by src/train_abmil.py.

Requirements (FAIL stops the pipeline):
  * cv_predictions.csv: every train slide exactly once, no test slide, labels match the manifest,
    folds == make_grouped_folds(train, N_FOLDS, SEED) (and == results/model/folds.csv if R7 wrote it),
    no patient in two folds, probs finite and in [0, 1];
  * cv_metrics.json: same keys as R7's json, model == "abmil", finite cv.auc;
  * test_predictions.csv: every manifest test slide once, probs in [0, 1], pred_label matches 0.5 cut;
  * model_final.pt, training_curves.png, and >= 2 attention examples (csv + png) exist.
INFO: ABMIL CV AUC [95% CI] next to the LR one, if R7 already ran.

Usage: python checks/check_abmil.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (NEG_NAME, POS_NAME, Gate, get_paths, load_config,  # noqa: E402
                    load_manifest, make_grouped_folds)

METRIC_KEYS = ["model", "encoder", "seed", "n_folds", "cv", "per_fold", "train_resubstitution",
               "hparams", "device", "train_seconds"]


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _auc_str(m: dict) -> str:
    ci = m.get("auc_ci95") or [float("nan")] * 2
    ci = [c if c is not None else float("nan") for c in ci]
    auc = m.get("auc")
    auc = float("nan") if auc is None else auc
    return f"{auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main() -> None:
    cfg = load_config()
    paths = get_paths(cfg)
    out = paths["abmil_dir"]
    g = Gate("R7b_abmil", paths["checks_dir"])

    man = load_manifest(paths["manifest"])
    train_df = man[man["split"] == "train"].copy()
    train_df["label"] = train_df["label"].astype(int)
    test_ids = set(man.loc[man["split"] == "test", "slide_id"])
    train_ids = set(train_df["slide_id"])

    # ---- cv_predictions ------------------------------------------------------------------------
    cvp_path = out / "cv_predictions.csv"
    if g.check(cvp_path.exists(), "cv_predictions.csv exists", str(cvp_path)):
        cvp = pd.read_csv(cvp_path, dtype={"slide_id": str, "case_id": str})
        cols = ["slide_id", "case_id", "label", "fold", "prob"]
        g.check(all(c in cvp.columns for c in cols), "cv_predictions has required columns",
                f"columns={list(cvp.columns)}")
        ids = cvp["slide_id"].tolist()
        g.check(len(ids) == len(set(ids)) and set(ids) == train_ids,
                "every train slide appears exactly once in cv_predictions",
                f"rows={len(ids)} unique={len(set(ids))} train={len(train_ids)} "
                f"missing={sorted(train_ids - set(ids))[:3]} extra={sorted(set(ids) - train_ids)[:3]}")
        leaked = sorted(set(ids) & test_ids)
        g.check(not leaked, "no test slide in cv_predictions", f"test slides found: {leaked[:3]}")

        lab = cvp.merge(train_df[["slide_id", "label"]], on="slide_id", suffixes=("", "_man"))
        g.check(len(lab) == len(cvp) and (lab["label"].astype(int) == lab["label_man"]).all(),
                "cv_predictions labels match manifest", f"matched {len(lab)}/{len(cvp)}")

        expected = make_grouped_folds(train_df, int(cfg.get("N_FOLDS", 5)), int(cfg.get("SEED", 0)))
        f = cvp.merge(expected[["slide_id", "fold"]], on="slide_id", suffixes=("", "_exp"))
        g.check(len(f) == len(expected) and (f["fold"] == f["fold_exp"]).all(),
                "folds equal make_grouped_folds(train, N_FOLDS, SEED)",
                f"mismatched={int((f['fold'] != f['fold_exp']).sum())} of {len(expected)}")
        folds_csv = paths["model_dir"] / "folds.csv"
        if folds_csv.exists():
            lr = pd.read_csv(folds_csv, dtype={"slide_id": str})
            f2 = cvp.merge(lr[["slide_id", "fold"]], on="slide_id", suffixes=("", "_lr"))
            g.check(len(f2) == len(cvp) == len(lr) and (f2["fold"] == f2["fold_lr"]).all(),
                    "folds equal R7's results/model/folds.csv (same splits as LR)",
                    f"matched={len(f2)} mismatched={int((f2['fold'] != f2['fold_lr']).sum())}")
        else:
            g.note(f"{folds_csv} not found — compared against make_grouped_folds only")
        g.check(cvp.groupby("case_id")["fold"].nunique().max() == 1,
                "no patient (case_id) in two folds", f"cases={cvp['case_id'].nunique()}")
        p = pd.to_numeric(cvp["prob"], errors="coerce")
        g.check(p.notna().all() and np.isfinite(p).all() and p.between(0, 1).all(),
                "OOF probs finite and in [0, 1]", f"min={p.min():.4f} max={p.max():.4f}")

    # ---- cv_metrics.json -----------------------------------------------------------------------
    met_path = out / "cv_metrics.json"
    met = {}
    if g.check(met_path.exists(), "cv_metrics.json exists", str(met_path)):
        met = json.loads(met_path.read_text())
        missing = [k for k in METRIC_KEYS if k not in met]
        g.check(not missing, "cv_metrics.json has all keys (same schema as LR)", f"missing={missing}")
        g.check(met.get("model") == "abmil", "model == 'abmil'", f"model={met.get('model')}")
        cv_auc = (met.get("cv") or {}).get("auc")
        g.check(_finite(cv_auc), "cv.auc is finite", f"cv.auc={cv_auc}")
        for key in ("balanced_accuracy", "f1", "sensitivity", "specificity", "auc_ci95"):
            g.check(key in (met.get("cv") or {}), f"cv has {key}", "")

    # ---- test predictions ----------------------------------------------------------------------
    te_path = out / "test_predictions.csv"
    if g.check(te_path.exists(), "test_predictions.csv exists", str(te_path)):
        te = pd.read_csv(te_path, dtype={"slide_id": str, "case_id": str})
        cols = ["slide_id", "case_id", "prob_idh_mutant", "pred_label"]
        g.check(all(c in te.columns for c in cols), "test_predictions has required columns",
                f"columns={list(te.columns)}")
        ids = te["slide_id"].tolist()
        g.check(len(ids) == len(set(ids)) and set(ids) == test_ids,
                "test_predictions has every manifest test slide exactly once",
                f"rows={len(ids)} test={len(test_ids)} missing={sorted(test_ids - set(ids))[:3]}")
        p = pd.to_numeric(te["prob_idh_mutant"], errors="coerce")
        g.check(p.notna().all() and p.between(0, 1).all(), "test probs in [0, 1]",
                f"min={p.min():.4f} max={p.max():.4f}")
        exp_lab = np.where(p >= 0.5, POS_NAME, NEG_NAME)
        g.check((te["pred_label"].values == exp_lab).all(),
                f"pred_label in {{{POS_NAME},{NEG_NAME}}} and consistent with prob >= 0.5",
                f"labels={sorted(te['pred_label'].unique())}")

    # ---- other artifacts -----------------------------------------------------------------------
    for name in ("model_final.pt", "training_curves.png"):
        g.check((out / name).exists(), f"{name} exists", str(out / name))
    att_dir = out / "attention_examples"
    csvs = sorted(att_dir.glob("*_attention.csv")) if att_dir.exists() else []
    g.check(len(csvs) >= 2, ">= 2 attention example csvs", f"found {len(csvs)} in {att_dir}")
    for c in csvs:
        a = pd.read_csv(c)
        ok = {"x", "y", "attention"} <= set(a.columns) and (a["attention"] >= 0).all() \
            and abs(a["attention"].sum() - 1) < 1e-3
        g.check(ok, f"{c.name}: columns x,y,attention; weights >= 0 sum to 1",
                f"n={len(a)} sum={a['attention'].sum() if 'attention' in a else 'NA'}")
        png = c.with_suffix(".png")
        g.check(png.exists(), f"{png.name} exists", str(png))

    # ---- INFO: compare with logistic regression ------------------------------------------------
    if met.get("cv"):
        g.note(f"ABMIL grouped-CV AUC {_auc_str(met['cv'])}  "
               f"(train resubstitution AUC {met.get('train_resubstitution', {}).get('auc')})")
    lr_path = paths["model_dir"] / "cv_metrics.json"
    if lr_path.exists():
        try:
            lr = json.loads(lr_path.read_text())
            g.note(f"LR    grouped-CV AUC {_auc_str(lr.get('cv', {}))}  — R8 picks the higher (D11); "
                   "overlapping CIs mean the difference is not established with n=100")
        except Exception as e:  # informational only
            g.note(f"could not read {lr_path}: {e}")
    g.finish()


if __name__ == "__main__":
    main()
