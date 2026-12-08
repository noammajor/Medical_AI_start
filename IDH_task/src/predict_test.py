"""R8 — choose the final model by grouped-CV AUC and write the test-set predictions (Q11).

Candidates:
  * logistic regression  results/model/cv_metrics.json       + results/model/test_predictions.csv
  * ABMIL (optional)     results/model_abmil/cv_metrics.json + results/model_abmil/test_predictions.csv
The model with the higher CROSS-VALIDATED AUC (`cv.auc`, computed on train slides only) wins; a tie
(or a missing/invalid ABMIL result) goes to logistic regression, the simpler model.

Why choose on CV and not on the test set: the test labels are unknown to us, and even if they were
known, choosing the model that scores best on the test set would make the test score optimistic
(the same reason we use nested CV for C). The test slides are touched exactly once (decision D5):
the chosen model's predictions are copied to results/predictions_test.csv.

Outputs:
  results/predictions_test.csv   slide_id, case_id, prob_idh_mutant, pred_label (IDH+/IDH-), sorted
  results/model_selection.json   both AUCs + CIs, the choice and the reason
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_paths  # noqa: E402

COLUMNS = ["slide_id", "case_id", "prob_idh_mutant", "pred_label"]


def _candidate(name: str, model_dir: Path) -> dict | None:
    mj, tp = model_dir / "cv_metrics.json", model_dir / "test_predictions.csv"
    if not mj.exists() or not tp.exists():
        return None
    m = json.loads(mj.read_text())
    auc = (m.get("cv") or {}).get("auc")
    auc = float(auc) if isinstance(auc, (int, float)) and math.isfinite(auc) else None
    return {"name": name, "dir": str(model_dir), "metrics": str(mj), "test_predictions": str(tp),
            "cv_auc": auc, "cv_auc_ci95": (m.get("cv") or {}).get("auc_ci95"),
            "cv_balanced_accuracy": (m.get("cv") or {}).get("balanced_accuracy")}


def main(argv=None) -> None:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="R8: pick model by CV AUC, write test predictions")
    ap.add_argument("--logreg_dir", default=str(paths["model_dir"]))
    ap.add_argument("--abmil_dir", default=str(paths["abmil_dir"]))
    ap.add_argument("--out", default=str(paths["predictions"]))
    args = ap.parse_args(argv)

    lr = _candidate("logreg", Path(args.logreg_dir))
    if lr is None:
        raise SystemExit(f"FATAL logistic-regression outputs missing in {args.logreg_dir} "
                         "(run src/train_classifier.py first)")
    ab = _candidate("abmil", Path(args.abmil_dir))

    choice, reason = lr, "ABMIL results not found; using logistic regression"
    if ab is not None:
        if ab["cv_auc"] is None:
            reason = "ABMIL cv.auc missing or not finite; using logistic regression"
        elif lr["cv_auc"] is None or ab["cv_auc"] > lr["cv_auc"]:
            choice = ab
            reason = f"ABMIL has higher grouped-CV AUC ({ab['cv_auc']:.4f} > {lr['cv_auc']})"
        else:
            reason = (f"logistic regression grouped-CV AUC {lr['cv_auc']:.4f} >= ABMIL "
                      f"{ab['cv_auc']:.4f} (ties go to the simpler model)")

    pred = pd.read_csv(choice["test_predictions"], dtype={"slide_id": str, "case_id": str})
    missing = [c for c in COLUMNS if c not in pred.columns]
    if missing:
        raise SystemExit(f"FATAL {choice['test_predictions']} lacks columns {missing}")
    pred = pred[COLUMNS].sort_values("slide_id").reset_index(drop=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out, index=False)

    sel = {"choice": choice["name"], "reason": reason, "selection_metric": "cv.auc (train CV only)",
           "candidates": {"logreg": lr, "abmil": ab}, "predictions": str(out),
           "n_test_predictions": int(len(pred))}
    sel_path = out.parent / "model_selection.json"
    sel_path.write_text(json.dumps(sel, indent=2))
    print(f"model selection: {choice['name']} — {reason}", flush=True)
    print(f"wrote {out} ({len(pred)} rows) and {sel_path}", flush=True)
    print("NOTE: the test set was used ONLY here, to produce predictions; no model or "
          "hyperparameter was chosen with it.", flush=True)


if __name__ == "__main__":
    main()
