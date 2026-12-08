"""Gate R7_classifier — grouped CV was leak-free and all model outputs are valid.

PASS requires:
  * folds.csv: no patient (case_id) in more than one fold; no test slide; every labelled train
    slide of the manifest present exactly once, with the manifest label,
  * cv_metrics.json has the required keys, cv.auc is finite, cv has AUC CI / bal. acc / F1 /
    sensitivity / specificity,
  * cv_predictions.csv covers exactly the slides of folds.csv, probs in [0,1], folds agree,
  * model.joblib loads and has predict_proba,
  * test_predictions.csv has every manifest test slide, probs in [0,1].
INFO lines: CV AUC [CI], resubstitution AUC, majority baseline, patch-count baseline, permutation p.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aggregate_tsne import manifest_labels, readable_mask  # noqa: E402
from common import Gate, get_paths, load_manifest  # noqa: E402

REQUIRED = ["model", "encoder", "seed", "n_folds", "cv", "per_fold", "chosen_C",
            "train_resubstitution", "baseline_majority", "patch_count_only", "permutation_test"]
CV_KEYS = ["auc", "auc_ci95", "balanced_accuracy", "f1", "sensitivity", "specificity"]


def _fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and math.isfinite(x) else str(x)


def main(argv=None) -> None:
    paths = get_paths()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model_dir", default=str(paths["model_dir"]))
    ap.add_argument("--manifest", default=str(paths["manifest"]))
    args = ap.parse_args(argv)
    md = Path(args.model_dir)
    g = Gate("R7_classifier")

    man = load_manifest(args.manifest)
    man = man.assign(_lab=manifest_labels(man), _sid=man["slide_id"].astype(str),
                     _split=man["split"].astype(str).str.lower())
    train_ids = set(man.loc[(man._split == "train") & (man._lab >= 0) & readable_mask(man), "_sid"])
    test_ids = set(man.loc[man._split == "test", "_sid"])

    # ---- folds -------------------------------------------------------------------------------
    fp = md / "folds.csv"
    if not g.check(fp.exists(), "folds.csv exists", str(fp)):
        g.finish()
    folds = pd.read_csv(fp, dtype={"slide_id": str, "case_id": str})
    per_case = folds.groupby("case_id")["fold"].nunique()
    leaky = per_case[per_case > 1].index.tolist()
    g.check(not leaky, "no case_id in more than one fold (patient-grouped CV)",
            f"cases spanning folds={leaky[:20]}" if leaky else
            f"{folds.case_id.nunique()} cases in {folds.fold.nunique()} folds")
    in_test = sorted(set(folds.slide_id) & test_ids)
    g.check(not in_test, "no test slide in folds.csv", f"test slides found={in_test[:20]}")
    counts = folds.slide_id.value_counts()
    dup = counts[counts > 1].index.tolist()
    missing = sorted(train_ids - set(folds.slide_id))
    g.check(not dup and not missing, "every train slide in folds.csv exactly once",
            f"n={len(folds)} train={len(train_ids)} missing={missing[:20]} duplicated={dup[:20]}")
    lab_m = man.set_index("_sid")["_lab"]
    bad_lab = [s for s, l in zip(folds.slide_id, folds.label) if s in lab_m.index and int(l) != int(lab_m[s])]
    g.check(not bad_lab, "fold labels == manifest labels", f"mismatch={bad_lab[:20]}")

    # ---- metrics json ------------------------------------------------------------------------
    mj = md / "cv_metrics.json"
    m = json.loads(mj.read_text()) if mj.exists() else {}
    miss = [k for k in REQUIRED if k not in m]
    g.check(mj.exists() and not miss, "cv_metrics.json has required keys", f"missing={miss}")
    cv = m.get("cv") or {}
    auc = cv.get("auc")
    g.check(isinstance(auc, (int, float)) and math.isfinite(auc), "cv.auc is finite", f"cv.auc={auc}")
    miss_cv = [k for k in CV_KEYS if k not in cv]
    g.check(not miss_cv, "cv metrics include AUC CI, balanced acc, F1, sensitivity, specificity",
            f"missing={miss_cv}")

    # ---- out-of-fold predictions -------------------------------------------------------------
    pp = md / "cv_predictions.csv"
    if g.check(pp.exists(), "cv_predictions.csv exists", str(pp)):
        cvp = pd.read_csv(pp, dtype={"slide_id": str, "case_id": str})
        pr = cvp["prob"].to_numpy(dtype=float)
        g.check(bool(np.isfinite(pr).all() and (pr >= 0).all() and (pr <= 1).all()),
                "cv_predictions probs in [0,1]", f"min={np.nanmin(pr):.3f} max={np.nanmax(pr):.3f}")
        same = (len(cvp) == len(folds) and set(cvp.slide_id) == set(folds.slide_id))
        agree = same and (cvp.set_index("slide_id")["fold"]
                          .reindex(folds.slide_id).to_numpy() == folds.fold.to_numpy()).all()
        g.check(bool(same and agree), "cv_predictions cover the folds.csv slides with same folds",
                f"rows={len(cvp)} folds_rows={len(folds)}")

    # ---- model -------------------------------------------------------------------------------
    jp = md / "model.joblib"
    try:
        import joblib
        model = joblib.load(jp)
        ok, ev = hasattr(model, "predict_proba"), type(model).__name__
    except Exception as e:  # noqa: BLE001
        ok, ev = False, f"{type(e).__name__}: {e}"
    g.check(ok, "model.joblib loads and has predict_proba", ev)

    # ---- test predictions --------------------------------------------------------------------
    tp = md / "test_predictions.csv"
    if g.check(tp.exists(), "test_predictions.csv exists", str(tp)):
        t = pd.read_csv(tp, dtype={"slide_id": str, "case_id": str})
        miss_t = sorted(test_ids - set(t.slide_id))
        g.check(not miss_t, "test_predictions has every manifest test slide",
                f"rows={len(t)} test={len(test_ids)} missing={miss_t[:20]}")
        p = t["prob_idh_mutant"].to_numpy(dtype=float) if "prob_idh_mutant" in t else np.array([np.nan])
        g.check(bool(len(p) == 0 or (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all())),
                "test probs in [0,1]", f"n={len(p)}")

    # ---- info --------------------------------------------------------------------------------
    ci = cv.get("auc_ci95") or [None, None]
    g.note(f"CV AUC {_fmt(auc)} [95% CI {_fmt(ci[0], 2)}-{_fmt(ci[1], 2)}], "
           f"balanced acc {_fmt(cv.get('balanced_accuracy'))}, final C={(m.get('chosen_C') or {}).get('final')}")
    g.note(f"train resubstitution AUC {_fmt((m.get('train_resubstitution') or {}).get('auc'))} "
           "(optimistic by construction — see Q9.3)")
    g.note(f"majority baseline AUC {_fmt((m.get('baseline_majority') or {}).get('auc'))} / bal.acc "
           f"{_fmt((m.get('baseline_majority') or {}).get('balanced_accuracy'))}; patch-count-only AUC "
           f"{_fmt((m.get('patch_count_only') or {}).get('auc'))}")
    pt = m.get("permutation_test") or {}
    g.note(f"permutation test: p={_fmt(pt.get('p_value'), 4)} (n_perm={pt.get('n_perm')}, "
           f"null AUC mean {_fmt(pt.get('null_auc_mean'))}, observed {_fmt(pt.get('observed_auc'))})")
    g.finish()


if __name__ == "__main__":
    main()
