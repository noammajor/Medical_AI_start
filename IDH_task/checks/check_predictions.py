"""Gate R8_predictions — the deliverable results/predictions_test.csv is complete and valid.

PASS requires:
  * columns exactly slide_id, case_id, prob_idh_mutant, pred_label,
  * one row per manifest test slide (and == --expect_n unless it is -1), ids match exactly, no dupes,
  * prob_idh_mutant finite and in [0,1],
  * pred_label in {IDH+, IDH-} and equal to IDH+ exactly when prob >= 0.5,
  * results/model_selection.json exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import NEG_NAME, POS_NAME, Gate, get_paths, load_manifest  # noqa: E402

COLUMNS = ["slide_id", "case_id", "prob_idh_mutant", "pred_label"]


def main(argv=None) -> None:
    paths = get_paths()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", default=str(paths["predictions"]))
    ap.add_argument("--manifest", default=str(paths["manifest"]))
    ap.add_argument("--expect_n", type=int, default=25, help="expected test rows (-1 = skip)")
    args = ap.parse_args(argv)
    g = Gate("R8_predictions")

    pp = Path(args.predictions)
    if not g.check(pp.exists(), "predictions_test.csv exists", str(pp)):
        g.finish()
    df = pd.read_csv(pp, dtype={"slide_id": str, "case_id": str, "pred_label": str})
    g.check(list(df.columns) == COLUMNS, "columns exactly " + ",".join(COLUMNS), str(list(df.columns)))

    man = load_manifest(args.manifest)
    test_ids = set(man.loc[man["split"].astype(str).str.lower() == "test", "slide_id"].astype(str))
    ids = df["slide_id"].astype(str) if "slide_id" in df else pd.Series([], dtype=str)
    g.check(len(df) == len(test_ids), "one row per manifest test slide",
            f"rows={len(df)} manifest test={len(test_ids)}")
    if args.expect_n >= 0:
        g.check(len(df) == args.expect_n, f"exactly {args.expect_n} rows", f"rows={len(df)}")
    missing, extra = sorted(test_ids - set(ids)), sorted(set(ids) - test_ids)
    g.check(not missing and not extra and ids.is_unique, "slide ids == manifest test ids, unique",
            f"missing={missing[:20]} extra={extra[:20]} dupes={int(ids.duplicated().sum())}")

    if "prob_idh_mutant" in df and "pred_label" in df:
        p = pd.to_numeric(df["prob_idh_mutant"], errors="coerce").to_numpy(dtype=float)
        g.check(bool(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()),
                "prob_idh_mutant in [0,1]",
                f"min={np.nanmin(p) if len(p) else 'n/a'} max={np.nanmax(p) if len(p) else 'n/a'}")
        lab = df["pred_label"].astype(str)
        g.check(bool(lab.isin([POS_NAME, NEG_NAME]).all()), f"pred_label in {{{POS_NAME},{NEG_NAME}}}",
                f"values={sorted(lab.unique())}")
        expected = np.where(p >= 0.5, POS_NAME, NEG_NAME)
        bad = df.loc[lab.to_numpy() != expected, "slide_id"].tolist()
        g.check(not bad, "pred_label == IDH+ iff prob >= 0.5", f"inconsistent={bad[:20]}")
        g.note(f"{int((lab == POS_NAME).sum())} predicted {POS_NAME}, "
               f"{int((lab == NEG_NAME).sum())} predicted {NEG_NAME}")

    sel = pp.parent / "model_selection.json"
    ok = sel.exists()
    g.check(ok, "model_selection.json exists", str(sel))
    if ok:
        s = json.loads(sel.read_text())
        g.note(f"chosen model: {s.get('choice')} — {s.get('reason')}")
    g.finish()


if __name__ == "__main__":
    main()
