"""Gate R3_seg_qa — verifies results/seg_qa/ written by src/seg_qa.py.

Requirements (FAIL stops the pipeline):
  * seg_qa.csv has exactly one row per readable manifest slide (same slide_ids);
  * no NaN in the area columns (slide_area_mm2, tissue_area_mm2, tissue_fraction) — a NaN means a
    missing geojson or missing mpp/width/height, i.e. the measurement is not trustworthy;
  * >= 1 contact_sheet_*.jpg;
  * flagged_slides.csv exists with a `slide_id` column (it may have zero rows);
  * seg_qa_summary.md exists.
INFO: number of flagged slides and the most common flags.

Usage: python checks/check_seg_qa.py [--config config.env]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import Gate, get_paths, load_config, load_manifest  # noqa: E402

AREA_COLS = ["slide_area_mm2", "tissue_area_mm2", "tissue_fraction"]


def is_true(v) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y", "t"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    if a.config:
        os.environ["IDH_CONFIG"] = str(Path(a.config).resolve())
    paths = get_paths(load_config(a.config))
    out = paths["seg_qa_dir"]
    g = Gate("R3_seg_qa", paths["checks_dir"])

    man = load_manifest(paths["manifest"])
    readable = set(man.loc[man["readable"].map(is_true), "slide_id"])

    csv = out / "seg_qa.csv"
    if g.check(csv.exists(), "seg_qa.csv exists", str(csv)):
        df = pd.read_csv(csv, dtype={"slide_id": str})
        ids = set(df["slide_id"])
        g.check(len(df) == len(readable) and ids == readable,
                "seg_qa.csv has one row per readable manifest slide",
                f"rows={len(df)} readable={len(readable)} missing={sorted(readable - ids)[:5]} "
                f"extra={sorted(ids - readable)[:5]}")
        missing_cols = [c for c in AREA_COLS if c not in df.columns]
        g.check(not missing_cols, "area columns present", f"missing={missing_cols}")
        if not missing_cols:
            bad = df.loc[df[AREA_COLS].isna().any(axis=1), "slide_id"].tolist()
            g.check(not bad, "no NaN in area columns", f"n_bad={len(bad)} {bad[:10]}")
        if "flags" in df.columns:
            flags = pd.Series([f for s in df["flags"].fillna("") for f in str(s).split(";") if f])
            g.note(f"flag counts: {flags.value_counts().head(8).to_dict()}")

    sheets = sorted(out.glob("contact_sheet_*.jpg"))
    g.check(len(sheets) >= 1, ">= 1 contact sheet", f"n={len(sheets)}")

    fl = out / "flagged_slides.csv"
    ok = fl.exists()
    if ok:
        try:
            fdf = pd.read_csv(fl)
            ok = "slide_id" in fdf.columns
            g.note(f"{len(fdf)} flagged slides (to review by eye first)")
        except pd.errors.EmptyDataError:
            ok = False
    g.check(ok, "flagged_slides.csv exists with header slide_id", str(fl))

    md = out / "seg_qa_summary.md"
    g.check(md.exists() and md.stat().st_size > 0, "seg_qa_summary.md exists", str(md))
    g.finish()


if __name__ == "__main__":
    main()
