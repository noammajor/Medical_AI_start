"""Gate R1_manifest: is results/manifest.csv (from src/inventory.py) complete and consistent?

PASS/FAIL lines go to results/checks/R1_manifest.txt; exit 1 on any FAIL.

    python checks/check_manifest.py [--config PATH]
           [--expect_train 100 --expect_pos 51 --expect_neg 49 --expect_test 25]
    --expect_train -1 skips the count checks (smoke test with 3 public slides).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import MANIFEST_COLUMNS, NEG_NAME, POS_NAME, Gate, get_paths, load_config  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--expect_train", type=int, default=100, help="-1 = skip count checks")
    ap.add_argument("--expect_pos", type=int, default=51)
    ap.add_argument("--expect_neg", type=int, default=49)
    ap.add_argument("--expect_test", type=int, default=25)
    args = ap.parse_args(argv)

    paths = get_paths(load_config(args.config))
    g = Gate("R1_manifest", checks_dir=paths["checks_dir"])

    mpath = paths["manifest"]
    if not g.check(mpath.exists(), "manifest.csv exists", str(mpath)):
        g.finish()
    # keep_default_na=False: blank labels/mpp stay "" instead of NaN, so we test them explicitly
    df = pd.read_csv(mpath, dtype=str, keep_default_na=False)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if not g.check(not missing, "manifest has all columns", f"missing={missing}"):
        g.finish()

    dup = df.loc[df["slide_id"].duplicated(keep=False), "slide_id"].unique().tolist()
    g.check(not dup, "slide_ids unique", f"duplicates={dup[:10]}" if dup else f"n={len(df)}")

    bad_split = sorted(set(df["split"]) - {"train", "test"})
    g.check(not bad_split, "split in {train,test}", f"other={bad_split}")

    unreadable = df.loc[df["readable"].str.lower() != "true", "slide_id"].tolist()
    g.check(not unreadable, "all slides readable by openslide",
            f"unreadable={unreadable}" if unreadable else f"{len(df)} readable")

    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    n_pos = int((tr["label"] == "1").sum())
    n_neg = int((tr["label"] == "0").sum())
    bad_lab = tr.loc[~tr["label"].isin(["0", "1"]), "slide_id"].tolist()
    g.check(not bad_lab, "every train slide has label 0/1", f"bad={bad_lab[:10]}")
    names_ok = ((tr["label"] == "1") == (tr["label_name"] == POS_NAME)).all() and \
               ((tr["label"] == "0") == (tr["label_name"] == NEG_NAME)).all()
    g.check(names_ok, f"label_name matches label (1={POS_NAME}, 0={NEG_NAME})")
    te_lab = te.loc[(te["label"] != "") | (te["label_name"] != ""), "slide_id"].tolist()
    g.check(not te_lab, "test slides have empty labels", f"labelled test={te_lab[:10]}")

    if args.expect_train >= 0:
        g.check(len(tr) == args.expect_train, f"train count == {args.expect_train}", f"n={len(tr)}")
        g.check(n_pos == args.expect_pos and n_neg == args.expect_neg,
                f"train labels {args.expect_pos} {POS_NAME} / {args.expect_neg} {NEG_NAME}",
                f"{POS_NAME}={n_pos} {NEG_NAME}={n_neg}")
        g.check(len(te) == args.expect_test, f"test count == {args.expect_test}", f"n={len(te)}")
    else:
        g.note(f"count checks skipped: train={len(tr)} ({POS_NAME}={n_pos}, {NEG_NAME}={n_neg}), "
               f"test={len(te)}")

    # mpp only for readable slides (an unreadable one has no metadata and already FAILed above)
    rd = df[df["readable"].str.lower() == "true"]
    no_mpp = rd.loc[rd["mpp"].str.strip() == "", "slide_id"].tolist()
    mpps = pd.to_numeric(rd["mpp"], errors="coerce")
    g.check(not no_mpp, "every slide has mpp",
            f"missing mpp: {no_mpp}" if no_mpp else f"mpp range {mpps.min():.4f}-{mpps.max():.4f}")

    no_case = df.loc[df["case_id"].str.strip() == "", "slide_id"].tolist()
    g.check(not no_case, "case_id non-empty", f"empty for {no_case[:10]}")

    per_case = df.groupby("case_id").size()
    both = sorted(set(tr["case_id"]) & set(te["case_id"]))
    g.note(f"{df['case_id'].nunique()} cases; {int((per_case > 1).sum())} cases with >1 slide; "
           f"cases in both train and test: {len(both)}")
    if both:
        g.note(f"WARNING: patients in both train and test (relevant for leakage discussion): {both}")

    # TRIDENT slide lists: one row per readable slide of that split
    readable = df[df["readable"].str.lower() == "true"]
    for split, key in (("all", "wsi_list_all"), ("train", "wsi_list_train"), ("test", "wsi_list_test")):
        p = paths[key]
        want = readable if split == "all" else readable[readable["split"] == split]
        if not g.check(p.exists(), f"{p.name} exists", str(p)):
            continue
        wl = pd.read_csv(p, dtype=str, keep_default_na=False)
        ok = "wsi" in wl.columns and len(wl) == len(want) and set(wl["wsi"]) == set(want["slide_file"])
        g.check(ok, f"{p.name} rows match readable {split} slides",
                f"rows={len(wl)} expected={len(want)} mpp_column={'mpp' in wl.columns}")

    g.finish()


if __name__ == "__main__":
    main()
