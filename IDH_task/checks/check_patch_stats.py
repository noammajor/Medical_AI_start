"""Gate R4b_patch_stats — verifies results/patches/ written by src/patch_stats.py.

Requirements (FAIL stops the pipeline):
  * patch_counts_per_slide.csv has one row per <slide>_patches.h5 file in the patches folder;
  * sum(per-slide n_patches) == sum(per-case n_patches) == sum of `coords` lengths re-read from h5;
  * every slide has n_patches > 0 (the FAIL lists the slides with zero patches);
  * patch_count_hist.png exists;
  * >= 1 patch_examples_*.jpg grid exists — OR patch_examples_status.json says images were skipped
    (openslide unavailable / slides unreadable), which is reported as INFO, not FAIL.
INFO: Mann-Whitney p-value for patch count IDH+ vs IDH-.

Usage: python checks/check_patch_stats.py [--config config.env]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import Gate, get_paths, load_config  # noqa: E402

H5_SUFFIX = "_patches.h5"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    if a.config:
        os.environ["IDH_CONFIG"] = str(Path(a.config).resolve())
    paths = get_paths(load_config(a.config))
    out = paths["patch_stats_dir"]
    g = Gate("R4b_patch_stats", paths["checks_dir"])

    import h5py
    h5s = sorted(paths["patches_dir"].glob(f"*{H5_SUFFIX}")) if paths["patches_dir"].exists() else []
    h5_counts = {}
    for p in h5s:
        with h5py.File(p, "r") as f:
            h5_counts[p.name[: -len(H5_SUFFIX)]] = int(f["coords"].shape[0])
    h5_total = sum(h5_counts.values())
    g.check(len(h5s) > 0, "patches h5 files found", f"n={len(h5s)} in {paths['patches_dir']}")

    ps_csv, pc_csv = out / "patch_counts_per_slide.csv", out / "patch_counts_per_case.csv"
    if g.check(ps_csv.exists() and pc_csv.exists(), "per-slide and per-case csv exist", str(out)):
        ps = pd.read_csv(ps_csv, dtype={"slide_id": str, "case_id": str})
        pc = pd.read_csv(pc_csv, dtype={"case_id": str})
        g.check(len(ps) == len(h5s) and set(ps["slide_id"]) == set(h5_counts),
                "one per-slide row per patches h5", f"rows={len(ps)} h5={len(h5s)}")
        s_slide, s_case = int(ps["n_patches"].sum()), int(pc["n_patches"].sum())
        g.check(s_slide == s_case == h5_total, "sum per-slide == sum per-case == sum h5 coords",
                f"slide={s_slide} case={s_case} h5={h5_total}")
        mism = [s for s, n in zip(ps["slide_id"], ps["n_patches"]) if h5_counts.get(s) != int(n)]
        g.check(not mism, "per-slide counts match each h5", f"mismatched={mism[:10]}")
        zeros = ps.loc[ps["n_patches"] <= 0, "slide_id"].tolist()
        g.check(not zeros, "every slide has n_patches > 0", f"zero-patch slides={zeros}")
        g.check(int(pc["n_slides"].sum()) == len(ps), "per-case n_slides sums to #slides",
                f"{int(pc['n_slides'].sum())} vs {len(ps)}")
        g.note(f"{len(ps)} slides, {len(pc)} cases, {s_slide} patches, "
               f"median {ps['n_patches'].median():.0f}/slide (min {ps['n_patches'].min()}, "
               f"max {ps['n_patches'].max()})")

    g.check((out / "patch_count_hist.png").exists(), "patch_count_hist.png exists", str(out))

    grids = sorted(out.glob("patch_examples_*.jpg"))
    status_p = out / "patch_examples_status.json"
    if grids:
        g.check(True, ">= 1 example patch grid", f"{[p.name for p in grids]}")
    elif status_p.exists():
        st = json.loads(status_p.read_text())
        why = "openslide unavailable" if not st.get("openslide_available") else "slides unreadable"
        g.note(f"no example patch grids ({why}): {st.get('skipped', [])[:3]} — tables still valid; "
               f"re-run src/patch_stats.py where openslide can open the slides")
    else:
        g.check(False, ">= 1 example patch grid or patch_examples_status.json", str(out))

    mw = out / "label_vs_count.json"
    if mw.exists():
        d = json.loads(mw.read_text())
        g.note(f"patch count IDH+ vs IDH-: median {d.get('median_pos')} vs {d.get('median_neg')}, "
               f"Mann-Whitney p={d.get('p_value')} (bag size as possible confounder)")
    g.finish()


if __name__ == "__main__":
    main()
