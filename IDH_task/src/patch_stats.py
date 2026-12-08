"""R4b — patch statistics: how many patches per slide / per patient, and what do they look like.

What a "patch" is here
----------------------
TRIDENT cuts the segmented tissue into a grid of square tiles. For uni_v1 that is 256x256 px at
20x magnification (~0.5 um/px -> each patch covers ~128 x 128 um). TRIDENT stores only the
top-left corner of every patch, in LEVEL-0 pixel coordinates, in
    <JOB_DIR>/20x_256px_0px_overlap/patches/<slide>_patches.h5   (dataset `coords`, shape (n, 2))
plus attributes (patch_size, patch_size_level0, level0_magnification, target_magnification, ...).

Why count patches (task Q4.3.1, Q5)
-----------------------------------
* Multiple-instance learning (MIL): each slide is a "bag" of patch embeddings with one label.
  Bags of 50 patches and bags of 20,000 patches behave very differently: mean-pooling a tiny bag is
  noisy, and attention-MIL may need a cap/subsample for huge bags.
* Bag size can be a confounder: if IDH-mutant slides are systematically larger/smaller (different
  hospitals, biopsy vs resection), a classifier could partly learn "amount of tissue" instead of
  morphology. We test this with a Mann-Whitney U test (patch count IDH+ vs IDH-).
* Per CASE (patient) counts matter because a patient can have several slides. All slides of one
  patient must stay on the same side of every train/validation split (otherwise near-duplicate
  tissue leaks across the split), and a patient with 3 big slides weighs 3x in a slide-level
  model. patches_per_mm2 (needs seg_qa.csv) shows how densely the tissue mask was tiled.

Outputs (results/patches/, rebuilt on every run):
  patch_counts_per_slide.csv  patch_counts_per_case.csv  patch_count_hist.png
  patch_examples_<slide>.jpg  (4x4 random patches for N slides; needs openslide)
  patch_examples_lowcount.jpg (the 2 slides with the fewest patches)
  patch_examples_status.json  (which grids were made, or why images were skipped)
  label_vs_count.json         (Mann-Whitney U result)

Run:  python src/patch_stats.py [--config config.env] [--n_examples 4] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import case_id_from_slide, get_paths, load_config, load_manifest  # noqa: E402

H5_SUFFIX = "_patches.h5"


def label_group(row) -> str:
    if str(row.get("split", "")).strip().lower() == "test":
        return "test"
    name = str(row.get("label_name", "")).strip()
    return name if name in {"IDH+", "IDH-"} else "unlabelled"


def read_h5_info(path: Path) -> dict:
    """Number of patches + the attributes we need, without loading all coordinates."""
    import h5py
    with h5py.File(path, "r") as f:
        ds = f["coords"]
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in ds.attrs.items()}
        n = int(ds.shape[0]) if ds.ndim == 2 else 0
    return {"n_patches": n, **{k: attrs.get(k) for k in
            ("patch_size", "patch_size_level0", "level0_magnification", "target_magnification")}}


def read_coords(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        return np.asarray(f["coords"][:]).reshape(-1, 2)


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------
def build_per_slide(paths) -> pd.DataFrame:
    h5s = sorted(paths["patches_dir"].glob(f"*{H5_SUFFIX}")) if paths["patches_dir"].exists() else []
    man = load_manifest(paths["manifest"]).set_index("slide_id")
    rows = []
    for p in h5s:
        sid = p.name[: -len(H5_SUFFIX)]
        info = read_h5_info(p)
        m = man.loc[sid].to_dict() if sid in man.index else {}
        if not m:
            print(f"WARN {sid}: patches h5 exists but slide is not in the manifest", flush=True)
        rows.append({
            "slide_id": sid,
            "case_id": m.get("case_id") if isinstance(m.get("case_id"), str) else case_id_from_slide(sid),
            "split": m.get("split", "unknown"),
            "label_name": m.get("label_name", "") if isinstance(m.get("label_name"), str) else "",
            **info,
        })
    cols = ["slide_id", "case_id", "split", "label_name", "n_patches", "patch_size",
            "patch_size_level0", "level0_magnification", "target_magnification"]
    df = pd.DataFrame(rows, columns=cols)
    df["group"] = [label_group(r) for r in df.to_dict("records")]

    seg = paths["seg_qa_dir"] / "seg_qa.csv"
    if seg.exists():
        area = pd.read_csv(seg, dtype={"slide_id": str}).set_index("slide_id")["tissue_area_mm2"]
        df["tissue_area_mm2"] = df["slide_id"].map(area)
        df["patches_per_mm2"] = df["n_patches"] / df["tissue_area_mm2"].where(df["tissue_area_mm2"] > 0)
    else:
        print("INFO seg_qa.csv not found -> tissue_area_mm2 / patches_per_mm2 left empty", flush=True)
        df["tissue_area_mm2"] = np.nan
        df["patches_per_mm2"] = np.nan
    return df


def build_per_case(per_slide: pd.DataFrame) -> pd.DataFrame:
    def joined(s):
        return ";".join(sorted({str(x) for x in s if isinstance(x, str) and x}))
    g = per_slide.groupby("case_id", sort=True)
    out = pd.DataFrame({
        "n_slides": g["slide_id"].count(),
        "n_patches": g["n_patches"].sum(),
        "split": g["split"].agg(joined),
        "label_name": g["label_name"].agg(joined),
    }).reset_index()
    bad = out[out["split"].str.contains(";")]
    if len(bad):  # a patient in both train and test = leakage; flag loudly
        print(f"WARN {len(bad)} cases appear in more than one split: {bad['case_id'].tolist()[:10]}",
              flush=True)
    return out


def label_vs_count(per_slide: pd.DataFrame) -> dict:
    """Mann-Whitney U: are patch counts different between IDH+ and IDH- (train) slides?
    Non-parametric because patch counts are heavily skewed. A small p-value means bag size
    differs by label = a possible shortcut the classifier could exploit."""
    pos = per_slide.loc[per_slide["group"] == "IDH+", "n_patches"].values
    neg = per_slide.loc[per_slide["group"] == "IDH-", "n_patches"].values
    res = {"n_pos": int(len(pos)), "n_neg": int(len(neg)),
           "median_pos": float(np.median(pos)) if len(pos) else None,
           "median_neg": float(np.median(neg)) if len(neg) else None,
           "U": None, "p_value": None,
           "note": "slides of one patient are not independent; treat p as indicative"}
    if len(pos) and len(neg):
        try:
            from scipy.stats import mannwhitneyu
            u, p = mannwhitneyu(pos, neg, alternative="two-sided")
            res.update(U=float(u), p_value=float(p))
        except Exception as e:  # scipy missing
            res["note"] += f"; test not run ({e})"
    return res


def plot_hist(per_slide: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"IDH+": "#c0392b", "IDH-": "#2e86c1", "test": "#7f8c8d", "unlabelled": "#aaaaaa"}
    vals = per_slide["n_patches"].clip(lower=1)
    lo, hi = (vals.min(), vals.max()) if len(vals) else (1, 10)
    bins = np.logspace(np.log10(lo), np.log10(max(hi, lo * 1.01)), 25)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    groups = [g for g in colours if (per_slide["group"] == g).any()]
    ax.hist([vals[per_slide["group"] == g] for g in groups], bins=bins, stacked=True,
            color=[colours[g] for g in groups],
            label=[f"{g} (n={(per_slide['group'] == g).sum()})" for g in groups])
    ax.set_xscale("log")
    ax.set_xlabel("patches per slide (log scale)")
    ax.set_ylabel("number of slides")
    ax.set_title("Bag size: patches per slide")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Example patch images (needs openslide; skipped gracefully otherwise)
# ----------------------------------------------------------------------------------------------
def slide_path(row, data_dir: Path) -> Path:
    """manifest.slide_file is relative to DATA_DIR (inventory.py); accept absolute paths too."""
    p = Path(str(row.get("slide_file", "")))
    return p if p.is_absolute() else data_dir / p


def read_patch(slide, x: int, y: int, info: dict):
    """Read one patch exactly as TRIDENT's encoder would see it.

    The h5 stores (x, y) in level-0 pixels. `patch_size_level0` is how many level-0 pixels one
    patch spans (e.g. 512 at 40x for a 256 px patch at 20x). Reading 512x512 at level 0 and shrinking
    is correct but slow, so we pick the pyramid level whose downsample is closest-below the wanted
    one (openslide.get_best_level_for_downsample), read the matching smaller region there, and
    resize to `patch_size` (256). read_region always takes level-0 coordinates for the corner.
    """
    from PIL import Image
    ps = int(info["patch_size"])
    ps0 = int(info.get("patch_size_level0") or ps)
    want_ds = ps0 / ps                                   # level-0 px per output px (2.0 for 40x->20x)
    level = slide.get_best_level_for_downsample(want_ds)
    level_ds = slide.level_downsamples[level]
    size_at_level = max(1, int(round(ps0 / level_ds)))
    img = slide.read_region((int(x), int(y)), level, (size_at_level, size_at_level)).convert("RGB")
    if img.size != (ps, ps):
        img = img.resize((ps, ps), Image.BILINEAR)
    return img


def patch_grid(slide_file: Path, coords: np.ndarray, info: dict, title: str, n: int, rng,
               tile: int = 160):
    """Open the slide, read n random patches, return a PIL image grid with a title band."""
    import openslide
    from PIL import Image, ImageDraw
    slide = openslide.OpenSlide(str(slide_file))
    try:
        idx = rng.choice(len(coords), size=min(n, len(coords)), replace=False)
        patches = [read_patch(slide, *coords[i], info).resize((tile, tile)) for i in idx]
    finally:
        slide.close()
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(len(patches) / cols)) or 1
    band = 26
    grid = Image.new("RGB", (cols * tile, rows * tile + band), "white")
    for k, im in enumerate(patches):
        grid.paste(im, ((k % cols) * tile, band + (k // cols) * tile))
    ImageDraw.Draw(grid).text((4, 6), title[:90], fill="black")
    return grid


def pick_example_slides(per_slide: pd.DataFrame, n: int, rng) -> list[str]:
    """>=1 IDH+ and >=1 IDH- (if available), the rest random among all slides with patches."""
    have = per_slide[per_slide["n_patches"] > 0]
    chosen = []
    for g in ("IDH+", "IDH-"):
        ids = have.loc[have["group"] == g, "slide_id"].tolist()
        if ids and len(chosen) < n:
            chosen.append(rng.choice(ids))
    rest = [s for s in have["slide_id"] if s not in chosen]
    rng.shuffle(rest)
    return chosen + rest[: max(0, n - len(chosen))]


def make_examples(per_slide: pd.DataFrame, paths, out_dir: Path, n_slides: int, n_patches: int,
                  seed: int) -> dict:
    status = {"openslide_available": False, "grids": [], "skipped": []}
    try:
        import openslide  # noqa: F401  (lazy: tables must work without it)
        status["openslide_available"] = True
    except Exception as e:
        status["skipped"].append(f"openslide unavailable: {e}")
        print(f"WARN openslide unavailable -> example patch images skipped ({e})", flush=True)
        return status

    from PIL import Image
    rng = np.random.default_rng(seed)
    man = load_manifest(paths["manifest"]).set_index("slide_id")
    info_by = per_slide.set_index("slide_id")

    def grid_for(sid: str):
        r = info_by.loc[sid]
        if sid not in man.index:
            raise FileNotFoundError("not in manifest")
        sf = slide_path(man.loc[sid].to_dict(), paths["data_dir"])
        coords = read_coords(paths["patches_dir"] / f"{sid}{H5_SUFFIX}")
        title = f"{sid} | {r['group']} | {int(r['n_patches'])} patches"
        return patch_grid(sf, coords, r.to_dict(), title, n_patches, rng)

    for sid in pick_example_slides(per_slide, n_slides, rng):
        try:
            p = out_dir / f"patch_examples_{sid}.jpg"
            grid_for(sid).save(p, quality=90)
            status["grids"].append(p.name)
        except Exception as e:
            status["skipped"].append(f"{sid}: {type(e).__name__}: {e}")
            print(f"WARN {sid}: example patches skipped ({type(e).__name__}: {e})", flush=True)

    low = per_slide[per_slide["n_patches"] > 0].nsmallest(2, "n_patches")["slide_id"].tolist()
    grids = []
    for sid in low:
        try:
            grids.append(grid_for(sid))
        except Exception as e:
            status["skipped"].append(f"lowcount {sid}: {type(e).__name__}: {e}")
            print(f"WARN lowcount {sid}: skipped ({type(e).__name__}: {e})", flush=True)
    if grids:
        w, h = sum(g.width for g in grids) + 10 * (len(grids) - 1), max(g.height for g in grids)
        both = Image.new("RGB", (w, h), "white")
        x = 0
        for g in grids:
            both.paste(g, (x, 0))
            x += g.width + 10
        both.save(out_dir / "patch_examples_lowcount.jpg", quality=90)
        status["grids"].append("patch_examples_lowcount.jpg")
    return status


# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=None, help="config.env (default: $IDH_CONFIG or ./config.env)")
    p.add_argument("--n_examples", type=int, default=4, help="slides to show example patches for")
    p.add_argument("--n_patches", type=int, default=16, help="random patches per example grid")
    p.add_argument("--seed", type=int, default=None, help="default: SEED from config (else 0)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    if a.config:
        os.environ["IDH_CONFIG"] = str(Path(a.config).resolve())
    cfg = load_config(a.config)
    paths = get_paths(cfg)
    seed = a.seed if a.seed is not None else int(cfg.get("SEED", 0) or 0)
    out_dir = paths["patch_stats_dir"]
    if out_dir.exists():
        shutil.rmtree(out_dir)       # idempotent: we own this folder
    out_dir.mkdir(parents=True)

    per_slide = build_per_slide(paths)
    if per_slide.empty:
        print(f"WARN no *{H5_SUFFIX} found in {paths['patches_dir']}", flush=True)
    per_case = build_per_case(per_slide)
    cols = ["slide_id", "case_id", "split", "label_name", "n_patches", "tissue_area_mm2",
            "patches_per_mm2", "patch_size", "patch_size_level0", "level0_magnification",
            "target_magnification"]
    per_slide[cols].to_csv(out_dir / "patch_counts_per_slide.csv", index=False)
    per_case.to_csv(out_dir / "patch_counts_per_case.csv", index=False)
    plot_hist(per_slide, out_dir / "patch_count_hist.png")

    mw = label_vs_count(per_slide)
    (out_dir / "label_vs_count.json").write_text(json.dumps(mw, indent=1))
    print(f"INFO patch count IDH+ vs IDH-: median {mw['median_pos']} vs {mw['median_neg']}, "
          f"Mann-Whitney p = {mw['p_value']}", flush=True)

    zeros = per_slide.loc[per_slide["n_patches"] == 0, "slide_id"].tolist()
    if zeros:
        print(f"WARN {len(zeros)} slides have 0 patches: {zeros[:10]}", flush=True)
    status = make_examples(per_slide, paths, out_dir, a.n_examples, a.n_patches, seed)
    (out_dir / "patch_examples_status.json").write_text(json.dumps(status, indent=1))
    print(f"INFO {len(per_slide)} slides, {len(per_case)} cases, "
          f"{int(per_slide['n_patches'].sum())} patches; example grids: {len(status['grids'])}",
          flush=True)


if __name__ == "__main__":
    main()
