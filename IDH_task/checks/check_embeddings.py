"""Gate R6_embeddings — slide embeddings npz + t-SNE outputs are complete and consistent.

PASS requires:
  * one embedding per readable manifest slide (missing slides are listed),
  * X is 2-D, every array has N rows, d matches the TRIDENT feature files, no NaN/Inf,
  * labels/split/case_id in the npz equal the manifest (test label = -1),
  * every slide has n_patches > 0,
  * tsne_<ENC>.png and tsne_<ENC>_coords.csv exist (coords has one row per slide).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aggregate_tsne import manifest_labels, readable_mask  # noqa: E402
from common import Gate, get_paths, load_manifest  # noqa: E402


def main(argv=None) -> None:
    paths = get_paths()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embeddings", default=str(paths["embeddings"]))
    ap.add_argument("--manifest", default=str(paths["manifest"]))
    ap.add_argument("--expect_d", type=int, default=-1, help="expected feature dim (-1: from h5)")
    args = ap.parse_args(argv)
    g = Gate("R6_embeddings")

    emb_path = Path(args.embeddings)
    if not g.check(emb_path.exists(), "embeddings npz exists", str(emb_path)):
        g.finish()
    man = load_manifest(args.manifest)
    z = np.load(emb_path)
    need = ["slide_id", "X", "label", "split", "n_patches", "case_id", "excluded"]
    miss = [k for k in need if k not in z.files]
    if not g.check(not miss, "npz has all arrays", f"missing={miss}" if miss else str(need)):
        g.finish()

    sid = z["slide_id"].astype(str)
    X = z["X"]
    readable = man[readable_mask(man)]
    want = set(readable["slide_id"].astype(str))
    missing = sorted(want - set(sid))
    extra = sorted(set(sid) - want)
    g.check(len(sid) == len(want) and not missing and not extra,
            "one embedding per readable manifest slide",
            f"N={len(sid)} readable={len(want)} missing={missing[:20]} extra={extra[:20]}")
    g.check(len(set(sid)) == len(sid), "slide_ids unique", f"dupes={len(sid) - len(set(sid))}")
    if len(z["excluded"]):
        g.note(f"excluded by aggregate_tsne: {list(z['excluded'].astype(str))[:20]}")

    lens = {k: len(z[k]) for k in need if k != "excluded"}
    g.check(X.ndim == 2 and len(set(lens.values())) == 1, "X is (N,d) and all arrays have N rows",
            f"X.shape={X.shape} lengths={lens}")
    d = X.shape[1] if X.ndim == 2 else -1
    expect_d = args.expect_d
    src = "--expect_d"
    if expect_d < 0:
        h5s = sorted(Path(paths["feats_dir"]).glob("*.h5"))
        if h5s:
            import h5py
            with h5py.File(h5s[0], "r") as f:
                expect_d, src = int(f["features"].shape[-1]), h5s[0].name
    if expect_d >= 0:
        g.check(d == expect_d, "embedding dim matches patch-feature dim", f"d={d} expected={expect_d} ({src})")
    else:
        g.note(f"d={d} (no feature h5 found to compare against)")
    g.check(bool(np.isfinite(X).all()), "no NaN/Inf in X", f"non-finite={int((~np.isfinite(X)).sum())}")
    npat = z["n_patches"].astype(int)
    g.check(bool((npat > 0).all()), "every slide has n_patches > 0",
            f"min={int(npat.min()) if len(npat) else 'n/a'}")

    m = man.assign(_lab=manifest_labels(man)).set_index(man["slide_id"].astype(str))
    common_ids = [s for s in sid if s in m.index]
    lab_np = dict(zip(sid, z["label"].astype(int)))
    split_np = dict(zip(sid, z["split"].astype(str)))
    case_np = dict(zip(sid, z["case_id"].astype(str)))
    bad_lab = [s for s in common_ids if lab_np[s] != int(m.at[s, "_lab"])]
    bad_split = [s for s in common_ids if split_np[s] != str(m.at[s, "split"]).lower()]
    bad_case = [s for s in common_ids if case_np[s] != str(m.at[s, "case_id"])]
    g.check(not bad_lab, "labels in npz == manifest labels (test = -1)", f"mismatch={bad_lab[:20]}")
    g.check(not bad_split and not bad_case, "split and case_id in npz == manifest",
            f"split mismatch={bad_split[:10]} case mismatch={bad_case[:10]}")
    lab = z["label"].astype(int)
    spl = z["split"].astype(str)
    g.note(f"N={len(sid)} d={d} train IDH+={int(((spl == 'train') & (lab == 1)).sum())} "
           f"IDH-={int(((spl == 'train') & (lab == 0)).sum())} test={int((spl == 'test').sum())} "
           f"n_patches median={int(np.median(npat)) if len(npat) else 'n/a'}")

    png = Path(paths["tsne_png"])
    coords = png.with_name(f"{png.stem}_coords.csv")
    g.check(png.exists() and png.stat().st_size > 0, "t-SNE png exists", str(png))
    ok_coords = coords.exists()
    n_coords = 0
    if ok_coords:
        import pandas as pd
        n_coords = len(pd.read_csv(coords))
    g.check(ok_coords and n_coords == len(sid), "t-SNE coords csv exists with one row per slide",
            f"{coords} rows={n_coords}")
    g.finish()


if __name__ == "__main__":
    main()
