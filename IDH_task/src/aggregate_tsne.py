"""R6 — slide-level embeddings (mean pooling) + t-SNE / PCA picture (PDF Q7).

What this does
--------------
1. For every readable slide in the manifest, open TRIDENT's patch-feature file
   `<feats_dir>/<slide_id>.h5` (dataset `features`, shape (n_patches, d)) and average the rows.
   The result is ONE d-dimensional vector per whole-slide image (WSI).
2. Save all slide vectors to `results/slide_embeddings_<ENC>.npz`
   (arrays: slide_id, X (N,d) float32, label (N,) int (-1 for test), split, n_patches, case_id,
   excluded).
3. Project the slide vectors to 2-D with t-SNE (and with PCA, for comparison) and draw every WSI
   as a point: train slides coloured IDH+ / IDH-, test slides as grey hollow circles.
   -> `results/tsne_<ENC>.png` and the coordinates `results/tsne_<ENC>_coords.csv`.

Why mean pooling?
-----------------
A WSI is a "bag" of thousands of patches but has only one label (multiple-instance learning, MIL).
The simplest way to turn the bag into one vector is to average the patch embeddings. It has no
parameters to learn (important with only 100 labelled slides), it doesn't care how many patches a
slide has, and it is a strong baseline when the foundation-model features are good. Its weakness:
a small tumour region that carries the IDH signal gets diluted by all the other tissue. Attention
MIL (ABMIL, R7b) learns a *weighted* average to fix exactly that.

We stream each file in chunks and accumulate in float64, so a slide with 100k patches never has to
fit in memory at once and the sum doesn't lose precision.

Why PCA to 50 dimensions before t-SNE?
--------------------------------------
t-SNE computes distances between all pairs of points. In 1024 dimensions many directions are just
noise, and that noise makes all distances look alike ("curse of dimensionality"). Keeping the top
50 principal components keeps most of the variance, removes much of the noise, makes t-SNE faster
and makes it more stable. This is the standard recipe (van der Maaten & Hinton; sklearn docs).
Features are standardised first so that a few high-variance dimensions don't dominate.

How to read the t-SNE plot (caveats)
------------------------------------
* t-SNE is UNSUPERVISED: it never sees labels. So putting the test slides in the plot is NOT
  leakage — nothing is fitted to the test labels (they don't even exist). We colour by label only
  after the projection.
* t-SNE keeps *local* neighbourhoods. Sizes of clusters and distances BETWEEN clusters are not
  meaningful; the picture also changes with the perplexity and the random seed. Treat it as a
  qualitative look ("do IDH+ slides tend to sit near each other?"), never as evidence by itself.
* Perplexity ~ the number of neighbours each point "pays attention to". It must be well below the
  number of points, so we clip it to < N/3 for tiny datasets (smoke tests).
* PCA is linear and keeps global distances, so it is a useful sanity check next to t-SNE.
* Clusters can also come from things that are not biology: hospital/scanner (TCGA tissue source
  site, the `site` column in the coords CSV), stain batch, or bag size (`n_patches`).

Usage
-----
    python src/aggregate_tsne.py                 # all paths from config.env via get_paths()
    python src/aggregate_tsne.py --perplexity 15 --seed 1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NEG_NAME, POS_NAME, get_paths, load_config, load_manifest  # noqa: E402

COLOR_POS = "#D55E00"   # IDH+  (vermillion; Okabe-Ito colour-blind-safe palette)
COLOR_NEG = "#0072B2"   # IDH-  (blue)
COLOR_TEST = "#8C8C8C"  # test  (grey, hollow)


def readable_mask(df):
    """Manifest `readable` column -> boolean mask (accepts True/False, 1/0, 'yes'/'no')."""
    if "readable" not in df.columns:
        return np.ones(len(df), dtype=bool)
    s = df["readable"].astype(str).str.strip().str.lower()
    return s.isin(["true", "1", "1.0", "yes", "y"]).to_numpy()


def manifest_labels(df):
    """Integer labels: 1 = IDH+, 0 = IDH-, -1 = unlabelled (all test slides, by design)."""
    lab = np.full(len(df), -1, dtype=int)
    is_train = (df["split"].astype(str).str.lower() == "train").to_numpy()
    num = df["label"].to_numpy()
    for i in range(len(df)):
        if is_train[i] and num[i] == num[i] and str(num[i]).strip() != "":  # not NaN / empty
            lab[i] = int(float(num[i]))
    return lab


def mean_pool_h5(path: Path, chunk: int = 16384):
    """Mean of all patch feature rows in one TRIDENT h5 file, streamed in chunks.

    Returns (mean float32 (d,), n_patches). Raises ValueError for empty / malformed files.
    """
    import h5py
    with h5py.File(path, "r") as f:
        if "features" not in f:
            raise ValueError("no 'features' dataset")
        ds = f["features"]
        if ds.ndim == 3 and ds.shape[0] == 1:      # some encoders save (1, n, d)
            n, d = ds.shape[1], ds.shape[2]
            get = lambda a, b: ds[0, a:b]          # noqa: E731
        elif ds.ndim == 2:
            n, d = ds.shape
            get = lambda a, b: ds[a:b]             # noqa: E731
        else:
            raise ValueError(f"unexpected features shape {ds.shape}")
        if n == 0:
            raise ValueError("0 patches")
        total = np.zeros(d, dtype=np.float64)
        for a in range(0, n, chunk):
            total += np.asarray(get(a, min(a + chunk, n)), dtype=np.float64).sum(axis=0)
    mean = total / n
    if not np.all(np.isfinite(mean)):
        raise ValueError("non-finite values in features")
    return mean.astype(np.float32), int(n)


def build_embeddings(manifest, feats_dir: Path):
    """Mean-pool every readable slide. Slides without usable features are WARNed and excluded."""
    ok = readable_mask(manifest)
    labels = manifest_labels(manifest)
    rows, X, excluded = [], [], []
    for i, r in enumerate(manifest.itertuples(index=False)):
        sid = str(r.slide_id)
        if not ok[i]:
            excluded.append(f"{sid}: unreadable in manifest")
            continue
        path = feats_dir / f"{sid}.h5"
        if not path.exists():
            print(f"WARN missing features for {sid}: {path} — excluded", flush=True)
            excluded.append(f"{sid}: missing features file")
            continue
        try:
            vec, n = mean_pool_h5(path)
        except Exception as e:  # noqa: BLE001 — report and continue with the other slides
            print(f"WARN bad features for {sid}: {e} — excluded", flush=True)
            excluded.append(f"{sid}: {e}")
            continue
        X.append(vec)
        rows.append((sid, int(labels[i]), str(r.split).lower(), n, str(r.case_id)))
    if not X:
        raise SystemExit(f"FATAL no slide had usable features in {feats_dir}")
    dims = {v.shape[0] for v in X}
    if len(dims) != 1:
        raise SystemExit(f"FATAL feature dimension differs between slides: {sorted(dims)}")
    sid, lab, split, npat, case = zip(*rows)
    return dict(
        slide_id=np.array(sid, dtype=str),
        X=np.stack(X).astype(np.float32),
        label=np.array(lab, dtype=int),
        split=np.array(split, dtype=str),
        n_patches=np.array(npat, dtype=int),
        case_id=np.array(case, dtype=str),
        excluded=np.array(excluded, dtype=str),
    )


def project_2d(X: np.ndarray, seed: int, perplexity: float, pca_dim: int):
    """Standardise -> (PCA-50) -> t-SNE, plus a plain PCA-2 for comparison.

    Returns (tsne (N,2), pca (N,2), effective perplexity or None if N too small for t-SNE).
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    n, d = X.shape
    Z = StandardScaler().fit_transform(X.astype(np.float64))
    pca2 = np.zeros((n, 2))
    k2 = min(2, n, d)
    if n >= 2:
        pca2[:, :k2] = PCA(n_components=k2, random_state=seed).fit_transform(Z)
    if n < 3:
        return np.full((n, 2), np.nan), pca2, None
    if d > pca_dim:
        Z = PCA(n_components=min(pca_dim, n, d), random_state=seed).fit_transform(Z)
    perp = float(min(perplexity, (n - 1) / 3.0))   # must be < N; < N/3 keeps it sensible
    tsne = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto",
                random_state=seed).fit_transform(Z)
    return tsne, pca2, perp


def plot_projections(emb: dict, tsne, pca2, perp, enc: str, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lab, split = emb["label"], emb["split"]
    groups = [
        ((split == "train") & (lab == 1), f"train {POS_NAME} (IDH-mutant)", dict(c=COLOR_POS)),
        ((split == "train") & (lab == 0), f"train {NEG_NAME} (IDH-wildtype)", dict(c=COLOR_NEG)),
        (split != "train", "test (unlabelled)", dict(facecolors="none", edgecolors=COLOR_TEST)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    panels = [(axes[0], tsne, f"t-SNE (perplexity={perp:.1f})" if perp else "t-SNE (N<3: skipped)"),
              (axes[1], pca2, "PCA, first 2 components (linear, for comparison)")]
    for ax, coords, title in panels:
        for mask, name, style in groups:
            if mask.any() and np.isfinite(coords[mask]).all():
                ax.scatter(coords[mask, 0], coords[mask, 1], s=40, linewidths=1.2, alpha=0.9,
                           label=f"{name}  n={int(mask.sum())}", **style)
        ax.set_title(title)
        ax.set_xticks([]), ax.set_yticks([])
        ax.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle(f"Slide-level embeddings (mean of {enc} patch features), one point per WSI\n"
                 "t-SNE: local neighbourhoods only — cluster distances/sizes are not meaningful",
                 fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def tss_code(case_id: str) -> str:
    """TCGA tissue source site (hospital) code: 'TCGA-DU-1234' -> 'DU'. Empty for non-TCGA ids."""
    parts = case_id.split("-")
    return parts[1] if len(parts) >= 3 and parts[0].upper() == "TCGA" else ""


def main(argv=None) -> None:
    cfg = load_config()
    paths = get_paths(cfg)
    enc = cfg["ENCODER"]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(paths["manifest"]))
    ap.add_argument("--feats_dir", default=str(paths["feats_dir"]))
    ap.add_argument("--out_npz", default=str(paths["embeddings"]))
    ap.add_argument("--out_png", default=str(paths["tsne_png"]))
    ap.add_argument("--perplexity", type=float, default=30.0,
                    help="t-SNE perplexity (clipped to < N/3 for tiny N)")
    ap.add_argument("--pca_dim", type=int, default=50, help="PCA dims before t-SNE if d > this")
    ap.add_argument("--seed", type=int, default=int(cfg.get("SEED", 0)))
    args = ap.parse_args(argv)

    t0 = time.time()
    manifest = load_manifest(args.manifest)
    emb = build_embeddings(manifest, Path(args.feats_dir))
    n, d = emb["X"].shape
    print(f"pooled {n} slides, d={d}, excluded={len(emb['excluded'])} "
          f"({time.time() - t0:.1f}s)", flush=True)
    for e in emb["excluded"]:
        print(f"  excluded: {e}", flush=True)

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **emb)
    print(f"wrote {out_npz}", flush=True)

    import pandas as pd
    tsne, pca2, perp = project_2d(emb["X"], args.seed, args.perplexity, args.pca_dim)
    out_png = Path(args.out_png)
    plot_projections(emb, tsne, pca2, perp, enc, out_png)
    coords = pd.DataFrame({
        "slide_id": emb["slide_id"], "case_id": emb["case_id"], "split": emb["split"],
        "label": emb["label"], "n_patches": emb["n_patches"],
        "site": [tss_code(c) for c in emb["case_id"]],
        "tsne_1": tsne[:, 0], "tsne_2": tsne[:, 1], "pca_1": pca2[:, 0], "pca_2": pca2[:, 1],
    })
    coords_csv = out_png.with_name(f"{out_png.stem}_coords.csv")
    coords.to_csv(coords_csv, index=False)
    print(f"wrote {out_png} and {coords_csv} (perplexity={perp}, seed={args.seed}, "
          f"total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
