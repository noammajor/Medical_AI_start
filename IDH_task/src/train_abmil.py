"""R7b — Attention-based MIL (ABMIL) classifier for IDH status, the optional comparison to R7's
logistic regression.  Ilse, Tomczak & Welling 2018, "Attention-based Deep Multiple Instance Learning".

Multiple Instance Learning (MIL), the setting
---------------------------------------------
We have ONE label per slide (IDH-mutant = 1 / IDH-wildtype = 0), but the model sees a slide as a
"bag" of thousands of patch embeddings (from uni_v1, 1024-d each) that have NO labels of their own.
Nobody told us which patches show the tumour regions that give the mutation away. The model has to
turn a variable-size set of patches into a single slide prediction.

Why attention instead of mean pooling (what R6/R7 does)
-------------------------------------------------------
Mean pooling gives every patch the same weight 1/n. If the informative tissue is a small region,
e.g. 300 tumour patches in a slide of 10,000 that is mostly normal brain, blood or background, the
signal is diluted ~30x by the rest. Attention pooling learns a score for each patch and takes a
*weighted* mean:

    h_i = ReLU(W x_i)                                   (embed each patch, 1024 -> 256)
    a_i = w^T ( tanh(V h_i) * sigmoid(U h_i) )          (gated attention score, one number per patch)
    alpha = softmax(a)  over the patches of the slide   (weights >= 0 that sum to 1)
    z = sum_i alpha_i h_i                               (slide embedding)
    logit = c^T z                                       (one logit -> sigmoid -> P(IDH+))

The "gated" version multiplies a tanh branch by a sigmoid branch. Ilse et al. found tanh alone is
almost linear near 0, and the sigmoid gate makes the scoring function more expressive. The model can
put most of the weight on the few patches that matter. It is still permutation-invariant (patch
order does not matter) and works for any bag size.

Training choices
----------------
* Batch = 1 bag (slides have different numbers of patches, so they can't be stacked without padding).
* Random patch subsampling (--max_patches, default 4096) during TRAINING only. Each epoch a
  slide shows the model a different random subset of its patches. (1) Memory: a 50k-patch slide on a
  small GPU is avoided. (2) Regularisation: like dropout at the bag level. The model can't memorise
  one exact patch set per slide, and it has to find the signal in any large-enough random
  sample. Evaluation always uses ALL patches (in chunks if the bag is huge), because the prediction
  should be deterministic and use all the evidence.
* FIXED number of epochs, no early stopping. In each outer CV fold the held-out fold is the only
  honest estimate of performance. If we stopped training when the held-out loss was lowest, we would
  be choosing a hyperparameter (the epoch) on the data we then report on. That is a small but real
  leak, and it gets worse with ~20 slides per fold, where held-out curves are very noisy. Proper early
  stopping would need a separate inner validation split (even fewer training slides). With 100 slides
  a fixed, conservative schedule is simpler and honest. The final model is trained on all 100 train
  slides with the same number of epochs, then used once on the test set (D5).
* Folds are the SAME grouped-by-patient folds as R7 (common.make_grouped_folds with config SEED and
  N_FOLDS). If R7 already wrote results/model/folds.csv, we assert our folds equal it, so the
  LR-vs-ABMIL comparison is on identical splits (D11 picks the model by this grouped-CV AUC).

What the attention map does and does NOT tell you
-------------------------------------------------
attention_examples/ saves alpha_i for two confidently-classified train slides. The scores come from
the out-of-fold model, which never trained on that slide. Bright patches are the ones the model
*weighted most* when it pooled. That is useful for a sanity check: is it looking at tumour rather
than pen marks, blur or background? But it is NOT a causal explanation:
  - high attention != "this patch is IDH-mutant": the classifier acts on the pooled vector, and a
    highly-attended patch can push the logit either way;
  - attention is a softmax, so it is relative within one slide and can't be compared across slides;
  - a different seed or fold can give a different but equally accurate map (many explanations fit);
  - the model can attend to confounders that correlate with the label (site/stain batch, tissue
    type). Attention will happily highlight a shortcut.
Treat it as a hypothesis for a pathologist to check, not as evidence.

Outputs (results/model_abmil/):
    cv_predictions.csv     slide_id, case_id, label, fold, prob     (out-of-fold, every train slide once)
    cv_metrics.json        same schema as R7's cv_metrics.json, "model": "abmil"
    model_final.pt         state_dict + architecture/hparams of the model trained on all train slides
    test_predictions.csv   slide_id, case_id, prob_idh_mutant, pred_label (IDH+/IDH- at 0.5)
    training_curves.png    mean training loss per epoch, one line per fold + final
    attention_examples/    <slide_id>_attention.csv (x, y, attention) + <slide_id>_attention.png

Usage:  python src/train_abmil.py [--epochs 20] [--max_patches 4096] [--device auto] [--cache auto]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NEG_NAME, POS_NAME, binary_metrics, get_paths, load_config,  # noqa: E402
                    load_manifest, make_grouped_folds)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
class GatedABMIL(nn.Module):
    """Gated-attention MIL head: bag (n, d) -> (logit scalar, attention (n,) summing to 1)."""

    def __init__(self, in_dim: int, hidden: int = 256, attn_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_V = nn.Linear(hidden, attn_dim)   # tanh branch
        self.attn_U = nn.Linear(hidden, attn_dim)   # sigmoid gate
        self.attn_w = nn.Linear(attn_dim, 1)        # one score per patch
        self.classifier = nn.Linear(hidden, 1)

    def _embed_and_score(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x)                                                   # (n, hidden)
        a = self.attn_w(torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h)))  # (n, 1)
        return h, a.squeeze(-1)                                             # (n, hidden), (n,)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 3:                       # accept (1, n, d) as well as (n, d)
            x = x.squeeze(0)
        h, a = self._embed_and_score(x)
        alpha = torch.softmax(a, dim=0)                                     # (n,), sums to 1
        z = (alpha.unsqueeze(-1) * h).sum(0)                                # (hidden,)
        return self.classifier(z).squeeze(-1), alpha

    @torch.no_grad()
    def predict_bag(self, x: torch.Tensor, chunk: int = 16384) -> tuple[float, np.ndarray]:
        """Eval on ALL patches, in chunks so a huge bag never runs the GPU out of memory.
        The softmax is taken over all scores together, so the result equals forward(x)."""
        hs, scores = [], []
        for s in range(0, x.shape[0], chunk):
            h, a = self._embed_and_score(x[s:s + chunk])
            hs.append(h)
            scores.append(a)
        h, a = torch.cat(hs), torch.cat(scores)
        alpha = torch.softmax(a, dim=0)
        logit = self.classifier((alpha.unsqueeze(-1) * h).sum(0)).squeeze(-1)
        return float(torch.sigmoid(logit).item()), alpha.float().cpu().numpy()


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def pick_device(choice: str = "auto") -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BagStore:
    """Gives patch features for a slide as a float16 CPU tensor. Either all bags are cached in RAM
    (fast: no disk read per step) or each bag is read from its .h5 every time it is needed."""

    def __init__(self, feats_dir: Path, slide_ids: list[str], cache: str = "auto",
                 cache_max_gb: float = 16.0):
        self.feats_dir = Path(feats_dir)
        self.paths = {s: self.feats_dir / f"{s}.h5" for s in slide_ids}
        missing = [s for s, p in self.paths.items() if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} slide(s) have no feature file in {self.feats_dir} "
                f"(re-run R5 / check_trident --stage feats): {missing[:5]}")
        self.n_patches, dims = {}, set()
        for s, p in self.paths.items():
            with h5py.File(p, "r") as f:
                n, d = f["features"].shape
            if n == 0:
                raise ValueError(f"{s} has 0 patches — cannot make a prediction for an empty bag")
            self.n_patches[s] = int(n)
            dims.add(int(d))
        if len(dims) != 1:
            raise ValueError(f"feature dims differ across slides: {sorted(dims)}")
        self.dim = dims.pop()
        total_gb = sum(self.n_patches.values()) * self.dim * 2 / 1e9     # float16 = 2 bytes
        self.cached = cache == "on" or (cache == "auto" and total_gb <= cache_max_gb)
        self.total_gb = total_gb
        self._cache: dict[str, torch.Tensor] = {}
        if self.cached:
            for s in slide_ids:
                self._cache[s] = self._read(s)

    def _read(self, s: str) -> torch.Tensor:
        with h5py.File(self.paths[s], "r") as f:
            return torch.from_numpy(np.asarray(f["features"][:], dtype=np.float16))

    def features(self, s: str) -> torch.Tensor:
        return self._cache[s] if self.cached else self._read(s)

    def coords(self, s: str) -> tuple[np.ndarray, dict]:
        with h5py.File(self.paths[s], "r") as f:
            return np.asarray(f["coords"][:]), dict(f["coords"].attrs)


# ----------------------------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------------------------
def train_model(store: BagStore, slide_ids: list[str], labels: dict[str, int], args,
                device: torch.device, seed: int) -> tuple[GatedABMIL, list[float]]:
    """Train a fresh model for a fixed number of epochs. Returns (model, mean loss per epoch)."""
    set_seeds(seed)
    model = GatedABMIL(store.dim, args.hidden, args.attn_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(seed)
    curve = []
    for _epoch in range(args.epochs):
        model.train()
        losses = []
        for i in rng.permutation(len(slide_ids)):
            s = slide_ids[i]
            x = store.features(s)
            if x.shape[0] > args.max_patches:                # random subset, new every epoch
                idx = torch.from_numpy(rng.choice(x.shape[0], args.max_patches, replace=False))
                x = x[idx]
            x = x.to(device, non_blocking=True).float()
            y = torch.tensor(float(labels[s]), device=device)
            logit, _ = model(x)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
    return model, curve


def predict(model: GatedABMIL, store: BagStore, slide_ids: list[str], device: torch.device,
            chunk: int) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    model.eval()
    probs, attn = {}, {}
    for s in slide_ids:
        p, a = model.predict_bag(store.features(s).to(device).float(), chunk=chunk)
        probs[s], attn[s] = p, a
    return probs, attn


def _nan_to_none(obj):
    """JSON has no NaN; per-fold AUC is NaN when a fold has one class only."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


def check_against_lr_folds(folds: pd.DataFrame, folds_csv: Path) -> None:
    """R7 and R7b must use identical splits, otherwise their CV AUCs are not comparable."""
    if not folds_csv.exists():
        print(f"[abmil] {folds_csv} not found (R7 not run yet) — using make_grouped_folds directly")
        return
    lr = pd.read_csv(folds_csv, dtype={"slide_id": str})
    merged = folds.merge(lr[["slide_id", "fold"]], on="slide_id", how="outer",
                         suffixes=("", "_lr"), indicator=True)
    assert (merged["_merge"] == "both").all(), \
        f"slide sets differ between our folds and {folds_csv}"
    assert (merged["fold"] == merged["fold_lr"]).all(), \
        f"our folds differ from {folds_csv} — LR and ABMIL would not be comparable"
    print(f"[abmil] folds identical to {folds_csv}")


# ----------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------
def plot_curves(curves: dict[str, list[float]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, c in curves.items():
        ax.plot(range(1, len(c) + 1), c, marker="o", ms=3,
                lw=2.2 if name == "final" else 1.2, color="black" if name == "final" else None,
                label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean training BCE loss")
    ax.set_title("ABMIL training loss (held-out folds are NOT used to stop)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def save_attention_example(slide_id: str, label: int, prob: float, alpha: np.ndarray,
                           coords: np.ndarray, attrs: dict, manifest_row: pd.Series,
                           thumbs_dir: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "attention": alpha}).to_csv(
        out_dir / f"{slide_id}_attention.csv", index=False)

    # Patch centres in level-0 pixels (coords are top-left corners).
    ps0 = float(attrs.get("patch_size_level0", 0) or 0)
    cx, cy = coords[:, 0] + ps0 / 2, coords[:, 1] + ps0 / 2
    # Rank-normalise for colour: raw softmax weights are tiny and very skewed.
    order = np.argsort(np.argsort(alpha))
    colour = order / max(len(alpha) - 1, 1)

    thumb_path = thumbs_dir / f"{slide_id}.jpg"
    fig, ax = plt.subplots(figsize=(7, 7))
    W, H = manifest_row.get("width"), manifest_row.get("height")
    if thumb_path.exists() and pd.notna(W) and pd.notna(H) and float(W) > 0 and float(H) > 0:
        from PIL import Image
        img = Image.open(thumb_path)
        sx, sy = img.width / float(W), img.height / float(H)   # level-0 px -> thumbnail px
        ax.imshow(img)
        px, py, span, ps = cx * sx, cy * sy, img.width, ps0 * sx
        ax.set_xlim(0, img.width)
        ax.set_ylim(img.height, 0)
        overlay, alpha_mark = " (on TRIDENT thumbnail)", 0.55
    else:
        px, py, ps = cx, cy, ps0
        span = max(float(np.ptp(px)) + ps0, 1.0)
        ax.set_xlim(px.min() - ps0, px.min() - ps0 + span + ps0)
        ax.set_ylim(py.min() - ps0 + span + ps0, py.min() - ps0)  # image convention: y down
        overlay, alpha_mark = "", 1.0
    ax.set_aspect("equal")
    # Square markers about one patch wide (scatter sizes are in points^2).
    pts_per_unit = ax.get_position().width * fig.get_figwidth() * 72 / (ax.get_xlim()[1] - ax.get_xlim()[0])
    size = max((ps * pts_per_unit) ** 2, 1.0) if ps > 0 else 4.0
    sc = ax.scatter(px, py, c=colour, cmap="inferno", s=size, marker="s", alpha=alpha_mark,
                    linewidths=0)
    fig.colorbar(sc, ax=ax, fraction=0.04, label="attention percentile within this slide")
    name = POS_NAME if label == 1 else NEG_NAME
    ax.set_title(f"{slide_id[:40]}\ntrue {name}, out-of-fold P(IDH+)={prob:.2f}{overlay}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / f"{slide_id}_attention.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--max_patches", type=int, default=4096,
                   help="random patches per bag per training step (eval uses all)")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--attn_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--eval_chunk", type=int, default=16384, help="patches per chunk at evaluation")
    p.add_argument("--seed", type=int, default=int(cfg.get("SEED", 0)))
    p.add_argument("--n_folds", type=int, default=int(cfg.get("N_FOLDS", 5)))
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--cache", default="auto", choices=["auto", "on", "off"],
                   help="keep all bags in RAM as float16 (auto: if they fit in --cache_max_gb)")
    p.add_argument("--cache_max_gb", type=float, default=16.0)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    paths = get_paths(cfg)
    out = paths["abmil_dir"]
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    t0 = time.time()

    man = load_manifest(paths["manifest"])
    train_df = man[man["split"] == "train"].copy()
    train_df["label"] = train_df["label"].astype(int)
    test_df = man[man["split"] == "test"].copy()

    folds = make_grouped_folds(train_df, args.n_folds, args.seed)
    check_against_lr_folds(folds, paths["model_dir"] / "folds.csv")
    n_folds = int(folds["fold"].nunique())
    labels = dict(zip(folds["slide_id"], folds["label"]))

    store = BagStore(paths["feats_dir"], list(train_df["slide_id"]) + list(test_df["slide_id"]),
                     cache=args.cache, cache_max_gb=args.cache_max_gb)
    print(f"[abmil] device={device}  d={store.dim}  train={len(train_df)}  test={len(test_df)}  "
          f"folds={n_folds}  bags={store.total_gb:.2f} GB fp16  cached={store.cached}")

    # ---- outer CV: train on k-1 folds, predict the held-out fold --------------------------------
    oof_prob, oof_attn, curves, per_fold = {}, {}, {}, []
    for k in range(n_folds):
        tr = folds.loc[folds["fold"] != k, "slide_id"].tolist()
        va = folds.loc[folds["fold"] == k, "slide_id"].tolist()
        model, curves[f"fold {k}"] = train_model(store, tr, labels, args, device, args.seed + k)
        probs, attn = predict(model, store, va, device, args.eval_chunk)
        oof_prob.update(probs)
        oof_attn.update(attn)
        m = binary_metrics([labels[s] for s in va], [probs[s] for s in va], n_boot=0)
        per_fold.append({"fold": k, "n": len(va), "auc": m["auc"],
                         "balanced_accuracy": m["balanced_accuracy"]})
        print(f"[abmil] fold {k}: n={len(va)} auc={m['auc']:.3f} "
              f"bal_acc={m['balanced_accuracy']:.3f} final_train_loss={curves[f'fold {k}'][-1]:.4f}")

    cv_pred = folds[["slide_id", "case_id", "label", "fold"]].copy()
    cv_pred["prob"] = cv_pred["slide_id"].map(oof_prob)
    cv_pred.to_csv(out / "cv_predictions.csv", index=False)
    cv = binary_metrics(cv_pred["label"], cv_pred["prob"], seed=args.seed)
    print(f"[abmil] pooled OOF AUC={cv['auc']:.3f} CI95={cv['auc_ci95']}")

    # ---- final model on all train slides, same fixed schedule -----------------------------------
    all_train = folds["slide_id"].tolist()
    final, curves["final"] = train_model(store, all_train, labels, args, device, args.seed + 1000)
    tr_prob, _ = predict(final, store, all_train, device, args.eval_chunk)
    resub = binary_metrics([labels[s] for s in all_train], [tr_prob[s] for s in all_train],
                           seed=args.seed)
    torch.save({"state_dict": final.state_dict(),
                "arch": {"in_dim": store.dim, "hidden": args.hidden, "attn_dim": args.attn_dim,
                         "dropout": args.dropout},
                "encoder": cfg.get("ENCODER"), "hparams": vars(args)}, out / "model_final.pt")

    te_ids = test_df["slide_id"].tolist()
    te_prob, _ = predict(final, store, te_ids, device, args.eval_chunk)
    te = test_df[["slide_id", "case_id"]].copy()
    te["prob_idh_mutant"] = te["slide_id"].map(te_prob)
    te["pred_label"] = np.where(te["prob_idh_mutant"] >= 0.5, POS_NAME, NEG_NAME)
    te.to_csv(out / "test_predictions.csv", index=False)

    plot_curves(curves, out / "training_curves.png")

    # ---- attention examples: most confident OOF IDH+ and IDH- slide -----------------------------
    att_dir = out / "attention_examples"
    if att_dir.exists():                         # drop examples from an earlier run (stale slides)
        for old in list(att_dir.glob("*_attention.csv")) + list(att_dir.glob("*_attention.png")):
            old.unlink()
    for lab, pick in ((1, cv_pred[cv_pred["label"] == 1]["prob"].idxmax()),
                      (0, cv_pred[cv_pred["label"] == 0]["prob"].idxmin())):
        s = cv_pred.loc[pick, "slide_id"]
        coords, attrs = store.coords(s)
        row = man.loc[man["slide_id"] == s].iloc[0]
        save_attention_example(s, lab, float(oof_prob[s]), oof_attn[s], coords, attrs, row,
                               paths["thumbs_dir"], att_dir)
        print(f"[abmil] attention example ({POS_NAME if lab else NEG_NAME}): {s}")

    metrics = {
        "model": "abmil",
        "encoder": cfg.get("ENCODER"),
        "seed": args.seed,
        "n_folds": n_folds,
        "cv": cv,
        "per_fold": per_fold,
        "train_resubstitution": resub,
        "hparams": {k: v for k, v in vars(args).items() if k not in ("device", "seed", "n_folds")},
        "device": str(device),
        "train_seconds": round(time.time() - t0, 1),
    }
    (out / "cv_metrics.json").write_text(json.dumps(_nan_to_none(metrics), indent=2))
    print(f"[abmil] done in {metrics['train_seconds']}s -> {out}")


if __name__ == "__main__":
    main()
