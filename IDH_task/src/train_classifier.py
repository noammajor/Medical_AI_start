"""R7 — L2 logistic regression on slide embeddings, evaluated with patient-grouped nested CV (Q8–9).

Input : results/slide_embeddings_<ENC>.npz (from R6). Only rows with split == "train" are used for
        anything that is fitted or scored; test rows are only *predicted* at the very end.
Output: results/model/
        folds.csv            slide_id, case_id, label, fold   (also read by ABMIL, R7b)
        cv_predictions.csv   slide_id, case_id, label, fold, prob   (out-of-fold probabilities)
        cv_metrics.json      honest CV metrics + baselines + permutation test (schema shared w/ ABMIL)
        train_metrics.json   resubstitution metrics (final model scored on its own training data)
        model.joblib         final StandardScaler -> LogisticRegression pipeline, refit on all train
        roc_cv.png, confusion_cv.png
        test_predictions.csv slide_id, case_id, prob_idh_mutant, pred_label

Why this classifier (Q9.1)
--------------------------
We have n = 100 labelled slides but d = 1024 features per slide (n << d). With more dimensions
than samples, almost ANY labelling of the training slides can be separated perfectly by some
hyperplane, so a flexible model (deep MLP, RBF-SVM, boosted trees) would just memorise. A *linear*
model with an *L2 penalty* is the textbook choice here:
  * linear — the foundation model already did the hard non-linear work; a linear probe on its
    features is also how these encoders are benchmarked;
  * L2 (ridge) penalty — shrinks all weights towards 0, which spreads weight over correlated
    feature dimensions and limits how much the model can memorise. Smaller C = stronger penalty;
  * StandardScaler first — the penalty treats all weights equally, so all features need the same
    scale; the scaler is inside the pipeline, so it is re-fitted on each training fold only;
  * it outputs calibrated-ish probabilities, is fast, deterministic and easy to explain;
  * class_weight=None because the classes are balanced (51 IDH+ / 49 IDH-).

Why NESTED cross-validation
---------------------------
C must be chosen somehow. If we pick the C with the best CV score and then report that same CV
score, the number is optimistic: we picked the luckiest of 6 tries on the very folds we report.
Nested CV fixes it: for each OUTER fold, C is chosen by an INNER CV that only uses the outer
training slides; the outer validation slides are then scored by a model that never saw them, not
even to choose C. The pooled outer out-of-fold predictions give the honest estimate. The final
model shipped for the test set is refit on all 100 slides with C chosen by grouped CV on all train.
Ties between C values go to the SMALLEST C (strongest regularisation, the simpler model).

Why patient-GROUPED folds
-------------------------
TCGA patients can have several slides. Two slides of one patient share the tumour, the hospital,
the scanner and the stain batch, so they look alike. If one is in the training fold and the other
in the validation fold, the model is graded on a near-copy of something it was trained on. All
folds (outer AND inner) come from `common.make_grouped_folds`, which keeps every patient in one fold.

Why the training ("resubstitution") score is ~perfect and how to check (Q9.3)
-----------------------------------------------------------------------------
Scoring the final model on the same 100 slides it was trained on gives AUC ~1.0. That is not skill:
with 1024 dimensions and 100 points, a linear model can almost always draw a separating plane
(it can even do that for random labels). We report it ONLY to show the gap. Honest checks:
  1. grouped nested CV (above) — the number to report, with a bootstrap 95% CI (n=100 is small);
  2. a majority-class baseline — what "no skill" looks like (AUC 0.5);
  3. a permutation test — shuffle the labels between PATIENTS, redo the same grouped CV n_perm
     times; if the real AUC is not clearly above the shuffled ones, the model learned nothing.
     p = (1 + #{null AUC >= real AUC}) / (n_perm + 1). For speed the permutation runs use the
     final C (fixed), like sklearn.permutation_test_score; observed and null AUCs are computed the
     exact same way, so the comparison is fair. Note: with no real signal, a cross-validated AUC
     tends to fall a bit BELOW 0.5 at small n (each held-out fold is slightly anti-correlated
     with its training folds), so the null mean is often ~0.4 — compare against the null
     distribution, not against 0.5;
  4. a "patch count only" model (logistic regression on log #patches) — if bag size alone predicts
     IDH status (e.g. biopsies vs resections, different hospitals), the embedding model could be
     taking that shortcut.
Leakage sources we explicitly avoid: patient overlap (grouped folds), tuning on the reported folds
(nested CV), fitting the scaler on validation data (scaler inside the pipeline), and test data
(never used here except for the final predictions).

Usage
-----
    python src/train_classifier.py                       # n_perm=100, folds/seed from config.env
    python src/train_classifier.py --n_perm 1000 --n_folds 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NEG_NAME, POS_NAME, binary_metrics, get_paths, load_config,  # noqa: E402
                    make_grouped_folds)

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def make_model(C: float, seed: int = 0):
    """StandardScaler -> L2 logistic regression (lbfgs). The scaler is fit on training rows only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=20000,
                                  class_weight=None, random_state=seed)),
    ])


def _fit_predict(X_tr, y_tr, X_va, C, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # ConvergenceWarning at large C on separable data
        return make_model(C, seed).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]


def oof_probs(X, y, fold, C, seed) -> np.ndarray:
    """Out-of-fold probabilities: each slide is predicted by a model trained on the other folds."""
    p = np.full(len(y), np.nan)
    for f in np.unique(fold):
        va = fold == f
        p[va] = _fit_predict(X[~va], y[~va], X[va], C, seed)
    return p


def _auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def select_C(X, frame: pd.DataFrame, grid, n_folds: int, seed: int):
    """Choose C by patient-grouped CV on (X, frame) only. Score = AUC of the pooled OOF probs
    (pooling is robust when a small inner fold happens to contain one class only).
    Returns (best_C, {C: auc}). Ties -> smallest C (grid is sorted ascending)."""
    inner = make_grouped_folds(frame.reset_index(drop=True), n_folds, seed)
    y, fold = inner["label"].to_numpy(), inner["fold"].to_numpy()
    scores = {float(C): _auc(y, oof_probs(X, y, fold, C, seed)) for C in sorted(grid)}
    vals = np.array([v if np.isfinite(v) else -np.inf for v in scores.values()])
    return float(sorted(grid)[int(np.argmax(vals))]), scores


def nested_cv(X, folds: pd.DataFrame, grid, n_folds: int, seed: int):
    """Outer grouped folds from `folds`; C chosen inside each outer training set."""
    y, fold = folds["label"].to_numpy(), folds["fold"].to_numpy()
    prob = np.full(len(y), np.nan)
    chosen = []
    for f in sorted(np.unique(fold)):
        tr, va = fold != f, fold == f
        C, scores = select_C(X[tr], folds[tr], grid, n_folds, seed)
        prob[va] = _fit_predict(X[tr], y[tr], X[va], C, seed)
        chosen.append({"fold": int(f), "C": C, "inner_auc": scores})
        print(f"  outer fold {f}: n_val={int(va.sum())} C={C:g} "
              f"fold AUC={_auc(y[va], prob[va]):.3f}", flush=True)
    return prob, chosen


def permutation_test(X, folds: pd.DataFrame, C: float, n_perm: int, seed: int) -> dict:
    """Grouped-CV AUC with the real labels vs with labels shuffled between PATIENTS.

    Labels are permuted at the case level (all slides of a patient keep sharing one label), so the
    null keeps the patient structure, and the same grouped folds are reused for every permutation.
    """
    y, fold = folds["label"].to_numpy(), folds["fold"].to_numpy()
    case = folds["case_id"].to_numpy()
    observed = _auc(y, oof_probs(X, y, fold, C, seed))
    cases = pd.Series(y, index=case).groupby(level=0)
    case_level = bool((cases.nunique() == 1).all())
    case_lab = cases.first()
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        if case_level:
            perm = pd.Series(rng.permutation(case_lab.to_numpy()), index=case_lab.index)
            y_p = perm.loc[case].to_numpy()
        else:                                  # a patient with mixed labels: fall back to slides
            y_p = rng.permutation(y)
        null.append(_auc(y_p, oof_probs(X, y_p, fold, C, seed)))
    null = np.array(null, dtype=float)
    p = (1 + int(np.sum(null >= observed))) / (n_perm + 1) if n_perm > 0 else float("nan")
    return {
        "n_perm": int(n_perm), "p_value": float(p), "observed_auc": observed,
        "null_auc_mean": float(np.nanmean(null)) if n_perm else float("nan"),
        "null_auc_std": float(np.nanstd(null)) if n_perm else float("nan"),
        "null_auc_q95": float(np.nanpercentile(null, 95)) if n_perm else float("nan"),
        "C": float(C), "permuted_at": "case" if case_level else "slide",
        "statistic": "pooled out-of-fold AUC, same grouped outer folds, C fixed at final C",
    }


def _clean(o):
    """JSON-safe: numpy -> python, NaN/Inf -> None (strict JSON has no NaN)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def plot_roc(y, prob, fold, out_png: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(6, 6))
    for f in sorted(np.unique(fold)):
        m = fold == f
        if len(np.unique(y[m])) == 2:
            fpr, tpr, _ = roc_curve(y[m], prob[m])
            ax.plot(fpr, tpr, lw=1, alpha=0.45, label=f"fold {f} (AUC {_auc(y[m], prob[m]):.2f})")
    fpr, tpr, _ = roc_curve(y, prob)
    ax.plot(fpr, tpr, lw=2.5, color="black", label=f"pooled OOF (AUC {_auc(y, prob):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="chance")
    ax.set_xlabel(f"False positive rate (1 - specificity, {NEG_NAME} called {POS_NAME})")
    ax.set_ylabel(f"True positive rate (sensitivity for {POS_NAME})")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confusion(y, prob, out_png: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, (prob >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    names = [NEG_NAME, POS_NAME]
    ax.set_xticks([0, 1], [f"pred {n}" for n in names])
    ax.set_yticks([0, 1], [f"true {n}" for n in names])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    cfg = load_config()
    paths = get_paths(cfg)
    ap = argparse.ArgumentParser(description="R7: L2 logistic regression with grouped nested CV")
    ap.add_argument("--embeddings", default=str(paths["embeddings"]))
    ap.add_argument("--out_dir", default=str(paths["model_dir"]))
    ap.add_argument("--n_folds", type=int, default=int(cfg.get("N_FOLDS", 5)))
    ap.add_argument("--seed", type=int, default=int(cfg.get("SEED", 0)))
    ap.add_argument("--c_grid", type=float, nargs="+", default=C_GRID)
    ap.add_argument("--n_perm", type=int, default=100, help="label permutations (0 = skip)")
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples for AUC CI")
    ap.add_argument("--blas_threads", type=int, default=1,
                    help="BLAS/OpenMP threads per fit (1 is fastest for these tiny problems)")
    args = ap.parse_args(argv)
    # ~700 small fits (80 x 1024): multi-threaded BLAS spends more time syncing threads than
    # computing (measured ~40x slower with 8 threads), so pin it to 1 thread.
    from threadpoolctl import threadpool_limits
    _limits = threadpool_limits(limits=args.blas_threads)  # noqa: F841 — active until exit
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(args.embeddings)
    split = z["split"].astype(str)
    label = z["label"].astype(int)
    meta = pd.DataFrame({"slide_id": z["slide_id"].astype(str), "case_id": z["case_id"].astype(str),
                         "label": label, "split": split, "n_patches": z["n_patches"].astype(int)})
    X_all = z["X"].astype(np.float64)

    # ---- TRAIN rows only from here until the final test prediction --------------------------
    is_train = split == "train"
    unlabeled = is_train & ~np.isin(label, [0, 1])
    if unlabeled.any():
        print(f"WARN {int(unlabeled.sum())} train slides without a 0/1 label are skipped: "
              f"{meta.slide_id[unlabeled].tolist()}", flush=True)
    tr_idx = np.flatnonzero(is_train & np.isin(label, [0, 1]))
    train = meta.iloc[tr_idx].reset_index(drop=True)
    X = X_all[tr_idx]
    print(f"train: {len(train)} slides / {train.case_id.nunique()} patients, d={X.shape[1]}, "
          f"IDH+={int(train.label.sum())} IDH-={int((train.label == 0).sum())}", flush=True)

    folds = make_grouped_folds(train, args.n_folds, args.seed)   # same row order as `train`
    assert (folds["slide_id"].to_numpy() == train["slide_id"].to_numpy()).all()
    k = int(folds["fold"].nunique())
    folds.to_csv(out / "folds.csv", index=False)
    y, fold = folds["label"].to_numpy(), folds["fold"].to_numpy()

    # ---- 1. honest estimate: nested, patient-grouped CV --------------------------------------
    print(f"nested CV: {k} outer folds, C grid {args.c_grid}", flush=True)
    prob, chosen = nested_cv(X, folds, args.c_grid, args.n_folds, args.seed)
    cvp = folds.assign(prob=prob)[["slide_id", "case_id", "label", "fold", "prob"]]
    cvp.to_csv(out / "cv_predictions.csv", index=False)
    cv = binary_metrics(y, prob, n_boot=args.n_boot, seed=args.seed)
    per_fold = []
    for f in sorted(np.unique(fold)):
        m = fold == f
        bm = binary_metrics(y[m], prob[m], n_boot=0)
        per_fold.append({"fold": int(f), "n": int(m.sum()), "auc": bm["auc"],
                         "balanced_accuracy": bm["balanced_accuracy"]})

    # ---- 2. final model: C by grouped CV on ALL train, refit on all train --------------------
    C_final, final_scores = select_C(X, folds, args.c_grid, args.n_folds, args.seed)
    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make_model(C_final, args.seed).fit(X, y)
    joblib.dump(model, out / "model.joblib")
    resub = binary_metrics(y, model.predict_proba(X)[:, 1], n_boot=args.n_boot, seed=args.seed)

    # ---- 3. reference points -----------------------------------------------------------------
    prev = float(y.mean())
    majority = binary_metrics(y, np.full(len(y), prev), n_boot=args.n_boot, seed=args.seed)
    majority.update(constant_prob=prev, majority_class=POS_NAME if prev >= 0.5 else NEG_NAME)
    logn = np.log(np.maximum(train["n_patches"].to_numpy(), 1)).reshape(-1, 1)
    pc_prob = oof_probs(logn, y, fold, 1.0, args.seed)
    patch_only = binary_metrics(y, pc_prob, n_boot=args.n_boot, seed=args.seed)
    patch_only["feature"] = "log(n_patches), same grouped folds, C=1"
    print(f"permutation test: {args.n_perm} permutations at C={C_final:g}", flush=True)
    perm = permutation_test(X, folds, C_final, args.n_perm, args.seed)

    metrics = {
        "model": "logreg", "encoder": cfg.get("ENCODER"), "seed": args.seed, "n_folds": k,
        "n_folds_requested": args.n_folds, "c_grid": list(map(float, args.c_grid)),
        "n_train": int(len(y)), "n_train_patients": int(train.case_id.nunique()),
        "cv": cv, "per_fold": per_fold,
        "chosen_C": {"per_fold": chosen, "final": C_final, "final_inner_auc": final_scores},
        "train_resubstitution": resub, "baseline_majority": majority,
        "patch_count_only": patch_only, "permutation_test": perm,
        "notes": {
            "cv": "pooled out-of-fold probabilities from patient-grouped NESTED CV (honest)",
            "train_resubstitution": "final model scored on its own training slides — optimistic "
                                    "by construction (n<<d), shown only to illustrate Q9.3",
        },
    }
    (out / "cv_metrics.json").write_text(json.dumps(_clean(metrics), indent=2))
    (out / "train_metrics.json").write_text(json.dumps(_clean(
        {"model": "logreg", "C": C_final, "train_resubstitution": resub,
         "note": metrics["notes"]["train_resubstitution"]}), indent=2))
    plot_roc(y, prob, fold, out / "roc_cv.png",
             f"Logistic regression, grouped nested {k}-fold CV\n"
             f"AUC {cv['auc']:.3f} [95% CI {cv['auc_ci95'][0]:.2f}-{cv['auc_ci95'][1]:.2f}]")
    plot_confusion(y, prob, out / "confusion_cv.png",
                   f"Out-of-fold predictions, threshold 0.5\nbal. acc {cv['balanced_accuracy']:.3f}")

    # ---- 4. the only place test rows are touched: predict with the final model ---------------
    te_idx = np.flatnonzero(split == "test")
    test = meta.iloc[te_idx].reset_index(drop=True)
    p_test = model.predict_proba(X_all[te_idx])[:, 1] if len(te_idx) else np.zeros(0)
    pred = pd.DataFrame({"slide_id": test.slide_id, "case_id": test.case_id,
                         "prob_idh_mutant": p_test,
                         "pred_label": np.where(p_test >= 0.5, POS_NAME, NEG_NAME)})
    pred.sort_values("slide_id").to_csv(out / "test_predictions.csv", index=False)

    print(f"CV AUC {cv['auc']:.3f} {cv['auc_ci95']} | bal.acc {cv['balanced_accuracy']:.3f} | "
          f"resub AUC {resub['auc']:.3f} | majority AUC {majority['auc']:.2f} | "
          f"patch-count AUC {patch_only['auc']:.3f} | perm p={perm['p_value']:.4f} | "
          f"final C={C_final:g} | {len(pred)} test predictions | {time.time() - t0:.1f}s",
          flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
