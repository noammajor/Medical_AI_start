"""Shared helpers used by every script and check in this project.

- load_config(): reads config.env (same file the bash scripts `source`), env vars override.
- get_paths():   every path the pipeline uses, derived from the config in one place.
- case_id_from_slide(): TCGA slide barcode -> patient (case) barcode.
- Gate:          the pass/fail logger every checks/check_*.py uses; writes results/checks/<node>.txt.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the IDH_task/ folder


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Parse KEY=VALUE lines from config.env, expanding ${VAR} in order. Environment variables win."""
    path = Path(path or os.environ.get("IDH_CONFIG", ROOT / "config.env"))
    cfg: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        key = key.removeprefix("export ").strip()
        val = val.strip('"').strip("'")
        if key in os.environ:                      # explicit env override (e.g. in tests)
            val = os.environ[key]
        val = string.Template(val).safe_substitute({**os.environ, **cfg})
        cfg[key] = os.path.expanduser(val)
    return cfg


def coords_dirname(cfg: dict) -> str:
    """TRIDENT names the patch folder from mag/patch/overlap only, e.g. 20x_256px_0px_overlap."""
    mag = float(cfg["MAG"])
    mag_s = str(int(mag)) if mag.is_integer() else str(mag)
    return f"{mag_s}x_{int(cfg['PATCH'])}px_{int(cfg['OVERLAP'])}px_overlap"


def get_paths(cfg: dict | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    job = Path(cfg["JOB_DIR"])
    res = Path(cfg["RESULTS"])
    cdir = job / coords_dirname(cfg)
    enc = cfg["ENCODER"]
    return {
        "data_dir": Path(cfg["DATA_DIR"]),
        "work_root": Path(cfg["WORK_ROOT"]),
        "job_dir": job,
        "results": res,
        "manifest": res / "manifest.csv",
        "wsi_list_all": res / "wsi_list_all.csv",
        "wsi_list_train": res / "wsi_list_train.csv",
        "wsi_list_test": res / "wsi_list_test.csv",
        "geojson_dir": job / "contours_geojson",
        "contours_dir": job / "contours",
        "thumbs_dir": job / "thumbnails",
        "wsi_states": job / "wsi_states",
        "coords_dir": cdir,
        "patches_dir": cdir / "patches",
        "feats_dir": cdir / f"features_{enc}",
        "seg_qa_dir": res / "seg_qa",
        "patch_stats_dir": res / "patches",
        "embeddings": res / f"slide_embeddings_{enc}.npz",
        "tsne_png": res / f"tsne_{enc}.png",
        "model_dir": res / "model",
        "abmil_dir": res / "model_abmil",
        "predictions": res / "predictions_test.csv",
        "checks_dir": res / "checks",
    }


_TCGA_CASE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)


def case_id_from_slide(slide_id: str) -> str:
    """TCGA barcode 'TCGA-02-0001-01Z-00-DX1.<uuid>' -> patient 'TCGA-02-0001'.
    Non-TCGA names fall back to the slide id itself (each slide is its own case)."""
    m = _TCGA_CASE.match(slide_id)
    return m.group(1).upper() if m else slide_id


class Gate:
    """Collects PASS/FAIL lines for one node, writes results/checks/<node>.txt, exits 1 on any FAIL.

    Usage:
        g = Gate("R1_manifest")
        g.check(n == 125, "125 slides found", f"n={n}")
        g.finish()
    """

    def __init__(self, node: str, checks_dir: Path | None = None):
        self.node = node
        self.checks_dir = Path(checks_dir) if checks_dir else get_paths()["checks_dir"]
        self.lines: list[str] = []
        self.ok = True

    def check(self, ok: bool, requirement: str, evidence: str = "") -> bool:
        ok = bool(ok)
        self.ok &= ok
        line = f"{'PASS' if ok else 'FAIL'} {requirement} :: {evidence}"
        self.lines.append(line)
        print(line, flush=True)
        return ok

    def note(self, text: str) -> None:
        """Informational line (not a requirement)."""
        self.lines.append(f"INFO {text}")
        print(f"INFO {text}", flush=True)

    def finish(self) -> None:
        self.checks_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().isoformat(timespec="seconds")
        verdict = "GATE PASS" if self.ok else "GATE FAIL"
        out = self.checks_dir / f"{self.node}.txt"
        out.write_text(f"# {self.node}  {stamp}\n" + "\n".join(self.lines) + f"\n{verdict}\n")
        print(f"{verdict} -> {out}", flush=True)
        sys.exit(0 if self.ok else 1)


# ----------------------------------------------------------------------------------------------
# Shared ML helpers — LR (R7) and ABMIL (R7b) both use these, so their folds and metrics match.
# ----------------------------------------------------------------------------------------------
POS_NAME, NEG_NAME = "IDH+", "IDH-"   # label 1 = IDH-mutant (IDH+), label 0 = IDH-wildtype (IDH-)

MANIFEST_COLUMNS = ["slide_id", "slide_file", "case_id", "split", "label", "label_name",
                    "mpp", "width", "height", "objective_power", "readable"]


def load_manifest(path: str | os.PathLike | None = None):
    import pandas as pd
    path = Path(path or get_paths()["manifest"])
    df = pd.read_csv(path, dtype={"slide_id": str, "case_id": str, "split": str})
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest {path} is missing columns {missing}")
    return df


def make_grouped_folds(train_df, n_folds: int, seed: int):
    """Assign each TRAIN slide to a CV fold so that all slides of one patient share a fold.

    Why: two slides of the same patient look alike (same tumour, same staining batch). If one is in
    the training fold and the other in the validation fold, the model is graded on a near-copy of
    something it has already seen, which inflates the metrics. StratifiedGroupKFold also tries to
    keep the IDH+/IDH- ratio similar in every fold.

    Returns a DataFrame [slide_id, case_id, label, fold]. n_folds is reduced automatically if a class
    has fewer patients than folds (only happens on tiny smoke fixtures).
    """
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    df = train_df[["slide_id", "case_id", "label"]].copy().reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    cases_per_class = df.groupby("label")["case_id"].nunique()
    k = int(max(2, min(n_folds, cases_per_class.min())))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    df["fold"] = -1
    for f, (_, va) in enumerate(sgkf.split(np.zeros(len(df)), df["label"], groups=df["case_id"])):
        df.loc[va, "fold"] = f
    assert (df["fold"] >= 0).all()
    assert df.groupby("case_id")["fold"].nunique().max() == 1, "a patient ended up in two folds"
    return df


def binary_metrics(y_true, prob, threshold: float = 0.5, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC (+95% bootstrap CI), balanced accuracy, F1, sensitivity, specificity, accuracy.

    AUC is threshold-free (how well the model ranks IDH+ above IDH-). The others depend on the
    0.5 threshold. With ~100 slides a single number is noisy, so we also report a bootstrap CI.
    """
    import numpy as np
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, roc_auc_score)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "threshold": threshold}
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(
        auc=float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        f1=float(f1_score(y, pred, zero_division=0)),
        sensitivity=float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        specificity=float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        accuracy=float(accuracy_score(y, pred)),
        confusion={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    )
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], p[idx]))
    out["auc_ci95"] = ([float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
                       if boots else [float("nan"), float("nan")])
    return out


def output_drive_ok(cfg: dict | None = None) -> tuple[bool, Path]:
    """All outputs live under OUT_ROOT on the Expansion drive — never next to the code.
    OUT_ROOT's parent (e.g. /media/pathorad3090/Expansion/Yoli_Shavit_Lab) must already exist: if it doesn't, the drive is
    probably not mounted and creating folders would write onto the system disk. Returns (ok, parent)."""
    cfg = cfg or load_config()
    out_root = Path(cfg.get("OUT_ROOT") or get_paths(cfg)["job_dir"].parent)
    return out_root.parent.is_dir(), out_root.parent
