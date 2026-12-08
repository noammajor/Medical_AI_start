"""Generate notebook/IDH_pipeline.ipynb (B7). The .ipynb is the deliverable; this script is its source.

Why a generator: the notebook is long and every cell must survive a partial results/ folder. Keeping
it as plain Python makes it diffable and testable (tests/test_notebook.py checks that the committed
.ipynb matches what this script produces).

    python notebook/build_notebook.py            # (re)writes notebook/IDH_pipeline.ipynb

Edit the cells HERE, not in Jupyter - or, if you edit in Jupyter, stop using this script.
The `TODO(observe)` cells are meant to be filled in by hand in the .ipynb after you look at the
segmentation outputs; re-running this script would overwrite them.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "IDH_pipeline.ipynb"
CELLS: list = []


def md(text: str) -> None:
    CELLS.append(new_markdown_cell(textwrap.dedent(text).strip("\n")))


def code(text: str) -> None:
    CELLS.append(new_code_cell(textwrap.dedent(text).strip("\n")))


def observe(q: str, title: str, look_for: str) -> None:
    md(f"""
    ### Your observations - Q{q}: {title}

    **What to look for:** {look_for}

    > **TODO(observe):** after opening the contact sheets above (and, when unsure, the full-size
    > `thumbnails/<slide>.jpg` / `contours/<slide>.jpg` in the TRIDENT job folder), replace this line
    > with 2-4 sentences: *which slides (ids), what exactly you saw, roughly how much area, and whether
    > it matters for patching.* If you found no problem, say so and say how many slides you checked.
    """)


# =================================================================================================
# 0. Title, how to run, setup
# =================================================================================================
md("""
# IDH mutation status from H&E whole-slide images - pipeline notebook

**Task** (Sheba Medical Center CP lab, "Computational Pathology Hello World"): predict whether a
brain tumour is **IDH-mutant (IDH+)** or **IDH-wildtype (IDH-)** from its TCGA H&E whole-slide image
(WSI). Train: 100 slides (51 IDH+ / 49 IDH-); test: 25 unlabelled slides.

**Pipeline** (each box is one script; `bash scripts/run_all.sh` runs them in order and checks each one):

```
inventory -> TRIDENT seg -> seg QA -> TRIDENT coords -> patch stats -> TRIDENT feats (UNI)
          -> mean-pool + t-SNE -> logistic regression (grouped CV) [+ ABMIL] -> test predictions -> this notebook
```

**What this notebook does and does not do.** The heavy steps - TRIDENT segmentation, patching and
UNI feature extraction on a GPU, and the classifier training - ran *outside* the notebook, as shell /
Python scripts (`scripts/0*.sh`, `src/*.py`). This notebook **only loads their saved outputs** from
`results/` and the TRIDENT job folder, shows the exact commands that produced them, and explains the
results. It never re-runs TRIDENT or training, so it executes in a minute or two.

**How to read it.** For every step you get: *what we did*, *why*, *what to look at in the output*,
and *pitfalls*. Every number in the text is computed from the files when the notebook runs - nothing
is typed in by hand. If an optional step was skipped, the cell says which step produces the missing
file and how to run it, and the rest of the notebook still runs.

**Re-run it:** `bash scripts/run_all.sh --only notebook` (writes `results/notebook/IDH_pipeline.ipynb`
and `.html`), or `jupyter nbconvert --to notebook --execute notebook/IDH_pipeline.ipynb`.

Question numbers (Q2.1, Q4.1, ...) refer to the task PDF.
""")

md("""
## Setup

Finds the project folder, reads `config.env` (or the file in `$IDH_CONFIG`, which the smoke test and
the unit tests use), and builds every path from `src/common.py:get_paths()` - the same function every
pipeline script uses, so the notebook can never look in a different place than the pipeline wrote to.

A note on the `with guarded(...)` blocks below: if one figure cannot be drawn (an odd file, a missing
column), you get a one-line warning and the notebook continues, instead of losing every later
section. (The unit tests set `IDH_NB_STRICT=1`, which turns these warnings back into errors.)
""")

code(r'''
%matplotlib inline
import json
import math
import os
import re
import subprocess
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)


def find_project_root() -> Path:
    """The notebook runs with cwd = notebook/; the project root is the folder that has src/common.py."""
    cands = [Path(os.environ["IDH_PROJECT_ROOT"])] if os.environ.get("IDH_PROJECT_ROOT") else []
    here = Path.cwd().resolve()
    cands += [here, *here.parents]
    for c in cands:
        if (c / "src" / "common.py").exists():
            return c
    raise FileNotFoundError("could not find the project root (a folder containing src/common.py); "
                            "set IDH_PROJECT_ROOT")


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "src"))
from common import NEG_NAME, POS_NAME, get_paths, load_config, load_manifest  # noqa: E402

CFG = load_config()            # honours $IDH_CONFIG, else <project>/config.env
P = get_paths(CFG)
RES = P["results"]
ENC = CFG.get("ENCODER", "?")
SEED = int(CFG.get("SEED", 0) or 0)
STRICT = os.environ.get("IDH_NB_STRICT", "0") == "1"
COLORS = {"IDH+": "#D55E00", "IDH-": "#0072B2", "test": "#8C8C8C", "unlabelled": "#BBBBBB"}

# Every artifact the notebook may load; filled by the sections below (None = not available).
man = seg = flagged = per_slide = per_case = emb = tsne_df = None
cvm = cvp = folds = abm = abp = sel = pred = None

config_file = os.environ.get("IDH_CONFIG") or str(ROOT / "config.env")
SHOW = ["NAME", "DATA_DIR", "WORK_ROOT", "JOB_DIR", "RESULTS", "ENCODER", "MAG", "PATCH", "OVERLAP",
        "SEGMENTER", "GPUS", "BATCH_SIZE", "SEED", "N_FOLDS",
        "EXPECT_TRAIN", "EXPECT_POS", "EXPECT_NEG", "EXPECT_TEST"]
secret_like = re.compile(r"TOKEN|SECRET|PASSWORD|KEY", re.I)
print(f"project root : {ROOT}")
print(f"config file  : {config_file}")
print(f"strict mode  : {STRICT}")
display(pd.DataFrame([(k, CFG.get(k, "")) for k in SHOW if k in CFG and not secret_like.search(k)],
                     columns=["config key", "value"]).set_index("config key"))
print("HF_TOKEN is never stored in config.env or printed (decision D6).")
''')

code(r'''
# ---- small helpers used throughout ----------------------------------------------------------------
def missing(path, step, what=None):
    print(f"NOT AVAILABLE: {what or Path(path).name} ({path})\n"
          f"  -> produced by step `{step}`: run `bash scripts/run_all.sh --only {step}`")


def have(path, step, what=None) -> bool:
    """True if the artifact exists; otherwise print which step makes it and return False."""
    if path is not None and Path(path).exists():
        return True
    missing(path, step, what)
    return False


def load_json(path):
    return json.loads(Path(path).read_text())


def fmt(x, nd=3):
    """Pretty number; None / NaN (JSON has no NaN, so the pipeline writes null) -> 'n/a'."""
    try:
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return "n/a"
        if isinstance(x, (int, np.integer)):
            return str(int(x))
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


@contextmanager
def guarded(what):
    try:
        yield
    except Exception as e:  # noqa: BLE001
        if STRICT:
            raise
        print(f"WARNING: {what} could not be shown ({type(e).__name__}: {e}). The notebook continues.")


def show_image(path, step, width=900, what=None):
    if have(path, step, what):
        display(Image(filename=str(path), width=width))


def show_grid(items, ncols=3, size=4.2, suptitle=None):
    """items = [(image_path, title), ...] -> one matplotlib grid; missing images become a grey box."""
    from PIL import Image as PILImage
    items = list(items)
    if not items:
        return
    ncols = min(ncols, len(items))
    nrows = math.ceil(len(items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * 0.85 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (p, t) in zip(axes.flat, items):
        if p is not None and Path(p).exists():
            ax.imshow(PILImage.open(p).convert("RGB"))
        else:
            ax.text(0.5, 0.5, "image not available", ha="center", va="center", color="#555555")
        ax.set_title(t, fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    plt.tight_layout()
    plt.show()


def contour_image(slide_id):
    """TRIDENT's contour picture (thumbnail + tissue outline); fall back to the plain thumbnail."""
    for d in (P["contours_dir"], P["thumbs_dir"]):
        p = Path(d) / f"{slide_id}.jpg"
        if p.exists():
            return p
    return None


def site_of(case_id) -> str:
    """TCGA tissue source site = hospital/collection centre: 'TCGA-DU-1234' -> 'DU'."""
    parts = str(case_id).split("-")
    return parts[1] if len(parts) >= 3 and parts[0].upper() == "TCGA" else "?"


def group_of(row) -> str:
    if str(row.get("split", "")).lower() == "test":
        return "test"
    name = str(row.get("label_name", "") or "")
    return name if name in ("IDH+", "IDH-") else "unlabelled"


# ---- commands that produced each artifact -------------------------------------------------------
def fallback_cmd(step):
    c = CFG
    tri = Path(c.get("TRIDENT_SRC", "TRIDENT")) / "run_batch_of_slides.py"
    base = (f"python {tri} --wsi_dir {c.get('DATA_DIR')} --search_nested "
            f"--custom_list_of_wsis {P['wsi_list_all']} --job_dir {c.get('JOB_DIR')}")
    seg = c.get("SEGMENTER", "auto")
    seg = "hest  # (auto: hest if a GPU is visible, otsu on CPU)" if seg == "auto" else seg
    grid = f"--mag {c.get('MAG')} --patch_size {c.get('PATCH')} --overlap {c.get('OVERLAP')}"
    return {
        "inventory": "python src/inventory.py",
        "02_segment": f"{base} --task seg --gpus <GPUS> --skip_errors --segmenter {seg}",
        "02b_segment_ablation": "bash scripts/02b_segment_ablation.sh   # same as seg + --remove_penmarks, "
                                "flagged slides only, separate job dir",
        "seg_qa": "python src/seg_qa.py",
        "03_coords": f"{base} --task coords {grid} --gpus <GPUS> --skip_errors",
        "patch_stats": "python src/patch_stats.py",
        "04_features": f"{base} --task feat --patch_encoder {ENC} {grid} "
                       f"--batch_size {c.get('BATCH_SIZE', 64)} --gpus <GPUS> --skip_errors",
        "embed": "python src/aggregate_tsne.py",
        "lr": "python src/train_classifier.py",
        "abmil": "python src/train_abmil.py",
        "predict": "python src/predict_test.py",
    }.get(step, f"bash scripts/run_all.sh --only {step}")


def show_commands(*steps):
    """Print the command actually run (the last `cmd:` line in results/logs/<step>.log, written by
    scripts/_lib.sh:run_and_tee). If there is no log, print the command the script would run."""
    for step in steps:
        log = RES / "logs" / f"{step}.log"
        cmds = []
        if log.exists():
            cmds = [ln[4:].strip() for ln in log.read_text(errors="replace").splitlines()
                    if ln.startswith("cmd:")]
        if cmds:
            print(f"[{step}] as run (from {log.relative_to(RES.parent) if RES.parent in log.parents else log}):")
            print("   " + cmds[-1])
        else:
            print(f"[{step}] no log found - the script runs:")
            print("   " + fallback_cmd(step))


def log_value(step, pattern):
    """Last regex match in a step log (e.g. which segmenter `auto` resolved to)."""
    log = RES / "logs" / f"{step}.log"
    if not log.exists():
        return None
    hits = re.findall(pattern, log.read_text(errors="replace"))
    return hits[-1] if hits else None


print("helpers ready")
''')

md("""
### Gate results (did every step pass its check?)

Each pipeline step ends with a *gate* - a `checks/check_*.py` script that tests the step's outputs
against hard requirements and writes `results/checks/<node>.txt` with `PASS`/`FAIL` lines. A step
that failed its gate stops `run_all.sh`. **Look here first:** if a gate failed, the numbers in the
matching section below are not trustworthy.
""")

code(r'''
with guarded("gate summary"):
    cdir = P["checks_dir"]
    files = sorted(Path(cdir).glob("*.txt")) if Path(cdir).exists() else []
    if not files:
        missing(cdir, "collect", "gate files")
    else:
        rows = []
        for f in files:
            lines = f.read_text().splitlines()
            verdict = next((ln for ln in reversed(lines) if ln.startswith("GATE ")), "GATE ?")
            fails = [ln for ln in lines if ln.startswith("FAIL ")]
            rows.append({"node": f.stem, "verdict": verdict.split()[1] if len(verdict.split()) > 1 else "?",
                         "n_pass": sum(ln.startswith("PASS ") for ln in lines), "n_fail": len(fails),
                         "first failure": fails[0][5:120] if fails else ""})
        display(pd.DataFrame(rows).set_index("node"))
''')

# =================================================================================================
# 1. Data
# =================================================================================================
md("""
# Part 0 - The data (step `inventory`, `src/inventory.py`)

**What we did.** Walked `DATA_DIR/train` and `DATA_DIR/test`, attached the IDH label of every train
slide (label sub-folders or a label table, auto-detected - we never guess), opened every slide with
OpenSlide and recorded its size, **mpp** (microns per pixel) and objective power. Output:
`results/manifest.csv`, one row per slide.

**Why it matters.**
* **Patient != slide.** A TCGA slide id like `TCGA-DU-6407-01Z-00-DX1` starts with the *patient*
  (case) id `TCGA-DU-6407`. One patient can have several slides; they look alike, so they must stay
  on the same side of every train/validation split (see Q9.3).
* **mpp vs magnification.** "20x"/"40x" is a lens label; mpp is the measurement (~0.25 um/px is
  called 40x, ~0.5 um/px 20x). TRIDENT uses mpp to cut patches of a fixed *physical* size.
* The second field of the barcode (`DU`) is the **tissue source site** - the hospital that sent the
  tissue. It returns in Q7 and Q10 as a possible batch effect.

**What to look at:** class balance, slides per patient, any slide without mpp, and any patient that
appears in *both* train and test (that would leak information into the test set).
""")

code(r'''
show_commands("inventory")
with guarded("data overview"):
    if have(P["manifest"], "inventory"):
        man = load_manifest(P["manifest"])
        man["label_name"] = man["label_name"].fillna("").astype(str)
        man["group"] = [group_of(r) for r in man.to_dict("records")]
        man["site"] = man["case_id"].map(site_of)
        readable = man["readable"].astype(str).str.lower().isin(["true", "1", "yes"])
        print(f"{len(man)} slides in the manifest, {int(readable.sum())} readable by OpenSlide, "
              f"{man.case_id.nunique()} patients\n")
        display(pd.crosstab(man["split"], man["group"], margins=True).rename_axis(None, axis=1))

        spc = man.groupby("case_id").size()
        print("\nslides per patient (number of patients with 1, 2, ... slides):")
        display(spc.value_counts().sort_index().rename("n_patients").to_frame()
                .rename_axis("slides per patient"))

        both = sorted(set(man.loc[man.split == "train", "case_id"]) & set(man.loc[man.split == "test", "case_id"]))
        print(f"patients in BOTH train and test: {len(both)}" + (f" -> {both[:10]}" if both else " (good: no leakage across the split)"))

        print("\nmpp (microns per pixel) by split:")
        display(man.groupby("split")["mpp"].describe()[["count", "mean", "min", "max"]].round(4))
        n_no_mpp = int(man["mpp"].isna().sum())
        print(f"slides without mpp: {n_no_mpp}" + (" (seg QA falls back to 10/objective_power)" if n_no_mpp else ""))
        print("\nobjective power (scanner lens) counts:")
        display(man["objective_power"].value_counts(dropna=False).rename("n_slides").to_frame())
        exp = {k: int(CFG.get(k, -1) or -1) for k in ("EXPECT_TRAIN", "EXPECT_POS", "EXPECT_NEG", "EXPECT_TEST")}
        got = {"EXPECT_TRAIN": int((man.split == "train").sum()), "EXPECT_POS": int((man.group == "IDH+").sum()),
               "EXPECT_NEG": int((man.group == "IDH-").sum()), "EXPECT_TEST": int((man.split == "test").sum())}
        print("expected vs found:", {k: f"{got[k]}/{exp[k]}" for k in exp if exp[k] >= 0} or "(no expectations set)")
''')

code(r'''
with guarded("site table"):
    if man is not None:
        tab = pd.crosstab(man["site"], man["group"])
        tab["total"] = tab.sum(axis=1)
        print("Slides per TCGA tissue source site (hospital), largest first. A site that sent mostly one\n"
              "class is a potential shortcut: the model could learn the hospital's stain/scanner instead of IDH.")
        display(tab.sort_values("total", ascending=False).head(15))
''')

# =================================================================================================
# 2. Segmentation
# =================================================================================================
md("""
# Part 1 - Tissue segmentation (TRIDENT `--task seg`, then `src/seg_qa.py`)

**What we did.** TRIDENT read a low-resolution level of every slide and predicted a tissue mask, saved
as polygons (`contours_geojson/<slide>.geojson`) plus a picture of the outline on the thumbnail
(`contours/<slide>.jpg`). This ran **outside the notebook** (`scripts/02_segment.sh`, GPU job).
Segmenter: **HEST** (a deep segmentation model, TRIDENT's default) on a GPU, **Otsu** (a classical
brightness threshold, no learning) on CPU - `SEGMENTER=auto` picks one.

**Why it matters.** The next step only tiles patches *inside* these polygons. Background inside the
mask -> empty-glass patches that dilute the slide embedding; missed tissue -> lost signal; pen ink or
the slide label inside the mask -> patches of ink that the encoder embeds as if they were tissue.

**How we reviewed 125 slides.** `src/seg_qa.py` measures every mask (tissue area in mm^2 using mpp,
number of pieces, colours inside/outside the mask on the thumbnail) and raises *heuristic flags*.
Each flag points to one review question. **The flags only rank slides for a human to look at; the
answers to Q2.1-2.3 are your observations** (cells marked `TODO(observe)`).

| flag | question | meaning |
|---|---|---|
| `white_in_mask`, `very_high_tissue`, `high_tissue_outlier` | Q2.1 | lots of near-white glass inside the mask / unusually large mask |
| `possible_missed_tissue`, `very_low_tissue`, `low_tissue_outlier`, `no_tissue` | Q2.2 | pink/purple pixels outside the mask / unusually small mask |
| `pen_colour_in_mask`, `touches_border`, `many_tiny_fragments` | Q2.3 | blue/green/black ink inside the mask, mask reaching the slide edge/label, dust specks |

**Pitfalls.** The colour rules are coarse: pale tissue can count as "white", dark dense tissue as
"black ink", and big resections legitimately touch the border. Always look at the picture.
""")

code(r'''
show_commands("02_segment", "seg_qa")
with guarded("segmentation summary"):
    used = log_value("02_segment", r"SEGMENTER=(\S+)")
    print(f"\nsegmenter actually used: {used or 'unknown (no 02_segment.log)'}"
          f"   (config SEGMENTER={CFG.get('SEGMENTER')})")
    gdir = Path(P["geojson_dir"])
    n_geo = len(list(gdir.glob("*.geojson"))) if gdir.exists() else 0
    print(f"geojson files in {gdir}: {n_geo}")
    qa_csv = P["seg_qa_dir"] / "seg_qa.csv"
    if have(qa_csv, "seg_qa"):
        seg = pd.read_csv(qa_csv, dtype={"slide_id": str, "flags": str, "questions": str})
        seg["flags"] = seg["flags"].fillna("")
        seg["questions"] = seg["questions"].fillna("")
        print(f"\n{len(seg)} slides measured; {int((seg.n_flags > 0).sum())} have at least one flag.")
        try:
            from seg_qa import FLAG_QUESTION
        except Exception:
            FLAG_QUESTION = {}
        counts = pd.Series([f for fl in seg["flags"] for f in fl.split(";") if f]).value_counts()
        if len(counts):
            display(pd.DataFrame({"n_slides": counts,
                                  "question": [FLAG_QUESTION.get(k, "-") for k in counts.index]}))
        else:
            print("no flags raised (still skim the contact sheets - the heuristics are conservative)")
        print("\ntissue area (mm^2) by group:")
        display(seg.groupby("group")["tissue_area_mm2"].describe()[["count", "mean", "50%", "min", "max"]].round(2))
        fl_csv = P["seg_qa_dir"] / "flagged_slides.csv"
        if fl_csv.exists():
            flagged = pd.read_csv(fl_csv, dtype={"slide_id": str, "questions": str})
''')

md("""
### Contact sheets

Grids of contour images, **flagged slides first** (red caption = at least one flag). Green line =
TRIDENT's tissue outline. Only the first two sheets are shown here; the rest are listed - open them
from `results/seg_qa/`.
""")

code(r'''
with guarded("contact sheets"):
    sheets = sorted(Path(P["seg_qa_dir"]).glob("contact_sheet_*.jpg")) if Path(P["seg_qa_dir"]).exists() else []
    if not sheets:
        missing(P["seg_qa_dir"] / "contact_sheet_01.jpg", "seg_qa", "contact sheets")
    for s in sheets[:2]:
        print(s.name)
        display(Image(filename=str(s), width=1000))
    if len(sheets) > 2:
        print("more sheets:", ", ".join(s.name for s in sheets[2:]))
''')

code(r'''
Q_METRICS = {"2.1": ["tissue_fraction", "white_frac_in_mask", "tissue_fraction_robust_z"],
             "2.2": ["tissue_fraction", "missed_tissue_ratio", "n_polygons"],
             "2.3": ["pen_frac_in_mask", "n_tiny_polygons", "touches_border"]}


def review_question(q, n_show=3):
    """Slides whose flags point to question q, with the measurements behind the flags."""
    if seg is None:
        missing(P["seg_qa_dir"] / "seg_qa.csv", "seg_qa")
        return
    hit = seg["questions"].astype(str).str.split(";").apply(lambda l: q in l)
    sub = seg[hit].sort_values("n_flags", ascending=False)
    print(f"{len(sub)} of {len(seg)} slides carry a flag that points to Q{q}.")
    if sub.empty:
        print("None flagged. Still skim a few contact sheets: the rules are conservative and miss things.")
        return
    cols = [c for c in ["slide_id", "group", "tissue_area_mm2", *Q_METRICS[q], "flags"] if c in sub.columns]
    display(sub[cols].head(15).round(3))
    import textwrap
    caption = lambda s, f: s[:30] + "\n" + "\n".join(textwrap.wrap(f.replace(";", ", "), 48)[:3])
    show_grid([(contour_image(s), caption(s, f)) for s, f in zip(sub["slide_id"].head(n_show), sub["flags"].head(n_show))],
              ncols=n_show, suptitle=f"Top flagged slides for Q{q} (contour images)")
''')

md("""
## Q2.1 - Is background detected as tissue? (false positives)

**What a false positive looks like:** the green outline encloses empty glass, air bubbles, the dark
slide edge, coverslip edges, or the paper label. In the numbers: a high fraction of near-white pixels
inside the mask (`white_frac_in_mask`), or a tissue fraction far above the other slides.

**Why it matters:** each false-positive region becomes patches of glass. With mean pooling (Q7) those
patches pull every slide's embedding towards the same "background" vector, shrinking the
differences between slides. It is usually mild for HEST (trained to reject background) and worse for
Otsu on slides with uneven illumination.

The table below lists the slides the heuristics ranked for this question.
""")
code(r'''
with guarded("Q2.1 review"):
    review_question("2.1")
''')
observe("2.1", "background detected as tissue",
        "glass, bubbles, slide edges or label regions *inside* the green outline. Note the slide ids, "
        "whether it is a thin rim or a large area, and whether it is the same kind of error on many "
        "slides (systematic) or one odd slide.")

md("""
## Q2.2 - Is tissue missed? (false negatives)

**What a false negative looks like:** pink/purple tissue *outside* the outline - typically pale or
faintly stained tissue, thin fragments, small separate pieces, or tissue at the slide edge. In the
numbers: `missed_tissue_ratio` (H&E-coloured pixels outside the mask relative to the mask), or a
slide with unusually little tissue.

**Why it matters:** missed tissue is lost evidence. In MIL the slide label is carried by *some*
patches - if the informative region is a small fragment that was not segmented, no classifier can
recover it.
""")
code(r'''
with guarded("Q2.2 review"):
    review_question("2.2")
''')
observe("2.2", "tissue not detected",
        "pale/faint tissue, small fragments or tissue at the edge left *outside* the outline. Compare "
        "the contour image with the plain thumbnail. Note ids and how much tissue (a sliver vs a whole "
        "fragment).")

md("""
## Q2.3 - Are artifacts detected as tissue? (pen marks, slide-company signature, debris)

**What it looks like:**
* **Pen marks** - pathologists circle regions with blue/green/black marker; the ink is dark and
  saturated, so a segmenter can take it for tissue (`pen_colour_in_mask`).
* **Slide-company / scanner signature** - text or a logo printed on the slide or the label end (the
  task mentions one reading like *"snowcat"*). It sits near the slide edge, so a mask that reaches the
  border is suspicious (`touches_border`).
* **Debris and dust** - many tiny separate polygons (`many_tiny_fragments`).

**Why it matters:** ink and logos get patched and embedded like tissue. Worse, ink is *not random*:
pathologists mark slides for a reason, and marking habits differ by hospital - an easy shortcut that
correlates with site (and possibly label) instead of biology.

**The fix we can measure:** TRIDENT's `--remove_penmarks` (an extra GrandQC model that removes only
the pen-mark class). The optional ablation re-segments only the flagged slides with this one flag
changed, into a separate folder, and compares tissue area (next cell).
""")
code(r'''
with guarded("Q2.3 review"):
    review_question("2.3")
''')
observe("2.3", "artifacts detected as tissue",
        "blue/green/black ink inside the outline, the label or a printed logo/text (e.g. 'snowcat') "
        "enclosed as tissue, bubbles or dust specks counted as tissue fragments. Note ids and the type "
        "of artifact; say whether the pen-mark ablation below fixed them.")

code(r'''
with guarded("pen-mark ablation"):
    abl = RES / "seg_qa_penmarks" / "area_before_after.csv"
    if abl.exists():
        a = pd.read_csv(abl, dtype={"slide_id": str})
        print("Optional ablation: same segmenter + --remove_penmarks, flagged slides only "
              "(ratio = area_after / area_before; <1 = something was removed, ~0 = the slide was erased).")
        display(a.round(3))
        if "ratio" in a.columns and len(a):
            r = pd.to_numeric(a["ratio"], errors="coerce")
            print(f"median ratio {fmt(r.median())}; slides with >5% area removed: {int((r < 0.95).sum())}; "
                  f"slides nearly erased (<10% kept): {int((r < 0.1).sum())}")
        show_commands("02b_segment_ablation")
    else:
        print("The pen-mark ablation was not run (it is optional and needs a GPU).\n"
              f"  -> missing {abl}\n"
              "  -> run it with: bash scripts/run_all.sh --only ablation --ablation\n"
              "     (re-segments only the slides in results/seg_qa/flagged_slides.csv with --remove_penmarks\n"
              "      into a separate job dir; the main segmentation is not changed)")
''')

md("""
## Q3 - Other segmentation analysis

**Tissue area by label.** If IDH+ and IDH- slides differ systematically in how much tissue they
contain (for example biopsies vs. resections, or different hospitals), then *amount of tissue* - and
therefore number of patches - is a variable the classifier could exploit without looking at
morphology. We check it here and again with patch counts in Q5. We also look at how fragmented the
masks are and where mpp came from.
""")
code(r'''
with guarded("tissue area by label"):
    show_image(P["seg_qa_dir"] / "tissue_area_by_label.png", "seg_qa", width=560)
    if seg is not None:
        pos = seg.loc[seg.group == "IDH+", "tissue_area_mm2"].dropna()
        neg = seg.loc[seg.group == "IDH-", "tissue_area_mm2"].dropna()
        if len(pos) and len(neg):
            from scipy.stats import mannwhitneyu
            u, p = mannwhitneyu(pos, neg, alternative="two-sided")
            print(f"median tissue area IDH+ {pos.median():.1f} mm^2 vs IDH- {neg.median():.1f} mm^2; "
                  f"Mann-Whitney p = {p:.3g}")
            print("  (slides of one patient are not independent, so treat p as indicative; a small p means\n"
                  "   tissue amount differs by label = a possible shortcut to keep an eye on)")
        print("\nmask fragmentation (number of polygons per slide):")
        display(seg["n_polygons"].describe().round(1).to_frame().T)
        print("mpp source:", seg["mpp_source"].value_counts().to_dict())
''')

# =================================================================================================
# 3. Patches
# =================================================================================================
md("""
# Part 2 - Patch extraction (TRIDENT `--task coords`, then `src/patch_stats.py`)

**What we did.** TRIDENT tiled each tissue mask into a grid of square patches and saved only the
**top-left corner** of each patch, in level-0 pixels (`patches/<slide>_patches.h5`, dataset `coords`).
Pixels are read again from the slide in the feature step. This ran outside the notebook
(`scripts/03_coords.sh`).
""")

md("""
## Q4.1 - Patch size and magnification, and why

**We used 256 x 256 px patches at 20x magnification, no overlap** (`PATCH=256`, `MAG=20`,
`OVERLAP=0` in `config.env`).

* **Field of view.** 20x is about **0.5 um per pixel**, so a 256 px patch covers about
  **128 x 128 um** of tissue: a few dozen cells - enough to see nuclear size, shape and chromatin,
  and the local arrangement (a small vessel, a cluster of cells, a fragment of a gland-like
  structure), but not the whole tumour architecture.
* **Matched to the encoder - the main reason.** The patch encoder UNI (Q6.1) was pretrained on
  256 px tiles at 20x. A foundation model gives its best features on inputs that look like its
  training data; a different size or magnification changes the field of view and the scale of every
  structure, so the features drift. In TRIDENT the encoder effectively *locks* size + magnification.
* **Why not 40x?** 4x more patches per slide (4x more GPU time and disk), each covering only
  ~64 um - less context per patch - and not what UNI was trained on. The extra nuclear detail is
  rarely needed for a slide-level label.
* **Why not 5x/10x?** Each patch would cover 256-512 um: more architecture (e.g. necrosis,
  microvascular proliferation - hallmarks of glioblastoma, which is IDH-wildtype by definition in the
  WHO 2021 classification) but the cell-level detail is lost, and again it is off-distribution for UNI.
  (A multi-scale model that combines both is a reasonable next step.)
* **Overlap 0.** Every piece of tissue is seen once: no duplicated patches inflating bag sizes or
  correlated neighbours, and half the compute of 50% overlap. Overlap mostly helps dense pixel-level
  tasks (segmentation), not slide-level classification.
* **How TRIDENT does 20x on a 40x scan.** It reads 512 x 512 level-0 pixels and resizes to 256
  (`patch_size_level0` in the h5). The coordinates are always level-0 pixels.

The cell below checks the field of view **from the data** (patch size at level 0 x the slide's mpp).
""")
code(r'''
show_commands("03_coords", "patch_stats")
with guarded("field of view"):
    print(f"\nconfig: PATCH={CFG.get('PATCH')} px at MAG={CFG.get('MAG')}x, OVERLAP={CFG.get('OVERLAP')} px")
    nominal = float(CFG.get("PATCH", 256)) * 10.0 / float(CFG.get("MAG", 20))   # 10/mag ~ um per px
    print(f"nominal field of view: {CFG.get('PATCH')} px x ~{10.0 / float(CFG.get('MAG', 20)):.2f} um/px = ~{nominal:.0f} um")
    ps_csv = P["patch_stats_dir"] / "patch_counts_per_slide.csv"
    if have(ps_csv, "patch_stats") and man is not None:
        per_slide = pd.read_csv(ps_csv, dtype={"slide_id": str, "case_id": str, "label_name": str})
        per_slide["label_name"] = per_slide["label_name"].fillna("")
        per_slide["group"] = [group_of(r) for r in per_slide.to_dict("records")]
        m = per_slide.merge(man[["slide_id", "mpp"]], on="slide_id", how="left")
        m["fov_um"] = m["patch_size_level0"] * m["mpp"]
        print("\nmeasured field of view per slide (patch_size_level0 x mpp), in um:")
        display(m["fov_um"].describe()[["count", "mean", "min", "max"]].round(1).to_frame().T)
        print("level-0 magnification of the scans:", m["level0_magnification"].value_counts(dropna=False).to_dict())
''')

md("""
## Q4.2 - Example output patches

Random patches from a few IDH+ and IDH- slides (4x4 grid each), read exactly as the encoder reads them,
plus the two slides with the **fewest** patches (often the ones with segmentation problems).

**What to look at:** are the patches tissue (not glass, ink or blur)? Is the staining similar
between slides? Do the fewest-patch slides look like real small biopsies or like segmentation
failures? (Example grids need OpenSlide and the slide files; if they could not be made, the reason
is printed.) TRIDENT also draws the patch grid on each thumbnail (`visualization/`); two are shown last.
""")
code(r'''
with guarded("example patches"):
    st_path = P["patch_stats_dir"] / "patch_examples_status.json"
    if have(st_path, "patch_stats", "patch example status"):
        st = load_json(st_path)
        grids = [P["patch_stats_dir"] / g for g in st.get("grids", [])]
        if grids:
            for g in grids[:5]:
                print(g.name)
                display(Image(filename=str(g), width=640))
        else:
            print("No example patch grids were produced. Reasons recorded by patch_stats.py:")
            for s in st.get("skipped", [])[:8]:
                print("  -", s)
    vis = Path(P["coords_dir"]) / "visualization"
    vis_imgs = sorted(vis.glob("*.jpg"))[:2] if vis.exists() else []
    if vis_imgs:
        show_grid([(v, v.stem[:30]) for v in vis_imgs], ncols=2, size=6,
                  suptitle="TRIDENT patch grid drawn on the thumbnail")
    else:
        print(f"(no TRIDENT visualization images in {vis})")
''')

md("""
## Q4.3.1 - Number of patches per WSI and per case

Each slide becomes a **bag** of patches (multiple-instance learning, MIL). Bag size matters: a
50-patch bag gives a noisy average; a 50,000-patch bag is mostly "ordinary" tissue that can dilute a
small informative region; and a patient with three large slides weighs three times as much in a
slide-level model. Counting per **case** (patient) matters because patients - not slides - are the
independent units.
""")
code(r'''
with guarded("patch counts"):
    pc_csv = P["patch_stats_dir"] / "patch_counts_per_case.csv"
    if per_slide is None:
        ps_csv = P["patch_stats_dir"] / "patch_counts_per_slide.csv"
        if have(ps_csv, "patch_stats"):
            per_slide = pd.read_csv(ps_csv, dtype={"slide_id": str, "case_id": str, "label_name": str})
            per_slide["label_name"] = per_slide["label_name"].fillna("")
            per_slide["group"] = [group_of(r) for r in per_slide.to_dict("records")]
    if per_slide is not None:
        print(f"PER SLIDE: {len(per_slide)} slides, {int(per_slide.n_patches.sum()):,} patches in total")
        display(per_slide.groupby("group")["n_patches"].describe()[["count", "mean", "50%", "min", "max"]].round(0))
        cols = ["slide_id", "group", "n_patches", "tissue_area_mm2", "patches_per_mm2"]
        print("fewest patches:")
        display(per_slide.nsmallest(5, "n_patches")[cols].round(2))
        print("most patches:")
        display(per_slide.nlargest(5, "n_patches")[cols].round(2))
    if have(pc_csv, "patch_stats"):
        per_case = pd.read_csv(pc_csv, dtype={"case_id": str})
        print(f"PER CASE (patient): {len(per_case)} cases")
        display(per_case.groupby("n_slides")["n_patches"].describe()[["count", "mean", "min", "max"]].round(0))
        print("cases with the most patches:")
        display(per_case.nlargest(5, "n_patches"))
        if per_slide is not None:
            same = int(per_slide.n_patches.sum()) == int(per_case.n_patches.sum())
            print(f"per-slide total == per-case total: {same}")
    show_image(P["patch_stats_dir"] / "patch_count_hist.png", "patch_stats", width=600)
''')

md("""
## Q5 - Other patch analysis

1. **Does bag size differ by label?** (Mann-Whitney U, from `label_vs_count.json`.) If yes, the
   number of patches alone could predict IDH status - a shortcut. Q9.2 reports a classifier that
   uses *only* log(#patches) to quantify this.
2. **Patches per mm^2 of segmented tissue.** With 128 um patches a fully tiled mm^2 holds about
   1e6 / 128^2 = ~61 patches. Values far below suggest TRIDENT dropped many partially-covered
   patches (thin/fragmented tissue); far above suggest an mpp problem.
3. **Imbalance.** What share of all patches comes from the largest 10% of slides.
""")
code(r'''
with guarded("other patch analysis"):
    lvc = P["patch_stats_dir"] / "label_vs_count.json"
    if have(lvc, "patch_stats"):
        j = load_json(lvc)
        print(f"median patches IDH+ {fmt(j.get('median_pos'), 0)} vs IDH- {fmt(j.get('median_neg'), 0)} "
              f"(n = {j.get('n_pos')} / {j.get('n_neg')}); Mann-Whitney p = {fmt(j.get('p_value'), 4)}")
        print("  note:", j.get("note"))
    if per_slide is not None and len(per_slide):
        fov_mm = float(CFG.get("PATCH", 256)) * 10.0 / float(CFG.get("MAG", 20)) / 1000.0
        print(f"\nexpected patches per mm^2 if fully tiled: {1 / fov_mm ** 2:.0f}")
        if per_slide["patches_per_mm2"].notna().any():
            display(per_slide["patches_per_mm2"].describe()[["count", "mean", "50%", "min", "max"]].round(1).to_frame().T)
        s = per_slide["n_patches"].sort_values(ascending=False)
        top = max(1, int(round(0.1 * len(s))))
        print(f"the largest {top} slides (10%) hold {100 * s.iloc[:top].sum() / max(s.sum(), 1):.0f}% of all patches")
        if per_slide["tissue_area_mm2"].notna().any():
            fig, ax = plt.subplots(figsize=(5.5, 4))
            for g, c in COLORS.items():
                d = per_slide[per_slide.group == g]
                if len(d):
                    ax.scatter(d.tissue_area_mm2, d.n_patches, s=22, color=c, alpha=0.8, label=f"{g} (n={len(d)})",
                               edgecolors="white", linewidths=0.6)
            ax.set_xlabel("segmented tissue area (mm$^2$)")
            ax.set_ylabel("patches per slide")
            ax.set_title("Patches vs tissue area: points should lie on one line", fontsize=10)
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, fontsize=8)
            plt.tight_layout()
            plt.show()
''')

# =================================================================================================
# 4. Embeddings
# =================================================================================================
md("""
# Part 3 - Patch embeddings (TRIDENT `--task feat`) and slide embeddings

**What we did.** Every patch was passed through a pathology **foundation model** (the patch encoder),
giving one vector per patch: `features_<ENC>/<slide>.h5`, shape (n_patches, d). This ran on a GPU
outside the notebook (`scripts/04_features.sh`). Then `src/aggregate_tsne.py` averaged the patch
vectors of each slide (**mean pooling**) into one slide vector -> `results/slide_embeddings_<ENC>.npz`.
""")

md("""
## Q6.1 - Which foundation model, and why

**UNI (`uni_v1`, Mahmood Lab; Chen et al., *Nature Medicine* 2024).**

* **What it is:** a ViT-Large/16 vision transformer trained by **self-supervised learning** (DINOv2:
  the model learns to give consistent features to different crops/augmentations of the same image -
  no labels needed) on **Mass-100K**: more than 100 million patches from over 100,000 H&E
  whole-slide images covering about 20 major tissue types, brain included. Output: a **1024-d**
  vector per patch.
* **Why it fits this task:**
  - pathology-specific: it has seen far more H&E morphology than any model we could train on 100
    slides, so a simple classifier on top only has to learn the IDH-related direction;
  - strong results on public benchmarks, including brain-tumour subtyping (EBRAINS), in the UNI paper;
  - according to the UNI paper, its pretraining data deliberately left out public collections such as
    TCGA - so our TCGA test slides were not part of its pretraining;
  - it works at exactly the patch size we use (256 px at 20x), and it is a first-class encoder in
    TRIDENT (`--patch_encoder uni_v1`);
  - it is widely used, so our numbers are comparable with the literature.
* **Alternatives considered:**
  - **CONCH v1.5** - vision-language model (trained with captions), 512 px at 20x, 768-d. Strong,
    and allows text prompts; we keep it as the documented fallback (D1) if UNI access fails.
  - **Virchow2** (Paige) - bigger ViT-H trained on ~3M slides, 2560-d; heavier, and with 100 slides
    a bigger feature vector is not obviously better.
  - **UNI2-h / Prov-GigaPath** - newer/larger; more compute for an unclear gain at n = 100.
  - **ResNet50 pretrained on ImageNet** - the classic baseline (TRIDENT `resnet50`, used in our local
    smoke test because it is not gated). Natural-image features transfer poorly to H&E; expected to
    be clearly worse.
* **Access:** UNI is a **gated** model on HuggingFace: the account must be approved, and the token is
  passed only through the `HF_TOKEN` environment variable (from the git-ignored `secrets.env`), never
  written into code, config or this notebook.

**Pitfall:** changing the encoder changes the patch size/magnification it expects; the config keeps
`ENCODER`, `MAG` and `PATCH` together for that reason.
""")
code(r'''
show_commands("04_features", "embed")
with guarded("embeddings"):
    if have(P["embeddings"], "embed", "slide embeddings"):
        z = np.load(P["embeddings"], allow_pickle=False)
        emb = {k: z[k] for k in z.files}
        n, d = emb["X"].shape
        print(f"\nencoder: {ENC} | {n} slides x {d} dimensions | "
              f"train {int((emb['split'] == 'train').sum())}, test {int((emb['split'] == 'test').sum())}")
        print(f"patches per slide: median {int(np.median(emb['n_patches']))}, "
              f"min {int(emb['n_patches'].min())}, max {int(emb['n_patches'].max())}")
        exc = list(emb.get("excluded", []))
        print(f"slides excluded (no usable features): {len(exc)}" + (f" -> {exc[:5]}" if exc else ""))
        print(f"any NaN/Inf in slide vectors: {not np.isfinite(emb['X']).all()}")
        if ENC == "uni_v1" and d != 1024:
            print(f"WARNING: uni_v1 should give 1024-d features, found d={d}")
''')

md("""
## Q7 - t-SNE of slide-level embeddings (one point per WSI, coloured by label)

**How the picture was made** (`src/aggregate_tsne.py`): slide vector = mean of its patch vectors ->
standardise each dimension -> PCA to 50 dimensions (removes noise directions, makes t-SNE more stable)
-> t-SNE to 2-D. Train slides are coloured IDH+ / IDH-; test slides are grey hollow circles. Next to
it, the first two PCA components (linear) as a sanity check.

**How to read it - and how not to:**
* t-SNE is **unsupervised** - it never sees the labels; we colour afterwards. Including the test
  slides is therefore not leakage.
* t-SNE preserves **local neighbourhoods only**. Cluster sizes and distances *between* clusters mean
  nothing, and the layout changes with perplexity and seed. Use it as a qualitative look ("do IDH+
  slides tend to sit near each other?"), never as evidence.
* Groupings can come from things other than biology: hospital (tissue source site), stain batch,
  scanner, bag size. We check the site below.

Because a picture can fool us, the second cell **measures** label structure in the 50-D space
directly: for each train slide, do its 5 nearest neighbours (excluding slides of the same patient)
share its label more often than chance? We compare with the same statistic for the hospital (site).
""")
code(r'''
with guarded("t-SNE figure"):
    show_image(P["tsne_png"], "embed", width=1000, what="t-SNE figure")
    tcsv = Path(P["tsne_png"]).with_name(Path(P["tsne_png"]).stem + "_coords.csv")
    if tcsv.exists():
        tsne_df = pd.read_csv(tcsv, dtype={"slide_id": str, "case_id": str, "site": str})
        if "site" not in tsne_df.columns:
            tsne_df["site"] = tsne_df["case_id"].map(site_of)
        tsne_df["site"] = tsne_df["site"].fillna("?")
        if tsne_df["tsne_1"].notna().any():
            top = tsne_df["site"].value_counts().index[:7].tolist()
            site_cols = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
            for ax, (xc, yc, title) in zip(axes, [("tsne_1", "tsne_2", "t-SNE"), ("pca_1", "pca_2", "PCA")]):
                other = ~tsne_df["site"].isin(top)
                if other.any():
                    ax.scatter(tsne_df.loc[other, xc], tsne_df.loc[other, yc], s=24, color="#BBBBBB", label="other sites")
                for s, c in zip(top, site_cols):
                    d = tsne_df[tsne_df.site == s]
                    ax.scatter(d[xc], d[yc], s=34, color=c, edgecolors="white", linewidths=0.6,
                               label=f"site {s} (n={len(d)})")
                ax.set_title(f"{title}, coloured by TCGA tissue source site (batch-effect check)", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
            axes[1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
            plt.tight_layout()
            plt.show()
            print("If points group by SITE more clearly than by LABEL, the embedding carries a hospital/stain\n"
                  "signature; a classifier could use it as a shortcut when site and label are correlated (see Q10).")
    else:
        missing(tcsv, "embed", "t-SNE coordinates")
''')

code(r'''
def knn_agreement(Z, y, groups, k=5):
    """Mean fraction of each point's k nearest neighbours that share its value of y,
    ignoring neighbours from the same patient (they would trivially look alike)."""
    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(Z)
    D[groups[:, None] == groups[None, :]] = np.inf        # also removes the diagonal
    k = min(k, max(1, len(y) - 2))
    nn = np.argsort(D, axis=1)[:, :k]
    return float((y[nn] == y[:, None]).mean())


with guarded("embedding-space label structure"):
    if emb is not None:
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler
        tr = (emb["split"] == "train") & np.isin(emb["label"], [0, 1])
        y, cases = emb["label"][tr].astype(int), emb["case_id"][tr].astype(str)
        sites = np.array([site_of(c) for c in cases])
        if tr.sum() >= 8 and len(np.unique(y)) == 2:
            Xs = StandardScaler().fit_transform(emb["X"][tr].astype(np.float64))
            Z = PCA(n_components=min(50, Xs.shape[0] - 1, Xs.shape[1]), random_state=SEED).fit_transform(Xs)
            rng = np.random.default_rng(SEED)
            rows = []
            for name, v in [("IDH label", y), ("tissue source site", sites)]:
                obs = knn_agreement(Z, v, cases)
                null = np.array([knn_agreement(Z, rng.permutation(v), cases) for _ in range(200)])
                p = (1 + int((null >= obs).sum())) / (len(null) + 1)
                rows.append({"grouping": name, "n groups": len(np.unique(v)), "kNN agreement": round(obs, 3),
                             "chance (shuffled)": round(float(null.mean()), 3), "p (perm.)": round(p, 3)})
            display(pd.DataFrame(rows).set_index("grouping"))
            sil = silhouette_score(Z, y)
            lab_row, site_row = rows
            display(Markdown(
                f"**Reading.** Among the 5 nearest neighbours of a train slide (other patients only), "
                f"{100 * lab_row['kNN agreement']:.0f}% share its IDH label, versus "
                f"{100 * lab_row['chance (shuffled)']:.0f}% expected by chance (permutation p = {lab_row['p (perm.)']}). "
                f"For the hospital it is {100 * site_row['kNN agreement']:.0f}% vs {100 * site_row['chance (shuffled)']:.0f}% by chance. "
                f"Silhouette of the IDH labels in PCA space: {sil:.3f} (1 = perfectly separated clusters, "
                f"0 = overlapping, < 0 = mixed). "
                + (f"Label structure is above chance: neighbours in {ENC} feature space tend to share IDH status. "
                   if lab_row["p (perm.)"] < 0.05 else
                   "Label structure is not clearly above chance in the unsupervised geometry - "
                   "a supervised linear model can still find a predictive direction (Q9). ")
                + ("The site signal is also above chance - a batch effect exists and is worth controlling (Q9.3, Q10)."
                   if site_row["p (perm.)"] < 0.05 else "")))
            print("Caveats: unsupervised geometry is dominated by the biggest sources of variation, which need not be\n"
                  "IDH; k=5 and PCA-50 are arbitrary choices; with ~100 slides these numbers are noisy.")
        else:
            print("too few labelled train slides for this analysis")
''')

# =================================================================================================
# 5. Classification
# =================================================================================================
md("""
# Part 4 - Classification

## Q8 - The classifier we built

**Input:** the 100 labelled train slide vectors (mean-pooled UNI features, 1024-d). **Output:** a
probability that the slide is IDH-mutant (IDH+). Steps (`src/train_classifier.py`):

1. **Patient-grouped folds.** The train slides are split into 5 folds so that all slides of one
   patient are in the same fold, keeping the IDH+/IDH- ratio similar per fold
   (`common.make_grouped_folds`, `StratifiedGroupKFold`). Saved to `results/model/folds.csv` and
   reused by ABMIL, so both models are compared on identical splits.
2. **Nested cross-validation.** For each outer fold, the regularisation strength C is chosen by an
   *inner* grouped CV on the other 4 folds only; then the held-out fold is predicted. Every train
   slide gets exactly one **out-of-fold** probability from a model that never saw it - not even to
   pick C. These are the honest numbers.
3. **Final model.** C chosen by grouped CV on all 100 slides, refit on all 100 -> `model.joblib`.
4. **Test set touched once.** The final model predicts the 25 test slides (Q11). Nothing was tuned on them.

The optional **ABMIL** model (attention MIL on the patch features, see the ABMIL section) was trained on
the same folds; `src/predict_test.py` keeps whichever model has the higher **cross-validated** AUC.
""")
code(r'''
show_commands("lr", "abmil", "predict")
with guarded("folds"):
    fpath = P["model_dir"] / "folds.csv"
    if have(fpath, "lr", "CV folds"):
        folds = pd.read_csv(fpath, dtype={"slide_id": str, "case_id": str})
        t = folds.groupby("fold").agg(slides=("slide_id", "size"), patients=("case_id", "nunique"),
                                      IDH_pos=("label", "sum"))
        t["IDH_neg"] = t["slides"] - t["IDH_pos"]
        display(t)
        span = int((folds.groupby("case_id")["fold"].nunique() > 1).sum())
        print(f"patients appearing in more than one fold: {span} (must be 0)")
''')

md("""
## Q9.1 - Which classifier, and why

**L2-regularised logistic regression on standardised, mean-pooled slide embeddings, with C chosen
by nested patient-grouped cross-validation.**

* **n << d.** We have 100 labelled slides and 1024 features. With more dimensions than samples a
  hyperplane can separate almost *any* labelling of the training set - even random labels - so a
  flexible model (deep MLP, RBF-SVM, gradient-boosted trees) would mostly memorise.
* **Linear.** The foundation model already did the hard non-linear work; a *linear probe* on frozen
  features is also how these encoders are benchmarked, so results are comparable.
* **L2 penalty (ridge).** Shrinks all weights towards 0 and spreads weight across correlated
  dimensions, which limits memorisation; smaller C = stronger penalty. C is picked from
  1e-4 ... 10 by inner CV; ties go to the smallest C (simplest model).
* **Standardisation inside the pipeline.** The penalty treats all weights alike, so features need a
  common scale; the scaler is fit on training folds only (no leakage of validation statistics).
* **Practical:** fast, deterministic, gives probabilities (needed for AUC and for the CSV), easy to explain.
  Classes are balanced (51/49), so no class weights.
* **Alternatives:** a linear SVM would behave similarly; kNN and random forests are weaker with
  1024 noisy dimensions and 100 points; **ABMIL** (attention MIL) is the principled upgrade of mean
  pooling and is compared below.
""")
code(r'''
with guarded("chosen C"):
    mj = P["model_dir"] / "cv_metrics.json"
    if have(mj, "lr", "logistic-regression metrics"):
        cvm = load_json(mj)
        ch = cvm.get("chosen_C", {})
        print(f"model: {cvm.get('model')} | encoder: {cvm.get('encoder')} | seed: {cvm.get('seed')} | "
              f"{cvm.get('n_folds')} outer folds | {cvm.get('n_train')} slides from {cvm.get('n_train_patients')} patients")
        print(f"C grid: {cvm.get('c_grid')}")
        pf = pd.DataFrame([{"outer fold": r["fold"], "C chosen by inner CV": r["C"]} for r in ch.get("per_fold", [])])
        if len(pf):
            display(pf.set_index("outer fold"))
        print(f"final model C = {ch.get('final')} (grouped CV on all train slides)")
        inner = ch.get("final_inner_auc") or {}
        if inner:
            print("grouped-CV AUC for each C (all train):", {k: fmt(v) for k, v in inner.items()})
            print("  -> if C varies a lot between folds, or the AUC curve is flat, the choice of C matters little.")
''')

md("""
## Q9.2 - Metrics and assessment

All headline numbers are **pooled out-of-fold** predictions from the nested, patient-grouped CV:
each of the 100 slides is scored by a model that never saw it. We report:

* **AUC** (area under the ROC curve): the probability that a random IDH+ slide gets a higher score than
  a random IDH- slide. Threshold-free; 0.5 = chance, 1 = perfect ranking. With a **95% bootstrap CI**
  because 100 slides is few.
* **Balanced accuracy, F1, sensitivity (recall for IDH+), specificity** at threshold 0.5.
* **Reference points:** a *majority-class* baseline (AUC 0.5 by construction), a *patch-count-only*
  model (logistic regression on log #patches - does bag size alone predict IDH?), and a
  **permutation test** (labels shuffled between patients, same CV repeated; p = how often a model
  trained on *meaningless* labels scores as well as ours).
* **Resubstitution** (final model scored on its own training slides) - shown only to illustrate Q9.3.
""")
code(r'''
def metric_row(name, m):
    if not m:
        return None
    ci = m.get("auc_ci95") or [None, None]
    return {"estimate": name, "AUC": fmt(m.get("auc")), "AUC 95% CI": f"[{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]",
            "bal. acc": fmt(m.get("balanced_accuracy")), "F1": fmt(m.get("f1")),
            "sensitivity": fmt(m.get("sensitivity")), "specificity": fmt(m.get("specificity")),
            "accuracy": fmt(m.get("accuracy")), "n": m.get("n")}


with guarded("metrics table"):
    amj = P["abmil_dir"] / "cv_metrics.json"
    abm = load_json(amj) if amj.exists() else None
    if cvm is not None:
        rows = [metric_row("LogReg - grouped nested CV (honest)", cvm.get("cv")),
                metric_row("LogReg - resubstitution (train on train)", cvm.get("train_resubstitution")),
                metric_row("Majority-class baseline", cvm.get("baseline_majority")),
                metric_row("Patch-count-only model (CV)", cvm.get("patch_count_only"))]
        if abm is not None:
            rows += [metric_row("ABMIL - grouped CV (honest)", abm.get("cv")),
                     metric_row("ABMIL - resubstitution", abm.get("train_resubstitution"))]
        display(pd.DataFrame([r for r in rows if r]).set_index("estimate"))
        if abm is None:
            print(f"ABMIL row missing: {amj} not found -> optional step `abmil` "
                  "(bash scripts/run_all.sh --only abmil), then re-run `predict`.")
''')

code(r'''
with guarded("confusion matrix, folds and permutation test"):
    if cvm is not None:
        cv = cvm.get("cv", {})
        c = cv.get("confusion", {})
        if c:
            print("Out-of-fold confusion matrix (threshold 0.5):")
            display(pd.DataFrame([[c.get("tn"), c.get("fp")], [c.get("fn"), c.get("tp")]],
                                 index=[f"true {NEG_NAME}", f"true {POS_NAME}"],
                                 columns=[f"pred {NEG_NAME}", f"pred {POS_NAME}"]))
        pf = pd.DataFrame(cvm.get("per_fold", []))
        if len(pf):
            print(f"Per outer fold (each ~{int(pf['n'].median())} slides - expect large swings between folds):")
            display(pf.set_index("fold").round(3))
        perm = cvm.get("permutation_test", {}) or {}
        print(f"Permutation test ({perm.get('n_perm')} label shuffles at the {perm.get('permuted_at')} level, C={perm.get('C')}):\n"
              f"  observed AUC {fmt(perm.get('observed_auc'))} | null AUC mean {fmt(perm.get('null_auc_mean'))} "
              f"+/- {fmt(perm.get('null_auc_std'))}, 95th pct {fmt(perm.get('null_auc_q95'))} | p = {fmt(perm.get('p_value'), 4)}")
        show_grid([(P["model_dir"] / "roc_cv.png", "ROC - out-of-fold"),
                   (P["model_dir"] / "confusion_cv.png", "Confusion - out-of-fold")], ncols=2, size=5.5)
''')

code(r'''
with guarded("assessment text"):
    if cvm is not None:
        cv, rs = cvm.get("cv", {}), cvm.get("train_resubstitution", {})
        perm, pc = cvm.get("permutation_test", {}) or {}, cvm.get("patch_count_only", {}) or {}
        auc, ci = cv.get("auc"), cv.get("auc_ci95") or [None, None]
        p = perm.get("p_value")
        lo = ci[0] if ci[0] is not None else float("nan")
        if auc is None:
            level = "could not be computed"
        elif lo > 0.5:
            level = "clearly better than chance (the whole 95% CI is above 0.5)"
        elif auc > 0.5:
            level = "above 0.5, but the 95% CI includes 0.5, so we cannot rule out chance at this sample size"
        else:
            level = "not better than chance"
        n_perm = perm.get("n_perm") or 0
        if p is None:
            perm_txt = "permutation test not available"
        elif p < 0.05:
            perm_txt = (f"p = {fmt(p, 4)} < 0.05 - a model trained on shuffled labels rarely does this well, "
                        "so the signal is unlikely to be chance")
        elif 1 / (n_perm + 1) >= 0.05:
            perm_txt = (f"p = {fmt(p, 4)}, but with only {n_perm} permutations the smallest possible p is "
                        f"1/{n_perm + 1} = {1 / (n_perm + 1):.3f}, so this run cannot show significance - "
                        "re-run `src/train_classifier.py` with more permutations (e.g. --n_perm 1000)")
        else:
            perm_txt = (f"p = {fmt(p, 4)} >= 0.05 - models trained on shuffled labels do about as well, "
                        "so there is no evidence of a real signal")
        gap = (rs.get("auc") - auc) if (rs.get("auc") is not None and auc is not None) else None
        pc_auc = pc.get("auc")
        pc_txt = ("Bag size alone carries some label information (patch-count-only AUC "
                  f"{fmt(pc_auc)}), so part of the signal could be a tissue-amount shortcut - compare with the embedding model."
                  if pc_auc is not None and pc_auc >= 0.6 else
                  f"Bag size alone is not predictive (patch-count-only AUC {fmt(pc_auc)}), so the model is not just counting patches.")
        txt = (f"**Assessment.** The honest (grouped, nested CV) AUC is **{fmt(auc)}** "
               f"[95% CI {fmt(ci[0], 2)}-{fmt(ci[1], 2)}] - {level}. "
               f"Balanced accuracy {fmt(cv.get('balanced_accuracy'))}, sensitivity {fmt(cv.get('sensitivity'))}, "
               f"specificity {fmt(cv.get('specificity'))}. Permutation test: {perm_txt} "
               f"(observed {fmt(perm.get('observed_auc'))} vs null mean {fmt(perm.get('null_auc_mean'))}). "
               f"{pc_txt} The final model scores AUC {fmt(rs.get('auc'))} on its own training slides, "
               f"{fmt(gap)} above the honest estimate: that gap is the optimism Q9.3 is about.")
        if abm is not None:
            a_auc = (abm.get("cv") or {}).get("auc")
            a_ci = (abm.get("cv") or {}).get("auc_ci95") or [None, None]
            if a_auc is not None and auc is not None and None not in a_ci and None not in ci:
                overlap = max(ci[0], a_ci[0]) <= min(ci[1], a_ci[1])
                cmp_txt = ("The two 95% CIs overlap, so this difference is not conclusive at "
                           f"n = {cv.get('n')} slides (and the two estimates are correlated: same slides, same folds)."
                           if overlap else
                           "The two 95% CIs do not overlap - a clear difference even at this sample size.")
            else:
                cmp_txt = ""
            txt += (f"\n\n**ABMIL** reaches a grouped-CV AUC of {fmt(a_auc)} [{fmt(a_ci[0], 2)}-{fmt(a_ci[1], 2)}] "
                    f"on the same folds (difference vs logistic regression: "
                    f"{fmt((a_auc or 0) - (auc or 0)) if a_auc is not None and auc is not None else 'n/a'}). {cmp_txt}")
        display(Markdown(txt))
''')

md("""
**How to read an AUC below 0.5 at small n.** A cross-validated AUC *below* 0.5 does not mean the
model "learned the opposite". With no real signal, cross-validation at small n is biased slightly
**below** 0.5: removing a validation fold shifts the class balance of the training folds in the
opposite direction, so the held-out slides tend to be scored a little *against* their own label. That
is why the permutation-test null mean above is often ~0.4-0.45, not 0.5. **Always compare the real
AUC with the permutation null distribution, not with 0.5**, and look at the confidence interval: at
n = 100 a 95% CI is typically +/-0.1 wide.

**Model selection** (`results/model_selection.json`): the final model is the one with the higher
grouped-CV AUC; ties go to logistic regression. Note the mild optimism (D11): picking the better of two
CV scores and then reporting that score favours the winner slightly. With only two candidates the
effect is small, and the test set stays untouched.
""")
code(r'''
with guarded("model selection"):
    sp = RES / "model_selection.json"
    if have(sp, "predict", "model selection"):
        sel = load_json(sp)
        print(f"chosen model: {sel.get('choice')}\nreason: {sel.get('reason')}\nselection metric: {sel.get('selection_metric')}")
        cands = sel.get("candidates", {})
        display(pd.DataFrame([{"model": k, "cv AUC": fmt((v or {}).get("cv_auc")),
                               "cv AUC 95% CI": "[" + ", ".join(fmt(x, 2) for x in ((v or {}).get("cv_auc_ci95") or [None, None])) + "]",
                               "cv balanced acc": fmt((v or {}).get("cv_balanced_accuracy")),
                               "available": v is not None} for k, v in cands.items()]).set_index("model"))
''')

md("""
## Q9.3 - Why train performance can be very high, and how to check the assumptions

*(Explanation; the checks marked "done" are already in the outputs above.)*

**Why the training score is near perfect (and meaningless):**
1. **Overfitting with n << d.** 100 slides in 1024 dimensions: some hyperplane separates almost any
   labelling of the training slides perfectly - including random labels. Scoring a model on the
   slides it was fit to (*resubstitution*) measures memorisation, not skill.
2. **Patient leakage.** Slides of the same patient share the tumour, the hospital, the scanner and
   the staining batch. If one is in training and the other in validation, the model is graded on a
   near-copy of what it has seen - validation scores rise without any real skill.
3. **Site / batch confounding (shortcut learning).** TCGA slides come from many hospitals
   (tissue source sites) with different stain protocols and scanners. If some hospitals contributed
   mostly IDH-mutant cases (e.g. a centre that collected lower-grade gliomas), the model can learn
   "which hospital" instead of "which mutation" - and that works in CV but not on new hospitals.
4. **Tuning on the reported folds.** Choosing C (or epochs, or the model) by the same folds you report
   makes the number optimistic - the luckiest of several tries.
5. **Label noise and small n.** A few mislabelled slides and ~20 slides per fold make every estimate
   noisy; a single good split can look excellent by chance.

**How to check (and what we did):**

| check | what it guards against | status here |
|---|---|---|
| patient-**grouped** CV (`StratifiedGroupKFold` by `case_id`) | patient leakage | done (gate asserts no patient in two folds) |
| **nested** CV for C; fixed ABMIL epochs (no early stopping on the reported fold) | tuning on the reported folds | done |
| train-vs-CV **gap** (resubstitution vs out-of-fold) | overfitting | done (table above) |
| **permutation test** / shuffled-label control | "skill" that a model also gets on random labels | done |
| majority-class and **patch-count-only** baselines | trivial predictors, bag-size shortcut | done |
| **learning curve** (CV AUC vs number of training patients) | is more data still helping? is the model data-starved? | not run (explain): a still-rising curve means n is the bottleneck |
| **site-stratified / leave-site-out CV** (hold out whole hospitals) | hospital shortcut | partly: per-site performance in Q10; full leave-site-out is a next step |
| stain normalisation / augmentation, external cohort | batch effects, generalisation | next step |
| test set touched once (D5) | optimistic test estimates | done |
""")
code(r'''
with guarded("train vs CV gap"):
    if cvm is not None:
        rows = []
        for name, m in [("LogReg", cvm), ("ABMIL", abm)]:
            if m:
                rs, cv = m.get("train_resubstitution") or {}, m.get("cv") or {}
                rows.append({"model": name, "train (resubstitution) AUC": fmt(rs.get("auc")),
                             "grouped-CV AUC": fmt(cv.get("auc")),
                             "gap": fmt((rs.get("auc") or 0) - (cv.get("auc") or 0)) if rs.get("auc") is not None and cv.get("auc") is not None else "n/a",
                             "train bal. acc": fmt(rs.get("balanced_accuracy")), "CV bal. acc": fmt(cv.get("balanced_accuracy"))})
        display(pd.DataFrame(rows).set_index("model"))
''')

# =================================================================================================
# 10. Other analyses
# =================================================================================================
md("""
## Q10 - Other analyses

All on the **out-of-fold** predictions (`results/model/cv_predictions.csv`), so nothing here is
scored by a model that saw the slide:

1. **Per-site performance and site-label association** - is the model equally good across hospitals,
   and is the label concentrated in some hospitals (shortcut risk)?
2. **Patient-level evaluation** - average the slide probabilities per patient; patients, not slides,
   are the independent units.
3. **Calibration** - when the model says 0.8, is the slide IDH+ about 80% of the time? (Brier score
   and a reliability plot.)
4. **Patch-count confounding** - do predicted probabilities follow bag size?
5. **Misclassified slides** - the most confident errors, with thumbnails, to look for a pattern
   (artifacts, segmentation failures, unusual tissue).
""")
code(r'''
with guarded("per-site analysis"):
    cpath = P["model_dir"] / "cv_predictions.csv"
    if have(cpath, "lr", "out-of-fold predictions"):
        cvp = pd.read_csv(cpath, dtype={"slide_id": str, "case_id": str})
        cvp["site"] = cvp["case_id"].map(site_of)
        cvp["pred"] = (cvp["prob"] >= 0.5).astype(int)
        from sklearn.metrics import roc_auc_score
        rows = []
        for s, d in cvp.groupby("site"):
            rows.append({"site": s, "slides": len(d), "IDH+ share": round(d.label.mean(), 2),
                         "accuracy": round((d.pred == d.label).mean(), 2),
                         "AUC": round(roc_auc_score(d.label, d.prob), 2) if d.label.nunique() == 2 else None})
        st = pd.DataFrame(rows).sort_values("slides", ascending=False).set_index("site")
        display(st.head(15))
        from scipy.stats import chi2_contingency
        tab = pd.crosstab(cvp["site"], cvp["label"])
        if tab.shape[0] > 1 and tab.shape[1] == 2:
            chi2, p, dof, _ = chi2_contingency(tab)
            v = math.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
            print(f"site vs label association: Cramer's V = {v:.2f} (0 none - 1 perfect), chi2 p = {p:.3g}.\n"
                  "  Sites with very few slides make the chi2 p unreliable; read V and the table.\n"
                  "  A strong association means site is a confounder: a site-aware evaluation (leave-site-out CV) is needed\n"
                  "  before believing the AUC transfers to a new hospital.")
''')

code(r'''
with guarded("patient-level, calibration and patch-count analyses"):
    if cvp is not None:
        from sklearn.metrics import brier_score_loss, roc_auc_score
        pat = cvp.groupby("case_id").agg(label=("label", "first"), prob=("prob", "mean"), n_slides=("slide_id", "size"))
        if pat.label.nunique() == 2:
            print(f"patient-level AUC (mean slide probability per patient, {len(pat)} patients): "
                  f"{roc_auc_score(pat.label, pat.prob):.3f}   vs slide-level {roc_auc_score(cvp.label, cvp.prob):.3f}")
        prev = cvp.label.mean()
        print(f"Brier score {brier_score_loss(cvp.label, cvp.prob):.3f} (lower is better; "
              f"always predicting the prevalence {prev:.2f} gives {prev * (1 - prev):.3f})")
        bins = np.linspace(0, 1, 6)
        cvp["bin"] = np.clip(np.digitize(cvp.prob, bins) - 1, 0, len(bins) - 2)
        cal = cvp.groupby("bin").agg(mean_pred=("prob", "mean"), frac_pos=("label", "mean"), n=("label", "size"))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="perfect calibration")
        ax.plot(cal.mean_pred, cal.frac_pos, marker="o", color="#333333", lw=2, label="LogReg (out-of-fold)")
        for _, r in cal.iterrows():
            ax.annotate(f"n={int(r.n)}", (r.mean_pred, r.frac_pos), textcoords="offset points", xytext=(5, -10), fontsize=7)
        ax.set_xlabel("mean predicted P(IDH+)"); ax.set_ylabel("observed fraction IDH+")
        ax.set_title("Reliability (calibration) plot", fontsize=10); ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        ax = axes[1]
        if emb is not None:
            npatch = pd.Series(emb["n_patches"], index=emb["slide_id"].astype(str))
            cvp["n_patches"] = cvp.slide_id.map(npatch)
            for lab, name in [(1, "IDH+"), (0, "IDH-")]:
                d = cvp[cvp.label == lab]
                ax.scatter(d.n_patches, d.prob, s=22, color=COLORS[name], edgecolors="white", linewidths=0.6, label=f"true {name}")
            ax.set_xscale("log")
            ax.set_xlabel("patches per slide (log)"); ax.set_ylabel("out-of-fold P(IDH+)")
            ax.axhline(0.5, color="#999999", lw=1, ls=":")
            ax.set_title("Does the prediction follow bag size?", fontsize=10); ax.legend(frameon=False, fontsize=8)
            ax.grid(alpha=0.25)
            from scipy.stats import spearmanr
            rho, p = spearmanr(cvp.n_patches, cvp.prob, nan_policy="omit")
        else:
            ax.axis("off"); rho = p = None
        plt.tight_layout(); plt.show()
        if rho is not None:
            print(f"Spearman correlation between #patches and predicted probability: rho = {rho:.2f} (p = {p:.3g}). "
                  "|rho| near 0 = predictions do not track bag size.")
''')

code(r'''
with guarded("misclassified slides"):
    if cvp is not None:
        wrong = cvp[cvp.pred != cvp.label].copy()
        wrong["confidence"] = (wrong.prob - 0.5).abs()
        wrong = wrong.sort_values("confidence", ascending=False)
        print(f"{len(wrong)} of {len(cvp)} train slides misclassified out-of-fold at threshold 0.5. Most confident errors:")
        cols = ["slide_id", "case_id", "site", "label", "prob", "fold"]
        if seg is not None:
            wrong = wrong.merge(seg[["slide_id", "flags"]], on="slide_id", how="left")
            cols.append("flags")
        display(wrong[cols].head(8).round(3))
        if len(wrong):
            show_grid([(contour_image(s), f"{s[:26]}\ntrue {'IDH+' if l == 1 else 'IDH-'}, P(IDH+)={p:.2f}")
                       for s, l, p in zip(wrong["slide_id"].head(4), wrong["label"].head(4), wrong["prob"].head(4))],
                      ncols=4, size=3.8, suptitle="Most confident out-of-fold errors")
            print("Look for a pattern: segmentation flags, pen ink, very small bags, one hospital, unusual tissue.")
''')

# =================================================================================================
# 11. Test predictions
# =================================================================================================
md("""
## Q11 - Test-set predictions (the CSV deliverable)

`src/predict_test.py` copied the test predictions of the model with the higher grouped-CV AUC to
**`results/predictions_test.csv`** - columns `slide_id, case_id, prob_idh_mutant, pred_label`
(`pred_label` = IDH+ if `prob_idh_mutant` >= 0.5). This is the only time the test slides were used.

**What to look at:** 25 rows, ids matching the test folder, probabilities spread out (all near 0.5
would mean the model is unsure about everything), and a predicted IDH+/IDH- ratio that is not
absurd (the train set is ~50/50, but the test ratio is unknown).
""")
code(r'''
with guarded("test predictions"):
    if have(P["predictions"], "predict", "test predictions CSV"):
        pred = pd.read_csv(P["predictions"], dtype={"slide_id": str, "case_id": str})
        print(f"deliverable: {P['predictions']}")
        print(f"{len(pred)} rows; model: {(sel or {}).get('choice', 'see model_selection.json')}")
        display(pred.round(4))
        print("predicted labels:", pred["pred_label"].value_counts().to_dict())
        if man is not None:
            test_ids = set(man.loc[man.split == "test", "slide_id"])
            print(f"ids match the manifest test split: {set(pred.slide_id) == test_ids} "
                  f"(expected {CFG.get('EXPECT_TEST', '?')} rows)")
        print(f"probabilities in [0, 1]: {bool(pred.prob_idh_mutant.between(0, 1).all())}")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.hist(pred.prob_idh_mutant, bins=np.linspace(0, 1, 21), color="#555555", edgecolor="white")
        ax.axvline(0.5, color="#999999", ls=":", lw=1)
        ax.set_xlabel("predicted P(IDH+)"); ax.set_ylabel("test slides")
        ax.set_title("Test-set predicted probabilities", fontsize=10)
        plt.tight_layout(); plt.show()
''')

# =================================================================================================
# ABMIL paper
# =================================================================================================
md("""
## Optional - Attention-based Deep MIL (Ilse, Tomczak & Welling, ICML 2018) - ABMIL: why the lab suggested it

**The problem it solves is exactly ours.** We have **one label per slide** but the model sees
thousands of **unlabelled patches**. Nobody marked which patches show the tumour region that reveals
the mutation. This is **multiple-instance learning (MIL)**: a slide is a *bag* of *instances*
(patches); in the classic assumption a bag is positive if at least one instance is positive.

**What the paper does.** It treats MIL as learning a permutation-invariant function of the bag in three
parts: embed each instance (`h_i`), **pool** the embeddings into one bag vector, classify the bag.
Classic pooling is fixed (mean or max). Ilse et al. make the pooling **learnable**:

```
a_i   = w^T ( tanh(V h_i) * sigmoid(U h_i) )     # gated attention score per patch
alpha = softmax(a)                                # weights >= 0, sum to 1 over the bag
z     = sum_i alpha_i h_i                         # slide vector = weighted mean
```

**Why it matters for us:**
* **Mean pooling dilutes.** If 300 of 10,000 patches carry the IDH signal, mean pooling divides that
  signal by ~30. Attention can put most of the weight on those 300 patches. Max pooling picks one
  patch and ignores the rest - attention sits between the two and is learned from the slide labels.
* **Interpretability.** The weights `alpha_i` can be drawn as a **heatmap** on the slide, showing which
  regions drove the prediction - a hypothesis a pathologist can check.
* It handles **any bag size**, is **permutation invariant**, and is trained end-to-end with only
  slide-level labels. It became the standard baseline of computational pathology (CLAM, TransMIL and
  most slide-level models build on it).

**Caveats:**
* It has many more parameters (~300k here) than logistic regression on 100 slides - it can overfit;
  we use dropout, weight decay, random patch subsampling and a **fixed** number of epochs (no early
  stopping on the reported folds).
* **Attention != explanation.** High attention means "weighted heavily when pooling", not "this patch
  is IDH-mutant"; it is relative within one slide; different seeds can give different maps; and it
  will happily highlight a shortcut (ink, a site-specific stain).
* With n = 100, ABMIL is often *not* better than a linear probe on mean-pooled foundation-model
  features - which is why we compare them on identical folds and pick by CV.

Our implementation: `src/train_abmil.py` (gated attention, 1024 -> 256 -> 1), same folds as the
logistic regression. Below: its training curves and the attention maps of the most confident
out-of-fold IDH+ and IDH- train slides.
""")
code(r'''
with guarded("ABMIL outputs"):
    adir = P["abmil_dir"]
    if have(adir / "cv_metrics.json", "abmil", "ABMIL results (optional step)"):
        if abm is None:
            abm = load_json(adir / "cv_metrics.json")
        cv = abm.get("cv") or {}
        a_ci = cv.get("auc_ci95") or [None, None]
        print(f"ABMIL grouped-CV AUC {fmt(cv.get('auc'))} [95% CI {fmt(a_ci[0], 2)}-{fmt(a_ci[1], 2)}] | bal. acc {fmt(cv.get('balanced_accuracy'))} | "
              f"device {abm.get('device')} | {abm.get('train_seconds')} s")
        print("hyperparameters:", {k: v for k, v in (abm.get("hparams") or {}).items()
                                   if k in ("epochs", "lr", "wd", "max_patches", "hidden", "attn_dim", "dropout")})
        show_image(adir / "training_curves.png", "abmil", width=600)
        att = sorted((adir / "attention_examples").glob("*_attention.png")) if (adir / "attention_examples").exists() else []
        if att:
            show_grid([(a, a.stem.replace("_attention", "")[:30]) for a in att], ncols=2, size=6,
                      suptitle="ABMIL attention (percentile within slide; out-of-fold model)")
            print("Bright = weighted most. Check: is it tumour, or ink / edges / background?")
        else:
            print("no attention examples saved")
''')

# =================================================================================================
# Limitations, reproducibility
# =================================================================================================
md("""
# Limitations and next steps

* **Small n.** 100 labelled slides (fewer patients) -> wide confidence intervals; differences of a few
  AUC hundredths between models are noise.
* **One cohort.** TCGA only, many hospitals but no external validation; site/batch effects can inflate
  CV results (Q9.3, Q10). Next: leave-site-out CV, stain normalisation or augmentation, an external
  cohort.
* **Mean pooling** ignores *where* the signal is; ABMIL is the first fix, with its own overfitting risk.
* **Segmentation QA is heuristic** and the final review is by eye (`TODO(observe)` cells); the
  pen-mark ablation is optional and GPU-only.
* **Labels**: IDH status from TCGA metadata may contain errors; IDH-wildtype includes biologically
  different tumours, so the "negative" class is heterogeneous.
* **Next steps:** learning curves; other encoders (CONCH v1.5, Virchow2, UNI2) on the same folds;
  multi-scale features (20x + 5x); patient-level aggregation; repeated CV with several seeds for more
  stable estimates; calibrating the threshold on CV predictions if sensitivity/specificity trade-offs matter.

# Reproducibility

Everything is driven by `config.env` (shown at the top) and fixed seeds (`SEED`, recorded in every
metrics JSON). The cell below prints the TRIDENT version used, the environment report written by the
setup step, the project's git commit and package versions.
""")
code(r'''
with guarded("reproducibility"):
    print(f"SEED={SEED}  N_FOLDS={CFG.get('N_FOLDS')}  ENCODER={ENC}  MAG={CFG.get('MAG')}  PATCH={CFG.get('PATCH')}")
    for name, m in [("LogReg", cvm), ("ABMIL", abm)]:
        if m:
            print(f"{name}: seed {m.get('seed')}, encoder {m.get('encoder')}, folds {m.get('n_folds')}")
    tc = RES / "trident_commit.txt"
    print(f"\nTRIDENT commit: {tc.read_text().strip() if tc.exists() else 'not recorded (written by scripts/00_setup_env.sh)'}")
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""
    print(f"project git commit: {commit or 'not a git checkout'}")
    er = RES / "env_report.txt"
    if er.exists():
        print("\nenv_report.txt (from checks/check_env.py):")
        print(er.read_text()[:3000])
    else:
        missing(er, "env", "environment report")
    import importlib.metadata as md_
    vers = {}
    for pkg in ["numpy", "pandas", "scikit-learn", "scipy", "torch", "h5py", "matplotlib"]:
        try:
            vers[pkg] = md_.version(pkg)
        except Exception:
            vers[pkg] = "not installed"
    print("\nnotebook kernel:", sys.version.split()[0], vers)
''')


def build(out: Path = OUT) -> Path:
    nb = new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for i, c in enumerate(nb.cells):      # stable ids -> the committed .ipynb diff stays small
        c["id"] = f"cell-{i:03d}"
    nbformat.validate(nb)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(out))
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    print(f"wrote {build(target)} ({len(CELLS)} cells)")
