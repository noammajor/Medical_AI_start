"""R1 inventory: find every whole-slide image, attach its label, and record its physical scale.

What this step does
-------------------
1. Walks DATA_DIR/train and DATA_DIR/test for slide files (.svs, .tif, .ndpi, ...). The split is
   simply which of the two top-level folders the file is in.
2. Finds the IDH label of every *train* slide. We do not know in advance how the labels are stored,
   so we try, in this order:
     a. an explicit table given by `--labels_csv` or `LABELS_CSV` in config.env (columns slide_id,label);
     b. a label table (CSV/TSV/XLSX) somewhere in DATA_DIR - the id column and the label column are
        auto-detected from their *values*, not their names;
     c. label sub-folders under train/ (e.g. train/IDH+/, train/mutant/, train/0/).
   If none of these labels every train slide unambiguously, we print the folder tree and stop with
   exit code 2. A wrong label silently poisons every later step, so we never guess.
3. Opens every slide with OpenSlide and reads its size, microns-per-pixel (mpp) and the scanner's
   objective magnification.
4. Writes results/manifest.csv (one row per slide) and the slide lists TRIDENT reads
   (results/wsi_list_{all,train,test}.csv).

Background you need for this step
---------------------------------
* A WSI is a *pyramid*: level 0 is the full-resolution scan (often 50k-150k pixels per side), and
  levels 1, 2, ... are progressively downsampled copies so viewers (and TRIDENT's thumbnails) don't
  have to read gigapixels. width/height in the manifest are level 0.
* mpp vs magnification: "20x" or "40x" is the objective lens the scanner used - a label, not a
  measurement. Different scanners give different pixel sizes at the same nominal magnification.
  mpp (microns per pixel) *is* the measurement: ~0.25 um/px is usually called 40x, ~0.5 um/px 20x.
  TRIDENT uses mpp to cut patches at a fixed physical size (256 px at 20x ~= 128 um), so a missing
  mpp is a real problem; that's why the gate flags it.
* Patient (case) != slide: a TCGA slide barcode like TCGA-DU-6407-01Z-00-DX1 starts with the patient
  barcode TCGA-DU-6407. One patient can have several slides. Two slides of one patient look alike,
  so later cross-validation must keep them in the same fold (see common.make_grouped_folds).

Usage:  python src/inventory.py [--config PATH] [--labels_csv PATH]
Exit codes: 0 ok, 1 other error (e.g. duplicate slide ids), 2 labels could not be determined.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (MANIFEST_COLUMNS, NEG_NAME, POS_NAME, case_id_from_slide,  # noqa: E402
                    get_paths, load_config)

SLIDE_EXTS = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".svslide", ".bif"}
TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls"}
SPLITS = ("train", "test")


class LabelError(Exception):
    """Labels could not be determined without guessing -> exit code 2."""


# ----------------------------------------------------------------------------------------------
# 1. Finding slide files
# ----------------------------------------------------------------------------------------------
def _hidden(name: str) -> bool:
    # "._foo.svs" files are macOS resource forks that appear on exFAT/USB drives copied from a Mac.
    # They have a slide extension but are not slides, so skip anything starting with ".".
    return name.startswith(".")


def find_split_dirs(data_dir: Path) -> dict[str, Path]:
    """Map 'train'/'test' to the actual top-level folders (case-insensitive: Train/ works too)."""
    found = {}
    if data_dir.is_dir():
        for child in sorted(data_dir.iterdir()):
            if child.is_dir() and child.name.lower() in SPLITS:
                found[child.name.lower()] = child
    return found


def find_slides(data_dir: Path) -> list[dict]:
    """Every slide file under DATA_DIR/train and DATA_DIR/test, recursively."""
    split_dirs = find_split_dirs(data_dir)
    missing = [s for s in SPLITS if s not in split_dirs]
    if missing:
        raise LabelError(f"DATA_DIR={data_dir} has no top-level folder(s) {missing}; "
                         "expected DATA_DIR/train and DATA_DIR/test")
    slides = []
    for split, root in split_dirs.items():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not _hidden(d))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if _hidden(fn) or p.suffix.lower() not in SLIDE_EXTS:
                    continue
                slides.append({
                    "path": p,
                    "slide_id": p.stem,  # TRIDENT names all its outputs by the file stem
                    "slide_file": p.relative_to(data_dir).as_posix(),
                    "split": split,
                    # folders between train/ and the file, e.g. ("IDH+",) for train/IDH+/x.svs
                    "subdirs": p.relative_to(root).parts[:-1],
                })
    return slides


def slides_outside_splits(data_dir: Path) -> list[str]:
    """Slide files that are NOT under train/ or test/ (ignored, but worth a warning)."""
    split_dirs = set(find_split_dirs(data_dir).values())
    out = []
    for dirpath, dirnames, filenames in os.walk(data_dir):
        dp = Path(dirpath)
        if dp in split_dirs:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if not _hidden(d) and (dp / d) not in split_dirs]
        out += [str((dp / f).relative_to(data_dir)) for f in filenames
                if not _hidden(f) and Path(f).suffix.lower() in SLIDE_EXTS]
    return out


# ----------------------------------------------------------------------------------------------
# 2. Labels
# ----------------------------------------------------------------------------------------------
_BOOL_WORDS = {"true": 1, "yes": 1, "y": 1, "false": 0, "no": 0, "n": 0}
_NOT_MUT = r"non[-_ ]?mut|un[-_ ]?mut|not[-_ ]?mut"
_NEG_RE = re.compile(
    r"wild|neg|" + _NOT_MUT + r"|"
    r"(?<![a-z])wt(?![a-z])|idh[-_ ]?wt|"   # "WT", "IDH-WT", "IDHwt" (but not "wt" inside a word)
    r"idh\s*-(?![a-z0-9])|^-$"              # "IDH-" with the minus as a *sign*: not "IDH-mutant"
)
_POS_RE = re.compile(r"mut|pos|idh\s*\+|^\+$|(?<![a-z])mt(?![a-z])")


def _norm(text) -> str:
    s = str(text).strip().lower()
    return s.replace("−", "-").replace("–", "-")  # unicode minus / en-dash -> "-"


def is_boolean_like(text) -> bool:
    s = _norm(text)
    return s in _BOOL_WORDS or bool(re.fullmatch(r"[01](\.0+)?", s))


def label_from_name(text) -> int | None:
    """Map a folder name or a table value to 1 (IDH-mutant, IDH+) / 0 (IDH-wildtype, IDH-) / None.

    Explicit rules (case-insensitive), so you can predict what happens to your data:
      1/0, 1.0/0.0, true/false, yes/no                      -> 1/0
      contains wild | wt | neg | non-mut | IDH- (sign)        -> 0   e.g. wildtype, IDH-WT, negative, IDH-
      contains mut | pos | IDH+ | mt                          -> 1   e.g. mutant, IDH_mut, positive, IDH+
    "IDH-mutant" is mutant: the "-" there is a hyphen, not a minus sign. A name that hits both
    groups (e.g. "mut_vs_wt") or neither (e.g. "batch1", "TCGA-DU-6407") maps to None.
    """
    s = _norm(text)
    if s in ("", "nan", "none", "na", "n/a", "unknown"):
        return None
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", s):            # numbers: only exactly 1 / 0 count
        v = float(s)
        return 1 if v == 1 else 0 if v == 0 else None
    if s in _BOOL_WORDS:
        return _BOOL_WORDS[s]
    neg = bool(_NEG_RE.search(s))
    pos = bool(_POS_RE.search(re.sub(_NOT_MUT, "", s)))  # "non-mutant" must not count as "mut"
    if neg == pos:
        return None
    return 1 if pos else 0


def _slide_keys(slides: list[dict]) -> dict[str, set[str]]:
    """Every string a label table might use to refer to a train slide -> slide_ids.

    Tables differ: some list the file name, some the stem, some the barcode without the uuid
    ("TCGA-DU-6407-01Z-00-DX1"), some only the patient ("TCGA-DU-6407"; then all its slides inherit
    the label - IDH status is a property of the tumour, so that's valid).
    """
    keys: dict[str, set[str]] = {}
    for s in slides:
        sid = s["slide_id"]
        for k in (sid, s["path"].name, sid.split(".")[0], case_id_from_slide(sid)):
            keys.setdefault(k.lower(), set()).add(sid)
    return keys


def _lookup(value, keys: dict[str, set[str]]) -> set[str]:
    v = _norm(value)
    if not v or v == "nan":
        return set()
    v = v.replace("\\", "/").rsplit("/", 1)[-1]             # path -> file name
    if v in keys:
        return keys[v]
    stem = v.rsplit(".", 1)[0] if Path(v).suffix in SLIDE_EXTS else v
    return keys.get(stem, set())


def _read_table(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """All sheets of a table file as string DataFrames; [] if unreadable."""
    try:
        if path.suffix.lower() in (".xlsx", ".xls"):
            sheets = pd.read_excel(path, sheet_name=None, dtype=str)
            return [(f"{path.name}[{name}]", df) for name, df in sheets.items()]
        sep = "\t" if path.suffix.lower() == ".tsv" else None   # None = let pandas sniff , ; |
        return [(path.name, pd.read_csv(path, sep=sep, engine="python", dtype=str))]
    except Exception as e:  # noqa: BLE001 - a broken table is reported, not fatal
        print(f"  (could not read {path}: {e})")
        return []


_HINT = re.compile(r"idh|label|mut|class|status|target|group|diagnos|wild", re.I)


def labels_from_dataframe(name: str, df: pd.DataFrame, train: list[dict], log: list[str]
                          ) -> dict[str, int] | None:
    """Detect (id column, label column) in one table; return {slide_id: label} or None.

    Raises LabelError if two plausible label columns disagree (we refuse to pick one).
    """
    keys = _slide_keys(train)
    df = df.dropna(how="all")
    # id column = the column whose values refer to the most train slides
    best_col, best_hits = None, set()
    for col in df.columns:
        hits = set().union(*(_lookup(v, keys) for v in df[col])) if len(df) else set()
        if len(hits) > len(best_hits):
            best_col, best_hits = col, hits
    if best_col is None:
        log.append(f"table {name}: no column matches any train slide name")
        return None

    rows = df[[bool(_lookup(v, keys)) for v in df[best_col]]]
    candidates: dict[str, dict[str, int]] = {}
    for col in df.columns:
        if col == best_col:
            continue
        values = rows[col].dropna().map(str).map(str.strip)
        values = values[values != ""]
        if values.empty:
            continue
        mapped = values.map(label_from_name)
        if mapped.isna().any() or mapped.nunique() < 1:
            continue                                   # some values aren't IDH labels at all
        # A boolean column named like "IDH_wildtype" means 1 = wildtype: flip it (and say so).
        invert = label_from_name(col) == 0 and all(is_boolean_like(v) for v in values)
        lab: dict[str, int] = {}
        conflict = False
        for idx, y in mapped.items():
            y = 1 - int(y) if invert else int(y)
            for sid in _lookup(rows.at[idx, best_col], keys):
                if lab.setdefault(sid, y) != y:
                    conflict = True                    # same slide/patient listed with both labels
        if conflict:
            log.append(f"table {name}: column '{col}' gives one slide two different labels - skipped")
            continue
        if invert:
            log.append(f"table {name}: column '{col}' is a yes/no 'wildtype' flag -> inverted to 1=mutant")
        candidates[str(col)] = lab

    if not candidates:
        log.append(f"table {name}: id column '{best_col}' matches {len(best_hits)} train slides, "
                   "but no column has values mappable to IDH+/IDH-")
        return None
    hinted = {c: v for c, v in candidates.items() if _HINT.search(c)}
    pool = hinted or candidates
    first = next(iter(pool.values()))
    if any(v != first for v in pool.values()):
        raise LabelError(f"table {name}: several columns look like labels and disagree: "
                         f"{list(pool)}. Set LABELS_CSV to say which one is right.")
    log.append(f"table {name}: id column '{best_col}', label column(s) {list(pool)} -> "
               f"{len(first)} train slides labelled")
    return first


def labels_from_tables(data_dir: Path, train: list[dict], log: list[str]) -> dict[str, int] | None:
    """Look for label tables anywhere in DATA_DIR. Several tables are OK only if they agree."""
    tables = sorted(p for p in data_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in TABLE_EXTS and not _hidden(p.name))
    if not tables:
        log.append(f"no CSV/TSV/XLSX tables found under {data_dir}")
        return None
    results = {}
    for path in tables:
        for name, df in _read_table(path):
            lab = labels_from_dataframe(name, df, train, log)
            if lab:
                results[name] = lab
    if not results:
        return None
    merged: dict[str, int] = {}
    for name, lab in results.items():
        for sid, y in lab.items():
            if merged.setdefault(sid, y) != y:
                raise LabelError(f"label tables {list(results)} disagree on slide {sid}. "
                                 "Set LABELS_CSV to the right one.")
    return merged


def labels_from_folders(train: list[dict], log: list[str]) -> dict[str, int] | None:
    """Labels from folder names between train/ and the slide file (e.g. train/IDH+/x.svs)."""
    lab: dict[str, int] = {}
    names = Counter()
    for s in train:
        found = {label_from_name(d) for d in s["subdirs"]} - {None}
        if len(found) > 1:
            raise LabelError(f"folders {s['subdirs']} of {s['slide_file']} map to both labels")
        if found:
            lab[s["slide_id"]] = found.pop()
            names[next(d for d in s["subdirs"] if label_from_name(d) is not None)] += 1
    if not lab:
        log.append("label sub-folders: no folder under train/ has a recognisable label name")
        return None
    mapping = ", ".join(f"'{d}'->{POS_NAME if label_from_name(d) else NEG_NAME} ({n} slides)"
                        for d, n in sorted(names.items()))
    log.append(f"label sub-folders: {mapping}")
    return lab


def labels_from_explicit_csv(path: Path, train: list[dict]) -> dict[str, int]:
    """The user's override: a CSV with columns slide_id,label. Every value must be understood."""
    df = pd.read_csv(path, dtype=str)
    if not {"slide_id", "label"} <= set(df.columns):
        raise LabelError(f"LABELS_CSV {path} must have columns slide_id,label; has {list(df.columns)}")
    keys = _slide_keys(train)
    lab: dict[str, int] = {}
    for sid_raw, y_raw in zip(df["slide_id"], df["label"]):
        y = label_from_name(y_raw)
        if y is None:
            raise LabelError(f"LABELS_CSV {path}: label '{y_raw}' for '{sid_raw}' is not IDH+/IDH-/1/0")
        for sid in _lookup(sid_raw, keys):
            if lab.setdefault(sid, y) != y:
                raise LabelError(f"LABELS_CSV {path}: slide {sid} gets two different labels")
    return lab


def determine_labels(data_dir: Path, train: list[dict], labels_csv: str | None
                     ) -> tuple[dict[str, int], str, list[str]]:
    """Return ({slide_id: 0/1} covering every train slide, source description, log lines)."""
    log: list[str] = []
    all_ids = {s["slide_id"] for s in train}

    def missing(lab):
        return sorted(all_ids - set(lab or {}))

    if labels_csv:
        lab = labels_from_explicit_csv(Path(labels_csv), train)
        if missing(lab):
            raise LabelError(f"LABELS_CSV {labels_csv} has no label for {len(missing(lab))} train "
                             f"slides, e.g. {missing(lab)[:5]}")
        return lab, f"explicit LABELS_CSV {labels_csv}", log

    sources: dict[str, dict[str, int]] = {}
    errors: list[str] = []
    for src, fn in (("label table", lambda: labels_from_tables(data_dir, train, log)),
                    ("label sub-folders", lambda: labels_from_folders(train, log))):
        try:
            lab = fn()
        except LabelError as e:
            errors.append(str(e))
            log.append(f"{src}: AMBIGUOUS - {e}")
            continue
        if lab is None:
            continue
        if missing(lab):
            log.append(f"{src}: labels only {len(lab)}/{len(all_ids)} train slides; unlabelled e.g. "
                       f"{missing(lab)[:3]}")
            continue
        sources[src] = lab

    if len(sources) == 2 and sources["label table"] != sources["label sub-folders"]:
        raise LabelError("the label table and the label sub-folders disagree", log)
    if sources:
        src, lab = next(iter(sources.items()))
        if errors:
            log.append(f"WARNING: using {src}; the ambiguous source above was ignored")
        return lab, src, log
    raise LabelError("could not label every train slide unambiguously", log)


# ----------------------------------------------------------------------------------------------
# 3. Reading slide metadata
# ----------------------------------------------------------------------------------------------
def openslide_reader(path: Path) -> dict:
    """Default reader. openslide is imported here, not at the top, so tests can run without it."""
    import openslide
    slide = openslide.OpenSlide(str(path))
    try:
        width, height = slide.dimensions            # level 0 = full resolution
        return {"width": width, "height": height, "properties": dict(slide.properties)}
    finally:
        slide.close()


def _float(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def mpp_from_properties(props: dict) -> float | None:
    """microns per pixel at level 0.

    OpenSlide fills `openslide.mpp-x` from the vendor metadata (e.g. Aperio's MPP field). Plain TIFFs
    may only have the TIFF resolution tags: XResolution = pixels per ResolutionUnit, so
    mpp = 10_000 / XResolution for centimetres and 25_400 / XResolution for inches. We accept that
    fallback only if the unit is given and the result is a plausible microscope scale.
    """
    mpp = _float(props.get("openslide.mpp-x"))
    if mpp:
        return mpp
    xres = _float(props.get("tiff.XResolution"))
    unit = str(props.get("tiff.ResolutionUnit", "")).lower()
    per_unit = {"centimeter": 1e4, "centimetre": 1e4, "cm": 1e4, "inch": 25_400.0}.get(unit)
    if xres and per_unit:
        mpp = per_unit / xres
        if 0.05 <= mpp <= 20:   # outside this it's a screen DPI (e.g. 72 dpi), not a scan
            return round(mpp, 6)
    return None


def probe_slide(path: Path, reader: Callable[[Path], dict]) -> dict:
    """Never raises: an unreadable slide becomes readable=False so we can list it."""
    try:
        info = reader(path)
    except Exception as e:  # noqa: BLE001
        return {"readable": False, "error": f"{type(e).__name__}: {e}"}
    props = info.get("properties", {}) or {}
    obj = _float(props.get("openslide.objective-power")) or _float(props.get("aperio.AppMag"))
    return {"readable": True, "width": int(info["width"]), "height": int(info["height"]),
            "mpp": mpp_from_properties(props), "objective_power": obj}


# ----------------------------------------------------------------------------------------------
# 4. Outputs
# ----------------------------------------------------------------------------------------------
def _blank(x):
    return "" if x is None else x


def build_manifest(slides: list[dict], labels: dict[str, int], reader) -> pd.DataFrame:
    rows = []
    for s in slides:
        meta = probe_slide(s["path"], reader)
        y = labels.get(s["slide_id"]) if s["split"] == "train" else None  # test stays unlabelled
        rows.append({
            "slide_id": s["slide_id"],
            "slide_file": s["slide_file"],
            "case_id": case_id_from_slide(s["slide_id"]),
            "split": s["split"],
            "label": _blank(y),
            "label_name": "" if y is None else (POS_NAME if y == 1 else NEG_NAME),
            "mpp": _blank(meta.get("mpp")),
            "width": _blank(meta.get("width")),
            "height": _blank(meta.get("height")),
            "objective_power": _blank(meta.get("objective_power")),
            "readable": meta["readable"],
            "_error": meta.get("error", ""),
        })
    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS + ["_error"])
    return df.sort_values(["split", "slide_id"]).reset_index(drop=True)


def write_wsi_list(df: pd.DataFrame, path: Path) -> None:
    """TRIDENT --custom_list_of_wsis: column `wsi` (path relative to --wsi_dir).

    The optional `mpp` column overrides what TRIDENT reads from the file, but if the column exists
    TRIDENT wants it on every row - so we add it only when every listed slide has one.
    """
    ok = df[df["readable"]]
    out = pd.DataFrame({"wsi": ok["slide_file"]})
    if len(ok) and (ok["mpp"] != "").all():
        out["mpp"] = ok["mpp"]
    out.to_csv(path, index=False)


def print_folder_tree(data_dir: Path, depth: int = 3) -> None:
    """Folders down to `depth` with (#slide files recursively, #other files directly)."""
    print(f"\nFolder tree of {data_dir} (depth {depth}; [slides below, other files here]):")

    def walk(d: Path, level: int):
        try:
            entries = sorted(e for e in d.iterdir() if not _hidden(e.name))
        except OSError:
            return
        n_slides = sum(1 for p in d.rglob("*") if p.suffix.lower() in SLIDE_EXTS
                       and not _hidden(p.name))
        others = [e.name for e in entries if e.is_file() and e.suffix.lower() not in SLIDE_EXTS]
        indent = "  " * level
        print(f"{indent}{d.name}/  [{n_slides} slides, {len(others)} other files]")
        for name in others[:10]:
            print(f"{indent}  - {name}")
        if len(others) > 10:
            print(f"{indent}  - ... {len(others) - 10} more")
        if level < depth:
            for e in entries:
                if e.is_dir():
                    walk(e, level + 1)

    walk(data_dir, 0)


def print_summary(df: pd.DataFrame, label_source: str, ignored: list[str]) -> None:
    print("\n=== Inventory summary ===")
    print(f"labels from: {label_source}")
    for split in SPLITS:
        d = df[df["split"] == split]
        names = Counter(d["label_name"].replace("", "unlabelled"))
        print(f"{split:5s}: {len(d)} slides, {d['case_id'].nunique()} cases, labels {dict(names)}")
    per_case = df.groupby("case_id").size()
    print(f"slides per case (n_slides: n_cases): {dict(sorted(Counter(per_case).items()))}")
    both = set(df.loc[df.split == "train", "case_id"]) & set(df.loc[df.split == "test", "case_id"])
    if both:
        print(f"WARNING: {len(both)} case(s) have slides in BOTH train and test (leakage risk): "
              f"{sorted(both)[:10]}")
    readable = df[df["readable"]]
    print(f"mpp values (rounded): {dict(Counter(readable['mpp'].map(lambda m: '' if m == '' else round(float(m), 3))))}")
    print(f"objective power: {dict(Counter(readable['objective_power']))}")
    no_mpp = readable[readable["mpp"] == ""]
    if len(no_mpp):
        print(f"missing mpp ({len(no_mpp)}): {list(no_mpp['slide_id'])[:20]}")
    bad = df[~df["readable"]]
    if len(bad):
        print(f"UNREADABLE ({len(bad)}):")
        for _, r in bad.iterrows():
            print(f"  {r['slide_file']}: {r['_error']}")
    if ignored:
        print(f"WARNING: {len(ignored)} slide file(s) outside train/ and test/ were ignored: {ignored[:5]}")


# ----------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None, reader: Callable[[Path], dict] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None, help="config.env (default: $IDH_CONFIG or ./config.env)")
    ap.add_argument("--labels_csv", default=None, help="CSV with slide_id,label (overrides auto-detect)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    paths = get_paths(cfg)
    data_dir = paths["data_dir"]
    labels_csv = args.labels_csv or cfg.get("LABELS_CSV") or None
    reader = reader or openslide_reader

    try:
        slides = find_slides(data_dir)
        train = [s for s in slides if s["split"] == "train"]
        if not train:
            raise LabelError("no slide files found under train/")
        dup = [k for k, n in Counter(s["slide_id"] for s in slides).items() if n > 1]
        if dup:
            print(f"ERROR: duplicate slide ids (TRIDENT keys every output by file stem, so these "
                  f"would overwrite each other): {dup}", file=sys.stderr)
            for s in slides:
                if s["slide_id"] in dup:
                    print(f"  {s['slide_file']}", file=sys.stderr)
            return 1
        labels, source, log = determine_labels(data_dir, train, labels_csv)
    except LabelError as e:
        sys.stdout.flush()
        print(f"\nERROR: {e.args[0]}", file=sys.stderr, flush=True)
        if len(e.args) > 1:
            print("What was tried:")
            for line in e.args[1]:
                print(f"  - {line}")
        if data_dir.is_dir():
            print_folder_tree(data_dir)
        sys.stdout.flush()  # keep stdout/stderr in order when piped into a log
        print("\nFix: write a CSV with columns slide_id,label (label = IDH+/IDH- or 1/0, slide_id = "
              "file name without extension) and set LABELS_CSV=/path/to/it in config.env, or pass "
              "--labels_csv.", file=sys.stderr)
        return 2
    for line in log:
        print(f"  {line}")

    df = build_manifest(slides, labels, reader)
    out = paths["results"]
    out.mkdir(parents=True, exist_ok=True)
    df[MANIFEST_COLUMNS].to_csv(paths["manifest"], index=False)
    write_wsi_list(df, paths["wsi_list_all"])
    write_wsi_list(df[df["split"] == "train"], paths["wsi_list_train"])
    write_wsi_list(df[df["split"] == "test"], paths["wsi_list_test"])

    print_summary(df, source, slides_outside_splits(data_dir))
    print(f"\nwrote {paths['manifest']} and wsi_list_{{all,train,test}}.csv in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
