"""R3 — segmentation QA: measure every slide's tissue mask and rank the slides worth looking at.

What this script does
---------------------
TRIDENT's segmenter (HEST on GPU, Otsu on CPU) writes, for every slide,
  - contours_geojson/<slide>.geojson : tissue polygons in LEVEL-0 pixel coordinates
  - thumbnails/<slide>.jpg           : a small picture of the whole slide
  - contours/<slide>.jpg             : the same thumbnail with the tissue outline drawn on it
Nobody can look at 125 slides carefully. So this script
  1. measures each mask (tissue area, number of pieces, holes, tiny fragments, ...),
  2. checks the colours *inside* and *outside* the mask on the thumbnail,
  3. raises simple, documented warning flags,
  4. builds contact sheets (grids of contour images) with the flagged slides first,
so a human reviewer can answer the task's segmentation questions quickly:
  Q2.1  is background detected as tissue?        (false positive)
  Q2.2  is tissue missed?                          (false negative)
  Q2.3  are artifacts (pen marks, the scanner/label "signature", dust) detected as tissue?
The flags only *rank* slides for review. They do not decide anything — the review is by eye.

Why tissue area needs mpp
-------------------------
The geojson is in pixels. A pixel's real size depends on the scanner and objective: mpp
("microns per pixel") is ~0.25 at 40x and ~0.5 at 20x. Area in pixels is therefore not comparable
across slides; area in mm^2 = pixels * mpp^2 / 1e6 is. When mpp is missing in the manifest we fall
back to 10 / objective_power (40x -> 0.25) and record that in the `mpp_source` column.

Outputs (results/seg_qa/, the folder is rebuilt on every run):
  seg_qa.csv              one row per readable slide (metrics + flags)
  flagged_slides.csv      slide_id, reasons, ... (read by the pen-mark ablation script R3x)
  contact_sheet_XX.jpg    ~20 contour images per sheet, flagged slides first, captioned
  tissue_area_by_label.png  tissue area distribution for IDH+ / IDH- / test
  seg_qa_summary.md       counts + a "how to review" checklist

Run:  python src/seg_qa.py [--config config.env] [--tiny_mm2 0.05 ...]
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
from common import get_paths, load_config, load_manifest  # noqa: E402

try:  # shapely ships with TRIDENT; it repairs self-intersecting polygons before measuring area.
    from shapely.geometry import shape as _shapely_shape
    HAVE_SHAPELY = True
except Exception:  # pragma: no cover - depends on the environment
    HAVE_SHAPELY = False

# Which review question each flag points to (used in the summary and flagged_slides.csv).
FLAG_QUESTION = {
    "no_geojson": "2.2",
    "no_tissue": "2.2",
    "very_low_tissue": "2.2",
    "low_tissue_outlier": "2.2",
    "possible_missed_tissue": "2.2",
    "very_high_tissue": "2.1",
    "high_tissue_outlier": "2.1",
    "white_in_mask": "2.1",
    "pen_colour_in_mask": "2.3",
    "many_tiny_fragments": "2.3",
    "touches_border": "2.3",
    "no_thumbnail": "-",
}

AREA_COLS = ["slide_area_mm2", "tissue_area_mm2", "tissue_fraction"]


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def is_true(v) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y", "t"}


def label_group(row) -> str:
    """IDH+ / IDH- for labelled train slides, 'test' for the unlabelled test split."""
    if str(row.get("split", "")).strip().lower() == "test":
        return "test"
    name = str(row.get("label_name", "")).strip()
    if name in {"IDH+", "IDH-"}:
        return name
    lab = str(row.get("label", "")).strip()
    if lab in {"1", "1.0"}:
        return "IDH+"
    if lab in {"0", "0.0"}:
        return "IDH-"
    return "unlabelled"


def resolve_mpp(row) -> tuple[float, str]:
    """mpp from the manifest; else estimate from objective power (10 um / objective)."""
    try:
        mpp = float(row.get("mpp"))
        if math.isfinite(mpp) and mpp > 0:
            return mpp, "manifest"
    except (TypeError, ValueError):
        pass
    try:
        obj = float(row.get("objective_power"))
        if math.isfinite(obj) and obj > 0:
            return 10.0 / obj, "objective_power"
    except (TypeError, ValueError):
        pass
    return float("nan"), "missing"


def ring_area(ring) -> float:
    """Shoelace formula: area of a closed ring of (x, y) points (pure-python fallback)."""
    a = np.asarray(ring, dtype=float)
    if len(a) < 3:
        return 0.0
    x, y = a[:, 0], a[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def read_polygons(geojson_path: Path) -> list[list]:
    """Return a list of polygons; each polygon = [exterior_ring, hole_ring, ...] in level-0 px.
    TRIDENT writes one Polygon feature per tissue piece; MultiPolygons are split into parts."""
    data = json.loads(Path(geojson_path).read_text())
    feats = data.get("features", []) if data.get("type") == "FeatureCollection" else [data]
    polys = []
    for f in feats:
        geom = f.get("geometry") if f.get("type") == "Feature" else f
        if not geom:
            continue
        if geom["type"] == "Polygon":
            polys.append(geom["coordinates"])
        elif geom["type"] == "MultiPolygon":
            polys.extend(geom["coordinates"])
    return [p for p in polys if p and len(p[0]) >= 3]


def polygon_area_px(poly) -> float:
    """Area of one polygon minus its holes, in level-0 pixels^2."""
    if HAVE_SHAPELY:
        g = _shapely_shape({"type": "Polygon", "coordinates": poly})
        if not g.is_valid:
            g = g.buffer(0)  # repairs self-intersections that contour tracing can produce
        return float(g.area)
    return max(0.0, ring_area(poly[0]) - sum(ring_area(h) for h in poly[1:]))


def rasterize(polys, scale_x: float, scale_y: float, size: tuple[int, int]) -> np.ndarray:
    """Draw the polygons (with holes) onto a boolean mask the size of the thumbnail.
    Each polygon is drawn in its own bounding-box crop and OR-ed in, so a polygon that sits inside
    another polygon's hole is not erased by that hole."""
    from PIL import Image, ImageDraw
    w, h = size
    mask = np.zeros((h, w), dtype=bool)
    for poly in polys:
        rings = [np.asarray(r, float) * [scale_x, scale_y] for r in poly]
        x0, y0 = np.floor(rings[0].min(0)).astype(int)
        x1, y1 = np.ceil(rings[0].max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1 + 1, w), min(y1 + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        tile = Image.new("L", (x1 - x0, y1 - y0), 0)
        d = ImageDraw.Draw(tile)
        d.polygon([tuple(p) for p in (rings[0] - [x0, y0])], fill=1)
        for hole in rings[1:]:
            if len(hole) >= 3:
                d.polygon([tuple(p) for p in (hole - [x0, y0])], fill=0)
        mask[y0:y1, x0:x1] |= np.asarray(tile, dtype=bool)
    return mask


def colour_stats(thumb_path: Path, polys, width: float, height: float, a) -> dict:
    """Colour checks on the thumbnail, inside and outside the tissue mask.

    HSV = hue (colour angle), saturation (how colourful), value (brightness).
      near-white : V > white_v and S < white_s           -> glass/background; inside the mask = Q2.1
      pen colour : hue in [pen_hue_min, pen_hue_max] deg (green..blue, not H&E pink/purple) and
                   S > pen_min_s, OR very dark (V < black_v, black marker)  -> Q2.3
      H&E-like   : hue >= he_hue_min or <= he_hue_max deg (pink/purple), S > he_min_s,
                   0.25 < V < 0.95.  Such pixels OUTSIDE the mask hint at missed tissue -> Q2.2
    """
    from PIL import Image
    img = Image.open(thumb_path).convert("RGB")
    scale_x, scale_y = img.width / width, img.height / height
    mask = rasterize(polys, scale_x, scale_y, img.size)
    hsv = np.asarray(img.convert("HSV"), dtype=float) / 255.0
    hue, sat, val = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]

    white = (val > a.white_v) & (sat < a.white_s)
    pen = (((hue >= a.pen_hue_min) & (hue <= a.pen_hue_max) & (sat > a.pen_min_s) & (val > a.black_v))
           | (val < a.black_v))
    he_like = (((hue >= a.he_hue_min) | (hue <= a.he_hue_max)) & (sat > a.he_min_s)
               & (val > 0.25) & (val < 0.95))

    n_in = int(mask.sum())
    n_total = mask.size
    denom_out = max(n_in, int(0.01 * n_total), 1)  # missed tissue relative to the detected tissue
    return {
        "thumb_mask_px": n_in,
        "mask_frac_thumb": n_in / n_total,
        "white_frac_in_mask": float(white[mask].mean()) if n_in else 0.0,
        "pen_frac_in_mask": float(pen[mask].mean()) if n_in else 0.0,
        "he_like_frac_in_mask": float(he_like[mask].mean()) if n_in else 0.0,
        "missed_tissue_ratio": float((he_like & ~mask).sum() / denom_out),
    }


def robust_z(x: pd.Series, mad_floor: float = 0.0) -> pd.Series:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD.
    Unlike mean/std it is not dragged around by the very outliers we are looking for.
    `mad_floor` stops near-identical slides (MAD ~ 0) from turning tiny differences into huge z."""
    med = x.median()
    mad = max((x - med).abs().median(), mad_floor)
    if not np.isfinite(mad) or mad == 0 or x.notna().sum() < 5:
        return pd.Series(0.0, index=x.index)
    return 0.6745 * (x - med) / mad


# ----------------------------------------------------------------------------------------------
# Per-slide measurement
# ----------------------------------------------------------------------------------------------
def measure_slide(row, paths, a) -> dict:
    sid = row["slide_id"]
    mpp, mpp_src = resolve_mpp(row)
    W, H = float(row.get("width", np.nan)), float(row.get("height", np.nan))
    out = {"slide_id": sid, "case_id": row.get("case_id", ""), "split": row.get("split", ""),
           "label_name": row.get("label_name", ""), "group": label_group(row),
           "mpp": mpp, "mpp_source": mpp_src, "width": W, "height": H}
    um2_to_mm2 = 1e-6
    px_to_mm2 = (mpp ** 2) * um2_to_mm2
    out["slide_area_mm2"] = W * H * px_to_mm2

    gj = paths["geojson_dir"] / f"{sid}.geojson"
    out["has_geojson"] = gj.exists()
    if not gj.exists():
        out.update(tissue_area_mm2=np.nan, tissue_fraction=np.nan, n_polygons=0, n_holes=0,
                   largest_polygon_frac=np.nan, n_tiny_polygons=0, bbox_coverage=np.nan,
                   touches_border=False)
        return out

    polys = read_polygons(gj)
    areas_px = np.array([polygon_area_px(p) for p in polys], dtype=float)
    areas_mm2 = areas_px * px_to_mm2
    total_mm2 = float(areas_mm2.sum())
    out["tissue_area_mm2"] = total_mm2
    out["tissue_fraction"] = total_mm2 / out["slide_area_mm2"] if out["slide_area_mm2"] > 0 else np.nan
    out["n_polygons"] = len(polys)
    out["n_holes"] = int(sum(len(p) - 1 for p in polys))
    out["largest_polygon_frac"] = float(areas_mm2.max() / total_mm2) if total_mm2 > 0 else 0.0
    out["n_tiny_polygons"] = int((areas_mm2 < a.tiny_mm2).sum())

    if polys:
        pts = np.concatenate([np.asarray(p[0], float) for p in polys])
        (xmin, ymin), (xmax, ymax) = pts.min(0), pts.max(0)
        out["bbox_coverage"] = float((xmax - xmin) * (ymax - ymin) / (W * H)) if W * H > 0 else np.nan
        mx, my = a.border_margin * W, a.border_margin * H
        out["touches_border"] = bool(xmin <= mx or ymin <= my or xmax >= W - mx or ymax >= H - my)
    else:
        out["bbox_coverage"] = 0.0
        out["touches_border"] = False

    thumb = paths["thumbs_dir"] / f"{sid}.jpg"
    out["has_thumbnail"] = thumb.exists()
    if thumb.exists() and W > 0 and H > 0:
        try:
            out.update(colour_stats(thumb, polys, W, H, a))
        except Exception as e:  # a corrupt jpg should not stop the whole QA
            print(f"WARN {sid}: colour check failed ({e})", flush=True)
            out["has_thumbnail"] = False
    return out


def add_flags(df: pd.DataFrame, a) -> pd.DataFrame:
    """Conservative heuristic flags. Each one is a reason to LOOK, not a verdict."""
    df = df.copy()
    df["tissue_fraction_robust_z"] = robust_z(df["tissue_fraction"], a.mad_floor)
    reasons = []
    for _, r in df.iterrows():
        f = []
        if not r.get("has_geojson", True):
            f.append("no_geojson")
        else:
            if r["n_polygons"] == 0:
                f.append("no_tissue")
            elif r["tissue_fraction"] < a.min_fraction:
                f.append("very_low_tissue")
            if r["tissue_fraction"] > a.max_fraction:
                f.append("very_high_tissue")
            z = r["tissue_fraction_robust_z"]
            if z < -a.z_thresh:
                f.append("low_tissue_outlier")
            if z > a.z_thresh:
                f.append("high_tissue_outlier")
            if r["n_tiny_polygons"] >= a.many_tiny:
                f.append("many_tiny_fragments")
            if r["touches_border"]:
                f.append("touches_border")
            if not r.get("has_thumbnail", False):
                f.append("no_thumbnail")
            else:
                if r.get("pen_frac_in_mask", 0) > a.pen_frac:
                    f.append("pen_colour_in_mask")
                if r.get("white_frac_in_mask", 0) > a.white_frac:
                    f.append("white_in_mask")
                if r.get("missed_tissue_ratio", 0) > a.missed_ratio:
                    f.append("possible_missed_tissue")
        reasons.append(f)
    df["flags"] = [";".join(f) for f in reasons]
    df["n_flags"] = [len(f) for f in reasons]
    df["questions"] = [";".join(sorted({FLAG_QUESTION[x] for x in f} - {"-"})) for f in reasons]
    return df


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1 (scalable)
    except TypeError:
        return ImageFont.load_default()


def wrap_flags(draw, flags: list[str], font, max_w: int, max_lines: int = 2) -> list[str]:
    """Pack flag names into at most `max_lines` caption lines that fit the tile width."""
    lines, cur = [], ""
    for f in flags:
        cand = f"{cur}, {f}" if cur else f
        if cur and draw.textlength(cand, font=font) > max_w:
            lines.append(cur)
            cur = f
        else:
            cur = cand
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] += " ..."
    return lines


def make_contact_sheets(df: pd.DataFrame, paths, out_dir: Path, per_sheet: int, cols: int,
                        tile_w: int = 360, tile_h: int = 270) -> list[Path]:
    """Grid of contour images. Flagged slides first (most flags first), red caption if flagged."""
    from PIL import Image, ImageDraw
    order = df.sort_values(["n_flags", "tissue_fraction"], ascending=[False, True])
    cap_h, font = 76, _font(13)
    sheets = []
    rows_list = list(order.itertuples(index=False))
    for s, start in enumerate(range(0, len(rows_list), per_sheet), start=1):
        chunk = rows_list[start:start + per_sheet]
        nrows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * tile_w, nrows * (tile_h + cap_h)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            x0, y0 = (i % cols) * tile_w, (i // cols) * (tile_h + cap_h)
            src = paths["contours_dir"] / f"{r.slide_id}.jpg"
            if not src.exists():
                src = paths["thumbs_dir"] / f"{r.slide_id}.jpg"
            if src.exists():
                im = Image.open(src).convert("RGB")
                im.thumbnail((tile_w - 6, tile_h - 6))
                sheet.paste(im, (x0 + (tile_w - im.width) // 2, y0 + (tile_h - im.height) // 2))
            else:
                draw.rectangle([x0 + 3, y0 + 3, x0 + tile_w - 3, y0 + tile_h - 3], fill=(200, 200, 200))
                draw.text((x0 + 10, y0 + tile_h // 2), "no contour image", fill="black", font=font)
            sid = r.slide_id if len(r.slide_id) <= 44 else r.slide_id[:41] + "..."
            colour = (200, 0, 0) if r.n_flags else (0, 0, 0)
            area = f"{r.tissue_area_mm2:.1f} mm2" if pd.notna(r.tissue_area_mm2) else "n/a"
            where = r.group if r.group == "test" else f"{r.split} | {r.group}"
            lines = [sid, f"{where} | tissue {area}"]
            lines += wrap_flags(draw, r.flags.split(";") if r.flags else ["no flags"], font, tile_w - 8)
            for k, line in enumerate(lines):
                draw.text((x0 + 4, y0 + tile_h + 2 + 18 * k), line, fill=colour, font=font)
            draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h + cap_h - 1], outline=(180, 180, 180))
        p = out_dir / f"contact_sheet_{s:02d}.jpg"
        sheet.save(p, quality=88)
        sheets.append(p)
    return sheets


def plot_area_by_label(df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [g for g in ["IDH+", "IDH-", "test", "unlabelled"] if (df["group"] == g).any()]
    colours = {"IDH+": "#c0392b", "IDH-": "#2e86c1", "test": "#7f8c8d", "unlabelled": "#aaaaaa"}
    data = [df.loc[df["group"] == g, "tissue_area_mm2"].dropna().values for g in groups]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.boxplot(data, showfliers=False, widths=0.5)
    ax.set_xticks(range(1, len(groups) + 1), [f"{g}\n(n={len(d)})" for g, d in zip(groups, data)])
    rng = np.random.default_rng(0)
    for i, (g, d) in enumerate(zip(groups, data), start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=14, alpha=0.7, color=colours[g])
    ax.set_ylabel("tissue area (mm$^2$)")
    ax.set_title("Segmented tissue area per slide")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def write_summary(df: pd.DataFrame, flagged: pd.DataFrame, sheets, a, out_path: Path) -> None:
    flag_counts = pd.Series([f for fl in df["flags"] for f in fl.split(";") if f]).value_counts()
    by_group = df.groupby("group")["tissue_area_mm2"].agg(["count", "median", "min", "max"]).round(2)
    lines = [
        "# Segmentation QA summary (R3)", "",
        f"- slides measured: **{len(df)}**  (geometry backend: {'shapely' if HAVE_SHAPELY else 'pure python'})",
        f"- slides with >=1 flag: **{len(flagged)}**",
        f"- contact sheets: {len(sheets)} ({', '.join(p.name for p in sheets)}) - flagged slides come first",
        f"- mpp source: {df['mpp_source'].value_counts().to_dict()}", "",
        "## Flag counts", "",
        "| flag | question | n slides |", "|---|---|---|",
    ]
    lines += [f"| {k} | {FLAG_QUESTION.get(k, '-')} | {v} |" for k, v in flag_counts.items()]
    if flag_counts.empty:
        lines.append("| (none) | | 0 |")
    lines += ["", "## Tissue area (mm^2) by group", "", "```", by_group.to_string(), "```"]
    lines += ["", "## Thresholds used", "", "```", json.dumps(vars(a), indent=1, default=str), "```", "",
              "## How to review (open the contact sheets, flagged slides are first and captioned in red)", "",
              "**Q2.1 Background detected as tissue?** Look at slides flagged `white_in_mask`, "
              "`very_high_tissue`, `high_tissue_outlier`. Does the green outline enclose empty glass, "
              "bubbles, or the slide edge? Note slide_id + what was included.",
              "",
              "**Q2.2 Tissue missed?** Look at `possible_missed_tissue`, `very_low_tissue`, "
              "`low_tissue_outlier`, `no_tissue`. Is there pink/purple tissue outside the outline "
              "(often pale/faint tissue, thin fragments, or tissue at the edge)?",
              "",
              "**Q2.3 Artifacts detected as tissue?** Look at `pen_colour_in_mask` (blue/green/black ink "
              "inside the outline), `touches_border` (label / scanner signature, e.g. a 'snowcat'-like logo, "
              "or slide edge), `many_tiny_fragments` (dust, debris, ink specks). Open the matching "
              "`thumbnails/<slide>.jpg` at full size when unsure.",
              "",
              "**Then:** also skim a few UNflagged sheets - the heuristics are deliberately conservative "
              "and will miss things. Record findings per question in the notebook; slides with pen marks "
              "go to the optional `--remove_penmarks` ablation (R3x reads `flagged_slides.csv`).",
              "",
              "Limitations: colour rules are coarse (faint pale tissue may count as near-white; dark "
              "dense tissue or black dust may count as 'pen'); `touches_border` also fires for large "
              "specimens that genuinely reach the scan edge."]
    out_path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=None, help="config.env (default: $IDH_CONFIG or ./config.env)")
    g = p.add_argument_group("thresholds (all heuristics, all conservative)")
    g.add_argument("--tiny_mm2", type=float, default=0.05, help="polygon smaller than this = tiny fragment")
    g.add_argument("--many_tiny", type=int, default=10, help="flag if >= this many tiny fragments")
    g.add_argument("--min_fraction", type=float, default=0.01, help="flag tissue fraction below this")
    g.add_argument("--max_fraction", type=float, default=0.85, help="flag tissue fraction above this")
    g.add_argument("--z_thresh", type=float, default=3.5, help="|robust z| of tissue fraction to flag")
    g.add_argument("--mad_floor", type=float, default=0.02,
                   help="minimum MAD of tissue fraction used in the robust z (needs >=5 slides)")
    g.add_argument("--border_margin", type=float, default=0.005, help="fraction of W/H counted as 'border'")
    g.add_argument("--pen_frac", type=float, default=0.02, help="flag if pen-coloured px in mask > this")
    g.add_argument("--white_frac", type=float, default=0.25, help="flag if near-white px in mask > this")
    g.add_argument("--missed_ratio", type=float, default=0.15,
                   help="flag if H&E-like px outside mask / mask px > this")
    g.add_argument("--pen_hue_min", type=float, default=60.0, help="pen hue range start (deg, green)")
    g.add_argument("--pen_hue_max", type=float, default=225.0, help="pen hue range end (deg, blue)")
    g.add_argument("--pen_min_s", type=float, default=0.30, help="pen min saturation (0-1)")
    g.add_argument("--black_v", type=float, default=0.15, help="value below this = black ink")
    g.add_argument("--white_v", type=float, default=0.86, help="near-white: value above this")
    g.add_argument("--white_s", type=float, default=0.10, help="near-white: saturation below this")
    g.add_argument("--he_hue_min", type=float, default=225.0, help="H&E-like hue >= this (purple)")
    g.add_argument("--he_hue_max", type=float, default=30.0, help="... or <= this (pink/red)")
    g.add_argument("--he_min_s", type=float, default=0.12, help="H&E-like min saturation")
    p.add_argument("--per_sheet", type=int, default=20)
    p.add_argument("--cols", type=int, default=5)
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    if a.config:
        os.environ["IDH_CONFIG"] = str(Path(a.config).resolve())
    paths = get_paths(load_config(a.config))
    out_dir = paths["seg_qa_dir"]
    if out_dir.exists():
        shutil.rmtree(out_dir)        # idempotent: we own this folder and rebuild it fully
    out_dir.mkdir(parents=True)

    man = load_manifest(paths["manifest"])
    man = man[man["readable"].map(is_true)].reset_index(drop=True)
    print(f"INFO {len(man)} readable slides in manifest; geometry backend = "
          f"{'shapely' if HAVE_SHAPELY else 'pure python'}", flush=True)

    rows = [measure_slide(r, paths, a) for r in man.to_dict("records")]
    df = add_flags(pd.DataFrame(rows), a)
    df.to_csv(out_dir / "seg_qa.csv", index=False)

    man_files = man.set_index("slide_id")["slide_file"]
    flagged = df[df["n_flags"] > 0].sort_values("n_flags", ascending=False)
    flagged = flagged.assign(slide_file=flagged["slide_id"].map(man_files))
    flagged = flagged.rename(columns={"flags": "reasons"})
    flagged[["slide_id", "reasons", "questions", "n_flags", "split", "label_name", "slide_file"]].to_csv(
        out_dir / "flagged_slides.csv", index=False)

    sheets = make_contact_sheets(df, paths, out_dir, a.per_sheet, a.cols)
    plot_area_by_label(df, out_dir / "tissue_area_by_label.png")
    write_summary(df, flagged, sheets, a, out_dir / "seg_qa_summary.md")

    missing = df.loc[~df["has_geojson"], "slide_id"].tolist()
    if missing:
        print(f"WARN {len(missing)} slides have no geojson (R2 incomplete?): {missing[:10]}", flush=True)
    print(f"INFO wrote {out_dir}: {len(df)} slides, {len(flagged)} flagged, {len(sheets)} contact sheets",
          flush=True)


if __name__ == "__main__":
    main()
