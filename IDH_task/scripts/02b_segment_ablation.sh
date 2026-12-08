#!/usr/bin/env bash
# =================================================================================================
# R3x (optional) — Segmentation ablation: does --remove_penmarks fix the flagged slides?
#
# What this step does
#   Takes ONLY the slides that seg QA (R3) flagged in $RESULTS/seg_qa/flagged_slides.csv
#   (column slide_id), re-segments them with the SAME segmenter plus `--remove_penmarks`, into a
#   SEPARATE job dir (${JOB_DIR}_penmarks), and writes a before/after tissue-area table.
#
# Why
#   One change, measured. The main job dir is never touched, so the baseline stays intact and the
#   only difference between the two runs is the single flag. If the after/before area ratio drops
#   only on slides that had ink, and the contours look right, the flag helps; if it eats real
#   tissue, it does not. (Pen marks matter because ink-covered patches get embedded like tissue.)
#   `--remove_penmarks` runs an extra GrandQC model and removes only its PenMarking class (gentle).
#   The aggressive alternative is `--remove_artifacts`: keeps ONLY GrandQC "Normal Tissue", also
#   dropping folds, dark spots, bubbles and OUT-OF-FOCUS regions. Risk: a slide that reads soft at
#   low resolution can be classified out-of-focus and erased completely (TRIDENT then records
#   reason "artifact_removal_emptied_tissue" in wsi_states and the slide gets no patches).
#   NOTE (TRIDENT source): the GrandQC artifact model is always run on cuda:0 — it ignores
#   --gpus -1 — so this ablation needs a GPU. We refuse to run on CPU instead of erroring per slide.
#
# Outputs
#   ${JOB_DIR}_penmarks/contours/*.jpg, contours_geojson/*.geojson, wsi_states/  (same layout as R2)
#   $RESULTS/seg_qa_penmarks/wsi_list_flagged.csv     the subset list given to TRIDENT
#   $RESULTS/seg_qa_penmarks/area_before_after.csv    slide_id, area_before_px, area_after_px, ratio
#   $RESULTS/checks/R3x_seg_penmarks.txt              gate result (same checks as R2)
#
# How to check
#   Gate output (PASS/FAIL). Then open contours/<id>.jpg side by side in both job dirs and read the
#   area table: ratio < 1 means tissue (hopefully ink) was removed; ratio near 0 means it erased the slide.
#
# How to resume
#   Rerun: bash scripts/02b_segment_ablation.sh  (TRIDENT skips slides already segmented in
#   ${JOB_DIR}_penmarks). Delete that folder to start the ablation over.
#   This step does NOT change the main pipeline; to adopt the flag, rerun R2 with it deliberately.
#   Extra arguments are passed straight to TRIDENT's run_batch_of_slides.py, e.g. after a killed
#   run (stale .lock files make TRIDENT skip those slides as "locked"):
#       bash scripts/02b_segment_ablation.sh --clear_dead_locks
# =================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
STEP=02b_segment_ablation
STEP_LOG="$LOG_DIR/$STEP.log"

FLAGGED="$RESULTS/seg_qa/flagged_slides.csv"
ABL_JOB="${JOB_DIR}_penmarks"
OUT_DIR="$RESULTS/seg_qa_penmarks"
SUB_LIST="$OUT_DIR/wsi_list_flagged.csv"

print_context
if [ ! -s "$FLAGGED" ]; then
    log "No flagged slides file ($FLAGGED missing or empty) — nothing to ablate. Skipping (OK)."
    exit 0
fi
if [ "$GPUS" = "-1" ]; then
    log "No GPU (GPUS=-1). The GrandQC pen-mark model only runs on cuda:0 in TRIDENT — skipping (OK)."
    exit 0
fi
require_file "$TRIDENT_PY" "set TRIDENT_SRC in config.env"
require_file "$WSI_LIST" "run the R1 inventory step first"
mkdir -p "$OUT_DIR" "$ABL_JOB"

# Build the subset list: flagged slide_id -> manifest slide_file -> matching row of wsi_list_all
# (keeps the same relative path and mpp the main run used).
n_sub=$("$PY" - "$FLAGGED" "$RESULTS/manifest.csv" "$WSI_LIST" "$SUB_LIST" <<'PYEOF'
import csv, os, sys
flagged_csv, manifest_csv, wsi_list, out = sys.argv[1:5]
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
with open(flagged_csv, newline="") as f:
    flagged = [r["slide_id"].strip() for r in csv.DictReader(f) if (r.get("slide_id") or "").strip()]
slide_file = {}
if os.path.isfile(manifest_csv):
    with open(manifest_csv, newline="") as f:
        slide_file = {r["slide_id"]: r.get("slide_file", "") for r in csv.DictReader(f)}
with open(wsi_list, newline="") as f:
    reader = csv.DictReader(f)
    fields, rows = reader.fieldnames, list(reader)
by_wsi = {r["wsi"]: r for r in rows}
by_stem = {stem(r["wsi"]): r for r in rows}
keep, seen = [], set()
for sid in flagged:
    sf = slide_file.get(sid, "")
    row = by_wsi.get(sf) or by_stem.get(stem(sf) if sf else sid) or by_stem.get(sid)
    if row is None:
        print(f"WARNING: flagged slide {sid} not found in {wsi_list}; skipped", file=sys.stderr)
    elif row["wsi"] not in seen:
        seen.add(row["wsi"]); keep.append(row)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(keep)
print(len(keep))
PYEOF
)
if [ "${n_sub:-0}" -eq 0 ]; then
    log "Flagged file lists no slide present in $WSI_LIST — nothing to ablate. Skipping (OK)."
    exit 0
fi
log "Re-segmenting $n_sub flagged slide(s) with --remove_penmarks into $ABL_JOB"

rc=0
run_and_tee "$STEP" "$PY" "$TRIDENT_PY" \
    --task seg \
    --wsi_dir "$DATA_DIR" \
    --search_nested \
    --custom_list_of_wsis "$SUB_LIST" \
    --job_dir "$ABL_JOB" \
    --segmenter "$SEGMENTER" \
    --remove_penmarks \
    --gpus "${GPU_ARGS[@]}" \
    --skip_errors \
    "$@" \
    || rc=$?

grc=0
run_and_tee "${STEP}_gate" "$PY" "$PROJECT_DIR/checks/check_trident.py" --stage seg \
    --job_dir "$ABL_JOB" --list "$SUB_LIST" --node R3x_seg_penmarks || grc=$?

# Before/after tissue area (level-0 pixels^2, from the GeoJSON polygons; outer rings minus holes).
"$PY" - "$SUB_LIST" "$JOB_DIR" "$ABL_JOB" "$OUT_DIR/area_before_after.csv" <<'PYEOF'
import csv, json, os, sys
sub_list, before_dir, after_dir, out = sys.argv[1:5]
def ring_area(r):
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1, *_), (x2, y2, *_) in zip(r, r[1:] + r[:1]))) / 2.0
def poly_area(rings):
    return ring_area(rings[0]) - sum(ring_area(h) for h in rings[1:]) if rings else 0.0
def area(fp):
    if not os.path.isfile(fp):
        return None
    tot = 0.0
    for feat in json.load(open(fp)).get("features", []):
        g = feat.get("geometry") or {}
        if g.get("type") == "Polygon":
            tot += poly_area(g["coordinates"])
        elif g.get("type") == "MultiPolygon":
            tot += sum(poly_area(p) for p in g["coordinates"])
    return tot
rows = []
with open(sub_list, newline="") as f:
    for r in csv.DictReader(f):
        sid = os.path.splitext(os.path.basename(r["wsi"]))[0]
        b = area(os.path.join(before_dir, "contours_geojson", sid + ".geojson"))
        a = area(os.path.join(after_dir, "contours_geojson", sid + ".geojson"))
        ratio = (a / b) if (a is not None and b) else ""
        rows.append({"slide_id": sid, "area_before_px": b if b is not None else "",
                     "area_after_px": a if a is not None else "",
                     "ratio_after_over_before": f"{ratio:.3f}" if ratio != "" else ""})
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["slide_id"]); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"  {r['slide_id']}: before={r['area_before_px']} after={r['area_after_px']} ratio={r['ratio_after_over_before']}")
print(f"wrote {out}")
PYEOF

if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$grc"
