#!/usr/bin/env bash
# =================================================================================================
# R2 — Tissue segmentation with TRIDENT (--task seg)
#
# What this step does
#   For every slide in results/wsi_list_all.csv, TRIDENT reads a low-resolution level of the slide,
#   predicts a tissue-vs-background mask and saves it as polygons.
#
# Why
#   Most of a WSI is empty glass. Patching (next step) only tiles inside these polygons, so a bad
#   mask means background patches (noise) or missing tissue (lost signal).
#   Segmenter: `hest` (a deep model, TRIDENT's default) on GPU; `otsu` (classic intensity
#   threshold, no model, CPU-only) when no GPU is visible. Chosen by SEGMENTER in config.env
#   (auto). `--gpus -1` + `otsu` is the correct CPU combination: TRIDENT always runs otsu on CPU.
#   `--seg_conf_thresh` only matters for model segmenters (hest/grandqc); we keep its default 0.5
#   (lower it, e.g. 0.4, only if R3 QA shows missed faint tissue).
#
# Outputs (under $JOB_DIR)
#   contours_geojson/<slide>.geojson   tissue polygons (open them in QuPath)
#   contours/<slide>.jpg               thumbnail with the contour drawn — look at these!
#   thumbnails/<slide>.jpg             plain thumbnail
#   wsi_states/<slide>__<hash>.json    per-slide status (completed / error + message)
#   $RESULTS/logs/02_segment.log       full console output
#   $RESULTS/checks/R2_seg.txt         gate result
#
# How to check
#   The gate (checks/check_trident.py --stage seg) runs automatically at the end and prints
#   PASS/FAIL lines: one geojson + contour jpg per slide, no slide errored, every slide has tissue.
#   Then look at contours/*.jpg yourself (R3 seg QA ranks which ones to look at first).
#
# How to resume
#   Just rerun:  bash scripts/02_segment.sh
#   TRIDENT skips every slide whose contours/<slide>.jpg already exists. To redo one slide, delete
#   its contours/<slide>.jpg (and geojson) and rerun.
#   Extra arguments are passed straight to TRIDENT's run_batch_of_slides.py, e.g. after a killed
#   run (stale .lock files make TRIDENT skip those slides as "locked"):
#       bash scripts/02_segment.sh --clear_dead_locks
# =================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
STEP=02_segment
STEP_LOG="$LOG_DIR/$STEP.log"

print_context
require_file "$TRIDENT_PY" "set TRIDENT_SRC in config.env (run scripts/00_setup_env.sh)"
require_file "$WSI_LIST" "run the R1 inventory step first (src/inventory.py)"
mkdir -p "$JOB_DIR"

# Flag notes (verified in TRIDENT run_batch_of_slides.py / trident/IO.py):
#   --custom_list_of_wsis  only these slides; column `wsi` = path RELATIVE to --wsi_dir
#                          (e.g. train/IDH+/TCGA-...svs), optional `mpp` column overrides the
#                          slide's own metadata. A listed file that does not exist aborts the whole
#                          run (it is NOT silently skipped).
#   --search_nested        lets TRIDENT walk subfolders. With a custom list the relative paths are
#                          used directly, so it is redundant here but documents the nested layout.
#   --skip_errors          a slide that crashes is recorded in wsi_states/ and the job continues;
#                          the gate then fails and lists it with its error message.
rc=0
run_and_tee "$STEP" "$PY" "$TRIDENT_PY" \
    --task seg \
    --wsi_dir "$DATA_DIR" \
    --search_nested \
    --custom_list_of_wsis "$WSI_LIST" \
    --job_dir "$JOB_DIR" \
    --segmenter "$SEGMENTER" \
    --gpus "${GPU_ARGS[@]}" \
    --skip_errors \
    "$@" \
    || rc=$?
if [ "$rc" -ne 0 ]; then
    log "TRIDENT segmentation exited with $rc — running the gate anyway to show what is missing."
fi

grc=0
run_and_tee "${STEP}_gate" "$PY" "$PROJECT_DIR/checks/check_trident.py" --stage seg || grc=$?
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$grc"
