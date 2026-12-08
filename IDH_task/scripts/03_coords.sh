#!/usr/bin/env bash
# =================================================================================================
# R4 — Patch coordinates with TRIDENT (--task coords)
#
# What this step does
#   Tiles the tissue polygons from R2 into a grid of square patches of PATCH pixels at MAG
#   magnification (from config.env: 256 px at 20x, no overlap) and saves the top-left corner of
#   every patch. Only coordinates are stored, not images — pixels are read again in R5.
#
# Why 256 px at 20x
#   20x is about 0.5 µm per pixel, so a 256 px patch covers ~128 µm x 128 µm of tissue: a few dozen
#   cells plus their arrangement. That is exactly the resolution UNI (uni_v1) was trained on, and a
#   foundation model works best on inputs that look like its training data. Different patch size
#   or magnification = different field of view = features the model has not learned.
#   TRIDENT converts per slide: on a 40x-native slide a 256px@20x patch is 512 px at level 0
#   (attr `patch_size_level0` in the h5). `coords` are always level-0 pixel positions.
#
# Pitfall
#   The output folder is named ONLY from mag/patch/overlap: $JOB_DIR/20x_256px_0px_overlap/.
#   It does not record the segmenter or anything else. If you re-segment (e.g. different
#   segmenter) without deleting this folder, TRIDENT skips every slide that already has an h5
#   and you silently keep the OLD patches. After changing segmentation, delete this folder.
#
# Outputs (under $JOB_DIR/<MAG>x_<PATCH>px_<OVERLAP>px_overlap/)
#   patches/<slide>_patches.h5      dataset `coords` (n, 2) + attrs patch_size, target_magnification,
#                                   overlap, level0_magnification, patch_size_level0, ...
#   visualization/<slide>.jpg       thumbnail with the patch grid on top
#   $RESULTS/logs/03_coords.log, $RESULTS/checks/R4_coords.txt
#
# How to check
#   Gate (checks/check_trident.py --stage coords) runs at the end: one h5 per slide, n_patches > 0
#   for every slide (slides with 0 are listed with the reason from wsi_states), shape (n, 2),
#   attrs match config. Look at a few visualization/*.jpg: the grid should cover tissue only.
#
# How to resume
#   Rerun: bash scripts/03_coords.sh — slides that already have patches/<slide>_patches.h5 are
#   skipped. Needs R2 done: a slide without geojson is skipped ("geojson_not_found").
#   Extra arguments are passed straight to TRIDENT's run_batch_of_slides.py, e.g. after a killed
#   run (stale .lock files make TRIDENT skip those slides as "locked"):
#       bash scripts/03_coords.sh --clear_dead_locks
# =================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
STEP=03_coords
STEP_LOG="$LOG_DIR/$STEP.log"

print_context
require_file "$TRIDENT_PY" "set TRIDENT_SRC in config.env"
require_file "$WSI_LIST" "run the R1 inventory step first"
require_file "$JOB_DIR/contours_geojson" "run scripts/02_segment.sh first"

rc=0
run_and_tee "$STEP" "$PY" "$TRIDENT_PY" \
    --task coords \
    --wsi_dir "$DATA_DIR" \
    --search_nested \
    --custom_list_of_wsis "$WSI_LIST" \
    --job_dir "$JOB_DIR" \
    --mag "$MAG" \
    --patch_size "$PATCH" \
    --overlap "$OVERLAP" \
    --gpus "${GPU_ARGS[@]}" \
    --skip_errors \
    "$@" \
    || rc=$?
if [ "$rc" -ne 0 ]; then
    log "TRIDENT coords exited with $rc — running the gate anyway to show what is missing."
fi

grc=0
run_and_tee "${STEP}_gate" "$PY" "$PROJECT_DIR/checks/check_trident.py" --stage coords || grc=$?
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$grc"
