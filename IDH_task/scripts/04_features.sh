#!/usr/bin/env bash
# =================================================================================================
# R5 — Patch features with TRIDENT (--task feat)
#
# What this step does
#   Reads every patch listed in R4's coords h5 from the slide, and passes it through the
#   foundation model ENCODER (config.env; uni_v1 by default) to get one vector per patch
#   (uni_v1: 1024 numbers). A slide becomes a "bag" of n patch vectors, shape (n, d).
#
# Why
#   The model has learned from ~100M histology patches what tissue looks like, so its vectors
#   capture morphology far better than raw pixels; the small classifier later only learns IDH on top.
#   UNI is a GATED model on HuggingFace: you need (1) an account whose access request on
#   https://huggingface.co/MahmoodLab/UNI was approved, and (2) its token in HF_TOKEN.
#   huggingface_hub reads the HF_TOKEN environment variable directly (it has priority over any
#   saved login), so exporting it — via secrets.env, loaded by _lib.sh — is enough. We deliberately
#   do NOT run `huggingface-cli login`, which would write the shared token to ~/.cache on disk.
#   A preflight loads the encoder once before the long job, so an access problem fails in seconds
#   with a clear message instead of on the first slide. (Weights are cached after the first download.)
#
# Outputs (under $JOB_DIR/<MAG>x_<PATCH>px_<OVERLAP>px_overlap/)
#   features_<ENCODER>/<slide>.h5   `features` (n, d) float32 + `coords` (n, 2) — self-contained
#   $RESULTS/logs/04_features.log, $RESULTS/checks/R5_feats.txt
#
# How to check
#   Gate (checks/check_trident.py --stage feats) runs at the end: one h5 per slide, d the same for
#   all slides (1024 for uni_v1), n == number of coords of that slide, no NaN/Inf.
#
# How to resume
#   Rerun: bash scripts/04_features.sh — slides with an existing features h5 are skipped.
#   Out of GPU memory? lower BATCH_SIZE in config.env and rerun.
#   Changing ENCODER writes to a new features_<ENCODER>/ folder; nothing is overwritten.
#   Extra arguments are passed straight to TRIDENT's run_batch_of_slides.py, e.g. after a killed
#   run (stale .lock files make TRIDENT skip those slides as "locked"):
#       bash scripts/04_features.sh --clear_dead_locks
# =================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
STEP=04_features
STEP_LOG="$LOG_DIR/$STEP.log"

print_context
require_file "$TRIDENT_PY" "set TRIDENT_SRC in config.env"
require_file "$WSI_LIST" "run the R1 inventory step first"

# ---- preflight: can we load the encoder at all? ------------------------------------------------
log "preflight: loading encoder '$ENCODER' (downloads weights on first use)"
pre=0
run_and_tee "${STEP}_preflight" "$PY" - <<'PYEOF' || pre=$?
import os, sys
enc = os.environ["ENCODER"]
try:
    from trident.patch_encoder_models.load import encoder_factory
    model = encoder_factory(enc)
except Exception as e:
    has_tok = bool(os.environ.get("HF_TOKEN"))
    print(f"\nPREFLIGHT FAILED: could not load patch encoder '{enc}': {type(e).__name__}: {e}")
    print("  Most likely causes:")
    print(f"  - HF_TOKEN is {'set' if has_tok else 'NOT set'} in this shell."
          + ("" if has_tok else " Put `export HF_TOKEN=...` in secrets.env (see secrets.env.example)."))
    print("  - the token's HuggingFace account has not been granted access to this gated model")
    print("    (uni_v1: request access at https://huggingface.co/MahmoodLab/UNI and wait for approval).")
    print("  - no internet on this machine: download the checkpoint elsewhere and register its path in")
    print("    $TRIDENT_SRC/trident/patch_encoder_models/local_ckpts.json.")
    print("  We do NOT switch encoder automatically: a different encoder changes all results.")
    sys.exit(3)
print(f"PREFLIGHT OK: encoder {getattr(model, 'enc_name', enc)} loaded")
PYEOF
if [ "$pre" -ne 0 ]; then
    log "ERROR: encoder preflight failed (see message above); not starting feature extraction."
    exit "$pre"
fi

rc=0
run_and_tee "$STEP" "$PY" "$TRIDENT_PY" \
    --task feat \
    --wsi_dir "$DATA_DIR" \
    --search_nested \
    --custom_list_of_wsis "$WSI_LIST" \
    --job_dir "$JOB_DIR" \
    --patch_encoder "$ENCODER" \
    --mag "$MAG" \
    --patch_size "$PATCH" \
    --overlap "$OVERLAP" \
    --batch_size "$BATCH_SIZE" \
    --gpus "${GPU_ARGS[@]}" \
    --skip_errors \
    "$@" \
    || rc=$?
if [ "$rc" -ne 0 ]; then
    log "TRIDENT feature extraction exited with $rc — running the gate anyway to show what is missing."
fi

grc=0
run_and_tee "${STEP}_gate" "$PY" "$PROJECT_DIR/checks/check_trident.py" --stage feats || grc=$?
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$grc"
