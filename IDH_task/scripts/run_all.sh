#!/usr/bin/env bash
# =============================================================================================
# run_all.sh — runs the whole RUN graph (graph.md §2) in order, gate after gate.
#
#   bash scripts/run_all.sh                 # everything (after 00_setup_env.sh was run once)
#   bash scripts/run_all.sh --from coords   # resume from a step (earlier outputs are reused)
#   bash scripts/run_all.sh --only seg_qa   # run a single step
#   bash scripts/run_all.sh --list          # show steps
#   options: --no_abmil   skip the optional ABMIL comparison (R7b)
#            --ablation   also run the optional --remove_penmarks segmentation ablation (R3x, GPU only)
#            --keep_going continue after a failed gate (default: stop at the first FAIL)
#
# Every step ends with a gate that writes results/checks/<node>.txt. If a gate FAILs, fix that
# step only and re-run with --from <step>. TRIDENT steps are resumable: finished slides are skipped.
# Long run? Use `tmux` or `nohup bash scripts/run_all.sh > run_all.log 2>&1 &` so a dropped
# SSH connection does not kill it.
# =============================================================================================
STEPS=(env inventory seg seg_qa ablation coords patch_stats feats embed lr abmil predict notebook collect)
if [ "${1:-}" = "--list" ]; then printf '%s\n' "${STEPS[@]}"; exit 0; fi   # before _lib.sh: no side effects

# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"
cd "$PROJECT_DIR"

FROM=""; ONLY=""; NO_ABMIL=0; ABLATION=0; KEEP_GOING=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --no_abmil) NO_ABMIL=1; shift ;;
    --ablation) ABLATION=1; shift ;;
    --keep_going) KEEP_GOING=1; shift ;;
    --list) printf '%s\n' "${STEPS[@]}"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

# Each step = (command) ; the gate is part of the command so a step "passes" only if its gate passes.
step_cmd() {
  case "$1" in
    env)         $PY checks/check_env.py ;;
    inventory)   run_and_tee inventory $PY src/inventory.py \
                   && $PY checks/check_manifest.py --expect_train "$EXPECT_TRAIN" --expect_pos "$EXPECT_POS" \
                        --expect_neg "$EXPECT_NEG" --expect_test "$EXPECT_TEST" ;;
    seg)         bash scripts/02_segment.sh ;;
    seg_qa)      run_and_tee seg_qa $PY src/seg_qa.py && $PY checks/check_seg_qa.py ;;
    ablation)    if [ "$ABLATION" = 1 ]; then bash scripts/02b_segment_ablation.sh; else log "skip ablation (use --ablation)"; fi ;;
    coords)      bash scripts/03_coords.sh ;;
    patch_stats) run_and_tee patch_stats $PY src/patch_stats.py && $PY checks/check_patch_stats.py ;;
    feats)       bash scripts/04_features.sh ;;
    embed)       run_and_tee embed $PY src/aggregate_tsne.py && $PY checks/check_embeddings.py ;;
    lr)          run_and_tee lr $PY src/train_classifier.py && $PY checks/check_classifier.py ;;
    abmil)       if [ "$NO_ABMIL" = 1 ]; then log "skip ABMIL (--no_abmil)"; else
                   run_and_tee abmil $PY src/train_abmil.py && $PY checks/check_abmil.py; fi ;;
    predict)     run_and_tee predict $PY src/predict_test.py && $PY checks/check_predictions.py --expect_n "$EXPECT_TEST" ;;
    notebook)    run_and_tee notebook jupyter nbconvert --to notebook --execute \
                   --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=python3 --output-dir "$RESULTS/notebook" \
                   notebook/IDH_pipeline.ipynb \
                 && jupyter nbconvert --to html --output-dir "$RESULTS/notebook" "$RESULTS/notebook/IDH_pipeline.ipynb" \
                 && $PY checks/check_notebook.py --executed "$RESULTS/notebook/IDH_pipeline.ipynb" ;;
    collect)     $PY checks/collect_checks.py ;;
    *) echo "unknown step $1" >&2; return 2 ;;
  esac
}

print_context
started=0; [ -z "$FROM" ] && started=1
FAILED=()
for s in "${STEPS[@]}"; do
  if [ -n "$ONLY" ] && [ "$s" != "$ONLY" ]; then continue; fi
  if [ -z "$ONLY" ] && [ "$started" = 0 ]; then
    if [ "$s" = "$FROM" ]; then started=1; else continue; fi
  fi
  log "==================== step: $s ===================="
  t0=$(date +%s)
  set +e; step_cmd "$s"; rc=$?; set -e
  log "step $s finished rc=$rc in $(( $(date +%s) - t0 ))s"
  if [ "$rc" != 0 ]; then
    FAILED+=("$s")
    log "GATE FAIL at step '$s'. Look at $RESULTS/checks/ and $RESULTS/logs/$s.log, fix, then: bash scripts/run_all.sh --from $s"
    [ "$KEEP_GOING" = 1 ] || break
  fi
done

if [ "$started" = 0 ] && [ -z "$ONLY" ]; then echo "unknown --from step '$FROM' (see --list)" >&2; exit 2; fi
if [ ${#FAILED[@]} -gt 0 ]; then log "FAILED steps: ${FAILED[*]}"; exit 1; fi
log "all requested steps passed. Deliverables: $RESULTS/predictions_test.csv, $RESULTS/notebook/IDH_pipeline.html"
