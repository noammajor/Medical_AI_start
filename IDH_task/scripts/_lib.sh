# shellcheck shell=bash
# scripts/_lib.sh — shared helper, `source`d by every scripts/0*.sh (do not run it directly).
#
# What it does, in order:
#   1. strict mode (set -euo pipefail): stop on the first error / unset variable / failed pipe stage
#   2. finds the project folder (the parent of scripts/)
#   3. loads the config: $IDH_CONFIG if set (smoke test uses this), else <project>/config.env.
#      Every variable is exported (set -a) so the python checks we launch see the same values,
#      and IDH_CONFIG is exported so src/common.py reads the very same file.
#   4. loads secrets.env (HF_TOKEN) if present — the token is never printed
#   5. activates the conda env ($VENV); stops if it does not exist
#   6. resolves GPUS=auto (0 if `nvidia-smi -L` works, else -1 = CPU) and
#      SEGMENTER=auto (hest on GPU, otsu on CPU)
#   7. defines log() and run_and_tee() (writes $RESULTS/logs/<step>.log)
# Works with bash 3.2 (macOS) and bash 4/5 (Linux).

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${IDH_CONFIG:-$PROJECT_DIR/config.env}"
if [ ! -f "$CONFIG" ]; then
    echo "ERROR: config file not found: $CONFIG" >&2
    exit 1
fi
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"   # absolute, for python children
export IDH_CONFIG="$CONFIG"

set -a
# shellcheck disable=SC1090
source "$CONFIG"
set +a

# ---- secrets (HF_TOKEN). Never echo the value. -------------------------------------------------
for _sec in "${WORK_ROOT:-}/secrets.env" "$PROJECT_DIR/secrets.env"; do
    if [ -f "$_sec" ]; then
        set -a
        # shellcheck disable=SC1090
        source "$_sec"
        set +a
        break
    fi
done
unset _sec

# ---- environment (conda env at $VENV) ------------------------------------------------------
# A conda env has no bin/activate of its own, so: use `conda activate` when conda is available,
# and in every case put $VENV/bin first on PATH and call the env's python by its full path.
# That way no step can silently run with the base/system python.
if [ -n "${VENV:-}" ] && [ -x "$VENV/bin/python" ]; then
    set +u                      # conda's shell hooks touch unset variables
    if [ -n "${CONDA_EXE:-}" ] || command -v conda >/dev/null 2>&1; then
        eval "$("${CONDA_EXE:-conda}" shell.bash hook 2>/dev/null)" && conda activate "$VENV" 2>/dev/null || true
    fi
    set -u
    export PATH="$VENV/bin:$PATH"
    PY="$VENV/bin/python"
    _VENV_MSG="env: $VENV"
else
    echo "ERROR: environment '${VENV:-<unset>}' not found — run: bash scripts/00_setup_env.sh" >&2
    exit 1
fi
export PYTHONUNBUFFERED=1       # live output through tee

# ---- GPU / segmenter auto-resolution -----------------------------------------------------------
if [ "${GPUS:-auto}" = "auto" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        GPUS=0
    else
        GPUS=-1
    fi
fi
if [ "${SEGMENTER:-auto}" = "auto" ]; then
    if [ "$GPUS" = "-1" ]; then SEGMENTER=otsu; else SEGMENTER=hest; fi
fi
export GPUS SEGMENTER
# GPUS may list several devices ("0 1"); TRIDENT's --gpus takes them as separate words.
read -r -a GPU_ARGS <<< "$GPUS"

# ---- logging ------------------------------------------------------------------------------------
LOG_DIR="$RESULTS/logs"
mkdir -p "$LOG_DIR"

log() {
    local line
    line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "$line"
    if [ -n "${STEP_LOG:-}" ]; then echo "$line" >> "$STEP_LOG"; fi
}

# run_and_tee <step> <command...>
#   Runs the command, shows its output live AND appends it to $RESULTS/logs/<step>.log.
#   Returns the command's exit code (not tee's). Does not abort the script by itself, so the
#   caller can still run the gate and print a helpful message.
run_and_tee() {
    local step="$1"; shift
    local logfile="$LOG_DIR/$step.log"
    local rc
    {
        echo "===== $(date '+%Y-%m-%d %H:%M:%S') ====="
        printf 'cmd:'; printf ' %q' "$@"; echo
    } >> "$logfile"
    log "running ($step): $*"
    set +e
    "$@" 2>&1 | tee -a "$logfile"
    rc=${PIPESTATUS[0]}
    set -e
    log "$step exited with code $rc (log: $logfile)"
    return "$rc"
}

require_file() {   # require_file <path> <hint>
    if [ ! -e "$1" ]; then
        log "ERROR: missing $1 — $2"
        exit 1
    fi
}

print_context() {  # one-time summary at the top of each step (no secrets)
    log "project: $PROJECT_DIR"
    log "config:  $CONFIG"
    log "$_VENV_MSG"
    log "python:  $(command -v "$PY")"
    log "GPUS=$GPUS  SEGMENTER=$SEGMENTER  ENCODER=${ENCODER:-}  MAG=${MAG:-}  PATCH=${PATCH:-}  OVERLAP=${OVERLAP:-}"
    if [ -n "${HF_TOKEN:-}" ]; then log "HF_TOKEN: set (value hidden)"; else log "HF_TOKEN: not set"; fi
}

TRIDENT_PY="$TRIDENT_SRC/run_batch_of_slides.py"
WSI_LIST="$RESULTS/wsi_list_all.csv"
