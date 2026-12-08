#!/usr/bin/env bash
# =============================================================================================
# R0 — environment setup (run once on the remote machine)
#
# What:  checks the output drive, creates $OUT_ROOT, an isolated conda env at $VENV, clones TRIDENT into
#        $VENV/src, installs TRIDENT + our requirements (all downloads cached inside $VENV/cache),
#        then runs checks/check_env.py (gate R0_env).
# Why:   the machine is shared (PDF "Technical Notes"): we work only inside our own folder and
#        install packages only inside our own environment, never system-wide.
# Out:   $VENV, $RESULTS/env_report.txt, $RESULTS/checks/R0_env.txt
# Rerun: safe — existing env / clone are reused.
# =============================================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$HERE/config.env"
[ -f "$HERE/secrets.env" ] && source "$HERE/secrets.env"

# Outputs go to the Expansion drive. Never create its lab folder ourselves: if the drive is not
# mounted, `mkdir -p` would silently write everything onto the system disk instead.
OUT_PARENT="$(dirname "$OUT_ROOT")"
if [ ! -d "$OUT_PARENT" ]; then
  echo "[setup] ERROR: $OUT_PARENT does not exist — is the Expansion drive mounted? (check: df -h | grep -i expansion)" >&2; exit 1
fi
if ! touch "$OUT_PARENT/.write_test_$$" 2>/dev/null; then
  echo "[setup] ERROR: no write permission in $OUT_PARENT" >&2; exit 1
fi
rm -f "$OUT_PARENT/.write_test_$$"
mkdir -p "$WORK_ROOT" "$OUT_ROOT" "$JOB_DIR" "$RESULTS/logs"
echo "[setup] code: $WORK_ROOT   outputs: $OUT_ROOT"

echo "[setup] project dir: $HERE   (config WORK_ROOT=$WORK_ROOT)"
if [ "$(cd "$HERE" && pwd)" != "$(mkdir -p "$WORK_ROOT" && cd "$WORK_ROOT" && pwd)" ]; then
  echo "[setup] WARNING: this folder is not WORK_ROOT. Either move it to $WORK_ROOT or edit WORK_ROOT in config.env."
fi

# 1) Conda env (the lab machine uses conda for everything). TRIDENT needs Python 3.10–3.12; we pin 3.11.
#    `conda create -p` puts the env in a folder we choose (inside this project), not in conda's shared envs/.
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
for c in "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" /opt/conda/bin/conda; do
  [ -n "$CONDA_BIN" ] && break; [ -x "$c" ] && CONDA_BIN="$c"
done
if [ -z "$CONDA_BIN" ]; then
  echo "[setup] ERROR: conda not found. Open a terminal where 'conda --version' works (or set CONDA_EXE)." >&2; exit 1
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "[setup] creating conda env at $VENV (python 3.11) with $CONDA_BIN"
  # conda's package downloads go to a temporary folder next to the env (not the shared conda cache),
  # removed once the env exists (files in the env are hard links/copies, so removing it is safe).
  # Subshell: conda's own cache (XDG_CACHE_HOME) also goes there, so nothing is written into $VENV
  # before conda creates it (conda refuses a non-empty target folder).
  CONDA_TMP="$WORK_ROOT/.conda_pkgs_tmp"
  ( export CONDA_PKGS_DIRS="$CONDA_TMP/pkgs" XDG_CACHE_HOME="$CONDA_TMP/xdg"
    "$CONDA_BIN" create -y -p "$VENV" python=3.11 pip )
  rm -rf "$CONDA_TMP"
fi
PY="$VENV/bin/python"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TRIDENT_HOME" "$PIP_CACHE_DIR" "$MPLCONFIGDIR"
echo "[setup] all downloads are cached inside the env: $XDG_CACHE_HOME"
"$PY" -m pip install -q --upgrade pip

# 2) TRIDENT source (we call its run_batch_of_slides.py). Clone once; record the commit for reproducibility.
if [ ! -f "$TRIDENT_SRC/run_batch_of_slides.py" ]; then
  echo "[setup] cloning TRIDENT into $TRIDENT_SRC"
  mkdir -p "$(dirname "$TRIDENT_SRC")"
  git clone https://github.com/mahmoodlab/TRIDENT.git "$TRIDENT_SRC"
fi
# Pin the exact version our scripts and gates were tested against (wsi_states format, flags, h5 attrs
# can change between TRIDENT versions; the v0.3.2 tag is older than what we used).
if [ -n "${TRIDENT_COMMIT:-}" ] && [ -d "$TRIDENT_SRC/.git" ]; then
  ( cd "$TRIDENT_SRC" && { git cat-file -e "$TRIDENT_COMMIT^{commit}" 2>/dev/null || git fetch -q origin; } \
      && git checkout -q "$TRIDENT_COMMIT" ) \
    || { echo "[setup] ERROR: could not check out TRIDENT_COMMIT=$TRIDENT_COMMIT in $TRIDENT_SRC" >&2; exit 1; }
  echo "[setup] TRIDENT pinned to $TRIDENT_COMMIT"
fi
( cd "$TRIDENT_SRC" && git rev-parse HEAD 2>/dev/null || echo "no-git" ) > "$RESULTS/trident_commit.txt"

# 3) Install TRIDENT (editable) + our requirements, inside the env only.
"$PY" -m pip install -q -e "$TRIDENT_SRC" 2>&1 | tee "$RESULTS/logs/00_pip_trident.log" | tail -5
"$PY" -m pip install -q -r "$HERE/requirements.txt" 2>&1 | tee "$RESULTS/logs/00_pip_reqs.log" | tail -5

# 4) Gate.
cd "$HERE"
"$PY" checks/check_env.py "$@"
