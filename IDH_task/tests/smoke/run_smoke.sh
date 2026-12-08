#!/usr/bin/env bash
# =============================================================================================
# Local smoke test (B9) — runs the WHOLE pipeline on a tiny fake dataset on this laptop (CPU).
# Purpose: prove every script + gate works end to end BEFORE spending time on the remote GPU.
# Labels are fake and slides are duplicated, so metrics are meaningless — only PASS/FAIL matters.
#
#   bash tests/smoke/run_smoke.sh            # build fixture + run everything (~15-40 min on CPU)
#   bash tests/smoke/run_smoke.sh --from lr  # resume
#
# Needs: .venv_local (pip install TRIDENT + requirements.txt), tests/smoke/raw_slides/*.svs,
#        TRIDENT source (default ~/Downloads/TRIDENT-main; override TRIDENT_SRC_LOCAL=...).
# Output: tests/smoke/work/results/  (gates in results/checks/, summary in checks_summary.md)
# =============================================================================================
set -euo pipefail
SMOKE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SMOKE_ROOT/../.." && pwd)"
export SMOKE_ROOT PROJECT_ROOT
export TRIDENT_SRC_LOCAL="${TRIDENT_SRC_LOCAL:-$HOME/Downloads/TRIDENT-main}"
export IDH_CONFIG="$SMOKE_ROOT/config.smoke.env"

[ -d "$SMOKE_ROOT/data" ] || bash "$SMOKE_ROOT/make_fixture.sh"
# Fixture has no train/test overlap issues and tiny N, so the count checks are disabled
# (EXPECT_*=-1 in config.smoke.env). ABMIL runs with its defaults (CPU: a few minutes).
bash "$PROJECT_ROOT/scripts/run_all.sh" "$@" 2>&1 | tee "$SMOKE_ROOT/smoke_report.txt"
