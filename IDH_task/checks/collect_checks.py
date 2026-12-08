"""Merge every gate file results/checks/<node>.txt into one table (code node, no judgment).

Output: results/checks_summary.md with rows  node | requirement | verdict | evidence,
in RUN-graph order. Expected gates that have no file are listed as `unresolved` so missing
evidence stays visible. Bring this file back to update checks.md in the repo.
Exit code: 0 if every present gate passed, 1 otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import get_paths  # noqa: E402

ORDER = ["R0_env", "R1_manifest", "R2_seg", "R3_seg_qa", "R3x_seg_penmarks", "R4_coords",
         "R4b_patch_stats", "R5_feats", "R6_embeddings", "R7_classifier", "R7b_abmil",
         "R8_predictions", "R9_notebook"]
OPTIONAL = {"R3x_seg_penmarks", "R7b_abmil"}

paths = get_paths()
cdir = paths["checks_dir"]
rows, bad = [], False
for node in ORDER:
    f = cdir / f"{node}.txt"
    if not f.exists():
        rows.append((node, "(gate file missing)", "skipped" if node in OPTIONAL else "unresolved", str(f)))
        bad |= node not in OPTIONAL
        continue
    for line in f.read_text().splitlines():
        if line.startswith(("PASS ", "FAIL ")):
            verdict, rest = line.split(" ", 1)
            req, _, ev = rest.partition(" :: ")
            rows.append((node, req.strip(), verdict.lower(), ev.strip().replace("|", "/")))
            bad |= verdict == "FAIL"
        elif line.startswith("GATE "):
            rows.append((node, "**gate**", line.split()[1].lower(), str(f)))

out = paths["results"] / "checks_summary.md"
out.write_text("| node | requirement | verdict | evidence |\n|---|---|---|---|\n"
               + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows) + "\n")
print(out.read_text())
print(f"-> {out}")
sys.exit(1 if bad else 0)
