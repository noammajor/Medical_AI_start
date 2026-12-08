"""Gate R9_notebook - the deliverable notebook answers every PDF question (and, if executed, ran cleanly).

Requirements (FAIL stops the pipeline):
  * the file is a valid nbformat v4 notebook;
  * for every question id (2.1, 2.2, 2.3, 4.1, 4.2, 4.3.1, 6.1, 7, 9.1, 9.2, 9.3, 10, 11, ABMIL) a
    markdown heading exists (e.g. "## Q2.1 - ...", "## 7. t-SNE"; for ABMIL any heading containing
    "ABMIL"), and its section is not empty: > 200 characters of markdown text, or a code cell;
  * no HuggingFace token (hf_...) anywhere in the sources or outputs (decision D6).
With --executed PATH (the notebook written by `jupyter nbconvert --execute`):
  * no cell has an error output;
  * every code cell has an execution_count (i.e. it actually ran);
  INFO: how many `TODO(observe)` placeholders are still unfilled (the human fills them - not a FAIL),
        and how many "NOT AVAILABLE" artifacts the run reported.

Usage:
  python checks/check_notebook.py                          # structure check of notebook/IDH_pipeline.ipynb
  python checks/check_notebook.py --executed results/notebook/IDH_pipeline.ipynb
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import Gate, get_paths, load_config  # noqa: E402

QUESTIONS = ["2.1", "2.2", "2.3", "4.1", "4.2", "4.3.1", "6.1", "7", "9.1", "9.2", "9.3", "10", "11",
             "ABMIL"]
MIN_CHARS = 200
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
TOKEN = re.compile(r"hf_[A-Za-z0-9]{30,}")


def headings(nb) -> list[tuple[int, int, int, str]]:
    """(cell index, line index, level, text) for every markdown heading line."""
    out = []
    for ci, cell in enumerate(nb.cells):
        if cell.cell_type != "markdown":
            continue
        for li, line in enumerate(cell.source.splitlines()):
            m = HEADING.match(line)
            if m:
                out.append((ci, li, len(m.group(1)), m.group(2)))
    return out


def matches(qid: str, text: str) -> bool:
    if qid == "ABMIL":
        return "abmil" in text.lower()
    return re.match(rf"^(?:Q|Question\s*)?{re.escape(qid)}(?!\d|\.\d)", text.strip(), re.I) is not None


def section(nb, heads, h) -> tuple[int, int]:
    """(markdown chars, code cells) from heading h to the next heading of the same or higher level."""
    ci, li, level, _ = h
    chars, n_code = 0, 0
    for cj in range(ci, len(nb.cells)):
        cell = nb.cells[cj]
        if cell.cell_type == "code":
            n_code += 1
            continue
        if cell.cell_type != "markdown":
            continue
        lines = cell.source.splitlines()
        start = li + 1 if cj == ci else 0
        for line in lines[start:]:
            m = HEADING.match(line)
            if m and len(m.group(1)) <= level:
                return chars, n_code
            chars += len(line.strip())
    return chars, n_code


def all_text(nb) -> str:
    parts = []
    for cell in nb.cells:
        parts.append(cell.source)
        for o in cell.get("outputs", []) or []:
            if "text" in o:
                parts.append(o["text"] if isinstance(o["text"], str) else "".join(o["text"]))
            for v in (o.get("data") or {}).values():
                if isinstance(v, str) and not v.startswith("iVBOR") and len(v) < 200_000:
                    parts.append(v)
    return "\n".join(parts)


def default_checks_dir() -> Path:
    """results/checks on the output drive (OUT_ROOT). Results are never saved next to the code: if the
    output drive is missing, stop (use --checks_dir to write elsewhere explicitly, e.g. in tests)."""
    from common import output_drive_ok
    cfg = load_config()
    ok, parent = output_drive_ok(cfg)
    if not ok:
        sys.exit(f"R9_notebook: output drive missing ({parent}) — mount it, or pass --checks_dir explicitly")
    return get_paths(cfg)["checks_dir"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="R9 gate: notebook structure (+ executed run)")
    ap.add_argument("--notebook", default=str(ROOT / "notebook" / "IDH_pipeline.ipynb"))
    ap.add_argument("--executed", default=None, help="executed notebook to check for errors")
    ap.add_argument("--config", default=None)
    ap.add_argument("--checks_dir", default=None)
    a = ap.parse_args(argv)
    if a.config:
        os.environ["IDH_CONFIG"] = str(Path(a.config).resolve())
    g = Gate("R9_notebook", Path(a.checks_dir) if a.checks_dir else default_checks_dir())

    import nbformat
    # structure: the executed copy if given (it is what gets delivered), else the source notebook
    target = Path(a.executed or a.notebook)
    try:
        nb = nbformat.read(str(target), as_version=4)
        nbformat.validate(nb)
        ok, ev = True, f"{target} ({len(nb.cells)} cells)"
    except Exception as e:  # noqa: BLE001
        ok, ev = False, f"{target}: {type(e).__name__}: {e}"
    g.check(ok, "valid nbformat v4 notebook", ev)
    if not ok:
        g.finish()

    heads = headings(nb)
    for q in QUESTIONS:
        h = next((h for h in heads if matches(q, h[3])), None)
        if h is None:
            g.check(False, f"heading for Q{q}", "no markdown heading found")
            continue
        chars, n_code = section(nb, heads, h)
        g.check(chars > MIN_CHARS or n_code > 0, f"heading for Q{q} with non-empty section",
                f"'{h[3][:60]}' -> {chars} md chars, {n_code} code cells")

    leaks = TOKEN.findall(all_text(nb))
    g.check(not leaks, "no HuggingFace token in notebook", f"{len(leaks)} token-like strings")

    if a.executed:
        code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
        errors = [(i, o.get("ename"), o.get("evalue", "")[:100]) for i, c in code_cells
                  for o in c.get("outputs", []) if o.get("output_type") == "error"]
        g.check(not errors, "no cell has an error output",
                "; ".join(f"cell {i}: {n}: {v}" for i, n, v in errors[:5]) or f"{len(code_cells)} code cells")
        not_run = [i for i, c in code_cells if c.get("execution_count") is None]
        g.check(not not_run, "every code cell was executed", f"not run: {not_run[:10]}" if not_run else "all ran")
        todo = sum(c.source.count("TODO(observe)") for c in nb.cells if c.cell_type == "markdown")
        g.note(f"{todo} TODO(observe) placeholders still to fill in by hand (segmentation review Q2.1-2.3)"
               if todo else "all TODO(observe) placeholders filled in")
        na = all_text(nb).count("NOT AVAILABLE:") - sum(c.source.count("NOT AVAILABLE:") for c in nb.cells)
        g.note(f"{na} artifact(s) reported NOT AVAILABLE during the run (optional steps skipped?)")
    g.finish()


if __name__ == "__main__":
    main()
