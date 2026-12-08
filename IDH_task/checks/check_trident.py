#!/usr/bin/env python3
"""Gate for the three TRIDENT steps (R2 segmentation, R4 patch coordinates, R5 patch features).

Usage:
    python checks/check_trident.py --stage seg      # gate R2_seg     (after scripts/02_segment.sh)
    python checks/check_trident.py --stage coords   # gate R4_coords  (after scripts/03_coords.sh)
    python checks/check_trident.py --stage feats    # gate R5_feats   (after scripts/04_features.sh)
Options:
    --job_dir DIR   TRIDENT job dir (default: JOB_DIR from config.env)
    --list CSV      which slides are expected (default: results/wsi_list_all.csv, column `wsi`)
    --node NAME     gate name / output file (default R2_seg | R4_coords | R5_feats)

Every expected slide is identified by its file stem (`train/IDH+/TCGA-xx.svs` -> `TCGA-xx`), because
TRIDENT names every output after the stem only (never the folder it came from).

Why we read TRIDENT's `wsi_states/<slide>__<hash>.json`: TRIDENT runs with --skip_errors, so a slide
that crashes does NOT stop the job — it is only recorded there (status "error" + message). Without
this gate a crashed slide would silently be missing from the classifier. Format (TRIDENT State.py,
schema_version 2):
    {"slide": {"name": "<stem>", "ext": ".svs", "abs_path": ...},
     "tasks": {"segmentation": {...},
               "coords:20x_256px_0px_overlap": {...},
               "patch_features:uni_v1:20x_256px_0px_overlap": {...}},
     ...}
    each task: {"status": running|completed|skipped|error, "reason": str|None, "message": str|None,
                "attempts": [{"duration_s": float|None, "result": ..., "error": ...}], "outputs": {...}}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import Gate, coords_dirname, get_paths, load_config  # noqa: E402

STAGE_NODE = {"seg": "R2_seg", "coords": "R4_coords", "feats": "R5_feats"}
# Embedding size of the encoders we might use. Unknown encoder -> only "same d for every slide".
KNOWN_DIMS = {"uni_v1": 1024, "conch_v15": 768, "resnet50": 1024}
# TRIDENT marks a slide where segmentation found no tissue with one of these reasons (status stays
# "completed", so it is easy to miss).
EMPTY_TISSUE_REASONS = {"empty_geodataframe", "artifact_removal_emptied_tissue"}
SHOW = 10            # how many slide ids to print inline in one PASS/FAIL line
NAN_CHUNK = 4096     # rows of the feature matrix checked for NaN/Inf at a time (bounded memory)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def short(ids) -> str:
    ids = list(ids)
    head = ", ".join(ids[:SHOW])
    return head + (f", ... (+{len(ids) - SHOW} more)" if len(ids) > SHOW else "")


def read_expected(list_csv: Path) -> list[str]:
    """Slide stems from a TRIDENT custom list (column `wsi` = path relative to DATA_DIR)."""
    with open(list_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "wsi" not in rows[0]:
        raise ValueError(f"{list_csv} has no `wsi` column")
    return [os.path.splitext(os.path.basename(r["wsi"].strip()))[0] for r in rows if r.get("wsi", "").strip()]


def load_states(job_dir: Path) -> tuple[dict[str, dict], int]:
    """slide stem -> latest wsi_states JSON for it. Returns (states, n_unreadable)."""
    sdir = job_dir / "wsi_states"
    out: dict[str, dict] = {}
    bad = 0
    if not sdir.is_dir():
        return out, bad
    for fp in sorted(sdir.glob("*.json")):
        try:
            st = json.loads(fp.read_text())
        except Exception:
            bad += 1
            continue
        name = (st.get("slide") or {}).get("name") or fp.name.split("__")[0]
        # Same stem can have >1 state file if the slide was processed from another path
        # (the hash is of the full path). Keep the most recently updated one.
        if name not in out or str(st.get("updated_at", "")) > str(out[name].get("updated_at", "")):
            out[name] = st
    return out, bad


def task_of(state: dict | None, task: str) -> dict | None:
    if not state:
        return None
    t = (state.get("tasks") or {}).get(task)
    return t if isinstance(t, dict) else None


def describe(state: dict | None, task: str) -> str:
    """Human-readable 'status (reason): message' for one task of one slide."""
    t = task_of(state, task)
    if t is None:
        return f"no wsi_states entry for task '{task}'"
    s = str(t.get("status"))
    if t.get("reason"):
        s += f" ({t['reason']})"
    msg = t.get("message")
    if not msg:
        errs = [a.get("error") for a in t.get("attempts") or [] if a.get("error")]
        msg = errs[-1] if errs else None
    if msg:
        s += f": {str(msg).strip()[:300]}"
    return s


def total_seconds(states: dict, names, task: str) -> tuple[float, int]:
    """Sum of the last finished attempt's duration per slide (slides skipped this run count 0)."""
    tot, n = 0.0, 0
    for nm in names:
        t = task_of(states.get(nm), task)
        if not t:
            continue
        durs = [a.get("duration_s") for a in t.get("attempts") or [] if a.get("duration_s") is not None]
        if durs:
            tot += float(durs[-1])
            n += 1
    return tot, n


def fmt_time(sec: float) -> str:
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def report_problems(g: Gate, ok: bool, requirement: str, bad: dict[str, str], evidence_ok: str) -> None:
    """One PASS/FAIL line, plus one INFO line per failing slide with its reason."""
    if ok:
        g.check(True, requirement, evidence_ok)
        return
    g.check(False, requirement, f"{len(bad)} slide(s): {short(bad)}")
    for sid, why in bad.items():
        g.note(f"  {sid}: {why}")


def stale_locks(paths) -> list[str]:
    return [p.name for p in paths if Path(str(p) + ".lock").exists()]


# ---------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------
def check_seg(g: Gate, job: Path, expected: list[str], states: dict) -> None:
    task = "segmentation"
    gdir, cdir = job / "contours_geojson", job / "contours"

    missing_geo = {s: describe(states.get(s), task) for s in expected if not (gdir / f"{s}.geojson").is_file()}
    report_problems(g, not missing_geo, "one contours_geojson/<id>.geojson per slide", missing_geo,
                    f"{len(expected)}/{len(expected)} in {gdir}")

    missing_jpg = {s: describe(states.get(s), task) for s in expected if not (cdir / f"{s}.jpg").is_file()}
    report_problems(g, not missing_jpg, "one contours/<id>.jpg per slide", missing_jpg,
                    f"{len(expected)}/{len(expected)} in {cdir}")

    locks = stale_locks(cdir / f"{s}.jpg" for s in expected)
    g.check(not locks, "no leftover .lock files (a killed run leaves them; rerun with --clear_dead_locks)",
            short(locks) if locks else "none")

    errored = {}
    for s in expected:
        t = task_of(states.get(s), task)
        if t and t.get("status") in ("error", "running"):
            # "running" at gate time = the process died mid-slide (OOM, Ctrl-C, node reboot).
            errored[s] = describe(states.get(s), task)
    report_problems(g, not errored, "no slide errored/interrupted in wsi_states (segmentation)", errored,
                    "0 errored")

    empty = {}
    for s in expected:
        t = task_of(states.get(s), task)
        if t and t.get("reason") in EMPTY_TISSUE_REASONS:
            empty[s] = describe(states.get(s), task)
            continue
        gp = gdir / f"{s}.geojson"
        if gp.is_file():
            try:
                if len(json.loads(gp.read_text()).get("features") or []) == 0:
                    empty[s] = "geojson has 0 tissue polygons"
            except Exception as e:  # unreadable geojson is as bad as empty
                empty[s] = f"geojson unreadable: {e}"
    report_problems(g, not empty, "every slide has tissue (>=1 polygon)", empty, "all non-empty")

    no_state = [s for s in expected if task_of(states.get(s), task) is None]
    if no_state:
        g.note(f"{len(no_state)} slide(s) have no segmentation entry in wsi_states (state writes are "
               f"best-effort; outputs above are what counts): {short(no_state)}")
    sec, n = total_seconds(states, expected, task)
    g.note(f"segmentation time (sum of per-slide attempts, {n} slides with timing): {fmt_time(sec)}")
    n_thumbs = sum((job / "thumbnails" / f"{s}.jpg").is_file() for s in expected)
    g.note(f"thumbnails present: {n_thumbs}/{len(expected)}")


def _plain(v):
    """h5 attrs come back as numpy scalars / bytes; numpy 2 reprs them as `np.int64(512)`.
    Convert to plain Python so comparisons and messages read `512`."""
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if hasattr(v, "item") and getattr(v, "ndim", 1) == 0:
        return v.item()
    return v


def _read_coords(fp: Path):
    import h5py
    with h5py.File(fp, "r") as f:
        ds = f["coords"]
        return tuple(ds.shape), {k: _plain(v) for k, v in ds.attrs.items()}


def check_coords(g: Gate, job: Path, cfg: dict, expected: list[str], states: dict) -> None:
    import numpy as np
    cname = coords_dirname(cfg)
    task = f"coords:{cname}"
    pdir = job / cname / "patches"

    missing, unreadable, badshape, zero, badattr = {}, {}, {}, {}, {}
    counts: dict[str, int] = {}
    l0mags: dict[str, int] = {}
    want = {"patch_size": int(cfg["PATCH"]), "target_magnification": float(cfg["MAG"]),
            "overlap": int(cfg["OVERLAP"])}
    for s in expected:
        fp = pdir / f"{s}_patches.h5"
        if not fp.is_file():
            missing[s] = f"coords: {describe(states.get(s), task)} | seg: {describe(states.get(s), 'segmentation')}"
            continue
        try:
            shape, attrs = _read_coords(fp)
        except Exception as e:
            unreadable[s] = f"{type(e).__name__}: {e}"
            continue
        if len(shape) != 2 or shape[1] != 2:
            badshape[s] = f"coords shape {shape}, expected (n, 2)"
            continue
        counts[s] = shape[0]
        if shape[0] == 0:
            zero[s] = (f"0 patches — seg: {describe(states.get(s), 'segmentation')} | "
                       f"coords: {describe(states.get(s), task)}")
        diffs = []
        for k, v in want.items():
            got = attrs.get(k)
            try:
                same = got is not None and math.isclose(float(got), float(v))
            except (TypeError, ValueError):
                same = False
            if not same:
                diffs.append(f"{k}={got!r} (config {v})")
        if diffs:
            badattr[s] = ", ".join(diffs)
        l0 = attrs.get("level0_magnification")
        l0mags[str(l0)] = l0mags.get(str(l0), 0) + 1

    report_problems(g, not missing, f"one {cname}/patches/<id>_patches.h5 per slide", missing,
                    f"{len(expected)}/{len(expected)} in {pdir}")
    report_problems(g, not unreadable, "every patches h5 opens and has a `coords` dataset", unreadable,
                    "all readable")
    report_problems(g, not badshape, "coords dataset shape is (n, 2)", badshape, "all (n, 2)")
    report_problems(g, not zero, "n_patches > 0 for every slide", zero,
                    f"min={min(counts.values()) if counts else 'NA'}")
    report_problems(g, not badattr, f"h5 attrs match config (patch_size={want['patch_size']}, "
                    f"target_magnification={cfg['MAG']}, overlap={want['overlap']})", badattr, "all match")

    locks = stale_locks(pdir / f"{s}_patches.h5" for s in expected)
    g.check(not locks, "no leftover .lock files (rerun with --clear_dead_locks)", short(locks) if locks else "none")

    errored = {s: describe(states.get(s), task) for s in expected
               if (task_of(states.get(s), task) or {}).get("status") in ("error", "running")}
    report_problems(g, not errored, "no slide errored/interrupted in wsi_states (coords)", errored, "0 errored")

    if counts:
        v = np.array(list(counts.values()))
        g.note(f"total patches: {int(v.sum())} over {len(v)} slides; per slide min={int(v.min())} "
               f"median={int(np.median(v))} max={int(v.max())}")
    g.note(f"level0_magnification of slides (40 -> each 256px@20x patch is 512px at level 0): {l0mags}")
    sec, n = total_seconds(states, expected, task)
    g.note(f"coords time (sum of per-slide attempts, {n} slides with timing): {fmt_time(sec)}")


def _finite_in_chunks(ds) -> bool:
    import numpy as np
    for i in range(0, ds.shape[0], NAN_CHUNK):
        if not np.isfinite(ds[i:i + NAN_CHUNK]).all():
            return False
    return True


def check_feats(g: Gate, job: Path, cfg: dict, expected: list[str], states: dict) -> None:
    import h5py
    enc = cfg["ENCODER"]
    cname = coords_dirname(cfg)
    task = f"patch_features:{enc}:{cname}"
    fdir = job / cname / f"features_{enc}"
    pdir = job / cname / "patches"
    want_d = KNOWN_DIMS.get(enc)

    missing, unreadable, badshape, empty, mismatch, nonfinite, badenc = {}, {}, {}, {}, {}, {}, {}
    dims: dict[str, int] = {}
    total = 0
    for s in expected:
        fp = fdir / f"{s}.h5"
        if not fp.is_file():
            missing[s] = f"feat: {describe(states.get(s), task)} | coords: {describe(states.get(s), f'coords:{cname}')}"
            continue
        try:
            with h5py.File(fp, "r") as f:
                ds = f["features"]
                shape = tuple(ds.shape)
                if len(shape) != 2:
                    badshape[s] = f"features shape {shape}, expected (n, d)"
                    continue
                n, d = shape
                dims[s] = d
                total += n
                if n == 0:
                    empty[s] = "0 feature rows (slide had no patches)"
                elif not _finite_in_chunks(ds):
                    nonfinite[s] = "contains NaN or Inf"
                got_enc = _plain(ds.attrs.get("encoder"))
                if got_enc not in (None, "None", enc):
                    badenc[s] = f"encoder attr {got_enc!r} != config {enc!r}"
        except Exception as e:
            unreadable[s] = f"{type(e).__name__}: {e}"
            continue
        pfp = pdir / f"{s}_patches.h5"
        if not pfp.is_file():
            mismatch[s] = f"features n={n} but {pfp.name} is missing"
        else:
            try:
                pshape, _ = _read_coords(pfp)
                if pshape[0] != n:
                    mismatch[s] = f"features n={n} != coords n={pshape[0]}"
            except Exception as e:
                mismatch[s] = f"cannot read {pfp.name}: {e}"

    report_problems(g, not missing, f"one {cname}/features_{enc}/<id>.h5 per slide", missing,
                    f"{len(expected)}/{len(expected)} in {fdir}")
    report_problems(g, not unreadable, "every features h5 opens and has a `features` dataset", unreadable,
                    "all readable")
    report_problems(g, not badshape, "features dataset is 2-D (n, d)", badshape, "all 2-D")

    dset = sorted(set(dims.values()))
    g.check(len(dset) <= 1, "same embedding dim d for every slide",
            f"d values seen: {dset}" + ("" if len(dset) <= 1 else
                                        " -> " + short(f"{s}:{d}" for s, d in dims.items())))
    if want_d is not None:
        g.check(not dset or dset == [want_d], f"d == {want_d} (known dim of {enc})", f"d values seen: {dset}")
    else:
        g.note(f"encoder {enc!r} has no known dim in this gate; only consistency was checked")

    report_problems(g, not empty, "every slide has >0 feature rows", empty, "all non-empty")
    report_problems(g, not mismatch, "features n == coords n of the patches h5", mismatch, "all match")
    report_problems(g, not nonfinite, "no NaN/Inf in features", nonfinite, "all finite")
    report_problems(g, not badenc, "features `encoder` attr matches config", badenc, "all match / absent")

    locks = stale_locks(fdir / f"{s}.h5" for s in expected)
    g.check(not locks, "no leftover .lock files (rerun with --clear_dead_locks)", short(locks) if locks else "none")

    errored = {s: describe(states.get(s), task) for s in expected
               if (task_of(states.get(s), task) or {}).get("status") in ("error", "running")}
    report_problems(g, not errored, "no slide errored/interrupted in wsi_states (features)", errored, "0 errored")

    g.note(f"total patches embedded: {total}; d = {dset[0] if len(dset) == 1 else dset}")
    sec, n = total_seconds(states, expected, task)
    g.note(f"feature time (sum of per-slide attempts, {n} slides with timing): {fmt_time(sec)}")


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=sorted(STAGE_NODE))
    ap.add_argument("--job_dir", default=None)
    ap.add_argument("--list", default=None, help="TRIDENT custom list CSV (column `wsi`)")
    ap.add_argument("--node", default=None, help="gate name (default by stage)")
    args = ap.parse_args(argv)

    cfg = load_config()
    paths = get_paths(cfg)
    job = Path(args.job_dir) if args.job_dir else paths["job_dir"]
    list_csv = Path(args.list) if args.list else paths["wsi_list_all"]
    g = Gate(args.node or STAGE_NODE[args.stage], checks_dir=paths["checks_dir"])

    g.note(f"job_dir={job}  list={list_csv}  stage={args.stage}")
    if not list_csv.is_file():
        g.check(False, "expected-slide list exists", f"{list_csv} missing (run R1 inventory first)")
        g.finish()
    try:
        expected = read_expected(list_csv)
    except Exception as e:
        g.check(False, "expected-slide list readable", f"{type(e).__name__}: {e}")
        g.finish()
    g.check(len(expected) > 0, "expected-slide list is non-empty", f"{len(expected)} slides")
    dups = sorted({s for s in expected if expected.count(s) > 1})
    g.check(not dups, "slide file stems are unique (TRIDENT names outputs by stem only)",
            f"duplicates: {short(dups)}" if dups else f"{len(expected)} unique")
    g.check(job.is_dir(), "job_dir exists", str(job))
    if not job.is_dir() or not expected:
        g.finish()

    states, n_bad = load_states(job)
    g.note(f"wsi_states: {len(states)} slide state file(s) read" + (f", {n_bad} unreadable" if n_bad else ""))

    if args.stage == "seg":
        check_seg(g, job, expected, states)
    elif args.stage == "coords":
        check_coords(g, job, cfg, expected, states)
    else:
        check_feats(g, job, cfg, expected, states)
    g.finish()


if __name__ == "__main__":
    main()
