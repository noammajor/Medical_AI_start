"""Tests for src/inventory.py and checks/check_manifest.py on synthetic folder layouts.

No openslide needed: the slide files are empty and a fake reader returns their metadata.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "checks"))
import check_manifest  # noqa: E402
import inventory  # noqa: E402

CONFIG_KEYS = ["DATA_DIR", "WORK_ROOT", "JOB_DIR", "RESULTS", "LABELS_CSV", "ENCODER", "MAG",
               "PATCH", "OVERLAP"]


def fake_reader(path: Path) -> dict:
    """Pretend openslide. File names steer behaviour: 'broken' -> error, 'nompp' -> no mpp."""
    if "broken" in path.name:
        raise RuntimeError("not a slide")
    props = {"openslide.objective-power": "40"}
    if "nompp" not in path.name:
        props["openslide.mpp-x"] = "0.2527"
    return {"width": 1000, "height": 800, "properties": props}


def tcga(i: int, dx: int = 1, case: int | None = None) -> str:
    return f"TCGA-AB-{case if case is not None else i:04d}-01Z-00-DX{dx}.0000{i:04d}-uuid.svs"


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A data dir + config.env in tmp_path; IDH_CONFIG points at it."""
    data = tmp_path / "data"
    (data / "train").mkdir(parents=True)
    (data / "test").mkdir(parents=True)
    work = tmp_path / "work"

    def write_config(labels_csv: str = "") -> Path:
        cfg = tmp_path / "config.env"
        cfg.write_text(
            f"DATA_DIR={data}\nWORK_ROOT={work}\nJOB_DIR=${{WORK_ROOT}}/trident_job\n"
            f"RESULTS=${{WORK_ROOT}}/results\nENCODER=uni_v1\nMAG=20\nPATCH=256\nOVERLAP=0\n"
            f"LABELS_CSV={labels_csv}\n")
        return cfg

    for k in CONFIG_KEYS:
        monkeypatch.delenv(k, raising=False)
    cfg = write_config()
    monkeypatch.setenv("IDH_CONFIG", str(cfg))
    return {"data": data, "results": work / "results", "config": cfg, "write_config": write_config}


def run(env, *argv) -> int:
    return inventory.main(list(argv), reader=fake_reader)


def manifest(env) -> pd.DataFrame:
    return pd.read_csv(env["results"] / "manifest.csv", dtype=str, keep_default_na=False)


def add_test_slides(data: Path, n: int = 2) -> None:
    for i in range(n):
        touch(data / "test" / tcga(900 + i))


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("IDH+", 1), ("IDH-", 0), ("idh+", 1), ("idh-", 0), ("IDH−", 0),
    ("IDH-mutant", 1), ("IDH-wildtype", 0), ("IDH_mut", 1), ("IDH_WT", 0), ("IDHwt", 0),
    ("mutant", 1), ("Mutated", 1), ("wildtype", 0), ("Wild-type", 0), ("wild type", 0),
    ("MUT", 1), ("WT", 0), ("positive", 1), ("negative", 0), ("pos", 1), ("neg", 0),
    ("1", 1), ("0", 0), ("1.0", 1), ("0.0", 0), ("True", 1), ("false", 0),
    ("non-mutant", 0), ("unmutated", 0),
    ("batch1", None), ("TCGA-DU-6407", None), ("2", None), ("mut_vs_wt", None), ("", None),
])
def test_label_from_name(name, expected):
    assert inventory.label_from_name(name) == expected


def test_a_idh_plus_minus_subfolders(env):
    d = env["data"]
    for i in range(3):
        touch(d / "train" / "IDH+" / tcga(i))
    for i in range(3, 5):
        touch(d / "train" / "IDH-" / tcga(i))
    add_test_slides(d)
    assert run(env) == 0
    m = manifest(env)
    assert list(m.columns) == inventory.MANIFEST_COLUMNS
    tr = m[m.split == "train"]
    assert sorted(tr["label"]) == ["0", "0", "1", "1", "1"]
    assert set(tr.loc[tr.label == "1", "label_name"]) == {"IDH+"}
    assert set(tr.loc[tr.label == "0", "label_name"]) == {"IDH-"}
    assert tr["slide_file"].str.startswith("train/IDH").all()
    te = m[m.split == "test"]
    assert len(te) == 2 and (te["label"] == "").all() and (te["label_name"] == "").all()
    assert m.loc[0, "mpp"] == "0.2527" and m.loc[0, "width"] == "1000"
    assert m.loc[0, "objective_power"] == "40.0"
    wl = pd.read_csv(env["results"] / "wsi_list_all.csv")
    assert list(wl.columns) == ["wsi", "mpp"] and len(wl) == 7
    assert all((d / p).exists() for p in wl["wsi"])          # relative to DATA_DIR, as TRIDENT wants
    assert len(pd.read_csv(env["results"] / "wsi_list_train.csv")) == 5
    assert len(pd.read_csv(env["results"] / "wsi_list_test.csv")) == 2

    # the gate passes on this output (counts skipped), and fails with the wrong expected counts
    with pytest.raises(SystemExit) as e:
        check_manifest.main(["--expect_train", "-1"])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        check_manifest.main([])                                # default expects 100/51/49/25
    assert e.value.code == 1


def test_b_mutant_wildtype_nested_case_folders(env):
    d = env["data"]
    touch(d / "train" / "mutant" / "TCGA-AB-0001" / tcga(1))
    touch(d / "train" / "mutant" / tcga(2))
    touch(d / "train" / "wildtype" / "TCGA-AB-0003" / tcga(3))
    touch(d / "train" / "wildtype" / f"._{tcga(3)}")           # macOS resource fork: must be ignored
    add_test_slides(d)
    assert run(env) == 0
    m = manifest(env).set_index("slide_id")
    assert len(m) == 5
    assert m.loc[tcga(1)[:-4], "label"] == "1"
    assert m.loc[tcga(2)[:-4], "label"] == "1"
    assert m.loc[tcga(3)[:-4], "label"] == "0"


def test_c_flat_train_with_odd_label_table(env):
    d = env["data"]
    for i in range(4):
        touch(d / "train" / tcga(i))
    add_test_slides(d)
    pd.DataFrame({
        "Gender": ["M", "F", "F", "M"],
        "File Name": [tcga(i) for i in range(4)],                 # with .svs extension
        "Age": ["50", "61", "33", "70"],
        "IDH Status": ["Mutant", "WT", "wild-type", "IDH-mutant"],
    }).to_csv(d / "clinical_info.csv", index=False)
    assert run(env) == 0
    m = manifest(env).set_index("slide_id")
    assert [m.loc[tcga(i)[:-4], "label"] for i in range(4)] == ["1", "0", "0", "1"]


def test_c2_patient_level_tsv_in_train_and_explicit_override(env):
    d = env["data"]
    for i in range(3):
        touch(d / "train" / tcga(i))
    add_test_slides(d)
    (d / "train" / "labels.tsv").write_text(
        "patient\tidh_mut\nTCGA-AB-0000\t1\nTCGA-AB-0001\t0\nTCGA-AB-0002\t1\n")
    assert run(env) == 0
    assert list(manifest(env).query("split=='train'")["label"]) == ["1", "0", "1"]

    # explicit --labels_csv wins over the auto-detected table
    override = env["data"].parent / "override.csv"
    pd.DataFrame({"slide_id": [tcga(i)[:-4] for i in range(3)],
                  "label": ["IDH-", "IDH-", "IDH+"]}).to_csv(override, index=False)
    assert run(env, "--labels_csv", str(override)) == 0
    assert list(manifest(env).query("split=='train'")["label"]) == ["0", "0", "1"]

    # LABELS_CSV in config.env works too
    env["write_config"](str(override))
    assert run(env) == 0
    assert list(manifest(env).query("split=='train'")["label"]) == ["0", "0", "1"]


def test_d_ambiguous_exits_2(env, capsys):
    d = env["data"]
    touch(d / "train" / "batch1" / tcga(1))
    touch(d / "train" / "batch2" / tcga(2))
    add_test_slides(d)
    assert run(env) == 2
    out = capsys.readouterr()
    assert "LABELS_CSV" in out.err
    assert "batch1/" in out.out and "What was tried" in out.out
    assert not (env["results"] / "manifest.csv").exists()


def test_d2_partial_labels_exit_2_real_process(env):
    """One train slide has no label folder -> exit code 2 from the real CLI (before openslide)."""
    d = env["data"]
    touch(d / "train" / "IDH+" / tcga(1))
    touch(d / "train" / tcga(2))
    add_test_slides(d)
    proc = subprocess.run([sys.executable, str(ROOT / "src" / "inventory.py")],
                          env={**os.environ, "IDH_CONFIG": str(env["config"])},
                          capture_output=True, text=True)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "1/2 train slides" in proc.stdout


def test_d3_conflicting_label_columns_exit_2(env):
    d = env["data"]
    for i in range(2):
        touch(d / "train" / tcga(i))
    add_test_slides(d)
    pd.DataFrame({"slide": [tcga(i)[:-4] for i in range(2)],
                  "idh_label": ["1", "0"], "IDH status": ["WT", "Mutant"]}
                 ).to_csv(d / "labels.csv", index=False)
    assert run(env) == 2


def test_e_two_slides_one_patient_share_case_id(env):
    d = env["data"]
    touch(d / "train" / "IDH+" / tcga(1, dx=1, case=42))
    touch(d / "train" / "IDH+" / tcga(2, dx=2, case=42))
    touch(d / "train" / "IDH-" / tcga(3))
    add_test_slides(d)
    assert run(env) == 0
    tr = manifest(env).query("split=='train'")
    assert tr["case_id"].nunique() == 2
    assert (tr["case_id"].value_counts() == [2, 1]).all()
    assert "TCGA-AB-0042" in set(tr["case_id"])


def test_f_missing_mpp_drops_mpp_column_and_unreadable_excluded(env):
    d = env["data"]
    touch(d / "train" / "IDH+" / "TCGA-AB-0001-01Z-00-DX1.nompp.svs")
    touch(d / "train" / "IDH-" / tcga(2))
    touch(d / "train" / "IDH-" / "TCGA-AB-0003-01Z-00-DX1.broken.svs")
    add_test_slides(d)
    assert run(env) == 0
    m = manifest(env).set_index("slide_id")
    assert m.loc["TCGA-AB-0001-01Z-00-DX1.nompp", "mpp"] == ""
    assert m.loc["TCGA-AB-0003-01Z-00-DX1.broken", "readable"] == "False"
    wl_all = pd.read_csv(env["results"] / "wsi_list_all.csv")
    assert list(wl_all.columns) == ["wsi"]                        # one mpp missing -> no column
    assert len(wl_all) == 4                                       # broken slide excluded
    assert "mpp" in pd.read_csv(env["results"] / "wsi_list_test.csv").columns  # test all have mpp
    with pytest.raises(SystemExit) as e:                          # gate: unreadable + missing mpp
        check_manifest.main(["--expect_train", "-1"])
    assert e.value.code == 1
    gate = (env["results"] / "checks" / "R1_manifest.txt").read_text()
    assert "FAIL every slide has mpp :: missing mpp: ['TCGA-AB-0001-01Z-00-DX1.nompp']" in gate


def test_duplicate_slide_ids_error(env):
    d = env["data"]
    touch(d / "train" / "IDH+" / tcga(1))
    touch(d / "test" / tcga(1))
    assert run(env) == 1


def test_mpp_tiff_fallback():
    props = {"tiff.XResolution": "40000", "tiff.ResolutionUnit": "centimeter"}
    assert inventory.mpp_from_properties(props) == pytest.approx(0.25)
    assert inventory.mpp_from_properties({"tiff.XResolution": "72", "tiff.ResolutionUnit": "inch"}) is None
    assert inventory.mpp_from_properties({"tiff.XResolution": "40000"}) is None
