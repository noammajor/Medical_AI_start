"""Gate R0_env — is the environment able to run the whole pipeline?

Checks: Python version, key imports, GPU visibility, disk space, DATA_DIR layout,
HF token presence, and that the chosen patch encoder actually loads (this is what proves
gated-model access works — better to fail here in 1 minute than after 45 minutes of segmentation).
Writes results/env_report.txt (versions) and results/checks/R0_env.txt (PASS/FAIL lines).

  python checks/check_env.py                 # full check
  python checks/check_env.py --skip_encoder  # skip the model download (e.g. offline)
  python checks/check_env.py --skip_data     # skip DATA_DIR checks (e.g. smoke test)
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import Gate, get_paths, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip_encoder", action="store_true")
ap.add_argument("--skip_data", action="store_true")
ap.add_argument("--min_free_gb", type=float, default=30.0)
args = ap.parse_args()

cfg = load_config()
paths = get_paths(cfg)
g = Gate("R0_env", paths["checks_dir"])
report = [f"python {sys.version.split()[0]}  ({sys.executable})", f"platform {platform.platform()}"]

# Are we running in the project env (not conda base / system python)?
venv_dir = os.path.realpath(cfg.get("VENV", ""))
g.check(os.path.realpath(sys.prefix) == venv_dir, "running inside the project conda env",
        f"sys.prefix={sys.prefix} expected={venv_dir}")

v = sys.version_info
g.check((3, 10) <= (v.major, v.minor) <= (3, 12), "python 3.10-3.12", f"{v.major}.{v.minor}")

for mod in ["torch", "torchvision", "timm", "transformers", "openslide", "h5py", "shapely",
            "sklearn", "pandas", "matplotlib", "trident", "nbconvert", "ipykernel"]:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        report.append(f"{mod} {ver}")
        g.check(True, f"import {mod}", ver)
    except Exception as e:  # noqa: BLE001
        g.check(False, f"import {mod}", repr(e)[:200])

try:
    import torch
    cuda = torch.cuda.is_available()
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []
    report.append(f"cuda {cuda} {gpus} torch.version.cuda={torch.version.cuda}")
    want_gpu = cfg.get("GPUS", "auto") not in ("-1",)
    nvsmi = shutil.which("nvidia-smi") is not None
    if want_gpu and nvsmi:
        g.check(cuda, "GPU visible to torch (nvidia-smi exists)", f"{gpus or 'torch sees no GPU -> driver/CUDA mismatch?'}")
    else:
        g.note(f"CPU mode (GPUS={cfg.get('GPUS')}, nvidia-smi={'yes' if nvsmi else 'no'}). Segmenter will be otsu; features will be slow.")
except Exception as e:  # noqa: BLE001
    g.check(False, "torch device query", repr(e)[:200])

# Outputs (TRIDENT job dir: contours, patch coords, embeddings) and results can live on another drive
# than the code (config OUT_ROOT). Check the drive where the big files go.
out_dir = paths["job_dir"]
out_root = Path(cfg.get("OUT_ROOT") or out_dir.parent)
out_parent = out_root.parent          # e.g. /media/pathorad3090/Expansion/Yoli_Shavit_Lab — must pre-exist (never created by us)
g.check(out_parent.is_dir(), "output folder's parent exists (drive mounted)", str(out_parent))
if out_parent.is_dir():
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = out_dir / ".write_test"
    try:
        probe.write_text("ok"); probe.unlink()
        g.check(True, "output folder writable", str(out_dir))
    except OSError as e:
        g.check(False, "output folder writable", f"{out_dir}: {e}")
    free_gb = shutil.disk_usage(out_dir).free / 1e9
    g.check(free_gb >= args.min_free_gb, f"free disk >= {args.min_free_gb} GB where outputs go",
            f"{free_gb:.0f} GB free at {out_dir}")
report.append(f"code (WORK_ROOT): {paths['work_root']}")
report.append(f"outputs: JOB_DIR={paths['job_dir']}  RESULTS={paths['results']}")

if not args.skip_data:
    dd = paths["data_dir"]
    g.check(dd.is_dir(), "DATA_DIR exists", str(dd))
    for sub in ("train", "test"):
        g.check((dd / sub).is_dir(), f"DATA_DIR/{sub} exists", str(dd / sub))

if not args.skip_encoder:
    enc = cfg["ENCODER"]
    if enc != "resnet50":
        g.check(bool(os.environ.get("HF_TOKEN")), "HF_TOKEN set (gated model)",
                "set it in secrets.env (copy secrets.env.example)" if not os.environ.get("HF_TOKEN") else "present (not printed)")
    try:
        from trident.patch_encoder_models import encoder_factory
        model = encoder_factory(enc)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        g.check(True, f"encoder '{enc}' loads", f"{n_params:.0f}M params")
    except Exception as e:  # noqa: BLE001
        g.check(False, f"encoder '{enc}' loads",
                f"{type(e).__name__}: {str(e)[:300]} -> check HF_TOKEN and that the token's account was granted access to the model on HuggingFace")

# Downloads must be cached inside the env folder, not in ~/.cache of the shared account.
venv = os.path.realpath(cfg.get("VENV", ""))
for var in ("HF_HOME", "TORCH_HOME", "TRIDENT_HOME", "PIP_CACHE_DIR", "XDG_CACHE_HOME"):
    val = os.environ.get(var, "")
    inside = bool(val) and bool(venv) and os.path.realpath(val).startswith(venv + os.sep)
    g.check(inside, f"{var} points inside the env", val or "not set -> would use ~/.cache (run via scripts/, which load config.env)")

want = cfg.get("TRIDENT_COMMIT", "").strip()
if want:
    try:
        got = subprocess.run(["git", "-C", cfg["TRIDENT_SRC"], "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        got = f"error: {e}"
    report.append(f"trident commit {got}")
    g.check(got == want, "TRIDENT at the pinned commit (TRIDENT_COMMIT)",
            f"HEAD={got[:12] or 'not a git checkout'} pinned={want[:12]} -> re-run scripts/00_setup_env.sh")

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=20).stdout.strip()
    report.append(f"nvidia-smi: {smi}")
except Exception:  # noqa: BLE001
    report.append("nvidia-smi: not available")

# Results are saved only on the output drive, never next to the code. If the drive is missing we
# write nothing at all (creating folders would land on the system disk): print and stop.
if not out_parent.is_dir():
    print(f"GATE FAIL (not saved: output drive missing — {out_parent}). Mount the drive and re-run.", flush=True)
    sys.exit(1)
paths["results"].mkdir(parents=True, exist_ok=True)
(paths["results"] / "env_report.txt").write_text("\n".join(report) + "\n")
g.finish()
