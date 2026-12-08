# graph.md — IDH mutation classification (Computational Pathology Hello World)

Status: **BUILD COMPLETE 2026-12-08** — RUN graph (R0–R9) pending on the remote. Approved with user answers D8–D11.

Source task: `Computational Pathology Hello World (local) (1).pdf` (Sheba CP Lab).
Tool: TRIDENT 0.3.2 (local copy at `~/Downloads/TRIDENT-main`, skill `.claude/skills/trident`).
Deliverable root (this machine): `Medical_AI_start/IDH_task/` → copied to the remote machine as
`/home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start/Medical_AI_start/IDH_task` (code) and run there **without Claude Code**;
all outputs go to `/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start` (D12).

---

## 0. The two graphs

This project has two phases, and each has its own graph:

| Graph | Where it runs | Who runs it | What it produces |
|---|---|---|---|
| **BUILD graph** (B-nodes) | here (Mac) | Claude subagents + code | scripts, checks, notebook, run_all.sh |
| **RUN graph** (R-nodes) | remote GPU box | you, via `bash scripts/run_all.sh` (or one step at a time) | segmentation, patches, embeddings, classifier, predictions CSV |

Each R-node matches exactly one script (B-nodes write those scripts). Each R-node also has a
**code gate**: a `checks/check_*.py` that prints `PASS`/`FAIL` lines and saves them to
`results/checks/<node>.txt`. We can't see the remote machine from here. So real-data gates stay
`unresolved` in `checks.md` until you bring the gate files back.

A **local smoke gate (B9)** can run the whole RUN graph on this Mac with 3 small public slides,
fake labels, the CPU `otsu` segmenter and the non-gated `resnet50` encoder (same 20×/256px grid as
`uni_v1`): `bash tests/smoke/run_smoke.sh`. Per user decision D10 it is **built but not run**;
every node is instead verified by unit + integration tests on synthetic data (87 tests).

---

## 1. Interface contract (frozen once approved — every node reads/writes only these)

`config.env` (sourced by every bash script; the only file you edit on the remote):
```
NAME=noam
DATA_DIR=<folder with train/ and test/>   # PDF: /media/<computer>/Expansion/data/IDH_Benchmark/IDH_TCGA_benchmark
WORK_ROOT=/home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start/Medical_AI_start/IDH_task   # code + .venv + third_party/TRIDENT
OUT_ROOT=/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start                     # all outputs (parent must pre-exist)
JOB_DIR=$OUT_ROOT/trident_job    # all TRIDENT outputs (incl. patch embeddings)
RESULTS=$OUT_ROOT/results        # all our outputs
ENCODER=uni_v1  MAG=20  PATCH=256  OVERLAP=0
SEGMENTER=auto                   # auto: hest if GPU, otsu if no GPU
GPUS=auto                        # auto: 0 if nvidia-smi works, else -1
# HF_TOKEN is read from the environment — never written into any file.
```

Files passed between nodes:

| Artifact | Schema | Producer → consumers |
|---|---|---|
| `results/manifest.csv` | `slide_id, slide_file, case_id, split{train,test}, label{1=IDH-mut(IDH+),0=IDH-wt(IDH−),""}, mpp, width, height, objective_power` | R1 → R2, R4b, R6, R7, R8, R9 |
| `results/wsi_list_{all,train,test}.csv` | TRIDENT `--custom_list_of_wsis` format: `wsi[,mpp]` | R1 → R2, R4, R5 |
| `$JOB_DIR/contours_geojson/*.geojson`, `contours/*.jpg`, `thumbnails/*.jpg` | TRIDENT | R2 → R3, R4 |
| `$JOB_DIR/20x_256px_0px_overlap/patches/<id>_patches.h5` | `coords (n,2)` + attrs | R4 → R4b, R5 |
| `$JOB_DIR/20x_256px_0px_overlap/features_<ENC>/<id>.h5` | `features (n,d)`, `coords (n,2)` | R5 → R6 |
| `results/seg_qa/` | `seg_qa.csv` (tissue area, #polygons, flags) + contact sheets `.jpg` | R3 → R9 |
| `results/patches/` | `patch_counts_per_slide.csv`, `patch_counts_per_case.csv`, `patch_examples_*.jpg`, `patch_count_hist.png` | R4b → R9 |
| `results/slide_embeddings_<ENC>.npz` | `slide_id (N,), X (N,d), label (N,) (-1 = test), split (N,), n_patches (N,), case_id (N,), excluded` | R6 → R7, R8 |
| `results/tsne_<ENC>.png` | t-SNE of slide means, colored by label (test = grey) | R6 → R9 |
| `results/model/` | `model.joblib`, `folds.csv` (slide_id, case_id, label, fold — shared with ABMIL), `cv_metrics.json`, `cv_predictions.csv`, `train_metrics.json`, `test_predictions.csv`, plots |
| `results/model_abmil/` | same schema as `results/model/` + `model_final.pt`, `training_curves.png`, `attention_examples/` | R7b → R8, R9 |
| `results/model_selection.json` | both CV AUCs + CIs, chosen model, reason | R8 → R9 |
| `results/checks_summary.md` | merged gate table (`checks/collect_checks.py`) | collect → checks.md | R7 → R8, R9 |
| `results/predictions_test.csv` | `slide_id, case_id, prob_idh_mutant, pred_label{IDH+,IDH-}` | R8 → deliverable |
| `notebook/IDH_pipeline.ipynb` (+ executed `.html`) | loads the artifacts above; never re-runs TRIDENT | R9 → deliverable |
| `results/checks/<node>.txt` | lines `PASS|FAIL <requirement> :: <evidence>` | every gate → checks.md |

---

## 2. RUN graph (remote) — nodes, edges, gates

```
R0 setup ─► R1 inventory ─► R2 segment ─┬─► R3 seg QA ───────────────────────────┐
                                         └─► R4 coords ─┬─► R4b patch stats ─────┤
                                                        └─► R5 features ─► R6 slide-emb + tSNE ─┬─► R7  LR classifier (CV) ──┬─► R8 test predict ─► R9 notebook
                                                                                                 └─► R7b ABMIL (CV, optional)─┘
```
Parallel: **R3 ∥ R4**, **R4b ∥ R5**, **R7 ∥ R7b**. Everything else is a chain, because each step uses the
output of the one before.

| Node | Script (built by) | Input | Output | Gate (code) — pass condition | What you learn here |
|---|---|---|---|---|---|
| **R0 setup** | `scripts/00_setup_env.sh` (B1) | config.env | `$WORK_ROOT/.venv`, `$OUT_ROOT/`, `results/env_report.txt` | `check_env.py`: py 3.10–3.12; `/media/pathorad3090/Expansion/Yoli_Shavit_Lab` exists + output dir writable + free space there; torch, openslide, h5py, trident import; GPU listed or CPU mode declared; `encoder_factory($ENCODER)` loads (proves HF access) | Isolated envs, gated HF models |
| **R1 inventory** | `src/inventory.py` (B2) | DATA_DIR | manifest.csv, wsi_lists | `check_manifest.py`: 125 slides read by openslide; train=100 with 51 IDH+/49 IDH−; test=25 with empty labels; every slide has mpp (or flagged); slide_ids unique; case_id parsed | WSI pyramids, mpp vs magnification, TCGA barcodes (patient ≠ slide) |
| **R2 segment** | `scripts/02_segment.sh` (B3) | wsi_list_all | geojson/contours/thumbnails | `check_trident.py --stage seg`: one geojson + contour per slide; no errored slide in `wsi_states/` | Tissue segmentation (HEST model vs Otsu) |
| **R3 seg QA** | `src/seg_qa.py` (B4) | R2 outputs + manifest | results/seg_qa/ | `check_seg_qa.py`: csv has 125 rows; contact sheets exist; outlier list written | Answers PDF Q2.1–2.3: false-positive background, missed tissue, pen/label artifacts — **you review the contact sheets by eye; the script ranks which slides to look at** |
| **R3x (optional ablation)** | `scripts/02b_segment_ablation.sh` (B3) | flagged slides only | `$WORK_ROOT/trident_job_penmarks/` | same as R2, plus a before/after tissue-area table | One change, measured: does `--remove_penmarks` fix flagged slides? |
| **R4 coords** | `scripts/03_coords.sh` (B3) | R2 outputs | patches/*.h5, visualization/ | `check_trident.py --stage coords`: one h5 per slide; n_patches>0 for all slides (or listed with reason) | Patch size × magnification = field of view (256px@20× ≈ 128 µm) |
| **R4b patch stats** | `src/patch_stats.py` (B4) | patches h5 + manifest | results/patches/ | `check_patch_stats.py`: per-slide and per-case counts sum to the same total; example-patch grids exist | Answers Q4.2, Q4.3.1; bag-size imbalance |
| **R5 features** | `scripts/04_features.sh` (B3) | patches h5 | features_<ENC>/*.h5 | `check_trident.py --stage feats`: one h5 per slide; shape (n, d_enc); n == coords n; no NaN/Inf | Foundation-model embeddings |
| **R6 slide emb + t-SNE** | `src/aggregate_tsne.py` (B5) | features + manifest | npz + tsne png | `check_embeddings.py`: N=125, d=d_enc, labels match manifest, no NaN; png exists | Q7: mean-pooling MIL bags; t-SNE caveats (perplexity, no global distances) |
| **R7 classifier** | `src/train_classifier.py` (B5) | npz (train split only) | results/model/ | `check_classifier.py`: CV folds **grouped by case_id** (asserts no patient in two folds); test rows never seen; metrics json has AUC, balanced acc, F1, sens/spec with CIs; majority-class baseline reported | Q8–9.3: why train metrics are inflated (100 samples × 1024 dims, patient leakage), how to estimate honestly (grouped CV, permutation test) |
| **R7b ABMIL** | `src/train_abmil.py` (B6) | patch features (train) + manifest | results/model_abmil/ | `check_abmil.py`: same grouped folds as R7 (reads `results/model/folds.csv`); metrics json same schema; attention weights saved for 2 example slides | Attention-MIL: learns *which* patches matter instead of averaging; why the lab suggested the paper |
| **R8 test predict** | `src/predict_test.py` (B5) | best model by grouped-CV AUC (LR or ABMIL) + test rows | predictions_test.csv | `check_predictions.py`: exactly 25 rows; ids = manifest test ids; prob ∈ [0,1]; labels ∈ {IDH+,IDH−} | Q11 deliverable |
| **R9 notebook** | `notebook/IDH_pipeline.ipynb` (B7) | all results/ | executed notebook + html | `jupyter nbconvert --execute` exits 0; `check_notebook.py`: a heading for each PDF question (2.1–2.3, 4.1–4.3.1, 6.1, 7, 9.1–9.3, ABMIL note) and none empty | Q4.1 deliverable: code + explanations |

`scripts/run_all.sh` (B8) runs R0→R9 in order. It stops at the first FAIL gate and prints which
node to re-run. Each step is resumable on its own: TRIDENT skips finished slides, and our
scripts overwrite only their own output folder.

---

## 3. BUILD graph (here) — who writes what

```
B0 contract+config (lead) ─┬─► B1 setup/env (lead) ─┐
                           ├─► B2 inventory   ──────┤
                           ├─► B3 trident sh  ──────┤
                           ├─► B4 QA+stats    ──────┼─► B7 notebook ─► B8 run_all+README (lead) ─► B9 smoke fixture (built, NOT run) ─► B10 docs (lead)
                           ├─► B5 emb+LR+pred ──────┤
                           └─► B6 ABMIL       ──────┘
```
Parallel: **B1–B6** (they share only the B0 contract). B7 depends on them because the notebook
explains and loads their actual code and outputs.

| Node | Type | Owns (only this node edits) | Check (run here) |
|---|---|---|---|
| B0 | lead | `config.env`, `secrets.env.example`, `src/common.py`, `.gitignore` | import + path resolution smoke |
| B1 | lead | `scripts/00_setup_env.sh`, `requirements.txt`, `checks/check_env.py` | `bash -n`; check_env runs in local venv |
| B2 | subagent | `src/inventory.py`, `checks/check_manifest.py`, `tests/test_inventory.py` | pytest on synthetic train/test layouts (label subfolders, label CSV) |
| B3 | subagent | `scripts/02_segment.sh`, `02b_segment_ablation.sh`, `03_coords.sh`, `04_features.sh`, `checks/check_trident.py`, `tests/test_check_trident.py` | `bash -n`; pytest on a fake job_dir |
| B4 | subagent | `src/seg_qa.py`, `src/patch_stats.py`, `checks/check_seg_qa.py`, `checks/check_patch_stats.py`, `tests/test_qa_stats.py` | pytest on fake geojson/h5/thumbnails |
| B5 | subagent | `src/aggregate_tsne.py`, `src/train_classifier.py`, `src/predict_test.py`, `checks/check_embeddings.py`, `checks/check_classifier.py`, `checks/check_predictions.py`, `tests/test_classifier.py` | pytest on random h5/npz; leakage assert fires on a leaky split |
| B6 | subagent | `src/train_abmil.py`, `checks/check_abmil.py`, `tests/test_abmil.py` | pytest: forward shapes, 2-epoch run on random bags |
| B7 | subagent | `notebook/IDH_pipeline.ipynb`, `checks/check_notebook.py` | notebook JSON valid; check_notebook PASS (headings for every PDF question). Execution needs real/smoke artifacts → unresolved here |
| B8 | lead | `scripts/run_all.sh`, `README_RUN.md`, `checks/collect_checks.py` | `bash -n` |
| B9 | code (built, **not run** — user decision D10) | `tests/smoke/` (`make_fixture.sh`, `run_smoke.sh`, 3 public slides) | files exist; `bash -n` |
| B10 | lead | `checks.md`, `progress.md`, graph §7 learned rules | completion checklist |

**Code nodes** (one correct answer, so code rather than a model call): R1 manifest/label join, all
`check_*.py` gates, R4b counts, R6 mean-pool, R7 CV/metrics, R8 predictions CSV, B9 smoke run,
merging gate files into checks.md (`checks/collect_checks.py`).
**Judgment nodes**: R3 visual review of contours (you, helped by the ranked list), choice of
encoder/classifier and the written explanations (B6, B7).

---

## 4. Decisions baked in (change only via this file)

| # | Decision | Why |
|---|---|---|
| D1 | Encoder `uni_v1`, 20×, 256px, overlap 0 | Strong, widely used pathology FM, trained at 20×/256px (the table locks size and magnification). 1024-d. Fallback if HF access fails: `conch_v15` (512px@20×). A fallback changes results, so the gate **stops** instead of switching silently. |
| D2 | Segmenter `hest` on GPU, `otsu` on CPU | TRIDENT default; Otsu is the classical baseline used for comparison in QA. |
| D3 | Classifier = L2 logistic regression on standardized mean-pooled embeddings, C chosen by inner CV | n=100 ≪ d=1024: a linear model with strong regularization is the honest baseline. ABMIL is the optional extension (PDF's "advanced" paper). |
| D4 | All CV grouped by `case_id` (TCGA patient = first 12 chars of barcode) | Slides from the same patient in train and validation folds leak information — this is the main reason for inflated metrics (Q9.3). |
| D5 | Test set is touched exactly once, by R8 | Hyperparameters are chosen on train-CV only. |
| D6 | HF token only via `export HF_TOKEN=...` at run time | It's a shared lab credential and must not end up in files or git. |
| D7 | Seeds fixed (`SEED=0`), recorded in every output json | Reproducibility. |
| D8 | Split = top-level `train/` and `test/` folders in DATA_DIR (user). Labels inside train/ are auto-detected (label subfolders or a CSV/XLSX); ambiguous → stop and print the tree; `LABELS_CSV` override | User knows the split layout, not the label layout. |
| D9 | Encoder `uni_v1` with the HF token from the PDF, supplied via git-ignored `secrets.env` | User: "the one the doc tells us; there's a token in the doc". The PDF leaves the model choice open and gives a token for gated models. |
| D10 | Local env + public test slides downloaded, smoke pipeline **built but not run** | User: "download it, but don't run it". Unit tests on synthetic data still run here, because they test individual scripts, not the pipeline. |
| D12 | Code at `/home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start/Medical_AI_start/IDH_task`; outputs under `/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start` (own subfolder so the shared lab folder isn't cluttered). Setup + R0 refuse to create `/media/pathorad3090/Expansion/Yoli_Shavit_Lab` | User-specified locations. Never creating the parent prevents writing GBs to the system disk when the drive isn't mounted. |
| D13 | TRIDENT is not vendored; setup clones it and pins `TRIDENT_COMMIT=27f72476…` (upstream main 2026-11-26). R0 FAILs if the checkout differs | The local copy we built and tested against equals that commit exactly (diffed). The `v0.3.2` tag is older (48 files differ, incl. `run_batch_of_slides.py`). TRIDENT's licence is CC BY-NC-ND, so we don't redistribute it. |
| D14 | Everything downloaded lives inside the env: TRIDENT clone in `$VENV/src/`, and pip / HuggingFace (UNI) / TRIDENT seg models / torch / matplotlib caches in `$VENV/cache/` (exported from config.env). conda's package cache goes to a temp dir, deleted after creation. R0 FAILs if any cache variable points outside the env | User: everything that is downloaded must live in the environment (shared machine). |
| D15 | Environment = conda only (`conda create -p $VENV python=3.11`), no venv fallback. `_lib.sh` uses `conda activate`, puts `$VENV/bin` first on PATH and calls `$VENV/bin/python` explicitly. R0 checks `sys.prefix == $VENV` | User: the lab machine uses conda for everything. Fixed a latent bug: a conda env has no `bin/activate`, so `_lib.sh` would have fallen back to whatever `python` was on PATH (e.g. conda base). |
| D11 | ABMIL added as R7b; R8 uses whichever of LR/ABMIL has higher grouped-CV AUC; both test CSVs saved | User approved the optional comparison. Picking the model by CV only keeps the test set untouched. |

---

## 5. Completion checklist (definition of done — mirrored row-by-row in checks.md)

Built and verified **here**:
- [ ] C1 every B-node file exists and the B-check passes (pytest / bash -n output saved in `checks.md`)
- [ ] C2 local smoke run (B9) — built, not run (D10); stays `unresolved` until you run `bash tests/smoke/run_smoke.sh`
- [ ] C3 notebook executes end-to-end — `unresolved` until smoke or remote run
- [ ] C4 no secret in the tree: `grep -r "hf_" IDH_task` returns nothing except the `$HF_TOKEN` variable name

Verified on the **remote** (you bring back `results/checks/*.txt`; until then these stay `unresolved`):
- [ ] C5 R0–R8 gate files all PASS
- [ ] C6 `results/predictions_test.csv` has 25 rows, valid schema
- [ ] C7 executed notebook answers every PDF question (check_notebook PASS)
- [ ] C8 `graph.md` matches the nodes that actually ran; failures fixed or listed in progress.md

## 6. Return paths

- **Correction edge:** when a gate fails, the producing node gets the failing `check_*.txt` lines
  and the instruction "fix this node only". Max 3 attempts per node; after that it is recorded
  as blocked in progress.md. On the remote: re-run only that node's script.
- **Learning edge:** each accepted result adds a rule below.

## 7. Learned rules (appended after accepted results)

Proven during this build. The next run starts from these:

1. **TRIDENT `--custom_list_of_wsis`**: `wsi` paths are relative to `--wsi_dir`, and `--search_nested` is then ignored. A listed file that does not exist **aborts the whole run** (it is not skipped). So the inventory writes lists of readable slides only. (B3, verified in `trident/IO.py`)
2. **TRIDENT outputs are keyed by file stem**: a slide with the same name in train/ and test/ overwrites the other's outputs. The inventory and the seg gate both fail on duplicate stems.
3. **A slide with no tissue found is recorded `completed`**, with reason `empty_geodataframe`/`artifact_removal_emptied_tissue`, not `error`. Gates must read the reason, not just the status.
4. **`--remove_penmarks`/`--remove_artifacts` require a GPU** (GrandQC defaults to cuda:0). The ablation step skips itself on CPU.
5. **A killed TRIDENT run leaves `.lock` files** that make later runs skip those slides. The gates fail on them; recover with `bash scripts/0X_*.sh --clear_dead_locks` (scripts forward extra args, B3 correction 1).
6. **Exported `HF_TOKEN` is enough** (`huggingface_hub.get_token()` reads it first). Never `huggingface-cli login` on a shared machine, because that writes the shared token to disk.
7. **Test with the numpy major version the remote will use.** numpy 2 reprs scalars as `np.int64(512)`; one gate message broke under numpy 2 only (B3 correction 2). Run the suite with `.venv_local` (numpy 2), not just the base Anaconda install.
8. **Pin BLAS threads for many small sklearn fits**: with 8-thread OpenBLAS, nested CV + permutations ran 40× slower (B5). `train_classifier.py --blas_threads 1`.
9. **Sourcing config with an unset/remote WORK_ROOT creates folders locally.** `run_all.sh --list` must not source `_lib.sh`. Any local dry-run must use `IDH_CONFIG` pointing at a scratch config.
10. **Cross-node edges need their own test**: each node's tests passed alone. `tests/test_integration.py` (LR folds → ABMIL → selection → all gates → collector) is the check for those edges.
11. **Pin third-party code by commit, not by version string.** TRIDENT's `pyproject` says 0.3.2 on both the tag and a much newer main. Only a commit hash identifies the code the gates were written against.
12. **`conda create -p` needs an empty target**: anything that writes into `$VENV` before creation (e.g. conda's own XDG cache when XDG_CACHE_HOME points into the env) can break it, so creation runs in a subshell with temp caches.
13. **Never resolve the interpreter from PATH in pipeline scripts.** Call `$VENV/bin/python` explicitly and check `sys.prefix` in R0. Activation differs between conda and venv, and a silent fallback runs the wrong environment.
