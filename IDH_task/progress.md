# progress.md

**Stage:** BUILD graph complete (2026-12-08). RUN graph not started (runs on the remote, by the user).

**Graph:**
- done: B0–B8 (all checks pass, see checks.md); B9 smoke fixture built (3 public slides + symlink dataset), **not run** (D10)
- running: none
- blocked: none
- remaining: R0–R9 on the remote; C2 smoke run (optional, user's choice)

**Outputs (all under `Medical_AI_start/IDH_task/`):**
- run: `config.env`, `secrets.env.example`, `scripts/{00_setup_env,02_segment,02b_segment_ablation,03_coords,04_features,run_all}.sh`, `scripts/_lib.sh`
- code: `src/{common,inventory,seg_qa,patch_stats,aggregate_tsne,train_classifier,train_abmil,predict_test}.py`
- gates: `checks/check_{env,manifest,trident,seg_qa,patch_stats,embeddings,classifier,abmil,predictions,notebook}.py`, `checks/collect_checks.py`
- deliverable notebook: `notebook/IDH_pipeline.ipynb` (generator `notebook/build_notebook.py`)
- tests: `tests/test_{inventory,check_trident,qa_stats,classifier,abmil,integration,notebook}.py`; smoke `tests/smoke/`
- docs: `graph.md`, `graph_template.md`, `checks.md`, `progress.md`, `README_RUN.md`, `build_evidence.txt`

**Decisions (graph.md §4):** D1–D7 initial; D8–D11 from user answers. Build changes: B1/B8 done by lead,
t-SNE+LR+predict merged into B5, ABMIL = B6/R7b, EXPECT_* and IDH_CONFIG added to contract,
integration test added as the gate for cross-node edges.

**D12 (user, 2026-12-08):** code at `/home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start/Medical_AI_start/IDH_task`; ALL outputs
(TRIDENT job incl. embeddings, results, logs, models, notebook, checks) at `/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start`.
Nothing is saved next to the code: `common.output_drive_ok()` — setup, check_env and check_notebook stop
without writing if `/media/pathorad3090/Expansion/Yoli_Shavit_Lab` is missing. Lead edited `checks/check_notebook.py` (B7 finished;
user requirement change, not a gate failure).

**D13 (2026-12-08):** TRIDENT pinned to commit 27f72476 (= the local copy, verified by diff); setup checks it out, R0 gate verifies it. Not vendored (licence CC BY-NC-ND; clone is git-ignored).

**D14 (user, 2026-12-08):** all downloads inside the env (`.venv/src/TRIDENT`, `.venv/cache/*`); R0 checks it. Data layout on pathorad3090 verified by simulation: labels from `mIDH` in train.csv/train_set_DX.csv (agree), 51/49, `coords_trident_output/` ignored, `mMGMT` not mistaken for the label.

**D15 (user, 2026-12-08):** conda-only env; fixed `_lib.sh` activation (conda envs have no bin/activate → would have run base python). Tested with a throwaway conda env: correct python, identity check True/False, missing env stops.

**Correction edges used:** B3 ×2 (extra-arg forwarding; numpy-2 repr in gate message), both accepted on attempt 1.
Lead self-fixes: `run_all.sh --list` side effect (created empty `~/noammajor/IDH_task/results/logs`, removed);
`check_env` now checks ipykernel; nbconvert kernel pinned.

**Open issues:**
- Label layout inside `train/` unknown → auto-detect; if it exits 2, set `LABELS_CSV` (README_RUN §3).
- UNI access via the PDF token unverified until R0 runs on the remote (fallback: conch_v15 + PATCH=512, explicitly).
- Seg-QA colour thresholds uncalibrated on real TCGA thumbnails.
- `notebook/build_notebook.py` re-generation overwrites filled `TODO(observe)` cells — edit the .ipynb, not the generator, after the run.
- Model selection LR vs ABMIL by the same CV AUC is mildly optimistic (documented in notebook).

**Next action:** user copies the folder to the remote (README_RUN §0), edits `config.env` + `secrets.env`, runs
`bash scripts/00_setup_env.sh` then `bash scripts/run_all.sh` in tmux. On resumption with Claude: bring back
`results/checks_summary.md` + `results/checks/*.txt` → update the R-rows of checks.md, add learned rules to graph.md §7.
