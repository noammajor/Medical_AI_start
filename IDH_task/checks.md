# checks.md — one row per requirement (verdict: pass | fail | unresolved)

Build-side evidence: `build_evidence.txt` (2026-12-08 11:49). Remote evidence arrives as
`results/checks_summary.md` + `results/checks/*.txt` (see README_RUN.md §5).

| node | requirement | verdict | evidence |
|---|---|---|---|
| B0 | config.env parses; get_paths resolves; case_id from TCGA barcode | pass | lead run: `TCGA-DU-6407-01Z…` → `TCGA-DU-6407`; feats_dir `…/20x_256px_0px_overlap/features_uni_v1` |
| B0 | grouped folds: no patient in two folds; metrics with bootstrap CI | pass | lead run: 5 folds × 4 slides; `make_grouped_folds` asserts; used by B5+B6 |
| B1 | setup script syntax-valid | pass | build_evidence.txt `ok scripts/00_setup_env.sh` |
| D12 | outputs only on /Expansion; missing drive → env + notebook gates stop without writing anything | pass | build_evidence.txt (split-roots PASS; missing-drive FAIL, no dirs created); no local results/ |
| B1 | env gate runs (CPU mode, resnet50 loads, ipykernel checked) | pass | scratch config run: `GATE PASS` R0_env (encoder load done once; ipykernel re-check with --skip_encoder) |
| B2 | inventory: label subfolders / label CSV / ambiguous→exit 2 / case grouping / mpp list rule | pass | `tests/test_inventory.py` 45 passed (lead re-run, both pythons) |
| B3 | TRIDENT scripts syntax-valid, forward extra args (`--clear_dead_locks`) | pass | build_evidence.txt bash -n; `grep '"$@"'` 1 per script (correction 1) |
| B3 | check_trident gate: seg/coords/feats pass + every fail mode | pass | `tests/test_check_trident.py` 23 passed on numpy 2.5.5 and 1.26.4 (correction 2: numpy-2 repr) |
| B4 | seg QA + patch stats + both gates | pass | `tests/test_qa_stats.py` 5 passed (venv) |
| B4 | colour heuristics calibrated on real TCGA thumbnails | unresolved | only synthetic data; flags are a review aid, the human answers Q2.1–2.3 |
| B5 | aggregation, nested grouped CV LR, baselines, permutation, predict + 3 gates; test rows never used in training | pass | `tests/test_classifier.py` 5 passed (poisoned-test-rows test) |
| B6 | ABMIL forward/attention, same folds as LR, gate | pass | `tests/test_abmil.py` 4 passed |
| B6/B5 | cross-node edges: LR folds → ABMIL → selection → all gates → collector (missing gates shown unresolved) | pass | `tests/test_integration.py` 1 passed |
| B7 | notebook: heading + content for every PDF question; executes with no errors on full and partial synthetic results | pass | `tests/test_notebook.py` 4 passed; structure gate PASS (build_evidence.txt) |
| B8 | run_all.sh / collect_checks / README_RUN | pass | bash -n ok; collector exercised in test_integration |
| C1 | all B-node files exist and their checks pass | pass | 87 passed (venv, numpy 2.5.5); 86 passed + 1 skipped (anaconda, no openslide) |
| C2 | local smoke run (B9) all gates PASS | unresolved | built, **not run** by user decision D10 → `bash tests/smoke/run_smoke.sh` |
| C3 | notebook executes on real/smoke artifacts | unresolved | only executed on synthetic artifacts (B7 tests) |
| C4 | no HF token anywhere in the tree | pass | build_evidence.txt secret scan: none |
| R0 | env on remote (GPU, imports, UNI loads with PDF token) | unresolved | awaiting results/checks/R0_env.txt |
| R1 | manifest: 100 train (51/49) + 25 test, all readable, mpp present | unresolved | awaiting results/checks/R1_manifest.txt |
| R2 | segmentation: geojson + contour per slide, no errors/empty tissue | unresolved | awaiting results/checks/R2_seg.txt |
| R3 | seg QA outputs + human answers to Q2.1–2.3 | unresolved | awaiting results/checks/R3_seg_qa.txt + filled `TODO(observe)` cells |
| R4 | coords: h5 per slide, n>0, attrs match 20×/256 | unresolved | awaiting results/checks/R4_coords.txt |
| R4b | patch counts per slide = per case = h5 total | unresolved | awaiting results/checks/R4b_patch_stats.txt |
| R5 | features: (n,1024), n == coords, finite | unresolved | awaiting results/checks/R5_feats.txt |
| R6 | 125 slide embeddings + t-SNE | unresolved | awaiting results/checks/R6_embeddings.txt |
| R7 | grouped nested CV, no leakage, metrics + baselines + permutation | unresolved | awaiting results/checks/R7_classifier.txt |
| R7b | ABMIL on the same folds | unresolved | awaiting results/checks/R7b_abmil.txt |
| R8 | 25 test predictions, valid schema | unresolved | awaiting results/checks/R8_predictions.txt |
| R9 | executed notebook: no errors, all questions answered | unresolved | awaiting results/checks/R9_notebook.txt |
