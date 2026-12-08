# graph_template.md — reusable graph: WSI slide-level classification with TRIDENT

Use this to start a new task of the same shape (WSIs → TRIDENT → embeddings → slide-level
classifier → test predictions + notebook), on a remote machine without Claude. Copy `IDH_task/`,
then change only the items marked ✎. The worked instance is `graph.md` (IDH, TCGA brain).

## Parameters ✎
| param | IDH instance | meaning |
|---|---|---|
| DATA_DIR layout | `train/`, `test/`, labels auto-detected | split by top-level folders; labels via subfolders / table / `LABELS_CSV` |
| label | IDH+ (1) / IDH- (0) | `POS_NAME`, `NEG_NAME` in `src/common.py` |
| counts | 100 (51/49) + 25 | `EXPECT_*` in config.env |
| case id | TCGA barcode first 12 chars | `case_id_from_slide()` — **grouping unit for CV** |
| encoder | `uni_v1`, 256 px @ 20× | encoder locks patch size + mag (TRIDENT reference.md table) |
| classifier | LR on mean-pooled + ABMIL comparison | `src/train_classifier.py`, `src/train_abmil.py` |

## RUN graph (remote) — one script + one code gate per node
```
R0 env ─► R1 inventory ─► R2 seg ─┬─► R3 seg QA
                                   └─► R4 coords ─┬─► R4b patch stats
                                                  └─► R5 feats ─► R6 slide emb ─┬─► R7 LR ──┬─► R8 predict (once) ─► R9 notebook ─► collect
                                                                                └─► R7b MIL ┘
```
Every gate writes `results/checks/<node>.txt` (PASS/FAIL :: evidence); `run_all.sh` stops at the first
FAIL and prints `--from <step>`; `collect_checks.py` merges and leaves missing gates `unresolved`.

## BUILD graph (here)
B0 contract (lead: config.env, common.py, file schemas) → B1…B6 in parallel, each owning disjoint files
+ its own pytest on synthetic data → integration test across node edges (lead) → B7 notebook (needs
B2–B6 code) → B8 run_all/README (lead) → B9 smoke fixture (public slides, CPU, otsu, resnet50) → B10 docs.

## Invariants (do not weaken)
- CV grouped by patient; hyperparameters by nested CV; test set touched once (R8).
- Reward/label never inferred silently: ambiguous labels → exit 2 + tree print.
- Encoder ↔ patch size/mag pair changed together or not at all; a failing encoder load stops the run instead of falling back.
- Tokens only via git-ignored `secrets.env`; secret scan in the completion checklist.
- Correction edge: failing gate → producing node only, with evidence, max 3 attempts.
- Run every test under the numpy/python major versions the remote will use.

## Completion checklist template
C1 B-node checks pass · C2 smoke run (or explicitly skipped) · C3 notebook executes · C4 no secrets ·
C5 remote gates PASS · C6 predictions CSV schema/count · C7 every question answered · C8 graph.md = what ran.

## Learned rules
Start from `graph.md` §7. They apply to any TRIDENT project.
