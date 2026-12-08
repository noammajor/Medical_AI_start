# README_RUN — how to run the IDH pipeline on the remote machine

You will run this without Claude, so every step below is a command you can copy.
The design (nodes, files passed between them, checks) is in `graph.md`. This file is the runbook.

## 0. Get the code onto the remote (git)

First time (on the remote):
```bash
cd /home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start
git clone https://github.com/noammajor/Medical_AI_start.git && cd Medical_AI_start
git checkout idh-task-pipeline
cd IDH_task
```
After changes are pushed from the Mac: `git pull` inside `Medical_AI_start/`.
`secrets.env`, `.venv`, `third_party/` are git-ignored, so pulling never touches them.

Two locations on the remote (set in `config.env`):

| what | where | why |
|---|---|---|
| code, `.venv` (incl. TRIDENT clone in `.venv/src/` and **every download**: pip packages, UNI + segmentation model weights in `.venv/cache/`) | `/home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start/Medical_AI_start/IDH_task` (`WORK_ROOT`) | small; fast home disk |
| everything the pipeline produces: TRIDENT job (contours, patch coords, **patch embeddings** `features_uni_v1/`), slide embeddings, models, figures, logs, checks, executed notebook, `predictions_test.csv` | `/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start` (`OUT_ROOT`) → `trident_job/` + `results/` | large (embeddings are GBs) |

The setup script refuses to run if `/media/pathorad3090/Expansion/Yoli_Shavit_Lab` does not exist, which usually means
the drive is not mounted. It never creates that folder itself, so nothing gets written to the system
disk by mistake.

## 1. Configure (on the remote, once)

```bash
cd /home/pathorad3090/Projects/Yoli_Shavit_Lab/Noam_IDH_Start/Medical_AI_start/IDH_task
nano config.env          # set DATA_DIR (the folder that contains train/ and test/); check WORK_ROOT/OUT_ROOT
cp secrets.env.example secrets.env && nano secrets.env   # paste the HuggingFace token from the task PDF
chmod 600 secrets.env    # the token is a shared lab credential: never commit or print it
ls "$(grep ^DATA_DIR config.env | cut -d= -f2 | awk '{print $1}')"   # should show train/ and test/
```

## 2. Set up the environment (once, ~10 min)

```bash
bash scripts/00_setup_env.sh
```
This creates a **conda** env at `IDH_task/.venv` (`conda create -p`, Python 3.11; conda must work in your terminal: `conda --version`), clones TRIDENT into `.venv/src/TRIDENT` and checks out the pinned commit (`TRIDENT_COMMIT` in config.env: the exact version this code was tested against; don't change it casually), creates the output folders on /Expansion, installs
everything inside the env, and runs the **R0 check**. It also loads UNI once, which proves the token
has access. If the check says `encoder 'uni_v1' loads :: FAIL`, the token's HF account has no UNI
access. Set `ENCODER=conch_v15`, `PATCH=512` in config.env (or ask the lab). Never change only one
of the encoder/patch values: each encoder was trained at one patch size.

## 3. Run everything

In the table below, `results/...` and `trident_job/...` mean `/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start/results/...` (and `.../trident_job/...`).

```bash
tmux new -s idh                          # so a dropped SSH session doesn't kill the run
bash scripts/run_all.sh                  # add --ablation to also test --remove_penmarks (GPU only)
# detach: Ctrl-b d   re-attach: tmux attach -t idh
```

| Step (`--only <step>`) | What happens | Typical time (1 GPU) | Look at |
|---|---|---|---|
| `env` | R0 check again | <1 min | `results/env_report.txt` |
| `inventory` | finds 125 slides, reads mpp/size, labels from folders/CSV | 1–2 min | `results/manifest.csv` |
| `seg` | TRIDENT tissue segmentation (HEST model) | ~45 min (PDF) | `$OUT_ROOT/trident_job/contours/*.jpg` |
| `seg_qa` | tissue-area stats, flags, contact sheets | 1–3 min | `results/seg_qa/contact_sheet_*.jpg`, `seg_qa_summary.md` |
| `ablation` | (optional) re-segment flagged slides with `--remove_penmarks` | minutes | `results/seg_qa_penmarks/area_before_after.csv` |
| `coords` | patch grid 256 px @ 20× | 5–15 min | `trident_job/20x_256px_0px_overlap/visualization/` |
| `patch_stats` | patches per slide / per case, example patches | 2–5 min | `results/patches/` |
| `feats` | UNI embeddings for every patch | 1–4 h (depends on #patches) | `features_uni_v1/*.h5` |
| `embed` | mean-pool to slide vectors, t-SNE | 2–5 min | `results/tsne_uni_v1.png` |
| `lr` | logistic regression, nested patient-grouped CV, baselines, permutation test | <1 min | `results/model/cv_metrics.json` |
| `abmil` | attention-MIL comparison (skip with `--no_abmil`) | 5 min GPU / 30 min CPU | `results/model_abmil/` |
| `predict` | picks LR or ABMIL by CV AUC, predicts the 25 test slides **once** | seconds | `results/predictions_test.csv` |
| `notebook` | executes `notebook/IDH_pipeline.ipynb` + HTML | 1–2 min | `results/notebook/IDH_pipeline.html` |
| `collect` | merges every check into one table | seconds | `results/checks_summary.md` |

If a step's check FAILs, `run_all.sh` stops and prints the exact command to resume. Fix that step
only, then `bash scripts/run_all.sh --from <step>`. TRIDENT steps skip slides that are already done.
Common fixes:
- `inventory` exits 2 (labels not found): make a CSV `slide_id,label` (label = IDH+/IDH-) and set
  `LABELS_CSV=` in config.env.
- leftover `.lock` files after a killed run (the check says so): re-run that TRIDENT step with
  the flag, e.g. `bash scripts/03_coords.sh --clear_dead_locks`, then `bash scripts/run_all.sh --from patch_stats`.
- slides with zero tissue/patches: see `trident_job/wsi_states/<slide>__*.json` for the reason.

## 4. Your manual part (the learning part)

1. Open the contact sheets (`results/seg_qa/`) and answer Q2.1–2.3. Flagged slides are shown first.
   Write your observations into the `TODO(observe)` cells of the notebook, then re-run
   `bash scripts/run_all.sh --only notebook`.
2. Read the notebook top to bottom. Every number in it comes from a file in `results/`.

## 5. What to send / bring back

- To the lab: `results/predictions_test.csv` and the notebook (`results/notebook/IDH_pipeline.ipynb` + `.html`).
- Back to this repo (to close the remote checks in `checks.md`), from `/media/pathorad3090/Expansion/Yoli_Shavit_Lab/Noam_IDH_Start/`: `results/checks_summary.md`,
  `results/checks/*.txt`, `results/env_report.txt`, `results/model/cv_metrics.json`,
  `results/model_selection.json`. These are small text files; no slide data and no token.

## 6. Optional: local smoke test (this Mac, CPU, before going remote)

```bash
bash tests/smoke/run_smoke.sh     # 3 public slides, fake labels, otsu + resnet50; only PASS/FAIL matters
```
