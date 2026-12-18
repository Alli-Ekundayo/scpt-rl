# SCPT-RL IJCAI 2027 — Free Kaggle GPU Experiment Runbook

This runbook lets you execute **every single experiment recommended for IJCAI 2027 acceptance**—baselines, legality audit, 3-seed uninterrupted 1,000-iter runs, constraint/KL & architecture ablations, common-net routing, and RL-PCB circuit comparisons—for **$0** using Kaggle's free **30 hours/week GPU quota** (`GPU T4 x2`, 2 × 16 GB VRAM, 12-hour max session).

---

## Pre-Flight: Push Repo (or Upload as Private Kaggle Dataset)

1. Commit and push the latest changes (including `scripts/eval_baselines.py`, `scripts/kaggle_setup.sh`, `configs/kaggle_ijcai.yaml`, `configs/ablations/`, and `notebooks/kaggle_*.ipynb`) to GitHub—or zip the repo and upload it as a private Kaggle Dataset (`scpt-rl-repo`).
2. In Cell 1 of each notebook, either:
   - Set `REPO_URL = "https://github.com/<your-user>/scpt-rl.git"`, **OR**
   - Attach your uploaded `scpt-rl-repo` dataset as a Kaggle Input (Cell 1 auto-detects any input dataset containing `pyproject.toml`!).

---

## Kaggle Settings Checklist (Every Notebook)

| Setting | Notebook 1 (Baselines) | Notebook 2 (Multi-Seed) | Notebook 3 (Ablations) | Notebook 4 (Final Eval) |
|---|---|---|---|---|
| **Accelerator** | `CPU` or `GPU T4 x2` | **`GPU T4 x2`** | **`GPU T4 x2`** | **`GPU T4`** |
| **Internet** | `On` | `On` | `On` | `On` |
| **Persistence** | `Files only` | `Files only` | `Files only` | `Files only` |
| **Estimated Time** | ~30–45 min (0 GPU hrs if CPU!) | ~9.5 h × 2 sessions (3 seeds) | ~3 h × 4 batches (~12 h total) | ~30 min |
| **Attach Inputs** | *(none, or `scpt-rl-repo`)* | Notebook 1 output (`wheels/`) | Notebook 1 output (`wheels/`) | Notebooks 1 + 2 + 3 outputs |

> **Total Free GPU Budget:** ~28–31 GPU-hours across all 3 seeds (1,000 iters each) + all 8 ablations (2 seeds × 150 iters each) + final routing/CI eval—fits inside **1–2 weeks of Kaggle's free 30 h/week GPU quota at $0 cost**.

---

## Recommended Order of Operations

### Step 1 — Run [kaggle_01_baselines_and_audits.ipynb](kaggle_01_baselines_and_audits.ipynb) *(CPU — 0 GPU quota!)*
- Builds and caches release Rust wheels (`pcb_parser`, `pcb_router`) into `/kaggle/working/wheels/`.
- Verifies all Python + Rust tests pass (`pytest tests/ -q`), including the de-flaked `PModBoard` test.
- Runs **Native Expert**, **Expert Legalized** (exact rejection rate + Tier 1–4 firing counts per board), **Random-Legal (3 seeds)**, **Greedy min-ΔHPWL constructive**, **SA-matched (3 seeds)**, and **SA-10× (3 seeds)** under `courtyard_fallback` + deterministic `pcb_router` common-net routing on both `val` (9) and `test_ood` (9 Test + `ciaa_acc` 566 + `boatcontrol` 677).
- Optionally clones `LukeVassallo/RL_PCB` and evaluates Expert, Legalized-Expert, Greedy, and SA on RL-PCB's own published circuits.
- **After completion:** Click **Save Version → Save & Run All**, then click **Output → New Dataset** (name it e.g. `scpt-rl-wheels-and-baselines`) so Notebooks 2–4 skip Rust compilation in 3 seconds!

> **Sanity Gate (before spending GPU hours):** Check `baselines_test_ood.md`! See immediately what **Greedy min-ΔHPWL** and **SA-matched / SA-10×** score on Medium and Large boards under your exact mask & ordering.

### Step 2 — Run [kaggle_02_train_multiseed.ipynb](kaggle_02_train_multiseed.ipynb) *(GPU T4 × 2)*
- Uses `configs/kaggle_ijcai.yaml`:
  - `precision: fp16` (T4 Tensor Cores; strict `fp32` logit head + strict `fp32` greedy eval).
  - `max_query_tokens: 24576`, `minibatch_size: 32` (zero OOM on 16 GB T4).
  - Strict **58 Train / 9 Val / 9 Untouched Test / 2 OOD Mega** split.
  - Permanent `iter_0` BC KL anchor (`kl_coef: 0.08`, `bc_aux_coef: 0.05`), Guard 5 parent-anchored ring masks (`enforce_parent_rings: true`), tightened budgets (`c_decap: 0.04`), and deterministic `route_eval: true`.
- **Session 2A:** Set `SEEDS = [42, 123]` — trains both seeds in parallel on `cuda:0` and `cuda:1` with `--max-runtime-minutes 570` (9.5h graceful stop).
- **Session 2B (if 2A stops before iter 1000):** Attach Session 2A output dataset, keep `AUTO_RESUME = True` — resumes seamlessly with **restored Adam optimizer state and original `iter_0` BC KL anchor**!
- **Session 2C:** Set `SEEDS = [456]` (or `[456, 789]`) to complete ≥3 full 1,000-iter seeds.

### Step 3 — Run [kaggle_03_ablations.ipynb](kaggle_03_ablations.ipynb) *(GPU T4 × 2)*
Run 4 short sessions (~2.5–3.5h each, 2 ablations in parallel × 2 seeds × 150 PPO iters):
- **`BATCH = "batch1"`**: `01_soft_decap_no_rings` (hard ring mask vs. soft `c_decap` on the same rule!) + `02_kl002_no_aux` ($\beta_{\text{KL}}=0.02$ drift test).
- **`BATCH = "batch2"`**: `03_kl008_no_aux` (iter-0 KL alone vs. KL + aux BC) + `04_no_gnn` (`gnn_layers=0`).
- **`BATCH = "batch3"`**: `05_no_null_slot` + `06_no_dist_bias`.
- **`BATCH = "batch4"`**: `07_no_d4_aug` + `08_no_pair_feats`.

### Step 4 — Run [kaggle_04_aggregate_and_paper_figs.ipynb](kaggle_04_aggregate_and_paper_figs.ipynb) *(GPU T4, ~30 min)*
- Attach outputs from Notebooks 1, 2 (all seeds), and 3 (all 4 batches).
- Evaluates **every method & ablation** on the untouched **Test (9) + OOD (`ciaa_acc` 566, `boatcontrol` 677)** splits with:
  - 1,000-resample **bootstrap 95% CIs** over boards,
  - **Common-net-normalized** `pcb_router` WL & via ratios (`routed_nets(method) ∩ routed_nets(expert)`),
  - **Measured inference wall-clock vs. $N$** (log–log scaling plot `fig_wallclock_scaling.png`),
  - **Per-board Tier 1–4 firing statistics**,
  - **10-rule scorecard across ALL methods**,
  - Direct evaluation of trained SCPT-RL v6 checkpoints on **Luke Vassallo's `RL_PCB` circuits**.
- Download `/kaggle/working/paper_artifacts/` and drop the updated tables & light-theme figures straight into `paper/main.tex`!
