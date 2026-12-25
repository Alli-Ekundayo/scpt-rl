#!/usr/bin/env python3
"""Kaggle Batch B Runner: closes Main Problems 1, 3, 4, 6 & Fig. 5 using saved 3-seed +Pot checkpoints.

Designed to be run directly in a Kaggle T4 / T4x2 cell (or via `python scripts/kaggle_batch_b.py`).
Auto-discovers your saved 3-seed +Pot checkpoints (`iter_000000.pt` .. `iter_000250.pt`, `best.pt`)
under /kaggle/working and /kaggle/input, then executes 5 modular stages (each saved independently):
  - B1: BC+residual (iter 0) vs. PPO iteration curve (0/50/100/150/200/250 + best) on Test+OOD & Val
  - B2: SCPT-init SA vs. Greedy-init SA (3 seeds, matched per-board wall-clock, with routing)
  - B3: Publication 4-panel Fig. 5 on boatcontrol (631) & ciaa_acc (546): Expert | Greedy | Greedy-Shaped | SCPT-RL (+Pot)
  - B4: Full evaluation on the 8+ strictly fresh blind-test KiCad boards (BC+Pot, SCPT-RL 3s, Greedy, Greedy-Shaped, SA)
  - B5: 3-seed x 150-iter same-threshold (8.0 mm) soft decap training + strict mask-off evaluation
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

# ---------------------------------------------------------------------------
# Configuration (edit RUN_DIRS_OVERRIDE if your checkpoints live elsewhere)
# ---------------------------------------------------------------------------
REPO_ROOT = Path.cwd()
OUT_DIR = Path("/kaggle/working/batch_b_results") if Path("/kaggle/working").exists() else REPO_ROOT / "batch_b_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional manual override: {42: Path("..."), 123: Path("..."), 456: Path("...")}
RUN_DIRS_OVERRIDE: dict[int, Path] = {}

# Toggle stages individually if you want to split across Kaggle sessions:
RUN_B1_PPO_CURVE = True
RUN_B2_SCPT_INIT_SA = True
RUN_B3_FIG5_LAYOUTS = True
RUN_B4_BLIND_TEST = True
RUN_B5_SOFT_8MM_3SEED = True  # ~35-45 min on T4x2 (runs seeds 42 & 123 in parallel, then 456)

SEEDS = [42, 123, 456]
PPO_ITERS_TO_EVAL = [0, 50, 100, 150, 200, 250]

SCPT_PER_BOARD_BUDGETS_S = {
    "tc_logger_max232": 0.050,
    "MOD-RTC2_Rev_A": 0.071,
    "tc_logger_silabs": 0.073,
    "voltage_datalogger_afe": 0.078,
    "b-parasite__parasite": 0.879,
    "TinyFPGA-BX": 0.571,
    "twonkie": 0.867,
    "ethersweep": 3.186,
    "tokay-lite-pcb__ai-camera-rev3": 7.007,
    "ciaa_acc": 42.826,
    "boatcontrol": 59.555,
}

BLIND_TEST_CANDIDATE_REPOS = [
    ("greatscottgadgets__hackrf", "https://github.com/greatscottgadgets/hackrf.git"),
    ("greatscottgadgets__greatfet", "https://github.com/greatscottgadgets/greatfet.git"),
    ("greatscottgadgets__ubertooth", "https://github.com/greatscottgadgets/ubertooth.git"),
    ("FPGAwars__Alhambra-II-FPGA", "https://github.com/FPGAwars/Alhambra-II-FPGA.git"),
    ("LibreSolar__mppt-2420-hc", "https://github.com/LibreSolar/mppt-2420-hc.git"),
    ("solokeys__solo1", "https://github.com/solokeys/solo1.git"),
    ("joeycastillo__Sensor-Watch", "https://github.com/joeycastillo/Sensor-Watch.git"),
    ("Diodes-Delight__Piunora-Hardware", "https://github.com/Diodes-Delight/Piunora-Hardware.git"),
    ("Edgeberry__Edgeberry-Baseboard", "https://github.com/Edgeberry/Edgeberry-Baseboard.git"),
    ("esp-rs__esp-rust-board", "https://github.com/esp-rs/esp-rust-board.git"),
    ("devanlai__dap42", "https://github.com/devanlai/dap42.git"),
    ("im-tomu__fomu-hardware", "https://github.com/im-tomu/fomu-hardware.git"),
    ("rocketscream__TinyReflowController", "https://github.com/rocketscream/TinyReflowController.git"),
    ("ploopyco__nano-2-trackball", "https://github.com/ploopyco/nano-2-trackball.git"),
    ("AngelLM__ThorControlPCB", "https://github.com/AngelLM/ThorControlPCB.git"),
]


def discover_pot_checkpoints() -> dict[int, dict[str, Path]]:
    """Auto-discover saved 3-seed +Pot checkpoints across /kaggle/working and /kaggle/input."""
    found: dict[int, dict[str, Path]] = {s: {} for s in SEEDS}
    search_roots = [Path("/kaggle/working"), Path("/kaggle/input"), REPO_ROOT / "runs"]

    if RUN_DIRS_OVERRIDE:
        for s, d in RUN_DIRS_OVERRIDE.items():
            for pt in d.rglob("*.pt"):
                found[s][pt.stem] = pt
        return found

    candidates: list[Path] = []
    for root in search_roots:
        if root.exists():
            candidates.extend(root.rglob("*.pt"))

    # Prefer directories that contain `pot` / `250` / `scpt_s{seed}` and NOT `abl01`..`abl09`
    for pt in sorted(candidates):
        pstr = str(pt).lower()
        if any(x in pstr for x in ("abl0", "abl_0", "no_hpwl", "no_rings", "soft_decap", "kl008")):
            continue
        for s in SEEDS:
            if re.search(rf"(?:seed|s|_){s}(?:\b|_|/)", pstr):
                # Prefer directories with iter_000250 or `pot` in path
                cur = found[s].get(pt.stem)
                if cur is None or ("pot" in pstr and "pot" not in str(cur).lower()) or (pt.parent / "iter_000250.pt").exists():
                    found[s][pt.stem] = pt
    print("=== Discovered +Pot checkpoints ===")
    for s in SEEDS:
        print(f"  seed {s}: {sorted(found[s].keys())}")
    return found


def run_cmd(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def render_4panel_layout(board_path: str, ckpt_path: str, out_png: Path, title_name: str) -> None:
    """Render publication-grade 4-panel layout: Expert | Greedy | Greedy-Shaped | SCPT-RL (+Pot)."""
    sys.path.insert(0, str(REPO_ROOT))
    import pcb_parser
    from scpt.env.pcb_env import PcbPlacementEnv, env_config_from_ns
    from scpt.utils import load_cfg
    from scripts.eval import _build_and_load
    from scpt.training.eval_utils import evaluate_episode
    from scripts.eval_baselines import _greedy_min_hpwl_action, _greedy_shaped_action

    cfg = load_cfg("configs/kaggle_ijcai.yaml")
    env_cfg = env_config_from_ns(cfg.env)
    env = PcbPlacementEnv(board_path, env_cfg)

    def _run_greedy(shaped: bool):
        obs, _ = env.reset()
        done = False
        while not done:
            a = _greedy_shaped_action(env, obs["action_mask"]) if shaped else _greedy_min_hpwl_action(env, obs["action_mask"])
            obs, _r, term, trunc, _info = env.step(a)
            done = term or trunc
        des = copy.deepcopy(env.current_design())
        dj = json.dumps(des)
        return des, float(pcb_parser.hpwl(dj)), float(pcb_parser.clearance_cost(dj, 0.0))

    # 1. Expert
    exp_des = json.loads(env._expert_json)
    exp_hpwl = float(env.expert_hpwl_mm)
    exp_ov = float(env.expert_overlap_mm2)

    # 2. Greedy & 3. Greedy-Shaped
    grd_des, grd_hpwl, grd_ov = _run_greedy(shaped=False)
    gsh_des, gsh_hpwl, gsh_ov = _run_greedy(shaped=True)

    # 4. SCPT-RL (+Pot)
    encoder, policy, _vh, _lam, _cnames, model_d, model_pair_dim, _n_rot = _build_and_load(ckpt_path, cfg)
    policy.eval()
    if encoder is not None:
        encoder.eval()
    evaluate_episode(policy, encoder, env, model_d, model_pair_dim, stochastic=False, precision="fp32")
    scpt_des = copy.deepcopy(env.current_design())
    dj = json.dumps(scpt_des)
    scpt_hpwl, scpt_ov = float(pcb_parser.hpwl(dj)), float(pcb_parser.clearance_cost(dj, 0.0))

    panels = [
        (f"Native Expert\nHPWL={exp_hpwl:.0f}mm (1.00×) ov={exp_ov:.1f}mm²", exp_des),
        (f"Greedy min-ΔHPWL\nHPWL={grd_hpwl:.0f}mm ({grd_hpwl/exp_hpwl:.2f}×) ov={grd_ov:.1f}mm²", grd_des),
        (f"Greedy-Shaped\nHPWL={gsh_hpwl:.0f}mm ({gsh_hpwl/exp_hpwl:.2f}×) ov={gsh_ov:.1f}mm²", gsh_des),
        (f"SCPT-RL (+Pot.)\nHPWL={scpt_hpwl:.0f}mm ({scpt_hpwl/exp_hpwl:.2f}×) ov={scpt_ov:.1f}mm²", scpt_des),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.55), dpi=300)
    bounds = exp_des["board"]["bounds"]
    bx, by, bw, bh = float(bounds["x"]), float(bounds["y"]), float(bounds["w"]), float(bounds["h"])

    for ax, (subtitle, des) in zip(axes, panels):
        ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec="#111111", lw=1.3))
        comps = des["components"]
        positions = des["placement"]["positions"]

        # Draw ratsnest (light red)
        for net in des.get("nets", []):
            pts = []
            for pr in net.get("pads", []):
                if not isinstance(pr, (list, tuple)) or len(pr) < 2:
                    continue
                ci, pi = int(pr[0]), int(pr[1])
                if ci >= len(positions) or positions[ci] is None:
                    continue
                px, py = float(positions[ci]["position"][0]), float(positions[ci]["position"][1])
                pts.append((px, py))
            if 2 <= len(pts) <= 20:
                cx0, cy0 = pts[0]
                for cx1, cy1 in pts[1:]:
                    ax.plot([cx0, cx1], [cy0, cy1], color="#d62728", alpha=0.14, lw=0.45, zorder=2)

        # Draw component footprints
        for ci, pos in enumerate(positions):
            if pos is None:
                continue
            c = comps[ci]
            w = float(c.get("width", 1.0))
            h = float(c.get("height", 1.0))
            rot = float(pos.get("rotation_deg", 0.0)) % 180.0
            if 45.0 < rot < 135.0:
                w, h = h, w
            px, py = float(pos["position"][0]), float(pos["position"][1])
            fc = "#6baed6" if not pos.get("bottom_layer", False) else "#9ecae1"
            ax.add_patch(Rectangle((px - w / 2, py - h / 2), w, h, fc=fc, ec="#2171b5", lw=0.3, alpha=0.55, zorder=1))

        ax.set_xlim(bx - 0.03 * bw, bx + 1.03 * bw)
        ax.set_ylim(by - 0.03 * bh, by + 1.03 * bh)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(subtitle, fontsize=8.0, fontweight="bold", pad=4)

    fig.suptitle(title_name, fontsize=9.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.6)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved 4-panel layout figure -> {out_png}", flush=True)


def fetch_blind_boards(dst_dir: Path) -> list[str]:
    """Fetch & validate the exact same strictly fresh blind-test KiCad boards."""
    sys.path.insert(0, str(REPO_ROOT))
    from scpt.env.pcb_env import PcbPlacementEnv, env_config_from_ns
    from scpt.utils import load_cfg

    dst_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(str(p) for p in dst_dir.glob("*.kicad_pcb"))
    if len(existing) >= 8:
        print(f"Reusing {len(existing)} cached blind-test boards in {dst_dir}")
        return existing

    cfg = load_cfg("configs/kaggle_ijcai.yaml")
    env_cfg = env_config_from_ns(cfg.env)
    valid_paths: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for tag, url in BLIND_TEST_CANDIDATE_REPOS:
            if len(valid_paths) >= 10:
                break
            cdir = tmp_path / tag
            cp = subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(cdir)],
                                capture_output=True, text=True, timeout=45)
            if cp.returncode != 0:
                continue
            ls = subprocess.run(["git", "-C", str(cdir), "ls-tree", "-r", "--name-only", "HEAD"],
                                capture_output=True, text=True, timeout=20)
            pcbs = [f.strip() for f in ls.stdout.splitlines() if f.strip().lower().endswith(".kicad_pcb") and "backup" not in f.lower() and "panel" not in f.lower()]
            for rel in pcbs[:4]:
                co = subprocess.run(["git", "-C", str(cdir), "checkout", "HEAD", "--", rel],
                                    capture_output=True, text=True, timeout=30)
                sf = cdir / rel
                if co.returncode != 0 or not sf.exists():
                    continue
                try:
                    env = PcbPlacementEnv(str(sf), env_cfg)
                    if 8 <= env.n_placeable <= 700 and env.expert_hpwl_mm > 10.0:
                        obs, _ = env.reset()
                        if float(obs["action_mask"].sum()) > 0:
                            out_f = dst_dir / f"{tag}__{sf.stem}.kicad_pcb"
                            shutil.copy2(sf, out_f)
                            valid_paths.append(str(out_f))
                            print(f"  [blind] {out_f.name} (N_pl={env.n_placeable})")
                            break
                except Exception:
                    continue
    return sorted(valid_paths)


def main() -> None:
    budget_file = OUT_DIR / "scpt_budgets.json"
    budget_file.write_text(json.dumps(SCPT_PER_BOARD_BUDGETS_S, indent=2))
    ckpts = discover_pot_checkpoints()

    # ------------------------------------------------------------------
    # B1: PPO Iteration Curve (0 [BC+residual] / 50 / 100 / 150 / 200 / 250 / best)
    # ------------------------------------------------------------------
    if RUN_B1_PPO_CURVE:
        print("\n================ B1: PPO ITERATION CURVE (BC+RESIDUAL -> 250) ================", flush=True)
        ckpt_specs: list[str] = []
        for s in SEEDS:
            for it in PPO_ITERS_TO_EVAL:
                key = f"iter_{it:06d}"
                if key in ckpts[s]:
                    ckpt_specs.append(f"s{s}_i{it}={ckpts[s][key]}")
            if "best" in ckpts[s]:
                ckpt_specs.append(f"s{s}_best={ckpts[s]['best']}")
        if ckpt_specs:
            # Evaluate on Held-Out Test + OOD (with routing on Test)
            run_cmd([
                sys.executable, "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--split", "test_ood",
                "--methods", "expert", "greedy", "greedy_shaped",
                "--checkpoints", *ckpt_specs,
                "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                "--output", str(OUT_DIR / "b1_ppo_curve_test_ood.json"),
                "--summary-md", str(OUT_DIR / "b1_ppo_curve_test_ood.md"),
            ])
            # Also evaluate on Val (9) to report exact checkpoint selection audit!
            run_cmd([
                sys.executable, "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--split", "val",
                "--methods", "expert", "greedy",
                "--checkpoints", *ckpt_specs,
                "--output", str(OUT_DIR / "b1_ppo_curve_val.json"),
                "--summary-md", str(OUT_DIR / "b1_ppo_curve_val.md"),
            ])
        else:
            print("[WARN] No +Pot checkpoints found! Set RUN_DIRS_OVERRIDE at top of script.", flush=True)

    # ------------------------------------------------------------------
    # B2: SCPT-init SA vs. Greedy-init SA (3 seeds, matched budget)
    # ------------------------------------------------------------------
    if RUN_B2_SCPT_INIT_SA:
        print("\n================ B2: SCPT-INIT SA vs. GREEDY-INIT SA ================", flush=True)
        best_specs = []
        for s in SEEDS:
            p = ckpts[s].get("best") or ckpts[s].get("iter_000250")
            if p is not None:
                best_specs.append(f"scpt_s{s}={p}")
        if best_specs:
            run_cmd([
                sys.executable, "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--split", "test_ood",
                "--methods", "expert", "greedy", "sa_matched",
                "--sa-init", "greedy",
                "--sa-budget-json", str(budget_file),
                "--checkpoints", *best_specs,
                "--sa-from-checkpoints",
                "--seeds", "42", "123", "456",
                "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                "--output", str(OUT_DIR / "b2_scpt_vs_greedy_init_sa.json"),
                "--summary-md", str(OUT_DIR / "b2_scpt_vs_greedy_init_sa.md"),
            ])

    # ------------------------------------------------------------------
    # B3: Real Fig. 5 (Expert | Greedy | Greedy-Shaped | SCPT-RL +Pot)
    # ------------------------------------------------------------------
    if RUN_B3_FIG5_LAYOUTS:
        print("\n================ B3: REAL FIG. 5 (+POT) LAYOUTS ================", flush=True)
        # Pick median-performing seed (or seed 123 which gets 0.94x ciaa / 1.33x boat)
        ckpt_fig = ckpts[123].get("best") or ckpts[123].get("iter_000250") or ckpts[42].get("best") or ckpts[42].get("iter_000250")
        if ckpt_fig is not None:
            render_4panel_layout("dataset/base_raw/boatcontrol.kicad_pcb", str(ckpt_fig), OUT_DIR / "fig5_boatcontrol_pot.png", "boatcontrol (631 placeable parts, strictly fresh OOD)")
            render_4panel_layout("dataset/base_raw/ciaa_acc.kicad_pcb", str(ckpt_fig), OUT_DIR / "fig5_ciaa_pot.png", "ciaa_acc (546 placeable parts, OOD)")

    # ------------------------------------------------------------------
    # B4: Strictly Fresh Blind Test (8-10 Brand-New Unseen Repos)
    # ------------------------------------------------------------------
    if RUN_B4_BLIND_TEST:
        print("\n================ B4: STRICTLY FRESH BLIND TEST ================", flush=True)
        blind_boards = fetch_blind_boards(OUT_DIR / "blind_test_boards")
        if blind_boards:
            specs = []
            for s in SEEDS:
                if "iter_000000" in ckpts[s]:
                    specs.append(f"bc_pot_s{s}={ckpts[s]['iter_000000']}")
                p = ckpts[s].get("best") or ckpts[s].get("iter_000250")
                if p is not None:
                    specs.append(f"scpt_s{s}={p}")
            run_cmd([
                sys.executable, "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--boards", *blind_boards,
                "--methods", "expert", "expert_legalized", "greedy", "greedy_shaped", "sa_matched",
                "--sa-init", "greedy",
                "--checkpoints", *specs,
                "--sa-from-checkpoints",
                "--seeds", "42", "123", "456",
                "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                "--output", str(OUT_DIR / "b4_blind_test_full.json"),
                "--summary-md", str(OUT_DIR / "b4_blind_test_full.md"),
            ])

    # ------------------------------------------------------------------
    # B5: 3-Seed Same-Threshold (8.0 mm) Soft Decap Penalty (No Guard 5 Rings)
    # ------------------------------------------------------------------
    if RUN_B5_SOFT_8MM_3SEED:
        print("\n================ B5: 3-SEED SAME-THRESHOLD 8.0 mm SOFT DECAP ================", flush=True)
        cfg_8mm = Path("configs/ablations/10_soft_decap_8mm_no_rings.yaml")
        if not cfg_8mm.exists():
            src_01 = Path("configs/ablations/01_soft_decap_no_rings.yaml").read_text()
            txt = (
                src_01.replace("01_soft_decap_no_rings", "10_soft_decap_8mm_no_rings")
                .replace("decap_radius_mm: 2.0", "decap_radius_mm: 8.0")
                .replace("c_decap: 0.04", "c_decap: 0.005")
                .replace("dual_max_lambda: 2.5", "dual_max_lambda: 5.0")
            )
            cfg_8mm.write_text(txt)

        import torch
        n_gpu = torch.cuda.device_count()
        run_root = OUT_DIR / "runs_soft_8mm"
        run_root.mkdir(parents=True, exist_ok=True)

        def _train_cmd(seed: int) -> list[str]:
            return [
                sys.executable, "scripts/train.py",
                "--config", str(cfg_8mm),
                "--seed", str(seed),
                "--out-dir", str(run_root / f"soft8mm_s{seed}"),
            ]

        # Run seeds 42 & 123 in parallel if 2 GPUs exist, then seed 456
        if n_gpu >= 2:
            env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
            env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
            p0 = subprocess.Popen(_train_cmd(42), env=env0)
            p1 = subprocess.Popen(_train_cmd(123), env=env1)
            assert p0.wait() == 0 and p1.wait() == 0
            subprocess.run(_train_cmd(456), env=env0, check=True)
        else:
            for s in SEEDS:
                run_cmd(_train_cmd(s))

        # Strictly mask-off evaluation using 10_soft_decap_8mm_no_rings.yaml
        soft_specs = []
        for s in SEEDS:
            cdir = run_root / f"soft8mm_s{s}" / "checkpoints"
            p = cdir / "best.pt" if (cdir / "best.pt").exists() else cdir / "iter_000150.pt"
            soft_specs.append(f"soft8mm_s{s}={p}")
        run_cmd([
            sys.executable, "scripts/eval_baselines.py",
            "--config", str(cfg_8mm),
            "--split", "test_ood",
            "--methods", "expert", "greedy",
            "--checkpoints", *soft_specs,
            "--no-parent-rings",
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--output", str(OUT_DIR / "b5_soft_decap_8mm_3seed_maskoff.json"),
            "--summary-md", str(OUT_DIR / "b5_soft_decap_8mm_3seed_maskoff.md"),
        ])

    print(f"\nALL BATCH B STAGES COMPLETE! Results saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
