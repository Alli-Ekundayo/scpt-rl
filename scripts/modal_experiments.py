#!/usr/bin/env python3
"""Modal runner for the full SCPT-RL IJCAI 2027 experiment suite (Notebooks 1-4).

Executes every experiment expressed in:
  - notebooks/kaggle_01_baselines_and_audits.ipynb     (Stage 1: pytest + baselines + RL_PCB)
  - notebooks/kaggle_02_train_multiseed.ipynb          (Stage 2: 3-seed x 1,000-iter v6 training)
  - notebooks/kaggle_03_ablations.ipynb                (Stage 3: 8 ablations x 2 seeds x 150 iters + batch evals)
  - notebooks/kaggle_04_aggregate_and_paper_figs.ipynb (Stage 4: unified test+OOD eval, CIs, figures, RL_PCB)

Design highlights:
  - Uses existing Modal Volume ``scpt-rl-dataset`` (zero local dataset upload!).
  - Persists all checkpoints, logs, JSON/MD tables, and figures to ``scpt-rl-runs`` at ``/runs``.
  - Deploys cleanly (``modal deploy``) and runs an in-cloud orchestrator so local network
    hiccups NEVER interrupt running Modal jobs.
  - Periodic 5-minute volume commits + automatic checkpoint resume on retry/restart.

Usage::

    # 1. Deploy the app (fast, <1 MB upload; reuses cached Rust wheel layer):
    uv run modal deploy scripts/modal_experiments.py

    # 2. Run a stage (detached in-cloud orchestration — safe against disconnects):
    uv run modal run --detach scripts/modal_experiments.py --stage stage1
    uv run modal run --detach scripts/modal_experiments.py --stage all

    # 3. Download results locally when finished:
    uv run modal volume get scpt-rl-runs /results ./modal_outputs/results
    uv run modal volume get scpt-rl-runs /paper_artifacts ./modal_outputs/paper_artifacts
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

CPU_ONLY = os.environ.get("SCPT_MODAL_CPU_ONLY", "0").lower() in ("1", "true", "yes")
APP_NAME = "scpt-rl-ijcai2027-cpu" if CPU_ONLY else "scpt-rl-ijcai2027"
RUNS_VOLUME_NAME = "scpt-rl-runs"
DATASET_VOLUME_NAME = "scpt-rl-dataset"
MOUNT_DIR = "/runs"
DATASET_MOUNT_DIR = "/dataset_vol"
GPU_TYPE = os.environ.get("SCPT_MODAL_GPU", "L4")

V6_SEEDS = [42, 123, 456]
V6_ITERS = 1000

ABLATION_BATCHES: dict[str, list[str]] = {
    "batch1": ["01_soft_decap_no_rings", "02_kl002_no_aux"],
    "batch2": ["03_kl008_no_aux", "04_no_gnn"],
    "batch3": ["05_no_null_slot", "06_no_dist_bias"],
    "batch4": ["07_no_d4_aug", "08_no_pair_feats"],
    "batch5": ["09_no_hpwl_potential"],
}
ALL_ABLATIONS: list[str] = [a for batch in ABLATION_BATCHES.values() for a in batch]
ABLATION_SEEDS = [42, 123]
ABLATION_ITERS = 150

app = modal.App(APP_NAME)
runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)
dataset_vol = modal.Volume.from_name(DATASET_VOLUME_NAME, create_if_missing=True)

VOLUMES = {
    MOUNT_DIR: runs_vol,
    DATASET_MOUNT_DIR: dataset_vol,
}

# ---------------------------------------------------------------------------
# Container image: Python 3.12 + PyTorch CUDA + PyG + Rust PyO3 release wheels
# Keeps layers identical up through the Rust wheel build so Modal reuses cache!
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "curl",
        "build-essential",
        "pkg-config",
        "libssl-dev",
        "ca-certificates",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
        "sh -s -- -y --profile minimal --default-toolchain 1.95.0",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONPATH": "/workspace",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "4",
        "MPLBACKEND": "Agg",
    })
    .pip_install(
        "torch>=2.4",
        "torch-geometric>=2.4",
        "gymnasium>=0.29",
        "numpy>=1.24",
        "pyyaml>=6.0",
        "matplotlib>=3.7",
        "scipy>=1.10",
        "pytest>=8.0",
        "maturin>=1.5,<2.0",
    )
    # Build Rust wheels in an early cached layer (already built & cached!)
    .add_local_file(REPO_ROOT / "Cargo.toml", "/workspace/Cargo.toml", copy=True)
    .add_local_file(REPO_ROOT / "Cargo.lock", "/workspace/Cargo.lock", copy=True)
    .add_local_file(REPO_ROOT / "rust-toolchain.toml", "/workspace/rust-toolchain.toml", copy=True)
    .add_local_dir(
        REPO_ROOT / "rust",
        "/workspace/rust",
        copy=True,
        ignore=["**/target", "**/target/**"],
    )
    .run_commands(
        "mkdir -p /opt/wheels",
        "cd /workspace/rust/pcb_parser && maturin build --release -o /opt/wheels",
        "cd /workspace/rust/pcb_router && maturin build --release -o /opt/wheels",
        "pip install --no-deps --force-reinstall /opt/wheels/pcb_parser-*.whl /opt/wheels/pcb_router-*.whl",
        "rm -rf /workspace/target /workspace/rust/*/target",
    )
    # Copy lightweight Python source, configs, scripts, and tests (< 2 MB total)
    .add_local_file(REPO_ROOT / "pyproject.toml", "/workspace/pyproject.toml", copy=True)
    .add_local_dir(REPO_ROOT / "src", "/workspace/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(REPO_ROOT / "configs", "/workspace/configs", copy=True)
    .add_local_dir(REPO_ROOT / "scripts", "/workspace/scripts", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(REPO_ROOT / "tests", "/workspace/tests", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    .workdir("/workspace")
    .run_commands(
        "pip install --no-deps -e /workspace",
        "python3 -c 'import torch, pcb_parser, pcb_router, scpt; print(\"Image OK | torch:\", torch.__version__)'",
    )
)


# ---------------------------------------------------------------------------
# Helpers inside containers
# ---------------------------------------------------------------------------

def _ensure_dataset() -> Path:
    """Materialize /workspace/dataset from /dataset_vol/dataset.tar.gz (takes ~1s)."""
    dst = Path("/workspace/dataset")
    if dst.exists() and (dst / "base_raw").exists() and (dst / "open_source").exists():
        return dst

    # Fast path: if already unpacked onto the volume at /dataset_vol/dataset
    vol_unpacked = Path(DATASET_MOUNT_DIR) / "dataset"
    if (vol_unpacked / "base_raw").exists() and (vol_unpacked / "open_source").exists():
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(vol_unpacked)
        return dst

    tar_path = Path(DATASET_MOUNT_DIR) / "dataset.tar.gz"
    if not tar_path.exists():
        raise FileNotFoundError(
            f"Neither {vol_unpacked} nor {tar_path} found in volume {DATASET_VOLUME_NAME}"
        )

    extract_root = Path("/tmp/scpt_dataset")
    if not (extract_root / "base_raw").exists() and not (extract_root / "dataset" / "base_raw").exists():
        extract_root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_root)
        print(f"[dataset] Extracted {tar_path} in {time.time() - t0:.1f}s", flush=True)

    target = extract_root / "dataset" if (extract_root / "dataset" / "base_raw").exists() else extract_root
    if dst.is_symlink():
        dst.unlink()
    if not dst.exists():
        dst.symlink_to(target)
    return dst


def _run_cmd(cmd: list[str], log_path: Path | None = None, cwd: str = "/workspace") -> None:
    """Execute a subprocess, streaming output to stdout and optionally appending to log_path."""
    print(f"$ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace"
    env["PYTHONUNBUFFERED"] = "1"
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                lf.write(line)
                lf.flush()
            rc = proc.wait()
    else:
        rc = subprocess.run(cmd, cwd=cwd, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"Command failed (exit code {rc}): {' '.join(cmd)}")


def _find_latest_checkpoint(ckpt_dir: Path) -> tuple[Path | None, int]:
    """Return (checkpoint_path, outer_iter) for resume, preferring latest.pt or highest iter_*.pt."""
    if not ckpt_dir.exists():
        return None, 0

    best_iter = 0
    best_path: Path | None = None
    for p in ckpt_dir.glob("iter_*.pt"):
        m = re.match(r"iter_(\d+)\.pt$", p.name)
        if m:
            it = int(m.group(1))
            if it > best_iter:
                best_iter = it
                best_path = p

    latest_p = ckpt_dir / "latest.pt"
    if latest_p.exists():
        import torch
        try:
            ck = torch.load(latest_p, map_location="cpu", weights_only=False)
            latest_iter = int(ck.get("outer_iter", 0))
            if latest_iter >= best_iter:
                return latest_p, latest_iter
        except Exception:
            pass

    return best_path, best_iter


def _start_periodic_commit(stop_event: threading.Event, interval_s: int = 300) -> threading.Thread:
    """Periodically commit the Modal Volume so checkpoints survive preemption."""
    def _worker() -> None:
        while not stop_event.wait(interval_s):
            try:
                runs_vol.commit()
                print(f"[modal] periodic volume commit at {time.strftime('%H:%M:%S')}", flush=True)
            except Exception as exc:
                print(f"[modal] periodic commit warning: {exc}", flush=True)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def _ensure_rl_pcb_boards(exclude_train: bool = True) -> list[str]:
    """Clone LukeVassallo/RL_PCB if needed and return sorted unseen .kicad_pcb paths."""
    import yaml

    rl_pcb_dir = Path("/tmp/RL_PCB")
    if not rl_pcb_dir.exists():
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/LukeVassallo/RL_PCB.git", str(rl_pcb_dir)])
    boards = sorted(str(p) for p in rl_pcb_dir.rglob("*.kicad_pcb"))
    if exclude_train:
        cfg = yaml.safe_load(Path("/workspace/configs/kaggle_ijcai.yaml").read_text())
        train_stems = {
            Path(p).stem
            for p in (
                (cfg.get("env", {}).get("board_paths") or [])
                + (cfg.get("bc", {}).get("board_paths") or [])
            )
        }
        kept = [b for b in boards if Path(b).stem not in train_stems]
        skipped = [Path(b).stem for b in boards if Path(b).stem in train_stems]
        print(
            f"Found {len(boards)} .kicad_pcb files in LukeVassallo/RL_PCB; "
            f"excluded {len(skipped)} train-split overlap(s) {skipped}, keeping {len(kept)} unseen circuits.",
            flush=True,
        )
        return kept
    print(f"Found {len(boards)} .kicad_pcb files in LukeVassallo/RL_PCB", flush=True)
    return boards


# ---------------------------------------------------------------------------
# Dataset verification & Stage 1 (Notebook 1)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=600,
    volumes=VOLUMES,
)
def verify_dataset() -> dict[str, Any]:
    """Verify all board paths required by configs/kaggle_ijcai.yaml exist in scpt-rl-dataset."""
    import yaml

    ds = _ensure_dataset()
    cfg = yaml.safe_load(Path("/workspace/configs/kaggle_ijcai.yaml").read_text())
    all_paths = set()
    for path_list in [
        cfg.get("env", {}).get("board_paths", []),
        cfg.get("bc", {}).get("board_paths", []),
        cfg.get("bc", {}).get("val_board_paths", []),
        cfg.get("eval", {}).get("board_paths", []),
        cfg.get("eval", {}).get("test_board_paths", []),
        cfg.get("eval", {}).get("ood_board_paths", []),
    ]:
        all_paths.update(path_list or [])

    missing = sorted(p for p in all_paths if not (Path("/workspace") / p).exists())
    print(f"[verify_dataset] Checked {len(all_paths)} unique boards at {ds}; missing={len(missing)}", flush=True)
    if missing:
        print("MISSING BOARDS:", missing, flush=True)
    return {"total_required": len(all_paths), "missing": missing, "ok": len(missing) == 0}


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes=VOLUMES,
)
def run_pytest() -> dict[str, Any]:
    """Run full Python + Rust test suite."""
    _ensure_dataset()
    t0 = time.time()
    out_log = Path(MOUNT_DIR) / "results" / "pytest.log"
    _run_cmd(["pytest", "tests/", "-q"], log_path=out_log)
    runs_vol.commit()
    return {"status": "ok", "wall_s": round(time.time() - t0, 1)}


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    volumes=VOLUMES,
)
def run_baselines_split(split: str, force: bool = False) -> dict[str, Any]:
    """Run Notebook 1 baselines (expert, expert_legalized, random_legal, greedy, sa_matched, sa_10x)."""
    _ensure_dataset()
    runs_vol.reload()
    out_dir = Path(MOUNT_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"baselines_{split}.json"
    out_md = out_dir / f"baselines_{split}.md"
    log_path = out_dir / f"stdout_baselines_{split}.log"

    if not force and out_json.exists() and out_md.exists():
        print(f"[skip] {out_json} already exists.", flush=True)
        return {"split": split, "status": "cached", "md": out_md.read_text()}

    t0 = time.time()
    _run_cmd(
        [
            "python3", "scripts/eval_baselines.py",
            "--config", "configs/kaggle_ijcai.yaml",
            "--split", split,
            "--methods", "expert", "expert_legalized", "random_legal", "greedy", "sa_matched", "sa_10x",
            "--seeds", "42", "123", "456",
            "--sa-init", "random",
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--output", str(out_json),
            "--summary-md", str(out_md),
        ],
        log_path=log_path,
    )

    if split == "test_ood" and out_json.exists():
        data = json.loads(out_json.read_text())
        print("\n=== Expert Rejection & Tier 1-4 Breakdown (expert_legalized) ===", flush=True)
        for r in data["raw_records"].get("expert_legalized", []):
            hpwl = r.get("hpwl_ratio")
            hpwl_str = f"{hpwl:.2f}x" if hpwl is not None else "n/a"
            print(
                f"{r['board_name']:32s} N={r['n_placeable']:3d} | "
                f"rej={r['expert_rejection_rate']*100:5.1f}% | "
                f"HPWL={hpwl_str} | ov={r['final_overlap_mm2']:.2f}mm² | "
                f"tiers={r['mask_tier_counts']}",
                flush=True,
            )

    runs_vol.commit()
    return {
        "split": split,
        "status": "done",
        "wall_s": round(time.time() - t0, 1),
        "md": out_md.read_text() if out_md.exists() else "",
    }


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes=VOLUMES,
)
def run_rl_pcb_baselines(force: bool = False) -> dict[str, Any]:
    """Run Notebook 1 Cell 5: Baselines on Luke Vassallo's published RL_PCB circuits."""
    _ensure_dataset()
    runs_vol.reload()
    out_dir = Path(MOUNT_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "rl_pcb_circuits_baselines.json"
    out_md = out_dir / "rl_pcb_circuits_baselines.md"
    log_path = out_dir / "stdout_rl_pcb_baselines.log"

    if not force and out_json.exists() and out_md.exists():
        print(f"[skip] {out_json} already exists.", flush=True)
        return {"status": "cached", "md": out_md.read_text()}

    rl_boards = _ensure_rl_pcb_boards()
    if not rl_boards:
        return {"status": "no_boards", "md": ""}

    t0 = time.time()
    _run_cmd(
        [
            "python3", "scripts/eval_baselines.py",
            "--config", "configs/kaggle_ijcai.yaml",
            "--boards", *rl_boards,
            "--methods", "expert", "expert_legalized", "greedy", "sa_matched",
            "--seeds", "42", "123", "456",
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--output", str(out_json),
            "--summary-md", str(out_md),
        ],
        log_path=log_path,
    )
    runs_vol.commit()
    return {
        "status": "done",
        "wall_s": round(time.time() - t0, 1),
        "n_boards": len(rl_boards),
        "md": out_md.read_text() if out_md.exists() else "",
    }


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes=VOLUMES,
)
def run_greedy_shaped_cpu() -> dict[str, Any]:
    """Run cost-aware greedy_shaped alongside expert & greedy on Test+OOD and unseen-7 RL-PCB (CPU)."""
    _ensure_dataset()
    runs_vol.reload()
    out_dir = Path(MOUNT_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test (9) + OOD (2)
    out_test_json = out_dir / "greedy_shaped_test_ood.json"
    out_test_md = out_dir / "greedy_shaped_test_ood.md"
    t0 = time.time()
    _run_cmd(
        [
            "python3", "scripts/eval_baselines.py",
            "--config", "configs/kaggle_ijcai.yaml",
            "--split", "test_ood",
            "--methods", "expert", "greedy", "greedy_shaped",
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--output", str(out_test_json),
            "--summary-md", str(out_test_md),
        ],
        log_path=out_dir / "stdout_greedy_shaped_test_ood.log",
    )
    t_test = round(time.time() - t0, 1)

    # 2. Strictly unseen 7 RL-PCB circuits (exclude PModBoard & bistable_oscillator in train)
    rl_all = _ensure_rl_pcb_boards()
    rl_unseen7 = [
        b for b in rl_all
        if "PModBoard" not in Path(b).name and "bistable_oscillator" not in Path(b).name
    ]
    out_rl_json = out_dir / "greedy_shaped_rl_pcb_unseen7.json"
    out_rl_md = out_dir / "greedy_shaped_rl_pcb_unseen7.md"
    t_rl = 0.0
    if rl_unseen7:
        t1 = time.time()
        _run_cmd(
            [
                "python3", "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--boards", *rl_unseen7,
                "--methods", "expert", "greedy", "greedy_shaped",
                "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                "--output", str(out_rl_json),
                "--summary-md", str(out_rl_md),
            ],
            log_path=out_dir / "stdout_greedy_shaped_rl_pcb.log",
        )
        t_rl = round(time.time() - t1, 1)

    runs_vol.commit()
    return {
        "wall_test_ood_s": t_test,
        "wall_rl_pcb_s": t_rl,
        "n_rl_unseen": len(rl_unseen7),
        "test_ood_md": out_test_md.read_text() if out_test_md.exists() else "",
        "test_ood_json": json.loads(out_test_json.read_text()) if out_test_json.exists() else {},
        "rl_pcb_md": out_rl_md.read_text() if out_rl_md.exists() else "",
        "rl_pcb_json": json.loads(out_rl_json.read_text()) if out_rl_json.exists() else {},
    }


SCPT_PER_BOARD_BUDGETS_S: dict[str, float] = {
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

BLIND_TEST_CANDIDATE_REPOS: list[tuple[str, str]] = [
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


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    volumes=VOLUMES,
)
def run_batch_a1_greedy_init_sa_cpu() -> dict[str, Any]:
    """Batch A1: Greedy-init SA (matched & 10x, 3 seeds) + exact move throughput on Test+OOD."""
    _ensure_dataset()
    runs_vol.reload()
    out_dir = Path(MOUNT_DIR) / "results" / "batch_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    budget_file = out_dir / "scpt_budgets.json"
    budget_file.write_text(json.dumps(SCPT_PER_BOARD_BUDGETS_S, indent=2))

    out_json = out_dir / "sa_greedy_init_test_ood.json"
    out_md = out_dir / "sa_greedy_init_test_ood.md"
    t0 = time.time()
    _run_cmd(
        [
            "python3", "scripts/eval_baselines.py",
            "--config", "configs/kaggle_ijcai.yaml",
            "--split", "test_ood",
            "--methods", "expert", "greedy", "sa_matched", "sa_10x",
            "--seeds", "42", "123", "456",
            "--sa-init", "greedy",
            "--sa-budget-json", str(budget_file),
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--output", str(out_json),
            "--summary-md", str(out_md),
        ],
        log_path=out_dir / "stdout_a1_greedy_init_sa.log",
    )
    runs_vol.commit()
    return {
        "wall_s": round(time.time() - t0, 1),
        "md": out_md.read_text() if out_md.exists() else "",
        "json": json.loads(out_json.read_text()) if out_json.exists() else {},
    }


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes=VOLUMES,
)
def run_batch_a2_ring_controls_cpu() -> dict[str, Any]:
    """Batch A2: Greedy without Guard 5 rings + decap ring-radius sweep {4, 8, 12} mm on Test+OOD."""
    _ensure_dataset()
    runs_vol.reload()
    out_dir = Path(MOUNT_DIR) / "results" / "batch_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    arms = [
        ("greedy_no_rings", ["--no-parent-rings"]),
        ("greedy_ring_4mm", ["--decap-ring-mm", "4.0"]),
        ("greedy_ring_8mm", ["--decap-ring-mm", "8.0"]),
        ("greedy_ring_12mm", ["--decap-ring-mm", "12.0"]),
    ]
    results: dict[str, Any] = {}
    for name, extra_flags in arms:
        oj = out_dir / f"{name}.json"
        om = out_dir / f"{name}.md"
        _run_cmd(
            [
                "python3", "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--split", "test_ood",
                "--methods", "expert", "greedy", "greedy_shaped",
                "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                *extra_flags,
                "--output", str(oj),
                "--summary-md", str(om),
            ],
            log_path=out_dir / f"stdout_a2_{name}.log",
        )
        results[name] = {
            "md": om.read_text() if om.exists() else "",
            "json": json.loads(oj.read_text()) if oj.exists() else {},
        }
    runs_vol.commit()
    return {"wall_s": round(time.time() - t0, 1), "arms": results}


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes=VOLUMES,
)
def run_batch_a3_blind_test_cpu() -> dict[str, Any]:
    """Batch A3: Fetch & validate 8-10 strictly fresh unseen KiCad boards + run CPU baselines."""
    import shutil
    import tempfile
    from scpt.env.pcb_env import PcbPlacementEnv, env_config_from_ns
    from scpt.utils import load_cfg

    _ensure_dataset()
    runs_vol.reload()
    cfg = load_cfg("configs/kaggle_ijcai.yaml")
    env_cfg = env_config_from_ns(cfg.env)

    blind_dir = Path(MOUNT_DIR) / "blind_test_boards"
    blind_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(MOUNT_DIR) / "results" / "batch_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    validated: list[dict[str, Any]] = []
    board_blobs: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for tag, url in BLIND_TEST_CANDIDATE_REPOS:
            if len(validated) >= 10:
                break
            clone_dir = tmp_path / tag
            try:
                cp = subprocess.run(
                    ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(clone_dir)],
                    capture_output=True, text=True, timeout=45,
                )
                if cp.returncode != 0:
                    print(f"[blind] clone failed {tag}: {cp.stderr[:120]}", flush=True)
                    continue
                ls = subprocess.run(
                    ["git", "-C", str(clone_dir), "ls-tree", "-r", "--name-only", "HEAD"],
                    capture_output=True, text=True, timeout=20,
                )
                pcb_files = [
                    f.strip() for f in ls.stdout.splitlines()
                    if f.strip().lower().endswith(".kicad_pcb") and "backup" not in f.lower() and "panel" not in f.lower()
                ]
                if not pcb_files:
                    continue
                # Checkout up to 3 candidate .kicad_pcb files from this repo
                picked_from_repo = False
                for rel in pcb_files[:4]:
                    co = subprocess.run(
                        ["git", "-C", str(clone_dir), "checkout", "HEAD", "--", rel],
                        capture_output=True, text=True, timeout=30,
                    )
                    src_f = clone_dir / rel
                    if co.returncode != 0 or not src_f.exists():
                        continue
                    try:
                        env = PcbPlacementEnv(str(src_f), env_cfg)
                        n_pl = int(env.n_placeable)
                        n_tot = int(env.n_placeable + env.n_locked)
                        if n_pl < 8 or n_pl > 700 or env.expert_hpwl_mm <= 10.0:
                            continue
                        obs, _ = env.reset()
                        if float(obs["action_mask"].sum()) <= 0:
                            continue
                        out_name = f"{tag}__{src_f.stem}.kicad_pcb"
                        dst_f = blind_dir / out_name
                        shutil.copy2(src_f, dst_f)
                        board_blobs[out_name] = dst_f.read_text(errors="replace")
                        validated.append({
                            "file": out_name,
                            "vol_path": str(dst_f),
                            "repo": url,
                            "rel_path": rel,
                            "n_placeable": n_pl,
                            "n_total": n_tot,
                            "expert_hpwl_mm": round(float(env.expert_hpwl_mm), 2),
                        })
                        print(f"[blind] VALID {out_name}: N_pl={n_pl} (tot={n_tot}), HPWL={env.expert_hpwl_mm:.1f}mm", flush=True)
                        picked_from_repo = True
                        break
                    except Exception as e:
                        print(f"[blind] skip {tag}/{rel}: {e}", flush=True)
                if not picked_from_repo:
                    print(f"[blind] no valid board in {tag}", flush=True)
            except Exception as e:
                print(f"[blind] error {tag}: {e}", flush=True)

    manifest_path = blind_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(validated, indent=2))
    runs_vol.commit()

    # Run CPU baselines (expert, greedy, greedy_shaped, sa_matched random & greedy-init) on the fresh blind boards
    out_json = out_dir / "blind_test_cpu_baselines.json"
    out_md = out_dir / "blind_test_cpu_baselines.md"
    if validated:
        board_list = [v["vol_path"] for v in validated]
        _run_cmd(
            [
                "python3", "scripts/eval_baselines.py",
                "--config", "configs/kaggle_ijcai.yaml",
                "--boards", *board_list,
                "--methods", "expert", "expert_legalized", "greedy", "greedy_shaped", "sa_matched",
                "--seeds", "42", "123", "456",
                "--sa-init", "greedy",
                "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                "--output", str(out_json),
                "--summary-md", str(out_md),
            ],
            log_path=out_dir / "stdout_a3_blind_test.log",
        )
        runs_vol.commit()

    return {
        "wall_s": round(time.time() - t0, 1),
        "n_boards": len(validated),
        "manifest": validated,
        "board_blobs": board_blobs,
        "md": out_md.read_text() if out_md.exists() else "",
        "json": json.loads(out_json.read_text()) if out_json.exists() else {},
    }


def _gpu_fn(**kwargs):
    """Register a GPU function unless running in CPU_ONLY mode."""
    if CPU_ONLY:
        return lambda fn: fn
    return app.function(**kwargs)


# ---------------------------------------------------------------------------
# Stage 2 (Notebook 2): Multi-Seed Full v6 Training (L4, bf16 + TF32, fp32 eval)
# ---------------------------------------------------------------------------

@_gpu_fn(
    image=image,
    gpu=GPU_TYPE,
    cpu=4.0,
    memory=16384,
    timeout=86400,  # 24h max
    retries=modal.Retries(max_retries=2, initial_delay=15.0),
    volumes=VOLUMES,
)
def train_v6_seed(seed: int, n_iters: int = V6_ITERS, precision: str = "bf16") -> dict[str, Any]:
    """Train one full v6 seed (BC + 1,000 PPO outer iters) with automatic resume."""
    import torch

    _ensure_dataset()
    runs_vol.reload()
    run_dir = Path(MOUNT_DIR) / "runs" / f"v6_seed{seed}"
    ckpt_dir = run_dir / "checkpoints"
    log_path = Path(MOUNT_DIR) / "runs" / f"stdout_v6_seed{seed}.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[v6_seed{seed}] GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB) | precision={precision}",
        flush=True,
    )

    resume_ckpt, done_iter = _find_latest_checkpoint(ckpt_dir)
    if done_iter >= n_iters and (ckpt_dir / "best.pt").exists():
        print(f"[v6_seed{seed}] Already finished ({done_iter}/{n_iters} iters). Skipping.", flush=True)
        return {"seed": seed, "status": "cached", "done_iter": done_iter}

    cmd = [
        "python3", "scripts/train.py",
        "--config", "configs/kaggle_ijcai.yaml",
        "--run-dir", str(run_dir),
        "--seed", str(seed),
        "--device", "cuda:0",
        "--precision", precision,
        "--n-iters", str(n_iters),
        "--max-runtime-minutes", "1380",
        "--no-wandb",
    ]
    bc_ref = ckpt_dir / "iter_000000.pt"
    if resume_ckpt is not None and done_iter > 0:
        cmd += ["--ppo-only", "--resume", str(resume_ckpt)]
        if bc_ref.exists():
            cmd += ["--bc-ref", str(bc_ref)]
        print(f"[v6_seed{seed}] RESUMING from {resume_ckpt} (iter {done_iter}) anchor={bc_ref}", flush=True)
    else:
        print(f"[v6_seed{seed}] STARTING fresh BC + PPO-EAL ({n_iters} iters)", flush=True)

    t0 = time.time()
    stop_evt = threading.Event()
    _start_periodic_commit(stop_evt, interval_s=300)
    try:
        _run_cmd(cmd, log_path=log_path)
    finally:
        stop_evt.set()
        runs_vol.commit()

    _, final_iter = _find_latest_checkpoint(ckpt_dir)
    return {
        "seed": seed,
        "status": "done",
        "final_iter": final_iter,
        "wall_s": round(time.time() - t0, 1),
    }


@_gpu_fn(
    image=image,
    gpu=GPU_TYPE,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    volumes=VOLUMES,
)
def eval_v6_seeds(seeds: list[int] = V6_SEEDS) -> dict[str, Any]:
    """Notebook 2 Cell 4: Quick checkpoint verification on untouched Test + OOD split."""
    _ensure_dataset()
    runs_vol.reload()
    out_dir = Path(MOUNT_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_s = "_".join(map(str, seeds))
    out_json = out_dir / f"eval_seeds_{tag_s}.json"
    out_md = out_dir / f"eval_seeds_{tag_s}.md"

    ckpt_args = []
    for seed in seeds:
        cdir = Path(MOUNT_DIR) / "runs" / f"v6_seed{seed}" / "checkpoints"
        for tag, fname in [
            (f"v6_s{seed}_bc", "iter_000000.pt"),
            (f"v6_s{seed}_best", "best.pt"),
            (f"v6_s{seed}_final", "latest.pt"),
        ]:
            if (cdir / fname).exists():
                ckpt_args.append(f"{tag}={cdir / fname}")

    if not ckpt_args:
        return {"status": "no_checkpoints", "md": ""}

    t0 = time.time()
    _run_cmd([
        "python3", "scripts/eval_baselines.py",
        "--config", "configs/kaggle_ijcai.yaml",
        "--split", "test_ood",
        "--methods", "expert",
        "--checkpoints", *ckpt_args,
        "--route", "--route-iterations", "4", "--route-grid-scale", "2",
        "--output", str(out_json),
        "--summary-md", str(out_md),
    ])
    runs_vol.commit()
    return {
        "status": "done",
        "wall_s": round(time.time() - t0, 1),
        "md": out_md.read_text() if out_md.exists() else "",
    }


# ---------------------------------------------------------------------------
# Stage 3 (Notebook 3): Controlled Constraint, KL & Architecture Ablations
# ---------------------------------------------------------------------------

@_gpu_fn(
    image=image,
    gpu=GPU_TYPE,
    cpu=4.0,
    memory=16384,
    timeout=43200,  # 12h max
    retries=modal.Retries(max_retries=2, initial_delay=15.0),
    volumes=VOLUMES,
)
def train_ablation(
    abl_name: str,
    seed: int,
    n_iters: int = ABLATION_ITERS,
    precision: str = "bf16",
) -> dict[str, Any]:
    """Train one ablation variant + seed (BC + 150 PPO outer iters) with auto-resume."""
    import torch

    _ensure_dataset()
    runs_vol.reload()
    abl_root = Path(MOUNT_DIR) / "ablations"
    run_dir = abl_root / f"{abl_name}_seed{seed}"
    ckpt_dir = run_dir / "checkpoints"
    log_path = abl_root / f"stdout_{abl_name}_seed{seed}.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[{abl_name}_seed{seed}] GPU: {torch.cuda.get_device_name(0)} | precision={precision}",
        flush=True,
    )

    resume_ckpt, done_iter = _find_latest_checkpoint(ckpt_dir)
    if done_iter >= n_iters and (ckpt_dir / "best.pt").exists():
        print(f"[{abl_name}_seed{seed}] Already finished ({done_iter}/{n_iters} iters). Skipping.", flush=True)
        return {"ablation": abl_name, "seed": seed, "status": "cached", "done_iter": done_iter}

    cfg_path = f"configs/ablations/{abl_name}.yaml"
    cmd = [
        "python3", "scripts/train.py",
        "--config", cfg_path,
        "--run-dir", str(run_dir),
        "--seed", str(seed),
        "--device", "cuda:0",
        "--precision", precision,
        "--n-iters", str(n_iters),
        "--max-runtime-minutes", "660",
        "--no-wandb",
    ]
    bc_ref = ckpt_dir / "iter_000000.pt"
    if resume_ckpt is not None and done_iter > 0:
        cmd += ["--ppo-only", "--resume", str(resume_ckpt)]
        if bc_ref.exists():
            cmd += ["--bc-ref", str(bc_ref)]
        print(f"[{abl_name}_seed{seed}] RESUMING from {resume_ckpt} (iter {done_iter})", flush=True)
    else:
        print(f"[{abl_name}_seed{seed}] STARTING fresh BC + PPO ({n_iters} iters)", flush=True)

    t0 = time.time()
    stop_evt = threading.Event()
    _start_periodic_commit(stop_evt, interval_s=300)
    try:
        _run_cmd(cmd, log_path=log_path)
    finally:
        stop_evt.set()
        runs_vol.commit()

    _, final_iter = _find_latest_checkpoint(ckpt_dir)
    return {
        "ablation": abl_name,
        "seed": seed,
        "status": "done",
        "final_iter": final_iter,
        "wall_s": round(time.time() - t0, 1),
    }


@_gpu_fn(
    image=image,
    gpu=GPU_TYPE,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    volumes=VOLUMES,
)
def eval_ablation_batch(batch_name: str, force: bool = False) -> dict[str, Any]:
    """Notebook 3 Cell 4: Evaluate an ablation batch on val and test with routing."""
    _ensure_dataset()
    runs_vol.reload()
    abl_root = Path(MOUNT_DIR) / "ablations"
    out_dir = Path(MOUNT_DIR) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = ABLATION_BATCHES[batch_name]
    ckpt_args = []
    for abl_name in selected:
        for seed in ABLATION_SEEDS:
            best_p = abl_root / f"{abl_name}_seed{seed}" / "checkpoints" / "best.pt"
            if best_p.exists():
                ckpt_args.append(f"{abl_name}_s{seed}={best_p}")

    if not ckpt_args:
        return {"batch": batch_name, "status": "no_checkpoints"}

    outputs = {}
    for split in ("val", "test"):
        out_json = out_dir / f"ablation_{batch_name}_{split}.json"
        out_md = out_dir / f"ablation_{batch_name}_{split}.md"
        if not force and out_json.exists() and out_md.exists():
            outputs[split] = "cached"
            continue
        _run_cmd([
            "python3", "scripts/eval_baselines.py",
            "--config", "configs/kaggle_ijcai.yaml",
            "--split", split,
            "--methods", "expert",
            "--checkpoints", *ckpt_args,
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--output", str(out_json),
            "--summary-md", str(out_md),
        ])
        outputs[split] = "done"

    if batch_name == "batch1":
        ring_off_ckpts = [
            f"01_soft_decap_no_rings_maskoff_s{seed}={abl_root / f'01_soft_decap_no_rings_seed{seed}' / 'checkpoints' / 'best.pt'}"
            for seed in ABLATION_SEEDS
            if (abl_root / f"01_soft_decap_no_rings_seed{seed}" / "checkpoints" / "best.pt").exists()
        ]
        if ring_off_ckpts:
            out_json = out_dir / "ablation_01_maskoff_test_ood.json"
            out_md = out_dir / "ablation_01_maskoff_test_ood.md"
            if force or not out_json.exists():
                _run_cmd([
                    "python3", "scripts/eval_baselines.py",
                    "--config", "configs/ablations/01_soft_decap_no_rings.yaml",
                    "--split", "test_ood",
                    "--methods", "expert",
                    "--checkpoints", *ring_off_ckpts,
                    "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                    "--output", str(out_json),
                    "--summary-md", str(out_md),
                ])
                outputs["01_maskoff_test_ood"] = "done"

    runs_vol.commit()
    return {"batch": batch_name, "status": "done", "splits": outputs}


# ---------------------------------------------------------------------------
# Stage 4 (Notebook 4): Unified Final Eval, Bootstrap CIs, Figures & RL_PCB
# ---------------------------------------------------------------------------

def _generate_paper_figures(unified_json: Path, out_dir: Path) -> list[str]:
    """Generate publication-ready light-theme IJCAI figures from unified_test_ood.json."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    data = json.loads(unified_json.read_text())
    summaries = data["summaries"]
    created: list[str] = []

    # 1. Wall-clock scaling plot: Inference time (s) vs N (3..677)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=220)
    plot_methods = [m for m in ["greedy", "sa_matched", "sa_10x"] if m in summaries]
    scpt_bests = sorted(m for m in summaries if m.startswith("v6_seed") and m.endswith("_best"))
    if scpt_bests:
        plot_methods = [scpt_bests[0]] + plot_methods

    for m in plot_methods:
        pts = sorted([(b["n_placeable"], b["wall_s"]) for b in summaries[m]["per_board"] if b.get("wall_s")])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        label = "SCPT-RL v6 (fp32)" if m.startswith("v6_seed") else m
        ax.plot(xs, ys, marker="o", linewidth=1.6, markersize=4.5, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Placeable Components (N)")
    ax.set_ylabel("Placement Wall-Clock Time (s)")
    ax.set_title("Measured Placement Wall-Clock Scaling (Test + OOD Boards)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    p1 = out_dir / "fig_wallclock_scaling.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(p1.name)

    def _pool_metric(keys: list[str], metric_key: str) -> tuple[float | None, float | None, float | None]:
        pts, los, his = [], [], []
        for k in keys:
            m = summaries.get(k, {}).get(metric_key)
            if isinstance(m, dict) and m.get("point") is not None:
                pts.append(m["point"])
                if m.get("ci_lo") is not None:
                    los.append(m["ci_lo"])
                if m.get("ci_hi") is not None:
                    his.append(m["ci_hi"])
        if not pts:
            return None, None, None
        return (
            float(np.mean(pts)),
            float(np.mean(los)) if los else float(np.min(pts)),
            float(np.mean(his)) if his else float(np.max(pts)),
        )

    # 2. Stratified main comparison: HPWL, Common-Net Routed WL, Common-Net Vias
    scpt_bcs = sorted(m for m in summaries if m.startswith("v6_seed") and m.endswith("_bc"))
    groups = [
        ("Expert\nLegal.", ["expert_legalized"]),
        ("Random\nLegal", ["random_legal"]),
        ("Greedy\nΔHPWL", ["greedy"]),
        ("SA\nMatched", ["sa_matched"]),
        ("SA\n10×", ["sa_10x"]),
        ("BC\n(3-seed)", scpt_bcs),
        ("SCPT-v6\n(3-seed)", scpt_bests),
    ]
    groups = [(lbl, [k for k in ks if k in summaries]) for lbl, ks in groups]
    groups = [(lbl, ks) for lbl, ks in groups if ks]

    if groups:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), dpi=220)
        panels = [
            ("hpwl_gmean_in_dist", "In-Dist Test HPWL / Expert (↓)"),
            ("common_routed_wl_ratio", "Common-Net Routed WL / Expert (↓)"),
            ("common_routed_via_ratio", "Common-Net Via Ratio / Expert (↓)"),
        ]
        for ax, (mkey, title) in zip(axes, panels):
            labels, vals, err_lo, err_hi = [], [], [], []
            for lbl, ks in groups:
                pt, lo, hi = _pool_metric(ks, mkey)
                if pt is not None:
                    labels.append(lbl)
                    vals.append(pt)
                    err_lo.append(max(0.0, pt - (lo if lo is not None else pt)))
                    err_hi.append(max(0.0, (hi if hi is not None else pt) - pt))
            if vals:
                x = np.arange(len(labels))
                colors = ["#4c78a8"] * (len(labels) - 1) + ["#e45756"]
                ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=3, color=colors, alpha=0.88)
                ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=7.5)
                ax.set_title(title, fontsize=9)
                ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        p2 = out_dir / "fig_main_stratified.png"
        fig.savefig(p2, dpi=300)
        plt.close(fig)
        created.append(p2.name)

    # 3. Ablation comparison chart
    abl_rows = []
    if scpt_bests:
        pt, lo, hi = _pool_metric(scpt_bests, "hpwl_gmean_in_dist")
        if pt is not None:
            abl_rows.append(("Full SCPT-v6", pt, lo, hi))
    for abl in ALL_ABLATIONS:
        keys = [k for k in summaries if k.startswith(f"abl_{abl}_seed")]
        if keys:
            pt, lo, hi = _pool_metric(keys, "hpwl_gmean_in_dist")
            if pt is not None:
                abl_rows.append((abl, pt, lo, hi))
    if len(abl_rows) >= 2:
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=220)
        y = np.arange(len(abl_rows))
        names = [r[0] for r in abl_rows]
        pts = [r[1] for r in abl_rows]
        elo = [max(0.0, r[1] - (r[2] if r[2] is not None else r[1])) for r in abl_rows]
        ehi = [max(0.0, (r[3] if r[3] is not None else r[1]) - r[1]) for r in abl_rows]
        colors = ["#e45756"] + ["#72b7b2"] * (len(abl_rows) - 1)
        ax.barh(y, pts, xerr=[elo, ehi], capsize=3, color=colors, alpha=0.9)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("In-Dist Test Geomean HPWL / Expert (↓)")
        ax.set_title("Controlled Constraint, KL & Architecture Ablations (Test Split)")
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        p3 = out_dir / "fig_ablations.png"
        fig.savefig(p3, dpi=300)
        plt.close(fig)
        created.append(p3.name)

    # 4. 10-rule scorecard comparison across BC, SCPT-v6, Greedy, SA-10x
    sc_groups = [
        ("Greedy", ["greedy"]),
        ("SA-10×", ["sa_10x"]),
        ("BC (3-seed)", scpt_bcs),
        ("SCPT-v6 (3-seed)", scpt_bests),
    ]
    sc_groups = [(lbl, [k for k in ks if k in summaries]) for lbl, ks in sc_groups]
    sc_groups = [(lbl, ks) for lbl, ks in sc_groups if ks]
    rule_keys: list[str] = []
    for _, ks in sc_groups:
        for k in ks:
            sc_map = summaries[k].get("scorecard_ratio_to_expert", {})
            for rk in sc_map:
                if rk not in rule_keys:
                    rule_keys.append(rk)
    if sc_groups and rule_keys:
        fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=220)
        x = np.arange(len(rule_keys))
        w = 0.8 / len(sc_groups)
        for i, (lbl, ks) in enumerate(sc_groups):
            vals = []
            for rk in rule_keys:
                rvals = [
                    summaries[k]["scorecard_ratio_to_expert"][rk]
                    for k in ks
                    if rk in summaries[k].get("scorecard_ratio_to_expert", {})
                    and summaries[k]["scorecard_ratio_to_expert"][rk] is not None
                ]
                vals.append(float(np.mean(rvals)) if rvals else 0.0)
            ax.bar(x + (i - (len(sc_groups) - 1) / 2) * w, vals, width=w, label=lbl, alpha=0.9)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                rk.replace("_mean_dist_mm", "")
                .replace("_mean_mm", "")
                .replace("_viol_mm2", "")
                .replace("_viol_mm", "")
                .replace("_mm2", "")
                .replace("_mm", "")
                for rk in rule_keys
            ],
            rotation=35,
            ha="right",
            fontsize=7.5,
        )
        ax.set_ylabel("Policy / Expert Ratio (↓ better)")
        ax.set_title("Calibrated PCB Engineering Scorecard Across Methods (Test + OOD)")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=len(sc_groups))
        fig.tight_layout()
        p4 = out_dir / "fig_scorecard_compare.png"
        fig.savefig(p4, dpi=300)
        plt.close(fig)
        created.append(p4.name)

    return created


@_gpu_fn(
    image=image,
    gpu=GPU_TYPE,
    cpu=4.0,
    memory=16384,
    timeout=21600,  # 6h max
    volumes=VOLUMES,
)
def run_final_eval_and_figures(force: bool = False) -> dict[str, Any]:
    """Notebook 4: Discover all checkpoints, run unified Test+OOD eval, generate figures, run RL_PCB."""
    import numpy as np

    _ensure_dataset()
    runs_vol.reload()
    root = Path(MOUNT_DIR)
    out_dir = root / "paper_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpts: dict[str, str] = {}
    for p in sorted(root.glob("runs/v6_seed*/checkpoints/best.pt")):
        seed_tag = p.parents[1].name
        ckpts[f"{seed_tag}_best"] = str(p)
        bc_p = p.parent / "iter_000000.pt"
        if bc_p.exists():
            ckpts[f"{seed_tag}_bc"] = str(bc_p)
        fin_p = p.parent / "latest.pt"
        if fin_p.exists():
            ckpts[f"{seed_tag}_final"] = str(fin_p)

    for p in sorted(root.glob("ablations/*/checkpoints/best.pt")):
        abl_tag = p.parents[1].name
        ckpts[f"abl_{abl_tag}"] = str(p)

    print(f"Discovered {len(ckpts)} checkpoints:", flush=True)
    for k, v in sorted(ckpts.items()):
        print(f"  {k:38s} -> {v}", flush=True)

    unified_json = out_dir / "unified_test_ood.json"
    unified_md = out_dir / "unified_test_ood.md"
    if force or not unified_json.exists():
        ckpt_args = [f"{k}={v}" for k, v in sorted(ckpts.items())]
        cmd = [
            "python3", "scripts/eval_baselines.py",
            "--config", "configs/kaggle_ijcai.yaml",
            "--split", "test_ood",
            "--methods", "expert", "expert_legalized", "random_legal", "greedy", "sa_matched", "sa_10x",
            "--seeds", "42", "123", "456",
            "--route", "--route-iterations", "4", "--route-grid-scale", "2",
            "--bootstrap-samples", "1000",
            "--output", str(unified_json),
            "--summary-md", str(unified_md),
        ]
        if ckpt_args:
            cmd += ["--checkpoints", *ckpt_args]
        _run_cmd(cmd, log_path=out_dir / "stdout_unified_test_ood.log")
        runs_vol.commit()

    figs = _generate_paper_figures(unified_json, out_dir)

    data = json.loads(unified_json.read_text())
    summaries = data["summaries"]
    multiseed_summary: dict[str, Any] = {}
    for lbl, pre, suf in [
        ("BC (iter 0)", "v6_seed", "_bc"),
        ("SCPT-v6 Best", "v6_seed", "_best"),
        ("SCPT-v6 Final", "v6_seed", "_final"),
    ]:
        keys = [k for k in summaries if k.startswith(pre) and k.endswith(suf)]
        pts = [
            summaries[k]["hpwl_gmean_in_dist"]["point"]
            for k in keys
            if summaries[k].get("hpwl_gmean_in_dist", {}).get("point") is not None
        ]
        if pts:
            multiseed_summary[lbl] = {
                "mean": float(np.mean(pts)),
                "std": float(np.std(pts)),
                "n_seeds": len(pts),
            }
            print(f"  {lbl:16s}: {np.mean(pts):.3f}x ± {np.std(pts):.3f} ({len(pts)} seeds)", flush=True)

    rl_md_text = ""
    rl_boards = _ensure_rl_pcb_boards()
    v6_best_args = [f"{k}={v}" for k, v in sorted(ckpts.items()) if k.startswith("v6_seed") and k.endswith("_best")]
    if rl_boards and v6_best_args:
        rl_json = out_dir / "rl_pcb_circuits_scpt_v6.json"
        rl_md = out_dir / "rl_pcb_circuits_scpt_v6.md"
        if force or not rl_json.exists():
            _run_cmd(
                [
                    "python3", "scripts/eval_baselines.py",
                    "--config", "configs/kaggle_ijcai.yaml",
                    "--boards", *rl_boards,
                    "--methods", "expert", "expert_legalized", "greedy", "sa_matched", "sa_10x",
                    "--checkpoints", *v6_best_args,
                    "--seeds", "42", "123", "456",
                    "--route", "--route-iterations", "4", "--route-grid-scale", "2",
                    "--output", str(rl_json),
                    "--summary-md", str(rl_md),
                ],
                log_path=out_dir / "stdout_rl_pcb_scpt_v6.log",
            )
        if rl_md.exists():
            rl_md_text = rl_md.read_text()

    runs_vol.commit()
    return {
        "n_checkpoints": len(ckpts),
        "figures": figs,
        "multiseed_summary": multiseed_summary,
        "unified_md": unified_md.read_text() if unified_md.exists() else "",
        "rl_pcb_md": rl_md_text,
    }


# ---------------------------------------------------------------------------
# In-cloud orchestrator (immune to local network drops!)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    timeout=86400,  # 24h max
    volumes=VOLUMES,
)
def orchestrate_pipeline(
    stage: str = "all",
    precision: str = "bf16",
    force: bool = False,
) -> dict[str, Any]:
    """Run the requested stage(s) completely inside Modal's cloud."""
    status_path = Path(MOUNT_DIR) / "pipeline_status.json"

    def _save_status(payload: dict[str, Any]) -> None:
        status_path.write_text(json.dumps(payload, indent=2))
        runs_vol.commit()

    state: dict[str, Any] = {
        "stage": stage,
        "precision": precision,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phases": {},
    }
    _save_status(state)

    # Always verify dataset first
    ds_check = verify_dataset.remote()
    state["phases"]["dataset"] = ds_check
    _save_status(state)
    if not ds_check["ok"]:
        raise RuntimeError(f"Dataset missing required boards: {ds_check['missing']}")

    if stage in ("stage1", "all"):
        print("=== STAGE 1: Pytest + Baselines (test_ood, val) + RL_PCB (parallel CPU) ===", flush=True)
        test_h = run_pytest.spawn()
        ood_h = run_baselines_split.spawn("test_ood", force)
        val_h = run_baselines_split.spawn("val", force)
        rl_h = run_rl_pcb_baselines.spawn(force)

        test_res = test_h.get()
        print(f"[Stage 1] pytest: {test_res}", flush=True)
        ood_res = ood_h.get()
        print(f"[Stage 1] baselines test_ood ({ood_res['status']}):\n{ood_res['md']}", flush=True)
        val_res = val_h.get()
        print(f"[Stage 1] baselines val ({val_res['status']}):\n{val_res['md']}", flush=True)
        rl_res = rl_h.get()
        print(f"[Stage 1] RL_PCB baselines ({rl_res['status']}):\n{rl_res['md']}", flush=True)

        state["phases"]["stage1"] = {
            "pytest": test_res,
            "test_ood": ood_res["status"],
            "val": val_res["status"],
            "rl_pcb": rl_res["status"],
        }
        _save_status(state)

    v6_handles = []
    if stage in ("stage2", "train_all", "all"):
        print(f"=== STAGE 2: Spawning {len(V6_SEEDS)} full v6 seeds ({V6_ITERS} iters) on L4 ===", flush=True)
        v6_handles = [train_v6_seed.spawn(s, V6_ITERS, precision) for s in V6_SEEDS]

    abl_handles = []
    if stage in ("stage3", "train_all", "all"):
        abl_jobs = [(abl, s) for abl in ALL_ABLATIONS for s in ABLATION_SEEDS]
        print(f"=== STAGE 3: Spawning {len(abl_jobs)} ablation runs ({ABLATION_ITERS} iters) on L4 ===", flush=True)
        abl_handles = [train_ablation.spawn(abl, s, ABLATION_ITERS, precision) for abl, s in abl_jobs]

    if v6_handles:
        v6_results = [h.get() for h in v6_handles]
        print(f"[Stage 2] Training complete: {v6_results}", flush=True)
        ev = eval_v6_seeds.remote(V6_SEEDS)
        print(f"[Stage 2] Quick seed eval ({ev['status']})", flush=True)
        state["phases"]["stage2"] = {"runs": v6_results, "eval_status": ev["status"]}
        _save_status(state)

    if abl_handles:
        abl_results = [h.get() for h in abl_handles]
        print(f"[Stage 3] Ablation training complete ({len(abl_results)} runs)", flush=True)
        batch_handles = [eval_ablation_batch.spawn(b, force) for b in ABLATION_BATCHES]
        batch_results = [h.get() for h in batch_handles]
        print(f"[Stage 3] Ablation batch evals complete: {batch_results}", flush=True)
        state["phases"]["stage3"] = {"runs": abl_results, "batch_evals": batch_results}
        _save_status(state)

    if stage in ("stage4", "all"):
        print("=== STAGE 4: Unified Final Eval, Bootstrap CIs, Figures & RL_PCB ===", flush=True)
        final_res = run_final_eval_and_figures.remote(force)
        print(f"[Stage 4] Figures generated: {final_res['figures']}", flush=True)
        print(f"[Stage 4] Multi-seed summary: {final_res['multiseed_summary']}", flush=True)
        state["phases"]["stage4"] = {
            "n_checkpoints": final_res["n_checkpoints"],
            "figures": final_res["figures"],
            "multiseed_summary": final_res["multiseed_summary"],
        }
        _save_status(state)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    _save_status(state)
    return state


# ---------------------------------------------------------------------------
# Local CLI entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    stage: str = "all",
    precision: str = "bf16",
    force: bool = False,
    wait: bool = False,
) -> None:
    """Spawn the in-cloud orchestrator (or verify dataset directly)."""
    valid = {"verify", "greedy_shaped", "batch_a", "stage1", "stage2", "stage3", "stage4", "train_all", "all"}
    if stage not in valid:
        raise ValueError(f"--stage must be one of {sorted(valid)}, got {stage!r}")

    if stage == "batch_a":
        print("=== Launching Batch A (3 parallel Modal CPU workers) ===", flush=True)
        h_a1 = run_batch_a1_greedy_init_sa_cpu.spawn()
        h_a2 = run_batch_a2_ring_controls_cpu.spawn()
        h_a3 = run_batch_a3_blind_test_cpu.spawn()

        r_a2 = h_a2.get()
        r_a3 = h_a3.get()
        r_a1 = h_a1.get()

        local_dir = REPO_ROOT / "modal_outputs" / "results" / "batch_a"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "sa_greedy_init_test_ood.json").write_text(json.dumps(r_a1["json"], indent=2))
        (local_dir / "sa_greedy_init_test_ood.md").write_text(r_a1["md"])
        for arm_name, arm_res in r_a2["arms"].items():
            (local_dir / f"{arm_name}.json").write_text(json.dumps(arm_res["json"], indent=2))
            (local_dir / f"{arm_name}.md").write_text(arm_res["md"])

        blind_local = REPO_ROOT / "dataset" / "blind_test"
        blind_local.mkdir(parents=True, exist_ok=True)
        (blind_local / "MANIFEST.json").write_text(json.dumps(r_a3["manifest"], indent=2))
        for fname, content in r_a3["board_blobs"].items():
            (blind_local / fname).write_text(content)
        (local_dir / "blind_test_cpu_baselines.json").write_text(json.dumps(r_a3["json"], indent=2))
        (local_dir / "blind_test_cpu_baselines.md").write_text(r_a3["md"])

        print(f"\n=== BATCH A1: Greedy-init SA ({r_a1['wall_s']}s) ===\n{r_a1['md']}", flush=True)
        for arm_name, arm_res in r_a2["arms"].items():
            print(f"\n=== BATCH A2: {arm_name} ===\n{arm_res['md']}", flush=True)
        print(f"\n=== BATCH A3: Blind Test ({r_a3['n_boards']} fresh boards, {r_a3['wall_s']}s) ===\n{r_a3['md']}", flush=True)
        return

    if stage == "verify":
        res = verify_dataset.remote()
        print("Dataset verification:", res, flush=True)
        return

    if stage == "greedy_shaped":
        res = run_greedy_shaped_cpu.remote()
        local_dir = REPO_ROOT / "modal_outputs" / "results"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "greedy_shaped_test_ood.json").write_text(json.dumps(res["test_ood_json"], indent=2))
        (local_dir / "greedy_shaped_test_ood.md").write_text(res["test_ood_md"])
        (local_dir / "greedy_shaped_rl_pcb_unseen7.json").write_text(json.dumps(res["rl_pcb_json"], indent=2))
        (local_dir / "greedy_shaped_rl_pcb_unseen7.md").write_text(res["rl_pcb_md"])
        print(f"=== greedy_shaped Test+OOD ({res['wall_test_ood_s']}s) ===\n{res['test_ood_md']}", flush=True)
        print(f"=== greedy_shaped Unseen-{res['n_rl_unseen']} RL-PCB ({res['wall_rl_pcb_s']}s) ===\n{res['rl_pcb_md']}", flush=True)
        return

    if wait:
        res = orchestrate_pipeline.remote(stage=stage, precision=precision, force=force)
        print("Pipeline finished:", json.dumps(res, indent=2), flush=True)
    else:
        call = orchestrate_pipeline.spawn(stage=stage, precision=precision, force=force)
        print(f"Spawned in-cloud orchestrator: object_id={call.object_id}", flush=True)
        print("You can safely disconnect; monitor via Modal dashboard or `uv run modal volume ls scpt-rl-runs`.", flush=True)
