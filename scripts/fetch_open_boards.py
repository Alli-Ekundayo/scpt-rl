#!/usr/bin/env python3
"""Download, license-audit, and validate open-source KiCad (.kicad_pcb) boards.

Uses shallow blobless git clones (`git clone --depth 1 --filter=blob:none --no-checkout`)
so only `.kicad_pcb` and license files are fetched (skipping 3D models, PDFs, gerbers).
Every candidate board is validated with `pcb_parser` and `PcbPlacementEnv(n_rotations=4)`
before being copied into the output dataset directory alongside `MANIFEST.json` and
`SOURCES.md`.

Usage::

    python scripts/fetch_open_boards.py --out-dir dataset/open_source --max-boards 80
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pcb_parser

from scpt.env.pcb_env import EnvConfig, PcbPlacementEnv

# Curated open-source hardware repositories (all public KiCad projects).
# Each entry: (repo_url, default_license_hint, subdir_filter_or_none, max_boards_from_repo)
# License is always re-verified from the repository's LICENSE/COPYING/README file when present.
CURATED_REPOS: list[tuple[str, str, str | None, int]] = [
    # Multi-board open-source collections (fast, small repos first)
    ("https://github.com/aesc-silicon/kicad-projects.git", "CERN-OHL-S-2.0", None, 6),
    ("https://github.com/1bitsquared/1b2-adapter-collection.git", "CERN-OHL / CC-BY-SA", None, 6),
    ("https://github.com/FrameworkComputer/ExpansionCards.git", "MIT / CC-BY-SA", None, 4),
    ("https://github.com/ZeroPhone/ZeroPhone-PCBs.git", "CERN-OHL / GPL-3.0", None, 5),
    ("https://github.com/eez-open/modular-psu.git", "GPL-3.0 / CERN-OHL", None, 5),
    ("https://github.com/bitcraze/crazyflie-electronics.git", "CC-BY-3.0", None, 5),
    ("https://github.com/opulo-inc/lumenpnp.git", "CERN-OHL-S-2.0", None, 4),

    # Small & compact boards (5–45 parts) — crucial for BC + medium gap
    ("https://github.com/islandcontroller/jtag-wire-adapter.git", "Open-Source", None, 2),
    ("https://github.com/dmitrystu/Nucleo2USB.git", "Open-Source", None, 2),
    ("https://github.com/devanlai/dap42.git", "MIT / BSD", None, 2),
    ("https://github.com/dojoe/Twonkie.git", "CERN-OHL / MIT", None, 2),
    ("https://github.com/skuep/AIOC.git", "MIT / CERN-OHL", None, 2),
    ("https://github.com/rbaron/b-parasite.git", "MIT / CERN-OHL", None, 2),
    ("https://github.com/bluekeyes/pico-12vrgb-hid-controller.git", "MIT", None, 2),
    ("https://github.com/AnaviTechnology/anavi-light-controller.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/AnaviTechnology/anavi-thermometer.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/tjhorner/upsy-desky.git", "MIT", None, 2),
    ("https://github.com/esp-rs/esp-rust-board.git", "Apache-2.0 / MIT", None, 2),
    ("https://github.com/ThunderFly-aerospace/TFGPS01.git", "GPL-3.0 / CERN-OHL", None, 2),
    ("https://github.com/linklayer/cantact-hw.git", "MIT", None, 2),
    ("https://github.com/upsidedownlabs/BioAmp-v1.5.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/ultimaterobotics/uECG_pcb.git", "MIT / CC-BY-SA", None, 2),
    ("https://github.com/rabbitholecomputing/QuokkADB-community-edition-kicad.git", "GPL-3.0 / CC-BY-SA", None, 2),
    ("https://github.com/tinyvision-ai-inc/upduino-v3.0.git", "MIT", None, 2),
    ("https://github.com/rocketscream/TinyReflowController.git", "CC-BY-SA-3.0", None, 2),
    ("https://github.com/ploopyco/nano-2-trackball.git", "CERN-OHL-S-2.0", None, 2),
    ("https://github.com/mfolejewski/FEMTO.git", "MIT", None, 2),
    ("https://github.com/im-tomu/tomu-hardware.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/im-tomu/fomu-hardware.git", "CERN-OHL", None, 2),

    # Olimex open-source boards (CERN-OHL / CC-BY-SA-3.0, real manufactured PCBs)
    ("https://github.com/OLIMEX/ESP32-POE.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/ESP32-EVB.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/ESP32-C3-DevKit-Lipo.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/ESP32-S2-DevKit-Lipo.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/RP2040-PICO-PC.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/BB-ADS1220.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/USB-ISO.git", "CERN-OHL / CC-BY-SA", None, 2),
    ("https://github.com/OLIMEX/CH32V003.git", "CERN-OHL / CC-BY-SA", None, 3),

    # Medium & medium-large boards (40–240 parts) — fills the scaling gap
    ("https://github.com/sqfmi/watchy-hardware.git", "MIT", None, 2),
    ("https://github.com/joeycastillo/Sensor-Watch.git", "MIT / CC-BY-SA", None, 2),
    ("https://github.com/Open-Smartwatch/open-smartwatch-light.git", "GPL-3.0 / CC-BY-SA", None, 2),
    ("https://github.com/scottbez1/smartknob.git", "Apache-2.0", None, 2),
    ("https://github.com/scottbez1/splitflap.git", "Apache-2.0", None, 3),
    ("https://github.com/maxlab-io/tokay-lite-pcb.git", "MIT / CERN-OHL", None, 2),
    ("https://github.com/Edgeberry/Edgeberry-Baseboard.git", "GPL-3.0", None, 2),
    ("https://github.com/VimDrones/AM32_esc_development_board.git", "GPL-3.0", None, 2),
    ("https://github.com/OpenDrone-hw/OpenESC-20x20.git", "GPL-3.0", None, 2),
    ("https://github.com/StuckAtPrototype/Racer.git", "Apache-2.0", None, 2),
    ("https://github.com/AngelLM/ThorControlPCB.git", "GPL-3.0 / CC-BY-SA", None, 2),
    ("https://github.com/Neumi/ethersweep.git", "MIT", None, 2),
    ("https://github.com/LibreSolar/mppt-2420-hc.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/LibreSolar/bms-c1.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/FPGAwars/Alhambra-II-FPGA.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/tinyfpga/TinyFPGA-BX.git", "GPL-3.0 / CC-BY-SA", None, 2),
    ("https://github.com/solokeys/solo1.git", "Apache-2.0 / MIT", None, 2),
    ("https://github.com/greatscottgadgets/ubertooth.git", "GPL-2.0", None, 2),
    ("https://github.com/greatscottgadgets/greatfet.git", "BSD-3-Clause", None, 2),
    ("https://github.com/greatscottgadgets/hackrf.git", "GPL-2.0", None, 2),
    ("https://github.com/gusmanb/logicanalyzer.git", "GPL-3.0", None, 2),
    ("https://github.com/AxxAxx/AxxSolder.git", "GPL-3.0", None, 2),
    ("https://github.com/dmitrystu/nuco-v.git", "Open-Source", None, 2),
    ("https://github.com/DustinWatts/esp32-touchdown.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/beekeeb/piantor.git", "MIT", None, 2),
    ("https://github.com/pashutk/chocofi.git", "CERN-OHL-P-2.0", None, 2),
    ("https://github.com/Pakequis/Bad-Thing-of-the-Edge-keyboard.git", "MIT / CC-BY-SA", None, 2),
    ("https://github.com/nichlock/open-linear-scale.git", "MIT / CERN-OHL", None, 2),
    ("https://github.com/Diodes-Delight/Piunora-Hardware.git", "CERN-OHL", None, 2),
    ("https://github.com/stack-chan/stack-chan.git", "Apache-2.0", None, 2),
    ("https://github.com/sparkfun/OpenScale.git", "CC-BY-SA-4.0", None, 2),
    ("https://github.com/sparkfun/SparkFun_Qwiic_Relay_Line.git", "CC-BY-SA-4.0", None, 3),
]

SKIP_PATH_PATTERNS = (
    "backup",
    "-bak",
    "_bak",
    "autosave",
    "panel",
    "unrouted",
    "template",
    "test_fixture",
    "old/",
    "archive/",
    "deprecated/",
    "rev0",
)


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 60) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr=f"timeout after {timeout}s")


def _detect_license(repo_dir: Path, license_paths: list[str], fallback: str) -> str:
    """Detect license SPDX/name from checked-out LICENSE/COPYING files."""
    for rel in license_paths:
        p = repo_dir / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")[:4000]
        except OSError:
            continue
        low = text.lower()
        if "cern open hardware" in low or "cern-ohl" in low:
            if "strongly reciprocal" in low or "cern-ohl-s" in low:
                return "CERN-OHL-S-2.0"
            if "weakly reciprocal" in low or "cern-ohl-w" in low:
                return "CERN-OHL-W-2.0"
            if "permissive" in low or "cern-ohl-p" in low:
                return "CERN-OHL-P-2.0"
            return "CERN-OHL"
        if "mit license" in low or "permission is hereby granted, free of charge" in low:
            return "MIT"
        if "apache license" in low and "2.0" in low:
            return "Apache-2.0"
        if "creative commons" in low or "cc-by-sa" in low or "attribution-sharealike" in low:
            if "4.0" in low:
                return "CC-BY-SA-4.0"
            if "3.0" in low:
                return "CC-BY-SA-3.0"
            return "CC-BY-SA"
        if "attribution 4.0" in low or "cc-by-4.0" in low:
            return "CC-BY-4.0"
        if "gnu general public license" in low:
            if "version 3" in low:
                return "GPL-3.0"
            if "version 2" in low:
                return "GPL-2.0"
            return "GPL"
        if "bsd 3-clause" in low or "redistribution and use in source and binary forms" in low:
            return "BSD-3-Clause"
        if "tapr open hardware" in low:
            return "TAPR-OHL"
        if "mozilla public license" in low:
            return "MPL-2.0"
    return fallback


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_name(repo_slug: str, rel_path: str) -> str:
    stem = Path(rel_path).stem
    repo_part = repo_slug.split("/")[-1]
    base = stem if repo_part.lower() in stem.lower() else f"{repo_part}__{stem}"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return cleaned[:90] + ".kicad_pcb"


def _validate_board(
    pcb_path: Path,
    min_comps: int,
    max_comps: int,
    max_grid_cells: int,
    grid_res: float = 0.5,
    n_random_trials: int = 2,
) -> tuple[bool, str, dict[str, Any]]:
    """Parse and run env feasibility validation on a candidate `.kicad_pcb`."""
    try:
        raw_json = pcb_parser.load_kicad_pcb(str(pcb_path))
        design = json.loads(raw_json)
    except Exception as exc:
        return False, f"parse_error: {exc}", {}

    comps = design.get("components", [])
    nets = design.get("nets", [])
    n_comps = len(comps)
    if n_comps < min_comps:
        return False, f"too_few_comps ({n_comps} < {min_comps})", {}
    if n_comps > max_comps:
        return False, f"too_many_comps ({n_comps} > {max_comps})", {}

    # Count non-trivial multi-pad nets.
    active_nets = sum(1 for n in nets if len(n.get("pads", [])) >= 2)
    if active_nets < 2:
        return False, f"too_few_nets ({active_nets})", {}

    bounds = design.get("board", {}).get("bounds", {})
    bw = float(bounds.get("w", 0.0))
    bh = float(bounds.get("h", 0.0))
    if bw < 8.0 or bh < 8.0 or bw > 200.0 or bh > 200.0:
        return False, f"bad_bounds ({bw:.1f}x{bh:.1f}mm)", {}

    W = max(1, int(bw / grid_res))
    H = max(1, int(bh / grid_res))
    grid_cells = H * W
    if grid_cells > max_grid_cells:
        return False, f"grid_too_large ({W}x{H}={grid_cells} > {max_grid_cells})", {}

    expert_hpwl = float(pcb_parser.hpwl(raw_json))
    if not math.isfinite(expert_hpwl) or expert_hpwl < 5.0:
        return False, f"degenerate_hpwl ({expert_hpwl:.2f}mm)", {}

    expert_overlap = float(pcb_parser.clearance_cost(raw_json, 0.0))
    n_empty_cyd = sum(
        1 for c in comps if not c.get("footprint", {}).get("courtyard", {}).get("points")
    )
    n_bottom = sum(
        1 for p in design.get("placement", {}).get("positions", [])
        if p is not None and p.get("bottom_layer")
    )

    # Run seeded random-legal rollouts in PcbPlacementEnv(n_rotations=4) to verify
    # the board does not deadlock like Blixten!
    env_cfg = EnvConfig(grid_resolution_mm=grid_res, min_spacing_mm=0.2, n_rotations=4)
    try:
        env = PcbPlacementEnv(pcb_path, env_cfg)
    except Exception as exc:
        return False, f"env_init_error: {exc}", {}

    feasible_runs = 0
    rand_ratios: list[float] = []
    rand_overlaps: list[float] = []
    placed_fracs: list[float] = []
    for seed in range(n_random_trials):
        rng = np.random.default_rng(100 + seed)
        obs, _ = env.reset(seed=100 + seed)
        done = False
        info: dict[str, Any] = {}
        while not done:
            legal = np.flatnonzero(obs["action_mask"] > 0.5)
            if len(legal) == 0:
                break
            obs, _, term, trunc, info = env.step(int(rng.choice(legal)))
            done = term or trunc
        em = info.get("episode_metrics", {})
        if not em.get("infeasible", True) and em.get("placed_fraction", 0.0) >= 0.999:
            feasible_runs += 1
        if em.get("hpwl_ratio") is not None:
            rand_ratios.append(float(em["hpwl_ratio"]))
        if em.get("final_overlap_mm2") is not None:
            rand_overlaps.append(float(em["final_overlap_mm2"]))
        placed_fracs.append(float(em.get("placed_fraction", 0.0)))

    feasible_rate = feasible_runs / max(n_random_trials, 1)
    if feasible_rate < 1.0:
        return (
            False,
            f"deadlocks_under_mask (feasible={feasible_runs}/{n_random_trials}, placed={np.mean(placed_fracs)*100:.0f}%)",
            {},
        )

    board_area = bw * bh
    stats = {
        "n_components": n_comps,
        "n_nets": active_nets,
        "width_mm": round(bw, 2),
        "height_mm": round(bh, 2),
        "grid_w": W,
        "grid_h": H,
        "grid_cells_0p5mm": grid_cells,
        "expert_hpwl_mm": round(expert_hpwl, 2),
        "expert_overlap_mm2": round(expert_overlap, 2),
        "expert_overlap_frac": round(expert_overlap / max(board_area, 1.0), 4),
        "n_empty_courtyard": n_empty_cyd,
        "n_bottom_layer": n_bottom,
        "random_feasible_rate": feasible_rate,
        "random_hpwl_ratio_mean": round(float(np.mean(rand_ratios)), 3) if rand_ratios else None,
        "random_overlap_mm2_max": round(float(max(rand_overlaps)), 4) if rand_overlaps else None,
    }
    return True, "ok", stats


def _fetch_repo_boards(
    repo_url: str,
    license_hint: str,
    subdir_filter: str | None,
    max_per_repo: int,
    tmp_root: Path,
    seen_hashes: set[str],
    out_dir: Path,
    min_comps: int,
    max_comps: int,
    max_grid_cells: int,
) -> list[dict[str, Any]]:
    slug = repo_url.rstrip("/").replace(".git", "").split("github.com/")[-1]
    clone_dir = tmp_root / re.sub(r"[^A-Za-z0-9_-]+", "_", slug)
    if clone_dir.exists():
        shutil.rmtree(clone_dir)

    # Retry shallow blobless clone up to 2 times on transient network/502 errors.
    cloned = False
    last_err = ""
    for attempt in range(2):
        res = _run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", repo_url, str(clone_dir)],
            timeout=35,
        )
        if res.returncode == 0:
            cloned = True
            break
        last_err = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "clone failed"
        if clone_dir.exists():
            shutil.rmtree(clone_dir, ignore_errors=True)
        time.sleep(1.5 * (attempt + 1))

    if not cloned:
        print(f"  [SKIP-CLONE] {slug}: {last_err}", flush=True)
        return []

    try:
        rev_res = _run(["git", "rev-parse", "--short", "HEAD"], cwd=clone_dir, timeout=15)
        commit_sha = rev_res.stdout.strip() if rev_res.returncode == 0 else "HEAD"

        # IMPORTANT: Do NOT pass `-l` (`--long`) on a `--filter=blob:none` clone!
        # `-l` forces Git to lazy-fetch every blob in the repo just to report sizes.
        # `--name-only` is 100% local and runs in milliseconds.
        ls_res = _run(["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=clone_dir, timeout=15)
        if ls_res.returncode != 0:
            print(f"  [SKIP-LS] {slug}: {ls_res.stderr.strip()}", flush=True)
            return []

        pcb_candidates: list[str] = []
        license_files: list[str] = []
        for rel_path in ls_res.stdout.splitlines():
            rel_path = rel_path.strip()
            if not rel_path:
                continue
            low = rel_path.lower()

            if re.search(r"(^|/)(license|copying)([._-].*)?$", low):
                license_files.append(rel_path)

            if not low.endswith(".kicad_pcb"):
                continue
            if subdir_filter and not rel_path.startswith(subdir_filter):
                continue
            if any(pat in low for pat in SKIP_PATH_PATTERNS):
                continue
            pcb_candidates.append(rel_path)

        if not pcb_candidates:
            print(f"  [NO-PCB] {slug}", flush=True)
            return []

        # Prefer latest revision names when a repo has multiple rev folders.
        pcb_candidates.sort(reverse=True)
        # Keep up to max_per_repo * 2 candidates so we only download a handful of blobs.
        selected_paths = pcb_candidates[: max_per_repo * 2]
        checkout_targets = license_files[:2] + selected_paths

        co_res = _run(["git", "checkout", "HEAD", "--", *checkout_targets], cwd=clone_dir, timeout=60)
        if co_res.returncode != 0:
            for tgt in checkout_targets:
                _run(["git", "checkout", "HEAD", "--", tgt], cwd=clone_dir, timeout=25)

        detected_license = _detect_license(clone_dir, license_files, license_hint)
        accepted: list[dict[str, Any]] = []

        for rel_path in selected_paths:
            if len(accepted) >= max_per_repo:
                break
            src = clone_dir / rel_path
            if not src.is_file():
                continue
            fsize = src.stat().st_size
            if fsize < 1000 or fsize > 4_500_000:
                print(f"  [REJECT] {slug}/{rel_path}: file_size ({fsize // 1024} KB)", flush=True)
                continue
            digest = _sha256_file(src)
            if digest in seen_hashes:
                continue

            ok, reason, stats = _validate_board(
                src,
                min_comps=min_comps,
                max_comps=max_comps,
                max_grid_cells=max_grid_cells,
            )
            if not ok:
                print(f"  [REJECT] {slug}/{rel_path}: {reason}", flush=True)
                continue

            out_name = _sanitize_name(slug, rel_path)
            dst = out_dir / out_name
            suffix = 2
            while dst.exists():
                dst = out_dir / f"{Path(out_name).stem}_{suffix}.kicad_pcb"
                suffix += 1
            shutil.copy2(src, dst)
            seen_hashes.add(digest)

            entry = {
                "filename": dst.name,
                "path": str(dst),
                "source_repo": f"https://github.com/{slug}",
                "source_path": rel_path,
                "commit": commit_sha,
                "license": detected_license,
                "sha256": digest,
                "file_bytes": dst.stat().st_size,
                **stats,
            }
            accepted.append(entry)
            print(
                f"  [ACCEPT] {dst.name:48s} n={stats['n_components']:3d} "
                f"{stats['width_mm']:5.1f}x{stats['height_mm']:5.1f}mm "
                f"({stats['grid_cells_0p5mm']:5d} cells) hpwl={stats['expert_hpwl_mm']:6.1f}mm "
                f"lic={detected_license}",
                flush=True,
            )

        return accepted
    finally:
        shutil.rmtree(clone_dir, ignore_errors=True)


def _write_sources_md(out_dir: Path, manifest: list[dict[str, Any]]) -> None:
    lines = [
        "# Open-Source KiCad PCB Dataset (`dataset/open_source/`)",
        "",
        f"Total validated boards: **{len(manifest)}** (all verified parseable by `pcb_parser`, "
        "non-empty wirelength, bounded 0.5 mm grid size, and 100% feasible with 0 mm² overlap "
        "under `PcbPlacementEnv(n_rotations=4)`).",
        "",
        "| File | Comps | Nets | Size (mm) | Grid @0.5mm | Expert HPWL | License | Source |",
        "|---|---:|---:|---|---:|---:|---|---|",
    ]
    for m in sorted(manifest, key=lambda x: (x["n_components"], x["filename"])):
        repo_short = m["source_repo"].replace("https://github.com/", "")
        lines.append(
            f"| `{m['filename']}` | {m['n_components']} | {m['n_nets']} | "
            f"{m['width_mm']}×{m['height_mm']} | {m['grid_cells_0p5mm']} | "
            f"{m['expert_hpwl_mm']} mm | {m['license']} | "
            f"[{repo_short}]({m['source_repo']}) (`{m['commit']}`) |"
        )
    lines.append("")
    (out_dir / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & validate open-source KiCad PCBs")
    parser.add_argument("--out-dir", default="dataset/open_source", help="Output directory")
    parser.add_argument("--existing-dir", default="dataset/base_raw", help="Existing boards dir (dedup)")
    parser.add_argument("--max-boards", type=int, default=65, help="Target max boards to collect")
    parser.add_argument("--min-comps", type=int, default=5, help="Minimum components per board")
    parser.add_argument("--max-comps", type=int, default=260, help="Maximum components per board")
    parser.add_argument("--max-grid-cells", type=int, default=42000, help="Max 0.5mm grid cells")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed dedup hashes from existing base_raw boards + any already in out_dir.
    seen_hashes: set[str] = set()
    existing_dir = Path(args.existing_dir)
    if existing_dir.is_dir():
        for p in existing_dir.glob("*.kicad_pcb"):
            seen_hashes.add(_sha256_file(p))

    manifest_path = out_dir / "MANIFEST.json"
    manifest: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest:
                if item.get("sha256"):
                    seen_hashes.add(item["sha256"])
        except Exception:
            manifest = []

    print(
        f"Starting fetch into {out_dir} (existing manifest={len(manifest)}, "
        f"dedup hashes={len(seen_hashes)}, target={args.max_boards})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="scpt_fetch_") as tmp:
        tmp_root = Path(tmp)
        for repo_url, lic_hint, subdir, max_repo in CURATED_REPOS:
            if len(manifest) >= args.max_boards:
                break
            remaining = args.max_boards - len(manifest)
            print(f"\n==> {repo_url}", flush=True)
            try:
                new_entries = _fetch_repo_boards(
                    repo_url=repo_url,
                    license_hint=lic_hint,
                    subdir_filter=subdir,
                    max_per_repo=min(max_repo, remaining),
                    tmp_root=tmp_root,
                    seen_hashes=seen_hashes,
                    out_dir=out_dir,
                    min_comps=args.min_comps,
                    max_comps=args.max_comps,
                    max_grid_cells=args.max_grid_cells,
                )
            except Exception as exc:
                print(f"  [ERROR] {repo_url}: {exc}", flush=True)
                new_entries = []
            if new_entries:
                manifest.extend(new_entries)
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _write_sources_md(out_dir, manifest)

    # Print size-bucket summary.
    small = [m for m in manifest if m["n_components"] <= 20]
    med = [m for m in manifest if 21 <= m["n_components"] <= 80]
    large = [m for m in manifest if m["n_components"] > 80]
    print("\n" + "=" * 72)
    print(f"Fetch complete! Total boards in {out_dir}: {len(manifest)}")
    print(f"  Small  ( 5– 20 comps): {len(small)}")
    print(f"  Medium (21– 80 comps): {len(med)}")
    print(f"  Large  (81–260 comps): {len(large)}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Sources : {out_dir / 'SOURCES.md'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
