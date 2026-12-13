#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STRUCTURES_XYZ = REPO_ROOT / "results" / "pareto" / "benchmark_structures_8sys.xyz"
BENCHMARK_SCRIPT = Path(__file__).with_name("pareto_baselines.py")

ROUND_ORDERS: list[list[str]] = [
    ["tuci_k0", "tuci_k1", "tuci_k2", "mace_md22"],
    ["mace_md22", "tuci_k2", "tuci_k1", "tuci_k0"],
    ["tuci_k1", "mace_md22", "tuci_k0", "tuci_k2"],
    ["tuci_k2", "tuci_k0", "mace_md22", "tuci_k1"],
    ["tuci_k0", "mace_md22", "tuci_k2", "tuci_k1"],
    ["tuci_k1", "tuci_k2", "tuci_k0", "mace_md22"],
]

MODEL_GROUPS: dict[str, str] = {
    "tuci_k0": "tuci",
    "tuci_k1": "tuci",
    "tuci_k2": "tuci",
    "mace_md22": "mlip",
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_git_state(repo_root: Path) -> tuple[str, bool]:
    """Return HEAD commit SHA and dirty flag for the repository."""
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, text=True).strip())
    return sha, dirty


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def extract_round0_environment(round0_files: dict[str, Path], order0: list[str]) -> dict:
    """Extract hardware, protocol, and per-model version metadata from Round 0 outputs."""
    first_doc = json.loads(round0_files[order0[0]].read_text(encoding="utf-8"))
    model_meta: dict[str, dict] = {}
    for m in order0:
        mdoc = json.loads(round0_files[m].read_text(encoding="utf-8"))
        mrec = mdoc.get("models", {}).get(m, {})
        model_meta[m] = {
            "torch_version": mrec.get("torch_version"),
            "n_trainable_params": mrec.get("n_trainable_params"),
            "n_allocated_params": mrec.get("n_allocated_params"),
        }
    return {
        "device": first_doc.get("device", {}),
        "protocol": first_doc.get("protocol", {}),
        "models": model_meta,
    }


def main() -> None:
    """Run balanced multi-round isolated GPU confirmation across TUCI and MACE-MD22."""
    parser = argparse.ArgumentParser(description="Unified 6-round confirmation runner for TUCI (k=0,1,2) and MACE-MD22")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--structures-xyz", type=Path, default=DEFAULT_STRUCTURES_XYZ)
    parser.add_argument("--n-warmup", type=int, default=25)
    parser.add_argument("--n-iters", type=int, default=120)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--python", type=str, default=sys.executable)
    args = parser.parse_args()

    if args.rounds <= 0:
        raise ValueError(f"--rounds must be positive, got {args.rounds}")
    if not args.structures_xyz.exists():
        raise FileNotFoundError(f"Structures XYZ not found: {args.structures_xyz}")
    if not BENCHMARK_SCRIPT.exists():
        raise FileNotFoundError(f"Benchmark script not found: {BENCHMARK_SCRIPT}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xyz_path = args.structures_xyz.resolve()
    xyz_sha256 = sha256_file(xyz_path)
    git_sha, git_dirty = resolve_git_state(REPO_ROOT)

    env = os.environ.copy()
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    round_orders: list[list[str]] = []
    round_files: dict[str, dict[str, str]] = {}
    rounds_detail: list[dict] = []
    round0_paths: dict[str, Path] = {}

    for r in range(args.rounds):
        order = list(ROUND_ORDERS[r % len(ROUND_ORDERS)])
        round_orders.append(order)
        files_for_round: dict[str, str] = {}
        print(f"\n=== Unified Confirmation Round {r + 1}/{args.rounds} | order={order} ===", flush=True)

        for model_key in order:
            out_file = out_dir / f"round{r}_{model_key}.json"
            if out_file.exists():
                raise FileExistsError(f"Choose a new --out-dir to preserve {out_file}")
            cmd = [
                args.python,
                "-u",
                str(BENCHMARK_SCRIPT),
                "--group", MODEL_GROUPS[model_key],
                "--models", model_key,
                "--structures-xyz", str(xyz_path),
                "--output", str(out_file),
                "--n-warmup", str(args.n_warmup),
                "--n-iters", str(args.n_iters),
                "--save-raw-times",
            ]
            print(f"[round {r}] running {model_key} -> {out_file.name}", flush=True)
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"Subprocess failed (exit={proc.returncode}) for round {r} model {model_key}: {cmd}")
            if not out_file.exists():
                raise FileNotFoundError(f"Expected output file missing after subprocess exit 0: {out_file}")
            files_for_round[model_key] = str(out_file)
            if r == 0:
                round0_paths[model_key] = out_file

        round_files[str(r)] = files_for_round
        rounds_detail.append({"round": r, "order": order, "files": files_for_round})

    env_meta = extract_round0_environment(round0_paths, round_orders[0])
    manifest = {
        "created_at_cst": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "structures_xyz": str(xyz_path),
        "structures_xyz_sha256": xyz_sha256,
        "models": ["tuci_k0", "tuci_k1", "tuci_k2", "mace_md22"],
        "n_rounds": int(args.rounds),
        "n_warmup": int(args.n_warmup),
        "n_iters": int(args.n_iters),
        "python_executable": str(args.python),
        "environment": env_meta,
        "round_orders": round_orders,
        "round_files": round_files,
        "rounds": rounds_detail,
    }
    manifest_path = out_dir / "run_manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(f"\nCompleted {args.rounds} rounds -> saved manifest {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
