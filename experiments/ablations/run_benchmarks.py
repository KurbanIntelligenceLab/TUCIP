#!/usr/bin/env python3
"""
run_benchmarks.py: Idempotent multi-seed production runner for TUCIP across all 7 official MD22
systems and 166-atom Chignolin.

Execution order:
  - System-first across target seeds (default 0, 1, 2).
  - Skips any (system, seed) whose `panel_results.json` already exists.
  - Resumes interrupted runs from `checkpoints/last.pt` (`--resume`).
  - Writes incremental multi-seed mean +/- std summaries.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from tucip.common import get_output_dir
from tucip.data.chignolin import (
    DEFAULT_CHIGNOLIN_DATA_ROOT,
    SOTA_CHIGNOLIN_LSRM712_MEV,
    chignolin_default_epochs,
)
from tucip.data.md22 import (
    DEFAULT_MD22_DATA_ROOT,
    MACE_MD22_REFERENCE_MAE,
    MD22_FILES,
    MD22_MOLECULES,
    md22_default_epochs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = get_output_dir()
MD22_OUT_DIR = OUTPUTS_DIR / "md22"
CHIGNOLIN_OUT_DIR = OUTPUTS_DIR / "chignolin"
SUMMARY_PATH = OUTPUTS_DIR / "multi_seed_summary.json"

GOTENNET_MD22_MAE: dict[str, tuple[float, float]] = {
    "Ac-Ala3-NHMe": (2.21, 2.47),
    "DHA": (2.52, 1.82),
    "stachyose": (2.91, 1.86),
    "AT-AT": (2.34, 2.08),
    "AT-AT-CG-CG": (3.99, 3.21),
    "buckyball-catcher": (13.14, 3.43),
    "double-walled_nanotube": (28.79, 8.20),
}


def md22_target_epochs(molecule: str, md22_data_root: Path = DEFAULT_MD22_DATA_ROOT) -> int:
    """Returns protocol epoch budget per MD22 system (200 for Ac-Ala3-NHMe; 190k-step budget for others)."""
    if molecule == "Ac-Ala3-NHMe":
        return 200
    npz_path = Path(md22_data_root) / molecule / f"{MD22_FILES[molecule]}.npz"
    with np.load(npz_path, allow_pickle=False) as raw:
        n_total = int(len(raw["E"]))
    return md22_default_epochs(molecule, n_total)


def mean_std(vals: list[float]) -> dict[str, float | int | str]:
    if not vals:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "formatted": "N/A"}
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return {"n": 1, "mean": m, "std": 0.0, "formatted": f"{m:.2f} (n=1)"}
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    s = math.sqrt(var)
    return {"n": len(vals), "mean": m, "std": s, "formatted": f"{m:.2f} +/- {s:.2f} (n={len(vals)})"}


def collect_summary(
    seeds: list[int],
    md22_out_dir: Path = MD22_OUT_DIR,
    chignolin_out_dir: Path = CHIGNOLIN_OUT_DIR,
    summary_path: Path = SUMMARY_PATH,
) -> dict:
    scan_seeds = sorted(set(seeds) | {0, 1, 2})
    target_set = set(seeds)

    md22_summary: dict[str, dict] = {}
    for mol in MD22_MOLECULES:
        seed_records = {}
        e_vals, f_vals, e_target, f_target = [], [], [], []
        for s in scan_seeds:
            run_dir = Path(md22_out_dir) / f"{mol}_seed{s}"
            pr_path = run_dir / "panel_results.json"
            tl_path = run_dir / "training_log.json"
            if pr_path.exists():
                pr = json.loads(pr_path.read_text())
                aho = pr.get("all_held_out", {})
                tl = json.loads(tl_path.read_text()) if tl_path.exists() else {}
                e_mae = float(aho["energy_mae_mev"])
                f_mae = float(aho["force_mae_mev_per_ang"])
                e_vals.append(e_mae)
                f_vals.append(f_mae)
                if s in target_set:
                    e_target.append(e_mae)
                    f_target.append(f_mae)
                seed_records[str(s)] = {
                    "best_epoch": tl.get("best_epoch"),
                    "energy_mae_mev": e_mae,
                    "energy_rmse_mev": float(aho.get("energy_rmse_mev", 0.0)),
                    "force_mae_mev_per_ang": f_mae,
                    "force_rmse_mev_per_ang": float(aho.get("force_rmse_mev_per_ang", 0.0)),
                    "n_test": int(aho.get("n_test", 0)),
                    "n_nonfinite": int(aho.get("n_nonfinite", 0)),
                }
        md22_summary[mol] = {
            "seeds_completed": len(seed_records),
            "target_seeds_completed": len(e_target),
            "per_seed": seed_records,
            "energy_mae_mev": mean_std(e_vals),
            "force_mae_mev_per_ang": mean_std(f_vals),
            "target_energy_mae_mev": mean_std(e_target),
            "target_force_mae_mev_per_ang": mean_std(f_target),
            "gotennet_sota_mev": GOTENNET_MD22_MAE.get(mol),
            "mace_sota_mev": MACE_MD22_REFERENCE_MAE.get(mol),
        }

    chig_records = {}
    chig_e, chig_f, chig_et, chig_ft = [], [], [], []
    for s in scan_seeds:
        run_dir = Path(chignolin_out_dir) / f"chignolin_seed{s}"
        pr_path = run_dir / "panel_results.json"
        tl_path = run_dir / "training_log.json"
        if pr_path.exists():
            pr = json.loads(pr_path.read_text())
            aho = pr.get("all_held_out", {})
            tl = json.loads(tl_path.read_text()) if tl_path.exists() else {}
            e_mae = float(aho["energy_mae_mev"])
            f_mae = float(aho["force_mae_mev_per_ang"])
            chig_e.append(e_mae)
            chig_f.append(f_mae)
            if s in target_set:
                chig_et.append(e_mae)
                chig_ft.append(f_mae)
            chig_records[str(s)] = {
                "best_epoch": tl.get("best_epoch"),
                "energy_mae_mev": e_mae,
                "energy_rmse_mev": float(aho.get("energy_rmse_mev", 0.0)),
                "force_mae_mev_per_ang": f_mae,
                "force_rmse_mev_per_ang": float(aho.get("force_rmse_mev_per_ang", 0.0)),
                "energy_mae_kcal_mol": float(aho.get("energy_mae_kcal_mol", 0.0)),
                "force_mae_kcal_mol_per_ang": float(aho.get("force_mae_kcal_mol_per_ang", 0.0)),
                "n_test": int(aho.get("n_test", 0)),
                "n_nonfinite": int(aho.get("n_nonfinite", 0)),
            }
    chignolin_summary = {
        "chignolin": {
            "seeds_completed": len(chig_records),
            "target_seeds_completed": len(chig_et),
            "per_seed": chig_records,
            "energy_mae_mev": mean_std(chig_e),
            "force_mae_mev_per_ang": mean_std(chig_f),
            "target_energy_mae_mev": mean_std(chig_et),
            "target_force_mae_mev_per_ang": mean_std(chig_ft),
            "equiformer_lsrm_sota_mev": SOTA_CHIGNOLIN_LSRM712_MEV["Equiformer-LSRM (ICLR 2024)"],
            "visnet_sota_mev": SOTA_CHIGNOLIN_LSRM712_MEV["ViSNet (Nat. Commun. 2024)"],
        }
    }

    payload = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_version": "tucip",
        "recipe": "tucip_mae",
        "weight_decay": 0.005,
        "seeds": seeds,
        "md22": md22_summary,
        "chignolin": chignolin_summary,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = summary_path.with_name(f".{summary_path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(summary_path)
    return payload


def stream_job(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S%z')}] START: {' '.join(cmd)} ===\n"
    sys.stdout.write(header)
    sys.stdout.flush()
    with log_path.open("a", encoding="utf-8") as f_log:
        f_log.write(header)
        f_log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f_log.write(line)
            f_log.flush()
        proc.wait()
        footer = f"=== [{time.strftime('%Y-%m-%d %H:%M:%S%z')}] END (exit={proc.returncode}) ===\n"
        f_log.write(footer)
        f_log.flush()
    sys.stdout.write(footer)
    sys.stdout.flush()
    return int(proc.returncode)


def build_queue(
    python: str,
    seeds: list[int],
    weight_decay: float,
    datasets: str,
    molecules_filter: list[str] | None = None,
    md22_data_root: Path = DEFAULT_MD22_DATA_ROOT,
    md22_out_dir: Path = MD22_OUT_DIR,
    chignolin_data_root: Path = DEFAULT_CHIGNOLIN_DATA_ROOT,
    chignolin_out_dir: Path = CHIGNOLIN_OUT_DIR,
    chignolin_epochs: int | None = None,
) -> list[dict]:
    jobs: list[dict] = []
    mol_set = set(molecules_filter) if molecules_filter else None

    if datasets in ("all", "md22"):
        for mol in MD22_MOLECULES:
            if mol_set is not None and mol not in mol_set:
                continue
            ep = md22_target_epochs(mol, md22_data_root=md22_data_root)
            for s in seeds:
                run_dir = Path(md22_out_dir) / f"{mol}_seed{s}"
                cmd = [
                    python,
                    "-u",
                    str(REPO_ROOT / "experiments" / "train" / "train_md22.py"),
                    "--model-version",
                    "tucip",
                    "--molecule",
                    mol,
                    "--data-root",
                    str(md22_data_root),
                    "--seed",
                    str(s),
                    "--split-seed",
                    "123",
                    "--split-protocol",
                    "md22_mace",
                    "--recipe",
                    "tucip_mae",
                    "--weight-decay",
                    str(weight_decay),
                    "--epochs",
                    str(ep),
                    "--schedule-epochs",
                    str(ep),
                    "--output-dir",
                    str(md22_out_dir),
                    "--evaluate-test",
                    "--resume",
                ]
                jobs.append(
                    {
                        "dataset": "MD22",
                        "molecule": mol,
                        "seed": s,
                        "epochs": ep,
                        "run_dir": run_dir,
                        "cmd": cmd,
                    }
                )

    if datasets in ("all", "chignolin"):
        ep = chignolin_default_epochs() if chignolin_epochs is None or chignolin_epochs <= 0 else int(chignolin_epochs)
        for s in seeds:
            run_dir = Path(chignolin_out_dir) / f"chignolin_seed{s}"
            cmd = [
                python,
                "-u",
                str(REPO_ROOT / "experiments" / "train" / "train_chignolin.py"),
                "--model-version",
                "tucip",
                "--data-root",
                str(chignolin_data_root),
                "--seed",
                str(s),
                "--split-seed",
                "1",
                "--split-protocol",
                "lsrm_712",
                "--recipe",
                "tucip_mae",
                "--weight-decay",
                str(weight_decay),
                "--epochs",
                str(ep),
                "--schedule-epochs",
                str(ep),
                "--output-dir",
                str(chignolin_out_dir),
                "--evaluate-test",
                "--resume",
            ]
            jobs.append(
                {
                    "dataset": "Chignolin",
                    "molecule": "chignolin",
                    "seed": s,
                    "epochs": ep,
                    "run_dir": run_dir,
                    "cmd": cmd,
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed TUCIP benchmark queue (MD22 + Chignolin)")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--chignolin-epochs", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.005)
    parser.add_argument("--datasets", type=str, choices=["all", "md22", "chignolin"], default="all")
    parser.add_argument("--molecules", type=str, nargs="+", default=None)
    parser.add_argument("--md22-data-root", type=Path, default=DEFAULT_MD22_DATA_ROOT)
    parser.add_argument("--md22-out-dir", type=Path, default=MD22_OUT_DIR)
    parser.add_argument("--chignolin-data-root", type=Path, default=DEFAULT_CHIGNOLIN_DATA_ROOT)
    parser.add_argument("--chignolin-out-dir", type=Path, default=CHIGNOLIN_OUT_DIR)
    parser.add_argument("--summary-path", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_queue(
        python=args.python,
        seeds=args.seeds,
        weight_decay=args.weight_decay,
        datasets=args.datasets,
        molecules_filter=args.molecules,
        md22_data_root=args.md22_data_root,
        md22_out_dir=args.md22_out_dir,
        chignolin_data_root=args.chignolin_data_root,
        chignolin_out_dir=args.chignolin_out_dir,
        chignolin_epochs=args.chignolin_epochs,
    )

    n_done = sum(1 for j in jobs if (j["run_dir"] / "panel_results.json").exists())
    print(
        f"=== TUCIP {len(args.seeds)}-Seed Queue ({len(jobs)} total slots: {n_done} done, "
        f"{len(jobs) - n_done} remaining) ===",
        flush=True,
    )
    for idx, j in enumerate(jobs, start=1):
        done = (j["run_dir"] / "panel_results.json").exists()
        has_last = (j["run_dir"] / "checkpoints" / "last.pt").exists()
        state = "SKIP (DONE)" if done else ("RESUME" if has_last else "PENDING")
        print(
            f"  [{idx:02d}/{len(jobs):02d}] {j['dataset']:9s} | {j['molecule']:22s} | seed={j['seed']} | "
            f"epochs={j['epochs']:4d} | {state}",
            flush=True,
        )

    collect_summary(
        args.seeds,
        md22_out_dir=args.md22_out_dir,
        chignolin_out_dir=args.chignolin_out_dir,
        summary_path=args.summary_path,
    )
    if args.dry_run:
        return

    for idx, j in enumerate(jobs, start=1):
        pr_path = j["run_dir"] / "panel_results.json"
        if pr_path.exists():
            continue
        print(f"\n[Queue {idx:02d}/{len(jobs):02d}] RUN {j['dataset']} {j['molecule']} seed={j['seed']}", flush=True)
        rc = stream_job(j["cmd"], j["run_dir"] / "train.log")
        if rc != 0:
            raise SystemExit(f"[Queue] Aborting: {j['dataset']} {j['molecule']} seed={j['seed']} failed (exit={rc})")
        collect_summary(
            args.seeds,
            md22_out_dir=args.md22_out_dir,
            chignolin_out_dir=args.chignolin_out_dir,
            summary_path=args.summary_path,
        )

    print(f"\n=== ALL {len(jobs)} SLOTS COMPLETED! Summary saved to {args.summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
