#!/usr/bin/env python3
"""Queue MD22 ablations. The two backbone controls use reconstructed widths.

Their archived panels contain metrics only. The default queue preserves the
six original variants. Request the backbone controls explicitly with --variants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from tucip.common import get_output_dir

REPO_ROOT = Path(__file__).resolve().parents[2]

ABLATION_VARIANTS: dict[str, dict] = {
    "atoms_only": {
        "id": "A",
        "description": "Atoms only (--k-bond-splats 0)",
        "flags": ["--k-bond-splats", "0", "--d-ffn", "204", "--variant", "atoms_only"],
        "expected_trainable_params": 4_993_267,
    },
    "no_long_range": {
        "id": "B",
        "description": "No long-range Coulomb/dispersion (--no-long-range)",
        "flags": ["--no-long-range", "--d-ffn", "209", "--variant", "no_long_range"],
        "expected_trainable_params": 4_994_749,
    },
    "valence_on_nucleus": {
        "id": "C",
        "description": "Valence Gaussians held on nucleus (--max-shift 0)",
        "flags": ["--max-shift", "0", "--d-ffn", "201", "--variant", "valence_on_nucleus"],
        "expected_trainable_params": 4_994_168,
    },
    "no_overlap": {
        "id": "D",
        "description": "No covariance-overlap edge features (--no-overlap-features)",
        "flags": ["--no-overlap-features", "--d-ffn", "204", "--variant", "no_overlap"],
        "expected_trainable_params": 4_992_980,
    },
    "isotropic": {
        "id": "E",
        "description": "Isotropic Gaussians (--isotropic)",
        "flags": ["--isotropic", "--d-ffn", "209", "--variant", "isotropic"],
        "expected_trainable_params": 4_996_544,
    },
    "two_valence": {
        "id": "F",
        "description": "Two mobile valence clouds per atom (--k-bond-splats 2)",
        "flags": ["--k-bond-splats", "2", "--d-ffn", "198", "--variant", "two_valence"],
        "expected_trainable_params": 4_995_069,
    },
    "no_edge_8shell": {
        "id": "H",
        "description": "Remove eight-shell basis (reconstructed width)",
        "flags": ["--no-edge-8shell", "--d-ffn", "214", "--variant", "no_edge_8shell"],
        "expected_trainable_params": 4_996_028,
    },
    "no_4body_triple": {
        "id": "I",
        "description": "Remove four-body triple product (reconstructed width)",
        "flags": ["--no-4body-triple", "--d-ffn", "209", "--variant", "no_4body_triple"],
        "expected_trainable_params": 4_991_000,
    },
    "isotropic_atoms_only": {
        "id": "G",
        "description": "Spherical nuclear clouds only (--isotropic --k-bond-splats 0)",
        "flags": ["--isotropic", "--k-bond-splats", "0", "--d-ffn", "212", "--variant", "isotropic_atoms_only"],
        "expected_trainable_params": 4_995_643,
    },
}

DEFAULT_VARIANT_ORDER = [
    "atoms_only",
    "no_long_range",
    "valence_on_nucleus",
    "no_overlap",
    "isotropic",
    "two_valence",
]


def summarize_output_root(output_root: Path, molecule: str, seeds: list[int], variants: list[str]) -> dict:
    summary: dict[str, dict] = {}
    for vname in variants:
        spec = ABLATION_VARIANTS[vname]
        per_seed: dict[str, dict] = {}
        for s in seeds:
            run_dir = output_root / vname / f"{molecule}_seed{s}"
            pr_path = run_dir / "panel_results.json"
            tl_path = run_dir / "training_log.json"
            if pr_path.exists():
                pr = json.loads(pr_path.read_text())
                aho = pr.get("all_held_out", {})
                tl = json.loads(tl_path.read_text()) if tl_path.exists() else {}
                hist = tl.get("history", [])
                mean_ep_s = (
                    sum(float(r.get("epoch_seconds", 0.0)) for r in hist) / len(hist)
                    if hist
                    else 0.0
                )
                nonfinite_train_batches = sum(int(r.get("nonfinite_batches", 0)) for r in hist)
                per_seed[str(s)] = {
                    "epochs_completed": len(hist),
                    "best_epoch": tl.get("best_epoch"),
                    "n_trainable_params": tl.get("n_trainable_params"),
                    "n_allocated_params": tl.get("n_allocated_params"),
                    "energy_mae_mev": aho.get("energy_mae_mev"),
                    "energy_rmse_mev": aho.get("energy_rmse_mev"),
                    "force_mae_mev_per_ang": aho.get("force_mae_mev_per_ang"),
                    "force_rmse_mev_per_ang": aho.get("force_rmse_mev_per_ang"),
                    "n_test": aho.get("n_test"),
                    "n_nonfinite_test": aho.get("n_nonfinite", 0),
                    "nonfinite_train_batches": nonfinite_train_batches,
                    "mean_epoch_seconds": round(mean_ep_s, 2),
                }
        summary[vname] = {
            "id": spec["id"],
            "description": spec["description"],
            "expected_trainable_params": spec["expected_trainable_params"],
            "completed_seeds": len(per_seed),
            "per_seed": per_seed,
        }
    out_path = output_root / f"ablation_summary_{molecule}.json"
    output_root.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".ablation_summary_{molecule}.json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2))
    tmp_path.replace(out_path)
    return summary


def run_single(
    dataset: str,
    molecule: str,
    variant: str,
    seed: int,
    data_root: Path,
    output_root: Path,
    epochs_override: int | None = None,
    schedule_epochs_override: int | None = None,
    evaluate_test: bool = True,
) -> int:
    spec = ABLATION_VARIANTS[variant]
    variant_dir = output_root / variant
    run_dir = variant_dir / f"{molecule}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    panel_path = run_dir / "panel_results.json"

    if evaluate_test and panel_path.exists():
        print(
            f"[SKIP] {dataset}:{molecule} variant={variant} ({spec['id']}) seed={seed} "
            f"already has {panel_path}",
            flush=True,
        )
        return 0

    if dataset == "md22":
        from tucip.data.md22 import MD22_FILES, md22_default_epochs
        import numpy as np

        if molecule == "Ac-Ala3-NHMe":
            default_ep = 200
        else:
            npz_path = Path(data_root) / molecule / f"{MD22_FILES[molecule]}.npz"
            with np.load(npz_path, allow_pickle=False) as raw:
                default_ep = md22_default_epochs(molecule, int(len(raw["E"])))
        ep = default_ep if epochs_override is None else int(epochs_override)
        sched_ep = ep if schedule_epochs_override is None else int(schedule_epochs_override)
        cmd = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "experiments" / "train" / "train_md22.py"),
            "--model-version",
            "v10",
            "--molecule",
            molecule,
            "--data-root",
            str(data_root),
            "--seed",
            str(seed),
            "--split-seed",
            "123",
            "--split-protocol",
            "md22_mace",
            "--recipe",
            "v10_mae",
            "--weight-decay",
            "0.005",
            "--num-layers",
            "6",
            "--epochs",
            str(ep),
            "--schedule-epochs",
            str(sched_ep),
            "--output-dir",
            str(variant_dir),
            "--evaluate-test" if evaluate_test else "--no-evaluate-test",
            "--resume",
            *spec["flags"],
        ]
        # 148-atom buckyball-catcher with k_bond_splats=2 spawns 444 splats/frame (~14.6 GiB/frame
        # for double-backward conservative forces), so micro-batch 1 x accum 4 keeps the identical
        # effective batch size of 4 within 32 GB VRAM.
        if molecule == "buckyball-catcher" and variant == "two_valence":
            cmd.extend(["--batch-size", "1", "--accum-steps", "4"])
    else:
        raise ValueError(f"Unsupported dataset={dataset!r}")

    log_file = run_dir / "train.log"
    banner = f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] START ({spec['id']}:{variant} seed={seed}): {' '.join(cmd)} ===\n"
    print(banner, end="", flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(banner)
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    if rc != 0:
        print(f"[ERROR] {dataset}:{molecule} variant={variant} seed={seed} exited with code {rc}", flush=True)
    return rc


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential TUCIP v10 ablation queue runner")
    parser.add_argument("--dataset", type=str, required=True, choices=["md22"])
    parser.add_argument("--molecule", type=str, default="Ac-Ala3-NHMe")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=DEFAULT_VARIANT_ORDER,
        choices=list(ABLATION_VARIANTS.keys()),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--schedule-epochs", type=int, default=None)
    parser.add_argument("--no-evaluate-test", action="store_true")
    args = parser.parse_args()

    mol = args.molecule or "Ac-Ala3-NHMe"
    out_root = args.output_root or (
        get_output_dir(f"ablations/{args.dataset}")
    )

    print(
        f"=== ASGF v10 Charge-Cloud Ablation Queue ({args.dataset.upper()}: {mol}) ===\n"
        f"  Seeds (outer loop):    {args.seeds}\n"
        f"  Variants (inner loop): {args.variants}\n"
        f"  Data root:             {args.data_root}\n"
        f"  Output root:           {out_root}",
        flush=True,
    )

    for seed in args.seeds:
        for variant in args.variants:
            rc = run_single(
                dataset=args.dataset,
                molecule=mol,
                variant=variant,
                seed=seed,
                data_root=args.data_root,
                output_root=out_root,
                epochs_override=args.epochs,
                schedule_epochs_override=args.schedule_epochs,
                evaluate_test=not args.no_evaluate_test,
            )
            summarize_output_root(
                out_root,
                mol,
                sorted(set([0, 1, 2, *args.seeds])),
                list(dict.fromkeys([*DEFAULT_VARIANT_ORDER, *args.variants])),
            )
            if rc != 0:
                sys.exit(rc)

    print(f"\n=== Completed all requested {args.dataset.upper()} ({mol}) ablation runs ===", flush=True)


if __name__ == "__main__":
    main()
