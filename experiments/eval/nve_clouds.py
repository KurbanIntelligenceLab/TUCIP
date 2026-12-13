#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from nve_md import load_md22_checkpoint, run_velocity_verlet_nve, verify_host_guest_topology
from tucip.common import get_output_dir
from tucip.data.chignolin import DEFAULT_CHIGNOLIN_DATA_ROOT, load_chignolin_official_split
from tucip.data.md22 import DEFAULT_MD22_DATA_ROOT, load_md22_official_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--temp-k", type=float, default=300.0)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--chig-init", choices=("first", "min_energy"), default="min_energy")
    parser.add_argument("--skip-buckyball", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=get_output_dir("dynamics/nve.json"),
    )
    parser.add_argument("--runs", type=Path, default=get_output_dir())
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.output.exists():
        results = json.loads(args.output.read_text())
    else:
        results = {
            "steps": args.steps,
            "dt_fs": args.dt_fs,
            "duration_ps": args.steps * args.dt_fs / 1000.0,
            "temp_k": args.temp_k,
            "chig_init": args.chig_init,
            "buckyball_catcher_148at": {},
            "chignolin_166at": {},
        }

    if (results["steps"], results["dt_fs"], results["temp_k"], results.get("chig_init", "first")) != (
        args.steps, args.dt_fs, args.temp_k, args.chig_init
    ):
        raise ValueError("Use a separate output for each initial condition and integration protocol.")
    if not args.skip_buckyball:
        md22_root = DEFAULT_MD22_DATA_ROOT
        bb_coords, bb_z, _, _, bb_split, _, _ = load_md22_official_split(
            data_root=md22_root, molecule="buckyball-catcher", split_seed=123, split_protocol="md22_mace"
        )
        bb_r0 = bb_coords[bb_split.test_idx[0]]
        host_idx, guest_idx = verify_host_guest_topology(bb_r0, bb_z)

    chig_root = DEFAULT_CHIGNOLIN_DATA_ROOT
    chig_coords, chig_z, chig_e, _, chig_split, _, _ = load_chignolin_official_split(
        data_root=chig_root, split_seed=1
    )
    if args.chig_init == "min_energy":
        te = np.asarray(chig_split.test_idx)
        chig_idx0 = int(te[int(np.argmin(chig_e[te]))])
    else:
        chig_idx0 = int(chig_split.test_idx[0])
    chig_r0 = chig_coords[chig_idx0]
    results["chig_init_frame_idx"] = chig_idx0
    print(f"Chignolin init frame idx={chig_idx0} (mode={args.chig_init}, E={float(chig_e[chig_idx0]):.3f} eV)", flush=True)

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))

    # 1. MD22 buckyball-catcher
    bb_templates = {
        "TUCIP_0": "ablations/md22/atoms_only/buckyball-catcher_seed{s}/checkpoints/best.pt",
        "TUCIP_1": "md22/buckyball-catcher_seed{s}/checkpoints/best.pt",
        "TUCIP_2": "ablations/md22/two_valence/buckyball-catcher_seed{s}/checkpoints/best.pt",
    }
    for s in ([] if args.skip_buckyball else seeds):
        for name, tmpl in bb_templates.items():
            skey = f"seed{s}"
            results["buckyball_catcher_148at"].setdefault(name, {})
            if skey in results["buckyball_catcher_148at"][name]:
                continue
            ckpt = args.runs / tmpl.format(s=s)
            model, _ = load_md22_checkpoint(ckpt, device=device)
            res = run_velocity_verlet_nve(
                model, bb_r0, bb_z, device, n_steps=args.steps, dt_fs=args.dt_fs, temp_k=args.temp_k,
                guest_idx=guest_idx, host_idx=host_idx,
            )
            results["buckyball_catcher_148at"][name][skey] = res
            save()
            print(
                f"[NVE Buckyball | {name} | {skey}] drift={res['energy_drift_slope_mev_per_atom_ps']} meV/at/ps | "
                f"ratio={res['etot_to_ekin_fluctuation_ratio']} | "
                f"max|dE|={res['max_abs_etot_deviation_mev_per_atom']} | nonfinite={res['nonfinite_steps']}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    # 2. Chignolin
    chig_templates = {
        "TUCIP_0": "ablations/chignolin/atoms_only/chignolin_seed{s}/checkpoints/best.pt",
        "TUCIP_1": "chignolin/chignolin_seed{s}/checkpoints/best.pt",
        "TUCIP_2": "ablations/chignolin/two_valence/chignolin_seed{s}/checkpoints/best.pt",
    }
    for s in seeds:
        for name, tmpl in chig_templates.items():
            skey = f"seed{s}"
            results["chignolin_166at"].setdefault(name, {})
            if skey in results["chignolin_166at"][name]:
                continue
            ckpt = args.runs / tmpl.format(s=s)
            model, _ = load_md22_checkpoint(ckpt, device=device)
            res = run_velocity_verlet_nve(
                model, chig_r0, chig_z, device, n_steps=args.steps, dt_fs=args.dt_fs, temp_k=args.temp_k,
            )
            results["chignolin_166at"][name][skey] = res
            save()
            print(
                f"[NVE Chignolin | {name} | {skey}] drift={res['energy_drift_slope_mev_per_atom_ps']} meV/at/ps | "
                f"ratio={res['etot_to_ekin_fluctuation_ratio']} | "
                f"max|dE|={res['max_abs_etot_deviation_mev_per_atom']} | nonfinite={res['nonfinite_steps']}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    save()
    print(f"Saved NVE results for seeds {seeds} to {args.output}", flush=True)


if __name__ == "__main__":
    main()
