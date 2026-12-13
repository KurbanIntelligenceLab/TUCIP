#!/usr/bin/env python3
"""
benchmark_tuci_pareto.py: Contention-free single-structure and batched inference latency,
throughput (steps/day), and peak GPU memory profiler across the TUCI (ASGF v10) tunable
architecture family at ~5.0M participating trainable parameters.

Evaluates:
  - 2x2 Shape x Site-Count crossover:
      * spherical_k0      (--isotropic --k-bond-splats 0 --d-ffn 212, 4,995,643 params)
      * anisotropic_k0    (--k-bond-splats 0 --d-ffn 204,             4,993,267 params)
      * spherical_k1      (--isotropic --k-bond-splats 1 --d-ffn 209, 4,996,544 params)
      * anisotropic_k1    (default TUCI, --k-bond-splats 1 --d-ffn 201, 4,994,168 params)
  - Additional controlled variants:
      * pinned_k1         (--max-shift 0 --k-bond-splats 1 --d-ffn 201, 4,994,168 params)
      * anisotropic_k2    (--k-bond-splats 2 --d-ffn 198,             4,995,069 params)
      * no_long_range_k1  (--no-long-range --d-ffn 209,               4,994,749 params)
      * no_overlap_k1     (--no-overlap-features --d-ffn 204,         4,992,980 params)

The current runner uses three MD22 systems and Chignolin (42 to 370 atoms).
Also joins all completed held-out validation and test metrics from saved run records
to produce a unified accuracy-latency-memory Pareto table.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from tucip.model import TUCIP as ASGFForRMD17V10
from tucip.data.chignolin import DEFAULT_CHIGNOLIN_DATA_ROOT, load_chignolin_official_split
from tucip.common import get_output_dir
from tucip.data.md22 import DEFAULT_MD22_DATA_ROOT, load_md22_official_split

REPO_ROOT = Path(__file__).resolve().parents[2]

FAMILY_CONFIGS: list[dict] = [
    {
        "key": "spherical_k0",
        "label": "Spherical nuclear cloud only (k=0)",
        "ablation_dir": "isotropic_atoms_only",
        "kwargs": {"k_bond_splats": 0, "anisotropic": False, "d_ffn": 212},
    },
    {
        "key": "anisotropic_k0",
        "label": "Anisotropic nuclear cloud only (k=0)",
        "ablation_dir": "atoms_only",
        "kwargs": {"k_bond_splats": 0, "anisotropic": True, "d_ffn": 204},
    },
    {
        "key": "spherical_k1",
        "label": "Spherical clouds + 1 mobile site (k=1)",
        "ablation_dir": "isotropic",
        "kwargs": {"k_bond_splats": 1, "anisotropic": False, "d_ffn": 209},
    },
    {
        "key": "pinned_k1",
        "label": "Anisotropic clouds + 1 pinned site (k=1, max_shift=0)",
        "ablation_dir": "valence_on_nucleus",
        "kwargs": {"k_bond_splats": 1, "anisotropic": True, "max_shift": 0.0, "d_ffn": 201},
    },
    {
        "key": "anisotropic_k1",
        "label": "Default TUCI: anisotropic + 1 mobile site (k=1)",
        "ablation_dir": None,
        "kwargs": {"k_bond_splats": 1, "anisotropic": True, "d_ffn": 201},
    },
    {
        "key": "no_long_range_k1",
        "label": "Anisotropic + 1 mobile site, no long-range (k=1)",
        "ablation_dir": "no_long_range",
        "kwargs": {"k_bond_splats": 1, "anisotropic": True, "long_range": False, "d_ffn": 209},
    },
    {
        "key": "no_overlap_k1",
        "label": "Anisotropic + 1 mobile site, no overlap features (k=1)",
        "ablation_dir": "no_overlap",
        "kwargs": {"k_bond_splats": 1, "anisotropic": True, "overlap_features": False, "d_ffn": 204},
    },
    {
        "key": "anisotropic_k2",
        "label": "Anisotropic clouds + 2 mobile sites (k=2)",
        "ablation_dir": "two_valence",
        "kwargs": {"k_bond_splats": 2, "anisotropic": True, "d_ffn": 198},
    },
]


def resolve_md22_root() -> Path:
    default_root = DEFAULT_MD22_DATA_ROOT
    if (default_root / "buckyball-catcher" / "md22_buckyball-catcher.npz").exists():
        return default_root
    return get_output_dir("md22_cache")


def load_benchmark_structures() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    structures: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    md22_root = resolve_md22_root()

    ala_coords, ala_z, _, _, ala_split, _, _ = load_md22_official_split(
        data_root=md22_root,
        molecule="Ac-Ala3-NHMe",
        split_seed=123,
        split_protocol="md22_mace",
    )
    structures["Ac-Ala3-NHMe_42at"] = (ala_coords[ala_split.val_idx[0]], ala_z)

    bb_coords, bb_z, _, _, bb_split, _, _ = load_md22_official_split(
        data_root=md22_root,
        molecule="buckyball-catcher",
        split_seed=123,
        split_protocol="md22_mace",
    )
    structures["buckyball-catcher_148at"] = (bb_coords[bb_split.val_idx[0]], bb_z)

    chig_coords, chig_z, _, _, chig_split, _, _ = load_chignolin_official_split(
        data_root=DEFAULT_CHIGNOLIN_DATA_ROOT,
        split_seed=1,
    )
    structures["chignolin_166at"] = (chig_coords[chig_split.val_idx[0]], chig_z)

    dwnt_coords, dwnt_z, _, _, dwnt_split, _, _ = load_md22_official_split(
        data_root=md22_root,
        molecule="double-walled_nanotube",
        split_seed=123,
        split_protocol="md22_mace",
    )
    structures["double-walled_nanotube_370at"] = (dwnt_coords[dwnt_split.val_idx[0]], dwnt_z)
    return structures


def profile_single_and_batched(
    model: ASGFForRMD17V10,
    coords_np: np.ndarray,
    z_np: np.ndarray,
    device: torch.device,
    n_warmup: int = 25,
    n_iters: int = 120,
    batch_size: int = 8,
) -> dict:
    R1 = torch.as_tensor(coords_np, dtype=torch.float32, device=device).unsqueeze(0)
    Z1 = torch.as_tensor(z_np, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(n_warmup):
        e, f = model(R1, Z1, compute_forces=True)
        del e, f
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)
    base_alloc = torch.cuda.memory_allocated(device)

    times_ms = np.empty(n_iters, dtype=np.float64)
    for it in range(n_iters):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        e, f = model(R1, Z1, compute_forces=True)
        torch.cuda.synchronize(device)
        times_ms[it] = (time.perf_counter() - t0) * 1000.0
        del e, f

    peak_b1_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    act_b1_mib = max(0.0, (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024.0 * 1024.0))

    # Batched throughput (B = batch_size)
    RB = R1.repeat(batch_size, 1, 1).contiguous()
    ZB = Z1.repeat(batch_size, 1).contiguous()
    for _ in range(8):
        eb, fb = model(RB, ZB, compute_forces=True)
        del eb, fb
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    n_batch_iters = 30
    t_b0 = time.perf_counter()
    for _ in range(n_batch_iters):
        eb, fb = model(RB, ZB, compute_forces=True)
        del eb, fb
    torch.cuda.synchronize(device)
    batch_ms_per_struct = ((time.perf_counter() - t_b0) * 1000.0) / (n_batch_iters * batch_size)
    peak_batch_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    med_ms = float(np.median(times_ms))
    p25, p75 = float(np.percentile(times_ms, 25)), float(np.percentile(times_ms, 75))
    steps_per_sec = 1000.0 / med_ms
    ns_per_day_0p5fs = (steps_per_sec * 86400.0 * 0.5) / 1e6

    return {
        "n_atoms": int(len(z_np)),
        "n_splats": int(len(z_np) * (1 + model.k_bond)),
        "single_struct_median_ms": round(med_ms, 4),
        "single_struct_mean_ms": round(float(np.mean(times_ms)), 4),
        "single_struct_iqr_ms": round(p75 - p25, 4),
        "single_struct_p05_ms": round(float(np.percentile(times_ms, 5)), 4),
        "single_struct_p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "single_md_steps_per_sec": round(steps_per_sec, 2),
        "single_md_ns_per_day_at_0p5fs": round(ns_per_day_0p5fs, 3),
        "peak_allocated_b1_mib": round(peak_b1_mib, 2),
        "activation_overhead_b1_mib": round(act_b1_mib, 2),
        "batch_size_throughput": int(batch_size),
        "batched_ms_per_struct": round(batch_ms_per_struct, 4),
        "batched_structs_per_sec": round(1000.0 / batch_ms_per_struct, 2),
        "peak_allocated_batch_mib": round(peak_batch_mib, 2),
    }


def collect_completed_accuracy_records(system: str, base_root: Path, abl_root: Path, seeds: list[int]) -> dict:
    out: dict[str, dict] = {}
    for spec in FAMILY_CONFIGS:
        key = spec["key"]
        abl = spec["ablation_dir"]
        per_seed = {}
        for s in seeds:
            run_dir = (base_root / f"{system}_seed{s}") if abl is None else (abl_root / abl / f"{system}_seed{s}")
            pr_path = run_dir / "panel_results.json"
            tl_path = run_dir / "training_log.json"
            if not pr_path.exists():
                continue
            pr = json.loads(pr_path.read_text())
            aho = pr.get("all_held_out", {})
            tl = json.loads(tl_path.read_text()) if tl_path.exists() else {}
            per_seed[str(s)] = {
                "best_epoch": tl.get("best_epoch"),
                "val_energy_mae_mev": tl.get("best_val_energy_mae_mev"),
                "val_force_mae_mev_per_ang": tl.get("best_val_force_mae_mev"),
                "test_energy_mae_mev": aho.get("energy_mae_mev"),
                "test_force_mae_mev_per_ang": aho.get("force_mae_mev_per_ang"),
                "test_energy_rmse_mev": aho.get("energy_rmse_mev"),
                "test_force_rmse_mev_per_ang": aho.get("force_rmse_mev_per_ang"),
            }
        if per_seed:
            f_vals = [v["val_force_mae_mev_per_ang"] for v in per_seed.values() if v["val_force_mae_mev_per_ang"] is not None]
            f_tests = [v["test_force_mae_mev_per_ang"] for v in per_seed.values() if v["test_force_mae_mev_per_ang"] is not None]
            e_tests = [v["test_energy_mae_mev"] for v in per_seed.values() if v["test_energy_mae_mev"] is not None]
            out[key] = {
                "n_completed_seeds": len(per_seed),
                "seeds": sorted(int(k) for k in per_seed.keys()),
                "mean_val_force_mae_mev_per_ang": round(float(np.mean(f_vals)), 4) if f_vals else None,
                "mean_test_force_mae_mev_per_ang": round(float(np.mean(f_tests)), 4) if f_tests else None,
                "std_test_force_mae_mev_per_ang": round(float(np.std(f_tests, ddof=1)), 4) if len(f_tests) >= 2 else 0.0,
                "mean_test_energy_mae_mev": round(float(np.mean(e_tests)), 4) if e_tests else None,
                "std_test_energy_mae_mev": round(float(np.std(e_tests, ddof=1)), 4) if len(e_tests) >= 2 else 0.0,
                "per_seed": per_seed,
            }
    return out


def main():
    parser = argparse.ArgumentParser(description="Benchmark TUCI tunable family latency & memory Pareto frontier")
    parser.add_argument("--output", type=Path, default=get_output_dir("pareto_eval/tuci_pareto_latency_memory.json"))
    parser.add_argument("--n-iters", type=int, default=120)
    parser.add_argument(
        "--refresh-accuracy-only",
        action="store_true",
        help="Preserve contention-free GPU latency/VRAM measurements in --output and refresh completed accuracy records only.",
    )
    args = parser.parse_args()

    if args.refresh_accuracy_only:
        if not args.output.is_file():
            parser.error("--refresh-accuracy-only requires an existing --output file")
        prev_doc = json.loads(args.output.read_text())
        device_meta = prev_doc["device"]
        family_results = prev_doc["family_latency_and_memory"]
        print(f"Preserving contention-free latency/VRAM from {args.output} and refreshing completed accuracy records...", flush=True)
    else:
        torch.manual_seed(0)
        np.random.seed(0)
        assert torch.cuda.is_available(), "CUDA GPU required for latency/VRAM Pareto profiling"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(device)
        print(f"Profiling TUCI tunable family on {gpu_name} (allow_tf32=False, strict float32)...", flush=True)

        structures = load_benchmark_structures()
        family_results = []

        for spec in FAMILY_CONFIGS:
            torch.manual_seed(0)
            model = ASGFForRMD17V10(**spec["kwargs"], direct_forces=False, checkpoint_blocks=False).to(device)
            model.eval()
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            n_alloc = sum(p.numel() for p in model.parameters())
            pct_diff = (n_train - 4_994_168) / 4_994_168 * 100.0

            prof_by_sys: dict[str, dict] = {}
            for sname, (coords_np, z_np) in structures.items():
                if len(z_np) >= 300:
                    bs = 1
                elif len(z_np) >= 140:
                    bs = 2 if model.k_bond >= 2 else 4
                else:
                    bs = 16
                prof = profile_single_and_batched(model, coords_np, z_np, device=device, n_iters=args.n_iters, batch_size=bs)
                prof_by_sys[sname] = prof
                print(
                    f"  [{spec['key']:18s}] {sname:24s} | B=1: {prof['single_struct_median_ms']:6.2f} ms "
                    f"({prof['single_md_steps_per_sec']:6.1f} step/s, {prof['peak_allocated_b1_mib']:6.1f} MiB) | "
                    f"B={bs:2d}: {prof['batched_ms_per_struct']:5.2f} ms/struct",
                    flush=True,
                )

            family_results.append(
                {
                    "key": spec["key"],
                    "label": spec["label"],
                    "ablation_dir": spec["ablation_dir"],
                    "kwargs": spec["kwargs"],
                    "n_trainable_params": n_train,
                    "n_allocated_params": n_alloc,
                    "param_delta_vs_default_pct": round(pct_diff, 4),
                    "profiles": prof_by_sys,
                }
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        device_meta = {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "precision": "strict float32 (allow_tf32=False)",
            "n_timed_iters_single": args.n_iters,
        }

    accuracy_joined = {}
    matched_s01 = {}
    if args.refresh_accuracy_only:
        accuracy_joined.update(prev_doc.get("completed_accuracy_by_system", {}))
        matched_s01.update(prev_doc.get("matched_seeds_0_1_comparison", {}))
    found = False
    for system in ("Ac-Ala3-NHMe", "buckyball-catcher"):
        rows = collect_completed_accuracy_records(
            system, get_output_dir("md22"), get_output_dir("ablations/md22"), [0, 1, 2]
        )
        for key, row in rows.items():
            previous = accuracy_joined.setdefault(system, {}).get(key, {})
            if not set(previous.get("seeds", ())).issubset(row["seeds"]):
                parser.error(f"Missing previously measured seeds for {system}/{key}")
            accuracy_joined[system][key] = row
            found = True
    if args.refresh_accuracy_only and not found:
        parser.error("No completed accuracy records under TUCIP_OUTPUT_DIR")
    for sys_name in ("Ac-Ala3-NHMe",):
        if sys_name not in accuracy_joined:
            continue
        sys_acc = accuracy_joined[sys_name]
        s01_table = {}
        for key, rec in sys_acc.items():
            ps = rec["per_seed"]
            if "0" in ps and "1" in ps:
                s01_table[key] = {
                    "mean_s01_val_force_mae_mev_per_ang": round(
                        0.5 * (ps["0"]["val_force_mae_mev_per_ang"] + ps["1"]["val_force_mae_mev_per_ang"]), 4
                    )
                    if ps["0"]["val_force_mae_mev_per_ang"] is not None and ps["1"]["val_force_mae_mev_per_ang"] is not None
                    else None,
                    "mean_s01_test_force_mae_mev_per_ang": round(
                        0.5 * (ps["0"]["test_force_mae_mev_per_ang"] + ps["1"]["test_force_mae_mev_per_ang"]), 4
                    ),
                    "mean_s01_test_energy_mae_mev": round(
                        0.5 * (ps["0"]["test_energy_mae_mev"] + ps["1"]["test_energy_mae_mev"]), 4
                    ),
                }
        matched_s01[sys_name] = s01_table

    doc = {
        "device": device_meta,
        "family_latency_and_memory": family_results,
        "completed_accuracy_by_system": accuracy_joined,
        "matched_seeds_0_1_comparison": matched_s01,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2))
    print(f"\nSaved complete Pareto latency/VRAM/accuracy report -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
