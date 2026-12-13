#!/usr/bin/env python3
"""
benchmark_pareto_baselines.py: Contention-free same-hardware latency, peak GPU memory,
batched throughput, and held-out accuracy Pareto benchmark across molecular sizes
from 21 to 2,002 atoms on a single GPU (strict float32, allow_tf32=False).

Protocol (matching benchmark_tuci_pareto.py):
  - Single-structure latency & peak VRAM (B = 1):
      25 warm-up energy+force evaluations, followed by 120 timed evaluations with
      torch.cuda.synchronize() around every iteration and reset_peak_memory_stats().
  - Neighbor-graph construction is executed inside the timed forward+backward call
    on GPU for every model (positions + atomic_numbers -> energy + conservative forces).
  - Batched throughput:
      8 warm-up passes + 30 timed batched passes (B = 16 for N < 100, B = 4 for
      100 <= N < 300, B = 2 for 300 <= N < 1000, B = 1 for N >= 1000), isolated in
      its own OOM handler so single-structure records are always preserved.
  - Structures (8 real conformations spanning 21 to 2,002 atoms, H/C/N/O/S):
      1. aspirin_21at                  (21 atoms, rMD17 official val_idx[0])
      2. Ac-Ala3-NHMe_42at             (42 atoms, MD22 official val_idx[0])
      3. buckyball-catcher_148at       (148 atoms, MD22 official val_idx[0])
      4. chignolin_166at               (166 atoms, Chignolin REMD DFT val_idx[0])
      5. double-walled_nanotube_370at  (370 atoms, MD22 official val_idx[0])
      6. crambin_637at                 (637 atoms, PDB 1EJG 0.54 A crystal all-atom)
      7. ubiquitin_1231at              (1,231 atoms, PDB 1D3Z NMR Model 1 all-atom)
      8. solvated_chignolin_2002at     (2,002 atoms, AI2BMD Chignolin + 609 H2O shell)

Supports modular execution via `--group {tuci,mlip,esen,finalize}` so isolated virtual
environments can populate one unified JSON artifact without dependency conflicts.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import time
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STRUCTURES_XYZ = REPO_ROOT / "results" / "pareto" / "benchmark_structures_8sys.xyz"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "outputs" / "pareto_eval" / "pareto_speed_memory_accuracy.json"

SYM2Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}


def load_8_structures(xyz_path: Path = DEFAULT_STRUCTURES_XYZ) -> list[dict]:
    """Loads the 8 validated benchmark structures from multi-frame XYZ."""
    if not xyz_path.exists():
        raise FileNotFoundError(f"Missing 8-structure benchmark file: {xyz_path}")
    structures: list[dict] = []
    with open(xyz_path, "r", encoding="utf-8") as f:
        while True:
            hdr = f.readline()
            if not hdr:
                break
            n_atoms = int(hdr.strip())
            comment = f.readline().strip()
            name = comment.split("name=")[1].split()[0]
            min_d = float(comment.split("min_dist_ang=")[1].split()[0])
            max_s = float(comment.split("max_span_ang=")[1].split()[0])
            src = comment.split('source="')[1].rstrip('"') if 'source="' in comment else ""
            coords = np.empty((n_atoms, 3), dtype=np.float32)
            zs = np.empty(n_atoms, dtype=np.int64)
            elems_seen: set[str] = set()
            for i in range(n_atoms):
                parts = f.readline().split()
                sym = parts[0]
                elems_seen.add(sym)
                zs[i] = SYM2Z[sym]
                coords[i, 0] = float(parts[1])
                coords[i, 1] = float(parts[2])
                coords[i, 2] = float(parts[3])
            structures.append(
                {
                    "key": name,
                    "n_atoms": n_atoms,
                    "elements": sorted(elems_seen),
                    "min_dist_ang": min_d,
                    "max_span_ang": max_s,
                    "source": src,
                    "coords": coords,
                    "z": zs,
                }
            )
    return structures


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg) or ("cublas_status_alloc_failed" in msg)


def default_batch_size(n_atoms: int) -> int:
    if n_atoms < 100:
        return 16
    if n_atoms < 300:
        return 4
    if n_atoms < 1000:
        return 2
    return 1


def profile_callable_on_structure(
    run_ef: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    coords_np: np.ndarray,
    z_np: np.ndarray,
    device: torch.device,
    forces_from_grad: bool,
    k_bond_splats: int | None = None,
    n_warmup: int = 25,
    n_iters: int = 120,
    n_batch_warmup: int = 8,
    n_batch_iters: int = 30,
    save_raw_times: bool = False,
) -> dict:
    """Profiles B=1 latency & peak VRAM (25 warmup + 120 timed) plus batched throughput."""
    n_atoms = int(len(z_np))
    n_splats = int(n_atoms * (1 + k_bond_splats)) if k_bond_splats is not None else None
    bs = default_batch_size(n_atoms)

    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    try:
        R1 = torch.as_tensor(coords_np, dtype=torch.float32, device=device).unsqueeze(0).contiguous()
        Z1 = torch.as_tensor(z_np, dtype=torch.long, device=device).unsqueeze(0).contiguous()

        for _ in range(n_warmup):
            e, f = run_ef(R1, Z1)
            del e, f
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)

        times_ms = np.empty(n_iters, dtype=np.float64)
        for it in range(n_iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            e, f = run_ef(R1, Z1)
            torch.cuda.synchronize(device)
            times_ms[it] = (time.perf_counter() - t0) * 1000.0
            del e, f

        peak_b1_bytes = torch.cuda.max_memory_allocated(device)
        peak_b1_mib = peak_b1_bytes / (1024.0 * 1024.0)
        peak_b1_gib = peak_b1_bytes / (1024.0 ** 3)
        act_b1_mib = max(0.0, (peak_b1_bytes - base_alloc) / (1024.0 * 1024.0))

        med_ms = float(np.median(times_ms))
        p25, p75 = float(np.percentile(times_ms, 25)), float(np.percentile(times_ms, 75))
        steps_per_sec = 1000.0 / med_ms
        ns_per_day_0p5fs = (steps_per_sec * 86400.0 * 0.5) / 1e6
        ns_per_day_1p0fs = (steps_per_sec * 86400.0 * 1.0) / 1e6

        rec: dict = {
            "status": "ok",
            "n_atoms": n_atoms,
            "n_splats": n_splats,
            "forces_from_energy_gradient": bool(forces_from_grad),
            "single_struct_median_ms": round(med_ms, 4),
            "single_struct_mean_ms": round(float(np.mean(times_ms)), 4),
            "single_struct_iqr_ms": round(p75 - p25, 4),
            "single_struct_p05_ms": round(float(np.percentile(times_ms, 5)), 4),
            "single_struct_p95_ms": round(float(np.percentile(times_ms, 95)), 4),
            "single_md_steps_per_sec": round(steps_per_sec, 2),
            "single_md_ns_per_day_at_0p5fs": round(ns_per_day_0p5fs, 3),
            "single_md_ns_per_day_at_1fs": round(ns_per_day_1p0fs, 3),
            "peak_allocated_b1_mib": round(peak_b1_mib, 2),
            "peak_allocated_b1_gib": round(peak_b1_gib, 4),
            "activation_overhead_b1_mib": round(act_b1_mib, 2),
            "batch_size_throughput": int(bs),
        }
        if save_raw_times:
            rec["raw_times_ms"] = [round(float(t), 6) for t in times_ms]
    except Exception as exc:
        if is_oom_error(exc):
            exc.__traceback__ = None
            gc.collect()
            torch.cuda.empty_cache()
            return {
                "status": "oom",
                "n_atoms": n_atoms,
                "n_splats": n_splats,
                "forces_from_energy_gradient": bool(forces_from_grad),
                "single_struct_median_ms": None,
                "peak_allocated_b1_mib": None,
                "peak_allocated_b1_gib": None,
                "batch_size_throughput": int(bs),
                "batched_ms_per_struct": None,
                "batched_structs_per_sec": None,
                "peak_allocated_batch_mib": None,
                "oom_stage": "single_b1",
            }
        raise

    # Batched throughput measurement (isolated OOM handler so B=1 result is never lost)
    if bs == 1:
        rec["batched_ms_per_struct"] = rec["single_struct_median_ms"]
        rec["batched_structs_per_sec"] = rec["single_md_steps_per_sec"]
        rec["peak_allocated_batch_mib"] = rec["peak_allocated_b1_mib"]
        rec["batch_status"] = "ok_b1"
    else:
        try:
            RB = R1.repeat(bs, 1, 1).contiguous()
            ZB = Z1.repeat(bs, 1).contiguous()
            for _ in range(n_batch_warmup):
                eb, fb = run_ef(RB, ZB)
                del eb, fb
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            t_b0 = time.perf_counter()
            for _ in range(n_batch_iters):
                eb, fb = run_ef(RB, ZB)
                del eb, fb
            torch.cuda.synchronize(device)
            batch_ms_per_struct = ((time.perf_counter() - t_b0) * 1000.0) / (n_batch_iters * bs)
            peak_batch_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            rec["batched_ms_per_struct"] = round(batch_ms_per_struct, 4)
            rec["batched_structs_per_sec"] = round(1000.0 / batch_ms_per_struct, 2)
            rec["peak_allocated_batch_mib"] = round(peak_batch_mib, 2)
            rec["batch_status"] = "ok"
            del RB, ZB
        except Exception as exc:
            if is_oom_error(exc):
                rec["batched_ms_per_struct"] = None
                rec["batched_structs_per_sec"] = None
                rec["peak_allocated_batch_mib"] = None
                rec["batch_status"] = f"oom_b{bs}"
            else:
                raise

    del R1, Z1
    gc.collect()
    torch.cuda.empty_cache()
    return rec


# =============================================================================
# Published / Measured Accuracy Reference Tables
# =============================================================================

MD22_SYSTEMS_ORDER = (
    "Ac-Ala3-NHMe",
    "DHA",
    "AT-AT",
    "Stachyose",
    "AT-AT-CG-CG",
    "Buckyball-catcher",
    "Nanotube",
)


def _md22_entry(pairs: list[tuple[float, float]]) -> dict:
    per_sys = {
        s: {"energy_mae_mev": e, "force_mae_mev_per_ang": f}
        for s, (e, f) in zip(MD22_SYSTEMS_ORDER, pairs)
    }
    e_all = [p[0] for p in pairs]
    f_all = [p[1] for p in pairs]
    return {
        "mean_7sys_energy_mae_mev": round(float(np.mean(e_all)), 4),
        "mean_7sys_force_mae_mev_per_ang": round(float(np.mean(f_all)), 4),
        "per_system": per_sys,
    }


PUBLISHED_ACCURACY: dict[str, dict] = {
    "tuci_k0": {
        "rmd17_aspirin": {"energy_mae_mev": 1.44, "force_mae_mev_per_ang": 5.00},
        "md22_partial": {
            "Ac-Ala3-NHMe": {"energy_mae_mev": 2.06, "force_mae_mev_per_ang": 2.12},
            "Buckyball-catcher": {"energy_mae_mev": 10.69, "force_mae_mev_per_ang": 2.26},
        },
    },
    "tuci_k1": {
        "rmd17_aspirin": {"energy_mae_mev": 1.65, "force_mae_mev_per_ang": 5.74},
        "md22": _md22_entry(
            [(2.02, 2.15), (2.71, 1.85), (1.95, 1.96), (2.95, 2.15), (2.87, 2.16), (10.61, 2.55), (23.88, 8.04)]
        ),
        "chignolin": {"energy_mae_mev": 10.34, "force_mae_mev_per_ang": 5.13},
        "qm7x": {
            "known": {"energy_mae_mev": 3.40, "force_mae_mev_per_ang": 3.40},
            "unseen": {"energy_mae_mev": 3.91, "force_mae_mev_per_ang": 4.38},
        },
        "spice_mace_off": {
            "ep16_macro7": {"energy_mae_mev_per_atom": 0.127, "force_mae_mev_per_ang": 3.67},
            "ep16_weighted": {"energy_mae_mev_per_atom": 0.174, "force_mae_mev_per_ang": 5.30},
            "ep32_macro7": {"energy_mae_mev_per_atom": 0.105, "force_mae_mev_per_ang": 3.16},
            "ep32_weighted": {"energy_mae_mev_per_atom": 0.142, "force_mae_mev_per_ang": 4.66},
            "ep48_macro7": {"energy_mae_mev_per_atom": 0.093, "force_mae_mev_per_ang": 2.89},
            "ep48_weighted": {"energy_mae_mev_per_atom": 0.128, "force_mae_mev_per_ang": 4.35},
            "ep64_macro7": {"energy_mae_mev_per_atom": 0.086, "force_mae_mev_per_ang": 2.79},
            "ep64_weighted": {"energy_mae_mev_per_atom": 0.120, "force_mae_mev_per_ang": 4.21},
        },
    },
    "tuci_k2": {
        "rmd17_aspirin": {"energy_mae_mev": 1.95, "force_mae_mev_per_ang": 6.61},
        "md22_partial": {
            "Ac-Ala3-NHMe": {"energy_mae_mev": 2.05, "force_mae_mev_per_ang": 2.28},
            "Buckyball-catcher": {"energy_mae_mev": 13.77, "force_mae_mev_per_ang": 9.38},
        },
    },
    "mace_md22": {
        "md22": _md22_entry(
            [(2.69, 3.80), (5.68, 2.80), (4.73, 4.30), (5.38, 3.80), (6.85, 5.00), (20.86, 3.70), (71.77, 12.00)]
        ),
    },
    "equiformer": {
        "md22": _md22_entry(
            [(3.59, 3.49), (7.75, 2.19), (5.68, 4.16), (6.09, 2.75), (6.55, 5.43), (17.25, 4.83), (51.80, 11.91)]
        ),
        "chignolin": {"energy_mae_mev": 47.56, "force_mae_mev_per_ang": 9.20},
    },
    "visnet_md22": {
        "md22": _md22_entry(
            [(3.45, 4.21), (6.62, 2.90), (7.32, 4.64), (5.56, 3.77), (8.65, 6.78), (19.17, 5.79), (44.83, 17.17)]
        ),
    },
    "visnet_chignolin": {
        "chignolin": {"energy_mae_mev": 105.61, "force_mae_mev_per_ang": 16.12},
    },
    "gotennet_s": {
        "md22": _md22_entry(
            [(2.55, 3.12), (2.78, 2.15), (2.78, 2.74), (3.26, 2.22), (4.18, 3.57), (14.88, 3.63), (43.33, 10.68)]
        ),
    },
    "gotennet_b": {
        "md22": _md22_entry(
            [(2.19, 2.46), (2.49, 1.83), (2.36, 2.07), (2.92, 1.85), (4.00, 3.23), (13.15, 3.42), (28.80, 8.19)]
        ),
    },
    "torchmd_net": {
        "md22": _md22_entry(
            [(4.86, 8.15), (5.23, 5.24), (4.86, 8.83), (6.04, 8.33), (8.99, 14.13), (22.50, 14.39), (63.88, 43.50)]
        ),
        "chignolin": {"energy_mae_mev": 109.70, "force_mae_mev_per_ang": 28.27},
    },
    "painn": {
        "chignolin": {"energy_mae_mev": 106.20, "force_mae_mev_per_ang": 29.60},
        "qm7x": {
            "known": {"energy_mae_mev": 15.69, "force_mae_mev_per_ang": 20.30},
            "unseen": {"energy_mae_mev": 17.59, "force_mae_mev_per_ang": 24.16},
        },
    },
    "mace_off23_s": {
        "spice_mace_off": {
            "macro7": {"energy_mae_mev_per_atom": 1.224, "force_mae_mev_per_ang": 29.03},
            "weighted": {"energy_mae_mev_per_atom": 1.272, "force_mae_mev_per_ang": 32.43},
        },
    },
    "mace_off23_m": {
        "spice_mace_off": {
            "macro7": {"energy_mae_mev_per_atom": 0.757, "force_mae_mev_per_ang": 16.48},
            "weighted": {"energy_mae_mev_per_atom": 0.805, "force_mae_mev_per_ang": 18.63},
        },
    },
    "mace_off23_l": {
        "spice_mace_off": {
            "macro7": {"energy_mae_mev_per_atom": 0.670, "force_mae_mev_per_ang": 12.58},
            "weighted": {"energy_mae_mev_per_atom": 0.770, "force_mae_mev_per_ang": 13.39},
        },
    },
    "maceles_off": {
        "spice_mace_off": {
            "macro7": {"energy_mae_mev_per_atom": 0.644, "force_mae_mev_per_ang": 13.55},
            "weighted": {"energy_mae_mev_per_atom": 0.637, "force_mae_mev_per_ang": 15.58},
        },
    },
    "esen_3p2m": {
        "spice_mace_off": {
            "macro7": {"energy_mae_mev_per_atom": 0.199, "force_mae_mev_per_ang": 4.16},
            "weighted": {"energy_mae_mev_per_atom": 0.211, "force_mae_mev_per_ang": 5.49},
        },
    },
    "esen_6p5m": {
        "spice_mace_off": {
            "macro7": {"energy_mae_mev_per_atom": 0.146, "force_mae_mev_per_ang": 2.79},
            "weighted": {"energy_mae_mev_per_atom": 0.148, "force_mae_mev_per_ang": 3.81},
        },
    },
}


def load_or_init_report(out_path: Path, structures: list[dict], device: torch.device, n_warmup: int, n_iters: int) -> dict:
    if out_path.exists():
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        doc["last_updated_cst"] = datetime.now(ZoneInfo("America/Chicago")).isoformat()
        return doc
    props = torch.cuda.get_device_properties(device)
    return {
        "created_at_cst": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "last_updated_cst": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        "device": {
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_total_vram_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "precision": "strict float32 (allow_tf32=False, eager PyTorch)",
        },
        "protocol": {
            "n_warmup_single": n_warmup,
            "n_timed_iters_single": n_iters,
            "n_warmup_batch": 8,
            "n_timed_iters_batch": 30,
            "neighbor_graph": "constructed on-the-fly on GPU inside every timed forward+backward evaluation",
            "forces_mode": "conservative energy gradient F = -dE/dR (create_graph=False in eval)",
        },
        "structures": [
            {
                "key": s["key"],
                "n_atoms": s["n_atoms"],
                "elements": s["elements"],
                "min_dist_ang": s["min_dist_ang"],
                "max_span_ang": s["max_span_ang"],
                "source": s["source"],
            }
            for s in structures
        ],
        "models": {},
    }


def save_report_atomic(doc: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc["last_updated_cst"] = datetime.now(ZoneInfo("America/Chicago")).isoformat()
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)


def run_model_sweep(
    key: str,
    label: str,
    family: str,
    benchmarks: list[str],
    cutoff_ang: float,
    arch_cfg: dict,
    n_trainable: int,
    n_allocated: int,
    forces_from_grad: bool,
    k_bond_splats: int | None,
    run_ef: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    structures: list[dict],
    device: torch.device,
    doc: dict,
    out_path: Path,
    n_warmup: int,
    n_iters: int,
    save_raw_times: bool = False,
) -> None:
    print(
        f"\n=== [{key}] {label} | trainable={n_trainable:,} (alloc={n_allocated:,}) | F=-dE/dR={forces_from_grad} ===",
        flush=True,
    )
    profiles: dict[str, dict] = {}
    for s in structures:
        sname = s["key"]
        prof = profile_callable_on_structure(
            run_ef=run_ef,
            coords_np=s["coords"],
            z_np=s["z"],
            device=device,
            forces_from_grad=forces_from_grad,
            k_bond_splats=k_bond_splats,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        profiles[sname] = prof
        if prof["status"] == "ok":
            b_str = (
                f"{prof['batched_ms_per_struct']:6.2f} ms/struct"
                if prof["batched_ms_per_struct"] is not None
                else str(prof.get("batch_status", "oom"))
            )
            print(
                f"  {sname:30s} (N={s['n_atoms']:4d}) | B=1: {prof['single_struct_median_ms']:7.2f} ms "
                f"(IQR {prof['single_struct_iqr_ms']:5.2f}) | VRAM: {prof['peak_allocated_b1_mib']:8.1f} MiB "
                f"({prof['peak_allocated_b1_gib']:5.2f} GiB) | B={prof['batch_size_throughput']:2d}: {b_str}",
                flush=True,
            )
        else:
            print(f"  {sname:30s} (N={s['n_atoms']:4d}) | B=1: OOM (>32 GiB)", flush=True)

    doc["models"][key] = {
        "key": key,
        "label": label,
        "family": family,
        "benchmarks": benchmarks,
        "k_bond_splats": k_bond_splats,
        "cutoff_ang": cutoff_ang,
        "forces_from_energy_gradient": bool(forces_from_grad),
        "n_trainable_params": int(n_trainable),
        "n_allocated_params": int(n_allocated),
        "torch_version": torch.__version__,
        "architecture_config": arch_cfg,
        "accuracy": PUBLISHED_ACCURACY.get(key, {}),
        "profiles": profiles,
    }
    save_report_atomic(doc, out_path)


# =============================================================================
# Group Runners
# =============================================================================

def run_group_tuci(
    structures: list[dict],
    device: torch.device,
    doc: dict,
    out_path: Path,
    n_warmup: int,
    n_iters: int,
    only_keys: set[str] | None,
    save_raw_times: bool = False,
) -> None:
    from tucip.model import TUCIP as ASGFForRMD17V10

    doc.get("models", {}).pop("tuci_k3", None)
    tuci_specs = [
        ("tuci_k0", "TUCI (k=0, nuclear clouds only)", 0, 204, ["rMD17", "MD22"]),
        ("tuci_k1", "TUCI (k=1, default 1 mobile valence cloud)", 1, 201, ["rMD17", "MD22", "Chignolin", "QM7-X", "SPICE-MACE-OFF"]),
        ("tuci_k2", "TUCI (k=2, 2 mobile valence clouds)", 2, 198, ["rMD17", "MD22"]),
    ]
    for key, label, k_val, d_ffn, bms in tuci_specs:
        if only_keys and key not in only_keys:
            continue
        torch.manual_seed(0)
        model = ASGFForRMD17V10(
            k_bond_splats=k_val,
            anisotropic=True,
            d_ffn=d_ffn,
            direct_forces=False,
            checkpoint_blocks=False,
        ).to(device)
        model.eval()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in model.parameters())

        def _run_tuci(R: torch.Tensor, Z: torch.Tensor, _m=model):
            return _m(R, Z, compute_forces=True)

        run_model_sweep(
            key=key,
            label=label,
            family="TUCI",
            benchmarks=bms,
            cutoff_ang=5.5,
            arch_cfg={
                "num_layers": 6,
                "hidden_dim": 196,
                "num_vec_channels": 72,
                "num_quad_channels": 32,
                "d_bond_vec": 16,
                "d_ffn": d_ffn,
                "k_bond_splats": k_val,
                "anisotropic": True,
                "long_range": "all-pairs erf-Coulomb + BJ dispersion",
                "citation": "This work (ASGF v10 / TUCI)",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=k_val,
            run_ef=_run_tuci,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_group_mlip(
    structures: list[dict],
    device: torch.device,
    doc: dict,
    out_path: Path,
    n_warmup: int,
    n_iters: int,
    equiformer_dir: Path | None,
    only_keys: set[str] | None,
    maceles_checkpoint: Path | None = None,
    save_raw_times: bool = False,
) -> None:
    import sys
    if equiformer_dir is not None and str(equiformer_dir) not in sys.path:
        sys.path.insert(0, str(equiformer_dir))

    from e3nn import o3
    from mace import modules as mace_modules
    from mace.calculators import MACECalculator, mace_off
    from torch_cluster import radius_graph
    from torch_geometric.data import Data as PyGData
    from torch_geometric.nn.models import ViSNet

    def _profile_mace_module(key: str, label: str, m_raw: torch.nn.Module, bms: list[str], arch_cfg: dict) -> None:
        if only_keys and key not in only_keys:
            return
        m_raw = m_raw.to(device).eval()
        n_train = sum(p.numel() for p in m_raw.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in m_raw.parameters())
        z_table = [int(z) for z in m_raw.atomic_numbers.detach().cpu().tolist()]
        z_lut = torch.zeros(120, dtype=torch.long, device=device)
        for idx, zv in enumerate(z_table):
            z_lut[zv] = idx
        n_cls = len(z_table)
        r_cut = float(m_raw.r_max.item())

        def _run_mace(R: torch.Tensor, Z: torch.Tensor):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3)
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            ptr = torch.arange(0, (B + 1) * N, N, device=device, dtype=torch.long)
            ei = radius_graph(pos, r=r_cut, batch=batch_v, max_num_neighbors=1000)
            node_attrs = torch.nn.functional.one_hot(z_lut[zf], num_classes=n_cls).to(pos.dtype)
            z_sh = torch.zeros((ei.size(1), 3), dtype=pos.dtype, device=device)
            cell = torch.zeros((3 * B, 3), dtype=pos.dtype, device=device)
            pbc = torch.zeros((B, 3), dtype=torch.bool, device=device)
            out = m_raw(
                {
                    "positions": pos,
                    "node_attrs": node_attrs,
                    "edge_index": ei,
                    "shifts": z_sh,
                    "unit_shifts": z_sh,
                    "cell": cell,
                    "pbc": pbc,
                    "batch": batch_v,
                    "ptr": ptr,
                },
                compute_force=True,
                training=False,
            )
            return out["energy"], out["forces"]

        run_model_sweep(
            key=key,
            label=label,
            family="MACE",
            benchmarks=bms,
            cutoff_ang=r_cut,
            arch_cfg=arch_cfg,
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_mace,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )

    # 1. MACE (MD22 architecture: Kovacs et al. JCP 2023)
    if not only_keys or "mace_md22" in only_keys:
        torch.manual_seed(0)
        m_md22 = mace_modules.ScaleShiftMACE(
            r_max=5.0,
            num_bessel=8,
            num_polynomial_cutoff=5,
            max_ell=3,
            interaction_cls=mace_modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
            interaction_cls_first=mace_modules.interaction_classes["RealAgnosticInteractionBlock"],
            num_interactions=2,
            num_elements=5,
            hidden_irreps=o3.Irreps("256x0e + 256x1o + 256x2e"),
            MLP_irreps=o3.Irreps("16x0e"),
            atomic_energies=torch.zeros(5),
            avg_num_neighbors=22.0,
            atomic_numbers=[1, 6, 7, 8, 16],
            correlation=3,
            gate=torch.nn.functional.silu,
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
        )
        _profile_mace_module(
            key="mace_md22",
            label="MACE (MD22: 2L, 256ch, L=2, corr=3)",
            m_raw=m_md22,
            bms=["MD22"],
            arch_cfg={
                "num_interactions": 2,
                "hidden_irreps": "256x0e + 256x1o + 256x2e",
                "correlation": 3,
                "max_ell": 3,
                "r_max": 5.0,
                "package": "mace-torch==0.3.16 (eager e3nn)",
                "citation": "Kovacs et al., J. Chem. Phys. 159, 044118 (2023)",
            },
        )
        del m_md22
        gc.collect()
        torch.cuda.empty_cache()

    # 2. MACE-OFF23 (S, M, L official SPICE checkpoints: Kovacs et al. JACS 2025)
    for sz, key, rep_budget in [
        ("small", "mace_off23_s", "~1M reported"),
        ("medium", "mace_off23_m", "~3M reported"),
        ("large", "mace_off23_l", "4.7M reported"),
    ]:
        if only_keys and key not in only_keys:
            continue
        calc = mace_off(model=sz, default_dtype="float32", device=str(device))
        m_off = calc.models[0]
        for p in m_off.parameters():
            p.requires_grad_(True)
        _profile_mace_module(
            key=key,
            label=f"MACE-OFF23({sz[0].upper()}) ({rep_budget})",
            m_raw=m_off,
            bms=["SPICE-MACE-OFF"],
            arch_cfg={
                "variant": f"MACE-OFF23_{sz}",
                "r_max": float(m_off.r_max.item()),
                "reported_table_size": rep_budget,
                "package": "mace-torch==0.3.16 official mace_off checkpoint",
                "citation": "Kovacs et al., JACS 147, 17598 (2025)",
            },
        )
        del m_off, calc
        gc.collect()
        torch.cuda.empty_cache()

    # 2b. MACELES-OFF (official SPICE + LES checkpoint: Kim et al. JCTC 2025)
    if (not only_keys or "maceles_off" in only_keys) and maceles_checkpoint is not None:
        calc_les = MACECalculator(model_paths=str(maceles_checkpoint), default_dtype="float32", device=str(device))
        m_les = calc_les.models[0]
        for p in m_les.parameters():
            p.requires_grad_(True)
        _profile_mace_module(
            key="maceles_off",
            label="MACELES-OFF (1.9M, r=4.5A + LES)",
            m_raw=m_les,
            bms=["SPICE-MACE-OFF", "S66x8", "3B-69"],
            arch_cfg={
                "variant": "MACELES-OFF_small_converted",
                "r_max": float(m_les.r_max.item()),
                "les_ewald": "Ewald(dl=2.0, sigma=1.0, real-space erf(r/(sqrt(2)*sigma))/r on non-periodic molecules)",
                "package": "mace-torch==0.3.16 + ChengUCB/les",
                "citation": "Kim et al., J. Chem. Theory Comput. 21, 12709 (2025)",
            },
        )
        del m_les, calc_les
        gc.collect()
        torch.cuda.empty_cache()

    # 3. ViSNet (MD22 9L-256-L2 & Chignolin 6L-128-L1)
    for key, label, kw, bms, cit in [
        (
            "visnet_md22",
            "ViSNet (MD22: 9L, d=256, L=2)",
            dict(lmax=2, hidden_channels=256, num_layers=9, num_rbf=32, cutoff=5.0, max_num_neighbors=1000),
            ["MD22"],
            "Wang et al., Nat. Commun. 15, 313 (2024) [ViSNet-MD22.yml]",
        ),
        (
            "visnet_chignolin",
            "ViSNet (Chignolin: 6L, d=128, L=1)",
            dict(lmax=1, hidden_channels=128, num_layers=6, num_rbf=32, cutoff=5.0, max_num_neighbors=1000),
            ["Chignolin"],
            "Wang et al., Nat. Commun. 2024 / Li et al., ICLR 2024 [ViSNet-Chignolin.yml]",
        ),
    ]:
        if only_keys and key not in only_keys:
            continue
        torch.manual_seed(0)
        vm = ViSNet(**kw).to(device).eval()
        n_train = sum(p.numel() for p in vm.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in vm.parameters())

        def _run_visnet(R: torch.Tensor, Z: torch.Tensor, _vm=vm):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach().requires_grad_(True)
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            e, _ = _vm(zf, pos, batch=batch_v)
            f = -torch.autograd.grad(e.sum(), pos, create_graph=False)[0]
            return e, f

        run_model_sweep(
            key=key,
            label=label,
            family="ViSNet",
            benchmarks=bms,
            cutoff_ang=5.0,
            arch_cfg={**kw, "package": "torch_geometric.nn.models.ViSNet", "citation": cit},
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_visnet,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del vm
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Equiformer (Liao & Smidt, ICLR 2023)
    if (not only_keys or "equiformer" in only_keys) and equiformer_dir is not None:
        from nets.graph_attention_transformer_md17 import graph_attention_transformer_nonlinear_exp_l2_md17

        torch.manual_seed(0)
        eqf = graph_attention_transformer_nonlinear_exp_l2_md17(
            irreps_in="64x0e", radius=5.0, num_basis=32
        ).to(device=device, dtype=torch.float32).eval()
        n_train = sum(p.numel() for p in eqf.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in eqf.parameters())

        def _run_eqf(R: torch.Tensor, Z: torch.Tensor, _eqf=eqf):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach()
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            return _eqf(zf, pos, batch_v)

        run_model_sweep(
            key="equiformer",
            label="Equiformer (6L, 128x0e+64x1e+32x2e)",
            family="Equiformer",
            benchmarks=["MD22", "Chignolin"],
            cutoff_ang=5.0,
            arch_cfg={
                "num_layers": 6,
                "irreps_node_embedding": "128x0e+64x1e+32x2e",
                "irreps_mlp_mid": "384x0e+192x1e+96x2e",
                "num_heads": 4,
                "basis_type": "exp",
                "num_basis": 32,
                "max_radius": 5.0,
                "package": "atomicarchitects/equiformer (create_graph=self.training)",
                "citation": "Liao & Smidt, ICLR 2023; Li et al., ICLR 2024",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_eqf,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del eqf
        gc.collect()
        torch.cuda.empty_cache()

    # 5. GotenNet-S & GotenNet-B (Aykent & Xia, ICLR 2025)
    for key, label, nl, nb in [
        ("gotennet_s", "GotenNet-S (4L, d=128, L=2)", 4, 128),
        ("gotennet_b", "GotenNet-B (6L, d=256, L=2)", 6, 256),
    ]:
        if only_keys and key not in only_keys:
            continue
        from gotennet.models.components.layers import CosineCutoff
        from gotennet.models.components.outputs import Atomwise
        from gotennet.models.representation.gotennet import GotenNetWrapper

        torch.manual_seed(0)
        grep_m = GotenNetWrapper(
            n_atom_basis=nb,
            n_interactions=nl,
            n_rbf=32,
            cutoff_fn=CosineCutoff(5.0),
            radial_basis="expnorm",
            activation="swish",
            max_z=100,
            num_heads=8,
            attn_dropout=0.0,
            edge_updates=True,
            lmax=2,
            aggr="add",
            scale_edge=False,
            sep_htr=True,
            sep_dir=True,
            sep_tensor=True,
            max_num_neighbors=1000,
        ).to(device=device, dtype=torch.float32).eval()
        ghead_m = Atomwise(
            n_in=nb, n_hidden=nb, property="energy", derivative="forces", create_graph=False
        ).to(device=device, dtype=torch.float32).eval()
        n_train = sum(p.numel() for p in grep_m.parameters() if p.requires_grad) + sum(
            p.numel() for p in ghead_m.parameters() if p.requires_grad
        )
        n_alloc = sum(p.numel() for p in grep_m.parameters()) + sum(p.numel() for p in ghead_m.parameters())

        def _run_goten(R: torch.Tensor, Z: torch.Tensor, _rep=grep_m, _hd=ghead_m):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach().requires_grad_(True)
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            data = PyGData(z=zf, pos=pos, batch=batch_v)
            h, X = _rep(data)
            data["representation"] = h
            data["vector_representation"] = X
            out = _hd(data)
            return out["energy"], out["forces"]

        run_model_sweep(
            key=key,
            label=label,
            family="GotenNet",
            benchmarks=["MD22"],
            cutoff_ang=5.0,
            arch_cfg={
                "n_interactions": nl,
                "n_atom_basis": nb,
                "lmax": 2,
                "num_heads": 8,
                "n_rbf": 32,
                "cutoff": 5.0,
                "package": "gotennet==1.1.2",
                "citation": "Aykent & Xia, ICLR 2025",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_goten,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del grep_m, ghead_m
        gc.collect()
        torch.cuda.empty_cache()

    # 6. TorchMD-Net (Equivariant Transformer, ICLR 2022)
    if not only_keys or "torchmd_net" in only_keys:
        from torchmdnet.models.model import create_model

        torch.manual_seed(0)
        et = create_model(
            {
                "model": "equivariant-transformer",
                "output_model": "Scalar",
                "prior_model": None,
                "embedding_dimension": 128,
                "num_layers": 6,
                "num_rbf": 32,
                "rbf_type": "expnorm",
                "trainable_rbf": False,
                "activation": "silu",
                "attn_activation": "silu",
                "neighbor_embedding": True,
                "num_heads": 8,
                "distance_influence": "both",
                "cutoff_lower": 0.0,
                "cutoff_upper": 5.0,
                "max_z": 100,
                "max_num_neighbors": 1000,
                "derivative": True,
                "atom_filter": -1,
                "reduce_op": "add",
                "precision": 32,
            }
        ).to(device=device, dtype=torch.float32).eval()
        n_train = sum(p.numel() for p in et.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in et.parameters())

        def _run_et(R: torch.Tensor, Z: torch.Tensor, _et=et):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach()
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            return _et(zf, pos, batch=batch_v)

        run_model_sweep(
            key="torchmd_net",
            label="TorchMD-Net (ET: 6L, d=128, 8H)",
            family="TorchMD-Net",
            benchmarks=["MD22", "Chignolin"],
            cutoff_ang=5.0,
            arch_cfg={
                "num_layers": 6,
                "embedding_dimension": 128,
                "num_heads": 8,
                "num_rbf": 32,
                "cutoff": 5.0,
                "package": "torchmd-net==3.0.3 (Warp GPU neighbor kernel)",
                "citation": "Tholke & De Fabritiis, ICLR 2022; Li et al., ICLR 2024",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_et,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del et
        gc.collect()
        torch.cuda.empty_cache()

    # 7. PaiNN (Schutt et al., 2021)
    if not only_keys or "painn" in only_keys:
        import schnetpack as spk
        from schnetpack import properties

        torch.manual_seed(0)
        painn_rep = spk.representation.PaiNN(
            n_atom_basis=128,
            n_interactions=6,
            radial_basis=spk.nn.GaussianRBF(20, 5.0),
            cutoff_fn=spk.nn.CosineCutoff(5.0),
        ).to(device=device, dtype=torch.float32).eval()
        painn_head = spk.atomistic.Atomwise(n_in=128, output_key="energy").to(device).eval()
        n_train = sum(p.numel() for p in painn_rep.parameters() if p.requires_grad) + sum(
            p.numel() for p in painn_head.parameters() if p.requires_grad
        )
        n_alloc = sum(p.numel() for p in painn_rep.parameters()) + sum(p.numel() for p in painn_head.parameters())

        def _run_painn(R: torch.Tensor, Z: torch.Tensor, _rep=painn_rep, _hd=painn_head):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach().requires_grad_(True)
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            ei = radius_graph(pos, r=5.0, batch=batch_v, max_num_neighbors=1000)
            rij = pos.index_select(0, ei[1]) - pos.index_select(0, ei[0])
            inp = {
                properties.Z: zf,
                properties.R: pos,
                properties.idx_i: ei[0].int(),
                properties.idx_j: ei[1].int(),
                properties.Rij: rij,
                properties.n_atoms: torch.full((B,), N, device=device, dtype=torch.int32),
                properties.idx_m: batch_v,
            }
            out = _hd(_rep(inp))
            f = -torch.autograd.grad(out["energy"].sum(), pos, create_graph=False)[0]
            return out["energy"], f

        run_model_sweep(
            key="painn",
            label="PaiNN (6L, d=128)",
            family="PaiNN",
            benchmarks=["Chignolin", "QM7-X"],
            cutoff_ang=5.0,
            arch_cfg={
                "n_interactions": 6,
                "n_atom_basis": 128,
                "n_rbf": 20,
                "cutoff": 5.0,
                "package": "schnetpack==2.2.0",
                "citation": "Schutt et al., 2021; Li et al., ICLR 2024",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_painn,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del painn_rep, painn_head
        gc.collect()
        torch.cuda.empty_cache()

    # 8. SchNet (schnetpack 2.2.0: 6 interactions, d=128, r_cut=5.0)
    if only_keys is None or "schnet" in only_keys:
        import schnetpack as spk
        from schnetpack import properties

        schnet_rep = spk.representation.SchNet(
            n_atom_basis=128,
            n_interactions=6,
            radial_basis=spk.nn.GaussianRBF(50, 5.0),
            cutoff_fn=spk.nn.CosineCutoff(5.0),
        ).to(device=device, dtype=torch.float32).eval()
        schnet_head = spk.atomistic.Atomwise(n_in=128, output_key="energy").to(device).eval()
        n_train = sum(p.numel() for p in schnet_rep.parameters() if p.requires_grad) + sum(
            p.numel() for p in schnet_head.parameters() if p.requires_grad
        )
        n_alloc = sum(p.numel() for p in schnet_rep.parameters()) + sum(p.numel() for p in schnet_head.parameters())

        def _run_schnet(R: torch.Tensor, Z: torch.Tensor, _rep=schnet_rep, _hd=schnet_head):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach().requires_grad_(True)
            zf = Z.reshape(B * N)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            ei = radius_graph(pos, r=5.0, batch=batch_v, max_num_neighbors=1000)
            rij = pos.index_select(0, ei[1]) - pos.index_select(0, ei[0])
            inp = {
                properties.Z: zf,
                properties.R: pos,
                properties.idx_i: ei[0].int(),
                properties.idx_j: ei[1].int(),
                properties.Rij: rij,
                properties.n_atoms: torch.full((B,), N, device=device, dtype=torch.int32),
                properties.idx_m: batch_v,
            }
            out = _hd(_rep(inp))
            f = -torch.autograd.grad(out["energy"].sum(), pos, create_graph=False)[0]
            return out["energy"], f

        run_model_sweep(
            key="schnet",
            label="SchNet (6L, d=128)",
            family="SchNet",
            benchmarks=["rMD17", "MD22", "QM7-X"],
            cutoff_ang=5.0,
            arch_cfg={
                "n_interactions": 6,
                "n_atom_basis": 128,
                "n_rbf": 50,
                "cutoff": 5.0,
                "package": "schnetpack==2.2.0",
                "citation": "Schutt et al., NeurIPS 2017 / JCP 2018",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_schnet,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del schnet_rep, schnet_head
        gc.collect()
        torch.cuda.empty_cache()

    # 9. SpookyNet (OUnke/SpookyNet: 6 modules, d=128, r_cut=5.2918 A, Q=0, S=0)
    if only_keys is None or "spookynet" in only_keys:
        import sys as _sys
        import types as _types
        if "sklearn" not in _sys.modules:
            _sys.modules["sklearn"] = _types.ModuleType("sklearn")
            _sys.modules["sklearn.neighbors"] = _types.ModuleType("sklearn.neighbors")
            _sys.modules["sklearn.neighbors"].BallTree = object
        from spookynet import SpookyNet

        rcut_spooky = 5.291772105638412
        spooky = SpookyNet(
            num_features=128,
            num_basis_functions=16,
            num_modules=6,
            cutoff=rcut_spooky,
            use_zbl_repulsion=True,
            use_electrostatics=True,
            use_d4_dispersion=True,
            use_irreps=True,
        ).to(device=device, dtype=torch.float32)
        n_train = sum(p.numel() for p in spooky.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in spooky.parameters())
        spooky.eval()

        def _run_spooky(R: torch.Tensor, Z: torch.Tensor, _m=spooky):
            B, N, _ = R.shape
            pos = R.reshape(B * N, 3).detach().requires_grad_(True)
            zf = Z.reshape(B * N).to(torch.long)
            batch_v = torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
            ei = radius_graph(pos, r=rcut_spooky, batch=batch_v, max_num_neighbors=1000)
            Q = torch.zeros(B, device=device, dtype=torch.float32)
            S = torch.zeros(B, device=device, dtype=torch.float32)
            e, f, *_ = _m.energy_and_forces(
                Z=zf, Q=Q, S=S, R=pos, idx_i=ei[0], idx_j=ei[1],
                num_batch=B, batch_seg=batch_v, create_graph=False,
            )
            return e, f

        run_model_sweep(
            key="spookynet",
            label="SpookyNet (6L, d=128, Q=0/S=0)",
            family="SpookyNet",
            benchmarks=["QM7-X", "MD22"],
            cutoff_ang=round(rcut_spooky, 4),
            arch_cfg={
                "num_modules": 6,
                "num_features": 128,
                "num_basis_functions": 16,
                "cutoff": rcut_spooky,
                "charge_Q": 0,
                "spin_S": 0,
                "use_electrostatics": True,
                "use_d4_dispersion": True,
                "package": "OUnke/SpookyNet",
                "citation": "Unke et al., Nature Communications 2021",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_spooky,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del spooky
        gc.collect()
        torch.cuda.empty_cache()


def run_group_esen(
    structures: list[dict],
    device: torch.device,
    doc: dict,
    out_path: Path,
    n_warmup: int,
    n_iters: int,
    only_keys: set[str] | None,
    save_raw_times: bool = False,
) -> None:
    import ase
    from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
    from fairchem.core.models.base import HydraModel

    for key, label, n_layers in [
        ("esen_3p2m", "eSEN-3.2M (SPICE: 2L, 128ch, L=2, M=2)", 2),
        ("esen_6p5m", "eSEN-6.5M (SPICE: 4L, 128ch, L=2, M=2)", 4),
    ]:
        if only_keys and key not in only_keys:
            continue
        torch.manual_seed(0)
        cfg = {
            "backbone": {
                "model": "fairchem.core.models.uma.escn_md.eSCNMDBackbone",
                "num_layers": n_layers,
                "lmax": 2,
                "mmax": 2,
                "sphere_channels": 128,
                "hidden_channels": 128,
                "edge_channels": 128,
                "cutoff": 5.0,
                "distance_function": "gaussian",
                "num_distance_basis": 10,
                "act_type": "gate",
                "ff_type": "spectral",
                "norm_type": "rms_norm_sh",
                "chg_spin_emb_type": "rand_emb",
                "cs_emb_grad": False,
                "use_dataset_embedding": False,
                "dataset_list": ["spice"],
                "max_num_elements": 100,
                "max_neighbors": 300,
                "otf_graph": True,
                "use_pbc": False,
                "use_pbc_single": False,
                "direct_forces": False,
                "regress_forces": True,
                "regress_stress": False,
            },
            "heads": {"energyandforcehead": {"module": "fairchem.core.models.uma.escn_md.MLP_EFS_Head"}},
            "pass_through_head_outputs": True,
        }
        model = HydraModel(**cfg).to(device).eval()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_alloc = sum(p.numel() for p in model.parameters())

        # Cache static AtomicData metadata per (B, N) outside timed loop so only GPU pos -> otf_graph + E + F is timed!
        batch_cache: dict[tuple[int, int], object] = {}

        def _run_esen(R: torch.Tensor, Z: torch.Tensor, _m=model, _cache=batch_cache):
            B, N, _ = R.shape
            ck = (B, N)
            if ck not in _cache:
                z_cpu = Z[0].detach().cpu().numpy()
                r_cpu = R[0].detach().cpu().numpy()
                ad = AtomicData.from_ase(
                    ase.Atoms(numbers=z_cpu, positions=r_cpu),
                    task_name="spice",
                    r_edges=False,
                    r_data_keys=["spin", "charge"],
                )
                _cache[ck] = atomicdata_list_to_batch([ad] * B).to(device)
            b_obj = _cache[ck]
            b_obj.pos = R.reshape(B * N, 3)
            out = _m(b_obj)
            return out["energy"]["energy"], out["forces"]["forces"]

        run_model_sweep(
            key=key,
            label=label,
            family="eSEN",
            benchmarks=["SPICE-MACE-OFF"],
            cutoff_ang=5.0,
            arch_cfg={
                "num_layers": n_layers,
                "sphere_channels": 128,
                "hidden_channels": 128,
                "edge_channels": 128,
                "lmax": 2,
                "mmax": 2,
                "cutoff": 5.0,
                "otf_graph": True,
                "direct_forces": False,
                "package": "fairchem-core==2.26.0 (eSCNMDBackbone + MLP_EFS_Head)",
                "citation": "Fu et al., 2025",
            },
            n_trainable=n_train,
            n_allocated=n_alloc,
            forces_from_grad=True,
            k_bond_splats=None,
            run_ef=_run_esen,
            structures=structures,
            device=device,
            doc=doc,
            out_path=out_path,
            n_warmup=n_warmup,
            n_iters=n_iters,
            save_raw_times=save_raw_times,
        )
        del batch_cache, model
        gc.collect()
        torch.cuda.empty_cache()


def run_group_dpa4(
    structures: list[dict],
    device: torch.device,
    doc: dict,
    out_path: Path,
    n_warmup: int,
    n_iters: int,
    dpa4_checkpoint: Path | None,
    only_keys: set[str] | None,
    save_raw_times: bool = False,
) -> None:
    if only_keys is not None and "dpa4_air_omol25" not in only_keys:
        return
    if dpa4_checkpoint is None or not dpa4_checkpoint.exists():
        raise FileNotFoundError(f"DPA4 checkpoint not found: {dpa4_checkpoint}")
    from ase.data import chemical_symbols
    from deepmd.infer import DeepPot

    dp = DeepPot(str(dpa4_checkpoint))
    model = dp.deep_eval.dp.to(device)
    model.eval()
    type_map = dp.get_type_map()
    sym_to_idx = {s: i for i, s in enumerate(type_map)}
    z_to_type = torch.full((len(chemical_symbols),), -1, dtype=torch.long, device=device)
    for z, sym in enumerate(chemical_symbols):
        if sym in sym_to_idx:
            z_to_type[z] = sym_to_idx[sym]

    n_alloc = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def _run_dpa4(R: torch.Tensor, Z: torch.Tensor, _m=model, _zmap=z_to_type):
        T = _zmap[Z]
        out = _m(R, T, box=None, do_atomic_virial=False)
        if isinstance(out, tuple):
            out = out[0]
        return out["energy"], out["force"]

    run_model_sweep(
        key="dpa4_air_omol25",
        label="DPA4-Air (OMol25-100M)",
        family="DPA4 (SeZM / EMFA SO(2))",
        benchmarks=["OMol25-100M"],
        cutoff_ang=float(dp.get_rcut()),
        arch_cfg={
            "checkpoint": dpa4_checkpoint.name,
            "package": "deepmd-kit>=3.2.0",
            "direct_forces": False,
        },
        n_trainable=n_train,
        n_allocated=n_alloc,
        forces_from_grad=True,
        k_bond_splats=None,
        run_ef=_run_dpa4,
        structures=structures,
        device=device,
        doc=doc,
        out_path=out_path,
        n_warmup=n_warmup,
        n_iters=n_iters,
        save_raw_times=save_raw_times,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()


MODEL_GROUP_MAP = {
    "tuci_k0": "tuci",
    "tuci_k1": "tuci",
    "tuci_k2": "tuci",
    "mace_md22": "mlip",
    "mace_off23_s": "mlip",
    "mace_off23_m": "mlip",
    "mace_off23_l": "mlip",
    "maceles_off": "mlip",
    "visnet_md22": "mlip",
    "visnet_chignolin": "mlip",
    "equiformer": "mlip",
    "gotennet_s": "mlip",
    "gotennet_b": "mlip",
    "torchmd_net": "mlip",
    "painn": "mlip",
    "schnet": "mlip",
    "spookynet": "mlip",
    "esen_3p2m": "esen",
    "esen_6p5m": "esen",
    "dpa4_air_omol25": "dpa4",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-hardware MLIP speed, memory, and accuracy Pareto benchmark")
    parser.add_argument("--group", choices=["tuci", "mlip", "esen", "dpa4", "refresh_accuracy"], default=None)
    parser.add_argument("--structures-xyz", type=Path, default=DEFAULT_STRUCTURES_XYZ)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--equiformer-dir", type=Path, default=None)
    parser.add_argument("--maceles-checkpoint", type=Path, default=None)
    parser.add_argument("--dpa4-checkpoint", type=Path, default=None)
    parser.add_argument("--n-warmup", type=int, default=25)
    parser.add_argument("--n-iters", type=int, default=120)
    parser.add_argument("--models", type=str, default=None, help="Optional comma-separated subset of model keys")
    parser.add_argument("--save-raw-times", action="store_true", help="Store per-iteration raw timings in ok profiles")
    args = parser.parse_args()

    if args.group is None and not args.models:
        parser.error("the following arguments are required: --group (or specify --models)")

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    torch.manual_seed(0)
    np.random.seed(0)
    assert torch.cuda.is_available(), "CUDA GPU required for Pareto profiling"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    structures = load_8_structures(args.structures_xyz)
    doc = load_or_init_report(args.output, structures, device, args.n_warmup, args.n_iters)
    only_keys = {x.strip() for x in args.models.split(",") if x.strip()} if args.models else None

    if args.group == "refresh_accuracy":
        for mk, mrec in doc.get("models", {}).items():
            if mk in PUBLISHED_ACCURACY:
                mrec["accuracy"] = PUBLISHED_ACCURACY[mk]
        save_report_atomic(doc, args.output)
        print(f"Refreshed accuracy metadata in {args.output}", flush=True)
        return

    if args.group is not None:
        groups_to_run = [args.group]
    else:
        assert only_keys is not None
        unknown = sorted(only_keys - set(MODEL_GROUP_MAP))
        if unknown:
            raise ValueError(f"Unknown model key(s) for auto-group dispatch: {unknown}")
        groups_to_run = []
        for g in ("tuci", "mlip", "esen", "dpa4"):
            if any(MODEL_GROUP_MAP[k] == g for k in only_keys):
                groups_to_run.append(g)

    for grp in groups_to_run:
        print(
            f"Running group '{grp}' on {torch.cuda.get_device_name(device)} "
            f"(torch={torch.__version__}, allow_tf32=False, warmup={args.n_warmup}, iters={args.n_iters})...",
            flush=True,
        )
        if grp == "tuci":
            run_group_tuci(
                structures, device, doc, args.output, args.n_warmup, args.n_iters, only_keys,
                save_raw_times=args.save_raw_times,
            )
        elif grp == "mlip":
            run_group_mlip(
                structures,
                device,
                doc,
                args.output,
                args.n_warmup,
                args.n_iters,
                args.equiformer_dir,
                only_keys,
                maceles_checkpoint=args.maceles_checkpoint,
                save_raw_times=args.save_raw_times,
            )
        elif grp == "esen":
            run_group_esen(
                structures, device, doc, args.output, args.n_warmup, args.n_iters, only_keys,
                save_raw_times=args.save_raw_times,
            )
        elif grp == "dpa4":
            run_group_dpa4(
                structures, device, doc, args.output, args.n_warmup, args.n_iters, args.dpa4_checkpoint, only_keys,
                save_raw_times=args.save_raw_times,
            )
        print(f"\nCompleted group '{grp}' -> saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
