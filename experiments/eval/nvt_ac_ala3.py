#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from nve_md import ATOMIC_MASS_U, AMU_ANG2_FS2_TO_EV, KB_EV_PER_K, COVALENT_RADII, load_md22_checkpoint
from tucip import TUCIP
from tucip.common import get_output_dir
from tucip.data.md22 import DEFAULT_MD22_DATA_ROOT, load_md22_official_split


def build_bond_graph(coords_all: np.ndarray, z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r0 = coords_all[0]
    n = len(z_arr)
    bi, bj = [], []
    for i in range(n):
        for j in range(i + 1, n):
            rcut = 1.25 * (COVALENT_RADII[int(z_arr[i])] + COVALENT_RADII[int(z_arr[j])])
            if np.linalg.norm(r0[i] - r0[j]) < rcut:
                bi.append(i)
                bj.append(j)
    bi_arr = np.asarray(bi, dtype=np.int64)
    bj_arr = np.asarray(bj, dtype=np.int64)
    d_all = np.linalg.norm(coords_all[:, bi_arr] - coords_all[:, bj_arr], axis=-1)
    eq_len = d_all.mean(axis=0)
    return bi_arr, bj_arr, eq_len


def compute_hr_hist(coords: np.ndarray, bin_edges: np.ndarray, batch_size: int = 2000) -> np.ndarray:
    n_atoms = coords.shape[1]
    iu, ju = np.triu_indices(n_atoms, k=1)
    counts = np.zeros(len(bin_edges) - 1, dtype=np.float64)
    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        d = np.linalg.norm(chunk[:, iu] - chunk[:, ju], axis=-1).ravel()
        h, _ = np.histogram(d, bins=bin_edges)
        counts += h
    dr = float(bin_edges[1] - bin_edges[0])
    total = counts.sum()
    return counts / max(total * dr, 1e-30)


def run_batched_baoab_nvt(
    model: TUCIP,
    r0_batch: np.ndarray,
    z_arr: np.ndarray,
    bi: np.ndarray,
    bj: np.ndarray,
    eq_len: np.ndarray,
    bin_edges: np.ndarray,
    device: torch.device,
    n_steps: int = 600000,
    dt_fs: float = 0.5,
    temp_k: float = 500.0,
    tau_fs: float = 100.0,
    equil_steps: int = 20000,
    sample_stride: int = 20,
    bond_tol_ang: float = 0.5,
    rng_seed: int = 42,
) -> dict:
    B, N, _ = r0_batch.shape
    rng = np.random.default_rng(rng_seed)
    masses_u = np.asarray([ATOMIC_MASS_U[int(z)] for z in z_arr], dtype=np.float64)
    m_ev = masses_u * AMU_ANG2_FS2_TO_EV
    inv_m = (1.0 / m_ev)[None, :, None]
    sigma_v = np.sqrt(KB_EV_PER_K * temp_k / m_ev)[None, :, None]

    gamma = 1.0 / tau_fs
    c1 = math.exp(-gamma * dt_fs)
    c2 = math.sqrt(max(1.0 - c1 * c1, 0.0))

    r = r0_batch.astype(np.float64).copy()
    v = rng.normal(0.0, 1.0, size=(B, N, 3)) * sigma_v
    m_col = masses_u[None, :, None]
    v -= (m_col * v).sum(axis=1, keepdims=True) / m_col.sum()

    z_t = torch.as_tensor(z_arr, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1).contiguous()
    e_std = model.energy_std.detach()
    iu, ju = np.triu_indices(N, k=1)
    n_bins = len(bin_edges) - 1
    hist_counts = np.zeros((B, n_bins), dtype=np.float64)
    hist_frames = np.zeros(B, dtype=np.int64)

    def eval_forces(pos_f64: np.ndarray) -> np.ndarray:
        rt = torch.as_tensor(pos_f64, dtype=torch.float32, device=device)
        _, fstd = model(rt, z_t, compute_forces=True, return_standardized=True)
        return (fstd.detach() * e_std.to(dtype=fstd.dtype)).cpu().numpy().astype(np.float64)

    f = eval_forces(r)
    stable = np.ones(B, dtype=bool)
    unstable_step = np.full(B, n_steps, dtype=np.int64)
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        v = v + 0.5 * dt_fs * f * inv_m
        r = r + 0.5 * dt_fs * v
        v = c1 * v + c2 * sigma_v * rng.normal(0.0, 1.0, size=(B, N, 3))
        r = r + 0.5 * dt_fs * v

        f = eval_forces(r)
        v = v + 0.5 * dt_fs * f * inv_m

        sample = step % sample_stride == 0
        if sample or step == n_steps:
            nonfinite = ~np.isfinite(r).all(axis=(1, 2)) | ~np.isfinite(f).all(axis=(1, 2))
            bond_d = np.linalg.norm(r[:, bi] - r[:, bj], axis=-1)
            max_dev = np.max(np.abs(bond_d - eq_len[None, :]), axis=-1)
            broken = nonfinite | (max_dev > bond_tol_ang)
            newly_broken = stable & broken
            if np.any(newly_broken):
                stable[newly_broken] = False
                unstable_step[newly_broken] = step
            if sample and step >= equil_steps:
                for b in range(B):
                    if stable[b]:
                        d_all = np.linalg.norm(r[b, iu] - r[b, ju], axis=-1)
                        h, _ = np.histogram(d_all, bins=bin_edges)
                        hist_counts[b] += h
                        hist_frames[b] += 1
            if not np.any(stable):
                break

        if step % 100000 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step}/{n_steps} ({step*dt_fs/1000:.1f} ps) | "
                f"stable={int(stable.sum())}/{B} | {step/elapsed:.1f} batch-step/s",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    dr = float(bin_edges[1] - bin_edges[0])
    hr_per_rep = []
    for b in range(B):
        tot = hist_counts[b].sum()
        hr_per_rep.append((hist_counts[b] / max(tot * dr, 1e-30)).tolist())

    return {
        "n_replicas": B,
        "n_steps": n_steps,
        "dt_fs": dt_fs,
        "duration_ps": n_steps * dt_fs / 1000.0,
        "temp_k": temp_k,
        "tau_fs": tau_fs,
        "stable_count": int(stable.sum()),
        "stability_ps_per_replica": [float(s * dt_fs / 1000.0) for s in unstable_step],
        "mean_stability_ps": float(np.mean(unstable_step) * dt_fs / 1000.0),
        "equilibrated_hist_frames": [int(x) for x in hist_frames],
        "wall_seconds": round(wall_s, 1),
        "hr_per_replica": hr_per_rep,
    }


def histogram_errors(res: dict, hr_ref: np.ndarray, dr: float) -> dict:
    """Leave the pooled error undefined if any replica has no equilibrated samples."""
    hist = np.asarray(res["hr_per_replica"])
    counts = res["equilibrated_hist_frames"]
    errors = [float(np.sum(np.abs(h - hr_ref)) * dr) if count else None
              for h, count in zip(hist, counts, strict=True)]
    return {
        "hr_mae_per_replica": errors,
        "hr_mae_mean": float(np.mean(errors)) if all(counts) else None,
        "hr_mae_pooled": float(np.sum(np.abs(hist.mean(axis=0) - hr_ref)) * dr) if all(counts) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600000)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--temp-k", type=float, default=500.0)
    parser.add_argument("--tau-fs", type=float, default=100.0)
    parser.add_argument("--replicas", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument(
        "--output",
        type=Path,
        default=get_output_dir("dynamics/nvt.json"),
    )
    parser.add_argument("--runs", type=Path, default=get_output_dir())
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    md22_root = DEFAULT_MD22_DATA_ROOT
    coords, z_arr, _, _, split, _, _ = load_md22_official_split(
        data_root=md22_root, molecule="Ac-Ala3-NHMe", split_seed=123, split_protocol="md22_mace"
    )
    bi, bj, eq_len = build_bond_graph(coords, z_arr)
    bin_edges = np.linspace(0.0, 12.0, 601)
    dr = float(bin_edges[1] - bin_edges[0])

    hr_ref = compute_hr_hist(coords, bin_edges)
    mid = len(coords) // 2
    hr_b1 = compute_hr_hist(coords[:mid], bin_edges)
    hr_b2 = compute_hr_hist(coords[mid:], bin_edges)
    noise_floor = float(np.sum(np.abs(hr_b1 - hr_b2)) * dr)
    print(f"Reference h(r) over {len(coords)} frames | bonds={len(bi)} | two-block noise floor={noise_floor:.5f}", flush=True)

    results = json.loads(args.output.read_text()) if args.output.exists() else {
        "molecule": "Ac-Ala3-NHMe",
        "n_ref_frames": int(len(coords)),
        "n_bonds": int(len(bi)),
        "thermostat": f"BAOAB Langevin (T={args.temp_k} K, tau={args.tau_fs} fs, dt={args.dt_fs} fs)",
        "stability_threshold_ang": 0.5,
        "bin_edges_range_ang": [0.0, 12.0],
        "bin_width_ang": dr,
        "reference_two_block_noise_floor": noise_floor,
        "hr_ref": hr_ref.tolist(),
        "seeds": {},
    }

    rng_init = np.random.default_rng(12345)
    test_idx = np.asarray(split.test_idx)

    initial_frames = [rng_init.choice(test_idx, size=args.replicas, replace=False) for _ in range(max(seeds) + 1)]
    for previous in results["seeds"].values():
        if any(previous[k] != getattr(args, arg) for k, arg in (
            ("n_steps", "steps"), ("n_replicas", "replicas"), ("dt_fs", "dt_fs"),
            ("temp_k", "temp_k"), ("tau_fs", "tau_fs")
        )):
            raise ValueError("Existing output uses different NVT settings.")
    for s in seeds:
        skey = f"seed{s}"
        chosen = initial_frames[s]
        if skey in results["seeds"]:
            continue
        ckpt = args.runs / f"md22/Ac-Ala3-NHMe_seed{s}/checkpoints/best.pt"
        r0_batch = coords[chosen]
        print(f"\n=== Ac-Ala3-NHMe TUCIP_1 {skey} ({args.replicas} replicas x {args.steps*args.dt_fs/1000:.1f} ps) ===", flush=True)
        model, _ = load_md22_checkpoint(ckpt, device=device)
        res = run_batched_baoab_nvt(
            model, r0_batch, z_arr, bi, bj, eq_len, bin_edges, device,
            n_steps=args.steps, dt_fs=args.dt_fs, temp_k=args.temp_k, tau_fs=args.tau_fs,
            rng_seed=100 + s,
        )
        res.update(histogram_errors(res, hr_ref, dr))
        if res["hr_mae_mean"] is None:
            summary = "No equilibrated histogram for one or more replicas"
        else:
            summary = (f"h(r) MAE={res['hr_mae_mean']:.4f} "
                       f"(pooled={res['hr_mae_pooled']:.4f}, noise_floor={noise_floor:.4f})")
        res["init_test_indices"] = [int(i) for i in chosen]
        results["seeds"][skey] = res
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(
            f"[DONE {skey}] stable={res['stable_count']}/{args.replicas} "
            f"(mean={res['mean_stability_ps']:.1f} ps) | "
            f"{summary}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    print(f"Requested seeds saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
