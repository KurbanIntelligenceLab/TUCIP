#!/usr/bin/env python3
"""
evaluate_tuci_nve_md.py: Conservative Velocity Verlet NVE molecular dynamics verification
for TUCI (ASGF v10) checkpoints under strict float32 force evaluation (allow_tf32=False)
and float64 phase-space integration.

This runner compares k=0 and k=1 on MD22 buckyball-catcher and tracks
energy conservation, host-guest confinement, and fullerene rotation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from tucip.data.md22 import load_md22_official_split
from tucip.common import EV_TO_MEV, SharedForceReferences, get_output_dir
from tucip.data.md22 import DEFAULT_MD22_DATA_ROOT
from tucip.model import TUCIP
ASGFForRMD17V10 = TUCIP

REPO_ROOT = Path(__file__).resolve().parents[2]

# Standard atomic masses in unified atomic mass units (u)
COVALENT_RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_host_guest_topology(coords0: np.ndarray, z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(z_arr)
    rcov = np.array([COVALENT_RADII[int(z)] for z in z_arr], dtype=np.float64)
    diff = coords0[:, None, :] - coords0[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    adj = (dist < 1.30 * (rcov[:, None] + rcov[None, :])) & (np.arange(n)[:, None] != np.arange(n)[None, :])

    visited = np.zeros(n, dtype=bool)
    comps: list[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.nonzero(adj[u])[0]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(int(v))
        comps.append(np.array(sorted(comp), dtype=np.int64))

    if len(comps) != 2:
        raise AssertionError(f"Expected 2 covalent components in buckyball-catcher, got {len(comps)}")
    comps.sort(key=len, reverse=True)
    host_idx, guest_idx = comps[0], comps[1]
    assert len(host_idx) == 88 and np.array_equal(host_idx, np.arange(0, 88))
    assert len(guest_idx) == 60 and np.array_equal(guest_idx, np.arange(88, 148))
    assert np.all(z_arr[guest_idx] == 6), "All 60 guest atoms must be carbon"
    return host_idx, guest_idx




def load_md22_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[TUCIP, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    refs_dict = ck["refs"]
    refs = SharedForceReferences(
        per_element={int(k): float(v) for k, v in refs_dict["per_element"].items()},
        residual_mean=float(refs_dict["residual_mean"]),
        residual_std=float(refs_dict["residual_std"]),
    )
    state = ck["model"]
    # Older checkpoint metadata sometimes omitted the width and cloud count.
    width = state["blocks.0.ffn_out.weight"].shape[1]
    k_bond = state["initializer.role_emb.weight"].shape[0] - 1
    model = TUCIP(
        hidden_dim=int(cfg.get("hidden_dim") or 196),
        num_vec_channels=int(cfg.get("num_vec_channels") or 72),
        num_quad_channels=int(cfg.get("num_quad_channels") or 32),
        k_bond_splats=k_bond,
        num_layers=int(cfg.get("num_layers") or 6),
        d_edge=int(cfg.get("d_edge") or 64),
        d_bond_vec=int(cfg.get("d_bond_vec") or 16),
        d_edge_vec=int(cfg.get("d_edge_vec") or 24),
        d_edge_quad=int(cfg.get("d_edge_quad") or 16),
        num_fourier_shells=int(cfg.get("num_fourier_shells") or 8),
        d_ffn=width,
        use_edge_8shell=cfg.get("use_edge_8shell", True),
        use_4body_triple=cfg.get("use_4body_triple", True),
        r_max=float(cfg.get("r_max") or 5.5),
        r0_intra=float(cfg.get("r0_intra") or 0.25),
        max_shift=0.50 if cfg.get("max_shift") is None else float(cfg["max_shift"]),
        overlap_features=True if cfg.get("overlap_features") is None else bool(cfg["overlap_features"]),
        anisotropic=True if cfg.get("anisotropic") is None else bool(cfg["anisotropic"]),
        long_range=True if cfg.get("long_range") is None else bool(cfg["long_range"]),
        readout_linear_mix=float(0.15 if cfg.get("readout_linear_mix") is None else cfg["readout_linear_mix"]),
        covalent_core=True if cfg.get("covalent_core") is None else bool(cfg["covalent_core"]),
        core_alpha_sr=float(cfg.get("core_alpha_sr") or 0.78),
        core_scale=float(0.60 if cfg.get("core_scale") is None else cfg["core_scale"]),
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
        direct_forces=False,
        checkpoint_blocks=False,
    ).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, ck




ATOMIC_MASS_U = {1: 1.00784, 6: 12.011, 7: 14.0067, 8: 15.999}
# In (eV, Angstrom, fs) units: 1 u * (A / fs)^2 = 103.64269656262174 eV
AMU_ANG2_FS2_TO_EV = 103.64269656262174
KB_EV_PER_K = 8.617333262145e-5


def init_maxwell_boltzmann_velocities(
    coords: np.ndarray,
    masses_u: np.ndarray,
    temp_k: float = 300.0,
    seed: int = 42,
) -> np.ndarray:
    """Initializes velocities in A/fs at target kinetic temperature with zero COM linear & angular momentum."""
    rng = np.random.default_rng(seed)
    n = len(masses_u)
    m_ev = masses_u * AMU_ANG2_FS2_TO_EV
    sigma_v = np.sqrt(KB_EV_PER_K * temp_k / m_ev)[:, None]
    v = rng.normal(0.0, 1.0, size=(n, 3)) * sigma_v

    # Remove center-of-mass linear velocity
    m_col = masses_u[:, None]
    v -= (m_col * v).sum(axis=0, keepdims=True) / m_col.sum()

    # Remove total angular momentum about center of mass
    r_cm = (m_col * coords).sum(axis=0, keepdims=True) / m_col.sum()
    r_rel = coords - r_cm
    L_tot = np.cross(r_rel, m_col * v).sum(axis=0)
    I_tensor = np.zeros((3, 3), dtype=np.float64)
    for i in range(n):
        ri = r_rel[i]
        I_tensor += masses_u[i] * (np.dot(ri, ri) * np.eye(3) - np.outer(ri, ri))
    omega = np.linalg.solve(I_tensor, L_tot)
    v -= np.cross(omega[None, :], r_rel)

    # Rescale to exact target temperature for (3N - 6) degrees of freedom
    dof = max(3 * n - 6, 1)
    ke_ev = 0.5 * np.sum(m_ev[:, None] * (v * v))
    target_ke = 0.5 * dof * KB_EV_PER_K * temp_k
    v *= math.sqrt(target_ke / max(ke_ev, 1e-30))
    return v


def run_velocity_verlet_nve(
    model: ASGFForRMD17V10,
    r0_ang: np.ndarray,
    z_arr: np.ndarray,
    device: torch.device,
    n_steps: int,
    dt_fs: float = 0.5,
    temp_k: float = 300.0,
    guest_idx: np.ndarray | None = None,
    host_idx: np.ndarray | None = None,
) -> dict:
    n_atoms = len(z_arr)
    masses_u = np.asarray([ATOMIC_MASS_U[int(z)] for z in z_arr], dtype=np.float64)
    m_ev = masses_u * AMU_ANG2_FS2_TO_EV  # eV * fs^2 / A^2
    inv_m = (1.0 / m_ev)[:, None]

    r = r0_ang.astype(np.float64).copy()
    v = init_maxwell_boltzmann_velocities(r, masses_u, temp_k=temp_k, seed=42)
    z_t = torch.as_tensor(z_arr, dtype=torch.long, device=device).unsqueeze(0)
    atom_ref_mol = float(model.per_element_ref[z_t.squeeze(0)].sum().double().item())
    e_std_f64 = float(model.energy_std.double().item())
    e_mean_f64 = float(model.energy_mean.double().item())

    def eval_ef(pos_f64: np.ndarray) -> tuple[float, np.ndarray]:
        rt = torch.as_tensor(pos_f64, dtype=torch.float32, device=device).unsqueeze(0)
        estd, fstd = model(rt, z_t, compute_forces=True, return_standardized=True)
        pe_f64 = float(estd.detach().cpu().double().item()) * e_std_f64 + e_mean_f64 + atom_ref_mol
        f_f64 = (fstd.detach() * model.energy_std.to(dtype=fstd.dtype)).squeeze(0).cpu().numpy().astype(np.float64)
        return pe_f64, f_f64

    def failed_run(step: int) -> dict:
        # An interrupted trajectory has no full-duration statistics. Avoid
        # reducing the uninitialized tail of the history buffers.
        completed = max(0, step - 1)
        return {
            "n_atoms": n_atoms, "requested_steps": n_steps, "n_steps": completed,
            "failed_step": step, "nonfinite_steps": 1, "dt_fs": dt_fs,
            "sim_time_ps": completed * dt_fs / 1000.0,
            "energy_drift_slope_mev_per_atom_ps": None,
            "etot_to_ekin_fluctuation_ratio": None,
            "max_abs_etot_deviation_mev_per_atom": None,
        }

    if n_steps < 1 or dt_fs <= 0:
        raise ValueError("NVE requires a positive step count and time step")
    pe0, f = eval_ef(r)
    if not (math.isfinite(pe0) and np.isfinite(f).all()):
        return failed_run(0)
    e_tot_hist = np.empty(n_steps + 1, dtype=np.float64)
    e_kin_hist = np.empty(n_steps + 1, dtype=np.float64)
    e_pot_hist = np.empty(n_steps + 1, dtype=np.float64)
    temp_hist = np.empty(n_steps + 1, dtype=np.float64)
    lin_mom_hist = np.empty(n_steps + 1, dtype=np.float64)
    ang_mom_hist = np.empty(n_steps + 1, dtype=np.float64)

    guest_com_dist = np.empty(n_steps + 1, dtype=np.float64) if guest_idx is not None else None
    guest_omega_deg_ps = np.empty(n_steps + 1, dtype=np.float64) if guest_idx is not None else None
    guest_cum_rot_deg = 0.0

    dof = max(3 * n_atoms - 6, 1)
    m_col = masses_u[:, None]

    def record_state(step_i: int, pe_val: float):
        ke_val = 0.5 * float(np.sum(m_ev[:, None] * (v * v)))
        e_pot_hist[step_i] = pe_val
        e_kin_hist[step_i] = ke_val
        e_tot_hist[step_i] = pe_val + ke_val
        temp_hist[step_i] = (2.0 * ke_val) / (dof * KB_EV_PER_K)
        p_tot = np.sum(m_col * v, axis=0)
        lin_mom_hist[step_i] = float(np.linalg.norm(p_tot))
        r_cm = np.sum(m_col * r, axis=0, keepdims=True) / m_col.sum()
        L_tot = np.sum(np.cross(r - r_cm, m_col * v), axis=0)
        ang_mom_hist[step_i] = float(np.linalg.norm(L_tot))
        if guest_idx is not None and host_idx is not None:
            rcm_g = r[guest_idx].mean(axis=0)
            rcm_h = (m_col[host_idx] * r[host_idx]).sum(axis=0) / m_col[host_idx].sum()
            guest_com_dist[step_i] = float(np.linalg.norm(rcm_g - rcm_h))
            rel_g = r[guest_idx] - rcm_g[None, :]
            v_rel_g = v[guest_idx] - v[guest_idx].mean(axis=0, keepdims=True)
            Lg = np.sum(np.cross(rel_g, v_rel_g), axis=0)
            Ig = np.zeros((3, 3), dtype=np.float64)
            for k in range(len(guest_idx)):
                rk = rel_g[k]
                Ig += np.dot(rk, rk) * np.eye(3) - np.outer(rk, rk)
            omega_fs = np.linalg.solve(Ig, Lg)  # rad / fs
            omega_mag_deg_ps = float(np.linalg.norm(omega_fs) * (180.0 / math.pi) * 1000.0)
            guest_omega_deg_ps[step_i] = omega_mag_deg_ps

    record_state(0, pe0)
    t_wall0 = time.perf_counter()

    for s in range(1, n_steps + 1):
        v_half = v + 0.5 * dt_fs * f * inv_m
        r_next = r + dt_fs * v_half
        pe_next, f_next = eval_ef(r_next)
        if not (math.isfinite(pe_next) and np.isfinite(f_next).all()):
            return failed_run(s)
        v = v_half + 0.5 * dt_fs * f_next * inv_m
        r = r_next
        f = f_next
        record_state(s, pe_next)
        if guest_omega_deg_ps is not None:
            guest_cum_rot_deg += 0.5 * (guest_omega_deg_ps[s - 1] + guest_omega_deg_ps[s]) * (dt_fs / 1000.0)

    wall_s = time.perf_counter() - t_wall0
    t_ps = np.arange(n_steps + 1, dtype=np.float64) * (dt_fs / 1000.0)
    e_mev_pa = (e_tot_hist - e_tot_hist[0]) * EV_TO_MEV / n_atoms
    slope_mev_pa_ps = float(np.polyfit(t_ps, e_mev_pa, 1)[0])
    std_etot_mev_pa = float(np.std(e_tot_hist) * EV_TO_MEV / n_atoms)
    std_ekin_mev_pa = float(np.std(e_kin_hist) * EV_TO_MEV / n_atoms)

    res = {
        "n_atoms": n_atoms,
        "n_steps": n_steps,
        "dt_fs": dt_fs,
        "sim_time_ps": round(n_steps * dt_fs / 1000.0, 3),
        "nonfinite_steps": 0,
        "wall_seconds": round(wall_s, 2),
        "steps_per_sec": round(n_steps / wall_s, 2),
        "mean_temperature_K": round(float(np.mean(temp_hist)), 2),
        "std_temperature_K": round(float(np.std(temp_hist)), 2),
        "energy_drift_slope_mev_per_atom_ps": round(slope_mev_pa_ps, 6),
        "total_energy_std_mev_per_atom": round(std_etot_mev_pa, 6),
        "kinetic_energy_std_mev_per_atom": round(std_ekin_mev_pa, 4),
        "etot_to_ekin_fluctuation_ratio": round(std_etot_mev_pa / max(std_ekin_mev_pa, 1e-12), 6),
        "max_abs_etot_deviation_mev_per_atom": round(float(np.max(np.abs(e_mev_pa))), 6),
        "max_linear_momentum_u_A_fs": float(f"{np.max(lin_mom_hist):.3e}"),
        "max_angular_momentum_change_u_A2_fs": float(f"{np.max(np.abs(ang_mom_hist - ang_mom_hist[0])):.3e}"),
    }
    if guest_com_dist is not None and guest_omega_deg_ps is not None:
        # Net rigid-body SO(3) Kabsch rotation angle between initial and final C60 orientation
        g0 = r0_ang[guest_idx].astype(np.float64) - r0_ang[guest_idx].astype(np.float64).mean(axis=0, keepdims=True)
        gT = r[guest_idx] - r[guest_idx].mean(axis=0, keepdims=True)
        U_k, _, Vt_k = np.linalg.svd(g0.T @ gT)
        det_k = np.linalg.det(Vt_k.T @ U_k.T)
        R_k = Vt_k.T @ np.diag([1.0, 1.0, 1.0 if det_k >= 0.0 else -1.0]) @ U_k.T
        cos_theta = float(np.clip((np.trace(R_k) - 1.0) * 0.5, -1.0, 1.0))
        net_kabsch_deg = math.degrees(math.acos(cos_theta))

        res["host_guest_com_dist_ang_range"] = [round(float(guest_com_dist.min()), 4), round(float(guest_com_dist.max()), 4)]
        res["guest_c60_mean_rot_speed_deg_per_ps"] = round(float(guest_omega_deg_ps.mean()), 3)
        res["guest_c60_cumulative_rotation_deg"] = round(float(guest_cum_rot_deg), 3)
        res["guest_c60_net_kabsch_rotation_deg"] = round(net_kabsch_deg, 3)
    return res


def main():
    parser = argparse.ArgumentParser(description="Run conservative NVE MD stability & conservation suite for TUCI")
    parser.add_argument("--output", type=Path, default=get_output_dir("md_eval") / "tuci_nve_md_conservation.json")
    parser.add_argument("--buckyball-steps", type=int, default=2000)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    # 2. MD22 buckyball-catcher (148 atoms)
    md22_root = DEFAULT_MD22_DATA_ROOT
    if not (md22_root / "buckyball-catcher" / "md22_buckyball-catcher.npz").exists():
        md22_root = get_output_dir("md22_cache")
    bb_coords, bb_z, _, _, bb_split, _, _ = load_md22_official_split(
        data_root=md22_root, molecule="buckyball-catcher", split_seed=123, split_protocol="md22_mace"
    )
    host_idx, guest_idx = verify_host_guest_topology(bb_coords[0], bb_z)
    r0_bb = bb_coords[bb_split.test_idx[0]]
    bb_runs = {
        "anisotropic_k1_default": get_output_dir("md22") / "buckyball-catcher_seed0" / "checkpoints" / "best.pt",
        "anisotropic_k0_atoms_only": get_output_dir("ablations/md22") / "atoms_only" / "buckyball-catcher_seed0" / "checkpoints" / "best.pt",
    }
    buckyball_results = {}
    for name, ck_path in bb_runs.items():
        model, _ = load_md22_checkpoint(ck_path, device=device)
        r = run_velocity_verlet_nve(
            model, r0_bb, bb_z, device=device, n_steps=args.buckyball_steps, dt_fs=0.5, temp_k=300.0, guest_idx=guest_idx, host_idx=host_idx
        )
        buckyball_results[name] = r
        if r["nonfinite_steps"]:
            print(f"[NVE Buckyball | {name}] Nonfinite energy or force at step {r['failed_step']}")
            continue
        print(
            f"[NVE Buckyball | {name:24s}] {r['sim_time_ps']} ps ({r['steps_per_sec']} step/s) | "
            f"drift={r['energy_drift_slope_mev_per_atom_ps']:+.5f} meV/at/ps | "
            f"std(Etot)/std(Ekin)={r['etot_to_ekin_fluctuation_ratio']:.5f} | "
            f"COM_dist={r['host_guest_com_dist_ang_range']} A | C60_rot={r['guest_c60_cumulative_rotation_deg']} deg",
            flush=True,
        )

    out_doc = {
        "integrator": "Velocity Verlet NVE (dt = 0.5 fs, float64 phase space, strict float32 allow_tf32=False forces)",
        "buckyball_catcher_148at_nve": buckyball_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_doc, indent=2))
    print(f"\nSaved NVE MD conservation & rotor dynamics report -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
