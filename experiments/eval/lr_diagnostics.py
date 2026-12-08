#!/usr/bin/env python3
"""
evaluate_tuci_lr_diagnostics.py: Zero-retraining mechanistic and scaling audit of TUCI's
long-range cloud channel (C_lr = 16), exact pair set P_inter, molecule-wise vs. fragment-wise
neutrality projection on 32-epoch SPICE S66x8, and 32-epoch SPICE training progression.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn.functional as F

from tucip.model import TUCIP as ASGFForRMD17V10
from qm7x_dipole_probe import (
    EA_TO_DEBYE,
    ensure_qm7x_dipole_cache,
    extract_dipole_channel_features,
    fit_equivariant_ridge,
    load_qm7x_prod_checkpoint,
    score_dipole_predictions_per_graph,
)
from spice_s66 import (
    EV_TO_KCAL_PER_MOL,
    build_spice_model_from_checkpoint,
    load_begdb_s66x8_refs,
    load_s66x8_radial,
    sha256_path,
)
from s66_separation import compute_com, load_begdb_1p00_complexes
from tucip.data.qm7x import ASGFQM7XV10, DEFAULT_QM7X_RAW_DIR, build_or_load_qm7x_splits
from tucip.common import EV_TO_MEV, SharedForceReferences
from tucip.data.spice import ASGFMultiMolV10, SYMBOL_TO_Z
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from train_qm7x import resolve_variant_config

Z_TO_SYMBOL = {int(v): k for k, v in SYMBOL_TO_Z.items()}
AUSTIN_TZ = ZoneInfo("America/Chicago")
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_qm7x_ckpt(ckpt_path: Path, device: torch.device) -> tuple[ASGFQM7XV10, dict, SharedForceReferences]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    refs = SharedForceReferences.from_dict(ck["references"])
    nm, rb, ep, rg, cc = resolve_variant_config(cfg)
    model = ASGFQM7XV10(
        max_z=int(cfg.get("max_z", 32)),
        hidden_dim=int(cfg.get("hidden_dim", 196)),
        num_layers=int(cfg.get("num_layers", 6)),
        d_edge=int(cfg.get("d_edge", 64)),
        d_bond_vec=int(cfg.get("d_bond_vec", 16)),
        num_rbf=int(cfg.get("num_rbf", 32)),
        num_heads=int(cfg.get("num_heads", 4)),
        num_vec_channels=int(cfg.get("num_vec_channels", 72)),
        num_quad_channels=int(cfg.get("num_quad_channels", 32)),
        num_st_couplings=int(cfg.get("num_st_couplings", 16)),
        num_gf_shells=int(cfg.get("num_gf_shells", 8)),
        num_lr_channels=int(cfg.get("num_lr_channels", 16)),
        k_bond_splats=int(cfg.get("k_bond_splats", 1)),
        d_ffn=int(cfg.get("d_ffn", 201)),
        r_max=float(cfg.get("r_max", 5.5)),
        r0=float(cfg.get("r0", 0.06)),
        r0_intra=float(cfg.get("r0_intra", 0.25)),
        max_shift=float(cfg.get("max_shift", 0.50)),
        eps_vq=float(cfg.get("eps_vq", 0.002)),
        inv_norm_eps=float(cfg.get("inv_norm_eps", 1e-5)),
        norm_linear_mix=nm,
        rbf_beta_scale=rb,
        edge_pair_readout=ep,
        readout_gate=rg,
        cov_s_cap=cc,
        long_range=bool(cfg.get("long_range", True)),
        readout_linear_mix=float(cfg.get("readout_linear_mix", 0.15)),
        covalent_core=bool(cfg.get("covalent_core", True)),
        core_alpha_sr=float(cfg.get("core_alpha_sr", 0.78)),
        core_scale=float(cfg.get("core_scale", 0.60)),
        direct_forces=False,
        scale_bias_per_atom=True,
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
    ).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model, ck, refs


def parse_multi_xyz(xyz_path: Path) -> list[dict]:
    lines = xyz_path.read_text().splitlines()
    idx = 0
    out = []
    while idx < len(lines):
        if not lines[idx].strip():
            idx += 1
            continue
        n = int(lines[idx].strip())
        comment = lines[idx + 1].strip()
        key = comment.split()[0] if comment else f"sys_{n}"
        zs, pos = [], []
        for row in lines[idx + 2 : idx + 2 + n]:
            parts = row.split()
            zs.append(int(SYMBOL_TO_Z[parts[0]]))
            pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
        out.append(
            {
                "key": key,
                "n_atoms": n,
                "Z": np.asarray(zs, dtype=np.int64),
                "R": np.asarray(pos, dtype=np.float32),
            }
        )
        idx += 2 + n
    return out


def audit_pair_counts_and_lr_vram(xyz_path: Path, device: torch.device) -> list[dict]:
    """Exact P_inter pair counts, local CSR edge counts, and LR vs no-LR peak GPU memory."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    structures = [s for s in parse_multi_xyz(xyz_path) if s["n_atoms"] <= 1231]
    configs = [
        ("k0", 0, 204),
        ("k1", 1, 201),
        ("k2", 2, 198),
    ]
    records = []
    for label, k_val, d_ffn in configs:
        m_lr = ASGFForRMD17V10(k_bond_splats=k_val, d_ffn=d_ffn, long_range=True, direct_forces=False).to(device).eval()
        m_sr = ASGFForRMD17V10(k_bond_splats=k_val, d_ffn=d_ffn, long_range=False, direct_forces=False).to(device).eval()
        # Copy shared weights so states match identically
        m_sr.load_state_dict(m_lr.state_dict(), strict=False)

        for s in structures:
            N = int(s["n_atoms"])
            M = N * (1 + k_val)
            p_inter_count = ((1 + k_val) ** 2) * N * (N - 1) // 2

            R_t = torch.as_tensor(s["R"], dtype=torch.float32, device=device).unsqueeze(0)
            Z_t = torch.as_tensor(s["Z"], dtype=torch.long, device=device).unsqueeze(0)

            with torch.no_grad():
                mu0, _, _, _, _, _, movable_mask, batch_id = m_lr.initializer(R_t, Z_t)
                if k_val == 0:
                    r_list = math.sqrt(m_lr.r_max * (m_lr.r_max + 2.0 * m_lr.r0)) + 0.01
                    csr = m_lr._build_splat_csr_fast(mu0, batch_id, 1, M, r_list, None)
                else:
                    r_list = m_lr.r_max + 2.0 * m_lr.max_shift + 0.05
                    csr = m_lr._build_splat_csr_fast(mu0, batch_id, 1, M, r_list, movable_mask)
                n_csr_directed = int(csr.src.numel())
                d_csr = torch.norm(mu0.reshape(M, 3)[csr.src] - mu0.reshape(M, 3)[csr.dst], dim=-1)
                n_active_5p5_directed = int((d_csr < m_lr.r_max).sum().item())

            vram_mib = {}
            lat_ms = {}
            for tag, mod in [("with_lr", m_lr), ("without_lr", m_sr)]:
                for _ in range(25):
                    R_in = R_t.detach().requires_grad_(True)
                    e, f = mod(R_in, Z_t, compute_forces=True)
                    del e, f, R_in
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                times = np.empty(120, dtype=np.float64)
                for it in range(120):
                    R_in = R_t.detach().requires_grad_(True)
                    torch.cuda.synchronize(device)
                    t_s = time.perf_counter()
                    e, f = mod(R_in, Z_t, compute_forces=True)
                    torch.cuda.synchronize(device)
                    times[it] = (time.perf_counter() - t_s) * 1000.0
                    del e, f, R_in
                vram_mib[tag] = round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 3)
                lat_ms[tag] = round(float(np.median(times)), 4)

            lr_delta_ms = round(lat_ms["with_lr"] - lat_ms["without_lr"], 4)
            lr_share_pct = round(100.0 * lr_delta_ms / max(lat_ms["with_lr"], 1e-9), 2)
            print(
                f"  [{label}] N={N:4d} (M={M:4d}, P_inter={p_inter_count:7d}) | "
                f"with_LR={lat_ms['with_lr']:6.2f} ms, no_LR={lat_ms['without_lr']:6.2f} ms "
                f"(LR={lr_delta_ms:+5.2f} ms, {lr_share_pct:5.1f}%) | extra_VRAM={vram_mib['with_lr']-vram_mib['without_lr']:+.3f} MiB",
                flush=True,
            )

            records.append(
                {
                    "variant": label,
                    "k_bond_splats": k_val,
                    "structure": s["key"],
                    "n_atoms": N,
                    "n_clouds_M": M,
                    "p_inter_unordered_pairs": int(p_inter_count),
                    "local_verlet_directed_edges_6p55A": n_csr_directed,
                    "local_active_directed_edges_5p5A": n_active_5p5_directed,
                    "p_inter_to_local_active_undirected_ratio": round(
                        float(p_inter_count) / max(1.0, 0.5 * n_active_5p5_directed), 3
                    ),
                    "median_latency_with_lr_ms": lat_ms["with_lr"],
                    "median_latency_without_lr_ms": lat_ms["without_lr"],
                    "lr_latency_delta_ms": lr_delta_ms,
                    "lr_latency_share_pct": lr_share_pct,
                    "peak_vram_with_lr_mib": vram_mib["with_lr"],
                    "peak_vram_without_lr_mib": vram_mib["without_lr"],
                    "lr_extra_peak_vram_mib": round(vram_mib["with_lr"] - vram_mib["without_lr"], 3),
                }
            )
        del m_lr, m_sr
        torch.cuda.empty_cache()
    return records


def compute_channel_svd_and_specialization(
    qw_all: np.ndarray,
    cw_all: np.ndarray,
    z_parent: np.ndarray,
    is_valence: np.ndarray,
    sigma_cloud: np.ndarray,
    shift_norm: np.ndarray,
    elec_w: np.ndarray,
    disp_w: np.ndarray,
) -> dict:
    """Computes SVD effective rank, cumulative variance, and chemical/spatial specialization."""
    # Covariance across clouds: (16, 16)
    M_tot, C = qw_all.shape
    cov_q = (qw_all.T @ qw_all) / float(M_tot)
    evals_q = np.linalg.eigvalsh(cov_q)[::-1].clip(min=0.0)
    tot_var_q = float(evals_q.sum())
    p_q = evals_q / max(tot_var_q, 1e-30)
    ent_q = -float(np.sum(p_q * np.log(np.clip(p_q, 1e-30, 1.0))))
    shannon_eff_rank_q = float(math.exp(ent_q))
    part_ratio_q = float((tot_var_q**2) / max(float(np.sum(evals_q**2)), 1e-30))
    cum_var_q = {str(r): round(float(p_q[:r].sum()), 5) for r in (1, 2, 4, 8, 12, 16)}

    # Center cw_all across clouds for dispersion fluctuation rank
    cw_cent = cw_all - cw_all.mean(axis=0, keepdims=True)
    cov_c = (cw_cent.T @ cw_cent) / float(M_tot)
    evals_c = np.linalg.eigvalsh(cov_c)[::-1].clip(min=0.0)
    tot_var_c = float(evals_c.sum())
    p_c = evals_c / max(tot_var_c, 1e-30)
    shannon_eff_rank_c = float(math.exp(-float(np.sum(p_c * np.log(np.clip(p_c, 1e-30, 1.0))))))

    # ANOVA R^2 of qw_all explained by (element Z, role)
    grand_mean = qw_all.mean(axis=0, keepdims=True)
    ss_tot = np.sum((qw_all - grand_mean) ** 2, axis=0).clip(min=1e-30)
    ss_between = np.zeros(C, dtype=np.float64)
    uniq_z = sorted(int(z) for z in np.unique(z_parent))
    by_element_role = []
    for z in uniq_z:
        sym = Z_TO_SYMBOL.get(z, f"Z{z}")
        for role_flag, role_name in ((0, "nuclear"), (1, "valence")):
            mask = (z_parent == z) & (is_valence == role_flag)
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            grp_mean = qw_all[mask].mean(axis=0)
            ss_between += cnt * ((grp_mean - grand_mean[0]) ** 2)
            q_rms = float(np.sqrt(np.mean(np.sum(qw_all[mask] ** 2, axis=-1))))
            c_rms = float(np.sqrt(np.mean(np.sum(cw_all[mask] ** 2, axis=-1))))
            by_element_role.append(
                {
                    "Z": z,
                    "symbol": sym,
                    "role": role_name,
                    "n_clouds": cnt,
                    "mean_sigma_ang": round(float(sigma_cloud[mask].mean()), 4),
                    "std_sigma_ang": round(float(sigma_cloud[mask].std()), 4),
                    "mean_shift_ang": round(float(shift_norm[mask].mean()), 4),
                    "qw_l2_rms": round(q_rms, 5),
                    "cw_l2_rms": round(c_rms, 5),
                }
            )
    r2_per_channel = ss_between / ss_tot

    q_norm = np.linalg.norm(qw_all, axis=-1)
    corr_q_sigma = float(np.corrcoef(q_norm, sigma_cloud)[0, 1])
    val_mask = is_valence == 1
    corr_q_shift_val = float(np.corrcoef(q_norm[val_mask], shift_norm[val_mask])[0, 1]) if int(val_mask.sum()) > 2 else 0.0

    return {
        "n_clouds_analyzed": int(M_tot),
        "num_lr_channels": int(C),
        "learned_elec_weights_sorted_desc": [round(float(x), 5) for x in np.sort(elec_w)[::-1]],
        "learned_disp_weights_sorted_desc": [round(float(x), 5) for x in np.sort(disp_w)[::-1]],
        "qw_eigenvalue_fractions_desc": [round(float(x), 5) for x in p_q],
        "qw_cumulative_variance_by_rank": cum_var_q,
        "qw_shannon_effective_rank": round(shannon_eff_rank_q, 3),
        "qw_participation_ratio_rank": round(part_ratio_q, 3),
        "cw_centered_shannon_effective_rank": round(shannon_eff_rank_c, 3),
        "anova_r2_explained_by_element_and_role_mean": round(float(r2_per_channel.mean()), 4),
        "anova_r2_explained_by_element_and_role_max": round(float(r2_per_channel.max()), 4),
        "anova_r2_per_channel": [round(float(x), 4) for x in r2_per_channel],
        "pearson_r_q_norm_vs_sigma": round(corr_q_sigma, 4),
        "pearson_r_valence_q_norm_vs_shift": round(corr_q_shift_val, 4),
        "nuclear_mean_sigma_ang": round(float(sigma_cloud[is_valence == 0].mean()), 4),
        "valence_mean_sigma_ang": round(float(sigma_cloud[is_valence == 1].mean()), 4),
        "valence_mean_off_nuclear_shift_ang": round(float(shift_norm[is_valence == 1].mean()), 4),
        "by_element_and_role": by_element_role,
    }


@torch.no_grad()
def extract_spice_ep32_channel_stats_and_s66_neutrality(
    spice_ckpt: Path,
    radial_zip: Path,
    begdb_zip: Path,
    spice_cache_dir: Path,
    device: torch.device,
) -> dict:
    """
    1) Extracts 16-channel statistics on SPICE ep32 across held-out SPICE test structures
       (covering all 10 elements H, C, N, O, F, P, S, Cl, Br, I) + S66x8 dimers.
    2) Evaluates S66x8 (all 528 radial geometries + 100 A rigid COM separation) under:
         - Default whole-graph neutrality (sum_{m in AB} q_tilde_{m,c} = 0)
         - Per-monomer fragment neutrality (sum_{m in A} q_tilde_{m,c} = 0, sum_{m in B} q_tilde_{m,c} = 0)
       and measures the exact step discontinuity across r_max = 5.5 A if connected-component
       neutrality is switched on by distance threshold.
    """
    model, ck, refs = build_spice_model_from_checkpoint(spice_ckpt, device=device)
    assert int(ck["epoch"]) == 32, f"Expected 32-epoch SPICE checkpoint, got {ck['epoch']}"

    elec_w = F.softplus(model.lr_elec_scale.detach().cpu().to(torch.float64)).numpy()
    disp_w = F.softplus(model.lr_disp_scale.detach().cpu().to(torch.float64)).numpy()
    sqrt_ew = np.sqrt(elec_w)[None, :]
    sqrt_dw = np.sqrt(disp_w)[None, :]
    n_roles = 1 + int(model.k_bond)
    inv_sqrt_c = 1.0 / math.sqrt(int(model.num_lr_channels))

    # Collect diverse structures across all 10 SPICE elements from cached test archive if present, plus S66x8
    sample_geoms: list[tuple[np.ndarray, np.ndarray]] = []
    test_npz = spice_cache_dir / "spice_test_all.npz"
    if test_npz.is_file():
        npz = np.load(test_npz, allow_pickle=False)
        ptr = npz["ptr"]
        Z_all = npz["Z"]
        R_all = npz["R"]
        n_test = len(ptr) - 1
        rng = np.random.default_rng(123)
        # Ensure every rare halogen/heteroatom (F, P, S, Cl, Br, I) is well-sampled
        chosen: set[int] = set()
        for target_z in (9, 15, 16, 17, 35, 53):
            hits = [i for i in range(n_test) if target_z in Z_all[ptr[i] : ptr[i + 1]]]
            rng.shuffle(hits)
            chosen.update(hits[:60])
        rest = list(rng.permutation(n_test)[:400])
        chosen.update(rest)
        for fi in sorted(chosen)[:600]:
            s0, s1 = int(ptr[fi]), int(ptr[fi + 1])
            sample_geoms.append((np.asarray(R_all[s0:s1], dtype=np.float32), np.asarray(Z_all[s0:s1], dtype=np.int64)))

    radial_records = load_s66x8_radial(radial_zip)
    begdb_refs, _ = load_begdb_s66x8_refs(begdb_zip)
    for rec in radial_records[::8]:  # all 66 complexes
        sample_geoms.append((np.asarray(rec["R_AB"], dtype=np.float32), np.asarray(rec["Z_AB"], dtype=np.int64)))

    qw_list, cw_list, z_list, role_list, sig_list, shift_list = [], [], [], [], [], []
    for coords, z_arr in sample_geoms:
        N = len(coords)
        R_flat = torch.as_tensor(coords, dtype=torch.float32, device=device)
        Z_flat = torch.as_tensor(z_arr, dtype=torch.long, device=device)
        atom_batch = torch.zeros(N, dtype=torch.long, device=device)
        n_atoms_c = torch.tensor([N], dtype=torch.long, device=device)
        mu, _, Sigma, h, V, Q, h0, mu0, _, splat_batch = model.forward_splats_packed(
            R_flat, Z_flat, atom_batch, n_graphs=1, dense_all_pairs=False, n_atoms_contig=n_atoms_c, max_atoms_in_batch=N
        )
        final_state, _, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
        lr_raw = model.lr_head(model.lr_norm(final_state))
        q_u, c_u = torch.split(lr_raw, [16, 16], dim=-1)
        q_raw = (q_u * inv_sqrt_c).to(torch.float64)
        q_neut = (q_raw - q_raw.mean(dim=0, keepdim=True)).cpu().numpy()
        c6_r = (F.softplus(c_u) * inv_sqrt_c).to(torch.float64).cpu().numpy()

        sig_m = torch.sqrt(((Sigma[:, 0, 0] + Sigma[:, 1, 1] + Sigma[:, 2, 2]) / 3.0).clamp(min=1e-12)).cpu().numpy()
        R_rep = R_flat.repeat_interleave(n_roles, dim=0)
        sh_m = torch.norm(mu - R_rep, dim=-1).cpu().numpy()

        qw_list.append(q_neut * sqrt_ew)
        cw_list.append(c6_r * sqrt_dw)
        z_list.append(np.repeat(z_arr, n_roles))
        role_list.append(np.tile(np.arange(n_roles, dtype=np.int64), N))
        sig_list.append(sig_m)
        shift_list.append(sh_m)

    spice_ch_stats = compute_channel_svd_and_specialization(
        qw_all=np.concatenate(qw_list, axis=0),
        cw_all=np.concatenate(cw_list, axis=0),
        z_parent=np.concatenate(z_list, axis=0),
        is_valence=(np.concatenate(role_list, axis=0) > 0).astype(np.int64),
        sigma_cloud=np.concatenate(sig_list, axis=0),
        shift_norm=np.concatenate(shift_list, axis=0),
        elec_w=elec_w,
        disp_w=disp_w,
    )

    # Helper: evaluate dimer total energy in float64 eV under whole-graph vs per-fragment neutrality
    def eval_dimer_modes_ev_f64(r_ab: np.ndarray, z_ab: np.ndarray, n_a: int) -> tuple[float, float]:
        N = len(r_ab)
        M = N * n_roles
        M_A = n_a * n_roles
        R_flat = torch.as_tensor(r_ab, dtype=torch.float32, device=device)
        Z_flat = torch.as_tensor(z_ab, dtype=torch.long, device=device)
        atom_batch = torch.zeros(N, dtype=torch.long, device=device)
        n_atoms_c = torch.tensor([N], dtype=torch.long, device=device)

        # Standard whole-graph standardized energy
        estd_whole, _ = model.forward_packed(
            R_flat,
            Z_flat,
            atom_batch,
            n_graphs=1,
            n_atoms=n_atoms_c,
            compute_forces=False,
            return_standardized=True,
            atoms_are_contiguous=True,
            max_atoms_in_batch=N,
        )
        # Recompute LR energy difference between fragment-neutral and whole-graph-neutral
        mu, _, Sigma, h, V, Q, h0, mu0, _, splat_batch = model.forward_splats_packed(
            R_flat, Z_flat, atom_batch, n_graphs=1, dense_all_pairs=False, n_atoms_contig=n_atoms_c, max_atoms_in_batch=N
        )
        final_state, _, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
        lr_raw = model.lr_head(model.lr_norm(final_state))
        q_u, c_u = torch.split(lr_raw, [16, 16], dim=-1)
        q_raw = q_u * inv_sqrt_c
        c6_root = F.softplus(c_u) * inv_sqrt_c

        q_whole = q_raw - q_raw.mean(dim=0, keepdim=True)
        q_frag = q_raw.clone()
        q_frag[:M_A] = q_raw[:M_A] - q_raw[:M_A].mean(dim=0, keepdim=True)
        q_frag[M_A:] = q_raw[M_A:] - q_raw[M_A:].mean(dim=0, keepdim=True)

        idx_i, idx_j = model._blockwise_pairs(
            torch.tensor([M], dtype=torch.long, device=device),
            directed=False,
            exclude_same_atom_roles=n_roles if (model.exclude_intra_atom_lr and model.k_bond > 0) else 0,
            max_count=M,
        )
        d_lr = mu.index_select(0, idx_i) - mu.index_select(0, idx_j)
        d_sq = torch.sum(d_lr * d_lr, dim=-1)
        sig_sq = (Sigma[:, 0, 0] + Sigma[:, 1, 1] + Sigma[:, 2, 2]) * (1.0 / 3.0)
        sig_pair = sig_sq.index_select(0, idx_i) + sig_sq.index_select(0, idx_j)
        from tucip.kernels import soft_erf_over_r

        coul_k = soft_erf_over_r(d_sq, torch.rsqrt(2.0 * sig_pair))
        ew_t = F.softplus(model.lr_elec_scale.to(dtype=R_flat.dtype)).unsqueeze(0)
        qw_whole = q_whole * torch.sqrt(ew_t)
        qw_frag = q_frag * torch.sqrt(ew_t)
        splat_norm_sq = float(n_roles**2)

        e_elec_whole = (torch.sum(qw_whole[idx_i] * qw_whole[idx_j], dim=-1) * coul_k).sum() / splat_norm_sq
        e_elec_frag = (torch.sum(qw_frag[idx_i] * qw_frag[idx_j], dim=-1) * coul_k).sum() / splat_norm_sq

        estd_frag = estd_whole[0] + (e_elec_frag - e_elec_whole)
        aref = float(model.per_element_ref[Z_flat].to(torch.float64).sum().item())
        e_phys_whole = float(estd_whole[0].to(torch.float64).item()) * refs.residual_std + refs.residual_mean + aref
        e_phys_frag = float(estd_frag.to(torch.float64).item()) * refs.residual_std + refs.residual_mean + aref
        return e_phys_whole, e_phys_frag

    def eval_monomer_ev_f64(r_m: np.ndarray, z_m: np.ndarray) -> float:
        N = len(r_m)
        R_flat = torch.as_tensor(r_m, dtype=torch.float32, device=device)
        Z_flat = torch.as_tensor(z_m, dtype=torch.long, device=device)
        atom_batch = torch.zeros(N, dtype=torch.long, device=device)
        n_atoms_c = torch.tensor([N], dtype=torch.long, device=device)
        estd, _ = model.forward_packed(
            R_flat, Z_flat, atom_batch, n_graphs=1, n_atoms=n_atoms_c,
            compute_forces=False, return_standardized=True, atoms_are_contiguous=True, max_atoms_in_batch=N
        )
        aref = float(model.per_element_ref[Z_flat].to(torch.float64).sum().item())
        return float(estd[0].to(torch.float64).item()) * refs.residual_std + refs.residual_mean + aref

    # Evaluate all 528 S66x8 radial geometries under whole-graph vs per-fragment neutrality
    pred_whole_528 = np.empty(len(radial_records), dtype=np.float64)
    pred_frag_528 = np.empty(len(radial_records), dtype=np.float64)
    ref_begdb_528 = np.empty(len(radial_records), dtype=np.float64)
    beyond_mask = np.empty(len(radial_records), dtype=bool)
    for i, rec in enumerate(radial_records):
        n_a = int(rec["natoms0"])
        e_ab_w, e_ab_f = eval_dimer_modes_ev_f64(rec["R_AB"], rec["Z_AB"], n_a)
        e_a = eval_monomer_ev_f64(rec["R_A"], rec["Z_A"])
        e_b = eval_monomer_ev_f64(rec["R_B"], rec["Z_B"])
        pred_whole_528[i] = (e_ab_w - e_a - e_b) * EV_TO_KCAL_PER_MOL
        pred_frag_528[i] = (e_ab_f - e_a - e_b) * EV_TO_KCAL_PER_MOL
        ref_begdb_528[i] = begdb_refs[(int(rec["complex_idx"]), f"{float(rec['separation_factor']):.2f}")]
        beyond_mask[i] = bool(rec["beyond_5p5_ang"])

    # Verify exact match to saved ep32 S66x8 BEGDB RMSE = 0.2134 kcal/mol
    rmse_whole = float(np.sqrt(np.mean((pred_whole_528 - ref_begdb_528) ** 2)))
    assert abs(round(rmse_whole, 4) - 0.2134) < 1e-12, f"Whole-graph RMSE mismatch: {rmse_whole}"

    # Evaluate 100 A rigid COM separation & r_max = 5.5 A boundary jump on the 66 equilibrium complexes
    complexes_66 = load_begdb_1p00_complexes(begdb_zip)
    homo_mask = np.asarray([c["is_homo_stoichiometry"] for c in complexes_66], dtype=bool)
    hetero_mask = ~homo_mask
    i100_whole = np.empty(66, dtype=np.float64)
    i100_frag = np.empty(66, dtype=np.float64)
    jump_5p5_mev = np.empty(66, dtype=np.float64)

    for idx_c, c in enumerate(complexes_66):
        r_a, z_a = c["R_A"], c["Z_A"]
        r_b, z_b = c["R_B_eq"], c["Z_B"]
        e_a = eval_monomer_ev_f64(r_a, z_a)
        e_b = eval_monomer_ev_f64(r_b, z_b)
        com_a = compute_com(r_a, z_a)
        com_b = compute_com(r_b, z_b)
        v_ab = com_b - com_a
        u_ab = v_ab / float(np.linalg.norm(v_ab))

        # 100 A COM shift
        r_b_100 = r_b + ((100.0 - float(np.linalg.norm(v_ab))) * u_ab)[None, :]
        r_ab_100 = np.concatenate([r_a, r_b_100], axis=0)
        ew100, ef100 = eval_dimer_modes_ev_f64(r_ab_100, c["Z_AB"], len(r_a))
        i100_whole[idx_c] = (ew100 - e_a - e_b) * EV_TO_MEV
        i100_frag[idx_c] = (ef100 - e_a - e_b) * EV_TO_MEV

        # Find exact translation along u_ab where min interfragment atom distance crosses 5.500 A
        # Binary search s >= 0 so min_dist(r_a, r_b + s*u_ab) == 5.5 A
        lo, hi = 0.0, 20.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            rb_m = r_b + (mid * u_ab)[None, :]
            md = float(np.linalg.norm(r_a[:, None, :] - rb_m[None, :, :], axis=-1).min())
            if md < 5.5:
                lo = mid
            else:
                hi = mid
        s_cross = 0.5 * (lo + hi)
        rb_minus = r_b + ((s_cross - 1e-4) * u_ab)[None, :]  # connected (d_min < 5.5 A -> whole-graph)
        rb_plus = r_b + ((s_cross + 1e-4) * u_ab)[None, :]   # disconnected (d_min > 5.5 A -> fragment)
        ew_minus, _ = eval_dimer_modes_ev_f64(np.concatenate([r_a, rb_minus], axis=0), c["Z_AB"], len(r_a))
        _, ef_plus = eval_dimer_modes_ev_f64(np.concatenate([r_a, rb_plus], axis=0), c["Z_AB"], len(r_a))
        jump_5p5_mev[idx_c] = abs(ef_plus - ew_minus) * EV_TO_MEV

    neutrality_audit = {
        "checkpoint": str(spice_ckpt),
        "epoch": 32,
        "s66x8_528_begdb_kcal_mol": {
            "whole_graph_neutrality": {
                "rmse": round(float(np.sqrt(np.mean((pred_whole_528 - ref_begdb_528) ** 2))), 5),
                "mae": round(float(np.mean(np.abs(pred_whole_528 - ref_begdb_528))), 5),
                "beyond_5p5A_19_mae": round(float(np.mean(np.abs((pred_whole_528 - ref_begdb_528)[beyond_mask]))), 5),
                "beyond_5p5A_19_rmse": round(
                    float(np.sqrt(np.mean(((pred_whole_528 - ref_begdb_528)[beyond_mask]) ** 2))), 5
                ),
            },
            "per_monomer_fragment_neutrality_zero_shot": {
                "rmse": round(float(np.sqrt(np.mean((pred_frag_528 - ref_begdb_528) ** 2))), 5),
                "mae": round(float(np.mean(np.abs(pred_frag_528 - ref_begdb_528))), 5),
                "beyond_5p5A_19_mae": round(float(np.mean(np.abs((pred_frag_528 - ref_begdb_528)[beyond_mask]))), 5),
                "beyond_5p5A_19_rmse": round(
                    float(np.sqrt(np.mean(((pred_frag_528 - ref_begdb_528)[beyond_mask]) ** 2))), 5
                ),
            },
        },
        "s66_100A_asymptotic_offset_mev": {
            "whole_graph_neutrality": {
                "all_66_mean_abs_mev": round(float(np.mean(np.abs(i100_whole))), 5),
                "all_66_max_abs_mev": round(float(np.max(np.abs(i100_whole))), 5),
                "homo_18_mean_abs_mev": round(float(np.mean(np.abs(i100_whole[homo_mask]))), 5),
                "hetero_48_mean_abs_mev": round(float(np.mean(np.abs(i100_whole[hetero_mask]))), 5),
                "hetero_48_max_abs_mev": round(float(np.max(np.abs(i100_whole[hetero_mask]))), 5),
            },
            "per_monomer_fragment_neutrality": {
                "all_66_mean_abs_mev": round(float(np.mean(np.abs(i100_frag))), 6),
                "all_66_max_abs_mev": round(float(np.max(np.abs(i100_frag))), 6),
                "homo_18_mean_abs_mev": round(float(np.mean(np.abs(i100_frag[homo_mask]))), 6),
                "hetero_48_mean_abs_mev": round(float(np.mean(np.abs(i100_frag[hetero_mask]))), 6),
                "hetero_48_max_abs_mev": round(float(np.max(np.abs(i100_frag[hetero_mask]))), 6),
            },
        },
        "connected_component_cutoff_discontinuity_at_5p5A_mev": {
            "description": (
                "Absolute total-energy step jump |E_frag(d_min=5.5001 A) - E_whole(d_min=5.4999 A)| "
                "if neutrality switches discretely by connected components at r_max = 5.5 A."
            ),
            "hetero_48_mean_step_jump_mev": round(float(np.mean(jump_5p5_mev[hetero_mask])), 5),
            "hetero_48_max_step_jump_mev": round(float(np.max(jump_5p5_mev[hetero_mask])), 5),
            "implied_force_impulse_at_2e_4_ang_step_ev_per_ang": round(
                float(np.max(jump_5p5_mev[hetero_mask]) * 1e-3 / 2e-4), 3
            ),
        },
    }
    return {"spice_ep32_channel_specialization": spice_ch_stats, "s66_ep32_neutrality_audit": neutrality_audit}


@torch.no_grad()
def audit_qm7x_channels_and_rank_truncated_dipole(
    qm7x_ckpts: list[Path],
    qm7x_cache_dir: Path,
    qm7x_raw_dir: Path,
    device: torch.device,
) -> dict:
    """
    Audits C_lr=16 latent-charge SVD rank across all 3 QM7-X seeds and evaluates
    top-r unsupervised train-SVD truncated frozen cloud dipole recovery (r = 1, 2, 4, 8, 12, 16)
    on the 25 held-out unseen QM7-X molecular graphs (10,100 conformations).
    """
    cache_dir = ensure_qm7x_dipole_cache(qm7x_cache_dir, qm7x_raw_dir)
    ptr = np.load(cache_dir / "ptr.npy", mmap_mode="r")
    Z = np.load(cache_dir / "Z.npy", mmap_mode="r")
    R = np.load(cache_dir / "R.npy", mmap_mode="r")
    vDIP = np.load(cache_dir / "vDIP.npy", mmap_mode="r")
    sRMSD = np.load(cache_dir / "sRMSD.npy", mmap_mode="r")
    idmol = np.load(cache_dir / "idmol.npy", mmap_mode="r")
    iso_id = np.load(cache_dir / "iso_id.npy", mmap_mode="r")
    conf_id = np.load(cache_dir / "conf_id.npy", mmap_mode="r")
    is_opt = np.load(cache_dir / "is_opt.npy", mmap_mode="r")

    splits = build_or_load_qm7x_splits(cache_dir=cache_dir, split_seed=123)
    tr_idx = splits["screen_train_100k_idx"]
    val_idx = splits["val_unseen_idx"]
    te_unk_idx = splits["test_unknown_idx"]

    y_tr = np.asarray(vDIP[tr_idx], dtype=np.float64)
    y_val = np.asarray(vDIP[val_idx], dtype=np.float64)
    y_unk = np.asarray(vDIP[te_unk_idx], dtype=np.float64)
    val_idmol = np.asarray(idmol[val_idx])
    unk_idmol = np.asarray(idmol[te_unk_idx])
    unk_iso = np.asarray(iso_id[te_unk_idx])
    unk_conf = np.asarray(conf_id[te_unk_idx])
    unk_opt = np.asarray(is_opt[te_unk_idx])
    unk_rmsd = np.asarray(sRMSD[te_unk_idx], dtype=np.float64)

    ranks = (1, 2, 4, 8, 12, 16)
    per_seed = []
    mae_by_rank: dict[int, list[float]] = {r: [] for r in ranks}
    shannon_ranks = []
    part_ratios = []

    for seed_i, ckpt_path in enumerate(qm7x_ckpts):
        model, ck, refs = load_qm7x_prod_checkpoint(ckpt_path, device=device)
        elec_w = F.softplus(model.lr_elec_scale.detach().cpu().to(torch.float64)).numpy()
        disp_w = F.softplus(model.lr_disp_scale.detach().cpu().to(torch.float64)).numpy()

        # Extract cloud-level channel statistics across all 10,100 unseen test frames
        n_roles = 1 + int(model.k_bond)
        inv_sqrt_c = 1.0 / math.sqrt(int(model.num_lr_channels))
        sqrt_ew = np.sqrt(elec_w)[None, :]
        sqrt_dw = np.sqrt(disp_w)[None, :]
        qw_l, cw_l, z_l, role_l, sig_l, sh_l = [], [], [], [], [], []
        for start in range(0, len(te_unk_idx), 128):
            sub = te_unk_idx[start : start + 128]
            B = len(sub)
            r_list, zl_b, counts = [], [], []
            for fi in sub:
                s0, s1 = int(ptr[fi]), int(ptr[fi + 1])
                r_list.append(np.asarray(R[s0:s1], dtype=np.float32))
                zl_b.append(np.asarray(Z[s0:s1], dtype=np.int64))
                counts.append(s1 - s0)
            R_f = torch.as_tensor(np.concatenate(r_list, axis=0), dtype=torch.float32, device=device)
            Z_f = torch.as_tensor(np.concatenate(zl_b, axis=0), dtype=torch.long, device=device)
            n_at = torch.as_tensor(counts, dtype=torch.long, device=device)
            ab = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=device), n_at)
            sc = (n_at * n_roles).to(dtype=R_f.dtype).unsqueeze(-1)
            mu, _, Sigma, h, V, Q, h0, mu0, _, sb = model.forward_splats_packed(
                R_f, Z_f, ab, n_graphs=B, dense_all_pairs=False, n_atoms_contig=n_at, max_atoms_in_batch=max(counts)
            )
            fs, _, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
            lr_raw = model.lr_head(model.lr_norm(fs))
            q_u, c_u = torch.split(lr_raw, [16, 16], dim=-1)
            q_r = q_u * inv_sqrt_c
            q_sum = torch.zeros(B, 16, device=device, dtype=R_f.dtype).index_add(0, sb, q_r)
            q_n = (q_r - (q_sum / sc)[sb]).to(torch.float64).cpu().numpy()
            c6_r = (F.softplus(c_u) * inv_sqrt_c).to(torch.float64).cpu().numpy()
            sig_m = torch.sqrt(((Sigma[:, 0, 0] + Sigma[:, 1, 1] + Sigma[:, 2, 2]) / 3.0).clamp(min=1e-12)).cpu().numpy()
            sh_m = torch.norm(mu - R_f.repeat_interleave(n_roles, dim=0), dim=-1).cpu().numpy()
            qw_l.append(q_n * sqrt_ew)
            cw_l.append(c6_r * sqrt_dw)
            z_l.append(np.repeat(np.concatenate(zl_b, axis=0), n_roles))
            role_l.append(np.tile(np.arange(n_roles, dtype=np.int64), int(n_at.sum().item())))
            sig_l.append(sig_m)
            sh_l.append(sh_m)

        ch_spec = compute_channel_svd_and_specialization(
            qw_all=np.concatenate(qw_l, axis=0),
            cw_all=np.concatenate(cw_l, axis=0),
            z_parent=np.concatenate(z_l, axis=0),
            is_valence=(np.concatenate(role_l, axis=0) > 0).astype(np.int64),
            sigma_cloud=np.concatenate(sig_l, axis=0),
            shift_norm=np.concatenate(sh_l, axis=0),
            elec_w=elec_w,
            disp_w=disp_w,
        )
        shannon_ranks.append(ch_spec["qw_shannon_effective_rank"])
        part_ratios.append(ch_spec["qw_participation_ratio_rank"])

        # Top-r unsupervised train-SVD modes of mobile cloud dipoles (strictly fit on 100k train!)
        f_tr = extract_dipole_channel_features(model, refs, ptr, Z, R, tr_idx, device=device, batch_graphs=128)
        f_val = extract_dipole_channel_features(model, refs, ptr, Z, R, val_idx, device=device, batch_graphs=128)
        f_unk = extract_dipole_channel_features(model, refs, ptr, Z, R, te_unk_idx, device=device, batch_graphs=128)

        X_tr = f_tr["p_mobile"]  # (100000, 3, 16)
        X_val = f_val["p_mobile"]
        X_unk = f_unk["p_mobile"]

        # Unsupervised SVD of training cloud-dipole channels (rotationally invariant Gram matrix X_tr^T X_tr)
        A_tr = X_tr.reshape(-1, 16)
        _, svals, Vt = np.linalg.svd(A_tr, full_matrices=False)
        V_modes = Vt.T  # (16, 16) orthogonal channel basis ordered by singular value

        seed_rank_curve = {}
        for r in ranks:
            Vr = V_modes[:, :r]
            X_tr_r = X_tr @ Vr
            X_val_r = X_val @ Vr
            X_unk_r = X_unk @ Vr
            w_best, _, best_alpha, _ = fit_equivariant_ridge(X_tr_r, y_tr, X_val_r, y_val, val_idmol)
            pred_unk_r = X_unk_r @ w_best
            sc_r = score_dipole_predictions_per_graph(
                pred_unk_r, y_unk, unk_idmol, unk_iso, unk_conf, unk_opt, unk_rmsd, ptr, Z, R, te_unk_idx
            )
            mae_ea = float(sc_r["macro_graph_dipole_vec_mae_eA"])
            mae_by_rank[r].append(mae_ea)
            seed_rank_curve[str(r)] = {
                "n_modes": r,
                "train_dipole_variance_fraction": round(float(np.sum(svals[:r] ** 2) / np.sum(svals**2)), 5),
                "selected_ridge_alpha": best_alpha,
                "unseen25_macro_mae_eA": round(mae_ea, 5),
                "unseen25_macro_mae_debye": round(mae_ea * EA_TO_DEBYE, 4),
                "unseen25_conf_delta_mae_eA": round(float(sc_r["macro_conf_delta_dipole_vec_mae_eA"]), 5),
                "unseen25_vib_delta_mae_eA": round(float(sc_r["macro_vib_delta_dipole_vec_mae_eA"]), 5),
            }

        per_seed.append(
            {
                "seed": seed_i,
                "checkpoint": str(ckpt_path),
                "channel_specialization_unseen_10100": ch_spec,
                "dipole_probe_by_svd_rank": seed_rank_curve,
            }
        )
        del model
        torch.cuda.empty_cache()

    rank_summary = {}
    for r in ranks:
        arr = np.asarray(mae_by_rank[r], dtype=np.float64)
        rank_summary[str(r)] = {
            "mean_unseen25_mae_eA": round(float(arr.mean()), 5),
            "std_unseen25_mae_eA": round(float(arr.std(ddof=1)), 5),
            "mean_unseen25_mae_debye": round(float(arr.mean() * EA_TO_DEBYE), 4),
            "per_seed_mae_eA": [round(float(x), 5) for x in arr],
        }

    return {
        "three_seed_qw_shannon_effective_rank_mean": round(float(np.mean(shannon_ranks)), 3),
        "three_seed_qw_shannon_effective_rank_std": round(float(np.std(shannon_ranks, ddof=1)), 3),
        "three_seed_qw_participation_ratio_mean": round(float(np.mean(part_ratios)), 3),
        "three_seed_dipole_mae_by_top_r_svd_modes": rank_summary,
        "per_seed": per_seed,
    }


def extract_spice_32ep_training_curve(spice_ep32_log: Path) -> dict:
    """Extracts the 32-epoch SPICE training/validation trajectory vs cumulative GPU-hours."""
    doc = json.loads(spice_ep32_log.read_text())
    hist = doc["history"]
    assert len(hist) == 32, f"Expected 32 epochs in {spice_ep32_log}, got {len(hist)}"
    cum_wall_h = 0.0
    rows = []
    for r in hist:
        ep_h = float(r["epoch_seconds"]) / 3600.0
        cum_wall_h += ep_h
        rows.append(
            {
                "epoch": int(r["epoch"]),
                "lr": float(r["lr"]),
                "epoch_wall_hours_2x5090": round(ep_h, 3),
                "cumulative_wall_hours_2x5090": round(cum_wall_h, 3),
                "cumulative_gpu_hours_rtx5090": round(2.0 * cum_wall_h, 3),
                "train_energy_mae_mev_per_atom": round(float(r["train_energy_mae_mev_per_atom"]), 4),
                "train_force_mae_mev_per_ang": round(float(r["train_force_mae_mev"]), 4),
                "val_energy_mae_mev_per_atom": round(float(r["val_energy_mae_mev_per_atom"]), 4),
                "val_force_mae_mev_per_ang": round(float(r["val_force_mae_mev"]), 4),
                "val_nonfinite": int(r["val_nonfinite"]),
            }
        )
    return {
        "n_epochs": 32,
        "hardware": "2x NVIDIA RTX 5090 DDP",
        "total_wall_hours": round(cum_wall_h, 2),
        "total_gpu_hours": round(2.0 * cum_wall_h, 2),
        "final_epoch32_val_energy_mae_mev_per_atom": rows[-1]["val_energy_mae_mev_per_atom"],
        "final_epoch32_val_force_mae_mev_per_ang": rows[-1]["val_force_mae_mev_per_ang"],
        "trajectory": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-outputs", type=Path, default=REPO_ROOT / "outputs")
    ap.add_argument("--pareto-xyz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    mo = args.main_outputs

    print("[1/4] Auditing exact P_inter pair counts, LR latency share, and LR peak GPU memory (21 -> 1,231 atoms)...", flush=True)
    pair_vram = audit_pair_counts_and_lr_vram(args.pareto_xyz, device=device)

    if args.timing_only and args.out_json.is_file():
        doc = json.loads(args.out_json.read_text())
        doc["timing_updated_at_austin_time"] = datetime.now(AUSTIN_TZ).isoformat()
        doc["p_inter_and_lr_vram_scaling"] = pair_vram
        args.out_json.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"[Done] Updated contention-free LR timings in {args.out_json} in {time.perf_counter()-t0:.2f}s", flush=True)
        return

    print("[2/4] Auditing SPICE 32-epoch C_lr=16 specialization and S66x8 neutrality modes...", flush=True)
    spice_res = extract_spice_ep32_channel_stats_and_s66_neutrality(
        spice_ckpt=mo / "asgf_v10_spice_ep32" / "spice_full951k_seed0" / "checkpoints" / "best.pt",
        radial_zip=mo / "s66_eval" / "raw_data" / "DESS66x8.zip",
        begdb_zip=mo / "s66_eval" / "raw_data" / "begdb_S66x8.zip",
        spice_cache_dir=mo / "spice_full951k_cache",
        device=device,
    )

    print("[3/4] Auditing 3-seed QM7-X C_lr=16 SVD effective rank and top-r dipole recovery...", flush=True)
    qm7x_ckpts = [
        mo / "asgf_v10_qm7x" / f"qm7x_full3p6m_v10_qm7x_prod_seed{s}" / "checkpoints" / "best.pt"
        for s in (0, 1, 2)
    ]
    qm7x_res = audit_qm7x_channels_and_rank_truncated_dipole(
        qm7x_ckpts=qm7x_ckpts,
        qm7x_cache_dir=mo / "qm7x_cache",
        qm7x_raw_dir=DEFAULT_QM7X_RAW_DIR,
        device=device,
    )

    print("[4/4] Extracting 32-epoch SPICE validation trajectory...", flush=True)
    spice_curve = extract_spice_32ep_training_curve(
        mo / "asgf_v10_spice_ep32" / "spice_full951k_seed0" / "training_log.json"
    )

    payload = {
        "evaluated_at_austin_time": datetime.now(AUSTIN_TZ).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "p_inter_and_lr_vram_scaling": pair_vram,
        **spice_res,
        "qm7x_three_seed_channel_and_rank_audit": qm7x_res,
        "spice_32ep_validation_progression": spice_curve,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Done] Saved {args.out_json} in {payload['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
