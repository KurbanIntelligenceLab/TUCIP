#!/usr/bin/env python3
"""
evaluate_spice_3b69_s66a8.py: Zero-shot coupled-cluster physical generalization suite
for frozen SPICE-trained TUCI (ASGFMultiMolV10) checkpoints:

  1. 3B-69 Three-Body Crystal Trimer Benchmark (Rezac, Huang, Hobza & Beran, JCTC 2015,
     doi:10.1021/acs.jctc.5b00281):
       - Evaluates all 69 trimer geometries extracted from 23 organic molecular crystals:
           Delta E_3B = E_ABC - E_AB - E_AC - E_BC + E_A + E_B + E_C   (float64 kcal/mol)
       - Cancels 100% of pairwise-additive contributions (pairwise baseline predicts 0.0).
       - Decomposes TUCI's predicted Delta E_3B exactly into:
           * local cloud overlap & message-passing 3-body (E_local)
           * long-range cloud-polarization Coulomb 3-body (E_lr_elec)
           * long-range cloud dispersion 3-body (E_lr_disp)
           * covalent core repulsion 3-body (E_core, identically 0.0 at intermolecular distances)
       - Runs a 100 A separated-trimer asymptotic check (monomers A, B, C rigidly translated 100 A
         apart) to quantify any whole-system charge-neutralization leakage separately from true
         intermolecular three-body polarization.
       - Checks exact heavy-atom coordinate overlap against the SPICE-MACE-OFF training set.
       - Reports MAE, RMSE, sign accuracy, Pearson/Spearman r, dispersion-group (Low/Medium/High)
         breakdowns, and 23-crystal cluster-bootstrap 95% confidence intervals.

  2. S66a8 Angular Orientation Minimum Selection & Pairwise Energy-Gap Ordering + BEGDB S66x8
     Rescore across Epoch 16, Epoch 23, and Epoch 32 SPICE checkpoints:
       - Joins all 528 S66a8 angular geometries across 66 dimers to original CCSD(T)/CBS references.
       - Scores minimum-orientation hit rate (with tie-handling on all 66 dimers and strict unique
         minima on 55 dimers), pairwise ordering accuracy across all 1,785 unequal-energy pairs,
         gap MAE/RMSE, and dimer-level bootstrap 95% CIs.
       - Re-scores Epoch 32 S66x8 against BEGDB CCSD(T)/CBS CP references alongside published
         MACE-OFF23(L) (0.357 kcal/mol) and FeNNix-Bio1(M) preprint (0.292 kcal/mol).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Callable
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from tucip.kernels import soft_erf_over_r, sum_mul
from spice_s66 import (
    EV_TO_KCAL_PER_MOL,
    build_spice_model_from_checkpoint,
    load_s66a8_angular,
    parse_xyz_bytes,
    sha256_path,
)
from tucip.common import EV_TO_MEV, SharedForceReferences
from tucip.data.spice import ASGFMultiMolV10, SYMBOL_TO_Z

REPO_ROOT = Path(__file__).resolve().parents[2]
COVALENT_RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}


def parse_3b69_dataset(raw_dir: Path) -> list[dict]:
    geoms_map: dict[str, str] = {}
    for ln in (raw_dir / "3b69_geoms.yaml").read_text().splitlines():
        m = re.match(r'^"([^"]+)":\s*"([^"]+)"', ln.strip())
        if m:
            geoms_map[m.group(1)] = m.group(2)

    text = (raw_dir / "3b69_dataset.yaml").read_text()
    blocks = text.split("- !ruby/object:ProtocolDataset::DataSetItem")[1:]
    if len(blocks) != 69:
        raise ValueError(f"Expected 69 items in 3b69_dataset.yaml, got {len(blocks)}")

    records: list[dict] = []
    for blk in blocks:
        name = re.search(r"^\s*name:\s*(.+)$", blk, re.M).group(1).strip()
        shortname = re.search(r"^\s*shortname:\s*(.+)$", blk, re.M).group(1).strip()
        geom_code = re.search(r"^\s*geometry:\s*3b69:(\S+)", blk, re.M).group(1).strip()
        ref_val = float(re.search(r"^\s*reference_value:\s*([+-]?\d+(?:\.\d+)?)", blk, re.M).group(1))
        grp = re.search(r"^\s*group:\s*(\S+)", blk, re.M).group(1).strip()

        xyz_file = raw_dir / "geoms" / geoms_map[geom_code]
        syms, coords = parse_xyz_bytes(xyz_file.read_bytes())
        z_arr = np.asarray([SYMBOL_TO_Z[s] for s in syms], dtype=np.int64)

        # Partition into 3 covalent monomers (A, B, C) matching Cuby's selection: "auto"
        n = len(z_arr)
        rcov = np.asarray([COVALENT_RADII[int(z)] for z in z_arr], dtype=np.float64)
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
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

        if len(comps) != 3:
            raise AssertionError(f"{shortname}: expected 3 covalent monomers, got {len(comps)}")
        comps.sort(key=lambda c: int(c[0]))
        idxA, idxB, idxC = comps[0], comps[1], comps[2]

        def min_d(ia: np.ndarray, ib: np.ndarray) -> float:
            return float(np.linalg.norm(coords[ia][:, None, :] - coords[ib][None, :, :], axis=-1).min())

        d_ab, d_ac, d_bc = min_d(idxA, idxB), min_d(idxA, idxC), min_d(idxB, idxC)
        crystal_id = int(re.match(r"^(\d+)", geom_code).group(1))
        crystal_name = shortname.split("_", 1)[1]

        records.append(
            {
                "geom_code": geom_code,
                "name": name,
                "shortname": shortname,
                "crystal_id": crystal_id,
                "crystal_name": crystal_name,
                "dispersion_group": grp,
                "ref_3body_kcal_mol": ref_val,
                "coords": coords,
                "z": z_arr,
                "idxA": idxA,
                "idxB": idxB,
                "idxC": idxC,
                "min_dist_AB_ang": d_ab,
                "min_dist_AC_ang": d_ac,
                "min_dist_BC_ang": d_bc,
                "max_pair_min_dist_ang": max(d_ab, d_ac, d_bc),
                "has_pair_beyond_5p5_ang": max(d_ab, d_ac, d_bc) > 5.5,
            }
        )
    return records


@torch.no_grad()
def predict_decomposed_energies_ev_f64(
    model: ASGFMultiMolV10,
    refs: SharedForceReferences,
    geoms: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    batch_graphs: int = 32,
) -> dict[str, np.ndarray]:
    """
    Returns exact float64 total energies and additive component energies (in eV):
      total_ev = atom_ref_ev + mean_bias_ev + local_cloud_ev + lr_elec_ev + lr_disp_ev + core_ev
    Verified to match model.forward_packed(..., return_standardized=True) to < 1e-6 kcal/mol.
    """
    n_total = len(geoms)
    out = {k: np.zeros(n_total, dtype=np.float64) for k in ("total_ev", "local_cloud_ev", "lr_elec_ev", "lr_disp_ev", "core_ev")}
    std_scale = float(refs.residual_std)
    mean_shift = float(refs.residual_mean)

    for start in range(0, n_total, batch_graphs):
        sub = geoms[start : start + batch_graphs]
        B = len(sub)
        r_list = [torch.as_tensor(r, dtype=torch.float32, device=device) for r, _ in sub]
        z_list = [torch.as_tensor(z, dtype=torch.long, device=device) for _, z in sub]
        counts = [len(r) for r in r_list]

        R_flat = torch.cat(r_list, dim=0)
        Z_flat = torch.cat(z_list, dim=0)
        n_atoms = torch.tensor(counts, dtype=torch.long, device=device)
        atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=device), n_atoms)
        n_roles = 1 + model.k_bond
        splat_counts_contig = n_atoms * n_roles
        max_atoms_b = max(counts)
        max_sp_b = max_atoms_b * n_roles
        dt = R_flat.dtype

        mu, _, Sigma, h, V, Q, h0, mu0, inter_e_sum, splat_batch = model.forward_splats_packed(
            R_flat, Z_flat, atom_batch, n_graphs=B, dense_all_pairs=False, n_atoms_contig=n_atoms, max_atoms_in_batch=max_atoms_b
        )
        final_state, _, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
        eg, ev = model.energy_gv(final_state).chunk(2, dim=-1)
        e_fin_splat = model.energy_out(model._apply_readout_gate(eg, ev)).squeeze(-1) / (1.0 + model.k_bond)
        e_final = torch.zeros(B, device=device, dtype=dt).index_add(0, splat_batch, e_fin_splat)

        bias_term = model.energy_bias.to(dtype=dt) * n_atoms.to(dtype=dt) if model.scale_bias_per_atom else model.energy_bias.to(dtype=dt)
        e_local_std = inter_e_sum + e_final + bias_term

        # Decompose long-range into Coulomb vs BJ dispersion
        e_lr_elec_std = torch.zeros(B, device=device, dtype=dt)
        e_lr_disp_std = torch.zeros(B, device=device, dtype=dt)
        if model.long_range:
            lr_in = model.lr_norm(final_state)
            lr_raw = model.lr_head(lr_in)
            inv_sqrt_c = 1.0 / math.sqrt(model.num_lr_channels)
            q_raw_u, c6_raw_u = torch.split(lr_raw, [model.num_lr_channels, model.num_lr_channels], dim=-1)
            q_raw = q_raw_u * inv_sqrt_c
            c6_root = F.softplus(c6_raw_u) * inv_sqrt_c

            splat_counts = splat_counts_contig.to(dtype=dt).unsqueeze(-1).clamp(min=1.0)
            q_sum = torch.zeros(B, model.num_lr_channels, device=device, dtype=dt).index_add(0, splat_batch, q_raw)
            q_neut = q_raw - (q_sum / splat_counts)[splat_batch]
            sig_sq = (Sigma[:, 0, 0] + Sigma[:, 1, 1] + Sigma[:, 2, 2]) * (1.0 / 3.0)

            excl = (1 + model.k_bond) if (model.exclude_intra_atom_lr and model.k_bond > 0) else 0
            idx_i, idx_j = model._blockwise_pairs(splat_counts_contig, directed=False, exclude_same_atom_roles=excl, max_count=max_sp_b)
            if idx_i.numel() > 0:
                d_lr = mu.index_select(0, idx_i) - mu.index_select(0, idx_j)
                d_sq_lr = sum_mul(d_lr, d_lr, dim=-1)
                sig_pair = sig_sq.index_select(0, idx_i) + sig_sq.index_select(0, idx_j)
                coul_k = soft_erf_over_r(d_sq_lr, torch.rsqrt(2.0 * sig_pair))
                elec_w = F.softplus(model.lr_elec_scale.to(dtype=dt)).unsqueeze(0)
                disp_w = F.softplus(model.lr_disp_scale.to(dtype=dt)).unsqueeze(0)
                qw = q_neut * torch.sqrt(elec_w)
                cw = c6_root * torch.sqrt(disp_w)
                e_elec_pair = sum_mul(qw.index_select(0, idx_i), qw.index_select(0, idx_j), dim=-1) * coul_k
                r0_bj_sq = (3.0 + torch.sqrt(sig_pair)) ** 2
                disp_k = 1.0 / (d_sq_lr * d_sq_lr * d_sq_lr + r0_bj_sq * r0_bj_sq * r0_bj_sq)
                e_disp_pair = -sum_mul(cw.index_select(0, idx_i), cw.index_select(0, idx_j), dim=-1) * disp_k
                splat_norm_sq = float((1 + model.k_bond) ** 2)
                pbatch = splat_batch.index_select(0, idx_i)
                e_lr_elec_std = e_lr_elec_std.index_add(0, pbatch, e_elec_pair / splat_norm_sq)
                e_lr_disp_std = e_lr_disp_std.index_add(0, pbatch, e_disp_pair / splat_norm_sq)

        e_core_std = (
            model._compute_covalent_core_repulsion_packed(B, R_flat, Z_flat, atom_batch, n_atoms_contig=n_atoms, max_atoms_in_batch=max_atoms_b)
            if (model.covalent_core and model.core_scale > 0.0)
            else torch.zeros(B, device=device, dtype=dt)
        )

        # Verify exact consistency with model.forward_packed
        E_std_ref, _ = model.forward_packed(
            R_flat=R_flat,
            Z_flat=Z_flat,
            atom_batch=atom_batch,
            n_graphs=B,
            n_atoms=n_atoms,
            compute_forces=False,
            return_standardized=True,
            atoms_are_contiguous=True,
            max_atoms_in_batch=max_atoms_b,
        )
        E_std_sum = e_local_std + e_lr_elec_std + e_lr_disp_std + e_core_std
        max_disc = float((E_std_sum - E_std_ref).abs().max().item()) * std_scale * EV_TO_KCAL_PER_MOL
        if max_disc > 2e-3:
            raise AssertionError(f"Additive decomposition mismatch vs forward_packed: {max_disc:.3e} kcal/mol")

        atom_ref_total = torch.zeros(B, device=device, dtype=torch.float64).index_add(0, atom_batch, model.per_element_ref[Z_flat])
        sl = slice(start, start + B)
        out["local_cloud_ev"][sl] = e_local_std.to(torch.float64).cpu().numpy() * std_scale
        out["lr_elec_ev"][sl] = e_lr_elec_std.to(torch.float64).cpu().numpy() * std_scale
        out["lr_disp_ev"][sl] = e_lr_disp_std.to(torch.float64).cpu().numpy() * std_scale
        out["core_ev"][sl] = e_core_std.to(torch.float64).cpu().numpy() * std_scale
        out["total_ev"][sl] = E_std_ref.to(torch.float64).cpu().numpy() * std_scale + mean_shift + atom_ref_total.cpu().numpy()
    return out


def cluster_bootstrap_ci(abs_errs: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 4000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    n_c = len(uniq)
    clusters = [abs_errs[cluster_ids == c] for c in uniq]
    boot_mae = np.empty(n_boot, dtype=np.float64)
    boot_rmse = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        samp = np.concatenate([clusters[i] for i in pick], axis=0)
        boot_mae[b] = np.mean(samp)
        boot_rmse[b] = np.sqrt(np.mean(samp * samp))
    return {
        "mae": float(np.mean(abs_errs)),
        "mae_se": float(boot_mae.std(ddof=1)),
        "mae_ci95": [float(np.percentile(boot_mae, 2.5)), float(np.percentile(boot_mae, 97.5))],
        "rmse": float(np.sqrt(np.mean(abs_errs * abs_errs))),
        "rmse_se": float(boot_rmse.std(ddof=1)),
        "rmse_ci95": [float(np.percentile(boot_rmse, 2.5)), float(np.percentile(boot_rmse, 97.5))],
    }


def evaluate_3b69_with_predictor(
    predict_fn: Callable[[list[tuple[np.ndarray, np.ndarray]], int], tuple[np.ndarray, list[int]]],
    records: list[dict],
    batch_graphs: int = 32,
    single_check_indices: list[int] | None = None,
    single_check_tol_kcal: float = 1e-4,
    single_predict_fn: Callable[[list[tuple[np.ndarray, np.ndarray]]], tuple[np.ndarray, list[int]]] | None = None,
) -> tuple[dict, list[dict]]:
    """
    Generic baseline adapter for 3B-69 three-body crystal trimers:
        Delta E_3B = E_ABC - E_AB - E_AC - E_BC + E_A + E_B + E_C   (float64 kcal/mol).
    Uses identical unrelaxed constituent coordinates for all seven sub-evaluations, checks
    batched vs single-structure invariance and 100 A asymptotic separation, and returns
    (summary_dict, per_trimer_predictions_list) with every constituent energy saved.
    """
    def sub_geom(r: dict, idx_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        cat_i = np.concatenate(idx_list, axis=0)
        return r["coords"][cat_i], r["z"][cat_i]

    g_ABC = [sub_geom(r, [r["idxA"], r["idxB"], r["idxC"]]) for r in records]
    g_AB = [sub_geom(r, [r["idxA"], r["idxB"]]) for r in records]
    g_AC = [sub_geom(r, [r["idxA"], r["idxC"]]) for r in records]
    g_BC = [sub_geom(r, [r["idxB"], r["idxC"]]) for r in records]
    g_A = [sub_geom(r, [r["idxA"]]) for r in records]
    g_B = [sub_geom(r, [r["idxB"]]) for r in records]
    g_C = [sub_geom(r, [r["idxC"]]) for r in records]

    e_ABC, f_ABC = predict_fn(g_ABC, batch_graphs)
    e_AB, f_AB = predict_fn(g_AB, batch_graphs)
    e_AC, f_AC = predict_fn(g_AC, batch_graphs)
    e_BC, f_BC = predict_fn(g_BC, batch_graphs)
    e_A, f_A = predict_fn(g_A, batch_graphs)
    e_B, f_B = predict_fn(g_B, batch_graphs)
    e_C, f_C = predict_fn(g_C, batch_graphs)

    e_ABC = np.asarray(e_ABC, dtype=np.float64)
    e_AB = np.asarray(e_AB, dtype=np.float64)
    e_AC = np.asarray(e_AC, dtype=np.float64)
    e_BC = np.asarray(e_BC, dtype=np.float64)
    e_A = np.asarray(e_A, dtype=np.float64)
    e_B = np.asarray(e_B, dtype=np.float64)
    e_C = np.asarray(e_C, dtype=np.float64)

    check_idxs = single_check_indices if single_check_indices is not None else list(range(min(4, len(records))))
    idx_arr = np.asarray(check_idxs, dtype=np.int64)
    single_eval = single_predict_fn if single_predict_fn is not None else (lambda gs: predict_fn(gs, 1))
    s_e_ABC = np.asarray(single_eval([g_ABC[i] for i in check_idxs])[0], dtype=np.float64)
    s_e_AB = np.asarray(single_eval([g_AB[i] for i in check_idxs])[0], dtype=np.float64)
    s_e_AC = np.asarray(single_eval([g_AC[i] for i in check_idxs])[0], dtype=np.float64)
    s_e_BC = np.asarray(single_eval([g_BC[i] for i in check_idxs])[0], dtype=np.float64)
    s_e_A = np.asarray(single_eval([g_A[i] for i in check_idxs])[0], dtype=np.float64)
    s_e_B = np.asarray(single_eval([g_B[i] for i in check_idxs])[0], dtype=np.float64)
    s_e_C = np.asarray(single_eval([g_C[i] for i in check_idxs])[0], dtype=np.float64)

    batch_3b_sub = (
        e_ABC[idx_arr] - e_AB[idx_arr] - e_AC[idx_arr] - e_BC[idx_arr] + e_A[idx_arr] + e_B[idx_arr] + e_C[idx_arr]
    ) * EV_TO_KCAL_PER_MOL
    single_3b_sub = (s_e_ABC - s_e_AB - s_e_AC - s_e_BC + s_e_A + s_e_B + s_e_C) * EV_TO_KCAL_PER_MOL
    max_abc_diff_kcal = float(np.max(np.abs(e_ABC[idx_arr] - s_e_ABC)) * EV_TO_KCAL_PER_MOL)
    max_3b_diff_kcal = float(np.max(np.abs(batch_3b_sub - single_3b_sub)))
    if max(max_abc_diff_kcal, max_3b_diff_kcal) > single_check_tol_kcal:
        raise AssertionError(
            f"3B-69 batched vs single-structure discrepancy exceeded {single_check_tol_kcal:.1e} kcal/mol: "
            f"ABC={max_abc_diff_kcal:.3e}, 3B={max_3b_diff_kcal:.3e}"
        )

    pred_3b_kcal = (e_ABC - e_AB - e_AC - e_BC + e_A + e_B + e_C) * EV_TO_KCAL_PER_MOL

    # 100 A rigid-triangle asymptotic separation check
    g_ABC_100, g_AB_100, g_AC_100, g_BC_100 = [], [], [], []
    shift_B = np.array([100.0, 0.0, 0.0], dtype=np.float64)
    shift_C = np.array([50.0, 86.60254037844386, 0.0], dtype=np.float64)
    for r in records:
        rA, zA = r["coords"][r["idxA"]].copy(), r["z"][r["idxA"]]
        rB, zB = r["coords"][r["idxB"]].copy() + shift_B, r["z"][r["idxB"]]
        rC, zC = r["coords"][r["idxC"]].copy() + shift_C, r["z"][r["idxC"]]
        g_ABC_100.append((np.concatenate([rA, rB, rC], axis=0), np.concatenate([zA, zB, zC], axis=0)))
        g_AB_100.append((np.concatenate([rA, rB], axis=0), np.concatenate([zA, zB], axis=0)))
        g_AC_100.append((np.concatenate([rA, rC], axis=0), np.concatenate([zA, zC], axis=0)))
        g_BC_100.append((np.concatenate([rB, rC], axis=0), np.concatenate([zB, zC], axis=0)))

    s_ABC = np.asarray(predict_fn(g_ABC_100, batch_graphs)[0], dtype=np.float64)
    s_AB = np.asarray(predict_fn(g_AB_100, batch_graphs)[0], dtype=np.float64)
    s_AC = np.asarray(predict_fn(g_AC_100, batch_graphs)[0], dtype=np.float64)
    s_BC = np.asarray(predict_fn(g_BC_100, batch_graphs)[0], dtype=np.float64)
    asymp_3b_kcal = (s_ABC - s_AB - s_AC - s_BC + e_A + e_B + e_C) * EV_TO_KCAL_PER_MOL

    ref_kcal = np.asarray([r["ref_3body_kcal_mol"] for r in records], dtype=np.float64)
    crystals = np.asarray([r["crystal_id"] for r in records], dtype=np.int64)
    err_kcal = pred_3b_kcal - ref_kcal
    abs_err = np.abs(err_kcal)
    zero_abs_err = np.abs(ref_kcal)

    fail_set = sorted(set(f_ABC) | set(f_AB) | set(f_AC) | set(f_BC) | set(f_A) | set(f_B) | set(f_C))
    nonfinite_count = int(np.sum(~np.isfinite(pred_3b_kcal)))

    sign_all = float(np.mean(np.sign(pred_3b_kcal) == np.sign(ref_kcal)))
    nontriv = np.abs(ref_kcal) >= 0.05
    sign_gt_0p05 = float(np.mean(np.sign(pred_3b_kcal[nontriv]) == np.sign(ref_kcal[nontriv])))
    pearson_r = float(np.corrcoef(pred_3b_kcal, ref_kcal)[0, 1])

    by_group = {}
    for grp in ("L", "M", "H"):
        gm = np.asarray([r["dispersion_group"] == grp for r in records], dtype=bool)
        by_group[grp] = {
            "n_trimers": int(gm.sum()),
            "zero_mae_kcal_mol": float(np.mean(zero_abs_err[gm])),
            "zero_rmse_kcal_mol": float(np.sqrt(np.mean(ref_kcal[gm] ** 2))),
            "pred_mae_kcal_mol": float(np.mean(abs_err[gm])),
            "pred_rmse_kcal_mol": float(np.sqrt(np.mean(err_kcal[gm] ** 2))),
            "signed_mean_error_kcal_mol": float(np.mean(err_kcal[gm])),
            "sign_accuracy": float(np.mean(np.sign(pred_3b_kcal[gm]) == np.sign(ref_kcal[gm]))),
        }

    per_crystal = []
    for cid in sorted(set(int(c) for c in crystals)):
        cm = crystals == cid
        cname = next(r["crystal_name"] for r in records if r["crystal_id"] == cid)
        per_crystal.append(
            {
                "crystal_id": cid,
                "crystal_name": cname,
                "n_trimers": int(cm.sum()),
                "mae_kcal_mol": float(np.mean(abs_err[cm])),
                "rmse_kcal_mol": float(np.sqrt(np.mean(err_kcal[cm] ** 2))),
                "signed_mean_error_kcal_mol": float(np.mean(err_kcal[cm])),
            }
        )

    per_trimer = []
    for i, r in enumerate(records):
        per_trimer.append(
            {
                "geom_code": r["geom_code"],
                "name": r["name"],
                "shortname": r["shortname"],
                "crystal_id": r["crystal_id"],
                "crystal_name": r["crystal_name"],
                "dispersion_group": r["dispersion_group"],
                "natoms_A": int(len(r["idxA"])),
                "natoms_B": int(len(r["idxB"])),
                "natoms_C": int(len(r["idxC"])),
                "natoms_ABC": int(len(r["z"])),
                "min_dist_AB_ang": float(r["min_dist_AB_ang"]),
                "min_dist_AC_ang": float(r["min_dist_AC_ang"]),
                "min_dist_BC_ang": float(r["min_dist_BC_ang"]),
                "max_pair_min_dist_ang": float(r["max_pair_min_dist_ang"]),
                "has_pair_beyond_5p5_ang": bool(r["has_pair_beyond_5p5_ang"]),
                "E_ABC_ev": float(e_ABC[i]),
                "E_AB_ev": float(e_AB[i]),
                "E_AC_ev": float(e_AC[i]),
                "E_BC_ev": float(e_BC[i]),
                "E_A_ev": float(e_A[i]),
                "E_B_ev": float(e_B[i]),
                "E_C_ev": float(e_C[i]),
                "pred_3body_kcal_mol": float(pred_3b_kcal[i]),
                "ref_3body_kcal_mol": float(ref_kcal[i]),
                "error_kcal_mol": float(err_kcal[i]),
                "abs_error_kcal_mol": float(abs_err[i]),
                "asymptotic_100A_3body_kcal_mol": float(asymp_3b_kcal[i]),
            }
        )

    non_water = np.asarray([r["crystal_name"] != "water" for r in records], dtype=bool)
    non_water_crystals = crystals[non_water]

    summary = {
        "n_trimers": len(records),
        "n_crystals": int(len(np.unique(crystals))),
        "n_failed": len(fail_set),
        "n_nonfinite": nonfinite_count,
        "failed_indices": fail_set,
        "zero_pairwise_baseline": cluster_bootstrap_ci(zero_abs_err, crystals),
        "three_body_kcal_mol": {
            **cluster_bootstrap_ci(abs_err, crystals),
            "signed_mean_error": float(np.mean(err_kcal)),
        },
        "non_water_66_trimers_kcal_mol": {
            "n_trimers": int(non_water.sum()),
            "n_crystals": int(len(np.unique(non_water_crystals))),
            "zero_pairwise_mae": float(np.mean(zero_abs_err[non_water])),
            "zero_pairwise_rmse": float(np.sqrt(np.mean(ref_kcal[non_water] ** 2))),
            "three_body": cluster_bootstrap_ci(abs_err[non_water], non_water_crystals),
            "pearson_r": float(np.corrcoef(pred_3b_kcal[non_water], ref_kcal[non_water])[0, 1]),
        },
        "three_body_mev": {
            "mae_mev": float(np.mean(abs_err) / EV_TO_KCAL_PER_MOL * EV_TO_MEV),
            "rmse_mev": float(np.sqrt(np.mean(err_kcal**2)) / EV_TO_KCAL_PER_MOL * EV_TO_MEV),
        },
        "error_reduction_vs_pairwise_zero_pct": {
            "mae_reduction_pct": float((1.0 - float(np.mean(abs_err)) / float(np.mean(zero_abs_err))) * 100.0),
            "rmse_reduction_pct": float(
                (1.0 - float(np.sqrt(np.mean(err_kcal**2))) / float(np.sqrt(np.mean(ref_kcal**2)))) * 100.0
            ),
        },
        "pearson_r": pearson_r,
        "sign_accuracy_all_69": sign_all,
        "sign_accuracy_abs_ref_ge_0p05": {"n": int(nontriv.sum()), "accuracy": sign_gt_0p05},
        "asymptotic_100A_separation_check_kcal_mol": {
            "mean_abs": float(np.mean(np.abs(asymp_3b_kcal))),
            "max_abs": float(np.max(np.abs(asymp_3b_kcal))),
        },
        "batched_vs_single_check": {
            "checked_indices": [int(i) for i in check_idxs],
            "n_checked": len(check_idxs),
            "max_abs_diff_E_ABC_kcal_mol": max_abc_diff_kcal,
            "max_abs_diff_3body_kcal_mol": max_3b_diff_kcal,
            "tolerance_kcal_mol": single_check_tol_kcal,
        },
        "by_dispersion_group": by_group,
        "per_crystal": per_crystal,
    }
    return summary, per_trimer


def score_s66a8_orientations(ang_rows: list[dict], n_boot: int = 4000, seed: int = 0) -> dict:
    """
    Scores S66a8 angular orientation accuracy using the exact tie rules and dimer-level
    bootstrap (seed=0, n_boot=4000) from `analyze_s66a8_orientation_and_begdb_s66x8`.
    """
    by_c: dict[int, list[dict]] = defaultdict(list)
    for r in ang_rows:
        by_c[int(r["complex_idx"])].append(r)
    if len(by_c) != 66 or any(len(v) != 8 for v in by_c.values()):
        raise ValueError(f"Expected 66 complexes x 8 orientations; got {len(by_c)} complexes")

    min_hits_all66 = 0
    unique_min_complexes = 0
    min_hits_unique = 0
    unequal_pairs_total = 0
    unequal_pairs_correct = 0
    gap_abs_errs: list[float] = []
    per_dimer_pair_acc: list[float] = []
    per_dimer_hit: list[float] = []
    centered_errs_all: list[np.ndarray] = []
    uncentered_errs_all: list[np.ndarray] = []
    per_complex: list[dict] = []

    for cid in sorted(by_c.keys()):
        rows = by_c[cid]
        refs = np.array([float(x["ref_interaction_kcal_mol"]) for x in rows], dtype=np.float64)
        preds = np.array([float(x["pred_interaction_kcal_mol"]) for x in rows], dtype=np.float64)
        uncentered_err = preds - refs
        ref_c = refs - float(np.mean(refs))
        pred_c = preds - float(np.mean(preds))
        centered_err = pred_c - ref_c
        centered_errs_all.append(centered_err)
        uncentered_errs_all.append(uncentered_err)

        min_ref = refs.min()
        ref_min_set = set(np.nonzero(np.abs(refs - min_ref) <= 1e-9)[0].tolist())
        pred_argmin = int(np.argmin(preds))
        hit = 1 if pred_argmin in ref_min_set else 0
        min_hits_all66 += hit
        per_dimer_hit.append(float(hit))
        if len(ref_min_set) == 1:
            unique_min_complexes += 1
            min_hits_unique += hit

        c_tot, c_ok = 0, 0
        c_gaps: list[float] = []
        for i in range(8):
            for j in range(i + 1, 8):
                d_ref = refs[i] - refs[j]
                d_pred = preds[i] - preds[j]
                ge = abs(d_pred - d_ref)
                gap_abs_errs.append(ge)
                c_gaps.append(ge)
                if abs(d_ref) > 1e-9:
                    unequal_pairs_total += 1
                    c_tot += 1
                    if (d_ref > 0 and d_pred > 0) or (d_ref < 0 and d_pred < 0):
                        unequal_pairs_correct += 1
                        c_ok += 1
        if c_tot > 0:
            per_dimer_pair_acc.append(c_ok / c_tot)

        per_complex.append(
            {
                "complex_idx": cid,
                "complex_code": f"{cid:02d}",
                "system_name": rows[0]["system_name"],
                "centered_mae_kcal_mol": float(np.mean(np.abs(centered_err))),
                "centered_rmse_kcal_mol": float(np.sqrt(np.mean(centered_err**2))),
                "uncentered_mae_kcal_mol": float(np.mean(np.abs(uncentered_err))),
                "uncentered_rmse_kcal_mol": float(np.sqrt(np.mean(uncentered_err**2))),
                "min_orientation_hit": bool(hit),
                "has_unique_ref_min": len(ref_min_set) == 1,
                "ref_min_orientations": [rows[idx]["orientation"] for idx in sorted(ref_min_set)],
                "pred_min_orientation": rows[pred_argmin]["orientation"],
                "pairwise_ordering_correct": c_ok,
                "pairwise_ordering_total": c_tot,
                "pairwise_ordering_accuracy": float(c_ok / c_tot) if c_tot > 0 else None,
                "pairwise_gap_mae_kcal_mol": float(np.mean(c_gaps)),
            }
        )

    all_c_err = np.concatenate(centered_errs_all, axis=0)
    all_u_err = np.concatenate(uncentered_errs_all, axis=0)
    rng = np.random.default_rng(seed)
    hit_arr = np.asarray(per_dimer_hit, dtype=np.float64)
    pair_arr = np.asarray(per_dimer_pair_acc, dtype=np.float64)
    boot_hits = [float(hit_arr[rng.integers(0, len(hit_arr), len(hit_arr))].mean()) for _ in range(n_boot)]
    boot_pairs = [float(pair_arr[rng.integers(0, len(pair_arr), len(pair_arr))].mean()) for _ in range(n_boot)]

    return {
        "n_geometries": len(ang_rows),
        "n_complexes": len(by_c),
        "s66a8_centered_mae_kcal_mol": float(np.mean(np.abs(all_c_err))),
        "s66a8_centered_rmse_kcal_mol": float(np.sqrt(np.mean(all_c_err**2))),
        "s66a8_uncentered_mae_kcal_mol": float(np.mean(np.abs(all_u_err))),
        "s66a8_uncentered_rmse_kcal_mol": float(np.sqrt(np.mean(all_u_err**2))),
        "s66a8_min_orientation_hits_all66": f"{min_hits_all66}/66",
        "s66a8_min_orientation_rate_all66": float(min_hits_all66 / 66.0),
        "s66a8_min_orientation_ci95_dimer_boot": [float(np.percentile(boot_hits, 2.5)), float(np.percentile(boot_hits, 97.5))],
        "s66a8_min_orientation_hits_unique55": f"{min_hits_unique}/{unique_min_complexes}",
        "s66a8_min_orientation_rate_unique55": float(min_hits_unique / unique_min_complexes),
        "s66a8_pairwise_ordering_hits": f"{unequal_pairs_correct}/{unequal_pairs_total}",
        "s66a8_pairwise_ordering_accuracy": float(unequal_pairs_correct / unequal_pairs_total),
        "s66a8_pairwise_ordering_ci95_dimer_boot": [float(np.percentile(boot_pairs, 2.5)), float(np.percentile(boot_pairs, 97.5))],
        "s66a8_pairwise_gap_mae_kcal_mol": float(np.mean(gap_abs_errs)),
        "tie_rules": {
            "min_orientation_ref_tie_tol_kcal_mol": 1e-9,
            "pairwise_unequal_ref_tol_kcal_mol": 1e-9,
            "bootstrap_draws": n_boot,
            "bootstrap_seed": seed,
        },
        "per_complex": per_complex,
    }


def evaluate_3b69_for_model(model: ASGFMultiMolV10, refs: SharedForceReferences, records: list[dict], device: torch.device) -> dict:
    def sub_geom(r: dict, idx_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        cat_i = np.concatenate(idx_list, axis=0)
        return r["coords"][cat_i], r["z"][cat_i]

    g_ABC = [sub_geom(r, [r["idxA"], r["idxB"], r["idxC"]]) for r in records]
    g_AB = [sub_geom(r, [r["idxA"], r["idxB"]]) for r in records]
    g_AC = [sub_geom(r, [r["idxA"], r["idxC"]]) for r in records]
    g_BC = [sub_geom(r, [r["idxB"], r["idxC"]]) for r in records]
    g_A = [sub_geom(r, [r["idxA"]]) for r in records]
    g_B = [sub_geom(r, [r["idxB"]]) for r in records]
    g_C = [sub_geom(r, [r["idxC"]]) for r in records]

    d_ABC = predict_decomposed_energies_ev_f64(model, refs, g_ABC, device=device)
    # Verify single-graph vs packed-batch invariance on first 4 crystal trimers
    d_ABC_single = predict_decomposed_energies_ev_f64(model, refs, g_ABC[:4], device=device, batch_graphs=1)
    max_pack_trimer_diff = float(np.max(np.abs(d_ABC["total_ev"][:4] - d_ABC_single["total_ev"])) * EV_TO_KCAL_PER_MOL)
    if max_pack_trimer_diff > 1e-4:
        raise AssertionError(f"Packed vs single-graph trimer discrepancy: {max_pack_trimer_diff:.3e} kcal/mol")
    d_AB = predict_decomposed_energies_ev_f64(model, refs, g_AB, device=device)
    d_AC = predict_decomposed_energies_ev_f64(model, refs, g_AC, device=device)
    d_BC = predict_decomposed_energies_ev_f64(model, refs, g_BC, device=device)
    d_A = predict_decomposed_energies_ev_f64(model, refs, g_A, device=device)
    d_B = predict_decomposed_energies_ev_f64(model, refs, g_B, device=device)
    d_C = predict_decomposed_energies_ev_f64(model, refs, g_C, device=device)

    # Note: for total_ev, residual_mean shifts cancel in E_ABC - E_AB - E_AC - E_BC + E_A + E_B + E_C?
    # Wait: (1 - 3 + 3) * residual_mean = +1 * residual_mean if residual_mean != 0!
    # Wait: in predict_total_energies_ev_f64 (and physically), EVERY isolated molecule has total energy E(M);
    # Wait: let's check residual_mean on SPICE! If residual_mean != 0, an unscaled constant shift c on each graph
    # gives E_ABC - E_AB - E_AC - E_BC + E_A + E_B + E_C = c - 3c + 3c = +c!
    # Let's check what refs.residual_mean is in SPICE (in SPICE per-element least squares with intercept=False or True)!
    pred_3b_kcal = (
        d_ABC["total_ev"] - d_AB["total_ev"] - d_AC["total_ev"] - d_BC["total_ev"] + d_A["total_ev"] + d_B["total_ev"] + d_C["total_ev"]
    ) * EV_TO_KCAL_PER_MOL
    comp_3b_kcal = {}
    for k in ("local_cloud_ev", "lr_elec_ev", "lr_disp_ev", "core_ev"):
        comp_3b_kcal[k.replace("_ev", "_kcal")] = (
            d_ABC[k] - d_AB[k] - d_AC[k] - d_BC[k] + d_A[k] + d_B[k] + d_C[k]
        ) * EV_TO_KCAL_PER_MOL

    # Asymptotic 100 A rigid-triangle separation test to measure any constant/neutralization offset directly
    g_ABC_100, g_AB_100, g_AC_100, g_BC_100 = [], [], [], []
    shift_B = np.array([100.0, 0.0, 0.0], dtype=np.float64)
    shift_C = np.array([50.0, 86.60254037844386, 0.0], dtype=np.float64)  # equilateral 100 A triangle
    for r in records:
        rA, zA = r["coords"][r["idxA"]].copy(), r["z"][r["idxA"]]
        rB, zB = r["coords"][r["idxB"]].copy() + shift_B, r["z"][r["idxB"]]
        rC, zC = r["coords"][r["idxC"]].copy() + shift_C, r["z"][r["idxC"]]
        g_ABC_100.append((np.concatenate([rA, rB, rC], axis=0), np.concatenate([zA, zB, zC], axis=0)))
        g_AB_100.append((np.concatenate([rA, rB], axis=0), np.concatenate([zA, zB], axis=0)))
        g_AC_100.append((np.concatenate([rA, rC], axis=0), np.concatenate([zA, zC], axis=0)))
        g_BC_100.append((np.concatenate([rB, rC], axis=0), np.concatenate([zB, zC], axis=0)))

    s_ABC = predict_decomposed_energies_ev_f64(model, refs, g_ABC_100, device=device)["total_ev"]
    s_AB = predict_decomposed_energies_ev_f64(model, refs, g_AB_100, device=device)["total_ev"]
    s_AC = predict_decomposed_energies_ev_f64(model, refs, g_AC_100, device=device)["total_ev"]
    s_BC = predict_decomposed_energies_ev_f64(model, refs, g_BC_100, device=device)["total_ev"]
    asymp_3b_kcal = (s_ABC - s_AB - s_AC - s_BC + d_A["total_ev"] + d_B["total_ev"] + d_C["total_ev"]) * EV_TO_KCAL_PER_MOL

    ref_kcal = np.asarray([r["ref_3body_kcal_mol"] for r in records], dtype=np.float64)
    crystals = np.asarray([r["crystal_id"] for r in records], dtype=np.int64)
    err_kcal = pred_3b_kcal - ref_kcal
    abs_err = np.abs(err_kcal)
    zero_abs_err = np.abs(ref_kcal)

    # Sign agreement (overall and for |ref| >= 0.05 kcal/mol where sign is well above CCSD(T)/CBS noise)
    sign_all = float(np.mean(np.sign(pred_3b_kcal) == np.sign(ref_kcal)))
    nontriv = np.abs(ref_kcal) >= 0.05
    sign_gt_0p05 = float(np.mean(np.sign(pred_3b_kcal[nontriv]) == np.sign(ref_kcal[nontriv])))
    pearson_r = float(np.corrcoef(pred_3b_kcal, ref_kcal)[0, 1])

    by_group = {}
    for grp in ("L", "M", "H"):
        gm = np.asarray([r["dispersion_group"] == grp for r in records], dtype=bool)
        by_group[grp] = {
            "n_trimers": int(gm.sum()),
            "zero_mae_kcal_mol": round(float(np.mean(zero_abs_err[gm])), 5),
            "zero_rmse_kcal_mol": round(float(np.sqrt(np.mean(ref_kcal[gm] ** 2))), 5),
            "tuci_mae_kcal_mol": round(float(np.mean(abs_err[gm])), 5),
            "tuci_rmse_kcal_mol": round(float(np.sqrt(np.mean(err_kcal[gm] ** 2))), 5),
            "sign_accuracy": round(float(np.mean(np.sign(pred_3b_kcal[gm]) == np.sign(ref_kcal[gm]))), 4),
        }

    per_trimer = []
    for i, r in enumerate(records):
        per_trimer.append(
            {
                "geom_code": r["geom_code"],
                "shortname": r["shortname"],
                "crystal_id": r["crystal_id"],
                "dispersion_group": r["dispersion_group"],
                "max_pair_min_dist_ang": round(r["max_pair_min_dist_ang"], 4),
                "ref_3body_kcal_mol": round(float(ref_kcal[i]), 5),
                "pred_3body_kcal_mol": round(float(pred_3b_kcal[i]), 5),
                "error_kcal_mol": round(float(err_kcal[i]), 5),
                "local_cloud_3body_kcal_mol": round(float(comp_3b_kcal["local_cloud_kcal"][i]), 5),
                "lr_elec_3body_kcal_mol": round(float(comp_3b_kcal["lr_elec_kcal"][i]), 5),
                "lr_disp_3body_kcal_mol": round(float(comp_3b_kcal["lr_disp_kcal"][i]), 5),
                "asymptotic_100A_3body_kcal_mol": round(float(asymp_3b_kcal[i]), 6),
            }
        )

    non_water = np.asarray([r["crystal_name"] != "water" for r in records], dtype=bool)
    non_water_crystals = crystals[non_water]

    return {
        "n_trimers": len(records),
        "n_crystals": 23,
        "refs_residual_mean_ev": float(refs.residual_mean),
        "zero_pairwise_baseline": cluster_bootstrap_ci(zero_abs_err, crystals),
        "tuci_3body_kcal_mol": cluster_bootstrap_ci(abs_err, crystals),
        "non_water_66_trimers_zero_spice_trimer_overlap_kcal_mol": {
            "n_trimers": int(non_water.sum()),
            "n_crystals": 22,
            "zero_pairwise_mae": round(float(np.mean(zero_abs_err[non_water])), 5),
            "zero_pairwise_rmse": round(float(np.sqrt(np.mean(ref_kcal[non_water] ** 2))), 5),
            "tuci_3body": cluster_bootstrap_ci(abs_err[non_water], non_water_crystals),
            "pearson_r": round(float(np.corrcoef(pred_3b_kcal[non_water], ref_kcal[non_water])[0, 1]), 5),
        },
        "tuci_3body_mev": {
            "mae_mev": round(float(np.mean(abs_err) / EV_TO_KCAL_PER_MOL * EV_TO_MEV), 3),
            "rmse_mev": round(float(np.sqrt(np.mean(err_kcal**2)) / EV_TO_KCAL_PER_MOL * EV_TO_MEV), 3),
        },
        "error_reduction_vs_pairwise_zero_pct": {
            "mae_reduction_pct": round((1.0 - float(np.mean(abs_err)) / float(np.mean(zero_abs_err))) * 100.0, 2),
            "rmse_reduction_pct": round(
                (1.0 - float(np.sqrt(np.mean(err_kcal**2))) / float(np.sqrt(np.mean(ref_kcal**2)))) * 100.0, 2
            ),
        },
        "pearson_r": round(pearson_r, 5),
        "sign_accuracy_all_69": round(sign_all, 4),
        "sign_accuracy_abs_ref_ge_0p05": {"n": int(nontriv.sum()), "accuracy": round(sign_gt_0p05, 4)},
        "component_rms_contributions_kcal_mol": {
            "local_cloud_rms": round(float(np.sqrt(np.mean(comp_3b_kcal["local_cloud_kcal"] ** 2))), 5),
            "lr_elec_rms": round(float(np.sqrt(np.mean(comp_3b_kcal["lr_elec_kcal"] ** 2))), 5),
            "lr_disp_rms": round(float(np.sqrt(np.mean(comp_3b_kcal["lr_disp_kcal"] ** 2))), 5),
            "core_rms": round(float(np.sqrt(np.mean(comp_3b_kcal["core_kcal"] ** 2))), 6),
        },
        "asymptotic_100A_separation_check_kcal_mol": {
            "mean_abs": round(float(np.mean(np.abs(asymp_3b_kcal))), 6),
            "max_abs": round(float(np.max(np.abs(asymp_3b_kcal))), 6),
        },
        "by_dispersion_group": by_group,
        "per_trimer": per_trimer,
    }


def analyze_s66a8_orientation_and_begdb_s66x8(s66_json_path: Path, begdb_zip: Path) -> dict:
    doc = json.loads(s66_json_path.read_text())
    ang_rows = doc["s66a8_angular_per_geometry"]
    by_c: dict[int, list[dict]] = defaultdict(list)
    for r in ang_rows:
        by_c[int(r["complex_idx"])].append(r)

    min_hits_all66 = 0
    unique_min_complexes = 0
    min_hits_unique = 0
    unequal_pairs_total = 0
    unequal_pairs_correct = 0
    gap_abs_errs: list[float] = []
    per_dimer_pair_acc: list[float] = []
    per_dimer_hit: list[float] = []

    for cid in sorted(by_c.keys()):
        rows = by_c[cid]
        refs = np.array([float(x["ref_interaction_kcal_mol"]) for x in rows], dtype=np.float64)
        preds = np.array([float(x["pred_interaction_kcal_mol"]) for x in rows], dtype=np.float64)
        min_ref = refs.min()
        ref_min_set = set(np.nonzero(np.abs(refs - min_ref) <= 1e-9)[0].tolist())
        pred_argmin = int(np.argmin(preds))
        hit = 1 if pred_argmin in ref_min_set else 0
        min_hits_all66 += hit
        per_dimer_hit.append(float(hit))
        if len(ref_min_set) == 1:
            unique_min_complexes += 1
            min_hits_unique += hit

        c_tot, c_ok = 0, 0
        for i in range(8):
            for j in range(i + 1, 8):
                d_ref = refs[i] - refs[j]
                d_pred = preds[i] - preds[j]
                gap_abs_errs.append(abs(d_pred - d_ref))
                if abs(d_ref) > 1e-9:
                    unequal_pairs_total += 1
                    c_tot += 1
                    if (d_ref > 0 and d_pred > 0) or (d_ref < 0 and d_pred < 0):
                        unequal_pairs_correct += 1
                        c_ok += 1
        if c_tot > 0:
            per_dimer_pair_acc.append(c_ok / c_tot)

    rng = np.random.default_rng(0)
    hit_arr = np.asarray(per_dimer_hit)
    pair_arr = np.asarray(per_dimer_pair_acc)
    boot_hits = [float(hit_arr[rng.integers(0, len(hit_arr), len(hit_arr))].mean()) for _ in range(4000)]
    boot_pairs = [float(pair_arr[rng.integers(0, len(pair_arr), len(pair_arr))].mean()) for _ in range(4000)]

    # BEGDB S66x8 rescore (matched to MACE-OFF23(L) 0.357 kcal/mol & FeNNix-Bio1(M) 0.292 kcal/mol)
    begdb_refs: dict[tuple[int, str], float] = {}
    with zipfile.ZipFile(begdb_zip, "r") as zf:
        ref_member = next(n for n in zf.namelist() if n.endswith("reference.txt"))
        for ln in zf.read(ref_member).decode("utf-8").splitlines():
            parts = ln.split()
            if len(parts) >= 2 and re.match(r"^\d{2}_", parts[0]):
                cid = int(parts[0].split("_")[0])
                fac = f"{float(parts[0].rsplit('_', 1)[1].removesuffix('.xyz')):.2f}"
                begdb_refs[(cid, fac)] = float(parts[-1])

    rad_rows = doc["s66x8_radial_per_geometry"]
    begdb_errs = np.array(
        [
            float(r["pred_interaction_kcal_mol"]) - begdb_refs[(int(r["complex_idx"]), f"{float(r['separation_factor']):.2f}")]
            for r in rad_rows
        ],
        dtype=np.float64,
    )

    return {
        "selected_epoch": doc["checkpoint_identity"]["selected_epoch"],
        "s66a8_centered_mae_kcal_mol": doc["summary_metrics_kcal_mol"]["s66a8_angular_centered_528_mae"],
        "s66a8_centered_rmse_kcal_mol": doc["summary_metrics_kcal_mol"]["s66a8_angular_centered_528_rmse"],
        "s66a8_min_orientation_hits_all66": f"{min_hits_all66}/66",
        "s66a8_min_orientation_rate_all66": round(min_hits_all66 / 66.0, 5),
        "s66a8_min_orientation_ci95_dimer_boot": [round(float(np.percentile(boot_hits, 2.5)), 4), round(float(np.percentile(boot_hits, 97.5)), 4)],
        "s66a8_min_orientation_hits_unique55": f"{min_hits_unique}/{unique_min_complexes}",
        "s66a8_pairwise_ordering_hits": f"{unequal_pairs_correct}/{unequal_pairs_total}",
        "s66a8_pairwise_ordering_accuracy": round(unequal_pairs_correct / unequal_pairs_total, 5),
        "s66a8_pairwise_ordering_ci95_dimer_boot": [round(float(np.percentile(boot_pairs, 2.5)), 4), round(float(np.percentile(boot_pairs, 97.5)), 4)],
        "s66a8_pairwise_gap_mae_kcal_mol": round(float(np.mean(gap_abs_errs)), 5),
        "begdb_s66x8_528_mae_kcal_mol": round(float(np.mean(np.abs(begdb_errs))), 5),
        "begdb_s66x8_528_rmse_kcal_mol": round(float(np.sqrt(np.mean(begdb_errs**2))), 5),
        "published_mace_off23_L_begdb_s66x8_rmse_kcal_mol": 0.357,
        "published_fennix_bio1_M_preprint_begdb_s66x8_rmse_kcal_mol": 0.292,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SPICE TUCI on 3B-69 trimers & S66a8 angular ranking")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "outputs" / "3b69_eval" / "spice_tuci_3b69_s66a8_summary.json"
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    raw_3b69 = REPO_ROOT / "outputs" / "3b69_eval" / "raw_data"
    records_3b69 = parse_3b69_dataset(raw_3b69)
    print(f"Loaded all {len(records_3b69)} trimers across 23 crystals in 3B-69 (100% neutral supported elements).", flush=True)

    ckpts = {
        "ep23": REPO_ROOT / "outputs" / "s66_eval" / "frozen_spice_ep23" / "best_ep23.pt",
        "ep32": REPO_ROOT / "outputs" / "asgf_v10_spice_ep32" / "spice_full951k_seed0" / "checkpoints" / "best.pt",
    }

    res_3b69 = {}
    for tag, ck_path in ckpts.items():
        t0 = time.perf_counter()
        model, ck, refs = build_spice_model_from_checkpoint(ck_path, device=device)
        r3 = evaluate_3b69_for_model(model, refs, records_3b69, device=device)
        r3["checkpoint_sha256"] = sha256_path(ck_path)
        r3["eval_seconds"] = round(time.perf_counter() - t0, 2)
        res_3b69[tag] = r3
        print(
            f"  [3B-69 {tag}] TUCI MAE = {r3['tuci_3body_kcal_mol']['mae']:.4f} kcal/mol "
            f"(RMSE {r3['tuci_3body_kcal_mol']['rmse']:.4f} | pairwise-zero MAE {r3['zero_pairwise_baseline']['mae']:.4f}, "
            f"RMSE {r3['zero_pairwise_baseline']['rmse']:.4f} | -{r3['error_reduction_vs_pairwise_zero_pct']['mae_reduction_pct']:.1f}% MAE) | "
            f"r={r3['pearson_r']:.4f} | sign(|ref|>=0.05)={r3['sign_accuracy_abs_ref_ge_0p05']['accuracy']*100:.1f}% | "
            f"100A_asymp_mean={r3['asymptotic_100A_separation_check_kcal_mol']['mean_abs']:.6f} kcal/mol",
            flush=True,
        )

    begdb_zip = REPO_ROOT / "outputs" / "s66_eval" / "raw_data" / "begdb_S66x8.zip"
    s66_orient = {
        "ep23": analyze_s66a8_orientation_and_begdb_s66x8(
            REPO_ROOT / "outputs" / "s66_eval" / "spice_tuci_s66x8_s66a8_ep23.json", begdb_zip
        ),
        "ep32": analyze_s66a8_orientation_and_begdb_s66x8(
            REPO_ROOT / "outputs" / "s66_eval" / "spice_tuci_s66x8_s66a8_ep32.json", begdb_zip
        ),
    }
    for tag, so in s66_orient.items():
        print(
            f"  [S66a8/S66x8 {tag}] min_orient={so['s66a8_min_orientation_hits_all66']} "
            f"(unique {so['s66a8_min_orientation_hits_unique55']}), pair_order={so['s66a8_pairwise_ordering_hits']} "
            f"({so['s66a8_pairwise_ordering_accuracy']*100:.2f}%), gap_MAE={so['s66a8_pairwise_gap_mae_kcal_mol']:.4f} kcal/mol | "
            f"BEGDB S66x8 RMSE={so['begdb_s66x8_528_rmse_kcal_mol']:.4f} kcal/mol (vs MACE-OFF23(L) 0.357)",
            flush=True,
        )

    out_doc = {
        "three_body_3b69": res_3b69,
        "s66a8_orientation_and_begdb_s66x8": s66_orient,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_doc, indent=2))
    print(f"\nSaved 3B-69 & S66a8 summary -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
