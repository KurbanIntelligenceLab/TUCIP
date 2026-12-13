#!/usr/bin/env python3
"""
evaluate_tuci_s66_separation.py: S66x8 rigid COM separation (size-consistency) and
intermolecular cloud-charge leakage test for SPICE-trained TUCIP.

Protocol:
  - Uses the 66 equilibrium (`1.00`) dimer geometries from the original BEGDB S66x8 archive
    (`outputs/s66_eval/raw_data/begdb_S66x8.zip`, SHA-256 `01358c87...`).
  - Rigidly translates monomer B along the A -> B atomic-mass centre-of-mass (COM) unit vector
    so ||COM(B') - COM(A)|| equals 10, 20, 50, and 100 A.
  - Evaluates I = E_AB - E_A - E_B in exact float64 subtraction (eV -> kcal/mol with
    23.06054783061903) using the selected EMA checkpoint.
  - Records max |I| and mean |I| over all 66 complexes at each distance, pass/fail against
    `max |I| < 0.01 kcal/mol` at 50 A and 100 A, and per-channel net neutralized cloud charges
    `sum_{m in A} q_tilde_{m,c}` (and scale-weighted `qw_{m,c}`) on monomer A at 100 A.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from spice_s66 import (
    DEFAULT_FROZEN_CKPT,
    EV_TO_KCAL_PER_MOL,
    REPO_ROOT,
    build_spice_model_from_checkpoint,
    parse_xyz_bytes,
    predict_total_energies_ev_f64,
    sha256_path,
)
from tucip.common import SharedForceReferences, get_output_dir
from tucip.data.spice import ASGFMultiMolV10, SYMBOL_TO_Z

DEFAULT_BEGDB_ZIP = get_output_dir("s66_eval") / "raw_data" / "begdb_S66x8.zip"
DEFAULT_OUT_JSON = get_output_dir("s66_eval") / "s66x8_separation_test.json"

# Standard IUPAC / ASE atomic weights (u)
ATOMIC_MASSES_U: dict[int, float] = {
    1: 1.008,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998403163,
    15: 30.973761998,
    16: 32.06,
    17: 35.45,
    35: 79.904,
    53: 126.90447,
}


def compute_com(coords: np.ndarray, z: np.ndarray) -> np.ndarray:
    masses = np.asarray([ATOMIC_MASSES_U[int(zi)] for zi in z], dtype=np.float64)
    return (masses[:, None] * coords).sum(axis=0) / float(masses.sum())


def load_begdb_1p00_complexes(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        dimer_paths = sorted(
            n for n in zf.namelist() if n.startswith("dimers/") and n.endswith("_1.00.xyz")
        )
        if len(dimer_paths) != 66:
            raise ValueError(f"Expected 66 1.00 dimers in {zip_path}, got {len(dimer_paths)}")

        complexes: list[dict] = []
        for dpath in dimer_paths:
            fname = dpath.split("/", 1)[1]
            s_ab, r_ab = parse_xyz_bytes(zf.read(f"dimers/{fname}"))
            s_a, r_a = parse_xyz_bytes(zf.read(f"monomers_A/{fname}"))
            s_b, r_b = parse_xyz_bytes(zf.read(f"monomers_B/{fname}"))

            if s_ab != (s_a + s_b):
                raise ValueError(f"Element mismatch in {fname}")
            if not (
                np.allclose(r_ab[: len(s_a)], r_a, atol=1e-7)
                and np.allclose(r_ab[len(s_a) :], r_b, atol=1e-7)
            ):
                raise ValueError(f"Frozen monomer coordinate mismatch in {fname}")

            z_a = np.asarray([SYMBOL_TO_Z[s] for s in s_a], dtype=np.int64)
            z_b = np.asarray([SYMBOL_TO_Z[s] for s in s_b], dtype=np.int64)
            z_ab = np.concatenate([z_a, z_b], axis=0)

            stem = fname[:-9]  # strip `_1.00.xyz`
            cidx = int(stem.split("_", 1)[0])
            com_a = compute_com(r_a, z_a)
            com_b = compute_com(r_b, z_b)
            com_dist_eq = float(np.linalg.norm(com_b - com_a))
            is_homo_formula = sorted(s_a) == sorted(s_b)

            complexes.append(
                {
                    "complex_idx": cidx,
                    "complex_code": f"{cidx:02d}",
                    "complex_name": stem,
                    "begdb_1p00_filename": fname,
                    "natoms_A": len(s_a),
                    "natoms_B": len(s_b),
                    "is_homo_stoichiometry": is_homo_formula,
                    "equilibrium_com_dist_ang": com_dist_eq,
                    "R_A": r_a,
                    "Z_A": z_a,
                    "R_B_eq": r_b,
                    "Z_B": z_b,
                    "Z_AB": z_ab,
                }
            )
    return complexes


@torch.no_grad()
def extract_dimer_monomer_cloud_charges(
    model: ASGFMultiMolV10,
    r_a: np.ndarray,
    z_a: np.ndarray,
    r_b_shifted: np.ndarray,
    z_b: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Extracts exact neutralized cloud charges q_tilde_{m,c} (and scale-weighted qw_{m,c})
    inside the dimer graph (B=1) over monomer A's clouds (0 : M_A) and monomer B's clouds
    (M_A : M_A + M_B).
    """
    r_ab = np.concatenate([r_a, r_b_shifted], axis=0)
    z_ab = np.concatenate([z_a, z_b], axis=0)
    n_a = int(len(r_a))
    n_b = int(len(r_b_shifted))
    n_tot = n_a + n_b
    n_roles = 1 + int(model.k_bond)
    m_a = n_a * n_roles
    m_b = n_b * n_roles

    R_flat = torch.as_tensor(r_ab, dtype=torch.float32, device=device)
    Z_flat = torch.as_tensor(z_ab, dtype=torch.long, device=device)
    atom_batch = torch.zeros(n_tot, dtype=torch.long, device=device)
    n_atoms_contig = torch.tensor([n_tot], dtype=torch.long, device=device)

    mu, _, Sigma, h, V, Q, h0, mu0, _, splat_batch = model.forward_splats_packed(
        R_flat,
        Z_flat,
        atom_batch,
        n_graphs=1,
        dense_all_pairs=False,
        n_atoms_contig=n_atoms_contig,
        max_atoms_in_batch=n_tot,
    )
    final_state, _, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)

    lr_in = model.lr_norm(final_state)
    lr_raw = model.lr_head(lr_in)
    c_lr = int(model.num_lr_channels)
    inv_sqrt_c = 1.0 / math.sqrt(c_lr)
    q_raw_u, _ = torch.split(lr_raw, [c_lr, c_lr], dim=-1)
    q_raw = q_raw_u * inv_sqrt_c

    m_tot = float(m_a + m_b)
    q_mean_dimer = q_raw.sum(dim=0, keepdim=True) / m_tot
    q_tilde = q_raw - q_mean_dimer  # (M_AB, C_lr), sum over all dimer clouds == 0 per channel

    elec_w = F.softplus(model.lr_elec_scale.to(dtype=q_raw.dtype)).unsqueeze(0)
    qw = q_tilde * torch.sqrt(elec_w)

    q_net_A = q_tilde[:m_a].to(torch.float64).sum(dim=0).cpu().numpy()
    q_net_B = q_tilde[m_a:].to(torch.float64).sum(dim=0).cpu().numpy()
    qw_net_A = qw[:m_a].to(torch.float64).sum(dim=0).cpu().numpy()
    qw_net_B = qw[m_a:].to(torch.float64).sum(dim=0).cpu().numpy()

    return {
        "n_clouds_A": m_a,
        "n_clouds_B": m_b,
        "num_lr_channels": c_lr,
        "monomer_A_q_tilde_sum_per_channel": [round(float(x), 8) for x in q_net_A],
        "monomer_B_q_tilde_sum_per_channel": [round(float(x), 8) for x in q_net_B],
        "monomer_A_q_tilde_l2_norm": round(float(np.linalg.norm(q_net_A)), 8),
        "monomer_A_q_tilde_max_abs_channel": round(float(np.max(np.abs(q_net_A))), 8),
        "monomer_A_scaled_qw_l2_norm": round(float(np.linalg.norm(qw_net_A)), 8),
        "monomer_AB_total_neutrality_max_abs": float(np.max(np.abs(q_net_A + q_net_B))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run S66x8 COM separation test on SPICE TUCI checkpoint.")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_FROZEN_CKPT)
    ap.add_argument("--begdb-zip", type=Path, default=DEFAULT_BEGDB_ZIP)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    ckpt_sha = sha256_path(args.checkpoint)
    begdb_sha = sha256_path(args.begdb_zip)

    complexes = load_begdb_1p00_complexes(args.begdb_zip)
    model, ck, refs = build_spice_model_from_checkpoint(args.checkpoint, device=device)
    epoch = int(ck["epoch"])

    target_distances = [10.0, 20.0, 50.0, 100.0]
    summary_by_distance: dict[str, dict] = {}
    per_complex_curves: dict[int, dict] = {
        c["complex_idx"]: {
            "complex_idx": c["complex_idx"],
            "complex_code": c["complex_code"],
            "complex_name": c["complex_name"],
            "begdb_1p00_filename": c["begdb_1p00_filename"],
            "natoms_A": c["natoms_A"],
            "natoms_B": c["natoms_B"],
            "is_homo_stoichiometry": c["is_homo_stoichiometry"],
            "equilibrium_com_dist_ang": round(c["equilibrium_com_dist_ang"], 6),
            "interaction_kcal_mol_by_com_ang": {},
            "min_interfragment_dist_ang_by_com_ang": {},
        }
        for c in complexes
    }

    charge_leakage_100A: list[dict] = []

    for d_target in target_distances:
        geoms_ab, geoms_a, geoms_b, min_dists, shifted_b_list = [], [], [], [], []
        for c in complexes:
            r_a, z_a = c["R_A"], c["Z_A"]
            r_b, z_b = c["R_B_eq"], c["Z_B"]
            com_a = compute_com(r_a, z_a)
            com_b = compute_com(r_b, z_b)
            v_ab = com_b - com_a
            norm_ab = float(np.linalg.norm(v_ab))
            u_ab = v_ab / norm_ab
            shift = (d_target - norm_ab) * u_ab
            r_b_new = r_b + shift[None, :]
            com_b_new = compute_com(r_b_new, z_b)
            if abs(float(np.linalg.norm(com_b_new - com_a)) - d_target) > 1e-10:
                raise AssertionError(f"COM translation check failed for {c['complex_name']} at {d_target} A")

            r_ab_new = np.concatenate([r_a, r_b_new], axis=0)
            min_d = float(np.linalg.norm(r_a[:, None, :] - r_b_new[None, :, :], axis=-1).min())

            geoms_ab.append((r_ab_new, c["Z_AB"]))
            geoms_a.append((r_a, z_a))
            geoms_b.append((r_b_new, z_b))
            min_dists.append(min_d)
            shifted_b_list.append(r_b_new)

        e_ab, fail_ab = predict_total_energies_ev_f64(model, refs, geoms_ab, device=device, batch_graphs=1)
        e_a, fail_a = predict_total_energies_ev_f64(model, refs, geoms_a, device=device, batch_graphs=1)
        e_b, fail_b = predict_total_energies_ev_f64(model, refs, geoms_b, device=device, batch_graphs=1)
        if fail_ab or fail_a or fail_b:
            raise RuntimeError(f"Non-finite energy evaluation at {d_target} A: {fail_ab}, {fail_a}, {fail_b}")

        I_kcal = (e_ab - e_a - e_b) * EV_TO_KCAL_PER_MOL
        abs_I = np.abs(I_kcal)
        idx_max = int(np.argmax(abs_I))

        homo_mask = np.asarray([c["is_homo_stoichiometry"] for c in complexes], dtype=bool)
        hetero_mask = ~homo_mask

        d_key = f"{int(d_target)}A"
        summary_by_distance[d_key] = {
            "com_distance_ang": d_target,
            "n_complexes": len(complexes),
            "max_abs_interaction_kcal_mol": round(float(abs_I[idx_max]), 6),
            "max_abs_complex": complexes[idx_max]["begdb_1p00_filename"],
            "max_signed_interaction_kcal_mol": round(float(I_kcal[idx_max]), 6),
            "mean_abs_interaction_kcal_mol": round(float(abs_I.mean()), 6),
            "rmse_interaction_kcal_mol": round(float(np.sqrt(np.mean(I_kcal**2))), 6),
            "homo_dimers_count": int(homo_mask.sum()),
            "homo_dimers_max_abs_kcal_mol": round(float(abs_I[homo_mask].max()), 6),
            "homo_dimers_mean_abs_kcal_mol": round(float(abs_I[homo_mask].mean()), 6),
            "hetero_dimers_count": int(hetero_mask.sum()),
            "hetero_dimers_max_abs_kcal_mol": round(float(abs_I[hetero_mask].max()), 6),
            "hetero_dimers_mean_abs_kcal_mol": round(float(abs_I[hetero_mask].mean()), 6),
            "min_interfragment_atom_dist_ang": round(float(min(min_dists)), 6),
        }

        for idx_c, c in enumerate(complexes):
            c_rec = per_complex_curves[c["complex_idx"]]
            c_rec["interaction_kcal_mol_by_com_ang"][d_key] = round(float(I_kcal[idx_c]), 6)
            c_rec["min_interfragment_dist_ang_by_com_ang"][d_key] = round(float(min_dists[idx_c]), 6)

            if d_target == 100.0:
                q_info = extract_dimer_monomer_cloud_charges(
                    model,
                    c["R_A"],
                    c["Z_A"],
                    shifted_b_list[idx_c],
                    c["Z_B"],
                    device=device,
                )
                c_rec["charge_leakage_at_100A"] = q_info
                charge_leakage_100A.append(
                    {
                        "complex_idx": c["complex_idx"],
                        "complex_name": c["complex_name"],
                        "is_homo_stoichiometry": c["is_homo_stoichiometry"],
                        "I_100A_kcal_mol": round(float(I_kcal[idx_c]), 6),
                        **q_info,
                    }
                )

    max_50 = summary_by_distance["50A"]["max_abs_interaction_kcal_mol"]
    max_100 = summary_by_distance["100A"]["max_abs_interaction_kcal_mol"]
    decays_50_to_100 = max_100 < max_50
    passes_criterion = bool((max_50 < 0.01) and (max_100 < 0.01) and decays_50_to_100)

    q_l2_all = np.asarray([d["monomer_A_q_tilde_l2_norm"] for d in charge_leakage_100A], dtype=np.float64)
    q_max_ch_all = np.asarray([d["monomer_A_q_tilde_max_abs_channel"] for d in charge_leakage_100A], dtype=np.float64)
    homo_q_l2 = np.asarray(
        [d["monomer_A_q_tilde_l2_norm"] for d in charge_leakage_100A if d["is_homo_stoichiometry"]],
        dtype=np.float64,
    )
    hetero_q_l2 = np.asarray(
        [d["monomer_A_q_tilde_l2_norm"] for d in charge_leakage_100A if not d["is_homo_stoichiometry"]],
        dtype=np.float64,
    )
    idx_top_q = int(np.argmax(q_l2_all))

    wall_s = time.perf_counter() - t0
    out_payload = {
        "benchmark": "S66x8 Rigid COM Separation (Size-Consistency & Monomer Cloud-Charge Leakage) Test",
        "models_included": [f"TUCIP ASGFMultiMolV10 (SPICE Epoch {epoch})"],
        "protocol": {
            "base_geometries": "66 equilibrium (1.00) dimers from BEGDB S66x8.zip",
            "begdb_archive_sha256": begdb_sha,
            "com_definition": "Atomic-mass-weighted centre of mass (standard IUPAC atomic weights)",
            "translation_rule": "Rigid translation of monomer B along unit vector (COM_B - COM_A) / ||COM_B - COM_A|| to COM separations [10, 20, 50, 100] A",
            "interaction_formula": "I = E_AB - E_A - E_B (float64 subtraction, EV_TO_KCAL_PER_MOL = 23.06054783061903)",
            "pass_criterion": "max |I| < 0.01 kcal/mol at 50 A and 100 A, decaying with distance",
        },
        f"tuci_ep{epoch}": {
            "checkpoint_path": str(args.checkpoint.relative_to(REPO_ROOT))
            if args.checkpoint.is_relative_to(REPO_ROOT) else args.checkpoint.name,
            "checkpoint_sha256": ckpt_sha,
            "selected_epoch": epoch,
            "local_cutoff_r_max_ang": float(model.r_max),
            "long_range_enabled": bool(model.long_range),
            "num_lr_channels": int(model.num_lr_channels),
            "evaluation_wall_seconds": round(wall_s, 3),
            "pass_criterion_threshold_kcal_mol": 0.01,
            "passes_size_consistency_criterion": passes_criterion,
            "max_abs_I_50A_kcal_mol": max_50,
            "max_abs_I_100A_kcal_mol": max_100,
            "summary_by_com_distance": summary_by_distance,
            "monomer_A_cloud_charge_leakage_at_100A_summary": {
                "definition": "Sum of neutralized cloud charges q_tilde_{m,c} = q_raw_{m,c} - mean_{all clouds in AB}(q_raw_{:,c}) over monomer A's M_A = 2*N_A clouds across c = 0..15",
                "n_complexes_with_q_l2_gt_1e_4": int((q_l2_all > 1e-4).sum()),
                "max_monomer_A_q_tilde_l2_norm": round(float(q_l2_all[idx_top_q]), 8),
                "max_monomer_A_q_tilde_l2_complex": charge_leakage_100A[idx_top_q]["complex_name"],
                "max_monomer_A_single_channel_abs_q_tilde": round(float(q_max_ch_all.max()), 8),
                "mean_monomer_A_q_tilde_l2_norm_all_66": round(float(q_l2_all.mean()), 8),
                "mean_monomer_A_q_tilde_l2_norm_homo_18": round(float(homo_q_l2.mean()), 8),
                "max_monomer_A_q_tilde_l2_norm_homo_18": round(float(homo_q_l2.max()), 8),
                "mean_monomer_A_q_tilde_l2_norm_hetero_48": round(float(hetero_q_l2.mean()), 8),
                "max_monomer_A_q_tilde_l2_norm_hetero_48": round(float(hetero_q_l2.max()), 8),
                "physical_diagnosis": (
                    "In ASGFMultiMolV10._compute_long_range_energy_packed, per-channel cloud-charge neutralization "
                    "subtracts the whole-graph mean over splat_batch. When two non-identical monomers A and B are "
                    "evaluated as a single dimer graph (B=1), unequal monomer mean raw cloud charges (q_bar_A != q_bar_B) "
                    "leave opposite net neutralized charges Q_A = -Q_B = (M_A*M_B/(M_A+M_B))*(q_bar_A - q_bar_B) on the "
                    "two fragments even at 100 A (beyond all local r_max=5.5 A edges), shifting intra-monomer Coulomb "
                    f"self-energies by an R-independent constant (mean |I| = {summary_by_distance['100A']['mean_abs_interaction_kcal_mol']:.6f} kcal/mol, "
                    f"max |I| = {summary_by_distance['100A']['max_abs_interaction_kcal_mol']:.6f} kcal/mol on "
                    f"{summary_by_distance['100A']['max_abs_complex']}; 18 homo-stoichiometry dimers average "
                    f"{summary_by_distance['100A']['homo_dimers_mean_abs_kcal_mol']:.6f} kcal/mol vs "
                    f"{summary_by_distance['100A']['hetero_dimers_mean_abs_kcal_mol']:.6f} kcal/mol across 48 hetero-dimers)."
                ),
            },
            "per_complex": [per_complex_curves[k] for k in sorted(per_complex_curves)],
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.out_json}")
    print(json.dumps(out_payload[f"tuci_ep{epoch}"]["summary_by_com_distance"], indent=2))
    print(json.dumps(out_payload[f"tuci_ep{epoch}"]["monomer_A_cloud_charge_leakage_at_100A_summary"], indent=2))


if __name__ == "__main__":
    main()
