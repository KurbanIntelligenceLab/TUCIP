#!/usr/bin/env python3
"""
evaluate_spice_s66.py: Reusable zero-shot S66x8 (radial) and S66a8 (angular) evaluator
for SPICE-trained TUCI / Cloud-IP (ASGFMultiMolV10) checkpoints.

Protocol:
  1. Loads an isolated/frozen SPICE `best.pt` checkpoint (which stores EMA-averaged weights
     plus calibrated `energy_bias`, `refs`, `config`, and full 47,546-frame validation metrics)
     under strict `allow_tf32 = False` float32 forward arithmetic and exact float64 energy
     synthesis + dimer-minus-monomer subtraction:
         I = E_AB - E_A - E_B   (converted via exact CODATA EV_TO_KCAL_PER_MOL = 23.06054783061903).
  2. Verifies the dataset parsers and scoring formulas with an exact zero predictor:
       - S66x8 (66 complexes x 8 radial separations = 528):
           * overall zero-predictor MAE = 4.03609 kcal/mol
           * beyond-5.5 A subset: 19 geometries (all at factor 2.00), MAE = 0.20789 kcal/mol
       - S66a8 (66 complexes x 8 angular orientations = 528):
           * complex-centered zero-predictor MAE = 0.55268 kcal/mol
  3. Writes a single comprehensive epoch-labeled JSON file containing checkpoint identity,
     SHA-256, validation score, zero-predictor verification, aggregate metrics, 8 radial
     separation-factor MAEs, curves for water-water (01) and stacked benzene-benzene (24),
     per-geometry predictions & references for all 1,056 dimer geometries, and any failed
     evaluations.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Callable
import zipfile

import numpy as np
import torch

from tucip.common import KCAL_PER_MOL_TO_EV, SharedForceReferences
from tucip.data.spice import ASGFMultiMolV10, SYMBOL_TO_Z

EV_TO_KCAL_PER_MOL: float = 1.0 / KCAL_PER_MOL_TO_EV  # 23.06054783061903

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FROZEN_CKPT = REPO_ROOT / "outputs" / "s66_eval" / "frozen_spice_ep23" / "best_ep23.pt"
DEFAULT_RADIAL_ZIP = REPO_ROOT / "outputs" / "s66_eval" / "raw_data" / "DESS66x8.zip"
DEFAULT_ANGULAR_ZIP = REPO_ROOT / "outputs" / "s66_eval" / "raw_data" / "ct200523a_si_003.zip"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "s66_eval"


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_xyz_bytes(raw: bytes) -> tuple[list[str], np.ndarray]:
    lines = [ln.strip() for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    n = int(lines[0])
    atom_lines = lines[2 : 2 + n] if len(lines) >= n + 2 else lines[1 : 1 + n]
    if len(atom_lines) != n:
        raise ValueError(f"Expected {n} atom lines, got {len(atom_lines)}")
    syms: list[str] = []
    coords = np.zeros((n, 3), dtype=np.float64)
    for i, ln in enumerate(atom_lines):
        parts = ln.split()
        syms.append(parts[0])
        coords[i, 0] = float(parts[1])
        coords[i, 1] = float(parts[2])
        coords[i, 2] = float(parts[3])
    return syms, coords


def load_s66x8_radial(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open("DESS66x8.csv"), encoding="utf-8")))
    if len(rows) != 528:
        raise ValueError(f"Expected 528 rows in DESS66x8.csv, got {len(rows)}")

    records: list[dict] = []
    complex_counts: dict[int, int] = defaultdict(int)
    for row in rows:
        n0 = int(row["natoms0"])
        n1 = int(row["natoms1"])
        elems = row["elements"].split()
        if len(elems) != n0 + n1:
            raise ValueError(f"Atom count mismatch: {len(elems)} != {n0} + {n1}")
        z_all = np.asarray([SYMBOL_TO_Z[s] for s in elems], dtype=np.int64)
        coords_all = np.fromstring(row["xyz"], sep=" ", dtype=np.float64).reshape(n0 + n1, 3)

        rA = coords_all[:n0]
        rB = coords_all[n0:]
        zA = z_all[:n0]
        zB = z_all[n0:]

        min_inter_dist = float(np.linalg.norm(rA[:, None, :] - rB[None, :, :], axis=-1).min())
        k_idx = int(row["k_index"])
        sep_factor = round(1.0 + k_idx / 100.0, 2)
        sys_name = row["system_name"]
        complex_idx = int(sys_name.split("_")[0])
        complex_counts[complex_idx] += 1

        records.append(
            {
                "complex_idx": complex_idx,
                "complex_code": f"{complex_idx:02d}",
                "system_name": sys_name,
                "system_id": int(row["system_id"]),
                "geom_id": int(row["geom_id"]),
                "k_index": k_idx,
                "separation_factor": sep_factor,
                "natoms0": n0,
                "natoms1": n1,
                "min_interfragment_dist_ang": min_inter_dist,
                "beyond_5p5_ang": bool(min_inter_dist > 5.5),
                "ref_interaction_kcal_mol": float(row["cbs_CCSD(T)_all"]),
                "ref_dess66x8_kcal_mol": float(row["cbs_CCSD(T)_all"]),
                "ref_brauer2016_kcal_mol": float(row["reference"]),
                "R_AB": coords_all,
                "Z_AB": z_all,
                "R_A": rA,
                "Z_A": zA,
                "R_B": rB,
                "Z_B": zB,
            }
        )

    if len(complex_counts) != 66 or any(v != 8 for v in complex_counts.values()):
        raise ValueError(f"S66x8 must have 66 complexes x 8 geometries; got {len(complex_counts)} complexes")
    records.sort(key=lambda d: (d["complex_idx"], d["separation_factor"]))
    return records


def load_begdb_s66x8_refs(begdb_zip: Path) -> tuple[dict[tuple[int, str], float], dict[tuple[int, str], str]]:
    """
    Loads original BEGDB S66x8 CCSD(T)/CBS CP reference energies (Rezac, Riley & Hobza,
    JCTC 2011, DOI: 10.1021/ct2002946) keyed by (complex_idx, f'{separation_factor:.2f}').
    """
    begdb_refs: dict[tuple[int, str], float] = {}
    begdb_files: dict[tuple[int, str], str] = {}
    with zipfile.ZipFile(begdb_zip, "r") as zf:
        ref_member = next(n for n in zf.namelist() if n.endswith("reference.txt"))
        for ln in zf.read(ref_member).decode("utf-8").splitlines():
            parts = ln.split()
            if len(parts) >= 2 and re.match(r"^\d{2}_", parts[0]):
                fname = parts[0]
                cid = int(fname.split("_")[0])
                fac = f"{float(fname.rsplit('_', 1)[1].removesuffix('.xyz')):.2f}"
                begdb_refs[(cid, fac)] = float(parts[-1])
                begdb_files[(cid, fac)] = fname
    if len(begdb_refs) != 528:
        raise ValueError(f"Expected 528 BEGDB S66x8 references in {begdb_zip}, got {len(begdb_refs)}")
    return begdb_refs, begdb_files


def load_s66a8_angular(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        ref_lines = [
            ln.strip()
            for ln in zf.read("reference.txt").decode("utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("filename")
        ]
        if len(ref_lines) != 528:
            raise ValueError(f"Expected 528 entries in S66a8 reference.txt, got {len(ref_lines)}")

        records: list[dict] = []
        complex_counts: dict[int, int] = defaultdict(int)
        for ln in ref_lines:
            fname, ref_str = ln.split()
            ref_val = float(ref_str)
            s_ab, r_ab = parse_xyz_bytes(zf.read(f"dimers/{fname}"))
            s_a, r_a = parse_xyz_bytes(zf.read(f"monomers_A/{fname}"))
            s_b, r_b = parse_xyz_bytes(zf.read(f"monomers_B/{fname}"))

            if len(s_ab) != len(s_a) + len(s_b):
                raise ValueError(f"S66a8 atom count mismatch for {fname}")
            if s_ab != (s_a + s_b):
                raise ValueError(f"S66a8 element sequence mismatch for {fname}")
            if not (np.allclose(r_ab[: len(s_a)], r_a, atol=1e-7) and np.allclose(r_ab[len(s_a) :], r_b, atol=1e-7)):
                raise ValueError(f"S66a8 monomer coordinates differ from frozen dimer coordinates in {fname}")

            z_ab = np.asarray([SYMBOL_TO_Z[s] for s in s_ab], dtype=np.int64)
            z_a = np.asarray([SYMBOL_TO_Z[s] for s in s_a], dtype=np.int64)
            z_b = np.asarray([SYMBOL_TO_Z[s] for s in s_b], dtype=np.int64)
            min_inter_dist = float(np.linalg.norm(r_a[:, None, :] - r_b[None, :, :], axis=-1).min())

            stem = fname[:-4] if fname.endswith(".xyz") else fname
            parts = stem.split("_")
            complex_idx = int(parts[0])
            complex_counts[complex_idx] += 1
            orient_tag = "_".join(parts[-3:])
            complex_label = "_".join(parts[1:-3])

            records.append(
                {
                    "filename": fname,
                    "complex_idx": complex_idx,
                    "complex_code": f"{complex_idx:02d}",
                    "system_name": f"{complex_idx:02d}_{complex_label}",
                    "orientation": orient_tag,
                    "natoms0": len(s_a),
                    "natoms1": len(s_b),
                    "min_interfragment_dist_ang": min_inter_dist,
                    "beyond_5p5_ang": bool(min_inter_dist > 5.5),
                    "ref_interaction_kcal_mol": ref_val,
                    "R_AB": r_ab,
                    "Z_AB": z_ab,
                    "R_A": r_a,
                    "Z_A": z_a,
                    "R_B": r_b,
                    "Z_B": z_b,
                }
            )

    if len(complex_counts) != 66 or any(v != 8 for v in complex_counts.values()):
        raise ValueError(f"S66a8 must have 66 complexes x 8 orientations; got {len(complex_counts)} complexes")
    return records


def verify_zero_predictor(radial_records: list[dict], angular_records: list[dict]) -> dict:
    ref_rad = np.asarray([r["ref_interaction_kcal_mol"] for r in radial_records], dtype=np.float64)
    beyond_mask = np.asarray([r["beyond_5p5_ang"] for r in radial_records], dtype=bool)
    beyond_factors = sorted({float(r["separation_factor"]) for r in radial_records if r["beyond_5p5_ang"]})

    zero_radial_mae = float(np.mean(np.abs(0.0 - ref_rad)))
    n_beyond = int(beyond_mask.sum())
    zero_beyond_mae = float(np.mean(np.abs(0.0 - ref_rad[beyond_mask])))

    by_complex: dict[int, list[float]] = defaultdict(list)
    for r in angular_records:
        by_complex[int(r["complex_idx"])].append(float(r["ref_interaction_kcal_mol"]))
    centered_abs: list[np.ndarray] = []
    for _, vals in sorted(by_complex.items()):
        arr = np.asarray(vals, dtype=np.float64)
        centered_abs.append(np.abs(0.0 - (arr - arr.mean())))
    zero_ang_centered_mae = float(np.mean(np.concatenate(centered_abs)))
    zero_ang_uncentered_mae = float(np.mean(np.abs([r["ref_interaction_kcal_mol"] for r in angular_records])))

    assert len(radial_records) == 528 and len(angular_records) == 528
    assert n_beyond == 19 and beyond_factors == [2.0], f"Unexpected beyond-5.5A subset: n={n_beyond}, factors={beyond_factors}"
    assert abs(zero_radial_mae - 4.03609) < 1e-5, f"Zero radial MAE {zero_radial_mae:.6f} != 4.03609"
    assert abs(zero_beyond_mae - 0.20789) < 1e-5, f"Zero beyond-5.5A MAE {zero_beyond_mae:.6f} != 0.20789"
    assert abs(zero_ang_centered_mae - 0.55268) < 1e-5, f"Zero angular centered MAE {zero_ang_centered_mae:.6f} != 0.55268"

    return {
        "n_radial_geometries": len(radial_records),
        "n_angular_geometries": len(angular_records),
        "radial_all_mae_kcal_mol": round(zero_radial_mae, 6),
        "radial_beyond_5p5A_count": n_beyond,
        "radial_beyond_5p5A_separation_factors": beyond_factors,
        "radial_beyond_5p5A_mae_kcal_mol": round(zero_beyond_mae, 6),
        "angular_centered_mae_kcal_mol": round(zero_ang_centered_mae, 6),
        "angular_uncentered_mae_kcal_mol": round(zero_ang_uncentered_mae, 6),
    }


def build_spice_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ASGFMultiMolV10, dict, SharedForceReferences]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    refs_dict = ck["refs"]
    refs = SharedForceReferences(
        per_element={int(k): float(v) for k, v in refs_dict["per_element"].items()},
        residual_mean=float(refs_dict["residual_mean"]),
        residual_std=float(refs_dict["residual_std"]),
    )

    model = ASGFMultiMolV10(
        hidden_dim=int(cfg.get("hidden_dim", 196)),
        num_vec_channels=int(cfg.get("num_vec_channels", 72)),
        num_quad_channels=int(cfg.get("num_quad_channels", 32)),
        k_bond_splats=int(cfg.get("k_bond_splats", 1)),
        num_layers=int(cfg.get("num_layers", 6)),
        d_edge=int(cfg.get("d_edge", 64)),
        d_bond_vec=int(cfg.get("d_bond_vec", 16)),
        d_edge_vec=int(cfg.get("d_edge_vec", 24)),
        d_edge_quad=int(cfg.get("d_edge_quad", 16)),
        num_fourier_shells=int(cfg.get("num_fourier_shells", 8)),
        d_ffn=int(cfg.get("d_ffn", 201)),
        r_max=float(cfg.get("r_max", 5.5)),
        r0_intra=float(cfg.get("r0_intra", 0.25)),
        long_range=bool(cfg.get("long_range", True)),
        readout_linear_mix=float(cfg.get("readout_linear_mix", 0.15)),
        covalent_core=bool(cfg.get("covalent_core", True)),
        core_alpha_sr=float(cfg.get("core_alpha_sr", 0.78)),
        core_scale=float(cfg.get("core_scale", 0.60)),
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
        direct_forces=bool(cfg.get("direct_forces", False)),
        checkpoint_blocks=False,
        scale_bias_per_atom=True,
        eps_vq=float(cfg.get("eps_vq", 0.025)),
        inv_norm_eps=float(cfg.get("inv_norm_eps", 1e-4)),
        cov_s_cap=float(cfg.get("cov_s_cap", 3.5)),
        full_norm_mix=float(cfg.get("full_norm_mix", 0.15)),
        readout_gate=str(cfg.get("readout_gate", "swiglu")),
    ).to(device)

    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, ck, refs


@torch.no_grad()
def predict_total_energies_ev_f64(
    model: ASGFMultiMolV10,
    refs: SharedForceReferences,
    geoms: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    batch_graphs: int = 32,
) -> tuple[np.ndarray, list[int]]:
    """
    Evaluates total molecular energies in exact float64 eV for a list of neutral nonperiodic
    (R, Z) systems, reconstructing E_phys64 = E_std.double() * energy_std + energy_mean + sum(per_element_ref[Z])
    directly in float64 without float32 total-energy rounding.
    """
    n_total = len(geoms)
    energies_ev = np.full(n_total, np.nan, dtype=np.float64)
    failed_indices: list[int] = []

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

        E_std, _ = model.forward_packed(
            R_flat=R_flat,
            Z_flat=Z_flat,
            atom_batch=atom_batch,
            n_graphs=B,
            n_atoms=n_atoms,
            compute_forces=False,
            return_standardized=True,
            atoms_are_contiguous=True,
            max_atoms_in_batch=max(counts),
        )

        atom_ref_total = torch.zeros(B, device=device, dtype=torch.float64).index_add(
            0, atom_batch, model.per_element_ref[Z_flat]
        )
        E_phys64 = E_std.detach().to(torch.float64) * float(refs.residual_std) + float(refs.residual_mean) + atom_ref_total
        e_np = E_phys64.cpu().numpy()

        for j in range(B):
            if math.isfinite(float(e_np[j])):
                energies_ev[start + j] = float(e_np[j])
            else:
                failed_indices.append(start + j)

    return energies_ev, failed_indices


def evaluate_interaction_records_with_predictor(
    predict_fn: Callable[[list[tuple[np.ndarray, np.ndarray]], int], tuple[np.ndarray, list[int]]],
    records: list[dict],
    batch_graphs: int = 32,
    single_check_indices: list[int] | None = None,
    single_check_tol_kcal: float = 1e-4,
    single_predict_fn: Callable[[list[tuple[np.ndarray, np.ndarray]]], tuple[np.ndarray, list[int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict], dict]:
    """
    Generic baseline adapter for dimer interaction evaluation.

    Evaluates E_AB, E_A, E_B separately as neutral nonperiodic systems at frozen dimer
    coordinates using `predict_fn(geoms, batch_graphs) -> (energies_ev_f64, failed_indices)`,
    verifies batched vs single-structure invariance (optionally via `single_predict_fn`),
    and computes I = (E_AB - E_A - E_B) * EV_TO_KCAL_PER_MOL strictly in float64.
    """
    geoms_AB = [(r["R_AB"], r["Z_AB"]) for r in records]
    geoms_A = [(r["R_A"], r["Z_A"]) for r in records]
    geoms_B = [(r["R_B"], r["Z_B"]) for r in records]

    e_AB_ev, fail_AB = predict_fn(geoms_AB, batch_graphs)
    e_A_ev, fail_A = predict_fn(geoms_A, batch_graphs)
    e_B_ev, fail_B = predict_fn(geoms_B, batch_graphs)

    e_AB_ev = np.asarray(e_AB_ev, dtype=np.float64)
    e_A_ev = np.asarray(e_A_ev, dtype=np.float64)
    e_B_ev = np.asarray(e_B_ev, dtype=np.float64)

    check_idxs = single_check_indices if single_check_indices is not None else list(range(min(4, len(records))))
    sub_AB = [geoms_AB[i] for i in check_idxs]
    sub_A = [geoms_A[i] for i in check_idxs]
    sub_B = [geoms_B[i] for i in check_idxs]
    if single_predict_fn is not None:
        e_AB_s, _ = single_predict_fn(sub_AB)
        e_A_s, _ = single_predict_fn(sub_A)
        e_B_s, _ = single_predict_fn(sub_B)
    else:
        e_AB_s, _ = predict_fn(sub_AB, 1)
        e_A_s, _ = predict_fn(sub_A, 1)
        e_B_s, _ = predict_fn(sub_B, 1)

    e_AB_s = np.asarray(e_AB_s, dtype=np.float64)
    e_A_s = np.asarray(e_A_s, dtype=np.float64)
    e_B_s = np.asarray(e_B_s, dtype=np.float64)
    idx_arr = np.asarray(check_idxs, dtype=np.int64)
    max_ab_diff_kcal = float(np.max(np.abs(e_AB_ev[idx_arr] - e_AB_s)) * EV_TO_KCAL_PER_MOL)
    max_a_diff_kcal = float(np.max(np.abs(e_A_ev[idx_arr] - e_A_s)) * EV_TO_KCAL_PER_MOL)
    max_b_diff_kcal = float(np.max(np.abs(e_B_ev[idx_arr] - e_B_s)) * EV_TO_KCAL_PER_MOL)
    inter_batch_sub = (e_AB_ev[idx_arr] - e_A_ev[idx_arr] - e_B_ev[idx_arr]) * EV_TO_KCAL_PER_MOL
    inter_single_sub = (e_AB_s - e_A_s - e_B_s) * EV_TO_KCAL_PER_MOL
    max_inter_diff_kcal = float(np.max(np.abs(inter_batch_sub - inter_single_sub)))
    if max(max_ab_diff_kcal, max_a_diff_kcal, max_b_diff_kcal, max_inter_diff_kcal) > single_check_tol_kcal:
        raise AssertionError(
            f"Batched vs single-molecule discrepancy exceeded {single_check_tol_kcal:.1e} kcal/mol: "
            f"AB={max_ab_diff_kcal:.3e}, A={max_a_diff_kcal:.3e}, B={max_b_diff_kcal:.3e}, I={max_inter_diff_kcal:.3e}"
        )

    inter_ev = e_AB_ev - e_A_ev - e_B_ev
    inter_kcal = inter_ev * EV_TO_KCAL_PER_MOL

    fail_set = sorted(set(fail_AB) | set(fail_A) | set(fail_B))
    failures = [
        {
            "index": idx,
            "system_name": records[idx]["system_name"],
            "failed_AB": idx in fail_AB,
            "failed_A": idx in fail_A,
            "failed_B": idx in fail_B,
        }
        for idx in fail_set
    ]
    parity_check = {
        "checked_indices": [int(i) for i in check_idxs],
        "n_checked": len(check_idxs),
        "max_abs_diff_E_AB_kcal_mol": max_ab_diff_kcal,
        "max_abs_diff_E_A_kcal_mol": max_a_diff_kcal,
        "max_abs_diff_E_B_kcal_mol": max_b_diff_kcal,
        "max_abs_diff_interaction_kcal_mol": max_inter_diff_kcal,
        "tolerance_kcal_mol": single_check_tol_kcal,
    }
    return inter_kcal, e_AB_ev, e_A_ev, e_B_ev, failures, parity_check


def evaluate_interaction_records(
    model: ASGFMultiMolV10,
    refs: SharedForceReferences,
    records: list[dict],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """
    Evaluates E_AB, E_A, E_B separately as neutral nonperiodic systems at frozen dimer coordinates
    and computes I = (E_AB - E_A - E_B) in float64 kcal/mol.
    Notice that for identical frozen monomer geometries across orientations, each geometry is still
    evaluated explicitly so dimer/monomer numerical paths are 100% uniform.
    """
    def _predict(geoms: list[tuple[np.ndarray, np.ndarray]], batch_graphs: int) -> tuple[np.ndarray, list[int]]:
        return predict_total_energies_ev_f64(model, refs, geoms, device=device, batch_graphs=batch_graphs)

    inter_kcal, e_AB_ev, e_A_ev, e_B_ev, failures, _ = evaluate_interaction_records_with_predictor(
        predict_fn=_predict,
        records=records,
        batch_graphs=32,
        single_check_indices=list(range(min(4, len(records)))),
        single_check_tol_kcal=1e-4,
    )
    return inter_kcal, e_AB_ev, e_A_ev, e_B_ev, failures


def main():
    parser = argparse.ArgumentParser(description="Zero-shot S66x8 & S66a8 evaluator for SPICE TUCI checkpoints")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_FROZEN_CKPT)
    parser.add_argument(
        "--source-checkpoint-path",
        type=str,
        default="outputs/asgf_v10_spice_ep32/spice_full951k_seed0/checkpoints/best.pt",
    )
    parser.add_argument("--radial-zip", type=Path, default=DEFAULT_RADIAL_ZIP)
    parser.add_argument("--angular-zip", type=Path, default=DEFAULT_ANGULAR_ZIP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    radial_records = load_s66x8_radial(args.radial_zip)
    angular_records = load_s66a8_angular(args.angular_zip)
    zero_check = verify_zero_predictor(radial_records, angular_records)
    print(f"[Step 4 Gate Passed] Zero predictor verified: {zero_check}", flush=True)

    ckpt_sha = sha256_path(args.checkpoint)
    device = torch.device(args.device)
    model, ck, refs = build_spice_model_from_checkpoint(args.checkpoint, device=device)

    selected_epoch = int(ck["best_epoch"])
    assert int(ck["epoch"]) == selected_epoch
    energy_bias_val = float(model.energy_bias.detach().cpu().double().item())

    print(
        f"[Step 1 Selected Checkpoint] epoch={selected_epoch}, sha256={ckpt_sha}, "
        f"val_score_mev={ck['best_val_score_mev']:.6f}, val_force_mae={ck['best_val_force_mae_mev']:.6f} meV/A, "
        f"val_energy_mae_pa={ck['best_val_energy_mae_mev_per_atom']:.6f} meV/atom, "
        f"calibrated_energy_bias={energy_bias_val:.8e}",
        flush=True,
    )

    # --- Step 2: S66x8 Radial ---
    rad_pred_kcal, rad_eAB_ev, rad_eA_ev, rad_eB_ev, rad_failures = evaluate_interaction_records(
        model, refs, radial_records, device=device
    )
    rad_ref_kcal = np.asarray([r["ref_interaction_kcal_mol"] for r in radial_records], dtype=np.float64)
    rad_err_kcal = rad_pred_kcal - rad_ref_kcal
    rad_abs_err = np.abs(rad_err_kcal)

    rad_all_mae = float(np.mean(rad_abs_err))
    rad_all_rmse = float(np.sqrt(np.mean(np.square(rad_err_kcal))))
    rad_all_me = float(np.mean(rad_err_kcal))

    beyond_mask = np.asarray([r["beyond_5p5_ang"] for r in radial_records], dtype=bool)
    rad_beyond_mae = float(np.mean(rad_abs_err[beyond_mask]))
    rad_beyond_rmse = float(np.sqrt(np.mean(np.square(rad_err_kcal[beyond_mask]))))
    rad_beyond_me = float(np.mean(rad_err_kcal[beyond_mask]))

    factors_sorted = sorted({float(r["separation_factor"]) for r in radial_records})
    by_factor_metrics: dict[str, dict[str, float | int]] = {}
    for fac in factors_sorted:
        fmask = np.asarray([abs(float(r["separation_factor"]) - fac) < 1e-6 for r in radial_records], dtype=bool)
        by_factor_metrics[f"{fac:.2f}"] = {
            "n_geometries": int(fmask.sum()),
            "mae_kcal_mol": round(float(np.mean(rad_abs_err[fmask])), 6),
            "rmse_kcal_mol": round(float(np.sqrt(np.mean(np.square(rad_err_kcal[fmask])))), 6),
            "signed_mean_error_kcal_mol": round(float(np.mean(rad_err_kcal[fmask])), 6),
        }

    radial_per_geometry = []
    curves_highlight: dict[str, list[dict]] = {"01_water_water": [], "24_stacked_benzene_benzene": []}
    for i, r in enumerate(radial_records):
        entry = {
            "complex_idx": r["complex_idx"],
            "complex_code": r["complex_code"],
            "system_name": r["system_name"],
            "system_id": r["system_id"],
            "geom_id": r["geom_id"],
            "k_index": r["k_index"],
            "separation_factor": r["separation_factor"],
            "natoms0": r["natoms0"],
            "natoms1": r["natoms1"],
            "min_interfragment_dist_ang": round(r["min_interfragment_dist_ang"], 6),
            "beyond_5p5_ang": r["beyond_5p5_ang"],
            "E_AB_ev": round(float(rad_eAB_ev[i]), 8),
            "E_A_ev": round(float(rad_eA_ev[i]), 8),
            "E_B_ev": round(float(rad_eB_ev[i]), 8),
            "pred_interaction_kcal_mol": round(float(rad_pred_kcal[i]), 6),
            "ref_interaction_kcal_mol": round(float(rad_ref_kcal[i]), 6),
            "error_kcal_mol": round(float(rad_err_kcal[i]), 6),
            "abs_error_kcal_mol": round(float(rad_abs_err[i]), 6),
        }
        radial_per_geometry.append(entry)
        if r["complex_idx"] == 1:
            curves_highlight["01_water_water"].append(entry)
        elif r["complex_idx"] == 24:
            curves_highlight["24_stacked_benzene_benzene"].append(entry)

    # --- Step 3: S66a8 Angular ---
    ang_pred_kcal, ang_eAB_ev, ang_eA_ev, ang_eB_ev, ang_failures = evaluate_interaction_records(
        model, refs, angular_records, device=device
    )
    ang_ref_kcal = np.asarray([r["ref_interaction_kcal_mol"] for r in angular_records], dtype=np.float64)
    ang_uncentered_err = ang_pred_kcal - ang_ref_kcal
    ang_uncentered_mae = float(np.mean(np.abs(ang_uncentered_err)))
    ang_uncentered_rmse = float(np.sqrt(np.mean(np.square(ang_uncentered_err))))

    ang_pred_centered = np.zeros_like(ang_pred_kcal)
    ang_ref_centered = np.zeros_like(ang_ref_kcal)
    idx_by_complex: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(angular_records):
        idx_by_complex[int(r["complex_idx"])].append(i)
    for cid, idxs in idx_by_complex.items():
        if len(idxs) != 8:
            raise AssertionError(f"Complex {cid} has {len(idxs)} orientations instead of 8")
        arr_i = np.asarray(idxs, dtype=np.int64)
        ang_pred_centered[arr_i] = ang_pred_kcal[arr_i] - float(np.mean(ang_pred_kcal[arr_i]))
        ang_ref_centered[arr_i] = ang_ref_kcal[arr_i] - float(np.mean(ang_ref_kcal[arr_i]))

    ang_centered_err = ang_pred_centered - ang_ref_centered
    ang_centered_mae = float(np.mean(np.abs(ang_centered_err)))
    ang_centered_rmse = float(np.sqrt(np.mean(np.square(ang_centered_err))))

    angular_per_geometry = []
    for i, r in enumerate(angular_records):
        angular_per_geometry.append(
            {
                "filename": r["filename"],
                "complex_idx": r["complex_idx"],
                "complex_code": r["complex_code"],
                "system_name": r["system_name"],
                "orientation": r["orientation"],
                "natoms0": r["natoms0"],
                "natoms1": r["natoms1"],
                "min_interfragment_dist_ang": round(r["min_interfragment_dist_ang"], 6),
                "beyond_5p5_ang": r["beyond_5p5_ang"],
                "E_AB_ev": round(float(ang_eAB_ev[i]), 8),
                "E_A_ev": round(float(ang_eA_ev[i]), 8),
                "E_B_ev": round(float(ang_eB_ev[i]), 8),
                "pred_interaction_kcal_mol": round(float(ang_pred_kcal[i]), 6),
                "ref_interaction_kcal_mol": round(float(ang_ref_kcal[i]), 6),
                "uncentered_error_kcal_mol": round(float(ang_uncentered_err[i]), 6),
                "pred_centered_kcal_mol": round(float(ang_pred_centered[i]), 6),
                "ref_centered_kcal_mol": round(float(ang_ref_centered[i]), 6),
                "centered_error_kcal_mol": round(float(ang_centered_err[i]), 6),
                "centered_abs_error_kcal_mol": round(abs(float(ang_centered_err[i])), 6),
            }
        )

    elapsed_s = time.perf_counter() - t0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / f"spice_tuci_s66x8_s66a8_ep{selected_epoch}.json"

    result_doc = {
        "checkpoint_identity": {
            "model": "TUCI / Cloud-IP ASGFMultiMolV10 (k=1, 10-element SPICE-MACE-OFF ~951k)",
            "selected_epoch": selected_epoch,
            "run_stage": "32-epoch warm-cosine continuation from 16-epoch full-951k run (Seed 0, split_seed=123)",
            "source_checkpoint_path": args.source_checkpoint_path,
            "frozen_checkpoint_path": str(args.checkpoint.relative_to(REPO_ROOT))
            if args.checkpoint.is_relative_to(REPO_ROOT)
            else str(args.checkpoint),
            "sha256": ckpt_sha,
            "weights_loaded": "EMA shadow weights + DDP-calibrated per-atom energy_bias saved atomically in best.pt['model']",
            "calibrated_energy_bias_std_per_atom": energy_bias_val,
            "selection_metric_name": "val_score_mev = val_force_mae_mev + (0.10 * ref_atoms) * val_energy_mae_mev_per_atom (and simultaneously lowest full-47,546-frame val_force_mae_mev)",
            "selection_metric_value_mev": round(float(ck["best_val_score_mev"]), 6),
            "full_val_47546_metrics": {
                "n_graphs": int(ck["val_metrics"]["n_graphs"]),
                "n_force_components": int(ck["val_metrics"]["n_force_components"]),
                "n_nonfinite": int(ck["val_metrics"]["n_nonfinite"]),
                "force_mae_mev_per_ang": round(float(ck["best_val_force_mae_mev"]), 6),
                "force_rmse_mev_per_ang": round(float(ck["best_val_force_rmse_mev"]), 6),
                "energy_mae_mev_per_atom": round(float(ck["best_val_energy_mae_mev_per_atom"]), 6),
                "energy_mae_mev": round(float(ck["best_val_energy_mae_mev"]), 6),
            },
            "participating_trainable_params": int(ck["config"]["n_trainable_params"]),
            "allocated_params": int(ck["config"]["n_allocated_params"]),
            "local_cutoff_r_max_ang": float(ck["config"].get("r_max", 5.5)),
            "long_range_enabled": True,
            "precision": "float32 forward (allow_tf32=False), float64 total-energy synthesis & I = E_AB - E_A - E_B subtraction",
            "ev_to_kcal_per_mol": EV_TO_KCAL_PER_MOL,
            "evaluation_wall_seconds": round(elapsed_s, 2),
        },
        "zero_predictor_verification": zero_check,
        "summary_metrics_kcal_mol": {
            "s66x8_radial_all_528_mae": round(rad_all_mae, 6),
            "s66x8_radial_all_528_rmse": round(rad_all_rmse, 6),
            "s66x8_radial_all_528_signed_mean_error": round(rad_all_me, 6),
            "s66x8_radial_beyond_5p5A_19_mae": round(rad_beyond_mae, 6),
            "s66x8_radial_beyond_5p5A_19_rmse": round(rad_beyond_rmse, 6),
            "s66x8_radial_beyond_5p5A_19_signed_mean_error": round(rad_beyond_me, 6),
            "s66x8_radial_by_separation_factor": by_factor_metrics,
            "s66a8_angular_centered_528_mae": round(ang_centered_mae, 6),
            "s66a8_angular_centered_528_rmse": round(ang_centered_rmse, 6),
            "s66a8_angular_uncentered_528_mae": round(ang_uncentered_mae, 6),
            "s66a8_angular_uncentered_528_rmse": round(ang_uncentered_rmse, 6),
        },
        "failed_evaluations": {
            "n_failed_radial": len(rad_failures),
            "n_failed_angular": len(ang_failures),
            "radial_failures": rad_failures,
            "angular_failures": ang_failures,
        },
        "highlight_radial_curves": curves_highlight,
        "s66x8_radial_per_geometry": radial_per_geometry,
        "s66a8_angular_per_geometry": angular_per_geometry,
    }

    out_file.write_text(json.dumps(result_doc, indent=2))
    print(f"\n[Done] Wrote complete S66x8 + S66a8 evaluation -> {out_file} ({elapsed_s:.2f}s)", flush=True)
    print("\n=== Primary Scores (kcal/mol) ===")
    print(f"  1. S66x8 Radial MAE (all 528):                {rad_all_mae:.5f} (RMSE {rad_all_rmse:.5f} | zero: {zero_check['radial_all_mae_kcal_mol']:.5f})")
    print(f"  2. S66x8 Radial MAE (min d_AB > 5.5 A, n=19): {rad_beyond_mae:.5f} (RMSE {rad_beyond_rmse:.5f} | zero: {zero_check['radial_beyond_5p5A_mae_kcal_mol']:.5f})")
    print(f"  3. S66a8 Angular Centered MAE (all 528):      {ang_centered_mae:.5f} (RMSE {ang_centered_rmse:.5f} | zero: {zero_check['angular_centered_mae_kcal_mol']:.5f})")
    print(f"     S66a8 Angular Uncentered MAE (all 528):    {ang_uncentered_mae:.5f} (RMSE {ang_uncentered_rmse:.5f})")
    print("\n=== S66x8 Radial MAE by Separation Factor ===")
    for k, m in by_factor_metrics.items():
        print(f"  r/r_eq = {k}: MAE = {m['mae_kcal_mol']:.5f} kcal/mol (RMSE {m['rmse_kcal_mol']:.5f}, signed ME {m['signed_mean_error_kcal_mol']:+.5f}, n={m['n_geometries']})")
    for cname, rows_c in curves_highlight.items():
        print(f"\n=== Curve: {cname} ===")
        for e in rows_c:
            print(
                f"  r/r_eq={e['separation_factor']:4.2f} | min_d_AB={e['min_interfragment_dist_ang']:5.2f} A | "
                f"TUCI={e['pred_interaction_kcal_mol']:+8.4f} | Ref={e['ref_interaction_kcal_mol']:+8.4f} | "
                f"Err={e['error_kcal_mol']:+8.4f} kcal/mol"
            )


if __name__ == "__main__":
    main()
