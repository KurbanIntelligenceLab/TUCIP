#!/usr/bin/env python3
"""
evaluate_qm7x_dipole_probe.py: Supervised 16-parameter linear probe of frozen E+F-trained
QM7-X TUCI (ASGFQM7XV10) checkpoints against unseen electronic-structure reference dipole
vectors (vDIP, PBE0/def2-TZVPPD in e*A).

Protocol (zero model retraining; potential trained strictly on E + F):
  1. Extracts (ptr, Z, R, E_tot, vDIP, sRMSD, idmol, iso_id, conf_id, is_opt) from the
     MD5-verified Zenodo QM7-X v2.0 HDF5 archives (doi:10.5281/zenodo.4288677) and loads
     the exact zero-leakage protocol splits (split_seed=123).
  2. Freezes each full-3.6M QM7-X production checkpoint (Seeds 0, 1, 2) and asserts exact
     10,100-frame energy MAE parity (< 0.01 meV) against saved panel_results.json on both
     test_unknown and test_known.
  3. Extracts exact O(3)-equivariant 1^- vector channels per molecule:
       - mobile_16     : p_c = sum_m q_{m,c} (mu_m - r_0)                 [16 scalar weights]
       - recentered_16 : p_c^nuc = sum_m q_{m,c} (R_{parent(m)} - r_0)    [16 scalar weights]
       - pure_disp_16  : p_c^disp = sum_m q_{m,c} (mu_m - R_{parent(m)})  [16 scalar weights]
       - decoupled_32  : [p_c^nuc, p_c^disp]                              [32 scalar weights]
       - backbone_v16  : sum_m V_fin[m, :, :16] / (1 + k_bond)            [16 scalar weights]
       - backbone_pca16: top-16 unsupervised train-SVD modes of sum_m V   [16 scalar weights]
       - backbone_v72  : sum_m V_fin[m, :, :72] / (1 + k_bond)            [72 scalar weights]
  4. Fits scalar coefficients on stratified training molecular graphs (screen_train_100k_idx,
     covering all 6,900 training idmols + 100% of Cl molecules; verifies sample-size saturation
     across 25k / 50k / 100k frames and reports both unregularized OLS alpha=0 and validation-
     selected L2 ridge over an interior-verified [0 .. 10^6] grid on val_unseen_idx), then
     scores ONCE on the 25 published held-out unknown molecular graphs (test_unknown_idx,
     10,100 frames) plus test_known_idx (10,100 frames).
  5. Evaluates:
       - Absolute dipole vector error ||d_hat - d_ref||_2 per molecule, macro-averaged equally
         across the 25 unseen graphs
       - Exact within-stereoisomer Kabsch body-frame conformational dipole changes Delta d
         (matching each structure to its own (idmol, iso_id) stereoisomer/tautomer equilibrium
         geometry so distinct stereoisomers or tautomers are never mixed)
       - Exact within-conformer normal-mode dipole changes Delta d_vib (matching each 1500 K
         displaced structure to its exact (idmol, iso_id, conf_id) equilibrium parent).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from tucip.data.qm7x import (
    DEFAULT_QM7X_CACHE_DIR,
    DEFAULT_QM7X_RAW_DIR,
    PUBLISHED_UNKNOWN_IDMOLS,
    QM7X_SET_IDS,
    ASGFQM7XV10,
    build_or_load_qm7x_splits,
    ensure_qm7x_zenodo_downloads,
)
from tucip.common import EV_TO_MEV, SharedForceReferences
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from train_qm7x import resolve_variant_config

REPO_ROOT = Path(__file__).resolve().parents[2]
EA_TO_DEBYE = 4.803204712570263


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_qm7x_dipole_cache(cache_dir: Path, raw_dir: Path) -> Path:
    """Builds contiguous .npy arrays including vDIP.npy, iso_id.npy, and conf_id.npy."""
    cache_dir = Path(cache_dir)
    raw_dir = Path(raw_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    req = (
        "ptr.npy",
        "Z.npy",
        "R.npy",
        "E_tot.npy",
        "vDIP.npy",
        "sRMSD.npy",
        "idmol.npy",
        "iso_id.npy",
        "conf_id.npy",
        "is_opt.npy",
    )
    if all((cache_dir / f).exists() for f in req):
        return cache_dir

    ensure_qm7x_zenodo_downloads(raw_dir=raw_dir, max_workers=4)

    extractor_code = f"""
import re, subprocess
from pathlib import Path
import h5py
import numpy as np

raw_dir = Path({str(raw_dir)!r})
cache_dir = Path({str(cache_dir)!r})
set_ids = {list(QM7X_SET_IDS)!r}
tmp_dir = cache_dir / "_tmp_h5_extract"
pat = re.compile(r"^Geom-m(\\d+)-i(\\d+)-c(\\d+)-(.+)$")

need_full = not all((cache_dir / f).exists() for f in ("ptr.npy", "Z.npy", "R.npy", "E_tot.npy", "vDIP.npy", "sRMSD.npy", "idmol.npy", "is_opt.npy"))
na_l, Z_l, R_l, E_l, dip_l, rmsd_l, id_l, iso_l, conf_l, opt_l = [], [], [], [], [], [], [], [], [], []

for sid in set_ids:
    if tmp_dir.exists():
        subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    xz_path = raw_dir / f"{{sid}}.xz"
    probe = subprocess.run(["tar", "-tf", str(xz_path)], capture_output=True, text=True)
    if probe.returncode == 0 and probe.stdout.strip():
        subprocess.run(["tar", "-xJf", str(xz_path), "-C", str(tmp_dir)], check=True)
        cands = list(tmp_dir.rglob(f"{{sid}}.hdf5")) or list(tmp_dir.rglob("*.hdf5"))
        h5_path = cands[0]
    else:
        h5_path = tmp_dir / f"{{sid}}.hdf5"
        with open(h5_path, "wb") as fout:
            subprocess.run(["xz", "-dc", str(xz_path)], stdout=fout, check=True)

    f_na, f_Z, f_R, f_E, f_dip, f_rmsd, f_id, f_iso, f_conf, f_opt = [], [], [], [], [], [], [], [], [], []
    with h5py.File(h5_path, "r") as h5:
        mol_keys = sorted((k for k in h5.keys() if k.isdigit()), key=int)
        for mk in mol_keys:
            mid = int(mk)
            mgrp = h5[mk]
            for ck in sorted(mgrp.keys()):
                m = pat.match(ck)
                assert m is not None, f"Unexpected key {{ck}}"
                f_iso.append(int(m.group(2)))
                f_conf.append(int(m.group(3)))
                if need_full:
                    cgrp = mgrp[ck]
                    z_a = np.asarray(cgrp["atNUM"], dtype=np.uint8)
                    r_a = np.asarray(cgrp["atXYZ"], dtype=np.float32)
                    e_v = float(np.ravel(cgrp["ePBE0+MBD"])[0])
                    vdip = np.asarray(cgrp["vDIP"], dtype=np.float32).reshape(3)
                    rmsd_v = float(np.ravel(cgrp["sRMSD"])[0]) if "sRMSD" in cgrp else 0.0
                    f_na.append(int(z_a.shape[0]))
                    f_Z.append(z_a)
                    f_R.append(r_a)
                    f_E.append(e_v)
                    f_dip.append(vdip)
                    f_rmsd.append(rmsd_v)
                    f_id.append(mid)
                    f_opt.append(1 if ck.endswith("-opt") else 0)
    subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
    iso_l.append(np.asarray(f_iso, dtype=np.int16))
    conf_l.append(np.asarray(f_conf, dtype=np.int16))
    if need_full:
        na_l.append(np.asarray(f_na, dtype=np.int32))
        Z_l.append(np.concatenate(f_Z, axis=0))
        R_l.append(np.concatenate(f_R, axis=0))
        E_l.append(np.asarray(f_E, dtype=np.float64))
        dip_l.append(np.stack(f_dip, axis=0))
        rmsd_l.append(np.asarray(f_rmsd, dtype=np.float32))
        id_l.append(np.asarray(f_id, dtype=np.int32))
        opt_l.append(np.asarray(f_opt, dtype=np.uint8))

np.save(cache_dir / "iso_id.npy", np.concatenate(iso_l, axis=0))
np.save(cache_dir / "conf_id.npy", np.concatenate(conf_l, axis=0))
if need_full:
    all_na = np.concatenate(na_l, axis=0).astype(np.int64)
    ptr = np.zeros(all_na.size + 1, dtype=np.int64)
    np.cumsum(all_na, out=ptr[1:])
    np.save(cache_dir / "ptr.npy", ptr)
    np.save(cache_dir / "Z.npy", np.concatenate(Z_l, axis=0))
    np.save(cache_dir / "R.npy", np.concatenate(R_l, axis=0))
    np.save(cache_dir / "E_tot.npy", np.concatenate(E_l, axis=0))
    np.save(cache_dir / "vDIP.npy", np.concatenate(dip_l, axis=0))
    np.save(cache_dir / "sRMSD.npy", np.concatenate(rmsd_l, axis=0))
    np.save(cache_dir / "idmol.npy", np.concatenate(id_l, axis=0))
    np.save(cache_dir / "is_opt.npy", np.concatenate(opt_l, axis=0))
"""
    py_exe = sys.executable
    subprocess.run([py_exe, "-c", extractor_code], check=True)
    return cache_dir


def load_qm7x_prod_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ASGFQM7XV10, dict, SharedForceReferences]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    rd = ck["references"]
    refs = SharedForceReferences(
        per_element={int(k): float(v) for k, v in rd["per_element"].items()},
        residual_mean=float(rd["residual_mean"]),
        residual_std=float(rd["residual_std"]),
    )
    rg, nm, ep, rb, cc = resolve_variant_config(
        cfg.get("variant", "v10_qm7x_prod"),
        cfg.get("readout_gate"),
        cfg.get("norm_linear_mix"),
        cfg.get("edge_pair_readout"),
        cfg.get("rbf_beta_scale"),
        cfg.get("cov_s_cap"),
    )
    model = ASGFQM7XV10(
        max_z=100,
        hidden_dim=int(cfg.get("hidden_dim", 196)),
        num_vec_channels=int(cfg.get("num_vec_channels", 72)),
        num_quad_channels=int(cfg.get("num_quad_channels", 32)),
        k_bond_splats=int(cfg.get("k_bond_splats", 1)),
        num_layers=int(cfg.get("num_layers", 6)),
        d_edge=int(cfg.get("d_edge", 64)),
        d_bond_vec=int(cfg.get("d_bond_vec", 16)),
        num_fourier_shells=int(cfg.get("num_fourier_shells", 8)),
        num_radial=int(cfg.get("num_radial", 32)),
        num_heads=int(cfg.get("num_heads", 4)),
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


@torch.no_grad()
def extract_dipole_channel_features(
    model: ASGFQM7XV10,
    refs: SharedForceReferences,
    ptr: np.ndarray,
    Z: np.ndarray,
    R: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_graphs: int = 96,
    verify_origin_invariance: bool = False,
    compute_energies: bool = False,
) -> dict[str, np.ndarray]:
    """
    Extracts exact O(3)-equivariant 1^- vector features (N_frames, 3, C) for:
      - p_mobile : (N, 3, 16)  sum_m q_{m,c} (mu_m - r_0)
      - p_nuc    : (N, 3, 16)  sum_m q_{m,c} (R_{parent(m)} - r_0)
      - p_disp   : (N, 3, 16)  sum_m q_{m,c} (mu_m - R_{parent(m)})
      - v_back   : (N, 3, 72)  sum_m V_fin[m] / (1 + k_bond)
    Plus optional exact float64 physical energies e_phys_ev to assert checkpoint parity.
    """
    n_tot = len(indices)
    p_mobile = np.empty((n_tot, 3, 16), dtype=np.float64)
    p_nuc = np.empty((n_tot, 3, 16), dtype=np.float64)
    p_disp = np.empty((n_tot, 3, 16), dtype=np.float64)
    v_back = np.empty((n_tot, 3, model.num_vec), dtype=np.float64)
    e_phys_ev = np.empty(n_tot, dtype=np.float64) if compute_energies else None

    n_roles = 1 + model.k_bond
    inv_sqrt_c = 1.0 / math.sqrt(model.num_lr_channels)

    for start in range(0, n_tot, batch_graphs):
        sub_idx = indices[start : start + batch_graphs]
        B = len(sub_idx)
        r_list, z_list, counts = [], [], []
        for fi in sub_idx:
            s0, s1 = int(ptr[fi]), int(ptr[fi + 1])
            r_list.append(np.asarray(R[s0:s1], dtype=np.float32))
            z_list.append(np.asarray(Z[s0:s1], dtype=np.int64))
            counts.append(s1 - s0)

        R_flat = torch.as_tensor(np.concatenate(r_list, axis=0), dtype=torch.float32, device=device)
        Z_flat = torch.as_tensor(np.concatenate(z_list, axis=0), dtype=torch.long, device=device)
        n_atoms = torch.as_tensor(counts, dtype=torch.long, device=device)
        atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=device), n_atoms)
        splat_counts_contig = n_atoms * n_roles
        max_atoms_b = max(counts)
        dt = R_flat.dtype

        mu, _, Sigma, h, V, Q, h0, mu0, _, splat_batch = model.forward_splats_packed(
            R_flat, Z_flat, atom_batch, n_graphs=B, dense_all_pairs=False, n_atoms_contig=n_atoms, max_atoms_in_batch=max_atoms_b
        )
        final_state, V_fin, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)

        lr_in = model.lr_norm(final_state)
        lr_raw = model.lr_head(lr_in)
        q_raw_u, _ = torch.split(lr_raw, [model.num_lr_channels, model.num_lr_channels], dim=-1)
        q_raw = q_raw_u * inv_sqrt_c

        splat_counts = splat_counts_contig.to(dtype=dt).unsqueeze(-1).clamp(min=1.0)
        q_sum = torch.zeros(B, model.num_lr_channels, device=device, dtype=dt).index_add(0, splat_batch, q_raw)
        q_neut = q_raw - (q_sum / splat_counts)[splat_batch]

        # Enforce exact float64 zero-sum per molecule
        q64 = q_neut.to(torch.float64)
        q64_sum = torch.zeros(B, 16, device=device, dtype=torch.float64).index_add(0, splat_batch, q64)
        q64 = q64 - (q64_sum / splat_counts.to(torch.float64))[splat_batch]

        mu64 = mu.to(torch.float64)
        R_parent64 = R_flat.to(torch.float64).repeat_interleave(n_roles, dim=0)

        r0_mol = torch.zeros(B, 3, device=device, dtype=torch.float64).index_add(0, atom_batch, R_flat.to(torch.float64)) / n_atoms.to(
            torch.float64
        ).unsqueeze(-1)
        r0_splat = r0_mol[splat_batch]

        pm = torch.zeros(B, 3, 16, device=device, dtype=torch.float64).index_add(
            0, splat_batch, (mu64 - r0_splat).unsqueeze(-1) * q64.unsqueeze(1)
        )
        pn = torch.zeros(B, 3, 16, device=device, dtype=torch.float64).index_add(
            0, splat_batch, (R_parent64 - r0_splat).unsqueeze(-1) * q64.unsqueeze(1)
        )
        pd = torch.zeros(B, 3, 16, device=device, dtype=torch.float64).index_add(
            0, splat_batch, (mu64 - R_parent64).unsqueeze(-1) * q64.unsqueeze(1)
        )

        if verify_origin_invariance and start == 0:
            shift = torch.tensor([11.3, -7.4, 4.9], device=device, dtype=torch.float64).view(1, 3)
            pm_shifted = torch.zeros(B, 3, 16, device=device, dtype=torch.float64).index_add(
                0, splat_batch, (mu64 - (r0_splat + shift)).unsqueeze(-1) * q64.unsqueeze(1)
            )
            origin_err = float((pm - pm_shifted).abs().max().item())
            decomp_err = float((pm - (pn + pd)).abs().max().item())
            assert origin_err < 1e-12, f"Origin invariance violated: {origin_err}"
            assert decomp_err < 1e-12, f"Decomposition identity violated: {decomp_err}"

        vb = torch.zeros(B, 3, model.num_vec, device=device, dtype=torch.float64).index_add(
            0, splat_batch, V_fin.to(torch.float64)
        ) / float(n_roles)

        sl = slice(start, start + B)
        p_mobile[sl] = pm.cpu().numpy()
        p_nuc[sl] = pn.cpu().numpy()
        p_disp[sl] = pd.cpu().numpy()
        v_back[sl] = vb.cpu().numpy()

        if e_phys_ev is not None:
            estd, _ = model.forward_packed(
                R_flat,
                Z_flat,
                atom_batch,
                n_graphs=B,
                n_atoms=n_atoms,
                compute_forces=False,
                return_standardized=True,
                atoms_are_contiguous=True,
                max_atoms_in_batch=max_atoms_b,
            )
            aref = torch.zeros(B, device=device, dtype=torch.float64).index_add(0, atom_batch, model.per_element_ref[Z_flat])
            ephys = estd.to(torch.float64) * refs.residual_std + refs.residual_mean + aref
            e_phys_ev[sl] = ephys.cpu().numpy()

    out = {"p_mobile": p_mobile, "p_nuc": p_nuc, "p_disp": p_disp, "v_back": v_back}
    if e_phys_ev is not None:
        out["e_phys_ev"] = e_phys_ev
    return out


DEFAULT_ALPHAS: tuple[float, ...] = (
    0.0,
    1e-8,
    1e-6,
    1e-4,
    1e-2,
    0.1,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
    3000.0,
    10000.0,
    30000.0,
    100000.0,
    1000000.0,
)


def fit_equivariant_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_idmol: np.ndarray,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Fits a in R^C minimizing || sum_c a_c X[:, :, c] - y ||_2^2 + alpha ||a||_2^2
    (zero intercept so exact O(3) equivariance holds identically).
    Returns (best_w, ols_w_alpha0, best_alpha, best_val_macro_mae).
    """
    n_tr, _, C = X_train.shape
    A = X_train.reshape(n_tr * 3, C)
    b = y_train.reshape(n_tr * 3)
    AtA = A.T @ A
    Atb = A.T @ b

    ols_w = np.linalg.lstsq(AtA, Atb, rcond=None)[0]
    best_w = ols_w
    best_alpha = 0.0
    best_val_mae = float("inf")
    uniq_val_mols = np.unique(val_idmol)

    for alpha in alphas:
        if alpha > 0.0:
            reg = AtA + alpha * np.eye(C, dtype=np.float64)
            w = np.linalg.solve(reg, Atb)
        else:
            w = ols_w
        pred_val = X_val @ w
        vec_err = np.linalg.norm(pred_val - y_val, axis=-1)
        mol_maes = [float(vec_err[val_idmol == m].mean()) for m in uniq_val_mols]
        macro_mae = float(np.mean(mol_maes))
        if macro_mae < best_val_mae:
            best_val_mae = macro_mae
            best_alpha = float(alpha)
            best_w = w
    return best_w, ols_w, best_alpha, best_val_mae


def kabsch_rotation_to_ref(P: np.ndarray, Q_ref: np.ndarray) -> np.ndarray:
    """Finds proper rotation R in SO(3) (3x3) aligning centered row-coordinates P (N,3) onto Q_ref (N,3): P @ R.T ~ Q_ref."""
    P_c = P - P.mean(axis=0, keepdims=True)
    Q_c = Q_ref - Q_ref.mean(axis=0, keepdims=True)
    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return Vt.T @ D @ U.T


def score_dipole_predictions_per_graph(
    pred: np.ndarray,
    ref: np.ndarray,
    idmol_sub: np.ndarray,
    iso_sub: np.ndarray,
    conf_sub: np.ndarray,
    is_opt_sub: np.ndarray,
    srmsd_sub: np.ndarray,
    ptr: np.ndarray,
    Z: np.ndarray,
    R: np.ndarray,
    indices_sub: np.ndarray,
) -> dict:
    """
    Computes:
      1. Macro-averaged dipole vector MAE across molecular graphs (in e*A and Debye)
      2. Micro-averaged dipole vector MAE and RMSE across all frames
      3. Within-stereoisomer conformational dipole change error ||Delta d_hat - Delta d_ref||_2
         in a Kabsch body frame relative to each (idmol, iso_id) stereoisomer/tautomer's lowest-
         conformer equilibrium structure (never mixing distinct stereoisomers or tautomers!)
      4. Within-conformer vibrational dipole change error ||Delta d_vib_hat - Delta d_vib_ref||_2
         relative to each exact (idmol, iso_id, conf_id)-opt equilibrium parent.
    """
    uniq_mols = sorted(int(m) for m in np.unique(idmol_sub))
    vec_err = np.linalg.norm(pred - ref, axis=-1)

    per_mol_rows: list[dict] = []
    for mid in uniq_mols:
        mol_locs = np.nonzero(idmol_sub == mid)[0]
        uniq_isos = sorted(int(x) for x in np.unique(iso_sub[mol_locs]))

        iso_delta_vec_errs: list[float] = []
        iso_delta_norm_errs: list[float] = []
        vib_delta_vec_errs: list[float] = []
        iso_spreads_sq: list[float] = []

        for iid in uniq_isos:
            iso_locs = [int(j) for j in mol_locs if int(iso_sub[j]) == iid]
            opt_iso_locs = [j for j in iso_locs if int(is_opt_sub[j]) == 1]
            # Reference geometry for this stereoisomer/tautomer: lowest conf_id among -opt, else min sRMSD
            if opt_iso_locs:
                ref_iso_loc = min(opt_iso_locs, key=lambda j: int(conf_sub[j]))
            else:
                ref_iso_loc = min(iso_locs, key=lambda j: float(srmsd_sub[j]))

            fi_iso_ref = int(indices_sub[ref_iso_loc])
            s0_ir, s1_ir = int(ptr[fi_iso_ref]), int(ptr[fi_iso_ref + 1])
            z_mol = np.asarray(Z[s0_ir:s1_ir])
            heavy_mask = z_mol > 1
            if int(heavy_mask.sum()) < 3:
                heavy_mask = np.ones_like(z_mol, dtype=bool)
            R_iso_ref_heavy = np.asarray(R[s0_ir:s1_ir], dtype=np.float64)[heavy_mask]
            d_iso_ref_0 = ref[ref_iso_loc]
            d_iso_pred_0 = pred[ref_iso_loc]

            # Map each conf_id -> its exact -opt parent within this (mid, iid)
            conf_opt_map: dict[int, int] = {}
            for j in opt_iso_locs:
                conf_opt_map[int(conf_sub[j])] = j

            body_iso_refs = []
            for j in iso_locs:
                fij = int(indices_sub[j])
                a0, a1 = int(ptr[fij]), int(ptr[fij + 1])
                Rj_heavy = np.asarray(R[a0:a1], dtype=np.float64)[heavy_mask]
                Q_iso = kabsch_rotation_to_ref(Rj_heavy, R_iso_ref_heavy)
                d_ref_iso_body = Q_iso @ ref[j]
                d_pred_iso_body = Q_iso @ pred[j]
                body_iso_refs.append(d_ref_iso_body)

                if j != ref_iso_loc:
                    dd_ref = d_ref_iso_body - d_iso_ref_0
                    dd_pred = d_pred_iso_body - d_iso_pred_0
                    iso_delta_vec_errs.append(float(np.linalg.norm(dd_pred - dd_ref)))
                    dn_ref = float(np.linalg.norm(ref[j]) - np.linalg.norm(d_iso_ref_0))
                    dn_pred = float(np.linalg.norm(pred[j]) - np.linalg.norm(d_iso_pred_0))
                    iso_delta_norm_errs.append(abs(dn_pred - dn_ref))

                cid = int(conf_sub[j])
                if cid in conf_opt_map and j != conf_opt_map[cid]:
                    p_loc = conf_opt_map[cid]
                    fip = int(indices_sub[p_loc])
                    p0, p1 = int(ptr[fip]), int(ptr[fip + 1])
                    Rp_heavy = np.asarray(R[p0:p1], dtype=np.float64)[heavy_mask]
                    Q_vib = kabsch_rotation_to_ref(Rj_heavy, Rp_heavy)
                    dv_ref = (Q_vib @ ref[j]) - ref[p_loc]
                    dv_pred = (Q_vib @ pred[j]) - pred[p_loc]
                    vib_delta_vec_errs.append(float(np.linalg.norm(dv_pred - dv_ref)))

            b_arr = np.stack(body_iso_refs, axis=0)
            iso_spreads_sq.extend(np.sum((b_arr - b_arr.mean(axis=0, keepdims=True)) ** 2, axis=-1).tolist())

        body_spread_ea = float(np.sqrt(np.mean(iso_spreads_sq))) if iso_spreads_sq else 0.0

        per_mol_rows.append(
            {
                "idmol": mid,
                "n_stereoisomers": len(uniq_isos),
                "n_confs": int(len(mol_locs)),
                "mean_ref_dipole_norm_eA": round(float(np.linalg.norm(ref[mol_locs], axis=-1).mean()), 5),
                "conf_dipole_spread_rms_eA": round(body_spread_ea, 5),
                "dipole_vec_mae_eA": round(float(vec_err[mol_locs].mean()), 5),
                "dipole_vec_mae_debye": round(float(vec_err[mol_locs].mean() * EA_TO_DEBYE), 5),
                "conf_delta_dipole_vec_mae_eA": round(float(np.mean(iso_delta_vec_errs)), 5) if iso_delta_vec_errs else 0.0,
                "vib_delta_dipole_vec_mae_eA": round(float(np.mean(vib_delta_vec_errs)), 5) if vib_delta_vec_errs else 0.0,
                "conf_delta_dipole_norm_mae_eA": round(float(np.mean(iso_delta_norm_errs)), 5) if iso_delta_norm_errs else 0.0,
            }
        )

    macro_mae_ea = float(np.mean([r["dipole_vec_mae_eA"] for r in per_mol_rows]))
    macro_delta_vec_ea = float(np.mean([r["conf_delta_dipole_vec_mae_eA"] for r in per_mol_rows]))
    macro_vib_vec_ea = float(np.mean([r["vib_delta_dipole_vec_mae_eA"] for r in per_mol_rows]))
    macro_delta_norm_ea = float(np.mean([r["conf_delta_dipole_norm_mae_eA"] for r in per_mol_rows]))

    spreads = np.array([r["conf_dipole_spread_rms_eA"] for r in per_mol_rows])
    med_sp = float(np.median(spreads))
    high_var_mae = float(np.mean([r["dipole_vec_mae_eA"] for r in per_mol_rows if r["conf_dipole_spread_rms_eA"] >= med_sp]))
    low_var_mae = float(np.mean([r["dipole_vec_mae_eA"] for r in per_mol_rows if r["conf_dipole_spread_rms_eA"] < med_sp]))

    return {
        "n_graphs": len(uniq_mols),
        "n_frames": int(len(indices_sub)),
        "macro_graph_dipole_vec_mae_eA": round(macro_mae_ea, 5),
        "macro_graph_dipole_vec_mae_debye": round(macro_mae_ea * EA_TO_DEBYE, 5),
        "micro_frame_dipole_vec_mae_eA": round(float(vec_err.mean()), 5),
        "micro_frame_dipole_vec_rmse_eA": round(float(np.sqrt(np.mean(vec_err**2))), 5),
        "macro_conf_delta_dipole_vec_mae_eA": round(macro_delta_vec_ea, 5),
        "macro_vib_delta_dipole_vec_mae_eA": round(macro_vib_vec_ea, 5),
        "macro_conf_delta_dipole_norm_mae_eA": round(macro_delta_norm_ea, 5),
        "high_dipole_variability_graphs_mae_eA": round(high_var_mae, 5),
        "low_dipole_variability_graphs_mae_eA": round(low_var_mae, 5),
        "per_graph": per_mol_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Frozen QM7-X 16-channel latent dipole readout evaluation")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_QM7X_RAW_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_QM7X_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "qm7x_dipole_probe" / "qm7x_frozen_dipole_probe.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batch-graphs", type=int, default=96)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    t_start = time.perf_counter()
    cache_dir = ensure_qm7x_dipole_cache(args.cache_dir, args.raw_dir)
    splits = build_or_load_qm7x_splits(cache_dir=cache_dir, split_seed=123)

    ptr = np.load(cache_dir / "ptr.npy")
    Z = np.load(cache_dir / "Z.npy")
    R = np.load(cache_dir / "R.npy", mmap_mode="r")
    E_tot = np.load(cache_dir / "E_tot.npy")
    vDIP = np.load(cache_dir / "vDIP.npy").astype(np.float64)
    sRMSD = np.load(cache_dir / "sRMSD.npy")
    idmol = np.load(cache_dir / "idmol.npy")
    iso_id = np.load(cache_dir / "iso_id.npy")
    conf_id = np.load(cache_dir / "conf_id.npy")
    is_opt = np.load(cache_dir / "is_opt.npy")

    train_idx = splits["screen_train_100k_idx"]
    val_unseen_idx = splits["val_unseen_idx"]
    test_unk_idx = splits["test_unknown_idx"]
    test_kno_idx = splits["test_known_idx"]

    assert len(set(idmol[train_idx].tolist()) & set(PUBLISHED_UNKNOWN_IDMOLS)) == 0
    assert len(set(idmol[val_unseen_idx].tolist()) & set(PUBLISHED_UNKNOWN_IDMOLS)) == 0
    assert len(set(idmol[train_idx].tolist()) & set(idmol[val_unseen_idx].tolist())) == 0

    y_tr = vDIP[train_idx]
    y_val = vDIP[val_unseen_idx]
    y_unk = vDIP[test_unk_idx]
    y_kno = vDIP[test_kno_idx]

    zero_unk = score_dipole_predictions_per_graph(
        np.zeros_like(y_unk),
        y_unk,
        idmol[test_unk_idx],
        iso_id[test_unk_idx],
        conf_id[test_unk_idx],
        is_opt[test_unk_idx],
        sRMSD[test_unk_idx],
        ptr,
        Z,
        R,
        test_unk_idx,
    )
    print(
        f"Zero-dipole reference on 25 unseen test graphs ({len(test_unk_idx)} frames): "
        f"macro |vDIP| = {zero_unk['macro_graph_dipole_vec_mae_eA']:.4f} e*A ({zero_unk['macro_graph_dipole_vec_mae_debye']:.4f} D), "
        f"within-isomer |Delta vDIP| = {zero_unk['macro_conf_delta_dipole_vec_mae_eA']:.4f} e*A, "
        f"within-conformer |Delta vDIP_vib| = {zero_unk['macro_vib_delta_dipole_vec_mae_eA']:.4f} e*A",
        flush=True,
    )

    per_seed_results: dict[str, dict] = {}
    probe_names = ("mobile_16", "recentered_nuc_16", "pure_disp_16", "decoupled_nuc_disp_32", "backbone_v16", "backbone_pca16", "backbone_v72")

    for seed in args.seeds:
        t_s0 = time.perf_counter()
        run_dir = REPO_ROOT / "outputs" / "qm7x" / f"qm7x_full3p6m_v10_qm7x_prod_seed{seed}"
        ckpt_path = run_dir / "checkpoints" / "best.pt"
        pr_json = json.loads((run_dir / "panel_results.json").read_text())
        model, ck, refs = load_qm7x_prod_checkpoint(ckpt_path, device=device)

        f_tr = extract_dipole_channel_features(model, refs, ptr, Z, R, train_idx, device=device, batch_graphs=args.batch_graphs, verify_origin_invariance=True)
        f_val = extract_dipole_channel_features(model, refs, ptr, Z, R, val_unseen_idx, device=device, batch_graphs=args.batch_graphs)
        f_unk = extract_dipole_channel_features(model, refs, ptr, Z, R, test_unk_idx, device=device, batch_graphs=args.batch_graphs, compute_energies=True)
        f_kno = extract_dipole_channel_features(model, refs, ptr, Z, R, test_kno_idx, device=device, batch_graphs=args.batch_graphs, compute_energies=True)

        # Strict exact parity check across all 10,100 test_unknown and 10,100 test_known frames vs panel_results.json
        unk_e_mae = float(np.mean(np.abs(f_unk["e_phys_ev"] - E_tot[test_unk_idx])) * EV_TO_MEV)
        kno_e_mae = float(np.mean(np.abs(f_kno["e_phys_ev"] - E_tot[test_kno_idx])) * EV_TO_MEV)
        exp_unk_e = float(pr_json["test_unknown_molecules_10100"]["energy_mae_mev"])
        exp_kno_e = float(pr_json["test_known_molecules_10100"]["energy_mae_mev"])
        assert abs(unk_e_mae - exp_unk_e) < 0.01, f"Seed {seed} test_unknown E MAE mismatch: {unk_e_mae:.4f} vs {exp_unk_e:.4f}"
        assert abs(kno_e_mae - exp_kno_e) < 0.01, f"Seed {seed} test_known E MAE mismatch: {kno_e_mae:.4f} vs {exp_kno_e:.4f}"
        print(
            f"\n[Seed {seed}] Verified 10,100-frame E MAE parity vs panel_results.json: "
            f"unknown={unk_e_mae:.4f} meV (ref {exp_unk_e:.4f}), known={kno_e_mae:.4f} meV (ref {exp_kno_e:.4f})",
            flush=True,
        )

        # Unsupervised 16-mode equivariant PCA basis of backbone V_fin on train_idx ONLY
        Vtr_flat = f_tr["v_back"].reshape(-1, 72)
        _, _, Vt_svd = np.linalg.svd(Vtr_flat, full_matrices=False)
        proj_16 = Vt_svd[:16].T

        feature_sets = {
            "mobile_16": (f_tr["p_mobile"], f_val["p_mobile"], f_unk["p_mobile"], f_kno["p_mobile"]),
            "recentered_nuc_16": (f_tr["p_nuc"], f_val["p_nuc"], f_unk["p_nuc"], f_kno["p_nuc"]),
            "pure_disp_16": (f_tr["p_disp"], f_val["p_disp"], f_unk["p_disp"], f_kno["p_disp"]),
            "decoupled_nuc_disp_32": (
                np.concatenate([f_tr["p_nuc"], f_tr["p_disp"]], axis=-1),
                np.concatenate([f_val["p_nuc"], f_val["p_disp"]], axis=-1),
                np.concatenate([f_unk["p_nuc"], f_unk["p_disp"]], axis=-1),
                np.concatenate([f_kno["p_nuc"], f_kno["p_disp"]], axis=-1),
            ),
            "backbone_v16": (f_tr["v_back"][:, :, :16], f_val["v_back"][:, :, :16], f_unk["v_back"][:, :, :16], f_kno["v_back"][:, :, :16]),
            "backbone_pca16": (f_tr["v_back"] @ proj_16, f_val["v_back"] @ proj_16, f_unk["v_back"] @ proj_16, f_kno["v_back"] @ proj_16),
            "backbone_v72": (f_tr["v_back"], f_val["v_back"], f_unk["v_back"], f_kno["v_back"]),
        }

        rng_sub = np.random.default_rng(seed)
        perm_tr = rng_sub.permutation(len(train_idx))
        w_25k, _, _, _ = fit_equivariant_ridge(f_tr["p_mobile"][perm_tr[:25000]], y_tr[perm_tr[:25000]], f_val["p_mobile"], y_val, idmol[val_unseen_idx])
        w_50k, _, _, _ = fit_equivariant_ridge(f_tr["p_mobile"][perm_tr[:50000]], y_tr[perm_tr[:50000]], f_val["p_mobile"], y_val, idmol[val_unseen_idx])

        seed_probes = {}
        for pname in probe_names:
            Xtr, Xval, Xunk, Xkno = feature_sets[pname]
            w, w_ols, best_alpha, val_macro_mae = fit_equivariant_ridge(Xtr, y_tr, Xval, y_val, idmol[val_unseen_idx])
            assert best_alpha < max(DEFAULT_ALPHAS), f"{pname} hit upper ridge boundary {best_alpha}"
            unk_score = score_dipole_predictions_per_graph(
                Xunk @ w,
                y_unk,
                idmol[test_unk_idx],
                iso_id[test_unk_idx],
                conf_id[test_unk_idx],
                is_opt[test_unk_idx],
                sRMSD[test_unk_idx],
                ptr,
                Z,
                R,
                test_unk_idx,
            )
            ols_unk_mae = float(
                np.mean(
                    [
                        np.linalg.norm((Xunk @ w_ols - y_unk)[idmol[test_unk_idx] == m], axis=-1).mean()
                        for m in PUBLISHED_UNKNOWN_IDMOLS
                    ]
                )
            )
            kno_vec_err = np.linalg.norm((Xkno @ w) - y_kno, axis=-1)
            seed_probes[pname] = {
                "n_fitted_scalars": int(Xtr.shape[-1]),
                "selected_ridge_alpha": best_alpha,
                "unregularized_ols_unseen25_macro_mae_eA": round(ols_unk_mae, 5),
                "val_unseen_25graphs_macro_mae_eA": round(val_macro_mae, 5),
                "test_unknown_25graphs": unk_score,
                "test_known_10100frames_micro_mae_eA": round(float(kno_vec_err.mean()), 5),
                "test_known_10100frames_micro_mae_debye": round(float(kno_vec_err.mean() * EA_TO_DEBYE), 5),
                "fitted_weights": [round(float(x), 6) for x in w.tolist()],
            }
            print(
                f"  [{pname:22s} | {Xtr.shape[-1]:2d} params | alpha={best_alpha:g} (OLS={ols_unk_mae:.4f})] "
                f"Val25={val_macro_mae:.4f} | Unseen25={unk_score['macro_graph_dipole_vec_mae_eA']:.4f} e*A "
                f"({unk_score['macro_graph_dipole_vec_mae_debye']:.4f} D) | "
                f"Delta_iso={unk_score['macro_conf_delta_dipole_vec_mae_eA']:.4f} | "
                f"Delta_vib={unk_score['macro_vib_delta_dipole_vec_mae_eA']:.4f} | "
                f"Known={kno_vec_err.mean():.4f}",
                flush=True,
            )

        unk_25k_mae = float(
            np.mean(
                [
                    np.linalg.norm((f_unk["p_mobile"] @ w_25k - y_unk)[idmol[test_unk_idx] == m], axis=-1).mean()
                    for m in PUBLISHED_UNKNOWN_IDMOLS
                ]
            )
        )
        unk_50k_mae = float(
            np.mean(
                [
                    np.linalg.norm((f_unk["p_mobile"] @ w_50k - y_unk)[idmol[test_unk_idx] == m], axis=-1).mean()
                    for m in PUBLISHED_UNKNOWN_IDMOLS
                ]
            )
        )

        mob_pg = {r["idmol"]: r for r in seed_probes["mobile_16"]["test_unknown_25graphs"]["per_graph"]}
        nuc_pg = {r["idmol"]: r for r in seed_probes["recentered_nuc_16"]["test_unknown_25graphs"]["per_graph"]}
        gains_ea = [nuc_pg[m]["dipole_vec_mae_eA"] - mob_pg[m]["dipole_vec_mae_eA"] for m in PUBLISHED_UNKNOWN_IDMOLS]
        delta_gains_ea = [nuc_pg[m]["conf_delta_dipole_vec_mae_eA"] - mob_pg[m]["conf_delta_dipole_vec_mae_eA"] for m in PUBLISHED_UNKNOWN_IDMOLS]
        vib_gains_ea = [nuc_pg[m]["vib_delta_dipole_vec_mae_eA"] - mob_pg[m]["vib_delta_dipole_vec_mae_eA"] for m in PUBLISHED_UNKNOWN_IDMOLS]
        spreads_25 = [mob_pg[m]["conf_dipole_spread_rms_eA"] for m in PUBLISHED_UNKNOWN_IDMOLS]
        corr_gain_vs_spread = float(np.corrcoef(gains_ea, spreads_25)[0, 1])

        per_seed_results[str(seed)] = {
            "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
            "sha256": sha256_path(ckpt_path),
            "epoch": str(ck["epoch"]),
            "verified_10100frame_unknown_energy_mae_mev": round(unk_e_mae, 4),
            "verified_10100frame_known_energy_mae_mev": round(kno_e_mae, 4),
            "wall_seconds": round(time.perf_counter() - t_s0, 2),
            "train_sample_saturation_mobile16_unseen25_mae_eA": {
                "n_25k": round(unk_25k_mae, 5),
                "n_50k": round(unk_50k_mae, 5),
                "n_100k": seed_probes["mobile_16"]["test_unknown_25graphs"]["macro_graph_dipole_vec_mae_eA"],
            },
            "mobile_vs_recentered_paired_25graphs": {
                "mean_mae_reduction_eA": round(float(np.mean(gains_ea)), 5),
                "mean_mae_reduction_debye": round(float(np.mean(gains_ea) * EA_TO_DEBYE), 5),
                "n_graphs_improved_out_of_25": int(sum(1 for g in gains_ea if g > 0)),
                "mean_within_isomer_delta_mae_reduction_eA": round(float(np.mean(delta_gains_ea)), 5),
                "mean_within_conformer_vib_delta_mae_reduction_eA": round(float(np.mean(vib_gains_ea)), 5),
                "pearson_r_gain_vs_conf_dipole_spread": round(corr_gain_vs_spread, 4),
            },
            "probes": seed_probes,
        }

    multi_seed_summary = {}
    for pname in probe_names:
        u_vals = [per_seed_results[str(s)]["probes"][pname]["test_unknown_25graphs"]["macro_graph_dipole_vec_mae_eA"] for s in args.seeds]
        ols_vals = [per_seed_results[str(s)]["probes"][pname]["unregularized_ols_unseen25_macro_mae_eA"] for s in args.seeds]
        d_vals = [per_seed_results[str(s)]["probes"][pname]["test_unknown_25graphs"]["macro_conf_delta_dipole_vec_mae_eA"] for s in args.seeds]
        v_vals = [per_seed_results[str(s)]["probes"][pname]["test_unknown_25graphs"]["macro_vib_delta_dipole_vec_mae_eA"] for s in args.seeds]
        k_vals = [per_seed_results[str(s)]["probes"][pname]["test_known_10100frames_micro_mae_eA"] for s in args.seeds]
        multi_seed_summary[pname] = {
            "n_fitted_scalars": per_seed_results[str(args.seeds[0])]["probes"][pname]["n_fitted_scalars"],
            "unseen_25graphs_macro_mae_eA_mean": round(float(np.mean(u_vals)), 5),
            "unseen_25graphs_macro_mae_eA_std": round(float(np.std(u_vals, ddof=1)), 5) if len(u_vals) > 1 else 0.0,
            "unseen_25graphs_ols_alpha0_mae_eA_mean": round(float(np.mean(ols_vals)), 5),
            "unseen_25graphs_macro_mae_debye_mean": round(float(np.mean(u_vals) * EA_TO_DEBYE), 5),
            "unseen_25graphs_within_isomer_delta_mae_eA_mean": round(float(np.mean(d_vals)), 5),
            "unseen_25graphs_within_isomer_delta_mae_eA_std": round(float(np.std(d_vals, ddof=1)), 5) if len(d_vals) > 1 else 0.0,
            "unseen_25graphs_within_conformer_vib_delta_mae_eA_mean": round(float(np.mean(v_vals)), 5),
            "unseen_25graphs_within_conformer_vib_delta_mae_eA_std": round(float(np.std(v_vals, ddof=1)), 5) if len(v_vals) > 1 else 0.0,
            "known_10100frames_micro_mae_eA_mean": round(float(np.mean(k_vals)), 5),
            "known_10100frames_micro_mae_eA_std": round(float(np.std(k_vals, ddof=1)), 5) if len(k_vals) > 1 else 0.0,
        }

    out_doc = {
        "protocol": {
            "dataset": "QM7-X v2.0 (Zenodo 4288677, PBE0/def2-TZVPPD vDIP in e*A)",
            "model_supervision": "Energy + Forces ONLY (zero dipole supervision during potential training)",
            "split_seed": 123,
            "n_train_fit_frames": int(len(train_idx)),
            "n_train_unique_graphs": int(len(np.unique(idmol[train_idx]))),
            "n_val_unseen_frames": int(len(val_unseen_idx)),
            "n_val_unseen_graphs": 25,
            "n_test_unknown_frames": int(len(test_unk_idx)),
            "n_test_unknown_graphs": 25,
            "published_unknown_idmols": list(PUBLISHED_UNKNOWN_IDMOLS),
            "eA_to_debye": EA_TO_DEBYE,
            "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        },
        "zero_dipole_baseline_unseen_25graphs": {
            "macro_graph_dipole_vec_mae_eA": zero_unk["macro_graph_dipole_vec_mae_eA"],
            "macro_graph_dipole_vec_mae_debye": zero_unk["macro_graph_dipole_vec_mae_debye"],
            "macro_within_isomer_delta_dipole_vec_mae_eA": zero_unk["macro_conf_delta_dipole_vec_mae_eA"],
            "macro_within_conformer_vib_delta_dipole_vec_mae_eA": zero_unk["macro_vib_delta_dipole_vec_mae_eA"],
        },
        "three_seed_summary": multi_seed_summary,
        "per_seed": per_seed_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_doc, indent=2))
    print(f"\nSaved complete frozen QM7-X dipole probe analysis -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
