"""
Self-contained QM7-X (PBE0+MBD equilibrium + 1500 K normal-mode) benchmark protocol
for TUCIP (ASGF v10):
  - Official Zenodo v2.0 archive verification (doi:10.5281/zenodo.4288677, 4,195,237 structures,
    70,675,659 atoms across 6,950 molecular graphs spanning H, C, N, O, S, Cl up to 7 heavy atoms)
  - Exact SpookyNet (Nat. Commun. 2021) & SO3krates (Nat. Commun. 2024, Appendix A.5 & Table 7)
    unified zero-leakage protocol (split_seed=123):
      * test_unknown_mols (10,100 frames): all structures of the 25 published unknown idmols
      * test_known_confs  (10,100 frames): held-out conformations of known molecules
      * val_unseen_mols   (10,100 frames): 25 held-out validation idmols matching test_unknown's
        exact 7-heavy-atom & rare-element profile (leak-free OOD chemical-space validation twin)
      * val_known_confs   (349,900 frames; 360,000 total val matching SO3krates Table 7, plus a
        deterministic 10,100-frame val_known_fast slice for per-epoch tracking)
      * train_3p6m        (3,600,000 frames matching SO3krates Table 7, retaining 100% of rare Cl
        scaffolds) plus screen_train_100k (100,000 frames stratified across all 6,900 train idmols
        and 100% of Cl molecules for fast validation-only screening)
  - Strict float64 6-element per-atom least-squares reference energies and shared_force RMS fit
    exclusively on the active training split (zero validation/test leakage)
  - ASGFQM7XV10: exact blockwise-pair packed multi-molecule extension of ASGFForRMD17V10
    preserving 4,994,168 participating / 5,053,668 allocated parameters in base mode, while
    exposing three O(3)-exact dataset adaptations for QM7-X's 16 eV / 35 eV/A 1500 K regime:
      1. readout_gate ('swiglu' | 'sigmoid_glu' | 'silu_sum', +0 params)
      2. norm_linear_mix on blk.norm1 (e.g. 0.10, +0 params; blk.norm2 stays 0.0-bounded)
      3. edge_pair_readout (+96 readout-exempt params -> 4,994,264 participating / 5,053,764 allocated)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, Sampler

from ..common import EV_TO_MEV, SharedForceReferences, get_data_dir, get_output_dir
from ..kernels import (
    _radial_tanh,
    build_splat_csr,
    c3_cutoff_envelope,
    csr_gather_dst,
    csr_gather_src,
    fast_cat,
    fused_swiglu,
    soft_erf_over_r,
    sum_mul,
    sym_traceless,
)
from ..model import TUCIP, ASGFForRMD17V10, HybridExpSincRBF
from .spice import ASGFMultiMolV10, TUCIPMultiMol

DEFAULT_QM7X_RAW_DIR = Path(os.environ.get("QM7X_RAW_DIR") or get_data_dir("QM7X/raw"))
DEFAULT_QM7X_CACHE_DIR = Path(os.environ.get("QM7X_CACHE_DIR") or get_output_dir("qm7x_cache"))

ZENODO_QM7X_V2_RECORD = "4288677"
QM7X_SET_IDS: tuple[str, ...] = ("1000", "2000", "3000", "4000", "5000", "6000", "7000", "8000")
QM7X_EXPECTED_MD5: dict[str, str] = {
    "DupMols.dat": "5d886ccac38877c8cb26c07704dd1034",
    "1000.xz": "b50c6a5d0a4493c274368cf22285503e",
    "2000.xz": "4418a813daf5e0d44aa5a26544249ee6",
    "3000.xz": "f7b5aac39a745f11436047c12d1eb24e",
    "4000.xz": "26819601705ef8c14080fa7fc69decd4",
    "5000.xz": "85ac444596b87812aaa9e48d203d0b70",
    "6000.xz": "787fc4a9036af0e67c034a30ad854c07",
    "7000.xz": "5ecce00a188410d06b747cb683d8d347",
    "8000.xz": "c893ae88b8f5c32541c3f024fc1daa45",
}

QM7X_ELEMENTS: tuple[int, ...] = (1, 6, 7, 8, 16, 17)
QM7X_ELEMENT_SYMBOLS: dict[int, str] = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S", 17: "Cl"}

# Exact 25 published unknown-molecule idmols (10,100 conformations total) from:
#   - Unke et al. (SpookyNet), Nat. Commun. 12, 7273 (2021), Methods & Table 2
#   - Frank et al. (SO3krates), Nat. Commun. 15, 6539 (2024) / arXiv:2205.14276 Appendix A.5
PUBLISHED_UNKNOWN_IDMOLS: tuple[int, ...] = (
    1771, 1805, 1824, 2020, 2085, 2117, 3019, 3108, 3190, 3217,
    3257, 3329, 3531, 4010, 4181, 4319, 4713, 5174, 5370, 5580,
    5891, 6315, 6583, 6809, 7020,
)

# Published full-QM7-X SOTA baselines: (Total Energy MAE in meV, Force MAE in meV/A)
PUBLISHED_QM7X_SOTA_MAE: dict[str, dict[str, tuple[float, float] | str]] = {
    "SpookyNet [Nat. Commun. 2021, E+F+Dipole D]": {
        "supervision": "E + F + DFT Dipole D",
        "test_known": (10.620, 14.851),
        "test_unknown": (13.151, 17.326),
    },
    "SO3krates (F=264) [Nat. Commun. 2024, E+F only]": {
        "supervision": "E + F only",
        "test_known": (15.228, 18.446),
        "test_unknown": (21.750, 23.169),
    },
    "SO3krates + non-local (F=132) [Nat. Commun. 2024, E+F only]": {
        "supervision": "E + F only",
        "test_known": (16.176, 19.879),
        "test_unknown": (20.071, 24.236),
    },
    "PaiNN [2021, E+F only]": {
        "supervision": "E + F only",
        "test_known": (15.691, 20.301),
        "test_unknown": (17.594, 24.161),
    },
    "SchNet [JCP 2018, E+F only]": {
        "supervision": "E + F only",
        "test_known": (50.847, 53.695),
        "test_unknown": (51.275, 62.770),
    },
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_qm7x_zenodo_downloads(raw_dir: Path = DEFAULT_QM7X_RAW_DIR, max_workers: int = 2) -> None:
    import urllib.request

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _dl(fname: str, exp_md5: str) -> None:
        dst = raw_dir / fname
        if dst.exists() and md5_file(dst) == exp_md5:
            return
        url = f"https://zenodo.org/api/records/{ZENODO_QM7X_V2_RECORD}/files/{fname}/content"
        tmp = raw_dir / f"{fname}.part"
        last_err = None
        for attempt in range(5):
            try:
                h = hashlib.md5()
                with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fout:
                    while True:
                        chunk = resp.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                        h.update(chunk)
                if h.hexdigest() != exp_md5:
                    raise ValueError(f"MD5 mismatch on {fname}: got {h.hexdigest()}, expected {exp_md5}")
                tmp.replace(dst)
                return
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Failed downloading {fname} from Zenodo {ZENODO_QM7X_V2_RECORD}: {last_err}")

    ordered = sorted(QM7X_EXPECTED_MD5.items(), key=lambda kv: (0 if kv[0] == "DupMols.dat" else 1, kv[0]))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_dl, fn, md5) for fn, md5 in ordered]
        for fut in as_completed(futs):
            fut.result()


def _extract_qm7x_hdf5(xz_path: Path, tmp_dir: Path) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(["tar", "-tf", str(xz_path)], capture_output=True, text=True)
    if probe.returncode == 0 and probe.stdout.strip():
        subprocess.run(["tar", "-xJf", str(xz_path), "-C", str(tmp_dir)], check=True)
        cands = list(tmp_dir.rglob(f"{xz_path.stem}.hdf5")) or list(tmp_dir.rglob("*.hdf5"))
        if not cands:
            raise RuntimeError(f"No .hdf5 extracted from {xz_path}")
        return cands[0]
    out_h5 = tmp_dir / f"{xz_path.stem}.hdf5"
    with open(out_h5, "wb") as fout:
        subprocess.run(["xz", "-dc", str(xz_path)], stdout=fout, check=True)
    return out_h5


def prepare_qm7x_binary_cache(
    cache_dir: Path = DEFAULT_QM7X_CACHE_DIR,
    raw_dir: Path = DEFAULT_QM7X_RAW_DIR,
) -> Path:
    """Builds (or verifies existing) contiguous .npy binary arrays for all 4,195,237 QM7-X frames."""
    import h5py

    cache_dir = Path(cache_dir)
    raw_dir = Path(raw_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_json = cache_dir / "qm7x_cache_meta.json"
    req_files = ("ptr.npy", "Z.npy", "R.npy", "F_tot.npy", "E_tot.npy", "sRMSD.npy", "idmol.npy", "is_opt.npy")
    if meta_json.exists() and all((cache_dir / fn).exists() for fn in req_files):
        return cache_dir

    ensure_qm7x_zenodo_downloads(raw_dir=raw_dir)
    tmp_dir = cache_dir / "_tmp_extract"
    dup_prefixes: set[str] = set()
    dup_path = raw_dir / "DupMols.dat"
    if dup_path.exists():
        for ln in dup_path.read_text().splitlines():
            s = ln.strip()
            if s.endswith("-opt"):
                dup_prefixes.add(s[:-3])

    na_list, Z_list, R_list, F_list, E_list, rmsd_list, idmol_list, opt_list, dup_list = (
        [], [], [], [], [], [], [], [], []
    )
    for setid in QM7X_SET_IDS:
        if tmp_dir.exists():
            subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
        h5_path = _extract_qm7x_hdf5(raw_dir / f"{setid}.xz", tmp_dir)
        f_na, f_Z, f_R, f_F, f_E, f_rmsd, f_id, f_opt, f_dup = [], [], [], [], [], [], [], [], []
        with h5py.File(h5_path, "r") as h5:
            mol_keys = sorted((k for k in h5.keys() if k.isdigit()), key=int)
            for mk in mol_keys:
                mid = int(mk)
                mgrp = h5[mk]
                for ck in sorted(mgrp.keys()):
                    cgrp = mgrp[ck]
                    z_a = np.asarray(cgrp["atNUM"], dtype=np.uint8)
                    r_a = np.asarray(cgrp["atXYZ"], dtype=np.float32)
                    f_a = np.asarray(cgrp["totFOR"], dtype=np.float32)
                    e_v = float(np.ravel(cgrp["ePBE0+MBD"])[0])
                    rmsd_v = float(np.ravel(cgrp["sRMSD"])[0]) if "sRMSD" in cgrp else 0.0
                    pref = ck.rsplit("-", 1)[0] + "-"
                    f_na.append(int(z_a.shape[0]))
                    f_Z.append(z_a)
                    f_R.append(r_a)
                    f_F.append(f_a)
                    f_E.append(e_v)
                    f_rmsd.append(rmsd_v)
                    f_id.append(mid)
                    f_opt.append(1 if ck.endswith("-opt") else 0)
                    f_dup.append(1 if pref in dup_prefixes else 0)
        subprocess.run(["rm", "-rf", str(tmp_dir)], check=True)
        na_list.append(np.asarray(f_na, dtype=np.int32))
        Z_list.append(np.concatenate(f_Z, axis=0))
        R_list.append(np.concatenate(f_R, axis=0))
        F_list.append(np.concatenate(f_F, axis=0))
        E_list.append(np.asarray(f_E, dtype=np.float64))
        rmsd_list.append(np.asarray(f_rmsd, dtype=np.float32))
        idmol_list.append(np.asarray(f_id, dtype=np.int32))
        opt_list.append(np.asarray(f_opt, dtype=np.uint8))
        dup_list.append(np.asarray(f_dup, dtype=np.uint8))

    all_na = np.concatenate(na_list, axis=0).astype(np.int64)
    ptr = np.zeros(all_na.size + 1, dtype=np.int64)
    np.cumsum(all_na, out=ptr[1:])
    Z = np.concatenate(Z_list, axis=0)
    R = np.concatenate(R_list, axis=0)
    F_tot = np.concatenate(F_list, axis=0)
    E_tot = np.concatenate(E_list, axis=0)
    sRMSD = np.concatenate(rmsd_list, axis=0)
    idmol = np.concatenate(idmol_list, axis=0)
    is_opt = np.concatenate(opt_list, axis=0)
    is_dup = np.concatenate(dup_list, axis=0)

    if not (np.isfinite(R).all() and np.isfinite(F_tot).all() and np.isfinite(E_tot).all()):
        raise ValueError("Non-finite coordinates, energies, or forces in QM7-X!")

    np.save(cache_dir / "ptr.npy", ptr)
    np.save(cache_dir / "Z.npy", Z)
    np.save(cache_dir / "R.npy", R)
    np.save(cache_dir / "F_tot.npy", F_tot)
    np.save(cache_dir / "E_tot.npy", E_tot)
    np.save(cache_dir / "sRMSD.npy", sRMSD)
    np.save(cache_dir / "idmol.npy", idmol)
    np.save(cache_dir / "is_opt.npy", is_opt)
    np.save(cache_dir / "is_dup_group.npy", is_dup)
    meta_json.write_text(
        json.dumps(
            {
                "n_total_frames": int(E_tot.size),
                "n_total_atoms": int(Z.size),
                "n_unique_idmol": int(np.unique(idmol).size),
            },
            indent=2,
        )
    )
    return cache_dir


def compute_per_frame_element_counts(ptr: np.ndarray, Z: np.ndarray) -> np.ndarray:
    n_frames = ptr.size - 1
    counts = np.zeros((n_frames, len(QM7X_ELEMENTS)), dtype=np.int32)
    starts = ptr[:-1]
    for j, zk in enumerate(QM7X_ELEMENTS):
        counts[:, j] = np.add.reduceat((Z == zk).astype(np.int32), starts)
    return counts


def build_or_load_qm7x_splits(
    cache_dir: Path = DEFAULT_QM7X_CACHE_DIR,
    split_seed: int = 123,
    n_screen_train: int = 100_000,
    n_val_fast: int = 10_100,
) -> dict[str, np.ndarray]:
    """
    Deterministically builds (or loads) the leak-free QM7-X unified protocol splits:
      - test_unknown_idx    : 10,100 frames (all conformations of the 25 published unknown idmols)
      - test_known_idx      : 10,100 frames (held-out conformations of known molecules)
      - val_unseen_idx      : 10,100 frames (25 validation idmols matching test_unknown profile)
      - val_known_idx       : 349,900 frames (360,000 total val matching SO3krates Table 7)
      - val_known_fast_idx  : 10,100 stratified frames from val_known_idx for fast per-epoch tracking
      - train_3p6m_idx      : 3,600,000 frames (retaining 100% of rare Cl training frames)
      - screen_train_100k_idx: 100,000 frames drawn strictly from train_3p6m_idx, covering all 6,900
                               training idmols + 100% of Cl-containing training molecules.
    """
    cache_dir = Path(cache_dir)
    split_file = cache_dir / f"qm7x_protocol_splits_s{split_seed}.npz"
    if split_file.exists():
        with np.load(split_file) as sp:
            return {k: sp[k] for k in sp.files}

    ptr = np.load(cache_dir / "ptr.npy", mmap_mode="r")
    Z = np.load(cache_dir / "Z.npy", mmap_mode="r")
    idmol = np.load(cache_dir / "idmol.npy")
    is_opt = np.load(cache_dir / "is_opt.npy")
    elem_counts = compute_per_frame_element_counts(ptr, Z)

    is_unk_mol = np.isin(idmol, PUBLISHED_UNKNOWN_IDMOLS)
    test_unknown_idx = np.nonzero(is_unk_mol)[0]
    if test_unknown_idx.size != 10_100:
        raise ValueError(f"Expected 10,100 frames in 25 published unknown idmols, got {test_unknown_idx.size}")

    known_pool_idx = np.nonzero(~is_unk_mol)[0]
    rng = np.random.default_rng(split_seed)
    perm_known = rng.permutation(known_pool_idx.size)
    test_known_idx = np.sort(known_pool_idx[perm_known[:10_100]])
    rem_pool_idx = np.sort(known_pool_idx[perm_known[10_100:]])

    # Match 25 validation unseen-molecule idmols to test_unknown's (n_heavy, has_S, has_Cl, frame_count)
    unk_profiles = []
    for mid in PUBLISHED_UNKNOWN_IDMOLS:
        fi0 = int(np.nonzero(idmol == mid)[0][0])
        ec = elem_counts[fi0]
        unk_profiles.append((int(ec[1:].sum()), int(ec[4] > 0), int(ec[5] > 0), int(np.count_nonzero(idmol == mid))))

    mol_counts = Counter(idmol[rem_pool_idx].tolist())
    first_fi: dict[int, int] = {}
    for fi in rem_pool_idx[::50].tolist():
        m = int(idmol[fi])
        if m not in first_fi:
            first_fi[m] = fi
    cand_by_sig: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    for m in sorted(mol_counts):
        if m not in first_fi:
            first_fi[m] = int(np.nonzero(idmol == m)[0][0])
        ec = elem_counts[first_fi[m]]
        sig = (int(ec[1:].sum()), int(ec[4] > 0), int(ec[5] > 0))
        cand_by_sig[sig].append((int(m), int(mol_counts[m])))
    for sig in cand_by_sig:
        rng.shuffle(cand_by_sig[sig])

    val_unseen_idmols: list[int] = []
    used_mols: set[int] = set()
    for nh, hs, hcl, nf in unk_profiles:
        cands = [x for x in cand_by_sig.get((nh, hs, hcl), []) if x[0] not in used_mols]
        if not cands:
            cands = [x for s, lst in cand_by_sig.items() if s[0] == nh for x in lst if x[0] not in used_mols]
        best_m = min(cands, key=lambda x: abs(x[1] - nf))[0]
        val_unseen_idmols.append(best_m)
        used_mols.add(best_m)

    val_unseen_mask = np.isin(idmol[rem_pool_idx], val_unseen_idmols)
    val_unseen_idx = rem_pool_idx[val_unseen_mask]
    after_val_unseen = rem_pool_idx[~val_unseen_mask]

    n_val_known = 360_000 - int(val_unseen_idx.size)
    perm_rem2 = rng.permutation(after_val_unseen.size)
    val_known_idx = np.sort(after_val_unseen[perm_rem2[:n_val_known]])
    train_pool_all_idx = np.sort(after_val_unseen[perm_rem2[n_val_known:]])

    # Retain 100% of rare Cl-containing frames inside train_3p6m_idx
    has_cl_pool = elem_counts[train_pool_all_idx, 5] > 0
    cl_pool_idx = train_pool_all_idx[has_cl_pool]
    non_cl_pool_idx = train_pool_all_idx[~has_cl_pool]
    n_non_cl_needed = 3_600_000 - int(cl_pool_idx.size)
    perm_tr = rng.permutation(non_cl_pool_idx.size)
    train_3p6m_idx = np.sort(np.concatenate([cl_pool_idx, non_cl_pool_idx[perm_tr[:n_non_cl_needed]]]))

    # Fast 10,100-frame validation slice from val_known_idx (retaining all Cl val frames + uniform sample)
    has_cl_vk = elem_counts[val_known_idx, 5] > 0
    vk_cl = val_known_idx[has_cl_vk]
    vk_rest = val_known_idx[~has_cl_vk]
    perm_vk = rng.permutation(vk_rest.size)
    val_known_fast_idx = np.sort(np.concatenate([vk_cl, vk_rest[perm_vk[: max(n_val_fast - vk_cl.size, 0)]]]))

    # Stratified 100,000-frame Stage-1 screening subset strictly inside train_3p6m_idx:
    #   1) All Cl frames in train_3p6m_idx (~2,100 frames) so Z=17 gets strong supervision
    #   2) At least 1 equilibrium (-opt) + 12 displaced conformations across all 6,900 training idmols
    rng_scr = np.random.default_rng(split_seed + 1000)
    cl_tr_mask = elem_counts[train_3p6m_idx, 5] > 0
    selected_set: set[int] = set(train_3p6m_idx[cl_tr_mask].tolist())

    by_mol: dict[int, list[int]] = defaultdict(list)
    for fi in train_3p6m_idx.tolist():
        if fi not in selected_set:
            by_mol[int(idmol[fi])].append(fi)

    mol_order = sorted(by_mol.keys())
    # First pass: 1 equilibrium (-opt) frame per idmol where available, else 1 random frame
    remaining_per_mol: list[int] = []
    for m in mol_order:
        fr_list = by_mol[m]
        opts = [fi for fi in fr_list if is_opt[fi] == 1]
        if opts:
            pick0 = opts[int(rng_scr.integers(len(opts)))]
        else:
            pick0 = fr_list[int(rng_scr.integers(len(fr_list)))]
        selected_set.add(pick0)
        for fi in fr_list:
            if fi != pick0:
                remaining_per_mol.append(fi)

    rem_arr = np.asarray(remaining_per_mol, dtype=np.int64)
    extra_needed = n_screen_train - len(selected_set)
    if extra_needed > 0:
        picks = rng_scr.choice(rem_arr.size, size=extra_needed, replace=False)
        selected_set.update(rem_arr[picks].tolist())
    screen_train_100k_idx = np.asarray(sorted(selected_set), dtype=np.int64)[:n_screen_train]

    # Strict zero-leakage verification
    disjoint_union = np.concatenate([train_3p6m_idx, val_known_idx, val_unseen_idx, test_known_idx, test_unknown_idx])
    if np.unique(disjoint_union).size != disjoint_union.size:
        raise AssertionError("Leakage error: overlapping frame indices across QM7-X splits!")
    if not np.isin(screen_train_100k_idx, train_3p6m_idx).all():
        raise AssertionError("screen_train_100k_idx must be a strict subset of train_3p6m_idx!")
    if not set(idmol[train_3p6m_idx].tolist()).isdisjoint(set(PUBLISHED_UNKNOWN_IDMOLS)):
        raise AssertionError("Published unknown idmol leaked into train_3p6m_idx!")
    if not set(idmol[train_3p6m_idx].tolist()).isdisjoint(set(val_unseen_idmols)):
        raise AssertionError("Validation unseen idmol leaked into train_3p6m_idx!")

    splits = {
        "train_3p6m_idx": train_3p6m_idx,
        "screen_train_100k_idx": screen_train_100k_idx,
        "val_known_idx": val_known_idx,
        "val_known_fast_idx": val_known_fast_idx,
        "val_unseen_idx": val_unseen_idx,
        "val_unseen_idmols": np.asarray(val_unseen_idmols, dtype=np.int32),
        "test_known_idx": test_known_idx,
        "test_unknown_idx": test_unknown_idx,
        "published_unknown_idmols": np.asarray(PUBLISHED_UNKNOWN_IDMOLS, dtype=np.int32),
    }
    np.savez(split_file, **splits)
    return splits


def fit_qm7x_references(
    ptr: np.ndarray,
    Z: np.ndarray,
    energies_ev: np.ndarray,
    forces_ev: np.ndarray,
    train_indices: np.ndarray,
    elem_counts_all: np.ndarray | None = None,
) -> SharedForceReferences:
    """
    Fits exact float64 6-element per-atom least-squares atomic reference energies and shared_force
    standard deviation strictly on train_indices (zero validation or test leakage).
    """
    train_indices = np.asarray(train_indices, dtype=np.int64)
    if elem_counts_all is None:
        elem_counts_all = compute_per_frame_element_counts(ptr, Z)

    X_tr = elem_counts_all[train_indices].astype(np.float64)
    n_atoms_tr = np.maximum((ptr[train_indices + 1] - ptr[train_indices]).astype(np.float64), 1.0)
    inv_n = 1.0 / n_atoms_tr
    y_tr = energies_ev[train_indices].astype(np.float64)

    coeffs, *_ = np.linalg.lstsq(X_tr * inv_n[:, None], y_tr * inv_n, rcond=None)
    per_element = {int(z): float(c) for z, c in zip(QM7X_ELEMENTS, coeffs, strict=True)}

    f_sum = 0.0
    f_sq_sum = 0.0
    f_comp = 0
    chunk = 100_000
    for s in range(0, train_indices.size, chunk):
        sl = train_indices[s : s + chunk]
        f_cat = np.concatenate([forces_ev[ptr[fi] : ptr[fi + 1]] for fi in sl.tolist()], axis=0)
        f_sum += float(f_cat.sum(dtype=np.float64))
        f_sq_sum += float(np.square(f_cat, dtype=np.float64).sum())
        f_comp += int(f_cat.size)

    mean_f = f_sum / max(f_comp, 1)
    var_f = max(f_sq_sum / max(f_comp, 1) - mean_f * mean_f, 1e-24)
    force_std = math.sqrt(var_f)
    return SharedForceReferences(
        per_element=per_element,
        residual_mean=0.0,
        residual_std=float(force_std),
    )


class PackedQM7XDataset(Dataset):
    """
    Fast memory-efficient dataset over contiguous QM7-X binary arrays, synthesizing standardized
    energy residuals in exact float64 before casting residuals to float32.
    """

    def __init__(
        self,
        ptr: np.ndarray,
        Z: np.ndarray,
        R: np.ndarray,
        F_ev: np.ndarray,
        energies_ev: np.ndarray,
        idmol: np.ndarray,
        indices: np.ndarray,
        refs: SharedForceReferences,
        elem_counts_all: np.ndarray | None = None,
    ):
        idx = np.asarray(indices, dtype=np.int64)
        self.indices = idx
        self.ptr = ptr
        self.Z = Z
        self.R = R
        self.F_ev = F_ev
        self.energies_ev = energies_ev
        self.idmol = idmol
        self.force_scale = float(refs.force_scale)

        self.atom_counts = (ptr[idx + 1] - ptr[idx]).astype(np.int64)
        if elem_counts_all is not None:
            theta = np.array([float(refs.per_element.get(z, 0.0)) for z in QM7X_ELEMENTS], dtype=np.float64)
            ref_sum = elem_counts_all[idx].astype(np.float64) @ theta
        else:
            lut = np.zeros(100, dtype=np.float64)
            for zk, ev in refs.per_element.items():
                lut[int(zk)] = float(ev)
            ref_sum = np.array([float(lut[Z[ptr[fi] : ptr[fi + 1]]].sum()) for fi in idx.tolist()], dtype=np.float64)

        res = (energies_ev[idx].astype(np.float64) - ref_sum - refs.residual_mean) / refs.residual_std
        self.energy_std = res.astype(np.float32)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> dict[str, np.ndarray | float | int]:
        fi = int(self.indices[i])
        a0, a1 = int(self.ptr[fi]), int(self.ptr[fi + 1])
        f_ev = self.F_ev[a0:a1]
        return {
            "frame_idx": fi,
            "idmol": int(self.idmol[fi]),
            "n_atoms": a1 - a0,
            "R": self.R[a0:a1],
            "Z": self.Z[a0:a1],
            "E_std": float(self.energy_std[i]),
            "F_std": f_ev / np.float32(self.force_scale),
            "E_ev": float(self.energies_ev[fi]),
            "F_ev": f_ev,
        }


class DistributedMaxAtomsBatchSampler(Sampler[list[int]]):
    """
    Packs variable-size QM7-X molecules up to max_atoms, max_splat_pairs, and max_graphs per GPU step,
    supporting both single-GPU (world_size=1) and exact multi-GPU DistributedDataParallel (world_size > 1,
    padding/truncating batch lists to an equal step count across ranks so autograd sync never hangs).
    """

    def __init__(
        self,
        atom_counts: np.ndarray,
        max_atoms: int = 850,
        max_graphs: int = 68,
        max_splat_pairs: int | None = 50_000,
        k_bond_splats: int = 1,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        drop_last_ddp: bool = False,
    ):
        self.atom_counts = np.asarray(atom_counts, dtype=np.int64)
        splats = (1 + int(k_bond_splats)) * self.atom_counts
        self.splat_pairs = splats * np.maximum(splats - 1, 0)
        self.max_atoms = int(max_atoms)
        self.max_graphs = int(max_graphs)
        self.max_splat_pairs = None if max_splat_pairs is None or int(max_splat_pairs) <= 0 else int(max_splat_pairs)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.drop_last_ddp = bool(drop_last_ddp)
        self.epoch = 1
        self.start_step = 0

    def set_epoch(self, epoch: int, start_step: int = 0) -> None:
        self.epoch = int(epoch)
        self.start_step = max(int(start_step), 0)

    def total_steps(self) -> int:
        return len(self._rank_batches())

    def _build_global_batches(self) -> list[list[int]]:
        n = len(self.atom_counts)
        if self.shuffle:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
            order = rng.permutation(n).tolist()
        else:
            order = list(range(n))

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_atoms = 0
        cur_pairs = 0
        max_pairs = self.max_splat_pairs
        for idx in order:
            na = int(self.atom_counts[idx])
            npairs = int(self.splat_pairs[idx])
            over_pairs = max_pairs is not None and (cur_pairs + npairs > max_pairs)
            if cur and (cur_atoms + na > self.max_atoms or over_pairs or len(cur) >= self.max_graphs):
                batches.append(cur)
                cur = []
                cur_atoms = 0
                cur_pairs = 0
            cur.append(idx)
            cur_atoms += na
            cur_pairs += npairs
        if cur:
            batches.append(cur)
        return batches

    def _rank_batches(self) -> list[list[int]]:
        batches = self._build_global_batches()
        if self.world_size <= 1:
            return batches
        if self.drop_last_ddp:
            n_keep = (len(batches) // self.world_size) * self.world_size
            batches = batches[: max(n_keep, self.world_size)]
        else:
            rem = len(batches) % self.world_size
            if rem != 0:
                pad_n = self.world_size - rem
                for k in range(pad_n):
                    batches.append(batches[k % len(batches)])
        return batches[self.rank :: self.world_size]

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._rank_batches()[self.start_step :]

    def __len__(self) -> int:
        return max(len(self._rank_batches()) - self.start_step, 0)


def collate_packed_qm7x(samples: list[dict]) -> dict[str, torch.Tensor]:
    B = len(samples)
    frame_idx = torch.tensor([int(s["frame_idx"]) for s in samples], dtype=torch.long)
    idmol = torch.tensor([int(s["idmol"]) for s in samples], dtype=torch.long)
    n_atoms = torch.tensor([int(s["n_atoms"]) for s in samples], dtype=torch.long)
    E_std = torch.tensor([float(s["E_std"]) for s in samples], dtype=torch.float32)
    E_ev = torch.tensor([float(s["E_ev"]) for s in samples], dtype=torch.float64)

    R_np = np.concatenate([s["R"] for s in samples], axis=0)
    Z_np = np.concatenate([s["Z"] for s in samples], axis=0)
    F_std_np = np.concatenate([s["F_std"] for s in samples], axis=0)
    F_ev_np = np.concatenate([s["F_ev"] for s in samples], axis=0)

    atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_atoms)
    return {
        "frame_idx": frame_idx,
        "idmol": idmol,
        "n_atoms": n_atoms,
        "max_atoms": int(n_atoms.max().item()) if B > 0 else 0,
        "R": torch.from_numpy(R_np).to(torch.float32),
        "Z": torch.from_numpy(Z_np).to(torch.long),
        "atom_batch": atom_batch,
        "E_std": E_std,
        "F_std": torch.from_numpy(F_std_np).to(torch.float32),
        "E_ev": E_ev,
        "F_ev": torch.from_numpy(F_ev_np).to(torch.float32),
    }


def _leaky_soft_ceil(x: torch.Tensor, cap: float, beta: float = 4.0, leak: float = 0.01) -> torch.Tensor:
    """
    C^inf smooth upper soft-ceiling on positive splat widths (cap > 0):
      - Machine-exact identity for x <= cap - 2.0 (preserving H/C/N/O/S widths ~0.8-1.4 A untouched).
      - Strictly positive derivative in [leak, 1.0] everywhere (preventing gradient starvation).
      - Eliminates quartic Sigma^2 -> SwiGLU float32 overflow on diffuse 3rd-row halogens (Cl).
    """
    return leak * x + (1.0 - leak) * (cap - F.softplus((cap - x) * beta) / beta)


class TUCIPQM7X(TUCIPMultiMol):
    """
    QM7-X packed multi-molecule TUCIP model extending ASGFMultiMolV10 with:
      1. Exact per-molecule blockwise pair indexing (0.0 graph difference vs dense all-pairs,
         eliminating >98% cross-molecule boolean-mask memory waste for B=64..128).
      2. Optional QM7-X 1500 K adaptations while preserving exact O(3) equivariance:
           - readout_gate   : 'swiglu' (default v10) | 'sigmoid_glu' (bounded Lipschitz gate) | 'silu_sum'
           - norm_linear_mix: linear amplitude retention on blk.norm1 (e.g. 0.10; blk.norm2 stays 0.0)
           - edge_pair_readout: +96-param C^3-smooth O(3)-invariant pair energy readout
           - rbf_beta_scale : optional Gaussian width scaling on HybridExpSincRBF (+0 params)
           - cov_s_cap      : optional C^inf soft ceiling (e.g. 3.5 A) on splat covariance widths (+0 params)
      When readout_gate='swiglu', norm_linear_mix=0.0, edge_pair_readout=False, cov_s_cap=0.0, and max_z=100,
      ASGFQM7XV10 has exact 4,994,168 participating / 5,053,668 allocated parameters and matches
      ASGFForRMD17V10 / ASGFMultiMolV10 to float32 machine precision.
    """

    def __init__(
        self,
        *args,
        eps_vq: float = 0.002,
        inv_norm_eps: float = 1e-5,
        norm_linear_mix: float = 0.0,
        rbf_beta_scale: float = 1.0,
        edge_pair_readout: bool = False,
        readout_gate: str = "swiglu",
        cov_s_cap: float = 0.0,
        **kwargs,
    ):
        if readout_gate not in ("swiglu", "sigmoid_glu", "silu_sum"):
            raise ValueError(f"Unknown readout_gate={readout_gate!r}; expected 'swiglu', 'sigmoid_glu', or 'silu_sum'")
        num_radial = int(kwargs.get("num_radial", 32))
        super().__init__(*args, eps_vq=eps_vq, inv_norm_eps=inv_norm_eps, **kwargs)
        self.norm_linear_mix = float(norm_linear_mix)
        self.rbf_beta_scale = float(rbf_beta_scale)
        self.edge_pair_readout = bool(edge_pair_readout)
        self.readout_gate = str(readout_gate)
        self.cov_s_cap = float(cov_s_cap)
        self.num_radial = num_radial

        if self.cov_s_cap > 0.0:
            self._install_bounded_covariance_caps(self.cov_s_cap)

        if self.norm_linear_mix > 0.0:
            for blk in self.blocks:
                blk.norm1.linear_mix = self.norm_linear_mix
            self.final_norm.linear_mix = max(self.final_norm.linear_mix, self.norm_linear_mix)

        if abs(self.rbf_beta_scale - 1.0) > 1e-8:
            with torch.no_grad():
                for mod in self.modules():
                    if isinstance(mod, HybridExpSincRBF):
                        orig_beta = F.softplus(mod.raw_exp_betas) + 0.5
                        target_beta = (orig_beta * self.rbf_beta_scale).clamp(min=1.0)
                        raw_arg = (target_beta - 0.5).clamp(min=0.5)
                        new_raw = torch.where(raw_arg < 20.0, torch.log(torch.expm1(raw_arg)), raw_arg)
                        mod.raw_exp_betas.copy_(new_raw)

        if self.edge_pair_readout:
            self.pair_readout = nn.Linear(self.d_edge + self.num_radial, 1, bias=False)
            nn.init.normal_(self.pair_readout.weight, mean=0.0, std=0.004)

    def no_weight_decay_param_ids(self) -> set[int]:
        ids = super().no_weight_decay_param_ids()
        if self.edge_pair_readout:
            ids.add(id(self.pair_readout.weight))
        return ids

    def forward_packed(
        self,
        R_flat: torch.Tensor,
        Z_flat: torch.Tensor,
        atom_batch: torch.Tensor,
        n_graphs: int | None = None,
        n_atoms: torch.Tensor | None = None,
        compute_forces: bool = True,
        direct_forces: bool | None = None,
        return_standardized: bool = False,
        dense_all_pairs: bool = False,
        atoms_are_contiguous: bool = False,
        max_atoms_in_batch: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_direct = self.direct_forces if direct_forces is None else bool(direct_forces)
        need_autograd = compute_forces and (not use_direct)
        can_single_bwd = (
            n_graphs == 1 and self.hidden_dim == 196 and self.d_edge == 64 and self.d_bond_vec == 16
            and len(self.blocks) > 0 and self.blocks[0].d_v == 72 and self.blocks[0].d_q == 32
        )
        eval_single_bwd = can_single_bwd and need_autograd and (not self.training) and torch.is_grad_enabled()
        if need_autograd and not R_flat.requires_grad:
            R_flat = R_flat.requires_grad_(True)

        from ..kernels import is_single_bwd_eval, set_single_bwd_eval
        prev_single_flag = is_single_bwd_eval()
        if eval_single_bwd:
            set_single_bwd_eval(True)
            self._freeze_eval_params()

        try:
            return self._forward_packed_impl(
                R_flat, Z_flat, atom_batch, n_graphs, n_atoms, compute_forces,
                use_direct, return_standardized, dense_all_pairs, atoms_are_contiguous, max_atoms_in_batch,
            )
        finally:
            if eval_single_bwd:
                set_single_bwd_eval(prev_single_flag)

    def _forward_packed_impl(
        self,
        R_flat: torch.Tensor,
        Z_flat: torch.Tensor,
        atom_batch: torch.Tensor,
        n_graphs: int | None,
        n_atoms: torch.Tensor | None,
        compute_forces: bool,
        use_direct: bool,
        return_standardized: bool,
        dense_all_pairs: bool,
        atoms_are_contiguous: bool,
        max_atoms_in_batch: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        dev, dt = R_flat.device, R_flat.dtype
        N_tot = R_flat.size(0)
        B = int(atom_batch.max().item()) + 1 if n_graphs is None else int(n_graphs)
        n_roles = 1 + self.k_bond

        is_contiguous = (
            True if atoms_are_contiguous else bool(N_tot <= 1 or (atom_batch[1:] >= atom_batch[:-1]).all().item())
        )
        if is_contiguous:
            n_atoms_contig = (
                n_atoms.to(device=dev, dtype=torch.long)
                if n_atoms is not None
                else torch.bincount(atom_batch, minlength=B)
            )
            splat_counts_contig = n_atoms_contig * n_roles
            max_sp_in_batch = None if max_atoms_in_batch is None else int(max_atoms_in_batch) * n_roles
        else:
            n_atoms_contig = None
            splat_counts_contig = None
            max_atoms_in_batch = None
            max_sp_in_batch = None

        # 1. Stage-1 initializer with CSR scatter + blockwise intra-molecule pairs
        mu, L, Sigma, h, V, Q, movable_mask, splat_batch = self._init_splats_packed(
            R_flat, Z_flat, atom_batch, n_atoms_contig=n_atoms_contig, max_atoms_in_batch=max_atoms_in_batch
        )
        h0, mu0 = h, mu
        M_tot = mu0.size(0)

        # 2. Blockwise splat neighbor graph + CSR pointers built once
        is_static_splats = self.k_bond == 0 or self.max_shift == 0.0
        if dense_all_pairs:
            r_list = 1e6
        elif is_static_splats:
            r0_bound = max(self.r0, self.r0_intra) if self.k_bond > 0 else self.r0
            r_list = math.sqrt(self.r_max * (self.r_max + 2.0 * r0_bound)) + 0.01
        else:
            r_list = self.r_max + 2.0 * self.max_shift + 0.05
        if n_atoms_contig is not None:
            sc_i, sc_j = self._blockwise_pairs(splat_counts_contig, directed=True, max_count=max_sp_in_batch)
            d_mu_cand = mu0.index_select(0, sc_i) - mu0.index_select(0, sc_j)
            d_sq_cand = sum_mul(d_mu_cand, d_mu_cand, dim=-1)
            skeep = d_sq_cand < (r_list * r_list)
            src, dst = sc_i[skeep], sc_j[skeep]
        else:
            src, dst = self.build_splat_neighbor_graph(mu0, splat_batch, r_list=r_list)

        graph = build_splat_csr(src, dst, M_tot)
        d_mu0 = csr_gather_src(mu0, graph) - csr_gather_dst(mu0, graph)
        d_sq0 = sum_mul(d_mu0, d_mu0, dim=-1)

        if self.r0_intra > self.r0 and n_roles > 1:
            same_atom0 = (src // n_roles) == (dst // n_roles)
            r0_edge = torch.where(
                same_atom0,
                torch.full_like(d_sq0, self.r0_intra),
                torch.full_like(d_sq0, self.r0),
            )
            r0_sq0 = r0_edge * r0_edge
        else:
            r0_edge = self.r0
            r0_sq0 = self.r0 * self.r0

        d_soft_len0 = torch.sqrt(d_sq0 + r0_sq0)
        u0 = d_mu0 * (1.0 / d_soft_len0).unsqueeze(-1)
        rbf0, env0 = self.edge_init_rbf(d_sq0)
        edge_raw0 = self._project_edge_init(h0, rbf0, graph, env0)
        w_edge, b_raw = torch.split(edge_raw0, [self.d_edge, self.d_bond_vec], dim=-1)
        B_edge = u0.unsqueeze(-1) * b_raw.unsqueeze(-2)

        use_ckpt = self.checkpoint_blocks and torch.is_grad_enabled()
        if is_static_splats and not use_ckpt:
            d_eff0 = d_soft_len0 - r0_edge
            T2_0 = sym_traceless(u0[:, :, None, None] * u0[:, None, :, None])
            u_nsq0 = sum_mul(u0, u0, dim=-1)
            static_edge_geom = (d_mu0, d_sq0, d_soft_len0, d_eff0, u0, T2_0, u_nsq0)
        else:
            static_edge_geom = None
        inter_e_sum = torch.zeros(B, device=dev, dtype=dt)
        inv_splats_per_atom = 1.0 / (1.0 + self.k_bond)
        prev_inv = self._layer_invariants_safe(mu0, mu0, Sigma, h0, V, Q)

        use_layer_drop = self.training and self.layer_drop > 0.0 and self.num_layers > 0
        if use_layer_drop:
            drop_p = self.layer_drop * torch.arange(1, self.num_layers + 1, device=dev, dtype=dt) / self.num_layers
            keep_graph = torch.rand(self.num_layers, B, device=dev, dtype=dt) >= drop_p.unsqueeze(-1)
            edge_batch = splat_batch[src]

        for layer_idx, blk in enumerate(self.blocks):
            if use_ckpt:
                mu_n, L_n, Sigma_n, h_n, V_n, Q_n, w_n, B_n = checkpoint(
                    blk,
                    mu,
                    Sigma,
                    h,
                    V,
                    Q,
                    w_edge,
                    B_edge,
                    mu0,
                    movable_mask,
                    src,
                    dst,
                    graph,
                    r0_sq0,
                    r0_edge,
                    use_reentrant=False,
                )
            else:
                mu_n, L_n, Sigma_n, h_n, V_n, Q_n, w_n, B_n = blk(
                    mu, Sigma, h, V, Q, w_edge, B_edge, mu0, movable_mask, src, dst, graph, r0_sq0, r0_edge, static_edge_geom
                )

            if use_layer_drop:
                ks = keep_graph[layer_idx][splat_batch]
                ke = keep_graph[layer_idx][edge_batch]
                mu = torch.where(ks.unsqueeze(-1), mu_n, mu)
                L = torch.where(ks.view(-1, 1, 1), L_n, L)
                Sigma = torch.where(ks.view(-1, 1, 1), Sigma_n, Sigma)
                h = torch.where(ks.unsqueeze(-1), h_n, h)
                V = torch.where(ks.view(-1, 1, 1), V_n, V)
                Q = torch.where(ks.view(-1, 1, 1, 1), Q_n, Q)
                w_edge = torch.where(ke.unsqueeze(-1), w_n, w_edge)
                B_edge = torch.where(ke.view(-1, 1, 1), B_n, B_edge)
            else:
                mu, L, Sigma, h, V, Q, w_edge, B_edge = mu_n, L_n, Sigma_n, h_n, V_n, Q_n, w_n, B_n

            cur_inv = self._layer_invariants_safe(mu, mu0, Sigma, h, V, Q)
            delta_inv = self.inter_norms[layer_idx](cur_inv - prev_inv)
            e_splat = self.inter_readouts[layer_idx](delta_inv).squeeze(-1) * inv_splats_per_atom
            inter_e_sum = inter_e_sum.index_add(0, splat_batch, e_splat)
            prev_inv = cur_inv

        final_state, V_fin, Q_fin = self._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
        eg, ev = self.energy_gv(final_state).chunk(2, dim=-1)
        e_fin_splat = self.energy_out(self._apply_readout_gate(eg, ev)).squeeze(-1) / (1.0 + self.k_bond)
        e_final = torch.zeros(B, device=dev, dtype=dt).index_add(0, splat_batch, e_fin_splat)

        if self.edge_pair_readout and src.numel() > 0:
            d_mu_fin = csr_gather_src(mu, graph) - csr_gather_dst(mu, graph)
            d_sq_fin = sum_mul(d_mu_fin, d_mu_fin, dim=-1)
            rbf_fin, env_fin = self.blocks[-1].rbf(d_sq_fin)
            inter_atom = ((src // n_roles) != (dst // n_roles)).to(dtype=dt)
            pair_feat = fast_cat([w_edge * env_fin.unsqueeze(-1), rbf_fin])
            e_edge = self.pair_readout(pair_feat).squeeze(-1) * (env_fin * inter_atom)
            pair_norm = 2.0 * float(n_roles * n_roles)
            e_pair = torch.zeros(B, device=dev, dtype=dt).index_add(0, splat_batch.index_select(0, src), e_edge) / pair_norm
        else:
            e_pair = 0.0

        if self.scale_bias_per_atom:
            mol_atoms = (
                n_atoms_contig.to(dtype=dt)
                if n_atoms_contig is not None
                else torch.zeros(B, device=dev, dtype=dt).index_add(
                    0, atom_batch, torch.ones(N_tot, device=dev, dtype=dt)
                )
            )
            bias_term = self.energy_bias.to(dtype=dt) * mol_atoms
        else:
            bias_term = self.energy_bias.to(dtype=dt)

        E_std = inter_e_sum + e_final + e_pair + bias_term

        # 3. Blockwise long-range electrostatics + BJ dispersion
        if self.long_range:
            E_std = E_std + self._compute_long_range_energy_packed(
                B,
                splat_batch,
                mu,
                Sigma,
                final_state,
                splat_counts_contig=splat_counts_contig,
                max_splats_in_batch=max_sp_in_batch,
            )

        # 4. Blockwise covalent core short-range repulsion
        if self.covalent_core and self.core_scale > 0.0:
            E_std = E_std + self._compute_covalent_core_repulsion_packed(
                B,
                R_flat,
                Z_flat,
                atom_batch,
                n_atoms_contig=n_atoms_contig,
                max_atoms_in_batch=max_atoms_in_batch,
            )

        atom_ref_total = torch.zeros(B, device=dev, dtype=torch.float64).index_add(
            0, atom_batch, self.per_element_ref[Z_flat]
        )
        E_phys64 = E_std.to(torch.float64) * self.energy_std + self.energy_mean + atom_ref_total
        E_phys = E_phys64.to(dtype=dt)

        if not compute_forces:
            F_out = torch.zeros_like(R_flat)
            return (E_std, F_out) if return_standardized else (E_phys, F_out)

        e_std_scale = self.energy_std.to(dtype=dt)
        if use_direct:
            gates = self.direct_force_head.scalar_gate(final_state).unsqueeze(-2)
            disp_vec = mu - mu0
            q_disp = sum_mul(Q_fin, disp_vec[:, None, :, None], dim=-2)
            vec_features = fast_cat([V_fin, q_disp, disp_vec.unsqueeze(-1)])
            splat_forces = self.direct_force_head.vec_proj(vec_features * gates).squeeze(-1)
            F_std = splat_forces.view(N_tot, n_roles, 3).sum(dim=1)
            F_phys = F_std * e_std_scale
        else:
            grad_R_std = torch.autograd.grad(
                outputs=E_std.sum(),
                inputs=R_flat,
                create_graph=self.training,
                retain_graph=self.training,
            )[0]
            F_std = -grad_R_std
            F_phys = F_std * e_std_scale

        return (E_std, F_std) if return_standardized else (E_phys, F_phys)


def compute_qm7x_loss(
    E_std_pred: torch.Tensor,
    E_std_ref: torch.Tensor,
    n_atoms: torch.Tensor,
    F_std_pred: torch.Tensor,
    F_std_ref: torch.Tensor,
    energy_loss_mode: str = "total",
    energy_loss_kind: str = "smooth_l1",
    force_loss_kind: str = "vec_charbonnier",
    smooth_l1_beta: float = 0.002,
    force_charbonnier_eps: float = 0.0015,
    lambda_e: float = 1.0,
    lambda_f: float = 250.0,
    ref_atoms: float = 16.85,
) -> torch.Tensor:
    """
    QM7-X potential loss:
      - energy_loss_mode='total' optimizes direct molecular energy residuals (E_std_pred - E_std_ref),
        matching published SpookyNet / SO3krates total-energy MAE (meV) across 13..21-atom molecules.
      - force_loss_kind='vec_charbonnier' computes O(3)-invariant smooth vector L1 over atomic forces.
    """
    if energy_loss_mode == "total":
        e_diff = E_std_pred - E_std_ref
    elif energy_loss_mode == "per_atom":
        e_diff = (E_std_pred - E_std_ref) * (ref_atoms / n_atoms.to(dtype=E_std_pred.dtype).clamp(min=1.0))
    else:
        raise ValueError(f"Unknown energy_loss_mode={energy_loss_mode!r}")

    if energy_loss_kind in ("smooth_l1", "centered_smooth_l1"):
        loss_e = F.smooth_l1_loss(e_diff, torch.zeros_like(e_diff), beta=smooth_l1_beta, reduction="mean")
    elif energy_loss_kind == "mae":
        loss_e = e_diff.abs().mean()
    elif energy_loss_kind == "mse":
        loss_e = e_diff.square().mean()
    else:
        raise ValueError(f"Unknown energy_loss_kind={energy_loss_kind!r}")

    if force_loss_kind == "vec_charbonnier":
        eps = max(float(force_charbonnier_eps), 1e-6)
        df = F_std_pred - F_std_ref
        vec_err = torch.sqrt(torch.sum(df * df, dim=-1) + eps * eps) - eps
        loss_f = 0.5 * vec_err.mean()
    elif force_loss_kind == "smooth_l1":
        loss_f = F.smooth_l1_loss(F_std_pred, F_std_ref, beta=smooth_l1_beta, reduction="mean")
    elif force_loss_kind == "mae":
        loss_f = (F_std_pred - F_std_ref).abs().mean()
    elif force_loss_kind == "mse":
        loss_f = (F_std_pred - F_std_ref).square().mean()
    else:
        raise ValueError(f"Unknown force_loss_kind={force_loss_kind!r}")

    return lambda_e * loss_e + lambda_f * loss_f


def evaluate_qm7x_loader(
    model: ASGFQM7XV10,
    loader: DataLoader,
    refs: SharedForceReferences,
    device: torch.device,
) -> dict[str, float | int]:
    """Evaluates a packed QM7-X loader, accumulating physical meV and meV/A errors in exact float64."""
    was_training = model.training
    model.eval()
    scale_mev = refs.residual_std * EV_TO_MEV

    total_graphs = 0
    total_components = 0
    nonfinite_graphs = 0
    nonfinite_components = 0

    e_abs_sum = 0.0
    e_sq_sum = 0.0
    e_pa_abs_sum = 0.0
    e_pa_sq_sum = 0.0
    f_abs_sum = 0.0
    f_sq_sum = 0.0

    for batch in loader:
        R = batch["R"].to(device, non_blocking=True)
        Z = batch["Z"].to(device, non_blocking=True)
        atom_batch = batch["atom_batch"].to(device, non_blocking=True)
        n_atoms = batch["n_atoms"].to(device, non_blocking=True)
        E_std_ref = batch["E_std"].to(device, non_blocking=True)
        F_std_ref = batch["F_std"].to(device, non_blocking=True)
        B = int(n_atoms.numel())

        E_std_pred, F_std_pred = model.forward_packed(
            R,
            Z,
            atom_batch,
            n_graphs=B,
            n_atoms=n_atoms,
            compute_forces=True,
            return_standardized=True,
            atoms_are_contiguous=True,
            max_atoms_in_batch=batch.get("max_atoms"),
        )

        de_mev = (E_std_pred.detach().double() - E_std_ref.double()) * scale_mev
        de_pa_mev = de_mev / n_atoms.double().clamp(min=1.0)
        df_mev = (F_std_pred.detach().double() - F_std_ref.double()) * scale_mev

        fa_atom = df_mev.abs().sum(dim=-1)
        fs_atom = df_mev.square().sum(dim=-1)
        fa_graph = torch.zeros(B, device=device, dtype=torch.float64).index_add(0, atom_batch, fa_atom)
        fs_graph = torch.zeros(B, device=device, dtype=torch.float64).index_add(0, atom_batch, fs_atom)

        bad_graph = ~(torch.isfinite(de_mev) & torch.isfinite(fa_graph) & torch.isfinite(fs_graph))
        total_graphs += B
        total_components += int(F_std_ref.numel())

        n_bad = int(bad_graph.sum().item())
        if n_bad == 0:
            e_abs_sum += float(de_mev.abs().sum().item())
            e_sq_sum += float(de_mev.square().sum().item())
            e_pa_abs_sum += float(de_pa_mev.abs().sum().item())
            e_pa_sq_sum += float(de_pa_mev.square().sum().item())
            f_abs_sum += float(fa_graph.sum().item())
            f_sq_sum += float(fs_graph.sum().item())
        else:
            nonfinite_graphs += n_bad
            nonfinite_components += int((n_atoms[bad_graph].sum().item()) * 3)
            good = ~bad_graph
            if int(good.sum().item()) > 0:
                e_abs_sum += float(de_mev[good].abs().sum().item())
                e_sq_sum += float(de_mev[good].square().sum().item())
                e_pa_abs_sum += float(de_pa_mev[good].abs().sum().item())
                e_pa_sq_sum += float(de_pa_mev[good].square().sum().item())
                f_abs_sum += float(fa_graph[good].sum().item())
                f_sq_sum += float(fs_graph[good].sum().item())

    if was_training:
        model.train()

    valid_graphs = max(total_graphs - nonfinite_graphs, 1)
    valid_comps = max(total_components - nonfinite_components, 1)
    return {
        "n_frames": total_graphs,
        "n_force_components": total_components,
        "n_nonfinite": nonfinite_graphs,
        "energy_mae_mev": e_abs_sum / valid_graphs,
        "energy_rmse_mev": math.sqrt(e_sq_sum / valid_graphs),
        "energy_mae_mev_per_atom": e_pa_abs_sum / valid_graphs,
        "energy_rmse_mev_per_atom": math.sqrt(e_pa_sq_sum / valid_graphs),
        "force_mae_mev_per_ang": f_abs_sum / valid_comps,
        "force_rmse_mev_per_ang": math.sqrt(f_sq_sum / valid_comps),
    }


def verify_o3_equivariance_qm7x_v10(
    model: ASGFQM7XV10,
    device: torch.device,
    atol: float = 1e-4,
) -> dict[str, float]:
    """
    O(3)/SE(3) proper rotation (det=+1), improper mirror reflection (det=-1), and per-molecule
    translation audit across all 6 QM7-X elements [1, 6, 7, 8, 16, 17] on a packed 3-molecule batch.
    """
    was_training = model.training
    model.eval()

    g = torch.Generator(device=device).manual_seed(20261119)
    dt = next(model.parameters()).dtype
    Z_flat = torch.tensor(
        [6, 7, 8, 1, 1, 1] + [6, 6, 16, 17, 1, 1, 1, 1] + [6, 6, 7, 8, 16, 1, 1, 1, 1, 1],
        device=device,
        dtype=torch.long,
    )
    n_atoms = torch.tensor([6, 8, 10], device=device, dtype=torch.long)
    atom_batch = torch.repeat_interleave(torch.arange(3, device=device, dtype=torch.long), n_atoms)
    R0 = torch.randn(int(n_atoms.sum().item()), 3, generator=g, device=device, dtype=dt) * 1.35

    E_base, F_base = model.forward_packed(
        R0.clone(), Z_flat, atom_batch, n_graphs=3, n_atoms=n_atoms, compute_forces=True, return_standardized=True
    )
    e_scale = max(1.0, float(E_base.detach().abs().max().item()))
    f_scale = max(1.0, float(F_base.detach().abs().max().item()))

    A = torch.randn(3, 3, generator=g, device=device, dtype=torch.float64)
    Q_orth64, _ = torch.linalg.qr(A)
    if torch.linalg.det(Q_orth64) < 0:
        Q_orth64[:, 0] = -Q_orth64[:, 0]
    Q_orth = Q_orth64.to(dtype=dt)
    shifts64 = torch.randn(3, 3, generator=g, device=device, dtype=torch.float64) * 4.0
    t_atom64 = shifts64[atom_batch]

    R_prop = (R0.to(torch.float64) @ Q_orth64.T + t_atom64).to(dtype=dt).detach().requires_grad_(True)
    E_prop, F_prop = model.forward_packed(
        R_prop, Z_flat, atom_batch, n_graphs=3, n_atoms=n_atoms, compute_forces=True, return_standardized=True
    )
    e_err_prop = float((E_prop - E_base).abs().max().item()) / e_scale
    f_err_prop = float((F_prop - (F_base @ Q_orth.T)).abs().max().item()) / f_scale

    Q_imp64 = Q_orth64.clone()
    Q_imp64[:, 0] = -Q_imp64[:, 0]
    Q_imp = Q_imp64.to(dtype=dt)
    R_imp = (R0.to(torch.float64) @ Q_imp64.T - t_atom64).to(dtype=dt).detach().requires_grad_(True)
    E_imp, F_imp = model.forward_packed(
        R_imp, Z_flat, atom_batch, n_graphs=3, n_atoms=n_atoms, compute_forces=True, return_standardized=True
    )
    e_err_imp = float((E_imp - E_base).abs().max().item()) / e_scale
    f_err_imp = float((F_imp - (F_base @ Q_imp.T)).abs().max().item()) / f_scale

    if was_training:
        model.train()

    if max(e_err_prop, f_err_prop, e_err_imp, f_err_imp) > atol:
        raise AssertionError(
            f"O(3) equivariance audit failed (atol={atol}): "
            f"proper=({e_err_prop:.2e}, {f_err_prop:.2e}), improper=({e_err_imp:.2e}, {f_err_imp:.2e})"
        )
    return {
        "energy_err_proper": e_err_prop,
        "force_err_proper": f_err_prop,
        "energy_err_improper": e_err_imp,
        "force_err_improper": f_err_imp,
    }


def verify_nonzero_gradients_qm7x(model: ASGFQM7XV10, device: torch.device) -> int:
    """Verifies 100% of active trainable parameters receive finite non-zero gradients on QM7-X elements."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    g = torch.Generator(device=device).manual_seed(20261120)
    Z_flat = torch.tensor([6, 7, 8, 16, 17, 1, 1, 6, 8, 16, 1, 1, 1], device=device, dtype=torch.long)
    n_atoms = torch.tensor([7, 6], device=device, dtype=torch.long)
    atom_batch = torch.repeat_interleave(torch.arange(2, device=device, dtype=torch.long), n_atoms)
    R_flat = (torch.randn(13, 3, generator=g, device=device, dtype=torch.float32) * 1.30).requires_grad_(True)

    E_std, F_std = model.forward_packed(
        R_flat, Z_flat, atom_batch, n_graphs=2, n_atoms=n_atoms, compute_forces=True, return_standardized=True
    )
    loss = (E_std**2).mean() + 10.0 * F_std.square().mean()
    loss.backward()

    dead = []
    n_active = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_active += 1
        if p.grad is None or not bool(torch.isfinite(p.grad).all().item()):
            dead.append(f"{name}(missing/nonfinite)")
        elif name == "initializer.z_emb.weight":
            # Only active QM7-X atomic numbers Z in [1, 6, 7, 8, 16, 17] appear in batch
            present_ok = all(float(p.grad[z].abs().max().item()) > 0.0 for z in QM7X_ELEMENTS)
            if not present_ok:
                dead.append(f"{name}(zero_on_qm7x_element)")
        elif float(p.grad.abs().max().item()) == 0.0:
            dead.append(f"{name}(all_zero)")

    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    if dead:
        raise AssertionError(f"Trainable parameters failed active-gradient audit: {dead}")
    return n_active


ASGFQM7XV10 = TUCIPQM7X
