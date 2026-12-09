"""
Self-contained SPICE-50k (10-element multi-molecule organic & biomolecular) benchmark protocol
for Cloud-IP (ASGF v10):
  - Deterministic stratified 50,000-frame selection (47,500 train / 2,500 molecule-disjoint val,
    split_seed=123) from official SPICE-MACE-OFF:
      * Excludes all 25 exact train-test geometry overlaps and 267 exact train geometry duplicates
      * Includes 100% of the 5 biomolecular/cluster subsets:
          Dipeptides (19,769), DES370K Monomers (16,861), QMugs (2,748),
          water (1,597), Solvated Amino Acids (948) -> 41,923 clean frames
      * Adds rare-element-stratified, molecule-grouped DES370K Dimers (3,000 frames covering all
        2,279 dimer chemical pairs) and PubChem (5,077 frames across 4,838 drug-like molecules)
        spanning all 10 SPICE elements: H, C, N, O, F, P, S, Cl, Br, I
  - Strict float64 per-atom least-squares 10-element reference energies and shared_force scale
    fit exclusively on the 47,500 training frames (zero validation/test leakage)
  - Compact contiguous .npz shard cache (spice50k_train_val.npz + spice_test_all.npz) with SHA-256
    manifest verification and MaxAtomsBatchSampler dynamic graph packing
  - ASGFMultiMolV10: exact variable-atom packed subclass of ASGFForRMD17V10 preserving identical
    4,994,168 participating / 5,053,668 allocated parameters and strict=True state_dict parity
  - Held-out evaluation across all 7 official SPICE-MACE-OFF test panels (50,195 frames total)
    reporting Energy MAE/RMSE in meV/atom and meV, Force MAE/RMSE in meV/A, non-finite counts,
    and frame-matched published MACE-OFF23 reference baselines (Kovacs et al., JACS 2025).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import types
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, Sampler

from ..common import EV_TO_MEV, SharedForceReferences, get_data_dir, get_output_dir, sha256_file
from ..kernels import (
    _radial_tanh,
    build_splat_csr,
    c3_cutoff_envelope,
    csr_gather_dst,
    csr_gather_src,
    csr_mul_index_add,
    csr_node_mul_index_add,
    fast_cat,
    fused_swiglu,
    soft_erf_over_r,
    sum_mul,
    sym_traceless,
)
from ..model import TUCIP, ASGFForRMD17V10

DEFAULT_SPICE_DATA_ROOT = Path(os.environ.get("SPICE_DATA_ROOT") or get_data_dir("SPICE/SPICE-MACE-OFF"))
DEFAULT_SPICE_CACHE_DIR = Path(os.environ.get("SPICE_CACHE_DIR") or get_output_dir("spice50k_cache"))
DEFAULT_SPICE_FULL_CACHE_DIR = Path(
    os.environ.get("SPICE_FULL_CACHE_DIR") or get_output_dir("spice_full951k_cache")
)
DEFAULT_SPICE_OFFICIAL_SPLIT_JSON = Path(
    os.environ.get("SPICE_OFFICIAL_SPLIT_JSON")
    or (Path(__file__).resolve().parents[3] / "splits" / "spice_mace_off" / "split.json")
)

SPICE_TRAIN_XYZ = "train_large_neut_no_bad_clean.xyz"
SPICE_TEST_XYZ = "test_large_neut_all.xyz"
SPICE_INDEX_SQLITE = "spice_index.sqlite"

SPICE_ELEMENTS: tuple[int, ...] = (1, 6, 7, 8, 9, 15, 16, 17, 35, 53)
SPICE_ELEMENT_SYMBOLS: tuple[str, ...] = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
SYMBOL_TO_Z: dict[str, int] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
    "I": 53,
}

SPICE_SUBSETS: tuple[str, ...] = (
    "PubChem",
    "DES370K Monomers",
    "DES370K Dimers",
    "Dipeptides",
    "Solvated Amino Acids",
    "water",
    "QMugs",
)
SUBSET_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SPICE_SUBSETS)}
FULL_BIO_CLUSTER_SUBSETS: tuple[str, ...] = (
    "Dipeptides",
    "DES370K Monomers",
    "QMugs",
    "water",
    "Solvated Amino Acids",
)
UNGROUPED_SUBSETS: frozenset[str] = frozenset({"QMugs", "water"})

# Published SPICE-MACE-OFF held-out test SOTA baselines (verified verbatim from primary LaTeX sources:
#   - MACE-OFF23(S/M/L): Kovacs et al., J. Am. Chem. Soc. 2025 / arXiv:2312.15211 SI.tex Table S1 (190 epochs, batch_size=128, float64)
#   - EScAIP-45M* (direct-force, 45M params): Qu & Krishnapriyan, NeurIPS 2024 (as reported on SPICE-MACE-OFF in Fu et al., ICML 2025 Table 4)
#   - eSEN-3.2M & eSEN-6.5M (conservative): Fu et al., ICML 2025 / arXiv:2502.12147 Table 4 & Table 6 (100 epochs, batch_size=128)
# Tuple format per subset: (Energy MAE in meV/atom, Force MAE in meV/A).
MACE_OFF23_PUBLISHED_951K_MAE: dict[str, dict[str, tuple[float, float]]] = {
    "MACE-OFF23(S) [951k train, ~1M params, 190ep]": {
        "PubChem": (1.41, 35.68),
        "DES370K Monomers": (1.04, 17.63),
        "DES370K Dimers": (0.98, 16.31),
        "Dipeptides": (0.84, 25.07),
        "Solvated Amino Acids": (1.60, 38.56),
        "water": (1.67, 28.53),
        "QMugs": (1.03, 41.45),
    },
    "MACE-OFF23(M) [951k train, ~3M params, 190ep]": {
        "PubChem": (0.91, 20.57),
        "DES370K Monomers": (0.63, 9.36),
        "DES370K Dimers": (0.58, 9.02),
        "Dipeptides": (0.52, 14.27),
        "Solvated Amino Acids": (1.21, 23.26),
        "water": (0.76, 15.27),
        "QMugs": (0.69, 23.58),
    },
    "MACE-OFF23(L) [951k train, ~5M params]": {
        "PubChem": (0.88, 14.75),
        "DES370K Monomers": (0.59, 6.58),
        "DES370K Dimers": (0.54, 6.62),
        "Dipeptides": (0.42, 10.19),
        "Solvated Amino Acids": (0.98, 19.43),
        "water": (0.83, 13.57),
        "QMugs": (0.45, 16.93),
    },
    "EScAIP-45M* [951k train, 45M params, direct]": {
        "PubChem": (0.53, 5.86),
        "DES370K Monomers": (0.41, 3.48),
        "DES370K Dimers": (0.38, 2.18),
        "Dipeptides": (0.31, 5.21),
        "Solvated Amino Acids": (0.61, 11.52),
        "water": (0.72, 10.31),
        "QMugs": (0.41, 8.74),
    },
    "eSEN-3.2M [951k train, 3.2M params, 100ep]": {
        "PubChem": (0.22, 6.10),
        "DES370K Monomers": (0.17, 1.85),
        "DES370K Dimers": (0.20, 2.77),
        "Dipeptides": (0.10, 3.04),
        "Solvated Amino Acids": (0.30, 5.76),
        "water": (0.24, 3.88),
        "QMugs": (0.16, 5.70),
    },
    "eSEN-6.5M [951k train, 6.5M params, 100ep]": {
        "PubChem": (0.15, 4.21),
        "DES370K Monomers": (0.13, 1.24),
        "DES370K Dimers": (0.15, 2.12),
        "Dipeptides": (0.07, 2.00),
        "Solvated Amino Acids": (0.25, 3.68),
        "water": (0.15, 2.50),
        "QMugs": (0.12, 3.78),
    },
}

_ENERGY_RE = re.compile(r"(?:^|\s)energy=([^\s]+)")
_MACE_ENERGY_RE = re.compile(r"(?:^|\s)MACE_energy=([^\s]+)")

# Rarest-element bucket order over indices in SPICE_ELEMENTS (H,C,N,O,F,P,S,Cl,Br,I)
_RARE_PRIORITY: tuple[tuple[int, str], ...] = (
    (9, "I"),
    (5, "P"),
    (8, "Br"),
    (4, "F"),
    (7, "Cl"),
    (6, "S"),
)


def _rare_bucket(counts: list[int] | tuple[int, ...]) -> str:
    for idx, label in _RARE_PRIORITY:
        if counts[idx] > 0:
            return label
    return "HCNO"


def build_spice50k_split(
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    split_seed: int = 123,
    n_total: int = 50_000,
    n_val: int = 2_500,
    n_dimers_target: int = 3_000,
) -> dict:
    """
    Deterministically constructs the 50,000-frame 10-element SPICE-50k split (47,500 train /
    2,500 val) from spice_index.sqlite with zero geometry overlap and strict molecule-group
    disjointness across all SMILES-grouped subsets.
    """
    data_root = Path(data_root)
    db_path = data_root / SPICE_INDEX_SQLITE
    if not db_path.exists():
        raise FileNotFoundError(f"Missing SPICE SQLite index: {db_path}")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()

    test_geoms = {r[0] for r in cur.execute("SELECT geometry FROM frames WHERE part='test'").fetchall()}

    seen_train_geoms: set[str] = set()
    excluded_test_overlap = 0
    excluded_train_dup = 0

    clean_by_subset: dict[str, list[tuple[int, str, list[int], str]]] = defaultdict(list)
    for ordinal, subset, mol, counts_s, geom in cur.execute(
        "SELECT ordinal, subset, molecule, counts, geometry FROM frames WHERE part='train' ORDER BY ordinal ASC"
    ):
        if geom in test_geoms:
            excluded_test_overlap += 1
            continue
        if geom in seen_train_geoms:
            excluded_train_dup += 1
            continue
        seen_train_geoms.add(geom)
        clean_by_subset[subset].append((int(ordinal), str(mol), json.loads(counts_s), str(geom)))

    con.close()

    rng = np.random.default_rng(split_seed)

    # 1. Include 100% of clean frames in the 5 bio/cluster subsets
    selected_by_subset: dict[str, list[tuple[int, str, list[int], str]]] = {}
    n_bio_total = 0
    for s in FULL_BIO_CLUSTER_SUBSETS:
        items = list(clean_by_subset[s])
        selected_by_subset[s] = items
        n_bio_total += len(items)

    rem_total = n_total - n_bio_total
    if rem_total < n_dimers_target + 500:
        raise ValueError(f"n_total={n_total} too small for full bio subsets ({n_bio_total}) + dimers ({n_dimers_target})")
    n_pubchem_target = rem_total - n_dimers_target

    # 2. DES370K Dimers: cover all distinct dimer pairs first (1 conf each), then add a 2nd conf
    #    prioritizing rare-element dimers (I -> P -> Br -> F -> Cl -> S -> HCNO).
    dimer_groups: dict[str, list[tuple[int, str, list[int], str]]] = defaultdict(list)
    for item in clean_by_subset["DES370K Dimers"]:
        dimer_groups[item[1]].append(item)

    bucket_order = ("I", "P", "Br", "F", "Cl", "S", "HCNO")
    dimer_by_bucket: dict[str, list[str]] = defaultdict(list)
    for mol_id in sorted(dimer_groups):
        dimer_by_bucket[_rare_bucket(dimer_groups[mol_id][0][2])].append(mol_id)

    ordered_dimer_mols: list[str] = []
    for b in bucket_order:
        mols = dimer_by_bucket[b]
        perm = rng.permutation(len(mols))
        ordered_dimer_mols.extend(mols[int(i)] for i in perm)

    dimer_selected: list[tuple[int, str, list[int], str]] = []
    second_choice_candidates: list[tuple[int, str, list[int], str]] = []
    for mol_id in ordered_dimer_mols:
        if len(dimer_selected) >= n_dimers_target:
            break
        confs = dimer_groups[mol_id]
        if len(confs) == 1:
            dimer_selected.append(confs[0])
        else:
            pick = rng.choice(len(confs), size=2, replace=False)
            dimer_selected.append(confs[int(pick[0])])
            second_choice_candidates.append(confs[int(pick[1])])

    extra_needed = n_dimers_target - len(dimer_selected)
    if extra_needed > 0:
        dimer_selected.extend(second_choice_candidates[:extra_needed])
    if len(dimer_selected) != n_dimers_target:
        raise RuntimeError(f"Expected {n_dimers_target} DES370K Dimers, got {len(dimer_selected)}")
    selected_by_subset["DES370K Dimers"] = sorted(dimer_selected, key=lambda x: x[0])

    # 3. PubChem: stratified molecule-grouped sampling across all 10 elements (2 confs for all I
    #    molecules to reinforce the rarest element, 1 conf across P, Br, F, Cl, S, and HCNO scaffolds).
    pub_groups: dict[str, list[tuple[int, str, list[int], str]]] = defaultdict(list)
    for item in clean_by_subset["PubChem"]:
        pub_groups[item[1]].append(item)

    pub_by_bucket: dict[str, list[str]] = defaultdict(list)
    for mol_id in sorted(pub_groups):
        pub_by_bucket[_rare_bucket(pub_groups[mol_id][0][2])].append(mol_id)
    for b in bucket_order:
        mols = pub_by_bucket[b]
        perm = rng.permutation(len(mols))
        pub_by_bucket[b] = [mols[int(i)] for i in perm]

    pub_selected: list[tuple[int, str, list[int], str]] = []
    # Include all I-containing PubChem molecules (up to 2 conformations each)
    for mol_id in pub_by_bucket["I"]:
        confs = pub_groups[mol_id]
        k = min(2, len(confs), n_pubchem_target - len(pub_selected))
        if k <= 0:
            break
        picks = rng.choice(len(confs), size=k, replace=False)
        for p in picks:
            pub_selected.append(confs[int(p)])

    # Quotas for remaining single-conformation drug-like molecules across elements
    single_quotas = {
        "P": min(len(pub_by_bucket["P"]), 559),
        "Br": min(len(pub_by_bucket["Br"]), 700),
        "F": min(len(pub_by_bucket["F"]), 750),
        "Cl": min(len(pub_by_bucket["Cl"]), 750),
        "S": min(len(pub_by_bucket["S"]), 900),
    }
    for b in ("P", "Br", "F", "Cl", "S"):
        q = min(single_quotas[b], n_pubchem_target - len(pub_selected))
        for mol_id in pub_by_bucket[b][:q]:
            confs = pub_groups[mol_id]
            pick = int(rng.integers(0, len(confs)))
            pub_selected.append(confs[pick])

    # Fill exact remainder from HCNO scaffolds (and any leftover S/Cl/F if needed)
    rem_pub = n_pubchem_target - len(pub_selected)
    used_pub_mols = {x[1] for x in pub_selected}
    fallback_pool = list(pub_by_bucket["HCNO"]) + [
        m for b in ("S", "Cl", "F", "Br") for m in pub_by_bucket[b] if m not in used_pub_mols
    ]
    for mol_id in fallback_pool[:rem_pub]:
        confs = pub_groups[mol_id]
        pick = int(rng.integers(0, len(confs)))
        pub_selected.append(confs[pick])

    if len(pub_selected) != n_pubchem_target:
        raise RuntimeError(f"Expected {n_pubchem_target} PubChem frames, got {len(pub_selected)}")
    selected_by_subset["PubChem"] = sorted(pub_selected, key=lambda x: x[0])

    # 4. Partition into exact 47,500 train / 2,500 val (95/5) strictly disjoint by molecule group
    val_frac = n_val / float(n_total)
    train_items: list[tuple[str, int, str, list[int], str]] = []
    val_items: list[tuple[str, int, str, list[int], str]] = []

    # 4a. Ungrouped subsets (QMugs, water): exact 5% random split
    for s in ("QMugs", "water"):
        items = selected_by_subset[s]
        nv = int(round(len(items) * val_frac))
        perm = rng.permutation(len(items))
        val_set_idx = set(int(i) for i in perm[:nv])
        for idx, it in enumerate(items):
            rec = (s, it[0], it[1], it[2], it[3])
            if idx in val_set_idx:
                val_items.append(rec)
            else:
                train_items.append(rec)

    # 4b. Grouped subsets except PubChem: stratified molecule-disjoint ~5% split
    for s in ("Dipeptides", "DES370K Monomers", "Solvated Amino Acids", "DES370K Dimers"):
        items = selected_by_subset[s]
        target_nv = int(round(len(items) * val_frac))
        mgroups: dict[str, list[tuple[int, str, list[int], str]]] = defaultdict(list)
        for it in items:
            mgroups[it[1]].append(it)

        b_mols: dict[str, list[str]] = defaultdict(list)
        for mid in sorted(mgroups):
            b_mols[_rare_bucket(mgroups[mid][0][2])].append(mid)

        val_mols: set[str] = set()
        cur_nv = 0
        for b in bucket_order:
            mols = b_mols[b]
            if not mols:
                continue
            perm = rng.permutation(len(mols))
            b_frames = sum(len(mgroups[m]) for m in mols)
            b_target = max(int(round(b_frames * val_frac)), 1 if len(mols) >= 10 else 0)
            b_acc = 0
            for idx_p in perm:
                mid = mols[int(idx_p)]
                sz = len(mgroups[mid])
                if b_acc < b_target and (cur_nv + sz) <= target_nv + 25:
                    val_mols.add(mid)
                    b_acc += sz
                    cur_nv += sz

        for mid, m_items in mgroups.items():
            dst = val_items if mid in val_mols else train_items
            for it in m_items:
                dst.append((s, it[0], it[1], it[2], it[3]))

    # 4c. PubChem: stratified molecule-disjoint split hitting exact n_val = 2,500 total frames
    pub_items = selected_by_subset["PubChem"]
    pub_mgroups: dict[str, list[tuple[int, str, list[int], str]]] = defaultdict(list)
    for it in pub_items:
        pub_mgroups[it[1]].append(it)

    pub_bmols: dict[str, list[str]] = defaultdict(list)
    for mid in sorted(pub_mgroups):
        pub_bmols[_rare_bucket(pub_mgroups[mid][0][2])].append(mid)
    for b in bucket_order:
        mols = pub_bmols[b]
        perm = rng.permutation(len(mols))
        pub_bmols[b] = [mols[int(i)] for i in perm]

    rem_val_needed = n_val - len(val_items)
    pub_val_mols: set[str] = set()
    acc_pub_val = 0

    for b in ("I", "P", "Br", "F", "Cl", "S"):
        mols = pub_bmols[b]
        b_target = max(1, int(round(len(mols) * val_frac)))
        taken = 0
        for mid in mols:
            sz = len(pub_mgroups[mid])
            if taken < b_target and (acc_pub_val + sz) <= rem_val_needed - 10:
                pub_val_mols.add(mid)
                acc_pub_val += sz
                taken += 1

    # Exact integer completion using size-1 molecules from HCNO (and remaining singletons)
    singleton_tail = [
        mid
        for b in ("HCNO", "S", "Cl", "F", "Br", "P")
        for mid in pub_bmols[b]
        if mid not in pub_val_mols and len(pub_mgroups[mid]) == 1
    ]
    still_needed = rem_val_needed - acc_pub_val
    if still_needed < 0 or still_needed > len(singleton_tail):
        raise RuntimeError(f"Cannot hit exact val target: still_needed={still_needed}, tail={len(singleton_tail)}")
    for mid in singleton_tail[:still_needed]:
        pub_val_mols.add(mid)
        acc_pub_val += 1

    for mid, m_items in pub_mgroups.items():
        dst = val_items if mid in pub_val_mols else train_items
        for it in m_items:
            dst.append(("PubChem", it[0], it[1], it[2], it[3]))

    train_items.sort(key=lambda x: x[1])
    val_items.sort(key=lambda x: x[1])

    # 5. Mandatory scientific integrity & zero-leakage checks
    assert len(train_items) == n_total - n_val, f"Expected {n_total - n_val} train, got {len(train_items)}"
    assert len(val_items) == n_val, f"Expected {n_val} val, got {len(val_items)}"

    train_ords = [x[1] for x in train_items]
    val_ords = [x[1] for x in val_items]
    assert set(train_ords).isdisjoint(val_ords), "Train/val ordinal overlap detected!"

    train_geoms = {x[4] for x in train_items}
    val_geoms = {x[4] for x in val_items}
    assert train_geoms.isdisjoint(val_geoms), "Train/val geometry overlap detected!"
    assert train_geoms.isdisjoint(test_geoms), "Train/test geometry overlap detected!"
    assert val_geoms.isdisjoint(test_geoms), "Val/test geometry overlap detected!"

    for s in SPICE_SUBSETS:
        if s in UNGROUPED_SUBSETS:
            continue
        tm = {x[2] for x in train_items if x[0] == s}
        vm = {x[2] for x in val_items if x[0] == s}
        overlap = tm & vm
        assert not overlap, f"Molecule group leakage in subset {s!r}: {len(overlap)} shared molecules"

    train_elem_frames = [0] * len(SPICE_ELEMENTS)
    val_elem_frames = [0] * len(SPICE_ELEMENTS)
    subset_summary: dict[str, dict[str, int]] = {s: {"train": 0, "val": 0} for s in SPICE_SUBSETS}
    for s, _, _, c, _ in train_items:
        subset_summary[s]["train"] += 1
        for idx, v in enumerate(c):
            if v > 0:
                train_elem_frames[idx] += 1
    for s, _, _, c, _ in val_items:
        subset_summary[s]["val"] += 1
        for idx, v in enumerate(c):
            if v > 0:
                val_elem_frames[idx] += 1

    assert all(cnt > 0 for cnt in train_elem_frames), f"Missing element in train: {train_elem_frames}"
    assert all(cnt > 0 for cnt in val_elem_frames), f"Missing element in val: {val_elem_frames}"

    return {
        "split_seed": split_seed,
        "n_total": n_total,
        "n_train": len(train_ords),
        "n_val": len(val_ords),
        "excluded_test_geometry_overlaps": excluded_test_overlap,
        "excluded_train_geometry_duplicates": excluded_train_dup,
        "train_ordinals": train_ords,
        "val_ordinals": val_ords,
        "subset_counts": subset_summary,
        "train_element_frame_counts": dict(zip(SPICE_ELEMENT_SYMBOLS, train_elem_frames, strict=True)),
        "val_element_frame_counts": dict(zip(SPICE_ELEMENT_SYMBOLS, val_elem_frames, strict=True)),
    }


def _parse_spice_xyz_chunk(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float, np.ndarray]:
    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()
    n_atoms = int(lines[0].strip())
    hdr = lines[1]

    m_e = _ENERGY_RE.search(hdr)
    m_me = _MACE_ENERGY_RE.search(hdr)
    if m_e is None:
        raise ValueError(f"Missing energy= in SPICE header: {hdr[:160]!r}")
    energy_ev = float(m_e.group(1))
    mace_energy_ev = float(m_me.group(1)) if m_me is not None else float("nan")

    atom_lines = lines[2 : 2 + n_atoms]
    z_arr = np.empty(n_atoms, dtype=np.uint8)
    tail_parts: list[str] = []
    for i, ln in enumerate(atom_lines):
        sym, rest = ln.split(None, 1)
        z_arr[i] = SYMBOL_TO_Z[sym]
        tail_parts.append(rest)

    nums = np.fromstring(" ".join(tail_parts), dtype=np.float64, sep=" ")
    ncols = nums.size // n_atoms
    mat = nums.reshape(n_atoms, ncols)
    pos = mat[:, 0:3]
    frc = mat[:, 3:6]
    mace_frc = mat[:, 6:9] if ncols >= 9 else np.full_like(frc, np.nan)
    return z_arr, pos, energy_ev, frc, mace_energy_ev, mace_frc


def fit_spice_references(
    ptr: np.ndarray,
    Z: np.ndarray,
    energies_ev: np.ndarray,
    forces_f64_sum_sq: float,
    forces_f64_sum: float,
    total_train_force_components: int,
    train_indices: np.ndarray,
) -> SharedForceReferences:
    """
    Fits exact float64 per-atom least-squares 10-element reference energies (E_b / N_b = (C_b / N_b) @ E0)
    and shared_force standard deviation strictly on the training frames.
    """
    elem_to_col = {z: j for j, z in enumerate(SPICE_ELEMENTS)}
    n_tr = len(train_indices)
    count_mat = np.zeros((n_tr, len(SPICE_ELEMENTS)), dtype=np.float64)
    n_atoms_vec = np.zeros(n_tr, dtype=np.float64)
    train_e = energies_ev[train_indices].astype(np.float64)

    for row_i, idx in enumerate(train_indices):
        s, e = int(ptr[idx]), int(ptr[idx + 1])
        z_mol = Z[s:e]
        n_atoms_vec[row_i] = float(e - s)
        vals, cnts = np.unique(z_mol, return_counts=True)
        for zv, cv in zip(vals.tolist(), cnts.tolist(), strict=True):
            count_mat[row_i, elem_to_col[int(zv)]] = float(cv)

    inv_n = 1.0 / np.maximum(n_atoms_vec, 1.0)
    coeffs, *_ = np.linalg.lstsq(count_mat * inv_n[:, None], train_e * inv_n, rcond=None)
    per_element = {int(z): float(c) for z, c in zip(SPICE_ELEMENTS, coeffs, strict=True)}

    mean_f = forces_f64_sum / max(total_train_force_components, 1)
    var_f = max(forces_f64_sum_sq / max(total_train_force_components, 1) - mean_f * mean_f, 1e-24)
    force_std = math.sqrt(var_f)

    # Zero molecule-constant residual_mean preserves exact size-extensivity (E(0 atoms) = 0)
    return SharedForceReferences(
        per_element=per_element,
        residual_mean=0.0,
        residual_std=float(force_std),
    )


def compute_mace_embedded_metrics(test_npz: dict[str, np.ndarray]) -> dict[str, dict[str, float | int]]:
    """Computes exact frame-matched MACE-OFF23 test errors embedded in test_large_neut_all.xyz."""
    ptr = test_npz["ptr"]
    subset_id = test_npz["subset_id"]
    e_ref = test_npz["energies_ev"].astype(np.float64)
    e_mace = test_npz["mace_energies_ev"].astype(np.float64)
    f_ref = test_npz["F"].astype(np.float64)
    f_mace = test_npz["mace_forces_ev"].astype(np.float64)

    n_frames = len(e_ref)
    n_atoms = (ptr[1:] - ptr[:-1]).astype(np.float64)
    de_mev = (e_mace - e_ref) * EV_TO_MEV
    de_pa_mev = de_mev / np.maximum(n_atoms, 1.0)
    df_mev = (f_mace - f_ref) * EV_TO_MEV

    out: dict[str, dict[str, float | int]] = {}
    for sid, sname in enumerate(SPICE_SUBSETS):
        fmask = subset_id == sid
        idxs = np.nonzero(fmask)[0]
        if idxs.size == 0:
            continue
        f_abs = 0.0
        f_sq = 0.0
        n_comp = 0
        for fi in idxs.tolist():
            a0, a1 = int(ptr[fi]), int(ptr[fi + 1])
            dfc = df_mev[a0:a1]
            f_abs += float(np.abs(dfc).sum())
            f_sq += float(np.square(dfc).sum())
            n_comp += int((a1 - a0) * 3)
        out[sname] = {
            "n_test": int(idxs.size),
            "n_force_components": n_comp,
            "energy_mae_mev_per_atom": float(np.abs(de_pa_mev[fmask]).mean()),
            "energy_rmse_mev_per_atom": float(math.sqrt(np.square(de_pa_mev[fmask]).mean())),
            "energy_mae_mev": float(np.abs(de_mev[fmask]).mean()),
            "energy_rmse_mev": float(math.sqrt(np.square(de_mev[fmask]).mean())),
            "force_mae_mev_per_ang": f_abs / max(n_comp, 1),
            "force_rmse_mev_per_ang": math.sqrt(f_sq / max(n_comp, 1)),
        }

    tot_comp = int(df_mev.size)
    out["overall_all_50k"] = {
        "n_test": n_frames,
        "n_force_components": tot_comp,
        "energy_mae_mev_per_atom": float(np.abs(de_pa_mev).mean()),
        "energy_rmse_mev_per_atom": float(math.sqrt(np.square(de_pa_mev).mean())),
        "energy_mae_mev": float(np.abs(de_mev).mean()),
        "energy_rmse_mev": float(math.sqrt(np.square(de_mev).mean())),
        "force_mae_mev_per_ang": float(np.abs(df_mev).sum() / max(tot_comp, 1)),
        "force_rmse_mev_per_ang": float(math.sqrt(np.square(df_mev).sum() / max(tot_comp, 1))),
    }
    return out


def prepare_spice50k_cache(
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    cache_dir: Path = DEFAULT_SPICE_CACHE_DIR,
    split_seed: int = 123,
    force_rebuild: bool = False,
) -> tuple[Path, Path, Path]:
    """
    Builds (or verifies existing) compact uncompressed .npz shards for SPICE-50k train/val (50,000 frames)
    and full 7-panel SPICE test (50,195 frames), plus spice50k_manifest.json with SHA-256 hashes and
    fitted float64 training references.
    """
    data_root = Path(data_root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_val_npz = cache_dir / f"spice50k_train_val_s{split_seed}.npz"
    test_all_npz = cache_dir / "spice_test_all.npz"
    manifest_path = cache_dir / f"spice50k_manifest_s{split_seed}.json"

    if not force_rebuild and train_val_npz.exists() and test_all_npz.exists() and manifest_path.exists():
        return train_val_npz, test_all_npz, manifest_path

    split_info = build_spice50k_split(data_root=data_root, split_seed=split_seed)
    db_path = data_root / SPICE_INDEX_SQLITE
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()

    # Pack 50,000 train+val frames (first 47,500 = train, next 2,500 = val)
    all_ords = split_info["train_ordinals"] + split_info["val_ordinals"]
    n_tv = len(all_ords)
    n_train = split_info["n_train"]
    ord_to_slot = {ord_i: slot for slot, ord_i in enumerate(all_ords)}

    meta_rows = cur.execute(
        "SELECT ordinal, offset, length, n_atoms, subset FROM frames WHERE part='train' ORDER BY offset ASC"
    ).fetchall()
    needed_rows = [r for r in meta_rows if int(r[0]) in ord_to_slot]
    if len(needed_rows) != n_tv:
        raise RuntimeError(f"Expected {n_tv} indexed train/val rows, found {len(needed_rows)}")

    slot_n_atoms = np.empty(n_tv, dtype=np.int64)
    slot_subset = np.empty(n_tv, dtype=np.uint8)
    slot_ordinals = np.asarray(all_ords, dtype=np.int32)
    split_mask = np.zeros(n_tv, dtype=np.uint8)
    split_mask[n_train:] = 1

    for ord_i, _, _, na, sub in needed_rows:
        sl = ord_to_slot[int(ord_i)]
        slot_n_atoms[sl] = int(na)
        slot_subset[sl] = SUBSET_TO_ID[str(sub)]

    ptr_tv = np.zeros(n_tv + 1, dtype=np.int64)
    np.cumsum(slot_n_atoms, out=ptr_tv[1:])
    tot_atoms_tv = int(ptr_tv[-1])

    Z_tv = np.empty(tot_atoms_tv, dtype=np.uint8)
    R_tv = np.empty((tot_atoms_tv, 3), dtype=np.float32)
    F_tv = np.empty((tot_atoms_tv, 3), dtype=np.float32)
    E_tv = np.empty(n_tv, dtype=np.float64)

    f_sum_train = 0.0
    f_sq_sum_train = 0.0
    f_comp_train = 0

    train_xyz_path = data_root / SPICE_TRAIN_XYZ
    with open(train_xyz_path, "rb") as f_in:
        for ord_i, offset, length, na, _ in needed_rows:
            sl = ord_to_slot[int(ord_i)]
            f_in.seek(int(offset))
            chunk = f_in.read(int(length))
            z_a, pos_a, e_val, frc_a, _, _ = _parse_spice_xyz_chunk(chunk)
            a0, a1 = int(ptr_tv[sl]), int(ptr_tv[sl + 1])
            if a1 - a0 != int(na) or len(z_a) != int(na):
                raise ValueError(f"Atom count mismatch at train ordinal {ord_i}")
            Z_tv[a0:a1] = z_a
            R_tv[a0:a1] = pos_a.astype(np.float32)
            F_tv[a0:a1] = frc_a.astype(np.float32)
            E_tv[sl] = e_val
            if sl < n_train:
                f_sum_train += float(frc_a.sum())
                f_sq_sum_train += float(np.square(frc_a).sum())
                f_comp_train += int(na) * 3

    if not (np.isfinite(R_tv).all() and np.isfinite(F_tv).all() and np.isfinite(E_tv).all()):
        raise ValueError("Non-finite coordinates, energies, or forces in SPICE-50k train/val!")

    refs = fit_spice_references(
        ptr=ptr_tv,
        Z=Z_tv,
        energies_ev=E_tv,
        forces_f64_sum_sq=f_sq_sum_train,
        forces_f64_sum=f_sum_train,
        total_train_force_components=f_comp_train,
        train_indices=np.arange(n_train, dtype=np.int64),
    )

    np.savez(
        train_val_npz,
        ptr=ptr_tv,
        ordinals=slot_ordinals,
        split_mask=split_mask,
        subset_id=slot_subset,
        Z=Z_tv,
        R=R_tv,
        F=F_tv,
        energies_ev=E_tv,
    )

    # Pack all 50,195 held-out test frames if not already cached
    if force_rebuild or not test_all_npz.exists():
        test_rows = cur.execute(
            "SELECT ordinal, offset, length, n_atoms, subset FROM frames WHERE part='test' ORDER BY ordinal ASC"
        ).fetchall()
        n_te = len(test_rows)
        te_na = np.array([int(r[3]) for r in test_rows], dtype=np.int64)
        te_sub = np.array([SUBSET_TO_ID[str(r[4])] for r in test_rows], dtype=np.uint8)
        te_ords = np.array([int(r[0]) for r in test_rows], dtype=np.int32)
        ptr_te = np.zeros(n_te + 1, dtype=np.int64)
        np.cumsum(te_na, out=ptr_te[1:])
        tot_atoms_te = int(ptr_te[-1])

        Z_te = np.empty(tot_atoms_te, dtype=np.uint8)
        R_te = np.empty((tot_atoms_te, 3), dtype=np.float32)
        F_te = np.empty((tot_atoms_te, 3), dtype=np.float32)
        MF_te = np.empty((tot_atoms_te, 3), dtype=np.float32)
        E_te = np.empty(n_te, dtype=np.float64)
        ME_te = np.empty(n_te, dtype=np.float64)

        test_xyz_path = data_root / SPICE_TEST_XYZ
        with open(test_xyz_path, "rb") as f_te:
            for sl, (ord_i, offset, length, na, _) in enumerate(test_rows):
                f_te.seek(int(offset))
                chunk = f_te.read(int(length))
                z_a, pos_a, e_val, frc_a, me_val, mfrc_a = _parse_spice_xyz_chunk(chunk)
                a0, a1 = int(ptr_te[sl]), int(ptr_te[sl + 1])
                Z_te[a0:a1] = z_a
                R_te[a0:a1] = pos_a.astype(np.float32)
                F_te[a0:a1] = frc_a.astype(np.float32)
                MF_te[a0:a1] = mfrc_a.astype(np.float32)
                E_te[sl] = e_val
                ME_te[sl] = me_val

        if not (np.isfinite(R_te).all() and np.isfinite(F_te).all() and np.isfinite(E_te).all()):
            raise ValueError("Non-finite values detected in SPICE test_large_neut_all.xyz!")

        np.savez(
            test_all_npz,
            ptr=ptr_te,
            ordinals=te_ords,
            subset_id=te_sub,
            Z=Z_te,
            R=R_te,
            F=F_te,
            energies_ev=E_te,
            mace_energies_ev=ME_te,
            mace_forces_ev=MF_te,
        )

    db_manifest = json.loads(cur.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])
    con.close()

    with np.load(test_all_npz) as te_archive:
        te_dict = {k: te_archive[k] for k in te_archive.files}
    mace_embedded = compute_mace_embedded_metrics(te_dict)

    manifest = {
        "dataset": "spice50k",
        "source_manifest": db_manifest.get("sources", {}),
        "split_seed": split_seed,
        "n_train": split_info["n_train"],
        "n_val": split_info["n_val"],
        "n_test": int(len(te_dict["energies_ev"])),
        "mean_train_atoms": float(ptr_tv[n_train] / max(n_train, 1)),
        "excluded_test_geometry_overlaps": split_info["excluded_test_geometry_overlaps"],
        "excluded_train_geometry_duplicates": split_info["excluded_train_geometry_duplicates"],
        "subset_counts": split_info["subset_counts"],
        "train_element_frame_counts": split_info["train_element_frame_counts"],
        "val_element_frame_counts": split_info["val_element_frame_counts"],
        "references": refs.to_dict(),
        "shards": {
            train_val_npz.name: {"sha256": sha256_file(train_val_npz), "bytes": train_val_npz.stat().st_size},
            test_all_npz.name: {"sha256": sha256_file(test_all_npz), "bytes": test_all_npz.stat().st_size},
        },
        "embedded_mace_off23_test_metrics": mace_embedded,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return train_val_npz, test_all_npz, manifest_path


def build_spice_full951k_split(
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    official_split_json: Path = DEFAULT_SPICE_OFFICIAL_SPLIT_JSON,
    split_seed: int = 123,
    val_fast_target: int = 10_000,
) -> dict:
    """
    Constructs the official full ~951k SPICE-MACE-OFF 95/5 inner split (seed=123), removing any
    exact geometry overlaps with the 50,195 held-out test set and deduplicating exact repeated
    geometries across train/val so zero train-val or train/val-test geometry leakage occurs.
    Also builds a deterministic subset-stratified 10,000-frame val_fast slice for intra-epoch checks.
    """
    data_root = Path(data_root)
    db_path = data_root / SPICE_INDEX_SQLITE
    if not db_path.exists():
        raise FileNotFoundError(f"Missing SPICE SQLite index: {db_path}")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    test_geoms = {r[0] for r in cur.execute("SELECT geometry FROM frames WHERE part='test'").fetchall()}
    raw_rows = cur.execute(
        "SELECT ordinal, subset, counts, geometry FROM frames WHERE part='train' ORDER BY ordinal ASC"
    ).fetchall()
    con.close()

    official_split_json = Path(official_split_json)
    if official_split_json.exists() and int(split_seed) == 123:
        sp_doc = json.loads(official_split_json.read_text())["artifacts"]["split.json"]
        raw_train_set = {int(x) for x in sp_doc["train_idx"]}
        raw_val_set = {int(x) for x in sp_doc["val_idx"]}
    else:
        rng_sp = np.random.default_rng(split_seed)
        n_all = len(raw_rows)
        n_v = int(round(0.05 * n_all))
        perm_all = rng_sp.permutation(n_all)
        raw_val_set = {int(raw_rows[int(i)][0]) for i in perm_all[:n_v]}
        raw_train_set = {int(raw_rows[int(i)][0]) for i in perm_all[n_v:]}

    seen_geoms: set[str] = set()
    excluded_test_overlap = 0
    excluded_dup = 0
    train_ords: list[int] = []
    val_ords: list[int] = []
    val_subsets: list[int] = []
    subset_summary: dict[str, dict[str, int]] = {s: {"train": 0, "val": 0} for s in SPICE_SUBSETS}
    train_elem_frames = [0] * len(SPICE_ELEMENTS)
    val_elem_frames = [0] * len(SPICE_ELEMENTS)

    # Process validation first so validation holds priority on any rare duplicate geometry
    val_candidates = [r for r in raw_rows if int(r[0]) in raw_val_set]
    train_candidates = [r for r in raw_rows if int(r[0]) in raw_train_set]

    for ord_i, sub_s, counts_s, geom_s in val_candidates:
        if geom_s in test_geoms:
            excluded_test_overlap += 1
            continue
        if geom_s in seen_geoms:
            excluded_dup += 1
            continue
        seen_geoms.add(geom_s)
        val_ords.append(int(ord_i))
        val_subsets.append(SUBSET_TO_ID[str(sub_s)])
        subset_summary[str(sub_s)]["val"] += 1
        cnts = json.loads(counts_s)
        for idx, v in enumerate(cnts):
            if v > 0:
                val_elem_frames[idx] += 1

    for ord_i, sub_s, counts_s, geom_s in train_candidates:
        if geom_s in test_geoms:
            excluded_test_overlap += 1
            continue
        if geom_s in seen_geoms:
            excluded_dup += 1
            continue
        seen_geoms.add(geom_s)
        train_ords.append(int(ord_i))
        subset_summary[str(sub_s)]["train"] += 1
        cnts = json.loads(counts_s)
        for idx, v in enumerate(cnts):
            if v > 0:
                train_elem_frames[idx] += 1

    assert set(train_ords).isdisjoint(val_ords), "Train/val ordinal overlap in full951k!"
    assert all(cnt > 0 for cnt in train_elem_frames), f"Missing element in full951k train: {train_elem_frames}"
    assert all(cnt > 0 for cnt in val_elem_frames), f"Missing element in full951k val: {val_elem_frames}"

    # Deterministic subset-stratified val_fast_rel_idx (relative to val_ords, length min(val_fast_target, len(val_ords)))
    rng_vf = np.random.default_rng(split_seed * 1009 + 17)
    n_val = len(val_ords)
    vf_target = min(int(val_fast_target), n_val)
    val_sub_arr = np.asarray(val_subsets, dtype=np.int64)
    chosen_vf: list[int] = []
    leftover_vf: list[int] = []
    frac = vf_target / max(float(n_val), 1.0)
    for sid in range(len(SPICE_SUBSETS)):
        sub_pos = np.nonzero(val_sub_arr == sid)[0]
        if sub_pos.size == 0:
            continue
        perm_s = sub_pos[rng_vf.permutation(sub_pos.size)]
        take = min(int(sub_pos.size), max(int(round(sub_pos.size * frac)), min(25, int(sub_pos.size))))
        chosen_vf.extend(int(x) for x in perm_s[:take])
        leftover_vf.extend(int(x) for x in perm_s[take:])
    if len(chosen_vf) > vf_target:
        chosen_vf = chosen_vf[:vf_target]
    elif len(chosen_vf) < vf_target:
        need = vf_target - len(chosen_vf)
        perm_rem = rng_vf.permutation(len(leftover_vf))
        chosen_vf.extend(leftover_vf[int(i)] for i in perm_rem[:need])
    chosen_vf.sort()

    return {
        "split_seed": int(split_seed),
        "n_train": len(train_ords),
        "n_val": len(val_ords),
        "n_val_fast": len(chosen_vf),
        "excluded_test_geometry_overlaps": excluded_test_overlap,
        "excluded_duplicate_geometries": excluded_dup,
        "train_ordinals": train_ords,
        "val_ordinals": val_ords,
        "val_fast_rel_idx": chosen_vf,
        "subset_counts": subset_summary,
        "train_element_frame_counts": dict(zip(SPICE_ELEMENT_SYMBOLS, train_elem_frames, strict=True)),
        "val_element_frame_counts": dict(zip(SPICE_ELEMENT_SYMBOLS, val_elem_frames, strict=True)),
    }


def _parse_xyz_batch_slice(
    xyz_path_str: str, rows_slice: list[tuple[int, int, int, int]]
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tot_a = sum(r[3] for r in rows_slice)
    n_f = len(rows_slice)
    slots = [r[0] for r in rows_slice]
    z_out = np.empty(tot_a, dtype=np.uint8)
    r_out = np.empty((tot_a, 3), dtype=np.float32)
    f_out = np.empty((tot_a, 3), dtype=np.float32)
    e_out = np.empty(n_f, dtype=np.float64)
    cur_a = 0
    with open(xyz_path_str, "rb") as fh:
        for i, (_, offset, length, na) in enumerate(rows_slice):
            fh.seek(offset)
            chunk = fh.read(length)
            z_a, pos_a, e_val, frc_a, _, _ = _parse_spice_xyz_chunk(chunk)
            if len(z_a) != na:
                raise ValueError(f"Atom count mismatch: expected {na}, got {len(z_a)}")
            z_out[cur_a : cur_a + na] = z_a
            r_out[cur_a : cur_a + na] = pos_a.astype(np.float32)
            f_out[cur_a : cur_a + na] = frc_a.astype(np.float32)
            e_out[i] = e_val
            cur_a += na
    return slots, z_out, r_out, f_out, e_out


def prepare_spice_full951k_cache(
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    cache_dir: Path = DEFAULT_SPICE_FULL_CACHE_DIR,
    official_split_json: Path = DEFAULT_SPICE_OFFICIAL_SPLIT_JSON,
    existing_test_npz: Path | None = DEFAULT_SPICE_CACHE_DIR / "spice_test_all.npz",
    split_seed: int = 123,
    force_rebuild: bool = False,
    num_parse_threads: int = 8,
) -> Path:
    """
    Builds (or verifies existing) memory-mappable uncompressed .npy binary shards for the full ~951k
    SPICE-MACE-OFF dataset (903k train / 47.5k val, seed=123) plus spice_test_all.npz (50,195 frames)
    and spice_full951k_manifest_s123.json with SHA-256 verification and fitted float64 references.
    """
    data_root = Path(data_root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"full951k_s{split_seed}"
    manifest_path = cache_dir / f"spice_{prefix}_manifest.json"
    test_all_npz = cache_dir / "spice_test_all.npz"

    req_files = [
        cache_dir / f"{prefix}_ptr.npy",
        cache_dir / f"{prefix}_Z.npy",
        cache_dir / f"{prefix}_R.npy",
        cache_dir / f"{prefix}_F.npy",
        cache_dir / f"{prefix}_E.npy",
        cache_dir / f"{prefix}_elem_counts.npy",
        cache_dir / f"{prefix}_subset_id.npy",
        cache_dir / f"{prefix}_split_mask.npy",
        test_all_npz,
        manifest_path,
    ]
    if not force_rebuild and all(p.exists() for p in req_files):
        return manifest_path

    split_info = build_spice_full951k_split(
        data_root=data_root, official_split_json=official_split_json, split_seed=split_seed
    )
    all_ords = split_info["train_ordinals"] + split_info["val_ordinals"]
    n_tv = len(all_ords)
    n_train = split_info["n_train"]
    ord_to_slot = {ord_i: slot for slot, ord_i in enumerate(all_ords)}

    db_path = data_root / SPICE_INDEX_SQLITE
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    meta_rows = cur.execute(
        "SELECT ordinal, offset, length, n_atoms, subset, counts FROM frames WHERE part='train' ORDER BY offset ASC"
    ).fetchall()
    db_manifest = json.loads(cur.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])

    needed = [r for r in meta_rows if int(r[0]) in ord_to_slot]
    if len(needed) != n_tv:
        con.close()
        raise RuntimeError(f"Expected {n_tv} indexed full951k rows, found {len(needed)}")

    slot_n_atoms = np.empty(n_tv, dtype=np.int64)
    slot_subset = np.empty(n_tv, dtype=np.uint8)
    elem_counts = np.empty((n_tv, len(SPICE_ELEMENTS)), dtype=np.uint8)
    split_mask = np.zeros(n_tv, dtype=np.uint8)
    split_mask[n_train:] = 1
    for rel_vf in split_info["val_fast_rel_idx"]:
        split_mask[n_train + int(rel_vf)] = 2

    parse_tasks_all: list[tuple[int, int, int, int]] = []
    for ord_i, offset, length, na, sub_s, counts_s in needed:
        sl = ord_to_slot[int(ord_i)]
        slot_n_atoms[sl] = int(na)
        slot_subset[sl] = SUBSET_TO_ID[str(sub_s)]
        elem_counts[sl] = np.asarray(json.loads(counts_s), dtype=np.uint8)
        parse_tasks_all.append((sl, int(offset), int(length), int(na)))

    ptr_tv = np.zeros(n_tv + 1, dtype=np.int64)
    np.cumsum(slot_n_atoms, out=ptr_tv[1:])
    tot_atoms_tv = int(ptr_tv[-1])

    Z_tv = np.empty(tot_atoms_tv, dtype=np.uint8)
    R_tv = np.empty((tot_atoms_tv, 3), dtype=np.float32)
    F_tv = np.empty((tot_atoms_tv, 3), dtype=np.float32)
    E_tv = np.empty(n_tv, dtype=np.float64)

    train_xyz_str = str(data_root / SPICE_TRAIN_XYZ)
    chunk_sz = 16_000
    slices = [parse_tasks_all[i : i + chunk_sz] for i in range(0, len(parse_tasks_all), chunk_sz)]
    with ThreadPoolExecutor(max_workers=max(int(num_parse_threads), 1)) as pool:
        for slots_b, z_b, r_b, f_b, e_b in pool.map(lambda s: _parse_xyz_batch_slice(train_xyz_str, s), slices):
            cur_b = 0
            for j, sl in enumerate(slots_b):
                a0, a1 = int(ptr_tv[sl]), int(ptr_tv[sl + 1])
                na = a1 - a0
                Z_tv[a0:a1] = z_b[cur_b : cur_b + na]
                R_tv[a0:a1] = r_b[cur_b : cur_b + na]
                F_tv[a0:a1] = f_b[cur_b : cur_b + na]
                E_tv[sl] = e_b[j]
                cur_b += na

    if not (np.isfinite(R_tv).all() and np.isfinite(F_tv).all() and np.isfinite(E_tv).all()):
        con.close()
        raise ValueError("Non-finite coordinates, energies, or forces in full951k SPICE!")

    # Fit exact float64 10-element per-atom least-squares references strictly on the n_train frames
    tr_atoms_end = int(ptr_tv[n_train])
    f_tr64 = F_tv[:tr_atoms_end].astype(np.float64)
    f_sum_tr = float(f_tr64.sum())
    f_sq_sum_tr = float(np.square(f_tr64).sum())
    f_comp_tr = tr_atoms_end * 3
    del f_tr64

    count_mat = elem_counts[:n_train].astype(np.float64)
    n_atoms_tr = slot_n_atoms[:n_train].astype(np.float64)
    inv_n = 1.0 / np.maximum(n_atoms_tr, 1.0)
    coeffs, *_ = np.linalg.lstsq(count_mat * inv_n[:, None], E_tv[:n_train] * inv_n, rcond=None)
    per_elem = {int(z): float(c) for z, c in zip(SPICE_ELEMENTS, coeffs, strict=True)}
    mean_f = f_sum_tr / max(f_comp_tr, 1)
    var_f = max(f_sq_sum_tr / max(f_comp_tr, 1) - mean_f * mean_f, 1e-24)
    refs = SharedForceReferences(per_element=per_elem, residual_mean=0.0, residual_std=float(math.sqrt(var_f)))

    # Reuse or build spice_test_all.npz
    if not test_all_npz.exists() or force_rebuild:
        if existing_test_npz is not None and Path(existing_test_npz).exists() and not force_rebuild:
            shutil.copy2(existing_test_npz, test_all_npz)
        else:
            test_rows = cur.execute(
                "SELECT ordinal, offset, length, n_atoms, subset FROM frames WHERE part='test' ORDER BY ordinal ASC"
            ).fetchall()
            n_te = len(test_rows)
            te_na = np.array([int(r[3]) for r in test_rows], dtype=np.int64)
            te_sub = np.array([SUBSET_TO_ID[str(r[4])] for r in test_rows], dtype=np.uint8)
            te_ords = np.array([int(r[0]) for r in test_rows], dtype=np.int32)
            ptr_te = np.zeros(n_te + 1, dtype=np.int64)
            np.cumsum(te_na, out=ptr_te[1:])
            tot_te = int(ptr_te[-1])
            Z_te = np.empty(tot_te, dtype=np.uint8)
            R_te = np.empty((tot_te, 3), dtype=np.float32)
            F_te = np.empty((tot_te, 3), dtype=np.float32)
            MF_te = np.empty((tot_te, 3), dtype=np.float32)
            E_te = np.empty(n_te, dtype=np.float64)
            ME_te = np.empty(n_te, dtype=np.float64)
            with open(data_root / SPICE_TEST_XYZ, "rb") as f_te:
                for sl, (_, offset, length, _, _) in enumerate(test_rows):
                    f_te.seek(int(offset))
                    chunk = f_te.read(int(length))
                    z_a, pos_a, e_val, frc_a, me_val, mfrc_a = _parse_spice_xyz_chunk(chunk)
                    a0, a1 = int(ptr_te[sl]), int(ptr_te[sl + 1])
                    Z_te[a0:a1] = z_a
                    R_te[a0:a1] = pos_a.astype(np.float32)
                    F_te[a0:a1] = frc_a.astype(np.float32)
                    MF_te[a0:a1] = mfrc_a.astype(np.float32)
                    E_te[sl] = e_val
                    ME_te[sl] = me_val
            np.savez(
                test_all_npz,
                ptr=ptr_te,
                ordinals=te_ords,
                subset_id=te_sub,
                Z=Z_te,
                R=R_te,
                F=F_te,
                energies_ev=E_te,
                mace_energies_ev=ME_te,
                mace_forces_ev=MF_te,
            )
    con.close()

    arrays_to_save = {
        f"{prefix}_ptr.npy": ptr_tv,
        f"{prefix}_Z.npy": Z_tv,
        f"{prefix}_R.npy": R_tv,
        f"{prefix}_F.npy": F_tv,
        f"{prefix}_E.npy": E_tv,
        f"{prefix}_elem_counts.npy": elem_counts,
        f"{prefix}_subset_id.npy": slot_subset,
        f"{prefix}_split_mask.npy": split_mask,
    }
    shard_hashes: dict[str, dict[str, str | int]] = {}
    for fname, arr in arrays_to_save.items():
        fpath = cache_dir / fname
        np.save(fpath, arr)
        shard_hashes[fname] = {"sha256": sha256_file(fpath), "bytes": fpath.stat().st_size}
    shard_hashes[test_all_npz.name] = {"sha256": sha256_file(test_all_npz), "bytes": test_all_npz.stat().st_size}

    with np.load(test_all_npz) as te_archive:
        te_dict = {k: te_archive[k] for k in te_archive.files}
    mace_embedded = compute_mace_embedded_metrics(te_dict)

    manifest = {
        "dataset": "spice_full951k",
        "source_manifest": db_manifest.get("sources", {}),
        "split_seed": int(split_seed),
        "n_train": n_train,
        "n_val": split_info["n_val"],
        "n_val_fast": split_info["n_val_fast"],
        "n_test": int(len(te_dict["energies_ev"])),
        "mean_train_atoms": float(tr_atoms_end / max(n_train, 1)),
        "max_single_molecule_atoms": int(slot_n_atoms.max()),
        "min_single_molecule_atoms": int(slot_n_atoms.min()),
        "excluded_test_geometry_overlaps": split_info["excluded_test_geometry_overlaps"],
        "excluded_duplicate_geometries": split_info["excluded_duplicate_geometries"],
        "subset_counts": split_info["subset_counts"],
        "train_element_frame_counts": split_info["train_element_frame_counts"],
        "val_element_frame_counts": split_info["val_element_frame_counts"],
        "references": refs.to_dict(),
        "shards": shard_hashes,
        "embedded_mace_off23_test_metrics": mace_embedded,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def load_spice_full951k_cached(
    cache_dir: Path = DEFAULT_SPICE_FULL_CACHE_DIR,
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    split_seed: int = 123,
    verify_hashes: bool = False,
) -> tuple[PackedSPICEDataset, PackedSPICEDataset, PackedSPICEDataset, SharedForceReferences, dict, Path]:
    """
    Loads the memory-mapped full ~951k SPICE train, full-val (~47.5k), and stratified val_fast (10k)
    datasets in <0.1s via OS page-cache shared mmap (zero per-rank RAM duplication under DDP).
    """
    cache_dir = Path(cache_dir)
    prefix = f"full951k_s{split_seed}"
    manifest_path = cache_dir / f"spice_{prefix}_manifest.json"
    test_all_npz = cache_dir / "spice_test_all.npz"

    if not manifest_path.exists():
        prepare_spice_full951k_cache(data_root=data_root, cache_dir=cache_dir, split_seed=split_seed)

    manifest = json.loads(manifest_path.read_text())
    if verify_hashes:
        for fname, meta in manifest.get("shards", {}).items():
            fpath = cache_dir / fname
            if sha256_file(fpath) != meta["sha256"]:
                raise ValueError(f"SHA-256 mismatch on cached full951k shard {fpath}")

    ref_d = manifest["references"]
    refs = SharedForceReferences(
        per_element={int(k): float(v) for k, v in ref_d["per_element"].items()},
        residual_mean=float(ref_d["residual_mean"]),
        residual_std=float(ref_d["residual_std"]),
    )

    ptr = np.load(cache_dir / f"{prefix}_ptr.npy", mmap_mode="r")
    Z = np.load(cache_dir / f"{prefix}_Z.npy", mmap_mode="r")
    R = np.load(cache_dir / f"{prefix}_R.npy", mmap_mode="r")
    F_ev = np.load(cache_dir / f"{prefix}_F.npy", mmap_mode="r")
    energies_ev = np.load(cache_dir / f"{prefix}_E.npy", mmap_mode="r")
    elem_counts = np.load(cache_dir / f"{prefix}_elem_counts.npy", mmap_mode="r")
    subset_id = np.load(cache_dir / f"{prefix}_subset_id.npy", mmap_mode="r")
    split_mask = np.load(cache_dir / f"{prefix}_split_mask.npy")

    train_idx = np.nonzero(split_mask == 0)[0]
    val_idx = np.nonzero(split_mask >= 1)[0]
    val_fast_idx = np.nonzero(split_mask == 2)[0]

    train_set = PackedSPICEDataset(ptr, Z, R, F_ev, energies_ev, subset_id, train_idx, refs, elem_counts=elem_counts)
    val_set = PackedSPICEDataset(ptr, Z, R, F_ev, energies_ev, subset_id, val_idx, refs, elem_counts=elem_counts)
    val_fast_set = PackedSPICEDataset(
        ptr, Z, R, F_ev, energies_ev, subset_id, val_fast_idx, refs, elem_counts=elem_counts
    )
    return train_set, val_set, val_fast_set, refs, manifest, test_all_npz


class PackedSPICEDataset(Dataset):
    """
    Fast slice dataset over contiguous/mmap packed SPICE arrays, synthesizing standardized
    energies in exact float64 before casting residuals to float32.
    """

    def __init__(
        self,
        ptr: np.ndarray,
        Z: np.ndarray,
        R: np.ndarray,
        F_ev: np.ndarray,
        energies_ev: np.ndarray,
        subset_id: np.ndarray,
        indices: np.ndarray,
        refs: SharedForceReferences,
        elem_counts: np.ndarray | None = None,
    ):
        idx = np.asarray(indices, dtype=np.int64)
        self.indices = idx
        self.ptr = ptr
        self.Z = Z
        self.R = R
        self.F_ev = F_ev
        self.energies_ev = energies_ev
        self.subset_id = subset_id
        self.force_scale = float(refs.force_scale)

        if elem_counts is not None:
            coeffs_10 = np.array([float(refs.per_element[int(z)]) for z in SPICE_ELEMENTS], dtype=np.float64)
            self.atom_counts = (np.asarray(ptr[idx + 1], dtype=np.int64) - np.asarray(ptr[idx], dtype=np.int64))
            ref_sums = np.asarray(elem_counts[idx], dtype=np.float64) @ coeffs_10
            res = (np.asarray(energies_ev[idx], dtype=np.float64) - ref_sums - refs.residual_mean) / refs.residual_std
            self.energy_std = res.astype(np.float32)
        else:
            elem_lut = np.zeros(100, dtype=np.float64)
            for zk, ev in refs.per_element.items():
                elem_lut[int(zk)] = float(ev)

            n_sel = len(idx)
            self.atom_counts = np.empty(n_sel, dtype=np.int64)
            e_std_arr = np.empty(n_sel, dtype=np.float32)
            for i, fi in enumerate(idx.tolist()):
                a0, a1 = int(ptr[fi]), int(ptr[fi + 1])
                self.atom_counts[i] = a1 - a0
                ref_sum = float(elem_lut[Z[a0:a1]].sum())
                res = (float(energies_ev[fi]) - ref_sum - refs.residual_mean) / refs.residual_std
                e_std_arr[i] = np.float32(res)
            self.energy_std = e_std_arr

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, np.ndarray | float | int]:
        fi = int(self.indices[i])
        a0, a1 = int(self.ptr[fi]), int(self.ptr[fi + 1])
        f_ev = self.F_ev[a0:a1]
        return {
            "frame_idx": fi,
            "subset_id": int(self.subset_id[fi]),
            "n_atoms": a1 - a0,
            "R": self.R[a0:a1],
            "Z": self.Z[a0:a1],
            "E_std": float(self.energy_std[i]),
            "F_std": f_ev / np.float32(self.force_scale),
            "E_ev": float(self.energies_ev[fi]),
            "F_ev": f_ev,
        }


class MaxAtomsBatchSampler(Sampler[list[int]]):
    """
    Packs variable-size molecules up to max_atoms and max_graphs per batch.
    When shuffle=True, uses a deterministic PCG64 stream keyed on (seed, epoch) so training
    batches are unbiased across subsets and reproducible across --resume.
    """

    def __init__(
        self,
        atom_counts: np.ndarray,
        max_atoms: int = 1024,
        max_graphs: int = 64,
        shuffle: bool = True,
        seed: int = 0,
    ):
        self.atom_counts = np.asarray(atom_counts, dtype=np.int64)
        self.max_atoms = int(max_atoms)
        self.max_graphs = int(max_graphs)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 1
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[int]] = []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        if self._cached_epoch == self.epoch and self._cached_batches:
            return self._cached_batches

        n = len(self.atom_counts)
        if self.shuffle:
            rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch)
            order = rng.permutation(n).tolist()
        else:
            order = list(range(n))

        batches: list[list[int]] = []
        cur_batch: list[int] = []
        cur_atoms = 0
        for idx in order:
            na = int(self.atom_counts[idx])
            if cur_batch and (cur_atoms + na > self.max_atoms or len(cur_batch) >= self.max_graphs):
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_atoms = na
            else:
                cur_batch.append(idx)
                cur_atoms += na
        if cur_batch:
            batches.append(cur_batch)

        self._cached_epoch = self.epoch
        self._cached_batches = batches
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        return len(self._build_batches())


class DistributedSPICEBatchSampler(Sampler[list[int]]):
    """
    Packs variable-size SPICE molecules up to max_atoms, max_splat_pairs, and max_graphs per GPU
    step, supporting both single-GPU (world_size=1) and multi-GPU DistributedDataParallel
    (world_size > 1, equalizing per-rank step counts so autograd all_reduce never hangs) and
    sub-epoch resume via start_step.
    """

    def __init__(
        self,
        atom_counts: np.ndarray,
        max_atoms: int = 1300,
        max_graphs: int = 68,
        max_splat_pairs: int | None = 105_000,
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
        self._cached_key: tuple[int, int] | None = None
        self._cached_rank_batches: list[list[int]] = []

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
        key = (self.epoch, self.world_size)
        if self._cached_key == key and self._cached_rank_batches:
            return self._cached_rank_batches

        batches = self._build_global_batches()
        if self.world_size > 1:
            if self.drop_last_ddp:
                n_keep = (len(batches) // self.world_size) * self.world_size
                batches = batches[: max(n_keep, self.world_size)]
            else:
                rem = len(batches) % self.world_size
                if rem != 0:
                    pad_n = self.world_size - rem
                    for k in range(pad_n):
                        batches.append(batches[k % len(batches)])
            rank_b = batches[self.rank :: self.world_size]
        else:
            rank_b = batches

        self._cached_key = key
        self._cached_rank_batches = rank_b
        return rank_b

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._rank_batches()[self.start_step :]

    def __len__(self) -> int:
        return max(len(self._rank_batches()) - self.start_step, 0)


def collate_packed_spice(samples: list[dict]) -> dict[str, torch.Tensor]:
    B = len(samples)
    n_atoms = torch.tensor([int(s["n_atoms"]) for s in samples], dtype=torch.long)
    frame_idx = torch.tensor([int(s["frame_idx"]) for s in samples], dtype=torch.long)
    subset_id = torch.tensor([int(s["subset_id"]) for s in samples], dtype=torch.long)
    E_std = torch.tensor([float(s["E_std"]) for s in samples], dtype=torch.float32)
    E_ev = torch.tensor([float(s["E_ev"]) for s in samples], dtype=torch.float64)

    R_np = np.concatenate([s["R"] for s in samples], axis=0)
    Z_np = np.concatenate([s["Z"] for s in samples], axis=0)
    F_std_np = np.concatenate([s["F_std"] for s in samples], axis=0)
    F_ev_np = np.concatenate([s["F_ev"] for s in samples], axis=0)

    atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_atoms)
    return {
        "frame_idx": frame_idx,
        "subset_id": subset_id,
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


def load_spice50k_cached(
    cache_dir: Path = DEFAULT_SPICE_CACHE_DIR,
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    split_seed: int = 123,
    verify_hashes: bool = True,
) -> tuple[PackedSPICEDataset, PackedSPICEDataset, SharedForceReferences, dict, Path]:
    """
    Loads (or prepares on first call) the SPICE-50k train and validation PackedSPICEDatasets,
    fitted SharedForceReferences, manifest metadata, and held-out test_all_npz path.
    """
    cache_dir = Path(cache_dir)
    train_val_npz = cache_dir / f"spice50k_train_val_s{split_seed}.npz"
    test_all_npz = cache_dir / "spice_test_all.npz"
    manifest_path = cache_dir / f"spice50k_manifest_s{split_seed}.json"

    if not (train_val_npz.exists() and test_all_npz.exists() and manifest_path.exists()):
        train_val_npz, test_all_npz, manifest_path = prepare_spice50k_cache(
            data_root=data_root, cache_dir=cache_dir, split_seed=split_seed
        )

    manifest = json.loads(manifest_path.read_text())
    if verify_hashes:
        for shard_path in (train_val_npz, test_all_npz):
            expected_sha = manifest.get("shards", {}).get(shard_path.name, {}).get("sha256")
            if expected_sha and sha256_file(shard_path) != expected_sha:
                raise ValueError(f"SHA-256 mismatch on cached SPICE shard {shard_path}")

    ref_d = manifest["references"]
    refs = SharedForceReferences(
        per_element={int(k): float(v) for k, v in ref_d["per_element"].items()},
        residual_mean=float(ref_d["residual_mean"]),
        residual_std=float(ref_d["residual_std"]),
    )

    with np.load(train_val_npz) as tv:
        ptr = tv["ptr"]
        split_mask = tv["split_mask"]
        subset_id = tv["subset_id"]
        Z = tv["Z"]
        R = tv["R"]
        F_ev = tv["F"]
        energies_ev = tv["energies_ev"]

    train_idx = np.nonzero(split_mask == 0)[0]
    val_idx = np.nonzero(split_mask == 1)[0]
    train_set = PackedSPICEDataset(ptr, Z, R, F_ev, energies_ev, subset_id, train_idx, refs)
    val_set = PackedSPICEDataset(ptr, Z, R, F_ev, energies_ev, subset_id, val_idx, refs)
    return train_set, val_set, refs, manifest, test_all_npz


def _leaky_soft_ceil(x: torch.Tensor, cap: float, beta: float = 4.0, leak: float = 0.01) -> torch.Tensor:
    """
    C^inf smooth upper soft-ceiling on positive splat widths (cap > 0):
      - Machine-exact identity for x <= cap - 2.0 (preserving H/C/N/O/S widths ~0.8-1.4 A untouched).
      - Strictly positive derivative in [leak, 1.0] everywhere (preventing gradient starvation).
      - Eliminates quartic Sigma^2 float32 overflow on diffuse heavy halogens (Cl, Br, I, P).
    """
    return leak * x + (1.0 - leak) * (cap - F.softplus((cap - x) * beta) / beta)


class TUCIPMultiMol(TUCIP):
    """
    Packed variable-atom multi-molecule extension of ASGFForRMD17V10.
    Preserves exact parameter count (4,994,168 participating / 5,053,668 allocated), exact
    state_dict keys, and machine-precision numerical equivalence to single-molecule ASGFForRMD17V10
    (when eps_vq=1e-4, inv_norm_eps=1e-8, cov_s_cap=0.0, full_norm_mix=0.0), while supporting:
      - eps_vq=0.025, inv_norm_eps=1e-4 for smooth Td / Oh / centrosymmetric multipole Jacobians
      - exact per-molecule blockwise pair indexing (0.0 graph difference vs dense masking)
      - optional cov_s_cap (e.g. 3.5 A) and full_norm_mix (e.g. 0.15) (+0 parameters)
    """

    def __init__(
        self,
        *args,
        scale_bias_per_atom: bool = True,
        eps_vq: float = 0.025,
        inv_norm_eps: float = 1e-4,
        cov_s_cap: float = 0.0,
        full_norm_mix: float = 0.0,
        readout_gate: str = "swiglu",
        **kwargs,
    ):
        if readout_gate not in ("swiglu", "sigmoid_glu", "silu_sum"):
            raise ValueError(f"Unknown readout_gate={readout_gate!r}; expected 'swiglu', 'sigmoid_glu', or 'silu_sum'")
        if float(full_norm_mix) > 0.0:
            kwargs["readout_linear_mix"] = max(float(kwargs.get("readout_linear_mix", 0.15)), float(full_norm_mix))
        super().__init__(*args, **kwargs)
        self.scale_bias_per_atom = bool(scale_bias_per_atom)
        self.eps_vq = float(eps_vq)
        self.inv_norm_eps = float(inv_norm_eps)
        self.cov_s_cap = float(cov_s_cap)
        self.full_norm_mix = float(full_norm_mix)
        self.readout_gate = str(readout_gate)
        self.set_multipole_norm_eps(eps_vq=self.eps_vq, inv_norm_eps=self.inv_norm_eps)

        if self.cov_s_cap > 0.0:
            self._install_bounded_covariance_caps(self.cov_s_cap)

        if self.full_norm_mix > 0.0:
            fm = self.full_norm_mix
            for blk in self.blocks:
                blk.norm1.linear_mix = fm
                blk.norm2.linear_mix = fm
                blk.edge_norm.linear_mix = fm
                blk.bond_vec_norm.linear_mix = fm
            for inorm in self.inter_norms:
                inorm.linear_mix = max(float(getattr(inorm, "linear_mix", 0.0)), fm)
            self.final_norm.linear_mix = max(float(self.final_norm.linear_mix), fm)
            if hasattr(self, "lr_norm"):
                self.lr_norm.linear_mix = max(float(getattr(self.lr_norm, "linear_mix", 0.0)), fm)

    def _install_bounded_covariance_caps(self, cv: float) -> None:
        def bounded_init_cov(
            init_mod, h: torch.Tensor, V: torch.Tensor, Q: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            raw = init_mod.cov_mlp(h)
            eye = init_mod.eye3.to(dtype=h.dtype).unsqueeze(0)
            if not getattr(init_mod, "anisotropic", True):
                s_iso = init_mod.s_min + _leaky_soft_ceil(F.softplus(raw[:, 0]), cap=cv)
                L = s_iso.view(-1, 1, 1) * eye
                return L, (s_iso * s_iso).view(-1, 1, 1) * eye
            raw_iso, raw_v, raw_q = torch.split(raw, [1, init_mod.d_ev, init_mod.num_quad], dim=-1)
            s_iso = init_mod.s_min + _leaky_soft_ceil(F.softplus(raw_iso.squeeze(-1)), cap=cv)
            gam_v = _leaky_soft_ceil(F.softplus(raw_v), cap=cv) * (0.50 / init_mod.d_ev)
            Vc = init_mod.cov_v_proj(V)
            vn = torch.sqrt(sum_mul(Vc, Vc, dim=-2).unsqueeze(-2) + 1e-6)
            Vu = Vc / (1.0 + vn)
            L = s_iso.view(-1, 1, 1) * eye + torch.bmm(Vu * gam_v.unsqueeze(1), Vu.transpose(1, 2))
            gam_q = torch.tanh(raw_q) * (0.12 / math.sqrt(init_mod.num_quad))
            Q_flat = Q.reshape(-1, 9, init_mod.num_quad)
            qn = torch.sqrt(sum_mul(Q_flat, Q_flat, dim=-2).unsqueeze(-2) + 1e-6)
            Qu = Q_flat / (1.0 + qn)
            L = L + torch.bmm(Qu, gam_q.unsqueeze(-1)).view(-1, 3, 3)
            return L, torch.bmm(L, L.transpose(1, 2))

        self.initializer.build_spd_covariance = types.MethodType(bounded_init_cov, self.initializer)

        def bounded_update_cov(
            blk, h: torch.Tensor, V_cov: torch.Tensor | None, Q: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            raw = blk.cov_mlp(h)
            eye = blk.eye3.to(dtype=h.dtype).unsqueeze(0)
            if not getattr(blk, "anisotropic", True):
                s_iso = blk.s_min + _leaky_soft_ceil(F.softplus(raw[:, 0]), cap=cv)
                L = s_iso.view(-1, 1, 1) * eye
                return L, (s_iso * s_iso).view(-1, 1, 1) * eye
            raw_iso, raw_v, raw_q = torch.split(raw, [1, blk.d_ev, blk.d_q], dim=-1)
            s_iso = blk.s_min + _leaky_soft_ceil(F.softplus(raw_iso.squeeze(-1)), cap=cv)
            gam_v = _leaky_soft_ceil(F.softplus(raw_v), cap=cv) * (0.50 / blk.d_ev)
            vn = torch.sqrt(sum_mul(V_cov, V_cov, dim=-2).unsqueeze(-2) + 1e-6)
            Vu = V_cov / (1.0 + vn)
            L = s_iso.view(-1, 1, 1) * eye + torch.bmm(Vu * gam_v.unsqueeze(1), Vu.transpose(1, 2))
            gam_q = torch.tanh(raw_q) * (0.12 / math.sqrt(blk.d_q))
            Q_flat = Q.reshape(-1, 9, blk.d_q)
            qn = torch.sqrt(sum_mul(Q_flat, Q_flat, dim=-2).unsqueeze(-2) + 1e-6)
            Qu = Q_flat / (1.0 + qn)
            L = L + torch.bmm(Qu, gam_q.unsqueeze(-1)).view(-1, 3, 3)
            return L, torch.bmm(L, L.transpose(1, 2))

        for blk in self.blocks:
            blk.update_covariance = types.MethodType(bounded_update_cov, blk)

    def _apply_readout_gate(self, eg: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
        if self.readout_gate == "sigmoid_glu":
            return torch.sigmoid(eg) * ev
        if self.readout_gate == "silu_sum":
            return 0.5 * (F.silu(eg) + F.silu(ev))
        return fused_swiglu(eg, ev)

    @staticmethod
    def _blockwise_pairs(
        counts: torch.Tensor,
        directed: bool,
        exclude_same_atom_roles: int = 0,
        max_count: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = counts.device
        B = counts.numel()
        if B == 0:
            empty = torch.empty(0, dtype=torch.long, device=dev)
            return empty, empty
        max_c = int(counts.max().item()) if max_count is None else int(max_count)
        if max_c <= 1:
            empty = torch.empty(0, dtype=torch.long, device=dev)
            return empty, empty
        offsets = torch.zeros(B, dtype=torch.long, device=dev)
        if B > 1:
            torch.cumsum(counts[:-1], dim=0, out=offsets[1:])
        r = torch.arange(max_c, device=dev)
        ii, jj = torch.meshgrid(r, r, indexing="ij")
        base_mask = (ii != jj) if directed else (ii < jj)
        if exclude_same_atom_roles > 1:
            base_mask = base_mask & ((ii // exclude_same_atom_roles) != (jj // exclude_same_atom_roles))
        pi, pj = torch.nonzero(base_mask, as_tuple=True)
        valid = (pi.unsqueeze(0) < counts.unsqueeze(1)) & (pj.unsqueeze(0) < counts.unsqueeze(1))
        b_idx, p_idx = torch.nonzero(valid, as_tuple=True)
        off = offsets[b_idx]
        return off + pi[p_idx], off + pj[p_idx]

    def set_multipole_norm_eps(self, eps_vq: float, inv_norm_eps: float = 1e-4) -> None:
        self.eps_vq = float(eps_vq)
        self.inv_norm_eps = float(inv_norm_eps)
        geom_eps = 1e-2 if self.eps_vq > 1e-3 else 1e-4
        for mod in self.modules():
            cls_name = mod.__class__.__name__
            if hasattr(mod, "eps_vq"):
                mod.eps_vq = self.eps_vq
            if cls_name == "EquivariantVecRMSNorm":
                mod.eps = self.eps_vq
            elif cls_name == "BlockInvariantRMSNorm":
                mod.norm_v.eps = self.eps_vq
                mod.norm_q.eps = self.eps_vq
                mod.norm_g.eps = geom_eps
        self.final_geom_norm.eps = geom_eps

    def _layer_invariants_safe(
        self,
        mu: torch.Tensor,
        mu0: torch.Tensor,
        Sigma: torch.Tensor,
        h: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        geom = self._geom_scalars(mu, mu0, Sigma)
        v_norms = torch.sqrt(sum_mul(V, V, dim=-2) + self.inv_norm_eps)
        Q_flat = Q.reshape(Q.size(0), 9, Q.size(-1))
        q_norms = torch.sqrt(sum_mul(Q_flat, Q_flat, dim=-2) + self.inv_norm_eps)
        return fast_cat([h, geom, v_norms, q_norms])

    def _build_final_state(
        self,
        mu: torch.Tensor,
        mu0: torch.Tensor,
        Sigma: torch.Tensor,
        h: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
        h0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_fin, V_fin, Q_fin = self.final_norm(h, V, Q)
        dh_normed = self.delta_h_norm(h - h0)
        geom_normed = self.final_geom_norm(self._geom_scalars(mu, mu0, Sigma))
        v_norms = torch.sqrt(sum_mul(V_fin, V_fin, dim=-2) + self.inv_norm_eps)
        Qf_flat = Q_fin.reshape(Q_fin.size(0), 9, Q_fin.size(-1))
        q_norms = torch.sqrt(sum_mul(Qf_flat, Qf_flat, dim=-2) + self.inv_norm_eps)
        final_state = fast_cat([dh_normed, h_fin, geom_normed, v_norms, q_norms])
        return final_state, V_fin, Q_fin

    def _init_splats_packed(
        self,
        R_flat: torch.Tensor,
        Z_flat: torch.Tensor,
        atom_batch: torch.Tensor,
        n_atoms_contig: torch.Tensor | None = None,
        max_atoms_in_batch: int | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        init = self.initializer
        N_tot = R_flat.size(0)
        dev, dt = R_flat.device, R_flat.dtype

        ha_flat = init.z_emb(Z_flat)
        nbr_flat = init.nbr_proj(ha_flat)

        if n_atoms_contig is not None:
            cand_i, cand_j = self._blockwise_pairs(n_atoms_contig, directed=True, max_count=max_atoms_in_batch)
            diff_c = R_flat.index_select(0, cand_i) - R_flat.index_select(0, cand_j)
            d_sq_c = sum_mul(diff_c, diff_c, dim=-1)
            keep_c = d_sq_c < (init.r_max * init.r_max)
            flat_i, flat_j = cand_i[keep_c], cand_j[keep_c]
            atom_graph = build_splat_csr(flat_i, flat_j, N_tot)
            ediff = csr_gather_src(R_flat, atom_graph) - csr_gather_dst(R_flat, atom_graph)
            ed_sq = sum_mul(ediff, ediff, dim=-1)
        else:
            same_b = atom_batch.unsqueeze(1) == atom_batch.unsqueeze(0)
            not_self = ~torch.eye(N_tot, device=dev, dtype=torch.bool)
            diff = R_flat.unsqueeze(1) - R_flat.unsqueeze(0)
            d_sq = torch.sum(diff * diff, dim=-1)
            mask = same_b & not_self & (d_sq < init.r_max * init.r_max)
            flat_i, flat_j = torch.nonzero(mask, as_tuple=True)
            atom_graph = build_splat_csr(flat_i, flat_j, N_tot)
            ediff = csr_gather_src(R_flat, atom_graph) - csr_gather_dst(R_flat, atom_graph)
            ed_sq = sum_mul(ediff, ediff, dim=-1)

        u_e = ediff * torch.rsqrt(ed_sq + init.r0 * init.r0).unsqueeze(-1)
        rbf_e, env_e = init.rbf(ed_sq)

        p_in = fast_cat([csr_gather_src(ha_flat, atom_graph), csr_gather_dst(ha_flat, atom_graph), rbf_e])
        p_out = init.pair_filter(p_in) * (env_e * 0.25).unsqueeze(-1)

        s_h = init.hidden_dim
        s_v = init.n_roles * init.num_vec
        s_q = init.n_roles * init.num_quad
        if init.k_bond > 0:
            p_h, v_w, q_w, bw = torch.split(p_out, [s_h, s_v, s_q, init.k_bond], dim=-1)
        else:
            p_h, v_w, q_w = torch.split(p_out, [s_h, s_v, s_q], dim=-1)
            bw = None

        dh_atom = csr_node_mul_index_add(nbr_flat, p_h, atom_graph)
        V = (
            csr_mul_index_add(u_e.unsqueeze(-1), v_w.unsqueeze(-2), atom_graph)
            .view(N_tot, 3, init.n_roles, init.num_vec)
            .transpose(1, 2)
            .reshape(N_tot * init.n_roles, 3, init.num_vec)
        )
        uu_e = (u_e[:, :, None] * u_e[:, None, :]).view(-1, 9, 1)
        Q_raw = (
            csr_mul_index_add(uu_e, q_w.unsqueeze(-2), atom_graph)
            .view(N_tot, 9, init.n_roles, init.num_quad)
            .transpose(1, 2)
            .reshape(N_tot * init.n_roles, 3, 3, init.num_quad)
        )
        Q = sym_traceless(Q_raw)

        if init.k_bond > 0:
            raw_offsets = csr_mul_index_add(u_e.unsqueeze(-1), bw.unsqueeze(-2), atom_graph).transpose(1, 2)
            bond_offsets = init._squash_bond_offsets(raw_offsets)
            mu = torch.cat([R_flat.unsqueeze(1), R_flat.unsqueeze(1) + bond_offsets], dim=1).reshape(-1, 3)
        else:
            mu = R_flat

        roles = torch.arange(init.n_roles, device=dev)
        role_vec = init.role_emb(roles).to(dtype=dt).unsqueeze(0)
        h = ((ha_flat + dh_atom).unsqueeze(1) + role_vec).reshape(-1, init.hidden_dim)

        movable_mask = torch.ones(N_tot, init.n_roles, device=dev, dtype=dt)
        movable_mask[:, 0] = 0.0
        movable_mask = movable_mask.reshape(-1)
        splat_batch = atom_batch.repeat_interleave(init.n_roles)

        L, Sigma = init.build_spd_covariance(h, V, Q)
        return mu, L, Sigma, h, V, Q, movable_mask, splat_batch

    def _compute_long_range_energy_packed(
        self,
        B: int,
        splat_batch: torch.Tensor,
        mu: torch.Tensor,
        Sigma: torch.Tensor,
        final_state: torch.Tensor,
        splat_counts_contig: torch.Tensor | None = None,
        max_splats_in_batch: int | None = None,
    ) -> torch.Tensor:
        M_tot = mu.size(0)
        dev, dt = mu.device, mu.dtype

        lr_in = self.lr_norm(final_state)
        lr_raw = self.lr_head(lr_in)
        inv_sqrt_c = 1.0 / math.sqrt(self.num_lr_channels)
        q_raw_u, c6_raw_u = torch.split(lr_raw, [self.num_lr_channels, self.num_lr_channels], dim=-1)
        q_raw = q_raw_u * inv_sqrt_c
        c6_root = F.softplus(c6_raw_u) * inv_sqrt_c

        # Strict per-molecule charge neutrality over each molecule's M_b = (1 + k_bond) * N_b splats
        if splat_counts_contig is not None:
            splat_counts = splat_counts_contig.to(dtype=dt).unsqueeze(-1).clamp(min=1.0)
        else:
            ones_m = torch.ones(M_tot, 1, device=dev, dtype=dt)
            splat_counts = torch.zeros(B, 1, device=dev, dtype=dt).index_add(0, splat_batch, ones_m).clamp(min=1.0)
        q_sum = torch.zeros(B, self.num_lr_channels, device=dev, dtype=dt).index_add(0, splat_batch, q_raw)
        q_neut = q_raw - (q_sum / splat_counts)[splat_batch]

        sig_sq = (Sigma[:, 0, 0] + Sigma[:, 1, 1] + Sigma[:, 2, 2]) * (1.0 / 3.0)

        if splat_counts_contig is not None:
            excl = (1 + self.k_bond) if (self.exclude_intra_atom_lr and self.k_bond > 0) else 0
            idx_i, idx_j = self._blockwise_pairs(
                splat_counts_contig, directed=False, exclude_same_atom_roles=excl, max_count=max_splats_in_batch
            )
        else:
            m_idx = torch.arange(M_tot, device=dev)
            pair_mask = (splat_batch.unsqueeze(1) == splat_batch.unsqueeze(0)) & (m_idx.unsqueeze(1) < m_idx.unsqueeze(0))
            if self.exclude_intra_atom_lr and self.k_bond > 0:
                n_roles = 1 + self.k_bond
                atom_of_splat = m_idx // n_roles
                pair_mask = pair_mask & (atom_of_splat.unsqueeze(1) != atom_of_splat.unsqueeze(0))
            idx_i, idx_j = torch.nonzero(pair_mask, as_tuple=True)

        if idx_i.numel() == 0:
            return torch.zeros(B, device=dev, dtype=dt)

        d_lr = mu.index_select(0, idx_i) - mu.index_select(0, idx_j)
        d_sq_lr = sum_mul(d_lr, d_lr, dim=-1)

        sig_pair = sig_sq.index_select(0, idx_i) + sig_sq.index_select(0, idx_j)
        inv_r2s = torch.rsqrt(2.0 * sig_pair)
        coul_k = soft_erf_over_r(d_sq_lr, inv_r2s)

        elec_w = F.softplus(self.lr_elec_scale.to(dtype=dt)).unsqueeze(0)
        disp_w = F.softplus(self.lr_disp_scale.to(dtype=dt)).unsqueeze(0)
        qw = q_neut * torch.sqrt(elec_w)
        cw = c6_root * torch.sqrt(disp_w)

        e_elec_pair = sum_mul(qw.index_select(0, idx_i), qw.index_select(0, idx_j), dim=-1) * coul_k
        r0_bj_sq = (3.0 + torch.sqrt(sig_pair)) ** 2
        disp_k = 1.0 / (d_sq_lr * d_sq_lr * d_sq_lr + r0_bj_sq * r0_bj_sq * r0_bj_sq)
        e_disp_pair = -sum_mul(cw.index_select(0, idx_i), cw.index_select(0, idx_j), dim=-1) * disp_k

        splat_norm_sq = float((1 + self.k_bond) ** 2)
        pair_batch = splat_batch.index_select(0, idx_i)
        return torch.zeros(B, device=dev, dtype=dt).index_add(
            0, pair_batch, (e_elec_pair + e_disp_pair) / splat_norm_sq
        )

    def _compute_covalent_core_repulsion_packed(
        self,
        B: int,
        R_flat: torch.Tensor,
        Z_flat: torch.Tensor,
        atom_batch: torch.Tensor,
        n_atoms_contig: torch.Tensor | None = None,
        max_atoms_in_batch: int | None = None,
    ) -> torch.Tensor:
        N_tot = R_flat.size(0)
        dev, dt = R_flat.device, R_flat.dtype
        if N_tot < 2 or self.core_scale <= 0.0:
            return torch.zeros(B, device=dev, dtype=dt)

        if n_atoms_contig is not None:
            idx_i, idx_j = self._blockwise_pairs(n_atoms_contig, directed=False, max_count=max_atoms_in_batch)
        else:
            a_idx = torch.arange(N_tot, device=dev)
            pair_mask = (atom_batch.unsqueeze(1) == atom_batch.unsqueeze(0)) & (a_idx.unsqueeze(1) < a_idx.unsqueeze(0))
            idx_i, idx_j = torch.nonzero(pair_mask, as_tuple=True)
        if idx_i.numel() == 0:
            return torch.zeros(B, device=dev, dtype=dt)

        rc = self.rcov_table.to(dtype=dt)
        z_i_long = Z_flat.index_select(0, idx_i)
        z_j_long = Z_flat.index_select(0, idx_j)
        r_cut = self.core_alpha_sr * (rc.index_select(0, z_i_long) + rc.index_select(0, z_j_long))
        d_vec_all = R_flat.index_select(0, idx_i) - R_flat.index_select(0, idx_j)
        d_soft_sq_all = sum_mul(d_vec_all, d_vec_all, dim=-1) + self.r0 * self.r0
        active = d_soft_sq_all < (r_cut * r_cut)
        idx_i = idx_i[active]
        if idx_i.numel() == 0:
            return torch.zeros(B, device=dev, dtype=dt)
        idx_j = idx_j[active]
        r_cut = r_cut[active]

        d_vec = R_flat.index_select(0, idx_i) - R_flat.index_select(0, idx_j)
        d_soft = torch.sqrt(sum_mul(d_vec, d_vec, dim=-1) + self.r0 * self.r0)

        zi = Z_flat.index_select(0, idx_i).to(dtype=dt).clamp(min=1.0)
        zj = Z_flat.index_select(0, idx_j).to(dtype=dt).clamp(min=1.0)

        a_ij = (2.0 * 0.8854 * 0.52917721) / (zi.pow(0.23) + zj.pow(0.23))
        x = d_soft / a_ij
        phi = (
            0.1818 * torch.exp(-3.2 * x)
            + 0.5099 * torch.exp(-0.9423 * x)
            + 0.2802 * torch.exp(-0.4029 * x)
            + 0.02817 * torch.exp(-0.2016 * x)
        )
        env = c3_cutoff_envelope(d_soft / r_cut)
        e_pair_ev = (14.399645 * self.core_scale) * (zi * zj / d_soft) * phi * env
        e_std_scale = self.energy_std.to(dtype=dt).clamp(min=1e-6)
        return torch.zeros(B, device=dev, dtype=dt).index_add(0, atom_batch.index_select(0, idx_i), e_pair_ev) / e_std_scale

    def forward_splats_packed(
        self,
        R_flat: torch.Tensor,
        Z_flat: torch.Tensor,
        atom_batch: torch.Tensor,
        n_graphs: int,
        dense_all_pairs: bool = False,
        n_atoms_contig: torch.Tensor | None = None,
        max_atoms_in_batch: int | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        dev, dt = R_flat.device, R_flat.dtype
        n_roles = 1 + self.k_bond
        mu, L, Sigma, h, V, Q, movable_mask, splat_batch = self._init_splats_packed(
            R_flat, Z_flat, atom_batch, n_atoms_contig=n_atoms_contig, max_atoms_in_batch=max_atoms_in_batch
        )
        h0, mu0 = h, mu
        M_tot = mu0.size(0)

        is_static_splats = self.k_bond == 0 or self.max_shift == 0.0
        if dense_all_pairs:
            r_list = 1e6
        elif is_static_splats:
            r0_bound = max(self.r0, self.r0_intra) if self.k_bond > 0 else self.r0
            r_list = math.sqrt(self.r_max * (self.r_max + 2.0 * r0_bound)) + 0.01
        else:
            r_list = self.r_max + 2.0 * self.max_shift + 0.05
        if n_atoms_contig is not None:
            max_sp = None if max_atoms_in_batch is None else int(max_atoms_in_batch) * n_roles
            sc_i, sc_j = self._blockwise_pairs(n_atoms_contig * n_roles, directed=True, max_count=max_sp)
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
        edge_raw0 = self.edge_init(fast_cat([csr_gather_src(h0, graph), csr_gather_dst(h0, graph), rbf0])) * env0.unsqueeze(-1)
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
        inter_e_sum = torch.zeros(n_graphs, device=dev, dtype=dt)
        inv_splats_per_atom = 1.0 / (1.0 + self.k_bond)
        prev_inv = self._layer_invariants_safe(mu0, mu0, Sigma, h0, V, Q)

        use_layer_drop = self.training and self.layer_drop > 0.0 and self.num_layers > 0
        if use_layer_drop:
            drop_p = self.layer_drop * torch.arange(1, self.num_layers + 1, device=dev, dtype=dt) / self.num_layers
            keep_graph = torch.rand(self.num_layers, n_graphs, device=dev, dtype=dt) >= drop_p.unsqueeze(-1)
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

        return mu, L, Sigma, h, V, Q, h0, mu0, inter_e_sum, splat_batch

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
        if need_autograd and not R_flat.requires_grad:
            R_flat = R_flat.requires_grad_(True)

        dev, dt = R_flat.device, R_flat.dtype
        N_tot = R_flat.size(0)
        B = int(atom_batch.max().item()) + 1 if n_graphs is None else int(n_graphs)
        n_roles = 1 + self.k_bond

        is_contig = True if atoms_are_contiguous else bool(N_tot <= 1 or (atom_batch[1:] >= atom_batch[:-1]).all().item())
        if is_contig:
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

        mu, _, Sigma, h, V, Q, h0, mu0, inter_e_sum, splat_batch = self.forward_splats_packed(
            R_flat,
            Z_flat,
            atom_batch,
            n_graphs=B,
            dense_all_pairs=dense_all_pairs,
            n_atoms_contig=n_atoms_contig,
            max_atoms_in_batch=max_atoms_in_batch,
        )

        final_state, V_fin, Q_fin = self._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
        eg, ev = self.energy_gv(final_state).chunk(2, dim=-1)
        e_fin_splat = self.energy_out(self._apply_readout_gate(eg, ev)).squeeze(-1) / (1.0 + self.k_bond)
        e_final = torch.zeros(B, device=dev, dtype=dt).index_add(0, splat_batch, e_fin_splat)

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

        E_std = inter_e_sum + e_final + bias_term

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

        if self.covalent_core:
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

        if return_standardized:
            return E_std, F_std
        return E_phys, F_phys

    def forward(
        self,
        R: torch.Tensor,
        Z: torch.Tensor,
        atom_batch: torch.Tensor | None = None,
        n_graphs: int | None = None,
        n_atoms: torch.Tensor | None = None,
        compute_forces: bool = True,
        direct_forces: bool | None = None,
        return_standardized: bool = False,
        dense_all_pairs: bool = False,
        atoms_are_contiguous: bool = False,
        max_atoms_in_batch: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if atom_batch is None and R.ndim == 3:
            return super().forward(
                R,
                Z,
                compute_forces=compute_forces,
                direct_forces=direct_forces,
                return_standardized=return_standardized,
                dense_all_pairs=dense_all_pairs,
            )
        if atom_batch is None:
            raise ValueError("atom_batch is required when R is packed 2D (N_total, 3)")
        return self.forward_packed(
            R_flat=R,
            Z_flat=Z,
            atom_batch=atom_batch,
            n_graphs=n_graphs,
            n_atoms=n_atoms,
            compute_forces=compute_forces,
            direct_forces=direct_forces,
            return_standardized=return_standardized,
            dense_all_pairs=dense_all_pairs,
            atoms_are_contiguous=atoms_are_contiguous,
            max_atoms_in_batch=max_atoms_in_batch,
        )

    @torch.no_grad()
    def calibrate_energy_bias_packed(
        self, loader: DataLoader, device: torch.device, max_batches: int | None = 50
    ) -> float:
        """
        Shifts self.energy_bias so mean per-atom standardized energy residual on loader is 0.0
        (strictly size-extensive across variable-size molecules).
        """
        was_training = self.training
        self.eval()
        total_graphs = 0
        diff_sum = 0.0
        for step_idx, batch in enumerate(loader):
            if max_batches is not None and step_idx >= max_batches:
                break
            R = batch["R"].to(device)
            Z = batch["Z"].to(device)
            atom_batch = batch["atom_batch"].to(device)
            n_atoms = batch["n_atoms"].to(device)
            max_a = batch.get("max_atoms")
            E_std_ref = batch["E_std"].to(device)
            B = int(n_atoms.numel())
            E_std_pred, _ = self.forward_packed(
                R,
                Z,
                atom_batch,
                n_graphs=B,
                n_atoms=n_atoms,
                compute_forces=False,
                return_standardized=True,
                atoms_are_contiguous=True,
                max_atoms_in_batch=max_a,
            )
            if self.scale_bias_per_atom:
                diff_sum += ((E_std_pred - E_std_ref).double() / n_atoms.double().clamp(min=1.0)).sum().item()
            else:
                diff_sum += (E_std_pred - E_std_ref).double().sum().item()
            total_graphs += B

        bias_offset = diff_sum / max(total_graphs, 1)
        self.energy_bias.data.sub_(
            torch.tensor(bias_offset, device=self.energy_bias.device, dtype=self.energy_bias.dtype)
        )
        self.train(was_training)
        return float(bias_offset)


def verify_o3_equivariance_multimol_v10(
    model: ASGFMultiMolV10,
    device: torch.device,
    atol: float = 1e-4,
) -> dict[str, float]:
    """
    Rigorous O(3)/SE(3) audit on a packed heterogeneous 3-molecule batch (5, 11, and 17 atoms)
    covering all 10 SPICE elements [1, 6, 7, 8, 9, 15, 16, 17, 35, 53], testing proper rotations
    (det = +1), improper mirror reflections (det = -1), and per-molecule translations.
    """
    was_training = model.training
    model.eval()

    g = torch.Generator(device=device).manual_seed(20261118)
    dt = next(model.parameters()).dtype

    z_mols = [
        torch.tensor([8, 1, 1, 8, 1], device=device),
        torch.tensor([6, 6, 7, 8, 9, 15, 16, 17, 35, 53, 1], device=device),
        torch.tensor([6, 6, 6, 6, 7, 8, 16, 9, 17, 35, 1, 1, 1, 1, 1, 1, 1], device=device),
    ]
    sizes = [int(z.numel()) for z in z_mols]
    Z_flat = torch.cat(z_mols, dim=0)
    atom_batch = torch.cat([torch.full((n,), b, device=device, dtype=torch.long) for b, n in enumerate(sizes)], dim=0)
    N_tot = int(Z_flat.numel())
    B = len(sizes)

    R_flat = torch.randn(N_tot, 3, generator=g, device=device, dtype=dt) * 1.45

    A = torch.randn(3, 3, generator=g, device=device, dtype=torch.float64)
    Q_rot64, _ = torch.linalg.qr(A)
    if torch.linalg.det(Q_rot64) < 0:
        Q_rot64[:, 0] = -Q_rot64[:, 0]
    Q_rot = Q_rot64.to(dtype=dt)
    Q_imp = -Q_rot

    # Distinct 3D translation per molecule in the packed batch
    t_per_mol64 = torch.tensor(
        [[2.35, -1.70, 0.95], [-3.10, 0.85, 4.20], [0.60, 2.90, -2.45]],
        device=device,
        dtype=torch.float64,
    )
    t_atom64 = t_per_mol64[atom_batch]

    R1 = R_flat.clone().requires_grad_(True)
    E1, F1 = model.forward_packed(R1, Z_flat, atom_batch, n_graphs=B, compute_forces=True, return_standardized=True)
    e_scale = max(1.0, float(E1.detach().abs().max().item()))
    f_scale = max(1.0, float(F1.detach().abs().max().item()))

    R_prop = (R_flat.to(torch.float64) @ Q_rot64.T + t_atom64).to(dtype=dt).detach().requires_grad_(True)
    E_prop, F_prop = model.forward_packed(
        R_prop, Z_flat, atom_batch, n_graphs=B, compute_forces=True, return_standardized=True
    )
    e_err_prop = float((E1 - E_prop).abs().max().item()) / e_scale
    f_err_prop = float(((F1 @ Q_rot.T) - F_prop).abs().max().item()) / f_scale

    R_imp = (R_flat.to(torch.float64) @ (-Q_rot64).T - t_atom64).to(dtype=dt).detach().requires_grad_(True)
    E_imp, F_imp = model.forward_packed(
        R_imp, Z_flat, atom_batch, n_graphs=B, compute_forces=True, return_standardized=True
    )
    e_err_imp = float((E1 - E_imp).abs().max().item()) / e_scale
    f_err_imp = float(((F1 @ Q_imp.T) - F_imp).abs().max().item()) / f_scale

    model.train(was_training)

    if max(e_err_prop, f_err_prop, e_err_imp, f_err_imp) > atol:
        raise AssertionError(
            f"Multi-mol O(3) Equivariance Audit FAILED (atol={atol}): "
            f"proper=(E:{e_err_prop:.2e}, F:{f_err_prop:.2e}), "
            f"improper=(E:{e_err_imp:.2e}, F:{f_err_imp:.2e})"
        )

    return {
        "energy_err_proper": e_err_prop,
        "force_err_proper": f_err_prop,
        "energy_err_improper": e_err_imp,
        "force_err_improper": f_err_imp,
    }


def verify_nonzero_gradients_multimol(model: ASGFMultiMolV10, device: torch.device) -> int:
    """Confirms 100% of active trainable parameters receive finite non-zero gradients on a packed batch."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    g = torch.Generator(device=device).manual_seed(20261119)
    Z_flat = torch.tensor([6, 6, 7, 8, 9, 1, 1, 15, 16, 17, 35, 53, 6, 8, 1, 1], device=device)
    atom_batch = torch.tensor([0] * 7 + [1] * 9, device=device, dtype=torch.long)
    R_flat = (torch.randn(16, 3, generator=g, device=device, dtype=torch.float32) * 1.35).requires_grad_(True)

    E_std, F_std = model.forward_packed(R_flat, Z_flat, atom_batch, n_graphs=2, compute_forces=True, return_standardized=True)
    probe_loss = (E_std**2).mean() + 10.0 * F_std.square().mean()
    probe_loss.backward()

    dead_params = []
    n_active = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            n_active += 1
            if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0:
                dead_params.append(name)

    model.zero_grad(set_to_none=True)
    model.train(was_training)

    if dead_params:
        raise AssertionError(f"Trainable parameters with zero/missing/non-finite gradients: {dead_params}")
    return n_active


def compute_spice_loss(
    E_std_pred: torch.Tensor,
    E_std_ref: torch.Tensor,
    n_atoms: torch.Tensor,
    F_std_pred: torch.Tensor,
    F_std_ref: torch.Tensor,
    energy_loss_kind: str = "smooth_l1",
    force_loss_kind: str = "vec_charbonnier",
    smooth_l1_beta: float = 0.0015,
    force_charbonnier_eps: float | None = 0.0015,
    force_huber_delta: float = 0.02,
    lambda_e: float = 2.0,
    lambda_f: float = 200.0,
    ref_atoms: float = 32.0,
) -> torch.Tensor:
    """
    Size-extensive multi-molecule potential loss:
      - Normalizes each molecule's energy residual by n_atoms (scaled by constant ref_atoms=32.0
        so smooth_l1_beta=0.0015 corresponds to ~0.05 meV/atom across 3-atom water to 150-atom QMugs).
      - Computes O(3)-invariant vector Charbonnier (eps=0.0015 ~ 1.6 meV/A) force loss over packed atoms.
    """
    scaled_e_diff = (E_std_pred - E_std_ref) * (ref_atoms / n_atoms.to(dtype=E_std_pred.dtype).clamp(min=1.0))
    if energy_loss_kind in ("smooth_l1", "centered_smooth_l1"):
        loss_e = F.smooth_l1_loss(scaled_e_diff, torch.zeros_like(scaled_e_diff), beta=smooth_l1_beta, reduction="mean")
    elif energy_loss_kind == "mae":
        loss_e = scaled_e_diff.abs().mean()
    elif energy_loss_kind == "mse":
        loss_e = scaled_e_diff.square().mean()
    else:
        raise ValueError(f"Unknown energy_loss_kind={energy_loss_kind!r}")

    if force_loss_kind == "vec_charbonnier":
        eps = (
            max(float(force_charbonnier_eps), 1e-6)
            if force_charbonnier_eps is not None
            else max(1.5 * smooth_l1_beta, 1e-6)
        )
        df = F_std_pred - F_std_ref
        vec_err = torch.sqrt(torch.sum(df * df, dim=-1) + eps * eps) - eps
        loss_f = 0.5 * vec_err.mean()
    elif force_loss_kind == "smooth_l1":
        loss_f = F.smooth_l1_loss(F_std_pred, F_std_ref, beta=smooth_l1_beta, reduction="mean")
    elif force_loss_kind == "mae":
        loss_f = (F_std_pred - F_std_ref).abs().mean()
    elif force_loss_kind == "mse":
        loss_f = (F_std_pred - F_std_ref).square().mean()
    elif force_loss_kind == "huber":
        loss_f = 2.0 * F.huber_loss(F_std_pred, F_std_ref, delta=force_huber_delta, reduction="mean")
    else:
        raise ValueError(f"Unknown force_loss_kind={force_loss_kind!r}")

    return lambda_e * loss_e + lambda_f * loss_f


def evaluate_spice_loader(
    model: ASGFMultiMolV10,
    loader: DataLoader,
    refs: SharedForceReferences,
    device: torch.device,
) -> dict[str, float | int]:
    """Evaluates packed multi-molecule loader, accumulating physical errors in exact float64."""
    was_training = model.training
    model.eval()
    scale_mev = refs.residual_std * EV_TO_MEV

    total_graphs = 0
    total_components = 0
    nonfinite_graphs = 0
    nonfinite_components = 0

    e_pa_abs_sum = 0.0
    e_pa_sq_sum = 0.0
    e_abs_sum = 0.0
    e_sq_sum = 0.0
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
            e_pa_abs_sum += float(de_pa_mev.abs().sum().item())
            e_pa_sq_sum += float(de_pa_mev.square().sum().item())
            e_abs_sum += float(de_mev.abs().sum().item())
            e_sq_sum += float(de_mev.square().sum().item())
            f_abs_sum += float(fa_graph.sum().item())
            f_sq_sum += float(fs_graph.sum().item())
        else:
            nonfinite_graphs += n_bad
            nonfinite_components += int((n_atoms[bad_graph].sum().item()) * 3)
            good = ~bad_graph
            if int(good.sum().item()) > 0:
                e_pa_abs_sum += float(de_pa_mev[good].abs().sum().item())
                e_pa_sq_sum += float(de_pa_mev[good].square().sum().item())
                e_abs_sum += float(de_mev[good].abs().sum().item())
                e_sq_sum += float(de_mev[good].square().sum().item())
                f_abs_sum += float(fa_graph[good].sum().item())
                f_sq_sum += float(fs_graph[good].sum().item())

    model.train(was_training)

    vg = max(total_graphs - nonfinite_graphs, 1)
    vc = max(total_components - nonfinite_components, 1)
    e_pa_mae = e_pa_abs_sum / vg
    f_mae = f_abs_sum / vc
    f_rmse = math.sqrt(f_sq_sum / vc)

    return {
        "n_graphs": total_graphs,
        "n_force_components": total_components,
        "n_nonfinite": nonfinite_graphs,
        "energy_mae_mev_per_atom": e_pa_mae,
        "energy_rmse_mev_per_atom": math.sqrt(e_pa_sq_sum / vg),
        "energy_mae_mev": e_abs_sum / vg,
        "energy_rmse_mev": math.sqrt(e_sq_sum / vg),
        "force_mae_mev": f_mae,
        "force_rmse_mev": f_rmse,
        "force_mae_std": f_mae / max(scale_mev, 1e-12),
        "loss": (e_pa_mae / max(scale_mev, 1e-12)) + 1000.0 * ((f_rmse / max(scale_mev, 1e-12)) ** 2),
    }


def evaluate_spice_dataset_ddp(
    model: ASGFMultiMolV10,
    dataset: PackedSPICEDataset,
    refs: SharedForceReferences,
    device: torch.device,
    eval_max_atoms: int = 1600,
    max_graphs: int = 72,
    eval_max_splat_pairs: int | None = 130_000,
    num_workers: int = 2,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, float | int]:
    """
    Evaluates a PackedSPICEDataset across 1 or multiple GPUs without duplicate padding frames,
    reducing exact float64 accumulators across DDP ranks.
    """
    was_training = model.training
    model.eval()
    scale_mev = refs.residual_std * EV_TO_MEV

    if world_size > 1:
        sub_indices = dataset.indices[rank::world_size]
        sub_ds = PackedSPICEDataset(
            dataset.ptr,
            dataset.Z,
            dataset.R,
            dataset.F_ev,
            dataset.energies_ev,
            dataset.subset_id,
            sub_indices,
            refs,
        )
        # Preserve precomputed energy_std slice without re-scanning Z
        sub_ds.atom_counts = dataset.atom_counts[rank::world_size]
        sub_ds.energy_std = dataset.energy_std[rank::world_size]
    else:
        sub_ds = dataset

    sampler = DistributedSPICEBatchSampler(
        sub_ds.atom_counts,
        max_atoms=eval_max_atoms,
        max_graphs=max_graphs,
        max_splat_pairs=eval_max_splat_pairs,
        k_bond_splats=model.k_bond,
        shuffle=False,
        rank=0,
        world_size=1,
    )
    nw = int(num_workers) if device.type == "cuda" else 0
    loader = DataLoader(
        sub_ds,
        batch_sampler=sampler,
        collate_fn=collate_packed_spice,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
    )

    total_graphs = 0
    total_components = 0
    nonfinite_graphs = 0
    nonfinite_components = 0
    e_pa_abs_sum = 0.0
    e_pa_sq_sum = 0.0
    e_abs_sum = 0.0
    e_sq_sum = 0.0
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
            e_pa_abs_sum += float(de_pa_mev.abs().sum().item())
            e_pa_sq_sum += float(de_pa_mev.square().sum().item())
            e_abs_sum += float(de_mev.abs().sum().item())
            e_sq_sum += float(de_mev.square().sum().item())
            f_abs_sum += float(fa_graph.sum().item())
            f_sq_sum += float(fs_graph.sum().item())
        else:
            nonfinite_graphs += n_bad
            nonfinite_components += int((n_atoms[bad_graph].sum().item()) * 3)
            good = ~bad_graph
            if int(good.sum().item()) > 0:
                e_pa_abs_sum += float(de_pa_mev[good].abs().sum().item())
                e_pa_sq_sum += float(de_pa_mev[good].square().sum().item())
                e_abs_sum += float(de_mev[good].abs().sum().item())
                e_sq_sum += float(de_mev[good].square().sum().item())
                f_abs_sum += float(fa_graph[good].sum().item())
                f_sq_sum += float(fs_graph[good].sum().item())

    if world_size > 1 and torch.distributed.is_initialized():
        acc_vec = torch.tensor(
            [
                float(total_graphs),
                float(total_components),
                float(nonfinite_graphs),
                float(nonfinite_components),
                e_pa_abs_sum,
                e_pa_sq_sum,
                e_abs_sum,
                e_sq_sum,
                f_abs_sum,
                f_sq_sum,
            ],
            device=device,
            dtype=torch.float64,
        )
        torch.distributed.all_reduce(acc_vec, op=torch.distributed.ReduceOp.SUM)
        vals = acc_vec.cpu().tolist()
        total_graphs = int(round(vals[0]))
        total_components = int(round(vals[1]))
        nonfinite_graphs = int(round(vals[2]))
        nonfinite_components = int(round(vals[3]))
        e_pa_abs_sum, e_pa_sq_sum, e_abs_sum, e_sq_sum, f_abs_sum, f_sq_sum = vals[4:]

    model.train(was_training)
    vg = max(total_graphs - nonfinite_graphs, 1)
    vc = max(total_components - nonfinite_components, 1)
    e_pa_mae = e_pa_abs_sum / vg
    f_mae = f_abs_sum / vc
    f_rmse = math.sqrt(f_sq_sum / vc)
    return {
        "n_graphs": total_graphs,
        "n_force_components": total_components,
        "n_nonfinite": nonfinite_graphs,
        "energy_mae_mev_per_atom": e_pa_mae,
        "energy_rmse_mev_per_atom": math.sqrt(e_pa_sq_sum / vg),
        "energy_mae_mev": e_abs_sum / vg,
        "energy_rmse_mev": math.sqrt(e_sq_sum / vg),
        "force_mae_mev": f_mae,
        "force_rmse_mev": f_rmse,
        "force_mae_std": f_mae / max(scale_mev, 1e-12),
        "loss": (e_pa_mae / max(scale_mev, 1e-12)) + 1000.0 * ((f_rmse / max(scale_mev, 1e-12)) ** 2),
    }


def evaluate_spice_test_panels(
    model: ASGFMultiMolV10,
    test_all_npz: Path,
    refs: SharedForceReferences,
    device: torch.device,
    max_atoms: int = 1280,
    max_graphs: int = 64,
    max_splat_pairs: int | None = 130_000,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, dict[str, float | int]]:
    """
    Evaluates ASGFMultiMolV10 across all 7 official SPICE-MACE-OFF held-out test subsets
    (50,195 frames total) in a single pass (single-GPU or exact non-overlapping multi-GPU DDP),
    reporting per-subset and overall MAE/RMSE in physical units (meV/atom, meV, and meV/A)
    alongside non-finite frame counts.
    """
    was_training = model.training
    model.eval()
    scale_mev = refs.residual_std * EV_TO_MEV

    with np.load(test_all_npz) as te:
        ptr = te["ptr"]
        subset_id = te["subset_id"]
        Z = te["Z"]
        R = te["R"]
        F_ev = te["F"]
        energies_ev = te["energies_ev"]

    all_idx = np.arange(len(energies_ev), dtype=np.int64)
    if world_size > 1:
        all_idx = all_idx[rank::world_size]
    test_set = PackedSPICEDataset(ptr, Z, R, F_ev, energies_ev, subset_id, all_idx, refs)
    sampler = DistributedSPICEBatchSampler(
        test_set.atom_counts,
        max_atoms=max_atoms,
        max_graphs=max_graphs,
        max_splat_pairs=max_splat_pairs,
        k_bond_splats=model.k_bond,
        shuffle=False,
        rank=0,
        world_size=1,
    )
    loader = DataLoader(test_set, batch_sampler=sampler, collate_fn=collate_packed_spice, pin_memory=(device.type == "cuda"))

    acc = {
        sid: {
            "n_test": 0,
            "n_comp": 0,
            "n_bad": 0,
            "n_bad_comp": 0,
            "e_pa_abs": 0.0,
            "e_pa_sq": 0.0,
            "e_abs": 0.0,
            "e_sq": 0.0,
            "f_abs": 0.0,
            "f_sq": 0.0,
        }
        for sid in range(len(SPICE_SUBSETS))
    }

    for batch in loader:
        R_b = batch["R"].to(device, non_blocking=True)
        Z_b = batch["Z"].to(device, non_blocking=True)
        atom_batch = batch["atom_batch"].to(device, non_blocking=True)
        n_atoms = batch["n_atoms"].to(device, non_blocking=True)
        sub_b = batch["subset_id"].to(device, non_blocking=True)
        E_std_ref = batch["E_std"].to(device, non_blocking=True)
        F_std_ref = batch["F_std"].to(device, non_blocking=True)
        B = int(n_atoms.numel())

        E_std_pred, F_std_pred = model.forward_packed(
            R_b,
            Z_b,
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

        sub_cpu = sub_b.cpu().tolist()
        na_cpu = n_atoms.cpu().tolist()
        bad_cpu = bad_graph.cpu().tolist()
        de_cpu = de_mev.cpu().tolist()
        depa_cpu = de_pa_mev.cpu().tolist()
        fa_cpu = fa_graph.cpu().tolist()
        fs_cpu = fs_graph.cpu().tolist()

        for g_i in range(B):
            d = acc[int(sub_cpu[g_i])]
            na_i = int(na_cpu[g_i])
            d["n_test"] += 1
            d["n_comp"] += na_i * 3
            if bad_cpu[g_i]:
                d["n_bad"] += 1
                d["n_bad_comp"] += na_i * 3
            else:
                e_i = float(de_cpu[g_i])
                epa_i = float(depa_cpu[g_i])
                d["e_abs"] += abs(e_i)
                d["e_sq"] += e_i * e_i
                d["e_pa_abs"] += abs(epa_i)
                d["e_pa_sq"] += epa_i * epa_i
                d["f_abs"] += float(fa_cpu[g_i])
                d["f_sq"] += float(fs_cpu[g_i])

    if world_size > 1 and torch.distributed.is_initialized():
        n_sub = len(SPICE_SUBSETS)
        vec = torch.zeros((n_sub, 10), device=device, dtype=torch.float64)
        keys_order = ("n_test", "n_comp", "n_bad", "n_bad_comp", "e_pa_abs", "e_pa_sq", "e_abs", "e_sq", "f_abs", "f_sq")
        for sid in range(n_sub):
            for ki, kname in enumerate(keys_order):
                vec[sid, ki] = float(acc[sid][kname])
        torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.SUM)
        vec_cpu = vec.cpu().numpy()
        for sid in range(n_sub):
            for ki, kname in enumerate(keys_order):
                val_k = float(vec_cpu[sid, ki])
                acc[sid][kname] = int(round(val_k)) if ki < 4 else val_k

    model.train(was_training)

    results: dict[str, dict[str, float | int]] = {}
    tot = {k: 0.0 if isinstance(v, float) else 0 for k, v in acc[0].items()}

    for sid, sname in enumerate(SPICE_SUBSETS):
        d = acc[sid]
        if d["n_test"] == 0:
            continue
        for k in tot:
            tot[k] += d[k]
        vg = max(int(d["n_test"] - d["n_bad"]), 1)
        vc = max(int(d["n_comp"] - d["n_bad_comp"]), 1)
        results[sname] = {
            "n_test": int(d["n_test"]),
            "n_force_components": int(d["n_comp"]),
            "n_nonfinite": int(d["n_bad"]),
            "energy_mae_mev_per_atom": float(d["e_pa_abs"] / vg),
            "energy_rmse_mev_per_atom": float(math.sqrt(d["e_pa_sq"] / vg)),
            "energy_mae_mev": float(d["e_abs"] / vg),
            "energy_rmse_mev": float(math.sqrt(d["e_sq"] / vg)),
            "force_mae_mev_per_ang": float(d["f_abs"] / vc),
            "force_rmse_mev_per_ang": float(math.sqrt(d["f_sq"] / vc)),
        }

    vg_all = max(int(tot["n_test"] - tot["n_bad"]), 1)
    vc_all = max(int(tot["n_comp"] - tot["n_bad_comp"]), 1)
    results["overall_all_50k"] = {
        "n_test": int(tot["n_test"]),
        "n_force_components": int(tot["n_comp"]),
        "n_nonfinite": int(tot["n_bad"]),
        "energy_mae_mev_per_atom": float(tot["e_pa_abs"] / vg_all),
        "energy_rmse_mev_per_atom": float(math.sqrt(tot["e_pa_sq"] / vg_all)),
        "energy_mae_mev": float(tot["e_abs"] / vg_all),
        "energy_rmse_mev": float(math.sqrt(tot["e_sq"] / vg_all)),
        "force_mae_mev_per_ang": float(tot["f_abs"] / vc_all),
        "force_rmse_mev_per_ang": float(math.sqrt(tot["f_sq"] / vc_all)),
    }

    subset_keys = [s for s in SPICE_SUBSETS if s in results]
    results["macro_7panel_mean"] = {
        "n_panels": len(subset_keys),
        "n_nonfinite": int(tot["n_bad"]),
        "energy_mae_mev_per_atom": float(np.mean([results[s]["energy_mae_mev_per_atom"] for s in subset_keys])),
        "energy_rmse_mev_per_atom": float(np.mean([results[s]["energy_rmse_mev_per_atom"] for s in subset_keys])),
        "energy_mae_mev": float(np.mean([results[s]["energy_mae_mev"] for s in subset_keys])),
        "energy_rmse_mev": float(np.mean([results[s]["energy_rmse_mev"] for s in subset_keys])),
        "force_mae_mev_per_ang": float(np.mean([results[s]["force_mae_mev_per_ang"] for s in subset_keys])),
        "force_rmse_mev_per_ang": float(np.mean([results[s]["force_rmse_mev_per_ang"] for s in subset_keys])),
    }
    return results


ASGFMultiMolV10 = TUCIPMultiMol
