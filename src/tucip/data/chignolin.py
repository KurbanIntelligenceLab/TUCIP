"""
Self-contained Chignolin (166-atom mini-protein) benchmark protocol for TUCIP (ASGF v10):
  - Official 9,543-conformation REMD DFT chignolin.npz loading & SHA-256 verification
    (Wang et al., ViSNet, Nat. Commun. 2024; Li et al., LSR-MP / LSRM, ICLR 2024)
  - Exact physical unit conversions verified against official microsoft/AI2BMD (ViSNet branch):
      * R: coordinates in Angstrom (shape 9543 x 166 x 3)
      * E: potential energy in Hartree -> converted to eV (E * HARTREE_TO_EV)
      * F: Gaussian 16 energy gradients (+dE/dR, "engrads") in Hartree/Bohr -> negated and
           converted to physical forces (-dE/dR) in eV/Angstrom (-F * HARTREE_TO_EV / BOHR_TO_ANGSTROM)
  - Supports frozen benchmark splits with byte-for-byte verification:
      * 'lsrm_712'   (default, split_seed=1):   6,680 train / 954 val / 1,909 test (ICLR 2024 Table 1)
      * 'visnet_811' (split_seed=1):            7,634 train / 954 val /   955 test (Nat. Commun. 2024)
      * 'mace_811'   (split_seed=123):          7,634 train / 954 val /   955 test (MACE 80/10/10 inner split)
  - Least-squares per-element reference energies & shared_force standardization fit strictly on train_idx
  - Equal-190k-step protocol epoch calculator matching MD22 and rMD17
  - Held-out evaluation reporting both physical (meV, meV/A) and chemical (kcal/mol, kcal/mol/A) units
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..common import (
    EV_TO_MEV,
    KCAL_PER_MOL_TO_EV,
    RMD17Subset,
    SharedForceReferences,
    SplitArtifact,
    assert_no_leakage,
    mace_train_valid_indices,
    get_data_dir,
    sha256_file,
)

# Exact CODATA / ASE constants matching visnet/datasets/chignolin.py
HARTREE_TO_EV: float = 27.211386024367243
BOHR_TO_ANGSTROM: float = 0.5291772105638411
HARTREE_PER_BOHR_TO_EV_PER_ANG: float = HARTREE_TO_EV / BOHR_TO_ANGSTROM
EV_TO_KCAL_PER_MOL: float = 1.0 / KCAL_PER_MOL_TO_EV
MEV_TO_KCAL_PER_MOL: float = EV_TO_KCAL_PER_MOL / EV_TO_MEV

DEFAULT_CHIGNOLIN_DATA_ROOT = Path(
    os.environ.get("CHIGNOLIN_DATA_ROOT") or get_data_dir("Chignolin")
)

DEFAULT_CHIGNOLIN_SPLITS_DIR = Path(
    os.environ.get("CHIGNOLIN_SPLITS_DIR") or (Path(__file__).resolve().parents[3] / "splits" / "chignolin")
)

CHIGNOLIN_FILENAME: str = "chignolin.npz"
CHIGNOLIN_EXPECTED_SHA256: str = "c06b506b243b0a6d39f6d3e77aeab949bc498f3327832c443a415d65179af5c4"
CHIGNOLIN_N_FRAMES: int = 9543
CHIGNOLIN_N_ATOMS: int = 166
CHIGNOLIN_BATCH_SIZE: int = 2
CHIGNOLIN_EFFECTIVE_BATCH: int = 4
REFERENCE_OPTIMIZER_STEPS: int = 190_000

CHIGNOLIN_SPLIT_PROTOCOLS: tuple[str, ...] = ("lsrm_712", "visnet_811", "mace_811")

FROZEN_SPLIT_FILENAMES: dict[tuple[str, int], str] = {
    ("lsrm_712", 1): "split_lsrm_712_seed1.json",
    ("visnet_811", 1): "split_visnet_811_seed1.json",
    ("mace_811", 123): "split_mace_811_seed123.json",
}

# Published SOTA baselines on the 9,543-frame Chignolin 7:1:2 benchmark (Li et al., LSR-MP, ICLR 2024 Table 1)
# Stored as (energy_mae_kcal_mol, force_mae_kcal_mol_per_ang) and converted exactly to (meV, meV/A)
SOTA_CHIGNOLIN_LSRM712_KCAL: dict[str, tuple[float, float]] = {
    "Equiformer-LSRM (ICLR 2024)": (0.6687, 0.1867),
    "Equiformer (ICLR 2023)": (1.0967, 0.2121),
    "ViSNet-LSRM (ICLR 2024)": (1.2267, 0.2778),
    "ViSNet (Nat. Commun. 2024)": (2.4355, 0.3717),
    "Allegro (Nat. Commun. 2023)": (3.5130, 0.3820),
    "TorchMD-Net (ICLR 2022)": (2.5298, 0.6519),
    "PaiNN (2021)": (2.4491, 0.6826),
}

SOTA_CHIGNOLIN_LSRM712_MEV: dict[str, tuple[float, float]] = {
    name: (e_kcal * KCAL_PER_MOL_TO_EV * EV_TO_MEV, f_kcal * KCAL_PER_MOL_TO_EV * EV_TO_MEV)
    for name, (e_kcal, f_kcal) in SOTA_CHIGNOLIN_LSRM712_KCAL.items()
}


def chignolin_split_sizes(
    n_total: int = CHIGNOLIN_N_FRAMES, split_protocol: str = "lsrm_712"
) -> tuple[int, int, int]:
    """Returns (n_train, n_val, n_test) for the requested Chignolin benchmark split protocol."""
    if split_protocol == "lsrm_712":
        n_train = round(n_total * 0.7)
        n_val = round(n_total * 0.1)
        n_test = n_total - n_train - n_val
        return n_train, n_val, n_test
    if split_protocol in ("visnet_811", "mace_811"):
        n_train = round(n_total * 0.8)
        n_val = round(n_total * 0.1)
        n_test = n_total - n_train - n_val
        return n_train, n_val, n_test
    raise ValueError(f"Unknown split_protocol={split_protocol!r}; choices: {CHIGNOLIN_SPLIT_PROTOCOLS}")


def chignolin_default_epochs(
    n_train: int = 6680, ref_steps: int = REFERENCE_OPTIMIZER_STEPS
) -> int:
    """Computes epoch count delivering ~190,000 optimizer updates at effective_batch=4."""
    steps_per_epoch = max(n_train // CHIGNOLIN_EFFECTIVE_BATCH, 1)
    return max(round(ref_steps / steps_per_epoch), 100)


def build_chignolin_split(
    n_total: int = CHIGNOLIN_N_FRAMES,
    split_protocol: str = "lsrm_712",
    split_seed: int = 1,
) -> SplitArtifact:
    """Constructs deterministic Chignolin train/val/test split matching frozen benchmark artifacts."""
    n_train, n_val, n_test = chignolin_split_sizes(n_total, split_protocol=split_protocol)
    if split_protocol in ("lsrm_712", "visnet_811"):
        idxs = np.random.default_rng(split_seed).permutation(np.arange(n_total, dtype=np.int64))
        split = SplitArtifact(
            train_idx=tuple(map(int, idxs[:n_train])),
            val_idx=tuple(map(int, idxs[n_train : n_train + n_val])),
            test_idx=tuple(map(int, idxs[n_train + n_val :])),
            seed=split_seed,
            method=f"chignolin-{split_protocol}",
            n_total=n_total,
        )
    elif split_protocol == "mace_811":
        pool_size = n_train + n_val
        order = np.random.default_rng(split_seed).permutation(n_total)
        train_idx, val_idx = mace_train_valid_indices(order[:pool_size], n_val, split_seed)
        split = SplitArtifact(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=tuple(map(int, order[pool_size:])),
            seed=split_seed,
            method="chignolin-mace-811",
            n_total=n_total,
        )
    else:
        raise ValueError(f"Unknown split_protocol={split_protocol!r}; choices: {CHIGNOLIN_SPLIT_PROTOCOLS}")

    assert_no_leakage(split)
    return split


def load_chignolin_official_split(
    data_root: Path = DEFAULT_CHIGNOLIN_DATA_ROOT,
    split_protocol: str = "lsrm_712",
    split_seed: int = 1,
    verify_hashes: bool = True,
    benchmark_splits_dir: Path = DEFAULT_CHIGNOLIN_SPLITS_DIR,
):
    """
    Loads official Chignolin REMD DFT archive (chignolin.npz), verifies SHA-256 & frozen split,
    converts Hartree / (Hartree/Bohr engrads) to eV and physical forces (-dE/dR) in eV/A,
    and fits per-element least-squares reference energies + shared_force scale strictly on train_idx.
    """
    data_root = Path(data_root)
    npz_file = data_root / CHIGNOLIN_FILENAME
    if not npz_file.exists():
        raise FileNotFoundError(f"Missing official Chignolin archive: {npz_file}")

    file_sha = sha256_file(npz_file)
    if verify_hashes and file_sha != CHIGNOLIN_EXPECTED_SHA256:
        raise ValueError(
            f"{npz_file}: SHA-256 mismatch (got {file_sha}, expected {CHIGNOLIN_EXPECTED_SHA256})"
        )

    with np.load(npz_file, allow_pickle=False) as raw:
        n_arr = np.asarray(raw["N"], dtype=np.int64)
        r_concat = np.asarray(raw["R"], dtype=np.float64)
        z_concat = np.asarray(raw["Z"], dtype=np.int64)
        e_hartree = np.asarray(raw["E"], dtype=np.float64).reshape(-1)
        engrad_hb = np.asarray(raw["F"], dtype=np.float64)

    n_total = len(e_hartree)
    if n_total != CHIGNOLIN_N_FRAMES:
        raise ValueError(f"{npz_file}: expected {CHIGNOLIN_N_FRAMES} frames, got {n_total}")
    if not np.all(n_arr == CHIGNOLIN_N_ATOMS):
        raise ValueError(f"{npz_file}: expected all frames to have {CHIGNOLIN_N_ATOMS} atoms")

    coords = r_concat.reshape(n_total, CHIGNOLIN_N_ATOMS, 3)
    z_all = z_concat.reshape(n_total, CHIGNOLIN_N_ATOMS)
    if not np.all(z_all == z_all[0]):
        raise ValueError(f"{npz_file}: atom ordering Z varies across frames")
    nuclear_charges = z_all[0].copy()

    # Convert Hartree -> eV, and negate Gaussian engrads (+dE/dR in Eh/Bohr) -> physical forces (-dE/dR in eV/A)
    energies_ev = e_hartree * HARTREE_TO_EV
    forces_ev = -engrad_hb.reshape(n_total, CHIGNOLIN_N_ATOMS, 3) * HARTREE_PER_BOHR_TO_EV_PER_ANG

    if not (np.isfinite(coords).all() and np.isfinite(energies_ev).all() and np.isfinite(forces_ev).all()):
        raise ValueError(f"{npz_file}: non-finite coordinates, energies, or forces detected")

    split = build_chignolin_split(n_total=n_total, split_protocol=split_protocol, split_seed=split_seed)
    source_hashes = {CHIGNOLIN_FILENAME: file_sha}

    frozen_name = FROZEN_SPLIT_FILENAMES.get((split_protocol, split_seed))
    if frozen_name is not None:
        frozen_path = Path(benchmark_splits_dir) / frozen_name
        if frozen_path.exists():
            frozen = json.loads(frozen_path.read_text())["split"]
            if (
                tuple(frozen["train_idx"]) != split.train_idx
                or tuple(frozen["val_idx"]) != split.val_idx
                or tuple(frozen["test_idx"]) != split.test_idx
            ):
                raise ValueError(f"Generated Chignolin split differs from frozen {frozen_path}")

    # Fit per-element least-squares reference energies and shared_force scale strictly on train_idx
    elements = sorted({int(z) for z in nuclear_charges.tolist()})
    elem_to_col = {z: j for j, z in enumerate(elements)}
    count_mat = np.zeros((len(split.train_idx), len(elements)), dtype=np.float64)
    for z in elements:
        count_mat[:, elem_to_col[z]] = float(np.sum(nuclear_charges == z))

    train_e = energies_ev[list(split.train_idx)]
    coeffs, *_ = np.linalg.lstsq(count_mat, train_e, rcond=None)
    # Every frame has the same composition, so evaluate its reference energy once.
    residual = train_e - np.sum(count_mat[0] * coeffs)
    per_element = {z: float(c) for z, c in zip(elements, coeffs, strict=True)}

    train_f = forces_ev[list(split.train_idx)].reshape(-1)
    force_std = float(train_f.std())
    if force_std < 1e-12:
        force_std = 1.0

    refs = SharedForceReferences(
        per_element=per_element,
        residual_mean=float(residual.mean()),
        residual_std=force_std,
    )
    return coords, nuclear_charges, energies_ev, forces_ev, split, source_hashes, refs


def evaluate_chignolin_test_set(
    model: nn.Module,
    coords: np.ndarray,
    nuclear_charges: np.ndarray,
    energies_ev: np.ndarray,
    forces_ev: np.ndarray,
    split: SplitArtifact,
    refs: SharedForceReferences,
    device: torch.device,
    batch_size: int = 4,
) -> dict[str, dict[str, float | int]]:
    """Evaluates model on the complete Chignolin held-out test set (split.test_idx)."""
    dataset = RMD17Subset(coords, nuclear_charges, energies_ev, forces_ev, split.test_idx, refs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scale_mev = refs.residual_std * EV_TO_MEV

    model.eval()
    total_graphs = 0
    total_components = 0
    energy_abs_sum = 0.0
    energy_sq_sum = 0.0
    force_abs_sum = 0.0
    force_sq_sum = 0.0
    nonfinite_count = 0

    total_batches = len(loader)
    for batch_idx, (_, R, Z, E_std_ref, F_std_ref, _, _) in enumerate(loader):
        R = R.to(device)
        Z = Z.to(device)
        E_std_ref = E_std_ref.to(device)
        F_std_ref = F_std_ref.to(device)

        E_std_pred, F_std_pred = model(R, Z, compute_forces=True, return_standardized=True)

        de_mev = (E_std_pred.detach().double() - E_std_ref.double()) * scale_mev
        df_mev = (F_std_pred.detach().double() - F_std_ref.double()) * scale_mev

        fa_per_graph = df_mev.abs().sum(dim=(-2, -1))
        fs_per_graph = df_mev.square().sum(dim=(-2, -1))
        bad_mask = ~(torch.isfinite(de_mev) & torch.isfinite(fa_per_graph) & torch.isfinite(fs_per_graph))

        n_b = int(R.size(0))
        n_comp_per_graph = F_std_ref.size(1) * 3
        total_graphs += n_b
        total_components += n_b * n_comp_per_graph

        n_bad = int(bad_mask.sum().item())
        nonfinite_count += n_bad

        if n_bad == 0:
            energy_abs_sum += de_mev.abs().sum().item()
            energy_sq_sum += de_mev.square().sum().item()
            force_abs_sum += df_mev.abs().sum().item()
            force_sq_sum += df_mev.square().sum().item()
        else:
            good = ~bad_mask
            energy_abs_sum += de_mev[good].abs().sum().item()
            energy_sq_sum += de_mev[good].square().sum().item()
            force_abs_sum += df_mev[good].abs().sum().item()
            force_sq_sum += df_mev[good].square().sum().item()

        if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == total_batches:
            print(
                f"  [Chignolin Test Eval Progress] {batch_idx + 1}/{total_batches} batches "
                f"({total_graphs}/{len(split.test_idx)} frames)",
                flush=True,
            )

    n_valid_graphs = max(total_graphs - nonfinite_count, 1)
    n_valid_components = max(total_components - nonfinite_count * (F_std_ref.size(1) * 3), 1)

    e_mae_mev = energy_abs_sum / n_valid_graphs
    e_rmse_mev = math.sqrt(energy_sq_sum / n_valid_graphs)
    f_mae_mev = force_abs_sum / n_valid_components
    f_rmse_mev = math.sqrt(force_sq_sum / n_valid_components)

    return {
        "all_held_out": {
            "n_test": total_graphs,
            "n_force_components": total_components,
            "n_nonfinite": nonfinite_count,
            "energy_mae_mev": e_mae_mev,
            "energy_rmse_mev": e_rmse_mev,
            "force_mae_mev_per_ang": f_mae_mev,
            "force_rmse_mev_per_ang": f_rmse_mev,
            "energy_mae_kcal_mol": e_mae_mev * MEV_TO_KCAL_PER_MOL,
            "energy_rmse_kcal_mol": e_rmse_mev * MEV_TO_KCAL_PER_MOL,
            "force_mae_kcal_mol_per_ang": f_mae_mev * MEV_TO_KCAL_PER_MOL,
            "force_rmse_kcal_mol_per_ang": f_rmse_mev * MEV_TO_KCAL_PER_MOL,
        }
    }
