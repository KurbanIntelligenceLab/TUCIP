"""
Self-contained MD22 benchmark protocol for TUCIP (ASGF v5):
  - Official sGDML .npz loading, MD5 array fingerprint verification, and kcal/mol -> eV conversion
  - Published MD22 per-system train+val sample budgets (Chmiela et al., Sci. Adv. 2023)
  - MACE 95/5 inner train/val split (Kovacs et al., JCP 2023 Appendix D, split_seed=123), verified
    by index order against frozen splits/md22/<molecule>/split.json
  - Also supports split_protocol='seeded_permutation' (split_seed=0)
  - Least-squares per-element reference energies & shared_force standardization fit strictly on train_idx
  - Per-system micro-batching and gradient accumulation (effective_batch=4) for 32 GB GPU memory
"""

from __future__ import annotations

import hashlib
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

DEFAULT_MD22_DATA_ROOT = Path(os.environ.get("MD22_DATA_ROOT") or get_data_dir("MD22"))
DEFAULT_MD22_BENCHMARK_SPLITS_DIR = Path(
    os.environ.get("MD22_SPLITS_DIR") or (Path(__file__).resolve().parents[3] / "splits" / "md22")
)

MD22_MOLECULES: tuple[str, ...] = (
    "Ac-Ala3-NHMe",
    "DHA",
    "stachyose",
    "AT-AT",
    "AT-AT-CG-CG",
    "buckyball-catcher",
    "double-walled_nanotube",
)

MD22_FILES: dict[str, str] = {
    "Ac-Ala3-NHMe": "md22_Ac-Ala3-NHMe",
    "DHA": "md22_DHA",
    "stachyose": "md22_stachyose",
    "AT-AT": "md22_AT-AT",
    "AT-AT-CG-CG": "md22_AT-AT-CG-CG",
    "buckyball-catcher": "md22_buckyball-catcher",
    "double-walled_nanotube": "md22_double-walled_nanotube",
}

# Published MD22 train+val sample budgets (Chmiela et al., Sci. Adv. 2023 Table 1)
MD22_N_TRAIN_TOTAL: dict[str, int] = {
    "Ac-Ala3-NHMe": 6000,
    "DHA": 8000,
    "stachyose": 8000,
    "AT-AT": 3000,
    "AT-AT-CG-CG": 2000,
    "buckyball-catcher": 600,
    "double-walled_nanotube": 800,
}

MD22_N_ATOMS: dict[str, int] = {
    "Ac-Ala3-NHMe": 42,
    "DHA": 56,
    "stachyose": 87,
    "AT-AT": 60,
    "AT-AT-CG-CG": 118,
    "buckyball-catcher": 148,
    "double-walled_nanotube": 370,
}

MD22_VAL_FRACTION: float = 0.05

# Per-system micro-batch sizes for ASGF v5 (M = 3 * N_atoms splats) on 32 GB RTX 5090,
# paired with gradient accumulation so effective_batch == 4 across all 7 systems.
MD22_BATCH_SIZE: dict[str, int] = {
    "Ac-Ala3-NHMe": 4,
    "DHA": 4,
    "AT-AT": 4,
    "stachyose": 2,
    "AT-AT-CG-CG": 2,
    "buckyball-catcher": 1,
    "double-walled_nanotube": 1,
}
MD22_EFFECTIVE_BATCH: int = 4

# Enable activation checkpointing across ODE steps automatically for large systems (N >= 118 -> M >= 354 splats)
MD22_CHECKPOINT_ODE: dict[str, bool] = {
    "Ac-Ala3-NHMe": False,
    "DHA": False,
    "AT-AT": False,
    "stachyose": False,
    "AT-AT-CG-CG": True,
    "buckyball-catcher": True,
    "double-walled_nanotube": True,
}

# Equal-optimizer-step reference budget (190,000 steps matches 1,000 epochs of rMD17 at 190 steps/epoch)
REFERENCE_OPTIMIZER_STEPS: int = 190_000

# E3-GRAND seed-0 reference results (MAE in meV and meV/A)
E3GRAND_MD22_SEED0_MAE: dict[str, tuple[float, float]] = {
    "Ac-Ala3-NHMe": (5.58, 5.31),
    "DHA": (6.16, 3.74),
    "stachyose": (13.39, 5.05),
    "AT-AT": (6.70, 4.69),
    "AT-AT-CG-CG": (7.50, 6.04),
    "buckyball-catcher": (10.91, 7.75),
    "double-walled_nanotube": (24.86, 16.09),
}

# Published MACE MD22 reference results (Kovacs et al., JCP 2023, MAE in meV and meV/A)
MACE_MD22_REFERENCE_MAE: dict[str, tuple[float, float]] = {
    "Ac-Ala3-NHMe": (2.69, 3.80),
    "DHA": (5.68, 2.80),
    "stachyose": (5.38, 3.80),
    "AT-AT": (4.73, 4.30),
    "AT-AT-CG-CG": (6.85, 5.00),
    "buckyball-catcher": (20.86, 3.70),
    "double-walled_nanotube": (71.77, 12.00),
}


def md22_split_sizes(molecule: str, n_total: int) -> tuple[int, int, int]:
    """Returns (n_train, n_val, n_test) using published budget split 95/5 and all remaining frames as test."""
    budget = MD22_N_TRAIN_TOTAL[molecule]
    n_val = round(budget * MD22_VAL_FRACTION)
    n_train = budget - n_val
    return n_train, n_val, n_total - budget


def md22_default_epochs(molecule: str, n_total: int, ref_steps: int = REFERENCE_OPTIMIZER_STEPS) -> int:
    """Computes epoch count that delivers ~ref_steps optimizer updates at effective_batch=4."""
    n_train, _, _ = md22_split_sizes(molecule, n_total)
    steps_per_epoch = max(n_train // MD22_EFFECTIVE_BATCH, 1)
    return max(round(ref_steps / steps_per_epoch), 100)


def build_md22_split(
    n_total: int,
    sizes: tuple[int, int, int],
    split_seed: int = 123,
    split_protocol: str = "md22_mace",
) -> SplitArtifact:
    """
    Constructs deterministic MD22 train/val/test split:
      - 'md22_mace' (default, split_seed=123): Reconstructs outer pool from default_rng(split_seed).permutation(n_total),
        applies MACE v0.3.4 95/5 inner shuffle, and assigns all remaining frames to test.
      - 'seeded_permutation' (split_seed=0): Draws test_idx first, then train_idx, then val_idx from
        default_rng(split_seed).permutation(n_total).
    """
    n_train, n_val, n_test = sizes
    if n_train + n_val + n_test != n_total:
        raise ValueError(f"MD22 split sizes {sizes} do not sum to n_total={n_total}")

    if split_protocol == "md22_mace":
        pool_size = n_train + n_val
        order = np.random.default_rng(split_seed).permutation(n_total)
        train_idx, val_idx = mace_train_valid_indices(order[:pool_size], n_val, split_seed)
        split = SplitArtifact(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=tuple(map(int, order[pool_size:])),
            seed=split_seed,
            method="md22-random-pool+mace-inner-reconstruction",
            n_total=n_total,
        )
    elif split_protocol == "seeded_permutation":
        perm = np.random.default_rng(split_seed).permutation(n_total)
        test_idx = perm[:n_test]
        train_idx = perm[n_test : n_test + n_train]
        val_idx = perm[n_test + n_train : n_test + n_train + n_val]
        split = SplitArtifact(
            train_idx=tuple(map(int, train_idx)),
            val_idx=tuple(map(int, val_idx)),
            test_idx=tuple(map(int, test_idx)),
            seed=split_seed,
            method="seeded-permutation",
            n_total=n_total,
        )
    else:
        raise ValueError(f"Unknown split_protocol={split_protocol!r}; choices: 'md22_mace', 'seeded_permutation'")

    assert_no_leakage(split)
    return split


def _check_frozen_split(split: SplitArtifact, path: Path) -> None:
    """Compare ordered indices to the packaged split or an older benchmark export."""
    if path.exists():
        doc = json.loads(path.read_text())
        frozen = doc["split"] if "split" in doc else doc["artifacts"]["split.json"]
        for key in ("train_idx", "val_idx", "test_idx"):
            if tuple(frozen[key]) != getattr(split, key):
                raise ValueError(f"Generated MD22 {key} differs from frozen {path}")


def load_md22_official_split(
    data_root: Path = DEFAULT_MD22_DATA_ROOT,
    molecule: str = "Ac-Ala3-NHMe",
    split_seed: int = 123,
    split_protocol: str = "md22_mace",
    verify_hashes: bool = True,
    benchmark_splits_dir: Path = DEFAULT_MD22_BENCHMARK_SPLITS_DIR,
):
    """
    Loads official MD22 .npz trajectory, verifies sGDML MD5 array fingerprints & frozen benchmark split,
    and fits per-element least-squares reference energies + shared_force scale on train_idx.
    """
    if molecule not in MD22_MOLECULES:
        raise ValueError(f"Unknown MD22 molecule {molecule!r}; choices: {MD22_MOLECULES}")

    data_root = Path(data_root)
    npz_file = data_root / molecule / f"{MD22_FILES[molecule]}.npz"
    if not npz_file.exists():
        raise FileNotFoundError(f"Missing official MD22 file: {npz_file}")

    with np.load(npz_file, allow_pickle=False) as raw:
        arrays = {k: raw[k] for k in ("z", "R", "E", "F")}
        e_unit = str(raw["e_unit"].item()) if "e_unit" in raw else "kcal/mol"
        r_unit = str(raw["r_unit"].item()) if "r_unit" in raw else "Ang"
        fingerprint = raw["md5"].item() if "md5" in raw else None

    if e_unit != "kcal/mol" or not r_unit.startswith("Ang"):
        raise ValueError(f"{npz_file}: unexpected units e={e_unit!r}, r={r_unit!r}")

    if verify_hashes and fingerprint is not None:
        expected_md5 = fingerprint.decode() if isinstance(fingerprint, bytes) else str(fingerprint)
        digests = b"".join(hashlib.md5(arrays[k].ravel()).digest() for k in ("z", "R", "E", "F"))
        if hashlib.md5(digests).hexdigest() != expected_md5:
            raise ValueError(f"{npz_file}: sGDML array MD5 fingerprint mismatch")

    nuclear_charges = np.asarray(arrays["z"], dtype=np.int64).reshape(-1)
    coords = np.asarray(arrays["R"], dtype=np.float64)
    energies_ev = np.asarray(arrays["E"], dtype=np.float64).reshape(-1) * KCAL_PER_MOL_TO_EV
    forces_ev = np.asarray(arrays["F"], dtype=np.float64) * KCAL_PER_MOL_TO_EV

    n_total = len(coords)
    if coords.shape != (n_total, MD22_N_ATOMS[molecule], 3) or forces_ev.shape != coords.shape:
        raise ValueError(f"{npz_file}: unexpected shape {coords.shape} for {molecule}")

    sizes = md22_split_sizes(molecule, n_total)
    split = build_md22_split(n_total, sizes, split_seed=split_seed, split_protocol=split_protocol)

    source_hashes = {f"{molecule}/{npz_file.name}": sha256_file(npz_file)}

    if split_protocol == "md22_mace" and split_seed == 123:
        _check_frozen_split(split, Path(benchmark_splits_dir) / molecule / "split.json")

    # Fit per-element least-squares reference energies and shared_force scale on train_idx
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


def evaluate_md22_test_set(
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
    """Evaluates model on the complete MD22 held-out test set (split.test_idx)."""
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

        if (batch_idx + 1) % 500 == 0 or (batch_idx + 1) == total_batches:
            print(
                f"  [MD22 Test Eval Progress] {batch_idx + 1}/{total_batches} batches "
                f"({total_graphs}/{len(split.test_idx)} frames)",
                flush=True,
            )

    n_valid_graphs = max(total_graphs - nonfinite_count, 1)
    n_valid_components = max(total_components - nonfinite_count * (F_std_ref.size(1) * 3), 1)

    return {
        "all_held_out": {
            "n_test": total_graphs,
            "n_force_components": total_components,
            "n_nonfinite": nonfinite_count,
            "energy_mae_mev": energy_abs_sum / n_valid_graphs,
            "energy_rmse_mev": math.sqrt(energy_sq_sum / n_valid_graphs),
            "force_mae_mev_per_ang": force_abs_sum / n_valid_components,
            "force_rmse_mev_per_ang": math.sqrt(force_sq_sum / n_valid_components),
        }
    }
