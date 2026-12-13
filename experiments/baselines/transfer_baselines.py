#!/usr/bin/env python3
"""
evaluate_transfer_baselines.py: Inference-only evaluation of pretrained baseline MLIP
checkpoints (starting with official MACE-OFF23(L)) on the exact geometries, reference
energies, and scoring logic used by TUCI's 32-epoch SPICE checkpoint:

  1. S66x8 radial dissociation curves (528 geometries: 66 complexes x 8 separations)
     - Paired against both original BEGDB CCSD(T)/CBS CP references (matching TUCI's
       0.2134 kcal/mol BEGDB S66x8 RMSE and published MACE-OFF23(L) 0.357 kcal/mol)
       and DESS66x8 cbs_CCSD(T)_all references (matching evaluate_spice_s66.py).
     - Reports overall MAE/RMSE, per-complex errors, separation-factor breakdowns,
       and the 19 geometries beyond the 5.5 A TUCI cutoff.
  2. S66a8 angular orientation curves (528 geometries: 66 complexes x 8 orientations)
     - Reports complex-centered MAE/RMSE, pairwise ordering accuracy (existing tie
       rule, 1,785 unequal pairs), minimum-energy orientation accuracy (all 66 and
       strict unique-min 55), and per-complex errors.
  3. 3B-69 crystal trimer non-additive three-body energies (69 trimers, 23 crystals)
     - Computes Delta E_3B = E_ABC - E_AB - E_AC - E_BC + E_A + E_B + E_C in float64,
       saving every constituent energy and reporting MAE/RMSE with 23-crystal
       cluster-bootstrap 95% confidence intervals.

Saves plot-ready `predictions.json` and `summary.json` under
`outputs/transfer_baselines/<model>/` and independently recomputes all metrics from
the saved files before returning.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from spice_3b69_s66a8 import (
    analyze_s66a8_orientation_and_begdb_s66x8,
    cluster_bootstrap_ci,
    evaluate_3b69_with_predictor,
    parse_3b69_dataset,
    score_s66a8_orientations,
)
from spice_s66 import (
    EV_TO_KCAL_PER_MOL,
    evaluate_interaction_records_with_predictor,
    load_begdb_s66x8_refs,
    load_s66a8_angular,
    load_s66x8_radial,
    parse_xyz_bytes,
    sha256_path,
    verify_zero_predictor,
)
from tucip.common import get_output_dir
from tucip.data.spice import SYMBOL_TO_Z

REPO_ROOT = Path(__file__).resolve().parents[2]
AUSTIN_TZ = ZoneInfo("America/Chicago")

DEFAULT_RADIAL_ZIP = get_output_dir() / "s66_eval" / "raw_data" / "DESS66x8.zip"
DEFAULT_ANGULAR_ZIP = get_output_dir() / "s66_eval" / "raw_data" / "ct200523a_si_003.zip"
DEFAULT_BEGDB_ZIP = get_output_dir() / "s66_eval" / "raw_data" / "begdb_S66x8.zip"
DEFAULT_3B69_DIR = get_output_dir() / "3b69_eval" / "raw_data"
DEFAULT_TUCI_S66_JSON = REPO_ROOT / "results" / "transfer" / "spice_tuci_s66x8_s66a8_ep32.json"
DEFAULT_TUCI_3B69_JSON = REPO_ROOT / "results" / "transfer" / "spice_tuci_3b69_s66a8_summary.json"
DEFAULT_OUT_ROOT = get_output_dir() / "transfer_baselines"

REFERENCE_PROVENANCE = {
    "s66x8_primary_begdb": {
        "name": "BEGDB S66x8 CCSD(T)/CBS CP (method_id=9815)",
        "citation": "Rezac, Riley & Hobza, J. Chem. Theory Comput. 2011, 7(8), 2427-2438 (DOI: 10.1021/ct2002946)",
        "archive_file": "begdb_S66x8.zip::reference.txt",
        "matched_target": "TUCI ep32 0.2134 kcal/mol BEGDB S66x8 RMSE; published MACE-OFF23(L) 0.357 kcal/mol (FeNNix-Bio1 preprint Table III)",
        "geometries_source": "DESS66x8.zip::DESS66x8.csv (identical unrelaxed dimer/monomer coordinates used by TUCI ep32)",
    },
    "s66x8_secondary_dess66x8": {
        "name": "DESS66x8 cbs_CCSD(T)_all",
        "citation": "Donchev et al., Sci. Data 2021, 8, 55 (DOI: 10.1038/s41597-021-00833-x)",
        "archive_file": "DESS66x8.zip::DESS66x8.csv (column: cbs_CCSD(T)_all)",
        "matched_target": "evaluate_spice_s66.py saved TUCI ep32 radial evaluation (0.210325 kcal/mol RMSE, 0.148969 kcal/mol MAE)",
    },
    "s66x8_sensitivity_brauer2016": {
        "name": "Revised S66x8 CCSD(T)/CBS (Brauer et al. 2016)",
        "citation": "Brauer et al., Phys. Chem. Chem. Phys. 2016, 18, 20905-20925 (DOI: 10.1039/C6CP00688D)",
        "archive_file": "DESS66x8.zip::DESS66x8.csv (column: reference)",
    },
    "s66a8_angular": {
        "name": "S66a8 CCSD(T)/CBS",
        "citation": "Rezac, Riley & Hobza, J. Chem. Theory Comput. 2011, 7(11), 3466-3470 (DOI: 10.1021/ct200523a)",
        "archive_file": "ct200523a_si_003.zip::reference.txt (dimers/, monomers_A/, monomers_B/)",
        "matched_target": "evaluate_spice_s66.py & evaluate_spice_3b69_s66a8.py TUCI ep32 angular evaluation",
    },
    "three_body_3b69": {
        "name": "3B-69 CCSD(T)/CBS three-body interaction energies",
        "citation": "Rezac, Huang, Hobza & Beran, J. Chem. Theory Comput. 2015, 11(7), 3065-3079 (DOI: 10.1021/acs.jctc.5b00281)",
        "archive_file": "outputs/3b69_eval/raw_data/3b69_dataset.yaml + 3b69_geoms.yaml + geoms/*.xyz",
        "matched_target": "evaluate_spice_3b69_s66a8.py TUCI ep32 three-body evaluation",
    },
}

PUBLISHED_REFERENCE_SCORES = {
    "note": "Published numbers from external literature; kept strictly separate from locally measured scores.",
    "mace_off23_l_begdb_s66x8_rmse_kcal_mol": {
        "value": 0.357,
        "source": "Ple et al., FeNNix-Bio1 preprint (arXiv:2504.07948), Table III (BEGDB S66x8 CCSD(T)/CBS)",
    },
    "fennix_bio1_m_preprint_begdb_s66x8_rmse_kcal_mol": {
        "value": 0.292,
        "source": "Ple et al., FeNNix-Bio1 preprint (arXiv:2504.07948), Table III (BEGDB S66x8 CCSD(T)/CBS)",
    },
}


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


class MaceLesOffAdapter:
    """
    Official MACELES-OFF inference adapter built on `mace.calculators.MACECalculator`
    and `ChengUCB/les_fit` (`MACELES-OFF_small_converted.model`, Kim et al., JCTC 2025 /
    arXiv:2507.14302) paired with `ChengUCB/les` (`Ewald(dl=2.0, sigma=1.0)`).

    Uses float64 evaluation for exact atomic reference E0(Z) cancellation during dimer
    and trimer interaction-energy subtractions, with single-structure ASE parity checks.
    """

    DEFAULT_SOURCE_URL = (
        "https://raw.githubusercontent.com/ChengUCB/les_fit/main/MACELES-OFF/MACELES-OFF_small_converted.model"
    )

    def __init__(self, ckpt_path: Path, device: str = "cuda", inference_dtype: str = "float64"):
        import ase
        import e3nn
        import les
        import mace
        from mace import data as mace_data
        from mace.calculators import MACECalculator
        from mace.tools import torch_geometric, utils as mace_utils

        if inference_dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported inference_dtype: {inference_dtype}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Expected MACELES-OFF checkpoint at {ckpt_path}")

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch_dtype = torch.float64 if inference_dtype == "float64" else torch.float32
        self.inference_dtype = inference_dtype
        torch.set_default_dtype(self.torch_dtype)

        self.device_str = device
        self.device = torch.device(device)
        self._mace_data = mace_data
        self._torch_geometric = torch_geometric

        raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        native_dtypes = sorted({str(p.dtype) for p in raw_ckpt.parameters()})
        del raw_ckpt

        self.calc = MACECalculator(model_paths=str(ckpt_path), default_dtype=inference_dtype, device=device)
        self.model = self.calc.models[0].to(self.device).eval()
        self.r_max = float(self.model.r_max.item())
        self.atomic_numbers = [int(z) for z in self.model.atomic_numbers.detach().cpu().tolist()]
        self.z_table = mace_utils.AtomicNumberTable(self.atomic_numbers)

        n_allocated = int(sum(p.numel() for p in self.model.parameters()))
        n_requires_grad_loaded = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        param_dtypes = sorted({str(p.dtype) for p in self.model.parameters()})

        self.provenance = {
            "model_key": "maceles_off",
            "model_name": "MACELES-OFF",
            "model_version": (
                "MACELES-OFF_small_converted (MACELES: 2 interaction layers, 192 ch, L=1, r_max=4.5 A + "
                "LES Ewald sigma=1.0 A, dl=2.0 A; real-space erf(r/(sqrt(2)*sigma))/r on non-periodic molecules)"
            ),
            "model_class": f"{type(self.model).__module__}.{type(self.model).__name__}",
            "checkpoint_source_url": self.DEFAULT_SOURCE_URL,
            "checkpoint_local_path": str(ckpt_path),
            "checkpoint_file_size_bytes": int(ckpt_path.stat().st_size),
            "checkpoint_sha256": sha256_path(ckpt_path),
            "checkpoint_git_blob_sha1": git_blob_sha1(ckpt_path),
            "official_interface": "mace.calculators.MACECalculator(model_paths=..., default_dtype=..., device=...)",
            "training_dataset": (
                "SPICE-MACE-OFF v1 (Kim et al., J. Chem. Theory Comput. 2025 / arXiv:2507.14302: "
                "same MACE-OFF23 neutral 10-element split, wB97M-D3(BJ)/def2-TZVPPD)"
            ),
            "supported_elements_z": self.atomic_numbers,
            "cutoff_r_max_ang": self.r_max,
            "num_interactions": int(self.model.num_interactions.item()),
            "atomic_energies_ev": {
                str(z): float(e)
                for z, e in zip(
                    self.atomic_numbers,
                    self.model.atomic_energies_fn.atomic_energies.detach().cpu().reshape(-1).tolist(),
                )
            },
            "scale_shift": str(getattr(self.model, "scale_shift", None)),
            "les_ewald": repr(getattr(self.model.les, "ewald", None)),
            "n_parameters_allocated": n_allocated,
            "n_parameters_active_in_energy_forward": n_allocated,
            "n_parameters_requires_grad_in_inference_loader": n_requires_grad_loaded,
            "checkpoint_native_dtype": native_dtypes[0] if len(native_dtypes) == 1 else ",".join(native_dtypes),
            "inference_precision": inference_dtype,
            "model_parameter_dtypes": param_dtypes,
            "energy_subtraction_precision": "float64",
            "allow_tf32": False,
            "energy_units": "eV (converted to kcal/mol via exact CODATA EV_TO_KCAL_PER_MOL=23.06054783061903)",
            "normalization_and_atomic_refs": (
                "Handled natively inside MACELES (E_total = E0(Z) + scale * E_inter + shift + E_les)"
            ),
        }

        self.package_versions = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu",
            "mace_torch": mace.__version__,
            "les": getattr(les, "__version__", "git-ChengUCB/les"),
            "e3nn": e3nn.__version__,
            "ase": ase.__version__,
            "numpy": np.__version__,
        }

    def predict_single_ase_ev_f64(
        self, geoms: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, list[int]]:
        from ase import Atoms

        energies = np.full(len(geoms), np.nan, dtype=np.float64)
        failed: list[int] = []
        for idx, (coords, z_arr) in enumerate(geoms):
            at = Atoms(numbers=np.asarray(z_arr, dtype=np.int64), positions=np.asarray(coords, dtype=np.float64))
            at.calc = self.calc
            val = float(at.get_potential_energy())
            if math.isfinite(val):
                energies[idx] = val
            else:
                failed.append(idx)
        return energies, failed

    @torch.no_grad()
    def predict_batched_ev_f64(
        self, geoms: list[tuple[np.ndarray, np.ndarray]], batch_graphs: int = 32
    ) -> tuple[np.ndarray, list[int]]:
        from ase import Atoms

        torch.set_default_dtype(self.torch_dtype)
        atomic_datas = []
        for coords, z_arr in geoms:
            at = Atoms(numbers=np.asarray(z_arr, dtype=np.int64), positions=np.asarray(coords, dtype=np.float64))
            cfg = self._mace_data.config_from_atoms(at)
            atomic_datas.append(self._mace_data.AtomicData.from_config(cfg, z_table=self.z_table, cutoff=self.r_max))

        loader = self._torch_geometric.dataloader.DataLoader(
            dataset=atomic_datas,
            batch_size=int(batch_graphs),
            shuffle=False,
            drop_last=False,
        )

        energies = np.full(len(geoms), np.nan, dtype=np.float64)
        failed: list[int] = []
        offset = 0
        for batch in loader:
            batch = batch.to(self.device)
            bdict = {
                k: (v.to(self.torch_dtype) if torch.is_tensor(v) and torch.is_floating_point(v) else v)
                for k, v in batch.to_dict().items()
            }
            out = self.model(bdict, compute_force=False, training=False)
            e_np = out["energy"].detach().cpu().to(torch.float64).numpy()
            bsz = len(e_np)
            for j in range(bsz):
                val = float(e_np[j])
                if math.isfinite(val):
                    energies[offset + j] = val
                else:
                    failed.append(offset + j)
            offset += bsz
        if offset != len(geoms):
            raise AssertionError(f"Batched prediction count mismatch: {offset} != {len(geoms)}")
        return energies, failed


class MaceOff23LargeAdapter:
    """
    Official MACE-OFF23(L) inference adapter built on `mace.calculators.mace_off`.

    Uses MACE's native float64 checkpoint weights and official `config_from_atoms` +
    `AtomicData.from_config` graph construction. Provides both batched GPU/CPU forward
    evaluation and single-structure ASE `MACECalculator.get_potential_energy()` for
    cross-checking parity.
    """

    def __init__(self, device: str = "cuda", inference_dtype: str = "float64"):
        import ase
        import e3nn
        import mace
        from mace import data as mace_data
        from mace.calculators import foundations_models, mace_off
        from mace.tools import torch_geometric, utils as mace_utils

        if inference_dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported inference_dtype: {inference_dtype}")

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch_dtype = torch.float64 if inference_dtype == "float64" else torch.float32
        self.inference_dtype = inference_dtype
        torch.set_default_dtype(self.torch_dtype)

        self.device_str = device
        self.device = torch.device(device)
        self._mace_data = mace_data
        self._torch_geometric = torch_geometric

        self.calc = mace_off(model="large", default_dtype=inference_dtype, device=device)
        self.model = self.calc.models[0].to(self.device).eval()
        self.r_max = float(self.model.r_max.item())
        self.atomic_numbers = [int(z) for z in self.model.atomic_numbers.detach().cpu().tolist()]
        self.z_table = mace_utils.AtomicNumberTable(self.atomic_numbers)

        url = foundations_models.mace_off_urls["large"]
        cache_dir = Path(foundations_models.get_cache_dir())
        ckpt_path = cache_dir / Path(url).name
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Expected cached MACE-OFF23(L) checkpoint at {ckpt_path}")

        n_allocated = int(sum(p.numel() for p in self.model.parameters()))
        n_requires_grad_loaded = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        param_dtypes = sorted({str(p.dtype) for p in self.model.parameters()})

        self.provenance = {
            "model_key": "mace_off23_l",
            "model_name": "MACE-OFF23(L)",
            "model_version": "MACE-OFF23_large (ScaleShiftMACE, 2 interaction layers, r_max=5.0 A)",
            "model_class": f"{type(self.model).__module__}.{type(self.model).__name__}",
            "checkpoint_source_url": url,
            "checkpoint_local_path": str(ckpt_path),
            "checkpoint_file_size_bytes": int(ckpt_path.stat().st_size),
            "checkpoint_sha256": sha256_path(ckpt_path),
            "checkpoint_git_blob_sha1": git_blob_sha1(ckpt_path),
            "official_interface": "mace.calculators.mace_off(model='large', default_dtype=..., device=...)",
            "training_dataset": "SPICE-MACE-OFF (Kovacs et al., JACS 2025 / arXiv:2312.15211: SPICE v1 + QMugs + water clusters, wB97M-D3(BJ)/def2-TZVPPD, 10 elements)",
            "supported_elements_z": self.atomic_numbers,
            "cutoff_r_max_ang": self.r_max,
            "num_interactions": int(self.model.num_interactions.item()),
            "atomic_energies_ev": {
                str(z): float(e)
                for z, e in zip(self.atomic_numbers, self.model.atomic_energies_fn.atomic_energies.detach().cpu().tolist())
            },
            "scale_shift": str(getattr(self.model, "scale_shift", None)),
            "n_parameters_allocated": n_allocated,
            "n_parameters_active_in_energy_forward": n_allocated,
            "n_parameters_requires_grad_in_inference_loader": n_requires_grad_loaded,
            "checkpoint_native_dtype": "float64",
            "inference_precision": inference_dtype,
            "model_parameter_dtypes": param_dtypes,
            "energy_subtraction_precision": "float64",
            "allow_tf32": False,
            "energy_units": "eV (converted to kcal/mol via exact CODATA EV_TO_KCAL_PER_MOL=23.06054783061903)",
            "normalization_and_atomic_refs": "Handled natively inside ScaleShiftMACE (E_total = E0(Z) + scale * E_inter + shift)",
        }

        self.package_versions = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu",
            "mace_torch": mace.__version__,
            "e3nn": e3nn.__version__,
            "ase": ase.__version__,
            "numpy": np.__version__,
        }

    def predict_single_ase_ev_f64(
        self, geoms: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, list[int]]:
        """Official single-structure ASE MACECalculator energy evaluation in float64 eV."""
        from ase import Atoms

        energies = np.full(len(geoms), np.nan, dtype=np.float64)
        failed: list[int] = []
        for idx, (coords, z_arr) in enumerate(geoms):
            at = Atoms(numbers=np.asarray(z_arr, dtype=np.int64), positions=np.asarray(coords, dtype=np.float64))
            at.calc = self.calc
            val = float(at.get_potential_energy())
            if math.isfinite(val):
                energies[idx] = val
            else:
                failed.append(idx)
        return energies, failed

    @torch.no_grad()
    def predict_batched_ev_f64(
        self, geoms: list[tuple[np.ndarray, np.ndarray]], batch_graphs: int = 32
    ) -> tuple[np.ndarray, list[int]]:
        """Batched inference using MACE's official AtomicData + DataLoader pipeline."""
        from ase import Atoms

        torch.set_default_dtype(self.torch_dtype)
        atomic_datas = []
        for coords, z_arr in geoms:
            at = Atoms(numbers=np.asarray(z_arr, dtype=np.int64), positions=np.asarray(coords, dtype=np.float64))
            cfg = self._mace_data.config_from_atoms(at)
            atomic_datas.append(self._mace_data.AtomicData.from_config(cfg, z_table=self.z_table, cutoff=self.r_max))

        loader = self._torch_geometric.dataloader.DataLoader(
            dataset=atomic_datas,
            batch_size=int(batch_graphs),
            shuffle=False,
            drop_last=False,
        )

        energies = np.full(len(geoms), np.nan, dtype=np.float64)
        failed: list[int] = []
        offset = 0
        for batch in loader:
            batch = batch.to(self.device)
            bdict = {
                k: (v.to(self.torch_dtype) if torch.is_tensor(v) and torch.is_floating_point(v) else v)
                for k, v in batch.to_dict().items()
            }
            out = self.model(bdict, compute_force=False, training=False)
            e_np = out["energy"].detach().cpu().to(torch.float64).numpy()
            bsz = len(e_np)
            for j in range(bsz):
                val = float(e_np[j])
                if math.isfinite(val):
                    energies[offset + j] = val
                else:
                    failed.append(offset + j)
            offset += bsz
        if offset != len(geoms):
            raise AssertionError(f"Batched prediction count mismatch: {offset} != {len(geoms)}")
        return energies, failed


def reproduce_tuci_ep32_reference_metrics(
    tuci_s66_json: Path,
    tuci_3b69_json: Path,
    begdb_zip: Path,
) -> dict:
    """
    Reproduces TUCI ep32's BEGDB S66x8 RMSE (0.2134 kcal/mol), DESS66x8 metrics,
    S66a8 angular metrics, and 3B-69 metrics directly from saved evaluation JSONs
    without rerunning any TUCI checkpoint.
    """
    s66_doc = json.loads(tuci_s66_json.read_text())
    tb_doc = json.loads(tuci_3b69_json.read_text())
    ep32_s66_rescore = analyze_s66a8_orientation_and_begdb_s66x8(tuci_s66_json, begdb_zip)

    reproduced_begdb_rmse = float(ep32_s66_rescore["begdb_s66x8_528_rmse_kcal_mol"])
    if abs(reproduced_begdb_rmse - 0.2134) > 5e-5:
        raise AssertionError(
            f"Failed to reproduce TUCI ep32 BEGDB S66x8 RMSE=0.2134 kcal/mol: got {reproduced_begdb_rmse:.6f}"
        )

    begdb_refs, _ = load_begdb_s66x8_refs(begdb_zip)
    rad_rows = s66_doc["s66x8_radial_per_geometry"]
    if len(rad_rows) != 528:
        raise AssertionError(f"Expected 528 TUCI ep32 S66x8 rows, got {len(rad_rows)}")

    preds_rad = np.array([float(r["pred_interaction_kcal_mol"]) for r in rad_rows], dtype=np.float64)
    refs_begdb = np.array(
        [begdb_refs[(int(r["complex_idx"]), f"{float(r['separation_factor']):.2f}")] for r in rad_rows],
        dtype=np.float64,
    )
    refs_dess = np.array([float(r["ref_interaction_kcal_mol"]) for r in rad_rows], dtype=np.float64)
    beyond_mask = np.array([bool(r["beyond_5p5_ang"]) for r in rad_rows], dtype=bool)
    err_begdb = preds_rad - refs_begdb
    err_dess = preds_rad - refs_dess

    tb_ep32 = tb_doc["three_body_3b69"]["ep32"]

    return {
        "tuci_ep32_s66_source": str(tuci_s66_json),
        "tuci_ep32_3b69_source": str(tuci_3b69_json),
        "tuci_ep32_checkpoint_sha256": s66_doc["checkpoint_identity"]["sha256"],
        "reproduced_begdb_s66x8_rmse_kcal_mol": float(np.sqrt(np.mean(err_begdb**2))),
        "reproduced_begdb_s66x8_rmse_4dec": round(float(np.sqrt(np.mean(err_begdb**2))), 4),
        "expected_begdb_s66x8_rmse_4dec": 0.2134,
        "exact_0p2134_match": abs(round(float(np.sqrt(np.mean(err_begdb**2))), 4) - 0.2134) < 1e-12,
        "s66x8_begdb": {
            "mae_kcal_mol": float(np.mean(np.abs(err_begdb))),
            "rmse_kcal_mol": float(np.sqrt(np.mean(err_begdb**2))),
            "signed_mean_error_kcal_mol": float(np.mean(err_begdb)),
            "beyond_5p5_ang_19_mae_kcal_mol": float(np.mean(np.abs(err_begdb[beyond_mask]))),
            "beyond_5p5_ang_19_rmse_kcal_mol": float(np.sqrt(np.mean(err_begdb[beyond_mask] ** 2))),
        },
        "s66x8_dess66x8": {
            "mae_kcal_mol": float(np.mean(np.abs(err_dess))),
            "rmse_kcal_mol": float(np.sqrt(np.mean(err_dess**2))),
            "signed_mean_error_kcal_mol": float(np.mean(err_dess)),
            "beyond_5p5_ang_19_mae_kcal_mol": float(np.mean(np.abs(err_dess[beyond_mask]))),
            "beyond_5p5_ang_19_rmse_kcal_mol": float(np.sqrt(np.mean(err_dess[beyond_mask] ** 2))),
        },
        "s66a8": {
            "centered_mae_kcal_mol": float(s66_doc["summary_metrics_kcal_mol"]["s66a8_angular_centered_528_mae"]),
            "centered_rmse_kcal_mol": float(s66_doc["summary_metrics_kcal_mol"]["s66a8_angular_centered_528_rmse"]),
            "uncentered_mae_kcal_mol": float(s66_doc["summary_metrics_kcal_mol"]["s66a8_angular_uncentered_528_mae"]),
            "uncentered_rmse_kcal_mol": float(s66_doc["summary_metrics_kcal_mol"]["s66a8_angular_uncentered_528_rmse"]),
            "min_orientation_hits_all66": ep32_s66_rescore["s66a8_min_orientation_hits_all66"],
            "min_orientation_rate_all66": float(ep32_s66_rescore["s66a8_min_orientation_rate_all66"]),
            "min_orientation_hits_unique55": ep32_s66_rescore["s66a8_min_orientation_hits_unique55"],
            "pairwise_ordering_hits": ep32_s66_rescore["s66a8_pairwise_ordering_hits"],
            "pairwise_ordering_accuracy": float(ep32_s66_rescore["s66a8_pairwise_ordering_accuracy"]),
            "pairwise_gap_mae_kcal_mol": float(ep32_s66_rescore["s66a8_pairwise_gap_mae_kcal_mol"]),
        },
        "three_body_3b69": {
            "mae_kcal_mol": float(tb_ep32["tuci_3body_kcal_mol"]["mae"]),
            "mae_ci95_kcal_mol": [float(x) for x in tb_ep32["tuci_3body_kcal_mol"]["mae_ci95"]],
            "rmse_kcal_mol": float(tb_ep32["tuci_3body_kcal_mol"]["rmse"]),
            "rmse_ci95_kcal_mol": [float(x) for x in tb_ep32["tuci_3body_kcal_mol"]["rmse_ci95"]],
            "pearson_r": float(tb_ep32["pearson_r"]),
            "sign_accuracy_all_69": float(tb_ep32["sign_accuracy_all_69"]),
            "sign_accuracy_abs_ref_ge_0p05": tb_ep32["sign_accuracy_abs_ref_ge_0p05"],
        },
    }


def score_s66x8_against_reference(
    records: list[dict],
    pred_kcal: np.ndarray,
    ref_kcal: np.ndarray,
) -> dict:
    err = pred_kcal - ref_kcal
    abs_err = np.abs(err)
    beyond_mask = np.asarray([bool(r["beyond_5p5_ang"]) for r in records], dtype=bool)
    if int(beyond_mask.sum()) != 19:
        raise AssertionError(f"Expected 19 beyond-5.5A geometries, got {int(beyond_mask.sum())}")

    factors_sorted = sorted({float(r["separation_factor"]) for r in records})
    by_factor = {}
    for fac in factors_sorted:
        fmask = np.asarray([abs(float(r["separation_factor"]) - fac) < 1e-6 for r in records], dtype=bool)
        by_factor[f"{fac:.2f}"] = {
            "n_geometries": int(fmask.sum()),
            "mae_kcal_mol": float(np.mean(abs_err[fmask])),
            "rmse_kcal_mol": float(np.sqrt(np.mean(err[fmask] ** 2))),
            "signed_mean_error_kcal_mol": float(np.mean(err[fmask])),
        }

    by_complex: dict[int, list[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_complex[int(r["complex_idx"])].append(idx)
    per_complex = []
    for cid in sorted(by_complex.keys()):
        idxs = np.asarray(by_complex[cid], dtype=np.int64)
        c_err = err[idxs]
        c_abs = abs_err[idxs]
        r0 = records[int(idxs[0])]
        per_complex.append(
            {
                "complex_idx": cid,
                "complex_code": r0["complex_code"],
                "system_name": r0["system_name"],
                "n_geometries": int(len(idxs)),
                "mae_kcal_mol": float(np.mean(c_abs)),
                "rmse_kcal_mol": float(np.sqrt(np.mean(c_err**2))),
                "signed_mean_error_kcal_mol": float(np.mean(c_err)),
                "max_abs_error_kcal_mol": float(np.max(c_abs)),
            }
        )

    return {
        "n_geometries": len(records),
        "n_complexes": len(by_complex),
        "overall_mae_kcal_mol": float(np.mean(abs_err)),
        "overall_rmse_kcal_mol": float(np.sqrt(np.mean(err**2))),
        "overall_signed_mean_error_kcal_mol": float(np.mean(err)),
        "beyond_5p5_ang_19": {
            "n_geometries": int(beyond_mask.sum()),
            "separation_factors": sorted({float(r["separation_factor"]) for r in records if r["beyond_5p5_ang"]}),
            "mae_kcal_mol": float(np.mean(abs_err[beyond_mask])),
            "rmse_kcal_mol": float(np.sqrt(np.mean(err[beyond_mask] ** 2))),
            "signed_mean_error_kcal_mol": float(np.mean(err[beyond_mask])),
            "zero_predictor_mae_kcal_mol": float(np.mean(np.abs(ref_kcal[beyond_mask]))),
            "zero_predictor_rmse_kcal_mol": float(np.sqrt(np.mean(ref_kcal[beyond_mask] ** 2))),
        },
        "zero_predictor_overall_mae_kcal_mol": float(np.mean(np.abs(ref_kcal))),
        "zero_predictor_overall_rmse_kcal_mol": float(np.sqrt(np.mean(ref_kcal**2))),
        "by_separation_factor": by_factor,
        "per_complex": per_complex,
    }


def spot_check_begdb_xyz_equivalence(
    adapter: MaceOff23LargeAdapter,
    radial_records: list[dict],
    rad_pred_kcal: np.ndarray,
    begdb_zip: Path,
    begdb_files: dict[tuple[int, str], str],
    sample_indices: list[int],
) -> dict:
    """
    Spot-checks that evaluating MACE-OFF23(L) directly on the BEGDB S66x8 XYZ files
    produces interaction energies consistent with the DESS66x8.csv coordinates.
    """
    diffs = []
    details = []
    with zipfile.ZipFile(begdb_zip, "r") as zf:
        for idx in sample_indices:
            r = radial_records[idx]
            key = (int(r["complex_idx"]), f"{float(r['separation_factor']):.2f}")
            fname = begdb_files[key]
            s_ab, r_ab = parse_xyz_bytes(zf.read(f"dimers/{fname}"))
            s_a, r_a = parse_xyz_bytes(zf.read(f"monomers_A/{fname}"))
            s_b, r_b = parse_xyz_bytes(zf.read(f"monomers_B/{fname}"))
            z_ab = np.asarray([SYMBOL_TO_Z[s] for s in s_ab], dtype=np.int64)
            z_a = np.asarray([SYMBOL_TO_Z[s] for s in s_a], dtype=np.int64)
            z_b = np.asarray([SYMBOL_TO_Z[s] for s in s_b], dtype=np.int64)

            e_vals, _ = adapter.predict_single_ase_ev_f64([(r_ab, z_ab), (r_a, z_a), (r_b, z_b)])
            inter_begdb_xyz = float((e_vals[0] - e_vals[1] - e_vals[2]) * EV_TO_KCAL_PER_MOL)
            diff = abs(inter_begdb_xyz - float(rad_pred_kcal[idx]))
            diffs.append(diff)
            details.append(
                {
                    "index": int(idx),
                    "begdb_filename": fname,
                    "dess66x8_pred_kcal_mol": float(rad_pred_kcal[idx]),
                    "begdb_xyz_pred_kcal_mol": inter_begdb_xyz,
                    "abs_diff_kcal_mol": diff,
                }
            )
    return {
        "n_checked": len(sample_indices),
        "max_abs_diff_kcal_mol": float(max(diffs)) if diffs else 0.0,
        "samples": details,
    }


def verify_saved_outputs(out_dir: Path) -> dict:
    """
    Independently reloads `predictions.json` and `summary.json` from disk and recomputes
    all counts, constituent energy subtractions, and aggregate metrics from scratch.
    """
    pred_doc = json.loads((out_dir / "predictions.json").read_text())
    sum_doc = json.loads((out_dir / "summary.json").read_text())

    s66x8_rows = pred_doc["s66x8_radial"]
    s66a8_rows = pred_doc["s66a8_angular"]
    tb_rows = pred_doc["three_body_3b69"]

    assert len(s66x8_rows) == 528, f"S66x8 count {len(s66x8_rows)} != 528"
    assert len(s66a8_rows) == 528, f"S66a8 count {len(s66a8_rows)} != 528"
    assert len(tb_rows) == 69, f"3B-69 count {len(tb_rows)} != 69"

    # 1. Recompute S66x8 from constituent energies
    e_ab = np.array([r["E_AB_ev"] for r in s66x8_rows], dtype=np.float64)
    e_a = np.array([r["E_A_ev"] for r in s66x8_rows], dtype=np.float64)
    e_b = np.array([r["E_B_ev"] for r in s66x8_rows], dtype=np.float64)
    pred_rad_re = (e_ab - e_a - e_b) * EV_TO_KCAL_PER_MOL
    pred_rad_saved = np.array([r["pred_interaction_kcal_mol"] for r in s66x8_rows], dtype=np.float64)
    assert np.all(np.isfinite(pred_rad_re))
    assert np.max(np.abs(pred_rad_re - pred_rad_saved)) < 1e-11

    ref_begdb = np.array([r["ref_begdb_kcal_mol"] for r in s66x8_rows], dtype=np.float64)
    ref_dess = np.array([r["ref_dess66x8_kcal_mol"] for r in s66x8_rows], dtype=np.float64)
    beyond_mask = np.array([bool(r["beyond_5p5_ang"]) for r in s66x8_rows], dtype=bool)
    assert int(beyond_mask.sum()) == 19

    for label, ref_arr in [("begdb_ccsd_t_cbs_cp", ref_begdb), ("dess66x8_cbs_ccsd_t_all", ref_dess)]:
        err = pred_rad_re - ref_arr
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        b_mae = float(np.mean(np.abs(err[beyond_mask])))
        b_rmse = float(np.sqrt(np.mean(err[beyond_mask] ** 2)))
        sec = sum_doc["s66x8"][label]
        assert abs(mae - sec["overall_mae_kcal_mol"]) < 1e-11
        assert abs(rmse - sec["overall_rmse_kcal_mol"]) < 1e-11
        assert abs(b_mae - sec["beyond_5p5_ang_19"]["mae_kcal_mol"]) < 1e-11
        assert abs(b_rmse - sec["beyond_5p5_ang_19"]["rmse_kcal_mol"]) < 1e-11

    # 2. Recompute S66a8 from constituent energies
    e_ab_a = np.array([r["E_AB_ev"] for r in s66a8_rows], dtype=np.float64)
    e_a_a = np.array([r["E_A_ev"] for r in s66a8_rows], dtype=np.float64)
    e_b_a = np.array([r["E_B_ev"] for r in s66a8_rows], dtype=np.float64)
    pred_ang_re = (e_ab_a - e_a_a - e_b_a) * EV_TO_KCAL_PER_MOL
    pred_ang_saved = np.array([r["pred_interaction_kcal_mol"] for r in s66a8_rows], dtype=np.float64)
    assert np.all(np.isfinite(pred_ang_re))
    assert np.max(np.abs(pred_ang_re - pred_ang_saved)) < 1e-11

    re_ang = score_s66a8_orientations(s66a8_rows, n_boot=4000, seed=0)
    sec_a = sum_doc["s66a8"]
    assert abs(re_ang["s66a8_centered_mae_kcal_mol"] - sec_a["s66a8_centered_mae_kcal_mol"]) < 1e-11
    assert abs(re_ang["s66a8_centered_rmse_kcal_mol"] - sec_a["s66a8_centered_rmse_kcal_mol"]) < 1e-11
    assert re_ang["s66a8_pairwise_ordering_hits"] == sec_a["s66a8_pairwise_ordering_hits"]
    assert re_ang["s66a8_min_orientation_hits_all66"] == sec_a["s66a8_min_orientation_hits_all66"]
    assert re_ang["s66a8_min_orientation_hits_unique55"] == sec_a["s66a8_min_orientation_hits_unique55"]

    # 3. Recompute 3B-69 from constituent energies
    e_abc = np.array([r["E_ABC_ev"] for r in tb_rows], dtype=np.float64)
    e_ab3 = np.array([r["E_AB_ev"] for r in tb_rows], dtype=np.float64)
    e_ac3 = np.array([r["E_AC_ev"] for r in tb_rows], dtype=np.float64)
    e_bc3 = np.array([r["E_BC_ev"] for r in tb_rows], dtype=np.float64)
    e_a3 = np.array([r["E_A_ev"] for r in tb_rows], dtype=np.float64)
    e_b3 = np.array([r["E_B_ev"] for r in tb_rows], dtype=np.float64)
    e_c3 = np.array([r["E_C_ev"] for r in tb_rows], dtype=np.float64)
    pred_3b_re = (e_abc - e_ab3 - e_ac3 - e_bc3 + e_a3 + e_b3 + e_c3) * EV_TO_KCAL_PER_MOL
    pred_3b_saved = np.array([r["pred_3body_kcal_mol"] for r in tb_rows], dtype=np.float64)
    assert np.all(np.isfinite(pred_3b_re))
    assert np.max(np.abs(pred_3b_re - pred_3b_saved)) < 1e-11

    ref_3b = np.array([r["ref_3body_kcal_mol"] for r in tb_rows], dtype=np.float64)
    crystals = np.array([r["crystal_id"] for r in tb_rows], dtype=np.int64)
    ci_re = cluster_bootstrap_ci(np.abs(pred_3b_re - ref_3b), crystals, n_boot=4000, seed=0)
    sec_3b = sum_doc["three_body_3b69"]["three_body_kcal_mol"]
    assert abs(ci_re["mae"] - sec_3b["mae"]) < 1e-11
    assert abs(ci_re["rmse"] - sec_3b["rmse"]) < 1e-11
    assert abs(ci_re["mae_ci95"][0] - sec_3b["mae_ci95"][0]) < 1e-11
    assert abs(ci_re["mae_ci95"][1] - sec_3b["mae_ci95"][1]) < 1e-11
    assert abs(ci_re["rmse_ci95"][0] - sec_3b["rmse_ci95"][0]) < 1e-11
    assert abs(ci_re["rmse_ci95"][1] - sec_3b["rmse_ci95"][1]) < 1e-11

    return {
        "verified": True,
        "counts": {
            "s66x8_radial": len(s66x8_rows),
            "s66x8_beyond_5p5_ang": int(beyond_mask.sum()),
            "s66a8_angular": len(s66a8_rows),
            "three_body_3b69": len(tb_rows),
        },
        "max_constituent_recomputation_diff_kcal_mol": {
            "s66x8": float(np.max(np.abs(pred_rad_re - pred_rad_saved))),
            "s66a8": float(np.max(np.abs(pred_ang_re - pred_ang_saved))),
            "three_body_3b69": float(np.max(np.abs(pred_3b_re - pred_3b_saved))),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained baseline checkpoints for TUCI's transfer figure")
    parser.add_argument("--model", choices=["mace_off23_l", "maceles_off"], default="mace_off23_l")
    parser.add_argument("--maceles-checkpoint", type=Path, default=None)
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-graphs", type=int, default=32)
    parser.add_argument("--radial-zip", type=Path, default=DEFAULT_RADIAL_ZIP)
    parser.add_argument("--angular-zip", type=Path, default=DEFAULT_ANGULAR_ZIP)
    parser.add_argument("--begdb-zip", type=Path, default=DEFAULT_BEGDB_ZIP)
    parser.add_argument("--raw-3b69-dir", type=Path, default=DEFAULT_3B69_DIR)
    parser.add_argument("--tuci-s66-json", type=Path, default=DEFAULT_TUCI_S66_JSON)
    parser.add_argument("--tuci-3b69-json", type=Path, default=DEFAULT_TUCI_3B69_JSON)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_root / args.model
    if args.verify_only:
        v = verify_saved_outputs(out_dir)
        print(json.dumps(v, indent=2))
        return

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    t_total_0 = time.perf_counter()

    # 1. Load datasets & verify zero-predictor gates
    radial_records = load_s66x8_radial(args.radial_zip)
    angular_records = load_s66a8_angular(args.angular_zip)
    begdb_refs, begdb_files = load_begdb_s66x8_refs(args.begdb_zip)
    records_3b69 = parse_3b69_dataset(args.raw_3b69_dir)
    zero_check = verify_zero_predictor(radial_records, angular_records)
    print(f"[Gate 1] Zero-predictor & dataset counts verified: {zero_check}", flush=True)

    # 2. Reproduce TUCI ep32 0.2134 kcal/mol BEGDB S66x8 RMSE from saved artifacts
    tuci_repro = reproduce_tuci_ep32_reference_metrics(args.tuci_s66_json, args.tuci_3b69_json, args.begdb_zip)
    print(
        f"[Gate 2] Reproduced TUCI ep32 BEGDB S66x8 RMSE = {tuci_repro['reproduced_begdb_s66x8_rmse_kcal_mol']:.6f} "
        f"(4-dec={tuci_repro['reproduced_begdb_s66x8_rmse_4dec']:.4f} kcal/mol)",
        flush=True,
    )

    # 3. Load and verify baseline checkpoint
    if args.model == "mace_off23_l":
        adapter = MaceOff23LargeAdapter(device=args.device, inference_dtype=args.dtype)
    elif args.model == "maceles_off":
        if args.maceles_checkpoint is None:
            raise ValueError("--maceles-checkpoint is required when --model maceles_off")
        adapter = MaceLesOffAdapter(ckpt_path=args.maceles_checkpoint, device=args.device, inference_dtype=args.dtype)
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    print(
        f"[Gate 3] Loaded {adapter.provenance['model_name']} | sha256={adapter.provenance['checkpoint_sha256']} | "
        f"params={adapter.provenance['n_parameters_allocated']:,} | dtype={args.dtype} | device={args.device}",
        flush=True,
    )

    # 4. S66x8 radial (528 geometries)
    t_rad_0 = time.perf_counter()
    c47_indices = [i for i, r in enumerate(radial_records) if r["complex_idx"] == 47]
    beyond_indices = [i for i, r in enumerate(radial_records) if r["beyond_5p5_ang"]]
    rad_check_indices = sorted(set([0, 1, 2, 3, c47_indices[0], c47_indices[2], c47_indices[-1], beyond_indices[0], beyond_indices[-1]]))

    rad_pred_kcal, rad_eAB_ev, rad_eA_ev, rad_eB_ev, rad_failures, rad_parity = evaluate_interaction_records_with_predictor(
        predict_fn=adapter.predict_batched_ev_f64,
        records=radial_records,
        batch_graphs=args.batch_graphs,
        single_check_indices=rad_check_indices,
        single_check_tol_kcal=1e-4,
        single_predict_fn=adapter.predict_single_ase_ev_f64,
    )
    t_rad_s = time.perf_counter() - t_rad_0

    ref_begdb_arr = np.array(
        [begdb_refs[(int(r["complex_idx"]), f"{float(r['separation_factor']):.2f}")] for r in radial_records],
        dtype=np.float64,
    )
    ref_dess_arr = np.array([float(r["ref_dess66x8_kcal_mol"]) for r in radial_records], dtype=np.float64)
    ref_brauer_arr = np.array([float(r["ref_brauer2016_kcal_mol"]) for r in radial_records], dtype=np.float64)

    s66x8_begdb_summary = score_s66x8_against_reference(radial_records, rad_pred_kcal, ref_begdb_arr)
    s66x8_dess_summary = score_s66x8_against_reference(radial_records, rad_pred_kcal, ref_dess_arr)
    s66x8_brauer_summary = score_s66x8_against_reference(radial_records, rad_pred_kcal, ref_brauer_arr)

    begdb_xyz_spot = spot_check_begdb_xyz_equivalence(
        adapter=adapter,
        radial_records=radial_records,
        rad_pred_kcal=rad_pred_kcal,
        begdb_zip=args.begdb_zip,
        begdb_files=begdb_files,
        sample_indices=[0, 2, c47_indices[2], c47_indices[-1], beyond_indices[0], beyond_indices[-1]],
    )
    print(
        f"[S66x8] BEGDB RMSE={s66x8_begdb_summary['overall_rmse_kcal_mol']:.5f}, "
        f"MAE={s66x8_begdb_summary['overall_mae_kcal_mol']:.5f} | "
        f"DESS66x8 RMSE={s66x8_dess_summary['overall_rmse_kcal_mol']:.5f}, "
        f"MAE={s66x8_dess_summary['overall_mae_kcal_mol']:.5f} | "
        f"beyond-5.5A(19) BEGDB MAE={s66x8_begdb_summary['beyond_5p5_ang_19']['mae_kcal_mol']:.5f} "
        f"({t_rad_s:.2f}s, parity max_diff={rad_parity['max_abs_diff_interaction_kcal_mol']:.2e} kcal/mol)",
        flush=True,
    )

    s66x8_predictions = []
    for i, r in enumerate(radial_records):
        key = (int(r["complex_idx"]), f"{float(r['separation_factor']):.2f}")
        err_begdb = float(rad_pred_kcal[i] - ref_begdb_arr[i])
        err_dess = float(rad_pred_kcal[i] - ref_dess_arr[i])
        err_brauer = float(rad_pred_kcal[i] - ref_brauer_arr[i])
        s66x8_predictions.append(
            {
                "complex_idx": int(r["complex_idx"]),
                "complex_code": r["complex_code"],
                "system_name": r["system_name"],
                "begdb_filename": begdb_files[key],
                "system_id": int(r["system_id"]),
                "geom_id": int(r["geom_id"]),
                "k_index": int(r["k_index"]),
                "separation_factor": float(r["separation_factor"]),
                "natoms0": int(r["natoms0"]),
                "natoms1": int(r["natoms1"]),
                "min_interfragment_dist_ang": float(r["min_interfragment_dist_ang"]),
                "beyond_5p5_ang": bool(r["beyond_5p5_ang"]),
                "E_AB_ev": float(rad_eAB_ev[i]),
                "E_A_ev": float(rad_eA_ev[i]),
                "E_B_ev": float(rad_eB_ev[i]),
                "pred_interaction_kcal_mol": float(rad_pred_kcal[i]),
                "ref_interaction_kcal_mol": float(ref_begdb_arr[i]),
                "ref_source": "begdb_ct2002946_ccsd_t_cbs_cp",
                "error_kcal_mol": err_begdb,
                "abs_error_kcal_mol": abs(err_begdb),
                "ref_begdb_kcal_mol": float(ref_begdb_arr[i]),
                "error_begdb_kcal_mol": err_begdb,
                "abs_error_begdb_kcal_mol": abs(err_begdb),
                "ref_dess66x8_kcal_mol": float(ref_dess_arr[i]),
                "error_dess66x8_kcal_mol": err_dess,
                "abs_error_dess66x8_kcal_mol": abs(err_dess),
                "ref_brauer2016_kcal_mol": float(ref_brauer_arr[i]),
                "error_brauer2016_kcal_mol": err_brauer,
                "abs_error_brauer2016_kcal_mol": abs(err_brauer),
            }
        )

    # 5. S66a8 angular (528 geometries)
    t_ang_0 = time.perf_counter()
    c23_indices = [i for i, r in enumerate(angular_records) if r["complex_idx"] == 23]
    ang_check_indices = sorted(set([0, 1, 2, 3, c23_indices[0], c23_indices[3], c23_indices[-1], 527]))

    ang_pred_kcal, ang_eAB_ev, ang_eA_ev, ang_eB_ev, ang_failures, ang_parity = evaluate_interaction_records_with_predictor(
        predict_fn=adapter.predict_batched_ev_f64,
        records=angular_records,
        batch_graphs=args.batch_graphs,
        single_check_indices=ang_check_indices,
        single_check_tol_kcal=1e-4,
        single_predict_fn=adapter.predict_single_ase_ev_f64,
    )
    t_ang_s = time.perf_counter() - t_ang_0

    ang_ref_kcal = np.asarray([float(r["ref_interaction_kcal_mol"]) for r in angular_records], dtype=np.float64)
    ang_uncentered_err = ang_pred_kcal - ang_ref_kcal
    ang_pred_centered = np.zeros_like(ang_pred_kcal)
    ang_ref_centered = np.zeros_like(ang_ref_kcal)
    idx_by_c: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(angular_records):
        idx_by_c[int(r["complex_idx"])].append(i)
    for cid, idxs in idx_by_c.items():
        arr_i = np.asarray(idxs, dtype=np.int64)
        ang_pred_centered[arr_i] = ang_pred_kcal[arr_i] - float(np.mean(ang_pred_kcal[arr_i]))
        ang_ref_centered[arr_i] = ang_ref_kcal[arr_i] - float(np.mean(ang_ref_kcal[arr_i]))
    ang_centered_err = ang_pred_centered - ang_ref_centered

    s66a8_predictions = []
    for i, r in enumerate(angular_records):
        s66a8_predictions.append(
            {
                "filename": r["filename"],
                "complex_idx": int(r["complex_idx"]),
                "complex_code": r["complex_code"],
                "system_name": r["system_name"],
                "orientation": r["orientation"],
                "natoms0": int(r["natoms0"]),
                "natoms1": int(r["natoms1"]),
                "min_interfragment_dist_ang": float(r["min_interfragment_dist_ang"]),
                "beyond_5p5_ang": bool(r["beyond_5p5_ang"]),
                "E_AB_ev": float(ang_eAB_ev[i]),
                "E_A_ev": float(ang_eA_ev[i]),
                "E_B_ev": float(ang_eB_ev[i]),
                "pred_interaction_kcal_mol": float(ang_pred_kcal[i]),
                "ref_interaction_kcal_mol": float(ang_ref_kcal[i]),
                "ref_source": "s66a8_ct200523a_ccsd_t_cbs",
                "uncentered_error_kcal_mol": float(ang_uncentered_err[i]),
                "pred_centered_kcal_mol": float(ang_pred_centered[i]),
                "ref_centered_kcal_mol": float(ang_ref_centered[i]),
                "centered_error_kcal_mol": float(ang_centered_err[i]),
                "centered_abs_error_kcal_mol": float(abs(ang_centered_err[i])),
            }
        )
    s66a8_summary = score_s66a8_orientations(s66a8_predictions, n_boot=4000, seed=0)
    print(
        f"[S66a8] centered MAE={s66a8_summary['s66a8_centered_mae_kcal_mol']:.5f}, "
        f"RMSE={s66a8_summary['s66a8_centered_rmse_kcal_mol']:.5f} | "
        f"pair_order={s66a8_summary['s66a8_pairwise_ordering_hits']} ({s66a8_summary['s66a8_pairwise_ordering_accuracy']*100:.2f}%) | "
        f"min_orient={s66a8_summary['s66a8_min_orientation_hits_all66']} "
        f"(unique {s66a8_summary['s66a8_min_orientation_hits_unique55']}) "
        f"({t_ang_s:.2f}s, parity max_diff={ang_parity['max_abs_diff_interaction_kcal_mol']:.2e} kcal/mol)",
        flush=True,
    )

    # 6. 3B-69 trimers (69 trimers)
    t_3b_0 = time.perf_counter()
    tb_check_indices = [0, 3, 20, 40, 60, 68]
    tb_summary, tb_predictions = evaluate_3b69_with_predictor(
        predict_fn=adapter.predict_batched_ev_f64,
        records=records_3b69,
        batch_graphs=args.batch_graphs,
        single_check_indices=tb_check_indices,
        single_check_tol_kcal=1e-4,
        single_predict_fn=adapter.predict_single_ase_ev_f64,
    )
    t_3b_s = time.perf_counter() - t_3b_0
    print(
        f"[3B-69] MAE={tb_summary['three_body_kcal_mol']['mae']:.5f} "
        f"CI95={tb_summary['three_body_kcal_mol']['mae_ci95']} | "
        f"RMSE={tb_summary['three_body_kcal_mol']['rmse']:.5f} "
        f"CI95={tb_summary['three_body_kcal_mol']['rmse_ci95']} | "
        f"r={tb_summary['pearson_r']:.5f} | asymp_100A_max={tb_summary['asymptotic_100A_separation_check_kcal_mol']['max_abs']:.2e} "
        f"({t_3b_s:.2f}s, parity max_diff={tb_summary['batched_vs_single_check']['max_abs_diff_3body_kcal_mol']:.2e} kcal/mol)",
        flush=True,
    )

    t_total_s = time.perf_counter() - t_total_0
    now_cst = datetime.now(AUSTIN_TZ).isoformat()

    # 7. Write plot-ready predictions.json and summary.json
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_doc = {
        "model_key": args.model,
        "model_name": adapter.provenance["model_name"],
        "checkpoint_sha256": adapter.provenance["checkpoint_sha256"],
        "evaluated_at_austin_time": now_cst,
        "ev_to_kcal_per_mol": EV_TO_KCAL_PER_MOL,
        "counts": {
            "s66x8_radial": len(s66x8_predictions),
            "s66x8_beyond_5p5_ang": int(sum(1 for r in s66x8_predictions if r["beyond_5p5_ang"])),
            "s66a8_angular": len(s66a8_predictions),
            "three_body_3b69": len(tb_predictions),
        },
        "reference_provenance": REFERENCE_PROVENANCE,
        "preview_highlights": {
            "s66x8_complex_47": [r for r in s66x8_predictions if r["complex_idx"] == 47],
            "s66a8_complex_23": [r for r in s66a8_predictions if r["complex_idx"] == 23],
            "three_body_3b69_note": "All 69 trimers are stored in top-level `three_body_3b69`.",
        },
        "s66x8_radial": s66x8_predictions,
        "s66a8_angular": s66a8_predictions,
        "three_body_3b69": tb_predictions,
    }

    summary_doc = {
        "model_key": args.model,
        "model_name": adapter.provenance["model_name"],
        "evaluated_at_austin_time": now_cst,
        "checkpoint_provenance": adapter.provenance,
        "package_versions": adapter.package_versions,
        "evaluation_settings": {
            "device": args.device,
            "inference_dtype": args.dtype,
            "energy_subtraction_dtype": "float64",
            "allow_tf32": False,
            "batch_graphs": int(args.batch_graphs),
            "constituent_geometries": "identical unrelaxed frozen-coordinate fragments for all complex and sub-cluster evaluations",
            "ev_to_kcal_per_mol": EV_TO_KCAL_PER_MOL,
            "radial_zip": str(args.radial_zip),
            "angular_zip": str(args.angular_zip),
            "begdb_zip": str(args.begdb_zip),
            "raw_3b69_dir": str(args.raw_3b69_dir),
        },
        "reference_provenance": REFERENCE_PROVENANCE,
        "zero_predictor_verification": zero_check,
        "tuci_ep32_reproduction_check": tuci_repro,
        "failures_and_nonfinite": {
            "s66x8_n_failed": len(rad_failures),
            "s66x8_n_nonfinite": int(np.sum(~np.isfinite(rad_pred_kcal))),
            "s66x8_failures": rad_failures,
            "s66a8_n_failed": len(ang_failures),
            "s66a8_n_nonfinite": int(np.sum(~np.isfinite(ang_pred_kcal))),
            "s66a8_failures": ang_failures,
            "three_body_3b69_n_failed": tb_summary["n_failed"],
            "three_body_3b69_n_nonfinite": tb_summary["n_nonfinite"],
            "three_body_3b69_failed_indices": tb_summary["failed_indices"],
        },
        "verification_checks": {
            "s66x8_batched_vs_single_ase": rad_parity,
            "s66x8_dess_vs_begdb_xyz_spot_check": begdb_xyz_spot,
            "s66a8_batched_vs_single_ase": ang_parity,
            "three_body_3b69_batched_vs_single_ase": tb_summary["batched_vs_single_check"],
        },
        "runtime_seconds": {
            "s66x8_radial": round(t_rad_s, 3),
            "s66a8_angular": round(t_ang_s, 3),
            "three_body_3b69": round(t_3b_s, 3),
            "total": round(t_total_s, 3),
        },
        "s66x8": {
            "primary_reference_key": "begdb_ccsd_t_cbs_cp",
            "begdb_ccsd_t_cbs_cp": s66x8_begdb_summary,
            "dess66x8_cbs_ccsd_t_all": s66x8_dess_summary,
            "brauer2016_sensitivity": {
                "overall_mae_kcal_mol": s66x8_brauer_summary["overall_mae_kcal_mol"],
                "overall_rmse_kcal_mol": s66x8_brauer_summary["overall_rmse_kcal_mol"],
                "overall_signed_mean_error_kcal_mol": s66x8_brauer_summary["overall_signed_mean_error_kcal_mol"],
            },
        },
        "s66a8": s66a8_summary,
        "three_body_3b69": tb_summary,
        "matched_local_comparison_vs_tuci_ep32": {
            "note": "Locally measured on identical geometries and references; TUCI ep32 values reproduced directly from saved ep32 JSON artifacts without rerunning TUCI.",
            "s66x8_begdb_rmse_kcal_mol": {
                f"{args.model}_local": s66x8_begdb_summary["overall_rmse_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66x8_begdb"]["rmse_kcal_mol"],
            },
            "s66x8_begdb_mae_kcal_mol": {
                f"{args.model}_local": s66x8_begdb_summary["overall_mae_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66x8_begdb"]["mae_kcal_mol"],
            },
            "s66x8_begdb_beyond_5p5A_19_mae_kcal_mol": {
                f"{args.model}_local": s66x8_begdb_summary["beyond_5p5_ang_19"]["mae_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66x8_begdb"]["beyond_5p5_ang_19_mae_kcal_mol"],
            },
            "s66x8_dess66x8_rmse_kcal_mol": {
                f"{args.model}_local": s66x8_dess_summary["overall_rmse_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66x8_dess66x8"]["rmse_kcal_mol"],
            },
            "s66x8_dess66x8_mae_kcal_mol": {
                f"{args.model}_local": s66x8_dess_summary["overall_mae_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66x8_dess66x8"]["mae_kcal_mol"],
            },
            "s66x8_dess66x8_beyond_5p5A_19_mae_kcal_mol": {
                f"{args.model}_local": s66x8_dess_summary["beyond_5p5_ang_19"]["mae_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66x8_dess66x8"]["beyond_5p5_ang_19_mae_kcal_mol"],
            },
            "s66a8_centered_mae_kcal_mol": {
                f"{args.model}_local": s66a8_summary["s66a8_centered_mae_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66a8"]["centered_mae_kcal_mol"],
            },
            "s66a8_centered_rmse_kcal_mol": {
                f"{args.model}_local": s66a8_summary["s66a8_centered_rmse_kcal_mol"],
                "tuci_ep32_local": tuci_repro["s66a8"]["centered_rmse_kcal_mol"],
            },
            "s66a8_pairwise_ordering_accuracy": {
                f"{args.model}_local": s66a8_summary["s66a8_pairwise_ordering_accuracy"],
                f"{args.model}_hits": s66a8_summary["s66a8_pairwise_ordering_hits"],
                "tuci_ep32_local": tuci_repro["s66a8"]["pairwise_ordering_accuracy"],
                "tuci_ep32_hits": tuci_repro["s66a8"]["pairwise_ordering_hits"],
            },
            "s66a8_min_orientation_rate_all66": {
                f"{args.model}_local": s66a8_summary["s66a8_min_orientation_rate_all66"],
                f"{args.model}_hits": s66a8_summary["s66a8_min_orientation_hits_all66"],
                "tuci_ep32_local": tuci_repro["s66a8"]["min_orientation_rate_all66"],
                "tuci_ep32_hits": tuci_repro["s66a8"]["min_orientation_hits_all66"],
            },
            "three_body_3b69_mae_kcal_mol": {
                f"{args.model}_local": tb_summary["three_body_kcal_mol"]["mae"],
                f"{args.model}_ci95": tb_summary["three_body_kcal_mol"]["mae_ci95"],
                "tuci_ep32_local": tuci_repro["three_body_3b69"]["mae_kcal_mol"],
                "tuci_ep32_ci95": tuci_repro["three_body_3b69"]["mae_ci95_kcal_mol"],
            },
            "three_body_3b69_rmse_kcal_mol": {
                f"{args.model}_local": tb_summary["three_body_kcal_mol"]["rmse"],
                f"{args.model}_ci95": tb_summary["three_body_kcal_mol"]["rmse_ci95"],
                "tuci_ep32_local": tuci_repro["three_body_3b69"]["rmse_kcal_mol"],
                "tuci_ep32_ci95": tuci_repro["three_body_3b69"]["rmse_ci95_kcal_mol"],
            },
        },
        "published_reference_scores_separate": PUBLISHED_REFERENCE_SCORES,
    }

    pred_path = out_dir / "predictions.json"
    sum_path = out_dir / "summary.json"
    pred_path.write_text(json.dumps(predictions_doc, indent=2))
    sum_path.write_text(json.dumps(summary_doc, indent=2))

    # 8. Independently recompute and verify from saved files on disk
    recomp = verify_saved_outputs(out_dir)
    summary_doc["verification_checks"]["independent_recomputation_from_saved_json"] = recomp
    sum_path.write_text(json.dumps(summary_doc, indent=2))
    print(f"[Verified] Independent recomputation passed: {recomp}", flush=True)
    print(f"[Done] Saved {pred_path} and {sum_path} in {t_total_s:.2f}s", flush=True)


if __name__ == "__main__":
    main()
