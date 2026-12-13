"""
tucip.common: Shared dataset split provenance, energy/force reference scaling,
EMA weight tracking, adaptive z-score gradient clipping, and plateau stopping.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

# Exact unit conversion constants (CODATA 2018 / 2022)
KCAL_PER_MOL_TO_EV = 1.0 / 23.06054783061903
EV_TO_MEV = 1000.0


def get_data_dir(subdir: str | None = None) -> Path:
    """Returns the configured TUCIP dataset root (override via TUCIP_DATA_DIR)."""
    base = Path(os.environ.get("TUCIP_DATA_DIR", "data"))
    return base / subdir if subdir else base


def get_output_dir(subdir: str | None = None) -> Path:
    """Returns the configured TUCIP output root (override via TUCIP_OUTPUT_DIR)."""
    base = Path(os.environ.get("TUCIP_OUTPUT_DIR", "outputs"))
    return base / subdir if subdir else base


@dataclass(frozen=True)
class SplitArtifact:
    """Ordered train/val/test frame indices and provenance."""

    train_idx: tuple[int, ...]
    val_idx: tuple[int, ...]
    test_idx: tuple[int, ...]
    seed: int
    method: str
    n_total: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SplitArtifact:
        return cls(
            train_idx=tuple(map(int, data["train_idx"])),
            val_idx=tuple(map(int, data["val_idx"])),
            test_idx=tuple(map(int, data["test_idx"])),
            seed=int(data["seed"]),
            method=str(data["method"]),
            n_total=int(data["n_total"]),
        )


@dataclass(frozen=True)
class SharedForceReferences:
    """Per-element least-squares reference energies (eV) and shared force std scale (eV/A)."""

    per_element: dict[int, float]
    residual_mean: float
    residual_std: float  # equals train force std under shared_force normalization

    @property
    def force_scale(self) -> float:
        return self.residual_std

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SharedForceReferences:
        return cls(
            per_element={int(k): float(v) for k, v in data["per_element"].items()},
            residual_mean=float(data["residual_mean"]),
            residual_std=float(data["residual_std"]),
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_no_leakage(split: SplitArtifact) -> None:
    tr, va, te = set(split.train_idx), set(split.val_idx), set(split.test_idx)
    if len(tr) != len(split.train_idx) or len(va) != len(split.val_idx) or len(te) != len(split.test_idx):
        raise ValueError("Duplicate indices inside a split partition")
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError("Data leakage detected between train, val, and test partitions")


def mace_train_valid_indices(
    items: np.ndarray | list[int], n_val: int = 50, seed: int = 3
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic MACE-compatible train/validation split."""
    if not 0 < n_val < len(items):
        raise ValueError("Split requires nonempty training and validation partitions")
    positions = list(range(len(items)))
    np.random.default_rng(seed).shuffle(positions)
    cut = len(items) - n_val
    return (
        tuple(int(items[i]) for i in positions[:cut]),
        tuple(int(items[i]) for i in positions[cut:]),
    )


class MoleculeSubset(Dataset):
    """Dense tensor dataset for fixed-stoichiometry molecular conformations."""

    def __init__(
        self,
        coords: np.ndarray,
        nuclear_charges: np.ndarray,
        energies_ev: np.ndarray,
        forces_ev: np.ndarray,
        indices: Iterable[int],
        refs: SharedForceReferences,
    ):
        idx = np.asarray(list(indices), dtype=np.int64)
        self.indices = idx
        self.pos = torch.from_numpy(coords[idx]).to(torch.float32)  # (N_frames, N_atoms, 3)
        z_single = torch.from_numpy(nuclear_charges.astype(np.int64))
        self.z = z_single.unsqueeze(0).expand(len(idx), -1).contiguous()  # (N_frames, N_atoms)

        atom_ref_sum = sum(refs.per_element.get(int(zi), 0.0) for zi in z_single.tolist())
        res_e = energies_ev[idx] - atom_ref_sum
        e_std = (res_e - refs.residual_mean) / refs.residual_std
        f_std = forces_ev[idx] / refs.force_scale

        self.energy_std = torch.from_numpy(e_std).to(torch.float32)
        self.force_std = torch.from_numpy(f_std).to(torch.float32)
        self.energy_ev = torch.from_numpy(energies_ev[idx]).to(torch.float32)
        self.force_ev = torch.from_numpy(forces_ev[idx]).to(torch.float32)

    def __len__(self) -> int:
        return self.pos.size(0)

    def __getitem__(self, i: int):
        return (
            int(self.indices[i]),
            self.pos[i],
            self.z[i],
            self.energy_std[i],
            self.force_std[i],
            self.energy_ev[i],
            self.force_ev[i],
        )


RMD17Subset = MoleculeSubset


class EMA:
    """Shadow-tensor Exponential Moving Average with optional early-step decay warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = False) -> None:
        self.decay = decay
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self._cached_model_id: int | None = None
        self._float_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._other_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _bind_model(
        self, model: nn.Module
    ) -> tuple[list[tuple[list[torch.Tensor], list[torch.Tensor]]], list[tuple[torch.Tensor, torch.Tensor]]]:
        if self._cached_model_id == id(model):
            return self._float_groups, self._other_pairs

        live: dict[str, torch.Tensor] = {}
        for k, p in model.named_parameters():
            live[k] = p
        for k, b in model.named_buffers():
            live[k] = b

        grouped: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        other_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k, sh in self.shadow.items():
            v = live.get(k)
            if v is None:
                continue
            if v.is_floating_point() and sh.device == v.device and sh.dtype == v.dtype:
                key = (sh.device, sh.dtype)
                if key not in grouped:
                    grouped[key] = ([], [])
                grouped[key][0].append(sh)
                grouped[key][1].append(v)
            else:
                other_pairs.append((sh, v))

        self._float_groups = list(grouped.values())
        self._other_pairs = other_pairs
        self._cached_model_id = id(model)
        return self._float_groups, self._other_pairs

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        eff_decay = (
            min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
            if self.warmup
            else self.decay
        )
        one_minus_decay = 1.0 - eff_decay
        float_groups, other_pairs = self._bind_model(model)
        for sh_list, m_list in float_groups:
            torch._foreach_lerp_(sh_list, [t.detach() for t in m_list], one_minus_decay)
        for sh, v in other_pairs:
            if v.is_floating_point():
                sh.mul_(eff_decay).add_(v.detach(), alpha=one_minus_decay)
            else:
                sh.copy_(v.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, shadow: dict[str, torch.Tensor], model: nn.Module | None = None) -> None:
        self.shadow = {k: v.detach().clone() for k, v in shadow.items()}
        self.num_updates = 100_000
        self._cached_model_id = None
        if model is not None:
            for k, v in model.state_dict().items():
                if k not in self.shadow:
                    self.shadow[k] = v.detach().clone()

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=False)

    @contextmanager
    def averaged(self, model: nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=False)
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=False)


class ZScoreGradClipper:
    """Adaptive z-score gradient clipper (default threshold=2.5 sigma, alpha=0.99)."""

    def __init__(self, threshold: float = 2.5, alpha: float = 0.99, warmup: int = 10) -> None:
        self.threshold = threshold
        self.alpha = alpha
        self.warmup = warmup
        self.mean = 0.0
        self.var = 0.0
        self.count = 0

    def __call__(self, parameters: Iterable[nn.Parameter]) -> float:
        grads = [p.grad.detach() for p in parameters if p.requires_grad and p.grad is not None]
        if not grads:
            return 0.0
        norms = torch._foreach_norm(grads)
        total = torch.linalg.vector_norm(torch.stack(norms))
        norm = float(total.item())
        if not math.isfinite(norm) or norm > 1.0e8:
            torch._foreach_zero_(grads)
            return float("nan")
        if self.count >= self.warmup:
            std = math.sqrt(max(self.var, 0.0))
            limit = self.mean + self.threshold * std
            if limit > 0 and norm > max(1000.0 * limit, 1.0e7):
                torch._foreach_zero_(grads)
                return float("nan")
            if limit > 0 and norm > limit:
                torch._foreach_mul_(grads, limit / (norm + 1e-6))
            stat_cap = max(limit, 5.0 * max(self.mean, 10.0))
            obs = min(norm, stat_cap)
        else:
            if self.threshold > 0 and norm > self.threshold:
                torch._foreach_mul_(grads, self.threshold / (norm + 1e-6))
            obs = min(norm, 10_000.0)
        if self.count == 0:
            self.mean, self.var = obs, 0.0
        else:
            delta = obs - self.mean
            self.mean = self.alpha * self.mean + (1.0 - self.alpha) * obs
            self.var = self.alpha * self.var + (1.0 - self.alpha) * delta * delta
        self.count += 1
        return norm

    def state_dict(self) -> dict[str, float | int]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = int(state["count"])


@dataclass
class PlateauStopper:
    """Validation plateau tracker."""

    anchor: float = float("inf")
    bad_checks: int = 0
    checks_since_reduction: int = 0

    def observe(self, value: float, min_delta: float = 1e-3, *, lr_reduced: bool = False) -> None:
        if math.isfinite(value) and value < self.anchor * (1.0 - min_delta):
            self.anchor, self.bad_checks = value, 0
        else:
            self.bad_checks += 1
        self.checks_since_reduction = 0 if lr_reduced else self.checks_since_reduction + 1

    def should_stop(
        self,
        epoch: int,
        min_epochs: int = 1001,
        patience: int = 200,
        lr_grace: int = 25,
    ) -> bool:
        return (
            math.isfinite(self.anchor)
            and epoch >= min_epochs
            and self.bad_checks >= patience
            and self.checks_since_reduction >= lr_grace
        )
