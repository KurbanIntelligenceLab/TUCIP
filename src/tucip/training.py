"""
tucip.training: Shared training utilities for TUCIP (atomic checkpointing, O(3) and gradient
startup audits, EMA calibration, potential loss functions, weight-decay grouping, and evaluation).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import EMA, EV_TO_MEV, SharedForceReferences
from .model import verify_nonzero_gradients, verify_o3_equivariance


def atomic_torch_save(payload: dict, target_path: Path) -> None:
    """Writes a checkpoint to a sibling temporary file and atomically replaces target_path."""
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


def run_startup_audits(model: nn.Module, device: torch.device) -> dict[str, float | int]:
    """
    Runs pre-training O(3) equivariance verification (both det=+1 proper rotations and
    det=-1 improper mirror reflections) and confirms 100% of active trainable parameters
    receive finite non-zero gradients.
    """
    o3_stats = verify_o3_equivariance(model, device=device, atol=1e-4)
    n_active_tensors = verify_nonzero_gradients(model, device=device)
    print(
        f"[O(3) & Gradient Audit | direct_forces={model.direct_forces}] "
        f"det=+1 (E={o3_stats['energy_err_proper']:.2e}, F={o3_stats['force_err_proper']:.2e}) | "
        f"det=-1 (E={o3_stats['energy_err_improper']:.2e}, F={o3_stats['force_err_improper']:.2e}) | "
        f"Active grad tensors verified: {n_active_tensors}",
        flush=True,
    )
    return {**o3_stats, "active_grad_tensors": n_active_tensors}


def calibrate_ema_energy_bias(
    model: nn.Module,
    ema: EMA,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = 50,
    calibrate_live: bool = True,
) -> float:
    """
    Calibrates population readout scales and energy_bias independently under live weights
    (when calibrate_live=True) and under EMA shadow weights, writing exact EMA values back into ema.shadow.
    """
    has_bias = hasattr(model, "calibrate_energy_bias") and "energy_bias" in ema.shadow
    has_scales = hasattr(model, "recalibrate_readout_scales")
    if not has_bias and not has_scales:
        return 0.0

    if calibrate_live:
        if has_scales:
            model.recalibrate_readout_scales(loader, device=device, max_batches=max_batches)
        if has_bias:
            model.calibrate_energy_bias(loader, device=device, max_batches=max_batches)

    offset = 0.0
    ema_scales: dict[str, torch.Tensor] = {}
    calibrated_bias = None
    with ema.averaged(model):
        if has_scales:
            model.recalibrate_readout_scales(loader, device=device, max_batches=max_batches)
            for k, v in model.state_dict().items():
                if k.endswith("running_ms") or k.endswith("initialized"):
                    ema_scales[k] = v.detach().clone()
        if has_bias:
            offset = model.calibrate_energy_bias(loader, device=device, max_batches=max_batches)
            calibrated_bias = model.energy_bias.detach().clone()

    for k, v in ema_scales.items():
        if k in ema.shadow:
            ema.shadow[k].copy_(v)
    if calibrated_bias is not None:
        ema.shadow["energy_bias"].copy_(calibrated_bias)
    return float(offset)


def compute_potential_loss(
    E_std_pred: torch.Tensor,
    E_std_ref: torch.Tensor,
    F_std_pred: torch.Tensor,
    F_std_ref: torch.Tensor,
    energy_loss_kind: str = "centered_smooth_l1",
    force_loss_kind: str = "vec_charbonnier",
    smooth_l1_beta: float = 0.002,
    force_huber_delta: float = 0.02,
    lambda_e: float = 1.5,
    lambda_f: float = 200.0,
) -> torch.Tensor:
    """Computes standardized potential loss across energy and force terms."""
    if energy_loss_kind == "centered_smooth_l1":
        if E_std_pred.numel() >= 2:
            diff = E_std_pred - E_std_ref
            mean_err = diff.mean()
            rel_err = diff - mean_err
            loss_e = F.smooth_l1_loss(
                rel_err, torch.zeros_like(rel_err), beta=smooth_l1_beta, reduction="mean"
            ) + 0.25 * F.smooth_l1_loss(
                mean_err,
                torch.zeros_like(mean_err),
                beta=max(smooth_l1_beta * 5.0, 0.01),
                reduction="mean",
            )
        else:
            loss_e = F.smooth_l1_loss(E_std_pred, E_std_ref, beta=smooth_l1_beta, reduction="mean")
    elif energy_loss_kind == "smooth_l1":
        loss_e = F.smooth_l1_loss(E_std_pred, E_std_ref, beta=smooth_l1_beta, reduction="mean")
    elif energy_loss_kind == "mae":
        loss_e = (E_std_pred - E_std_ref).abs().mean()
    elif energy_loss_kind == "mse":
        loss_e = (E_std_pred - E_std_ref).square().mean()
    else:
        raise ValueError(f"Unknown energy_loss_kind={energy_loss_kind!r}")

    if force_loss_kind == "vec_charbonnier":
        eps = max(1.5 * smooth_l1_beta, 1e-6)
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


def parameter_absmax(model: nn.Module) -> dict[str, float]:
    """Largest |parameter| overall and for unbounded physical scales, logged per epoch."""
    with torch.no_grad():
        out = {"all": max(float(p.detach().abs().max()) for p in model.parameters() if p.numel() > 0)}
        for name in ("log_tau_shells", "lr_elec_scale", "lr_disp_scale"):
            vals = [p.detach().abs().max() for n, p in model.named_parameters() if n.endswith(name)]
            if vals:
                out[name] = float(torch.stack(vals).max())
    return out


def build_weight_decay_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Splits trainable parameters into decayed 2-D internal matrices and non-decayed scalars/readouts."""
    decay, no_decay = [], []
    no_wd_ids = {id(mod.weight) for mod in model.modules() if isinstance(mod, nn.Embedding)}
    if hasattr(model, "no_weight_decay_param_ids"):
        no_wd_ids |= set(model.no_weight_decay_param_ids())
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and id(p) not in no_wd_ids:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def resolve_recipe_defaults(
    recipe: str,
    lr: float | None,
    scheduler_type: str | None,
    ema_decay: float | None,
    energy_loss_kind: str | None,
    force_loss_kind: str | None,
    lambda_e: float | None,
    lambda_f: float | None,
) -> tuple[float, str, float, str, str, float, float]:
    """Resolves clean TUCIP preset recipes while honoring explicit CLI overrides."""
    if recipe in ("tucip_rmse", "v10_rmse"):
        d_lr, d_sched, d_ema = 5e-4, "cosine", 0.9995
        d_eloss, d_floss, d_le, d_lf = "centered_smooth_l1", "mse", 3.0, 1000.0
    elif recipe in ("tucip_mae", "v10_mae"):
        d_lr, d_sched, d_ema = 1.0e-3, "cosine", 0.9995
        d_eloss, d_floss, d_le, d_lf = "centered_smooth_l1", "vec_charbonnier", 1.5, 200.0
    else:
        raise ValueError(
            f"Unknown recipe={recipe!r}; choices: 'tucip_mae', 'tucip_rmse', 'v10_mae', 'v10_rmse'"
        )

    return (
        d_lr if lr is None else lr,
        d_sched if scheduler_type is None else scheduler_type,
        d_ema if ema_decay is None else ema_decay,
        d_eloss if energy_loss_kind is None else energy_loss_kind,
        d_floss if force_loss_kind is None else force_loss_kind,
        d_le if lambda_e is None else lambda_e,
        d_lf if lambda_f is None else lambda_f,
    )


def resolve_stage2_energy_mult(recipe: str, stage2_energy_mult: float | None) -> float:
    """Resolves final-stage energy loss multiplier (two-stage cosine tail)."""
    if stage2_energy_mult is not None:
        return float(stage2_energy_mult)
    if recipe in ("tucip_mae", "v10_mae"):
        return 2.0
    if recipe in ("tucip_rmse", "v10_rmse"):
        return 2.5
    return 1.0


def resolve_ablation_variant_label(
    k_bond_splats: int = 1,
    long_range: bool = True,
    max_shift: float = 0.50,
    overlap_features: bool = True,
    anisotropic: bool = True,
    variant: str | None = None,
    use_edge_8shell: bool = True,
    use_4body_triple: bool = True,
) -> str:
    """Resolves canonical ablation variant label for logging and audit metadata."""
    if variant:
        return str(variant)
    active: list[str] = []
    if int(k_bond_splats) == 0:
        active.append("atoms_only")
    if not bool(long_range):
        active.append("no_long_range")
    if float(max_shift) == 0.0:
        active.append("valence_on_nucleus")
    if not bool(overlap_features):
        active.append("no_overlap")
    if not bool(anisotropic):
        active.append("isotropic")
    if not use_edge_8shell:
        active.append("no_edge_8shell")
    if not use_4body_triple:
        active.append("no_4body_triple")
    if not active:
        return "reference"
    return "+".join(active)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    refs: SharedForceReferences,
    device: torch.device,
    lambda_e: float = 1.0,
    lambda_f: float = 1000.0,
) -> dict[str, float]:
    """Evaluates model on a DataLoader and returns standardized protocol loss + physical meV / (meV/A) metrics."""
    model.eval()
    total_graphs = 0
    total_force_components = 0
    e_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
    e_sq_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
    f_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
    f_sq_std_gpu = torch.zeros((), device=device, dtype=torch.float64)

    scale_mev = refs.residual_std * EV_TO_MEV

    for _, R, Z, E_std_ref, F_std_ref, _, _ in loader:
        R = R.to(device, non_blocking=True)
        Z = Z.to(device, non_blocking=True)
        E_std_ref = E_std_ref.to(device, non_blocking=True)
        F_std_ref = F_std_ref.to(device, non_blocking=True)

        E_std_pred, F_std_pred = model(R, Z, compute_forces=True, return_standardized=True)

        de_std = E_std_pred.detach().double() - E_std_ref.double()
        df_std = F_std_pred.detach().double() - F_std_ref.double()

        total_graphs += int(R.size(0))
        total_force_components += int(F_std_ref.numel())

        e_abs_std_gpu += de_std.abs().sum()
        e_sq_std_gpu += de_std.square().sum()
        f_abs_std_gpu += df_std.abs().sum()
        f_sq_std_gpu += df_std.square().sum()

    e_abs_std = float(e_abs_std_gpu.item())
    e_sq_std = float(e_sq_std_gpu.item())
    f_abs_std = float(f_abs_std_gpu.item())
    f_sq_std = float(f_sq_std_gpu.item())

    n_g = max(total_graphs, 1)
    n_c = max(total_force_components, 1)
    e_mae_std = e_abs_std / n_g
    f_mae_std = f_abs_std / n_c
    f_mse_std = f_sq_std / n_c

    return {
        "loss": lambda_e * e_mae_std + lambda_f * f_mse_std,
        "energy_mae_std": e_mae_std,
        "force_mae_std": f_mae_std,
        "energy_mae_mev": e_mae_std * scale_mev,
        "energy_rmse_mev": math.sqrt(e_sq_std / n_g) * scale_mev,
        "force_mae_mev": f_mae_std * scale_mev,
        "force_rmse_mev": math.sqrt(f_mse_std) * scale_mev,
    }


class WinsorizedZScoreGradClipper:
    """
    Outlier-proof adaptive z-score gradient clipper for large multi-molecule datasets:
      - Clips raw parameter gradient norm to limit = min(mean + threshold * std, max(5 * mean, min_ceiling)).
      - Updates EMA running mean and variance using the WINSORIZED norm min(norm, limit).
    """

    def __init__(
        self,
        threshold: float = 2.5,
        alpha: float = 0.99,
        warmup: int = 25,
        warmup_max_norm: float = 10_000.0,
        min_ceiling: float = 250.0,
        max_mean_mult: float = 5.0,
        max_valid_norm: float | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.warmup = int(warmup)
        self.warmup_max_norm = float(warmup_max_norm)
        self.min_ceiling = float(min_ceiling)
        self.max_mean_mult = float(max_mean_mult)
        self.max_valid_norm = float(max_valid_norm) if max_valid_norm is not None else None
        self.mean = 0.0
        self.var = 0.0
        self.count = 0

    def __call__(
        self, parameters: Iterable[nn.Parameter], precomputed_norm: float | None = None
    ) -> float:
        grads = [p.grad.detach() for p in parameters if p.requires_grad and p.grad is not None]
        if not grads:
            return 0.0
        if precomputed_norm is None:
            norms = torch._foreach_norm(grads)
            norm = float(torch.linalg.vector_norm(torch.stack(norms)).item())
        else:
            norm = float(precomputed_norm)
        if not math.isfinite(norm) or (self.max_valid_norm is not None and norm > self.max_valid_norm):
            torch._foreach_zero_(grads)
            return norm

        if self.count < self.warmup:
            limit = self.warmup_max_norm
        else:
            std = math.sqrt(max(self.var, 0.0))
            z_lim = self.mean + self.threshold * std
            hard_cap = max(self.max_mean_mult * self.mean, self.min_ceiling)
            limit = min(z_lim, hard_cap) if z_lim > 0.0 else hard_cap

        if limit > 0.0 and norm > limit:
            torch._foreach_mul_(grads, limit / (norm + 1e-6))

        obs = min(norm, limit) if limit > 0.0 else norm
        if self.count == 0:
            self.mean = obs
            self.var = 0.0
        else:
            delta = obs - self.mean
            self.mean = self.alpha * self.mean + (1.0 - self.alpha) * obs
            self.var = self.alpha * self.var + (1.0 - self.alpha) * (delta * delta)
        self.count += 1
        return norm

    def state_dict(self) -> dict[str, float | int]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = int(state["count"])
