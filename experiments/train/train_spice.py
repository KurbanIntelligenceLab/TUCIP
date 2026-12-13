"""
trainer_spice.py: Train & evaluate 5.0M TUCIP (ASGFMultiMolV10) on the 10-element
SPICE-50k organic & biomolecular benchmark (47,500 train / 2,500 molecule-disjoint val,
split_seed=123; 50,195 held-out test conformations across all 7 official SPICE-MACE-OFF subsets).

Protocol:
  - Strict float32 forward/autograd precision (allow_tf32 = False) with float64 10-element
    per-atom least-squares atomic references fit exclusively on the 47,500 training frames.
  - Pre-training O(3)/SE(3) proper (det=+1) and improper (det=-1) equivariance + 100% active
    gradient audits across all 10 SPICE elements (H, C, N, O, F, P, S, Cl, Br, I).
  - Symmetry-safe multipole normalization (eps_vq=0.025, inv_norm_eps=1e-4) preventing
    tetrahedral (Td) / centrosymmetric zero-multipole Jacobian blowup, paired with
    WinsorizedZScoreGradClipper (Seetharaman et al. 2020 AutoClip) and SPICE-tuned 265k-step
    multi-molecule schedule (recipe='spice_v10_opt').
  - Resumable atomic checkpointing (checkpoints/last.pt, checkpoints/best.pt), multi-epoch EMA
    averaging (0.9998 -> 0.9995) + size-extensive per-atom bias calibration, and 7-panel test
    evaluation against published MACE-OFF23 baselines (Kovacs et al., J. Am. Chem. Soc. 2025).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
from typing import Iterable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from tucip.common import (
    EMA,
    EV_TO_MEV,
    PlateauStopper,
    get_output_dir,
)
from tucip.data.spice import (
    ASGFMultiMolV10,
    DEFAULT_SPICE_CACHE_DIR,
    DEFAULT_SPICE_DATA_ROOT,
    DEFAULT_SPICE_FULL_CACHE_DIR,
    DEFAULT_SPICE_OFFICIAL_SPLIT_JSON,
    DistributedSPICEBatchSampler,
    MACE_OFF23_PUBLISHED_951K_MAE,
    MaxAtomsBatchSampler,
    SPICE_SUBSETS,
    collate_packed_spice,
    compute_spice_loss,
    evaluate_spice_dataset_ddp,
    evaluate_spice_loader,
    evaluate_spice_test_panels,
    load_spice50k_cached,
    load_spice_full951k_cached,
    prepare_spice50k_cache,
    prepare_spice_full951k_cache,
    verify_nonzero_gradients_multimol,
    verify_o3_equivariance_multimol_v10,
)
from tucip.training import (
    atomic_torch_save,
    build_weight_decay_groups,
    parameter_absmax,
    resolve_recipe_defaults,
    resolve_stage2_energy_mult,
)


class WinsorizedZScoreGradClipper:
    """
    Outlier-proof adaptive z-score gradient clipper for large multi-molecule datasets:
      - Clips raw parameter gradient norm to limit = min(mean + threshold * std, max(5 * mean, min_ceiling)).
      - Updates EMA running mean and variance using the WINSORIZED norm min(norm, limit) rather than
        the unclipped norm, preventing a single spiky molecular geometry from inflating variance and
        disabling clipping on subsequent steps.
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


def resolve_spice_recipe(
    recipe: str,
    lr: float | None,
    scheduler_type: str | None,
    ema_decay: float | None,
    energy_loss_kind: str | None,
    force_loss_kind: str | None,
    lambda_e: float | None,
    lambda_f: float | None,
    stage2_energy_mult: float | None,
) -> tuple[float, str, float, str, str, float, float, float]:
    if recipe == "spice_v10_opt":
        d_lr, d_sched, d_ema = 6.0e-4, "cosine", 0.9998
        d_eloss, d_floss, d_le, d_lf = "smooth_l1", "vec_charbonnier", 2.0, 200.0
        d_s2 = 4.0
        return (
            d_lr if lr is None else lr,
            d_sched if scheduler_type is None else scheduler_type,
            d_ema if ema_decay is None else ema_decay,
            d_eloss if energy_loss_kind is None else energy_loss_kind,
            d_floss if force_loss_kind is None else force_loss_kind,
            d_le if lambda_e is None else lambda_e,
            d_lf if lambda_f is None else lambda_f,
            d_s2 if stage2_energy_mult is None else float(stage2_energy_mult),
        )
    lr_v, sc_v, em_v, el_v, fl_v, le_v, lf_v = resolve_recipe_defaults(
        recipe=recipe,
        lr=lr,
        scheduler_type=scheduler_type,
        ema_decay=ema_decay,
        energy_loss_kind=energy_loss_kind,
        force_loss_kind=force_loss_kind,
        lambda_e=lambda_e,
        lambda_f=lambda_f,
    )
    s2_v = resolve_stage2_energy_mult(recipe, stage2_energy_mult)
    return lr_v, sc_v, em_v, el_v, fl_v, le_v, lf_v, s2_v


def _state_dict_is_finite(sd: dict[str, torch.Tensor]) -> bool:
    for v in sd.values():
        if torch.is_floating_point(v) and not bool(torch.isfinite(v).all().item()):
            return False
    return True


def run_multimol_startup_audits(model: ASGFMultiMolV10, device: torch.device) -> dict[str, float | int]:
    o3_stats = verify_o3_equivariance_multimol_v10(model, device=device, atol=1e-4)
    n_active_tensors = verify_nonzero_gradients_multimol(model, device=device)
    print(
        f"[Multi-Mol O(3) & 10-Element Gradient Audit | direct_forces={model.direct_forces} | eps_vq={model.eps_vq:g}] "
        f"det=+1 (E={o3_stats['energy_err_proper']:.2e}, F={o3_stats['force_err_proper']:.2e}) | "
        f"det=-1 (E={o3_stats['energy_err_improper']:.2e}, F={o3_stats['force_err_improper']:.2e}) | "
        f"Active grad tensors verified: {n_active_tensors}",
        flush=True,
    )
    return {**o3_stats, "active_grad_tensors": n_active_tensors}


def calibrate_ema_spice_bias(
    model: ASGFMultiMolV10,
    ema: EMA,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = 40,
    calibrate_live: bool = True,
) -> float:
    if "energy_bias" not in ema.shadow:
        return 0.0
    if calibrate_live:
        model.calibrate_energy_bias_packed(loader, device=device, max_batches=max_batches)

    with ema.averaged(model):
        offset = model.calibrate_energy_bias_packed(loader, device=device, max_batches=max_batches)
        calibrated_bias = model.energy_bias.detach().clone()

    if bool(torch.isfinite(calibrated_bias).all().item()):
        ema.shadow["energy_bias"].copy_(calibrated_bias)
    return float(offset)


def train_spice(
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    cache_dir: Path = DEFAULT_SPICE_CACHE_DIR,
    output_dir: Path = get_output_dir("spice50k"),
    seed: int = 0,
    split_seed: int = 123,
    hidden_dim: int = 196,
    num_vec_channels: int = 72,
    num_quad_channels: int = 32,
    k_bond_splats: int = 1,
    num_layers: int = 6,
    d_edge: int = 64,
    d_bond_vec: int = 16,
    num_fourier_shells: int = 8,
    num_radial: int = 32,
    num_heads: int = 4,
    d_ffn: int = 201,
    r_max: float = 5.5,
    r0: float = 0.06,
    r0_intra: float = 0.25,
    max_shift: float = 0.50,
    eps_vq: float = 0.025,
    inv_norm_eps: float = 1e-4,
    long_range: bool = True,
    readout_linear_mix: float = 0.15,
    covalent_core: bool = True,
    core_alpha_sr: float = 0.78,
    core_scale: float = 0.60,
    direct_forces: bool = False,
    checkpoint_blocks: bool = False,
    dropout: float = 0.0,
    layer_drop: float = 0.0,
    max_atoms: int = 600,
    eval_max_atoms: int = 1024,
    max_graphs: int = 64,
    num_workers: int = 2,
    epochs: int = 100,
    schedule_epochs: int | None = None,
    recipe: str = "spice_v10_opt",
    stage2_energy_mult: float | None = None,
    stage2_fraction: float = 0.20,
    lr: float | None = None,
    restart_lr_scale: float = 0.25,
    weight_decay: float = 1e-3,
    scheduler_type: str | None = None,
    warmup_epochs: int = 2,
    ema_decay: float | None = None,
    stage2_ema_decay: float = 0.9995,
    energy_loss_kind: str | None = None,
    force_loss_kind: str | None = None,
    smooth_l1_beta: float = 0.0015,
    force_charbonnier_eps: float = 0.0015,
    force_huber_delta: float = 0.02,
    lambda_e: float | None = None,
    lambda_f: float | None = None,
    grad_clip: float = 2.5,
    plateau_factor: float = 0.8,
    plateau_patience: int = 10,
    plateau_threshold: float = 1e-3,
    plateau_min_lr: float = 5e-6,
    max_train_batches: int | None = None,
    log_interval: int = 250,
    evaluate_test: bool = True,
    eval_only: bool = False,
    resume: bool = False,
    device_str: str | None = None,
) -> dict:
    (
        lr_val,
        sched_val,
        ema_val,
        eloss_val,
        floss_val,
        le_val,
        lf_val,
        s2_mult,
    ) = resolve_spice_recipe(
        recipe=recipe,
        lr=lr,
        scheduler_type=scheduler_type,
        ema_decay=ema_decay,
        energy_loss_kind=energy_loss_kind,
        force_loss_kind=force_loss_kind,
        lambda_e=lambda_e,
        lambda_f=lambda_f,
        stage2_energy_mult=stage2_energy_mult,
    )
    sched_total_epochs = int(schedule_epochs) if schedule_epochs is not None else int(epochs)
    s2_start_epoch = (
        int(round(sched_total_epochs * (1.0 - stage2_fraction))) + 1
        if s2_mult > 1.0
        else (sched_total_epochs + 1)
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(output_dir) / f"spice50k_seed{seed}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading SPICE-50k cached shards (split_seed={split_seed}) from {cache_dir} on {device}...",
        flush=True,
    )
    train_set, val_set, refs, manifest, test_all_npz = load_spice50k_cached(
        cache_dir=Path(cache_dir),
        data_root=Path(data_root),
        split_seed=split_seed,
        verify_hashes=True,
    )
    ref_atoms = float(manifest.get("mean_train_atoms", 32.0))

    (run_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in manifest.items()
                if k != "embedded_mace_off23_test_metrics"
            },
            indent=2,
        )
    )
    (run_dir / "reference_energies.json").write_text(json.dumps(refs.to_dict(), indent=2))

    pin = device.type == "cuda"
    nw = int(num_workers) if device.type == "cuda" else 0
    train_sampler = MaxAtomsBatchSampler(
        train_set.atom_counts, max_atoms=max_atoms, max_graphs=max_graphs, shuffle=True, seed=seed
    )
    calib_sampler = MaxAtomsBatchSampler(
        train_set.atom_counts, max_atoms=eval_max_atoms, max_graphs=max_graphs, shuffle=False, seed=seed
    )
    val_sampler = MaxAtomsBatchSampler(
        val_set.atom_counts, max_atoms=eval_max_atoms, max_graphs=max_graphs, shuffle=False, seed=seed
    )

    train_loader = DataLoader(
        train_set,
        batch_sampler=train_sampler,
        collate_fn=collate_packed_spice,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=(nw > 0),
    )
    calib_loader = DataLoader(
        train_set,
        batch_sampler=calib_sampler,
        collate_fn=collate_packed_spice,
        num_workers=0,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_set,
        batch_sampler=val_sampler,
        collate_fn=collate_packed_spice,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=(nw > 0),
    )

    model = ASGFMultiMolV10(
        hidden_dim=hidden_dim,
        num_vec_channels=num_vec_channels,
        num_quad_channels=num_quad_channels,
        k_bond_splats=k_bond_splats,
        num_layers=num_layers,
        d_edge=d_edge,
        d_bond_vec=d_bond_vec,
        num_fourier_shells=num_fourier_shells,
        num_radial=num_radial,
        num_heads=num_heads,
        d_ffn=d_ffn,
        r_max=r_max,
        r0=r0,
        r0_intra=r0_intra,
        max_shift=max_shift,
        long_range=long_range,
        readout_linear_mix=readout_linear_mix,
        covalent_core=covalent_core,
        core_alpha_sr=core_alpha_sr,
        core_scale=core_scale,
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
        direct_forces=direct_forces,
        checkpoint_blocks=checkpoint_blocks,
        dropout=dropout,
        layer_drop=layer_drop,
        scale_bias_per_atom=True,
        eps_vq=eps_vq,
        inv_norm_eps=inv_norm_eps,
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_allocated = sum(p.numel() for p in model.parameters())
    print(
        f"ASGFMultiMolV10 initialized (SPICE-50k: {len(train_set):,} train / {len(val_set):,} val frames, "
        f"mean_atoms={ref_atoms:.1f}, max_atoms={max_atoms} -> ~{len(train_sampler):,} batches/ep): "
        f"hidden_dim={hidden_dim}, vec={num_vec_channels}, quad={num_quad_channels}, eps_vq={eps_vq:g}, "
        f"direct_forces={model.direct_forces} | "
        f"Participating trainable params: {n_trainable:,} (Allocated: {n_allocated:,}) | "
        f"Recipe='{recipe}' (lr={lr_val:.1e}, wd={weight_decay:g}, sched={sched_val}/{sched_total_epochs}ep, "
        f"ema={ema_val:g}->{min(ema_val, stage2_ema_decay):g}, "
        f"E={eloss_val}*{le_val:g} [s2 x{s2_mult:g}@{s2_start_epoch}], F={floss_val}*{lf_val:g})",
        flush=True,
    )

    audit_stats = run_multimol_startup_audits(model, device)

    param_groups = (
        build_weight_decay_groups(model, weight_decay)
        if weight_decay > 0.0
        else [p for p in model.parameters() if p.requires_grad]
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr_val,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        fused=(device.type == "cuda"),
    )
    if sched_val == "cosine":
        warm = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.02, end_factor=1.0, total_iters=max(warmup_epochs, 1)
        )
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(sched_total_epochs - warmup_epochs, 1), eta_min=plateau_min_lr
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cos], milestones=[warmup_epochs])
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=plateau_factor,
            patience=plateau_patience,
            threshold=plateau_threshold,
            min_lr=plateau_min_lr,
        )

    ema = EMA(model, decay=ema_val, warmup=True)
    clipper = WinsorizedZScoreGradClipper(threshold=grad_clip, alpha=0.99, warmup=25)
    stopper = PlateauStopper()

    start_epoch = 1
    best_val_force_mae_mev = float("inf")
    best_val_force_rmse_mev = float("inf")
    best_val_energy_mae_pa = float("inf")
    best_val_energy_mae_mev = float("inf")
    best_val_score_mev = float("inf")
    best_epoch = 0
    diverged_epochs = 0
    divergence_captured = False
    elapsed_prior = 0.0
    history: list[dict] = []

    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    log_path = run_dir / "training_log.json"

    if resume and last_ckpt_path.exists():
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        ema.load_state_dict(ck["ema"], model=model)
        clipper.load_state_dict(ck["clipper"])
        stopper = PlateauStopper(**ck["stopper"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_force_mae_mev = float(ck["best_val_force_mae_mev"])
        best_val_force_rmse_mev = float(ck.get("best_val_force_rmse_mev", best_val_force_mae_mev))
        best_val_energy_mae_pa = float(ck.get("best_val_energy_mae_mev_per_atom", float("inf")))
        best_val_energy_mae_mev = float(ck.get("best_val_energy_mae_mev", float("inf")))
        best_val_score_mev = float(
            ck.get("best_val_score_mev", best_val_force_mae_mev + (0.10 * ref_atoms) * best_val_energy_mae_pa)
        )
        best_epoch = int(ck["best_epoch"])
        diverged_epochs = int(ck.get("diverged_epochs", 0))
        elapsed_prior = float(ck.get("elapsed_seconds", 0.0))
        history = list(ck.get("history", []))
        if history:
            ema.num_updates = sum(int(r.get("updates", 0)) for r in history)

        old_cos_finished = False
        if sched_val == "cosine" and "scheduler" in ck and "_schedulers" in ck["scheduler"]:
            cos_sched = ck["scheduler"]["_schedulers"][-1]
            if cos_sched.get("last_epoch", 0) >= cos_sched.get("T_max", float("inf")):
                old_cos_finished = True

        if old_cos_finished and epochs >= start_epoch:
            ema.copy_to(model)
            clipper = WinsorizedZScoreGradClipper(threshold=grad_clip, alpha=0.99, warmup=25)
            restart_lr = max(lr_val * restart_lr_scale, plateau_min_lr * 2.0)
            for pg in optimizer.param_groups:
                pg["lr"] = restart_lr
                pg["initial_lr"] = restart_lr
            rem_epochs = epochs - start_epoch + 1
            warm_iters = min(5, max(1, rem_epochs // 10))
            cos_iters = max(1, rem_epochs - warm_iters)
            warm = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.02, end_factor=1.0, total_iters=warm_iters
            )
            cos = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cos_iters, eta_min=plateau_min_lr
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cos], milestones=[warm_iters])
        else:
            scheduler.load_state_dict(ck["scheduler"])

        print(
            f"Resumed SPICE-50k seed {seed} from epoch {start_epoch - 1} "
            f"(best val F={best_val_force_mae_mev:.2f} meV/A, E={best_val_energy_mae_pa:.3f} meV/atom @ ep {best_epoch})",
            flush=True,
        )

    model_config = {
        "dataset": "spice50k",
        "model_version": "v10",
        "seed": seed,
        "split_seed": split_seed,
        "recipe": recipe,
        "epochs": epochs,
        "schedule_epochs": sched_total_epochs,
        "stage2_energy_mult": s2_mult,
        "stage2_start_epoch": s2_start_epoch,
        "hidden_dim": hidden_dim,
        "num_vec_channels": num_vec_channels,
        "num_quad_channels": num_quad_channels,
        "k_bond_splats": k_bond_splats,
        "num_layers": num_layers,
        "d_edge": d_edge,
        "d_bond_vec": d_bond_vec,
        "num_fourier_shells": num_fourier_shells,
        "num_radial": num_radial,
        "num_heads": num_heads,
        "d_ffn": d_ffn,
        "r_max": r_max,
        "r0": r0,
        "r0_intra": r0_intra,
        "max_shift": max_shift,
        "eps_vq": eps_vq,
        "inv_norm_eps": inv_norm_eps,
        "long_range": long_range,
        "readout_linear_mix": readout_linear_mix,
        "covalent_core": covalent_core,
        "core_alpha_sr": core_alpha_sr,
        "core_scale": core_scale,
        "direct_forces": direct_forces,
        "checkpoint_blocks": checkpoint_blocks,
        "scale_bias_per_atom": True,
        "max_atoms": max_atoms,
        "max_graphs": max_graphs,
        "weight_decay": weight_decay,
        "lr": lr_val,
        "min_lr": plateau_min_lr,
        "scheduler": sched_val,
        "warmup_epochs": warmup_epochs,
        "ema_decay": ema_val,
        "stage2_ema_decay": stage2_ema_decay,
        "grad_clipper": "winsorized_zscore",
        "energy_loss_kind": eloss_val,
        "force_loss_kind": floss_val,
        "smooth_l1_beta": smooth_l1_beta,
        "force_charbonnier_eps": force_charbonnier_eps,
        "lambda_e": le_val,
        "lambda_f": lf_val,
        "ref_atoms": ref_atoms,
        "n_trainable_params": n_trainable,
        "n_allocated_params": n_allocated,
        "startup_audits": audit_stats,
    }

    scale_mev = refs.residual_std * EV_TO_MEV
    run_t0 = time.monotonic()

    if not eval_only:
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.monotonic()
            train_sampler.set_epoch(epoch)
            n_batches_ep = len(train_sampler)
            if max_train_batches is not None:
                n_batches_ep = min(n_batches_ep, int(max_train_batches))

            in_stage2 = epoch >= s2_start_epoch
            cur_le = le_val * (s2_mult if in_stage2 else 1.0)
            ema.decay = min(ema_val, stage2_ema_decay) if in_stage2 else ema_val
            if in_stage2 and epoch == s2_start_epoch:
                print(
                    f"[Stage 2 Energy Reweighting] Epoch {epoch}/{sched_total_epochs}: "
                    f"lambda_e {le_val:g} -> {cur_le:g} (x{s2_mult:g}), ema_decay -> {ema.decay:g}",
                    flush=True,
                )

            model.train()
            total_graphs = 0
            total_force_comp = 0
            e_pa_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
            e_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
            f_sq_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
            f_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
            nonfinite_batches = 0
            consec_nonfinite = 0
            updates = 0
            recovery_event = None

            for step_idx, batch in enumerate(train_loader):
                if max_train_batches is not None and step_idx >= max_train_batches:
                    break

                R = batch["R"].to(device, non_blocking=True)
                Z = batch["Z"].to(device, non_blocking=True)
                atom_batch = batch["atom_batch"].to(device, non_blocking=True)
                n_atoms = batch["n_atoms"].to(device, non_blocking=True)
                E_std_ref = batch["E_std"].to(device, non_blocking=True)
                F_std_ref = batch["F_std"].to(device, non_blocking=True)
                B = int(n_atoms.numel())

                optimizer.zero_grad(set_to_none=True)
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

                loss = compute_spice_loss(
                    E_std_pred=E_std_pred,
                    E_std_ref=E_std_ref,
                    n_atoms=n_atoms,
                    F_std_pred=F_std_pred,
                    F_std_ref=F_std_ref,
                    energy_loss_kind=eloss_val,
                    force_loss_kind=floss_val,
                    smooth_l1_beta=smooth_l1_beta,
                    force_charbonnier_eps=force_charbonnier_eps,
                    force_huber_delta=force_huber_delta,
                    lambda_e=cur_le,
                    lambda_f=lf_val,
                    ref_atoms=ref_atoms,
                )

                if not bool(torch.isfinite(loss).item()):
                    nonfinite_batches += 1
                    consec_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    grad_norm = clipper(model.parameters())
                    if math.isfinite(grad_norm):
                        optimizer.step()
                        ema.update(model)
                        updates += 1
                        consec_nonfinite = 0

                        de_std = E_std_pred.detach().double() - E_std_ref.double()
                        de_pa_std = de_std / n_atoms.double().clamp(min=1.0)
                        df_std = F_std_pred.detach().double() - F_std_ref.double()
                        total_graphs += B
                        total_force_comp += int(F_std_ref.numel())
                        e_pa_abs_std_gpu += de_pa_std.abs().sum()
                        e_abs_std_gpu += de_std.abs().sum()
                        f_sq_std_gpu += df_std.square().sum()
                        f_abs_std_gpu += df_std.abs().sum()
                    else:
                        nonfinite_batches += 1
                        consec_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)

                if consec_nonfinite >= 5:
                    if _state_dict_is_finite(ema.shadow):
                        ema.copy_to(model)
                        recovery_event = "mid_epoch_ema_restore_lr_x0.7"
                    elif best_ckpt_path.exists():
                        bck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                        model.load_state_dict(bck["model"], strict=True)
                        ema.load_state_dict(bck["model"], model=model)
                        recovery_event = "mid_epoch_best_restore_lr_x0.7"
                    for group in optimizer.param_groups:
                        group["lr"] = max(group["lr"] * 0.7, plateau_min_lr)
                    consec_nonfinite = 0
                    print(f"[Recovery] {recovery_event} triggered at epoch {epoch} step {step_idx + 1}", flush=True)

                if log_interval > 0 and (step_idx + 1) % log_interval == 0:
                    elapsed_ep = time.monotonic() - t0
                    cur_f_mae = (float(f_abs_std_gpu.item()) / max(total_force_comp, 1)) * scale_mev
                    cur_e_pa = (float(e_pa_abs_std_gpu.item()) / max(total_graphs, 1)) * scale_mev
                    print(
                        f"  [Ep {epoch:03d}/{epochs:03d} | step {step_idx + 1:4d}/{n_batches_ep:4d}] "
                        f"running train E={cur_e_pa:.3f} meV/atom, F={cur_f_mae:.2f} meV/A, "
                        f"gnorm_mean={clipper.mean:.1f}, nf={nonfinite_batches} ({elapsed_ep:.1f}s)",
                        flush=True,
                    )

            e_pa_abs_sum = float(e_pa_abs_std_gpu.item())
            e_abs_sum = float(e_abs_std_gpu.item())
            f_sq_sum = float(f_sq_std_gpu.item())
            f_abs_sum = float(f_abs_std_gpu.item())

            train_e_pa_mae_mev = (e_pa_abs_sum / max(total_graphs, 1)) * scale_mev
            train_e_mae_mev = (e_abs_sum / max(total_graphs, 1)) * scale_mev
            train_f_mae_mev = (f_abs_sum / max(total_force_comp, 1)) * scale_mev
            train_loss = (e_pa_abs_sum / max(total_graphs, 1)) + 1000.0 * (f_sq_sum / max(total_force_comp, 1))

            prev_train_loss = history[-1]["train_loss"] if history else None
            loss_blowup = (
                prev_train_loss is not None
                and math.isfinite(prev_train_loss)
                and prev_train_loss > 0
                and (not math.isfinite(train_loss) or train_loss > 10.0 * prev_train_loss)
            )
            if (updates == 0 or loss_blowup) and not divergence_captured:
                divergence_captured = True
                dump_path = ckpt_dir / f"diverged_ep{epoch:04d}.pt"
                atomic_torch_save(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "prev_train_loss": prev_train_loss,
                        "updates": updates,
                        "nonfinite_batches": nonfinite_batches,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "clipper": clipper.state_dict(),
                        "ema": ema.state_dict(),
                        "config": model_config,
                    },
                    dump_path,
                )
                print(
                    f"[Divergence] Epoch {epoch}: train loss {train_loss:.4g} (prev {prev_train_loss}), "
                    f"updates={updates}, nonfinite={nonfinite_batches}. Saved {dump_path}",
                    flush=True,
                )

            if updates == 0:
                if _state_dict_is_finite(ema.shadow):
                    ema.copy_to(model)
                elif best_ckpt_path.exists():
                    bck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                    model.load_state_dict(bck["model"], strict=True)
                    ema.load_state_dict(bck["model"], model=model)
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"] * 0.8, plateau_min_lr)
                recovery_event = "nonfinite_epoch_lr_x0.8"

            calib_batches = min(40, max_train_batches) if max_train_batches is not None else 40
            calibrate_ema_spice_bias(model, ema, calib_loader, device=device, max_batches=calib_batches)

            with ema.averaged(model):
                val_metrics = evaluate_spice_loader(model, val_loader, refs, device)

            val_f_std = float(val_metrics["force_mae_std"])
            prev_lr = optimizer.param_groups[0]["lr"]
            if sched_val == "cosine":
                scheduler.step()
                if math.isfinite(val_f_std):
                    diverged_epochs = 0
                else:
                    diverged_epochs += 1
            elif math.isfinite(val_f_std):
                scheduler.step(val_f_std)
                lr_reduced = optimizer.param_groups[0]["lr"] < prev_lr
                stopper.observe(val_f_std, min_delta=plateau_threshold, lr_reduced=lr_reduced)
                diverged_epochs = 0
            else:
                diverged_epochs += 1

            if diverged_epochs >= 3:
                print(
                    f"[Recovery] 3 consecutive non-finite validations at epoch {epoch}. Restoring & cutting LR...",
                    flush=True,
                )
                if _state_dict_is_finite(ema.shadow):
                    ema.copy_to(model)
                elif best_ckpt_path.exists():
                    bck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                    model.load_state_dict(bck["model"], strict=True)
                    ema.load_state_dict(bck["model"], model=model)
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"] * 0.5, plateau_min_lr)
                diverged_epochs = 0
                recovery_event = "nonfinite_val_lr_x0.5"

            val_score_mev = float(val_metrics["force_mae_mev"]) + (0.10 * ref_atoms) * float(
                val_metrics["energy_mae_mev_per_atom"]
            )
            if val_score_mev < best_val_score_mev and int(val_metrics["n_nonfinite"]) == 0:
                best_val_force_mae_mev = float(val_metrics["force_mae_mev"])
                best_val_force_rmse_mev = float(val_metrics["force_rmse_mev"])
                best_val_energy_mae_pa = float(val_metrics["energy_mae_mev_per_atom"])
                best_val_energy_mae_mev = float(val_metrics["energy_mae_mev"])
                best_val_score_mev = val_score_mev
                best_epoch = epoch
                with ema.averaged(model):
                    atomic_torch_save(
                        {
                            "epoch": epoch,
                            "best_epoch": best_epoch,
                            "best_val_force_mae_mev": best_val_force_mae_mev,
                            "best_val_force_rmse_mev": best_val_force_rmse_mev,
                            "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                            "best_val_energy_mae_mev": best_val_energy_mae_mev,
                            "best_val_score_mev": best_val_score_mev,
                            "model": model.state_dict(),
                            "val_metrics": val_metrics,
                            "refs": refs.to_dict(),
                            "config": model_config,
                        },
                        best_ckpt_path,
                    )

            dt_ep = time.monotonic() - t0
            total_elapsed = elapsed_prior + (time.monotonic() - run_t0)
            cur_lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": train_loss,
                "train_energy_mae_mev_per_atom": train_e_pa_mae_mev,
                "train_energy_mae_mev": train_e_mae_mev,
                "train_force_mae_mev": train_f_mae_mev,
                "val_loss": float(val_metrics["loss"]),
                "val_energy_mae_mev_per_atom": float(val_metrics["energy_mae_mev_per_atom"]),
                "val_energy_rmse_mev_per_atom": float(val_metrics["energy_rmse_mev_per_atom"]),
                "val_energy_mae_mev": float(val_metrics["energy_mae_mev"]),
                "val_energy_rmse_mev": float(val_metrics["energy_rmse_mev"]),
                "val_force_mae_mev": float(val_metrics["force_mae_mev"]),
                "val_force_rmse_mev": float(val_metrics["force_rmse_mev"]),
                "val_nonfinite": int(val_metrics["n_nonfinite"]),
                "best_val_force_mae_mev": best_val_force_mae_mev,
                "best_val_force_rmse_mev": best_val_force_rmse_mev,
                "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                "best_val_energy_mae_mev": best_val_energy_mae_mev,
                "best_val_score_mev": best_val_score_mev,
                "best_epoch": best_epoch,
                "updates": updates,
                "nonfinite_batches": nonfinite_batches,
                "recovery": recovery_event,
                "grad_norm_mean": clipper.mean,
                "param_absmax": parameter_absmax(model),
                "epoch_seconds": dt_ep,
            }
            history.append(row)

            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema.state_dict(),
                    "clipper": clipper.state_dict(),
                    "stopper": asdict(stopper),
                    "best_val_force_mae_mev": best_val_force_mae_mev,
                    "best_val_force_rmse_mev": best_val_force_rmse_mev,
                    "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                    "best_val_energy_mae_mev": best_val_energy_mae_mev,
                    "best_val_score_mev": best_val_score_mev,
                    "best_epoch": best_epoch,
                    "diverged_epochs": diverged_epochs,
                    "elapsed_seconds": total_elapsed,
                    "history": history,
                    "refs": refs.to_dict(),
                    "config": model_config,
                },
                last_ckpt_path,
            )

            log_payload = {
                **model_config,
                "best_epoch": best_epoch,
                "best_val_force_mae_mev": best_val_force_mae_mev,
                "best_val_force_rmse_mev": best_val_force_rmse_mev,
                "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                "best_val_energy_mae_mev": best_val_energy_mae_mev,
                "best_val_score_mev": best_val_score_mev,
                "elapsed_seconds": total_elapsed,
                "history": history,
            }
            tmp_log = log_path.with_name(".training_log.json.tmp")
            tmp_log.write_text(json.dumps(log_payload, indent=2))
            tmp_log.replace(log_path)

            print(
                f"Ep {epoch:03d}/{epochs:03d} | lr={cur_lr:.2e} | "
                f"Tr E={train_e_pa_mae_mev:.3f} meV/at ({train_e_mae_mev:.2f} meV) F={train_f_mae_mev:.2f} | "
                f"Val E={val_metrics['energy_mae_mev_per_atom']:.3f} meV/at ({val_metrics['energy_mae_mev']:.2f} meV) "
                f"F={val_metrics['force_mae_mev']:.2f} (RMSE {val_metrics['force_rmse_mev']:.2f}) | "
                f"Best={best_val_force_mae_mev:.2f} / {best_val_energy_mae_pa:.3f}@ep{best_epoch} | "
                f"nf={nonfinite_batches} | {dt_ep:.1f}s",
                flush=True,
            )

    panel_results = None
    if evaluate_test and best_ckpt_path.exists():
        best_ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ck["model"], strict=True)
        print(
            f"\nEvaluating best EMA checkpoint (ep {best_ck['best_epoch']}) across all 7 SPICE held-out panels "
            f"({manifest['n_test']:,} frames)...",
            flush=True,
        )
        t_eval = time.monotonic()
        panels = evaluate_spice_test_panels(
            model=model,
            test_all_npz=test_all_npz,
            refs=refs,
            device=device,
            max_atoms=eval_max_atoms,
            max_graphs=max_graphs,
        )
        dt_eval = time.monotonic() - t_eval

        embedded_mace = manifest.get("embedded_mace_off23_test_metrics", {})
        panel_results = {
            "dataset": "spice50k",
            "train_frames": len(train_set),
            "val_frames": len(val_set),
            "test_frames": manifest["n_test"],
            "model_version": "v10",
            "k_bond_splats": int(k_bond_splats),
            "d_ffn": int(d_ffn),
            "seed": seed,
            "split_seed": split_seed,
            "best_epoch": int(best_ck["best_epoch"]),
            "n_trainable_params": n_trainable,
            "n_allocated_params": n_allocated,
            "eval_seconds": dt_eval,
            "panels": panels,
            "embedded_mace_off23_951k_reference": embedded_mace,
            "published_mace_off23_951k_table1_mae": MACE_OFF23_PUBLISHED_951K_MAE,
        }
        (run_dir / "panel_results.json").write_text(json.dumps(panel_results, indent=2))

        print(f"\n=== SPICE-50k Held-Out 7-Panel Results (Seed {seed}, Best Ep {best_ck['best_epoch']}, {dt_eval:.1f}s) ===")
        for sname in (*SPICE_SUBSETS, "overall_all_50k", "macro_7panel_mean"):
            if sname not in panels:
                continue
            p = panels[sname]
            mref = embedded_mace.get(sname, {})
            m_str = (
                f" | MACE-OFF23(951k): {mref['energy_mae_mev_per_atom']:.2f} meV/at, {mref['force_mae_mev_per_ang']:.2f} meV/A"
                if "energy_mae_mev_per_atom" in mref
                else ""
            )
            n_lbl = f"n={p.get('n_test', p.get('n_panels', 0)):5d}"
            print(
                f"  {sname:22s} ({n_lbl}, nf={p['n_nonfinite']}): "
                f"E MAE={p['energy_mae_mev_per_atom']:.3f} meV/at ({p['energy_mae_mev']:.2f} meV), "
                f"F MAE={p['force_mae_mev_per_ang']:.2f} meV/A (RMSE {p['force_rmse_mev_per_ang']:.2f}){m_str}",
                flush=True,
            )

    return {
        "best_epoch": best_epoch,
        "best_val_force_mae_mev": best_val_force_mae_mev,
        "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
        "panel_results": panel_results,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train TUCIP (ASGFMultiMolV10) on SPICE-50k or Full 951k SPICE")
    ap.add_argument("--mode", type=str, default="spice50k", choices=("spice50k", "full951k"))
    ap.add_argument("--data-root", type=Path, default=DEFAULT_SPICE_DATA_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--official-split-json", type=Path, default=DEFAULT_SPICE_OFFICIAL_SPLIT_JSON)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--prepare-only", action="store_true", help="Build and verify cache shards then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=123)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--schedule-epochs", type=int, default=None)
    ap.add_argument("--recipe", type=str, default="spice_v10_opt")
    ap.add_argument("--k-bond-splats", type=int, default=1)
    ap.add_argument("--d-ffn", type=int, default=None)
    ap.add_argument("--sampler-k-bond-splats", type=int, default=None)
    ap.add_argument("--microbatch-splits", type=int, default=1)
    ap.add_argument("--eps-vq", type=float, default=0.025)
    ap.add_argument("--inv-norm-eps", type=float, default=1e-4)
    ap.add_argument("--cov-s-cap", type=float, default=None)
    ap.add_argument("--full-norm-mix", type=float, default=None)
    ap.add_argument("--readout-gate", type=str, default="swiglu", choices=("swiglu", "sigmoid_glu", "silu_sum"))
    ap.add_argument("--max-atoms", type=int, default=None)
    ap.add_argument("--eval-max-atoms", type=int, default=None)
    ap.add_argument("--max-splat-pairs", type=int, default=105_000)
    ap.add_argument("--eval-max-splat-pairs", type=int, default=130_000)
    ap.add_argument("--max-graphs", type=int, default=68)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-start-lr", type=float, default=None)
    ap.add_argument("--cycle-start-epoch", type=int, default=1)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--warmup-epochs", type=float, default=None)
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--stage2-ema-decay", type=float, default=0.9995)
    ap.add_argument("--stage2-energy-mult", type=float, default=None)
    ap.add_argument("--stage2-fraction", type=float, default=0.20)
    ap.add_argument("--lambda-e", type=float, default=None)
    ap.add_argument("--lambda-f", type=float, default=None)
    ap.add_argument("--grad-clip", type=float, default=2.5)
    ap.add_argument("--max-valid-gnorm", type=float, default=1.0e7)
    ap.add_argument("--ckpt-every-steps", type=int, default=3500)
    ap.add_argument("--checkpoint-blocks", action="store_true")
    ap.add_argument("--direct-forces", action="store_true")
    ap.add_argument("--max-train-batches", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=250)
    ap.add_argument("--no-evaluate-test", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    return ap.parse_args()


def _recover_ema_and_clear_momentum(
    raw_model: nn.Module, ema: EMA, optimizer: torch.optim.Optimizer
) -> bool:
    if not _state_dict_is_finite(ema.shadow):
        return False
    with torch.no_grad():
        for name, p in raw_model.named_parameters():
            if name in ema.shadow:
                p.data.copy_(ema.shadow[name])
        for st in optimizer.state.values():
            if isinstance(st, dict):
                if "exp_avg" in st and torch.is_tensor(st["exp_avg"]):
                    st["exp_avg"].zero_()
                if "exp_avg_sq" in st and torch.is_tensor(st["exp_avg_sq"]):
                    if not bool(torch.isfinite(st["exp_avg_sq"]).all().item()):
                        st["exp_avg_sq"].zero_()
    return True


def _compute_step_lr(
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
    warmup_start_lr: float | None = None,
) -> float:
    if warmup_steps > 0 and global_step < warmup_steps:
        alpha = float(global_step + 1) / float(max(warmup_steps, 1))
        start_lr = (0.02 * peak_lr) if warmup_start_lr is None else float(warmup_start_lr)
        return start_lr + (peak_lr - start_lr) * alpha
    cos_steps = max(total_steps - warmup_steps, 1)
    prog = min(max(float(global_step - warmup_steps) / float(cos_steps), 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def train_spice_full951k_ddp(
    data_root: Path = DEFAULT_SPICE_DATA_ROOT,
    cache_dir: Path = DEFAULT_SPICE_FULL_CACHE_DIR,
    output_dir: Path = get_output_dir("spice"),
    seed: int = 0,
    split_seed: int = 123,
    epochs: int = 16,
    schedule_epochs: int | None = None,
    cycle_start_epoch: int = 1,
    warmup_epochs: float = 1.0,
    lr: float = 8.0e-4,
    min_lr: float = 1.0e-5,
    warmup_start_lr: float | None = None,
    weight_decay: float = 1.0e-3,
    ema_decay: float = 0.9998,
    stage2_ema_decay: float = 0.9995,
    stage2_energy_mult: float = 4.0,
    stage2_fraction: float = 0.20,
    lambda_e: float = 2.0,
    lambda_f: float = 200.0,
    k_bond_splats: int = 1,
    d_ffn: int | None = None,
    sampler_k_bond_splats: int | None = None,
    microbatch_splits: int = 1,
    eps_vq: float = 0.025,
    inv_norm_eps: float = 1e-4,
    cov_s_cap: float = 3.5,
    full_norm_mix: float = 0.15,
    readout_gate: str = "swiglu",
    max_atoms: int = 1300,
    eval_max_atoms: int = 1600,
    max_splat_pairs: int = 105_000,
    eval_max_splat_pairs: int = 130_000,
    max_graphs: int = 68,
    num_workers: int = 2,
    grad_clip: float = 2.5,
    max_valid_gnorm: float = 1.0e7,
    ckpt_every_steps: int = 3500,
    checkpoint_blocks: bool = False,
    direct_forces: bool = False,
    max_train_batches: int | None = None,
    log_interval: int = 250,
    evaluate_test: bool = True,
    eval_only: bool = False,
    resume: bool = True,
    device_str: str | None = None,
) -> dict:
    """
    Full ~951k SPICE-MACE-OFF single-GPU or multi-GPU torchrun DDP trainer with exact 4,994,168
    participating trainable parameters, synchronized non-finite recovery, per-step cosine LR,
    sub-epoch validation/checkpointing, and distributed 50,195-frame 7-panel test evaluation.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rank = int(os.environ.get("RANK", str(local_rank)))
        if not dist.is_initialized():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        local_rank = 0
        device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    is_main = rank == 0

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    sched_total_epochs = int(schedule_epochs) if schedule_epochs is not None else int(epochs)
    cycle_start_ep = max(1, int(cycle_start_epoch))
    cycle_total_epochs = max(1, sched_total_epochs - cycle_start_ep + 1)
    s2_start_epoch = (
        min(sched_total_epochs, cycle_start_ep + int(round(cycle_total_epochs * (1.0 - stage2_fraction))))
        if stage2_energy_mult > 1.0 and stage2_fraction > 0.0
        else (sched_total_epochs + 1)
    )

    run_dir = Path(output_dir) / f"spice_full951k_seed{seed}"
    ckpt_dir = run_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    if is_main:
        print(
            f"Loading Full ~951k SPICE mmap shards (split_seed={split_seed}, world_size={world_size}) "
            f"from {cache_dir} on {device}...",
            flush=True,
        )
    train_set, val_set, val_fast_set, refs, manifest, test_all_npz = load_spice_full951k_cached(
        cache_dir=Path(cache_dir),
        data_root=Path(data_root),
        split_seed=split_seed,
        verify_hashes=False,
    )
    ref_atoms = float(manifest.get("mean_train_atoms", 30.94))

    if is_main:
        (run_dir / "split_manifest.json").write_text(
            json.dumps({k: v for k, v in manifest.items() if k != "embedded_mace_off23_test_metrics"}, indent=2)
        )
        (run_dir / "reference_energies.json").write_text(json.dumps(refs.to_dict(), indent=2))

    eff_k_bond = int(k_bond_splats)
    eff_d_ffn = int(d_ffn) if d_ffn is not None else {0: 204, 1: 201, 2: 198}.get(eff_k_bond, 201)
    eff_sampler_k = eff_k_bond if sampler_k_bond_splats is None else int(sampler_k_bond_splats)

    pin = device.type == "cuda"
    nw = int(num_workers) if device.type == "cuda" else 0
    train_sampler = DistributedSPICEBatchSampler(
        train_set.atom_counts,
        max_atoms=max_atoms,
        max_graphs=max_graphs,
        max_splat_pairs=max_splat_pairs,
        k_bond_splats=eff_sampler_k,
        shuffle=True,
        seed=seed,
        rank=rank,
        world_size=world_size,
        drop_last_ddp=False,
    )
    calib_sampler = DistributedSPICEBatchSampler(
        train_set.atom_counts,
        max_atoms=eval_max_atoms,
        max_graphs=max_graphs,
        max_splat_pairs=eval_max_splat_pairs,
        k_bond_splats=eff_sampler_k,
        shuffle=False,
        seed=seed,
        rank=rank,
        world_size=world_size,
        drop_last_ddp=True,
    )
    calib_loader = DataLoader(
        train_set, batch_sampler=calib_sampler, collate_fn=collate_packed_spice, num_workers=0, pin_memory=pin
    )

    raw_model = ASGFMultiMolV10(
        hidden_dim=196,
        num_vec_channels=72,
        num_quad_channels=32,
        k_bond_splats=eff_k_bond,
        num_layers=6,
        d_edge=64,
        d_bond_vec=16,
        num_fourier_shells=8,
        num_radial=32,
        num_heads=4,
        d_ffn=eff_d_ffn,
        r_max=5.5,
        r0=0.06,
        r0_intra=0.25,
        max_shift=0.50,
        long_range=True,
        readout_linear_mix=0.15,
        covalent_core=True,
        core_alpha_sr=0.78,
        core_scale=0.60,
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
        direct_forces=direct_forces,
        checkpoint_blocks=checkpoint_blocks,
        scale_bias_per_atom=True,
        eps_vq=eps_vq,
        inv_norm_eps=inv_norm_eps,
        cov_s_cap=cov_s_cap,
        full_norm_mix=full_norm_mix,
        readout_gate=readout_gate,
    ).to(device)

    n_trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    n_allocated = sum(p.numel() for p in raw_model.parameters())
    steps_per_ep_est = train_sampler.total_steps()
    if max_train_batches is not None:
        steps_per_ep_est = min(steps_per_ep_est, int(max_train_batches))

    if is_main:
        print(
            f"ASGFMultiMolV10 initialized (Full SPICE: {len(train_set):,} train / {len(val_set):,} val / "
            f"{len(val_fast_set):,} val_fast, mean_atoms={ref_atoms:.2f}, max_mol_atoms="
            f"{manifest.get('max_single_molecule_atoms', 150)}, world_size={world_size}, "
            f"k_bond_splats={eff_k_bond}, d_ffn={eff_d_ffn}, sampler_k={eff_sampler_k}, "
            f"max_atoms/gpu={max_atoms}, max_splat_pairs={max_splat_pairs:,} -> ~{steps_per_ep_est:,} steps/ep): "
            f"eps_vq={eps_vq:g}, cov_s_cap={cov_s_cap:g}, full_norm_mix={full_norm_mix:g}, "
            f"readout_gate={readout_gate} | "
            f"Participating trainable params: {n_trainable:,} (Allocated: {n_allocated:,}) | "
            f"lr={lr:.1e}->{min_lr:.1e} ({sched_total_epochs}ep), wd={weight_decay:g}, "
            f"ema={ema_decay:g}->{min(ema_decay, stage2_ema_decay):g}, "
            f"E=smooth_l1*{lambda_e:g} [s2 x{stage2_energy_mult:g}@{s2_start_epoch}], F=vec_charbonnier*{lambda_f:g}",
            flush=True,
        )
        audit_stats = run_multimol_startup_audits(raw_model, device)
    else:
        audit_stats = {}
    if is_ddp:
        dist.barrier()

    ddp_model: nn.Module = (
        DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
        if is_ddp
        else raw_model
    )

    param_groups = (
        build_weight_decay_groups(raw_model, weight_decay)
        if weight_decay > 0.0
        else [p for p in raw_model.parameters() if p.requires_grad]
    )
    optimizer = torch.optim.AdamW(
        param_groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), fused=(device.type == "cuda")
    )
    ema = EMA(raw_model, decay=ema_decay, warmup=True)
    clipper = WinsorizedZScoreGradClipper(
        threshold=grad_clip, alpha=0.99, warmup=25, max_valid_norm=max_valid_gnorm
    )

    start_epoch = 1
    resume_step_in_ep = 0
    partial_accum: dict | None = None
    best_val_force_mae_mev = float("inf")
    best_val_force_rmse_mev = float("inf")
    best_val_energy_mae_pa = float("inf")
    best_val_energy_mae_mev = float("inf")
    best_val_score_mev = float("inf")
    best_sub_score_mev = float("inf")
    best_epoch: int | str = 0
    has_full_epoch_best = False
    lr_backoff_mult = 1.0
    elapsed_prior = 0.0
    history: list[dict] = []
    subepoch_checkpoints: list[dict] = []

    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    log_path = run_dir / "training_log.json"

    if resume and last_ckpt_path.exists():
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        ema.load_state_dict(ck["ema"], model=raw_model)
        clipper.load_state_dict(ck["clipper"])
        step_saved = int(ck.get("step_in_epoch", 0))
        if step_saved > 0:
            start_epoch = int(ck["epoch"])
            resume_step_in_ep = step_saved
            partial_accum = ck.get("partial_epoch_accum")
        else:
            start_epoch = int(ck["epoch"]) + 1
            resume_step_in_ep = 0
        best_val_force_mae_mev = float(ck.get("best_val_force_mae_mev", float("inf")))
        best_val_force_rmse_mev = float(ck.get("best_val_force_rmse_mev", float("inf")))
        best_val_energy_mae_pa = float(ck.get("best_val_energy_mae_mev_per_atom", float("inf")))
        best_val_energy_mae_mev = float(ck.get("best_val_energy_mae_mev", float("inf")))
        best_val_score_mev = float(ck.get("best_val_score_mev", float("inf")))
        best_sub_score_mev = float(ck.get("best_sub_score_mev", best_val_score_mev))
        best_epoch = ck.get("best_epoch", 0)
        has_full_epoch_best = bool(ck.get("has_full_epoch_best", len(ck.get("history", [])) > 0))
        lr_backoff_mult = float(ck.get("lr_backoff_mult", 1.0))
        elapsed_prior = float(ck.get("elapsed_seconds", 0.0))
        history = list(ck.get("history", []))
        subepoch_checkpoints = list(ck.get("subepoch_checkpoints", []))
        ema.num_updates = int(ck.get("ema_num_updates", sum(int(r.get("updates", 0)) for r in history)))
        if is_main:
            print(
                f"Resumed Full SPICE seed {seed} at epoch={start_epoch}, step_in_epoch={resume_step_in_ep} "
                f"(best F={best_val_force_mae_mev:.2f} meV/A, E={best_val_energy_mae_pa:.3f} meV/atom @ {best_epoch})",
                flush=True,
            )

    model_config = {
        "dataset": "spice_full951k",
        "model_version": "v10",
        "seed": seed,
        "split_seed": split_seed,
        "world_size": world_size,
        "epochs": epochs,
        "schedule_epochs": sched_total_epochs,
        "cycle_start_epoch": cycle_start_ep,
        "warmup_start_lr": warmup_start_lr,
        "stage2_energy_mult": stage2_energy_mult,
        "stage2_start_epoch": s2_start_epoch,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_val_fast": len(val_fast_set),
        "n_test": manifest["n_test"],
        "k_bond_splats": eff_k_bond,
        "d_ffn": eff_d_ffn,
        "sampler_k_bond_splats": eff_sampler_k,
        "microbatch_splits": max(1, int(microbatch_splits)),
        "eps_vq": eps_vq,
        "inv_norm_eps": inv_norm_eps,
        "cov_s_cap": cov_s_cap,
        "full_norm_mix": full_norm_mix,
        "readout_gate": readout_gate,
        "max_valid_gnorm": max_valid_gnorm,
        "max_atoms_per_gpu": max_atoms,
        "max_splat_pairs_per_gpu": max_splat_pairs,
        "max_graphs_per_gpu": max_graphs,
        "lr": lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs,
        "ema_decay": ema_decay,
        "stage2_ema_decay": stage2_ema_decay,
        "lambda_e": lambda_e,
        "lambda_f": lambda_f,
        "ref_atoms": ref_atoms,
        "n_trainable_params": n_trainable,
        "n_allocated_params": n_allocated,
        "startup_audits": audit_stats,
    }

    def calibrate_ddp_bias(max_b: int = 50) -> None:
        if "energy_bias" not in ema.shadow:
            return
        with torch.no_grad():
            with ema.averaged(raw_model):
                raw_model.calibrate_energy_bias_packed(calib_loader, device=device, max_batches=max_b)
                if is_ddp:
                    dist.all_reduce(raw_model.energy_bias.data, op=dist.ReduceOp.AVG)
                cal_b = raw_model.energy_bias.detach().clone()
        if bool(torch.isfinite(cal_b).all().item()):
            ema.shadow["energy_bias"].copy_(cal_b)

    scale_mev = refs.residual_std * EV_TO_MEV
    run_t0 = time.monotonic()

    if not eval_only:
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.monotonic()
            cur_start_step = resume_step_in_ep if epoch == start_epoch else 0
            train_sampler.set_epoch(epoch, start_step=cur_start_step)
            full_ep_steps = train_sampler.total_steps()
            if max_train_batches is not None:
                full_ep_steps = min(full_ep_steps, int(max_train_batches))

            total_sched_steps = max(int(round(cycle_total_epochs * full_ep_steps)), 1)
            warmup_steps = int(round(warmup_epochs * full_ep_steps))

            in_stage2 = epoch >= s2_start_epoch
            cur_le = lambda_e * (stage2_energy_mult if in_stage2 else 1.0)
            ema.decay = min(ema_decay, stage2_ema_decay) if in_stage2 else ema_decay
            if in_stage2 and epoch == s2_start_epoch and cur_start_step == 0 and is_main:
                print(
                    f"[Stage 2 Energy Reweighting] Epoch {epoch}/{sched_total_epochs}: "
                    f"lambda_e {lambda_e:g} -> {cur_le:g} (x{stage2_energy_mult:g}), ema_decay -> {ema.decay:g}",
                    flush=True,
                )

            train_loader = DataLoader(
                train_set,
                batch_sampler=train_sampler,
                collate_fn=collate_packed_spice,
                num_workers=nw,
                pin_memory=pin,
                prefetch_factor=(4 if nw > 0 else None),
            )

            ddp_model.train()
            if cur_start_step > 0 and partial_accum is not None:
                total_graphs = int(partial_accum.get("total_graphs", 0))
                total_force_comp = int(partial_accum.get("total_force_comp", 0))
                e_pa_abs_std_gpu = torch.tensor(partial_accum.get("e_pa_abs", 0.0), device=device, dtype=torch.float64)
                e_abs_std_gpu = torch.tensor(partial_accum.get("e_abs", 0.0), device=device, dtype=torch.float64)
                f_sq_std_gpu = torch.tensor(partial_accum.get("f_sq", 0.0), device=device, dtype=torch.float64)
                f_abs_std_gpu = torch.tensor(partial_accum.get("f_abs", 0.0), device=device, dtype=torch.float64)
                nonfinite_batches = int(partial_accum.get("nonfinite_batches", 0))
                updates = int(partial_accum.get("updates", 0))
            else:
                total_graphs = 0
                total_force_comp = 0
                e_pa_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
                e_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
                f_sq_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
                f_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
                nonfinite_batches = 0
                updates = 0
            consec_nonfinite = 0
            recovery_events: list[str] = []

            for rel_idx, batch in enumerate(train_loader):
                step_idx = cur_start_step + rel_idx
                if max_train_batches is not None and step_idx >= max_train_batches:
                    break

                cycle_step = max(0, (epoch - cycle_start_ep) * full_ep_steps + step_idx)
                eff_warm_start = None if warmup_start_lr is None else float(warmup_start_lr) * lr_backoff_mult
                step_lr = max(
                    _compute_step_lr(
                        cycle_step,
                        total_sched_steps,
                        warmup_steps,
                        lr * lr_backoff_mult,
                        min_lr,
                        warmup_start_lr=eff_warm_start,
                    ),
                    min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = step_lr

                R = batch["R"].to(device, non_blocking=True)
                Z = batch["Z"].to(device, non_blocking=True)
                atom_batch = batch["atom_batch"].to(device, non_blocking=True)
                n_atoms = batch["n_atoms"].to(device, non_blocking=True)
                E_std_ref = batch["E_std"].to(device, non_blocking=True)
                F_std_ref = batch["F_std"].to(device, non_blocking=True)
                B = int(n_atoms.numel())

                optimizer.zero_grad(set_to_none=True)
                n_mb_splits = max(1, min(int(microbatch_splits), B))
                if n_mb_splits == 1:
                    E_std_pred, F_std_pred = ddp_model(
                        R,
                        Z,
                        atom_batch=atom_batch,
                        n_graphs=B,
                        n_atoms=n_atoms,
                        compute_forces=True,
                        return_standardized=True,
                        atoms_are_contiguous=True,
                        max_atoms_in_batch=batch.get("max_atoms"),
                    )
                    loss = compute_spice_loss(
                        E_std_pred=E_std_pred,
                        E_std_ref=E_std_ref,
                        n_atoms=n_atoms,
                        F_std_pred=F_std_pred,
                        F_std_ref=F_std_ref,
                        energy_loss_kind="smooth_l1",
                        force_loss_kind="vec_charbonnier",
                        smooth_l1_beta=0.0015,
                        force_charbonnier_eps=0.0015,
                        lambda_e=cur_le,
                        lambda_f=lambda_f,
                        ref_atoms=ref_atoms,
                    )

                    loss_val = float(loss.item())
                    loss_ok = 1 if (math.isfinite(loss_val) and loss_val <= 1.0e6) else 0
                    if is_ddp:
                        flag_t = torch.tensor([loss_ok], device=device, dtype=torch.int32)
                        dist.all_reduce(flag_t, op=dist.ReduceOp.MIN)
                        loss_ok = int(flag_t.item())

                    if loss_ok == 0:
                        nonfinite_batches += 1
                        consec_nonfinite += 1
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        loss.backward()
                        grad_norm = clipper(raw_model.parameters())
                        g_ok = 1 if (math.isfinite(grad_norm) and grad_norm <= max_valid_gnorm) else 0
                        if is_ddp:
                            gflag = torch.tensor([g_ok], device=device, dtype=torch.int32)
                            dist.all_reduce(gflag, op=dist.ReduceOp.MIN)
                            g_ok = int(gflag.item())
                        if g_ok == 1:
                            optimizer.step()
                            ema.update(raw_model)
                            updates += 1
                            consec_nonfinite = 0

                            de_std = E_std_pred.detach().double() - E_std_ref.double()
                            de_pa_std = de_std / n_atoms.double().clamp(min=1.0)
                            df_std = F_std_pred.detach().double() - F_std_ref.double()
                            total_graphs += B
                            total_force_comp += int(F_std_ref.numel())
                            e_pa_abs_std_gpu += de_pa_std.abs().sum()
                            e_abs_std_gpu += de_std.abs().sum()
                            f_sq_std_gpu += df_std.square().sum()
                            f_abs_std_gpu += df_std.abs().sum()
                        else:
                            nonfinite_batches += 1
                            consec_nonfinite += 1
                        optimizer.zero_grad(set_to_none=True)
                else:
                    N_tot_atoms = int(R.size(0))
                    n_atoms_cpu = n_atoms.detach().cpu().tolist()
                    g_bounds = [int(round(i * B / n_mb_splits)) for i in range(n_mb_splits + 1)]
                    slices_g = [(g_bounds[i], g_bounds[i + 1]) for i in range(n_mb_splits) if g_bounds[i + 1] > g_bounds[i]]
                    local_ok = 1
                    e_preds_det: list[torch.Tensor] = []
                    f_preds_det: list[torch.Tensor] = []
                    last_loss_sub: torch.Tensor | None = None
                    a_cursor = 0
                    for s_idx, (g0, g1) in enumerate(slices_g):
                        is_last_sub = s_idx == (len(slices_g) - 1)
                        B_sub = g1 - g0
                        N_sub = sum(int(x) for x in n_atoms_cpu[g0:g1])
                        a0, a1 = a_cursor, a_cursor + N_sub
                        a_cursor = a1
                        n_sub = n_atoms[g0:g1]
                        R_sub = R[a0:a1]
                        Z_sub = Z[a0:a1]
                        ab_sub = atom_batch[a0:a1] - g0
                        E_ref_sub = E_std_ref[g0:g1]
                        F_ref_sub = F_std_ref[a0:a1]
                        max_a_sub = max(int(x) for x in n_atoms_cpu[g0:g1])

                        sync_ctx = (
                            ddp_model.no_sync()
                            if (is_ddp and not is_last_sub)
                            else contextlib.nullcontext()
                        )
                        with sync_ctx:
                            E_p_sub, F_p_sub = ddp_model(
                                R_sub,
                                Z_sub,
                                atom_batch=ab_sub,
                                n_graphs=B_sub,
                                n_atoms=n_sub,
                                compute_forces=True,
                                return_standardized=True,
                                atoms_are_contiguous=True,
                                max_atoms_in_batch=max_a_sub,
                            )
                            scaled_e_diff = (E_p_sub - E_ref_sub) * (
                                ref_atoms / n_sub.to(dtype=E_p_sub.dtype).clamp(min=1.0)
                            )
                            loss_e_part = F.smooth_l1_loss(
                                scaled_e_diff, torch.zeros_like(scaled_e_diff), beta=0.0015, reduction="sum"
                            ) / float(max(B, 1))
                            df_sub = F_p_sub - F_ref_sub
                            vec_err_sub = torch.sqrt(torch.sum(df_sub * df_sub, dim=-1) + (0.0015 * 0.0015)) - 0.0015
                            loss_f_part = 0.5 * vec_err_sub.sum() / float(max(N_tot_atoms, 1))
                            loss_sub = cur_le * loss_e_part + lambda_f * loss_f_part

                            loss_sub_val = float(loss_sub.item())
                            if (not math.isfinite(loss_sub_val)) or loss_sub_val > 1.0e6:
                                local_ok = 0
                            elif not is_last_sub and local_ok == 1:
                                loss_sub.backward()

                        e_preds_det.append(E_p_sub.detach())
                        f_preds_det.append(F_p_sub.detach())
                        if is_last_sub:
                            last_loss_sub = loss_sub

                    loss_ok = local_ok
                    if is_ddp:
                        flag_t = torch.tensor([loss_ok], device=device, dtype=torch.int32)
                        dist.all_reduce(flag_t, op=dist.ReduceOp.MIN)
                        loss_ok = int(flag_t.item())

                    if loss_ok == 0 or last_loss_sub is None:
                        nonfinite_batches += 1
                        consec_nonfinite += 1
                        optimizer.zero_grad(set_to_none=True)
                    else:
                        last_loss_sub.backward()
                        grad_norm = clipper(raw_model.parameters())
                        g_ok = 1 if (math.isfinite(grad_norm) and grad_norm <= max_valid_gnorm) else 0
                        if is_ddp:
                            gflag = torch.tensor([g_ok], device=device, dtype=torch.int32)
                            dist.all_reduce(gflag, op=dist.ReduceOp.MIN)
                            g_ok = int(gflag.item())
                        if g_ok == 1:
                            optimizer.step()
                            ema.update(raw_model)
                            updates += 1
                            consec_nonfinite = 0

                            E_det_all = torch.cat(e_preds_det, dim=0)
                            F_det_all = torch.cat(f_preds_det, dim=0)
                            de_std = E_det_all.double() - E_std_ref.double()
                            de_pa_std = de_std / n_atoms.double().clamp(min=1.0)
                            df_std = F_det_all.double() - F_std_ref.double()
                            total_graphs += B
                            total_force_comp += int(F_std_ref.numel())
                            e_pa_abs_std_gpu += de_pa_std.abs().sum()
                            e_abs_std_gpu += de_std.abs().sum()
                            f_sq_std_gpu += df_std.square().sum()
                            f_abs_std_gpu += df_std.abs().sum()
                        else:
                            nonfinite_batches += 1
                            consec_nonfinite += 1
                        optimizer.zero_grad(set_to_none=True)

                if consec_nonfinite >= 3:
                    restored = _recover_ema_and_clear_momentum(raw_model, ema, optimizer)
                    lr_backoff_mult = max(lr_backoff_mult * 0.85, min_lr / max(lr, 1e-12))
                    ev_str = f"step_{step_idx + 1}_ema_restore_{restored}_lr_mult_{lr_backoff_mult:.3f}"
                    recovery_events.append(ev_str)
                    consec_nonfinite = 0
                    if is_main:
                        print(f"[Recovery] {ev_str} at epoch {epoch} step {step_idx + 1}", flush=True)

                if is_main and log_interval > 0 and (step_idx + 1) % log_interval == 0:
                    elapsed_ep = time.monotonic() - t0
                    cur_f_mae = (float(f_abs_std_gpu.item()) / max(total_force_comp, 1)) * scale_mev
                    cur_e_pa = (float(e_pa_abs_std_gpu.item()) / max(total_graphs, 1)) * scale_mev
                    print(
                        f"  [Ep {epoch:02d}/{epochs:02d} | step {step_idx + 1:5d}/{full_ep_steps:5d} | lr={step_lr:.2e}] "
                        f"online tr_E={cur_e_pa:.3f} meV/at, tr_F={cur_f_mae:.2f} meV/A, "
                        f"gnorm_mean={clipper.mean:.1f}, nf={nonfinite_batches} ({elapsed_ep:.1f}s)",
                        flush=True,
                    )

                if (
                    ckpt_every_steps > 0
                    and (step_idx + 1) % ckpt_every_steps == 0
                    and (step_idx + 1) < full_ep_steps
                ):
                    t_sub = time.monotonic()
                    calibrate_ddp_bias(max_b=30)
                    with ema.averaged(raw_model):
                        vf_m = evaluate_spice_dataset_ddp(
                            raw_model,
                            val_fast_set,
                            refs,
                            device,
                            eval_max_atoms=eval_max_atoms,
                            max_graphs=max_graphs,
                            eval_max_splat_pairs=eval_max_splat_pairs,
                            num_workers=nw,
                            rank=rank,
                            world_size=world_size,
                        )
                    ddp_model.train()
                    vf_score = float(vf_m["force_mae_mev"]) + (0.10 * ref_atoms) * float(
                        vf_m["energy_mae_mev_per_atom"]
                    )
                    tag_sub = f"{epoch}.{step_idx + 1}"
                    sub_rec = {
                        "tag": tag_sub,
                        "epoch": epoch,
                        "step_in_epoch": step_idx + 1,
                        "lr": step_lr,
                        "val_fast_10k_energy_mae_mev_per_atom": float(vf_m["energy_mae_mev_per_atom"]),
                        "val_fast_10k_energy_mae_mev": float(vf_m["energy_mae_mev"]),
                        "val_fast_10k_force_mae_mev": float(vf_m["force_mae_mev"]),
                        "val_fast_10k_force_rmse_mev": float(vf_m["force_rmse_mev"]),
                        "val_fast_10k_score_mev": vf_score,
                        "val_fast_10k_nonfinite": int(vf_m["n_nonfinite"]),
                        "eval_seconds": time.monotonic() - t_sub,
                    }
                    subepoch_checkpoints.append(sub_rec)

                    if vf_score < best_sub_score_mev and int(vf_m["n_nonfinite"]) == 0:
                        best_sub_score_mev = vf_score
                        if not has_full_epoch_best:
                            best_val_force_mae_mev = float(vf_m["force_mae_mev"])
                            best_val_force_rmse_mev = float(vf_m["force_rmse_mev"])
                            best_val_energy_mae_pa = float(vf_m["energy_mae_mev_per_atom"])
                            best_val_energy_mae_mev = float(vf_m["energy_mae_mev"])
                            best_val_score_mev = vf_score
                            best_epoch = tag_sub
                        if is_main:
                            with ema.averaged(raw_model):
                                payload_b = {
                                    "epoch": epoch,
                                    "best_epoch": tag_sub,
                                    "best_val_force_mae_mev": float(vf_m["force_mae_mev"]),
                                    "best_val_force_rmse_mev": float(vf_m["force_rmse_mev"]),
                                    "best_val_energy_mae_mev_per_atom": float(vf_m["energy_mae_mev_per_atom"]),
                                    "best_val_energy_mae_mev": float(vf_m["energy_mae_mev"]),
                                    "best_val_score_mev": vf_score,
                                    "model": raw_model.state_dict(),
                                    "val_metrics": vf_m,
                                    "refs": refs.to_dict(),
                                    "config": model_config,
                                }
                                atomic_torch_save(payload_b, ckpt_dir / "best_sub.pt")
                                if not has_full_epoch_best:
                                    atomic_torch_save(payload_b, best_ckpt_path)

                    if is_main:
                        total_elapsed = elapsed_prior + (time.monotonic() - run_t0)
                        atomic_torch_save(
                            {
                                "epoch": epoch,
                                "step_in_epoch": step_idx + 1,
                                "partial_epoch_accum": {
                                    "total_graphs": total_graphs,
                                    "total_force_comp": total_force_comp,
                                    "e_pa_abs": float(e_pa_abs_std_gpu.item()),
                                    "e_abs": float(e_abs_std_gpu.item()),
                                    "f_sq": float(f_sq_std_gpu.item()),
                                    "f_abs": float(f_abs_std_gpu.item()),
                                    "nonfinite_batches": nonfinite_batches,
                                    "updates": updates,
                                },
                                "model": raw_model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                                "ema": ema.state_dict(),
                                "ema_num_updates": ema.num_updates,
                                "clipper": clipper.state_dict(),
                                "best_val_force_mae_mev": best_val_force_mae_mev,
                                "best_val_force_rmse_mev": best_val_force_rmse_mev,
                                "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                                "best_val_energy_mae_mev": best_val_energy_mae_mev,
                                "best_val_score_mev": best_val_score_mev,
                                "best_sub_score_mev": best_sub_score_mev,
                                "best_epoch": best_epoch,
                                "has_full_epoch_best": has_full_epoch_best,
                                "lr_backoff_mult": lr_backoff_mult,
                                "elapsed_seconds": total_elapsed,
                                "history": history,
                                "subepoch_checkpoints": subepoch_checkpoints,
                                "refs": refs.to_dict(),
                                "config": model_config,
                            },
                            last_ckpt_path,
                        )
                        tmp_log = log_path.with_name(".training_log.json.tmp")
                        tmp_log.write_text(
                            json.dumps(
                                {
                                    **model_config,
                                    "best_epoch": best_epoch,
                                    "best_val_force_mae_mev": best_val_force_mae_mev,
                                    "best_val_force_rmse_mev": best_val_force_rmse_mev,
                                    "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                                    "best_val_energy_mae_mev": best_val_energy_mae_mev,
                                    "best_val_score_mev": best_val_score_mev,
                                    "elapsed_seconds": total_elapsed,
                                    "history": history,
                                    "subepoch_checkpoints": subepoch_checkpoints,
                                },
                                indent=2,
                            )
                        )
                        tmp_log.replace(log_path)
                        print(
                            f"  [SubCkpt {tag_sub}] ValFast10k: E={vf_m['energy_mae_mev_per_atom']:.3f} meV/at "
                            f"({vf_m['energy_mae_mev']:.2f} meV), F={vf_m['force_mae_mev']:.2f} meV/A "
                            f"(RMSE {vf_m['force_rmse_mev']:.2f}, nf={vf_m['n_nonfinite']}) | "
                            f"Best={best_val_force_mae_mev:.2f}/{best_val_energy_mae_pa:.3f}@{best_epoch}",
                            flush=True,
                        )
                    if is_ddp:
                        dist.barrier()

            resume_step_in_ep = 0
            partial_accum = None

            # Reduce online epoch training stats across DDP ranks
            tr_vec = torch.tensor(
                [
                    float(total_graphs),
                    float(total_force_comp),
                    float(e_pa_abs_std_gpu.item()),
                    float(e_abs_std_gpu.item()),
                    float(f_sq_std_gpu.item()),
                    float(f_abs_std_gpu.item()),
                    float(nonfinite_batches),
                ],
                device=device,
                dtype=torch.float64,
            )
            if is_ddp:
                dist.all_reduce(tr_vec, op=dist.ReduceOp.SUM)
            tg_all, tc_all, e_pa_all, e_all, f_sq_all, f_abs_all, nf_all = tr_vec.cpu().tolist()
            train_e_pa_mae_mev = (e_pa_all / max(tg_all, 1.0)) * scale_mev
            train_e_mae_mev = (e_all / max(tg_all, 1.0)) * scale_mev
            train_f_mae_mev = (f_abs_all / max(tc_all, 1.0)) * scale_mev
            train_loss = (e_pa_all / max(tg_all, 1.0)) + 1000.0 * (f_sq_all / max(tc_all, 1.0))

            calibrate_ddp_bias(max_b=50)
            with ema.averaged(raw_model):
                val_metrics = evaluate_spice_dataset_ddp(
                    raw_model,
                    val_set,
                    refs,
                    device,
                    eval_max_atoms=eval_max_atoms,
                    max_graphs=max_graphs,
                    eval_max_splat_pairs=eval_max_splat_pairs,
                    num_workers=nw,
                    rank=rank,
                    world_size=world_size,
                )

            val_score_mev = float(val_metrics["force_mae_mev"]) + (0.10 * ref_atoms) * float(
                val_metrics["energy_mae_mev_per_atom"]
            )
            is_new_full_best = int(val_metrics["n_nonfinite"]) == 0 and (
                (not has_full_epoch_best) or (val_score_mev < best_val_score_mev)
            )
            if is_new_full_best:
                has_full_epoch_best = True
                best_val_force_mae_mev = float(val_metrics["force_mae_mev"])
                best_val_force_rmse_mev = float(val_metrics["force_rmse_mev"])
                best_val_energy_mae_pa = float(val_metrics["energy_mae_mev_per_atom"])
                best_val_energy_mae_mev = float(val_metrics["energy_mae_mev"])
                best_val_score_mev = val_score_mev
                best_epoch = epoch
                if is_main:
                    with ema.averaged(raw_model):
                        atomic_torch_save(
                            {
                                "epoch": epoch,
                                "best_epoch": best_epoch,
                                "best_val_force_mae_mev": best_val_force_mae_mev,
                                "best_val_force_rmse_mev": best_val_force_rmse_mev,
                                "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                                "best_val_energy_mae_mev": best_val_energy_mae_mev,
                                "best_val_score_mev": best_val_score_mev,
                                "model": raw_model.state_dict(),
                                "val_metrics": val_metrics,
                                "refs": refs.to_dict(),
                                "config": model_config,
                            },
                            best_ckpt_path,
                        )

            dt_ep = time.monotonic() - t0
            total_elapsed = elapsed_prior + (time.monotonic() - run_t0)
            cur_lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": train_loss,
                "train_energy_mae_mev_per_atom": train_e_pa_mae_mev,
                "train_energy_mae_mev": train_e_mae_mev,
                "train_force_mae_mev": train_f_mae_mev,
                "val_loss": float(val_metrics["loss"]),
                "val_energy_mae_mev_per_atom": float(val_metrics["energy_mae_mev_per_atom"]),
                "val_energy_rmse_mev_per_atom": float(val_metrics["energy_rmse_mev_per_atom"]),
                "val_energy_mae_mev": float(val_metrics["energy_mae_mev"]),
                "val_energy_rmse_mev": float(val_metrics["energy_rmse_mev"]),
                "val_force_mae_mev": float(val_metrics["force_mae_mev"]),
                "val_force_rmse_mev": float(val_metrics["force_rmse_mev"]),
                "val_nonfinite": int(val_metrics["n_nonfinite"]),
                "best_val_force_mae_mev": best_val_force_mae_mev,
                "best_val_force_rmse_mev": best_val_force_rmse_mev,
                "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                "best_val_energy_mae_mev": best_val_energy_mae_mev,
                "best_val_score_mev": best_val_score_mev,
                "best_epoch": best_epoch,
                "updates": updates,
                "nonfinite_batches_global": int(round(nf_all)),
                "recovery_events": recovery_events,
                "grad_norm_mean": clipper.mean,
                "param_absmax": parameter_absmax(raw_model),
                "epoch_seconds": dt_ep,
            }
            history.append(row)

            if is_main:
                atomic_torch_save(
                    {
                        "epoch": epoch,
                        "step_in_epoch": 0,
                        "partial_epoch_accum": None,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "ema": ema.state_dict(),
                        "ema_num_updates": ema.num_updates,
                        "clipper": clipper.state_dict(),
                        "best_val_force_mae_mev": best_val_force_mae_mev,
                        "best_val_force_rmse_mev": best_val_force_rmse_mev,
                        "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                        "best_val_energy_mae_mev": best_val_energy_mae_mev,
                        "best_val_score_mev": best_val_score_mev,
                        "best_sub_score_mev": best_sub_score_mev,
                        "best_epoch": best_epoch,
                        "has_full_epoch_best": has_full_epoch_best,
                        "lr_backoff_mult": lr_backoff_mult,
                        "elapsed_seconds": total_elapsed,
                        "history": history,
                        "subepoch_checkpoints": subepoch_checkpoints,
                        "refs": refs.to_dict(),
                        "config": model_config,
                    },
                    last_ckpt_path,
                )
                tmp_log = log_path.with_name(".training_log.json.tmp")
                tmp_log.write_text(
                    json.dumps(
                        {
                            **model_config,
                            "best_epoch": best_epoch,
                            "best_val_force_mae_mev": best_val_force_mae_mev,
                            "best_val_force_rmse_mev": best_val_force_rmse_mev,
                            "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
                            "best_val_energy_mae_mev": best_val_energy_mae_mev,
                            "best_val_score_mev": best_val_score_mev,
                            "elapsed_seconds": total_elapsed,
                            "history": history,
                            "subepoch_checkpoints": subepoch_checkpoints,
                        },
                        indent=2,
                    )
                )
                tmp_log.replace(log_path)
                print(
                    f"Ep {epoch:02d}/{epochs:02d} | lr={cur_lr:.2e} | "
                    f"Tr E={train_e_pa_mae_mev:.3f} meV/at ({train_e_mae_mev:.2f} meV) F={train_f_mae_mev:.2f} | "
                    f"Val47k E={val_metrics['energy_mae_mev_per_atom']:.3f} meV/at ({val_metrics['energy_mae_mev']:.2f} meV) "
                    f"F={val_metrics['force_mae_mev']:.2f} (RMSE {val_metrics['force_rmse_mev']:.2f}, nf={val_metrics['n_nonfinite']}) | "
                    f"Best={best_val_force_mae_mev:.2f} / {best_val_energy_mae_pa:.3f}@ep{best_epoch} | "
                    f"nf_tr={int(round(nf_all))} | {dt_ep:.1f}s",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

    panel_results = None
    if evaluate_test and best_ckpt_path.exists():
        best_ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(best_ck["model"], strict=True)
        if is_main:
            print(
                f"\nEvaluating best EMA checkpoint ({best_ck['best_epoch']}) across all 7 SPICE held-out panels "
                f"({manifest['n_test']:,} frames, world_size={world_size})...",
                flush=True,
            )
        t_eval = time.monotonic()
        panels = evaluate_spice_test_panels(
            model=raw_model,
            test_all_npz=test_all_npz,
            refs=refs,
            device=device,
            max_atoms=eval_max_atoms,
            max_graphs=max_graphs,
            max_splat_pairs=eval_max_splat_pairs,
            rank=rank,
            world_size=world_size,
        )
        dt_eval = time.monotonic() - t_eval
        embedded_mace = manifest.get("embedded_mace_off23_test_metrics", {})
        panel_results = {
            "dataset": "spice_full951k",
            "train_frames": len(train_set),
            "val_frames": len(val_set),
            "test_frames": manifest["n_test"],
            "model_version": "v10",
            "k_bond_splats": eff_k_bond,
            "d_ffn": eff_d_ffn,
            "seed": seed,
            "split_seed": split_seed,
            "best_epoch": best_ck["best_epoch"],
            "n_trainable_params": n_trainable,
            "n_allocated_params": n_allocated,
            "eval_seconds": dt_eval,
            "panels": panels,
            "embedded_mace_off23_951k_reference": embedded_mace,
            "published_mace_off23_951k_table1_mae": MACE_OFF23_PUBLISHED_951K_MAE,
        }
        if is_main:
            (run_dir / "panel_results.json").write_text(json.dumps(panel_results, indent=2))
            print(
                f"\n=== Full 951k SPICE Held-Out 7-Panel Results (Seed {seed}, Best {best_ck['best_epoch']}, {dt_eval:.1f}s) ==="
            )
            l_ref = MACE_OFF23_PUBLISHED_951K_MAE["MACE-OFF23(L) [951k train, ~5M params]"]
            for sname in (*SPICE_SUBSETS, "overall_all_50k", "macro_7panel_mean"):
                if sname not in panels:
                    continue
                p = panels[sname]
                m_str = (
                    f" | MACE-OFF23(L): {l_ref[sname][0]:.2f} meV/at, {l_ref[sname][1]:.1f} meV/A"
                    if sname in l_ref
                    else ""
                )
                n_lbl = f"n={p.get('n_test', p.get('n_panels', 0)):5d}"
                print(
                    f"  {sname:22s} ({n_lbl}, nf={p['n_nonfinite']}): "
                    f"E MAE={p['energy_mae_mev_per_atom']:.3f} meV/at ({p['energy_mae_mev']:.2f} meV), "
                    f"F MAE={p['force_mae_mev_per_ang']:.2f} meV/A (RMSE {p['force_rmse_mev_per_ang']:.2f}){m_str}",
                    flush=True,
                )

    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    return {
        "best_epoch": best_epoch,
        "best_val_force_mae_mev": best_val_force_mae_mev,
        "best_val_energy_mae_mev_per_atom": best_val_energy_mae_pa,
        "panel_results": panel_results,
    }


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "full951k":
        eff_cache = args.cache_dir if args.cache_dir is not None else DEFAULT_SPICE_FULL_CACHE_DIR
        eff_out = args.output_dir if args.output_dir is not None else get_output_dir("spice")
        if args.prepare_only:
            t0 = time.monotonic()
            man_p = prepare_spice_full951k_cache(
                data_root=args.data_root,
                cache_dir=eff_cache,
                official_split_json=args.official_split_json,
                split_seed=args.split_seed,
            )
            man_d = json.loads(man_p.read_text())
            tot_bytes = sum(int(v["bytes"]) for v in man_d["shards"].values())
            print(
                f"Prepared Full ~951k SPICE mmap cache in {time.monotonic() - t0:.1f}s:\n"
                f"  train={man_d['n_train']:,} | val={man_d['n_val']:,} | val_fast={man_d['n_val_fast']:,} | test={man_d['n_test']:,}\n"
                f"  single-molecule atoms: min={man_d['min_single_molecule_atoms']} | mean={man_d['mean_train_atoms']:.2f} | max={man_d['max_single_molecule_atoms']}\n"
                f"  total binary cache size: {tot_bytes / 1e6:.1f} MB ({man_p})",
                flush=True,
            )
        else:
            train_spice_full951k_ddp(
                data_root=args.data_root,
                cache_dir=eff_cache,
                output_dir=eff_out,
                seed=args.seed,
                split_seed=args.split_seed,
                epochs=16 if args.epochs is None else int(args.epochs),
                schedule_epochs=args.schedule_epochs,
                cycle_start_epoch=args.cycle_start_epoch,
                warmup_epochs=1.0 if args.warmup_epochs is None else float(args.warmup_epochs),
                lr=8.0e-4 if args.lr is None else float(args.lr),
                min_lr=args.min_lr,
                warmup_start_lr=args.warmup_start_lr,
                weight_decay=args.weight_decay,
                ema_decay=0.9998 if args.ema_decay is None else float(args.ema_decay),
                stage2_ema_decay=args.stage2_ema_decay,
                stage2_energy_mult=4.0 if args.stage2_energy_mult is None else float(args.stage2_energy_mult),
                stage2_fraction=args.stage2_fraction,
                lambda_e=2.0 if args.lambda_e is None else float(args.lambda_e),
                lambda_f=200.0 if args.lambda_f is None else float(args.lambda_f),
                k_bond_splats=args.k_bond_splats,
                d_ffn=args.d_ffn,
                sampler_k_bond_splats=args.sampler_k_bond_splats,
                microbatch_splits=args.microbatch_splits,
                eps_vq=args.eps_vq,
                inv_norm_eps=args.inv_norm_eps,
                cov_s_cap=3.5 if args.cov_s_cap is None else float(args.cov_s_cap),
                full_norm_mix=0.15 if args.full_norm_mix is None else float(args.full_norm_mix),
                readout_gate=args.readout_gate,
                max_atoms=1300 if args.max_atoms is None else int(args.max_atoms),
                eval_max_atoms=1600 if args.eval_max_atoms is None else int(args.eval_max_atoms),
                max_splat_pairs=args.max_splat_pairs,
                eval_max_splat_pairs=args.eval_max_splat_pairs,
                max_graphs=args.max_graphs,
                num_workers=args.num_workers,
                grad_clip=args.grad_clip,
                max_valid_gnorm=args.max_valid_gnorm,
                ckpt_every_steps=args.ckpt_every_steps,
                checkpoint_blocks=args.checkpoint_blocks,
                direct_forces=args.direct_forces,
                max_train_batches=args.max_train_batches,
                log_interval=args.log_interval,
                evaluate_test=(not args.no_evaluate_test),
                eval_only=args.eval_only,
                resume=args.resume,
                device_str=args.device,
            )
    else:
        eff_cache = args.cache_dir if args.cache_dir is not None else DEFAULT_SPICE_CACHE_DIR
        eff_out = args.output_dir if args.output_dir is not None else get_output_dir("spice50k")
        if args.prepare_only:
            t0 = time.monotonic()
            tv_p, te_p, man_p = prepare_spice50k_cache(
                data_root=args.data_root,
                cache_dir=eff_cache,
                split_seed=args.split_seed,
            )
            print(
                f"Prepared SPICE-50k cache in {time.monotonic() - t0:.1f}s:\n"
                f"  train/val: {tv_p} ({tv_p.stat().st_size / 1e6:.1f} MB)\n"
                f"  test_all : {te_p} ({te_p.stat().st_size / 1e6:.1f} MB)\n"
                f"  manifest : {man_p}",
                flush=True,
            )
        else:
            eff_d_ffn_50k = (
                int(args.d_ffn)
                if args.d_ffn is not None
                else {0: 204, 1: 201, 2: 198}.get(int(args.k_bond_splats), 201)
            )
            train_spice(
                data_root=args.data_root,
                cache_dir=eff_cache,
                output_dir=eff_out,
                seed=args.seed,
                split_seed=args.split_seed,
                k_bond_splats=args.k_bond_splats,
                d_ffn=eff_d_ffn_50k,
                eps_vq=args.eps_vq,
                inv_norm_eps=args.inv_norm_eps,
                max_atoms=600 if args.max_atoms is None else int(args.max_atoms),
                eval_max_atoms=1024 if args.eval_max_atoms is None else int(args.eval_max_atoms),
                max_graphs=args.max_graphs,
                num_workers=args.num_workers,
                epochs=100 if args.epochs is None else int(args.epochs),
                schedule_epochs=args.schedule_epochs,
                recipe=args.recipe,
                stage2_energy_mult=args.stage2_energy_mult,
                stage2_fraction=args.stage2_fraction,
                lr=args.lr,
                weight_decay=args.weight_decay,
                warmup_epochs=2 if args.warmup_epochs is None else int(round(args.warmup_epochs)),
                ema_decay=args.ema_decay,
                stage2_ema_decay=args.stage2_ema_decay,
                lambda_e=args.lambda_e,
                lambda_f=args.lambda_f,
                grad_clip=args.grad_clip,
                checkpoint_blocks=args.checkpoint_blocks,
                direct_forces=args.direct_forces,
                max_train_batches=args.max_train_batches,
                log_interval=args.log_interval,
                evaluate_test=(not args.no_evaluate_test),
                eval_only=args.eval_only,
                resume=args.resume,
                device_str=args.device,
            )
