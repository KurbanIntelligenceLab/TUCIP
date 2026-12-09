"""
trainer_md22.py: Train & evaluate 5M ASGF (v6 default, v5 legacy supported) on the official MD22
large-molecule benchmark (Chmiela et al., Sci. Adv. 2023 / Kovacs et al., JCP 2023).

With ASGF v6's sparse splat neighbor graph and 2N multipole cloud, all 7 MD22 systems run
without activation checkpointing within 32 GB VRAM (batch_size=4 for <=118 atoms, batch_size=2
with accum_steps=2 for 148-atom buckyball-catcher, and batch_size=1 with accum_steps=4 for
370-atom double-walled_nanotube, maintaining effective_batch=4 across all systems).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from tucip.model import TUCIP as ASGFv10
from tucip.data.md22 import (
    DEFAULT_MD22_DATA_ROOT,
    MACE_MD22_REFERENCE_MAE,
    MD22_BATCH_SIZE,
    MD22_CHECKPOINT_ODE,
    MD22_EFFECTIVE_BATCH,
    MD22_MOLECULES,
    MD22_N_ATOMS,
    evaluate_md22_test_set,
    load_md22_official_split,
    md22_default_epochs,
)
from tucip.common import (
    EMA,
    EV_TO_MEV,
    PlateauStopper,
    RMD17Subset,
    ZScoreGradClipper,
    get_output_dir,
)
from tucip.training import (
    atomic_torch_save,
    build_weight_decay_groups,
    calibrate_ema_energy_bias,
    compute_potential_loss,
    evaluate_loader,
    resolve_ablation_variant_label,
    resolve_recipe_defaults,
    resolve_stage2_energy_mult,
    run_startup_audits,
)

MD22_V6_BATCH_SIZE: dict[str, int] = {
    "Ac-Ala3-NHMe": 4,
    "DHA": 4,
    "AT-AT": 4,
    "stachyose": 4,
    "AT-AT-CG-CG": 4,
    "buckyball-catcher": 2,
    "double-walled_nanotube": 1,
}


def train_md22(
    molecule: str = "Ac-Ala3-NHMe",
    data_root: Path = DEFAULT_MD22_DATA_ROOT,
    output_dir: Path = get_output_dir("md22"),
    seed: int = 0,
    split_seed: int = 123,
    split_protocol: str = "md22_mace",
    model_version: str = "tucip",
    hidden_dim: int | None = None,
    num_vec_channels: int | None = None,
    num_ax_channels: int = 24,
    num_quad_channels: int = 32,
    num_oct_channels: int = 16,
    k_bond_splats: int | None = None,
    num_layers: int = 5,
    d_bond_vec: int = 16,
    num_ode_steps: int = 2,
    steps_per_stage: int = 3,
    num_fourier_shells: int = 8,
    d_ffn: int = 322,
    r_max: float = 5.5,
    r0_intra: float = 0.25,
    max_shift: float = 0.50,
    overlap_features: bool = True,
    anisotropic: bool = True,
    variant: str | None = None,
    long_range: bool = True,
    readout_linear_mix: float = 0.15,
    zbl_repulsion: bool = False,
    zbl_scale: float = 0.15,
    covalent_core: bool = True,
    core_alpha_sr: float = 0.78,
    core_scale: float = 0.60,
    direct_forces: bool = False,
    batch_size: int | None = None,
    accum_steps: int | None = None,
    epochs: int = 0,
    schedule_epochs: int | None = None,
    recipe: str = "tucip_mae",
    stage2_energy_mult: float | None = None,
    stage2_fraction: float = 0.15,
    lr: float | None = None,
    restart_lr_scale: float = 0.25,
    weight_decay: float = 0.0,
    scheduler_type: str | None = None,
    warmup_epochs: int = 10,
    ema_decay: float | None = None,
    energy_loss_kind: str | None = None,
    force_loss_kind: str | None = None,
    smooth_l1_beta: float = 0.002,
    force_huber_delta: float = 0.02,
    lambda_e: float | None = None,
    lambda_f: float | None = None,
    grad_clip: float = 2.5,
    plateau_factor: float = 0.8,
    plateau_patience: int = 25,
    plateau_threshold: float = 1e-3,
    plateau_min_lr: float = 1e-6,
    checkpoint_ode: bool | None = None,
    max_train_batches: int | None = None,
    early_stop: bool = False,
    early_stop_min_epochs: int = 1001,
    early_stop_patience: int = 200,
    evaluate_test: bool = True,
    resume: bool = False,
    device_str: str | None = None,
):
    (
        lr_val,
        sched_val,
        ema_val,
        eloss_val,
        floss_val,
        le_val,
        lf_val,
    ) = resolve_recipe_defaults(
        recipe=recipe,
        lr=lr,
        scheduler_type=scheduler_type,
        ema_decay=ema_decay,
        energy_loss_kind=energy_loss_kind,
        force_loss_kind=force_loss_kind,
        lambda_e=lambda_e,
        lambda_f=lambda_f,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(output_dir) / f"{molecule}_seed{seed}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loading official MD22 '{molecule}' ({MD22_N_ATOMS[molecule]} atoms, "
        f"protocol={split_protocol}, split_seed={split_seed}) from {data_root} on {device}...",
        flush=True,
    )
    coords, z_arr, energies_ev, forces_ev, split, source_hashes, refs = load_md22_official_split(
        data_root=Path(data_root),
        molecule=molecule,
        split_seed=split_seed,
        split_protocol=split_protocol,
    )

    if batch_size is None or batch_size <= 0:
        batch_size = (
            MD22_V6_BATCH_SIZE[molecule]
            if model_version in ("v10", "v9", "v8", "v7", "v6")
            else MD22_BATCH_SIZE[molecule]
        )
    if accum_steps is None or accum_steps <= 0:
        accum_steps = max(MD22_EFFECTIVE_BATCH // batch_size, 1)
    if epochs <= 0:
        epochs = md22_default_epochs(molecule, len(energies_ev))
    if checkpoint_ode is None:
        checkpoint_ode = (
            False if model_version in ("v10", "v9", "v8", "v7", "v6") else MD22_CHECKPOINT_ODE[molecule]
        )

    sched_total_epochs = int(schedule_epochs) if schedule_epochs is not None else int(epochs)
    s2_mult = resolve_stage2_energy_mult(recipe, stage2_energy_mult)
    s2_start_epoch = (
        int(round(sched_total_epochs * (1.0 - stage2_fraction))) + 1
        if s2_mult > 1.0
        else (sched_total_epochs + 1)
    )

    (run_dir / "split.json").write_text(
        json.dumps({"split": split.to_dict(), "source_hashes": source_hashes}, indent=2)
    )
    (run_dir / "reference_energies.json").write_text(json.dumps(refs.to_dict(), indent=2))

    train_set = RMD17Subset(coords, z_arr, energies_ev, forces_ev, split.train_idx, refs)
    val_set = RMD17Subset(coords, z_arr, energies_ev, forces_ev, split.val_idx, refs)

    calib_stride = max(1, len(split.train_idx) // 512)
    calib_idx = split.train_idx[::calib_stride][:512]
    calib_set = RMD17Subset(coords, z_arr, energies_ev, forces_ev, calib_idx, refs)

    g = torch.Generator()
    g.manual_seed(seed)
    pin = device.type == "cuda"
    calib_bs = (
        batch_size
        if (MD22_N_ATOMS[molecule] >= 148 and (k_bond_splats or 1) >= 2)
        else (max(batch_size, 4) if MD22_N_ATOMS[molecule] >= 148 else max(batch_size, 16))
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=g, pin_memory=pin)
    calib_loader = DataLoader(calib_set, batch_size=calib_bs, shuffle=False, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, pin_memory=pin)

    if model_version in ("tucip", "v10"):
        h_dim = 196 if hidden_dim is None else hidden_dim
        v_chan = 72 if num_vec_channels is None else num_vec_channels
        q_chan = num_quad_channels
        kb = 1 if k_bond_splats is None else k_bond_splats
        n_lay = 6 if num_layers == 5 else num_layers
        d_f = 201 if d_ffn == 322 else d_ffn
        model = ASGFv10(
            hidden_dim=h_dim,
            num_vec_channels=v_chan,
            num_quad_channels=q_chan,
            k_bond_splats=kb,
            num_layers=n_lay,
            d_bond_vec=d_bond_vec,
            d_ffn=d_f,
            r_max=r_max,
            r0_intra=r0_intra,
            max_shift=max_shift,
            overlap_features=overlap_features,
            anisotropic=anisotropic,
            long_range=long_range,
            readout_linear_mix=readout_linear_mix,
            covalent_core=covalent_core,
            core_alpha_sr=core_alpha_sr,
            core_scale=core_scale,
            energy_mean=refs.residual_mean,
            energy_std=refs.residual_std,
            per_element_ref=refs.per_element,
            direct_forces=direct_forces,
            checkpoint_blocks=checkpoint_ode,
        ).to(device)
    else:
        if model_version not in ("tucip", "v10"):
            raise ValueError(f"Unsupported model_version={model_version!r}; use 'tucip' (or 'v10')")
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_allocated = sum(p.numel() for p in model.parameters())
    n_atoms = MD22_N_ATOMS[molecule]
    eff_n_layers = n_lay
    eff_d_ffn = d_f
    eff_overlap = bool(overlap_features)
    eff_aniso = bool(anisotropic)
    variant_label = resolve_ablation_variant_label(
        k_bond_splats=kb,
        long_range=long_range,
        max_shift=max_shift,
        overlap_features=eff_overlap,
        anisotropic=eff_aniso,
        variant=variant,
    )
    print(
        f"ASGF {model_version} initialized ({molecule}: {n_atoms} atoms -> {n_atoms * (1 + kb)} splats, variant='{variant_label}'): "
        f"train={len(split.train_idx)}, val={len(split.val_idx)}, test={len(split.test_idx)} | "
        f"layers={eff_n_layers}, d_ffn={eff_d_ffn}, k_bond={kb}, max_shift={max_shift}, "
        f"long_range={long_range}, overlap_features={eff_overlap}, anisotropic={eff_aniso} | "
        f"batch_size={batch_size} x accum={accum_steps} (eff={batch_size * accum_steps}), epochs={epochs} "
        f"(sched={sched_total_epochs}, s2 x{s2_mult:g}@{s2_start_epoch}), "
        f"checkpoint={checkpoint_ode} | Participating params: {n_trainable:,} (Allocated: {n_allocated:,}) | "
        f"Recipe='{recipe}'",
        flush=True,
    )

    run_startup_audits(model, device)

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
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=max(warmup_epochs, 1)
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

    use_ema_warmup = (True) or recipe.startswith(("tucip_", "v10_"))
    use_joint_best = (True) or recipe.startswith(("tucip_", "v10_"))
    ema = EMA(model, decay=ema_val, warmup=use_ema_warmup)
    clipper = ZScoreGradClipper(threshold=grad_clip, alpha=0.99, warmup=10)
    stopper = PlateauStopper()

    start_epoch = 1
    best_val_force_mae_mev = float("inf")
    best_val_energy_mae_mev = float("inf")
    best_val_score_mev = float("inf")
    best_epoch = 0
    diverged_epochs = 0
    elapsed_prior = 0.0
    history: list[dict[str, float]] = []

    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"
    log_path = run_dir / "training_log.json"

    if resume and last_ckpt_path.exists():
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        ema.load_state_dict(ck["ema"], model=model)
        clipper.load_state_dict(ck["clipper"])
        stopper = PlateauStopper(**ck["stopper"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_force_mae_mev = float(ck["best_val_force_mae_mev"])
        best_val_energy_mae_mev = float(ck.get("best_val_energy_mae_mev", float("inf")))
        best_val_score_mev = float(
            ck.get("best_val_score_mev", best_val_force_mae_mev + 0.10 * best_val_energy_mae_mev)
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
            clipper = ZScoreGradClipper(threshold=grad_clip, alpha=0.99, warmup=10)
            restart_lr = max(lr_val * restart_lr_scale, plateau_min_lr * 2.0)
            for pg in optimizer.param_groups:
                pg["lr"] = restart_lr
                pg["initial_lr"] = restart_lr
            rem_epochs = epochs - start_epoch + 1
            warm_iters = min(25, max(1, rem_epochs // 10))
            cos_iters = max(1, rem_epochs - warm_iters)
            warm = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, end_factor=1.0, total_iters=warm_iters
            )
            cos = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cos_iters, eta_min=plateau_min_lr
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cos], milestones=[warm_iters])
            print(
                f"Resuming completed {start_epoch - 1}-epoch run with extended budget ({epochs} epochs total): "
                f"copied EMA weights and configured warm-restart schedule (peak_lr={restart_lr:.2e}) over remaining "
                f"{rem_epochs} epochs ({warm_iters} warmup, {cos_iters} cosine to {plateau_min_lr:g})",
                flush=True,
            )
        else:
            scheduler.load_state_dict(ck["scheduler"])

        print(
            f"Resumed MD22 '{molecule}' from epoch {start_epoch - 1} "
            f"(best val F={best_val_force_mae_mev:.2f} meV/A @ ep {best_epoch})",
            flush=True,
        )

    model_config = {
        "dataset": "md22",
        "model_version": model_version,
        "variant": variant_label,
        "molecule": molecule,
        "seed": seed,
        "split_seed": split_seed,
        "split_protocol": split_protocol,
        "recipe": recipe,
        "schedule_epochs": sched_total_epochs,
        "stage2_energy_mult": s2_mult,
        "stage2_start_epoch": s2_start_epoch,
        "batch_size": batch_size,
        "accum_steps": accum_steps,
        "hidden_dim": h_dim,
        "num_vec_channels": v_chan,
        "num_ax_channels": num_ax_channels if False else 0,
        "num_quad_channels": q_chan,
        "num_oct_channels": num_oct_channels if False else 0,
        "k_bond_splats": kb,
        "num_layers": eff_n_layers,
        "d_ffn": eff_d_ffn,
        "d_bond_vec": d_bond_vec if model_version in ("tucip", "v10") else 0,
        "r_max": r_max,
        "r0_intra": r0_intra if model_version in ("v10", "v9", "v8", "v7") else 0.0,
        "max_shift": max_shift,
        "overlap_features": eff_overlap,
        "anisotropic": eff_aniso,
        "long_range": long_range,
        "readout_linear_mix": readout_linear_mix if True else 0.0,
        "zbl_repulsion": zbl_repulsion if False else False,
        "zbl_scale": zbl_scale if False else 0.0,
        "covalent_core": covalent_core if True else False,
        "core_alpha_sr": core_alpha_sr if True else 0.0,
        "core_scale": core_scale if True else 0.0,
        "direct_forces": model.direct_forces,
        "n_trainable_params": n_trainable,
        "n_allocated_params": n_allocated,
    }

    scale_mev = refs.residual_std * EV_TO_MEV
    run_t0 = time.monotonic()

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.monotonic()
        in_stage2 = epoch >= s2_start_epoch
        cur_le = le_val * (s2_mult if in_stage2 else 1.0)
        ema.decay = min(ema_val, 0.995) if in_stage2 else ema_val
        if in_stage2 and epoch == s2_start_epoch:
            print(
                f"[Stage 2 Energy Reweighting] Epoch {epoch}/{sched_total_epochs}: "
                f"lambda_e {le_val:g} -> {cur_le:g} (x{s2_mult:g}), ema_decay -> {ema.decay:g}",
                flush=True,
            )
        model.train()

        total_graphs_gpu = torch.zeros((), device=device, dtype=torch.int64)
        total_force_comp_gpu = torch.zeros((), device=device, dtype=torch.int64)
        e_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
        f_sq_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
        f_abs_std_gpu = torch.zeros((), device=device, dtype=torch.float64)
        nonfinite_batches = 0
        updates = 0
        accum_count = 0

        optimizer.zero_grad(set_to_none=True)
        total_loader_steps = (
            len(train_loader) if max_train_batches is None else min(len(train_loader), max_train_batches)
        )

        for step_idx, (_, R, Z, E_std_ref, F_std_ref, _, _) in enumerate(train_loader):
            if max_train_batches is not None and step_idx >= max_train_batches:
                break

            R = R.to(device, non_blocking=True)
            Z = Z.to(device, non_blocking=True)
            E_std_ref = E_std_ref.to(device, non_blocking=True)
            F_std_ref = F_std_ref.to(device, non_blocking=True)

            E_std_pred, F_std_pred = model(R, Z, compute_forces=True, return_standardized=True)

            loss = compute_potential_loss(
                E_std_pred=E_std_pred,
                E_std_ref=E_std_ref,
                F_std_pred=F_std_pred,
                F_std_ref=F_std_ref,
                energy_loss_kind=eloss_val,
                force_loss_kind=floss_val,
                smooth_l1_beta=smooth_l1_beta,
                force_huber_delta=force_huber_delta,
                lambda_e=cur_le,
                lambda_f=lf_val,
            )

            (loss / accum_steps).backward()
            accum_count += 1

            with torch.no_grad():
                de_std = E_std_pred.detach().double() - E_std_ref.double()
                df_std = F_std_pred.detach().double() - F_std_ref.double()
                ok_b = torch.isfinite(de_std).all() & torch.isfinite(df_std).all()
                z_f64 = torch.zeros((), device=device, dtype=torch.float64)
                z_i64 = torch.zeros((), device=device, dtype=torch.int64)
                total_graphs_gpu += torch.where(ok_b, torch.tensor(int(R.size(0)), device=device, dtype=torch.int64), z_i64)
                total_force_comp_gpu += torch.where(
                    ok_b, torch.tensor(int(F_std_ref.numel()), device=device, dtype=torch.int64), z_i64
                )
                e_abs_std_gpu += torch.where(ok_b, de_std.abs().sum(), z_f64)
                f_sq_std_gpu += torch.where(ok_b, df_std.square().sum(), z_f64)
                f_abs_std_gpu += torch.where(ok_b, df_std.abs().sum(), z_f64)

            if accum_count >= accum_steps or (step_idx + 1) == total_loader_steps:
                grad_norm = clipper(model.parameters())
                if math.isfinite(grad_norm):
                    optimizer.step()
                    ema.update(model)
                    updates += 1
                else:
                    nonfinite_batches += 1
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

        if updates == 0:
            print(f"[Recovery] Non-finite gradients across epoch {epoch}. Restoring from EMA...", flush=True)
            ema.copy_to(model)
            for group in optimizer.param_groups:
                group["lr"] *= 0.8

        total_graphs = int(total_graphs_gpu.item())
        total_force_comp = int(total_force_comp_gpu.item())
        e_abs_std_sum = float(e_abs_std_gpu.item())
        f_sq_std_sum = float(f_sq_std_gpu.item())
        f_abs_std_sum = float(f_abs_std_gpu.item())

        train_e_mae_mev = (e_abs_std_sum / max(total_graphs, 1)) * scale_mev
        train_f_mae_mev = (f_abs_std_sum / max(total_force_comp, 1)) * scale_mev
        train_loss = (e_abs_std_sum / max(total_graphs, 1)) + 1000.0 * (f_sq_std_sum / max(total_force_comp, 1))

        if use_joint_best or epoch == start_epoch or epoch <= 5 or epoch % 5 == 0 or epoch == epochs:
            calibrate_ema_energy_bias(model, ema, calib_loader, device=device, max_batches=max_train_batches)

        with ema.averaged(model):
            val_metrics = evaluate_loader(model, val_loader, refs, device, lambda_e=1.0, lambda_f=1000.0)

        val_f_std = val_metrics["force_mae_std"]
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
            print(f"[Recovery] 3 consecutive non-finite validations at epoch {epoch}. Restoring EMA and cutting LR...", flush=True)
            ema.copy_to(model)
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
            diverged_epochs = 0

        val_score_mev = val_metrics["force_mae_mev"] + 0.10 * val_metrics["energy_mae_mev"]
        improved = (val_score_mev < best_val_score_mev) if use_joint_best else (val_metrics["force_mae_mev"] < best_val_force_mae_mev)
        if improved:
            if not use_joint_best:
                calibrate_ema_energy_bias(
                    model, ema, calib_loader, device=device, max_batches=max_train_batches, calibrate_live=False
                )
            with ema.averaged(model):
                if not use_joint_best:
                    val_metrics = evaluate_loader(model, val_loader, refs, device, lambda_e=1.0, lambda_f=1000.0)
                best_val_force_mae_mev = val_metrics["force_mae_mev"]
                best_val_energy_mae_mev = val_metrics["energy_mae_mev"]
                best_val_score_mev = best_val_force_mae_mev + 0.10 * best_val_energy_mae_mev
                best_epoch = epoch
                atomic_torch_save(
                    {
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_force_mae_mev": best_val_force_mae_mev,
                        "best_val_energy_mae_mev": best_val_energy_mae_mev,
                        "best_val_score_mev": best_val_score_mev,
                        "model": model.state_dict(),
                        "val_metrics": val_metrics,
                        "refs": refs.to_dict(),
                        "config": model_config,
                    },
                    best_ckpt_path,
                )

        dt = time.monotonic() - t0
        total_elapsed = elapsed_prior + (time.monotonic() - run_t0)
        cur_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": train_loss,
            "train_energy_mae_mev": train_e_mae_mev,
            "train_force_mae_mev": train_f_mae_mev,
            "val_loss": val_metrics["loss"],
            "val_energy_mae_mev": val_metrics["energy_mae_mev"],
            "val_force_mae_mev": val_metrics["force_mae_mev"],
            "best_val_force_mae_mev": best_val_force_mae_mev,
            "best_val_energy_mae_mev": best_val_energy_mae_mev,
            "best_epoch": best_epoch,
            "updates": updates,
            "nonfinite_batches": nonfinite_batches,
            "epoch_seconds": dt,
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
                "best_val_energy_mae_mev": best_val_energy_mae_mev,
                "best_val_score_mev": best_val_score_mev,
                "best_epoch": best_epoch,
                "diverged_epochs": diverged_epochs,
                "elapsed_seconds": total_elapsed,
                "config": model_config,
                "history": history,
            },
            last_ckpt_path,
        )
        log_tmp = log_path.with_name(".training_log.json.tmp")
        log_tmp.write_text(
            json.dumps(
                {
                    **model_config,
                    "best_epoch": best_epoch,
                    "best_val_force_mae_mev": best_val_force_mae_mev,
                    "best_val_energy_mae_mev": best_val_energy_mae_mev,
                    "elapsed_seconds": total_elapsed,
                    "history": history,
                },
                indent=2,
            )
        )
        log_tmp.replace(log_path)

        if epochs <= 20 or epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved:
            print(
                f"Epoch {epoch:04d}/{epochs:04d} ({dt:5.1f}s) | lr={cur_lr:.2e} | "
                f"Train E: {train_e_mae_mev:6.2f}, F: {train_f_mae_mev:6.2f} | "
                f"Val (EMA) E: {val_metrics['energy_mae_mev']:6.2f} meV, F: {val_metrics['force_mae_mev']:6.2f} meV/A "
                f"(Best F: {best_val_force_mae_mev:6.2f} @ ep {best_epoch})",
                flush=True,
            )

        if early_stop and stopper.should_stop(epoch, min_epochs=early_stop_min_epochs, patience=early_stop_patience):
            print(f"\n[Early Stopping] Triggered at epoch {epoch}.", flush=True)
            break

    panel_results = None
    if evaluate_test and best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"], strict=True)
        eval_bs = max(batch_size * 2, 1)
        panel_results = evaluate_md22_test_set(
            model=model,
            coords=coords,
            nuclear_charges=z_arr,
            energies_ev=energies_ev,
            forces_ev=forces_ev,
            split=split,
            refs=refs,
            device=device,
            batch_size=eval_bs,
        )
        (run_dir / "panel_results.json").write_text(json.dumps(panel_results, indent=2))
        aho = panel_results["all_held_out"]
        mace_e, mace_f = MACE_MD22_REFERENCE_MAE.get(molecule, (float("nan"), float("nan")))
        print(
            f"\n=== Official MD22 Held-Out Test Results ({molecule} seed {seed}, Best Epoch {best_epoch}) ===\n"
            f"  all_held_out (n={aho['n_test']:5d}): "
            f"E MAE = {aho['energy_mae_mev']:6.2f} meV (RMSE {aho['energy_rmse_mev']:6.2f}) | "
            f"F MAE = {aho['force_mae_mev_per_ang']:6.2f} meV/A (RMSE {aho['force_rmse_mev_per_ang']:6.2f})\n"
            f"  [Published MACE (JCP 2023): E={mace_e:.2f} meV, F={mace_f:.2f} meV/A]",
            flush=True,
        )

    return history, panel_results


def main():
    parser = argparse.ArgumentParser(description="Train 5M ASGF (v10/v9/v8/v7/v6/v5) model on official MD22 benchmark")
    parser.add_argument("--model-version", type=str, default="tucip", choices=["tucip", "v10"])
    parser.add_argument("--molecule", type=str, default="Ac-Ala3-NHMe", choices=MD22_MOLECULES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MD22_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=get_output_dir("md22"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument(
        "--split-protocol",
        type=str,
        default="md22_mace",
        choices=["md22_mace", "seeded_permutation"],
    )
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-vec-channels", type=int, default=None)
    parser.add_argument("--num-ax-channels", type=int, default=24)
    parser.add_argument("--num-quad-channels", type=int, default=32)
    parser.add_argument("--num-oct-channels", type=int, default=16)
    parser.add_argument("--k-bond-splats", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--d-bond-vec", type=int, default=16)
    parser.add_argument("--num-ode-steps", type=int, default=2)
    parser.add_argument("--steps-per-stage", type=int, default=3)
    parser.add_argument("--d-ffn", type=int, default=322)
    parser.add_argument("--r-max", type=float, default=5.5)
    parser.add_argument("--r0-intra", type=float, default=0.25)
    parser.add_argument("--max-shift", type=float, default=0.50)
    parser.add_argument("--no-overlap-features", action="store_true")
    parser.add_argument("--isotropic", action="store_true")
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--no-long-range", action="store_true")
    parser.add_argument("--readout-linear-mix", type=float, default=0.15)
    parser.add_argument("--zbl-repulsion", action="store_true")
    parser.add_argument("--zbl-scale", type=float, default=0.15)
    parser.add_argument("--no-covalent-core", action="store_true")
    parser.add_argument("--core-alpha-sr", type=float, default=0.78)
    parser.add_argument("--core-scale", type=float, default=0.60)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accum-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--schedule-epochs", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--recipe",
        type=str,
        default="tucip_mae",
        choices=["tucip_mae", "tucip_rmse", "v10_mae", "v10_rmse"],
    )
    parser.add_argument("--stage2-energy-mult", type=float, default=None)
    parser.add_argument("--stage2-fraction", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--restart-lr-scale", type=float, default=0.25)
    parser.add_argument("--direct-forces", action="store_true")
    parser.add_argument("--checkpoint-ode", action="store_true", default=None)
    parser.add_argument("--no-checkpoint-ode", action="store_false", dest="checkpoint_ode")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--early-stop-min-epochs", type=int, default=1001)
    parser.add_argument("--early-stop-patience", type=int, default=200)
    parser.add_argument("--evaluate-test", action="store_true", default=True)
    parser.add_argument("--no-evaluate-test", action="store_false", dest="evaluate_test")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scheduler", type=str, default=None, choices=["cosine", "plateau"])
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--energy-loss", type=str, default=None, choices=["centered_smooth_l1", "smooth_l1", "mae", "mse"])
    parser.add_argument("--force-loss", type=str, default=None, choices=["vec_charbonnier", "smooth_l1", "mae", "mse", "huber"])
    parser.add_argument("--smooth-l1-beta", type=float, default=0.002)
    parser.add_argument("--force-huber-delta", type=float, default=0.02)
    parser.add_argument("--lambda-e", type=float, default=None)
    parser.add_argument("--lambda-f", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    train_md22(
        molecule=args.molecule,
        data_root=args.data_root,
        output_dir=args.output_dir,
        seed=args.seed,
        split_seed=args.split_seed,
        split_protocol=args.split_protocol,
        model_version=args.model_version,
        hidden_dim=args.hidden_dim,
        num_vec_channels=args.num_vec_channels,
        num_ax_channels=args.num_ax_channels,
        num_quad_channels=args.num_quad_channels,
        num_oct_channels=args.num_oct_channels,
        k_bond_splats=args.k_bond_splats,
        num_layers=args.num_layers,
        d_bond_vec=args.d_bond_vec,
        num_ode_steps=args.num_ode_steps,
        steps_per_stage=args.steps_per_stage,
        d_ffn=args.d_ffn,
        r_max=args.r_max,
        r0_intra=args.r0_intra,
        max_shift=args.max_shift,
        overlap_features=not args.no_overlap_features,
        anisotropic=not args.isotropic,
        variant=args.variant,
        long_range=not args.no_long_range,
        readout_linear_mix=args.readout_linear_mix,
        zbl_repulsion=args.zbl_repulsion,
        zbl_scale=args.zbl_scale,
        covalent_core=not args.no_covalent_core,
        core_alpha_sr=args.core_alpha_sr,
        core_scale=args.core_scale,
        direct_forces=args.direct_forces,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        epochs=args.epochs,
        schedule_epochs=args.schedule_epochs,
        weight_decay=args.weight_decay,
        recipe=args.recipe,
        stage2_energy_mult=args.stage2_energy_mult,
        stage2_fraction=args.stage2_fraction,
        lr=args.lr,
        restart_lr_scale=args.restart_lr_scale,
        ema_decay=args.ema_decay,
        scheduler_type=args.scheduler,
        warmup_epochs=args.warmup_epochs,
        energy_loss_kind=args.energy_loss,
        force_loss_kind=args.force_loss,
        smooth_l1_beta=args.smooth_l1_beta,
        force_huber_delta=args.force_huber_delta,
        lambda_e=args.lambda_e,
        lambda_f=args.lambda_f,
        checkpoint_ode=args.checkpoint_ode,
        max_train_batches=args.max_train_batches,
        early_stop=args.early_stop,
        early_stop_min_epochs=args.early_stop_min_epochs,
        early_stop_patience=args.early_stop_patience,
        evaluate_test=args.evaluate_test,
        resume=args.resume,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
