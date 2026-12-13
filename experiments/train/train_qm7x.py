"""
trainer_qm7x.py: Train & evaluate ~5.0M TUCIP (ASGFQM7XV10) on the QM7-X PBE0+MBD
benchmark (4,195,237 structures across 6,950 H, C, N, O, S, Cl molecular graphs).

Supports two strict zero-leakage modes:
  - --mode screen100k : Stage-1 validation-only screening on 100,000 Cl/molecule-stratified
                        training frames, evaluated every epoch on BOTH val_known_fast (10,100
                        conformations) and val_unseen_mols (10,100 conformations across 25
                        held-out validation idmols). Held-out test evaluation is hard-disabled.
  - --mode full3p6m   : Official SpookyNet / SO3krates full-dataset training on 3,600,000 frames,
                        evaluated on val_known + val_unseen_mols during training and on the
                        official 10,100 test_known + 10,100 test_unknown (25 idmols) panels at
                        completion from best.pt.

Supports single-GPU execution and single-node multi-GPU torchrun DistributedDataParallel (DDP).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from tucip.data.qm7x import (
    ASGFQM7XV10,
    DEFAULT_QM7X_CACHE_DIR,
    DEFAULT_QM7X_RAW_DIR,
    DistributedMaxAtomsBatchSampler,
    PUBLISHED_QM7X_SOTA_MAE,
    PackedQM7XDataset,
    QM7X_ELEMENT_SYMBOLS,
    build_or_load_qm7x_splits,
    collate_packed_qm7x,
    compute_per_frame_element_counts,
    compute_qm7x_loss,
    evaluate_qm7x_loader,
    fit_qm7x_references,
    prepare_qm7x_binary_cache,
    verify_nonzero_gradients_qm7x,
    verify_o3_equivariance_qm7x_v10,
)
from tucip.common import EMA, EV_TO_MEV, SharedForceReferences, get_output_dir
from tucip.training import WinsorizedZScoreGradClipper, atomic_torch_save, build_weight_decay_groups, parameter_absmax


def _state_dict_is_finite(sd: dict[str, torch.Tensor]) -> bool:
    for v in sd.values():
        if torch.is_floating_point(v) and not bool(torch.isfinite(v).all().item()):
            return False
    return True


def _recover_from_ema_and_clear_momentum(
    raw_model: nn.Module,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
) -> bool:
    """Restore raw_model parameters from finite EMA shadow weights and zero AdamW exp_avg momentum."""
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


def resolve_variant_config(
    variant: str,
    readout_gate: str | None,
    norm_linear_mix: float | None,
    edge_pair_readout: bool | None,
    rbf_beta_scale: float | None,
    cov_s_cap: float | None = None,
) -> tuple[str, float, bool, float, float]:
    if variant == "v10_base":
        dg, dm, dp, dr, dc = "swiglu", 0.0, False, 1.0, 0.0
    elif variant == "v10_qm7x_adapted":
        dg, dm, dp, dr, dc = "sigmoid_glu", 0.10, True, 1.0, 0.0
    elif variant == "v10_qm7x_prod":
        dg, dm, dp, dr, dc = "sigmoid_glu", 0.0, True, 1.0, 3.5
    else:
        raise ValueError(f"Unknown --variant={variant!r}; expected 'v10_base', 'v10_qm7x_adapted', or 'v10_qm7x_prod'")
    return (
        dg if readout_gate is None else readout_gate,
        dm if norm_linear_mix is None else float(norm_linear_mix),
        dp if edge_pair_readout is None else bool(edge_pair_readout),
        dr if rbf_beta_scale is None else float(rbf_beta_scale),
        dc if cov_s_cap is None else float(cov_s_cap),
    )


def calibrate_ema_qm7x_bias(
    raw_model: ASGFQM7XV10,
    ema: EMA,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 80,
    is_ddp: bool = False,
) -> float:
    if "energy_bias" not in ema.shadow:
        return 0.0
    with torch.no_grad():
        with ema.averaged(raw_model):
            offset = raw_model.calibrate_energy_bias_packed(loader, device=device, max_batches=max_batches)
            if is_ddp:
                dist.all_reduce(raw_model.energy_bias.data, op=dist.ReduceOp.AVG)
            calibrated_bias = raw_model.energy_bias.detach().clone()
    if bool(torch.isfinite(calibrated_bias).all().item()):
        ema.shadow["energy_bias"].copy_(calibrated_bias)
    return float(offset)


def evaluate_qm7x_ddp_or_single(
    raw_model: ASGFQM7XV10,
    dataset: PackedQM7XDataset,
    refs: SharedForceReferences,
    device: torch.device,
    eval_max_atoms: int = 1600,
    max_graphs: int = 96,
    num_workers: int = 2,
    rank: int = 0,
    world_size: int = 1,
    eval_max_splat_pairs: int = 115_000,
    k_bond_splats: int = 1,
) -> dict[str, float | int]:
    """Evaluates dataset across 1 or multiple GPUs without duplicate padding frames."""
    if world_size <= 1:
        sampler = DistributedMaxAtomsBatchSampler(
            dataset.atom_counts,
            max_atoms=eval_max_atoms,
            max_graphs=max_graphs,
            max_splat_pairs=eval_max_splat_pairs,
            k_bond_splats=k_bond_splats,
            shuffle=False,
            world_size=1,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_packed_qm7x,
            pin_memory=True,
        )
        return evaluate_qm7x_loader(raw_model, loader, refs, device)

    # Disjoint shard per rank for exact zero-duplication DDP evaluation
    sub_indices = dataset.indices[rank::world_size]
    sub_ds = PackedQM7XDataset(
        dataset.ptr, dataset.Z, dataset.R, dataset.F_ev, dataset.energies_ev, dataset.idmol, sub_indices, refs
    )
    sampler = DistributedMaxAtomsBatchSampler(
        sub_ds.atom_counts,
        max_atoms=eval_max_atoms,
        max_graphs=max_graphs,
        max_splat_pairs=eval_max_splat_pairs,
        k_bond_splats=k_bond_splats,
        shuffle=False,
        world_size=1,
    )
    loader = DataLoader(
        sub_ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_packed_qm7x,
        pin_memory=True,
    )
    local = evaluate_qm7x_loader(raw_model, loader, refs, device)
    vg = max(int(local["n_frames"]) - int(local["n_nonfinite"]), 0)
    vc = max(int(local["n_force_components"]) - int(local["n_nonfinite"]) * 50, 0)
    # Reconstruct exact sums on float64 tensor for all_reduce
    vec = torch.tensor(
        [
            float(local["n_frames"]),
            float(local["n_force_components"]),
            float(local["n_nonfinite"]),
            float(vg),
            float(vc),
            float(local["energy_mae_mev"]) * vg,
            (float(local["energy_rmse_mev"]) ** 2) * vg,
            float(local["energy_mae_mev_per_atom"]) * vg,
            (float(local["energy_rmse_mev_per_atom"]) ** 2) * vg,
            float(local["force_mae_mev_per_ang"]) * vc,
            (float(local["force_rmse_mev_per_ang"]) ** 2) * vc,
        ],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    nf_tot, ncomp_tot, bad_tot, vg_tot, vc_tot, ea, es, epa, eps, fa, fs = vec.tolist()
    vg_safe = max(vg_tot, 1.0)
    vc_safe = max(vc_tot, 1.0)
    return {
        "n_frames": int(round(nf_tot)),
        "n_force_components": int(round(ncomp_tot)),
        "n_nonfinite": int(round(bad_tot)),
        "energy_mae_mev": ea / vg_safe,
        "energy_rmse_mev": math.sqrt(es / vg_safe),
        "energy_mae_mev_per_atom": epa / vg_safe,
        "energy_rmse_mev_per_atom": math.sqrt(eps / vg_safe),
        "force_mae_mev_per_ang": fa / vc_safe,
        "force_rmse_mev_per_ang": math.sqrt(fs / vc_safe),
    }


def train_qm7x(args: argparse.Namespace) -> dict:
    # 1. Precision & Distributed Setup
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        local_rank = 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    is_main = rank == 0
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Keep the screening run validation-only until checkpoint selection.
    evaluate_test = bool(args.evaluate_test) and (args.mode == "full3p6m")
    if args.mode == "screen100k" and args.evaluate_test and is_main:
        print("[Notice] --mode screen100k enforces evaluate_test=False (never evaluate test during screening).", flush=True)

    readout_gate, norm_linear_mix, edge_pair_readout, rbf_beta_scale, cov_s_cap = resolve_variant_config(
        args.variant, args.readout_gate, args.norm_linear_mix, args.edge_pair_readout, args.rbf_beta_scale, args.cov_s_cap
    )

    run_name = f"qm7x_{args.mode}_{args.variant}_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    # 2. Data Cache, Splits, and Strict Train-Only References
    cache_dir = Path(args.cache_dir)
    if is_main:
        prepare_qm7x_binary_cache(cache_dir=cache_dir, raw_dir=Path(args.raw_dir))
        build_or_load_qm7x_splits(cache_dir=cache_dir, split_seed=args.split_seed)
    if is_ddp:
        dist.barrier()

    splits = build_or_load_qm7x_splits(cache_dir=cache_dir, split_seed=args.split_seed)
    ptr = np.load(cache_dir / "ptr.npy")
    Z = np.load(cache_dir / "Z.npy")
    R = np.load(cache_dir / "R.npy", mmap_mode="r")
    F_tot = np.load(cache_dir / "F_tot.npy", mmap_mode="r")
    E_tot = np.load(cache_dir / "E_tot.npy")
    idmol = np.load(cache_dir / "idmol.npy")
    elem_counts_all = compute_per_frame_element_counts(ptr, Z)

    active_train_idx = splits["screen_train_100k_idx"] if args.mode == "screen100k" else splits["train_3p6m_idx"]
    ref_json = run_dir / "reference_energies.json"
    if ref_json.exists():
        rd = json.loads(ref_json.read_text())
        refs = SharedForceReferences(
            per_element={int(k): float(v) for k, v in rd["per_element"].items()},
            residual_mean=float(rd["residual_mean"]),
            residual_std=float(rd["residual_std"]),
        )
    else:
        refs = fit_qm7x_references(ptr, Z, E_tot, F_tot, active_train_idx, elem_counts_all=elem_counts_all)
        if is_main:
            ref_json.write_text(
                json.dumps(
                    {
                        "mode": args.mode,
                        "split_seed": args.split_seed,
                        "n_train_fit": int(active_train_idx.size),
                        "per_element": {str(k): v for k, v in refs.per_element.items()},
                        "per_element_symbols": {QM7X_ELEMENT_SYMBOLS[k]: v for k, v in refs.per_element.items()},
                        "residual_mean": refs.residual_mean,
                        "residual_std": refs.residual_std,
                        "shared_force_std_mev_per_ang": refs.residual_std * EV_TO_MEV,
                    },
                    indent=2,
                )
            )
    if is_ddp:
        dist.barrier()

    train_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, active_train_idx, refs, elem_counts_all)
    val_known_fast_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, splits["val_known_fast_idx"], refs, elem_counts_all)
    val_unseen_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, splits["val_unseen_idx"], refs, elem_counts_all)

    ref_atoms = float(train_ds.atom_counts.mean())
    if is_main:
        (run_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "split_seed": args.split_seed,
                    "n_train": len(train_ds),
                    "n_val_known_fast": len(val_known_fast_ds),
                    "n_val_known_full": int(splits["val_known_idx"].size),
                    "n_val_unseen_mols": len(val_unseen_ds),
                    "val_unseen_idmols": splits["val_unseen_idmols"].tolist(),
                    "n_test_known": int(splits["test_known_idx"].size),
                    "n_test_unknown": int(splits["test_unknown_idx"].size),
                    "published_unknown_idmols": splits["published_unknown_idmols"].tolist(),
                    "mean_train_atoms": ref_atoms,
                },
                indent=2,
            )
        )

    train_sampler = DistributedMaxAtomsBatchSampler(
        train_ds.atom_counts,
        max_atoms=args.max_atoms,
        max_graphs=args.max_graphs,
        max_splat_pairs=args.max_splat_pairs,
        k_bond_splats=args.k_bond_splats,
        shuffle=True,
        seed=args.seed,
        rank=rank,
        world_size=world_size,
        drop_last_ddp=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_packed_qm7x,
        pin_memory=True,
    )
    n_cal = min(int(active_train_idx.size), 4096)
    cal_stride = max(int(active_train_idx.size) // max(n_cal, 1), 1)
    bias_cal_idx = active_train_idx[::cal_stride][:n_cal]
    bias_cal_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, bias_cal_idx, refs, elem_counts_all)
    bias_cal_sampler = DistributedMaxAtomsBatchSampler(
        bias_cal_ds.atom_counts,
        max_atoms=args.eval_max_atoms,
        max_graphs=args.max_graphs,
        max_splat_pairs=args.eval_max_splat_pairs,
        k_bond_splats=args.k_bond_splats,
        shuffle=False,
        rank=rank,
        world_size=world_size,
    )
    bias_cal_loader = DataLoader(
        bias_cal_ds,
        batch_sampler=bias_cal_sampler,
        num_workers=0,
        collate_fn=collate_packed_qm7x,
        pin_memory=True,
    )

    # 3. Model Initialization & Pre-Training O(3) + Active-Gradient Audits
    torch.manual_seed(args.seed)
    raw_model = ASGFQM7XV10(
        max_z=100,
        hidden_dim=args.hidden_dim,
        num_vec_channels=args.num_vec_channels,
        num_quad_channels=args.num_quad_channels,
        k_bond_splats=args.k_bond_splats,
        num_layers=args.num_layers,
        d_edge=args.d_edge,
        d_bond_vec=args.d_bond_vec,
        num_fourier_shells=args.num_fourier_shells,
        num_radial=args.num_radial,
        num_heads=args.num_heads,
        d_ffn=args.d_ffn,
        r_max=args.r_max,
        r0=args.r0,
        r0_intra=args.r0_intra,
        max_shift=args.max_shift,
        eps_vq=args.eps_vq,
        inv_norm_eps=args.inv_norm_eps,
        norm_linear_mix=norm_linear_mix,
        rbf_beta_scale=rbf_beta_scale,
        edge_pair_readout=edge_pair_readout,
        readout_gate=readout_gate,
        cov_s_cap=cov_s_cap,
        long_range=args.long_range,
        readout_linear_mix=args.readout_linear_mix,
        covalent_core=args.covalent_core,
        core_alpha_sr=args.core_alpha_sr,
        core_scale=args.core_scale,
        direct_forces=False,
        scale_bias_per_atom=True,
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
    ).to(device)

    n_trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    n_allocated = sum(p.numel() for p in raw_model.parameters())

    o3_stats = verify_o3_equivariance_qm7x_v10(raw_model, device=device, atol=1e-4)
    n_active_tensors = verify_nonzero_gradients_qm7x(raw_model, device=device)
    startup_audits = {**o3_stats, "active_grad_tensors": n_active_tensors}
    if is_main:
        print(
            f"[QM7-X Startup Audit | variant={args.variant} (gate={readout_gate}, norm_mix={norm_linear_mix:g}, "
            f"pair_head={edge_pair_readout}) | params={n_trainable:,} trainable / {n_allocated:,} allocated | "
            f"world_size={world_size}]\n"
            f"  det=+1 (E={o3_stats['energy_err_proper']:.2e}, F={o3_stats['force_err_proper']:.2e}) | "
            f"det=-1 (E={o3_stats['energy_err_improper']:.2e}, F={o3_stats['force_err_improper']:.2e}) | "
            f"Active grad tensors: {n_active_tensors}",
            flush=True,
        )

    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if is_ddp
        else raw_model
    )

    # 4. Optimizer, Step-Horizon Cosine Schedule, EMA & Clipper
    ema_d1 = args.ema_decay if args.ema_decay is not None else (0.9995 if args.mode == "screen100k" else 0.9999)
    ema_d2 = (
        args.stage2_ema_decay if args.stage2_ema_decay is not None else (0.9992 if args.mode == "screen100k" else 0.9998)
    )
    use_fused_opt = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        build_weight_decay_groups(raw_model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.999),
        fused=use_fused_opt,
    )
    ema = EMA(raw_model, decay=ema_d1)
    clipper = WinsorizedZScoreGradClipper(threshold=2.5, alpha=0.99, warmup=25, warmup_max_norm=1_000.0, min_ceiling=150.0)

    schedule_epochs = args.schedule_epochs if args.schedule_epochs is not None else args.epochs
    stage2_start_epoch = max(int(math.floor(0.80 * schedule_epochs)) + 1, 2)

    start_epoch = 1
    resume_step = 0
    resume_accum: dict | None = None
    best_val_score = float("inf")
    best_epoch: int | str = 0
    best_metrics_summary: dict[str, float] = {}
    history: list[dict] = []
    subepoch_checkpoints: list[dict] = []
    elapsed_prior = 0.0
    resolved_variant_dict = {
        "variant": args.variant,
        "readout_gate": readout_gate,
        "norm_linear_mix": norm_linear_mix,
        "edge_pair_readout": edge_pair_readout,
        "rbf_beta_scale": rbf_beta_scale,
        "cov_s_cap": cov_s_cap,
    }

    run_settings = {
        key: getattr(args, key) for key in (
            "warmup_epochs", "lr", "min_lr", "max_atoms", "max_splat_pairs", "max_graphs",
            "eval_max_atoms", "eval_max_splat_pairs", "ckpt_every_steps", "first_epoch_ckpt_every_steps",
        )
    }
    last_ckpt = ckpt_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        opt_sd = ckpt["optimizer_state_dict"]
        for pg in opt_sd.get("param_groups", []):
            pg["fused"] = use_fused_opt
        optimizer.load_state_dict(opt_sd)
        if use_fused_opt:
            for st in optimizer.state.values():
                if isinstance(st, dict) and torch.is_tensor(st.get("step")):
                    st["step"] = st["step"].to(device=device, dtype=torch.float32)
        ema.load_state_dict(ckpt["ema_state_dict"])
        clipper.load_state_dict(ckpt["clipper_state_dict"])
        resume_step = int(ckpt.get("step_in_epoch", 0))
        if resume_step > 0:
            start_epoch = int(ckpt["epoch"])
            resume_accum = dict(ckpt.get("partial_epoch_accum") or {})
        else:
            start_epoch = int(ckpt["epoch"]) + 1
        best_val_score = float(ckpt.get("best_val_score", float("inf")))
        best_epoch = ckpt.get("best_epoch", 0)
        best_metrics_summary = dict(ckpt.get("best_metrics_summary", {}))
        history = list(ckpt.get("history", []))
        subepoch_checkpoints = list(ckpt.get("subepoch_checkpoints", []))
        elapsed_prior = float(ckpt.get("elapsed_seconds", 0.0))
        if is_main:
            loc = f"epoch {start_epoch} step {resume_step + 1}" if resume_step > 0 else f"epoch {start_epoch}"
            print(f"[Resume] Loaded {last_ckpt} (saved ep={ckpt['epoch']}, step={resume_step}) -> resuming {loc}", flush=True)

    def lr_for_progress(ep_float: float) -> float:
        if ep_float < args.warmup_epochs:
            return args.min_lr + (args.lr - args.min_lr) * (ep_float / max(args.warmup_epochs, 1e-6))
        prog = min(max((ep_float - args.warmup_epochs) / max(schedule_epochs - args.warmup_epochs, 1e-6), 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    t_campaign_start = time.time()
    scale_mev = refs.residual_std * EV_TO_MEV

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        init_step = resume_step if (epoch == start_epoch and resume_step > 0) else 0
        train_sampler.set_epoch(epoch, start_step=init_step)
        n_steps = train_sampler.total_steps()
        in_stage2 = epoch >= stage2_start_epoch
        cur_lambda_e = args.lambda_e * (args.stage2_energy_mult if in_stage2 else 1.0)
        ema.decay = ema_d2 if in_stage2 else ema_d1

        model.train()
        if init_step > 0 and resume_accum is not None:
            tr_loss_sum = float(resume_accum.get("tr_loss_sum", 0.0))
            tr_e_abs_gpu = torch.tensor(float(resume_accum.get("tr_e_abs_sum", 0.0)), device=device, dtype=torch.float64)
            tr_f_abs_gpu = torch.tensor(float(resume_accum.get("tr_f_abs_sum", 0.0)), device=device, dtype=torch.float64)
            tr_graphs = int(resume_accum.get("tr_graphs", 0))
            tr_f_comps = int(resume_accum.get("tr_f_comps", 0))
            nonfinite_batches = int(resume_accum.get("nonfinite_batches", 0))
            gnorm_sum = float(resume_accum.get("gnorm_sum", 0.0))
            updates = int(resume_accum.get("updates", 0))
            ep_prior_secs = float(resume_accum.get("ep_elapsed_seconds", 0.0))
            recovery_event = resume_accum.get("recovery_event", None)
        else:
            tr_loss_sum = 0.0
            tr_e_abs_gpu = torch.zeros((), device=device, dtype=torch.float64)
            tr_f_abs_gpu = torch.zeros((), device=device, dtype=torch.float64)
            tr_graphs = 0
            tr_f_comps = 0
            nonfinite_batches = 0
            gnorm_sum = 0.0
            updates = 0
            ep_prior_secs = 0.0
            recovery_event = None
        resume_step = 0
        resume_accum = None
        consecutive_skips = 0
        last_log_step = init_step
        last_subckpt_step = init_step
        interval = args.ckpt_every_steps
        if epoch == 1 and args.first_epoch_ckpt_every_steps is not None:
            interval = args.first_epoch_ckpt_every_steps

        for step_idx, batch in enumerate(train_loader, start=init_step + 1):
            ep_prog = (epoch - 1) + (step_idx - 1) / max(n_steps, 1)
            cur_lr = lr_for_progress(ep_prog)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            R_b = batch["R"].to(device, non_blocking=True)
            Z_b = batch["Z"].to(device, non_blocking=True)
            atom_batch = batch["atom_batch"].to(device, non_blocking=True)
            n_atoms = batch["n_atoms"].to(device, non_blocking=True)
            max_atoms_b = batch.get("max_atoms")
            E_std_ref = batch["E_std"].to(device, non_blocking=True)
            F_std_ref = batch["F_std"].to(device, non_blocking=True)
            B = int(n_atoms.numel())

            optimizer.zero_grad(set_to_none=True)
            if is_ddp:
                E_std_pred, F_std_pred = model(
                    R_b,
                    Z_b,
                    atom_batch=atom_batch,
                    n_graphs=B,
                    n_atoms=n_atoms,
                    compute_forces=True,
                    return_standardized=True,
                    atoms_are_contiguous=True,
                    max_atoms_in_batch=max_atoms_b,
                )
            else:
                E_std_pred, F_std_pred = raw_model.forward_packed(
                    R_b,
                    Z_b,
                    atom_batch,
                    n_graphs=B,
                    n_atoms=n_atoms,
                    compute_forces=True,
                    return_standardized=True,
                    atoms_are_contiguous=True,
                    max_atoms_in_batch=max_atoms_b,
                )

            loss = compute_qm7x_loss(
                E_std_pred=E_std_pred,
                E_std_ref=E_std_ref,
                n_atoms=n_atoms,
                F_std_pred=F_std_pred,
                F_std_ref=F_std_ref,
                energy_loss_mode=args.energy_loss_mode,
                energy_loss_kind=args.energy_loss_kind,
                force_loss_kind=args.force_loss_kind,
                smooth_l1_beta=args.smooth_l1_beta,
                force_charbonnier_eps=args.force_charbonnier_eps,
                lambda_e=cur_lambda_e,
                lambda_f=args.lambda_f,
                ref_atoms=ref_atoms,
            )

            if updates >= 100 and tr_graphs > 0:
                mean_loss_so_far = tr_loss_sum / max(tr_graphs, 1)
                eff_max_loss = min(args.max_valid_loss, max(60.0 * mean_loss_so_far, 60.0))
            else:
                eff_max_loss = args.max_valid_loss

            loss_val = float(loss.detach().item())
            loss_is_ok = math.isfinite(loss_val) and (loss_val <= eff_max_loss)
            if is_ddp:
                batch_ok = torch.tensor(float(loss_is_ok), device=device)
                dist.all_reduce(batch_ok, op=dist.ReduceOp.MIN)
                loss_is_ok = batch_ok.item() >= 0.5
            if not loss_is_ok:
                nonfinite_batches += 1
                consecutive_skips += 1
                del loss, E_std_pred, F_std_pred
                optimizer.zero_grad(set_to_none=True)
                if consecutive_skips >= 5:
                    if _recover_from_ema_and_clear_momentum(raw_model, ema, optimizer):
                        recovery_event = f"restored_ema_loss_ep{epoch}_step{step_idx}"
                        if is_main:
                            print(
                                f"  [Recovery Ep {epoch:03d} step {step_idx:5d}] Restored EMA weights & cleared momentum "
                                f"after {consecutive_skips} consecutive bad-loss batches (last loss={loss_val:.3g} > {eff_max_loss:.1f})",
                                flush=True,
                            )
                    consecutive_skips = 0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            E_pred_det = E_std_pred.detach()
            F_pred_det = F_std_pred.detach()
            del E_std_pred, F_std_pred

            loss.backward()
            del loss

            grads_check = [p.grad.detach() for p in raw_model.parameters() if p.requires_grad and p.grad is not None]
            if grads_check:
                pre_gnorm = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads_check))).item())
            else:
                pre_gnorm = 0.0
            del grads_check
            if clipper.count >= clipper.warmup and clipper.mean > 0.0:
                eff_max_gnorm = min(args.max_valid_gnorm, max(40.0 * clipper.mean, 15000.0))
            else:
                eff_max_gnorm = args.max_valid_gnorm
            gnorm_is_ok = math.isfinite(pre_gnorm) and (pre_gnorm <= eff_max_gnorm)
            if is_ddp:
                gnorm_ok = torch.tensor(float(gnorm_is_ok), device=device)
                dist.all_reduce(gnorm_ok, op=dist.ReduceOp.MIN)
                gnorm_is_ok = gnorm_ok.item() >= 0.5
            if not gnorm_is_ok:
                nonfinite_batches += 1
                consecutive_skips += 1
                del E_pred_det, F_pred_det
                optimizer.zero_grad(set_to_none=True)
                if consecutive_skips >= 5:
                    if _recover_from_ema_and_clear_momentum(raw_model, ema, optimizer):
                        recovery_event = f"restored_ema_gnorm_ep{epoch}_step{step_idx}"
                        if is_main:
                            print(
                                f"  [Recovery Ep {epoch:03d} step {step_idx:5d}] Restored EMA weights & cleared momentum "
                                f"after {consecutive_skips} consecutive high-gnorm batches (last gnorm={pre_gnorm:.3g} > {eff_max_gnorm:.1f})",
                                flush=True,
                            )
                    consecutive_skips = 0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            raw_gnorm = clipper(raw_model.parameters(), precomputed_norm=pre_gnorm)
            optimizer.step()
            consecutive_skips = 0
            ema.update(raw_model)
            updates += 1
            gnorm_sum += raw_gnorm

            with torch.no_grad():
                de_mev = (E_pred_det.double() - E_std_ref.double()) * scale_mev
                df_mev = (F_pred_det.double() - F_std_ref.double()) * scale_mev
                tr_loss_sum += loss_val * B
                tr_e_abs_gpu += de_mev.abs().sum()
                tr_f_abs_gpu += df_mev.abs().sum()
                tr_graphs += B
                tr_f_comps += int(F_std_ref.numel())
            del E_pred_det, F_pred_det

            if is_main and args.log_interval > 0 and (step_idx - last_log_step) >= args.log_interval:
                last_log_step = (step_idx // args.log_interval) * args.log_interval
                tr_e_abs_sum = float(tr_e_abs_gpu.item())
                tr_f_abs_sum = float(tr_f_abs_gpu.item())
                print(
                    f"  [Ep {epoch:03d}/{args.epochs:03d} | step {step_idx:5d}/{n_steps:5d}] "
                    f"lr={cur_lr:.2e} | tr_E={tr_e_abs_sum/max(tr_graphs,1):.2f} meV | "
                    f"tr_F={tr_f_abs_sum/max(tr_f_comps,1):.2f} meV/A | "
                    f"gnorm={gnorm_sum/max(updates,1):.1f} | nf={nonfinite_batches} ({ep_prior_secs + (time.time()-ep_t0):.1f}s)",
                    flush=True,
                )

            if (
                interval > 0
                and (step_idx - last_subckpt_step) >= interval
                and (n_steps - step_idx) >= 1000
            ):
                last_subckpt_step = (step_idx // interval) * interval
                tr_e_abs_sum = float(tr_e_abs_gpu.item())
                tr_f_abs_sum = float(tr_f_abs_gpu.item())
                calibrate_ema_qm7x_bias(raw_model, ema, bias_cal_loader, device=device, max_batches=80, is_ddp=is_ddp)
                with ema.averaged(raw_model):
                    vk_sub = evaluate_qm7x_ddp_or_single(
                        raw_model,
                        val_known_fast_ds,
                        refs,
                        device,
                        eval_max_atoms=args.eval_max_atoms,
                        max_graphs=args.max_graphs,
                        num_workers=args.num_workers,
                        rank=rank,
                        world_size=world_size,
                        eval_max_splat_pairs=args.eval_max_splat_pairs,
                        k_bond_splats=args.k_bond_splats,
                    )
                    vu_sub = evaluate_qm7x_ddp_or_single(
                        raw_model,
                        val_unseen_ds,
                        refs,
                        device,
                        eval_max_atoms=args.eval_max_atoms,
                        max_graphs=args.max_graphs,
                        num_workers=args.num_workers,
                        rank=rank,
                        world_size=world_size,
                        eval_max_splat_pairs=args.eval_max_splat_pairs,
                        k_bond_splats=args.k_bond_splats,
                    )
                model.train()

                sub_f = 0.5 * (float(vk_sub["force_mae_mev_per_ang"]) + float(vu_sub["force_mae_mev_per_ang"]))
                sub_e = 0.5 * (float(vk_sub["energy_mae_mev"]) + float(vu_sub["energy_mae_mev"]))
                sub_score = sub_f + 0.25 * sub_e
                sub_nf = int(vk_sub["n_nonfinite"]) + int(vu_sub["n_nonfinite"])
                sub_tag = f"{epoch}.{step_idx}"
                sub_is_best = (sub_nf == 0) and (sub_score < best_val_score)
                if sub_is_best:
                    best_val_score = sub_score
                    best_epoch = sub_tag
                    best_metrics_summary = {
                        "val_known_energy_mae_mev": float(vk_sub["energy_mae_mev"]),
                        "val_known_force_mae_mev_per_ang": float(vk_sub["force_mae_mev_per_ang"]),
                        "val_unseen_energy_mae_mev": float(vu_sub["energy_mae_mev"]),
                        "val_unseen_force_mae_mev_per_ang": float(vu_sub["force_mae_mev_per_ang"]),
                        "val_score_mev": sub_score,
                    }

                cur_ep_secs = ep_prior_secs + (time.time() - ep_t0)
                total_elapsed_sub = elapsed_prior + (time.time() - t_campaign_start)
                sub_rec = {
                    "epoch": epoch,
                    "step_in_epoch": step_idx,
                    "n_steps": n_steps,
                    "lr": cur_lr,
                    "lambda_e": cur_lambda_e,
                    "train_energy_mae_mev": tr_e_abs_sum / max(tr_graphs, 1),
                    "train_force_mae_mev_per_ang": tr_f_abs_sum / max(tr_f_comps, 1),
                    "val_known": vk_sub,
                    "val_unseen_mols": vu_sub,
                    "val_score_mev": sub_score,
                    "best_val_score_mev": best_val_score,
                    "best_epoch": best_epoch,
                    "nonfinite_batches": nonfinite_batches,
                    "elapsed_seconds": total_elapsed_sub,
                }
                subepoch_checkpoints.append(sub_rec)

                if is_main:
                    print(
                        f"  [SubCkpt Ep {epoch:03d} step {step_idx:5d}/{n_steps:5d}] lr={cur_lr:.2e} | "
                        f"ValKnown E={vk_sub['energy_mae_mev']:.2f} meV F={vk_sub['force_mae_mev_per_ang']:.2f} meV/A | "
                        f"ValUnseen E={vu_sub['energy_mae_mev']:.2f} meV F={vu_sub['force_mae_mev_per_ang']:.2f} meV/A | "
                        f"Best@{best_epoch}={best_val_score:.2f} | nf={nonfinite_batches}/{sub_nf}",
                        flush=True,
                    )
                    sub_payload = {
                        "epoch": epoch,
                        "step_in_epoch": step_idx,
                        "partial_epoch_accum": {
                            "tr_loss_sum": tr_loss_sum,
                            "tr_e_abs_sum": tr_e_abs_sum,
                            "tr_f_abs_sum": tr_f_abs_sum,
                            "tr_graphs": tr_graphs,
                            "tr_f_comps": tr_f_comps,
                            "nonfinite_batches": nonfinite_batches,
                            "gnorm_sum": gnorm_sum,
                            "updates": updates,
                            "ep_elapsed_seconds": cur_ep_secs,
                            "recovery_event": recovery_event,
                        },
                        "config": vars(args),
                        "resolved_variant": resolved_variant_dict,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "ema_state_dict": ema.state_dict(),
                        "clipper_state_dict": clipper.state_dict(),
                        "best_val_score": best_val_score,
                        "best_epoch": best_epoch,
                        "best_metrics_summary": best_metrics_summary,
                        "history": history,
                        "subepoch_checkpoints": subepoch_checkpoints,
                        "elapsed_seconds": total_elapsed_sub,
                    }
                    atomic_torch_save(sub_payload, last_ckpt)
                    if sub_is_best:
                        with ema.averaged(raw_model):
                            best_sub_payload = {
                                "epoch": sub_tag,
                                "config": vars(args),
                                "resolved_variant": resolved_variant_dict,
                                "model_state_dict": raw_model.state_dict(),
                                "references": {
                                    "per_element": refs.per_element,
                                    "residual_mean": refs.residual_mean,
                                    "residual_std": refs.residual_std,
                                },
                                "val_known": vk_sub,
                                "val_unseen_mols": vu_sub,
                                "val_score_mev": sub_score,
                            }
                            atomic_torch_save(best_sub_payload, ckpt_dir / "best.pt")

                    sub_log_doc = {
                        "dataset": "qm7x",
                        "mode": args.mode,
                        "variant": args.variant,
                        "resolved_variant": resolved_variant_dict,
                        "run_settings": run_settings,
                        "seed": args.seed,
                        "split_seed": args.split_seed,
                        "world_size": world_size,
                        "epochs": args.epochs,
                        "schedule_epochs": schedule_epochs,
                        "stage2_start_epoch": stage2_start_epoch,
                        "n_train": len(train_ds),
                        "n_participating_trainable_params": n_trainable,
                        "n_allocated_params": n_allocated,
                        "startup_audits": startup_audits,
                        "best_epoch": best_epoch,
                        "best_val_score_mev": best_val_score,
                        "best_metrics_summary": best_metrics_summary,
                        "elapsed_seconds": total_elapsed_sub,
                        "history": history,
                        "subepoch_checkpoints": subepoch_checkpoints,
                    }
                    (run_dir / "training_log.json").write_text(json.dumps(sub_log_doc, indent=2))
                if is_ddp:
                    dist.barrier()

        tr_e_abs_sum = float(tr_e_abs_gpu.item())
        tr_f_abs_sum = float(tr_f_abs_gpu.item())
        if is_ddp:
            tr_vec = torch.tensor(
                [tr_loss_sum, tr_e_abs_sum, tr_f_abs_sum, float(tr_graphs), float(tr_f_comps), float(nonfinite_batches)],
                device=device,
                dtype=torch.float64,
            )
            dist.all_reduce(tr_vec, op=dist.ReduceOp.SUM)
            tr_loss_sum, tr_e_abs_sum, tr_f_abs_sum, tr_g_f, tr_fc_f, nf_f = tr_vec.tolist()
            tr_graphs = int(round(tr_g_f))
            tr_f_comps = int(round(tr_fc_f))
            nonfinite_batches = int(round(nf_f))

        # Calibrate size-extensive per-atom energy bias under EMA on fixed bias_cal_loader
        calibrate_ema_qm7x_bias(raw_model, ema, bias_cal_loader, device=device, max_batches=80, is_ddp=is_ddp)

        # Evaluate EMA shadow weights on BOTH val_known_fast (10.1k) and val_unseen_mols (10.1k)
        with ema.averaged(raw_model):
            vk_metrics = evaluate_qm7x_ddp_or_single(
                raw_model,
                val_known_fast_ds,
                refs,
                device,
                eval_max_atoms=args.eval_max_atoms,
                max_graphs=args.max_graphs,
                num_workers=args.num_workers,
                rank=rank,
                world_size=world_size,
                eval_max_splat_pairs=args.eval_max_splat_pairs,
                k_bond_splats=args.k_bond_splats,
            )
            vu_metrics = evaluate_qm7x_ddp_or_single(
                raw_model,
                val_unseen_ds,
                refs,
                device,
                eval_max_atoms=args.eval_max_atoms,
                max_graphs=args.max_graphs,
                num_workers=args.num_workers,
                rank=rank,
                world_size=world_size,
                eval_max_splat_pairs=args.eval_max_splat_pairs,
                k_bond_splats=args.k_bond_splats,
            )

        # Balanced known + unseen validation selection score (in meV / meV/A units)
        mean_val_f = 0.5 * (float(vk_metrics["force_mae_mev_per_ang"]) + float(vu_metrics["force_mae_mev_per_ang"]))
        mean_val_e = 0.5 * (float(vk_metrics["energy_mae_mev"]) + float(vu_metrics["energy_mae_mev"]))
        val_score = mean_val_f + 0.25 * mean_val_e
        val_nf = int(vk_metrics["n_nonfinite"]) + int(vu_metrics["n_nonfinite"])

        is_best = (val_nf == 0) and (val_score < best_val_score)
        if is_best:
            best_val_score = val_score
            best_epoch = epoch
            best_metrics_summary = {
                "val_known_energy_mae_mev": float(vk_metrics["energy_mae_mev"]),
                "val_known_force_mae_mev_per_ang": float(vk_metrics["force_mae_mev_per_ang"]),
                "val_unseen_energy_mae_mev": float(vu_metrics["energy_mae_mev"]),
                "val_unseen_force_mae_mev_per_ang": float(vu_metrics["force_mae_mev_per_ang"]),
                "val_score_mev": val_score,
            }

        ep_secs = ep_prior_secs + (time.time() - ep_t0)
        total_elapsed = elapsed_prior + (time.time() - t_campaign_start)
        end_lr = optimizer.param_groups[0]["lr"]

        ep_record = {
            "epoch": epoch,
            "lr": end_lr,
            "lambda_e": cur_lambda_e,
            "train_loss": tr_loss_sum / max(tr_graphs, 1),
            "train_energy_mae_mev": tr_e_abs_sum / max(tr_graphs, 1),
            "train_force_mae_mev_per_ang": tr_f_abs_sum / max(tr_f_comps, 1),
            "val_known": vk_metrics,
            "val_unseen_mols": vu_metrics,
            "val_score_mev": val_score,
            "best_val_score_mev": best_val_score,
            "best_epoch": best_epoch,
            "updates_per_rank": updates,
            "nonfinite_batches": nonfinite_batches,
            "recovery": recovery_event,
            "grad_norm_mean": gnorm_sum / max(updates, 1),
            "param_absmax": parameter_absmax(raw_model),
            "epoch_seconds": ep_secs,
        }
        history.append(ep_record)

        if is_main:
            print(
                f"Ep {epoch:03d}/{args.epochs:03d} | lr={end_lr:.2e} | "
                f"ValKnown E={vk_metrics['energy_mae_mev']:.2f} meV F={vk_metrics['force_mae_mev_per_ang']:.2f} meV/A | "
                f"ValUnseen E={vu_metrics['energy_mae_mev']:.2f} meV F={vu_metrics['force_mae_mev_per_ang']:.2f} meV/A | "
                f"Best@{best_epoch}={best_val_score:.2f} | nf={nonfinite_batches}/{val_nf} | {ep_secs:.1f}s",
                flush=True,
            )

            ckpt_payload = {
                "epoch": epoch,
                "step_in_epoch": 0,
                "partial_epoch_accum": None,
                "config": vars(args),
                "resolved_variant": resolved_variant_dict,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "clipper_state_dict": clipper.state_dict(),
                "best_val_score": best_val_score,
                "best_epoch": best_epoch,
                "best_metrics_summary": best_metrics_summary,
                "history": history,
                "subepoch_checkpoints": subepoch_checkpoints,
                "elapsed_seconds": total_elapsed,
            }
            atomic_torch_save(ckpt_payload, last_ckpt)
            if is_best:
                with ema.averaged(raw_model):
                    best_payload = {
                        "epoch": epoch,
                        "config": vars(args),
                        "resolved_variant": resolved_variant_dict,
                        "model_state_dict": raw_model.state_dict(),
                        "references": {
                            "per_element": refs.per_element,
                            "residual_mean": refs.residual_mean,
                            "residual_std": refs.residual_std,
                        },
                        "val_known": vk_metrics,
                        "val_unseen_mols": vu_metrics,
                        "val_score_mev": val_score,
                    }
                    atomic_torch_save(best_payload, ckpt_dir / "best.pt")

            log_doc = {
                "dataset": "qm7x",
                "mode": args.mode,
                "variant": args.variant,
                "resolved_variant": resolved_variant_dict,
                "run_settings": run_settings,
                "seed": args.seed,
                "split_seed": args.split_seed,
                "world_size": world_size,
                "epochs": args.epochs,
                "schedule_epochs": schedule_epochs,
                "stage2_start_epoch": stage2_start_epoch,
                "n_train": len(train_ds),
                "n_participating_trainable_params": n_trainable,
                "n_allocated_params": n_allocated,
                "startup_audits": startup_audits,
                "best_epoch": best_epoch,
                "best_val_score_mev": best_val_score,
                "best_metrics_summary": best_metrics_summary,
                "elapsed_seconds": total_elapsed,
                "history": history,
                "subepoch_checkpoints": subepoch_checkpoints,
            }
            (run_dir / "training_log.json").write_text(json.dumps(log_doc, indent=2))

        if is_ddp:
            dist.barrier()

    panel_results = {}
    best_pt = ckpt_dir / "best.pt"
    if evaluate_test and best_pt.exists():
        best_state = torch.load(best_pt, map_location=device, weights_only=False)
        raw_model.load_state_dict(best_state["model_state_dict"])

        val_known_full_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, splits["val_known_idx"], refs, elem_counts_all)
        test_known_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, splits["test_known_idx"], refs, elem_counts_all)
        test_unknown_ds = PackedQM7XDataset(ptr, Z, R, F_tot, E_tot, idmol, splits["test_unknown_idx"], refs, elem_counts_all)

        vk_full = evaluate_qm7x_ddp_or_single(
            raw_model,
            val_known_full_ds,
            refs,
            device,
            args.eval_max_atoms,
            args.max_graphs,
            args.num_workers,
            rank,
            world_size,
            eval_max_splat_pairs=args.eval_max_splat_pairs,
            k_bond_splats=args.k_bond_splats,
        )
        vu_full = evaluate_qm7x_ddp_or_single(
            raw_model,
            val_unseen_ds,
            refs,
            device,
            args.eval_max_atoms,
            args.max_graphs,
            args.num_workers,
            rank,
            world_size,
            eval_max_splat_pairs=args.eval_max_splat_pairs,
            k_bond_splats=args.k_bond_splats,
        )
        tk_res = evaluate_qm7x_ddp_or_single(
            raw_model,
            test_known_ds,
            refs,
            device,
            args.eval_max_atoms,
            args.max_graphs,
            args.num_workers,
            rank,
            world_size,
            eval_max_splat_pairs=args.eval_max_splat_pairs,
            k_bond_splats=args.k_bond_splats,
        )
        tu_res = evaluate_qm7x_ddp_or_single(
            raw_model,
            test_unknown_ds,
            refs,
            device,
            args.eval_max_atoms,
            args.max_graphs,
            args.num_workers,
            rank,
            world_size,
            eval_max_splat_pairs=args.eval_max_splat_pairs,
            k_bond_splats=args.k_bond_splats,
        )
        panel_results = {
            "dataset": "qm7x",
            "mode": args.mode,
            "variant": args.variant,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "best_epoch": best_state["epoch"],
            "n_participating_trainable_params": n_trainable,
            "n_allocated_params": n_allocated,
            "val_known_349900": vk_full,
            "val_unseen_mols_10100": vu_full,
            "test_known_molecules_10100": tk_res,
            "test_unknown_molecules_10100": tu_res,
            "published_sota_baselines": PUBLISHED_QM7X_SOTA_MAE,
        }
        if is_main:
            (run_dir / "panel_results.json").write_text(json.dumps(panel_results, indent=2))
            print(
                f"=== Held-Out QM7-X Test Results (best.pt @ Ep {best_state['epoch']}) ===\n"
                f"  Known Mols (10,100)  : E MAE = {tk_res['energy_mae_mev']:.3f} meV | F MAE = {tk_res['force_mae_mev_per_ang']:.3f} meV/A (nf={tk_res['n_nonfinite']})\n"
                f"  Unknown Mols (10,100): E MAE = {tu_res['energy_mae_mev']:.3f} meV | F MAE = {tu_res['force_mae_mev_per_ang']:.3f} meV/A (nf={tu_res['n_nonfinite']})",
                flush=True,
            )

    if is_ddp:
        dist.destroy_process_group()
    return panel_results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train TUCIP (ASGFQM7XV10) on QM7-X")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_QM7X_RAW_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_QM7X_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=get_output_dir("qm7x"))
    p.add_argument("--mode", type=str, choices=("screen100k", "full3p6m"), default="screen100k")
    p.add_argument("--variant", type=str, choices=("v10_base", "v10_qm7x_adapted", "v10_qm7x_prod"), default="v10_qm7x_prod")
    p.add_argument("--readout-gate", type=str, default=None, choices=("swiglu", "sigmoid_glu", "silu_sum"))
    p.add_argument("--norm-linear-mix", type=float, default=None)
    p.add_argument("--edge-pair-readout", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--rbf-beta-scale", type=float, default=None)
    p.add_argument("--cov-s-cap", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--schedule-epochs", type=int, default=None)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=8.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--weight-decay", type=float, default=1.0e-3)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--stage2-ema-decay", type=float, default=None)
    p.add_argument("--energy-loss-mode", type=str, default="total", choices=("total", "per_atom"))
    p.add_argument("--energy-loss-kind", type=str, default="smooth_l1")
    p.add_argument("--force-loss-kind", type=str, default="vec_charbonnier")
    p.add_argument("--smooth-l1-beta", type=float, default=0.002)
    p.add_argument("--force-charbonnier-eps", type=float, default=0.0015)
    p.add_argument("--lambda-e", type=float, default=1.0)
    p.add_argument("--lambda-f", type=float, default=250.0)
    p.add_argument("--stage2-energy-mult", type=float, default=4.0)
    p.add_argument("--eps-vq", type=float, default=0.002)
    p.add_argument("--inv-norm-eps", type=float, default=1e-5)
    p.add_argument("--hidden-dim", type=int, default=196)
    p.add_argument("--num-vec-channels", type=int, default=72)
    p.add_argument("--num-quad-channels", type=int, default=32)
    p.add_argument("--k-bond-splats", type=int, default=1)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--d-edge", type=int, default=64)
    p.add_argument("--d-bond-vec", type=int, default=16)
    p.add_argument("--num-fourier-shells", type=int, default=8)
    p.add_argument("--num-radial", type=int, default=32)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--d-ffn", type=int, default=201)
    p.add_argument("--r-max", type=float, default=5.5)
    p.add_argument("--r0", type=float, default=0.06)
    p.add_argument("--r0-intra", type=float, default=0.25)
    p.add_argument("--max-shift", type=float, default=0.50)
    p.add_argument("--long-range", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--readout-linear-mix", type=float, default=0.15)
    p.add_argument("--covalent-core", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--core-alpha-sr", type=float, default=0.78)
    p.add_argument("--core-scale", type=float, default=0.60)
    p.add_argument("--max-atoms", type=int, default=850)
    p.add_argument("--eval-max-atoms", type=int, default=1450)
    p.add_argument("--max-splat-pairs", type=int, default=50_000)
    p.add_argument("--eval-max-splat-pairs", type=int, default=110_000)
    p.add_argument("--max-graphs", type=int, default=68)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-interval", type=int, default=250)
    p.add_argument("--ckpt-every-steps", type=int, default=0)
    p.add_argument("--first-epoch-ckpt-every-steps", type=int, default=None,
                   help="Override the validation interval in epoch 1 only.")
    p.add_argument("--max-valid-loss", type=float, default=200.0)
    p.add_argument("--max-valid-gnorm", type=float, default=50_000.0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction, default=False)
    return p


if __name__ == "__main__":
    train_qm7x(build_arg_parser().parse_args())
