#!/usr/bin/env python3
"""
Evaluate the three trained Cloud-IP (ASGF v10) Chignolin checkpoints on the official
1,909-frame held-out test set ('lsrm_712', split_seed=1), bin held-out conformations
by the two published Chignolin backbone hydrogen-bond distances:
  - x: d(Asp3 O - Gly7 N)  [0-based atom indices 55 - 99]
  - y: d(Glu5 O - Thr8 N)  [0-based atom indices 84 - 106]
(following Wang et al., ViSNet, Nat. Commun. 2024; FreeCG, ICLR 2025 Fig. 4),
and plot held-out Force MAE and frame count across every populated bin.

Caches per-frame predictions under outputs/asgf_v10_chignolin/held_out_contact_landscape_cache.npz
so figures and bin tables can be regenerated instantly without repeating GPU inference.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

# Exact 0-based covalent backbone indices in CLN025 (YYDPETGTWY, 166 atoms)
IDX_ASP3_O: int = 55   # Asp3 (D3) backbone carbonyl O (bonded to C=54, CA=46)
IDX_GLY7_N: int = 99   # Gly7 (G7) backbone amide N    (bonded to H=100, CA=101)
IDX_GLU5_O: int = 84   # Glu5 (E5) backbone carbonyl O (bonded to C=83, CA=72)
IDX_THR8_N: int = 106  # Thr8 (T8) backbone amide N    (bonded to H=107, CA=108)

MEV_TO_KCAL_PER_MOL_CONST: float = 1.0 / 43.364115308770496
SOTA_CHIGNOLIN_MEV_CONST: dict[str, tuple[float, float]] = {
    "Equiformer-LSRM (ICLR 2024)": (0.6687 * 43.364115308770496, 0.1867 * 43.364115308770496),
    "Equiformer (ICLR 2023)": (1.0967 * 43.364115308770496, 0.2121 * 43.364115308770496),
    "ViSNet-LSRM (ICLR 2024)": (1.2267 * 43.364115308770496, 0.2778 * 43.364115308770496),
    "ViSNet (Nat. Commun. 2024)": (2.4355 * 43.364115308770496, 0.3717 * 43.364115308770496),
}

REPO_ROOT = Path(__file__).resolve().parents[2]
from tucip.common import get_output_dir
DEFAULT_OUT_DIR = get_output_dir("chignolin")
from tucip.data.chignolin import DEFAULT_CHIGNOLIN_DATA_ROOT as DEFAULT_DATA_ROOT


def verify_backbone_indices(coords: np.ndarray, z_arr: np.ndarray) -> None:
    """Verifies across all 9,543 conformations that (55, 99) and (84, 106) are exact D3 O, G7 N, E5 O, T8 N."""
    assert int(z_arr[IDX_ASP3_O]) == 8 and int(z_arr[54]) == 6
    assert int(z_arr[IDX_GLY7_N]) == 7 and int(z_arr[101]) == 6
    assert int(z_arr[IDX_GLU5_O]) == 8 and int(z_arr[83]) == 6
    assert int(z_arr[IDX_THR8_N]) == 7 and int(z_arr[108]) == 6
    assert float(np.linalg.norm(coords[:, 54] - coords[:, IDX_ASP3_O], axis=-1).max()) < 1.40
    assert float(np.linalg.norm(coords[:, 83] - coords[:, IDX_GLU5_O], axis=-1).max()) < 1.40
    assert float(np.linalg.norm(coords[:, IDX_GLY7_N] - coords[:, 101], axis=-1).max()) < 1.70
    assert float(np.linalg.norm(coords[:, IDX_THR8_N] - coords[:, 108], axis=-1).max()) < 1.70


def compute_or_load_per_frame_errors(
    out_dir: Path,
    data_root: Path,
    device_str: str | None = None,
    batch_size: int = 2,
    force_recompute: bool = False,
) -> dict[str, np.ndarray]:
    cache_path = out_dir / "held_out_contact_landscape_cache.npz"
    if cache_path.exists() and not force_recompute:
        print(f"[Cache] Loading verified per-frame held-out predictions from {cache_path}", flush=True)
        raw = dict(np.load(cache_path, allow_pickle=False))
        return raw

    import torch
    from torch.utils.data import DataLoader

    from tucip.model import TUCIP as ASGFForRMD17V10
    from tucip.data.chignolin import EV_TO_MEV, load_chignolin_official_split
    from tucip.common import RMD17Subset

    device = torch.device(device_str if device_str is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    coords, z_arr, energies_ev, forces_ev, split, _, refs = load_chignolin_official_split(
        data_root=data_root, split_protocol="lsrm_712", split_seed=1, verify_hashes=True
    )
    verify_backbone_indices(coords, z_arr)

    test_idx = np.asarray(split.test_idx, dtype=np.int64)
    d_asp3o_gly7n = np.linalg.norm(coords[test_idx, IDX_ASP3_O] - coords[test_idx, IDX_GLY7_N], axis=-1)
    d_glu5o_thr8n = np.linalg.norm(coords[test_idx, IDX_GLU5_O] - coords[test_idx, IDX_THR8_N], axis=-1)

    d_all_x = np.linalg.norm(coords[:, IDX_ASP3_O] - coords[:, IDX_GLY7_N], axis=-1)
    d_all_y = np.linalg.norm(coords[:, IDX_GLU5_O] - coords[:, IDX_THR8_N], axis=-1)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dataset = RMD17Subset(coords, z_arr, energies_ev, forces_ev, split.test_idx, refs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scale_mev = refs.residual_std * EV_TO_MEV

    n_test = len(test_idx)
    n_atoms = int(coords.shape[1])
    seed_e_abs = np.zeros((3, n_test), dtype=np.float64)
    seed_e_err = np.zeros((3, n_test), dtype=np.float64)
    seed_f_mae = np.zeros((3, n_test), dtype=np.float64)
    seed_f_rmse = np.zeros((3, n_test), dtype=np.float64)
    seed_contact_f_mae = np.zeros((3, n_test), dtype=np.float64)
    contact_atoms = [IDX_ASP3_O, IDX_GLY7_N, IDX_GLU5_O, IDX_THR8_N]

    for seed in (0, 1, 2):
        run_dir = out_dir / f"chignolin_seed{seed}"
        ckpt_path = run_dir / "checkpoints" / "best.pt"
        panel_saved = json.loads((run_dir / "panel_results.json").read_text())["all_held_out"]
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})

        model = ASGFForRMD17V10(
            hidden_dim=int(cfg.get("hidden_dim", 196)),
            num_vec_channels=int(cfg.get("num_vec_channels", 72)),
            num_quad_channels=int(cfg.get("num_quad_channels", 32)),
            k_bond_splats=int(cfg.get("k_bond_splats", 1)),
            num_layers=int(cfg.get("num_layers", 6)),
            d_edge=int(cfg.get("d_edge", 64)),
            d_bond_vec=int(cfg.get("d_bond_vec", 16)),
            d_edge_vec=int(cfg.get("d_edge_vec", 24)),
            d_edge_quad=int(cfg.get("d_edge_quad", 16)),
            num_fourier_shells=int(cfg.get("num_fourier_shells", 8)),
            d_ffn=int(cfg.get("d_ffn", 201)),
            r_max=float(cfg.get("r_max", 5.5)),
            r0_intra=float(cfg.get("r0_intra", 0.25)),
            long_range=bool(cfg.get("long_range", True)),
            readout_linear_mix=float(cfg.get("readout_linear_mix", 0.15)),
            covalent_core=bool(cfg.get("covalent_core", True)),
            core_alpha_sr=float(cfg.get("core_alpha_sr", 0.78)),
            core_scale=float(cfg.get("core_scale", 0.60)),
            energy_mean=refs.residual_mean,
            energy_std=refs.residual_std,
            per_element_ref=refs.per_element,
            direct_forces=bool(cfg.get("direct_forces", False)),
            checkpoint_blocks=False,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()

        t0 = time.perf_counter()
        offset = 0
        for b_idx, (_, R, Z_b, E_std_ref, F_std_ref, _, _) in enumerate(loader):
            R = R.to(device)
            Z_b = Z_b.to(device)
            E_std_ref = E_std_ref.to(device)
            F_std_ref = F_std_ref.to(device)

            E_std_pred, F_std_pred = model(R, Z_b, compute_forces=True, return_standardized=True)
            de_mev = ((E_std_pred.detach().double() - E_std_ref.double()) * scale_mev).cpu().numpy()
            df_mev = ((F_std_pred.detach().double() - F_std_ref.double()) * scale_mev).cpu().numpy()

            bs = len(de_mev)
            seed_e_err[seed, offset : offset + bs] = de_mev
            seed_e_abs[seed, offset : offset + bs] = np.abs(de_mev)
            seed_f_mae[seed, offset : offset + bs] = np.abs(df_mev).mean(axis=(-2, -1))
            seed_f_rmse[seed, offset : offset + bs] = np.sqrt(np.square(df_mev).mean(axis=(-2, -1)))
            seed_contact_f_mae[seed, offset : offset + bs] = np.abs(df_mev[:, contact_atoms, :]).mean(axis=(-2, -1))
            offset += bs

            if (b_idx + 1) % 200 == 0 or offset == n_test:
                elapsed = time.perf_counter() - t0
                print(
                    f"  [Seed {seed}] {offset}/{n_test} held-out frames ({elapsed:.1f}s)",
                    flush=True,
                )

        assert offset == n_test and n_atoms == 166
        e_mae_check = float(seed_e_abs[seed].mean())
        f_mae_check = float(seed_f_mae[seed].mean())
        e_diff = abs(e_mae_check - float(panel_saved["energy_mae_mev"]))
        f_diff = abs(f_mae_check - float(panel_saved["force_mae_mev_per_ang"]))
        print(
            f"  [Seed {seed} Verified] E MAE={e_mae_check:.4f} meV (saved {panel_saved['energy_mae_mev']:.4f}, diff={e_diff:.2e}) | "
            f"F MAE={f_mae_check:.4f} meV/A (saved {panel_saved['force_mae_mev_per_ang']:.4f}, diff={f_diff:.2e})",
            flush=True,
        )
        assert e_diff < 5e-3 and f_diff < 5e-3, f"Mismatch vs saved panel_results.json on seed {seed}!"

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "test_idx": test_idx,
        "d_asp3o_gly7n": d_asp3o_gly7n,
        "d_glu5o_thr8n": d_glu5o_thr8n,
        "d_all_asp3o_gly7n": d_all_x,
        "d_all_glu5o_thr8n": d_all_y,
        "energies_ev_all": energies_ev,
        "seed_e_err_mev": seed_e_err,
        "seed_e_abs_mev": seed_e_abs,
        "seed_f_mae_mev": seed_f_mae,
        "seed_f_rmse_mev": seed_f_rmse,
        "seed_contact_f_mae_mev": seed_contact_f_mae,
    }
    np.savez_compressed(cache_path, **payload)
    print(f"[Cache] Saved per-frame held-out contact cache -> {cache_path}", flush=True)
    return payload


def build_bins_and_plot(payload: dict[str, np.ndarray], out_dir: Path) -> dict:
    dx = payload["d_asp3o_gly7n"]
    dy = payload["d_glu5o_thr8n"]
    seed_f_mae = payload["seed_f_mae_mev"]       # (3, 1909)
    seed_e_abs = payload["seed_e_abs_mev"]       # (3, 1909)
    seed_contact_f = payload["seed_contact_f_mae_mev"]

    frame_f_mean = seed_f_mae.mean(axis=0)       # 3-seed mean Force MAE per frame
    frame_e_mean = seed_e_abs.mean(axis=0)

    # Clean 1.0 A x 1.0 A physical grid spanning the published Fig. 4 Chignolin landscape:
    # x = d(Asp3 O - Gly7 N) in [2.5, 12.5] A (10 bins of 1.0 A)
    # y = d(Glu5 O - Thr8 N) in [2.5, 9.5] A  (7 bins of 1.0 A)
    x_edges = np.arange(2.5, 12.5 + 1e-9, 1.0)
    y_edges = np.arange(2.5, 9.5 + 1e-9, 1.0)
    nx = len(x_edges) - 1
    ny = len(y_edges) - 1

    count_grid = np.zeros((ny, nx), dtype=np.int64)
    fmae_mean_grid = np.full((ny, nx), np.nan, dtype=np.float64)
    fmae_std_grid = np.full((ny, nx), np.nan, dtype=np.float64)
    emae_mean_grid = np.full((ny, nx), np.nan, dtype=np.float64)

    ix = np.clip(np.digitize(dx, x_edges) - 1, 0, nx - 1)
    iy = np.clip(np.digitize(dy, y_edges) - 1, 0, ny - 1)

    populated_bins = []
    for jy in range(ny):
        for jx in range(nx):
            mask = (ix == jx) & (iy == jy)
            cnt = int(mask.sum())
            count_grid[jy, jx] = cnt
            if cnt > 0:
                seed_bin_f = seed_f_mae[:, mask].mean(axis=1)  # (3,)
                seed_bin_e = seed_e_abs[:, mask].mean(axis=1)  # (3,)
                fm = float(seed_bin_f.mean())
                fs = float(seed_bin_f.std(ddof=1))
                em = float(seed_bin_e.mean())
                es = float(seed_bin_e.std(ddof=1))
                fmae_mean_grid[jy, jx] = fm
                fmae_std_grid[jy, jx] = fs
                emae_mean_grid[jy, jx] = em
                populated_bins.append(
                    {
                        "asp3O_gly7N_range_ang": [float(x_edges[jx]), float(x_edges[jx + 1])],
                        "glu5O_thr8N_range_ang": [float(y_edges[jy]), float(y_edges[jy + 1])],
                        "n_frames": cnt,
                        "force_mae_3seed_mean_mev_per_ang": round(fm, 4),
                        "force_mae_3seed_std_mev_per_ang": round(fs, 4),
                        "force_mae_3seed_mean_kcal_mol_per_ang": round(fm * MEV_TO_KCAL_PER_MOL_CONST, 5),
                        "energy_mae_3seed_mean_mev": round(em, 4),
                        "energy_mae_3seed_std_mev": round(es, 4),
                    }
                )

    assert int(count_grid.sum()) == len(dx), "All 1,909 held-out frames must fall inside the grid!"

    # Physical hydrogen-bond contact regimes (standard donor N - acceptor O H-bond threshold = 3.5 A,
    # partially open / intermediate turn = 3.5-6.0 A, open / unfolded > 6.0 A)
    regimes_def = [
        ("Native folded hairpin (both H-bonds closed: d1 <= 4.0 A & d2 <= 4.0 A)", (dx <= 4.0) & (dy <= 4.0)),
        ("Misfolded / zipped turn (Asp3-Gly7 closed <= 4.0 A, Glu5-Thr8 shifted > 4.0 A)", (dx <= 4.0) & (dy > 4.0)),
        ("Partially open intermediate (4.0 < d1 <= 7.0 A)", (dx > 4.0) & (dx <= 7.0)),
        ("Unfolded / extended basin (both contacts open: d1 > 7.0 A & d2 > 4.0 A)", (dx > 7.0) & (dy > 4.0)),
        ("Extreme extended tail (d1 >= 10.0 A or d2 >= 8.5 A)", (dx >= 10.0) | (dy >= 8.5)),
    ]
    regime_stats = []
    for label, mask in regimes_def:
        cnt = int(mask.sum())
        if cnt > 0:
            s_f = seed_f_mae[:, mask].mean(axis=1)
            s_cf = seed_contact_f[:, mask].mean(axis=1)
            s_e = seed_e_abs[:, mask].mean(axis=1)
            regime_stats.append(
                {
                    "regime": label,
                    "n_frames": cnt,
                    "fraction_pct": round(100.0 * cnt / len(dx), 2),
                    "force_mae_mev_per_ang": round(float(s_f.mean()), 4),
                    "force_mae_std_mev_per_ang": round(float(s_f.std(ddof=1)), 4),
                    "contact_4atom_force_mae_mev_per_ang": round(float(s_cf.mean()), 4),
                    "energy_mae_mev": round(float(s_e.mean()), 4),
                    "energy_mae_std_mev": round(float(s_e.std(ddof=1)), 4),
                }
            )

    eq_lsrm_e, eq_lsrm_f = SOTA_CHIGNOLIN_MEV_CONST["Equiformer-LSRM (ICLR 2024)"]
    vis_lsrm_e, vis_lsrm_f = SOTA_CHIGNOLIN_MEV_CONST["ViSNet-LSRM (ICLR 2024)"]
    vis_e, vis_f = SOTA_CHIGNOLIN_MEV_CONST["ViSNet (Nat. Commun. 2024)"]

    pop_f_vals = np.array([b["force_mae_3seed_mean_mev_per_ang"] for b in populated_bins])
    pop_counts = np.array([b["n_frames"] for b in populated_bins])
    pop_ge5_f = pop_f_vals[pop_counts >= 5]

    summary = {
        "dataset": "Chignolin (AIMD-Chig, 166 atoms, CLN025 YYDPETGTWY)",
        "split": "lsrm_712 (split_seed=1, n_test=1909)",
        "seeds": [0, 1, 2],
        "coordinates": {
            "x": "d(Asp3 O [idx 55] - Gly7 N [idx 99]) in Angstrom",
            "y": "d(Glu5 O [idx 84] - Thr8 N [idx 106]) in Angstrom",
            "reference": "Wang et al. (ViSNet, Nat. Commun. 2024); FreeCG (ICLR 2025, Fig. 4)",
        },
        "grid_edges_ang": {"x_edges": x_edges.tolist(), "y_edges": y_edges.tolist()},
        "n_total_grid_cells": int(nx * ny),
        "n_populated_bins": len(populated_bins),
        "overall_3seed_test_force_mae_mev_per_ang": round(float(seed_f_mae.mean(axis=1).mean()), 4),
        "overall_3seed_test_force_std_mev_per_ang": round(float(seed_f_mae.mean(axis=1).std(ddof=1)), 4),
        "overall_3seed_test_energy_mae_mev": round(float(seed_e_abs.mean(axis=1).mean()), 4),
        "overall_3seed_test_energy_std_mev": round(float(seed_e_abs.mean(axis=1).std(ddof=1)), 4),
        "bins_below_equiformer_lsrm_8p10_mevA": int(np.sum(pop_f_vals < eq_lsrm_f)),
        "bins_below_visnet_lsrm_12p05_mevA": int(np.sum(pop_f_vals < vis_lsrm_f)),
        "bins_below_visnet_16p12_mevA": int(np.sum(pop_f_vals < vis_f)),
        "populated_bin_force_mae_min_max_mev_per_ang": [round(float(pop_f_vals.min()), 4), round(float(pop_f_vals.max()), 4)],
        "populated_bin_ge5frames_force_mae_min_max_mev_per_ang": [
            round(float(pop_ge5_f.min()), 4),
            round(float(pop_ge5_f.max()), 4),
        ],
        "regime_breakdown": regime_stats,
        "populated_bins": populated_bins,
    }

    summary_path = out_dir / "chignolin_backbone_contact_bins.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[Summary] Wrote {len(populated_bins)} populated bins -> {summary_path}", flush=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] matplotlib not installed in current interpreter; skipping figure render (re-run with --plot-only in matplotlib env).", flush=True)
        return summary

    # --- Publication Figure ---
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    INK = "#1E242B"
    SLATE = "#5B6770"
    COBALT = "#1F65A6"
    RUST = "#C04829"
    CLOUD_DARK = "#2B6A78"

    fig = plt.figure(figsize=(13.0, 4.65), facecolor="white", dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.14, 1.14, 0.98], wspace=0.45)

    # Panel a: 2D binned Force MAE (3-seed mean) in every populated bin
    ax_a = fig.add_subplot(gs[0, 0])
    cmap_f = plt.cm.YlGnBu_r.copy()
    cmap_f.set_bad(color="#F3F5F7")
    cmap_f.set_over("#B8332A")
    vmin_f = 2.95
    vmax_f = 8.10  # Published #1 SOTA (Equiformer-LSRM = 8.10 meV/A); any bin > 8.10 highlighted in crimson!
    im_a = ax_a.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(fmae_mean_grid),
        cmap=cmap_f,
        vmin=vmin_f,
        vmax=vmax_f,
        edgecolors="white",
        linewidth=0.8,
    )
    cbar_a = fig.colorbar(im_a, ax=ax_a, pad=0.022, fraction=0.045, extend="max")
    cbar_a.set_label("3-seed Force MAE (meV/$\\mathrm{\\AA}$; cap $= 8.10$ Eq-LSRM)", fontsize=7.6, color=INK)
    cbar_a.ax.tick_params(labelsize=7.1)

    for jy in range(ny):
        for jx in range(nx):
            cnt = count_grid[jy, jx]
            if cnt > 0:
                fm = fmae_mean_grid[jy, jx]
                xc = 0.5 * (x_edges[jx] + x_edges[jx + 1])
                yc = 0.5 * (y_edges[jy] + y_edges[jy + 1])
                norm_val = (fm - vmin_f) / max(vmax_f - vmin_f, 1e-6)
                txt_col = "white" if (norm_val < 0.44 or fm > vmax_f) else INK
                ax_a.text(
                    xc,
                    yc,
                    f"{fm:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.1,
                    fontweight="bold" if (cnt >= 10 or fm > vmax_f) else "normal",
                    color=txt_col,
                )

    ax_a.axvline(3.5, color=RUST, ls="--", lw=1.0, alpha=0.88)
    ax_a.axhline(3.5, color=RUST, ls="--", lw=1.0, alpha=0.88)
    ax_a.text(
        10.95,
        2.98,
        "Unpopulated\ncorner ($n=0$)",
        fontsize=6.0,
        color=SLATE,
        ha="center",
        va="center",
        style="italic",
    )
    ax_a.set_xlim(x_edges[0], x_edges[-1])
    ax_a.set_ylim(y_edges[0], y_edges[-1])
    ax_a.set_xlabel("Asp3 O – Gly7 N backbone distance ($\\mathrm{\\AA}$)")
    ax_a.set_ylabel("Glu5 O – Thr8 N backbone distance ($\\mathrm{\\AA}$)")
    ax_a.set_title("a   Held-out Force MAE per populated bin", loc="left", fontweight="bold", pad=8)

    # Panel b: Frame count per populated bin (log10 color scale + exact integer counts)
    ax_b = fig.add_subplot(gs[0, 1])
    cmap_c = plt.cm.PuBu.copy()
    cmap_c.set_bad(color="#F3F5F7")
    count_masked = np.ma.masked_where(count_grid == 0, count_grid.astype(np.float64))
    from matplotlib.colors import LogNorm

    im_b = ax_b.pcolormesh(
        x_edges,
        y_edges,
        count_masked,
        cmap=cmap_c,
        norm=LogNorm(vmin=1, vmax=max(int(count_grid.max()), 10)),
        edgecolors="white",
        linewidth=0.8,
    )
    cbar_b = fig.colorbar(im_b, ax=ax_b, pad=0.022, fraction=0.045)
    cbar_b.set_label("Held-out test frames per bin ($N = 1{,}909$)", fontsize=7.6, color=INK)
    cbar_b.ax.tick_params(labelsize=7.1)

    log_max = math.log10(max(int(count_grid.max()), 10))
    for jy in range(ny):
        for jx in range(nx):
            cnt = int(count_grid[jy, jx])
            if cnt > 0:
                xc = 0.5 * (x_edges[jx] + x_edges[jx + 1])
                yc = 0.5 * (y_edges[jy] + y_edges[jy + 1])
                frac = math.log10(max(cnt, 1)) / max(log_max, 1e-6)
                txt_col = "white" if frac > 0.56 else INK
                ax_b.text(
                    xc,
                    yc,
                    f"{cnt}",
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    fontweight="bold" if cnt >= 25 else "normal",
                    color=txt_col,
                )

    ax_b.axvline(3.5, color=RUST, ls="--", lw=1.0, alpha=0.88)
    ax_b.axhline(3.5, color=RUST, ls="--", lw=1.0, alpha=0.88)
    ax_b.text(3.0, 7.0, "Zipped\nturn", fontsize=5.8, color="white", ha="center", va="bottom", alpha=0.0)
    ax_b.set_xlim(x_edges[0], x_edges[-1])
    ax_b.set_ylim(y_edges[0], y_edges[-1])
    ax_b.set_xlabel("Asp3 O – Gly7 N backbone distance ($\\mathrm{\\AA}$)")
    ax_b.set_ylabel("Glu5 O – Thr8 N backbone distance ($\\mathrm{\\AA}$)")
    ax_b.set_title("b   Held-out conformation count per bin", loc="left", fontweight="bold", pad=8)

    # Panel c: Marginal 1D Force MAE & frame density as backbone contacts open + SOTA baselines
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Compute 1D profile along Asp3 O - Gly7 N (and Glu5 O - Thr8 N) across populated 1 A bins
    x_centers, x_f_mean, x_f_std, x_cnts = [], [], [], []
    for jx in range(nx):
        m = ix == jx
        if int(m.sum()) >= 3:
            sf = seed_f_mae[:, m].mean(axis=1)
            x_centers.append(0.5 * (x_edges[jx] + x_edges[jx + 1]))
            x_f_mean.append(float(sf.mean()))
            x_f_std.append(float(sf.std(ddof=1)))
            x_cnts.append(int(m.sum()))

    y_centers, y_f_mean, y_f_std = [], [], []
    for jy in range(ny):
        m = iy == jy
        if int(m.sum()) >= 3:
            sf = seed_f_mae[:, m].mean(axis=1)
            y_centers.append(0.5 * (y_edges[jy] + y_edges[jy + 1]))
            y_f_mean.append(float(sf.mean()))
            y_f_std.append(float(sf.std(ddof=1)))

    x_centers_a = np.array(x_centers)
    x_f_mean_a = np.array(x_f_mean)
    x_f_std_a = np.array(x_f_std)
    y_centers_a = np.array(y_centers)
    y_f_mean_a = np.array(y_f_mean)
    y_f_std_a = np.array(y_f_std)

    ax_c.fill_between(x_centers_a, x_f_mean_a - x_f_std_a, x_f_mean_a + x_f_std_a, color=COBALT, alpha=0.18)
    ax_c.plot(x_centers_a, x_f_mean_a, "-o", color=COBALT, lw=1.7, ms=4.5, label="Asp3 O–Gly7 N (3-seed)")

    ax_c.fill_between(y_centers_a, y_f_mean_a - y_f_std_a, y_f_mean_a + y_f_std_a, color=CLOUD_DARK, alpha=0.16)
    ax_c.plot(y_centers_a, y_f_mean_a, "-s", color=CLOUD_DARK, lw=1.5, ms=4.2, label="Glu5 O–Thr8 N (3-seed)")

    ax_c.axhline(eq_lsrm_f, color=RUST, ls="--", lw=1.15, label=f"Equiformer-LSRM ({eq_lsrm_f:.2f})")
    ax_c.axhline(vis_lsrm_f, color="#9E6B25", ls="-.", lw=1.0, label=f"ViSNet-LSRM ({vis_lsrm_f:.2f})")
    ax_c.axhline(vis_f, color=SLATE, ls=":", lw=1.0, label=f"ViSNet ({vis_f:.2f})")
    ax_c.axvspan(2.5, 5.5, color="#EAF3F5", alpha=0.45, zorder=0)
    ax_c.text(4.0, 14.55, "$r_{\\max}=5.5\\,\\mathrm{\\AA}$", fontsize=6.4, color=CLOUD_DARK, ha="center")

    ax_c.set_xlim(2.4, 12.4)
    ax_c.set_ylim(2.7, 17.8)
    ax_c.set_xlabel("Backbone O–N contact distance ($\\mathrm{\\AA}$)")
    ax_c.set_ylabel("Held-out Force MAE (meV/$\\mathrm{\\AA}$)")
    ax_c.set_title("c   Accuracy as contacts open", loc="left", fontweight="bold", pad=8)
    ax_c.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#DCE3EA",
        framealpha=0.96,
        loc="center right",
        bbox_to_anchor=(0.99, 0.67),
        fontsize=6.15,
    )

    fig.subplots_adjust(left=0.048, right=0.988, bottom=0.145, top=0.88)
    png_path = out_dir / "chignolin_backbone_contact_accuracy.png"
    pdf_path = out_dir / "chignolin_backbone_contact_accuracy.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[Plot] Saved {png_path} and {pdf_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Chignolin held-out backbone-distance binned Force MAE analysis")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args()

    payload = compute_or_load_per_frame_errors(
        out_dir=args.output_dir,
        data_root=args.data_root,
        device_str=args.device,
        batch_size=args.batch_size,
        force_recompute=args.force_recompute,
    )
    summary = build_bins_and_plot(payload, out_dir=args.output_dir)
    print("\n=== Chignolin Held-Out Backbone Contact Summary ===")
    print(f"Populated bins: {summary['n_populated_bins']} / {summary['n_total_grid_cells']}")
    print(
        f"Bins beating Equiformer-LSRM (8.10 meV/A): {summary['bins_below_equiformer_lsrm_8p10_mevA']} / {summary['n_populated_bins']}"
    )
    print(
        f"Bins beating ViSNet-LSRM (12.05 meV/A):    {summary['bins_below_visnet_lsrm_12p05_mevA']} / {summary['n_populated_bins']}"
    )
    print(
        f"Populated bin Force MAE range (all):       {summary['populated_bin_force_mae_min_max_mev_per_ang']} meV/A"
    )
    print(
        f"Populated bin Force MAE range (n >= 5):    {summary['populated_bin_ge5frames_force_mae_min_max_mev_per_ang']} meV/A"
    )
    for r in summary["regime_breakdown"]:
        print(
            f"  - {r['regime']}: n={r['n_frames']} ({r['fraction_pct']:.1f}%) | "
            f"F MAE = {r['force_mae_mev_per_ang']:.2f} ± {r['force_mae_std_mev_per_ang']:.2f} meV/A "
            f"(contact 4-atom F = {r['contact_4atom_force_mae_mev_per_ang']:.2f} meV/A) | "
            f"E MAE = {r['energy_mae_mev']:.2f} ± {r['energy_mae_std_mev']:.2f} meV"
        )


if __name__ == "__main__":
    main()
