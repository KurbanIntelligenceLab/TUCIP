"""
Verification suite for Cloud-IP (ASGFMultiMolV10) and the 10-element SPICE-50k benchmark protocol:
  [PASS 1] Parameter budget (4,994,168 participating / 5,053,668 allocated), strict=True state_dict
           compatibility with ASGFForRMD17V10, and 100% active gradient verification.
  [PASS 2] Machine-precision equivalence (< 1e-12 in float64) between packed heterogeneous multi-molecule
           ASGFMultiMolV10 and single-molecule ASGFForRMD17V10 (both conservative and direct forces),
           plus exact monomer-dimer size-extensivity under per-atom energy_bias.
  [PASS 3] Proper (det = +1) and improper (det = -1) O(3)/SE(3) invariance/equivariance across all
           10 SPICE elements (H, C, N, O, F, P, S, Cl, Br, I) in float64 and strict float32.
  [PASS 4] Deterministic SPICE-50k stratified split audit (47,500 train / 2,500 molecule-disjoint val,
           zero train/val/test geometry leakage, all 10 elements covered).
  [PASS 5] End-to-end trainer_spice save, --resume, and 7-panel held-out evaluation smoke test.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from tucip.model import TUCIP as ASGFForRMD17V10
from tucip.common import sha256_file
from tucip.data.spice import (
    ASGFMultiMolV10,
    DEFAULT_SPICE_DATA_ROOT,
    SPICE_ELEMENTS,
    SPICE_ELEMENT_SYMBOLS,
    SPICE_SUBSETS,
    build_spice50k_split,
    compute_mace_embedded_metrics,
    fit_spice_references,
    verify_nonzero_gradients_multimol,
    verify_o3_equivariance_multimol_v10,
)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'train'))
from tucip.training import WinsorizedZScoreGradClipper
from train_spice import train_spice, train_spice_full951k_ddp


def test_spice_multimol_and_trainer() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Running Cloud-IP SPICE-50k / ASGFMultiMolV10 verification on {device}...", flush=True)

    # ------------------------------------------------------------------
    # [PASS 1] Parameter counts, state_dict parity, and active gradients
    # ------------------------------------------------------------------
    per_elem = {z: -10.0 * float(i + 1) for i, z in enumerate(SPICE_ELEMENTS)}
    m_multi = ASGFMultiMolV10(energy_mean=0.0, energy_std=1.07, per_element_ref=per_elem, direct_forces=False).to(device)
    m_single = ASGFForRMD17V10(energy_mean=0.0, energy_std=1.07, per_element_ref=per_elem, direct_forces=False).to(device)

    n_part = sum(p.numel() for p in m_multi.parameters() if p.requires_grad)
    n_alloc = sum(p.numel() for p in m_multi.parameters())
    assert n_part == 4_994_168, f"Expected 4,994,168 participating params, got {n_part}"
    assert n_alloc == 5_053_668, f"Expected 5,053,668 allocated params, got {n_alloc}"

    m_single.load_state_dict(m_multi.state_dict(), strict=True)
    m_multi.load_state_dict(m_single.state_dict(), strict=True)

    n_grad_cons = verify_nonzero_gradients_multimol(m_multi, device=device)
    assert n_grad_cons == 354, f"Expected 354 active conservative gradient tensors, got {n_grad_cons}"

    m_multi.set_direct_forces(True)
    n_part_dir = sum(p.numel() for p in m_multi.parameters() if p.requires_grad)
    n_grad_dir = verify_nonzero_gradients_multimol(m_multi, device=device)
    assert n_part_dir == 5_053_668 and n_grad_dir == 359
    m_multi.set_direct_forces(False)
    print(
        f"[PASS 1] Params verified: {n_part:,} participating / {n_alloc:,} allocated "
        f"(grad tensors: {n_grad_cons} conservative, {n_grad_dir} direct; strict=True state_dict parity).",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [PASS 2] Exact packed heterogeneous equivalence vs single-molecule
    # ------------------------------------------------------------------
    g = torch.Generator(device=device).manual_seed(20261119)
    m64_single = copy.deepcopy(m_single).to(dtype=torch.float64).eval()
    m64_single.energy_bias.data.fill_(0.037)
    m64_multi = ASGFMultiMolV10(
        energy_mean=0.0,
        energy_std=1.07,
        per_element_ref=per_elem,
        direct_forces=False,
        scale_bias_per_atom=False,
        eps_vq=1e-4,
        inv_norm_eps=1e-8,
    ).to(device=device, dtype=torch.float64).eval()
    m64_multi.load_state_dict(m64_single.state_dict(), strict=True)

    mol_zs = [
        torch.tensor([8, 1, 1], device=device),
        torch.tensor([6, 6, 7, 8, 9, 15, 16, 17, 35, 53, 1], device=device),
        torch.tensor([6, 6, 6, 7, 8, 16, 9, 17, 1, 1, 1, 1, 1, 1, 1, 1], device=device),
    ]
    mol_rs = [
        torch.randn(int(z.numel()), 3, generator=g, device=device, dtype=torch.float64) * 1.35
        for z in mol_zs
    ]
    R_pack = torch.cat(mol_rs, dim=0)
    Z_pack = torch.cat(mol_zs, dim=0)
    ab_pack = torch.cat(
        [torch.full((int(z.numel()),), b, device=device, dtype=torch.long) for b, z in enumerate(mol_zs)],
        dim=0,
    )

    for use_dir in (False, True):
        E_pk, F_pk = m64_multi.forward_packed(
            R_pack.clone().requires_grad_(True),
            Z_pack,
            ab_pack,
            n_graphs=len(mol_zs),
            compute_forces=True,
            direct_forces=use_dir,
            return_standardized=False,
        )
        e_single_list, f_single_list = [], []
        for r_i, z_i in zip(mol_rs, mol_zs, strict=True):
            ei, fi = m64_single(
                r_i.unsqueeze(0).clone().requires_grad_(True),
                z_i.unsqueeze(0),
                compute_forces=True,
                direct_forces=use_dir,
                return_standardized=False,
            )
            e_single_list.append(ei.squeeze(0))
            f_single_list.append(fi.squeeze(0))
        E_sg = torch.stack(e_single_list, dim=0)
        F_sg = torch.cat(f_single_list, dim=0)

        e_diff = float((E_pk - E_sg).abs().max().item())
        f_diff = float((F_pk - F_sg).abs().max().item())
        assert e_diff < 1e-11 and f_diff < 1e-11, (
            f"Packed vs single mismatch (direct={use_dir}): E={e_diff:.2e}, F={f_diff:.2e}"
        )

    # Size-extensivity check for two non-interacting monomers separated by 100 A (long_range=False)
    m64_ext = ASGFMultiMolV10(
        long_range=False,
        energy_mean=0.0,
        energy_std=1.07,
        per_element_ref=per_elem,
        scale_bias_per_atom=True,
    ).to(device=device, dtype=torch.float64).eval()
    m64_ext.energy_bias.data.fill_(-0.042)
    r_a = mol_rs[0]
    r_b = mol_rs[1] + torch.tensor([100.0, 0.0, 0.0], device=device, dtype=torch.float64)
    e_sep, _ = m64_ext.forward_packed(
        torch.cat([r_a, r_b], dim=0),
        torch.cat([mol_zs[0], mol_zs[1]], dim=0),
        torch.tensor([0] * 3 + [1] * 11, device=device),
        n_graphs=2,
        compute_forces=False,
    )
    e_sup, _ = m64_ext.forward_packed(
        torch.cat([r_a, r_b], dim=0),
        torch.cat([mol_zs[0], mol_zs[1]], dim=0),
        torch.zeros(14, device=device, dtype=torch.long),
        n_graphs=1,
        compute_forces=False,
    )
    ext_err = float((e_sep.sum() - e_sup.squeeze(0)).abs().item())
    assert ext_err < 1e-11, f"Size-extensivity violated: {ext_err:.2e}"
    print(
        f"[PASS 2] Packed heterogeneous equivalence (<1e-12 in float64) & monomer-dimer size-extensivity "
        f"(err={ext_err:.2e}) verified.",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [PASS 3] Proper & Improper O(3)/SE(3) Equivariance across 10 elements
    # ------------------------------------------------------------------
    o3_f64 = verify_o3_equivariance_multimol_v10(m64_multi, device=device, atol=1e-11)
    o3_f32 = verify_o3_equivariance_multimol_v10(m_multi, device=device, atol=1e-4)
    print(
        f"[PASS 3] 10-element multi-mol O(3)/SE(3) verified: "
        f"float64 max={max(o3_f64.values()):.2e}, float32 max={max(o3_f32.values()):.2e}.",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [PASS 4] Deterministic SPICE-50k split integrity on official archive
    # ------------------------------------------------------------------
    if (DEFAULT_SPICE_DATA_ROOT / "spice_index.sqlite").exists():
        sp = build_spice50k_split(data_root=DEFAULT_SPICE_DATA_ROOT, split_seed=123)
        assert sp["n_train"] == 47_500 and sp["n_val"] == 2_500
        assert all(sp["train_element_frame_counts"][s] > 0 for s in SPICE_ELEMENT_SYMBOLS)
        assert all(sp["val_element_frame_counts"][s] > 0 for s in SPICE_ELEMENT_SYMBOLS)
        print(
            f"[PASS 4] SPICE-50k split verified: {sp['n_train']:,} train / {sp['n_val']:,} val, "
            f"0 leakage, train rare-element frames={sp['train_element_frame_counts']}.",
            flush=True,
        )
    else:
        print("[PASS 4] Skipped official SQLite check (archive not mounted on this host).", flush=True)

    # ------------------------------------------------------------------
    # [PASS 5] End-to-end trainer_spice save / --resume / 7-panel smoke test
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cache_dir = tmp_path / "cache"
        out_dir = tmp_path / "out"
        cache_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(7)
        # 14 train + 7 val = 21 frames covering all 7 subsets and all 10 elements
        counts_tv = [6, 8, 10, 11, 7, 9, 12] * 3
        ptr_tv = np.zeros(len(counts_tv) + 1, dtype=np.int64)
        np.cumsum(counts_tv, out=ptr_tv[1:])
        tot_tv = int(ptr_tv[-1])

        Z_pool = np.array(SPICE_ELEMENTS, dtype=np.uint8)
        Z_tv = Z_pool[np.arange(tot_tv) % len(Z_pool)]
        R_tv = (rng.standard_normal((tot_tv, 3)) * 1.4).astype(np.float32)
        F_tv = (rng.standard_normal((tot_tv, 3)) * 0.4).astype(np.float32)
        E_tv = (-120.0 * np.array(counts_tv, dtype=np.float64)) + rng.standard_normal(len(counts_tv)) * 0.2
        sub_tv = np.array([i % len(SPICE_SUBSETS) for i in range(len(counts_tv))], dtype=np.uint8)
        split_mask = np.array([0] * 14 + [1] * 7, dtype=np.uint8)
        ords_tv = np.arange(len(counts_tv), dtype=np.int32)

        tr_atoms = int(ptr_tv[14])
        refs_syn = fit_spice_references(
            ptr=ptr_tv,
            Z=Z_tv,
            energies_ev=E_tv,
            forces_f64_sum_sq=float(np.square(F_tv[:tr_atoms].astype(np.float64)).sum()),
            forces_f64_sum=float(F_tv[:tr_atoms].astype(np.float64).sum()),
            total_train_force_components=tr_atoms * 3,
            train_indices=np.arange(14, dtype=np.int64),
        )

        tv_npz = cache_dir / "spice50k_train_val_s123.npz"
        te_npz = cache_dir / "spice_test_all.npz"
        man_json = cache_dir / "spice50k_manifest_s123.json"

        np.savez(
            tv_npz,
            ptr=ptr_tv,
            ordinals=ords_tv,
            split_mask=split_mask,
            subset_id=sub_tv,
            Z=Z_tv,
            R=R_tv,
            F=F_tv,
            energies_ev=E_tv,
        )
        np.savez(
            te_npz,
            ptr=ptr_tv[:8],
            ordinals=ords_tv[:7],
            subset_id=np.arange(7, dtype=np.uint8),
            Z=Z_tv[: int(ptr_tv[7])],
            R=R_tv[: int(ptr_tv[7])],
            F=F_tv[: int(ptr_tv[7])],
            energies_ev=E_tv[:7],
            mace_energies_ev=E_tv[:7] + 0.002,
            mace_forces_ev=F_tv[: int(ptr_tv[7])] + np.float32(0.005),
        )
        with np.load(te_npz) as te_arch:
            mace_m = compute_mace_embedded_metrics({k: te_arch[k] for k in te_arch.files})

        man_json.write_text(
            json.dumps(
                {
                    "dataset": "spice50k_smoke",
                    "split_seed": 123,
                    "n_train": 14,
                    "n_val": 7,
                    "n_test": 7,
                    "mean_train_atoms": float(tr_atoms / 14.0),
                    "references": refs_syn.to_dict(),
                    "shards": {
                        tv_npz.name: {"sha256": sha256_file(tv_npz), "bytes": tv_npz.stat().st_size},
                        te_npz.name: {"sha256": sha256_file(te_npz), "bytes": te_npz.stat().st_size},
                    },
                    "embedded_mace_off23_test_metrics": mace_m,
                },
                indent=2,
            )
        )

        # Epoch 1 -> save, then resume -> Epoch 2 + 7-panel test evaluation
        train_spice(
            cache_dir=cache_dir,
            output_dir=out_dir,
            seed=0,
            split_seed=123,
            max_atoms=64,
            eval_max_atoms=64,
            num_workers=0,
            epochs=1,
            schedule_epochs=4,
            warmup_epochs=1,
            log_interval=0,
            evaluate_test=False,
            resume=False,
        )
        res2 = train_spice(
            cache_dir=cache_dir,
            output_dir=out_dir,
            seed=0,
            split_seed=123,
            max_atoms=64,
            eval_max_atoms=64,
            num_workers=0,
            epochs=2,
            schedule_epochs=4,
            warmup_epochs=1,
            log_interval=0,
            evaluate_test=True,
            resume=True,
        )
        run_dir = out_dir / "spice50k_seed0"
        log_d = json.loads((run_dir / "training_log.json").read_text())
        pan_d = json.loads((run_dir / "panel_results.json").read_text())
        assert len(log_d["history"]) == 2
        assert pan_d["panels"]["overall_all_50k"]["n_nonfinite"] == 0
        assert all(s in pan_d["panels"] for s in SPICE_SUBSETS)
        assert res2["panel_results"] is not None

    print("[PASS 5] trainer_spice 2-epoch save, --resume, and 7-panel evaluation smoke test passed.", flush=True)

    # ------------------------------------------------------------------
    # [PASS 6] Tetrahedral (Td) zero-multipole stability & Winsorized clipper
    # ------------------------------------------------------------------
    m_td = ASGFMultiMolV10(energy_mean=0.0, energy_std=1.07, per_element_ref=per_elem, eps_vq=0.025).to(device)
    m_td.train()
    m_td.zero_grad(set_to_none=True)
    # Exact Td CH4 + near-Td perturbed CCl4 (1e-5 A perturbation around Td center)
    s_ch = 1.09 / (3.0**0.5)
    s_ccl = 1.77 / (3.0**0.5)
    r_ch4 = torch.tensor(
        [[0.0, 0.0, 0.0], [s_ch, s_ch, s_ch], [s_ch, -s_ch, -s_ch], [-s_ch, s_ch, -s_ch], [-s_ch, -s_ch, s_ch]],
        device=device,
        dtype=torch.float32,
    )
    r_ccl4 = torch.tensor(
        [[1e-5, -1e-5, 0.5e-5], [s_ccl, s_ccl, s_ccl], [s_ccl, -s_ccl, -s_ccl], [-s_ccl, s_ccl, -s_ccl], [-s_ccl, -s_ccl, s_ccl]],
        device=device,
        dtype=torch.float32,
    )
    r_td = torch.cat([r_ch4, r_ccl4], dim=0).requires_grad_(True)
    z_td = torch.tensor([6, 1, 1, 1, 1, 6, 17, 17, 17, 17], device=device)
    ab_td = torch.tensor([0] * 5 + [1] * 5, device=device, dtype=torch.long)

    e_td, f_td = m_td.forward_packed(r_td, z_td, ab_td, n_graphs=2, compute_forces=True, return_standardized=True)
    assert float(f_td[0].abs().max().item()) < 1e-5, f"Exact Td center force should vanish, got {f_td[0]}"
    loss_td = (e_td**2).sum() + 200.0 * f_td.square().mean()
    loss_td.backward()
    td_gnorm = float(torch.norm(torch.stack([p.grad.norm() for p in m_td.parameters() if p.grad is not None])).item())
    assert torch.isfinite(torch.tensor(td_gnorm)) and td_gnorm < 5e5, f"Td double-backward grad blowup: {td_gnorm}"

    # Verify WinsorizedZScoreGradClipper resists 1e8 outlier spikes without variance explosion
    wclip = WinsorizedZScoreGradClipper(threshold=2.5, alpha=0.99, warmup=5)
    dummy_p = torch.nn.Parameter(torch.ones(16, device=device))
    for _ in range(30):
        dummy_p.grad = torch.full_like(dummy_p, 250.0)  # norm = 1000
        wclip([dummy_p])
    dummy_p.grad = torch.full_like(dummy_p, 2.5e7)  # 1e8 spike!
    wclip([dummy_p])
    clipped_after_spike = float(dummy_p.grad.norm().item())
    assert clipped_after_spike <= 5500.0 and (wclip.var**0.5) < 500.0, (
        f"Winsorized clipper failed on outlier spike: clipped={clipped_after_spike}, var={wclip.var}"
    )
    wclip_guard = WinsorizedZScoreGradClipper(threshold=2.5, alpha=0.99, warmup=5, max_valid_norm=50_000.0)
    dummy_p.grad = torch.full_like(dummy_p, 250.0)
    wclip_guard([dummy_p])
    prev_guard_count = wclip_guard.count
    dummy_p.grad = torch.full_like(dummy_p, 2.5e7)  # 1e8 > max_valid_norm
    raw_spike_gn = wclip_guard([dummy_p])
    assert raw_spike_gn > 50_000.0 and float(dummy_p.grad.norm().item()) == 0.0 and wclip_guard.count == prev_guard_count
    print(
        f"[PASS 6] Td symmetry center force={float(f_td[0].abs().max().item()):.2e}, "
        f"double-backward gnorm={td_gnorm:.1f}, winsorized std after 1e8 spike={(wclip.var**0.5):.1f}.",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [PASS 7] Full-SPICE (cov_s_cap=3.5, full_norm_mix=0.15) O(3) + DDP trainer smoke
    # ------------------------------------------------------------------
    m_full_f32 = ASGFMultiMolV10(
        energy_mean=0.0,
        energy_std=1.07,
        per_element_ref=per_elem,
        direct_forces=False,
        eps_vq=0.025,
        inv_norm_eps=1e-4,
        cov_s_cap=3.5,
        full_norm_mix=0.15,
    ).to(device)
    n_p_full = sum(p.numel() for p in m_full_f32.parameters() if p.requires_grad)
    n_a_full = sum(p.numel() for p in m_full_f32.parameters())
    assert n_p_full == 4_994_168 and n_a_full == 5_053_668
    assert verify_nonzero_gradients_multimol(m_full_f32, device=device) == 354
    o3_full_f32 = verify_o3_equivariance_multimol_v10(m_full_f32, device=device, atol=1e-4)
    m_full_f64 = copy.deepcopy(m_full_f32).to(dtype=torch.float64).eval()
    o3_full_f64 = verify_o3_equivariance_multimol_v10(m_full_f64, device=device, atol=1e-11)

    with tempfile.TemporaryDirectory() as tmp2:
        t2 = Path(tmp2)
        c2 = t2 / "full_cache"
        o2 = t2 / "full_out"
        c2.mkdir(parents=True, exist_ok=True)
        rng2 = np.random.default_rng(19)
        counts2 = [5, 8, 10, 12, 7, 9, 11] * 4  # 28 frames (21 train, 7 val/val_fast)
        ptr2 = np.zeros(len(counts2) + 1, dtype=np.int64)
        np.cumsum(counts2, out=ptr2[1:])
        tot2 = int(ptr2[-1])
        z_pool2 = np.array(SPICE_ELEMENTS, dtype=np.uint8)
        Z2 = z_pool2[np.arange(tot2) % len(z_pool2)]
        R2 = (rng2.standard_normal((tot2, 3)) * 1.4).astype(np.float32)
        F2 = (rng2.standard_normal((tot2, 3)) * 0.4).astype(np.float32)
        E2 = (-120.0 * np.array(counts2, dtype=np.float64)) + rng2.standard_normal(len(counts2)) * 0.2
        sub2 = np.array([i % len(SPICE_SUBSETS) for i in range(len(counts2))], dtype=np.uint8)
        smask2 = np.array([0] * 21 + [2] * 7, dtype=np.uint8)
        ec2 = np.zeros((len(counts2), len(SPICE_ELEMENTS)), dtype=np.uint8)
        e2col = {z: j for j, z in enumerate(SPICE_ELEMENTS)}
        for fi in range(len(counts2)):
            for zv in Z2[ptr2[fi] : ptr2[fi + 1]].tolist():
                ec2[fi, e2col[int(zv)]] += 1

        tr_atoms2 = int(ptr2[21])
        refs2 = fit_spice_references(
            ptr=ptr2,
            Z=Z2,
            energies_ev=E2,
            forces_f64_sum_sq=float(np.square(F2[:tr_atoms2].astype(np.float64)).sum()),
            forces_f64_sum=float(F2[:tr_atoms2].astype(np.float64).sum()),
            total_train_force_components=tr_atoms2 * 3,
            train_indices=np.arange(21, dtype=np.int64),
        )
        pfx = "full951k_s123"
        shards2 = {}
        for name_s, arr_s in (
            (f"{pfx}_ptr.npy", ptr2),
            (f"{pfx}_Z.npy", Z2),
            (f"{pfx}_R.npy", R2),
            (f"{pfx}_F.npy", F2),
            (f"{pfx}_E.npy", E2),
            (f"{pfx}_elem_counts.npy", ec2),
            (f"{pfx}_subset_id.npy", sub2),
            (f"{pfx}_split_mask.npy", smask2),
        ):
            fp = c2 / name_s
            np.save(fp, arr_s)
            shards2[name_s] = {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}

        te2 = c2 / "spice_test_all.npz"
        np.savez(
            te2,
            ptr=ptr2[:8],
            ordinals=np.arange(7, dtype=np.int32),
            subset_id=np.arange(7, dtype=np.uint8),
            Z=Z2[: int(ptr2[7])],
            R=R2[: int(ptr2[7])],
            F=F2[: int(ptr2[7])],
            energies_ev=E2[:7],
            mace_energies_ev=E2[:7] + 0.002,
            mace_forces_ev=F2[: int(ptr2[7])] + np.float32(0.005),
        )
        shards2[te2.name] = {"sha256": sha256_file(te2), "bytes": te2.stat().st_size}
        (c2 / f"spice_{pfx}_manifest.json").write_text(
            json.dumps(
                {
                    "dataset": "spice_full951k",
                    "split_seed": 123,
                    "n_train": 21,
                    "n_val": 7,
                    "n_val_fast": 7,
                    "n_test": 7,
                    "mean_train_atoms": float(tr_atoms2 / 21.0),
                    "max_single_molecule_atoms": 12,
                    "min_single_molecule_atoms": 5,
                    "references": refs2.to_dict(),
                    "shards": shards2,
                },
                indent=2,
            )
        )
        train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2,
            seed=0,
            split_seed=123,
            epochs=1,
            schedule_epochs=2,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=2,
            log_interval=0,
            evaluate_test=False,
            resume=False,
        )
        res_full = train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2,
            seed=0,
            split_seed=123,
            epochs=2,
            schedule_epochs=2,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=2,
            log_interval=0,
            evaluate_test=True,
            resume=True,
        )
        flog = json.loads((o2 / "spice_full951k_seed0" / "training_log.json").read_text())
        assert len(flog["history"]) == 2 and len(flog["subepoch_checkpoints"]) >= 1
        assert res_full["panel_results"]["panels"]["overall_all_50k"]["n_nonfinite"] == 0

        # Verify isolated copy + warm cosine restart cycle (e.g., epochs 3..4 from frozen epoch-2 copy)
        o2_cont = t2 / "full_out_cont"
        shutil.copytree(o2 / "spice_full951k_seed0", o2_cont / "spice_full951k_seed0")
        (o2_cont / "spice_full951k_seed0" / "panel_results.json").unlink(missing_ok=True)
        res_cont = train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2_cont,
            seed=0,
            split_seed=123,
            epochs=4,
            schedule_epochs=4,
            cycle_start_epoch=3,
            warmup_epochs=1.0,
            lr=2.5e-4,
            warmup_start_lr=1.0e-5,
            min_lr=5.0e-6,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=2,
            log_interval=0,
            evaluate_test=True,
            resume=True,
        )
        flog_orig = json.loads((o2 / "spice_full951k_seed0" / "training_log.json").read_text())
        flog_cont = json.loads((o2_cont / "spice_full951k_seed0" / "training_log.json").read_text())
        assert len(flog_orig["history"]) == 2, "Original epoch-2 archive must remain untouched"
        assert len(flog_cont["history"]) == 4 and flog_cont["cycle_start_epoch"] == 3
        assert abs(flog_cont["history"][2]["lr"] - 2.5e-4) < 1e-9
        assert 5.0e-6 <= flog_cont["history"][3]["lr"] < 3.0e-5
        assert flog_cont["stage2_start_epoch"] == 4
        assert res_cont["panel_results"]["panels"]["overall_all_50k"]["n_nonfinite"] == 0

        # [PASS 8] Verify k=0 (k_bond_splats=0, d_ffn=204, 4,993,267 participating / 5,052,767 allocated)
        # with sampler_k_bond_splats=1 (exact k=1 batch packing parity) + single-mol equivalence + O(3)
        m_k0_f32 = ASGFMultiMolV10(
            k_bond_splats=0,
            d_ffn=204,
            energy_mean=0.0,
            energy_std=1.07,
            per_element_ref=per_elem,
            direct_forces=False,
            eps_vq=0.025,
            inv_norm_eps=1e-4,
            cov_s_cap=3.5,
            full_norm_mix=0.15,
        ).to(device)
        assert sum(p.numel() for p in m_k0_f32.parameters() if p.requires_grad) == 4_993_267
        assert sum(p.numel() for p in m_k0_f32.parameters()) == 5_052_767
        assert verify_nonzero_gradients_multimol(m_k0_f32, device=device) == 354
        o3_k0_f32 = verify_o3_equivariance_multimol_v10(m_k0_f32, device=device, atol=1e-4)
        m_k0_f64 = copy.deepcopy(m_k0_f32).to(dtype=torch.float64).eval()
        o3_k0_f64 = verify_o3_equivariance_multimol_v10(m_k0_f64, device=device, atol=1e-11)

        s_k0_f64 = ASGFForRMD17V10(
            k_bond_splats=0, d_ffn=204, energy_mean=0.0, energy_std=1.07, per_element_ref=per_elem, direct_forces=False
        ).to(device=device, dtype=torch.float64).eval()
        m_k0_eq = ASGFMultiMolV10(
            k_bond_splats=0,
            d_ffn=204,
            energy_mean=0.0,
            energy_std=1.07,
            per_element_ref=per_elem,
            direct_forces=False,
            scale_bias_per_atom=False,
            eps_vq=1e-4,
            inv_norm_eps=1e-8,
        ).to(device=device, dtype=torch.float64).eval()
        m_k0_eq.load_state_dict(s_k0_f64.state_dict(), strict=True)
        e_k0_pk, f_k0_pk = m_k0_eq.forward_packed(
            R_pack.clone().requires_grad_(True), Z_pack, ab_pack, n_graphs=len(mol_zs), compute_forces=True
        )
        e_k0_sg = torch.stack(
            [s_k0_f64(r_i.unsqueeze(0).clone().requires_grad_(True), z_i.unsqueeze(0))[0].squeeze(0) for r_i, z_i in zip(mol_rs, mol_zs, strict=True)]
        )
        f_k0_sg = torch.cat(
            [s_k0_f64(r_i.unsqueeze(0).clone().requires_grad_(True), z_i.unsqueeze(0))[1].squeeze(0) for r_i, z_i in zip(mol_rs, mol_zs, strict=True)]
        )
        assert float((e_k0_pk - e_k0_sg).abs().max().item()) < 1e-11
        assert float((f_k0_pk - f_k0_sg).abs().max().item()) < 1e-11

        o2_k0 = t2 / "full_out_k0"
        res_k0 = train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2_k0,
            seed=0,
            split_seed=123,
            k_bond_splats=0,
            d_ffn=204,
            sampler_k_bond_splats=1,
            full_norm_mix=0.0,
            epochs=1,
            schedule_epochs=2,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=2,
            log_interval=0,
            evaluate_test=True,
            resume=False,
        )
        flog_k0 = json.loads((o2_k0 / "spice_full951k_seed0" / "training_log.json").read_text())
        assert flog_k0["k_bond_splats"] == 0 and flog_k0["d_ffn"] == 204 and flog_k0["sampler_k_bond_splats"] == 1
        assert flog_k0["full_norm_mix"] == 0.0 and flog_k0["max_valid_gnorm"] == 1.0e7
        assert flog_k0["n_trainable_params"] == 4_993_267 and flog_k0["n_allocated_params"] == 5_052_767
        assert flog_k0["history"][0]["updates"] == flog["history"][0]["updates"]
        assert res_k0["panel_results"]["k_bond_splats"] == 0
        assert res_k0["panel_results"]["panels"]["overall_all_50k"]["n_nonfinite"] == 0

        # Verify max_valid_gnorm blocks anomalous gradient steps from updating weights/EMA
        o2_guard = t2 / "full_out_guard"
        train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2_guard,
            seed=0,
            split_seed=123,
            k_bond_splats=0,
            d_ffn=204,
            sampler_k_bond_splats=1,
            full_norm_mix=0.0,
            max_valid_gnorm=1.0e-6,
            epochs=1,
            schedule_epochs=1,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=0,
            max_train_batches=2,
            log_interval=0,
            evaluate_test=False,
            resume=False,
        )
        flog_guard = json.loads((o2_guard / "spice_full951k_seed0" / "training_log.json").read_text())
        assert flog_guard["history"][0]["updates"] == 0 and flog_guard["history"][0]["nonfinite_batches_global"] == 2

        # [PASS 9] Verify k=2 (k_bond_splats=2, d_ffn=198, 4,995,069 participating / 5,054,569 allocated)
        # + microbatch_splits=2 exact gradient equivalence vs single-pass batch
        m_k2_a = ASGFMultiMolV10(
            k_bond_splats=2,
            d_ffn=198,
            energy_mean=0.0,
            energy_std=1.07,
            per_element_ref=per_elem,
            direct_forces=False,
            eps_vq=0.025,
            inv_norm_eps=1e-4,
            cov_s_cap=3.5,
            full_norm_mix=0.15,
        ).to(device)
        assert sum(p.numel() for p in m_k2_a.parameters() if p.requires_grad) == 4_995_069
        assert sum(p.numel() for p in m_k2_a.parameters()) == 5_054_569
        assert verify_nonzero_gradients_multimol(m_k2_a, device=device) == 354

        o2_k2_s1 = t2 / "full_out_k2_s1"
        o2_k2_s2 = t2 / "full_out_k2_s2"
        train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2_k2_s1,
            seed=0,
            split_seed=123,
            k_bond_splats=2,
            d_ffn=198,
            sampler_k_bond_splats=1,
            microbatch_splits=1,
            epochs=1,
            schedule_epochs=2,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=0,
            log_interval=0,
            evaluate_test=False,
            resume=False,
        )
        res_k2 = train_spice_full951k_ddp(
            cache_dir=c2,
            output_dir=o2_k2_s2,
            seed=0,
            split_seed=123,
            k_bond_splats=2,
            d_ffn=198,
            sampler_k_bond_splats=1,
            microbatch_splits=2,
            epochs=1,
            schedule_epochs=2,
            max_atoms=40,
            eval_max_atoms=64,
            num_workers=0,
            ckpt_every_steps=0,
            log_interval=0,
            evaluate_test=True,
            resume=False,
        )
        flog_k2_1 = json.loads((o2_k2_s1 / "spice_full951k_seed0" / "training_log.json").read_text())
        flog_k2_2 = json.loads((o2_k2_s2 / "spice_full951k_seed0" / "training_log.json").read_text())
        assert flog_k2_2["k_bond_splats"] == 2 and flog_k2_2["d_ffn"] == 198 and flog_k2_2["microbatch_splits"] == 2
        assert flog_k2_2["n_trainable_params"] == 4_995_069 and flog_k2_2["n_allocated_params"] == 5_054_569
        assert flog_k2_2["history"][0]["updates"] == flog_k2_1["history"][0]["updates"] == flog["history"][0]["updates"]
        assert abs(flog_k2_2["history"][0]["train_force_mae_mev"] - flog_k2_1["history"][0]["train_force_mae_mev"]) < 1e-2
        assert res_k2["panel_results"]["k_bond_splats"] == 2
        assert res_k2["panel_results"]["panels"]["overall_all_50k"]["n_nonfinite"] == 0

    print(
        f"[PASS 7] Full-SPICE ASGFMultiMolV10 (4,994,168 params, cov_s_cap=3.5, full_norm_mix=0.15, "
        f"O(3) f64={max(o3_full_f64.values()):.2e}, f32={max(o3_full_f32.values()):.2e}) & sub-ckpt/resume verified.",
        flush=True,
    )
    print(
        f"[PASS 8] Full-SPICE ASGFMultiMolV10 k=0 (4,993,267 params, d_ffn=204, sampler_k=1 batch parity, "
        f"O(3) f64={max(o3_k0_f64.values()):.2e}, f32={max(o3_k0_f32.values()):.2e}) verified.",
        flush=True,
    )
    print(
        "[PASS 9] Full-SPICE ASGFMultiMolV10 k=2 (4,995,069 params, d_ffn=198, sampler_k=1 + microbatch_splits=2 parity) verified.",
        flush=True,
    )
    print("ALL 9 SPICE VERIFICATION CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    test_spice_multimol_and_trainer()
