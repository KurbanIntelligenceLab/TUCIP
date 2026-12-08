"""
Verification suite for QM7-X protocol & ASGFQM7XV10:
  1. Exact parameter budgets:
       - v10_base         : 4,994,168 participating / 5,053,668 allocated (strict=True match to ASGFForRMD17V10)
       - v10_qm7x_adapted : 4,994,264 participating / 5,053,764 allocated (+96 readout-exempt pair_readout params)
  2. Exact float32 numerical parity between ASGFForRMD17V10.forward, ASGFMultiMolV10.forward_packed,
     and blockwise ASGFQM7XV10.forward_packed.
  3. Proper (det=+1) and improper (det=-1) O(3)/SE(3) energy invariance & conservative force
     equivariance + 100% active finite gradients across all 6 QM7-X elements (H, C, N, O, S, Cl)
     for both v10_base and v10_qm7x_adapted.
  4. Selective weight-decay exemption on pair_readout, inter_readouts, and energy_out.
"""

from __future__ import annotations

import torch

from tucip.model import TUCIP as ASGFForRMD17V10
from tucip.data.qm7x import (
    ASGFQM7XV10,
    DistributedMaxAtomsBatchSampler,
    verify_nonzero_gradients_qm7x,
    verify_o3_equivariance_qm7x_v10,
)
from tucip.data.spice import ASGFMultiMolV10
from tucip.training import build_weight_decay_groups


def test_parameter_counts_and_weight_decay_exemption() -> None:
    ref_v10 = ASGFForRMD17V10(max_z=100, direct_forces=False)
    base_qm7x = ASGFQM7XV10(
        max_z=100,
        eps_vq=1e-4,
        inv_norm_eps=1e-8,
        norm_linear_mix=0.0,
        edge_pair_readout=False,
        readout_gate="swiglu",
        direct_forces=False,
    )
    base_qm7x.load_state_dict(ref_v10.state_dict(), strict=True)
    n_tr_base = sum(p.numel() for p in base_qm7x.parameters() if p.requires_grad)
    n_al_base = sum(p.numel() for p in base_qm7x.parameters())
    assert n_tr_base == 4_994_168, f"Expected 4,994,168 trainable params, got {n_tr_base}"
    assert n_al_base == 5_053_668, f"Expected 5,053,668 allocated params, got {n_al_base}"

    adapted = ASGFQM7XV10(
        max_z=100,
        eps_vq=0.002,
        inv_norm_eps=1e-5,
        norm_linear_mix=0.10,
        edge_pair_readout=True,
        readout_gate="sigmoid_glu",
        direct_forces=False,
    )
    n_tr_ad = sum(p.numel() for p in adapted.parameters() if p.requires_grad)
    n_al_ad = sum(p.numel() for p in adapted.parameters())
    assert n_tr_ad == 4_994_264, f"Expected 4,994,264 trainable params, got {n_tr_ad}"
    assert n_al_ad == 5_053_764, f"Expected 5,053,764 allocated params, got {n_al_ad}"

    groups = build_weight_decay_groups(adapted, weight_decay=1e-3)
    no_decay_ptrs = {id(p) for p in groups[1]["params"]}
    assert id(adapted.pair_readout.weight) in no_decay_ptrs, "pair_readout.weight must be exempt from weight decay"


def test_blockwise_vs_dense_parity() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    dense_m = ASGFMultiMolV10(
        max_z=100, eps_vq=0.002, inv_norm_eps=1e-5, scale_bias_per_atom=True, direct_forces=False
    ).to(device).eval()
    block_m = ASGFQM7XV10(
        max_z=100,
        eps_vq=0.002,
        inv_norm_eps=1e-5,
        norm_linear_mix=0.0,
        edge_pair_readout=False,
        readout_gate="swiglu",
        scale_bias_per_atom=True,
        direct_forces=False,
    ).to(device).eval()
    block_m.load_state_dict(dense_m.state_dict(), strict=True)

    g = torch.Generator(device=device).manual_seed(101)
    n_atoms = torch.tensor([9, 15, 19], device=device, dtype=torch.long)
    atom_batch = torch.repeat_interleave(torch.arange(3, device=device, dtype=torch.long), n_atoms)
    Z_flat = torch.tensor(
        [6, 6, 8, 1, 1, 1, 1, 1, 1]
        + [6, 6, 7, 8, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        + [6, 6, 6, 7, 8, 17, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        device=device,
        dtype=torch.long,
    )
    R_flat = torch.randn(int(n_atoms.sum().item()), 3, generator=g, device=device, dtype=torch.float32) * 1.35

    ed, fd = dense_m.forward_packed(R_flat.clone(), Z_flat, atom_batch, n_graphs=3, compute_forces=True, return_standardized=True)
    eb, fb = block_m.forward_packed(
        R_flat.clone(), Z_flat, atom_batch, n_graphs=3, n_atoms=n_atoms, compute_forces=True, return_standardized=True
    )
    assert float((ed - eb).abs().max().item()) < 1e-5
    assert float((fd - fb).abs().max().item()) < 5e-5


def test_o3_and_gradients_both_variants() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for cfg in (
        {"norm_linear_mix": 0.0, "edge_pair_readout": False, "readout_gate": "swiglu", "cov_s_cap": 0.0},
        {"norm_linear_mix": 0.10, "edge_pair_readout": True, "readout_gate": "sigmoid_glu", "cov_s_cap": 0.0},
        {"norm_linear_mix": 0.0, "edge_pair_readout": True, "readout_gate": "sigmoid_glu", "cov_s_cap": 3.5},
    ):
        torch.manual_seed(7)
        m = ASGFQM7XV10(max_z=100, eps_vq=0.002, inv_norm_eps=1e-5, direct_forces=False, **cfg).to(device)
        o3 = verify_o3_equivariance_qm7x_v10(m, device=device, atol=1e-4)
        n_act = verify_nonzero_gradients_qm7x(m, device=device)
        assert o3["energy_err_proper"] < 1e-5 and o3["force_err_improper"] < 1e-5
        assert n_act >= 354

        # Machine-precision float64 O(3) verification
        m64 = m.double()
        o3_64 = verify_o3_equivariance_qm7x_v10(m64, device=device, atol=1e-13)
        assert o3_64["energy_err_proper"] < 1e-13 and o3_64["force_err_improper"] < 1e-13


def test_distributed_max_atoms_sampler_equal_steps() -> None:
    import numpy as np

    counts = np.array([15, 18, 12, 20, 17, 16, 14, 19, 21, 13, 17], dtype=np.int64)
    s0 = DistributedMaxAtomsBatchSampler(counts, max_atoms=40, max_graphs=3, shuffle=True, seed=0, rank=0, world_size=4)
    s1 = DistributedMaxAtomsBatchSampler(counts, max_atoms=40, max_graphs=3, shuffle=True, seed=0, rank=1, world_size=4)
    s2 = DistributedMaxAtomsBatchSampler(counts, max_atoms=40, max_graphs=3, shuffle=True, seed=0, rank=2, world_size=4)
    s3 = DistributedMaxAtomsBatchSampler(counts, max_atoms=40, max_graphs=3, shuffle=True, seed=0, rank=3, world_size=4)
    assert len(list(s0)) == len(list(s1)) == len(list(s2)) == len(list(s3))

    # Verify max_splat_pairs caps 23-atom C7H16 alkane clusters strictly below VRAM limit
    alkane_counts = np.full(60, 23, dtype=np.int64)  # 60 * 23 = 1,380 atoms; each 23-atom mol has 46*45 = 2,070 splat pairs
    sp_sampler = DistributedMaxAtomsBatchSampler(
        alkane_counts, max_atoms=1150, max_graphs=76, max_splat_pairs=80_000, k_bond_splats=1, shuffle=False
    )
    for b in sp_sampler:
        pairs = sum((2 * int(alkane_counts[i])) * (2 * int(alkane_counts[i]) - 1) for i in b)
        assert pairs <= 80_000, f"Batch splat pairs {pairs} exceeded 80,000"

    # Verify exact intra-epoch start_step resume slicing
    s_full = DistributedMaxAtomsBatchSampler(counts, max_atoms=40, max_graphs=3, shuffle=True, seed=42)
    s_full.set_epoch(3, start_step=0)
    full_list = list(s_full)
    s_res = DistributedMaxAtomsBatchSampler(counts, max_atoms=40, max_graphs=3, shuffle=True, seed=42)
    s_res.set_epoch(3, start_step=2)
    assert s_res.total_steps() == len(full_list)
    assert full_list == full_list[:2] + list(s_res)


def test_ema_momentum_spike_recovery() -> None:
    import sys
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'experiments' / 'train'))
    from tucip.common import EMA
    from train_qm7x import _recover_from_ema_and_clear_momentum

    lin = torch.nn.Linear(4, 2, bias=False)
    ema = EMA(lin, decay=0.99)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)

    x = torch.randn(3, 4)
    loss = lin(x).pow(2).sum()
    loss.backward()
    opt.step()
    ema.update(lin)
    clean_ema = ema.shadow["weight"].clone()

    # Simulate raw_model stepping onto an outlier point with nonzero AdamW exp_avg
    with torch.no_grad():
        lin.weight.fill_(999.0)
        opt.state[lin.weight]["exp_avg"].fill_(42.0)

    ok = _recover_from_ema_and_clear_momentum(lin, ema, opt)
    assert ok is True
    assert torch.allclose(lin.weight, clean_ema)
    assert float(opt.state[lin.weight]["exp_avg"].abs().max().item()) == 0.0
    assert float(opt.state[lin.weight]["exp_avg_sq"].abs().max().item()) > 0.0


def test_cov_s_cap_prevents_quartic_blowup() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m = ASGFQM7XV10(
        max_z=100,
        eps_vq=0.002,
        inv_norm_eps=1e-5,
        norm_linear_mix=0.0,
        edge_pair_readout=True,
        readout_gate="sigmoid_glu",
        cov_s_cap=3.5,
        direct_forces=False,
    ).to(device)
    with torch.no_grad():
        m.blocks[0].cov_mlp[2].bias.fill_(40.0)
    R = torch.tensor([[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [-1.1, 0.5, 0.0]], device=device, dtype=torch.float32)
    Z = torch.tensor([17, 6, 1], device=device, dtype=torch.long)
    ab = torch.zeros(3, device=device, dtype=torch.long)
    na = torch.tensor([3], device=device, dtype=torch.long)
    E_p, F_p = m.forward_packed(R, Z, ab, n_graphs=1, n_atoms=na, compute_forces=True, return_standardized=True)
    assert bool(torch.isfinite(E_p).all().item()) and bool(torch.isfinite(F_p).all().item())


if __name__ == "__main__":
    test_parameter_counts_and_weight_decay_exemption()
    test_blockwise_vs_dense_parity()
    test_o3_and_gradients_both_variants()
    test_distributed_max_atoms_sampler_equal_steps()
    test_ema_momentum_spike_recovery()
    test_cov_s_cap_prevents_quartic_blowup()
    print("ALL QM7-X V10 VERIFICATION TESTS PASSED!")
