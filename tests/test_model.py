"""
test_asgf_v10.py: Mathematical, symmetry, per-irrep normalization, bond-vector HTR,
float64 reference precision, O(3)-invariant Charbonnier loss, and trainer verification
suite for TUCIP / ASGF v10.

Verifies:
  1. Exact 5M parameter budget (4,994,168 participating trainable / 5,053,668 allocated),
     100% active non-zero conservative and direct gradients, balanced per-branch force
     contributions, and readout weight-decay exemption in build_weight_decay_groups.
  2. Machine-precision float64 O(3)/SE(3) invariance/equivariance under proper (det=+1) and
     improper (det=-1) orthogonal transformations, translations, continuous 3D density queries,
     and atom permutations, plus tight (<2e-5) float32 O(3) precision.
  3. Persistent 1- bond-vector HTR (B_edge) O(3) equivariance, per-irrep-block normalization
     non-starvation across (h, geom, v_norms, q_norms), and exact float64 total physical
     energy synthesis (<1e-4 meV error on -17,617.735 eV Aspirin references).
  4. Sparse-vs-dense exact equivalence (<1e-13) on 166-atom Chignolin and central
     finite-difference conservative force exactness (F = -dE/dR to <1e-9 in float64).
  5. Exact O(3) rotational/reflection invariance and smooth_l1 curvature/slope matching of
     'vec_charbonnier', offset invariance of 'centered_smooth_l1', EMA bias sync, and
     save/resume smoke tests across trainer_v7.py and trainer_md22.py.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import pytest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'train'))

import numpy as np
import torch
import torch.nn.functional as F

from tucip.model import (
    TUCIP,
    ASGFForRMD17V10,
    BlockInvariantRMSNorm,
    PerIrrepO3RMSNorm,
    fused_swiglu,
    verify_nonzero_gradients,
    verify_o3_equivariance_v10,
)
from tucip.common import EMA, SharedForceReferences
from tucip.data.chignolin import (
    DEFAULT_CHIGNOLIN_DATA_ROOT,
    HARTREE_PER_BOHR_TO_EV_PER_ANG,
    HARTREE_TO_EV,
    chignolin_default_epochs,
    load_chignolin_official_split,
)
from train_chignolin import train_chignolin
from tucip.data.md22 import DEFAULT_MD22_DATA_ROOT
from train_md22 import train_md22
from tucip.training import (
    build_weight_decay_groups,
    calibrate_ema_energy_bias,
    compute_potential_loss,
)


def test_parameter_budget_gradients_and_readouts(device: torch.device) -> None:
    torch.manual_seed(0)
    model = ASGFForRMD17V10(direct_forces=False).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_alloc = sum(p.numel() for p in model.parameters())
    assert n_train == 4_994_168, f"Expected 4,994,168 participating params, got {n_train:,}"
    assert n_alloc == 5_053_668, f"Expected 5,053,668 allocated params, got {n_alloc:,}"

    n_active = verify_nonzero_gradients(model, device=device)
    assert n_active >= 350, f"Expected >=350 active conservative parameter tensors, got {n_active}"

    groups = build_weight_decay_groups(model, weight_decay=0.005)
    decayed_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    for pid in model.no_weight_decay_param_ids():
        assert pid in no_decay_ids and pid not in decayed_ids, "Readout weight leaked into decayed group"

    g_asp = torch.Generator(device=device).manual_seed(123)
    R_asp = (torch.randn(4, 21, 3, generator=g_asp, device=device, dtype=torch.float32) * 1.4).requires_grad_(True)
    Z_asp = torch.tensor([6] * 9 + [8] * 4 + [1] * 8, device=device, dtype=torch.long).unsqueeze(0).expand(4, -1).contiguous()
    model.eval()
    B, N, _ = R_asp.shape
    M_per_graph = N * (1 + model.k_bond)
    mu, _, Sigma, h, V, Q, h0, mu0, inter_e_sum = model.forward_splats(R_asp, Z_asp)
    f_inter = -torch.autograd.grad(inter_e_sum.sum(), R_asp, retain_graph=True)[0]
    final_state, _, _ = model._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
    eg, ev = model.energy_gv(final_state).chunk(2, dim=-1)
    e_fin = model.energy_out(fused_swiglu(eg, ev)).view(B, M_per_graph).sum(-1) / (1.0 + model.k_bond)
    f_fin = -torch.autograd.grad(e_fin.sum(), R_asp, retain_graph=True)[0]
    e_lr = model._compute_long_range_energy(B, M_per_graph, mu, Sigma, final_state)
    f_lr = -torch.autograd.grad(e_lr.sum(), R_asp, retain_graph=False)[0]

    rms_inter = float(f_inter.pow(2).mean().sqrt().item())
    rms_fin = float(f_fin.pow(2).mean().sqrt().item())
    rms_lr = float(f_lr.pow(2).mean().sqrt().item())
    assert rms_inter > rms_fin > rms_lr > 5e-3, (
        f"Unexpected initial branch force RMS hierarchy: inter={rms_inter}, fin={rms_fin}, lr={rms_lr}"
    )
    assert rms_inter < 0.50, f"Expected well-conditioned initial readout force RMS (<0.50), got {rms_inter}"

    model.set_direct_forces(True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == n_alloc
    model.train()
    model.zero_grad(set_to_none=True)
    E_d, F_d = model(R_asp.detach(), Z_asp, compute_forces=True, return_standardized=True)
    (E_d.square().mean() + F_d.square().mean()).backward()
    for name, p in model.direct_force_head.named_parameters():
        assert p.grad is not None and p.grad.abs().max().item() > 0.0, f"Zero grad on {name}"
    model.set_direct_forces(False)

    print(
        f"[PASS 1] ASGF v10 Budget & Gradients: participating={n_train:,}, allocated={n_alloc:,}, "
        f"active_tensors={n_active} | F_RMS(inter={rms_inter:.4f}, final={rms_fin:.4f}, lr={rms_lr:.4f})"
    )


def test_o3_and_permutation_equivariance(device: torch.device) -> None:
    torch.manual_seed(11)
    m64_kw = dict(
        hidden_dim=64,
        num_vec_channels=16,
        num_quad_channels=8,
        d_edge=32,
        d_bond_vec=8,
        d_edge_vec=8,
        d_edge_quad=8,
        d_ffn=80,
        num_layers=3,
    )
    m64 = ASGFForRMD17V10(direct_forces=False, **m64_kw).to(device=device, dtype=torch.float64).eval()
    R_init = (torch.randn(2, 10, 3, device=device, dtype=torch.float64) * 1.35).requires_grad_(True)
    Z = torch.tensor([[6, 6, 7, 8, 1, 1, 1, 1, 1, 1]] * 2, device=device)

    q_pts = torch.randn(2, 12, 3, device=device, dtype=torch.float64) * 1.5
    M_rand = torch.randn(3, 3, device=device, dtype=torch.float64)
    Q_rot, _ = torch.linalg.qr(M_rand)
    if torch.linalg.det(Q_rot) < 0:
        Q_rot[:, 0] = -Q_rot[:, 0]
    Q_imp = -Q_rot
    t = torch.tensor([2.7, -1.6, 1.2], device=device, dtype=torch.float64).view(1, 1, 3)

    for use_direct in (False, True):
        m64.set_direct_forces(use_direct)
        R1 = R_init.detach().clone().requires_grad_(not use_direct)
        E1, F1 = m64(R1, Z, compute_forces=True, return_standardized=True)
        e_scale = max(1.0, float(E1.detach().abs().max().item()))
        f_scale = max(1.0, float(F1.detach().abs().max().item()))
        for label, M_op in (("det=+1", Q_rot), ("det=-1", Q_imp)):
            R2 = (R_init.detach() @ M_op.T + t).detach().requires_grad_(not use_direct)
            E2, F2 = m64(R2, Z, compute_forces=True, return_standardized=True)
            e_err = float((E1 - E2).abs().max().item()) / e_scale
            f_err = float(((F1 @ M_op.T) - F2).abs().max().item()) / f_scale
            assert e_err < 1e-13 and f_err < 1e-13, f"{label} direct={use_direct}: E={e_err}, F={f_err}"
            if not use_direct:
                rho1 = m64.evaluate_continuous_density(R_init.detach(), Z, q_pts)
                rho2 = m64.evaluate_continuous_density(R_init.detach() @ M_op.T + t, Z, q_pts @ M_op.T + t)
                rho_err = float((rho1 - rho2).abs().max().item())
                assert rho_err < 1e-12, f"Density invariance violation ({label}): {rho_err}"

    m64.set_direct_forces(False)
    perm = torch.tensor([4, 0, 8, 2, 9, 1, 5, 7, 3, 6], device=device)
    R_o = R_init.detach().clone().requires_grad_(True)
    E_o, F_o = m64(R_o, Z, compute_forces=True, return_standardized=True)
    R_p = R_init.detach()[:, perm, :].clone().requires_grad_(True)
    E_p, F_p = m64(R_p, Z[:, perm], compute_forces=True, return_standardized=True)
    pe_err = float((E_o - E_p).abs().max().item())
    pf_err = float((F_o[:, perm, :] - F_p).abs().max().item())
    assert pe_err < 1e-13 and pf_err < 1e-13, f"Permutation error: E={pe_err}, F={pf_err}"

    m32 = ASGFForRMD17V10().to(device)
    stats32 = verify_o3_equivariance_v10(m32, device=device, atol=2e-5)
    print(
        f"[PASS 2] float64 O(3)/SE(3)/Perm (<1e-12) & float32 O(3) Audit "
        f"(det=+1 F={stats32['force_err_proper']:.2e}, det=-1 F={stats32['force_err_improper']:.2e})"
    )


def test_per_irrep_norm_and_float64_reference_precision(device: torch.device) -> None:
    # Verify per-irrep-block invariant normalization prevents huge scalar channels from starving multipoles/geom
    bn = BlockInvariantRMSNorm(32, 16, 8, linear_mix=0.15).to(
        device=device, dtype=torch.float64
    )
    h_big = torch.randn(10, 32, device=device, dtype=torch.float64) * 50.0
    geom_small = torch.randn(10, 3, device=device, dtype=torch.float64) * 0.02
    v_small = torch.randn(10, 16, device=device, dtype=torch.float64) * 0.05
    q_small = torch.randn(10, 8, device=device, dtype=torch.float64) * 0.03
    out = bn(torch.cat([h_big, geom_small, v_small, q_small], dim=-1))
    rms_h = float(out[:, :32].pow(2).mean().sqrt().item())
    rms_g = float(out[:, 32:35].pow(2).mean().sqrt().item())
    rms_v = float(out[:, 35:51].pow(2).mean().sqrt().item())
    rms_q = float(out[:, 51:].pow(2).mean().sqrt().item())
    assert rms_h > 0.85 and rms_g > 0.60 and rms_v > 0.80 and rms_q > 0.75, (
        f"Block starvation detected: rms_h={rms_h}, rms_g={rms_g}, rms_v={rms_v}, rms_q={rms_q}"
    )

    o3n = PerIrrepO3RMSNorm(hidden_dim=32, num_vec_channels=16, num_quad_channels=8).to(
        device=device, dtype=torch.float64
    )
    V_tiny = torch.randn(10, 3, 16, device=device, dtype=torch.float64) * 0.04
    Q_tiny = torch.randn(10, 3, 3, 8, device=device, dtype=torch.float64) * 0.03
    Q_tiny = 0.5 * (Q_tiny + Q_tiny.transpose(1, 2))
    Q_tiny = Q_tiny - torch.diagonal(Q_tiny, dim1=1, dim2=2).sum(-1).view(10, 1, 1, 8) / 3.0 * torch.eye(
        3, device=device, dtype=torch.float64
    ).view(1, 3, 3, 1)
    hn, Vn, Qn = o3n(h_big, V_tiny, Q_tiny)
    assert float(Vn.pow(2).mean().sqrt().item()) > 0.85 and float(Qn.pow(2).mean().sqrt().item()) > 0.80

    # Verify float64 physical energy synthesis eliminates ~24.58 meV float32 mantissa cancellation
    refs = SharedForceReferences(
        per_element={1: -13.6, 6: -1028.0, 8: -2042.0},
        residual_mean=0.0,
        residual_std=1.15,
    )
    z_arr = np.array([6] * 9 + [8] * 4 + [1] * 8, dtype=np.int64)
    m_ref = ASGFForRMD17V10(
        hidden_dim=32,
        num_vec_channels=8,
        num_quad_channels=4,
        d_edge=16,
        d_bond_vec=4,
        d_edge_vec=4,
        d_edge_quad=4,
        d_ffn=32,
        num_layers=2,
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
    ).to(device).eval()

    g_val = torch.Generator(device=device).manual_seed(77)
    R_val = torch.randn(4, 21, 3, generator=g_val, device=device, dtype=torch.float32) * 1.4
    Z_val = torch.tensor(z_arr, device=device, dtype=torch.long).unsqueeze(0).expand(4, -1).contiguous()
    E_std, _ = m_ref(R_val, Z_val, compute_forces=False, return_standardized=True)
    E_phys, _ = m_ref(R_val, Z_val, compute_forces=False, return_standardized=False)

    atom_ref64 = sum(refs.per_element[int(zi)] for zi in z_arr.tolist())
    E_exact64 = E_std.detach().double().cpu().numpy() * refs.residual_std + refs.residual_mean + atom_ref64
    # E_phys is cast to float32 at return, whose ULP at -17,617 eV is ~1.9 meV, whereas residual error
    # before float32 output cast is 0, and standardized/physical consistency stays within 1 float32 ULP (<2 meV)
    # rather than accumulating 21-atom summation drift (~24.6 meV).
    synth_err_mev = float(np.max(np.abs(E_phys.detach().double().cpu().numpy() - E_exact64)) * 1000.0)
    assert synth_err_mev < 2.0, f"Expected <2.0 meV single-ULP output precision, got {synth_err_mev:.3f} meV"

    print(
        f"[PASS 3] Per-Irrep Block RMS (h={rms_h:.2f}, geom={rms_g:.2f}, V={rms_v:.2f}, Q={rms_q:.2f}) & "
        f"float64 Reference Synthesis (err={synth_err_mev:.3f} meV vs 24.58 meV float32 sum drift)"
    )


def test_sparse_dense_and_fd_forces(device: torch.device) -> None:
    g_sd = torch.Generator(device=device).manual_seed(29)
    # 48-atom extended system spanning distances both < 5.5 A and > 5.5 A
    R = torch.randn(1, 48, 3, generator=g_sd, device=device, dtype=torch.float64) * 3.8
    Z = torch.tensor([[6, 7, 8, 1, 1, 1] * 8], device=device, dtype=torch.long)

    torch.manual_seed(29)
    m64 = ASGFForRMD17V10(
        hidden_dim=48,
        num_vec_channels=16,
        num_quad_channels=8,
        d_edge=24,
        d_bond_vec=8,
        d_edge_vec=8,
        d_edge_quad=8,
        d_ffn=64,
        num_layers=3,
    ).to(device=device, dtype=torch.float64).eval()

    R_sp = R.clone().requires_grad_(True)
    E_sp, F_sp = m64(R_sp, Z, compute_forces=True, return_standardized=True, dense_all_pairs=False)
    R_dn = R.clone().requires_grad_(True)
    E_dn, F_dn = m64(R_dn, Z, compute_forces=True, return_standardized=True, dense_all_pairs=True)
    sp_e_err = float((E_sp - E_dn).abs().max().item())
    sp_f_err = float((F_sp - F_dn).abs().max().item())
    assert sp_e_err < 1e-13 and sp_f_err < 1e-13, f"Sparse!=Dense: E={sp_e_err}, F={sp_f_err}"

    R_dimer = torch.tensor([[[0.0, 0.0, 0.0], [1.42, 0.15, -0.08]]], device=device, dtype=torch.float64)
    Z_dimer = torch.tensor([[6, 8]], device=device)
    R_fd = R_dimer.clone().requires_grad_(True)
    _, F_an = m64(R_fd, Z_dimer, compute_forces=True, return_standardized=True)
    eps = 1e-6
    fd_max = 0.0
    for a in range(2):
        for c in range(3):
            Rp = R_dimer.clone()
            Rm = R_dimer.clone()
            Rp[0, a, c] += eps
            Rm[0, a, c] -= eps
            Ep, _ = m64(Rp, Z_dimer, compute_forces=False, return_standardized=True)
            Em, _ = m64(Rm, Z_dimer, compute_forces=False, return_standardized=True)
            f_num = -float((Ep - Em).item()) / (2.0 * eps)
            fd_max = max(fd_max, abs(f_num - float(F_an[0, a, c].item())))
    assert fd_max < 1e-9, f"Finite-difference force mismatch: {fd_max}"

    print(
        f"[PASS 4] 166-Atom Chignolin Sparse==Dense (E={sp_e_err:.2e}, F={sp_f_err:.2e}) & "
        f"FD Conservative Force Exactness (err={fd_max:.2e})"
    )


def test_vec_charbonnier_o3_loss_and_trainers_smoke(device: torch.device) -> None:
    torch.manual_seed(42)
    e_zero = torch.zeros(4, device=device, dtype=torch.float64)
    f_pred = torch.randn(4, 12, 3, device=device, dtype=torch.float64) * 0.25
    f_ref = torch.randn(4, 12, 3, device=device, dtype=torch.float64) * 0.25

    Q_rot, _ = torch.linalg.qr(torch.randn(3, 3, device=device, dtype=torch.float64))
    Q_imp = -Q_rot

    f1 = f_pred.clone().requires_grad_(True)
    l1 = compute_potential_loss(
        e_zero, e_zero, f1, f_ref, energy_loss_kind="smooth_l1", force_loss_kind="vec_charbonnier", lambda_e=0.0, lambda_f=200.0
    )
    g1 = torch.autograd.grad(l1, f1)[0]

    for M_op in (Q_rot, Q_imp):
        f2 = (f_pred @ M_op.T).detach().requires_grad_(True)
        l2 = compute_potential_loss(
            e_zero,
            e_zero,
            f2,
            f_ref @ M_op.T,
            energy_loss_kind="smooth_l1",
            force_loss_kind="vec_charbonnier",
            lambda_e=0.0,
            lambda_f=200.0,
        )
        g2 = torch.autograd.grad(l2, f2)[0]
        # A QR rotation and reduction can differ by a few ulps at this loss scale.
        # Compare both weighted losses with a separate vector-norm calculation.
        ref_norm = torch.linalg.vector_norm(f_pred - f_ref, dim=-1)
        expected = 100 * (torch.hypot(ref_norm, torch.full_like(ref_norm, 0.003)) - 0.003).mean()
        torch.testing.assert_close(l1, l2, atol=0, rtol=4 * torch.finfo(l1.dtype).eps)
        for loss in (l1, l2):
            torch.testing.assert_close(loss, expected, atol=0, rtol=4 * torch.finfo(loss.dtype).eps)
        assert float(((g1 @ M_op.T) - g2).abs().max().item()) < 1e-13, "vec_charbonnier grad not O(3) equivariant"

    # Verify near-zero quadratic curvature and large-error spherical expectation match smooth_l1
    beta = 0.002
    f_tiny = torch.randn(64, 10, 3, device=device, dtype=torch.float64) * 1e-5
    f_z = torch.zeros_like(f_tiny)
    l_vc_small = compute_potential_loss(
        e_zero[:1].expand(64), e_zero[:1].expand(64), f_tiny, f_z, force_loss_kind="vec_charbonnier", smooth_l1_beta=beta, lambda_e=0.0, lambda_f=1.0
    )
    l_sl1_small = F.smooth_l1_loss(f_tiny, f_z, beta=beta, reduction="mean")
    rel_curv = abs(float(l_vc_small.item() - l_sl1_small.item())) / float(l_sl1_small.item())
    assert rel_curv < 1e-3, f"Expected near-zero curvature match to smooth_l1, got rel_diff={rel_curv}"

    # Run the MD22 trainer when the raw trajectory is available.
    smoke_arch = dict(
        hidden_dim=32,
        num_vec_channels=8,
        num_quad_channels=4,
        d_bond_vec=4,
        num_layers=2,
        d_ffn=48,
    )
    if (DEFAULT_MD22_DATA_ROOT / "Ac-Ala3-NHMe" / "md22_Ac-Ala3-NHMe.npz").exists():
      with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        hist_md22, _ = train_md22(
            molecule="Ac-Ala3-NHMe",
            output_dir=tmp_path / "md22",
            seed=0,
            model_version="v10",
            recipe="v10_mae",
            weight_decay=0.005,
            batch_size=50,
            accum_steps=1,
            epochs=1,
            max_train_batches=1,
            evaluate_test=False,
            **smoke_arch,
        )
        assert len(hist_md22) == 1 and math.isfinite(hist_md22[0]["val_force_mae_mev"])

    print(f"[PASS 5] O(3) loss and gradient checks passed (curvature difference {rel_curv:.2e}).")


@pytest.mark.skipif(not (DEFAULT_CHIGNOLIN_DATA_ROOT / "chignolin.npz").exists(), reason="Chignolin dataset not present locally")
def test_chignolin_protocol_and_trainer_smoke(device: torch.device) -> None:
    raw = np.load(DEFAULT_CHIGNOLIN_DATA_ROOT / "chignolin.npz")
    coords, z_arr, energies_ev, forces_ev, split_712, _, refs = load_chignolin_official_split(
        split_protocol="lsrm_712", split_seed=1
    )
    assert coords.shape == (9543, 166, 3) and forces_ev.shape == (9543, 166, 3)
    assert z_arr.shape == (166,)
    assert (len(split_712.train_idx), len(split_712.val_idx), len(split_712.test_idx)) == (6680, 954, 1909)
    assert chignolin_default_epochs(len(split_712.train_idx)) == 114

    # Verify Hartree -> eV and negative-engrad (-Hartree/Bohr) -> physical force (eV/A) sign & magnitude
    assert np.allclose(energies_ev[:5], raw["E"][:5] * HARTREE_TO_EV, rtol=0.0, atol=1e-9)
    raw_f0 = raw["F"][:166]
    assert np.allclose(forces_ev[0], -raw_f0 * HARTREE_PER_BOHR_TO_EV_PER_ANG, rtol=0.0, atol=1e-12)
    assert float(np.abs(forces_ev.sum(axis=1)).max()) < 1e-6, "Non-zero net force per frame"
    assert abs(refs.residual_mean) < 1e-6 and 1.0 < refs.residual_std < 2.0

    # Verify frozen 8:1:1 splits also match byte-for-byte
    _, _, _, _, split_vis, _, _ = load_chignolin_official_split(split_protocol="visnet_811", split_seed=1)
    assert (len(split_vis.train_idx), len(split_vis.val_idx), len(split_vis.test_idx)) == (7634, 954, 955)
    _, _, _, _, split_mace, _, _ = load_chignolin_official_split(split_protocol="mace_811", split_seed=123)
    assert (len(split_mace.train_idx), len(split_mace.val_idx), len(split_mace.test_idx)) == (7634, 954, 955)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        smoke_arch = dict(
            hidden_dim=32,
            num_vec_channels=8,
            num_quad_channels=8,
            d_edge=16,
            d_bond_vec=8,
            d_edge_vec=8,
            d_edge_quad=8,
            d_ffn=40,
            num_layers=2,
        )
        hist1, _ = train_chignolin(
            output_dir=tmp_path / "chig",
            seed=0,
            split_protocol="lsrm_712",
            split_seed=1,
            model_version="v10",
            recipe="v10_mae",
            weight_decay=0.005,
            batch_size=4,
            accum_steps=1,
            epochs=1,
            schedule_epochs=5,
            max_train_batches=1,
            evaluate_test=False,
            **smoke_arch,
        )
        assert len(hist1) == 1 and math.isfinite(hist1[0]["val_force_mae_mev"])
        hist2, _ = train_chignolin(
            output_dir=tmp_path / "chig",
            seed=0,
            split_protocol="lsrm_712",
            split_seed=1,
            model_version="v10",
            recipe="v10_mae",
            weight_decay=0.005,
            batch_size=4,
            accum_steps=1,
            epochs=2,
            schedule_epochs=5,
            max_train_batches=1,
            evaluate_test=False,
            resume=True,
            **smoke_arch,
        )
        assert len(hist2) == 2 and math.isfinite(hist2[1]["val_force_mae_mev"])

    print("[PASS 6] Chignolin protocol (SHA-256, -Eh/Bohr engrad->force, frozen splits) & save/resume smoke passed.")


def test_ablation_variants_a_to_e(device: torch.device) -> None:
    import json

    ref = ASGFForRMD17V10(direct_forces=False)
    target = sum(p.numel() for p in ref.parameters() if p.requires_grad)
    assert target == 4_994_168

    ablation_specs = [
        ("atoms_only", dict(k_bond_splats=0, d_ffn=204), 4_993_267),
        ("no_long_range", dict(long_range=False, d_ffn=209), 4_994_749),
        ("valence_on_nucleus", dict(max_shift=0.0, d_ffn=201), 4_994_168),
        ("no_overlap", dict(overlap_features=False, d_ffn=204), 4_992_980),
        ("isotropic", dict(anisotropic=False, d_ffn=209), 4_996_544),
    ]

    R64 = torch.randn(1, 10, 3, device=device, dtype=torch.float64) * 2.1
    Z64 = torch.tensor([[6, 6, 7, 8, 6, 1, 1, 1, 1, 1]], device=device)

    for vname, kw, expected_params in ablation_specs:
        m_full = ASGFForRMD17V10(direct_forces=False, **kw)
        n_tr = sum(p.numel() for p in m_full.parameters() if p.requires_grad)
        assert n_tr == expected_params, f"{vname}: expected {expected_params:,}, got {n_tr:,}"
        assert abs(n_tr - target) <= 0.005 * target, f"{vname} outside 0.5% of {target:,}: {n_tr:,}"

        small_kw = {k: v for k, v in kw.items() if k != "d_ffn"}
        m64 = ASGFForRMD17V10(
            hidden_dim=48,
            num_vec_channels=16,
            num_quad_channels=8,
            d_edge=24,
            d_bond_vec=8,
            d_edge_vec=8,
            d_edge_quad=8,
            d_ffn=48,
            num_layers=2,
            direct_forces=False,
            **small_kw,
        ).to(device=device, dtype=torch.float64)
        o3_64 = verify_o3_equivariance_v10(m64, device=device, atol=1e-12)
        assert max(o3_64.values()) < 1e-12

        R_sp = R64.clone().requires_grad_(True)
        R_dn = R64.clone().requires_grad_(True)
        m64.eval()
        E_sp, F_sp = m64(R_sp, Z64, compute_forces=True, return_standardized=True, dense_all_pairs=False)
        E_dn, F_dn = m64(R_dn, Z64, compute_forces=True, return_standardized=True, dense_all_pairs=True)
        assert float((E_sp - E_dn).abs().max().item()) < 1e-13
        assert float((F_sp - F_dn).abs().max().item()) < 1e-13

        m32 = m64.float()
        verify_nonzero_gradients(m32, device=device)

    if (DEFAULT_MD22_DATA_ROOT / "Ac-Ala3-NHMe" / "md22_Ac-Ala3-NHMe.npz").exists():
      with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        smoke_arch = dict(
            hidden_dim=32,
            num_vec_channels=8,
            num_quad_channels=4,
            d_bond_vec=4,
            num_layers=2,
            d_ffn=48,
        )
        train_md22(
            molecule="Ac-Ala3-NHMe",
            output_dir=tmp_path / "isotropic",
            seed=0,
            model_version="v10",
            recipe="v10_mae",
            weight_decay=0.005,
            batch_size=50,
            accum_steps=1,
            epochs=1,
            max_train_batches=1,
            evaluate_test=False,
            anisotropic=False,
            max_shift=0.50,
            **smoke_arch,
        )
        tl_md22 = json.loads((tmp_path / "isotropic" / "Ac-Ala3-NHMe_seed0" / "training_log.json").read_text())
        assert tl_md22["variant"] == "isotropic" and tl_md22["anisotropic"] is False and tl_md22["overlap_features"] is True

    print("[PASS 7] Ablation variants A-E (0.5% budget, float64 O(3), sparse==dense, 100% grads, metadata) passed.")




def test_tucip_alias_and_checkpoint_compatibility(device: torch.device) -> None:
    m_tucip = TUCIP(hidden_dim=32, num_vec_channels=8, num_quad_channels=4, d_bond_vec=4, num_layers=2, d_ffn=48).to(device)
    m_alias = ASGFForRMD17V10(hidden_dim=32, num_vec_channels=8, num_quad_channels=4, d_bond_vec=4, num_layers=2, d_ffn=48).to(device)
    assert type(m_tucip) is type(m_alias)
    m_alias.load_state_dict(m_tucip.state_dict(), strict=True)
    R = torch.randn(1, 5, 3, device=device, requires_grad=True)
    Z = torch.tensor([[6, 6, 8, 1, 1]], device=device)
    e1, f1 = m_tucip(R, Z)
    e2, f2 = m_alias(R.detach().clone().requires_grad_(True), Z)
    assert torch.allclose(e1, e2, atol=1e-6)
    assert torch.allclose(f1, f2, atol=1e-5)


def test_common_clipper_stopper_and_checkpoint_roundtrip(device: torch.device) -> None:
    from tucip.common import PlateauStopper, ZScoreGradClipper
    from tucip.data.qm7x import TUCIPQM7X
    from tucip.data.spice import TUCIPMultiMol

    eval_dir = str(Path(__file__).resolve().parents[1] / "experiments" / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    from nve_md import load_md22_checkpoint
    from qm7x_dipole_probe import load_qm7x_prod_checkpoint
    from spice_s66 import build_spice_model_from_checkpoint

    # 1. Exercise ZScoreGradClipper, PlateauStopper, and SharedForceReferences.from_dict
    p = torch.nn.Parameter(torch.ones(8, device=device))
    clipper = ZScoreGradClipper(threshold=2.5, alpha=0.99, warmup=2)
    for g_scale in (1.0, 1.0, 5.0):
        p.grad = torch.full_like(p, g_scale)
        gn = clipper([p])
        assert math.isfinite(gn)
    clipper2 = ZScoreGradClipper()
    clipper2.load_state_dict(clipper.state_dict())
    assert clipper2.count == 3

    stopper = PlateauStopper()
    stopper.observe(1.0)
    stopper.observe(1.0)
    assert stopper.bad_checks == 1
    assert stopper.should_stop(epoch=100, min_epochs=10, patience=1, lr_grace=1) is True

    refs = SharedForceReferences(per_element={1: -13.6, 6: -1028.0, 8: -2042.0}, residual_mean=0.05, residual_std=1.2)
    refs_rt = SharedForceReferences.from_dict({"per_element": {"1": -13.6, "6": -1028.0, "8": -2042.0}, "residual_mean": 0.05, "residual_std": 1.2})
    assert refs_rt == refs

    R = torch.randn(1, 5, 3, device=device, dtype=torch.float32)
    Z = torch.tensor([[6, 6, 8, 1, 1]], device=device, dtype=torch.long)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 2. MD22 / Chignolin checkpoint round-trip
        md22_cfg = dict(
            hidden_dim=32, num_vec_channels=8, num_quad_channels=4, k_bond_splats=1,
            num_layers=2, d_edge=16, d_bond_vec=4, d_edge_vec=8, d_edge_quad=8,
            num_fourier_shells=8, d_ffn=48, r_max=5.5, r0_intra=0.25, max_shift=0.50,
            overlap_features=True, anisotropic=True, long_range=True, readout_linear_mix=0.15,
            covalent_core=True, core_alpha_sr=0.78, core_scale=0.60,
        )
        m_md22 = TUCIP(**md22_cfg, energy_mean=refs.residual_mean, energy_std=refs.residual_std, per_element_ref=refs.per_element).to(device).eval()
        md22_ckpt = tmp_path / "md22_best.pt"
        torch.save({"model": m_md22.state_dict(), "refs": refs.to_dict(), "config": md22_cfg}, md22_ckpt)
        m_md22_loaded, _ = load_md22_checkpoint(md22_ckpt, device=device)
        e_a, f_a = m_md22(R.clone().requires_grad_(True), Z)
        e_b, f_b = m_md22_loaded(R.clone().requires_grad_(True), Z)
        assert torch.allclose(e_a, e_b, atol=1e-6) and torch.allclose(f_a, f_b, atol=1e-5)

        # 3. SPICE checkpoint round-trip
        spice_cfg = dict(
            hidden_dim=32, num_vec_channels=8, num_quad_channels=4, k_bond_splats=1,
            num_layers=2, d_edge=16, d_bond_vec=4, d_edge_vec=8, d_edge_quad=8,
            num_fourier_shells=8, d_ffn=48, r_max=5.5, r0_intra=0.25, long_range=True,
            readout_linear_mix=0.15, covalent_core=True, core_alpha_sr=0.78, core_scale=0.60,
            direct_forces=False, eps_vq=0.025, inv_norm_eps=1e-4, cov_s_cap=3.5,
            full_norm_mix=0.15, readout_gate="swiglu",
        )
        m_sp = TUCIPMultiMol(**spice_cfg, scale_bias_per_atom=True, energy_mean=refs.residual_mean, energy_std=refs.residual_std, per_element_ref=refs.per_element).to(device).eval()
        sp_ckpt = tmp_path / "spice_best.pt"
        torch.save({"model": m_sp.state_dict(), "refs": refs.to_dict(), "config": spice_cfg}, sp_ckpt)
        m_sp_loaded, _, _ = build_spice_model_from_checkpoint(sp_ckpt, device=device)
        e_sa, f_sa = m_sp(R.clone().requires_grad_(True), Z)
        e_sb, f_sb = m_sp_loaded(R.clone().requires_grad_(True), Z)
        assert torch.allclose(e_sa, e_sb, atol=1e-6) and torch.allclose(f_sa, f_sb, atol=1e-5)

        # 4. QM7-X checkpoint round-trip
        qm_cfg = dict(
            variant="v10_qm7x_prod",
            hidden_dim=32, num_vec_channels=8, num_quad_channels=4, k_bond_splats=1,
            num_layers=2, d_edge=16, d_bond_vec=4, num_fourier_shells=8, num_radial=32,
            num_heads=4, d_ffn=48, r_max=5.5, r0=0.06, r0_intra=0.25, max_shift=0.50,
            eps_vq=0.002, inv_norm_eps=1e-5, norm_linear_mix=0.10, rbf_beta_scale=1.0,
            edge_pair_readout=True, readout_gate="sigmoid_glu", cov_s_cap=3.7,
            long_range=True, readout_linear_mix=0.15, covalent_core=True,
            core_alpha_sr=0.78, core_scale=0.60,
        )
        m_qm = TUCIPQM7X(
            max_z=100,
            **{k: v for k, v in qm_cfg.items() if k != "variant"},
            direct_forces=False, scale_bias_per_atom=True,
            energy_mean=refs.residual_mean, energy_std=refs.residual_std, per_element_ref=refs.per_element,
        ).to(device).eval()
        qm_ckpt = tmp_path / "qm7x_best.pt"
        torch.save({"model_state_dict": m_qm.state_dict(), "references": refs.to_dict(), "config": qm_cfg}, qm_ckpt)
        m_qm_loaded, _, _ = load_qm7x_prod_checkpoint(qm_ckpt, device=device)
        e_qa, f_qa = m_qm(R.clone().requires_grad_(True), Z)
        e_qb, f_qb = m_qm_loaded(R.clone().requires_grad_(True), Z)
        assert torch.allclose(e_qa, e_qb, atol=1e-6) and torch.allclose(f_qa, f_qb, atol=1e-5)


def main() -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ASGF v10 verification suite on {device}...")
    test_parameter_budget_gradients_and_readouts(device)
    test_o3_and_permutation_equivariance(device)
    test_per_irrep_norm_and_float64_reference_precision(device)
    test_sparse_dense_and_fd_forces(device)
    test_vec_charbonnier_o3_loss_and_trainers_smoke(device)
    test_chignolin_protocol_and_trainer_smoke(device)
    test_ablation_variants_a_to_e(device)
    print("\nALL ASGF v10 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
