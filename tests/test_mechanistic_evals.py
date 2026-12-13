#!/usr/bin/env python3
"""
Verification suite for TUCIP mechanistic evaluations:
  1. Kabsch body-frame dipole alignment exact SO(3) + translation invariance (< 1e-12).
  2. QM7-X latent dipole & backbone channel O(3) (det=+-1) + origin-shift invariance.
  3. Exact pairwise-additive three-body cancellation (Delta E_3B = 0) on trimer partitions.
  4. Symplectic O(dt^2) Velocity Verlet energy conservation scaling on TUCIP conservative forces.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "experiments" / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from nve_md import run_velocity_verlet_nve  # noqa: E402
from qm7x_dipole_probe import extract_dipole_channel_features, kabsch_rotation_to_ref  # noqa: E402
from spice_3b69_s66a8 import parse_3b69_dataset  # noqa: E402
from tucip.common import SharedForceReferences  # noqa: E402
from tucip.data.qm7x import TUCIPQM7X  # noqa: E402
from tucip.model import TUCIP  # noqa: E402


def random_orthogonal(rng: np.random.Generator, det: int = 1) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    if det == -1:
        Q[:, 0] = -Q[:, 0]
    assert abs(np.linalg.det(Q) - det) < 1e-12
    return Q


def test_kabsch_body_frame_dipole_invariance() -> None:
    rng = np.random.default_rng(456)
    R_ref = rng.normal(size=(12, 3)) * 2.0
    R_dist = R_ref + rng.normal(size=(12, 3)) * 0.15
    d_ref = rng.normal(size=3)
    d_dist = rng.normal(size=3)

    Q_base = kabsch_rotation_to_ref(R_dist, R_ref)
    delta_base = (Q_base @ d_dist) - d_ref

    for _ in range(20):
        Q_rand = random_orthogonal(rng, det=+1)
        t_rand = rng.normal(size=(1, 3)) * 50.0
        R_dist_rot = R_dist @ Q_rand.T + t_rand
        d_dist_rot = Q_rand @ d_dist
        Q_est = kabsch_rotation_to_ref(R_dist_rot, R_ref)
        delta_rot = (Q_est @ d_dist_rot) - d_ref
        assert np.max(np.abs(delta_rot - delta_base)) < 1e-12


def test_qm7x_latent_dipole_o3_equivariance(device: torch.device) -> None:
    rng = np.random.default_rng(789)
    torch.manual_seed(789)
    refs = SharedForceReferences(
        per_element={1: -13.6, 6: -1028.0, 7: -1484.0, 8: -2042.0, 16: -10830.0, 17: -12510.0},
        residual_mean=0.0,
        residual_std=1.25,
    )
    model = TUCIPQM7X(
        max_z=32,
        hidden_dim=48,
        num_layers=2,
        d_edge=24,
        d_bond_vec=8,
        d_edge_vec=8,
        d_edge_quad=8,
        num_vec_channels=20,
        num_quad_channels=8,
        d_ffn=48,
        eps_vq=0.002,
        inv_norm_eps=1e-5,
        norm_linear_mix=0.10,
        edge_pair_readout=True,
        readout_gate="sigmoid_glu",
        cov_s_cap=3.7,
        direct_forces=False,
        energy_mean=refs.residual_mean,
        energy_std=refs.residual_std,
        per_element_ref=refs.per_element,
    ).to(device).eval()

    # Synthetic 2-molecule batch (CH3Cl + CH2O)
    Z = np.array([6, 17, 1, 1, 1, 6, 8, 1, 1], dtype=np.uint8)
    R = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.78, 0.0, 0.0],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89],
            [-0.36, -0.51, -0.89],
            [0.0, 0.0, 0.0],
            [1.21, 0.0, 0.0],
            [-0.58, 0.94, 0.0],
            [-0.58, -0.94, 0.0],
        ],
        dtype=np.float32,
    )
    ptr = np.array([0, 5, 9], dtype=np.int64)
    idx = np.array([0, 1], dtype=np.int64)

    base = extract_dipole_channel_features(
        model, refs, ptr, Z, R, idx, device=device, batch_graphs=2, verify_origin_invariance=True
    )

    for det in (+1, -1):
        Q = random_orthogonal(rng, det=det)
        t = rng.normal(size=(1, 3)) * 13.0
        R_trans = (R.astype(np.float64) @ Q.T + t).astype(np.float32)
        rot = extract_dipole_channel_features(model, refs, ptr, Z, R_trans, idx, device=device, batch_graphs=2)
        for key in ("p_mobile", "p_nuc", "p_disp", "v_back"):
            expected = np.einsum("ij,njc->nic", Q, base[key])
            err = float(np.max(np.abs(rot[key] - expected)))
            assert err < 5e-5, f"{key} O(3) equivariance failed (det={det}): max_err={err:.3e}"


def test_3b69_pairwise_exact_zero_cancellation() -> None:
    def pairwise_energy(coords: np.ndarray, z: np.ndarray) -> float:
        d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        iu = np.triu_indices(len(z), k=1)
        rij = d[iu]
        qi_qj = (z[iu[0]] - 3.5) * (z[iu[1]] - 3.5)
        return float(np.sum(qi_qj / rij - 10.0 / (rij**6)))

    raw_3b69 = REPO_ROOT / "data" / "3b69"
    if raw_3b69.exists():
        records = parse_3b69_dataset(raw_3b69)
        assert len(records) == 69
    else:
        rng = np.random.default_rng(303)
        mon_base = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, 0.0, 1.1]])
        records = []
        for s_idx in range(5):
            jit = rng.normal(size=(13, 3)) * 0.05
            c = np.concatenate(
                [
                    mon_base,
                    np.vstack([mon_base, [1.1, 1.1, 0.0]]) + np.array([3.5 + 0.2 * s_idx, 0.3, 0.0]),
                    mon_base + np.array([1.6, 3.6 + 0.2 * s_idx, 0.4]),
                ],
                axis=0,
            ) + jit
            z = np.array([6, 1, 1, 8, 6, 7, 1, 1, 1, 8, 1, 1, 6])
            records.append(
                {
                    "coords": c,
                    "z": z,
                    "idxA": np.arange(0, 4),
                    "idxB": np.arange(4, 9),
                    "idxC": np.arange(9, 13),
                }
            )

    max_3b = 0.0
    for r in records:
        c, z = r["coords"], r["z"]
        iA, iB, iC = r["idxA"], r["idxB"], r["idxC"]
        iAB = np.concatenate([iA, iB])
        iAC = np.concatenate([iA, iC])
        iBC = np.concatenate([iB, iC])
        iABC = np.concatenate([iA, iB, iC])
        e3b = (
            pairwise_energy(c[iABC], z[iABC])
            - pairwise_energy(c[iAB], z[iAB])
            - pairwise_energy(c[iAC], z[iAC])
            - pairwise_energy(c[iBC], z[iBC])
            + pairwise_energy(c[iA], z[iA])
            + pairwise_energy(c[iB], z[iB])
            + pairwise_energy(c[iC], z[iC])
        )
        max_3b = max(max_3b, abs(e3b))
    assert max_3b < 1e-12, f"Pairwise 3-body cancellation failed: {max_3b:.3e}"


def test_velocity_verlet_symplectic_order(device: torch.device) -> None:
    torch.manual_seed(11)
    model = TUCIP(
        hidden_dim=32,
        num_vec_channels=8,
        num_quad_channels=4,
        d_edge=16,
        d_bond_vec=4,
        d_edge_vec=8,
        d_edge_quad=8,
        num_layers=2,
        d_ffn=48,
        energy_mean=0.0,
        energy_std=0.25,
        per_element_ref={1: -13.6, 6: -1028.0, 8: -2042.0},
        direct_forces=False,
    ).to(device).eval()

    # Compact water-dimer geometry
    r0 = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [2.90, 0.15, 0.10],
            [3.50, 0.90, 0.15],
            [3.40, -0.65, -0.20],
        ],
        dtype=np.float64,
    )
    z_arr = np.array([8, 1, 1, 8, 1, 1], dtype=np.int64)

    r_dt05 = run_velocity_verlet_nve(model, r0, z_arr, device=device, n_steps=40, dt_fs=0.50, temp_k=300.0)
    r_dt025 = run_velocity_verlet_nve(model, r0, z_arr, device=device, n_steps=80, dt_fs=0.25, temp_k=300.0)
    assert r_dt05["nonfinite_steps"] == 0 and r_dt025["nonfinite_steps"] == 0
    ratio = r_dt05["total_energy_std_mev_per_atom"] / max(r_dt025["total_energy_std_mev_per_atom"], 1e-12)
    assert ratio > 2.8, f"Expected O(dt^2) ~4x total-energy fluctuation reduction when halving dt, got {ratio:.2f}x"


def test_incomplete_dynamics_metrics():
    from nvt_ac_ala3 import histogram_errors, run_batched_baoab_nvt

    class InterruptedModel:
        per_element_ref = torch.zeros(10)
        energy_std = torch.tensor(1.0)
        energy_mean = torch.tensor(0.0)
        calls = 0

        def __call__(self, positions, *args, **kwargs):
            self.calls += 1
            energy = 0.0 if self.calls <= 2 else float("nan")
            return torch.tensor([energy]), torch.zeros_like(positions)

    r = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    run = run_velocity_verlet_nve(InterruptedModel(), r, np.array([8, 1, 1]), torch.device("cpu"), 10)
    assert run["nonfinite_steps"] == 1 and run["failed_step"] == 2
    assert run["n_steps"] == 1 and run["requested_steps"] == 10
    assert run["energy_drift_slope_mev_per_atom_ps"] is None

    rows = {"hr_per_replica": [[1., 0.], [0., 0.]], "equilibrated_hist_frames": [1, 0]}
    scores = histogram_errors(rows, np.array([1., 0.]), 1.0)
    assert scores["hr_mae_per_replica"] == [0., None]
    assert scores["hr_mae_mean"] is None and scores["hr_mae_pooled"] is None

    class FailingForce(InterruptedModel):
        def __call__(self, positions, *args, **kwargs):
            self.calls += 1
            forces = torch.zeros_like(positions)
            if self.calls == 3:
                forces[0, 0, 0] = float("nan")
            return torch.zeros(len(positions)), forces

    short = run_batched_baoab_nvt(
        FailingForce(), np.stack([r, r]), np.array([8, 1, 1]),
        np.array([0]), np.array([1]), np.array([1.0]), np.linspace(0, 4, 41),
        torch.device("cpu"), n_steps=2, dt_fs=0.001, sample_stride=20, equil_steps=0,
    )
    assert short["stable_count"] == 1
    assert short["equilibrated_hist_frames"] == [0, 0]
