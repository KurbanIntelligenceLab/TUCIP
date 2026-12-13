"""
tucip.model: Tunable Unbound Clouds for Interatomic Potentials (TUCIP).

Exact O(3)-equivariant conservative interatomic potential pairing each atom with
an anchored anisotropic 3D Gaussian nuclear cloud and k >= 0 mobile valence clouds.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .kernels import (
    _HAS_TRITON,
    SplatGraphCSR,
    _AlgebraicMsgHeadAttnSingleBwd,
    _CovalentCoreEdgeSingleBwd,
    _DsqOnlyRBFSingleBwd,
    _EdgeKinematicsRBFSingleBwd,
    _EdgeSPDOverlapSingleBwd,
    _FlashLRSingleBwd,
    _FusedGeom34BodySingleBwd,
    _FusedGraphonAttnSingleBwd,
    _FusedHTRBUpdateSingleBwd,
    _FusedIntraCouplingSingleBwd,
    _FusedIntraInvariantsSingleBwd,
    _HeadAttnScale,
    _L1FiveBasisScatterSingleBwd,
    _L2FourBasisScatterSingleBwd,
    _LayerInvariantsSingleBwd,
    _PerIrrepRMSNormSingleBwd,
    _SPDCovSingleBwd,
    _chunk_swiglu_eval,
    _jit_attn_num_and_anchor,
    _jit_fourier_and_3body,
    _jit_intra_splat_invariants,
    _jit_spd_covariance,
    _linear_fast,
    _radial_tanh,
    _seq_silu_mlp,
    batch_3x3_inv_and_det,
    build_splat_csr,
    c3_cutoff_envelope,
    csr_edge_sum_mul,
    csr_gather_dst,
    csr_gather_src,
    csr_mul_index_add,
    csr_node_edge_sum_mul,
    csr_node_mul_index_add,
    csr_scatter_src,
    fast_cat,
    fused_block4_rms_norm,
    fused_chiral_s_even,
    fused_csr_outer3x3,
    fused_edge_node_swiglu,
    fused_geom_scalars,
    fused_hybrid_rbf_forward,
    fused_o3_rms_norm,
    fused_spd3x3_solve_logdet_tr,
    fused_swiglu,
    is_single_bwd_eval,
    safe_sinc,
    set_single_bwd_eval,
    soft_erf_over_r,
    spatial_hash_splat_csr,
    sum_mul,
    sym_traceless,
)


class BiasFreeRMSNorm(nn.Module):
    """Bias-free RMSNorm preserving exact 0 -> 0 mapping on masked/cutoff-zeroed features."""

    def __init__(self, dim: int, eps: float = 1e-6, linear_mix: float = 0.0):
        super().__init__()
        self.eps = eps
        self.linear_mix = float(linear_mix)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return fused_o3_rms_norm(x, self.gamma, self.eps, self.linear_mix)
        orig_shape = x.shape
        y = fused_o3_rms_norm(x.reshape(-1, orig_shape[-1]), self.gamma, self.eps, self.linear_mix)
        return y.view(orig_shape)


class HybridExpSincRBF(nn.Module):
    """Trainable 32-basis singularity-free C^inf radial expansion (PhysNet exp-Gaussian + Sinc)."""

    def __init__(self, num_radial: int = 32, r_max: float = 5.5, r0: float = 0.06):
        super().__init__()
        assert num_radial >= 4 and num_radial % 2 == 0
        self.num_radial = num_radial
        self.n_exp = num_radial // 2
        self.n_sinc = num_radial - self.n_exp
        self.r_max = r_max
        self.r0 = r0
        self.d_eff_max = math.sqrt(r_max * r_max + r0 * r0) - r0

        alpha_init = 0.85
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_init - 0.15)), dtype=torch.float32))
        xi_min = math.exp(-alpha_init * self.d_eff_max)
        centers_init = torch.linspace(xi_min, 1.0, self.n_exp, dtype=torch.float32)
        self.exp_centers = nn.Parameter(centers_init)

        delta_xi = (1.0 - xi_min) / max(self.n_exp - 1, 1)
        beta_init = 0.5 / (delta_xi * delta_xi)
        raw_beta = math.log(math.expm1(max(beta_init, 1.0))) if beta_init < 20.0 else beta_init
        self.raw_exp_betas = nn.Parameter(torch.full((self.n_exp,), raw_beta, dtype=torch.float32))

        freqs_init = torch.arange(1, self.n_sinc + 1, dtype=torch.float32)
        raw_freqs = torch.log(torch.expm1(freqs_init.clamp(max=15.0)))
        raw_freqs = torch.where(freqs_init >= 15.0, freqs_init, raw_freqs)
        self.raw_sinc_freqs = nn.Parameter(raw_freqs)

    def train(self, mode: bool = True):
        object.__setattr__(self, "_eval_cache", None)
        return super().train(mode)

    def forward(self, d_sq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if d_sq.ndim == 1 and self.n_exp == self.n_sinc:
            return fused_hybrid_rbf_forward(self, d_sq)
        dt = d_sq.dtype
        d_eff = torch.sqrt(d_sq + self.r0 * self.r0) - self.r0
        x = d_eff * (1.0 / self.d_eff_max)
        env = c3_cutoff_envelope(x)
        alpha = F.softplus(self.raw_alpha.to(dtype=dt)) + 0.15
        xi = torch.exp((-alpha) * d_eff).unsqueeze(-1)
        betas = F.softplus(self.raw_exp_betas.to(dtype=dt)) + 0.5
        centers = self.exp_centers.to(dtype=dt)
        exp_rbf = torch.exp((-betas) * (xi - centers) ** 2)
        freqs = F.softplus(self.raw_sinc_freqs.to(dtype=dt)) + 0.25
        sinc_rbf = safe_sinc(x.unsqueeze(-1) * freqs)
        return fast_cat([exp_rbf, sinc_rbf]) * env.unsqueeze(-1), env


CORDERO_R_COV: dict[int, float] = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.20,
    53: 1.39,
}


class EquivariantVecRMSNorm(nn.Module):
    """
    Zero-preserving O(3)-equivariant RMS normalization on polar 1- vector streams (..., 3, C).
    Uses eps=1e-4 so isolated/cutoff-zeroed vectors map 0 -> 0 smoothly through double backward.
    """

    def __init__(self, num_channels: int, eps: float = 1e-4, linear_mix: float = 0.0):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.linear_mix = float(linear_mix)
        self.gamma = nn.Parameter(torch.ones(num_channels))

    def forward(self, V: torch.Tensor) -> torch.Tensor:
        if V.ndim == 3:
            return fused_o3_rms_norm(V, self.gamma, self.eps, self.linear_mix)
        orig_shape = V.shape
        return fused_o3_rms_norm(V.reshape(-1, orig_shape[-2], orig_shape[-1]), self.gamma, self.eps, self.linear_mix).view(orig_shape)


class PerIrrepO3RMSNorm(nn.Module):
    """
    Independent per-irrep-block O(3)-equivariant RMS normalization across scalar h (0+),
    polar dipole V (1-), and symmetric traceless quadrupole Q (2+) streams.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_vec_channels: int,
        num_quad_channels: int,
        eps_s: float = 1e-6,
        eps_vq: float = 1e-4,
        linear_mix: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_vec = num_vec_channels
        self.num_quad = num_quad_channels
        self.eps_s = eps_s
        self.eps_vq = eps_vq
        self.linear_mix = float(linear_mix)
        self.gamma_s = nn.Parameter(torch.ones(hidden_dim))
        self.gamma_v = nn.Parameter(torch.ones(num_vec_channels))
        self.gamma_q = nn.Parameter(torch.ones(num_quad_channels))

    def forward(
        self, h: torch.Tensor, V: torch.Tensor, Q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            is_single_bwd_eval()
            and _HAS_TRITON
            and h.is_cuda
            and h.dtype == torch.float32
            and h.ndim == 2
            and V.ndim == 3
            and Q.ndim == 4
            and max(h.size(1), 3 * V.size(2), 9 * Q.size(3)) <= 1024
        ):
            return _PerIrrepRMSNormSingleBwd.apply(
                h, V, Q, self.gamma_s, self.gamma_v, self.gamma_q, self.eps_s, self.eps_vq, self.linear_mix
            )
        return (
            fused_o3_rms_norm(h, self.gamma_s, self.eps_s, self.linear_mix),
            fused_o3_rms_norm(V, self.gamma_v, self.eps_vq, self.linear_mix),
            fused_o3_rms_norm(Q, self.gamma_q, self.eps_vq, self.linear_mix),
        )


class BlockInvariantRMSNorm(nn.Module):
    """
    Blockwise scale-preserving RMSNorm over heterogeneous per-layer O(3) 0+ invariants
    [h (d_s), geom_3 (tr_Sigma, log_det_Sigma, disp_sq), v_norms (d_v), q_norms (d_q)].
    """

    def __init__(self, d_s: int, d_v: int, d_q: int, linear_mix: float = 0.15):
        super().__init__()
        self.d_s = d_s
        self.d_v = d_v
        self.d_q = d_q
        self.norm_s = BiasFreeRMSNorm(d_s, eps=1e-6, linear_mix=linear_mix)
        self.norm_g = BiasFreeRMSNorm(3, eps=1e-4, linear_mix=max(linear_mix, 0.25))
        self.norm_v = BiasFreeRMSNorm(d_v, eps=1e-4, linear_mix=linear_mix)
        self.norm_q = BiasFreeRMSNorm(d_q, eps=1e-4, linear_mix=linear_mix)

    def forward(self, inv: torch.Tensor) -> torch.Tensor:
        if inv.ndim == 2:
            return fused_block4_rms_norm(self, inv)
        orig_shape = inv.shape
        return fused_block4_rms_norm(self, inv.reshape(-1, orig_shape[-1])).view(orig_shape)


def _build_head_col_idx(d_s: int, Ev: int, Eq: int, Db: int, H: int, device: torch.device) -> torch.Tensor:
    h_idx = torch.arange(H, device=device)
    parts = [
        h_idx.repeat_interleave(d_s // H),
        h_idx.repeat_interleave(Ev // H).repeat(4),
        h_idx.repeat_interleave(Db // H),
        h_idx.repeat_interleave(Eq // H).repeat(3),
        h_idx.repeat_interleave(Db // H),
    ]
    return torch.cat(parts, dim=0)


class EquivariantSplatCloudInitV10(nn.Module):
    """
    Stage 1 (v10): Initializes M = N * (1 + k_bond) anisotropic 3D Gaussian splats per molecule
    (anchored nuclear core + movable polarizable valence splat) with role-specific (0+, 1-, 2+)
    multipole states and SPD covariance matrices.
    """

    def __init__(
        self,
        hidden_dim: int = 196,
        num_vec_channels: int = 72,
        num_quad_channels: int = 32,
        d_edge_vec: int = 24,
        k_bond_splats: int = 1,
        num_radial: int = 32,
        r_max: float = 5.5,
        r0: float = 0.06,
        s_min: float = 0.20,
        max_shift: float = 0.50,
        anisotropic: bool = True,
        max_z: int = 100,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_vec = num_vec_channels
        self.num_quad = num_quad_channels
        self.d_ev = d_edge_vec
        self.k_bond = k_bond_splats
        self.n_roles = 1 + k_bond_splats
        self.r_max = r_max
        self.r0 = r0
        self.s_min = s_min
        self.max_shift = max_shift
        self.anisotropic = bool(anisotropic)

        self.z_emb = nn.Embedding(max_z, hidden_dim)
        self.role_emb = nn.Embedding(self.n_roles, hidden_dim)
        self.rbf = HybridExpSincRBF(num_radial=num_radial, r_max=r_max, r0=r0)

        out_pair = hidden_dim + self.n_roles * num_vec_channels + self.n_roles * num_quad_channels + k_bond_splats
        self.pair_filter = nn.Sequential(
            nn.Linear(2 * hidden_dim + num_radial, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_pair),
        )
        self.nbr_proj = nn.Linear(hidden_dim, hidden_dim)

        dh = hidden_dim // 2
        cov_out_dim = (1 + d_edge_vec + num_quad_channels) if self.anisotropic else 1
        self.cov_mlp = nn.Sequential(
            nn.Linear(hidden_dim, dh),
            nn.SiLU(),
            nn.Linear(dh, cov_out_dim),
        )
        self.cov_v_proj = nn.Linear(num_vec_channels, d_edge_vec, bias=False) if self.anisotropic else None
        self.register_buffer("eye3", torch.eye(3))

    def _squash_bond_offsets(self, raw_offsets: torch.Tensor) -> torch.Tensor:
        return self.max_shift * _radial_tanh(raw_offsets)

    def train(self, mode: bool = True):
        object.__setattr__(self, "_lut_cache", None)
        object.__setattr__(self, "_last_atom_graph", None)
        return super().train(mode)

    def _eval_tables(self, dev: torch.device, dt: torch.dtype):
        zw_p = self.z_emb.weight
        nw_p = self.nbr_proj.weight
        nb_p = self.nbr_proj.bias
        rw_p = self.role_emb.weight
        key = (
            dev, dt,
            zw_p.data_ptr(), zw_p._version,
            nw_p.data_ptr(), nw_p._version,
            nb_p.data_ptr(), nb_p._version,
            rw_p.data_ptr(), rw_p._version,
        )
        cached = getattr(self, "_lut_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        with torch.no_grad():
            zw = zw_p.detach().to(device=dev, dtype=dt).contiguous()
            nw = F.linear(zw, nw_p.detach().to(device=dev, dtype=dt), nb_p.detach().to(device=dev, dtype=dt)).contiguous()
            rv = rw_p.detach().to(device=dev, dtype=dt).unsqueeze(0).contiguous()
            val = (zw, nw, rv)
        object.__setattr__(self, "_lut_cache", (key, val))
        return val

    def _topo_buffers(self, B: int, N: int, dev: torch.device, dt: torch.dtype):
        key = (B, N, self.n_roles, dev, dt)
        cached = getattr(self, "_topo_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        with torch.no_grad():
            not_self = (~torch.eye(N, device=dev, dtype=torch.bool).unsqueeze(0)) if N <= 384 else None
            atom_bid = torch.arange(B, device=dev, dtype=torch.int32).repeat_interleave(N) if N > 384 else None
            movable_mask = torch.ones(B * N, self.n_roles, device=dev, dtype=dt)
            movable_mask[:, 0] = 0.0
            movable_mask = movable_mask.reshape(-1).contiguous()
            batch_id = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(N * self.n_roles).contiguous()
            val = (not_self, atom_bid, movable_mask, batch_id)
        object.__setattr__(self, "_topo_cache", (key, val))
        return val

    def build_spd_covariance(
        self, h: torch.Tensor, V: torch.Tensor, Q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = _seq_silu_mlp(self.cov_mlp, h)
        if not self.anisotropic:
            eye = self.eye3.to(dtype=h.dtype).unsqueeze(0)
            s_iso = self.s_min + F.softplus(raw[:, 0])
            L = s_iso.view(-1, 1, 1) * eye
            Sigma = (s_iso * s_iso).view(-1, 1, 1) * eye
            return L, Sigma

        Vc = _linear_fast(V, self.cov_v_proj.weight)
        if (
            is_single_bwd_eval()
            and _HAS_TRITON
            and h.is_cuda
            and h.dtype == torch.float32
            and max(self.d_ev, self.num_quad) <= 64
        ):
            Sig = _SPDCovSingleBwd.apply(
                raw, Vc, Q, self.s_min, self.d_ev, self.num_quad,
                0.50 / self.d_ev, 0.12 / math.sqrt(self.num_quad),
            )
            return Sig, Sig
        return _jit_spd_covariance(
            raw, Vc, Q, self.eye3, self.s_min, self.d_ev, self.num_quad,
            0.50 / self.d_ev, 0.12 / math.sqrt(self.num_quad),
        )

    def forward(
        self, R: torch.Tensor, Z: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        B, N, _ = R.shape
        dev, dt = R.device, R.dtype
        BN = B * N
        not_self, atom_bid, movable_mask, batch_id = self._topo_buffers(B, N, dev, dt)

        if is_single_bwd_eval() or (not torch.is_grad_enabled()):
            zw, nw, role_vec = self._eval_tables(dev, dt)
            Z_flat = Z.reshape(BN)
            ha_flat = zw.index_select(0, Z_flat)
            nbr_flat = nw.index_select(0, Z_flat)
        else:
            ha_flat = self.z_emb(Z).reshape(BN, self.hidden_dim)
            nbr_flat = self.nbr_proj(ha_flat)
            roles = torch.arange(self.n_roles, device=dev)
            role_vec = self.role_emb(roles).to(dtype=dt).unsqueeze(0)

        R_flat = R.reshape(BN, 3)
        if _HAS_TRITON and R.is_cuda and dt == torch.float32 and N > 384 and BN < (1 << 24):
            atom_graph = spatial_hash_splat_csr(R_flat, atom_bid, B, self.r_max)
        else:
            diff = R.unsqueeze(2) - R.unsqueeze(1)
            d_sq = torch.sum(diff * diff, dim=-1)
            ns = not_self if not_self is not None else (~torch.eye(N, device=dev, dtype=torch.bool).unsqueeze(0))
            mask = ns & (d_sq < self.r_max * self.r_max)
            eb, ei, ej = torch.nonzero(mask, as_tuple=True)
            atom_graph = build_splat_csr(eb * N + ei, eb * N + ej, BN)
        if is_single_bwd_eval():
            object.__setattr__(self, "_last_atom_graph", atom_graph)

        ediff = csr_gather_src(R_flat, atom_graph) - csr_gather_dst(R_flat, atom_graph)
        ed_sq = sum_mul(ediff, ediff, dim=-1)
        u_e = ediff * torch.rsqrt(ed_sq + self.r0 * self.r0).unsqueeze(-1)
        if is_single_bwd_eval() and _HAS_TRITON and R.is_cuda and dt == torch.float32 and self.rbf.n_exp == self.rbf.n_sinc:
            rbf_e, env_e = _DsqOnlyRBFSingleBwd.apply(ed_sq, self.rbf)
        else:
            rbf_e, env_e = self.rbf(ed_sq)

        p_in = fast_cat([csr_gather_src(ha_flat, atom_graph), csr_gather_dst(ha_flat, atom_graph), rbf_e])
        p_out = _seq_silu_mlp(self.pair_filter, p_in) * (env_e * 0.25).unsqueeze(-1)

        s_h = self.hidden_dim
        s_v = self.n_roles * self.num_vec
        s_q = self.n_roles * self.num_quad
        if self.k_bond > 0:
            p_h, v_w, q_w, bw = torch.split(p_out, [s_h, s_v, s_q, self.k_bond], dim=-1)
        else:
            p_h, v_w, q_w = torch.split(p_out, [s_h, s_v, s_q], dim=-1)
            bw = None

        dh_atom = csr_node_mul_index_add(nbr_flat, p_h, atom_graph)
        V = (
            csr_mul_index_add(u_e.unsqueeze(-1), v_w.unsqueeze(-2), atom_graph)
            .view(BN, 3, self.n_roles, self.num_vec)
            .transpose(1, 2)
            .reshape(BN * self.n_roles, 3, self.num_vec)
        )
        uu_e = (u_e[:, :, None] * u_e[:, None, :]).view(-1, 9, 1)
        Q_raw = (
            csr_mul_index_add(uu_e, q_w.unsqueeze(-2), atom_graph)
            .view(BN, 9, self.n_roles, self.num_quad)
            .transpose(1, 2)
            .reshape(BN * self.n_roles, 3, 3, self.num_quad)
        )
        Q = sym_traceless(Q_raw)

        if self.k_bond > 0 and self.max_shift > 0.0:
            raw_offsets = csr_mul_index_add(u_e.unsqueeze(-1), bw.unsqueeze(-2), atom_graph).transpose(1, 2)
            bond_offsets = self._squash_bond_offsets(raw_offsets)
            mu = torch.cat([R_flat.unsqueeze(1), R_flat.unsqueeze(1) + bond_offsets], dim=1).reshape(-1, 3)
        elif self.k_bond > 0:
            mu = R_flat.unsqueeze(1).expand(-1, self.n_roles, -1).reshape(-1, 3)
        else:
            mu = R_flat

        h = ((ha_flat + dh_atom).unsqueeze(1) + role_vec).reshape(-1, self.hidden_dim)

        L, Sigma = self.build_spd_covariance(h, V, Q)
        return mu, L, Sigma, h, V, Q, movable_mask, batch_id


class SparseGraphonHTRBlockV10(nn.Module):
    """
    Stage 2 (v10): Untied Pre-PerIrrepO3RMSNorm interaction block featuring:
      - Dual Persistent Edge HTR: refines both scalar edge features w_edge (0+) and persistent
        3D equivariant polar bond vectors B_edge (1-) across all layers (zero outside r_max).
      - Complete signed 3-body cosines (pi_l, pj_l, qi_uu, qj_uu) + 4-body chiral triple products
        + bond-vector frame contractions (B_ij . V_i, B_ij . V_j, B_ij . u_ij).
      - Multi-scale self-anchored 4-head C^3 graphon attention with learnable per-head spatial decay,
        5-basis l=1 messages, and 4-basis l=2 messages.
    """

    def __init__(
        self,
        hidden_dim: int = 196,
        num_vec_channels: int = 72,
        num_quad_channels: int = 32,
        d_edge: int = 64,
        d_bond_vec: int = 16,
        d_edge_vec: int = 24,
        d_edge_quad: int = 16,
        num_radial: int = 32,
        num_fourier_shells: int = 8,
        num_torsion: int = 16,
        num_heads: int = 4,
        r_max: float = 5.5,
        r0: float = 0.06,
        r0_intra: float = 0.25,
        k_bond_splats: int = 1,
        s_min: float = 0.20,
        max_shift: float = 0.50,
        overlap_features: bool = True,
        anisotropic: bool = True,
        d_ffn: int = 201,
        dropout: float = 0.0,
        use_edge_8shell: bool = True,
        use_4body_triple: bool = True,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0
        assert d_edge_vec >= d_edge_quad
        assert d_edge_vec % num_heads == 0
        assert d_edge_quad % num_heads == 0
        assert d_bond_vec % num_heads == 0 and d_bond_vec <= d_edge_quad

        self.dropout = float(dropout)
        self.d_s = hidden_dim
        self.d_v = num_vec_channels
        self.d_q = num_quad_channels
        self.d_edge = d_edge
        self.d_bv = d_bond_vec
        self.d_ev = d_edge_vec
        self.d_eq = d_edge_quad
        self.num_shells = num_fourier_shells
        self.num_torsion = num_torsion
        self.num_heads = num_heads
        self.r_max = r_max
        self.r0 = r0
        self.r0_intra = float(r0_intra)
        self.n_roles = 1 + int(k_bond_splats)
        self.s_min = s_min
        self.max_shift = max_shift
        self.overlap_features = bool(overlap_features)
        self.use_edge_8shell = bool(use_edge_8shell)
        self.use_4body_triple = bool(use_4body_triple)
        self.anisotropic = bool(anisotropic)

        self.norm1 = PerIrrepO3RMSNorm(hidden_dim, num_vec_channels, num_quad_channels)
        self.edge_norm = BiasFreeRMSNorm(d_edge)
        self.bond_vec_norm = EquivariantVecRMSNorm(d_bond_vec)
        self.rbf = HybridExpSincRBF(num_radial=num_radial, r_max=r_max, r0=r0)

        init_tau = torch.logspace(math.log10(0.35), math.log10(5.5), num_fourier_shells)
        self.log_tau_shells = nn.Parameter(torch.log(init_tau), requires_grad=self.use_edge_8shell)

        init_decay = torch.linspace(1.2, 0.05, num_heads)
        self.raw_head_decay = nn.Parameter(torch.log(torch.expm1(init_decay)))

        self.v_edge_all = nn.Linear(
            num_vec_channels,
            4 * num_torsion + 2 * d_bond_vec + num_fourier_shells + d_edge_vec,
            bias=False,
        )
        self.q_edge_all = nn.Linear(num_quad_channels, 2 * d_edge_quad + num_fourier_shells, bias=False)

        overlap_dim = 6 if self.overlap_features else 0
        shell_dim = (3 * num_fourier_shells) if self.use_edge_8shell else 0
        triple_dim = num_torsion if self.use_4body_triple else 0
        e_geom_dim = (
            overlap_dim
            + num_radial
            + shell_dim
            + 3 * num_torsion
            + triple_dim
            + 5 * d_edge_quad
            + 4 * d_bond_vec
        )
        edge_cat_dim = d_edge + e_geom_dim

        self.htr_edge_gv = nn.Linear(edge_cat_dim, 2 * d_edge)
        self.htr_node_gv = nn.Linear(hidden_dim, 4 * d_edge, bias=False)
        self.htr_out = nn.Linear(d_edge, d_edge)
        nn.init.normal_(self.htr_out.weight, std=0.02)
        nn.init.zeros_(self.htr_out.bias)

        self.htr_b_gate = nn.Linear(edge_cat_dim, 4 * d_bond_vec)
        self.htr_b_out = nn.Linear(4 * d_bond_vec, d_bond_vec, bias=False)
        nn.init.normal_(self.htr_b_out.weight, std=0.02)

        self.node_qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.attn_edge_proj = nn.Linear(edge_cat_dim, num_heads)
        self.attn_self_bias = nn.Linear(hidden_dim, num_heads)
        nn.init.zeros_(self.attn_edge_proj.bias)
        nn.init.zeros_(self.attn_self_bias.bias)

        self.edge_gv = nn.Linear(edge_cat_dim, 2 * hidden_dim)
        msg_out_dim = hidden_dim + (4 * d_edge_vec + d_bond_vec) + (3 * d_edge_quad + d_bond_vec)
        self.msg_head = nn.Linear(hidden_dim, msg_out_dim)
        nn.init.normal_(self.msg_head.weight, std=0.02)
        nn.init.zeros_(self.msg_head.bias)

        self.v_msg_out = nn.Linear(4 * d_edge_vec + d_bond_vec, num_vec_channels, bias=False)
        self.q_msg_out = nn.Linear(3 * d_edge_quad + d_bond_vec, num_quad_channels, bias=False)

        self.norm2 = PerIrrepO3RMSNorm(hidden_dim, num_vec_channels, num_quad_channels)
        tp_v_cov_dim = d_edge_vec if self.anisotropic else 0
        self.tp_v_all = nn.Linear(
            num_vec_channels, 2 * num_vec_channels + 3 * num_quad_channels + tp_v_cov_dim + 1, bias=False
        )
        self.tp_q_all = nn.Linear(num_quad_channels, 2 * num_quad_channels, bias=False)

        in_ffn = hidden_dim + 2 * num_vec_channels + 2 * num_quad_channels
        self.ffn_gv = nn.Linear(in_ffn, 2 * d_ffn)
        self.ffn_out = nn.Linear(d_ffn, hidden_dim + num_vec_channels + num_quad_channels)
        nn.init.normal_(self.ffn_out.weight, std=0.02)
        nn.init.zeros_(self.ffn_out.bias)

        self.tp_v_out = nn.Linear(num_vec_channels + num_quad_channels, num_vec_channels, bias=False)
        self.tp_q_out = nn.Linear(2 * num_quad_channels, num_quad_channels, bias=False)

        dh = hidden_dim // 2
        cov_out_dim = (1 + d_edge_vec + num_quad_channels) if self.anisotropic else 1
        self.cov_mlp = nn.Sequential(
            nn.Linear(hidden_dim, dh),
            nn.SiLU(),
            nn.Linear(dh, cov_out_dim),
        )
        self.register_buffer("eye3", torch.eye(3))

    def _squash_attn_logits(self, raw_logits: torch.Tensor, d_eff_edge: torch.Tensor, head_decay: torch.Tensor) -> torch.Tensor:
        return 8.0 * torch.tanh(raw_logits * 0.125) - d_eff_edge.unsqueeze(-1) * head_decay

    def _compute_self_anchor(self, self_bias_raw: torch.Tensor) -> torch.Tensor:
        return torch.exp(4.0 * torch.tanh(self_bias_raw * 0.25))

    def _squash_shift(self, raw_shift: torch.Tensor) -> torch.Tensor:
        return self.max_shift * _radial_tanh(raw_shift)

    def train(self, mode: bool = True):
        object.__setattr__(self, "_blk_eval_cache", None)
        return super().train(mode)

    def _eval_caches(self, dev: torch.device):
        tracked = (
            self.log_tau_shells,
            self.raw_head_decay,
            self.htr_b_out.weight,
            self.msg_head.weight,
            self.msg_head.bias,
            self.htr_node_gv.weight,
            self.node_qkv.weight,
            self.attn_self_bias.weight,
            self.htr_edge_gv.weight,
            self.htr_edge_gv.bias,
            self.htr_b_gate.weight,
            self.htr_b_gate.bias,
            self.attn_edge_proj.weight,
            self.attn_edge_proj.bias,
            self.edge_gv.weight,
            self.edge_gv.bias,
        )
        key = (dev,) + tuple((p.data_ptr(), p._version) for p in tracked)
        cached = getattr(self, "_blk_eval_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        with torch.no_grad():
            de = self.d_edge
            tau_sq = torch.exp(2.0 * self.log_tau_shells.detach().float()).contiguous()
            head_decay = F.softplus(self.raw_head_decay.detach().float()).contiguous()
            W_hn = torch.cat(
                [self.htr_node_gv.weight.detach(), self.node_qkv.weight.detach(), self.attn_self_bias.weight.detach()],
                dim=0,
            ).contiguous()
            W_hn_t = W_hn.t().contiguous()
            W_geom = torch.cat(
                [
                    self.htr_edge_gv.weight.detach()[:, de:],
                    self.htr_b_gate.weight.detach()[:, de:],
                    self.attn_edge_proj.weight.detach()[:, de:],
                    self.edge_gv.weight.detach()[:, de:],
                ],
                dim=0,
            ).contiguous()
            W_geom_t = W_geom.t().contiguous()
            b_geom = torch.cat(
                [
                    self.htr_edge_gv.bias.detach(),
                    self.htr_b_gate.bias.detach(),
                    self.attn_edge_proj.bias.detach(),
                    self.edge_gv.bias.detach(),
                ],
                dim=0,
            ).contiguous()
            W_wnext = torch.cat(
                [
                    self.htr_b_gate.weight.detach()[:, :de],
                    self.attn_edge_proj.weight.detach()[:, :de],
                    self.edge_gv.weight.detach()[:, :de],
                ],
                dim=0,
            ).contiguous()
            W_wnext_t = W_wnext.t().contiguous()
            W_heg_w = self.htr_edge_gv.weight.detach()[:, :de].contiguous()
            W_heg_wt = W_heg_w.t().contiguous()
            W_b_out_c = self.htr_b_out.weight.detach().contiguous()
            Wt_b_out_c = W_b_out_c.t().contiguous()
            hcol = _build_head_col_idx(self.d_s, self.d_ev, self.d_eq, self.d_bv, self.num_heads, dev)
            wt_msg_c = self.msg_head.weight.detach().t().contiguous()
            b_msg_c = self.msg_head.bias.detach().contiguous()
            col_perm = torch.argsort(hcol, stable=True).to(torch.int32).contiguous()
            w_perm = self.msg_head.weight.detach().index_select(0, col_perm.long()).contiguous()
            b_perm = b_msg_c.index_select(0, col_perm.long()).contiguous()
            val = (
                tau_sq, head_decay, W_hn, W_hn_t, W_geom, W_geom_t, b_geom,
                W_wnext, W_wnext_t, W_heg_w, W_heg_wt, W_b_out_c, Wt_b_out_c,
                wt_msg_c, b_msg_c, col_perm, w_perm, b_perm, hcol,
            )
        object.__setattr__(self, "_blk_eval_cache", (key, val))
        object.__setattr__(self, "_head_col_idx", hcol)
        return val

    def update_covariance(
        self, h: torch.Tensor, V_cov: torch.Tensor | None, Q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = _seq_silu_mlp(self.cov_mlp, h)
        if not self.anisotropic:
            eye = self.eye3.to(dtype=h.dtype).unsqueeze(0)
            s_iso = self.s_min + F.softplus(raw[:, 0])
            L = s_iso.view(-1, 1, 1) * eye
            Sigma = (s_iso * s_iso).view(-1, 1, 1) * eye
            return L, Sigma

        assert V_cov is not None
        if (
            is_single_bwd_eval()
            and _HAS_TRITON
            and h.is_cuda
            and h.dtype == torch.float32
            and max(self.d_ev, self.d_q) <= 64
        ):
            Sig = _SPDCovSingleBwd.apply(
                raw, V_cov, Q, self.s_min, self.d_ev, self.d_q,
                0.50 / self.d_ev, 0.12 / math.sqrt(self.d_q),
            )
            return Sig, Sig
        return _jit_spd_covariance(
            raw, V_cov, Q, self.eye3, self.s_min, self.d_ev, self.d_q,
            0.50 / self.d_ev, 0.12 / math.sqrt(self.d_q),
        )

    def forward(
        self,
        mu: torch.Tensor,
        Sigma: torch.Tensor,
        h: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
        w_edge: torch.Tensor,
        B_edge: torch.Tensor,
        mu0: torch.Tensor,
        movable_mask: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        graph: SplatGraphCSR | None = None,
        r0_sq_edge: torch.Tensor | float | None = None,
        r0_edge: torch.Tensor | float | None = None,
        static_edge_geom: tuple[torch.Tensor | None, ...] | None = None,
        pre_act: tuple[torch.Tensor, SplatGraphCSR, torch.Tensor, torch.Tensor] | None = None,
        return_edges: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        M = mu.size(0)
        E_cand = src.numel()
        if graph is None and pre_act is None:
            graph = build_splat_csr(src, dst, M)

        T, S, Ev, Eq, Db = self.num_torsion, self.num_shells, self.d_ev, self.d_eq, self.d_bv
        H = self.num_heads
        dh_head = self.d_s // H
        de = self.d_edge
        fast_eval = (
            is_single_bwd_eval()
            and _HAS_TRITON
            and mu.is_cuda
            and mu.dtype == torch.float32
            and self.node_qkv.weight.dtype == torch.float32
        )
        fast_geom_l2 = (
            fast_eval and T == 16 and S == 8 and Ev == 24 and Eq == 16 and Db == 16 and self.rbf.num_radial == 32
            and self.use_edge_8shell and self.use_4body_triple
        )

        hn, Vn, Qn = self.norm1(h, V, Q)

        # 1. Singularity-free pairwise displacement + exact active-cutoff subgraph compaction
        act_idx: torch.Tensor | None = None
        w_edge_cand = w_edge
        B_edge_cand = B_edge
        if static_edge_geom is not None:
            assert graph is not None
            d_mu, d_sq, d_soft_len, d_eff_edge, u_soft, T2_e, u_nsq_1d = static_edge_geom
            E = E_cand
            Bn = self.bond_vec_norm(B_edge)
            if fast_eval and self.rbf.n_exp == self.rbf.n_sinc:
                rbf_e, env_e = _DsqOnlyRBFSingleBwd.apply(d_sq, self.rbf)
            else:
                rbf_e, env_e = self.rbf(d_sq)
        else:
            if r0_sq_edge is None:
                if self.r0_intra > self.r0 and self.n_roles > 1:
                    same_atom = (src // self.n_roles) == (dst // self.n_roles)
                    r0_edge = torch.where(
                        same_atom,
                        torch.full((E_cand,), self.r0_intra, device=mu.device, dtype=mu.dtype),
                        torch.full((E_cand,), self.r0, device=mu.device, dtype=mu.dtype),
                    )
                    r0_sq_edge = r0_edge * r0_edge
                else:
                    r0_sq_edge = self.r0 * self.r0
                    r0_edge = self.r0

            # Outside r_max, c3_cutoff_envelope(x) == 0 with zero 1st/2nd/3rd derivatives
            r_cut_sq = (self.r_max + 1e-4) * (self.r_max + 1e-4)
            if pre_act is not None:
                act_idx, graph, w_edge, B_edge = pre_act
                if isinstance(r0_edge, torch.Tensor):
                    r0_edge = r0_edge.index_select(0, act_idx)
                    r0_sq_edge = r0_sq_edge.index_select(0, act_idx)
                E = act_idx.numel()
            elif E_cand >= 32768:
                with torch.no_grad():
                    d_cand_ng = mu.index_select(0, src) - mu.index_select(0, dst)
                    d_sq_ng = (d_cand_ng * d_cand_ng).sum(dim=-1)
                    act_idx = torch.nonzero(d_sq_ng < r_cut_sq, as_tuple=False).squeeze(-1)
                    del d_cand_ng, d_sq_ng
                if act_idx.numel() < E_cand:
                    src_act = src.index_select(0, act_idx)
                    dst_act = dst.index_select(0, act_idx)
                    graph = build_splat_csr(src_act, dst_act, M)
                    if isinstance(r0_edge, torch.Tensor):
                        r0_edge = r0_edge.index_select(0, act_idx)
                        r0_sq_edge = r0_sq_edge.index_select(0, act_idx)
                    w_edge = w_edge_cand.index_select(0, act_idx)
                    B_edge = B_edge_cand.index_select(0, act_idx)
                    if not return_edges:
                        w_edge_cand = None
                        B_edge_cand = None
                    E = act_idx.numel()
                else:
                    act_idx = None
                    E = E_cand
            else:
                E = E_cand

            assert graph is not None
            Bn = self.bond_vec_norm(B_edge)
            if fast_eval and self.rbf.n_exp == self.rbf.n_sinc:
                d_mu, d_sq, d_soft_len, d_eff_edge, u_soft, u_nsq_1d, rbf_e, env_e = (
                    _EdgeKinematicsRBFSingleBwd.apply(mu, graph, r0_edge, self.rbf)
                )
                T2_e = None if fast_geom_l2 else sym_traceless(u_soft[:, :, None, None] * u_soft[:, None, :, None])
            else:
                d_mu = csr_gather_src(mu, graph) - csr_gather_dst(mu, graph)
                d_sq = sum_mul(d_mu, d_mu, dim=-1)
                d_soft_len = torch.sqrt(d_sq + r0_sq_edge)
                inv_d_soft = 1.0 / d_soft_len
                d_eff_edge = d_soft_len - r0_edge
                u_soft = d_mu * inv_d_soft.unsqueeze(-1)
                T2_e = sym_traceless(u_soft[:, :, None, None] * u_soft[:, None, :, None])
                u_nsq_1d = sum_mul(u_soft, u_soft, dim=-1)
                rbf_e, env_e = self.rbf(d_sq)

        # 2. Exact 3x3 SPD (or scalar isotropic) covariance overlap & Mahalanobis geometry
        if self.anisotropic:
            if fast_eval:
                prec_d, log_det_S, tr_S_sum, stretch_i, stretch_j, exp_half_mahal, I_ov, cov_in = (
                    _EdgeSPDOverlapSingleBwd.apply(Sigma, d_mu, u_soft, graph, self.overlap_features)
                )
            else:
                Sig_i = csr_gather_src(Sigma, graph)
                Sig_j = csr_gather_dst(Sigma, graph)
                Sigma_sum = Sig_i + Sig_j
                prec_d, log_det_S, tr_S_sum = fused_spd3x3_solve_logdet_tr(Sigma_sum, d_mu)

                Si_u = torch.bmm(Sig_i, u_soft.unsqueeze(-1)).squeeze(-1)
                Sj_u = torch.bmm(Sig_j, u_soft.unsqueeze(-1)).squeeze(-1)
                stretch_i = sum_mul(u_soft, Si_u, dim=-1)
                stretch_j = sum_mul(u_soft, Sj_u, dim=-1)
                if self.overlap_features:
                    mahal = sum_mul(d_mu, prec_d, dim=-1)
                    exp_half_mahal = torch.exp(-0.5 * mahal)
                    I_ov = exp_half_mahal * torch.exp(-0.5 * log_det_S) * ((2.0 * math.pi) ** (-1.5))
                    cov_in = sum_mul(Sig_i.view(E, 9), Sig_j.view(E, 9), dim=-1) * 0.1
        else:
            s2_node = Sigma[:, 0, 0]
            s2_i = csr_gather_src(s2_node, graph)
            s2_j = csr_gather_dst(s2_node, graph)
            s2_sum = s2_i + s2_j
            inv_s2_sum = 1.0 / s2_sum
            prec_d = d_mu * inv_s2_sum.unsqueeze(-1)
            tr_S_sum = 3.0 * s2_sum
            stretch_i = s2_i * u_nsq_1d
            stretch_j = s2_j * u_nsq_1d
            if self.overlap_features:
                log_det_S = 3.0 * torch.log(s2_sum)
                mahal = d_sq * inv_s2_sum
                exp_half_mahal = torch.exp(-0.5 * mahal)
                I_ov = exp_half_mahal * (inv_s2_sum * torch.sqrt(inv_s2_sum)) * ((2.0 * math.pi) ** (-1.5))
                cov_in = (s2_i * s2_j) * 0.3

        # 3 & 4. Multi-scale Gaussian-Fourier shells + 3/4-body & bond-vector contractions
        ve_all = _linear_fast(Vn, self.v_edge_all.weight)
        qe_all = _linear_fast(Qn, self.q_edge_all.weight)
        u_col = u_soft.unsqueeze(-1)

        if fast_eval:
            (
                tau_sq_c, head_decay_c, W_hn, W_hn_t, W_geom, W_geom_t, b_geom,
                W_wnext, W_wnext_t, W_heg_w, W_heg_wt, W_b_out_c, Wt_b_out_c,
                wt_msg_c, b_msg_c, col_perm, w_perm, b_perm, head_col_idx,
            ) = self._eval_caches(mu.device)

        if fast_geom_l2:
            vn_small_node = ve_all[:, :, 104:128]
            ov_iov = I_ov if self.overlap_features else stretch_i
            ov_em = exp_half_mahal if self.overlap_features else stretch_i
            ov_ldet = log_det_S if self.overlap_features else stretch_i
            ov_cov = cov_in if self.overlap_features else stretch_i
            e_geom, qi_u, qj_u = _FusedGeom34BodySingleBwd.apply(
                ve_all, qe_all, Bn, B_edge,
                u_soft, d_sq, d_soft_len, u_nsq_1d,
                ov_iov, ov_em, ov_ldet, stretch_i, stretch_j, ov_cov, tr_S_sum,
                rbf_e, tau_sq_c, graph, self.overlap_features,
            )
            del Bn, rbf_e
        else:
            assert T2_e is not None
            vt_i_node, vt_j_node, vb_i_node, vb_j_node, vd_node, vn_small_node = torch.split(
                ve_all, [2 * T, 2 * T, Db, Db, S, Ev], dim=-1
            )
            vt_i_l, _ = torch.split(vt_i_node, [T, T], dim=-1)
            vt_j_l, _ = torch.split(vt_j_node, [T, T], dim=-1)
            vn_eq_node = torch.split(vn_small_node, [Eq, Ev - Eq], dim=-1)[0] if Ev > Eq else vn_small_node
            qi_node, qj_node, qf_node = torch.split(qe_all, [Eq, Eq, S], dim=-1)

            src_u_nodes = fast_cat([vd_node, vt_i_l, qi_node.reshape(M, 3, 3 * Eq)])
            dst_u_nodes = fast_cat([vd_node, vt_j_l, qj_node.reshape(M, 3, 3 * Eq)])
            src_u_dots = csr_node_edge_sum_mul(src_u_nodes, u_col, graph, True, dim=-2)
            dst_u_dots = csr_node_edge_sum_mul(dst_u_nodes, u_col, graph, False, dim=-2)

            vd_u_i, pi_l, qi_u_flat = torch.split(src_u_dots, [S, T, 3 * Eq], dim=-1)
            vd_u_j, pj_l, qj_u_flat = torch.split(dst_u_dots, [S, T, 3 * Eq], dim=-1)
            qi_u = qi_u_flat.contiguous().view(E, 3, Eq)
            qj_u = qj_u_flat.contiguous().view(E, 3, Eq)

            vv_dots = csr_edge_sum_mul(fast_cat([vd_node, vt_i_l]), fast_cat([vd_node, vt_j_l]), graph, dim=-2)
            vd_dot, vt_dot = torch.split(vv_dots, [S, T], dim=-1)

            qf_i = csr_node_edge_sum_mul(qf_node, T2_e, graph, True, dim=(-3, -2))
            qf_j = csr_node_edge_sum_mul(qf_node, T2_e, graph, False, dim=(-3, -2))

            I_f0, I_f1, I_f2, trans_cos, qi_uu, qj_uu, q_perp_dot, bi_u, b_mag = _jit_fourier_and_3body(
                self.log_tau_shells, stretch_i, stretch_j, tr_S_sum, d_sq, d_soft_len, u_col, u_nsq_1d,
                vd_u_i, vd_u_j, vd_dot, vt_dot, qf_i, qf_j, pi_l, pj_l, qi_u, qj_u, Bn, B_edge,
            )

            s_even = fused_chiral_s_even(vt_i_node, vt_j_node, u_soft, graph)
            qq_cos2phi = csr_edge_sum_mul(qi_node, qj_node, graph, dim=(-3, -2))
            bi_vi = csr_node_edge_sum_mul(vb_i_node, Bn, graph, True, dim=-2)
            if Eq + Db <= 128:
                quv_bivj = csr_node_edge_sum_mul(
                    fast_cat([vn_eq_node, vb_j_node]), fast_cat([qi_u, Bn]), graph, False, dim=-2
                )
                quv_inv, bi_vj = torch.split(quv_bivj, [Eq, Db], dim=-1)
            else:
                quv_inv = csr_node_edge_sum_mul(vn_eq_node, qi_u, graph, False, dim=-2)
                bi_vj = csr_node_edge_sum_mul(vb_j_node, Bn, graph, False, dim=-2)

            overlap_parts = (
                [
                    I_ov.unsqueeze(-1),
                    exp_half_mahal.unsqueeze(-1),
                    (log_det_S * 0.1).unsqueeze(-1),
                    stretch_i.unsqueeze(-1),
                    stretch_j.unsqueeze(-1),
                    cov_in.unsqueeze(-1),
                ]
                if self.overlap_features
                else []
            )
            shell_parts = [I_f0, I_f1, I_f2] if self.use_edge_8shell else []
            triple_parts = [s_even] if self.use_4body_triple else []
            e_geom = fast_cat(
                [
                    *overlap_parts,
                    rbf_e,
                    *shell_parts,
                    pi_l,
                    pj_l,
                    trans_cos,
                    *triple_parts,
                    qi_uu,
                    qj_uu,
                    qq_cos2phi,
                    quv_inv,
                    q_perp_dot,
                    bi_vi,
                    bi_vj,
                    bi_u,
                    b_mag,
                ]
            )
            del overlap_parts, rbf_e, I_f0, I_f1, I_f2, pi_l, pj_l, trans_cos, s_even, qi_uu, qj_uu, qq_cos2phi, quv_inv, q_perp_dot, bi_vi, bi_vj, bi_u, b_mag

        # 5 & 6. Horizontal GEMM Fused Dual Persistent Edge HTR + Multi-Head C^3 Graph Attention
        if fast_eval:
            hn_proj = _linear_fast(hn, W_hn, None, W_hn_t)
            geom_proj = _linear_fast(e_geom, W_geom, b_geom, W_geom_t)
        else:
            W_hn = torch.cat([self.htr_node_gv.weight, self.node_qkv.weight, self.attn_self_bias.weight], dim=0)
            W_geom = torch.cat(
                [
                    self.htr_edge_gv.weight[:, de:],
                    self.htr_b_gate.weight[:, de:],
                    self.attn_edge_proj.weight[:, de:],
                    self.edge_gv.weight[:, de:],
                ],
                dim=0,
            )
            b_geom = torch.cat(
                [self.htr_edge_gv.bias, self.htr_b_gate.bias, self.attn_edge_proj.bias, self.edge_gv.bias], dim=0
            )
            W_wnext = torch.cat(
                [self.htr_b_gate.weight[:, :de], self.attn_edge_proj.weight[:, :de], self.edge_gv.weight[:, :de]], dim=0
            )
            hn_proj = F.linear(hn, W_hn)
            geom_proj = F.linear(e_geom, W_geom, b_geom)
        del e_geom

        htr_n_all, qkv_all, self_bias_lin = torch.split(hn_proj, [4 * de, 3 * self.d_s, H], dim=-1)
        ng_src, ng_dst, nv_src, nv_dst = htr_n_all.chunk(4, dim=-1)
        nq, nk, nv = qkv_all.chunk(3, dim=-1)
        g_htr, g_bgate, g_attn, g_egv = torch.split(geom_proj, [2 * de, 4 * Db, H, 2 * self.d_s], dim=-1)

        w_norm = self.edge_norm(w_edge)
        w_heg = _linear_fast(w_norm, W_heg_w, None, W_heg_wt) if fast_eval else F.linear(w_norm, self.htr_edge_gv.weight[:, :de])
        hg, hv = (g_htr + w_heg).chunk(2, dim=-1)
        del w_norm, w_heg, g_htr
        swi_htr = fused_edge_node_swiglu(hg, hv, ng_src, ng_dst, nv_src, nv_dst, graph)
        del hg, hv
        dw_edge = _linear_fast(swi_htr, self.htr_out.weight, self.htr_out.bias)
        del swi_htr
        if self.dropout > 0.0 and self.training:
            dw_edge = F.dropout(dw_edge, p=self.dropout, training=True)
        dw_scaled = env_e.unsqueeze(-1) * dw_edge
        del dw_edge
        w_edge_next = w_edge + dw_scaled

        w_norm_next = self.edge_norm(w_edge_next)
        wn_proj = _linear_fast(w_norm_next, W_wnext, None, W_wnext_t) if fast_eval else F.linear(w_norm_next, W_wnext)
        del w_norm_next
        wn_bgate, wn_attn, wn_egv = torch.split(wn_proj, [4 * Db, H, 2 * self.d_s], dim=-1)

        if fast_geom_l2:
            dB_scaled, B_edge_next = _FusedHTRBUpdateSingleBwd.apply(
                g_bgate, wn_bgate, env_e, u_soft, ve_all, qi_u, qj_u, B_edge, W_b_out_c, Wt_b_out_c, graph
            )
            del qi_u, g_bgate, wn_bgate
        else:
            gb_scaled = env_e.unsqueeze(-1) * (g_bgate + wn_bgate)
            del g_bgate, wn_bgate
            gb_u, gb_vi, gb_vj, gb_q = gb_scaled.chunk(4, dim=-1)
            qij_sum = qi_u + qj_u
            del qi_u
            qij_db = torch.split(qij_sum, [Db, Eq - Db], dim=-1)[0] if Db < Eq else qij_sum
            b_cat = fast_cat(
                [
                    u_col * gb_u.unsqueeze(-2),
                    csr_gather_src(vb_i_node, graph) * gb_vi.unsqueeze(-2),
                    csr_gather_dst(vb_j_node, graph) * gb_vj.unsqueeze(-2),
                    qij_db * gb_q.unsqueeze(-2),
                ]
            )
            del qij_sum, qij_db, gb_scaled, gb_u, gb_vi, gb_vj, gb_q
            dB_scaled = _linear_fast(b_cat, self.htr_b_out.weight)
            del b_cat
            B_edge_next = B_edge + dB_scaled

        std_attn = (
            type(self)._squash_attn_logits is SparseGraphonHTRBlockV10._squash_attn_logits
            and type(self)._compute_self_anchor is SparseGraphonHTRBlockV10._compute_self_anchor
            and "_squash_attn_logits" not in self.__dict__
            and "_compute_self_anchor" not in self.__dict__
        )
        if std_attn and fast_eval and H <= 16 and (H & (H - 1)) == 0:
            qk_unscaled = csr_edge_sum_mul(nq.view(M, H, dh_head), nk.view(M, H, dh_head), graph, dim=-1)
            attn = _FusedGraphonAttnSingleBwd.apply(
                qk_unscaled, g_attn, wn_attn, d_eff_edge, env_e,
                self_bias_lin, self.attn_self_bias.bias.detach(), head_decay_c, graph, dh_head**-0.5,
            )
            del qk_unscaled, g_attn, wn_attn
        elif std_attn:
            self_bias_raw = self_bias_lin + self.attn_self_bias.bias
            qk = csr_edge_sum_mul(nq.view(M, H, dh_head), nk.view(M, H, dh_head), graph, dim=-1) * (dh_head**-0.5)
            num, self_anchor = _jit_attn_num_and_anchor(
                qk, g_attn, wn_attn, d_eff_edge, self.raw_head_decay, env_e, self_bias_raw
            )
            del qk, g_attn, wn_attn
            denom = self_anchor + csr_scatter_src(num, graph)
            attn = num / csr_gather_src(denom, graph)
            del num, denom, self_anchor
        else:
            self_bias_raw = self_bias_lin + self.attn_self_bias.bias
            qk = csr_edge_sum_mul(nq.view(M, H, dh_head), nk.view(M, H, dh_head), graph, dim=-1) * (dh_head**-0.5)
            head_decay = F.softplus(self.raw_head_decay.to(dtype=qk.dtype)).unsqueeze(0)
            logits = self._squash_attn_logits(qk + g_attn + wn_attn, d_eff_edge, head_decay)
            num = env_e.unsqueeze(-1) * torch.exp(logits)
            self_anchor = self._compute_self_anchor(self_bias_raw)
            del qk, g_attn, wn_attn, logits
            denom = self_anchor + csr_scatter_src(num, graph)
            attn = num / csr_gather_src(denom, graph)
            del num, denom, self_anchor

        eg_ev = g_egv + wn_egv
        del geom_proj, wn_proj, g_egv, wn_egv
        eg, ev = eg_ev.chunk(2, dim=-1)
        eg_d, ev_d = eg.detach(), ev.detach()
        swi_msg = fused_edge_node_swiglu(eg, ev, nq, nk, None, nv, graph)
        del eg, ev, eg_ev

        fv_dim = 4 * Ev + Db
        fq_dim = 3 * Eq + Db
        if not fast_eval:
            head_col_idx = getattr(self, "_head_col_idx", None)
            if head_col_idx is None or head_col_idx.device != mu.device or head_col_idx.numel() != (self.d_s + fv_dim + fq_dim):
                head_col_idx = _build_head_col_idx(self.d_s, Ev, Eq, Db, H, mu.device)
                object.__setattr__(self, "_head_col_idx", head_col_idx)

        if self.dropout > 0.0 and self.training:
            raw_filt = self.msg_head(swi_msg)
            del swi_msg, eg_d, ev_d
            attn_cols = attn.index_select(1, head_col_idx)
            fs_raw, fv_fq_raw = torch.split(raw_filt, [self.d_s, fv_dim + fq_dim], dim=-1)
            attn_s, attn_vq = torch.split(attn_cols, [self.d_s, fv_dim + fq_dim], dim=-1)
            fs = F.dropout(fs_raw * attn_s, p=self.dropout, training=True)
            agg_s = csr_scatter_src(fs, graph)
            fv_scaled, fq_scaled = torch.split(fv_fq_raw * attn_vq, [fv_dim, fq_dim], dim=-1)
        elif (
            fast_eval
            and H == 4
            and self.d_s % H == 0
            and fv_dim % H == 0
            and fq_dim % H == 0
            and (self.d_s + fv_dim + fq_dim) <= 1024
        ):
            fs, fv_scaled, fq_scaled = _AlgebraicMsgHeadAttnSingleBwd.apply(
                swi_msg, attn, wt_msg_c, b_msg_c, head_col_idx, w_perm, b_perm, col_perm,
                eg_d, ev_d, nq.detach(), nk.detach(), nv.detach(), graph,
                self.d_s, fv_dim, fq_dim,
            )
            del swi_msg, attn, eg_d, ev_d
            agg_s = csr_scatter_src(fs, graph)
            del fs
        else:
            del eg_d, ev_d
            raw_filt = _linear_fast(swi_msg, self.msg_head.weight, self.msg_head.bias)
            del swi_msg
            fs, fv_scaled, fq_scaled = _HeadAttnScale.apply(raw_filt, attn, head_col_idx, self.d_s, fv_dim, fq_dim)
            del raw_filt
            agg_s = csr_scatter_src(fs, graph)
            del fs

        # Complete 5-basis l=1 message: [u_soft, prec_d, V_j, Q_j @ u_soft, B_edge_next]
        if fast_eval and Eq <= Ev <= 2 * Eq and (4 * Ev + Db) <= 128:
            agg_v_small = _L1FiveBasisScatterSingleBwd.apply(
                u_soft, prec_d, vn_small_node, qj_u, B_edge_next, fv_scaled, graph, Ev, Eq, Db
            )
        elif Eq == Ev:
            fv_d, fv_p, fv_n, fv_q1, fv_b = torch.split(fv_scaled, [Ev, Ev, Ev, Eq, Db], dim=-1)
            agg_v_small = fast_cat(
                [
                    csr_mul_index_add(u_col, fv_d.unsqueeze(-2), graph),
                    csr_mul_index_add(prec_d.unsqueeze(-1), fv_p.unsqueeze(-2), graph),
                    csr_node_mul_index_add(vn_small_node, fv_n.unsqueeze(-2), graph),
                    csr_mul_index_add(qj_u, fv_q1.unsqueeze(-2), graph),
                    csr_mul_index_add(B_edge_next, fv_b.unsqueeze(-2), graph),
                ]
            )
        else:
            rem = Ev - Eq
            fv_d, fv_p, fv_n, fv_q1, fv_q2, fv_b = torch.split(fv_scaled, [Ev, Ev, Ev, Eq, rem, Db], dim=-1)
            qj_tail = qj_u if rem == Eq else torch.split(qj_u, [rem, Eq - rem], dim=-1)[0]
            agg_v_small = fast_cat(
                [
                    csr_mul_index_add(u_col, fv_d.unsqueeze(-2), graph),
                    csr_mul_index_add(prec_d.unsqueeze(-1), fv_p.unsqueeze(-2), graph),
                    csr_node_mul_index_add(vn_small_node, fv_n.unsqueeze(-2), graph),
                    csr_mul_index_add(qj_u, fv_q1.unsqueeze(-2), graph),
                    csr_mul_index_add(qj_tail, fv_q2.unsqueeze(-2), graph),
                    csr_mul_index_add(B_edge_next, fv_b.unsqueeze(-2), graph),
                ]
            )
        agg_v = _linear_fast(agg_v_small, self.v_msg_out.weight)
        del agg_v_small, fv_scaled, qj_u

        # Complete 4-basis l=2 message: [T2_e, Q_j, sym_traceless(V_j (x) u_soft), sym_traceless(B_edge_next (x) u_soft)]
        if fast_geom_l2:
            agg_q_small = _L2FourBasisScatterSingleBwd.apply(u_soft, qe_all, ve_all, B_edge_next, fq_scaled, graph)
            del fq_scaled, qe_all, ve_all
        else:
            assert T2_e is not None
            fq_h, fq_n, fq_vu, fq_b = torch.split(fq_scaled, [Eq, Eq, Eq, Db], dim=-1)
            u_fq = u_col * fq_vu.unsqueeze(-2)
            u_fq_b = u_col * fq_b.unsqueeze(-2)
            agg_q_vu = fused_csr_outer3x3(vn_eq_node, u_fq, graph, True)
            agg_q_bu = fused_csr_outer3x3(B_edge_next, u_fq_b, graph, False)
            agg_q_st = sym_traceless(fast_cat([agg_q_vu, agg_q_bu]))
            agg_q_small = fast_cat(
                [
                    csr_mul_index_add(T2_e, fq_h[:, None, None, :], graph),
                    csr_node_mul_index_add(qj_node, fq_n[:, None, None, :], graph),
                    agg_q_st,
                ]
            )
            del fq_scaled, qe_all, ve_all
        agg_q = _linear_fast(agg_q_small, self.q_msg_out.weight)
        del agg_q_small

        h = h + agg_s
        V = V + agg_v
        Q = Q + agg_q

        # 7. Pre-PerIrrepO3RMSNorm intra-splat O(3) tensor contractions + SwiGLU FFN
        hn2, Vn2, Qn2 = self.norm2(h, V, Q)
        if fast_eval and self.d_s == 196 and self.d_v == 72 and self.d_q == 32:
            tpv = _linear_fast(Vn2, self.tp_v_all.weight)
            tpq = _linear_fast(Qn2, self.tp_q_all.weight)
            ffn_cat = _FusedIntraInvariantsSingleBwd.apply(hn2, tpv, tpq, 196, 72, 32)
            ffn_hidden = _chunk_swiglu_eval(_linear_fast(ffn_cat, self.ffn_gv.weight, self.ffn_gv.bias))
            del ffn_cat
            ffn_out = _linear_fast(ffn_hidden, self.ffn_out.weight, self.ffn_out.bias)
            del ffn_hidden
            dh_f = ffn_out[:, :196]
            v_in, q_in = _FusedIntraCouplingSingleBwd.apply(tpv, tpq, ffn_out, 196, 72, 32)
            del tpq, ffn_out
            V_cand = _linear_fast(v_in, self.tp_v_out.weight)
            del v_in
            Q_cand = _linear_fast(q_in, self.tp_q_out.weight)
            del q_in
            if self.anisotropic:
                Vcov = tpv[:, :, 240 : 240 + Ev]
                vshift = tpv[:, :, 240 + Ev : 241 + Ev]
            else:
                Vcov = None
                vshift = tpv[:, :, 240:241]
        else:
            if self.anisotropic:
                U1, U2, Vq1, Vq2, Vfq, Vcov, vshift = torch.split(
                    self.tp_v_all(Vn2), [self.d_v, self.d_v, self.d_q, self.d_q, self.d_q, Ev, 1], dim=-1
                )
            else:
                U1, U2, Vq1, Vq2, Vfq, vshift = torch.split(
                    self.tp_v_all(Vn2), [self.d_v, self.d_v, self.d_q, self.d_q, self.d_q, 1], dim=-1
                )
                Vcov = None
            Q1, Q2 = self.tp_q_all(Qn2).chunk(2, dim=-1)

            u2_norm, u12_dot, q2_norm, q12_dot = _jit_intra_splat_invariants(U1, U2, Q1, Q2)

            ffn_cat = fast_cat([hn2, u2_norm, u12_dot, q2_norm, q12_dot])
            fg, fv2 = self.ffn_gv(ffn_cat).chunk(2, dim=-1)
            ffn_hidden = fused_swiglu(fg, fv2)
            if self.dropout > 0.0 and self.training:
                ffn_hidden = F.dropout(ffn_hidden, p=self.dropout, training=True)
            dh_f, gv_f, gq_f = torch.split(self.ffn_out(ffn_hidden), [self.d_s, self.d_v, self.d_q], dim=-1)

            Q1_bmm = Q1.permute(0, 3, 1, 2).reshape(-1, 3, 3)
            Vq_coupled = torch.bmm(Q1_bmm, Vfq.transpose(1, 2).reshape(-1, 3, 1)).view(M, self.d_q, 3).transpose(1, 2)
            V_cand = self.tp_v_out(fast_cat([U1 * gv_f.unsqueeze(-2), Vq_coupled]))

            Q_vv_raw = (Vq1.unsqueeze(-2) * Vq2.unsqueeze(-3)) * gq_f[:, None, None, :]
            Q_qq_raw = (
                torch.bmm(Q1_bmm, Q2.permute(0, 3, 1, 2).reshape(-1, 3, 3))
                .view(M, self.d_q, 3, 3)
                .permute(0, 2, 3, 1)
            )
            Q_cand = self.tp_q_out(sym_traceless(fast_cat([Q_vv_raw, Q_qq_raw])))

        h = h + dh_f
        V = V + V_cand
        Q = Q + Q_cand

        # 8. Tethered smooth splat migration around mu0
        if self.n_roles <= 1 or self.max_shift == 0.0:
            mu_next = mu0
        else:
            raw_shift = vshift.squeeze(-1) + 0.5 * (mu - mu0)
            mu_next = mu0 + movable_mask.unsqueeze(-1) * self._squash_shift(raw_shift)
        L_next, Sigma_next = self.update_covariance(h, Vcov, Q)

        if not return_edges:
            return mu_next, L_next, Sigma_next, h, V, Q, None, None
        if act_idx is not None:
            w_edge_out = w_edge_cand.index_add(0, act_idx, dw_scaled)
            B_edge_out = B_edge_cand.index_add(0, act_idx, dB_scaled)
        else:
            w_edge_out = w_edge_next
            B_edge_out = B_edge_next
        return mu_next, L_next, Sigma_next, h, V, Q, w_edge_out, B_edge_out



class EquivariantDirectForceHeadV10(nn.Module):
    """Optional O(3)-equivariant direct force readout over converged splat multipole states."""

    def __init__(self, state_dim: int, hidden_dim: int, num_vec_channels: int, num_quad_channels: int):
        super().__init__()
        total_vec = num_vec_channels + num_quad_channels + 1
        self.scalar_gate = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, total_vec),
        )
        self.vec_proj = nn.Linear(total_vec, 1, bias=False)

    def forward(
        self,
        splat_state: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
        disp_vec: torch.Tensor,
        n_atoms: int,
        k_splats_per_atom: int,
    ) -> torch.Tensor:
        gates = self.scalar_gate(splat_state).unsqueeze(-2)
        q_disp = torch.sum(Q * disp_vec[:, None, :, None], dim=-2)
        vec_features = fast_cat([V, q_disp, disp_vec.unsqueeze(-1)])
        splat_forces = self.vec_proj(vec_features * gates).squeeze(-1)
        return splat_forces.view(-1, n_atoms, k_splats_per_atom, 3).sum(dim=2)


class TUCIP(nn.Module):
    """
    ASGF v10 interatomic potential for rMD17, MD22, 3BPA, and multi-molecule chemical datasets.
    Default configuration (hidden_dim=196, num_vec_channels=72, num_quad_channels=32,
    num_layers=6, d_edge=64, d_bond_vec=16, k_bond_splats=1, d_ffn=201, direct_forces=False)
    has 4,994,168 participating trainable parameters (5,053,668 allocated).
    """

    def __init__(
        self,
        hidden_dim: int = 196,
        num_vec_channels: int = 72,
        num_quad_channels: int = 32,
        k_bond_splats: int = 1,
        num_layers: int = 6,
        d_edge: int = 64,
        d_bond_vec: int = 16,
        num_fourier_shells: int = 8,
        num_radial: int = 32,
        num_torsion: int = 16,
        num_heads: int = 4,
        d_edge_vec: int = 24,
        d_edge_quad: int = 16,
        d_ffn: int = 201,
        r_max: float = 5.5,
        r0: float = 0.06,
        r0_intra: float = 0.25,
        s_min: float = 0.20,
        max_shift: float = 0.50,
        overlap_features: bool = True,
        anisotropic: bool = True,
        long_range: bool = True,
        exclude_intra_atom_lr: bool = True,
        readout_linear_mix: float = 0.15,
        covalent_core: bool = True,
        core_alpha_sr: float = 0.78,
        core_scale: float = 0.60,
        num_lr_channels: int = 16,
        energy_mean: float = 0.0,
        energy_std: float = 1.0,
        per_element_ref: dict[int, float] | None = None,
        direct_forces: bool = False,
        checkpoint_blocks: bool = False,
        max_z: int = 100,
        dropout: float = 0.0,
        layer_drop: float = 0.0,
        use_edge_8shell: bool = True,
        use_4body_triple: bool = True,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.layer_drop = float(layer_drop)
        self.hidden_dim = hidden_dim
        self.num_vec = num_vec_channels
        self.num_quad = num_quad_channels
        self.k_bond = k_bond_splats
        self.num_layers = num_layers
        self.d_edge = d_edge
        self.d_bond_vec = d_bond_vec
        self.num_fourier_shells = num_fourier_shells
        self.r_max = r_max
        self.r0 = r0
        self.r0_intra = float(r0_intra)
        self.s_min = s_min
        self.max_shift = max_shift
        self.overlap_features = bool(overlap_features)
        self.use_edge_8shell = bool(use_edge_8shell)
        self.use_4body_triple = bool(use_4body_triple)
        self.anisotropic = bool(anisotropic)
        self.long_range = bool(long_range)
        self.exclude_intra_atom_lr = bool(exclude_intra_atom_lr)
        self.readout_linear_mix = float(readout_linear_mix)
        self.covalent_core = bool(covalent_core)
        self.core_alpha_sr = float(core_alpha_sr)
        self.core_scale = float(core_scale)
        self.num_lr_channels = num_lr_channels
        self.direct_forces = bool(direct_forces)
        self.checkpoint_blocks = bool(checkpoint_blocks)

        self.initializer = EquivariantSplatCloudInitV10(
            hidden_dim=hidden_dim,
            num_vec_channels=num_vec_channels,
            num_quad_channels=num_quad_channels,
            d_edge_vec=d_edge_vec,
            k_bond_splats=k_bond_splats,
            num_radial=num_radial,
            r_max=r_max,
            r0=r0,
            s_min=s_min,
            max_shift=max_shift,
            anisotropic=anisotropic,
            max_z=max_z,
        )

        self.edge_init_rbf = HybridExpSincRBF(num_radial=num_radial, r_max=r_max, r0=r0)
        self.edge_init = nn.Sequential(
            nn.Linear(2 * hidden_dim + num_radial, d_edge + d_bond_vec),
            nn.SiLU(),
            nn.Linear(d_edge + d_bond_vec, d_edge + d_bond_vec),
        )

        self.blocks = nn.ModuleList(
            [
                SparseGraphonHTRBlockV10(
                    hidden_dim=hidden_dim,
                    num_vec_channels=num_vec_channels,
                    num_quad_channels=num_quad_channels,
                    d_edge=d_edge,
                    d_bond_vec=d_bond_vec,
                    d_edge_vec=d_edge_vec,
                    d_edge_quad=d_edge_quad,
                    num_radial=num_radial,
                    num_fourier_shells=num_fourier_shells,
                    num_torsion=num_torsion,
                    num_heads=num_heads,
                    r_max=r_max,
                    r0=r0,
                    r0_intra=r0_intra,
                    k_bond_splats=k_bond_splats,
                    s_min=s_min,
                    max_shift=max_shift,
                    overlap_features=overlap_features,
                    use_edge_8shell=use_edge_8shell,
                    use_4body_triple=use_4body_triple,
                    anisotropic=anisotropic,
                    d_ffn=d_ffn,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        layer_inv_dim = hidden_dim + 3 + num_vec_channels + num_quad_channels
        self.inter_norms = nn.ModuleList(
            [
                BlockInvariantRMSNorm(hidden_dim, num_vec_channels, num_quad_channels, linear_mix=readout_linear_mix)
                for _ in range(num_layers)
            ]
        )
        self.inter_readouts = nn.ModuleList([nn.Linear(layer_inv_dim, 1, bias=False) for _ in range(num_layers)])
        for lin in self.inter_readouts:
            nn.init.normal_(lin.weight, mean=0.0, std=0.003)

        self.final_norm = PerIrrepO3RMSNorm(
            hidden_dim, num_vec_channels, num_quad_channels, linear_mix=readout_linear_mix
        )
        self.final_geom_norm = BiasFreeRMSNorm(3, eps=1e-4, linear_mix=max(readout_linear_mix, 0.25))
        self.delta_h_norm = BiasFreeRMSNorm(hidden_dim, linear_mix=readout_linear_mix)
        final_state_dim = hidden_dim + layer_inv_dim
        self.energy_gv = nn.Linear(final_state_dim, 2 * hidden_dim)
        self.energy_out = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.energy_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.energy_out.bias)

        if self.long_range:
            dh = hidden_dim // 2
            self.lr_norm = BiasFreeRMSNorm(final_state_dim, linear_mix=readout_linear_mix)
            self.lr_head = nn.Sequential(
                nn.Linear(final_state_dim, dh),
                nn.SiLU(),
                nn.Linear(dh, 2 * num_lr_channels),
            )
            nn.init.normal_(self.lr_head[-1].weight, mean=0.0, std=0.25)
            nn.init.zeros_(self.lr_head[-1].bias)
            self.lr_elec_scale = nn.Parameter(torch.full((num_lr_channels,), -1.2))
            self.lr_disp_scale = nn.Parameter(torch.full((num_lr_channels,), -1.5))

        self.direct_force_head = EquivariantDirectForceHeadV10(
            state_dim=final_state_dim,
            hidden_dim=hidden_dim,
            num_vec_channels=num_vec_channels,
            num_quad_channels=num_quad_channels,
        )
        self.set_direct_forces(self.direct_forces)

        rcov_table = torch.full((max_z,), 0.75, dtype=torch.float32)
        for zk, rv in CORDERO_R_COV.items():
            if 0 <= zk < max_z:
                rcov_table[zk] = float(rv)
        self.register_buffer("rcov_table", rcov_table)

        self.register_buffer("energy_mean", torch.tensor(float(energy_mean), dtype=torch.float64))
        self.register_buffer("energy_std", torch.tensor(float(energy_std), dtype=torch.float64))
        elem_table = torch.zeros(max_z, dtype=torch.float64)
        if per_element_ref is not None:
            for z_val, ref_e in per_element_ref.items():
                if 0 <= int(z_val) < max_z:
                    elem_table[int(z_val)] = float(ref_e)
        self.register_buffer("per_element_ref", elem_table)

        self.energy_bias = nn.Parameter(torch.zeros(1))

    def no_weight_decay_param_ids(self) -> set[int]:
        ids = {id(lin.weight) for lin in self.inter_readouts}
        ids.add(id(self.energy_out.weight))
        return ids

    def set_direct_forces(self, enabled: bool) -> None:
        self._unfreeze_eval_params()
        self.direct_forces = bool(enabled)
        for p in self.direct_force_head.parameters():
            p.requires_grad_(self.direct_forces)

    def _freeze_eval_params(self) -> None:
        """Freezes trainable parameters once for single-backward inference."""
        if not getattr(self, "_eval_params_frozen", False):
            frozen = [p for p in self.parameters() if p.requires_grad]
            for p in frozen:
                p.requires_grad_(False)
            object.__setattr__(self, "_eval_frozen_params", frozen)
            object.__setattr__(self, "_eval_params_frozen", True)

    def _unfreeze_eval_params(self) -> None:
        """Restores parameter requires_grad flags frozen for inference."""
        if getattr(self, "_eval_params_frozen", False):
            for p in getattr(self, "_eval_frozen_params", ()):
                p.requires_grad_(True)
            object.__setattr__(self, "_eval_frozen_params", None)
            object.__setattr__(self, "_eval_params_frozen", False)

    def prepare_for_inference(self):
        """Sets eval mode and freezes parameters once to avoid per-call toggling."""
        self.eval()
        self._freeze_eval_params()
        return self

    def train(self, mode: bool = True):
        if mode:
            self._unfreeze_eval_params()
        object.__setattr__(self, "_top_eval_cache", None)
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._unfreeze_eval_params()
        object.__setattr__(self, "_top_eval_cache", None)
        for blk in self.blocks:
            object.__setattr__(blk, "_blk_eval_cache", None)
        return super()._load_from_state_dict(*args, **kwargs)

    def set_normalization(
        self,
        energy_mean: float,
        energy_std: float,
        per_element_ref: dict[int, float] | None = None,
    ) -> None:
        object.__setattr__(self, "_top_eval_cache", None)
        self.energy_mean.fill_(float(energy_mean))
        self.energy_std.fill_(float(energy_std))
        self.per_element_ref.zero_()
        if per_element_ref is not None:
            for z_val, ref_e in per_element_ref.items():
                if 0 <= int(z_val) < self.per_element_ref.numel():
                    self.per_element_ref[int(z_val)] = float(ref_e)

    def _eval_luts(self, dev: torch.device, dt: torch.dtype):
        lr_e = self.lr_elec_scale if self.long_range else self.energy_bias
        lr_d = self.lr_disp_scale if self.long_range else self.energy_bias
        key = (
            dev, dt,
            self.energy_std.data_ptr(), self.energy_std._version,
            self.rcov_table.data_ptr(), self.rcov_table._version,
            lr_e.data_ptr(), lr_e._version,
            lr_d.data_ptr(), lr_d._version,
        )
        cached = getattr(self, "_top_eval_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        with torch.no_grad():
            e_std_val = float(self.energy_std.clamp(min=1e-6).item())
            rcov_f32 = self.rcov_table.detach().to(device=dev, dtype=torch.float32).contiguous()
            zpow_f32 = torch.arange(rcov_f32.numel(), device=dev, dtype=torch.float32).clamp(min=1.0).pow(0.23).contiguous()
            if self.long_range:
                elec_w = torch.sqrt(F.softplus(self.lr_elec_scale.detach().to(device=dev, dtype=dt))).view(1, 1, -1).contiguous()
                disp_w = torch.sqrt(F.softplus(self.lr_disp_scale.detach().to(device=dev, dtype=dt))).view(1, 1, -1).contiguous()
            else:
                elec_w = disp_w = None
            val = (e_std_val, rcov_f32, zpow_f32, elec_w, disp_w)
        object.__setattr__(self, "_top_eval_cache", (key, val))
        return val

    @staticmethod
    def build_splat_neighbor_graph(
        mu0: torch.Tensor,
        batch_id: torch.Tensor,
        r_list: float,
        movable_mask: torch.Tensor | None = None,
        max_shift: float = 0.0,
        r_base: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            M_total = mu0.size(0)
            dev = mu0.device
            if M_total == 0:
                empty = torch.empty(0, device=dev, dtype=torch.long)
                return empty, empty
            use_role_bound = (
                movable_mask is not None and max_shift > 0.0 and r_base is not None and r_list < 1e5
            )
            if use_role_bound:
                shift_bound = movable_mask * float(max_shift)
                base_c = float(r_base)

            if M_total <= 2048:
                same_b = batch_id.unsqueeze(1) == batch_id.unsqueeze(0)
                d_mu0 = mu0.unsqueeze(1) - mu0.unsqueeze(0)
                d_sq0 = torch.sum(d_mu0 * d_mu0, dim=-1)
                not_self = ~torch.eye(M_total, device=dev, dtype=torch.bool)
                if use_role_bound:
                    r_pair = base_c + shift_bound.unsqueeze(1) + shift_bound.unsqueeze(0)
                    mask = same_b & not_self & (d_sq0 < r_pair * r_pair)
                else:
                    mask = same_b & not_self & (d_sq0 < r_list * r_list)
                return torch.nonzero(mask, as_tuple=True)

            if _HAS_TRITON and mu0.is_cuda and mu0.dtype == torch.float32 and r_list < 1e5 and M_total < (1 << 24):
                B_est = int(batch_id.max().item()) + 1
                if B_est > 0 and B_est * 32768 <= 16 * M_total:
                    g_csr = spatial_hash_splat_csr(
                        mu0, batch_id, B_est, r_list, movable_mask=movable_mask, max_shift=max_shift, r_base=r_base
                    )
                    return g_csr.src, g_csr.dst

            srcs, dsts = [], []
            tile = 1024
            all_j = torch.arange(M_total, device=dev)
            r_sq_const = r_list * r_list
            for i0 in range(0, M_total, tile):
                i1 = min(i0 + tile, M_total)
                row_idx = torch.arange(i0, i1, device=dev).unsqueeze(1)
                same_b = batch_id[i0:i1].unsqueeze(1) == batch_id.unsqueeze(0)
                not_self = row_idx != all_j.unsqueeze(0)
                d_mu0 = mu0[i0:i1].unsqueeze(1) - mu0.unsqueeze(0)
                d_sq0 = torch.sum(d_mu0 * d_mu0, dim=-1)
                if use_role_bound:
                    r_pair = base_c + shift_bound[i0:i1].unsqueeze(1) + shift_bound.unsqueeze(0)
                    mask = same_b & not_self & (d_sq0 < r_pair * r_pair)
                else:
                    mask = same_b & not_self & (d_sq0 < r_sq_const)
                li, lj = torch.nonzero(mask, as_tuple=True)
                if li.numel() > 0:
                    srcs.append(li + i0)
                    dsts.append(lj)
            if not srcs:
                empty = torch.empty(0, device=dev, dtype=torch.long)
                return empty, empty
            return torch.cat(srcs, dim=0), torch.cat(dsts, dim=0)

    def _build_splat_csr_fast(
        self,
        mu0: torch.Tensor,
        batch_id: torch.Tensor,
        B: int,
        M_per_graph: int,
        r_list: float,
        movable_mask: torch.Tensor | None,
    ) -> SplatGraphCSR:
        with torch.no_grad():
            dev = mu0.device
            M_total = mu0.size(0)
            use_role = movable_mask is not None and self.max_shift > 0.0 and r_list < 1e5 and (self.k_bond > 0)
            r_base = (self.r_max + 0.03) if use_role else None
            if (
                _HAS_TRITON
                and mu0.is_cuda
                and mu0.dtype == torch.float32
                and M_per_graph >= 512
                and r_list < 1e5
                and M_total < (1 << 24)
            ):
                return spatial_hash_splat_csr(
                    mu0, batch_id, B, r_list,
                    movable_mask=(movable_mask if use_role else None),
                    max_shift=self.max_shift,
                    r_base=r_base,
                )
            if M_per_graph <= 512 and M_total == B * M_per_graph:
                mu_b = mu0.view(B, M_per_graph, 3)
                diff = mu_b.unsqueeze(2) - mu_b.unsqueeze(1)
                d_sq0 = torch.sum(diff * diff, dim=-1)
                ns_key = (M_per_graph, dev)
                ns_c = getattr(self, "_splat_ns_cache", None)
                if ns_c is not None and ns_c[0] == ns_key:
                    not_self = ns_c[1]
                else:
                    not_self = ~torch.eye(M_per_graph, device=dev, dtype=torch.bool).unsqueeze(0)
                    object.__setattr__(self, "_splat_ns_cache", (ns_key, not_self))
                if use_role:
                    sb = (movable_mask[:M_per_graph] * float(self.max_shift)).unsqueeze(0)
                    r_pair = float(r_base) + sb.unsqueeze(2) + sb.unsqueeze(1)
                    mask = not_self & (d_sq0 < r_pair * r_pair)
                else:
                    mask = not_self & (d_sq0 < r_list * r_list)
                eb, ei, ej = torch.nonzero(mask, as_tuple=True)
                src = eb * M_per_graph + ei
                dst = eb * M_per_graph + ej
                return build_splat_csr(src, dst, M_total)
            src, dst = self.build_splat_neighbor_graph(
                mu0, batch_id, r_list=r_list,
                movable_mask=(movable_mask if use_role else None),
                max_shift=self.max_shift,
                r_base=r_base,
            )
            return build_splat_csr(src, dst, M_total)

    @staticmethod
    def _geom_scalars(mu: torch.Tensor, mu0: torch.Tensor, Sigma: torch.Tensor) -> torch.Tensor:
        return fused_geom_scalars(mu, mu0, Sigma)

    @classmethod
    def _layer_invariants(
        cls,
        mu: torch.Tensor,
        mu0: torch.Tensor,
        Sigma: torch.Tensor,
        h: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
    ) -> torch.Tensor:
        if (
            is_single_bwd_eval()
            and _HAS_TRITON
            and mu.is_cuda
            and mu.dtype == torch.float32
            and h.size(-1) <= 256
            and V.size(-1) <= 128
            and Q.size(-1) <= 64
            and cls._geom_scalars is ASGFForRMD17V10._geom_scalars
        ):
            return _LayerInvariantsSingleBwd.apply(mu, mu0, Sigma, h, V, Q)
        geom = cls._geom_scalars(mu, mu0, Sigma)
        v_norms = torch.sqrt(sum_mul(V, V, dim=-2) + 1e-8)
        q_norms = torch.sqrt(sum_mul(Q, Q, dim=(-3, -2)) + 1e-8)
        return fast_cat([h, geom, v_norms, q_norms])

    def _compute_long_range_energy(
        self,
        B: int,
        M_per_graph: int,
        mu: torch.Tensor,
        Sigma: torch.Tensor,
        final_state: torch.Tensor,
    ) -> torch.Tensor:
        if M_per_graph < 2:
            return torch.zeros(B, device=mu.device, dtype=mu.dtype)
        lr_in = self.lr_norm(final_state)
        lr_raw = _seq_silu_mlp(self.lr_head, lr_in).view(B, M_per_graph, 2 * self.num_lr_channels)
        inv_sqrt_c = 1.0 / math.sqrt(self.num_lr_channels)
        q_part, c_part = lr_raw.chunk(2, dim=-1)
        q_raw = q_part * inv_sqrt_c
        c6_root = F.softplus(c_part) * inv_sqrt_c
        q_neut = q_raw - q_raw.mean(dim=1, keepdim=True)

        if is_single_bwd_eval() or (not torch.is_grad_enabled()):
            _, _, _, elec_sqrt_w, disp_sqrt_w = self._eval_luts(mu.device, mu.dtype)
        else:
            elec_sqrt_w = torch.sqrt(F.softplus(self.lr_elec_scale.to(dtype=mu.dtype))).view(1, 1, -1)
            disp_sqrt_w = torch.sqrt(F.softplus(self.lr_disp_scale.to(dtype=mu.dtype))).view(1, 1, -1)
        qw = q_neut * elec_sqrt_w
        cw = c6_root * disp_sqrt_w

        mu_b = mu.view(B, M_per_graph, 3)
        sig_sq = (Sigma.reshape(-1, 9)[:, 0::4].sum(dim=-1) * (1.0 / 3.0)).view(B, M_per_graph)
        splat_norm_sq = float((1 + self.k_bond) ** 2)

        if (
            is_single_bwd_eval()
            and _HAS_TRITON
            and mu.is_cuda
            and mu.dtype == torch.float32
            and self.num_lr_channels == 16
        ):
            return _FlashLRSingleBwd.apply(
                mu_b, sig_sq, qw, cw,
                1 + self.k_bond,
                bool(self.exclude_intra_atom_lr and self.k_bond > 0),
                splat_norm_sq,
            )

        if M_per_graph <= 1536:
            qq_mat = torch.bmm(qw, qw.transpose(1, 2))
            cc_mat = torch.bmm(cw, cw.transpose(1, 2))

            diff = mu_b.unsqueeze(2) - mu_b.unsqueeze(1)
            d_sq_mat = torch.sum(diff * diff, dim=-1)
            sig_pair = sig_sq.unsqueeze(2) + sig_sq.unsqueeze(1)
            inv_r2s = torch.rsqrt(2.0 * sig_pair)

            idx = torch.arange(M_per_graph, device=mu.device)
            mask = idx.unsqueeze(1) < idx.unsqueeze(0)
            if self.exclude_intra_atom_lr and self.k_bond > 0:
                n_roles = 1 + self.k_bond
                mask = mask & ((idx.unsqueeze(1) // n_roles) != (idx.unsqueeze(0) // n_roles))

            d_sq_safe = torch.where(mask.unsqueeze(0), d_sq_mat, torch.ones_like(d_sq_mat))
            coul_k = soft_erf_over_r(d_sq_safe, inv_r2s)
            r0_bj_sq = (3.0 + torch.sqrt(sig_pair)) ** 2
            disp_k = 1.0 / (d_sq_safe * d_sq_safe * d_sq_safe + r0_bj_sq * r0_bj_sq * r0_bj_sq)

            pair_e = (qq_mat * coul_k - cc_mat * disp_k) * mask.to(dtype=mu.dtype).unsqueeze(0)
            return pair_e.sum(dim=(-2, -1)) / splat_norm_sq

        # Upper-triangle tiled evaluation for large M_per_graph to avoid O(M^2) multi-matrix VRAM spikes
        e_acc = torch.zeros(B, device=mu.device, dtype=mu.dtype)
        n_roles = 1 + self.k_bond
        tile = 768
        for i0 in range(0, M_per_graph, tile):
            i1 = min(i0 + tile, M_per_graph)
            j0 = i0 + 1
            if j0 >= M_per_graph:
                continue
            r_idx = torch.arange(i0, i1, device=mu.device).unsqueeze(1)
            c_idx = torch.arange(j0, M_per_graph, device=mu.device).unsqueeze(0)
            mask = r_idx < c_idx
            if self.exclude_intra_atom_lr and self.k_bond > 0:
                mask = mask & ((r_idx // n_roles) != (c_idx // n_roles))

            qq_t = torch.bmm(qw[:, i0:i1, :], qw[:, j0:, :].transpose(1, 2))
            cc_t = torch.bmm(cw[:, i0:i1, :], cw[:, j0:, :].transpose(1, 2))
            diff_t = mu_b[:, i0:i1, :].unsqueeze(2) - mu_b[:, j0:, :].unsqueeze(1)
            d_sq_t = torch.sum(diff_t * diff_t, dim=-1)
            sig_t = sig_sq[:, i0:i1].unsqueeze(2) + sig_sq[:, j0:].unsqueeze(1)
            inv_r2s_t = torch.rsqrt(2.0 * sig_t)
            d_sq_safe_t = torch.where(mask.unsqueeze(0), d_sq_t, torch.ones_like(d_sq_t))
            coul_t = soft_erf_over_r(d_sq_safe_t, inv_r2s_t)
            r0_bj_sq_t = (3.0 + torch.sqrt(sig_t)) ** 2
            disp_t = 1.0 / (d_sq_safe_t * d_sq_safe_t * d_sq_safe_t + r0_bj_sq_t * r0_bj_sq_t * r0_bj_sq_t)
            e_acc = e_acc + ((qq_t * coul_t - cc_t * disp_t) * mask.to(dtype=mu.dtype).unsqueeze(0)).sum(dim=(-2, -1))
        return e_acc / splat_norm_sq

    def _compute_covalent_core_repulsion(
        self, R: torch.Tensor, Z: torch.Tensor, atom_graph: SplatGraphCSR | None = None
    ) -> torch.Tensor:
        B, N, _ = R.shape
        if N < 2 or self.core_scale <= 0.0:
            return torch.zeros(B, device=R.device, dtype=R.dtype)
        dev, dt = R.device, R.dtype
        if (
            is_single_bwd_eval()
            and _HAS_TRITON
            and R.is_cuda
            and dt == torch.float32
            and atom_graph is not None
            and atom_graph.M == B * N
            and min(self.r_max, getattr(self.initializer, "r_max", self.r_max)) >= self.core_alpha_sr * 2.80
        ):
            e_std_val, rcov_f32, zpow_f32, _, _ = self._eval_luts(dev, dt)
            pref = (14.399645 * self.core_scale) / e_std_val
            return _CovalentCoreEdgeSingleBwd.apply(
                R, Z.reshape(B * N), atom_graph.src, atom_graph.dst,
                rcov_f32, zpow_f32, B, N, self.core_alpha_sr, self.r0, pref,
            )

        diff = R.unsqueeze(2) - R.unsqueeze(1)
        d_sq = torch.sum(diff * diff, dim=-1)
        rc = self.rcov_table.to(dtype=dt)
        rc_b = rc[Z]
        r_cut_mat = self.core_alpha_sr * (rc_b.unsqueeze(2) + rc_b.unsqueeze(1))
        triu = torch.triu(torch.ones(N, N, device=dev, dtype=torch.bool), diagonal=1).unsqueeze(0)
        active = triu & ((d_sq + self.r0 * self.r0) < (r_cut_mat * r_cut_mat))
        eb, ei, ej = torch.nonzero(active, as_tuple=True)
        if eb.numel() == 0:
            return torch.zeros(B, device=dev, dtype=dt)

        R_flat = R.reshape(B * N, 3)
        Z_flat = Z.reshape(B * N)
        fi = eb * N + ei
        fj = eb * N + ej
        d_vec = R_flat.index_select(0, fi) - R_flat.index_select(0, fj)
        d_soft = torch.sqrt(sum_mul(d_vec, d_vec, dim=-1) + self.r0 * self.r0)
        zi_i = Z_flat.index_select(0, fi)
        zj_i = Z_flat.index_select(0, fj)
        zi = zi_i.to(dtype=dt).clamp(min=1.0)
        zj = zj_i.to(dtype=dt).clamp(min=1.0)
        r_cut = self.core_alpha_sr * (rc.index_select(0, zi_i) + rc.index_select(0, zj_i))

        a_ij = (2.0 * 0.8854 * 0.52917721) / (zi.pow(0.23) + zj.pow(0.23))
        x = d_soft / a_ij
        phi = (
            0.1818 * torch.exp(-3.2 * x)
            + 0.5099 * torch.exp(-0.9423 * x)
            + 0.2802 * torch.exp(-0.4029 * x)
            + 0.02817 * torch.exp(-0.2016 * x)
        )
        env = c3_cutoff_envelope(d_soft / r_cut)
        e_pair_ev = (14.399645 * self.core_scale) * (zi * zj / d_soft) * phi * env
        e_std_scale = self.energy_std.to(dtype=dt).clamp(min=1e-6)
        return torch.zeros(B, device=dev, dtype=dt).index_add_(0, eb, e_pair_ev) / e_std_scale

    def _project_edge_init(
        self, h0: torch.Tensor, rbf0: torch.Tensor, graph: SplatGraphCSR, env0: torch.Tensor
    ) -> torch.Tensor:
        """Factorizes edge_init[0] across source nodes, destination nodes, and radial basis."""
        lin0 = self.edge_init[0]
        lin2 = self.edge_init[2]
        d_h = h0.size(-1)
        p_src = F.linear(h0, lin0.weight[:, :d_h])
        p_dst = F.linear(h0, lin0.weight[:, d_h : 2 * d_h])
        pre = csr_gather_src(p_src, graph) + csr_gather_dst(p_dst, graph) + F.linear(rbf0, lin0.weight[:, 2 * d_h :], lin0.bias)
        h_act = F.silu(pre)
        if is_single_bwd_eval() and h_act.is_cuda and h_act.dtype == torch.float32:
            out = _linear_fast(h_act, lin2.weight, lin2.bias)
        else:
            out = lin2(h_act)
        return out * env0.unsqueeze(-1)

    def forward_splats(
        self, R: torch.Tensor, Z: torch.Tensor, dense_all_pairs: bool = False
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        B, N, _ = R.shape
        n_roles = 1 + self.k_bond
        M_per_graph = N * n_roles
        mu, L, Sigma, h, V, Q, movable_mask, batch_id = self.initializer(R, Z)
        h0, mu0 = h, mu

        is_static_splats = self.k_bond == 0 or self.max_shift == 0.0
        if dense_all_pairs:
            r_list = 1e6
            src, dst = self.build_splat_neighbor_graph(mu0, batch_id, r_list=r_list)
            graph = build_splat_csr(src, dst, mu0.size(0))
        elif is_static_splats:
            r0_bound = max(self.r0, self.r0_intra) if self.k_bond > 0 else self.r0
            r_list = math.sqrt(self.r_max * (self.r_max + 2.0 * r0_bound)) + 0.01
            graph = self._build_splat_csr_fast(mu0, batch_id, B, M_per_graph, r_list, None)
            src, dst = graph.src, graph.dst
        else:
            r_list = self.r_max + 2.0 * self.max_shift + 0.05
            graph = self._build_splat_csr_fast(mu0, batch_id, B, M_per_graph, r_list, movable_mask)
            src, dst = graph.src, graph.dst

        E_cand = src.numel()
        if self.r0_intra > self.r0 and n_roles > 1:
            same_atom0 = (src // n_roles) == (dst // n_roles)
            r0_edge = torch.where(
                same_atom0,
                torch.full((E_cand,), self.r0_intra, device=R.device, dtype=R.dtype),
                torch.full((E_cand,), self.r0, device=R.device, dtype=R.dtype),
            )
            r0_sq0 = r0_edge * r0_edge
        else:
            r0_sq0 = self.r0 * self.r0
            r0_edge = self.r0

        use_ckpt = self.checkpoint_blocks and torch.is_grad_enabled()
        use_layer_drop = self.training and self.layer_drop > 0.0 and self.num_layers > 0
        fast_eval = is_single_bwd_eval() and _HAS_TRITON and mu0.is_cuda and mu0.dtype == torch.float32
        pre_act0: tuple[torch.Tensor, SplatGraphCSR, torch.Tensor, torch.Tensor] | None = None

        if (not is_static_splats) and (not use_ckpt) and (not use_layer_drop) and E_cand >= 32768:
            r_cut_sq = (self.r_max + 1e-4) * (self.r_max + 1e-4)
            with torch.no_grad():
                d_ng = mu0.index_select(0, src) - mu0.index_select(0, dst)
                act0 = torch.nonzero((d_ng * d_ng).sum(dim=-1) < r_cut_sq, as_tuple=False).squeeze(-1)
                del d_ng
            if act0.numel() < E_cand:
                graph_init = build_splat_csr(src.index_select(0, act0), dst.index_select(0, act0), mu0.size(0))
                r0_sq_init = r0_sq0.index_select(0, act0) if isinstance(r0_sq0, torch.Tensor) else r0_sq0
            else:
                act0 = None
                graph_init = graph
                r0_sq_init = r0_sq0
        else:
            act0 = None
            graph_init = graph
            r0_sq_init = r0_sq0

        d_mu0 = csr_gather_src(mu0, graph_init) - csr_gather_dst(mu0, graph_init)
        d_sq0 = sum_mul(d_mu0, d_mu0, dim=-1)
        d_soft_len0 = torch.sqrt(d_sq0 + r0_sq_init)
        u0 = d_mu0 * (1.0 / d_soft_len0).unsqueeze(-1)
        if fast_eval and self.edge_init_rbf.n_exp == self.edge_init_rbf.n_sinc:
            rbf0, env0 = _DsqOnlyRBFSingleBwd.apply(d_sq0, self.edge_init_rbf)
        else:
            rbf0, env0 = self.edge_init_rbf(d_sq0)
        edge_raw0 = self._project_edge_init(h0, rbf0, graph_init, env0)
        w_act0, b_raw0 = torch.split(edge_raw0, [self.d_edge, self.d_bond_vec], dim=-1)
        B_act0 = u0.unsqueeze(-1) * b_raw0.unsqueeze(-2)
        if act0 is not None:
            w_edge = torch.zeros((E_cand, self.d_edge), device=R.device, dtype=R.dtype).index_add(0, act0, w_act0)
            B_edge = torch.zeros((E_cand, 3, self.d_bond_vec), device=R.device, dtype=R.dtype).index_add(0, act0, B_act0)
            pre_act0 = (act0, graph_init, w_act0, B_act0)
        else:
            w_edge, B_edge = w_act0, B_act0

        if is_static_splats and not use_ckpt:
            d_eff0 = d_soft_len0 - r0_edge
            skip_t2 = (
                fast_eval
                and self.num_layers > 0
                and self.blocks[0].use_edge_8shell
                and self.blocks[0].use_4body_triple
                and self.blocks[0].num_torsion == 16
                and self.blocks[0].num_shells == 8
                and self.blocks[0].d_ev == 24
                and self.blocks[0].d_eq == 16
                and self.blocks[0].d_bv == 16
                and self.blocks[0].rbf.num_radial == 32
            )
            T2_0 = None if skip_t2 else sym_traceless(u0[:, :, None, None] * u0[:, None, :, None])
            u_nsq0 = sum_mul(u0, u0, dim=-1)
            static_edge_geom = (d_mu0, d_sq0, d_soft_len0, d_eff0, u0, T2_0, u_nsq0)
        else:
            static_edge_geom = None
        inter_e_sum = torch.zeros(B, device=R.device, dtype=R.dtype)
        inv_splats_per_atom = 1.0 / (1.0 + self.k_bond)
        prev_inv = self._layer_invariants(mu0, mu0, Sigma, h0, V, Q)

        if use_layer_drop:
            drop_p = self.layer_drop * torch.arange(1, self.num_layers + 1, device=R.device, dtype=R.dtype) / self.num_layers
            keep_graph = torch.rand(self.num_layers, B, device=R.device, dtype=R.dtype) >= drop_p.unsqueeze(-1)
            edge_batch = batch_id[src]

        for layer_idx, blk in enumerate(self.blocks):
            if use_ckpt:
                mu_n, L_n, Sigma_n, h_n, V_n, Q_n, w_n, B_n = checkpoint(
                    blk, mu, Sigma, h, V, Q, w_edge, B_edge, mu0, movable_mask, src, dst,
                    graph, r0_sq0, r0_edge, use_reentrant=False,
                )
            else:
                mu_n, L_n, Sigma_n, h_n, V_n, Q_n, w_n, B_n = blk(
                    mu, Sigma, h, V, Q, w_edge, B_edge, mu0, movable_mask, src, dst,
                    graph=graph,
                    r0_sq_edge=r0_sq0,
                    r0_edge=r0_edge,
                    static_edge_geom=static_edge_geom,
                    pre_act=(pre_act0 if layer_idx == 0 else None),
                    return_edges=(layer_idx < self.num_layers - 1 or use_layer_drop),
                )

            if use_layer_drop:
                ks = keep_graph[layer_idx][batch_id]
                ke = keep_graph[layer_idx][edge_batch]
                mu = torch.where(ks.unsqueeze(-1), mu_n, mu)
                L = torch.where(ks.view(-1, 1, 1), L_n, L)
                Sigma = torch.where(ks.view(-1, 1, 1), Sigma_n, Sigma)
                h = torch.where(ks.unsqueeze(-1), h_n, h)
                V = torch.where(ks.view(-1, 1, 1), V_n, V)
                Q = torch.where(ks.view(-1, 1, 1, 1), Q_n, Q)
                w_edge = torch.where(ke.unsqueeze(-1), w_n, w_edge)
                B_edge = torch.where(ke.view(-1, 1, 1), B_n, B_edge)
            else:
                mu, L, Sigma, h, V, Q, w_edge, B_edge = mu_n, L_n, Sigma_n, h_n, V_n, Q_n, w_n, B_n

            cur_inv = self._layer_invariants(mu, mu0, Sigma, h, V, Q)
            delta_inv = self.inter_norms[layer_idx](cur_inv - prev_inv)
            e_l = _linear_fast(delta_inv, self.inter_readouts[layer_idx].weight).view(B, M_per_graph).sum(dim=-1) * inv_splats_per_atom
            inter_e_sum = inter_e_sum + e_l
            prev_inv = cur_inv

        return mu, L, Sigma, h, V, Q, h0, mu0, inter_e_sum

    def _build_final_state(
        self,
        mu: torch.Tensor,
        mu0: torch.Tensor,
        Sigma: torch.Tensor,
        h: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
        h0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_fin, V_fin, Q_fin = self.final_norm(h, V, Q)
        dh_normed = self.delta_h_norm(h - h0)
        geom_normed = self.final_geom_norm(self._geom_scalars(mu, mu0, Sigma))
        v_norms = torch.sqrt(sum_mul(V_fin, V_fin, dim=-2) + 1e-8)
        q_norms = torch.sqrt(sum_mul(Q_fin, Q_fin, dim=(-3, -2)) + 1e-8)
        final_state = fast_cat([dh_normed, h_fin, geom_normed, v_norms, q_norms])
        return final_state, V_fin, Q_fin

    def forward(
        self,
        R: torch.Tensor,
        Z: torch.Tensor,
        compute_forces: bool = True,
        direct_forces: bool | None = None,
        return_standardized: bool = False,
        dense_all_pairs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (not self.training) and (not compute_forces) and torch.is_grad_enabled():
            with torch.no_grad():
                return self.forward(
                    R, Z,
                    compute_forces=False,
                    direct_forces=direct_forces,
                    return_standardized=return_standardized,
                    dense_all_pairs=dense_all_pairs,
                )

        use_direct = self.direct_forces if direct_forces is None else bool(direct_forces)
        need_autograd = compute_forces and (not use_direct)
        eval_single_bwd = need_autograd and (not self.training) and torch.is_grad_enabled()

        if need_autograd and not R.requires_grad:
            R = R.requires_grad_(True)

        prev_single_flag = is_single_bwd_eval()
        if eval_single_bwd:
            set_single_bwd_eval(True)
            self._freeze_eval_params()

        object.__setattr__(self.initializer, "_last_atom_graph", None)
        try:
            B, N, _ = R.shape
            M_per_graph = N * (1 + self.k_bond)
            mu, _, Sigma, h, V, Q, h0, mu0, inter_e_sum = self.forward_splats(
                R, Z, dense_all_pairs=dense_all_pairs
            )
            atom_g = None if dense_all_pairs else getattr(self.initializer, "_last_atom_graph", None)
            object.__setattr__(self.initializer, "_last_atom_graph", None)

            final_state, V_fin, Q_fin = self._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
            e_swi = _chunk_swiglu_eval(_linear_fast(final_state, self.energy_gv.weight, self.energy_gv.bias))
            e_final = _linear_fast(e_swi, self.energy_out.weight, self.energy_out.bias).view(B, M_per_graph).sum(dim=-1) / (1.0 + self.k_bond)
            E_std = inter_e_sum + e_final + self.energy_bias.to(dtype=R.dtype)

            if self.long_range:
                E_std = E_std + self._compute_long_range_energy(B, M_per_graph, mu, Sigma, final_state)

            if self.covalent_core:
                E_std = E_std + self._compute_covalent_core_repulsion(R, Z, atom_graph=atom_g)
            del atom_g

            atom_ref_total = self.per_element_ref[Z].sum(dim=-1)
            E_phys64 = E_std.to(torch.float64) * self.energy_std + self.energy_mean + atom_ref_total
            E_phys = E_phys64.to(dtype=E_std.dtype)

            if not compute_forces:
                F_out = torch.zeros_like(R)
                return (E_std, F_out) if return_standardized else (E_phys, F_out)

            e_std_scale = self.energy_std.to(dtype=R.dtype)
            if use_direct:
                F_std = self.direct_force_head(
                    splat_state=final_state,
                    V=V_fin,
                    Q=Q_fin,
                    disp_vec=mu - mu0,
                    n_atoms=N,
                    k_splats_per_atom=1 + self.k_bond,
                )
                F_phys = F_std * e_std_scale
            else:
                grad_R_std = torch.autograd.grad(
                    outputs=E_std.sum(),
                    inputs=R,
                    create_graph=self.training,
                    retain_graph=self.training,
                )[0]
                F_std = -grad_R_std
                F_phys = F_std * e_std_scale

            if return_standardized:
                return E_std, F_std
            return E_phys, F_phys
        finally:
            object.__setattr__(self.initializer, "_last_atom_graph", None)
            if eval_single_bwd:
                set_single_bwd_eval(prev_single_flag)

    @torch.no_grad()
    def calibrate_energy_bias(self, loader, device: torch.device, max_batches: int | None = None) -> float:
        """Shifts self.energy_bias so mean standardized energy residual on loader is 0.0."""
        was_training = self.training
        self.eval()
        total_graphs = 0
        diff_sum = 0.0
        for step_idx, batch in enumerate(loader):
            if max_batches is not None and step_idx >= max_batches:
                break
            R = batch[1].to(device)
            Z = batch[2].to(device)
            E_std_ref = batch[3].to(device)
            E_std_pred, _ = self(R, Z, compute_forces=False, return_standardized=True)
            diff_sum += (E_std_pred - E_std_ref).double().sum().item()
            total_graphs += int(R.size(0))

        bias_offset = diff_sum / max(total_graphs, 1)
        self.energy_bias.data.sub_(
            torch.tensor(bias_offset, device=self.energy_bias.device, dtype=self.energy_bias.dtype)
        )
        self.train(was_training)
        return bias_offset

    @torch.no_grad()
    def evaluate_continuous_density(
        self, R: torch.Tensor, Z: torch.Tensor, query_points: torch.Tensor
    ) -> torch.Tensor:
        """Evaluates the continuous 3D anisotropic Gaussian splat electron density field at query_points (B, Q_pts, 3)."""
        B, N, _ = R.shape
        M = N * (1 + self.k_bond)
        mu, _, Sigma, h, V, Q, h0, mu0, _ = self.forward_splats(R, Z)
        final_state, V_fin, Q_fin = self._build_final_state(mu, mu0, Sigma, h, V, Q, h0)
        eg, ev = self.energy_gv(final_state).chunk(2, dim=-1)
        w_m = F.softplus(self.energy_out(F.silu(eg) * ev).view(B, M))

        Sigma_b = Sigma.view(B, M, 3, 3)
        inv_Sigma, det_Sigma = batch_3x3_inv_and_det(Sigma_b)
        mu_b = mu.view(B, M, 3)
        V_b = V_fin.view(B, M, 3, self.num_vec)
        Q_b = Q_fin.view(B, M, 3, 3, self.num_quad)

        diff = query_points.unsqueeze(2) - mu_b.unsqueeze(1)
        mahal = torch.einsum("bqmi,bmij,bqmj->bqm", diff, inv_Sigma, diff)
        norm = torch.sqrt(((2.0 * math.pi) ** 3) * det_Sigma).unsqueeze(1)
        gauss_val = torch.exp(-0.5 * mahal) / norm
        dip_mod = 0.15 * torch.tanh(torch.einsum("bqmi,bmi->bqm", diff, V_b[..., 0]))
        quad_mod = 0.10 * torch.tanh(torch.einsum("bqmi,bmij,bqmj->bqm", diff, Q_b[..., 0], diff))
        return torch.sum(w_m.unsqueeze(1) * gauss_val * (1.0 + dip_mod + quad_mod), dim=-1)


ASGFForRMD17V10 = TUCIP
ASGFv10 = TUCIP
EquivariantSplatCloudInit = EquivariantSplatCloudInitV10
SparseGraphonHTRBlock = SparseGraphonHTRBlockV10
EquivariantDirectForceHead = EquivariantDirectForceHeadV10


def verify_o3_equivariance(
    model: TUCIP,
    device: torch.device,
    atol: float = 1e-4,
) -> dict[str, float]:
    """
    Rigorous O(3)/SE(3) audit testing proper rotations (det = +1), improper mirror
    reflections + rotations (det = -1), and translation invariance on ASGF v10.
    """
    was_training = model.training
    model.eval()

    g = torch.Generator(device=device).manual_seed(20261114)
    B, N = 2, 12
    dt = next(model.parameters()).dtype
    R = torch.randn(B, N, 3, generator=g, device=device, dtype=dt) * 1.4
    Z = torch.tensor([[6, 6, 6, 7, 8, 6, 1, 1, 1, 1, 1, 1]] * B, device=device)

    A = torch.randn(3, 3, generator=g, device=device, dtype=torch.float64)
    Q_rot64, _ = torch.linalg.qr(A)
    if torch.linalg.det(Q_rot64) < 0:
        Q_rot64[:, 0] = -Q_rot64[:, 0]
    Q_rot = Q_rot64.to(dtype=dt)
    Q_improper = -Q_rot
    t_vec64 = torch.tensor([2.35, -1.70, 0.95], device=device, dtype=torch.float64).view(1, 1, 3)

    R1 = R.clone().requires_grad_(True)
    E1, F1 = model(R1, Z, compute_forces=True, return_standardized=True)
    e_scale = max(1.0, float(E1.detach().abs().max().item()))
    f_scale = max(1.0, float(F1.detach().abs().max().item()))

    R_prop = (R.to(torch.float64) @ Q_rot64.T + t_vec64).to(dtype=dt).detach().requires_grad_(True)
    E_prop, F_prop = model(R_prop, Z, compute_forces=True, return_standardized=True)
    e_err_prop = float((E1 - E_prop).abs().max().item()) / e_scale
    f_err_prop = float(((F1 @ Q_rot.T) - F_prop).abs().max().item()) / f_scale

    R_imp = (R.to(torch.float64) @ (-Q_rot64).T - t_vec64).to(dtype=dt).detach().requires_grad_(True)
    E_imp, F_imp = model(R_imp, Z, compute_forces=True, return_standardized=True)
    e_err_imp = float((E1 - E_imp).abs().max().item()) / e_scale
    f_err_imp = float(((F1 @ Q_improper.T) - F_imp).abs().max().item()) / f_scale

    model.train(was_training)

    if max(e_err_prop, f_err_prop, e_err_imp, f_err_imp) > atol:
        raise AssertionError(
            f"O(3) Equivariance Audit FAILED (atol={atol}): "
            f"proper=(E:{e_err_prop:.2e}, F:{f_err_prop:.2e}), "
            f"improper=(E:{e_err_imp:.2e}, F:{f_err_imp:.2e})"
        )

    return {
        "energy_err_proper": e_err_prop,
        "force_err_proper": f_err_prop,
        "energy_err_improper": e_err_imp,
        "force_err_improper": f_err_imp,
    }


def verify_nonzero_gradients(model: nn.Module, device: torch.device) -> int:
    """Confirms 100% of active trainable parameters (requires_grad=True) receive finite non-zero gradients."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    g = torch.Generator(device=device).manual_seed(20261103)
    R = (torch.randn(2, 9, 3, generator=g, device=device, dtype=torch.float32) * 1.3).requires_grad_(True)
    Z = torch.tensor([[6, 6, 8, 1, 1, 1, 1, 1, 1]] * 2, device=device)

    E_std, F_std = model(R, Z, compute_forces=True, return_standardized=True)
    probe_loss = (E_std ** 2).mean() + 10.0 * F_std.square().mean()
    probe_loss.backward()

    dead_params = []
    n_active = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            n_active += 1
            if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0:
                dead_params.append(name)

    model.zero_grad(set_to_none=True)
    model.train(was_training)

    if dead_params:
        raise AssertionError(f"Trainable parameters with zero/missing/non-finite gradients: {dead_params}")
    return n_active

verify_o3_equivariance_v10 = verify_o3_equivariance
