"""
tucip.kernels: Sparse CSR graph primitives, Triton forward/first-backward/second-backward
autograd kernels, and fused single-backward inference operators for TUCIP.

Imports cleanly on CPU-only / non-Triton environments by falling back to PyTorch ops.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


# =============================================================================
# Splat CSR Graph & Self-Adjoint Gather / Scatter / Cat / Split Primitives
# =============================================================================

class SplatGraphCSR(NamedTuple):
    src: torch.Tensor
    dst: torch.Tensor
    M: int
    src_ptr: torch.Tensor
    dst_ptr: torch.Tensor
    dst_perm: torch.Tensor
    src_is_sorted: bool


def build_splat_csr(src: torch.Tensor, dst: torch.Tensor, M: int) -> SplatGraphCSR:
    """Builds zero-sync CSR pointers for sorted `src` and permuted `dst` via GPU searchsorted."""
    dev = src.device
    E = src.numel()
    if E == 0 or M == 0:
        z_ptr = torch.zeros(M + 1, device=dev, dtype=torch.int32)
        e_perm = torch.empty(0, device=dev, dtype=torch.int32)
        return SplatGraphCSR(src, dst, M, z_ptr, z_ptr, e_perm, True)
    if src.is_cuda and M < 2_000_000_000:
        m_range32 = torch.arange(M + 1, device=dev, dtype=torch.int32)
        src_ptr = torch.searchsorted(src.to(torch.int32), m_range32, right=False).to(torch.int32)
        dst_sorted32, dst_perm64 = torch.sort(dst.to(torch.int32))
        dst_ptr = torch.searchsorted(dst_sorted32, m_range32, right=False).to(torch.int32)
        return SplatGraphCSR(src, dst, M, src_ptr, dst_ptr, dst_perm64.to(torch.int32), True)
    m_range = torch.arange(M + 1, device=dev, dtype=src.dtype)
    src_ptr = torch.searchsorted(src, m_range, right=False).to(torch.int32)
    dst_sorted, dst_perm64 = torch.sort(dst)
    dst_ptr = torch.searchsorted(dst_sorted, m_range, right=False).to(torch.int32)
    return SplatGraphCSR(src, dst, M, src_ptr, dst_ptr, dst_perm64.to(torch.int32), True)


class _FastCatDimLast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *xs: torch.Tensor) -> torch.Tensor:
        ctx.sizes = [x.size(-1) for x in xs]
        return torch.cat(xs, dim=-1)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return _FastSplitDimLast.apply(dy, ctx.sizes)


class _FastSplitDimLast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, sizes: list[int]):
        ctx.shapes = [(x.shape[:-1] + (s,)) for s in sizes]
        ctx.dtype = x.dtype
        ctx.device = x.device
        return x.split(sizes, dim=-1)

    @staticmethod
    def backward(ctx, *dys: torch.Tensor):
        clean = [
            (torch.zeros(sh, device=ctx.device, dtype=ctx.dtype) if g is None else g)
            for g, sh in zip(dys, ctx.shapes)
        ]
        return _FastCatDimLast.apply(*clean), None


_SINGLE_BWD_EVAL: bool = False


def is_single_bwd_eval() -> bool:
    return _SINGLE_BWD_EVAL


def set_single_bwd_eval(enabled: bool) -> bool:
    global _SINGLE_BWD_EVAL
    prev = _SINGLE_BWD_EVAL
    _SINGLE_BWD_EVAL = bool(enabled)
    return prev


def fast_cat(xs: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Concatenates along dim=-1 without spawning N SliceBackward0 full-tensor fills in 2nd backward."""
    if len(xs) == 1:
        return xs[0]
    if _SINGLE_BWD_EVAL or (not torch.is_grad_enabled()):
        return torch.cat(xs, dim=-1)
    return _FastCatDimLast.apply(*xs)


def fast_split(x: torch.Tensor, sizes: list[int] | tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    return _FastSplitDimLast.apply(x, list(sizes))



# =============================================================================
# Custom Triton Kernels (Forward + 1st Backward + 2nd Backward for F = -dE/dR)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _csr_seg_sum_sorted_kernel(
        val_ptr, row_ptr, out_ptr, D: tl.constexpr, stride_ve, stride_om, BLOCK_D: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        start = tl.load(row_ptr + pid_m)
        end = tl.load(row_ptr + pid_m + 1)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for e in range(start, end):
            acc += tl.load(val_ptr + e * stride_ve + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_m * stride_om + offs_d, acc, mask=mask_d)

    @triton.jit
    def _csr_seg_sum_perm_kernel(
        val_ptr, row_ptr, perm_ptr, out_ptr, D: tl.constexpr, stride_ve, stride_om, BLOCK_D: tl.constexpr
    ):
        pid_m = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        start = tl.load(row_ptr + pid_m)
        end = tl.load(row_ptr + pid_m + 1)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(start, end):
            e = tl.load(perm_ptr + k)
            acc += tl.load(val_ptr + e * stride_ve + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_m * stride_om + offs_d, acc, mask=mask_d)

    @triton.jit
    def _radial_tanh_derivatives_tl(s, eps):
        near = s < 1e-4
        s_safe = tl.where(near, 1.0, s + eps)
        r = tl.sqrt(s_safe)
        e2r = tl.exp(-2.0 * r)
        th = (1.0 - e2r) / (1.0 + e2r)
        sech2 = 1.0 - th * th
        inv_r = 1.0 / r
        inv_s = inv_r * inv_r
        g_far = th * inv_r
        gp_far = 0.5 * (sech2 * r - th) * inv_r * inv_s
        gpp_far = 0.25 * (3.0 * th - 3.0 * r * sech2 - 2.0 * s_safe * sech2 * th) * inv_r * inv_s * inv_s
        s2 = s * s
        s3 = s2 * s
        g_near = 1.0 - s * (1.0 / 3.0) + s2 * (2.0 / 15.0) - s3 * (17.0 / 315.0) + (s2 * s2) * (62.0 / 2835.0)
        gp_near = -(1.0 / 3.0) + s * (4.0 / 15.0) - s2 * (17.0 / 105.0) + s3 * (248.0 / 2835.0)
        gpp_near = (4.0 / 15.0) - s * (34.0 / 105.0) + s2 * (248.0 / 945.0)
        return tl.where(near, g_near, g_far), tl.where(near, gp_near, gp_far), tl.where(near, gpp_near, gpp_far)

    @triton.jit
    def _radial_tanh_fwd_kernel(v_ptr, y_ptr, eps, N_vecs, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N_vecs
        vx = tl.load(v_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        vy = tl.load(v_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        vz = tl.load(v_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        g, _, _ = _radial_tanh_derivatives_tl(vx * vx + vy * vy + vz * vz, eps)
        tl.store(y_ptr + offs * 3 + 0, g * vx, mask=mask)
        tl.store(y_ptr + offs * 3 + 1, g * vy, mask=mask)
        tl.store(y_ptr + offs * 3 + 2, g * vz, mask=mask)

    @triton.jit
    def _radial_tanh_bwd1_kernel(dy_ptr, v_ptr, dv_ptr, eps, N_vecs, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N_vecs
        vx = tl.load(v_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        vy = tl.load(v_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        vz = tl.load(v_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        dyx = tl.load(dy_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        dyy = tl.load(dy_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        dyz = tl.load(dy_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        g, gp, _ = _radial_tanh_derivatives_tl(vx * vx + vy * vy + vz * vz, eps)
        c = 2.0 * gp * (vx * dyx + vy * dyy + vz * dyz)
        tl.store(dv_ptr + offs * 3 + 0, g * dyx + c * vx, mask=mask)
        tl.store(dv_ptr + offs * 3 + 1, g * dyy + c * vy, mask=mask)
        tl.store(dv_ptr + offs * 3 + 2, g * dyz + c * vz, mask=mask)

    @triton.jit
    def _radial_tanh_bwd2_kernel(u_ptr, dy_ptr, v_ptr, ddy_ptr, dv2_ptr, eps, N_vecs, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N_vecs
        vx = tl.load(v_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        vy = tl.load(v_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        vz = tl.load(v_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        dyx = tl.load(dy_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        dyy = tl.load(dy_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        dyz = tl.load(dy_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        ux = tl.load(u_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        uy = tl.load(u_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        uz = tl.load(u_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        g, gp, gpp = _radial_tanh_derivatives_tl(vx * vx + vy * vy + vz * vz, eps)
        v_dy = vx * dyx + vy * dyy + vz * dyz
        v_u = vx * ux + vy * uy + vz * uz
        dy_u = dyx * ux + dyy * uy + dyz * uz
        cu = 2.0 * gp * v_u
        tl.store(ddy_ptr + offs * 3 + 0, g * ux + cu * vx, mask=mask)
        tl.store(ddy_ptr + offs * 3 + 1, g * uy + cu * vy, mask=mask)
        tl.store(ddy_ptr + offs * 3 + 2, g * uz + cu * vz, mask=mask)
        c_gp = 2.0 * gp
        c_v = c_gp * dy_u + 4.0 * gpp * v_dy * v_u
        tl.store(dv2_ptr + offs * 3 + 0, c_gp * (v_u * dyx + v_dy * ux) + c_v * vx, mask=mask)
        tl.store(dv2_ptr + offs * 3 + 1, c_gp * (v_u * dyy + v_dy * uy) + c_v * vy, mask=mask)
        tl.store(dv2_ptr + offs * 3 + 2, c_gp * (v_u * dyz + v_dy * uz) + c_v * vz, mask=mask)

    @triton.jit
    def _c3_cutoff_derivs_tl(x):
        inside = x < 1.0
        xc = tl.where(inside, x, 1.0)
        x2 = xc * xc
        x3 = x2 * xc
        x4 = x2 * x2
        omx = 1.0 - xc
        omx2 = omx * omx
        u_lo = 1.0 - x4 * (35.0 - xc * (84.0 - xc * (70.0 - 20.0 * xc)))
        u_hi = (omx2 * omx2) * (1.0 + xc * (4.0 + xc * (10.0 + 20.0 * xc)))
        u = tl.where(xc < 0.5, u_lo, u_hi)
        du = -140.0 * x3 * (omx2 * omx)
        d2u = -420.0 * x2 * omx2 * (1.0 - 2.0 * xc)
        return tl.where(inside, u, 0.0), tl.where(inside, du, 0.0), tl.where(inside, d2u, 0.0)

    @triton.jit
    def _c3_cutoff_fwd_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m, other=1.0).to(tl.float32)
        u, _, _ = _c3_cutoff_derivs_tl(x)
        tl.store(y_ptr + offs, u, mask=m)

    @triton.jit
    def _c3_cutoff_bwd1_kernel(dy_ptr, x_ptr, dx_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m, other=1.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        _, du, _ = _c3_cutoff_derivs_tl(x)
        tl.store(dx_ptr + offs, dy * du, mask=m)

    @triton.jit
    def _c3_cutoff_bwd2_kernel(ddx_ptr, dy_ptr, x_ptr, ddy_ptr, dx2_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(x_ptr + offs, mask=m, other=1.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ddx = tl.load(ddx_ptr + offs, mask=m, other=0.0).to(tl.float32)
        _, du, d2u = _c3_cutoff_derivs_tl(x)
        tl.store(ddy_ptr + offs, ddx * du, mask=m)
        tl.store(dx2_ptr + offs, ddx * dy * d2u, mask=m)

    @triton.jit
    def _safe_sinc_derivs_tl(z):
        PI: tl.constexpr = 3.141592653589793
        pz = PI * z
        s = pz * pz
        near_f = s < 1e-4
        near_d = s < 0.05
        p_safe = tl.where(near_d, 1.0, pz)
        p_safe_f = tl.where(near_f, 1.0, pz)
        sn_f = tl.sin(p_safe_f)
        sn = tl.sin(p_safe)
        cs = tl.cos(p_safe)
        inv_p = 1.0 / p_safe
        inv_p2 = inv_p * inv_p
        f_far = sn_f / p_safe_f
        fp_far = (p_safe * cs - sn) * inv_p2
        fpp_far = ((2.0 - p_safe * p_safe) * sn - 2.0 * p_safe * cs) * (inv_p2 * inv_p)
        s2 = s * s
        s3 = s2 * s
        f_near = 1.0 - s * (1.0 / 6.0) + s2 * (1.0 / 120.0) - s3 * (1.0 / 5040.0)
        fp_near = pz * (-(1.0 / 3.0) + s * (1.0 / 30.0) - s2 * (1.0 / 840.0) + s3 * (1.0 / 45360.0))
        fpp_near = -(1.0 / 3.0) + s * (1.0 / 10.0) - s2 * (1.0 / 168.0) + s3 * (1.0 / 6480.0)
        return (
            tl.where(near_f, f_near, f_far),
            PI * tl.where(near_d, fp_near, fp_far),
            (PI * PI) * tl.where(near_d, fpp_near, fpp_far),
        )

    @triton.jit
    def _safe_sinc_fwd_kernel(z_ptr, y_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        z = tl.load(z_ptr + offs, mask=m, other=0.0).to(tl.float32)
        f, _, _ = _safe_sinc_derivs_tl(z)
        tl.store(y_ptr + offs, f, mask=m)

    @triton.jit
    def _safe_sinc_bwd1_kernel(dy_ptr, z_ptr, dz_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        z = tl.load(z_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        _, df, _ = _safe_sinc_derivs_tl(z)
        tl.store(dz_ptr + offs, dy * df, mask=m)

    @triton.jit
    def _safe_sinc_bwd2_kernel(ddz_ptr, dy_ptr, z_ptr, ddy_ptr, dz2_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        z = tl.load(z_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ddz = tl.load(ddz_ptr + offs, mask=m, other=0.0).to(tl.float32)
        _, df, d2f = _safe_sinc_derivs_tl(z)
        tl.store(ddy_ptr + offs, ddz * df, mask=m)
        tl.store(dz2_ptr + offs, ddz * dy * d2f, mask=m)

    @triton.jit
    def _sym_traceless_kernel(x_ptr, y_ptr, N_mats, C: tl.constexpr, BLOCK_C: tl.constexpr):
        row = tl.program_id(0)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        base = row * (9 * C) + offs_c
        m00 = tl.load(x_ptr + base + 0 * C, mask=mask_c, other=0.0).to(tl.float32)
        m01 = tl.load(x_ptr + base + 1 * C, mask=mask_c, other=0.0).to(tl.float32)
        m02 = tl.load(x_ptr + base + 2 * C, mask=mask_c, other=0.0).to(tl.float32)
        m10 = tl.load(x_ptr + base + 3 * C, mask=mask_c, other=0.0).to(tl.float32)
        m11 = tl.load(x_ptr + base + 4 * C, mask=mask_c, other=0.0).to(tl.float32)
        m12 = tl.load(x_ptr + base + 5 * C, mask=mask_c, other=0.0).to(tl.float32)
        m20 = tl.load(x_ptr + base + 6 * C, mask=mask_c, other=0.0).to(tl.float32)
        m21 = tl.load(x_ptr + base + 7 * C, mask=mask_c, other=0.0).to(tl.float32)
        m22 = tl.load(x_ptr + base + 8 * C, mask=mask_c, other=0.0).to(tl.float32)
        tr = (m00 + m11 + m22) * (1.0 / 3.0)
        s01 = 0.5 * (m01 + m10)
        s02 = 0.5 * (m02 + m20)
        s12 = 0.5 * (m12 + m21)
        tl.store(y_ptr + base + 0 * C, m00 - tr, mask=mask_c)
        tl.store(y_ptr + base + 1 * C, s01, mask=mask_c)
        tl.store(y_ptr + base + 2 * C, s02, mask=mask_c)
        tl.store(y_ptr + base + 3 * C, s01, mask=mask_c)
        tl.store(y_ptr + base + 4 * C, m11 - tr, mask=mask_c)
        tl.store(y_ptr + base + 5 * C, s12, mask=mask_c)
        tl.store(y_ptr + base + 6 * C, s02, mask=mask_c)
        tl.store(y_ptr + base + 7 * C, s12, mask=mask_c)
        tl.store(y_ptr + base + 8 * C, m22 - tr, mask=mask_c)

    @triton.jit
    def _erf_over_sqrt_derivs_tl(u):
        C_2_SQRTPI: tl.constexpr = 1.1283791670955126
        near_f = u <= 4e-4
        near_d = u <= 0.08
        u_safe_f = tl.where(near_f, 1.0, u)
        xf = tl.sqrt(u_safe_f)
        f_far = tl.extra.cuda.libdevice.erf(xf) / xf
        u_safe = tl.where(near_d, 1.0, u)
        x = tl.sqrt(u_safe)
        erf_x = tl.extra.cuda.libdevice.erf(x)
        exp_u = tl.exp(-u_safe)
        inv_u = 1.0 / u_safe
        inv_x = 1.0 / x
        fp_far = 0.5 * (C_2_SQRTPI * x * exp_u - erf_x) * inv_u * inv_x
        fpp_far = 0.25 * (3.0 * erf_x - C_2_SQRTPI * x * exp_u * (3.0 + 2.0 * u_safe)) * inv_u * inv_u * inv_x
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        f_near = C_2_SQRTPI * (1.0 - u * (1.0 / 3.0) + u2 * (1.0 / 10.0) - u3 * (1.0 / 42.0) + u4 * (1.0 / 216.0))
        fp_near = C_2_SQRTPI * (-(1.0 / 3.0) + u * (1.0 / 5.0) - u2 * (1.0 / 14.0) + u3 * (1.0 / 54.0) - u4 * (1.0 / 264.0))
        fpp_near = C_2_SQRTPI * ((1.0 / 5.0) - u * (1.0 / 7.0) + u2 * (1.0 / 18.0) - u3 * (1.0 / 66.0) + u4 * (1.0 / 312.0))
        return tl.where(near_f, f_near, f_far), tl.where(near_d, fp_near, fp_far), tl.where(near_d, fpp_near, fpp_far)

    @triton.jit
    def _erf_over_sqrt_fwd_kernel(u_ptr, y_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        f, _, _ = _erf_over_sqrt_derivs_tl(u)
        tl.store(y_ptr + offs, f, mask=m)

    @triton.jit
    def _erf_over_sqrt_bwd1_kernel(dy_ptr, u_ptr, du_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        _, fp, _ = _erf_over_sqrt_derivs_tl(u)
        tl.store(du_ptr + offs, dy * fp, mask=m)

    @triton.jit
    def _erf_over_sqrt_bwd2_kernel(ddu_ptr, dy_ptr, u_ptr, ddy_ptr, du2_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ddu = tl.load(ddu_ptr + offs, mask=m, other=0.0).to(tl.float32)
        _, fp, fpp = _erf_over_sqrt_derivs_tl(u)
        tl.store(ddy_ptr + offs, ddu * fp, mask=m)
        tl.store(du2_ptr + offs, ddu * dy * fpp, mask=m)

    @triton.jit
    def _swiglu_fwd_kernel(g_ptr, v_ptr, y_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        tl.store(y_ptr + offs, (g * sig) * v, mask=m)

    @triton.jit
    def _swiglu_bwd1_kernel(dy_ptr, g_ptr, v_ptr, dg_ptr, dv_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        tl.store(dg_ptr + offs, dy * v * dsilu, mask=m)
        tl.store(dv_ptr + offs, dy * silu, mask=m)

    @triton.jit
    def _swiglu_bwd2_kernel(ddg_ptr, ddv_ptr, dy_ptr, g_ptr, v_ptr, ddy_ptr, dg2_ptr, dv2_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        ddg = tl.load(ddg_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ddv = tl.load(ddv_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        oms = 1.0 - sig
        silu = g * sig
        dsilu = sig * (1.0 + g * oms)
        d2silu = sig * oms * (2.0 + g * (1.0 - 2.0 * sig))
        tl.store(ddy_ptr + offs, ddg * v * dsilu + ddv * silu, mask=m)
        tl.store(dg2_ptr + offs, dy * (ddg * v * d2silu + ddv * dsilu), mask=m)
        tl.store(dv2_ptr + offs, dy * ddg * dsilu, mask=m)

    @triton.jit
    def _edge_node_swiglu_fwd_kernel(
        eg_ptr, seg0, ev_ptr, sev0, ngs_ptr, sngs0, ngd_ptr, sngd0, nvs_ptr, snvs0, nvd_ptr, snvd0,
        src_ptr, dst_ptr, y_ptr,
        D: tl.constexpr, HAS_NVS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        eg = tl.load(eg_ptr + e * seg0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ev = tl.load(ev_ptr + e * sev0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ngs = tl.load(ngs_ptr + s * sngs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ngd = tl.load(ngd_ptr + d * sngd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nvd = tl.load(nvd_ptr + d * snvd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g = eg + ngs + ngd
        if HAS_NVS:
            v = ev + tl.load(nvs_ptr + s * snvs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32) + nvd
        else:
            v = ev + nvd
        sig = tl.sigmoid(g)
        tl.store(y_ptr + e * D + offs_d, (g * sig) * v, mask=mask_d)

    @triton.jit
    def _edge_node_swiglu_bwd1_edge_kernel(
        dy_ptr, sdy0, eg_ptr, seg0, ev_ptr, sev0, ngs_ptr, sngs0, ngd_ptr, sngd0, nvs_ptr, snvs0, nvd_ptr, snvd0,
        src_ptr, dst_ptr, dg_ptr, dv_ptr,
        D: tl.constexpr, HAS_NVS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        dy = tl.load(dy_ptr + e * sdy0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        eg = tl.load(eg_ptr + e * seg0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ev = tl.load(ev_ptr + e * sev0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ngs = tl.load(ngs_ptr + s * sngs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ngd = tl.load(ngd_ptr + d * sngd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nvd = tl.load(nvd_ptr + d * snvd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g = eg + ngs + ngd
        if HAS_NVS:
            v = ev + tl.load(nvs_ptr + s * snvs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32) + nvd
        else:
            v = ev + nvd
        sig = tl.sigmoid(g)
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        tl.store(dg_ptr + e * D + offs_d, dy * v * dsilu, mask=mask_d)
        tl.store(dv_ptr + e * D + offs_d, dy * silu, mask=mask_d)

    @triton.jit
    def _edge_node_swiglu_bwd2_edge_kernel(
        d_deg_ptr, d_dev_ptr, d_dngs_ptr, d_dngd_ptr, d_dnvs_ptr, d_dnvd_ptr,
        dy_ptr, eg_ptr, ev_ptr, ngs_ptr, ngd_ptr, nvs_ptr, nvd_ptr,
        src_ptr, dst_ptr, grad_dy_ptr, grad_g_ptr, grad_v_ptr,
        D: tl.constexpr, HAS_NVS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        dy = tl.load(dy_ptr + e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        eg = tl.load(eg_ptr + e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ev = tl.load(ev_ptr + e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ngs = tl.load(ngs_ptr + s * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ngd = tl.load(ngd_ptr + d * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nvd = tl.load(nvd_ptr + d * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        d_dg = (
            tl.load(d_deg_ptr + e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            + tl.load(d_dngs_ptr + s * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            + tl.load(d_dngd_ptr + d * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        )
        d_dv = (
            tl.load(d_dev_ptr + e * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            + tl.load(d_dnvd_ptr + d * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        )
        g = eg + ngs + ngd
        if HAS_NVS:
            v = ev + tl.load(nvs_ptr + s * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) + nvd
            d_dv = d_dv + tl.load(d_dnvs_ptr + s * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            v = ev + nvd
        sig = tl.sigmoid(g)
        oms = 1.0 - sig
        silu = g * sig
        dsilu = sig * (1.0 + g * oms)
        d2silu = sig * oms * (2.0 + g * (1.0 - 2.0 * sig))
        tl.store(grad_dy_ptr + e * D + offs_d, d_dv * silu + d_dg * v * dsilu, mask=mask_d)
        tl.store(grad_g_ptr + e * D + offs_d, dy * (d_dg * v * d2silu + d_dv * dsilu), mask=mask_d)
        tl.store(grad_v_ptr + e * D + offs_d, dy * d_dg * dsilu, mask=mask_d)

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr, gamma_ptr, y_ptr, D: tl.constexpr, C: tl.constexpr, eps, linear_mix, HAS_MIX: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        inv_rms = tl.rsqrt(ms + eps)
        scale = ((1.0 - linear_mix) * inv_rms + linear_mix) if HAS_MIX else inv_rms
        gam = tl.load(gamma_ptr + (offs % C), mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * D + offs, (x * scale) * gam, mask=mask)

    @triton.jit
    def _rms_norm_bwd1_kernel(
        dy_ptr, x_ptr, gamma_ptr, dx_ptr, dgamma_part_ptr,
        D: tl.constexpr, C: tl.constexpr, eps, linear_mix, HAS_MIX: tl.constexpr, BLOCK_D: tl.constexpr,
        COMPUTE_DGAM: tl.constexpr = True,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        gam = tl.load(gamma_ptr + (offs % C), mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        inv1 = tl.rsqrt(ms + eps)
        om = (1.0 - linear_mix) if HAS_MIX else 1.0
        s = (om * inv1 + linear_mix) if HAS_MIX else inv1
        coef = -om * (inv1 * inv1 * inv1) / D
        g = dy * gam
        p = tl.sum(x * g, axis=0)
        tl.store(dx_ptr + row * D + offs, s * g + (coef * p) * x, mask=mask)
        if COMPUTE_DGAM:
            tl.store(dgamma_part_ptr + row * D + offs, (x * dy) * s, mask=mask)

    @triton.jit
    def _rms_norm_bwd2_kernel(
        u_ptr, w_ptr, dy_ptr, x_ptr, gamma_ptr, ddy_ptr, dx2_ptr, dgam2_part_ptr,
        D: tl.constexpr, C: tl.constexpr, eps, linear_mix, HAS_MIX: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        c_idx = offs % C
        gam = tl.load(gamma_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        inv1 = tl.rsqrt(ms + eps)
        inv2 = inv1 * inv1
        inv3 = inv1 * inv2
        om = (1.0 - linear_mix) if HAS_MIX else 1.0
        s = (om * inv1 + linear_mix) if HAS_MIX else inv1
        c1 = -om * inv3 / D
        c2 = (3.0 * om * inv3 * inv2) / (D * D)
        g = dy * gam
        h = dy * w
        p = tl.sum(x * g, axis=0)
        q = tl.sum(x * u, axis=0)
        rk = tl.sum(g * u + x * h, axis=0)
        su_q = s * u + (c1 * q) * x
        tl.store(ddy_ptr + row * D + offs, gam * su_q + (w * x) * s, mask=mask)
        tl.store(dx2_ptr + row * D + offs, c1 * (q * g + rk * x + p * u) + (c2 * p * q) * x + s * h, mask=mask)
        tl.store(dgam2_part_ptr + row * D + offs, dy * su_q, mask=mask)


    @triton.jit
    def _block4_rms_fwd_kernel(
        x_ptr, y_ptr,
        gs_ptr, gg_ptr, gv_ptr, gq_ptr,
        D_TOT: tl.constexpr,
        S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
        eps_s, eps_g, eps_v, eps_q,
        lm_s, lm_g, lm_v, lm_q,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D_TOT
        x = tl.load(x_ptr + row * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        x2 = x * x

        m0 = offs < S0
        m1 = (offs >= S0) & (offs < S1)
        m2 = (offs >= S1) & (offs < S2)
        m3 = (offs >= S2) & m

        ms_s = tl.sum(tl.where(m0, x2, 0.0), axis=0) / DS
        ms_g = tl.sum(tl.where(m1, x2, 0.0), axis=0) / 3.0
        ms_v = tl.sum(tl.where(m2, x2, 0.0), axis=0) / DV
        ms_q = tl.sum(tl.where(m3, x2, 0.0), axis=0) / DQ

        sc_s = (1.0 - lm_s) * tl.rsqrt(ms_s + eps_s) + lm_s
        sc_g = (1.0 - lm_g) * tl.rsqrt(ms_g + eps_g) + lm_g
        sc_v = (1.0 - lm_v) * tl.rsqrt(ms_v + eps_v) + lm_v
        sc_q = (1.0 - lm_q) * tl.rsqrt(ms_q + eps_q) + lm_q

        sc = tl.where(m0, sc_s, tl.where(m1, sc_g, tl.where(m2, sc_v, sc_q)))
        gam = tl.where(
            m0,
            tl.load(gs_ptr + tl.minimum(offs, DS - 1)).to(tl.float32),
            tl.where(
                m1,
                tl.load(gg_ptr + tl.minimum(tl.maximum(offs - S0, 0), 2)).to(tl.float32),
                tl.where(
                    m2,
                    tl.load(gv_ptr + tl.minimum(tl.maximum(offs - S1, 0), DV - 1)).to(tl.float32),
                    tl.load(gq_ptr + tl.minimum(tl.maximum(offs - S2, 0), DQ - 1)).to(tl.float32),
                ),
            ),
        )
        tl.store(y_ptr + row * D_TOT + offs, (x * sc) * gam, mask=m)

    @triton.jit
    def _strided_csr_mul_scatter_fwd_kernel(
        a_ptr, sa0, sa1, sa2,       # (E or M, K, Ca), sa2=0 when CA_ONE
        b_ptr, sb0, sb1, sb2,       # (E, Kb, C), sb1=0 when KB_ONE
        src_row_ptr,                # (M + 1,) int32
        dst_idx_ptr,                # (E,) int64 if A_IS_NODE
        out_ptr,                    # (M, K, C) contiguous
        K: tl.constexpr,
        C: tl.constexpr,
        A_IS_NODE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_kc = tl.program_id(1)
        ncb = tl.cdiv(C, BLOCK_C)
        k = pid_kc // ncb
        offs_c = (pid_kc % ncb) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        start = tl.load(src_row_ptr + pid_m)
        end = tl.load(src_row_ptr + pid_m + 1)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        a_k_c = k * sa1 + offs_c * sa2
        b_k_c = k * sb1 + offs_c * sb2
        for e in range(start, end):
            ar = tl.load(dst_idx_ptr + e) if A_IS_NODE else e
            av = tl.load(a_ptr + ar * sa0 + a_k_c, mask=mc, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + e * sb0 + b_k_c, mask=mc, other=0.0).to(tl.float32)
            acc += av * bv

        tl.store(out_ptr + (pid_m * K + k) * C + offs_c, acc, mask=mc)


    @triton.jit
    def _strided_csr_addcmul_scatter_kernel(
        a1_ptr, sa10, sa11, sa12,
        b1_ptr, sb10, sb11, sb12,
        a2_ptr, sa20, sa21, sa22,
        b2_ptr, sb20, sb21, sb22,
        src_row_ptr,
        dst_idx_ptr,
        out_ptr,
        K: tl.constexpr,
        C: tl.constexpr,
        A_IS_NODE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_kc = tl.program_id(1)
        ncb = tl.cdiv(C, BLOCK_C)
        k = pid_kc // ncb
        offs_c = (pid_kc % ncb) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        start = tl.load(src_row_ptr + pid_m)
        end = tl.load(src_row_ptr + pid_m + 1)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        o_a1 = k * sa11 + offs_c * sa12
        o_b1 = k * sb11 + offs_c * sb12
        o_a2 = k * sa21 + offs_c * sa22
        o_b2 = k * sb21 + offs_c * sb22
        for e in range(start, end):
            ar = tl.load(dst_idx_ptr + e) if A_IS_NODE else e
            v1 = tl.load(a1_ptr + ar * sa10 + o_a1, mask=mc, other=0.0).to(tl.float32)
            w1 = tl.load(b1_ptr + e * sb10 + o_b1, mask=mc, other=0.0).to(tl.float32)
            v2 = tl.load(a2_ptr + ar * sa20 + o_a2, mask=mc, other=0.0).to(tl.float32)
            w2 = tl.load(b2_ptr + e * sb20 + o_b2, mask=mc, other=0.0).to(tl.float32)
            acc += v1 * w1 + v2 * w2

        tl.store(out_ptr + (pid_m * K + k) * C + offs_c, acc, mask=mc)


    @triton.jit
    def _strided_mul_scatter_edge_bwd_kernel(
        g_ptr, sg0, sg1, sg2,       # grad_out: (M, K, C)
        a_ptr, sa0, sa1, sa2,       # (E, K, Ca), sa2=0 when CA_ONE
        b_ptr, sb0, sb1, sb2,       # (E, Kb, C), sb1=0 when KB_ONE
        src_idx_ptr,                # (E,) int64
        da_ptr,                     # (E, K, Ca) contiguous
        db_ptr,                     # (E, Kb, C) contiguous
        K: tl.constexpr,
        C: tl.constexpr,
        CA_ONE: tl.constexpr,
        KB_ONE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # Each program handles 1 edge e across all k=0..K-1 and a single BLOCK_C >= C (since C <= 64 in v10!)
        e = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mc = offs_c < C
        s = tl.load(src_idx_ptr + e)

        db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in range(K):
            gv = tl.load(g_ptr + s * sg0 + k * sg1 + offs_c * sg2, mask=mc, other=0.0).to(tl.float32)
            av = tl.load(a_ptr + e * sa0 + k * sa1 + offs_c * sa2, mask=mc, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + e * sb0 + k * sb1 + offs_c * sb2, mask=mc, other=0.0).to(tl.float32)

            gb = gv * bv
            if CA_ONE:
                tl.store(da_ptr + e * K + k, tl.sum(gb, axis=0))
            else:
                tl.store(da_ptr + (e * K + k) * C + offs_c, gb, mask=mc)

            ga = gv * av
            if KB_ONE:
                db_acc += ga
            else:
                tl.store(db_ptr + (e * K + k) * C + offs_c, ga, mask=mc)

        if KB_ONE:
            tl.store(db_ptr + e * C + offs_c, db_acc, mask=mc)


    @triton.jit
    def _strided_node_mul_scatter_bwd_da_kernel(
        g_ptr, sg0, sg1, sg2,       # grad_out: (M, K, C)
        b_ptr, sb0, sb1, sb2,       # b_edge: (E, Kb, C)
        src_idx_ptr,                # (E,) int64
        dst_row_ptr,                # (M + 1,) int32
        dst_perm_ptr,               # (E,) int32
        da_ptr,                     # (M, K, Ca) contiguous
        K: tl.constexpr,
        C: tl.constexpr,
        CA_ONE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        j = tl.program_id(0)
        k = tl.program_id(1)
        offs_c = tl.arange(0, BLOCK_C)
        mc = offs_c < C

        start = tl.load(dst_row_ptr + j)
        end = tl.load(dst_row_ptr + j + 1)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_kc = k * sg1 + offs_c * sg2
        b_kc = k * sb1 + offs_c * sb2
        for r in range(start, end):
            e = tl.load(dst_perm_ptr + r)
            i = tl.load(src_idx_ptr + e)
            gv = tl.load(g_ptr + i * sg0 + g_kc, mask=mc, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + e * sb0 + b_kc, mask=mc, other=0.0).to(tl.float32)
            acc += gv * bv

        if CA_ONE:
            tl.store(da_ptr + j * K + k, tl.sum(acc, axis=0))
        else:
            tl.store(da_ptr + (j * K + k) * C + offs_c, acc, mask=mc)


    @triton.jit
    def _strided_node_mul_scatter_bwd_db_kernel(
        g_ptr, sg0, sg1, sg2,       # grad_out: (M, K, C)
        a_ptr, sa0, sa1, sa2,       # a_node: (M, K, Ca)
        src_idx_ptr,                # (E,) int64
        dst_idx_ptr,                # (E,) int64
        db_ptr,                     # (E, Kb, C) contiguous
        K: tl.constexpr,
        C: tl.constexpr,
        KB_ONE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mc = offs_c < C
        i = tl.load(src_idx_ptr + e)
        j = tl.load(dst_idx_ptr + e)

        db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in range(K):
            gv = tl.load(g_ptr + i * sg0 + k * sg1 + offs_c * sg2, mask=mc, other=0.0).to(tl.float32)
            av = tl.load(a_ptr + j * sa0 + k * sa1 + offs_c * sa2, mask=mc, other=0.0).to(tl.float32)
            ga = gv * av
            if KB_ONE:
                db_acc += ga
            else:
                tl.store(db_ptr + (e * K + k) * C + offs_c, ga, mask=mc)

        if KB_ONE:
            tl.store(db_ptr + e * C + offs_c, db_acc, mask=mc)

    @triton.jit
    def _strided_edge_dot_fwd_kernel(
        a_ptr, sa0, sa1, sa2,       # (M, K, C)
        b_ptr, sb0, sb1, sb2,       # (M or E, K, Cb), sb2=0 when CB_ONE
        src_idx_ptr,                # (E,) int64
        dst_idx_ptr,                # (E,) int64 (unused if B_IS_EDGE)
        out_ptr,                    # (E, C) contiguous
        K: tl.constexpr,
        C: tl.constexpr,
        B_IS_EDGE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        s = tl.load(src_idx_ptr + e)
        br = e if B_IS_EDGE else tl.load(dst_idx_ptr + e)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in range(K):
            av = tl.load(a_ptr + s * sa0 + k * sa1 + offs_c * sa2, mask=mc, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + br * sb0 + k * sb1 + offs_c * sb2, mask=mc, other=0.0).to(tl.float32)
            acc += av * bv
        tl.store(out_ptr + e * C + offs_c, acc, mask=mc)


    @triton.jit
    def _strided_edge_dot_bwd2_dgrad_kernel(
        a1_ptr, sa10, sa11, sa12,
        b1_ptr, sb10, sb11, sb12,
        a2_ptr, sa20, sa21, sa22,
        b2_ptr, sb20, sb21, sb22,
        src_idx_ptr,
        dst_idx_ptr,
        out_ptr,                    # (E, C)
        K: tl.constexpr,
        C: tl.constexpr,
        B_IS_EDGE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        s = tl.load(src_idx_ptr + e)
        br = e if B_IS_EDGE else tl.load(dst_idx_ptr + e)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in range(K):
            v1 = tl.load(a1_ptr + s * sa10 + k * sa11 + offs_c * sa12, mask=mc, other=0.0).to(tl.float32)
            w1 = tl.load(b1_ptr + br * sb10 + k * sb11 + offs_c * sb12, mask=mc, other=0.0).to(tl.float32)
            v2 = tl.load(a2_ptr + s * sa20 + k * sa21 + offs_c * sa22, mask=mc, other=0.0).to(tl.float32)
            w2 = tl.load(b2_ptr + br * sb20 + k * sb21 + offs_c * sb22, mask=mc, other=0.0).to(tl.float32)
            acc += v1 * w1 + v2 * w2
        tl.store(out_ptr + e * C + offs_c, acc, mask=mc)


    @triton.jit
    def _strided_edge_dot_bwd_node_kernel(
        g_ptr, sg0, sg1,            # grad_out: (E, C)
        other_ptr, so0, so1, so2,   # other: (M or E, K, Cb), so2=0 when CB_ONE
        row_ptr,                    # (M + 1,) int32
        perm_ptr,                   # (E,) int32 if USE_PERM
        other_idx_ptr,              # (E,) int64 if OTHER_IS_NODE
        dn_ptr, sdn0, sdn1, sdn2,   # output (M, K, C) (may be transposed view for qk!)
        K: tl.constexpr,
        C: tl.constexpr,
        USE_PERM: tl.constexpr,
        OTHER_IS_NODE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        m = tl.program_id(0)
        k = tl.program_id(1)
        offs_c = tl.arange(0, BLOCK_C)
        mc = offs_c < C

        start = tl.load(row_ptr + m)
        end = tl.load(row_ptr + m + 1)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        o_kc = k * so1 + offs_c * so2
        g_c = offs_c * sg1
        for r in range(start, end):
            e = tl.load(perm_ptr + r) if USE_PERM else r
            orow = tl.load(other_idx_ptr + e) if OTHER_IS_NODE else e
            gv = tl.load(g_ptr + e * sg0 + g_c, mask=mc, other=0.0).to(tl.float32)
            ov = tl.load(other_ptr + orow * so0 + o_kc, mask=mc, other=0.0).to(tl.float32)
            acc += gv * ov

        tl.store(dn_ptr + m * sdn0 + k * sdn1 + offs_c * sdn2, acc, mask=mc)


    @triton.jit
    def _strided_node_edge_dot_bwd_dbedge_kernel(
        g_ptr, sg0, sg1,            # grad_out: (E, C)
        a_ptr, sa0, sa1, sa2,       # a_node: (M, K, C)
        idx_ptr,                    # (E,) int64
        db_ptr,                     # (E, K, Cb) contiguous
        E,
        K: tl.constexpr,
        C: tl.constexpr,
        CB_ONE: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        offs_e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)[:, None]
        offs_c = tl.arange(0, BLOCK_C)[None, :]
        me_1d = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)) < E
        mc = (offs_e < E) & (offs_c < C)
        s = tl.load(idx_ptr + offs_e, mask=(offs_e < E), other=0)
        gv = tl.load(g_ptr + offs_e * sg0 + offs_c * sg1, mask=mc, other=0.0).to(tl.float32)

        for k in tl.static_range(0, K):
            av = tl.load(a_ptr + s * sa0 + k * sa1 + offs_c * sa2, mask=mc, other=0.0).to(tl.float32)
            ga = gv * av
            if CB_ONE:
                e_1d = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
                tl.store(db_ptr + e_1d * K + k, tl.sum(ga, axis=1), mask=me_1d)
            else:
                tl.store(db_ptr + (offs_e * K + k) * C + offs_c, ga, mask=mc)

    @triton.jit
    def _csr_outer3x3_fwd_kernel(
        a_ptr, sa0, sa1, sa2,       # (E or M, 3, C)
        b_ptr, sb0, sb1, sb2,       # (E, 3, C)
        src_row_ptr,                # (M + 1,) int32
        dst_idx_ptr,                # (E,) int64 if A_IS_NODE
        out_ptr,                    # (M, 9, C) contiguous
        C: tl.constexpr,
        A_IS_NODE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        i = tl.program_id(0)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C

        start = tl.load(src_row_ptr + i)
        end = tl.load(src_row_ptr + i + 1)

        m00 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m01 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m02 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m10 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m11 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m12 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m20 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m21 = tl.zeros([BLOCK_C], dtype=tl.float32)
        m22 = tl.zeros([BLOCK_C], dtype=tl.float32)

        ac = offs_c * sa2
        bc = offs_c * sb2
        for e in range(start, end):
            ar = tl.load(dst_idx_ptr + e) if A_IS_NODE else e
            abase = ar * sa0 + ac
            bbase = e * sb0 + bc
            a0 = tl.load(a_ptr + abase + 0 * sa1, mask=mc, other=0.0).to(tl.float32)
            a1 = tl.load(a_ptr + abase + 1 * sa1, mask=mc, other=0.0).to(tl.float32)
            a2 = tl.load(a_ptr + abase + 2 * sa1, mask=mc, other=0.0).to(tl.float32)
            b0 = tl.load(b_ptr + bbase + 0 * sb1, mask=mc, other=0.0).to(tl.float32)
            b1 = tl.load(b_ptr + bbase + 1 * sb1, mask=mc, other=0.0).to(tl.float32)
            b2 = tl.load(b_ptr + bbase + 2 * sb1, mask=mc, other=0.0).to(tl.float32)
            m00 += a0 * b0; m01 += a0 * b1; m02 += a0 * b2
            m10 += a1 * b0; m11 += a1 * b1; m12 += a1 * b2
            m20 += a2 * b0; m21 += a2 * b1; m22 += a2 * b2

        obase = i * (9 * C) + offs_c
        tl.store(out_ptr + obase + 0 * C, m00, mask=mc)
        tl.store(out_ptr + obase + 1 * C, m01, mask=mc)
        tl.store(out_ptr + obase + 2 * C, m02, mask=mc)
        tl.store(out_ptr + obase + 3 * C, m10, mask=mc)
        tl.store(out_ptr + obase + 4 * C, m11, mask=mc)
        tl.store(out_ptr + obase + 5 * C, m12, mask=mc)
        tl.store(out_ptr + obase + 6 * C, m20, mask=mc)
        tl.store(out_ptr + obase + 7 * C, m21, mask=mc)
        tl.store(out_ptr + obase + 8 * C, m22, mask=mc)


    @triton.jit
    def _csr_outer3x3_bwd_edge_kernel(
        g_ptr, sg0, sg1, sg2,       # grad_out: (M, 9, C)
        a_ptr, sa0, sa1, sa2,       # (E or M, 3, C)
        b_ptr, sb0, sb1, sb2,       # (E, 3, C)
        src_idx_ptr,                # (E,) int64
        dst_idx_ptr,                # (E,) int64 if A_IS_NODE
        da_edge_ptr,                # (E, 3, C) if not A_IS_NODE else unused
        db_ptr,                     # (E, 3, C) contiguous
        C: tl.constexpr,
        A_IS_NODE: tl.constexpr,
        WRITE_DA_EDGE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mc = offs_c < C
        i = tl.load(src_idx_ptr + e)
        ar = tl.load(dst_idx_ptr + e) if A_IS_NODE else e

        gbase = i * sg0 + offs_c * sg2
        g00 = tl.load(g_ptr + gbase + 0 * sg1, mask=mc, other=0.0).to(tl.float32)
        g01 = tl.load(g_ptr + gbase + 1 * sg1, mask=mc, other=0.0).to(tl.float32)
        g02 = tl.load(g_ptr + gbase + 2 * sg1, mask=mc, other=0.0).to(tl.float32)
        g10 = tl.load(g_ptr + gbase + 3 * sg1, mask=mc, other=0.0).to(tl.float32)
        g11 = tl.load(g_ptr + gbase + 4 * sg1, mask=mc, other=0.0).to(tl.float32)
        g12 = tl.load(g_ptr + gbase + 5 * sg1, mask=mc, other=0.0).to(tl.float32)
        g20 = tl.load(g_ptr + gbase + 6 * sg1, mask=mc, other=0.0).to(tl.float32)
        g21 = tl.load(g_ptr + gbase + 7 * sg1, mask=mc, other=0.0).to(tl.float32)
        g22 = tl.load(g_ptr + gbase + 8 * sg1, mask=mc, other=0.0).to(tl.float32)

        abase = ar * sa0 + offs_c * sa2
        a0 = tl.load(a_ptr + abase + 0 * sa1, mask=mc, other=0.0).to(tl.float32)
        a1 = tl.load(a_ptr + abase + 1 * sa1, mask=mc, other=0.0).to(tl.float32)
        a2 = tl.load(a_ptr + abase + 2 * sa1, mask=mc, other=0.0).to(tl.float32)

        db0 = g00 * a0 + g10 * a1 + g20 * a2
        db1 = g01 * a0 + g11 * a1 + g21 * a2
        db2 = g02 * a0 + g12 * a1 + g22 * a2
        ebase = e * (3 * C) + offs_c
        tl.store(db_ptr + ebase + 0 * C, db0, mask=mc)
        tl.store(db_ptr + ebase + 1 * C, db1, mask=mc)
        tl.store(db_ptr + ebase + 2 * C, db2, mask=mc)

        if WRITE_DA_EDGE:
            bbase = e * sb0 + offs_c * sb2
            b0 = tl.load(b_ptr + bbase + 0 * sb1, mask=mc, other=0.0).to(tl.float32)
            b1 = tl.load(b_ptr + bbase + 1 * sb1, mask=mc, other=0.0).to(tl.float32)
            b2 = tl.load(b_ptr + bbase + 2 * sb1, mask=mc, other=0.0).to(tl.float32)
            da0 = g00 * b0 + g01 * b1 + g02 * b2
            da1 = g10 * b0 + g11 * b1 + g12 * b2
            da2 = g20 * b0 + g21 * b1 + g22 * b2
            tl.store(da_edge_ptr + ebase + 0 * C, da0, mask=mc)
            tl.store(da_edge_ptr + ebase + 1 * C, da1, mask=mc)
            tl.store(da_edge_ptr + ebase + 2 * C, da2, mask=mc)


    @triton.jit
    def _csr_outer3x3_bwd_danode_kernel(
        g_ptr, sg0, sg1, sg2,       # grad_out: (M, 9, C)
        b_ptr, sb0, sb1, sb2,       # (E, 3, C)
        src_idx_ptr,                # (E,) int64
        dst_row_ptr,                # (M + 1,) int32
        dst_perm_ptr,               # (E,) int32
        da_node_ptr,                # (M, 3, C) contiguous
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        j = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        mc = offs_c < C
        start = tl.load(dst_row_ptr + j)
        end = tl.load(dst_row_ptr + j + 1)

        da0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        da1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        da2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        gc = offs_c * sg2
        bc = offs_c * sb2
        for r in range(start, end):
            e = tl.load(dst_perm_ptr + r)
            i = tl.load(src_idx_ptr + e)
            gbase = i * sg0 + gc
            bbase = e * sb0 + bc
            b0 = tl.load(b_ptr + bbase + 0 * sb1, mask=mc, other=0.0).to(tl.float32)
            b1 = tl.load(b_ptr + bbase + 1 * sb1, mask=mc, other=0.0).to(tl.float32)
            b2 = tl.load(b_ptr + bbase + 2 * sb1, mask=mc, other=0.0).to(tl.float32)
            da0 += tl.load(g_ptr + gbase + 0 * sg1, mask=mc, other=0.0).to(tl.float32) * b0 + tl.load(g_ptr + gbase + 1 * sg1, mask=mc, other=0.0).to(tl.float32) * b1 + tl.load(g_ptr + gbase + 2 * sg1, mask=mc, other=0.0).to(tl.float32) * b2
            da1 += tl.load(g_ptr + gbase + 3 * sg1, mask=mc, other=0.0).to(tl.float32) * b0 + tl.load(g_ptr + gbase + 4 * sg1, mask=mc, other=0.0).to(tl.float32) * b1 + tl.load(g_ptr + gbase + 5 * sg1, mask=mc, other=0.0).to(tl.float32) * b2
            da2 += tl.load(g_ptr + gbase + 6 * sg1, mask=mc, other=0.0).to(tl.float32) * b0 + tl.load(g_ptr + gbase + 7 * sg1, mask=mc, other=0.0).to(tl.float32) * b1 + tl.load(g_ptr + gbase + 8 * sg1, mask=mc, other=0.0).to(tl.float32) * b2

        obase = j * (3 * C) + offs_c
        tl.store(da_node_ptr + obase + 0 * C, da0, mask=mc)
        tl.store(da_node_ptr + obase + 1 * C, da1, mask=mc)
        tl.store(da_node_ptr + obase + 2 * C, da2, mask=mc)

    @triton.jit
    def _mh_edge_dot_fwd_kernel(
        a_ptr, sa0, sa1, sa2,       # (M, H, D)
        b_ptr, sb0, sb1, sb2,       # (M, H, D)
        src_ptr, dst_ptr,           # (E,) int64
        out_ptr,                    # (E, H) contiguous
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        md = offs_d < D
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        abase = s * sa0 + offs_d * sa2
        bbase = d * sb0 + offs_d * sb2
        for h in tl.static_range(0, H):
            av = tl.load(a_ptr + abase + h * sa1, mask=md, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + bbase + h * sb1, mask=md, other=0.0).to(tl.float32)
            tl.store(out_ptr + e * H + h, tl.sum(av * bv, axis=0))


    @triton.jit
    def _mh_edge_dot_bwd_node_kernel(
        g_ptr, sg0, sg1,            # (E, H)
        other_ptr, so0, so1, so2,   # (M, H, D)
        row_ptr, perm_ptr, other_idx_ptr,
        dn_ptr, sdn0, sdn1, sdn2,   # (M, H, D)
        H: tl.constexpr,
        D: tl.constexpr,
        USE_PERM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        h = tl.program_id(1)
        offs_d = tl.arange(0, BLOCK_D)
        md = offs_d < D

        start = tl.load(row_ptr + m)
        end = tl.load(row_ptr + m + 1)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        o_hd = h * so1 + offs_d * so2
        g_h = h * sg1
        for r in range(start, end):
            e = tl.load(perm_ptr + r) if USE_PERM else r
            orow = tl.load(other_idx_ptr + e)
            gv = tl.load(g_ptr + e * sg0 + g_h).to(tl.float32)
            ov = tl.load(other_ptr + orow * so0 + o_hd, mask=md, other=0.0).to(tl.float32)
            acc += gv * ov
        tl.store(dn_ptr + m * sdn0 + h * sdn1 + offs_d * sdn2, acc, mask=md)


    @triton.jit
    def _mh_edge_dot_bwd2_dgrad_kernel(
        a1_ptr, sa10, sa11, sa12,
        b1_ptr, sb10, sb11, sb12,
        a2_ptr, sa20, sa21, sa22,
        b2_ptr, sb20, sb21, sb22,
        src_ptr, dst_ptr,
        out_ptr,                    # (E, H)
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        md = offs_d < D
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        for h in tl.static_range(0, H):
            v1 = tl.load(a1_ptr + s * sa10 + h * sa11 + offs_d * sa12, mask=md, other=0.0).to(tl.float32)
            w1 = tl.load(b1_ptr + d * sb10 + h * sb11 + offs_d * sb12, mask=md, other=0.0).to(tl.float32)
            v2 = tl.load(a2_ptr + s * sa20 + h * sa21 + offs_d * sa22, mask=md, other=0.0).to(tl.float32)
            w2 = tl.load(b2_ptr + d * sb20 + h * sb21 + offs_d * sb22, mask=md, other=0.0).to(tl.float32)
            tl.store(out_ptr + e * H + h, tl.sum(v1 * w1 + v2 * w2, axis=0))


    @triton.jit
    def _edge_dot_bwd_node_k3_kernel(
        g_ptr, sg0, sg1,            # (E, C)
        other_ptr, so0, so1, so2,   # (M or E, 3, Cb)
        row_ptr, perm_ptr, other_idx_ptr,
        dn_ptr, sdn0, sdn1, sdn2,   # (M, 3, C)
        C: tl.constexpr,
        USE_PERM: tl.constexpr,
        OTHER_IS_NODE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        start = tl.load(row_ptr + m)
        end = tl.load(row_ptr + m + 1)

        acc0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        oc = offs_c * so2
        gc = offs_c * sg1
        for r in range(start, end):
            e = tl.load(perm_ptr + r) if USE_PERM else r
            orow = tl.load(other_idx_ptr + e) if OTHER_IS_NODE else e
            gv = tl.load(g_ptr + e * sg0 + gc, mask=mc, other=0.0).to(tl.float32)
            obase = orow * so0 + oc
            acc0 += gv * tl.load(other_ptr + obase + 0 * so1, mask=mc, other=0.0).to(tl.float32)
            acc1 += gv * tl.load(other_ptr + obase + 1 * so1, mask=mc, other=0.0).to(tl.float32)
            acc2 += gv * tl.load(other_ptr + obase + 2 * so1, mask=mc, other=0.0).to(tl.float32)

        dbase = m * sdn0 + offs_c * sdn2
        tl.store(dn_ptr + dbase + 0 * sdn1, acc0, mask=mc)
        tl.store(dn_ptr + dbase + 1 * sdn1, acc1, mask=mc)
        tl.store(dn_ptr + dbase + 2 * sdn1, acc2, mask=mc)


    @triton.jit
    def _edge_dot_bwd_node_k9_kernel(
        g_ptr, sg0, sg1,            # (E, C)
        other_ptr, so0, so1, so2,   # (M or E, 9, Cb)
        row_ptr, perm_ptr, other_idx_ptr,
        dn_ptr, sdn0, sdn1, sdn2,   # (M, 9, C)
        C: tl.constexpr,
        USE_PERM: tl.constexpr,
        OTHER_IS_NODE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        start = tl.load(row_ptr + m)
        end = tl.load(row_ptr + m + 1)

        a0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        a8 = tl.zeros([BLOCK_C], dtype=tl.float32)
        oc = offs_c * so2
        gc = offs_c * sg1
        for r in range(start, end):
            e = tl.load(perm_ptr + r) if USE_PERM else r
            orow = tl.load(other_idx_ptr + e) if OTHER_IS_NODE else e
            gv = tl.load(g_ptr + e * sg0 + gc, mask=mc, other=0.0).to(tl.float32)
            obase = orow * so0 + oc
            a0 += gv * tl.load(other_ptr + obase + 0 * so1, mask=mc, other=0.0).to(tl.float32)
            a1 += gv * tl.load(other_ptr + obase + 1 * so1, mask=mc, other=0.0).to(tl.float32)
            a2 += gv * tl.load(other_ptr + obase + 2 * so1, mask=mc, other=0.0).to(tl.float32)
            a3 += gv * tl.load(other_ptr + obase + 3 * so1, mask=mc, other=0.0).to(tl.float32)
            a4 += gv * tl.load(other_ptr + obase + 4 * so1, mask=mc, other=0.0).to(tl.float32)
            a5 += gv * tl.load(other_ptr + obase + 5 * so1, mask=mc, other=0.0).to(tl.float32)
            a6 += gv * tl.load(other_ptr + obase + 6 * so1, mask=mc, other=0.0).to(tl.float32)
            a7 += gv * tl.load(other_ptr + obase + 7 * so1, mask=mc, other=0.0).to(tl.float32)
            a8 += gv * tl.load(other_ptr + obase + 8 * so1, mask=mc, other=0.0).to(tl.float32)

        dbase = m * sdn0 + offs_c * sdn2
        tl.store(dn_ptr + dbase + 0 * sdn1, a0, mask=mc)
        tl.store(dn_ptr + dbase + 1 * sdn1, a1, mask=mc)
        tl.store(dn_ptr + dbase + 2 * sdn1, a2, mask=mc)
        tl.store(dn_ptr + dbase + 3 * sdn1, a3, mask=mc)
        tl.store(dn_ptr + dbase + 4 * sdn1, a4, mask=mc)
        tl.store(dn_ptr + dbase + 5 * sdn1, a5, mask=mc)
        tl.store(dn_ptr + dbase + 6 * sdn1, a6, mask=mc)
        tl.store(dn_ptr + dbase + 7 * sdn1, a7, mask=mc)
        tl.store(dn_ptr + dbase + 8 * sdn1, a8, mask=mc)

    @triton.jit
    def _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22):
        # Cofactors C of S. A = C^T / max(det(S), 1e-8) is the inverse above the floor.
        c00 = s11 * s22 - s12 * s21
        c01 = s12 * s20 - s10 * s22
        c02 = s10 * s21 - s11 * s20
        c10 = s02 * s21 - s01 * s22
        c11 = s00 * s22 - s02 * s20
        c12 = s01 * s20 - s00 * s21
        c20 = s01 * s12 - s02 * s11
        c21 = s02 * s10 - s00 * s12
        c22 = s00 * s11 - s01 * s10
        det = s00 * c00 + s01 * c01 + s02 * c02
        det_safe = tl.maximum(det, 1e-8)
        inv_d = 1.0 / det_safe
        # A_{ij} = C_{ji} * inv_d
        a00 = c00 * inv_d; a01 = c10 * inv_d; a02 = c20 * inv_d
        a10 = c01 * inv_d; a11 = c11 * inv_d; a12 = c21 * inv_d
        a20 = c02 * inv_d; a21 = c12 * inv_d; a22 = c22 * inv_d
        return det_safe, det < 1e-8, a00, a01, a02, a10, a11, a12, a20, a21, a22


    @triton.jit
    def _cofactor_jvp_tl(s, u):
        # Row-wise cross product rule for the 3x3 cofactor matrix.
        a, b, c, d, e, f, g, h, i = s
        A, B, C, D, E, F, G, H, I = u
        return (
            E*i + e*I - F*h - f*H, F*g + f*G - D*i - d*I, D*h + d*H - E*g - e*G,
            C*h + c*H - B*i - b*I, A*i + a*I - C*g - c*G, B*g + b*G - A*h - a*H,
            B*f + b*F - C*e - c*E, C*d + c*D - A*f - a*F, A*e + a*E - B*d - b*D,
        )

    @triton.jit
    def _solve_matrix_grad_tl(s, a, p, q, d, gp, gl, gt, floored):
        # Above the floor: gl A^T + gt I - (A^T gp) p^T.
        # Below: the denominator and log determinant are constant, but the
        # adjugate is still quadratic. Differentiate it without dividing by det.
        dx, dy, dz = d
        gpx, gpy, gpz = gp
        h = _cofactor_jvp_tl(s, (dx*gpx, dx*gpy, dx*gpz, dy*gpx, dy*gpy, dy*gpz, dz*gpx, dz*gpy, dz*gpz))
        out = ()
        for i in tl.static_range(3):
            for j in tl.static_range(3):
                diag = gt if i == j else 0.0
                exact = gl * a[3*j+i] + diag - q[i] * p[j]
                out += (tl.where(floored, h[3*i+j] * 1e8 + diag, exact),)
        return out

    @triton.jit
    def _spd3x3_solve_fwd_kernel(S_ptr, d_ptr, p_ptr, ldet_ptr, tr_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        sb = offs * 9
        db = offs * 3
        s00 = tl.load(S_ptr + sb + 0, mask=m, other=1.0).to(tl.float32)
        s01 = tl.load(S_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        s02 = tl.load(S_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        s11 = tl.load(S_ptr + sb + 4, mask=m, other=1.0).to(tl.float32)
        s12 = tl.load(S_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        s21 = tl.load(S_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        s22 = tl.load(S_ptr + sb + 8, mask=m, other=1.0).to(tl.float32)

        dx = tl.load(d_ptr + db + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + db + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(d_ptr + db + 2, mask=m, other=0.0).to(tl.float32)

        det_s, _, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22)
        tl.store(p_ptr + db + 0, a00 * dx + a01 * dy + a02 * dz, mask=m)
        tl.store(p_ptr + db + 1, a10 * dx + a11 * dy + a12 * dz, mask=m)
        tl.store(p_ptr + db + 2, a20 * dx + a21 * dy + a22 * dz, mask=m)
        tl.store(ldet_ptr + offs, tl.log(det_s), mask=m)
        tl.store(tr_ptr + offs, s00 + s11 + s22, mask=m)


    @triton.jit
    def _spd3x3_solve_bwd1_kernel(
        gp_ptr, gl_ptr, gt_ptr, S_ptr, d_ptr, dS_ptr, dd_ptr, N, BLOCK: tl.constexpr
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        sb = offs * 9
        db = offs * 3
        s00 = tl.load(S_ptr + sb + 0, mask=m, other=1.0).to(tl.float32)
        s01 = tl.load(S_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        s02 = tl.load(S_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        s11 = tl.load(S_ptr + sb + 4, mask=m, other=1.0).to(tl.float32)
        s12 = tl.load(S_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        s21 = tl.load(S_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        s22 = tl.load(S_ptr + sb + 8, mask=m, other=1.0).to(tl.float32)

        dx = tl.load(d_ptr + db + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + db + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(d_ptr + db + 2, mask=m, other=0.0).to(tl.float32)

        gpx = tl.load(gp_ptr + db + 0, mask=m, other=0.0).to(tl.float32)
        gpy = tl.load(gp_ptr + db + 1, mask=m, other=0.0).to(tl.float32)
        gpz = tl.load(gp_ptr + db + 2, mask=m, other=0.0).to(tl.float32)
        gl = tl.load(gl_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gt = tl.load(gt_ptr + offs, mask=m, other=0.0).to(tl.float32)

        _, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22)
        px = a00 * dx + a01 * dy + a02 * dz
        py = a10 * dx + a11 * dy + a12 * dz
        pz = a20 * dx + a21 * dy + a22 * dz

        # q = A^T gp
        qx = a00 * gpx + a10 * gpy + a20 * gpz
        qy = a01 * gpx + a11 * gpy + a21 * gpz
        qz = a02 * gpx + a12 * gpy + a22 * gpz

        tl.store(dd_ptr + db + 0, qx, mask=m)
        tl.store(dd_ptr + db + 1, qy, mask=m)
        tl.store(dd_ptr + db + 2, qz, mask=m)

        gs00, gs01, gs02, gs10, gs11, gs12, gs20, gs21, gs22 = _solve_matrix_grad_tl(
            (s00, s01, s02, s10, s11, s12, s20, s21, s22), (a00, a01, a02, a10, a11, a12, a20, a21, a22),
            (px, py, pz), (qx, qy, qz), (dx, dy, dz), (gpx, gpy, gpz), gl, gt, floored,
        )
        tl.store(dS_ptr + sb + 0, gs00, mask=m)
        tl.store(dS_ptr + sb + 1, gs01, mask=m)
        tl.store(dS_ptr + sb + 2, gs02, mask=m)
        tl.store(dS_ptr + sb + 3, gs10, mask=m)
        tl.store(dS_ptr + sb + 4, gs11, mask=m)
        tl.store(dS_ptr + sb + 5, gs12, mask=m)
        tl.store(dS_ptr + sb + 6, gs20, mask=m)
        tl.store(dS_ptr + sb + 7, gs21, mask=m)
        tl.store(dS_ptr + sb + 8, gs22, mask=m)


    @triton.jit
    def _spd3x3_solve_bwd2_kernel(
        uS_ptr, ud_ptr, gp_ptr, gl_ptr, S_ptr, d_ptr,
        dgp_ptr, dgl_ptr, dgt_ptr, dS2_ptr, dd2_ptr,
        N, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        sb = offs * 9
        db = offs * 3

        s00 = tl.load(S_ptr + sb + 0, mask=m, other=1.0).to(tl.float32)
        s01 = tl.load(S_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        s02 = tl.load(S_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        s11 = tl.load(S_ptr + sb + 4, mask=m, other=1.0).to(tl.float32)
        s12 = tl.load(S_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        s21 = tl.load(S_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        s22 = tl.load(S_ptr + sb + 8, mask=m, other=1.0).to(tl.float32)

        u00 = tl.load(uS_ptr + sb + 0, mask=m, other=0.0).to(tl.float32)
        u01 = tl.load(uS_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        u02 = tl.load(uS_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        u10 = tl.load(uS_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        u11 = tl.load(uS_ptr + sb + 4, mask=m, other=0.0).to(tl.float32)
        u12 = tl.load(uS_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        u20 = tl.load(uS_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        u21 = tl.load(uS_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        u22 = tl.load(uS_ptr + sb + 8, mask=m, other=0.0).to(tl.float32)

        udx = tl.load(ud_ptr + db + 0, mask=m, other=0.0).to(tl.float32)
        udy = tl.load(ud_ptr + db + 1, mask=m, other=0.0).to(tl.float32)
        udz = tl.load(ud_ptr + db + 2, mask=m, other=0.0).to(tl.float32)

        dx = tl.load(d_ptr + db + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + db + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(d_ptr + db + 2, mask=m, other=0.0).to(tl.float32)

        gpx = tl.load(gp_ptr + db + 0, mask=m, other=0.0).to(tl.float32)
        gpy = tl.load(gp_ptr + db + 1, mask=m, other=0.0).to(tl.float32)
        gpz = tl.load(gp_ptr + db + 2, mask=m, other=0.0).to(tl.float32)
        gl = tl.load(gl_ptr + offs, mask=m, other=0.0).to(tl.float32)

        _, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22)
        # p = A d
        px = a00 * dx + a01 * dy + a02 * dz
        py = a10 * dx + a11 * dy + a12 * dz
        pz = a20 * dx + a21 * dy + a22 * dz
        # q = A^T gp
        qx = a00 * gpx + a10 * gpy + a20 * gpz
        qy = a01 * gpx + a11 * gpy + a21 * gpz
        qz = a02 * gpx + a12 * gpy + a22 * gpz

        # w = ud - U_S @ p; r = A @ w -> dgp = r
        wx = udx - (u00 * px + u01 * py + u02 * pz)
        wy = udy - (u10 * px + u11 * py + u12 * pz)
        wz = udz - (u20 * px + u21 * py + u22 * pz)
        rx = a00 * wx + a01 * wy + a02 * wz
        ry = a10 * wx + a11 * wy + a12 * wz
        rz = a20 * wx + a21 * wy + a22 * wz

        # utq = U_S^T @ q; z = A^T @ utq; dd2 = -z
        utqx = u00 * qx + u10 * qy + u20 * qz
        utqy = u01 * qx + u11 * qy + u21 * qz
        utqz = u02 * qx + u12 * qy + u22 * qz
        zx = a00 * utqx + a10 * utqy + a20 * utqz
        zy = a01 * utqx + a11 * utqy + a21 * utqz
        zz = a02 * utqx + a12 * utqy + a22 * utqz

        # K = B @ U_S^T @ B = (A @ U_S @ A)^T: first M = U_S @ A, then N_mat = A @ M, then K = N_mat^T
        m00 = u00 * a00 + u01 * a10 + u02 * a20
        m01 = u00 * a01 + u01 * a11 + u02 * a21
        m02 = u00 * a02 + u01 * a12 + u02 * a22
        m10 = u10 * a00 + u11 * a10 + u12 * a20
        m11 = u10 * a01 + u11 * a11 + u12 * a21
        m12 = u10 * a02 + u11 * a12 + u12 * a22
        m20 = u20 * a00 + u21 * a10 + u22 * a20
        m21 = u20 * a01 + u21 * a11 + u22 * a21
        m22 = u20 * a02 + u21 * a12 + u22 * a22

        n00 = a00 * m00 + a01 * m10 + a02 * m20
        n01 = a00 * m01 + a01 * m11 + a02 * m21
        n02 = a00 * m02 + a01 * m12 + a02 * m22
        n10 = a10 * m00 + a11 * m10 + a12 * m20
        n11 = a10 * m01 + a11 * m11 + a12 * m21
        n12 = a10 * m02 + a11 * m12 + a12 * m22
        n20 = a20 * m00 + a21 * m10 + a22 * m20
        n21 = a20 * m01 + a21 * m11 + a22 * m21
        n22 = a20 * m02 + a21 * m12 + a22 * m22

        # The ordinary solve derivative applies only where the floor is inactive.
        # For a floored determinant, dA[U] = D cof(S)[U]^T / 1e-8.
        s = (s00, s01, s02, s10, s11, s12, s20, s21, s22)
        u = (u00, u01, u02, u10, u11, u12, u20, u21, u22)
        a = (a00, a01, a02, a10, a11, a12, a20, a21, a22)
        d = (dx, dy, dz)
        ud = (udx, udy, udz)
        gp = (gpx, gpy, gpz)
        p = (px, py, pz)
        q = (qx, qy, qz)
        r = (rx, ry, rz)
        z = (zx, zy, zz)
        n = (n00, n01, n02, n10, n11, n12, n20, n21, n22)
        h = _cofactor_jvp_tl(s, u)
        h1 = _cofactor_jvp_tl(u, (dx*gpx, dx*gpy, dx*gpz, dy*gpx, dy*gpy, dy*gpz, dz*gpx, dz*gpy, dz*gpz))
        h2 = _cofactor_jvp_tl(s, (udx*gpx, udx*gpy, udx*gpz, udy*gpx, udy*gpy, udy*gpz, udz*gpx, udz*gpy, udz*gpz))
        dgl = u00*a00 + u01*a10 + u02*a20 + u10*a01 + u11*a11 + u12*a21 + u20*a02 + u21*a12 + u22*a22
        tl.store(dgl_ptr + offs, tl.where(floored, 0.0, dgl), mask=m)
        tl.store(dgt_ptr + offs, u00 + u11 + u22, mask=m)
        for i in tl.static_range(3):
            fp = 0.0
            fd = 0.0
            for j in tl.static_range(3):
                fp += a[3*i+j] * ud[j] + 1e8 * h[3*j+i] * d[j]
                fd += 1e8 * h[3*i+j] * gp[j]
                ds = -gl * n[3*j+i] - q[i] * r[j] + z[i] * p[j]
                fs = 1e8 * (h1[3*i+j] + h2[3*i+j])
                tl.store(dS2_ptr + sb + 3*i+j, tl.where(floored, fs, ds), mask=m)
            tl.store(dgp_ptr + db + i, tl.where(floored, fp, r[i]), mask=m)
            tl.store(dd2_ptr + db + i, tl.where(floored, fd, -z[i]), mask=m)

    @triton.jit
    def _geom_scalars_fwd_kernel(mu_ptr, mu0_ptr, S_ptr, out_ptr, M, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < M
        sb = offs * 9
        vb = offs * 3
        s00 = tl.load(S_ptr + sb + 0, mask=m, other=1.0).to(tl.float32)
        s01 = tl.load(S_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        s02 = tl.load(S_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        s11 = tl.load(S_ptr + sb + 4, mask=m, other=1.0).to(tl.float32)
        s12 = tl.load(S_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        s21 = tl.load(S_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        s22 = tl.load(S_ptr + sb + 8, mask=m, other=1.0).to(tl.float32)

        dx = tl.load(mu_ptr + vb + 0, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(mu_ptr + vb + 1, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(mu_ptr + vb + 2, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        c00 = s11 * s22 - s12 * s21
        c01 = s12 * s20 - s10 * s22
        c02 = s10 * s21 - s11 * s20
        det_s = tl.maximum(s00 * c00 + s01 * c01 + s02 * c02, 1e-8)

        tl.store(out_ptr + vb + 0, s00 + s11 + s22, mask=m)
        tl.store(out_ptr + vb + 1, tl.log(det_s), mask=m)
        tl.store(out_ptr + vb + 2, dx * dx + dy * dy + dz * dz, mask=m)


    @triton.jit
    def _geom_scalars_bwd1_kernel(g_ptr, mu_ptr, mu0_ptr, S_ptr, dmu_ptr, dmu0_ptr, dS_ptr, M, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < M
        sb = offs * 9
        vb = offs * 3
        gt = tl.load(g_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        gl = tl.load(g_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        gd = tl.load(g_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        dx = tl.load(mu_ptr + vb + 0, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(mu_ptr + vb + 1, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(mu_ptr + vb + 2, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)
        c2 = 2.0 * gd
        tl.store(dmu_ptr + vb + 0, c2 * dx, mask=m)
        tl.store(dmu_ptr + vb + 1, c2 * dy, mask=m)
        tl.store(dmu_ptr + vb + 2, c2 * dz, mask=m)
        tl.store(dmu0_ptr + vb + 0, -c2 * dx, mask=m)
        tl.store(dmu0_ptr + vb + 1, -c2 * dy, mask=m)
        tl.store(dmu0_ptr + vb + 2, -c2 * dz, mask=m)

        s00 = tl.load(S_ptr + sb + 0, mask=m, other=1.0).to(tl.float32)
        s01 = tl.load(S_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        s02 = tl.load(S_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        s11 = tl.load(S_ptr + sb + 4, mask=m, other=1.0).to(tl.float32)
        s12 = tl.load(S_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        s21 = tl.load(S_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        s22 = tl.load(S_ptr + sb + 8, mask=m, other=1.0).to(tl.float32)
        _, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22)
        gl = tl.where(floored, 0.0, gl)

        tl.store(dS_ptr + sb + 0, gl * a00 + gt, mask=m)
        tl.store(dS_ptr + sb + 1, gl * a10, mask=m)
        tl.store(dS_ptr + sb + 2, gl * a20, mask=m)
        tl.store(dS_ptr + sb + 3, gl * a01, mask=m)
        tl.store(dS_ptr + sb + 4, gl * a11 + gt, mask=m)
        tl.store(dS_ptr + sb + 5, gl * a21, mask=m)
        tl.store(dS_ptr + sb + 6, gl * a02, mask=m)
        tl.store(dS_ptr + sb + 7, gl * a12, mask=m)
        tl.store(dS_ptr + sb + 8, gl * a22 + gt, mask=m)


    @triton.jit
    def _geom_scalars_bwd2_kernel(
        umu_ptr, umu0_ptr, uS_ptr, g_ptr, mu_ptr, mu0_ptr, S_ptr,
        dg_ptr, dmu2_ptr, dmu02_ptr, dS2_ptr, M, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < M
        sb = offs * 9
        vb = offs * 3
        gl = tl.load(g_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        gd = tl.load(g_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        dx = tl.load(mu_ptr + vb + 0, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(mu_ptr + vb + 1, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(mu_ptr + vb + 2, mask=m, other=0.0).to(tl.float32) - tl.load(mu0_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        dux = tl.load(umu_ptr + vb + 0, mask=m, other=0.0).to(tl.float32) - tl.load(umu0_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        duy = tl.load(umu_ptr + vb + 1, mask=m, other=0.0).to(tl.float32) - tl.load(umu0_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        duz = tl.load(umu_ptr + vb + 2, mask=m, other=0.0).to(tl.float32) - tl.load(umu0_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        c2 = 2.0 * gd
        tl.store(dmu2_ptr + vb + 0, c2 * dux, mask=m)
        tl.store(dmu2_ptr + vb + 1, c2 * duy, mask=m)
        tl.store(dmu2_ptr + vb + 2, c2 * duz, mask=m)
        tl.store(dmu02_ptr + vb + 0, -c2 * dux, mask=m)
        tl.store(dmu02_ptr + vb + 1, -c2 * duy, mask=m)
        tl.store(dmu02_ptr + vb + 2, -c2 * duz, mask=m)

        s00 = tl.load(S_ptr + sb + 0, mask=m, other=1.0).to(tl.float32)
        s01 = tl.load(S_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        s02 = tl.load(S_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        s11 = tl.load(S_ptr + sb + 4, mask=m, other=1.0).to(tl.float32)
        s12 = tl.load(S_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        s21 = tl.load(S_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        s22 = tl.load(S_ptr + sb + 8, mask=m, other=1.0).to(tl.float32)

        u00 = tl.load(uS_ptr + sb + 0, mask=m, other=0.0).to(tl.float32)
        u01 = tl.load(uS_ptr + sb + 1, mask=m, other=0.0).to(tl.float32)
        u02 = tl.load(uS_ptr + sb + 2, mask=m, other=0.0).to(tl.float32)
        u10 = tl.load(uS_ptr + sb + 3, mask=m, other=0.0).to(tl.float32)
        u11 = tl.load(uS_ptr + sb + 4, mask=m, other=0.0).to(tl.float32)
        u12 = tl.load(uS_ptr + sb + 5, mask=m, other=0.0).to(tl.float32)
        u20 = tl.load(uS_ptr + sb + 6, mask=m, other=0.0).to(tl.float32)
        u21 = tl.load(uS_ptr + sb + 7, mask=m, other=0.0).to(tl.float32)
        u22 = tl.load(uS_ptr + sb + 8, mask=m, other=0.0).to(tl.float32)

        _, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22)
        gl = tl.where(floored, 0.0, gl)
        tl.store(dg_ptr + vb + 0, u00 + u11 + u22, mask=m)
        tl.store(dg_ptr + vb + 1, tl.where(floored, 0.0, u00 * a00 + u01 * a10 + u02 * a20 + u10 * a01 + u11 * a11 + u12 * a21 + u20 * a02 + u21 * a12 + u22 * a22), mask=m)
        tl.store(dg_ptr + vb + 2, 2.0 * (dx * dux + dy * duy + dz * duz), mask=m)

        m00 = u00 * a00 + u01 * a10 + u02 * a20
        m01 = u00 * a01 + u01 * a11 + u02 * a21
        m02 = u00 * a02 + u01 * a12 + u02 * a22
        m10 = u10 * a00 + u11 * a10 + u12 * a20
        m11 = u10 * a01 + u11 * a11 + u12 * a21
        m12 = u10 * a02 + u11 * a12 + u12 * a22
        m20 = u20 * a00 + u21 * a10 + u22 * a20
        m21 = u20 * a01 + u21 * a11 + u22 * a21
        m22 = u20 * a02 + u21 * a12 + u22 * a22

        tl.store(dS2_ptr + sb + 0, -gl * (a00 * m00 + a01 * m10 + a02 * m20), mask=m)
        tl.store(dS2_ptr + sb + 1, -gl * (a10 * m00 + a11 * m10 + a12 * m20), mask=m)
        tl.store(dS2_ptr + sb + 2, -gl * (a20 * m00 + a21 * m10 + a22 * m20), mask=m)
        tl.store(dS2_ptr + sb + 3, -gl * (a00 * m01 + a01 * m11 + a02 * m21), mask=m)
        tl.store(dS2_ptr + sb + 4, -gl * (a10 * m01 + a11 * m11 + a12 * m21), mask=m)
        tl.store(dS2_ptr + sb + 5, -gl * (a20 * m01 + a21 * m11 + a22 * m21), mask=m)
        tl.store(dS2_ptr + sb + 6, -gl * (a00 * m02 + a01 * m12 + a02 * m22), mask=m)
        tl.store(dS2_ptr + sb + 7, -gl * (a10 * m02 + a11 * m12 + a12 * m22), mask=m)
        tl.store(dS2_ptr + sb + 8, -gl * (a20 * m02 + a21 * m12 + a22 * m22), mask=m)

    @triton.jit
    def _chiral_s_even_bwd1_edge_kernel(
        g_ptr,                          # (E, T)
        vti_ptr, sv0, sv1, sv2,         # (M, 3, 2T)
        vtj_ptr, sw0, sw1, sw2,         # (M, 3, 2T)
        u_ptr,                          # (E, 3) contiguous
        src_ptr, dst_ptr,
        da_e_ptr, db_e_ptr,             # (E, 3, 2T) contiguous
        du_ptr,                         # (E, 3) contiguous
        T: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mt = offs_t < T
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)

        ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)
        gv = tl.load(g_ptr + e * T + offs_t, mask=mt, other=0.0).to(tl.float32)

        c0 = 2 * offs_t
        c1 = c0 + 1
        K2: tl.constexpr = 2 * T

        ax0 = tl.load(vti_ptr + s * sv0 + 0 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        ay0 = tl.load(vti_ptr + s * sv0 + 1 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        az0 = tl.load(vti_ptr + s * sv0 + 2 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        bx0 = tl.load(vtj_ptr + d * sw0 + 0 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        by0 = tl.load(vtj_ptr + d * sw0 + 1 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        bz0 = tl.load(vtj_ptr + d * sw0 + 2 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)

        ax1 = tl.load(vti_ptr + s * sv0 + 0 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        ay1 = tl.load(vti_ptr + s * sv0 + 1 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        az1 = tl.load(vti_ptr + s * sv0 + 2 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        bx1 = tl.load(vtj_ptr + d * sw0 + 0 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        by1 = tl.load(vtj_ptr + d * sw0 + 1 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        bz1 = tl.load(vtj_ptr + d * sw0 + 2 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)

        ab0x = ay0 * bz0 - az0 * by0; ab0y = az0 * bx0 - ax0 * bz0; ab0z = ax0 * by0 - ay0 * bx0
        ab1x = ay1 * bz1 - az1 * by1; ab1y = az1 * bx1 - ax1 * bz1; ab1z = ax1 * by1 - ay1 * bx1
        D0 = ab0x * ux + ab0y * uy + ab0z * uz
        D1 = ab1x * ux + ab1y * uy + ab1z * uz

        w0 = gv * D1
        w1 = gv * D0

        # da = w * (b x u), db = w * (u x a)
        eb = e * (3 * K2)
        tl.store(da_e_ptr + eb + 0 * K2 + c0, w0 * (by0 * uz - bz0 * uy), mask=mt)
        tl.store(da_e_ptr + eb + 1 * K2 + c0, w0 * (bz0 * ux - bx0 * uz), mask=mt)
        tl.store(da_e_ptr + eb + 2 * K2 + c0, w0 * (bx0 * uy - by0 * ux), mask=mt)
        tl.store(da_e_ptr + eb + 0 * K2 + c1, w1 * (by1 * uz - bz1 * uy), mask=mt)
        tl.store(da_e_ptr + eb + 1 * K2 + c1, w1 * (bz1 * ux - bx1 * uz), mask=mt)
        tl.store(da_e_ptr + eb + 2 * K2 + c1, w1 * (bx1 * uy - by1 * ux), mask=mt)

        tl.store(db_e_ptr + eb + 0 * K2 + c0, w0 * (uy * az0 - uz * ay0), mask=mt)
        tl.store(db_e_ptr + eb + 1 * K2 + c0, w0 * (uz * ax0 - ux * az0), mask=mt)
        tl.store(db_e_ptr + eb + 2 * K2 + c0, w0 * (ux * ay0 - uy * ax0), mask=mt)
        tl.store(db_e_ptr + eb + 0 * K2 + c1, w1 * (uy * az1 - uz * ay1), mask=mt)
        tl.store(db_e_ptr + eb + 1 * K2 + c1, w1 * (uz * ax1 - ux * az1), mask=mt)
        tl.store(db_e_ptr + eb + 2 * K2 + c1, w1 * (ux * ay1 - uy * ax1), mask=mt)

        tl.store(du_ptr + e * 3 + 0, tl.sum(w0 * ab0x + w1 * ab1x, axis=0))
        tl.store(du_ptr + e * 3 + 1, tl.sum(w0 * ab0y + w1 * ab1y, axis=0))
        tl.store(du_ptr + e * 3 + 2, tl.sum(w0 * ab0z + w1 * ab1z, axis=0))


    @triton.jit
    def _chiral_s_even_bwd2_edge_kernel(
        ua_ptr, sua0, sua1, sua2,       # d_dvti: (M, 3, 2T)
        ub_ptr, sub0, sub1, sub2,       # d_dvtj: (M, 3, 2T)
        uu_ptr,                         # d_du:   (E, 3) contiguous
        g_ptr,                          # grad_out: (E, T)
        vti_ptr, sv0, sv1, sv2,
        vtj_ptr, sw0, sw1, sw2,
        u_ptr,                          # (E, 3) contiguous
        src_ptr, dst_ptr,
        dg_ptr,                         # (E, T)
        da2_e_ptr, db2_e_ptr,           # (E, 3, 2T)
        du2_ptr,                        # (E, 3)
        T: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mt = offs_t < T
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)

        ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)
        uux = tl.load(uu_ptr + e * 3 + 0).to(tl.float32)
        uuy = tl.load(uu_ptr + e * 3 + 1).to(tl.float32)
        uuz = tl.load(uu_ptr + e * 3 + 2).to(tl.float32)
        gv = tl.load(g_ptr + e * T + offs_t, mask=mt, other=0.0).to(tl.float32)

        c0 = 2 * offs_t
        c1 = c0 + 1
        K2: tl.constexpr = 2 * T

        ax0 = tl.load(vti_ptr + s * sv0 + 0 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        ay0 = tl.load(vti_ptr + s * sv0 + 1 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        az0 = tl.load(vti_ptr + s * sv0 + 2 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        bx0 = tl.load(vtj_ptr + d * sw0 + 0 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        by0 = tl.load(vtj_ptr + d * sw0 + 1 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        bz0 = tl.load(vtj_ptr + d * sw0 + 2 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)

        ax1 = tl.load(vti_ptr + s * sv0 + 0 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        ay1 = tl.load(vti_ptr + s * sv0 + 1 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        az1 = tl.load(vti_ptr + s * sv0 + 2 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        bx1 = tl.load(vtj_ptr + d * sw0 + 0 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        by1 = tl.load(vtj_ptr + d * sw0 + 1 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        bz1 = tl.load(vtj_ptr + d * sw0 + 2 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)

        uax0 = tl.load(ua_ptr + s * sua0 + 0 * sua1 + c0 * sua2, mask=mt, other=0.0).to(tl.float32)
        uay0 = tl.load(ua_ptr + s * sua0 + 1 * sua1 + c0 * sua2, mask=mt, other=0.0).to(tl.float32)
        uaz0 = tl.load(ua_ptr + s * sua0 + 2 * sua1 + c0 * sua2, mask=mt, other=0.0).to(tl.float32)
        ubx0 = tl.load(ub_ptr + d * sub0 + 0 * sub1 + c0 * sub2, mask=mt, other=0.0).to(tl.float32)
        uby0 = tl.load(ub_ptr + d * sub0 + 1 * sub1 + c0 * sub2, mask=mt, other=0.0).to(tl.float32)
        ubz0 = tl.load(ub_ptr + d * sub0 + 2 * sub1 + c0 * sub2, mask=mt, other=0.0).to(tl.float32)

        uax1 = tl.load(ua_ptr + s * sua0 + 0 * sua1 + c1 * sua2, mask=mt, other=0.0).to(tl.float32)
        uay1 = tl.load(ua_ptr + s * sua0 + 1 * sua1 + c1 * sua2, mask=mt, other=0.0).to(tl.float32)
        uaz1 = tl.load(ua_ptr + s * sua0 + 2 * sua1 + c1 * sua2, mask=mt, other=0.0).to(tl.float32)
        ubx1 = tl.load(ub_ptr + d * sub0 + 0 * sub1 + c1 * sub2, mask=mt, other=0.0).to(tl.float32)
        uby1 = tl.load(ub_ptr + d * sub0 + 1 * sub1 + c1 * sub2, mask=mt, other=0.0).to(tl.float32)
        ubz1 = tl.load(ub_ptr + d * sub0 + 2 * sub1 + c1 * sub2, mask=mt, other=0.0).to(tl.float32)

        bu0x = by0 * uz - bz0 * uy; bu0y = bz0 * ux - bx0 * uz; bu0z = bx0 * uy - by0 * ux
        ua0x_k = uy * az0 - uz * ay0; ua0y_k = uz * ax0 - ux * az0; ua0z_k = ux * ay0 - uy * ax0
        ab0x = ay0 * bz0 - az0 * by0; ab0y = az0 * bx0 - ax0 * bz0; ab0z = ax0 * by0 - ay0 * bx0

        bu1x = by1 * uz - bz1 * uy; bu1y = bz1 * ux - bx1 * uz; bu1z = bx1 * uy - by1 * ux
        ua1x_k = uy * az1 - uz * ay1; ua1y_k = uz * ax1 - ux * az1; ua1z_k = ux * ay1 - uy * ax1
        ab1x = ay1 * bz1 - az1 * by1; ab1y = az1 * bx1 - ax1 * bz1; ab1z = ax1 * by1 - ay1 * bx1

        D0 = ab0x * ux + ab0y * uy + ab0z * uz
        D1 = ab1x * ux + ab1y * uy + ab1z * uz
        dD0 = bu0x * uax0 + bu0y * uay0 + bu0z * uaz0 + ua0x_k * ubx0 + ua0y_k * uby0 + ua0z_k * ubz0 + ab0x * uux + ab0y * uuy + ab0z * uuz
        dD1 = bu1x * uax1 + bu1y * uay1 + bu1z * uaz1 + ua1x_k * ubx1 + ua1y_k * uby1 + ua1z_k * ubz1 + ab1x * uux + ab1y * uuy + ab1z * uuz

        tl.store(dg_ptr + e * T + offs_t, D1 * dD0 + D0 * dD1, mask=mt)

        w0 = gv * D1; dw0 = gv * dD1
        w1 = gv * D0; dw1 = gv * dD0

        # d(b x u) = ub x u + b x uu
        dbu0x = (uby0 * uz - ubz0 * uy) + (by0 * uuz - bz0 * uuy)
        dbu0y = (ubz0 * ux - ubx0 * uz) + (bz0 * uux - bx0 * uuz)
        dbu0z = (ubx0 * uy - uby0 * ux) + (bx0 * uuy - by0 * uux)
        dbu1x = (uby1 * uz - ubz1 * uy) + (by1 * uuz - bz1 * uuy)
        dbu1y = (ubz1 * ux - ubx1 * uz) + (bz1 * uux - bx1 * uuz)
        dbu1z = (ubx1 * uy - uby1 * ux) + (bx1 * uuy - by1 * uux)

        # d(u x a) = uu x a + u x ua
        dua0x = (uuy * az0 - uuz * ay0) + (uy * uaz0 - uz * uay0)
        dua0y = (uuz * ax0 - uux * az0) + (uz * uax0 - ux * uaz0)
        dua0z = (uux * ay0 - uuy * ax0) + (ux * uay0 - uy * uax0)
        dua1x = (uuy * az1 - uuz * ay1) + (uy * uaz1 - uz * uay1)
        dua1y = (uuz * ax1 - uux * az1) + (uz * uax1 - ux * uaz1)
        dua1z = (uux * ay1 - uuy * ax1) + (ux * uay1 - uy * uax1)

        # d(a x b) = ua x b + a x ub
        dab0x = (uay0 * bz0 - uaz0 * by0) + (ay0 * ubz0 - az0 * uby0)
        dab0y = (uaz0 * bx0 - uax0 * bz0) + (az0 * ubx0 - ax0 * ubz0)
        dab0z = (uax0 * by0 - uay0 * bx0) + (ax0 * uby0 - ay0 * ubx0)
        dab1x = (uay1 * bz1 - uaz1 * by1) + (ay1 * ubz1 - az1 * uby1)
        dab1y = (uaz1 * bx1 - uax1 * bz1) + (az1 * ubx1 - ax1 * ubz1)
        dab1z = (uax1 * by1 - uay1 * bx1) + (ax1 * uby1 - ay1 * ubx1)

        eb = e * (3 * K2)
        tl.store(da2_e_ptr + eb + 0 * K2 + c0, dw0 * bu0x + w0 * dbu0x, mask=mt)
        tl.store(da2_e_ptr + eb + 1 * K2 + c0, dw0 * bu0y + w0 * dbu0y, mask=mt)
        tl.store(da2_e_ptr + eb + 2 * K2 + c0, dw0 * bu0z + w0 * dbu0z, mask=mt)
        tl.store(da2_e_ptr + eb + 0 * K2 + c1, dw1 * bu1x + w1 * dbu1x, mask=mt)
        tl.store(da2_e_ptr + eb + 1 * K2 + c1, dw1 * bu1y + w1 * dbu1y, mask=mt)
        tl.store(da2_e_ptr + eb + 2 * K2 + c1, dw1 * bu1z + w1 * dbu1z, mask=mt)

        tl.store(db2_e_ptr + eb + 0 * K2 + c0, dw0 * ua0x_k + w0 * dua0x, mask=mt)
        tl.store(db2_e_ptr + eb + 1 * K2 + c0, dw0 * ua0y_k + w0 * dua0y, mask=mt)
        tl.store(db2_e_ptr + eb + 2 * K2 + c0, dw0 * ua0z_k + w0 * dua0z, mask=mt)
        tl.store(db2_e_ptr + eb + 0 * K2 + c1, dw1 * ua1x_k + w1 * dua1x, mask=mt)
        tl.store(db2_e_ptr + eb + 1 * K2 + c1, dw1 * ua1y_k + w1 * dua1y, mask=mt)
        tl.store(db2_e_ptr + eb + 2 * K2 + c1, dw1 * ua1z_k + w1 * dua1z, mask=mt)

        tl.store(du2_ptr + e * 3 + 0, tl.sum(dw0 * ab0x + w0 * dab0x + dw1 * ab1x + w1 * dab1x, axis=0))
        tl.store(du2_ptr + e * 3 + 1, tl.sum(dw0 * ab0y + w0 * dab0y + dw1 * ab1y + w1 * dab1y, axis=0))
        tl.store(du2_ptr + e * 3 + 2, tl.sum(dw0 * ab0z + w0 * dab0z + dw1 * ab1z + w1 * dab1z, axis=0))


    @triton.jit
    def _chiral_s_even_strided_fwd_kernel(
        vti_ptr, sv0, sv1, sv2,
        vtj_ptr, sw0, sw1, sw2,
        u_ptr,
        src_ptr, dst_ptr,
        out_ptr,
        T: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs_t = tl.arange(0, BLOCK_T)
        mt = offs_t < T
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)

        c0 = 2 * offs_t
        c1 = c0 + 1
        ax0 = tl.load(vti_ptr + s * sv0 + 0 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        ay0 = tl.load(vti_ptr + s * sv0 + 1 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        az0 = tl.load(vti_ptr + s * sv0 + 2 * sv1 + c0 * sv2, mask=mt, other=0.0).to(tl.float32)
        bx0 = tl.load(vtj_ptr + d * sw0 + 0 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        by0 = tl.load(vtj_ptr + d * sw0 + 1 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        bz0 = tl.load(vtj_ptr + d * sw0 + 2 * sw1 + c0 * sw2, mask=mt, other=0.0).to(tl.float32)
        det0 = (ay0 * bz0 - az0 * by0) * ux + (az0 * bx0 - ax0 * bz0) * uy + (ax0 * by0 - ay0 * bx0) * uz

        ax1 = tl.load(vti_ptr + s * sv0 + 0 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        ay1 = tl.load(vti_ptr + s * sv0 + 1 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        az1 = tl.load(vti_ptr + s * sv0 + 2 * sv1 + c1 * sv2, mask=mt, other=0.0).to(tl.float32)
        bx1 = tl.load(vtj_ptr + d * sw0 + 0 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        by1 = tl.load(vtj_ptr + d * sw0 + 1 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        bz1 = tl.load(vtj_ptr + d * sw0 + 2 * sw1 + c1 * sw2, mask=mt, other=0.0).to(tl.float32)
        det1 = (ay1 * bz1 - az1 * by1) * ux + (az1 * bx1 - ax1 * bz1) * uy + (ax1 * by1 - ay1 * bx1) * uz

        tl.store(out_ptr + e * T + offs_t, det0 * det1, mask=mt)

    @triton.jit
    def _block4_rms_bwd1_kernel(
        dy_ptr, x_ptr,
        gs_ptr, gg_ptr, gv_ptr, gq_ptr,
        dx_ptr, dgam_part_ptr,
        D_TOT: tl.constexpr,
        S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
        eps_s, eps_g, eps_v, eps_q,
        lm_s, lm_g, lm_v, lm_q,
        BLOCK_D: tl.constexpr,
        COMPUTE_DGAM: tl.constexpr = True,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D_TOT
        x = tl.load(x_ptr + row * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D_TOT + offs, mask=m, other=0.0).to(tl.float32)

        m0 = offs < S0
        m1 = (offs >= S0) & (offs < S1)
        m2 = (offs >= S1) & (offs < S2)
        m3 = (offs >= S2) & m

        gam = tl.where(
            m0,
            tl.load(gs_ptr + tl.minimum(offs, DS - 1)).to(tl.float32),
            tl.where(
                m1,
                tl.load(gg_ptr + tl.minimum(tl.maximum(offs - S0, 0), 2)).to(tl.float32),
                tl.where(
                    m2,
                    tl.load(gv_ptr + tl.minimum(tl.maximum(offs - S1, 0), DV - 1)).to(tl.float32),
                    tl.load(gq_ptr + tl.minimum(tl.maximum(offs - S2, 0), DQ - 1)).to(tl.float32),
                ),
            ),
        )

        x2 = x * x
        ms_s = tl.sum(tl.where(m0, x2, 0.0), axis=0) / DS
        ms_g = tl.sum(tl.where(m1, x2, 0.0), axis=0) / 3.0
        ms_v = tl.sum(tl.where(m2, x2, 0.0), axis=0) / DV
        ms_q = tl.sum(tl.where(m3, x2, 0.0), axis=0) / DQ

        i_s = tl.rsqrt(ms_s + eps_s); i_g = tl.rsqrt(ms_g + eps_g)
        i_v = tl.rsqrt(ms_v + eps_v); i_q = tl.rsqrt(ms_q + eps_q)

        s_s = (1.0 - lm_s) * i_s + lm_s; c_s = -(1.0 - lm_s) * (i_s * i_s * i_s) / DS
        s_g = (1.0 - lm_g) * i_g + lm_g; c_g = -(1.0 - lm_g) * (i_g * i_g * i_g) / 3.0
        s_v = (1.0 - lm_v) * i_v + lm_v; c_v = -(1.0 - lm_v) * (i_v * i_v * i_v) / DV
        s_q = (1.0 - lm_q) * i_q + lm_q; c_q = -(1.0 - lm_q) * (i_q * i_q * i_q) / DQ

        g = dy * gam
        xg = x * g
        p_s = tl.sum(tl.where(m0, xg, 0.0), axis=0)
        p_g = tl.sum(tl.where(m1, xg, 0.0), axis=0)
        p_v = tl.sum(tl.where(m2, xg, 0.0), axis=0)
        p_q = tl.sum(tl.where(m3, xg, 0.0), axis=0)

        sc = tl.where(m0, s_s, tl.where(m1, s_g, tl.where(m2, s_v, s_q)))
        cp = tl.where(m0, c_s * p_s, tl.where(m1, c_g * p_g, tl.where(m2, c_v * p_v, c_q * p_q)))

        tl.store(dx_ptr + row * D_TOT + offs, sc * g + cp * x, mask=m)
        if COMPUTE_DGAM:
            tl.store(dgam_part_ptr + row * D_TOT + offs, (x * dy) * sc, mask=m)


    @triton.jit
    def _block4_rms_bwd2_kernel(
        u_ptr, w_ptr, dy_ptr, x_ptr,
        gs_ptr, gg_ptr, gv_ptr, gq_ptr,
        ddy_ptr, dx2_ptr, dgam2_part_ptr,
        D_TOT: tl.constexpr,
        S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
        eps_s, eps_g, eps_v, eps_q,
        lm_s, lm_g, lm_v, lm_q,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D_TOT
        x = tl.load(x_ptr + row * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + row * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)

        m0 = offs < S0
        m1 = (offs >= S0) & (offs < S1)
        m2 = (offs >= S1) & (offs < S2)
        m3 = (offs >= S2) & m

        gam = tl.where(
            m0,
            tl.load(gs_ptr + tl.minimum(offs, DS - 1)).to(tl.float32),
            tl.where(
                m1,
                tl.load(gg_ptr + tl.minimum(tl.maximum(offs - S0, 0), 2)).to(tl.float32),
                tl.where(
                    m2,
                    tl.load(gv_ptr + tl.minimum(tl.maximum(offs - S1, 0), DV - 1)).to(tl.float32),
                    tl.load(gq_ptr + tl.minimum(tl.maximum(offs - S2, 0), DQ - 1)).to(tl.float32),
                ),
            ),
        )

        x2 = x * x
        ms_s = tl.sum(tl.where(m0, x2, 0.0), axis=0) / DS
        ms_g = tl.sum(tl.where(m1, x2, 0.0), axis=0) / 3.0
        ms_v = tl.sum(tl.where(m2, x2, 0.0), axis=0) / DV
        ms_q = tl.sum(tl.where(m3, x2, 0.0), axis=0) / DQ

        i_s = tl.rsqrt(ms_s + eps_s); i_g = tl.rsqrt(ms_g + eps_g)
        i_v = tl.rsqrt(ms_v + eps_v); i_q = tl.rsqrt(ms_q + eps_q)
        i_s2 = i_s * i_s; i_g2 = i_g * i_g; i_v2 = i_v * i_v; i_q2 = i_q * i_q

        om_s = 1.0 - lm_s; om_g = 1.0 - lm_g; om_v = 1.0 - lm_v; om_q = 1.0 - lm_q
        s_s = om_s * i_s + lm_s; c1_s = -om_s * (i_s * i_s2) / DS; c2_s = 3.0 * om_s * (i_s * i_s2 * i_s2) / (DS * DS)
        s_g = om_g * i_g + lm_g; c1_g = -om_g * (i_g * i_g2) / 3.0; c2_g = 3.0 * om_g * (i_g * i_g2 * i_g2) / 9.0
        s_v = om_v * i_v + lm_v; c1_v = -om_v * (i_v * i_v2) / DV; c2_v = 3.0 * om_v * (i_v * i_v2 * i_v2) / (DV * DV)
        s_q = om_q * i_q + lm_q; c1_q = -om_q * (i_q * i_q2) / DQ; c2_q = 3.0 * om_q * (i_q * i_q2 * i_q2) / (DQ * DQ)

        g = dy * gam
        h = dy * w
        xg = x * g; xu = x * u; gu = g * u; xh = x * h

        p_s = tl.sum(tl.where(m0, xg, 0.0), axis=0); q_s = tl.sum(tl.where(m0, xu, 0.0), axis=0); rkv_s = tl.sum(tl.where(m0, gu + xh, 0.0), axis=0)
        p_g = tl.sum(tl.where(m1, xg, 0.0), axis=0); q_g = tl.sum(tl.where(m1, xu, 0.0), axis=0); rkv_g = tl.sum(tl.where(m1, gu + xh, 0.0), axis=0)
        p_v = tl.sum(tl.where(m2, xg, 0.0), axis=0); q_v = tl.sum(tl.where(m2, xu, 0.0), axis=0); rkv_v = tl.sum(tl.where(m2, gu + xh, 0.0), axis=0)
        p_q = tl.sum(tl.where(m3, xg, 0.0), axis=0); q_q = tl.sum(tl.where(m3, xu, 0.0), axis=0); rkv_q = tl.sum(tl.where(m3, gu + xh, 0.0), axis=0)

        sc = tl.where(m0, s_s, tl.where(m1, s_g, tl.where(m2, s_v, s_q)))
        c1 = tl.where(m0, c1_s, tl.where(m1, c1_g, tl.where(m2, c1_v, c1_q)))
        c2 = tl.where(m0, c2_s, tl.where(m1, c2_g, tl.where(m2, c2_v, c2_q)))
        pv = tl.where(m0, p_s, tl.where(m1, p_g, tl.where(m2, p_v, p_q)))
        qv = tl.where(m0, q_s, tl.where(m1, q_g, tl.where(m2, q_v, q_q)))
        rkv = tl.where(m0, rkv_s, tl.where(m1, rkv_g, tl.where(m2, rkv_v, rkv_q)))

        su_q = sc * u + (c1 * qv) * x
        ddy = gam * su_q + (w * x) * sc
        dx2 = c1 * (qv * g + rkv * x + pv * u) + (c2 * pv * qv) * x + sc * h

        tl.store(ddy_ptr + row * D_TOT + offs, ddy, mask=m)
        tl.store(dx2_ptr + row * D_TOT + offs, dx2, mask=m)
        tl.store(dgam2_part_ptr + row * D_TOT + offs, dy * su_q, mask=m)

    @triton.jit
    def _hybrid_rbf_fwd_kernel(
        xi_ptr, x_ptr, env_ptr,
        centers_ptr, betas_ptr, freqs_ptr,
        rbf_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mh = offs < H
        xi = tl.load(xi_ptr + e).to(tl.float32)
        xv = tl.load(x_ptr + e).to(tl.float32)
        ev = tl.load(env_ptr + e).to(tl.float32)

        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)

        u = xi - c
        phi = tl.exp(-b * (u * u))
        s0, _, _ = _safe_sinc_derivs_tl(xv * f)

        base = e * (2 * H)
        tl.store(rbf_ptr + base + offs, ev * phi, mask=mh)
        tl.store(rbf_ptr + base + H + offs, ev * s0, mask=mh)


    @triton.jit
    def _hybrid_rbf_bwd1_kernel(
        dy_ptr, xi_ptr, x_ptr, env_ptr,
        centers_ptr, betas_ptr, freqs_ptr,
        dxi_ptr, dx_ptr, denv_ptr,
        dc_part_ptr, db_part_ptr, df_part_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        COMPUTE_DPARAM: tl.constexpr = True,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mh = offs < H
        xi = tl.load(xi_ptr + e).to(tl.float32)
        xv = tl.load(x_ptr + e).to(tl.float32)
        ev = tl.load(env_ptr + e).to(tl.float32)

        base = e * (2 * H)
        dy0 = tl.load(dy_ptr + base + offs, mask=mh, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_ptr + base + H + offs, mask=mh, other=0.0).to(tl.float32)

        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)

        u = xi - c
        u2 = u * u
        phi = tl.exp(-b * u2)
        phi_u = -2.0 * b * u * phi
        phi_b = -u2 * phi

        s0, s1, _ = _safe_sinc_derivs_tl(xv * f)

        g0_ev = dy0 * ev
        g1_ev = dy1 * ev
        du = g0_ev * phi_u

        tl.store(dxi_ptr + e, tl.sum(du, axis=0))
        tl.store(dx_ptr + e, tl.sum(g1_ev * (f * s1), axis=0))
        tl.store(denv_ptr + e, tl.sum(dy0 * phi + dy1 * s0, axis=0))
        if COMPUTE_DPARAM:
            tl.store(dc_part_ptr + e * H + offs, -du, mask=mh)
            tl.store(db_part_ptr + e * H + offs, g0_ev * phi_b, mask=mh)
            tl.store(df_part_ptr + e * H + offs, g1_ev * (xv * s1), mask=mh)


    @triton.jit
    def _hybrid_rbf_bwd2_kernel(
        uxi_ptr, ux_ptr, uenv_ptr,
        uc_ptr, ub_ptr, uf_ptr,
        dy_ptr, xi_ptr, x_ptr, env_ptr,
        centers_ptr, betas_ptr, freqs_ptr,
        ddy_ptr, dxi2_ptr, dx2_ptr, denv2_ptr,
        dc2_part_ptr, db2_part_ptr, df2_part_ptr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mh = offs < H

        xi = tl.load(xi_ptr + e).to(tl.float32)
        xv = tl.load(x_ptr + e).to(tl.float32)
        ev = tl.load(env_ptr + e).to(tl.float32)
        uxi = tl.load(uxi_ptr + e).to(tl.float32)
        ux = tl.load(ux_ptr + e).to(tl.float32)
        uev = tl.load(uenv_ptr + e).to(tl.float32)

        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        uc = tl.load(uc_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        ub = tl.load(ub_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        uf = tl.load(uf_ptr + offs, mask=mh, other=0.0).to(tl.float32)

        base = e * (2 * H)
        dy0 = tl.load(dy_ptr + base + offs, mask=mh, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_ptr + base + H + offs, mask=mh, other=0.0).to(tl.float32)

        # Half 0: E = ev * phi(u, b), u = xi - c, udot = uxi - uc
        u = xi - c
        udot = uxi - uc
        u2 = u * u
        phi = tl.exp(-b * u2)
        phi_u = -2.0 * b * u * phi
        phi_b = -u2 * phi
        phi_uu = (4.0 * b * b * u2 - 2.0 * b) * phi
        phi_ub = (2.0 * b * u2 * u - 2.0 * u) * phi
        phi_bb = (u2 * u2) * phi

        dphi = phi_u * udot + phi_b * ub
        ddy0 = uev * phi + ev * dphi
        d_phi_u = phi_uu * udot + phi_ub * ub
        d_phi_b = phi_ub * udot + phi_bb * ub
        du2_vec = dy0 * (uev * phi_u + ev * d_phi_u)
        db2_vec = dy0 * (uev * phi_b + ev * d_phi_b)

        # Half 1: S = ev * s0(xv * f)
        s0, s1, s2 = _safe_sinc_derivs_tl(xv * f)
        psi_x = f * s1
        psi_f = xv * s1
        psi_xx = (f * f) * s2
        psi_xf = s1 + (xv * f) * s2
        psi_ff = (xv * xv) * s2

        dpsi = psi_x * ux + psi_f * uf
        ddy1 = uev * s0 + ev * dpsi
        d_psi_x = psi_xx * ux + psi_xf * uf
        d_psi_f = psi_xf * ux + psi_ff * uf
        dx2_vec = dy1 * (uev * psi_x + ev * d_psi_x)
        df2_vec = dy1 * (uev * psi_f + ev * d_psi_f)

        tl.store(ddy_ptr + base + offs, ddy0, mask=mh)
        tl.store(ddy_ptr + base + H + offs, ddy1, mask=mh)
        tl.store(dxi2_ptr + e, tl.sum(du2_vec, axis=0))
        tl.store(dx2_ptr + e, tl.sum(dx2_vec, axis=0))
        tl.store(denv2_ptr + e, tl.sum(dy0 * dphi + dy1 * dpsi, axis=0))
        tl.store(dc2_part_ptr + e * H + offs, -du2_vec, mask=mh)
        tl.store(db2_part_ptr + e * H + offs, db2_vec, mask=mh)
        tl.store(df2_part_ptr + e * H + offs, df2_vec, mask=mh)

    @triton.jit
    def _kdot_fwd_kernel(
        a_ptr, sa0, sa1, sa2,
        b_ptr, sb0, sb1, sb2,
        out_ptr,
        N,
        K: tl.constexpr,
        C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
        m = (offs_n < N) & (offs_c < C)
        acc = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        ac = offs_n * sa0 + offs_c * sa2
        bc = offs_n * sb0 + offs_c * sb2
        for k in tl.static_range(0, K):
            av = tl.load(a_ptr + ac + k * sa1, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + bc + k * sb1, mask=m, other=0.0).to(tl.float32)
            acc += av * bv
        tl.store(out_ptr + offs_n * C + offs_c, acc, mask=m)


    @triton.jit
    def _kdot_bwd1_kernel(
        g_ptr, sg0, sg1,
        a_ptr, sa0, sa1, sa2,
        b_ptr, sb0, sb1, sb2,
        da_ptr, db_ptr,
        N,
        K: tl.constexpr,
        C: tl.constexpr,
        CA_ONE: tl.constexpr,
        CB_ONE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        n_1d = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mn_1d = n_1d < N
        offs_n = n_1d[:, None]
        offs_c = tl.arange(0, BLOCK_C)[None, :]
        m = (offs_n < N) & (offs_c < C)
        gv = tl.load(g_ptr + offs_n * sg0 + offs_c * sg1, mask=m, other=0.0).to(tl.float32)
        ac = offs_n * sa0 + offs_c * sa2
        bc = offs_n * sb0 + offs_c * sb2
        for k in tl.static_range(0, K):
            av = tl.load(a_ptr + ac + k * sa1, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + bc + k * sb1, mask=m, other=0.0).to(tl.float32)
            if CA_ONE:
                tl.store(da_ptr + n_1d * K + k, tl.sum(gv * bv, axis=1), mask=mn_1d)
            else:
                tl.store(da_ptr + (offs_n * K + k) * C + offs_c, gv * bv, mask=m)
            if CB_ONE:
                tl.store(db_ptr + n_1d * K + k, tl.sum(gv * av, axis=1), mask=mn_1d)
            else:
                tl.store(db_ptr + (offs_n * K + k) * C + offs_c, gv * av, mask=m)


    @triton.jit
    def _kdot_bwd2_kernel(
        dda_ptr, sda0, sda1, sda2,
        ddb_ptr, sdb0, sdb1, sdb2,
        g_ptr, sg0, sg1,
        a_ptr, sa0, sa1, sa2,
        b_ptr, sb0, sb1, sb2,
        dg_ptr, da2_ptr, db2_ptr,
        N,
        K: tl.constexpr,
        C: tl.constexpr,
        CA_ONE: tl.constexpr,
        CB_ONE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        n_1d = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mn_1d = n_1d < N
        offs_n = n_1d[:, None]
        offs_c = tl.arange(0, BLOCK_C)[None, :]
        m = (offs_n < N) & (offs_c < C)
        gv = tl.load(g_ptr + offs_n * sg0 + offs_c * sg1, mask=m, other=0.0).to(tl.float32)
        ac = offs_n * sa0 + offs_c * sa2
        bc = offs_n * sb0 + offs_c * sb2
        dac = offs_n * sda0 + offs_c * sda2
        dbc = offs_n * sdb0 + offs_c * sdb2

        dg_acc = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(0, K):
            av = tl.load(a_ptr + ac + k * sa1, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(b_ptr + bc + k * sb1, mask=m, other=0.0).to(tl.float32)
            ddav = tl.load(dda_ptr + dac + k * sda1, mask=m, other=0.0).to(tl.float32)
            ddbv = tl.load(ddb_ptr + dbc + k * sdb1, mask=m, other=0.0).to(tl.float32)
            dg_acc += ddav * bv + av * ddbv
            if CA_ONE:
                tl.store(da2_ptr + n_1d * K + k, tl.sum(gv * ddbv, axis=1), mask=mn_1d)
            else:
                tl.store(da2_ptr + (offs_n * K + k) * C + offs_c, gv * ddbv, mask=m)
            if CB_ONE:
                tl.store(db2_ptr + n_1d * K + k, tl.sum(gv * ddav, axis=1), mask=mn_1d)
            else:
                tl.store(db2_ptr + (offs_n * K + k) * C + offs_c, gv * ddav, mask=m)
        tl.store(dg_ptr + offs_n * C + offs_c, dg_acc, mask=m)


    @triton.jit
    def _per_irrep_rms_fwd_kernel(
        h_ptr, v_ptr, q_ptr,
        gs_ptr, gv_ptr, gq_ptr,
        ho_ptr, vo_ptr, qo_ptr,
        DS: tl.constexpr, DV3: tl.constexpr, DQ9: tl.constexpr,
        CV: tl.constexpr, CQ: tl.constexpr,
        eps_s, eps_vq, linear_mix, HAS_MIX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        st = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        if st == 0:
            m = offs < DS
            x = tl.load(h_ptr + row * DS + offs, mask=m, other=0.0).to(tl.float32)
            inv_r = tl.rsqrt(tl.sum(x * x, axis=0) / DS + eps_s)
            sc = ((1.0 - linear_mix) * inv_r + linear_mix) if HAS_MIX else inv_r
            gam = tl.load(gs_ptr + offs, mask=m, other=0.0).to(tl.float32)
            tl.store(ho_ptr + row * DS + offs, (x * sc) * gam, mask=m)
        elif st == 1:
            m = offs < DV3
            x = tl.load(v_ptr + row * DV3 + offs, mask=m, other=0.0).to(tl.float32)
            inv_r = tl.rsqrt(tl.sum(x * x, axis=0) / DV3 + eps_vq)
            sc = ((1.0 - linear_mix) * inv_r + linear_mix) if HAS_MIX else inv_r
            gam = tl.load(gv_ptr + (offs % CV), mask=m, other=0.0).to(tl.float32)
            tl.store(vo_ptr + row * DV3 + offs, (x * sc) * gam, mask=m)
        else:
            m = offs < DQ9
            x = tl.load(q_ptr + row * DQ9 + offs, mask=m, other=0.0).to(tl.float32)
            inv_r = tl.rsqrt(tl.sum(x * x, axis=0) / DQ9 + eps_vq)
            sc = ((1.0 - linear_mix) * inv_r + linear_mix) if HAS_MIX else inv_r
            gam = tl.load(gq_ptr + (offs % CQ), mask=m, other=0.0).to(tl.float32)
            tl.store(qo_ptr + row * DQ9 + offs, (x * sc) * gam, mask=m)


    @triton.jit
    def _per_irrep_rms_bwd1_kernel(
        dh_ptr, dv_ptr, dq_ptr,
        h_ptr, v_ptr, q_ptr,
        gs_ptr, gv_ptr, gq_ptr,
        gh_ptr, gv_out_ptr, gq_out_ptr,
        DS: tl.constexpr, DV3: tl.constexpr, DQ9: tl.constexpr,
        CV: tl.constexpr, CQ: tl.constexpr,
        eps_s, eps_vq, linear_mix, HAS_MIX: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        st = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        om = (1.0 - linear_mix) if HAS_MIX else 1.0
        if st == 0:
            m = offs < DS
            x = tl.load(h_ptr + row * DS + offs, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(dh_ptr + row * DS + offs, mask=m, other=0.0).to(tl.float32)
            gam = tl.load(gs_ptr + offs, mask=m, other=0.0).to(tl.float32)
            inv1 = tl.rsqrt(tl.sum(x * x, axis=0) / DS + eps_s)
            s = (om * inv1 + linear_mix) if HAS_MIX else inv1
            coef = -om * (inv1 * inv1 * inv1) / DS
            g = dy * gam
            tl.store(gh_ptr + row * DS + offs, s * g + (coef * tl.sum(x * g, axis=0)) * x, mask=m)
        elif st == 1:
            m = offs < DV3
            x = tl.load(v_ptr + row * DV3 + offs, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(dv_ptr + row * DV3 + offs, mask=m, other=0.0).to(tl.float32)
            gam = tl.load(gv_ptr + (offs % CV), mask=m, other=0.0).to(tl.float32)
            inv1 = tl.rsqrt(tl.sum(x * x, axis=0) / DV3 + eps_vq)
            s = (om * inv1 + linear_mix) if HAS_MIX else inv1
            coef = -om * (inv1 * inv1 * inv1) / DV3
            g = dy * gam
            tl.store(gv_out_ptr + row * DV3 + offs, s * g + (coef * tl.sum(x * g, axis=0)) * x, mask=m)
        else:
            m = offs < DQ9
            x = tl.load(q_ptr + row * DQ9 + offs, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(dq_ptr + row * DQ9 + offs, mask=m, other=0.0).to(tl.float32)
            gam = tl.load(gq_ptr + (offs % CQ), mask=m, other=0.0).to(tl.float32)
            inv1 = tl.rsqrt(tl.sum(x * x, axis=0) / DQ9 + eps_vq)
            s = (om * inv1 + linear_mix) if HAS_MIX else inv1
            coef = -om * (inv1 * inv1 * inv1) / DQ9
            g = dy * gam
            tl.store(gq_out_ptr + row * DQ9 + offs, s * g + (coef * tl.sum(x * g, axis=0)) * x, mask=m)


    @triton.jit
    def _head_attn_scale_fwd_kernel(
        raw_ptr, attn_ptr, hcol_ptr,
        fs_ptr, fv_ptr, fq_ptr,
        D_TOT: tl.constexpr, D_S: tl.constexpr, FV_DIM: tl.constexpr, FQ_DIM: tl.constexpr,
        H: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D_TOT
        rf = tl.load(raw_ptr + e * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        hid = tl.load(hcol_ptr + offs, mask=m, other=0)
        at = tl.load(attn_ptr + e * H + hid, mask=m, other=0.0).to(tl.float32)
        val = rf * at

        m_s = offs < D_S
        m_v = (offs >= D_S) & (offs < (D_S + FV_DIM))
        m_q = (offs >= (D_S + FV_DIM)) & m
        tl.store(fs_ptr + e * D_S + offs, val, mask=m_s)
        tl.store(fv_ptr + e * FV_DIM + (offs - D_S), val, mask=m_v)
        tl.store(fq_ptr + e * FQ_DIM + (offs - (D_S + FV_DIM)), val, mask=m_q)


    @triton.jit
    def _head_attn_scale_bwd1_kernel(
        dfs_ptr, dfv_ptr, dfq_ptr,
        raw_ptr, attn_ptr, hcol_ptr,
        draw_ptr, dattn_ptr,
        D_TOT: tl.constexpr, D_S: tl.constexpr, FV_DIM: tl.constexpr, FQ_DIM: tl.constexpr,
        H: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        m = offs < D_TOT
        rf = tl.load(raw_ptr + e * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
        hid = tl.load(hcol_ptr + offs, mask=m, other=0)
        at = tl.load(attn_ptr + e * H + hid, mask=m, other=0.0).to(tl.float32)

        m_s = offs < D_S
        m_v = (offs >= D_S) & (offs < (D_S + FV_DIM))
        m_q = (offs >= (D_S + FV_DIM)) & m
        dy_s = tl.load(dfs_ptr + e * D_S + offs, mask=m_s, other=0.0).to(tl.float32)
        dy_v = tl.load(dfv_ptr + e * FV_DIM + (offs - D_S), mask=m_v, other=0.0).to(tl.float32)
        dy_q = tl.load(dfq_ptr + e * FQ_DIM + (offs - (D_S + FV_DIM)), mask=m_q, other=0.0).to(tl.float32)
        dy = tl.where(m_s, dy_s, tl.where(m_v, dy_v, dy_q))

        tl.store(draw_ptr + e * D_TOT + offs, dy * at, mask=m)
        prod = dy * rf
        for h in tl.static_range(0, H):
            tl.store(dattn_ptr + e * H + h, tl.sum(tl.where(m & (hid == h), prod, 0.0), axis=0))


    @triton.jit
    def _edge_spd_overlap_fwd_kernel(
        Sig_ptr, d_ptr, u_ptr, src_ptr, dst_ptr,
        p_ptr, ldet_ptr, tr_ptr, stri_ptr, strj_ptr,
        em_ptr, iov_ptr, cov_ptr,
        E, HAS_OVERLAP: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < E
        si = tl.load(src_ptr + offs, mask=m, other=0) * 9
        sj = tl.load(dst_ptr + offs, mask=m, other=0) * 9
        vb = offs * 3

        i00 = tl.load(Sig_ptr + si + 0, mask=m, other=1.0).to(tl.float32)
        i01 = tl.load(Sig_ptr + si + 1, mask=m, other=0.0).to(tl.float32)
        i02 = tl.load(Sig_ptr + si + 2, mask=m, other=0.0).to(tl.float32)
        i10 = tl.load(Sig_ptr + si + 3, mask=m, other=0.0).to(tl.float32)
        i11 = tl.load(Sig_ptr + si + 4, mask=m, other=1.0).to(tl.float32)
        i12 = tl.load(Sig_ptr + si + 5, mask=m, other=0.0).to(tl.float32)
        i20 = tl.load(Sig_ptr + si + 6, mask=m, other=0.0).to(tl.float32)
        i21 = tl.load(Sig_ptr + si + 7, mask=m, other=0.0).to(tl.float32)
        i22 = tl.load(Sig_ptr + si + 8, mask=m, other=1.0).to(tl.float32)

        j00 = tl.load(Sig_ptr + sj + 0, mask=m, other=1.0).to(tl.float32)
        j01 = tl.load(Sig_ptr + sj + 1, mask=m, other=0.0).to(tl.float32)
        j02 = tl.load(Sig_ptr + sj + 2, mask=m, other=0.0).to(tl.float32)
        j10 = tl.load(Sig_ptr + sj + 3, mask=m, other=0.0).to(tl.float32)
        j11 = tl.load(Sig_ptr + sj + 4, mask=m, other=1.0).to(tl.float32)
        j12 = tl.load(Sig_ptr + sj + 5, mask=m, other=0.0).to(tl.float32)
        j20 = tl.load(Sig_ptr + sj + 6, mask=m, other=0.0).to(tl.float32)
        j21 = tl.load(Sig_ptr + sj + 7, mask=m, other=0.0).to(tl.float32)
        j22 = tl.load(Sig_ptr + sj + 8, mask=m, other=1.0).to(tl.float32)

        dx = tl.load(d_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(d_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        ux = tl.load(u_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        uy = tl.load(u_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        uz = tl.load(u_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        s00 = i00 + j00; s01 = i01 + j01; s02 = i02 + j02
        s10 = i10 + j10; s11 = i11 + j11; s12 = i12 + j12
        s20 = i20 + j20; s21 = i21 + j21; s22 = i22 + j22

        det_s, _, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(
            s00, s01, s02, s10, s11, s12, s20, s21, s22
        )
        px = a00 * dx + a01 * dy + a02 * dz
        py = a10 * dx + a11 * dy + a12 * dz
        pz = a20 * dx + a21 * dy + a22 * dz
        ldet = tl.log(det_s)

        tl.store(p_ptr + vb + 0, px, mask=m)
        tl.store(p_ptr + vb + 1, py, mask=m)
        tl.store(p_ptr + vb + 2, pz, mask=m)
        tl.store(tr_ptr + offs, s00 + s11 + s22, mask=m)

        stri = ux * (i00 * ux + i01 * uy + i02 * uz) + uy * (i10 * ux + i11 * uy + i12 * uz) + uz * (i20 * ux + i21 * uy + i22 * uz)
        strj = ux * (j00 * ux + j01 * uy + j02 * uz) + uy * (j10 * ux + j11 * uy + j12 * uz) + uz * (j20 * ux + j21 * uy + j22 * uz)
        tl.store(stri_ptr + offs, stri, mask=m)
        tl.store(strj_ptr + offs, strj, mask=m)

        if HAS_OVERLAP:
            tl.store(ldet_ptr + offs, ldet, mask=m)
            mahal = dx * px + dy * py + dz * pz
            em = tl.exp(-0.5 * mahal)
            iov = em * tl.exp(-0.5 * ldet) * 0.06349363593424097
            cov = 0.1 * (
                i00 * j00 + i01 * j01 + i02 * j02
                + i10 * j10 + i11 * j11 + i12 * j12
                + i20 * j20 + i21 * j21 + i22 * j22
            )
            tl.store(em_ptr + offs, em, mask=m)
            tl.store(iov_ptr + offs, iov, mask=m)
            tl.store(cov_ptr + offs, cov, mask=m)


    @triton.jit
    def _edge_spd_overlap_bwd1_kernel(
        gp_ptr, gldet_ptr, gtr_ptr, gstri_ptr, gstrj_ptr, gem_ptr, giov_ptr, gcov_ptr,
        Sig_ptr, d_ptr, u_ptr, src_ptr, dst_ptr,
        dSi_ptr, dSj_ptr, dd_ptr, du_ptr,
        E, HAS_OVERLAP: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < E
        si = tl.load(src_ptr + offs, mask=m, other=0) * 9
        sj = tl.load(dst_ptr + offs, mask=m, other=0) * 9
        vb = offs * 3
        eb = offs * 9

        i00 = tl.load(Sig_ptr + si + 0, mask=m, other=1.0).to(tl.float32)
        i01 = tl.load(Sig_ptr + si + 1, mask=m, other=0.0).to(tl.float32)
        i02 = tl.load(Sig_ptr + si + 2, mask=m, other=0.0).to(tl.float32)
        i10 = tl.load(Sig_ptr + si + 3, mask=m, other=0.0).to(tl.float32)
        i11 = tl.load(Sig_ptr + si + 4, mask=m, other=1.0).to(tl.float32)
        i12 = tl.load(Sig_ptr + si + 5, mask=m, other=0.0).to(tl.float32)
        i20 = tl.load(Sig_ptr + si + 6, mask=m, other=0.0).to(tl.float32)
        i21 = tl.load(Sig_ptr + si + 7, mask=m, other=0.0).to(tl.float32)
        i22 = tl.load(Sig_ptr + si + 8, mask=m, other=1.0).to(tl.float32)

        j00 = tl.load(Sig_ptr + sj + 0, mask=m, other=1.0).to(tl.float32)
        j01 = tl.load(Sig_ptr + sj + 1, mask=m, other=0.0).to(tl.float32)
        j02 = tl.load(Sig_ptr + sj + 2, mask=m, other=0.0).to(tl.float32)
        j10 = tl.load(Sig_ptr + sj + 3, mask=m, other=0.0).to(tl.float32)
        j11 = tl.load(Sig_ptr + sj + 4, mask=m, other=1.0).to(tl.float32)
        j12 = tl.load(Sig_ptr + sj + 5, mask=m, other=0.0).to(tl.float32)
        j20 = tl.load(Sig_ptr + sj + 6, mask=m, other=0.0).to(tl.float32)
        j21 = tl.load(Sig_ptr + sj + 7, mask=m, other=0.0).to(tl.float32)
        j22 = tl.load(Sig_ptr + sj + 8, mask=m, other=1.0).to(tl.float32)

        dx = tl.load(d_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        dz = tl.load(d_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)
        ux = tl.load(u_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        uy = tl.load(u_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        uz = tl.load(u_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

        gpx = tl.load(gp_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
        gpy = tl.load(gp_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
        gpz = tl.load(gp_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)
        gtr = tl.load(gtr_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gstri = tl.load(gstri_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gstrj = tl.load(gstrj_ptr + offs, mask=m, other=0.0).to(tl.float32)

        s00 = i00 + j00; s01 = i01 + j01; s02 = i02 + j02
        s10 = i10 + j10; s11 = i11 + j11; s12 = i12 + j12
        s20 = i20 + j20; s21 = i21 + j21; s22 = i22 + j22

        det_s, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(
            s00, s01, s02, s10, s11, s12, s20, s21, s22
        )
        px = a00 * dx + a01 * dy + a02 * dz
        py = a10 * dx + a11 * dy + a12 * dz
        pz = a20 * dx + a21 * dy + a22 * dz

        if HAS_OVERLAP:
            gldet_in = tl.load(gldet_ptr + offs, mask=m, other=0.0).to(tl.float32)
            gem_in = tl.load(gem_ptr + offs, mask=m, other=0.0).to(tl.float32)
            giov = tl.load(giov_ptr + offs, mask=m, other=0.0).to(tl.float32)
            gcov = 0.1 * tl.load(gcov_ptr + offs, mask=m, other=0.0).to(tl.float32)
            ldet = tl.log(det_s)
            em = tl.exp(-0.5 * (dx * px + dy * py + dz * pz))
            c_det = tl.exp(-0.5 * ldet) * 0.06349363593424097
            iov = em * c_det
            gm = -0.5 * (gem_in + giov * c_det) * em
            gldet = gldet_in - 0.5 * giov * iov
            gpx = gpx + gm * dx
            gpy = gpy + gm * dy
            gpz = gpz + gm * dz
        else:
            gm = 0.0
            gldet = 0.0
            gcov = 0.0

        # q = A^T @ gp
        qx = a00 * gpx + a10 * gpy + a20 * gpz
        qy = a01 * gpx + a11 * gpy + a21 * gpz
        qz = a02 * gpx + a12 * gpy + a22 * gpz

        tl.store(dd_ptr + vb + 0, qx + gm * px, mask=m)
        tl.store(dd_ptr + vb + 1, qy + gm * py, mask=m)
        tl.store(dd_ptr + vb + 2, qz + gm * pz, mask=m)

        gs00, gs01, gs02, gs10, gs11, gs12, gs20, gs21, gs22 = _solve_matrix_grad_tl(
            (s00, s01, s02, s10, s11, s12, s20, s21, s22), (a00, a01, a02, a10, a11, a12, a20, a21, a22),
            (px, py, pz), (qx, qy, qz), (dx, dy, dz), (gpx, gpy, gpz), gldet, gtr, floored,
        )

        uu00 = ux * ux; uu01 = ux * uy; uu02 = ux * uz
        uu11 = uy * uy; uu12 = uy * uz; uu22 = uz * uz

        tl.store(dSi_ptr + eb + 0, gs00 + gstri * uu00 + gcov * j00, mask=m)
        tl.store(dSi_ptr + eb + 1, gs01 + gstri * uu01 + gcov * j01, mask=m)
        tl.store(dSi_ptr + eb + 2, gs02 + gstri * uu02 + gcov * j02, mask=m)
        tl.store(dSi_ptr + eb + 3, gs10 + gstri * uu01 + gcov * j10, mask=m)
        tl.store(dSi_ptr + eb + 4, gs11 + gstri * uu11 + gcov * j11, mask=m)
        tl.store(dSi_ptr + eb + 5, gs12 + gstri * uu12 + gcov * j12, mask=m)
        tl.store(dSi_ptr + eb + 6, gs20 + gstri * uu02 + gcov * j20, mask=m)
        tl.store(dSi_ptr + eb + 7, gs21 + gstri * uu12 + gcov * j21, mask=m)
        tl.store(dSi_ptr + eb + 8, gs22 + gstri * uu22 + gcov * j22, mask=m)

        tl.store(dSj_ptr + eb + 0, gs00 + gstrj * uu00 + gcov * i00, mask=m)
        tl.store(dSj_ptr + eb + 1, gs01 + gstrj * uu01 + gcov * i01, mask=m)
        tl.store(dSj_ptr + eb + 2, gs02 + gstrj * uu02 + gcov * i02, mask=m)
        tl.store(dSj_ptr + eb + 3, gs10 + gstrj * uu01 + gcov * i10, mask=m)
        tl.store(dSj_ptr + eb + 4, gs11 + gstrj * uu11 + gcov * i11, mask=m)
        tl.store(dSj_ptr + eb + 5, gs12 + gstrj * uu12 + gcov * i12, mask=m)
        tl.store(dSj_ptr + eb + 6, gs20 + gstrj * uu02 + gcov * i20, mask=m)
        tl.store(dSj_ptr + eb + 7, gs21 + gstrj * uu12 + gcov * i21, mask=m)
        tl.store(dSj_ptr + eb + 8, gs22 + gstrj * uu22 + gcov * i22, mask=m)

        dux = gstri * ((i00 + i00) * ux + (i01 + i10) * uy + (i02 + i20) * uz) + gstrj * ((j00 + j00) * ux + (j01 + j10) * uy + (j02 + j20) * uz)
        duy = gstri * ((i10 + i01) * ux + (i11 + i11) * uy + (i12 + i21) * uz) + gstrj * ((j10 + j01) * ux + (j11 + j11) * uy + (j12 + j21) * uz)
        duz = gstri * ((i20 + i02) * ux + (i21 + i12) * uy + (i22 + i22) * uz) + gstrj * ((j20 + j02) * ux + (j21 + j12) * uy + (j22 + j22) * uz)
        tl.store(du_ptr + vb + 0, dux, mask=m)
        tl.store(du_ptr + vb + 1, duy, mask=m)
        tl.store(du_ptr + vb + 2, duz, mask=m)


    @triton.jit
    def _l1_5basis_fwd_kernel(
        u_ptr, p_ptr, vn_ptr, svn0, svn1, svn2, qju_ptr, b_ptr, fv_ptr,
        src_row_ptr, dst_idx_ptr, out_ptr,
        EV: tl.constexpr, EQ: tl.constexpr, DB: tl.constexpr,
        C_TOT: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        k = tl.program_id(1)
        offs = tl.arange(0, BLOCK_C)
        mc = offs < C_TOT

        m0 = offs < EV
        m1 = (offs >= EV) & (offs < 2 * EV)
        m2 = (offs >= 2 * EV) & (offs < 3 * EV)
        m3 = (offs >= 3 * EV) & (offs < (3 * EV + EQ))
        m4 = (offs >= (3 * EV + EQ)) & (offs < 4 * EV)
        m5 = (offs >= 4 * EV) & mc

        c_vn = tl.minimum(tl.maximum(offs - 2 * EV, 0), EV - 1)
        c_q = tl.where(
            m3,
            tl.minimum(tl.maximum(offs - 3 * EV, 0), EQ - 1),
            tl.minimum(tl.maximum(offs - (3 * EV + EQ), 0), EQ - 1),
        )
        c_b = tl.minimum(tl.maximum(offs - 4 * EV, 0), DB - 1)

        start = tl.load(src_row_ptr + pid_m)
        end = tl.load(src_row_ptr + pid_m + 1)
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)

        for e in range(start, end):
            d = tl.load(dst_idx_ptr + e)
            fv = tl.load(fv_ptr + e * C_TOT + offs, mask=mc, other=0.0).to(tl.float32)
            uk = tl.load(u_ptr + e * 3 + k).to(tl.float32)
            pk = tl.load(p_ptr + e * 3 + k).to(tl.float32)
            vn_val = tl.load(vn_ptr + d * svn0 + k * svn1 + c_vn * svn2, mask=m2, other=0.0).to(tl.float32)
            q_val = tl.load(qju_ptr + (e * 3 + k) * EQ + c_q, mask=(m3 | m4), other=0.0).to(tl.float32)
            b_val = tl.load(b_ptr + (e * 3 + k) * DB + c_b, mask=m5, other=0.0).to(tl.float32)
            basis = tl.where(m0, uk, tl.where(m1, pk, tl.where(m2, vn_val, tl.where(m3 | m4, q_val, b_val))))
            acc += basis * fv

        tl.store(out_ptr + (pid_m * 3 + k) * C_TOT + offs, acc, mask=mc)


    @triton.jit
    def _l1_5basis_bwd_edge_kernel(
        g_ptr, u_ptr, p_ptr, vn_ptr, svn0, svn1, svn2, qju_ptr, b_ptr, fv_ptr,
        src_idx_ptr, dst_idx_ptr,
        du_ptr, dp_ptr, dqj_ptr, db_ptr, dfv_ptr,
        EV: tl.constexpr, EQ: tl.constexpr, REM: tl.constexpr, DB: tl.constexpr,
        C_TOT: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mc = offs < C_TOT
        s = tl.load(src_idx_ptr + e)
        d = tl.load(dst_idx_ptr + e)
        fv = tl.load(fv_ptr + e * C_TOT + offs, mask=mc, other=0.0).to(tl.float32)

        m0 = offs < EV
        m1 = (offs >= EV) & (offs < 2 * EV)
        m2 = (offs >= 2 * EV) & (offs < 3 * EV)
        m3 = (offs >= 3 * EV) & (offs < (3 * EV + EQ))
        m4 = (offs >= (3 * EV + EQ)) & (offs < 4 * EV)
        m5 = (offs >= 4 * EV) & mc

        c_vn = tl.minimum(tl.maximum(offs - 2 * EV, 0), EV - 1)
        c_q = tl.where(
            m3,
            tl.minimum(tl.maximum(offs - 3 * EV, 0), EQ - 1),
            tl.minimum(tl.maximum(offs - (3 * EV + EQ), 0), EQ - 1),
        )
        c_b = tl.minimum(tl.maximum(offs - 4 * EV, 0), DB - 1)

        offs_eq = tl.arange(0, BLOCK_C)
        meq = offs_eq < EQ
        mrem = offs_eq < REM
        mdb = offs_eq < DB

        dfv_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(0, 3):
            gv = tl.load(g_ptr + (s * 3 + k) * C_TOT + offs, mask=mc, other=0.0).to(tl.float32)
            gf = gv * fv
            tl.store(du_ptr + e * 3 + k, tl.sum(tl.where(m0, gf, 0.0), axis=0))
            tl.store(dp_ptr + e * 3 + k, tl.sum(tl.where(m1, gf, 0.0), axis=0))

            # qj_u grad: main EQ slice + optional REM tail slice
            gq_main = tl.load(g_ptr + (s * 3 + k) * C_TOT + 3 * EV + offs_eq, mask=meq, other=0.0).to(tl.float32) * tl.load(
                fv_ptr + e * C_TOT + 3 * EV + offs_eq, mask=meq, other=0.0
            ).to(tl.float32)
            if REM > 0:
                gq_tail = tl.load(g_ptr + (s * 3 + k) * C_TOT + 3 * EV + EQ + offs_eq, mask=mrem, other=0.0).to(tl.float32) * tl.load(
                    fv_ptr + e * C_TOT + 3 * EV + EQ + offs_eq, mask=mrem, other=0.0
                ).to(tl.float32)
                gq_tot = gq_main + tl.where(mrem, gq_tail, 0.0)
            else:
                gq_tot = gq_main
            tl.store(dqj_ptr + (e * 3 + k) * EQ + offs_eq, gq_tot, mask=meq)

            gb_v = tl.load(g_ptr + (s * 3 + k) * C_TOT + 4 * EV + offs_eq, mask=mdb, other=0.0).to(tl.float32) * tl.load(
                fv_ptr + e * C_TOT + 4 * EV + offs_eq, mask=mdb, other=0.0
            ).to(tl.float32)
            tl.store(db_ptr + (e * 3 + k) * DB + offs_eq, gb_v, mask=mdb)

            uk = tl.load(u_ptr + e * 3 + k).to(tl.float32)
            pk = tl.load(p_ptr + e * 3 + k).to(tl.float32)
            vn_val = tl.load(vn_ptr + d * svn0 + k * svn1 + c_vn * svn2, mask=m2, other=0.0).to(tl.float32)
            q_val = tl.load(qju_ptr + (e * 3 + k) * EQ + c_q, mask=(m3 | m4), other=0.0).to(tl.float32)
            b_val = tl.load(b_ptr + (e * 3 + k) * DB + c_b, mask=m5, other=0.0).to(tl.float32)
            basis = tl.where(m0, uk, tl.where(m1, pk, tl.where(m2, vn_val, tl.where(m3 | m4, q_val, b_val))))
            dfv_acc += gv * basis

        tl.store(dfv_ptr + e * C_TOT + offs, dfv_acc, mask=mc)


    @triton.jit
    def _l1_5basis_bwd_dvn_kernel(
        g_ptr, fv_ptr, src_idx_ptr, dst_row_ptr, dst_perm_ptr, dvn_ptr,
        EV: tl.constexpr, C_TOT: tl.constexpr, BLOCK_EV: tl.constexpr,
    ):
        j = tl.program_id(0)
        k = tl.program_id(1)
        offs = tl.arange(0, BLOCK_EV)
        m = offs < EV
        start = tl.load(dst_row_ptr + j)
        end = tl.load(dst_row_ptr + j + 1)
        acc = tl.zeros([BLOCK_EV], dtype=tl.float32)
        c_off = 2 * EV + offs
        for p in range(start, end):
            e = tl.load(dst_perm_ptr + p)
            s = tl.load(src_idx_ptr + e)
            gv = tl.load(g_ptr + (s * 3 + k) * C_TOT + c_off, mask=m, other=0.0).to(tl.float32)
            fv = tl.load(fv_ptr + e * C_TOT + c_off, mask=m, other=0.0).to(tl.float32)
            acc += gv * fv
        tl.store(dvn_ptr + (j * 3 + k) * EV + offs, acc, mask=m)

    @triton.jit
    def _hash_insert_kernel(pos_ptr, batch_ptr, head_ptr, next_ptr, inv_cell, M, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < M
        x = tl.load(pos_ptr + offs * 3 + 0, mask=m, other=0.0).to(tl.float32)
        y = tl.load(pos_ptr + offs * 3 + 1, mask=m, other=0.0).to(tl.float32)
        z = tl.load(pos_ptr + offs * 3 + 2, mask=m, other=0.0).to(tl.float32)
        b = tl.load(batch_ptr + offs, mask=m, other=0).to(tl.int32)
        cx = tl.math.floor(x * inv_cell).to(tl.int32) & 31
        cy = tl.math.floor(y * inv_cell).to(tl.int32) & 31
        cz = tl.math.floor(z * inv_cell).to(tl.int32) & 31
        h = b * 32768 + cz * 1024 + cy * 32 + cx
        prev = tl.atomic_xchg(head_ptr + h, offs.to(tl.int32), mask=m)
        tl.store(next_ptr + offs, prev, mask=m)

    @triton.jit
    def _hash_count_kernel(
        pos_ptr, batch_ptr, shift_ptr, head_ptr, next_ptr, deg_ptr,
        inv_cell, r_list_sq, r_base, max_shift,
        USE_ROLE_BOUND: tl.constexpr,
    ):
        i = tl.program_id(0)
        xi = tl.load(pos_ptr + i * 3 + 0).to(tl.float32)
        yi = tl.load(pos_ptr + i * 3 + 1).to(tl.float32)
        zi = tl.load(pos_ptr + i * 3 + 2).to(tl.float32)
        bi = tl.load(batch_ptr + i).to(tl.int32)
        si = (tl.load(shift_ptr + i).to(tl.float32) * max_shift + r_base) if USE_ROLE_BOUND else 0.0
        cxi = tl.math.floor(xi * inv_cell).to(tl.int32)
        cyi = tl.math.floor(yi * inv_cell).to(tl.int32)
        czi = tl.math.floor(zi * inv_cell).to(tl.int32)
        b_base = bi * 32768
        cnt = 0
        for dz in range(-1, 2):
            bz = ((czi + dz) & 31) * 1024 + b_base
            for dy in range(-1, 2):
                by = ((cyi + dy) & 31) * 32 + bz
                for dx in range(-1, 2):
                    h = ((cxi + dx) & 31) + by
                    j = tl.load(head_ptr + h)
                    while j >= 0:
                        if j != i:
                            bj = tl.load(batch_ptr + j).to(tl.int32)
                            if bj == bi:
                                xj = tl.load(pos_ptr + j * 3 + 0).to(tl.float32)
                                yj = tl.load(pos_ptr + j * 3 + 1).to(tl.float32)
                                zj = tl.load(pos_ptr + j * 3 + 2).to(tl.float32)
                                ddx = xi - xj; ddy = yi - yj; ddz = zi - zj
                                dsq = ddx * ddx + ddy * ddy + ddz * ddz
                                if USE_ROLE_BOUND:
                                    r_p = si + tl.load(shift_ptr + j).to(tl.float32) * max_shift
                                    thr = r_p * r_p
                                else:
                                    thr = r_list_sq
                                if dsq < thr:
                                    cnt += 1
                        j = tl.load(next_ptr + j)
        tl.store(deg_ptr + i, cnt)

    @triton.jit
    def _hash_fill_kernel(
        pos_ptr, batch_ptr, shift_ptr, head_ptr, next_ptr, row_ptr, key_out_ptr,
        inv_cell, r_list_sq, r_base, max_shift,
        USE_ROLE_BOUND: tl.constexpr,
    ):
        i = tl.program_id(0)
        xi = tl.load(pos_ptr + i * 3 + 0).to(tl.float32)
        yi = tl.load(pos_ptr + i * 3 + 1).to(tl.float32)
        zi = tl.load(pos_ptr + i * 3 + 2).to(tl.float32)
        bi = tl.load(batch_ptr + i).to(tl.int32)
        si = (tl.load(shift_ptr + i).to(tl.float32) * max_shift + r_base) if USE_ROLE_BOUND else 0.0
        cxi = tl.math.floor(xi * inv_cell).to(tl.int32)
        cyi = tl.math.floor(yi * inv_cell).to(tl.int32)
        czi = tl.math.floor(zi * inv_cell).to(tl.int32)
        b_base = bi * 32768
        w_pos = tl.load(row_ptr + i)
        i_hi = i.to(tl.int64) << 24
        for dz in range(-1, 2):
            bz = ((czi + dz) & 31) * 1024 + b_base
            for dy in range(-1, 2):
                by = ((cyi + dy) & 31) * 32 + bz
                for dx in range(-1, 2):
                    h = ((cxi + dx) & 31) + by
                    j = tl.load(head_ptr + h)
                    while j >= 0:
                        if j != i:
                            bj = tl.load(batch_ptr + j).to(tl.int32)
                            if bj == bi:
                                xj = tl.load(pos_ptr + j * 3 + 0).to(tl.float32)
                                yj = tl.load(pos_ptr + j * 3 + 1).to(tl.float32)
                                zj = tl.load(pos_ptr + j * 3 + 2).to(tl.float32)
                                ddx = xi - xj; ddy = yi - yj; ddz = zi - zj
                                dsq = ddx * ddx + ddy * ddy + ddz * ddz
                                if USE_ROLE_BOUND:
                                    r_p = si + tl.load(shift_ptr + j).to(tl.float32) * max_shift
                                    thr = r_p * r_p
                                else:
                                    thr = r_list_sq
                                if dsq < thr:
                                    tl.store(key_out_ptr + w_pos, i_hi | j.to(tl.int64))
                                    w_pos += 1
                        j = tl.load(next_ptr + j)

    @triton.jit
    def _chunk_swiglu_fwd_kernel(x_ptr, sx0, y_ptr, D: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        m = offs < D
        g = tl.load(x_ptr + row * sx0 + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.load(x_ptr + row * sx0 + D + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * D + offs, (g * tl.sigmoid(g)) * v, mask=m)

    @triton.jit
    def _chunk_swiglu_bwd1_kernel(dy_ptr, sdy0, x_ptr, sx0, dx_ptr, D: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        m = offs < D
        dy = tl.load(dy_ptr + row * sdy0 + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(x_ptr + row * sx0 + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.load(x_ptr + row * sx0 + D + offs, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        D2: tl.constexpr = 2 * D
        tl.store(dx_ptr + row * D2 + offs, dy * v * dsilu, mask=m)
        tl.store(dx_ptr + row * D2 + D + offs, dy * silu, mask=m)

    @triton.jit
    def _dsq_only_rbf_fwd_kernel(
        dsq_ptr, centers_ptr, betas_ptr, freqs_ptr, alpha, inv_deff_max, r0_const,
        rbf_ptr, env_ptr, H: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        e = tl.program_id(0)
        dsq = tl.load(dsq_ptr + e).to(tl.float32)
        deff_rbf = tl.sqrt(dsq + r0_const * r0_const) - r0_const
        xv = deff_rbf * inv_deff_max
        ev, _, _ = _c3_cutoff_derivs_tl(xv)
        tl.store(env_ptr + e, ev)
        xi = tl.exp(-alpha * deff_rbf)
        offs = tl.arange(0, BLOCK_H)
        mh = offs < H
        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        u = xi - c
        phi = tl.exp(-b * (u * u))
        s0, _, _ = _safe_sinc_derivs_tl(xv * f)
        tl.store(rbf_ptr + e * (2 * H) + offs, ev * phi, mask=mh)
        tl.store(rbf_ptr + e * (2 * H) + H + offs, ev * s0, mask=mh)

    @triton.jit
    def _dsq_only_rbf_bwd_kernel(
        grbf_ptr, genv_ptr, HAS_GENV: tl.constexpr,
        dsq_ptr, centers_ptr, betas_ptr, freqs_ptr, alpha, inv_deff_max, r0_const,
        ddsq_ptr, H: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        e = tl.program_id(0)
        dsq = tl.load(dsq_ptr + e).to(tl.float32)
        dsoft_rbf = tl.sqrt(dsq + r0_const * r0_const)
        deff_rbf = dsoft_rbf - r0_const
        xv = deff_rbf * inv_deff_max
        ev, dev_dx, _ = _c3_cutoff_derivs_tl(xv)
        xi = tl.exp(-alpha * deff_rbf)
        offs = tl.arange(0, BLOCK_H)
        mh = offs < H
        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        gr0 = tl.load(grbf_ptr + e * (2 * H) + offs, mask=mh, other=0.0).to(tl.float32)
        gr1 = tl.load(grbf_ptr + e * (2 * H) + H + offs, mask=mh, other=0.0).to(tl.float32)
        u = xi - c
        phi = tl.exp(-b * (u * u))
        phi_u = -2.0 * b * u * phi
        s0, s1, _ = _safe_sinc_derivs_tl(xv * f)
        dxi = tl.sum(gr0 * ev * phi_u, axis=0)
        dxv = tl.sum(gr1 * ev * (f * s1), axis=0)
        denv = (tl.load(genv_ptr + e).to(tl.float32) if HAS_GENV else 0.0) + tl.sum(gr0 * phi + gr1 * s0, axis=0)
        ddeff_rbf = dxi * (-alpha * xi) + (dxv + denv * dev_dx) * inv_deff_max
        tl.store(ddsq_ptr + e, ddeff_rbf * (0.5 / dsoft_rbf))

    @triton.jit
    def _edge_kinematics_rbf_fwd_kernel(
        mu_ptr, src_ptr, dst_ptr, r0_ptr,
        centers_ptr, betas_ptr, freqs_ptr, alpha, inv_deff_max, r0_const,
        dmu_ptr, dsq_ptr, dsoft_ptr, deff_ptr, usoft_ptr, unsq_ptr, rbf_ptr, env_ptr,
        H: tl.constexpr, R0_IS_TENSOR: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        e = tl.program_id(0)
        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        dx = tl.load(mu_ptr + s * 3 + 0).to(tl.float32) - tl.load(mu_ptr + d * 3 + 0).to(tl.float32)
        dy = tl.load(mu_ptr + s * 3 + 1).to(tl.float32) - tl.load(mu_ptr + d * 3 + 1).to(tl.float32)
        dz = tl.load(mu_ptr + s * 3 + 2).to(tl.float32) - tl.load(mu_ptr + d * 3 + 2).to(tl.float32)
        dsq = dx * dx + dy * dy + dz * dz
        r0_e = tl.load(r0_ptr + e).to(tl.float32) if R0_IS_TENSOR else r0_const
        dsoft = tl.sqrt(dsq + r0_e * r0_e)
        inv_dsoft = 1.0 / dsoft
        deff = dsoft - r0_e
        ux = dx * inv_dsoft; uy = dy * inv_dsoft; uz = dz * inv_dsoft
        unsq = ux * ux + uy * uy + uz * uz

        tl.store(dmu_ptr + e * 3 + 0, dx); tl.store(dmu_ptr + e * 3 + 1, dy); tl.store(dmu_ptr + e * 3 + 2, dz)
        tl.store(dsq_ptr + e, dsq); tl.store(dsoft_ptr + e, dsoft); tl.store(deff_ptr + e, deff)
        tl.store(usoft_ptr + e * 3 + 0, ux); tl.store(usoft_ptr + e * 3 + 1, uy); tl.store(usoft_ptr + e * 3 + 2, uz)
        tl.store(unsq_ptr + e, unsq)

        deff_rbf = tl.sqrt(dsq + r0_const * r0_const) - r0_const
        xv = deff_rbf * inv_deff_max
        ev, _, _ = _c3_cutoff_derivs_tl(xv)
        tl.store(env_ptr + e, ev)
        xi = tl.exp(-alpha * deff_rbf)
        offs = tl.arange(0, BLOCK_H)
        mh = offs < H
        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        u = xi - c
        phi = tl.exp(-b * (u * u))
        s0, _, _ = _safe_sinc_derivs_tl(xv * f)
        tl.store(rbf_ptr + e * (2 * H) + offs, ev * phi, mask=mh)
        tl.store(rbf_ptr + e * (2 * H) + H + offs, ev * s0, mask=mh)

    @triton.jit
    def _edge_kinematics_rbf_bwd_kernel(
        gdmu_ptr, gdsq_ptr, gdsoft_ptr, gdeff_ptr, gusoft_ptr, gunsq_ptr, grbf_ptr, genv_ptr,
        dmu_ptr, dsq_ptr, r0_ptr,
        centers_ptr, betas_ptr, freqs_ptr, alpha, inv_deff_max, r0_const,
        ddmu_out_ptr,
        H: tl.constexpr, R0_IS_TENSOR: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        e = tl.program_id(0)
        dx = tl.load(dmu_ptr + e * 3 + 0).to(tl.float32)
        dy = tl.load(dmu_ptr + e * 3 + 1).to(tl.float32)
        dz = tl.load(dmu_ptr + e * 3 + 2).to(tl.float32)
        dsq = tl.load(dsq_ptr + e).to(tl.float32)
        r0_e = tl.load(r0_ptr + e).to(tl.float32) if R0_IS_TENSOR else r0_const
        dsoft = tl.sqrt(dsq + r0_e * r0_e)
        inv_dsoft = 1.0 / dsoft
        ux = dx * inv_dsoft; uy = dy * inv_dsoft; uz = dz * inv_dsoft

        dsoft_rbf = tl.sqrt(dsq + r0_const * r0_const)
        deff_rbf = dsoft_rbf - r0_const
        xv = deff_rbf * inv_deff_max
        ev, dev_dx, _ = _c3_cutoff_derivs_tl(xv)
        xi = tl.exp(-alpha * deff_rbf)

        offs = tl.arange(0, BLOCK_H)
        mh = offs < H
        c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
        gr0 = tl.load(grbf_ptr + e * (2 * H) + offs, mask=mh, other=0.0).to(tl.float32)
        gr1 = tl.load(grbf_ptr + e * (2 * H) + H + offs, mask=mh, other=0.0).to(tl.float32)

        u = xi - c
        phi = tl.exp(-b * (u * u))
        phi_u = -2.0 * b * u * phi
        s0, s1, _ = _safe_sinc_derivs_tl(xv * f)

        dxi = tl.sum(gr0 * ev * phi_u, axis=0)
        dxv = tl.sum(gr1 * ev * (f * s1), axis=0)
        denv = tl.load(genv_ptr + e).to(tl.float32) + tl.sum(gr0 * phi + gr1 * s0, axis=0)
        ddeff_rbf = dxi * (-alpha * xi) + (dxv + denv * dev_dx) * inv_deff_max
        g_dsq_rbf = ddeff_rbf * (0.5 / dsoft_rbf)

        gunsq = tl.load(gunsq_ptr + e).to(tl.float32)
        gux = tl.load(gusoft_ptr + e * 3 + 0).to(tl.float32) + 2.0 * gunsq * ux
        guy = tl.load(gusoft_ptr + e * 3 + 1).to(tl.float32) + 2.0 * gunsq * uy
        guz = tl.load(gusoft_ptr + e * 3 + 2).to(tl.float32) + 2.0 * gunsq * uz

        d_inv_ds = dx * gux + dy * guy + dz * guz
        gdsoft_tot = tl.load(gdsoft_ptr + e).to(tl.float32) + tl.load(gdeff_ptr + e).to(tl.float32) - d_inv_ds * (inv_dsoft * inv_dsoft)
        gdsq_tot = tl.load(gdsq_ptr + e).to(tl.float32) + g_dsq_rbf + gdsoft_tot * (0.5 * inv_dsoft)

        c2 = 2.0 * gdsq_tot
        tl.store(ddmu_out_ptr + e * 3 + 0, tl.load(gdmu_ptr + e * 3 + 0).to(tl.float32) + gux * inv_dsoft + c2 * dx)
        tl.store(ddmu_out_ptr + e * 3 + 1, tl.load(gdmu_ptr + e * 3 + 1).to(tl.float32) + guy * inv_dsoft + c2 * dy)
        tl.store(ddmu_out_ptr + e * 3 + 2, tl.load(gdmu_ptr + e * 3 + 2).to(tl.float32) + guz * inv_dsoft + c2 * dz)

    @triton.jit
    def _geom_34body_fwd_kernel(
        ve_ptr, qe_ptr, bn_ptr, bedge_ptr,
        u_ptr, dsq_ptr, dsoft_ptr, unsq_ptr,
        iov_ptr, em_ptr, ldet_ptr, stri_ptr, strj_ptr, cov_ptr, tr_ptr,
        rbf_ptr, tau_sq_ptr, src_ptr, dst_ptr,
        egeom_ptr, qiu_ptr, qju_ptr,
        HAS_OVERLAP: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, 32)
        m8 = offs < 8
        m16 = offs < 16
        c16 = tl.minimum(offs, 15)
        c8 = tl.minimum(offs, 7)

        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)
        dsq = tl.load(dsq_ptr + e).to(tl.float32)
        dsoft = tl.load(dsoft_ptr + e).to(tl.float32)
        unsq = tl.load(unsq_ptr + e).to(tl.float32)
        stri = tl.load(stri_ptr + e).to(tl.float32)
        strj = tl.load(strj_ptr + e).to(tl.float32)
        tr_s = tl.load(tr_ptr + e).to(tl.float32)

        OV: tl.constexpr = 6 if HAS_OVERLAP else 0
        D_GEOM: tl.constexpr = OV + 264
        ebase = e * D_GEOM

        if HAS_OVERLAP:
            m0 = offs == 0
            tl.store(egeom_ptr + ebase + 0 + offs, tl.load(iov_ptr + e).to(tl.float32), mask=m0)
            tl.store(egeom_ptr + ebase + 1 + offs, tl.load(em_ptr + e).to(tl.float32), mask=m0)
            tl.store(egeom_ptr + ebase + 2 + offs, tl.load(ldet_ptr + e).to(tl.float32) * 0.1, mask=m0)
            tl.store(egeom_ptr + ebase + 3 + offs, stri, mask=m0)
            tl.store(egeom_ptr + ebase + 4 + offs, strj, mask=m0)
            tl.store(egeom_ptr + ebase + 5 + offs, tl.load(cov_ptr + e).to(tl.float32), mask=m0)

        tl.store(egeom_ptr + ebase + OV + offs, tl.load(rbf_ptr + e * 32 + offs).to(tl.float32))

        vs_b = s * 384; vd_b = d * 384
        vdi_x = tl.load(ve_ptr + vs_b + 0 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdi_y = tl.load(ve_ptr + vs_b + 1 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdi_z = tl.load(ve_ptr + vs_b + 2 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdj_x = tl.load(ve_ptr + vd_b + 0 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdj_y = tl.load(ve_ptr + vd_b + 1 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdj_z = tl.load(ve_ptr + vd_b + 2 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)

        vd_ui = vdi_x * ux + vdi_y * uy + vdi_z * uz
        vd_uj = vdj_x * ux + vdj_y * uy + vdj_z * uz
        vd_dot = vdi_x * vdj_x + vdi_y * vdj_y + vdi_z * vdj_z

        tr_u = unsq * (1.0 / 3.0)
        t00 = ux * ux - tr_u; t01 = ux * uy; t02 = ux * uz
        t11 = uy * uy - tr_u; t12 = uy * uz; t22 = uz * uz - tr_u

        qs_b = s * 360 + 32 + c8; qd_b = d * 360 + 32 + c8
        qfi = (
            tl.load(qe_ptr + qs_b + 0 * 40, mask=m8, other=0.0).to(tl.float32) * t00
            + tl.load(qe_ptr + qs_b + 1 * 40, mask=m8, other=0.0).to(tl.float32) * t01
            + tl.load(qe_ptr + qs_b + 2 * 40, mask=m8, other=0.0).to(tl.float32) * t02
            + tl.load(qe_ptr + qs_b + 3 * 40, mask=m8, other=0.0).to(tl.float32) * t01
            + tl.load(qe_ptr + qs_b + 4 * 40, mask=m8, other=0.0).to(tl.float32) * t11
            + tl.load(qe_ptr + qs_b + 5 * 40, mask=m8, other=0.0).to(tl.float32) * t12
            + tl.load(qe_ptr + qs_b + 6 * 40, mask=m8, other=0.0).to(tl.float32) * t02
            + tl.load(qe_ptr + qs_b + 7 * 40, mask=m8, other=0.0).to(tl.float32) * t12
            + tl.load(qe_ptr + qs_b + 8 * 40, mask=m8, other=0.0).to(tl.float32) * t22
        )
        qfj = (
            tl.load(qe_ptr + qd_b + 0 * 40, mask=m8, other=0.0).to(tl.float32) * t00
            + tl.load(qe_ptr + qd_b + 1 * 40, mask=m8, other=0.0).to(tl.float32) * t01
            + tl.load(qe_ptr + qd_b + 2 * 40, mask=m8, other=0.0).to(tl.float32) * t02
            + tl.load(qe_ptr + qd_b + 3 * 40, mask=m8, other=0.0).to(tl.float32) * t01
            + tl.load(qe_ptr + qd_b + 4 * 40, mask=m8, other=0.0).to(tl.float32) * t11
            + tl.load(qe_ptr + qd_b + 5 * 40, mask=m8, other=0.0).to(tl.float32) * t12
            + tl.load(qe_ptr + qd_b + 6 * 40, mask=m8, other=0.0).to(tl.float32) * t02
            + tl.load(qe_ptr + qd_b + 7 * 40, mask=m8, other=0.0).to(tl.float32) * t12
            + tl.load(qe_ptr + qd_b + 8 * 40, mask=m8, other=0.0).to(tl.float32) * t22
        )

        tau_sq = tl.load(tau_sq_ptr + c8, mask=m8, other=1.0).to(tl.float32)
        sig_par = (stri + strj) + tau_sq
        sig_iso = tr_s * (1.0 / 3.0) + tau_sq
        inv_sp = 1.0 / sig_par
        inv_si = 1.0 / sig_iso
        I_f0 = tl.exp(-0.5 * dsq * inv_sp) * tl.rsqrt(sig_par) * inv_si
        sc_dip = dsoft * inv_sp
        I_f1 = I_f0 * (vd_dot * inv_si - (vd_ui * sc_dip) * (vd_uj * sc_dip))
        I_f2 = I_f0 * (0.5 * (qfi + qfj) + qfi * qfj)

        o_f = ebase + OV + 32
        tl.store(egeom_ptr + o_f + 0 + offs, I_f0, mask=m8)
        tl.store(egeom_ptr + o_f + 8 + offs, I_f1, mask=m8)
        tl.store(egeom_ptr + o_f + 16 + offs, I_f2, mask=m8)

        vtil_x = tl.load(ve_ptr + vs_b + 0 * 128 + c16, mask=m16, other=0.0).to(tl.float32)
        vtil_y = tl.load(ve_ptr + vs_b + 1 * 128 + c16, mask=m16, other=0.0).to(tl.float32)
        vtil_z = tl.load(ve_ptr + vs_b + 2 * 128 + c16, mask=m16, other=0.0).to(tl.float32)
        vtjl_x = tl.load(ve_ptr + vd_b + 0 * 128 + 32 + c16, mask=m16, other=0.0).to(tl.float32)
        vtjl_y = tl.load(ve_ptr + vd_b + 1 * 128 + 32 + c16, mask=m16, other=0.0).to(tl.float32)
        vtjl_z = tl.load(ve_ptr + vd_b + 2 * 128 + 32 + c16, mask=m16, other=0.0).to(tl.float32)

        pi_l = vtil_x * ux + vtil_y * uy + vtil_z * uz
        pj_l = vtjl_x * ux + vtjl_y * uy + vtjl_z * uz
        vt_dot = vtil_x * vtjl_x + vtil_y * vtjl_y + vtil_z * vtjl_z
        trans_cos = vt_dot * unsq - pi_l * pj_l

        p0 = 2 * c16; p1 = p0 + 1
        ax0 = tl.load(ve_ptr + vs_b + 0 * 128 + p0, mask=m16, other=0.0).to(tl.float32)
        ay0 = tl.load(ve_ptr + vs_b + 1 * 128 + p0, mask=m16, other=0.0).to(tl.float32)
        az0 = tl.load(ve_ptr + vs_b + 2 * 128 + p0, mask=m16, other=0.0).to(tl.float32)
        bx0 = tl.load(ve_ptr + vd_b + 0 * 128 + 32 + p0, mask=m16, other=0.0).to(tl.float32)
        by0 = tl.load(ve_ptr + vd_b + 1 * 128 + 32 + p0, mask=m16, other=0.0).to(tl.float32)
        bz0 = tl.load(ve_ptr + vd_b + 2 * 128 + 32 + p0, mask=m16, other=0.0).to(tl.float32)
        det0 = (ay0 * bz0 - az0 * by0) * ux + (az0 * bx0 - ax0 * bz0) * uy + (ax0 * by0 - ay0 * bx0) * uz

        ax1 = tl.load(ve_ptr + vs_b + 0 * 128 + p1, mask=m16, other=0.0).to(tl.float32)
        ay1 = tl.load(ve_ptr + vs_b + 1 * 128 + p1, mask=m16, other=0.0).to(tl.float32)
        az1 = tl.load(ve_ptr + vs_b + 2 * 128 + p1, mask=m16, other=0.0).to(tl.float32)
        bx1 = tl.load(ve_ptr + vd_b + 0 * 128 + 32 + p1, mask=m16, other=0.0).to(tl.float32)
        by1 = tl.load(ve_ptr + vd_b + 1 * 128 + 32 + p1, mask=m16, other=0.0).to(tl.float32)
        bz1 = tl.load(ve_ptr + vd_b + 2 * 128 + 32 + p1, mask=m16, other=0.0).to(tl.float32)
        det1 = (ay1 * bz1 - az1 * by1) * ux + (az1 * bx1 - ax1 * bz1) * uy + (ax1 * by1 - ay1 * bx1) * uz

        o_t = o_f + 24
        tl.store(egeom_ptr + o_t + 0 + offs, pi_l, mask=m16)
        tl.store(egeom_ptr + o_t + 16 + offs, pj_l, mask=m16)
        tl.store(egeom_ptr + o_t + 32 + offs, trans_cos, mask=m16)
        tl.store(egeom_ptr + o_t + 48 + offs, det0 * det1, mask=m16)

        qi_b = s * 360 + c16; qj_b = d * 360 + 16 + c16
        qi00 = tl.load(qe_ptr + qi_b + 0 * 40, mask=m16, other=0.0).to(tl.float32); qi01 = tl.load(qe_ptr + qi_b + 1 * 40, mask=m16, other=0.0).to(tl.float32); qi02 = tl.load(qe_ptr + qi_b + 2 * 40, mask=m16, other=0.0).to(tl.float32)
        qi10 = tl.load(qe_ptr + qi_b + 3 * 40, mask=m16, other=0.0).to(tl.float32); qi11 = tl.load(qe_ptr + qi_b + 4 * 40, mask=m16, other=0.0).to(tl.float32); qi12 = tl.load(qe_ptr + qi_b + 5 * 40, mask=m16, other=0.0).to(tl.float32)
        qi20 = tl.load(qe_ptr + qi_b + 6 * 40, mask=m16, other=0.0).to(tl.float32); qi21 = tl.load(qe_ptr + qi_b + 7 * 40, mask=m16, other=0.0).to(tl.float32); qi22 = tl.load(qe_ptr + qi_b + 8 * 40, mask=m16, other=0.0).to(tl.float32)

        qj00 = tl.load(qe_ptr + qj_b + 0 * 40, mask=m16, other=0.0).to(tl.float32); qj01 = tl.load(qe_ptr + qj_b + 1 * 40, mask=m16, other=0.0).to(tl.float32); qj02 = tl.load(qe_ptr + qj_b + 2 * 40, mask=m16, other=0.0).to(tl.float32)
        qj10 = tl.load(qe_ptr + qj_b + 3 * 40, mask=m16, other=0.0).to(tl.float32); qj11 = tl.load(qe_ptr + qj_b + 4 * 40, mask=m16, other=0.0).to(tl.float32); qj12 = tl.load(qe_ptr + qj_b + 5 * 40, mask=m16, other=0.0).to(tl.float32)
        qj20 = tl.load(qe_ptr + qj_b + 6 * 40, mask=m16, other=0.0).to(tl.float32); qj21 = tl.load(qe_ptr + qj_b + 7 * 40, mask=m16, other=0.0).to(tl.float32); qj22 = tl.load(qe_ptr + qj_b + 8 * 40, mask=m16, other=0.0).to(tl.float32)

        qiu_x = qi00 * ux + qi10 * uy + qi20 * uz; qiu_y = qi01 * ux + qi11 * uy + qi21 * uz; qiu_z = qi02 * ux + qi12 * uy + qi22 * uz
        qju_x = qj00 * ux + qj10 * uy + qj20 * uz; qju_y = qj01 * ux + qj11 * uy + qj21 * uz; qju_z = qj02 * ux + qj12 * uy + qj22 * uz

        eq_b = e * 48 + offs
        tl.store(qiu_ptr + eq_b + 0 * 16, qiu_x, mask=m16); tl.store(qiu_ptr + eq_b + 1 * 16, qiu_y, mask=m16); tl.store(qiu_ptr + eq_b + 2 * 16, qiu_z, mask=m16)
        tl.store(qju_ptr + eq_b + 0 * 16, qju_x, mask=m16); tl.store(qju_ptr + eq_b + 1 * 16, qju_y, mask=m16); tl.store(qju_ptr + eq_b + 2 * 16, qju_z, mask=m16)

        qi_uu = qiu_x * ux + qiu_y * uy + qiu_z * uz
        qj_uu = qju_x * ux + qju_y * uy + qju_z * uz
        qq_cos = qi00*qj00 + qi01*qj01 + qi02*qj02 + qi10*qj10 + qi11*qj11 + qi12*qj12 + qi20*qj20 + qi21*qj21 + qi22*qj22
        vneq_x = tl.load(ve_ptr + vd_b + 0 * 128 + 104 + c16, mask=m16, other=0.0).to(tl.float32)
        vneq_y = tl.load(ve_ptr + vd_b + 1 * 128 + 104 + c16, mask=m16, other=0.0).to(tl.float32)
        vneq_z = tl.load(ve_ptr + vd_b + 2 * 128 + 104 + c16, mask=m16, other=0.0).to(tl.float32)
        quv_inv = vneq_x * qiu_x + vneq_y * qiu_y + vneq_z * qiu_z
        q_perp = (qiu_x * qju_x + qiu_y * qju_y + qiu_z * qju_z) * unsq - qi_uu * qj_uu

        o_q = o_t + 64
        tl.store(egeom_ptr + o_q + 0 + offs, qi_uu, mask=m16)
        tl.store(egeom_ptr + o_q + 16 + offs, qj_uu, mask=m16)
        tl.store(egeom_ptr + o_q + 32 + offs, qq_cos, mask=m16)
        tl.store(egeom_ptr + o_q + 48 + offs, quv_inv, mask=m16)
        tl.store(egeom_ptr + o_q + 64 + offs, q_perp, mask=m16)

        bnx = tl.load(bn_ptr + eq_b + 0 * 16, mask=m16, other=0.0).to(tl.float32)
        bny = tl.load(bn_ptr + eq_b + 1 * 16, mask=m16, other=0.0).to(tl.float32)
        bnz = tl.load(bn_ptr + eq_b + 2 * 16, mask=m16, other=0.0).to(tl.float32)
        bex = tl.load(bedge_ptr + eq_b + 0 * 16, mask=m16, other=0.0).to(tl.float32)
        bey = tl.load(bedge_ptr + eq_b + 1 * 16, mask=m16, other=0.0).to(tl.float32)
        bez = tl.load(bedge_ptr + eq_b + 2 * 16, mask=m16, other=0.0).to(tl.float32)

        vbi_x = tl.load(ve_ptr + vs_b + 0 * 128 + 64 + c16, mask=m16, other=0.0).to(tl.float32)
        vbi_y = tl.load(ve_ptr + vs_b + 1 * 128 + 64 + c16, mask=m16, other=0.0).to(tl.float32)
        vbi_z = tl.load(ve_ptr + vs_b + 2 * 128 + 64 + c16, mask=m16, other=0.0).to(tl.float32)
        vbj_x = tl.load(ve_ptr + vd_b + 0 * 128 + 80 + c16, mask=m16, other=0.0).to(tl.float32)
        vbj_y = tl.load(ve_ptr + vd_b + 1 * 128 + 80 + c16, mask=m16, other=0.0).to(tl.float32)
        vbj_z = tl.load(ve_ptr + vd_b + 2 * 128 + 80 + c16, mask=m16, other=0.0).to(tl.float32)

        o_b = o_q + 80
        tl.store(egeom_ptr + o_b + 0 + offs, vbi_x * bnx + vbi_y * bny + vbi_z * bnz, mask=m16)
        tl.store(egeom_ptr + o_b + 16 + offs, vbj_x * bnx + vbj_y * bny + vbj_z * bnz, mask=m16)
        tl.store(egeom_ptr + o_b + 32 + offs, bnx * ux + bny * uy + bnz * uz, mask=m16)
        tl.store(egeom_ptr + o_b + 48 + offs, tl.sqrt(bex * bex + bey * bey + bez * bez + 1e-8), mask=m16)

    @triton.jit
    def _geom_34body_bwd_kernel(
        ge_ptr, gqiu_ptr, gqju_ptr,
        ve_ptr, qe_ptr, bn_ptr, bedge_ptr,
        u_ptr, dsq_ptr, dsoft_ptr, unsq_ptr,
        stri_ptr, strj_ptr, tr_ptr, tau_sq_ptr, src_ptr, dst_ptr,
        dve_ptr, dqe_ptr, dbn_ptr, dbedge_ptr,
        du_ptr, ddsq_ptr, ddsoft_ptr, dunsq_ptr,
        diov_ptr, dem_ptr, dldet_ptr, dstri_ptr, dstrj_ptr, dcov_ptr, dtr_ptr, drbf_ptr,
        HAS_OVERLAP: tl.constexpr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, 32)
        m8 = offs < 8
        m16 = offs < 16
        c16 = tl.minimum(offs, 15)
        c8 = tl.minimum(offs, 7)

        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32)
        uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32)
        uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)
        dsq = tl.load(dsq_ptr + e).to(tl.float32)
        dsoft = tl.load(dsoft_ptr + e).to(tl.float32)
        unsq = tl.load(unsq_ptr + e).to(tl.float32)
        stri = tl.load(stri_ptr + e).to(tl.float32)
        strj = tl.load(strj_ptr + e).to(tl.float32)
        tr_s = tl.load(tr_ptr + e).to(tl.float32)

        OV: tl.constexpr = 6 if HAS_OVERLAP else 0
        D_GEOM: tl.constexpr = OV + 264
        ebase = e * D_GEOM

        g_stri_ov = 0.0
        g_strj_ov = 0.0
        if HAS_OVERLAP:
            m0 = offs == 0
            tl.store(diov_ptr + e + offs, tl.load(ge_ptr + ebase + 0).to(tl.float32), mask=m0)
            tl.store(dem_ptr + e + offs, tl.load(ge_ptr + ebase + 1).to(tl.float32), mask=m0)
            tl.store(dldet_ptr + e + offs, tl.load(ge_ptr + ebase + 2).to(tl.float32) * 0.1, mask=m0)
            tl.store(dcov_ptr + e + offs, tl.load(ge_ptr + ebase + 5).to(tl.float32), mask=m0)
            g_stri_ov = tl.load(ge_ptr + ebase + 3).to(tl.float32)
            g_strj_ov = tl.load(ge_ptr + ebase + 4).to(tl.float32)

        tl.store(drbf_ptr + e * 32 + offs, tl.load(ge_ptr + ebase + OV + offs).to(tl.float32))

        vs_b = s * 384; vd_b = d * 384
        dux_acc = 0.0; duy_acc = 0.0; duz_acc = 0.0
        dunsq_acc = 0.0

        o_f = ebase + OV + 32
        gf0 = tl.load(ge_ptr + o_f + 0 + offs, mask=m8, other=0.0).to(tl.float32)
        gf1 = tl.load(ge_ptr + o_f + 8 + offs, mask=m8, other=0.0).to(tl.float32)
        gf2 = tl.load(ge_ptr + o_f + 16 + offs, mask=m8, other=0.0).to(tl.float32)

        vdi_x = tl.load(ve_ptr + vs_b + 0 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdi_y = tl.load(ve_ptr + vs_b + 1 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdi_z = tl.load(ve_ptr + vs_b + 2 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdj_x = tl.load(ve_ptr + vd_b + 0 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdj_y = tl.load(ve_ptr + vd_b + 1 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)
        vdj_z = tl.load(ve_ptr + vd_b + 2 * 128 + 96 + c8, mask=m8, other=0.0).to(tl.float32)

        vd_ui = vdi_x * ux + vdi_y * uy + vdi_z * uz
        vd_uj = vdj_x * ux + vdj_y * uy + vdj_z * uz
        vd_dot = vdi_x * vdj_x + vdi_y * vdj_y + vdi_z * vdj_z

        tr_u = unsq * (1.0 / 3.0)
        t00 = ux * ux - tr_u; t01 = ux * uy; t02 = ux * uz
        t11 = uy * uy - tr_u; t12 = uy * uz; t22 = uz * uz - tr_u

        qs_b = s * 360 + 32 + c8; qd_b = d * 360 + 32 + c8
        qfi00 = tl.load(qe_ptr + qs_b + 0*40, mask=m8, other=0.0).to(tl.float32); qfi01 = tl.load(qe_ptr + qs_b + 1*40, mask=m8, other=0.0).to(tl.float32); qfi02 = tl.load(qe_ptr + qs_b + 2*40, mask=m8, other=0.0).to(tl.float32)
        qfi10 = tl.load(qe_ptr + qs_b + 3*40, mask=m8, other=0.0).to(tl.float32); qfi11 = tl.load(qe_ptr + qs_b + 4*40, mask=m8, other=0.0).to(tl.float32); qfi12 = tl.load(qe_ptr + qs_b + 5*40, mask=m8, other=0.0).to(tl.float32)
        qfi20 = tl.load(qe_ptr + qs_b + 6*40, mask=m8, other=0.0).to(tl.float32); qfi21 = tl.load(qe_ptr + qs_b + 7*40, mask=m8, other=0.0).to(tl.float32); qfi22 = tl.load(qe_ptr + qs_b + 8*40, mask=m8, other=0.0).to(tl.float32)

        qfj00 = tl.load(qe_ptr + qd_b + 0*40, mask=m8, other=0.0).to(tl.float32); qfj01 = tl.load(qe_ptr + qd_b + 1*40, mask=m8, other=0.0).to(tl.float32); qfj02 = tl.load(qe_ptr + qd_b + 2*40, mask=m8, other=0.0).to(tl.float32)
        qfj10 = tl.load(qe_ptr + qd_b + 3*40, mask=m8, other=0.0).to(tl.float32); qfj11 = tl.load(qe_ptr + qd_b + 4*40, mask=m8, other=0.0).to(tl.float32); qfj12 = tl.load(qe_ptr + qd_b + 5*40, mask=m8, other=0.0).to(tl.float32)
        qfj20 = tl.load(qe_ptr + qd_b + 6*40, mask=m8, other=0.0).to(tl.float32); qfj21 = tl.load(qe_ptr + qd_b + 7*40, mask=m8, other=0.0).to(tl.float32); qfj22 = tl.load(qe_ptr + qd_b + 8*40, mask=m8, other=0.0).to(tl.float32)

        qfi = qfi00*t00 + (qfi01+qfi10)*t01 + (qfi02+qfi20)*t02 + qfi11*t11 + (qfi12+qfi21)*t12 + qfi22*t22
        qfj = qfj00*t00 + (qfj01+qfj10)*t01 + (qfj02+qfj20)*t02 + qfj11*t11 + (qfj12+qfj21)*t12 + qfj22*t22

        tau_sq = tl.load(tau_sq_ptr + c8, mask=m8, other=1.0).to(tl.float32)
        sig_par = (stri + strj) + tau_sq
        sig_iso = tr_s * (1.0 / 3.0) + tau_sq
        inv_sp = 1.0 / sig_par
        inv_si = 1.0 / sig_iso
        I_f0 = tl.where(m8, tl.exp(-0.5 * dsq * inv_sp) * tl.rsqrt(sig_par) * inv_si, 0.0)
        sc_dip = dsoft * inv_sp
        dip_i = vd_ui * sc_dip; dip_j = vd_uj * sc_dip
        f1_fac = vd_dot * inv_si - dip_i * dip_j
        f2_fac = 0.5 * (qfi + qfj) + qfi * qfj

        g_If0_tot = gf0 + gf1 * f1_fac + gf2 * f2_fac
        g_vddot = gf1 * I_f0 * inv_si
        g_dipi = -gf1 * I_f0 * dip_j; g_dipj = -gf1 * I_f0 * dip_i
        g_vdui = g_dipi * sc_dip; g_vduj = g_dipj * sc_dip
        g_scd = g_dipi * vd_ui + g_dipj * vd_uj
        g_qfi = gf2 * I_f0 * (0.5 + qfj); g_qfj = gf2 * I_f0 * (0.5 + qfi)

        g_sp = g_If0_tot * I_f0 * (0.5 * dsq * inv_sp * inv_sp - 0.5 * inv_sp) - g_scd * sc_dip * inv_sp
        g_si = -g_If0_tot * I_f0 * inv_si - gf1 * I_f0 * vd_dot * inv_si * inv_si

        tl.store(ddsq_ptr + e, tl.sum(-0.5 * g_If0_tot * I_f0 * inv_sp, axis=0))
        tl.store(ddsoft_ptr + e, tl.sum(g_scd * inv_sp, axis=0))
        g_sp_sum = tl.sum(g_sp, axis=0)
        tl.store(dstri_ptr + e, g_stri_ov + g_sp_sum)
        tl.store(dstrj_ptr + e, g_strj_ov + g_sp_sum)
        tl.store(dtr_ptr + e, tl.sum(g_si, axis=0) * (1.0 / 3.0))

        tl.atomic_add(dve_ptr + vs_b + 0*128 + 96 + c8, g_vdui * ux + g_vddot * vdj_x, mask=m8)
        tl.atomic_add(dve_ptr + vs_b + 1*128 + 96 + c8, g_vdui * uy + g_vddot * vdj_y, mask=m8)
        tl.atomic_add(dve_ptr + vs_b + 2*128 + 96 + c8, g_vdui * uz + g_vddot * vdj_z, mask=m8)
        tl.atomic_add(dve_ptr + vd_b + 0*128 + 96 + c8, g_vduj * ux + g_vddot * vdi_x, mask=m8)
        tl.atomic_add(dve_ptr + vd_b + 1*128 + 96 + c8, g_vduj * uy + g_vddot * vdi_y, mask=m8)
        tl.atomic_add(dve_ptr + vd_b + 2*128 + 96 + c8, g_vduj * uz + g_vddot * vdi_z, mask=m8)

        tl.atomic_add(dqe_ptr + qs_b + 0*40, g_qfi * t00, mask=m8); tl.atomic_add(dqe_ptr + qs_b + 1*40, g_qfi * t01, mask=m8); tl.atomic_add(dqe_ptr + qs_b + 2*40, g_qfi * t02, mask=m8)
        tl.atomic_add(dqe_ptr + qs_b + 3*40, g_qfi * t01, mask=m8); tl.atomic_add(dqe_ptr + qs_b + 4*40, g_qfi * t11, mask=m8); tl.atomic_add(dqe_ptr + qs_b + 5*40, g_qfi * t12, mask=m8)
        tl.atomic_add(dqe_ptr + qs_b + 6*40, g_qfi * t02, mask=m8); tl.atomic_add(dqe_ptr + qs_b + 7*40, g_qfi * t12, mask=m8); tl.atomic_add(dqe_ptr + qs_b + 8*40, g_qfi * t22, mask=m8)

        tl.atomic_add(dqe_ptr + qd_b + 0*40, g_qfj * t00, mask=m8); tl.atomic_add(dqe_ptr + qd_b + 1*40, g_qfj * t01, mask=m8); tl.atomic_add(dqe_ptr + qd_b + 2*40, g_qfj * t02, mask=m8)
        tl.atomic_add(dqe_ptr + qd_b + 3*40, g_qfj * t01, mask=m8); tl.atomic_add(dqe_ptr + qd_b + 4*40, g_qfj * t11, mask=m8); tl.atomic_add(dqe_ptr + qd_b + 5*40, g_qfj * t12, mask=m8)
        tl.atomic_add(dqe_ptr + qd_b + 6*40, g_qfj * t02, mask=m8); tl.atomic_add(dqe_ptr + qd_b + 7*40, g_qfj * t12, mask=m8); tl.atomic_add(dqe_ptr + qd_b + 8*40, g_qfj * t22, mask=m8)

        g00 = g_qfi*qfi00 + g_qfj*qfj00; g01 = g_qfi*(qfi01+qfi10) + g_qfj*(qfj01+qfj10); g02 = g_qfi*(qfi02+qfi20) + g_qfj*(qfj02+qfj20)
        g11 = g_qfi*qfi11 + g_qfj*qfj11; g12 = g_qfi*(qfi12+qfi21) + g_qfj*(qfj12+qfj21); g22 = g_qfi*qfi22 + g_qfj*qfj22
        gtr = (g00 + g11 + g22) * (1.0 / 3.0)
        dux_acc += tl.sum(tl.where(m8, g_vdui * vdi_x + g_vduj * vdj_x + 2.0 * (g00 - gtr) * ux + g01 * uy + g02 * uz, 0.0), axis=0)
        duy_acc += tl.sum(tl.where(m8, g_vdui * vdi_y + g_vduj * vdj_y + g01 * ux + 2.0 * (g11 - gtr) * uy + g12 * uz, 0.0), axis=0)
        duz_acc += tl.sum(tl.where(m8, g_vdui * vdi_z + g_vduj * vdj_z + g02 * ux + g12 * uy + 2.0 * (g22 - gtr) * uz, 0.0), axis=0)

        o_t = o_f + 24
        g_pil = tl.load(ge_ptr + o_t + 0 + offs, mask=m16, other=0.0).to(tl.float32)
        g_pjl = tl.load(ge_ptr + o_t + 16 + offs, mask=m16, other=0.0).to(tl.float32)
        g_tc = tl.load(ge_ptr + o_t + 32 + offs, mask=m16, other=0.0).to(tl.float32)
        g_se = tl.load(ge_ptr + o_t + 48 + offs, mask=m16, other=0.0).to(tl.float32)

        vtil_x = tl.load(ve_ptr + vs_b + 0*128 + c16, mask=m16, other=0.0).to(tl.float32)
        vtil_y = tl.load(ve_ptr + vs_b + 1*128 + c16, mask=m16, other=0.0).to(tl.float32)
        vtil_z = tl.load(ve_ptr + vs_b + 2*128 + c16, mask=m16, other=0.0).to(tl.float32)
        vtjl_x = tl.load(ve_ptr + vd_b + 0*128 + 32 + c16, mask=m16, other=0.0).to(tl.float32)
        vtjl_y = tl.load(ve_ptr + vd_b + 1*128 + 32 + c16, mask=m16, other=0.0).to(tl.float32)
        vtjl_z = tl.load(ve_ptr + vd_b + 2*128 + 32 + c16, mask=m16, other=0.0).to(tl.float32)

        pi_l = vtil_x * ux + vtil_y * uy + vtil_z * uz
        pj_l = vtjl_x * ux + vtjl_y * uy + vtjl_z * uz
        vt_dot = vtil_x * vtjl_x + vtil_y * vtjl_y + vtil_z * vtjl_z

        g_pil_tot = g_pil - g_tc * pj_l
        g_pjl_tot = g_pjl - g_tc * pi_l
        g_vtdot = g_tc * unsq
        dunsq_acc += tl.sum(tl.where(m16, g_tc * vt_dot, 0.0), axis=0)

        tl.atomic_add(dve_ptr + vs_b + 0*128 + c16, g_pil_tot * ux + g_vtdot * vtjl_x, mask=m16)
        tl.atomic_add(dve_ptr + vs_b + 1*128 + c16, g_pil_tot * uy + g_vtdot * vtjl_y, mask=m16)
        tl.atomic_add(dve_ptr + vs_b + 2*128 + c16, g_pil_tot * uz + g_vtdot * vtjl_z, mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 0*128 + 32 + c16, g_pjl_tot * ux + g_vtdot * vtil_x, mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 1*128 + 32 + c16, g_pjl_tot * uy + g_vtdot * vtil_y, mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 2*128 + 32 + c16, g_pjl_tot * uz + g_vtdot * vtil_z, mask=m16)

        p0 = 2 * c16; p1 = p0 + 1
        ax0 = tl.load(ve_ptr + vs_b + 0*128 + p0, mask=m16, other=0.0).to(tl.float32); ay0 = tl.load(ve_ptr + vs_b + 1*128 + p0, mask=m16, other=0.0).to(tl.float32); az0 = tl.load(ve_ptr + vs_b + 2*128 + p0, mask=m16, other=0.0).to(tl.float32)
        bx0 = tl.load(ve_ptr + vd_b + 0*128 + 32 + p0, mask=m16, other=0.0).to(tl.float32); by0 = tl.load(ve_ptr + vd_b + 1*128 + 32 + p0, mask=m16, other=0.0).to(tl.float32); bz0 = tl.load(ve_ptr + vd_b + 2*128 + 32 + p0, mask=m16, other=0.0).to(tl.float32)
        ax1 = tl.load(ve_ptr + vs_b + 0*128 + p1, mask=m16, other=0.0).to(tl.float32); ay1 = tl.load(ve_ptr + vs_b + 1*128 + p1, mask=m16, other=0.0).to(tl.float32); az1 = tl.load(ve_ptr + vs_b + 2*128 + p1, mask=m16, other=0.0).to(tl.float32)
        bx1 = tl.load(ve_ptr + vd_b + 0*128 + 32 + p1, mask=m16, other=0.0).to(tl.float32); by1 = tl.load(ve_ptr + vd_b + 1*128 + 32 + p1, mask=m16, other=0.0).to(tl.float32); bz1 = tl.load(ve_ptr + vd_b + 2*128 + 32 + p1, mask=m16, other=0.0).to(tl.float32)

        ab0x = ay0*bz0 - az0*by0; ab0y = az0*bx0 - ax0*bz0; ab0z = ax0*by0 - ay0*bx0
        ab1x = ay1*bz1 - az1*by1; ab1y = az1*bx1 - ax1*bz1; ab1z = ax1*by1 - ay1*bx1
        D0 = ab0x*ux + ab0y*uy + ab0z*uz; D1 = ab1x*ux + ab1y*uy + ab1z*uz
        w0 = g_se * D1; w1 = g_se * D0

        tl.atomic_add(dve_ptr + vs_b + 0*128 + p0, w0 * (by0*uz - bz0*uy), mask=m16); tl.atomic_add(dve_ptr + vs_b + 1*128 + p0, w0 * (bz0*ux - bx0*uz), mask=m16); tl.atomic_add(dve_ptr + vs_b + 2*128 + p0, w0 * (bx0*uy - by0*ux), mask=m16)
        tl.atomic_add(dve_ptr + vs_b + 0*128 + p1, w1 * (by1*uz - bz1*uy), mask=m16); tl.atomic_add(dve_ptr + vs_b + 1*128 + p1, w1 * (bz1*ux - bx1*uz), mask=m16); tl.atomic_add(dve_ptr + vs_b + 2*128 + p1, w1 * (bx1*uy - by1*ux), mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 0*128 + 32 + p0, w0 * (uy*az0 - uz*ay0), mask=m16); tl.atomic_add(dve_ptr + vd_b + 1*128 + 32 + p0, w0 * (uz*ax0 - ux*az0), mask=m16); tl.atomic_add(dve_ptr + vd_b + 2*128 + 32 + p0, w0 * (ux*ay0 - uy*ax0), mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 0*128 + 32 + p1, w1 * (uy*az1 - uz*ay1), mask=m16); tl.atomic_add(dve_ptr + vd_b + 1*128 + 32 + p1, w1 * (uz*ax1 - ux*az1), mask=m16); tl.atomic_add(dve_ptr + vd_b + 2*128 + 32 + p1, w1 * (ux*ay1 - uy*ax1), mask=m16)

        o_q = o_t + 64
        g_qiuu = tl.load(ge_ptr + o_q + 0 + offs, mask=m16, other=0.0).to(tl.float32)
        g_qjuu = tl.load(ge_ptr + o_q + 16 + offs, mask=m16, other=0.0).to(tl.float32)
        g_qqc = tl.load(ge_ptr + o_q + 32 + offs, mask=m16, other=0.0).to(tl.float32)
        g_quv = tl.load(ge_ptr + o_q + 48 + offs, mask=m16, other=0.0).to(tl.float32)
        g_qp = tl.load(ge_ptr + o_q + 64 + offs, mask=m16, other=0.0).to(tl.float32)

        qi_b = s * 360 + c16; qj_b = d * 360 + 16 + c16
        qi00 = tl.load(qe_ptr + qi_b + 0*40, mask=m16, other=0.0).to(tl.float32); qi01 = tl.load(qe_ptr + qi_b + 1*40, mask=m16, other=0.0).to(tl.float32); qi02 = tl.load(qe_ptr + qi_b + 2*40, mask=m16, other=0.0).to(tl.float32)
        qi10 = tl.load(qe_ptr + qi_b + 3*40, mask=m16, other=0.0).to(tl.float32); qi11 = tl.load(qe_ptr + qi_b + 4*40, mask=m16, other=0.0).to(tl.float32); qi12 = tl.load(qe_ptr + qi_b + 5*40, mask=m16, other=0.0).to(tl.float32)
        qi20 = tl.load(qe_ptr + qi_b + 6*40, mask=m16, other=0.0).to(tl.float32); qi21 = tl.load(qe_ptr + qi_b + 7*40, mask=m16, other=0.0).to(tl.float32); qi22 = tl.load(qe_ptr + qi_b + 8*40, mask=m16, other=0.0).to(tl.float32)

        qj00 = tl.load(qe_ptr + qj_b + 0*40, mask=m16, other=0.0).to(tl.float32); qj01 = tl.load(qe_ptr + qj_b + 1*40, mask=m16, other=0.0).to(tl.float32); qj02 = tl.load(qe_ptr + qj_b + 2*40, mask=m16, other=0.0).to(tl.float32)
        qj10 = tl.load(qe_ptr + qj_b + 3*40, mask=m16, other=0.0).to(tl.float32); qj11 = tl.load(qe_ptr + qj_b + 4*40, mask=m16, other=0.0).to(tl.float32); qj12 = tl.load(qe_ptr + qj_b + 5*40, mask=m16, other=0.0).to(tl.float32)
        qj20 = tl.load(qe_ptr + qj_b + 6*40, mask=m16, other=0.0).to(tl.float32); qj21 = tl.load(qe_ptr + qj_b + 7*40, mask=m16, other=0.0).to(tl.float32); qj22 = tl.load(qe_ptr + qj_b + 8*40, mask=m16, other=0.0).to(tl.float32)

        qiu_x = qi00*ux + qi10*uy + qi20*uz; qiu_y = qi01*ux + qi11*uy + qi21*uz; qiu_z = qi02*ux + qi12*uy + qi22*uz
        qju_x = qj00*ux + qj10*uy + qj20*uz; qju_y = qj01*ux + qj11*uy + qj21*uz; qju_z = qj02*ux + qj12*uy + qj22*uz
        qi_uu = qiu_x*ux + qiu_y*uy + qiu_z*uz; qj_uu = qju_x*ux + qju_y*uy + qju_z*uz
        qij_dot = qiu_x*qju_x + qiu_y*qju_y + qiu_z*qju_z

        vneq_x = tl.load(ve_ptr + vd_b + 0*128 + 104 + c16, mask=m16, other=0.0).to(tl.float32)
        vneq_y = tl.load(ve_ptr + vd_b + 1*128 + 104 + c16, mask=m16, other=0.0).to(tl.float32)
        vneq_z = tl.load(ve_ptr + vd_b + 2*128 + 104 + c16, mask=m16, other=0.0).to(tl.float32)
        tl.atomic_add(dve_ptr + vd_b + 0*128 + 104 + c16, g_quv * qiu_x, mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 1*128 + 104 + c16, g_quv * qiu_y, mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 2*128 + 104 + c16, g_quv * qiu_z, mask=m16)

        dunsq_acc += tl.sum(tl.where(m16, g_qp * qij_dot, 0.0), axis=0)
        g_qiuu_tot = g_qiuu - g_qp * qj_uu; g_qjuu_tot = g_qjuu - g_qp * qi_uu; g_qp_u = g_qp * unsq

        eq_b = e * 48 + offs
        gqiu_x = tl.load(gqiu_ptr + eq_b + 0*16, mask=m16, other=0.0).to(tl.float32) + g_qiuu_tot * ux + g_quv * vneq_x + g_qp_u * qju_x
        gqiu_y = tl.load(gqiu_ptr + eq_b + 1*16, mask=m16, other=0.0).to(tl.float32) + g_qiuu_tot * uy + g_quv * vneq_y + g_qp_u * qju_y
        gqiu_z = tl.load(gqiu_ptr + eq_b + 2*16, mask=m16, other=0.0).to(tl.float32) + g_qiuu_tot * uz + g_quv * vneq_z + g_qp_u * qju_z

        gqju_x = tl.load(gqju_ptr + eq_b + 0*16, mask=m16, other=0.0).to(tl.float32) + g_qjuu_tot * ux + g_qp_u * qiu_x
        gqju_y = tl.load(gqju_ptr + eq_b + 1*16, mask=m16, other=0.0).to(tl.float32) + g_qjuu_tot * uy + g_qp_u * qiu_y
        gqju_z = tl.load(gqju_ptr + eq_b + 2*16, mask=m16, other=0.0).to(tl.float32) + g_qjuu_tot * uz + g_qp_u * qiu_z

        tl.atomic_add(dqe_ptr + qi_b + 0*40, ux*gqiu_x + g_qqc*qj00, mask=m16); tl.atomic_add(dqe_ptr + qi_b + 1*40, ux*gqiu_y + g_qqc*qj01, mask=m16); tl.atomic_add(dqe_ptr + qi_b + 2*40, ux*gqiu_z + g_qqc*qj02, mask=m16)
        tl.atomic_add(dqe_ptr + qi_b + 3*40, uy*gqiu_x + g_qqc*qj10, mask=m16); tl.atomic_add(dqe_ptr + qi_b + 4*40, uy*gqiu_y + g_qqc*qj11, mask=m16); tl.atomic_add(dqe_ptr + qi_b + 5*40, uy*gqiu_z + g_qqc*qj12, mask=m16)
        tl.atomic_add(dqe_ptr + qi_b + 6*40, uz*gqiu_x + g_qqc*qj20, mask=m16); tl.atomic_add(dqe_ptr + qi_b + 7*40, uz*gqiu_y + g_qqc*qj21, mask=m16); tl.atomic_add(dqe_ptr + qi_b + 8*40, uz*gqiu_z + g_qqc*qj22, mask=m16)

        tl.atomic_add(dqe_ptr + qj_b + 0*40, ux*gqju_x + g_qqc*qi00, mask=m16); tl.atomic_add(dqe_ptr + qj_b + 1*40, ux*gqju_y + g_qqc*qi01, mask=m16); tl.atomic_add(dqe_ptr + qj_b + 2*40, ux*gqju_z + g_qqc*qi02, mask=m16)
        tl.atomic_add(dqe_ptr + qj_b + 3*40, uy*gqju_x + g_qqc*qi10, mask=m16); tl.atomic_add(dqe_ptr + qj_b + 4*40, uy*gqju_y + g_qqc*qi11, mask=m16); tl.atomic_add(dqe_ptr + qj_b + 5*40, uy*gqju_z + g_qqc*qi12, mask=m16)
        tl.atomic_add(dqe_ptr + qj_b + 6*40, uz*gqju_x + g_qqc*qi20, mask=m16); tl.atomic_add(dqe_ptr + qj_b + 7*40, uz*gqju_y + g_qqc*qi21, mask=m16); tl.atomic_add(dqe_ptr + qj_b + 8*40, uz*gqju_z + g_qqc*qi22, mask=m16)

        o_b = o_q + 80
        g_bivi = tl.load(ge_ptr + o_b + 0 + offs, mask=m16, other=0.0).to(tl.float32)
        g_bivj = tl.load(ge_ptr + o_b + 16 + offs, mask=m16, other=0.0).to(tl.float32)
        g_biu = tl.load(ge_ptr + o_b + 32 + offs, mask=m16, other=0.0).to(tl.float32)
        g_bmag = tl.load(ge_ptr + o_b + 48 + offs, mask=m16, other=0.0).to(tl.float32)

        bnx = tl.load(bn_ptr + eq_b + 0*16, mask=m16, other=0.0).to(tl.float32); bny = tl.load(bn_ptr + eq_b + 1*16, mask=m16, other=0.0).to(tl.float32); bnz = tl.load(bn_ptr + eq_b + 2*16, mask=m16, other=0.0).to(tl.float32)
        bex = tl.load(bedge_ptr + eq_b + 0*16, mask=m16, other=0.0).to(tl.float32); bey = tl.load(bedge_ptr + eq_b + 1*16, mask=m16, other=0.0).to(tl.float32); bez = tl.load(bedge_ptr + eq_b + 2*16, mask=m16, other=0.0).to(tl.float32)
        vbi_x = tl.load(ve_ptr + vs_b + 0*128 + 64 + c16, mask=m16, other=0.0).to(tl.float32); vbi_y = tl.load(ve_ptr + vs_b + 1*128 + 64 + c16, mask=m16, other=0.0).to(tl.float32); vbi_z = tl.load(ve_ptr + vs_b + 2*128 + 64 + c16, mask=m16, other=0.0).to(tl.float32)
        vbj_x = tl.load(ve_ptr + vd_b + 0*128 + 80 + c16, mask=m16, other=0.0).to(tl.float32); vbj_y = tl.load(ve_ptr + vd_b + 1*128 + 80 + c16, mask=m16, other=0.0).to(tl.float32); vbj_z = tl.load(ve_ptr + vd_b + 2*128 + 80 + c16, mask=m16, other=0.0).to(tl.float32)

        tl.atomic_add(dve_ptr + vs_b + 0*128 + 64 + c16, g_bivi * bnx, mask=m16); tl.atomic_add(dve_ptr + vs_b + 1*128 + 64 + c16, g_bivi * bny, mask=m16); tl.atomic_add(dve_ptr + vs_b + 2*128 + 64 + c16, g_bivi * bnz, mask=m16)
        tl.atomic_add(dve_ptr + vd_b + 0*128 + 80 + c16, g_bivj * bnx, mask=m16); tl.atomic_add(dve_ptr + vd_b + 1*128 + 80 + c16, g_bivj * bny, mask=m16); tl.atomic_add(dve_ptr + vd_b + 2*128 + 80 + c16, g_bivj * bnz, mask=m16)

        tl.store(dbn_ptr + eq_b + 0*16, g_bivi*vbi_x + g_bivj*vbj_x + g_biu*ux, mask=m16)
        tl.store(dbn_ptr + eq_b + 1*16, g_bivi*vbi_y + g_bivj*vbj_y + g_biu*uy, mask=m16)
        tl.store(dbn_ptr + eq_b + 2*16, g_bivi*vbi_z + g_bivj*vbj_z + g_biu*uz, mask=m16)

        inv_bm = g_bmag * tl.rsqrt(bex*bex + bey*bey + bez*bez + 1e-8)
        tl.store(dbedge_ptr + eq_b + 0*16, inv_bm * bex, mask=m16)
        tl.store(dbedge_ptr + eq_b + 1*16, inv_bm * bey, mask=m16)
        tl.store(dbedge_ptr + eq_b + 2*16, inv_bm * bez, mask=m16)

        dux_16 = g_pil_tot * vtil_x + g_pjl_tot * vtjl_x + w0 * ab0x + w1 * ab1x + g_qiuu_tot * qiu_x + g_qjuu_tot * qju_x + (qi00*gqiu_x + qi01*gqiu_y + qi02*gqiu_z) + (qj00*gqju_x + qj01*gqju_y + qj02*gqju_z) + g_biu * bnx
        duy_16 = g_pil_tot * vtil_y + g_pjl_tot * vtjl_y + w0 * ab0y + w1 * ab1y + g_qiuu_tot * qiu_y + g_qjuu_tot * qju_y + (qi10*gqiu_x + qi11*gqiu_y + qi12*gqiu_z) + (qj10*gqju_x + qj11*gqju_y + qj12*gqju_z) + g_biu * bny
        duz_16 = g_pil_tot * vtil_z + g_pjl_tot * vtjl_z + w0 * ab0z + w1 * ab1z + g_qiuu_tot * qiu_z + g_qjuu_tot * qju_z + (qi20*gqiu_x + qi21*gqiu_y + qi22*gqiu_z) + (qj20*gqju_x + qj21*gqju_y + qj22*gqju_z) + g_biu * bnz
        dux_acc += tl.sum(tl.where(m16, dux_16, 0.0), axis=0)
        duy_acc += tl.sum(tl.where(m16, duy_16, 0.0), axis=0)
        duz_acc += tl.sum(tl.where(m16, duz_16, 0.0), axis=0)

        tl.store(du_ptr + e * 3 + 0, dux_acc); tl.store(du_ptr + e * 3 + 1, duy_acc); tl.store(du_ptr + e * 3 + 2, duz_acc)
        tl.store(dunsq_ptr + e, dunsq_acc)

    @triton.jit
    def _htr_b_tiled_fwd_kernel(
        g_bg_ptr, sgb0, wn_bg_ptr, swb0, env_ptr,
        u_ptr, ve_ptr, qiu_ptr, qju_ptr, bedge_ptr, wt_ptr,
        src_ptr, dst_ptr, raw_bg_out_ptr, db_out_ptr, bnext_ptr,
        E, BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_e = pid * BM + tl.arange(0, BM)
        me = offs_e < E
        offs_c = tl.arange(0, 16)
        m2 = me[:, None]

        env = tl.load(env_ptr + offs_e, mask=me, other=0.0).to(tl.float32)[:, None]
        r0 = tl.load(g_bg_ptr + offs_e[:, None]*sgb0 + 0 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32) + tl.load(wn_bg_ptr + offs_e[:, None]*swb0 + 0 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(g_bg_ptr + offs_e[:, None]*sgb0 + 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32) + tl.load(wn_bg_ptr + offs_e[:, None]*swb0 + 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(g_bg_ptr + offs_e[:, None]*sgb0 + 32 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32) + tl.load(wn_bg_ptr + offs_e[:, None]*swb0 + 32 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(g_bg_ptr + offs_e[:, None]*sgb0 + 48 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32) + tl.load(wn_bg_ptr + offs_e[:, None]*swb0 + 48 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        tl.store(raw_bg_out_ptr + offs_e[:, None] * 64 + 0 + offs_c[None, :], r0, mask=m2)
        tl.store(raw_bg_out_ptr + offs_e[:, None] * 64 + 16 + offs_c[None, :], r1, mask=m2)
        tl.store(raw_bg_out_ptr + offs_e[:, None] * 64 + 32 + offs_c[None, :], r2, mask=m2)
        tl.store(raw_bg_out_ptr + offs_e[:, None] * 64 + 48 + offs_c[None, :], r3, mask=m2)
        gb0 = env * r0; gb1 = env * r1; gb2 = env * r2; gb3 = env * r3

        wt0 = tl.load(wt_ptr + (0 + offs_c)[:, None] * 16 + offs_c[None, :]).to(tl.float32)
        wt1 = tl.load(wt_ptr + (16 + offs_c)[:, None] * 16 + offs_c[None, :]).to(tl.float32)
        wt2 = tl.load(wt_ptr + (32 + offs_c)[:, None] * 16 + offs_c[None, :]).to(tl.float32)
        wt3 = tl.load(wt_ptr + (48 + offs_c)[:, None] * 16 + offs_c[None, :]).to(tl.float32)

        s = tl.load(src_ptr + offs_e, mask=me, other=0)
        d = tl.load(dst_ptr + offs_e, mask=me, other=0)

        for k in tl.static_range(0, 3):
            uk = tl.load(u_ptr + offs_e * 3 + k, mask=me, other=0.0).to(tl.float32)[:, None]
            vbi = tl.load(ve_ptr + (s * 3 + k)[:, None] * 128 + 64 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
            vbj = tl.load(ve_ptr + (d * 3 + k)[:, None] * 128 + 80 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
            qij = tl.load(qiu_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32) + tl.load(qju_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)

            db_k = (
                tl.dot(uk * gb0, wt0, input_precision="ieee")
                + tl.dot(vbi * gb1, wt1, input_precision="ieee")
                + tl.dot(vbj * gb2, wt2, input_precision="ieee")
                + tl.dot(qij * gb3, wt3, input_precision="ieee")
            )
            be_k = tl.load(bedge_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
            tl.store(db_out_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], db_k, mask=m2)
            tl.store(bnext_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], be_k + db_k, mask=m2)

    @triton.jit
    def _htr_b_tiled_bwd_kernel(
        gdb_ptr, gbn_ptr, HAS_GDB: tl.constexpr,
        raw_bg_ptr, env_ptr,
        u_ptr, ve_ptr, qiu_ptr, qju_ptr, w_ptr,
        src_ptr, dst_ptr,
        dg_bg_ptr, denv_ptr, du_ptr, dve_ptr, dqij_ptr, dbedge_ptr,
        E, BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_e = pid * BM + tl.arange(0, BM)
        me = offs_e < E
        offs_c = tl.arange(0, 16)
        m2 = me[:, None]

        env = tl.load(env_ptr + offs_e, mask=me, other=0.0).to(tl.float32)[:, None]
        r0 = tl.load(raw_bg_ptr + offs_e[:, None]*64 + 0 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(raw_bg_ptr + offs_e[:, None]*64 + 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(raw_bg_ptr + offs_e[:, None]*64 + 32 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(raw_bg_ptr + offs_e[:, None]*64 + 48 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        gb0 = env * r0; gb1 = env * r1; gb2 = env * r2; gb3 = env * r3

        w0 = tl.load(w_ptr + offs_c[:, None] * 64 + (0 + offs_c)[None, :]).to(tl.float32)
        w1 = tl.load(w_ptr + offs_c[:, None] * 64 + (16 + offs_c)[None, :]).to(tl.float32)
        w2 = tl.load(w_ptr + offs_c[:, None] * 64 + (32 + offs_c)[None, :]).to(tl.float32)
        w3 = tl.load(w_ptr + offs_c[:, None] * 64 + (48 + offs_c)[None, :]).to(tl.float32)

        s = tl.load(src_ptr + offs_e, mask=me, other=0)
        d = tl.load(dst_ptr + offs_e, mask=me, other=0)

        dgb0 = tl.zeros((BM, 16), dtype=tl.float32)
        dgb1 = tl.zeros((BM, 16), dtype=tl.float32)
        dgb2 = tl.zeros((BM, 16), dtype=tl.float32)
        dgb3 = tl.zeros((BM, 16), dtype=tl.float32)

        for k in tl.static_range(0, 3):
            g_bn = tl.load(gbn_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
            tl.store(dbedge_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], g_bn, mask=m2)
            g_tot = (g_bn + tl.load(gdb_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)) if HAS_GDB else g_bn

            dc0 = tl.dot(g_tot, w0, input_precision="ieee")
            dc1 = tl.dot(g_tot, w1, input_precision="ieee")
            dc2 = tl.dot(g_tot, w2, input_precision="ieee")
            dc3 = tl.dot(g_tot, w3, input_precision="ieee")

            uk = tl.load(u_ptr + offs_e * 3 + k, mask=me, other=0.0).to(tl.float32)[:, None]
            vbi = tl.load(ve_ptr + (s * 3 + k)[:, None] * 128 + 64 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
            vbj = tl.load(ve_ptr + (d * 3 + k)[:, None] * 128 + 80 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
            qij = tl.load(qiu_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32) + tl.load(qju_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)

            tl.store(du_ptr + offs_e * 3 + k, tl.sum(dc0 * gb0, axis=1), mask=me)
            tl.atomic_add(dve_ptr + (s * 3 + k)[:, None] * 128 + 64 + offs_c[None, :], dc1 * gb1, mask=m2)
            tl.atomic_add(dve_ptr + (d * 3 + k)[:, None] * 128 + 80 + offs_c[None, :], dc2 * gb2, mask=m2)
            tl.store(dqij_ptr + (offs_e * 3 + k)[:, None] * 16 + offs_c[None, :], dc3 * gb3, mask=m2)

            dgb0 += dc0 * uk; dgb1 += dc1 * vbi; dgb2 += dc2 * vbj; dgb3 += dc3 * qij

        tl.store(denv_ptr + offs_e, tl.sum(dgb0 * r0 + dgb1 * r1 + dgb2 * r2 + dgb3 * r3, axis=1), mask=me)
        tl.store(dg_bg_ptr + offs_e[:, None] * 64 + 0 + offs_c[None, :], dgb0 * env, mask=m2)
        tl.store(dg_bg_ptr + offs_e[:, None] * 64 + 16 + offs_c[None, :], dgb1 * env, mask=m2)
        tl.store(dg_bg_ptr + offs_e[:, None] * 64 + 32 + offs_c[None, :], dgb2 * env, mask=m2)
        tl.store(dg_bg_ptr + offs_e[:, None] * 64 + 48 + offs_c[None, :], dgb3 * env, mask=m2)

    @triton.jit
    def _graphon_attn_num_fwd_kernel(
        qk_ptr, g_attn_ptr, sg0, wn_attn_ptr, sw0, deff_ptr, decay_ptr, env_ptr,
        x_raw_ptr, num_ptr, H: tl.constexpr, scale,
    ):
        e = tl.program_id(0)
        offs_h = tl.arange(0, H)
        qk = tl.load(qk_ptr + e * H + offs_h).to(tl.float32) * scale
        ga = tl.load(g_attn_ptr + e * sg0 + offs_h).to(tl.float32)
        wa = tl.load(wn_attn_ptr + e * sw0 + offs_h).to(tl.float32)
        deff = tl.load(deff_ptr + e).to(tl.float32)
        env = tl.load(env_ptr + e).to(tl.float32)
        dec = tl.load(decay_ptr + offs_h).to(tl.float32)
        x = (qk + ga + wa) * 0.125
        tl.store(x_raw_ptr + e * H + offs_h, x)
        e2x = tl.exp(-2.0 * tl.abs(x))
        th = tl.where(x >= 0.0, (1.0 - e2x) / (1.0 + e2x), -(1.0 - e2x) / (1.0 + e2x))
        tl.store(num_ptr + e * H + offs_h, env * tl.exp(8.0 * th - deff * dec))

    @triton.jit
    def _graphon_attn_norm_fwd_kernel(
        num_ptr, sbias_ptr, ssb0, bias_add_ptr, src_row_ptr, attn_ptr, inv_den_ptr,
        H: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_h = tl.arange(0, H)
        sb = tl.load(sbias_ptr + m * ssb0 + offs_h).to(tl.float32) + tl.load(bias_add_ptr + offs_h).to(tl.float32)
        z = sb * 0.25
        e2z = tl.exp(-2.0 * tl.abs(z))
        th_z = tl.where(z >= 0.0, (1.0 - e2z) / (1.0 + e2z), -(1.0 - e2z) / (1.0 + e2z))
        acc = tl.exp(4.0 * th_z)
        start = tl.load(src_row_ptr + m)
        end = tl.load(src_row_ptr + m + 1)
        for e in range(start, end):
            acc += tl.load(num_ptr + e * H + offs_h).to(tl.float32)
        inv_den = 1.0 / acc
        tl.store(inv_den_ptr + m * H + offs_h, inv_den)
        for e in range(start, end):
            tl.store(attn_ptr + e * H + offs_h, tl.load(num_ptr + e * H + offs_h).to(tl.float32) * inv_den)

    @triton.jit
    def _graphon_attn_bwd_node_kernel(
        gattn_ptr, attn_ptr, inv_den_ptr, sbias_ptr, ssb0, bias_add_ptr, src_row_ptr,
        dot_sum_ptr, dsbias_ptr, H: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_h = tl.arange(0, H)
        start = tl.load(src_row_ptr + m)
        end = tl.load(src_row_ptr + m + 1)
        s_ga = tl.zeros([H], dtype=tl.float32)
        for e in range(start, end):
            s_ga += tl.load(gattn_ptr + e * H + offs_h).to(tl.float32) * tl.load(attn_ptr + e * H + offs_h).to(tl.float32)
        tl.store(dot_sum_ptr + m * H + offs_h, s_ga)
        inv_d = tl.load(inv_den_ptr + m * H + offs_h).to(tl.float32)
        sb = tl.load(sbias_ptr + m * ssb0 + offs_h).to(tl.float32) + tl.load(bias_add_ptr + offs_h).to(tl.float32)
        z = sb * 0.25
        e2z = tl.exp(-2.0 * tl.abs(z))
        th_z = tl.where(z >= 0.0, (1.0 - e2z) / (1.0 + e2z), -(1.0 - e2z) / (1.0 + e2z))
        tl.store(dsbias_ptr + m * H + offs_h, (-s_ga * inv_d) * tl.exp(4.0 * th_z) * (1.0 - th_z * th_z))

    @triton.jit
    def _graphon_attn_bwd_edge_kernel(
        gattn_ptr, attn_ptr, inv_den_ptr, dot_sum_ptr,
        x_raw_ptr, deff_ptr, decay_ptr, src_idx_ptr,
        dqk_ptr, dga_ptr, ddeff_ptr, denv_ptr,
        H: tl.constexpr, scale,
    ):
        e = tl.program_id(0)
        offs_h = tl.arange(0, H)
        s = tl.load(src_idx_ptr + e)
        ga_out = tl.load(gattn_ptr + e * H + offs_h).to(tl.float32)
        at = tl.load(attn_ptr + e * H + offs_h).to(tl.float32)
        inv_d = tl.load(inv_den_ptr + s * H + offs_h).to(tl.float32)
        s_ga = tl.load(dot_sum_ptr + s * H + offs_h).to(tl.float32)

        x = tl.load(x_raw_ptr + e * H + offs_h).to(tl.float32)
        deff = tl.load(deff_ptr + e).to(tl.float32)
        dec = tl.load(decay_ptr + offs_h).to(tl.float32)

        e2x = tl.exp(-2.0 * tl.abs(x))
        th = tl.where(x >= 0.0, (1.0 - e2x) / (1.0 + e2x), -(1.0 - e2x) / (1.0 + e2x))
        exp_l = tl.exp(8.0 * th - deff * dec)

        d_num = (ga_out - s_ga) * inv_d
        d_logits = (ga_out - s_ga) * at
        d_raw = d_logits * (1.0 - th * th)

        tl.store(dqk_ptr + e * H + offs_h, d_raw * scale)
        tl.store(dga_ptr + e * H + offs_h, d_raw)
        tl.store(ddeff_ptr + e, tl.sum(-d_logits * dec, axis=0))
        tl.store(denv_ptr + e, tl.sum(d_num * exp_l, axis=0))

    @triton.jit
    def _alg_msg_head_fwd_kernel(
        swi_ptr, wt_ptr, b_ptr, attn_ptr, hcol_ptr,
        fs_ptr, fv_ptr, fq_ptr,
        E, D_IN: tl.constexpr, D_TOT: tl.constexpr, D_S: tl.constexpr, FV_DIM: tl.constexpr, FQ_DIM: tl.constexpr,
        H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(D_TOT, BN)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        me = offs_m < E
        mn = offs_n < D_TOT

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D_IN, BK):
            offs_k = k0 + tl.arange(0, BK)
            mk = offs_k < D_IN
            a = tl.load(swi_ptr + offs_m[:, None] * D_IN + offs_k[None, :], mask=(me[:, None] & mk[None, :]), other=0.0).to(tl.float32)
            b = tl.load(wt_ptr + offs_k[:, None] * D_TOT + offs_n[None, :], mask=(mk[:, None] & mn[None, :]), other=0.0).to(tl.float32)
            acc += tl.dot(a, b, input_precision="ieee")

        bias = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
        raw = acc + bias[None, :]
        hid = tl.load(hcol_ptr + offs_n, mask=mn, other=0)
        at = tl.load(attn_ptr + offs_m[:, None] * H + hid[None, :], mask=(me[:, None] & mn[None, :]), other=0.0).to(tl.float32)
        val = raw * at

        ms = mn & (offs_n < D_S)
        mv = mn & (offs_n >= D_S) & (offs_n < (D_S + FV_DIM))
        mq = mn & (offs_n >= (D_S + FV_DIM))
        tl.store(fs_ptr + offs_m[:, None] * D_S + offs_n[None, :], val, mask=(me[:, None] & ms[None, :]))
        tl.store(fv_ptr + offs_m[:, None] * FV_DIM + (offs_n - D_S)[None, :], val, mask=(me[:, None] & mv[None, :]))
        tl.store(fq_ptr + offs_m[:, None] * FQ_DIM + (offs_n - (D_S + FV_DIM))[None, :], val, mask=(me[:, None] & mq[None, :]))

    @triton.jit
    def _alg_msg_head_bwd_kernel(
        dfs_ptr, dfv_ptr, dfq_ptr,
        swi_ptr, w_perm_ptr, b_perm_ptr, col_perm_ptr, attn_ptr,
        dswi_ptr, dattn_ptr,
        E, D_IN: tl.constexpr, D_S: tl.constexpr, FV_DIM: tl.constexpr, FQ_DIM: tl.constexpr,
        H: tl.constexpr, COLS_PER_H: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BC: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = pid_k * BN + tl.arange(0, BN)
        me = offs_m < E
        mk = offs_k < D_IN

        swi_tile = tl.load(swi_ptr + offs_m[:, None] * D_IN + offs_k[None, :], mask=(me[:, None] & mk[None, :]), other=0.0).to(tl.float32)
        dswi_acc = tl.zeros((BM, BN), dtype=tl.float32)

        for h in tl.static_range(0, H):
            at_h = tl.load(attn_ptr + offs_m * H + h, mask=me, other=0.0).to(tl.float32)
            g_hk = tl.zeros((BM, BN), dtype=tl.float32)
            b_dot = tl.zeros((BM,), dtype=tl.float32)
            for c0 in range(0, COLS_PER_H, BC):
                offs_c = c0 + tl.arange(0, BC)
                mc = offs_c < COLS_PER_H
                p_idx = h * COLS_PER_H + offs_c
                orig_c = tl.load(col_perm_ptr + p_idx, mask=mc, other=0)

                ms_c = mc & (orig_c < D_S)
                mv_c = mc & (orig_c >= D_S) & (orig_c < (D_S + FV_DIM))
                mq_c = mc & (orig_c >= (D_S + FV_DIM))
                dy_s = tl.load(dfs_ptr + offs_m[:, None] * D_S + orig_c[None, :], mask=(me[:, None] & ms_c[None, :]), other=0.0).to(tl.float32)
                dy_v = tl.load(dfv_ptr + offs_m[:, None] * FV_DIM + (orig_c - D_S)[None, :], mask=(me[:, None] & mv_c[None, :]), other=0.0).to(tl.float32)
                dy_q = tl.load(dfq_ptr + offs_m[:, None] * FQ_DIM + (orig_c - (D_S + FV_DIM))[None, :], mask=(me[:, None] & mq_c[None, :]), other=0.0).to(tl.float32)
                dy_tile = tl.where(ms_c[None, :], dy_s, tl.where(mv_c[None, :], dy_v, dy_q))

                w_tile = tl.load(w_perm_ptr + p_idx[:, None] * D_IN + offs_k[None, :], mask=(mc[:, None] & mk[None, :]), other=0.0).to(tl.float32)
                g_hk += tl.dot(dy_tile, w_tile, input_precision="ieee")
                if pid_k == 0:
                    bp = tl.load(b_perm_ptr + p_idx, mask=mc, other=0.0).to(tl.float32)
                    b_dot += tl.sum(dy_tile * bp[None, :], axis=1)

            dswi_acc += at_h[:, None] * g_hk
            tl.atomic_add(dattn_ptr + offs_m * H + h, tl.sum(swi_tile * g_hk, axis=1) + b_dot, mask=me)

        tl.store(dswi_ptr + offs_m[:, None] * D_IN + offs_k[None, :], dswi_acc, mask=(me[:, None] & mk[None, :]))

    @triton.jit
    def _l2_4basis_fwd_kernel(
        u_ptr, qe_ptr, ve_ptr, bnext_ptr, fq_ptr,
        src_row_ptr, dst_idx_ptr, out_ptr,
    ):
        i = tl.program_id(0)
        offs = tl.arange(0, 64)
        c16 = offs & 15
        grp = offs >> 4
        m0 = grp == 0; m1 = grp == 1; m2 = grp == 2; m3 = grp == 3

        start = tl.load(src_row_ptr + i)
        end = tl.load(src_row_ptr + i + 1)

        a00 = tl.zeros([64], dtype=tl.float32); a01 = tl.zeros([64], dtype=tl.float32); a02 = tl.zeros([64], dtype=tl.float32)
        a10 = tl.zeros([64], dtype=tl.float32); a11 = tl.zeros([64], dtype=tl.float32); a12 = tl.zeros([64], dtype=tl.float32)
        a20 = tl.zeros([64], dtype=tl.float32); a21 = tl.zeros([64], dtype=tl.float32); a22 = tl.zeros([64], dtype=tl.float32)

        for e in range(start, end):
            d = tl.load(dst_idx_ptr + e)
            fq = tl.load(fq_ptr + e * 64 + offs).to(tl.float32)
            ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32)
            uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32)
            uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)

            tr_u = (ux*ux + uy*uy + uz*uz) * (1.0 / 3.0)
            t00 = ux*ux - tr_u; t01 = ux*uy; t02 = ux*uz
            t11 = uy*uy - tr_u; t12 = uy*uz; t22 = uz*uz - tr_u

            qb = d * 360 + 16 + c16
            qj00 = tl.load(qe_ptr + qb + 0*40, mask=m1, other=0.0).to(tl.float32); qj01 = tl.load(qe_ptr + qb + 1*40, mask=m1, other=0.0).to(tl.float32); qj02 = tl.load(qe_ptr + qb + 2*40, mask=m1, other=0.0).to(tl.float32)
            qj10 = tl.load(qe_ptr + qb + 3*40, mask=m1, other=0.0).to(tl.float32); qj11 = tl.load(qe_ptr + qb + 4*40, mask=m1, other=0.0).to(tl.float32); qj12 = tl.load(qe_ptr + qb + 5*40, mask=m1, other=0.0).to(tl.float32)
            qj20 = tl.load(qe_ptr + qb + 6*40, mask=m1, other=0.0).to(tl.float32); qj21 = tl.load(qe_ptr + qb + 7*40, mask=m1, other=0.0).to(tl.float32); qj22 = tl.load(qe_ptr + qb + 8*40, mask=m1, other=0.0).to(tl.float32)

            vx = tl.where(m2, tl.load(ve_ptr + d*384 + 0*128 + 104 + c16, mask=m2, other=0.0).to(tl.float32), tl.load(bnext_ptr + e*48 + 0*16 + c16, mask=m3, other=0.0).to(tl.float32))
            vy = tl.where(m2, tl.load(ve_ptr + d*384 + 1*128 + 104 + c16, mask=m2, other=0.0).to(tl.float32), tl.load(bnext_ptr + e*48 + 1*16 + c16, mask=m3, other=0.0).to(tl.float32))
            vz = tl.where(m2, tl.load(ve_ptr + d*384 + 2*128 + 104 + c16, mask=m2, other=0.0).to(tl.float32), tl.load(bnext_ptr + e*48 + 2*16 + c16, mask=m3, other=0.0).to(tl.float32))

            a00 += tl.where(m0, t00, tl.where(m1, qj00, vx * ux)) * fq
            a01 += tl.where(m0, t01, tl.where(m1, qj01, vx * uy)) * fq
            a02 += tl.where(m0, t02, tl.where(m1, qj02, vx * uz)) * fq
            a10 += tl.where(m0, t01, tl.where(m1, qj10, vy * ux)) * fq
            a11 += tl.where(m0, t11, tl.where(m1, qj11, vy * uy)) * fq
            a12 += tl.where(m0, t12, tl.where(m1, qj12, vy * uz)) * fq
            a20 += tl.where(m0, t02, tl.where(m1, qj20, vz * ux)) * fq
            a21 += tl.where(m0, t12, tl.where(m1, qj21, vz * uy)) * fq
            a22 += tl.where(m0, t22, tl.where(m1, qj22, vz * uz)) * fq

        m23 = m2 | m3
        tr = (a00 + a11 + a22) * (1.0 / 3.0)
        s01 = 0.5 * (a01 + a10); s02 = 0.5 * (a02 + a20); s12 = 0.5 * (a12 + a21)
        ob = i * (9 * 64) + offs
        tl.store(out_ptr + ob + 0*64, tl.where(m23, a00 - tr, a00)); tl.store(out_ptr + ob + 1*64, tl.where(m23, s01, a01)); tl.store(out_ptr + ob + 2*64, tl.where(m23, s02, a02))
        tl.store(out_ptr + ob + 3*64, tl.where(m23, s01, a10));      tl.store(out_ptr + ob + 4*64, tl.where(m23, a11 - tr, a11)); tl.store(out_ptr + ob + 5*64, tl.where(m23, s12, a12))
        tl.store(out_ptr + ob + 6*64, tl.where(m23, s02, a20));      tl.store(out_ptr + ob + 7*64, tl.where(m23, s12, a21));      tl.store(out_ptr + ob + 8*64, tl.where(m23, a22 - tr, a22))

    @triton.jit
    def _l2_4basis_bwd_edge_kernel(
        g_ptr, u_ptr, qe_ptr, ve_ptr, bnext_ptr, fq_ptr, src_ptr, dst_ptr,
        du_ptr, dqe_ptr, dve_ptr, dbnext_ptr, dfq_ptr,
    ):
        e = tl.program_id(0)
        offs = tl.arange(0, 64)
        c16 = offs & 15
        grp = offs >> 4
        m0 = grp == 0; m1 = grp == 1; m2 = grp == 2; m3 = grp == 3
        m23 = m2 | m3

        s = tl.load(src_ptr + e)
        d = tl.load(dst_ptr + e)
        gb = s * (9 * 64) + offs
        r00 = tl.load(g_ptr + gb + 0*64).to(tl.float32); r01 = tl.load(g_ptr + gb + 1*64).to(tl.float32); r02 = tl.load(g_ptr + gb + 2*64).to(tl.float32)
        r10 = tl.load(g_ptr + gb + 3*64).to(tl.float32); r11 = tl.load(g_ptr + gb + 4*64).to(tl.float32); r12 = tl.load(g_ptr + gb + 5*64).to(tl.float32)
        r20 = tl.load(g_ptr + gb + 6*64).to(tl.float32); r21 = tl.load(g_ptr + gb + 7*64).to(tl.float32); r22 = tl.load(g_ptr + gb + 8*64).to(tl.float32)

        gtr = (r00 + r11 + r22) * (1.0 / 3.0)
        gs01 = 0.5 * (r01 + r10); gs02 = 0.5 * (r02 + r20); gs12 = 0.5 * (r12 + r21)
        g00 = tl.where(m23, r00 - gtr, r00); g01 = tl.where(m23, gs01, r01); g02 = tl.where(m23, gs02, r02)
        g10 = tl.where(m23, gs01, r10);      g11 = tl.where(m23, r11 - gtr, r11); g12 = tl.where(m23, gs12, r12)
        g20 = tl.where(m23, gs02, r20);      g21 = tl.where(m23, gs12, r21);      g22 = tl.where(m23, r22 - gtr, r22)

        fq = tl.load(fq_ptr + e * 64 + offs).to(tl.float32)
        ux = tl.load(u_ptr + e * 3 + 0).to(tl.float32); uy = tl.load(u_ptr + e * 3 + 1).to(tl.float32); uz = tl.load(u_ptr + e * 3 + 2).to(tl.float32)
        tr_u = (ux*ux + uy*uy + uz*uz) * (1.0 / 3.0)
        t00 = ux*ux - tr_u; t01 = ux*uy; t02 = ux*uz
        t11 = uy*uy - tr_u; t12 = uy*uz; t22 = uz*uz - tr_u

        qb = d * 360 + 16 + c16
        qj00 = tl.load(qe_ptr + qb + 0*40, mask=m1, other=0.0).to(tl.float32); qj01 = tl.load(qe_ptr + qb + 1*40, mask=m1, other=0.0).to(tl.float32); qj02 = tl.load(qe_ptr + qb + 2*40, mask=m1, other=0.0).to(tl.float32)
        qj10 = tl.load(qe_ptr + qb + 3*40, mask=m1, other=0.0).to(tl.float32); qj11 = tl.load(qe_ptr + qb + 4*40, mask=m1, other=0.0).to(tl.float32); qj12 = tl.load(qe_ptr + qb + 5*40, mask=m1, other=0.0).to(tl.float32)
        qj20 = tl.load(qe_ptr + qb + 6*40, mask=m1, other=0.0).to(tl.float32); qj21 = tl.load(qe_ptr + qb + 7*40, mask=m1, other=0.0).to(tl.float32); qj22 = tl.load(qe_ptr + qb + 8*40, mask=m1, other=0.0).to(tl.float32)

        vx = tl.where(m2, tl.load(ve_ptr + d*384 + 0*128 + 104 + c16, mask=m2, other=0.0).to(tl.float32), tl.load(bnext_ptr + e*48 + 0*16 + c16, mask=m3, other=0.0).to(tl.float32))
        vy = tl.where(m2, tl.load(ve_ptr + d*384 + 1*128 + 104 + c16, mask=m2, other=0.0).to(tl.float32), tl.load(bnext_ptr + e*48 + 1*16 + c16, mask=m3, other=0.0).to(tl.float32))
        vz = tl.where(m2, tl.load(ve_ptr + d*384 + 2*128 + 104 + c16, mask=m2, other=0.0).to(tl.float32), tl.load(bnext_ptr + e*48 + 2*16 + c16, mask=m3, other=0.0).to(tl.float32))

        b00 = tl.where(m0, t00, tl.where(m1, qj00, vx * ux)); b01 = tl.where(m0, t01, tl.where(m1, qj01, vx * uy)); b02 = tl.where(m0, t02, tl.where(m1, qj02, vx * uz))
        b10 = tl.where(m0, t01, tl.where(m1, qj10, vy * ux)); b11 = tl.where(m0, t11, tl.where(m1, qj11, vy * uy)); b12 = tl.where(m0, t12, tl.where(m1, qj12, vy * uz))
        b20 = tl.where(m0, t02, tl.where(m1, qj20, vz * ux)); b21 = tl.where(m0, t12, tl.where(m1, qj21, vz * uy)); b22 = tl.where(m0, t22, tl.where(m1, qj22, vz * uz))

        tl.store(dfq_ptr + e * 64 + offs, g00*b00 + g01*b01 + g02*b02 + g10*b10 + g11*b11 + g12*b12 + g20*b20 + g21*b21 + g22*b22)

        gf00 = g00*fq; gf01 = g01*fq; gf02 = g02*fq
        gf10 = g10*fq; gf11 = g11*fq; gf12 = g12*fq
        gf20 = g20*fq; gf21 = g21*fq; gf22 = g22*fq

        tl.atomic_add(dqe_ptr + qb + 0*40, gf00, mask=m1); tl.atomic_add(dqe_ptr + qb + 1*40, gf01, mask=m1); tl.atomic_add(dqe_ptr + qb + 2*40, gf02, mask=m1)
        tl.atomic_add(dqe_ptr + qb + 3*40, gf10, mask=m1); tl.atomic_add(dqe_ptr + qb + 4*40, gf11, mask=m1); tl.atomic_add(dqe_ptr + qb + 5*40, gf12, mask=m1)
        tl.atomic_add(dqe_ptr + qb + 6*40, gf20, mask=m1); tl.atomic_add(dqe_ptr + qb + 7*40, gf21, mask=m1); tl.atomic_add(dqe_ptr + qb + 8*40, gf22, mask=m1)

        dvx = gf00*ux + gf01*uy + gf02*uz; dvy = gf10*ux + gf11*uy + gf12*uz; dvz = gf20*ux + gf21*uy + gf22*uz
        tl.atomic_add(dve_ptr + d*384 + 0*128 + 104 + c16, dvx, mask=m2)
        tl.atomic_add(dve_ptr + d*384 + 1*128 + 104 + c16, dvy, mask=m2)
        tl.atomic_add(dve_ptr + d*384 + 2*128 + 104 + c16, dvz, mask=m2)
        tl.store(dbnext_ptr + e*48 + 0*16 + c16, dvx, mask=m3)
        tl.store(dbnext_ptr + e*48 + 1*16 + c16, dvy, mask=m3)
        tl.store(dbnext_ptr + e*48 + 2*16 + c16, dvz, mask=m3)

        gf_tr0 = (gf00 + gf11 + gf22) * (1.0 / 3.0)
        dux_0 = 2.0*(gf00 - gf_tr0)*ux + (gf01 + gf10)*uy + (gf02 + gf20)*uz
        duy_0 = (gf01 + gf10)*ux + 2.0*(gf11 - gf_tr0)*uy + (gf12 + gf21)*uz
        duz_0 = (gf02 + gf20)*ux + (gf12 + gf21)*uy + 2.0*(gf22 - gf_tr0)*uz

        tl.store(du_ptr + e*3 + 0, tl.sum(tl.where(m0, dux_0, tl.where(m23, gf00*vx + gf10*vy + gf20*vz, 0.0)), axis=0))
        tl.store(du_ptr + e*3 + 1, tl.sum(tl.where(m0, duy_0, tl.where(m23, gf01*vx + gf11*vy + gf21*vz, 0.0)), axis=0))
        tl.store(du_ptr + e*3 + 2, tl.sum(tl.where(m0, duz_0, tl.where(m23, gf02*vx + gf12*vy + gf22*vz, 0.0)), axis=0))

    @triton.jit
    def _intra_invariants_fwd_kernel(
        hn2_ptr, tpv_ptr, stpv0, tpq_ptr, out_ptr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_s = tl.arange(0, 256)
        ms = offs_s < DS
        tl.store(out_ptr + m * 404 + offs_s, tl.load(hn2_ptr + m * DS + offs_s, mask=ms, other=0.0).to(tl.float32), mask=ms)

        offs_v = tl.arange(0, 128)
        mv = offs_v < DV
        vb = m * (3 * stpv0)
        u1x = tl.load(tpv_ptr + vb + 0*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u1y = tl.load(tpv_ptr + vb + 1*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u1z = tl.load(tpv_ptr + vb + 2*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u2x = tl.load(tpv_ptr + vb + 0*stpv0 + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        u2y = tl.load(tpv_ptr + vb + 1*stpv0 + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        u2z = tl.load(tpv_ptr + vb + 2*stpv0 + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        tl.store(out_ptr + m * 404 + DS + offs_v, tl.sqrt(u2x*u2x + u2y*u2y + u2z*u2z + 1e-8), mask=mv)
        tl.store(out_ptr + m * 404 + DS + DV + offs_v, u1x*u2x + u1y*u2y + u1z*u2z, mask=mv)

        offs_q = tl.arange(0, 32)
        mq = offs_q < DQ
        S2: tl.constexpr = 2 * DQ
        qb = m * (9 * S2)
        q2_nsq = tl.zeros([32], dtype=tl.float32)
        q12_d = tl.zeros([32], dtype=tl.float32)
        for r in tl.static_range(0, 9):
            q1v = tl.load(tpq_ptr + qb + r*S2 + offs_q, mask=mq, other=0.0).to(tl.float32)
            q2v = tl.load(tpq_ptr + qb + r*S2 + DQ + offs_q, mask=mq, other=0.0).to(tl.float32)
            q2_nsq += q2v * q2v
            q12_d += q1v * q2v
        tl.store(out_ptr + m * 404 + DS + 2*DV + offs_q, tl.sqrt(q2_nsq + 1e-8), mask=mq)
        tl.store(out_ptr + m * 404 + DS + 2*DV + DQ + offs_q, q12_d, mask=mq)

    @triton.jit
    def _intra_invariants_bwd_kernel(
        gout_ptr, tpv_ptr, stpv0, tpq_ptr,
        dhn2_ptr, dtpv_ptr, dtpq_ptr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_s = tl.arange(0, 256)
        ms = offs_s < DS
        tl.store(dhn2_ptr + m * DS + offs_s, tl.load(gout_ptr + m * 404 + offs_s, mask=ms, other=0.0).to(tl.float32), mask=ms)

        offs_v = tl.arange(0, 128)
        mv = offs_v < DV
        vb = m * (3 * stpv0)
        u1x = tl.load(tpv_ptr + vb + 0*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u1y = tl.load(tpv_ptr + vb + 1*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u1z = tl.load(tpv_ptr + vb + 2*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u2x = tl.load(tpv_ptr + vb + 0*stpv0 + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        u2y = tl.load(tpv_ptr + vb + 1*stpv0 + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        u2z = tl.load(tpv_ptr + vb + 2*stpv0 + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        gu2n = tl.load(gout_ptr + m * 404 + DS + offs_v, mask=mv, other=0.0).to(tl.float32)
        gu12 = tl.load(gout_ptr + m * 404 + DS + DV + offs_v, mask=mv, other=0.0).to(tl.float32)
        inv_u2n = gu2n * tl.rsqrt(u2x*u2x + u2y*u2y + u2z*u2z + 1e-8)

        tl.store(dtpv_ptr + vb + 0*stpv0 + offs_v, gu12 * u2x, mask=mv)
        tl.store(dtpv_ptr + vb + 1*stpv0 + offs_v, gu12 * u2y, mask=mv)
        tl.store(dtpv_ptr + vb + 2*stpv0 + offs_v, gu12 * u2z, mask=mv)
        tl.store(dtpv_ptr + vb + 0*stpv0 + DV + offs_v, inv_u2n * u2x + gu12 * u1x, mask=mv)
        tl.store(dtpv_ptr + vb + 1*stpv0 + DV + offs_v, inv_u2n * u2y + gu12 * u1y, mask=mv)
        tl.store(dtpv_ptr + vb + 2*stpv0 + DV + offs_v, inv_u2n * u2z + gu12 * u1z, mask=mv)

        offs_q = tl.arange(0, 32)
        mq = offs_q < DQ
        S2: tl.constexpr = 2 * DQ
        qb = m * (9 * S2)
        gq2n = tl.load(gout_ptr + m * 404 + DS + 2*DV + offs_q, mask=mq, other=0.0).to(tl.float32)
        gq12 = tl.load(gout_ptr + m * 404 + DS + 2*DV + DQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        q2_nsq = tl.zeros([32], dtype=tl.float32)
        for r in tl.static_range(0, 9):
            q2v = tl.load(tpq_ptr + qb + r*S2 + DQ + offs_q, mask=mq, other=0.0).to(tl.float32)
            q2_nsq += q2v * q2v
        inv_q2n = gq2n * tl.rsqrt(q2_nsq + 1e-8)
        for r in tl.static_range(0, 9):
            q1v = tl.load(tpq_ptr + qb + r*S2 + offs_q, mask=mq, other=0.0).to(tl.float32)
            q2v = tl.load(tpq_ptr + qb + r*S2 + DQ + offs_q, mask=mq, other=0.0).to(tl.float32)
            tl.store(dtpq_ptr + qb + r*S2 + offs_q, gq12 * q2v, mask=mq)
            tl.store(dtpq_ptr + qb + r*S2 + DQ + offs_q, inv_q2n * q2v + gq12 * q1v, mask=mq)

    @triton.jit
    def _intra_coupling_fwd_kernel(
        tpv_ptr, stpv0, tpq_ptr, ffn_out_ptr, vin_ptr, qin_ptr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_v = tl.arange(0, 128)
        mv = offs_v < DV
        vb = m * (3 * stpv0)
        fb = m * (DS + DV + DQ)
        gvf = tl.load(ffn_out_ptr + fb + DS + offs_v, mask=mv, other=0.0).to(tl.float32)
        VO_S: tl.constexpr = DV + DQ
        vob = m * (3 * VO_S)
        tl.store(vin_ptr + vob + 0*VO_S + offs_v, tl.load(tpv_ptr + vb + 0*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32) * gvf, mask=mv)
        tl.store(vin_ptr + vob + 1*VO_S + offs_v, tl.load(tpv_ptr + vb + 1*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32) * gvf, mask=mv)
        tl.store(vin_ptr + vob + 2*VO_S + offs_v, tl.load(tpv_ptr + vb + 2*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32) * gvf, mask=mv)

        offs_q = tl.arange(0, 32)
        mq = offs_q < DQ
        S2: tl.constexpr = 2 * DQ
        qb = m * (9 * S2) + offs_q
        q1_00 = tl.load(tpq_ptr + qb + 0*S2, mask=mq, other=0.0).to(tl.float32); q1_01 = tl.load(tpq_ptr + qb + 1*S2, mask=mq, other=0.0).to(tl.float32); q1_02 = tl.load(tpq_ptr + qb + 2*S2, mask=mq, other=0.0).to(tl.float32)
        q1_10 = tl.load(tpq_ptr + qb + 3*S2, mask=mq, other=0.0).to(tl.float32); q1_11 = tl.load(tpq_ptr + qb + 4*S2, mask=mq, other=0.0).to(tl.float32); q1_12 = tl.load(tpq_ptr + qb + 5*S2, mask=mq, other=0.0).to(tl.float32)
        q1_20 = tl.load(tpq_ptr + qb + 6*S2, mask=mq, other=0.0).to(tl.float32); q1_21 = tl.load(tpq_ptr + qb + 7*S2, mask=mq, other=0.0).to(tl.float32); q1_22 = tl.load(tpq_ptr + qb + 8*S2, mask=mq, other=0.0).to(tl.float32)

        q2_00 = tl.load(tpq_ptr + qb + DQ + 0*S2, mask=mq, other=0.0).to(tl.float32); q2_01 = tl.load(tpq_ptr + qb + DQ + 1*S2, mask=mq, other=0.0).to(tl.float32); q2_02 = tl.load(tpq_ptr + qb + DQ + 2*S2, mask=mq, other=0.0).to(tl.float32)
        q2_10 = tl.load(tpq_ptr + qb + DQ + 3*S2, mask=mq, other=0.0).to(tl.float32); q2_11 = tl.load(tpq_ptr + qb + DQ + 4*S2, mask=mq, other=0.0).to(tl.float32); q2_12 = tl.load(tpq_ptr + qb + DQ + 5*S2, mask=mq, other=0.0).to(tl.float32)
        q2_20 = tl.load(tpq_ptr + qb + DQ + 6*S2, mask=mq, other=0.0).to(tl.float32); q2_21 = tl.load(tpq_ptr + qb + DQ + 7*S2, mask=mq, other=0.0).to(tl.float32); q2_22 = tl.load(tpq_ptr + qb + DQ + 8*S2, mask=mq, other=0.0).to(tl.float32)

        O_VFQ: tl.constexpr = 2 * DV + 2 * DQ
        vfqx = tl.load(tpv_ptr + vb + 0*stpv0 + O_VFQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        vfqy = tl.load(tpv_ptr + vb + 1*stpv0 + O_VFQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        vfqz = tl.load(tpv_ptr + vb + 2*stpv0 + O_VFQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        tl.store(vin_ptr + vob + 0*VO_S + DV + offs_q, q1_00*vfqx + q1_01*vfqy + q1_02*vfqz, mask=mq)
        tl.store(vin_ptr + vob + 1*VO_S + DV + offs_q, q1_10*vfqx + q1_11*vfqy + q1_12*vfqz, mask=mq)
        tl.store(vin_ptr + vob + 2*VO_S + DV + offs_q, q1_20*vfqx + q1_21*vfqy + q1_22*vfqz, mask=mq)

        O_VQ1: tl.constexpr = 2 * DV
        O_VQ2: tl.constexpr = 2 * DV + DQ
        vq1x = tl.load(tpv_ptr + vb + 0*stpv0 + O_VQ1 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq1y = tl.load(tpv_ptr + vb + 1*stpv0 + O_VQ1 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq1z = tl.load(tpv_ptr + vb + 2*stpv0 + O_VQ1 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq2x = tl.load(tpv_ptr + vb + 0*stpv0 + O_VQ2 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq2y = tl.load(tpv_ptr + vb + 1*stpv0 + O_VQ2 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq2z = tl.load(tpv_ptr + vb + 2*stpv0 + O_VQ2 + offs_q, mask=mq, other=0.0).to(tl.float32)
        gqf = tl.load(ffn_out_ptr + fb + DS + DV + offs_q, mask=mq, other=0.0).to(tl.float32)

        vv_tr = (vq1x*vq2x + vq1y*vq2y + vq1z*vq2z) * (1.0 / 3.0) * gqf
        vv00 = vq1x*vq2x*gqf - vv_tr; vv11 = vq1y*vq2y*gqf - vv_tr; vv22 = vq1z*vq2z*gqf - vv_tr
        vv01 = 0.5*(vq1x*vq2y + vq1y*vq2x)*gqf; vv02 = 0.5*(vq1x*vq2z + vq1z*vq2x)*gqf; vv12 = 0.5*(vq1y*vq2z + vq1z*vq2y)*gqf

        p00 = q1_00*q2_00 + q1_01*q2_10 + q1_02*q2_20; p01 = q1_00*q2_01 + q1_01*q2_11 + q1_02*q2_21; p02 = q1_00*q2_02 + q1_01*q2_12 + q1_02*q2_22
        p10 = q1_10*q2_00 + q1_11*q2_10 + q1_12*q2_20; p11 = q1_10*q2_01 + q1_11*q2_11 + q1_12*q2_21; p12 = q1_10*q2_02 + q1_11*q2_12 + q1_12*q2_22
        p20 = q1_20*q2_00 + q1_21*q2_10 + q1_22*q2_20; p21 = q1_20*q2_01 + q1_21*q2_11 + q1_22*q2_21; p22 = q1_20*q2_02 + q1_21*q2_12 + q1_22*q2_22
        qq_tr = (p00 + p11 + p22) * (1.0 / 3.0)
        qq00 = p00 - qq_tr; qq11 = p11 - qq_tr; qq22 = p22 - qq_tr
        qq01 = 0.5*(p01 + p10); qq02 = 0.5*(p02 + p20); qq12 = 0.5*(p12 + p21)

        tl.store(qin_ptr + qb + 0*S2, vv00, mask=mq); tl.store(qin_ptr + qb + 1*S2, vv01, mask=mq); tl.store(qin_ptr + qb + 2*S2, vv02, mask=mq)
        tl.store(qin_ptr + qb + 3*S2, vv01, mask=mq); tl.store(qin_ptr + qb + 4*S2, vv11, mask=mq); tl.store(qin_ptr + qb + 5*S2, vv12, mask=mq)
        tl.store(qin_ptr + qb + 6*S2, vv02, mask=mq); tl.store(qin_ptr + qb + 7*S2, vv12, mask=mq); tl.store(qin_ptr + qb + 8*S2, vv22, mask=mq)

        tl.store(qin_ptr + qb + DQ + 0*S2, qq00, mask=mq); tl.store(qin_ptr + qb + DQ + 1*S2, qq01, mask=mq); tl.store(qin_ptr + qb + DQ + 2*S2, qq02, mask=mq)
        tl.store(qin_ptr + qb + DQ + 3*S2, qq01, mask=mq); tl.store(qin_ptr + qb + DQ + 4*S2, qq11, mask=mq); tl.store(qin_ptr + qb + DQ + 5*S2, qq12, mask=mq)
        tl.store(qin_ptr + qb + DQ + 6*S2, qq02, mask=mq); tl.store(qin_ptr + qb + DQ + 7*S2, qq12, mask=mq); tl.store(qin_ptr + qb + DQ + 8*S2, qq22, mask=mq)

    @triton.jit
    def _intra_coupling_bwd_kernel(
        gvin_ptr, gqin_ptr, tpv_ptr, stpv0, tpq_ptr, ffn_out_ptr,
        dtpv_ptr, dtpq_ptr, dgvf_ptr, dgqf_ptr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_v = tl.arange(0, 128)
        mv = offs_v < DV
        vb = m * (3 * stpv0)
        fb = m * (DS + DV + DQ)
        VO_S: tl.constexpr = DV + DQ
        vob = m * (3 * VO_S)

        u1x = tl.load(tpv_ptr + vb + 0*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u1y = tl.load(tpv_ptr + vb + 1*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        u1z = tl.load(tpv_ptr + vb + 2*stpv0 + offs_v, mask=mv, other=0.0).to(tl.float32)
        gvx = tl.load(gvin_ptr + vob + 0*VO_S + offs_v, mask=mv, other=0.0).to(tl.float32)
        gvy = tl.load(gvin_ptr + vob + 1*VO_S + offs_v, mask=mv, other=0.0).to(tl.float32)
        gvz = tl.load(gvin_ptr + vob + 2*VO_S + offs_v, mask=mv, other=0.0).to(tl.float32)
        gvf = tl.load(ffn_out_ptr + fb + DS + offs_v, mask=mv, other=0.0).to(tl.float32)

        tl.store(dgvf_ptr + m * DV + offs_v, u1x*gvx + u1y*gvy + u1z*gvz, mask=mv)
        tl.store(dtpv_ptr + vb + 0*stpv0 + offs_v, gvx * gvf, mask=mv)
        tl.store(dtpv_ptr + vb + 1*stpv0 + offs_v, gvy * gvf, mask=mv)
        tl.store(dtpv_ptr + vb + 2*stpv0 + offs_v, gvz * gvf, mask=mv)

        offs_q = tl.arange(0, 32)
        mq = offs_q < DQ
        S2: tl.constexpr = 2 * DQ
        qb = m * (9 * S2) + offs_q
        q1_00 = tl.load(tpq_ptr + qb + 0*S2, mask=mq, other=0.0).to(tl.float32); q1_01 = tl.load(tpq_ptr + qb + 1*S2, mask=mq, other=0.0).to(tl.float32); q1_02 = tl.load(tpq_ptr + qb + 2*S2, mask=mq, other=0.0).to(tl.float32)
        q1_10 = tl.load(tpq_ptr + qb + 3*S2, mask=mq, other=0.0).to(tl.float32); q1_11 = tl.load(tpq_ptr + qb + 4*S2, mask=mq, other=0.0).to(tl.float32); q1_12 = tl.load(tpq_ptr + qb + 5*S2, mask=mq, other=0.0).to(tl.float32)
        q1_20 = tl.load(tpq_ptr + qb + 6*S2, mask=mq, other=0.0).to(tl.float32); q1_21 = tl.load(tpq_ptr + qb + 7*S2, mask=mq, other=0.0).to(tl.float32); q1_22 = tl.load(tpq_ptr + qb + 8*S2, mask=mq, other=0.0).to(tl.float32)

        q2_00 = tl.load(tpq_ptr + qb + DQ + 0*S2, mask=mq, other=0.0).to(tl.float32); q2_01 = tl.load(tpq_ptr + qb + DQ + 1*S2, mask=mq, other=0.0).to(tl.float32); q2_02 = tl.load(tpq_ptr + qb + DQ + 2*S2, mask=mq, other=0.0).to(tl.float32)
        q2_10 = tl.load(tpq_ptr + qb + DQ + 3*S2, mask=mq, other=0.0).to(tl.float32); q2_11 = tl.load(tpq_ptr + qb + DQ + 4*S2, mask=mq, other=0.0).to(tl.float32); q2_12 = tl.load(tpq_ptr + qb + DQ + 5*S2, mask=mq, other=0.0).to(tl.float32)
        q2_20 = tl.load(tpq_ptr + qb + DQ + 6*S2, mask=mq, other=0.0).to(tl.float32); q2_21 = tl.load(tpq_ptr + qb + DQ + 7*S2, mask=mq, other=0.0).to(tl.float32); q2_22 = tl.load(tpq_ptr + qb + DQ + 8*S2, mask=mq, other=0.0).to(tl.float32)

        O_VFQ: tl.constexpr = 2 * DV + 2 * DQ
        vfqx = tl.load(tpv_ptr + vb + 0*stpv0 + O_VFQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        vfqy = tl.load(tpv_ptr + vb + 1*stpv0 + O_VFQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        vfqz = tl.load(tpv_ptr + vb + 2*stpv0 + O_VFQ + offs_q, mask=mq, other=0.0).to(tl.float32)
        gvcx = tl.load(gvin_ptr + vob + 0*VO_S + DV + offs_q, mask=mq, other=0.0).to(tl.float32)
        gvcy = tl.load(gvin_ptr + vob + 1*VO_S + DV + offs_q, mask=mq, other=0.0).to(tl.float32)
        gvcz = tl.load(gvin_ptr + vob + 2*VO_S + DV + offs_q, mask=mq, other=0.0).to(tl.float32)

        tl.store(dtpv_ptr + vb + 0*stpv0 + O_VFQ + offs_q, q1_00*gvcx + q1_10*gvcy + q1_20*gvcz, mask=mq)
        tl.store(dtpv_ptr + vb + 1*stpv0 + O_VFQ + offs_q, q1_01*gvcx + q1_11*gvcy + q1_21*gvcz, mask=mq)
        tl.store(dtpv_ptr + vb + 2*stpv0 + O_VFQ + offs_q, q1_02*gvcx + q1_12*gvcy + q1_22*gvcz, mask=mq)

        r00 = tl.load(gqin_ptr + qb + 0*S2, mask=mq, other=0.0).to(tl.float32); r01 = tl.load(gqin_ptr + qb + 1*S2, mask=mq, other=0.0).to(tl.float32); r02 = tl.load(gqin_ptr + qb + 2*S2, mask=mq, other=0.0).to(tl.float32)
        r10 = tl.load(gqin_ptr + qb + 3*S2, mask=mq, other=0.0).to(tl.float32); r11 = tl.load(gqin_ptr + qb + 4*S2, mask=mq, other=0.0).to(tl.float32); r12 = tl.load(gqin_ptr + qb + 5*S2, mask=mq, other=0.0).to(tl.float32)
        r20 = tl.load(gqin_ptr + qb + 6*S2, mask=mq, other=0.0).to(tl.float32); r21 = tl.load(gqin_ptr + qb + 7*S2, mask=mq, other=0.0).to(tl.float32); r22 = tl.load(gqin_ptr + qb + 8*S2, mask=mq, other=0.0).to(tl.float32)
        tr_r = (r00 + r11 + r22) * (1.0 / 3.0)
        a00 = r00 - tr_r; a11 = r11 - tr_r; a22 = r22 - tr_r
        a01 = 0.5*(r01 + r10); a02 = 0.5*(r02 + r20); a12 = 0.5*(r12 + r21)

        O_VQ1: tl.constexpr = 2 * DV
        O_VQ2: tl.constexpr = 2 * DV + DQ
        vq1x = tl.load(tpv_ptr + vb + 0*stpv0 + O_VQ1 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq1y = tl.load(tpv_ptr + vb + 1*stpv0 + O_VQ1 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq1z = tl.load(tpv_ptr + vb + 2*stpv0 + O_VQ1 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq2x = tl.load(tpv_ptr + vb + 0*stpv0 + O_VQ2 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq2y = tl.load(tpv_ptr + vb + 1*stpv0 + O_VQ2 + offs_q, mask=mq, other=0.0).to(tl.float32)
        vq2z = tl.load(tpv_ptr + vb + 2*stpv0 + O_VQ2 + offs_q, mask=mq, other=0.0).to(tl.float32)
        gqf = tl.load(ffn_out_ptr + fb + DS + DV + offs_q, mask=mq, other=0.0).to(tl.float32)

        av2_x = a00*vq2x + a01*vq2y + a02*vq2z; av2_y = a01*vq2x + a11*vq2y + a12*vq2z; av2_z = a02*vq2x + a12*vq2y + a22*vq2z
        tl.store(dgqf_ptr + m * DQ + offs_q, vq1x*av2_x + vq1y*av2_y + vq1z*av2_z, mask=mq)
        tl.store(dtpv_ptr + vb + 0*stpv0 + O_VQ1 + offs_q, gqf * av2_x, mask=mq)
        tl.store(dtpv_ptr + vb + 1*stpv0 + O_VQ1 + offs_q, gqf * av2_y, mask=mq)
        tl.store(dtpv_ptr + vb + 2*stpv0 + O_VQ1 + offs_q, gqf * av2_z, mask=mq)

        tl.store(dtpv_ptr + vb + 0*stpv0 + O_VQ2 + offs_q, gqf * (a00*vq1x + a01*vq1y + a02*vq1z), mask=mq)
        tl.store(dtpv_ptr + vb + 1*stpv0 + O_VQ2 + offs_q, gqf * (a01*vq1x + a11*vq1y + a12*vq1z), mask=mq)
        tl.store(dtpv_ptr + vb + 2*stpv0 + O_VQ2 + offs_q, gqf * (a02*vq1x + a12*vq1y + a22*vq1z), mask=mq)

        u00 = tl.load(gqin_ptr + qb + DQ + 0*S2, mask=mq, other=0.0).to(tl.float32); u01 = tl.load(gqin_ptr + qb + DQ + 1*S2, mask=mq, other=0.0).to(tl.float32); u02 = tl.load(gqin_ptr + qb + DQ + 2*S2, mask=mq, other=0.0).to(tl.float32)
        u10 = tl.load(gqin_ptr + qb + DQ + 3*S2, mask=mq, other=0.0).to(tl.float32); u11 = tl.load(gqin_ptr + qb + DQ + 4*S2, mask=mq, other=0.0).to(tl.float32); u12 = tl.load(gqin_ptr + qb + DQ + 5*S2, mask=mq, other=0.0).to(tl.float32)
        u20 = tl.load(gqin_ptr + qb + DQ + 6*S2, mask=mq, other=0.0).to(tl.float32); u21 = tl.load(gqin_ptr + qb + DQ + 7*S2, mask=mq, other=0.0).to(tl.float32); u22 = tl.load(gqin_ptr + qb + DQ + 8*S2, mask=mq, other=0.0).to(tl.float32)
        tr_u = (u00 + u11 + u22) * (1.0 / 3.0)
        b00 = u00 - tr_u; b11 = u11 - tr_u; b22 = u22 - tr_u
        b01 = 0.5*(u01 + u10); b02 = 0.5*(u02 + u20); b12 = 0.5*(u12 + u21)

        tl.store(dtpq_ptr + qb + 0*S2, b00*q2_00 + b01*q2_01 + b02*q2_02 + gvcx*vfqx, mask=mq)
        tl.store(dtpq_ptr + qb + 1*S2, b00*q2_10 + b01*q2_11 + b02*q2_12 + gvcx*vfqy, mask=mq)
        tl.store(dtpq_ptr + qb + 2*S2, b00*q2_20 + b01*q2_21 + b02*q2_22 + gvcx*vfqz, mask=mq)
        tl.store(dtpq_ptr + qb + 3*S2, b01*q2_00 + b11*q2_01 + b12*q2_02 + gvcy*vfqx, mask=mq)
        tl.store(dtpq_ptr + qb + 4*S2, b01*q2_10 + b11*q2_11 + b12*q2_12 + gvcy*vfqy, mask=mq)
        tl.store(dtpq_ptr + qb + 5*S2, b01*q2_20 + b11*q2_21 + b12*q2_22 + gvcy*vfqz, mask=mq)
        tl.store(dtpq_ptr + qb + 6*S2, b02*q2_00 + b12*q2_01 + b22*q2_02 + gvcz*vfqx, mask=mq)
        tl.store(dtpq_ptr + qb + 7*S2, b02*q2_10 + b12*q2_11 + b22*q2_12 + gvcz*vfqy, mask=mq)
        tl.store(dtpq_ptr + qb + 8*S2, b02*q2_20 + b12*q2_21 + b22*q2_22 + gvcz*vfqz, mask=mq)

        tl.store(dtpq_ptr + qb + DQ + 0*S2, q1_00*b00 + q1_10*b01 + q1_20*b02, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 1*S2, q1_00*b01 + q1_10*b11 + q1_20*b12, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 2*S2, q1_00*b02 + q1_10*b12 + q1_20*b22, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 3*S2, q1_01*b00 + q1_11*b01 + q1_21*b02, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 4*S2, q1_01*b01 + q1_11*b11 + q1_21*b12, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 5*S2, q1_01*b02 + q1_11*b12 + q1_21*b22, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 6*S2, q1_02*b00 + q1_12*b01 + q1_22*b02, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 7*S2, q1_02*b01 + q1_12*b11 + q1_22*b12, mask=mq)
        tl.store(dtpq_ptr + qb + DQ + 8*S2, q1_02*b02 + q1_12*b12 + q1_22*b22, mask=mq)

    @triton.jit
    def _spd_cov_fwd_kernel(
        raw_ptr, s_raw0, vc_ptr, svc0, svc1, svc2, q_ptr, sq0, sq1, sq2, Sig_ptr,
        DEV: tl.constexpr, DQ: tl.constexpr, s_min, scale_v, scale_q, BLOCK_C: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mv = offs < DEV
        mq = offs < DQ

        r_iso = tl.load(raw_ptr + m * s_raw0 + 0).to(tl.float32)
        s_iso = s_min + tl.where(r_iso > 20.0, r_iso, tl.log(1.0 + tl.exp(r_iso)))

        rv = tl.load(raw_ptr + m * s_raw0 + 1 + offs, mask=mv, other=0.0).to(tl.float32)
        gv = tl.where(rv > 20.0, rv, tl.log(1.0 + tl.exp(rv))) * scale_v
        v0 = tl.load(vc_ptr + m * svc0 + 0 * svc1 + offs * svc2, mask=mv, other=0.0).to(tl.float32)
        v1 = tl.load(vc_ptr + m * svc0 + 1 * svc1 + offs * svc2, mask=mv, other=0.0).to(tl.float32)
        v2 = tl.load(vc_ptr + m * svc0 + 2 * svc1 + offs * svc2, mask=mv, other=0.0).to(tl.float32)
        inv_1vn = 1.0 / (1.0 + tl.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + 1e-6))
        u0 = v0 * inv_1vn; u1 = v1 * inv_1vn; u2 = v2 * inv_1vn
        gu0 = tl.where(mv, gv * u0, 0.0); gu1 = tl.where(mv, gv * u1, 0.0); gu2 = tl.where(mv, gv * u2, 0.0)

        rq = tl.load(raw_ptr + m * s_raw0 + 1 + DEV + offs, mask=mq, other=0.0).to(tl.float32)
        e2rq = tl.exp(-2.0 * tl.abs(rq))
        th_rq = tl.where(rq >= 0.0, (1.0 - e2rq) / (1.0 + e2rq), -(1.0 - e2rq) / (1.0 + e2rq))
        gq = tl.where(mq, th_rq * scale_q, 0.0)

        qb = m * sq0 + offs * sq2
        q00 = tl.load(q_ptr + qb + 0 * sq1, mask=mq, other=0.0).to(tl.float32); q01 = tl.load(q_ptr + qb + 1 * sq1, mask=mq, other=0.0).to(tl.float32); q02 = tl.load(q_ptr + qb + 2 * sq1, mask=mq, other=0.0).to(tl.float32)
        q10 = tl.load(q_ptr + qb + 3 * sq1, mask=mq, other=0.0).to(tl.float32); q11 = tl.load(q_ptr + qb + 4 * sq1, mask=mq, other=0.0).to(tl.float32); q12 = tl.load(q_ptr + qb + 5 * sq1, mask=mq, other=0.0).to(tl.float32)
        q20 = tl.load(q_ptr + qb + 6 * sq1, mask=mq, other=0.0).to(tl.float32); q21 = tl.load(q_ptr + qb + 7 * sq1, mask=mq, other=0.0).to(tl.float32); q22 = tl.load(q_ptr + qb + 8 * sq1, mask=mq, other=0.0).to(tl.float32)
        w_q = gq / (1.0 + tl.sqrt(q00*q00 + q01*q01 + q02*q02 + q10*q10 + q11*q11 + q12*q12 + q20*q20 + q21*q21 + q22*q22 + 1e-6))

        l00 = s_iso + tl.sum(gu0 * u0 + w_q * q00, axis=0); l01 = tl.sum(gu0 * u1 + w_q * q01, axis=0); l02 = tl.sum(gu0 * u2 + w_q * q02, axis=0)
        l10 = tl.sum(gu1 * u0 + w_q * q10, axis=0); l11 = s_iso + tl.sum(gu1 * u1 + w_q * q11, axis=0); l12 = tl.sum(gu1 * u2 + w_q * q12, axis=0)
        l20 = tl.sum(gu2 * u0 + w_q * q20, axis=0); l21 = tl.sum(gu2 * u1 + w_q * q21, axis=0); l22 = s_iso + tl.sum(gu2 * u2 + w_q * q22, axis=0)

        sb = m * 9
        tl.store(Sig_ptr + sb + 0, l00*l00 + l01*l01 + l02*l02); tl.store(Sig_ptr + sb + 1, l00*l10 + l01*l11 + l02*l12); tl.store(Sig_ptr + sb + 2, l00*l20 + l01*l21 + l02*l22)
        tl.store(Sig_ptr + sb + 3, l10*l00 + l11*l01 + l12*l02); tl.store(Sig_ptr + sb + 4, l10*l10 + l11*l11 + l12*l12); tl.store(Sig_ptr + sb + 5, l10*l20 + l11*l21 + l12*l22)
        tl.store(Sig_ptr + sb + 6, l20*l00 + l21*l01 + l22*l02); tl.store(Sig_ptr + sb + 7, l20*l10 + l21*l11 + l22*l12); tl.store(Sig_ptr + sb + 8, l20*l20 + l21*l21 + l22*l22)

    @triton.jit
    def _spd_cov_bwd_kernel(
        gS_ptr, raw_ptr, s_raw0, vc_ptr, svc0, svc1, svc2, q_ptr, sq0, sq1, sq2,
        draw_ptr, dvc_ptr, dq_ptr,
        DEV: tl.constexpr, DQ: tl.constexpr, s_min, scale_v, scale_q, BLOCK_C: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mv = offs < DEV
        mq = offs < DQ

        r_iso = tl.load(raw_ptr + m * s_raw0 + 0).to(tl.float32)
        s_iso = s_min + tl.where(r_iso > 20.0, r_iso, tl.log(1.0 + tl.exp(r_iso)))

        rv = tl.load(raw_ptr + m * s_raw0 + 1 + offs, mask=mv, other=0.0).to(tl.float32)
        gv = tl.where(rv > 20.0, rv, tl.log(1.0 + tl.exp(rv))) * scale_v
        v0 = tl.load(vc_ptr + m * svc0 + 0 * svc1 + offs * svc2, mask=mv, other=0.0).to(tl.float32)
        v1 = tl.load(vc_ptr + m * svc0 + 1 * svc1 + offs * svc2, mask=mv, other=0.0).to(tl.float32)
        v2 = tl.load(vc_ptr + m * svc0 + 2 * svc1 + offs * svc2, mask=mv, other=0.0).to(tl.float32)
        vn = tl.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + 1e-6)
        inv_1vn = 1.0 / (1.0 + vn)
        u0 = v0 * inv_1vn; u1 = v1 * inv_1vn; u2 = v2 * inv_1vn
        gu0 = tl.where(mv, gv * u0, 0.0); gu1 = tl.where(mv, gv * u1, 0.0); gu2 = tl.where(mv, gv * u2, 0.0)

        rq = tl.load(raw_ptr + m * s_raw0 + 1 + DEV + offs, mask=mq, other=0.0).to(tl.float32)
        e2rq = tl.exp(-2.0 * tl.abs(rq))
        th_rq = tl.where(rq >= 0.0, (1.0 - e2rq) / (1.0 + e2rq), -(1.0 - e2rq) / (1.0 + e2rq))
        gq = tl.where(mq, th_rq * scale_q, 0.0)

        qb = m * sq0 + offs * sq2
        q00 = tl.load(q_ptr + qb + 0 * sq1, mask=mq, other=0.0).to(tl.float32); q01 = tl.load(q_ptr + qb + 1 * sq1, mask=mq, other=0.0).to(tl.float32); q02 = tl.load(q_ptr + qb + 2 * sq1, mask=mq, other=0.0).to(tl.float32)
        q10 = tl.load(q_ptr + qb + 3 * sq1, mask=mq, other=0.0).to(tl.float32); q11 = tl.load(q_ptr + qb + 4 * sq1, mask=mq, other=0.0).to(tl.float32); q12 = tl.load(q_ptr + qb + 5 * sq1, mask=mq, other=0.0).to(tl.float32)
        q20 = tl.load(q_ptr + qb + 6 * sq1, mask=mq, other=0.0).to(tl.float32); q21 = tl.load(q_ptr + qb + 7 * sq1, mask=mq, other=0.0).to(tl.float32); q22 = tl.load(q_ptr + qb + 8 * sq1, mask=mq, other=0.0).to(tl.float32)
        qn = tl.sqrt(q00*q00 + q01*q01 + q02*q02 + q10*q10 + q11*q11 + q12*q12 + q20*q20 + q21*q21 + q22*q22 + 1e-6)
        inv_1qn = 1.0 / (1.0 + qn)
        w_q = gq * inv_1qn

        l00 = s_iso + tl.sum(gu0 * u0 + w_q * q00, axis=0); l01 = tl.sum(gu0 * u1 + w_q * q01, axis=0); l02 = tl.sum(gu0 * u2 + w_q * q02, axis=0)
        l10 = tl.sum(gu1 * u0 + w_q * q10, axis=0); l11 = s_iso + tl.sum(gu1 * u1 + w_q * q11, axis=0); l12 = tl.sum(gu1 * u2 + w_q * q12, axis=0)
        l20 = tl.sum(gu2 * u0 + w_q * q20, axis=0); l21 = tl.sum(gu2 * u1 + w_q * q21, axis=0); l22 = s_iso + tl.sum(gu2 * u2 + w_q * q22, axis=0)

        sb = m * 9
        g00 = tl.load(gS_ptr + sb + 0).to(tl.float32); g01 = tl.load(gS_ptr + sb + 1).to(tl.float32); g02 = tl.load(gS_ptr + sb + 2).to(tl.float32)
        g10 = tl.load(gS_ptr + sb + 3).to(tl.float32); g11 = tl.load(gS_ptr + sb + 4).to(tl.float32); g12 = tl.load(gS_ptr + sb + 5).to(tl.float32)
        g20 = tl.load(gS_ptr + sb + 6).to(tl.float32); g21 = tl.load(gS_ptr + sb + 7).to(tl.float32); g22 = tl.load(gS_ptr + sb + 8).to(tl.float32)
        s00 = g00 + g00; s01 = g01 + g10; s02 = g02 + g20
        s11 = g11 + g11; s12 = g12 + g21; s22 = g22 + g22
        dl00 = s00*l00 + s01*l10 + s02*l20; dl01 = s00*l01 + s01*l11 + s02*l21; dl02 = s00*l02 + s01*l12 + s02*l22
        dl10 = s01*l00 + s11*l10 + s12*l20; dl11 = s01*l01 + s11*l11 + s12*l21; dl12 = s01*l02 + s11*l12 + s12*l22
        dl20 = s02*l00 + s12*l10 + s22*l20; dl21 = s02*l01 + s12*l11 + s22*l21; dl22 = s02*l02 + s12*l12 + s22*l22

        tl.store(draw_ptr + m * (1 + DEV + DQ) + 0, (dl00 + dl11 + dl22) * tl.sigmoid(r_iso))

        t00 = dl00 + dl00; t01 = dl01 + dl10; t02 = dl02 + dl20
        t11 = dl11 + dl11; t12 = dl12 + dl21; t22 = dl22 + dl22
        tu0 = t00*u0 + t01*u1 + t02*u2; tu1 = t01*u0 + t11*u1 + t12*u2; tu2 = t02*u0 + t12*u1 + t22*u2
        dgv = 0.5 * (u0*tu0 + u1*tu1 + u2*tu2)
        tl.store(draw_ptr + m * (1 + DEV + DQ) + 1 + offs, dgv * scale_v * tl.sigmoid(rv), mask=mv)

        du0 = gv * tu0; du1 = gv * tu1; du2 = gv * tu2
        c_v = ((v0*du0 + v1*du1 + v2*du2) * inv_1vn * inv_1vn) / vn
        vb_out = m * (3 * DEV) + offs
        tl.store(dvc_ptr + vb_out + 0 * DEV, inv_1vn * du0 - c_v * v0, mask=mv)
        tl.store(dvc_ptr + vb_out + 1 * DEV, inv_1vn * du1 - c_v * v1, mask=mv)
        tl.store(dvc_ptr + vb_out + 2 * DEV, inv_1vn * du2 - c_v * v2, mask=mv)

        dl_q_dot = dl00*q00 + dl01*q01 + dl02*q02 + dl10*q10 + dl11*q11 + dl12*q12 + dl20*q20 + dl21*q21 + dl22*q22
        tl.store(draw_ptr + m * (1 + DEV + DQ) + 1 + DEV + offs, (dl_q_dot * inv_1qn) * scale_q * (1.0 - th_rq * th_rq), mask=mq)

        c_q = (w_q * dl_q_dot * inv_1qn) / qn
        q_out = m * (9 * DQ) + offs
        tl.store(dq_ptr + q_out + 0 * DQ, w_q * dl00 - c_q * q00, mask=mq); tl.store(dq_ptr + q_out + 1 * DQ, w_q * dl01 - c_q * q01, mask=mq); tl.store(dq_ptr + q_out + 2 * DQ, w_q * dl02 - c_q * q02, mask=mq)
        tl.store(dq_ptr + q_out + 3 * DQ, w_q * dl10 - c_q * q10, mask=mq); tl.store(dq_ptr + q_out + 4 * DQ, w_q * dl11 - c_q * q11, mask=mq); tl.store(dq_ptr + q_out + 5 * DQ, w_q * dl12 - c_q * q12, mask=mq)
        tl.store(dq_ptr + q_out + 6 * DQ, w_q * dl20 - c_q * q20, mask=mq); tl.store(dq_ptr + q_out + 7 * DQ, w_q * dl21 - c_q * q21, mask=mq); tl.store(dq_ptr + q_out + 8 * DQ, w_q * dl22 - c_q * q22, mask=mq)

    @triton.jit
    def _layer_inv_fwd_kernel(
        mu_ptr, mu0_ptr, S_ptr, h_ptr, V_ptr, Q_ptr, out_ptr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
    ):
        m = tl.program_id(0)
        D_TOT: tl.constexpr = DS + 3 + DV + DQ
        ob = m * D_TOT

        offs_s = tl.arange(0, 256)
        ms = offs_s < DS
        tl.store(out_ptr + ob + offs_s, tl.load(h_ptr + m * DS + offs_s, mask=ms, other=0.0).to(tl.float32), mask=ms)

        sb = m * 9; vb3 = m * 3
        s00 = tl.load(S_ptr + sb + 0).to(tl.float32); s01 = tl.load(S_ptr + sb + 1).to(tl.float32); s02 = tl.load(S_ptr + sb + 2).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3).to(tl.float32); s11 = tl.load(S_ptr + sb + 4).to(tl.float32); s12 = tl.load(S_ptr + sb + 5).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6).to(tl.float32); s21 = tl.load(S_ptr + sb + 7).to(tl.float32); s22 = tl.load(S_ptr + sb + 8).to(tl.float32)
        dx = tl.load(mu_ptr + vb3 + 0).to(tl.float32) - tl.load(mu0_ptr + vb3 + 0).to(tl.float32)
        dy = tl.load(mu_ptr + vb3 + 1).to(tl.float32) - tl.load(mu0_ptr + vb3 + 1).to(tl.float32)
        dz = tl.load(mu_ptr + vb3 + 2).to(tl.float32) - tl.load(mu0_ptr + vb3 + 2).to(tl.float32)
        det_s = tl.maximum(s00*(s11*s22 - s12*s21) + s01*(s12*s20 - s10*s22) + s02*(s10*s21 - s11*s20), 1e-8)
        m0 = offs_s == 0
        tl.store(out_ptr + ob + DS + 0 + offs_s, s00 + s11 + s22, mask=m0)
        tl.store(out_ptr + ob + DS + 1 + offs_s, tl.log(det_s), mask=m0)
        tl.store(out_ptr + ob + DS + 2 + offs_s, dx*dx + dy*dy + dz*dz, mask=m0)

        offs_v = tl.arange(0, 128)
        mv = offs_v < DV
        v_base = m * (3 * DV) + offs_v
        vx = tl.load(V_ptr + v_base + 0*DV, mask=mv, other=0.0).to(tl.float32)
        vy = tl.load(V_ptr + v_base + 1*DV, mask=mv, other=0.0).to(tl.float32)
        vz = tl.load(V_ptr + v_base + 2*DV, mask=mv, other=0.0).to(tl.float32)
        tl.store(out_ptr + ob + DS + 3 + offs_v, tl.sqrt(vx*vx + vy*vy + vz*vz + 1e-8), mask=mv)

        offs_q = tl.arange(0, 64)
        mq = offs_q < DQ
        q_base = m * (9 * DQ) + offs_q
        q_nsq = tl.zeros([64], dtype=tl.float32)
        for r in tl.static_range(0, 9):
            qv = tl.load(Q_ptr + q_base + r*DQ, mask=mq, other=0.0).to(tl.float32)
            q_nsq += qv * qv
        tl.store(out_ptr + ob + DS + 3 + DV + offs_q, tl.sqrt(q_nsq + 1e-8), mask=mq)

    @triton.jit
    def _layer_inv_bwd_kernel(
        gout_ptr, mu_ptr, mu0_ptr, S_ptr, V_ptr, Q_ptr,
        dmu_ptr, dmu0_ptr, dS_ptr, dh_ptr, dV_ptr, dQ_ptr,
        DS: tl.constexpr, DV: tl.constexpr, DQ: tl.constexpr,
    ):
        m = tl.program_id(0)
        D_TOT: tl.constexpr = DS + 3 + DV + DQ
        ob = m * D_TOT

        offs_s = tl.arange(0, 256)
        ms = offs_s < DS
        tl.store(dh_ptr + m * DS + offs_s, tl.load(gout_ptr + ob + offs_s, mask=ms, other=0.0).to(tl.float32), mask=ms)

        gt = tl.load(gout_ptr + ob + DS + 0).to(tl.float32)
        gl = tl.load(gout_ptr + ob + DS + 1).to(tl.float32)
        gd = tl.load(gout_ptr + ob + DS + 2).to(tl.float32)

        vb3 = m * 3; sb = m * 9
        dx = tl.load(mu_ptr + vb3 + 0).to(tl.float32) - tl.load(mu0_ptr + vb3 + 0).to(tl.float32)
        dy = tl.load(mu_ptr + vb3 + 1).to(tl.float32) - tl.load(mu0_ptr + vb3 + 1).to(tl.float32)
        dz = tl.load(mu_ptr + vb3 + 2).to(tl.float32) - tl.load(mu0_ptr + vb3 + 2).to(tl.float32)
        c2 = 2.0 * gd
        m0 = offs_s == 0
        tl.store(dmu_ptr + vb3 + 0 + offs_s, c2 * dx, mask=m0); tl.store(dmu_ptr + vb3 + 1 + offs_s, c2 * dy, mask=m0); tl.store(dmu_ptr + vb3 + 2 + offs_s, c2 * dz, mask=m0)
        tl.store(dmu0_ptr + vb3 + 0 + offs_s, -c2 * dx, mask=m0); tl.store(dmu0_ptr + vb3 + 1 + offs_s, -c2 * dy, mask=m0); tl.store(dmu0_ptr + vb3 + 2 + offs_s, -c2 * dz, mask=m0)

        s00 = tl.load(S_ptr + sb + 0).to(tl.float32); s01 = tl.load(S_ptr + sb + 1).to(tl.float32); s02 = tl.load(S_ptr + sb + 2).to(tl.float32)
        s10 = tl.load(S_ptr + sb + 3).to(tl.float32); s11 = tl.load(S_ptr + sb + 4).to(tl.float32); s12 = tl.load(S_ptr + sb + 5).to(tl.float32)
        s20 = tl.load(S_ptr + sb + 6).to(tl.float32); s21 = tl.load(S_ptr + sb + 7).to(tl.float32); s22 = tl.load(S_ptr + sb + 8).to(tl.float32)
        _, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22)
        gl = tl.where(floored, 0.0, gl)
        tl.store(dS_ptr + sb + 0 + offs_s, gl * a00 + gt, mask=m0); tl.store(dS_ptr + sb + 1 + offs_s, gl * a10, mask=m0); tl.store(dS_ptr + sb + 2 + offs_s, gl * a20, mask=m0)
        tl.store(dS_ptr + sb + 3 + offs_s, gl * a01, mask=m0);      tl.store(dS_ptr + sb + 4 + offs_s, gl * a11 + gt, mask=m0); tl.store(dS_ptr + sb + 5 + offs_s, gl * a21, mask=m0)
        tl.store(dS_ptr + sb + 6 + offs_s, gl * a02, mask=m0);      tl.store(dS_ptr + sb + 7 + offs_s, gl * a12, mask=m0);      tl.store(dS_ptr + sb + 8 + offs_s, gl * a22 + gt, mask=m0)

        offs_v = tl.arange(0, 128)
        mv = offs_v < DV
        v_base = m * (3 * DV) + offs_v
        vx = tl.load(V_ptr + v_base + 0*DV, mask=mv, other=0.0).to(tl.float32)
        vy = tl.load(V_ptr + v_base + 1*DV, mask=mv, other=0.0).to(tl.float32)
        vz = tl.load(V_ptr + v_base + 2*DV, mask=mv, other=0.0).to(tl.float32)
        gv = tl.load(gout_ptr + ob + DS + 3 + offs_v, mask=mv, other=0.0).to(tl.float32) * tl.rsqrt(vx*vx + vy*vy + vz*vz + 1e-8)
        tl.store(dV_ptr + v_base + 0*DV, gv * vx, mask=mv)
        tl.store(dV_ptr + v_base + 1*DV, gv * vy, mask=mv)
        tl.store(dV_ptr + v_base + 2*DV, gv * vz, mask=mv)

        offs_q = tl.arange(0, 64)
        mq = offs_q < DQ
        q_base = m * (9 * DQ) + offs_q
        q_nsq = tl.zeros([64], dtype=tl.float32)
        for r in tl.static_range(0, 9):
            qv = tl.load(Q_ptr + q_base + r*DQ, mask=mq, other=0.0).to(tl.float32)
            q_nsq += qv * qv
        gq = tl.load(gout_ptr + ob + DS + 3 + DV + offs_q, mask=mq, other=0.0).to(tl.float32) * tl.rsqrt(q_nsq + 1e-8)
        for r in tl.static_range(0, 9):
            qv = tl.load(Q_ptr + q_base + r*DQ, mask=mq, other=0.0).to(tl.float32)
            tl.store(dQ_ptr + q_base + r*DQ, gq * qv, mask=mq)

    @triton.jit
    def _flash_lr_fwd_kernel(
        mu_ptr, sig_ptr, qw_ptr, cw_ptr, e_out_ptr,
        M: int, C: tl.constexpr, N_ROLES: tl.constexpr, EXCLUDE_INTRA: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_i = tl.program_id(1)
        offs_i = pid_i * BM + tl.arange(0, BM)
        mi = offs_i < M
        offs_c = tl.arange(0, C)

        base_v = b * M * 3; base_s = b * M; base_q = b * M * C
        xi = tl.load(mu_ptr + base_v + offs_i * 3 + 0, mask=mi, other=0.0).to(tl.float32)
        yi = tl.load(mu_ptr + base_v + offs_i * 3 + 1, mask=mi, other=0.0).to(tl.float32)
        zi = tl.load(mu_ptr + base_v + offs_i * 3 + 2, mask=mi, other=0.0).to(tl.float32)
        si = tl.load(sig_ptr + base_s + offs_i, mask=mi, other=1.0).to(tl.float32)
        qi = tl.load(qw_ptr + base_q + offs_i[:, None] * C + offs_c[None, :], mask=mi[:, None], other=0.0).to(tl.float32)
        ci = tl.load(cw_ptr + base_q + offs_i[:, None] * C + offs_c[None, :], mask=mi[:, None], other=0.0).to(tl.float32)
        atom_i = offs_i // N_ROLES

        e_sum = 0.0
        for j0 in range(pid_i * BM, M, BN):
            offs_j = j0 + tl.arange(0, BN)
            mj = offs_j < M
            xj = tl.load(mu_ptr + base_v + offs_j * 3 + 0, mask=mj, other=0.0).to(tl.float32)
            yj = tl.load(mu_ptr + base_v + offs_j * 3 + 1, mask=mj, other=0.0).to(tl.float32)
            zj = tl.load(mu_ptr + base_v + offs_j * 3 + 2, mask=mj, other=0.0).to(tl.float32)
            sj = tl.load(sig_ptr + base_s + offs_j, mask=mj, other=1.0).to(tl.float32)
            qj = tl.load(qw_ptr + base_q + offs_j[:, None] * C + offs_c[None, :], mask=mj[:, None], other=0.0).to(tl.float32)
            cj = tl.load(cw_ptr + base_q + offs_j[:, None] * C + offs_c[None, :], mask=mj[:, None], other=0.0).to(tl.float32)

            valid = mi[:, None] & mj[None, :] & (offs_i[:, None] < offs_j[None, :])
            if EXCLUDE_INTRA:
                valid = valid & (atom_i[:, None] != (offs_j // N_ROLES)[None, :])

            qq = tl.dot(qi, tl.trans(qj), input_precision="ieee")
            cc = tl.dot(ci, tl.trans(cj), input_precision="ieee")
            dx = xi[:, None] - xj[None, :]; dy = yi[:, None] - yj[None, :]; dz = zi[:, None] - zj[None, :]
            dsq = tl.where(valid, dx * dx + dy * dy + dz * dz, 1.0)
            sig_p = si[:, None] + sj[None, :]
            a = tl.rsqrt(2.0 * sig_p)
            f_erf, _, _ = _erf_over_sqrt_derivs_tl((a * a) * dsq)
            r0_bj = 3.0 + tl.sqrt(sig_p)
            r0_2 = r0_bj * r0_bj
            disp = 1.0 / (dsq * dsq * dsq + r0_2 * r0_2 * r0_2)
            e_sum += tl.sum(tl.where(valid, qq * (a * f_erf) - cc * disp, 0.0))

        tl.atomic_add(e_out_ptr + b, e_sum)

    @triton.jit
    def _flash_lr_bwd_kernel(
        ge_ptr, mu_ptr, sig_ptr, qw_ptr, cw_ptr,
        dmu_ptr, dsig_ptr, dqw_ptr, dcw_ptr,
        M: int, C: tl.constexpr, N_ROLES: tl.constexpr, EXCLUDE_INTRA: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_i = tl.program_id(1)
        offs_i = pid_i * BM + tl.arange(0, BM)
        mi = offs_i < M
        offs_c = tl.arange(0, C)

        ge = tl.load(ge_ptr + b).to(tl.float32)
        base_v = b * M * 3; base_s = b * M; base_q = b * M * C
        xi = tl.load(mu_ptr + base_v + offs_i * 3 + 0, mask=mi, other=0.0).to(tl.float32)
        yi = tl.load(mu_ptr + base_v + offs_i * 3 + 1, mask=mi, other=0.0).to(tl.float32)
        zi = tl.load(mu_ptr + base_v + offs_i * 3 + 2, mask=mi, other=0.0).to(tl.float32)
        si = tl.load(sig_ptr + base_s + offs_i, mask=mi, other=1.0).to(tl.float32)
        qi = tl.load(qw_ptr + base_q + offs_i[:, None] * C + offs_c[None, :], mask=mi[:, None], other=0.0).to(tl.float32)
        ci = tl.load(cw_ptr + base_q + offs_i[:, None] * C + offs_c[None, :], mask=mi[:, None], other=0.0).to(tl.float32)
        atom_i = offs_i // N_ROLES

        dxi = tl.zeros([BM], dtype=tl.float32); dyi = tl.zeros([BM], dtype=tl.float32); dzi = tl.zeros([BM], dtype=tl.float32)
        dsi = tl.zeros([BM], dtype=tl.float32)
        dqi = tl.zeros([BM, C], dtype=tl.float32); dci = tl.zeros([BM, C], dtype=tl.float32)

        for j0 in range(0, M, BN):
            offs_j = j0 + tl.arange(0, BN)
            mj = offs_j < M
            xj = tl.load(mu_ptr + base_v + offs_j * 3 + 0, mask=mj, other=0.0).to(tl.float32)
            yj = tl.load(mu_ptr + base_v + offs_j * 3 + 1, mask=mj, other=0.0).to(tl.float32)
            zj = tl.load(mu_ptr + base_v + offs_j * 3 + 2, mask=mj, other=0.0).to(tl.float32)
            sj = tl.load(sig_ptr + base_s + offs_j, mask=mj, other=1.0).to(tl.float32)
            qj = tl.load(qw_ptr + base_q + offs_j[:, None] * C + offs_c[None, :], mask=mj[:, None], other=0.0).to(tl.float32)
            cj = tl.load(cw_ptr + base_q + offs_j[:, None] * C + offs_c[None, :], mask=mj[:, None], other=0.0).to(tl.float32)

            valid = mi[:, None] & mj[None, :] & (offs_i[:, None] != offs_j[None, :])
            if EXCLUDE_INTRA:
                valid = valid & (atom_i[:, None] != (offs_j // N_ROLES)[None, :])

            qq = tl.dot(qi, tl.trans(qj), input_precision="ieee")
            cc = tl.dot(ci, tl.trans(cj), input_precision="ieee")
            dx = xi[:, None] - xj[None, :]; dy = yi[:, None] - yj[None, :]; dz = zi[:, None] - zj[None, :]
            dsq = tl.where(valid, dx * dx + dy * dy + dz * dz, 1.0)
            sig_p = si[:, None] + sj[None, :]
            a = tl.rsqrt(2.0 * sig_p); a2 = a * a; u = a2 * dsq
            f_erf, fp_erf, _ = _erf_over_sqrt_derivs_tl(u)
            coul = tl.where(valid, a * f_erf, 0.0)

            sqrt_sp = tl.sqrt(sig_p)
            r0_bj = 3.0 + sqrt_sp; r0_2 = r0_bj * r0_bj
            dsq2 = dsq * dsq; dsq3 = dsq2 * dsq
            r0_5 = r0_2 * r0_2 * r0_bj; r0_6 = r0_5 * r0_bj
            inv_den = 1.0 / (dsq3 + r0_6); inv_den2 = inv_den * inv_den
            disp = tl.where(valid, inv_den, 0.0)

            f_scale = 2.0 * tl.where(valid, ge * (qq * (a * a2 * fp_erf) + cc * (3.0 * dsq2 * inv_den2)), 0.0)
            dxi += tl.sum(f_scale * dx, axis=1); dyi += tl.sum(f_scale * dy, axis=1); dzi += tl.sum(f_scale * dz, axis=1)

            dcoul_dsp = -a * a2 * (f_erf + 2.0 * u * fp_erf)
            ddisp_neg_dsp = (3.0 * r0_5 / sqrt_sp) * inv_den2
            dsi += tl.sum(tl.where(valid, ge * (qq * dcoul_dsp + cc * ddisp_neg_dsp), 0.0), axis=1)

            dqi += tl.dot(ge * coul, qj, input_precision="ieee")
            dci += tl.dot((-ge) * disp, cj, input_precision="ieee")

        tl.store(dmu_ptr + base_v + offs_i * 3 + 0, dxi, mask=mi)
        tl.store(dmu_ptr + base_v + offs_i * 3 + 1, dyi, mask=mi)
        tl.store(dmu_ptr + base_v + offs_i * 3 + 2, dzi, mask=mi)
        tl.store(dsig_ptr + base_s + offs_i, dsi, mask=mi)
        tl.store(dqw_ptr + base_q + offs_i[:, None] * C + offs_c[None, :], dqi, mask=mi[:, None])
        tl.store(dcw_ptr + base_q + offs_i[:, None] * C + offs_c[None, :], dci, mask=mi[:, None])

    @triton.jit
    def _cov_core_edge_fwd_kernel(
        R_ptr, Z_ptr, src_ptr, dst_ptr, rcov_ptr, zpow_ptr, e_out_ptr,
        E_atom, N_per_b: int, alpha_sr, r0, pref, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < E_atom
        fi = tl.load(src_ptr + offs, mask=m, other=0)
        fj = tl.load(dst_ptr + offs, mask=m, other=0)
        m_ul = m & (fi < fj)
        zi = tl.load(Z_ptr + fi, mask=m_ul, other=1)
        zj = tl.load(Z_ptr + fj, mask=m_ul, other=1)
        rcut = alpha_sr * (tl.load(rcov_ptr + zi, mask=m_ul, other=0.75).to(tl.float32) + tl.load(rcov_ptr + zj, mask=m_ul, other=0.75).to(tl.float32))
        dx = tl.load(R_ptr + fi * 3 + 0, mask=m_ul, other=0.0).to(tl.float32) - tl.load(R_ptr + fj * 3 + 0, mask=m_ul, other=0.0).to(tl.float32)
        dy = tl.load(R_ptr + fi * 3 + 1, mask=m_ul, other=0.0).to(tl.float32) - tl.load(R_ptr + fj * 3 + 1, mask=m_ul, other=0.0).to(tl.float32)
        dz = tl.load(R_ptr + fi * 3 + 2, mask=m_ul, other=0.0).to(tl.float32) - tl.load(R_ptr + fj * 3 + 2, mask=m_ul, other=0.0).to(tl.float32)
        d_soft = tl.sqrt(dx * dx + dy * dy + dz * dz + r0 * r0)
        act = m_ul & (d_soft < rcut)
        zfi = tl.maximum(zi.to(tl.float32), 1.0)
        zfj = tl.maximum(zj.to(tl.float32), 1.0)
        a_ij = 0.937067003468 / (tl.load(zpow_ptr + zi, mask=act, other=1.0).to(tl.float32) + tl.load(zpow_ptr + zj, mask=act, other=1.0).to(tl.float32))
        x = tl.where(act, d_soft / a_ij, 1.0)
        phi = 0.1818 * tl.exp(-3.2 * x) + 0.5099 * tl.exp(-0.9423 * x) + 0.2802 * tl.exp(-0.4029 * x) + 0.02817 * tl.exp(-0.2016 * x)
        env, _, _ = _c3_cutoff_derivs_tl(tl.where(act, d_soft / rcut, 1.0))
        e_pair = tl.where(act, pref * (zfi * zfj / d_soft) * phi * env, 0.0)
        tl.atomic_add(e_out_ptr + (fi // N_per_b), e_pair, mask=act)

    @triton.jit
    def _cov_core_edge_bwd_kernel(
        ge_ptr, R_ptr, Z_ptr, src_ptr, dst_ptr, rcov_ptr, zpow_ptr, dR_ptr,
        E_atom, N_per_b: int, alpha_sr, r0, pref, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < E_atom
        fi = tl.load(src_ptr + offs, mask=m, other=0)
        fj = tl.load(dst_ptr + offs, mask=m, other=0)
        m_ul = m & (fi < fj)
        zi = tl.load(Z_ptr + fi, mask=m_ul, other=1)
        zj = tl.load(Z_ptr + fj, mask=m_ul, other=1)
        rcut = alpha_sr * (tl.load(rcov_ptr + zi, mask=m_ul, other=0.75).to(tl.float32) + tl.load(rcov_ptr + zj, mask=m_ul, other=0.75).to(tl.float32))
        dx = tl.load(R_ptr + fi * 3 + 0, mask=m_ul, other=0.0).to(tl.float32) - tl.load(R_ptr + fj * 3 + 0, mask=m_ul, other=0.0).to(tl.float32)
        dy = tl.load(R_ptr + fi * 3 + 1, mask=m_ul, other=0.0).to(tl.float32) - tl.load(R_ptr + fj * 3 + 1, mask=m_ul, other=0.0).to(tl.float32)
        dz = tl.load(R_ptr + fi * 3 + 2, mask=m_ul, other=0.0).to(tl.float32) - tl.load(R_ptr + fj * 3 + 2, mask=m_ul, other=0.0).to(tl.float32)
        d_soft = tl.sqrt(dx * dx + dy * dy + dz * dz + r0 * r0)
        act = m_ul & (d_soft < rcut)
        ge = tl.load(ge_ptr + (fi // N_per_b), mask=act, other=0.0).to(tl.float32)
        zfi = tl.maximum(zi.to(tl.float32), 1.0)
        zfj = tl.maximum(zj.to(tl.float32), 1.0)
        a_ij = 0.937067003468 / (tl.load(zpow_ptr + zi, mask=act, other=1.0).to(tl.float32) + tl.load(zpow_ptr + zj, mask=act, other=1.0).to(tl.float32))
        x = tl.where(act, d_soft / a_ij, 1.0)
        e1 = tl.exp(-3.2 * x); e2 = tl.exp(-0.9423 * x); e3 = tl.exp(-0.4029 * x); e4 = tl.exp(-0.2016 * x)
        phi = 0.1818 * e1 + 0.5099 * e2 + 0.2802 * e3 + 0.02817 * e4
        dphi_dx = -0.58176 * e1 - 0.48047877 * e2 - 0.11289258 * e3 - 0.005679072 * e4
        env, denv, _ = _c3_cutoff_derivs_tl(tl.where(act, d_soft / rcut, 1.0))
        inv_ds = 1.0 / d_soft
        de_dds = ge * (pref * zfi * zfj * inv_ds) * ((-inv_ds) * phi * env + (dphi_dx / a_ij) * env + phi * (denv / rcut))
        f_sc = tl.where(act, de_dds * inv_ds, 0.0)
        fx = f_sc * dx; fy = f_sc * dy; fz = f_sc * dz
        tl.atomic_add(dR_ptr + fi * 3 + 0, fx, mask=act); tl.atomic_add(dR_ptr + fi * 3 + 1, fy, mask=act); tl.atomic_add(dR_ptr + fi * 3 + 2, fz, mask=act)
        tl.atomic_add(dR_ptr + fj * 3 + 0, -fx, mask=act); tl.atomic_add(dR_ptr + fj * 3 + 1, -fy, mask=act); tl.atomic_add(dR_ptr + fj * 3 + 2, -fz, mask=act)



# =============================================================================
# Autograd Wrappers with Automatic CPU / float64 Pure-PyTorch Fallbacks
# =============================================================================

def triton_csr_seg_sum(
    val: torch.Tensor,
    idx: torch.Tensor,
    row_ptr: torch.Tensor | None,
    perm: torch.Tensor | None,
    M: int,
) -> torch.Tensor:
    orig_shape = val.shape[1:]
    E = val.size(0)
    if E == 0 or M == 0:
        return torch.zeros((M, *orig_shape), device=val.device, dtype=val.dtype)
    if (not _HAS_TRITON) or (not val.is_cuda) or val.dtype != torch.float32 or row_ptr is None:
        out = torch.zeros((M, *orig_shape), device=val.device, dtype=val.dtype)
        return out.index_add_(0, idx, val)
    val_2d = val.contiguous().view(E, -1)
    D = val_2d.size(1)
    out_2d = torch.empty((M, D), device=val.device, dtype=val.dtype)
    BLOCK_D = min(triton.next_power_of_2(D), 256)
    grid = (M, triton.cdiv(D, BLOCK_D))
    if perm is None:
        _csr_seg_sum_sorted_kernel[grid](
            val_2d, row_ptr, out_2d, D=D, stride_ve=val_2d.stride(0), stride_om=out_2d.stride(0), BLOCK_D=BLOCK_D
        )
    else:
        _csr_seg_sum_perm_kernel[grid](
            val_2d, row_ptr, perm, out_2d, D=D, stride_ve=val_2d.stride(0), stride_om=out_2d.stride(0), BLOCK_D=BLOCK_D
        )
    return out_2d.view(M, *orig_shape)


class _NoOpCtx:
    def save_for_backward(self, *args):
        pass


_NOOP_CTX = _NoOpCtx()


class _CSRGatherFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, idx: torch.Tensor, row_ptr: torch.Tensor | None, perm: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.row_ptr = row_ptr
        ctx.perm = perm
        ctx.M = x.size(0)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return triton_csr_seg_sum(grad_out, idx, ctx.row_ptr, ctx.perm, ctx.M), None, None, None
        return _CSRScatterSumFunction.apply(grad_out, idx, ctx.row_ptr, ctx.perm, ctx.M), None, None, None


class _CSRScatterSumFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, val: torch.Tensor, idx: torch.Tensor, row_ptr: torch.Tensor | None, perm: torch.Tensor | None, M: int) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.row_ptr = row_ptr
        ctx.perm = perm
        return triton_csr_seg_sum(val, idx, row_ptr, perm, M)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return grad_out.index_select(0, idx), None, None, None, None
        return _CSRGatherFunction.apply(grad_out, idx, ctx.row_ptr, ctx.perm), None, None, None, None


def csr_gather_src(x: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _CSRGatherFunction.apply(x, graph.src, graph.src_ptr, None)


def csr_gather_dst(x: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _CSRGatherFunction.apply(x, graph.dst, graph.dst_ptr, graph.dst_perm)


def csr_scatter_src(val: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _CSRScatterSumFunction.apply(val, graph.src, graph.src_ptr, None, graph.M)


def csr_scatter_dst(val: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _CSRScatterSumFunction.apply(val, graph.dst, graph.dst_ptr, graph.dst_perm, graph.M)


def _radial_tanh_scalar_derivs_torch(s: torch.Tensor, eps: float = 1e-12):
    near = s < 1e-4
    s_safe = torch.where(near, torch.ones_like(s), s + eps)
    r = torch.sqrt(s_safe)
    th = torch.tanh(r)
    sech2 = 1.0 - th * th
    inv_r = 1.0 / r
    inv_s = inv_r * inv_r
    g_far = th * inv_r
    gp_far = 0.5 * (sech2 * r - th) * inv_r * inv_s
    gpp_far = 0.25 * (3.0 * th - 3.0 * r * sech2 - 2.0 * s_safe * sech2 * th) * inv_r * inv_s * inv_s
    s2 = s * s
    s3 = s2 * s
    g_near = 1.0 - s / 3.0 + (2.0 / 15.0) * s2 - (17.0 / 315.0) * s3
    gp_near = -(1.0 / 3.0) + (4.0 / 15.0) * s - (17.0 / 105.0) * s2
    gpp_near = (4.0 / 15.0) - (34.0 / 105.0) * s
    return torch.where(near, g_near, g_far), torch.where(near, gp_near, gp_far), torch.where(near, gpp_near, gpp_far)


class _RadialTanhBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, v: torch.Tensor, eps: float) -> torch.Tensor:
        ctx.save_for_backward(dy, v)
        ctx.eps = eps
        N_vecs = v.numel() // 3
        if _HAS_TRITON and v.is_cuda and v.dtype == torch.float32 and N_vecs > 0:
            v_c, dy_c = v.contiguous(), dy.contiguous()
            dv = torch.empty_like(v_c)
            _radial_tanh_bwd1_kernel[(triton.cdiv(N_vecs, 128),)](dy_c, v_c, dv, eps, N_vecs, BLOCK_N=128)
            return dv.view(v.shape)
        s = torch.sum(v * v, dim=-1, keepdim=True)
        g, gp, _ = _radial_tanh_scalar_derivs_torch(s, eps)
        return g * dy + (2.0 * gp * torch.sum(v * dy, dim=-1, keepdim=True)) * v

    @staticmethod
    def backward(ctx, u: torch.Tensor):
        dy, v = ctx.saved_tensors
        eps = ctx.eps
        N_vecs = v.numel() // 3
        if _HAS_TRITON and v.is_cuda and v.dtype == torch.float32 and N_vecs > 0:
            v_c, dy_c, u_c = v.contiguous(), dy.contiguous(), u.contiguous()
            ddy = torch.empty_like(v_c)
            dv2 = torch.empty_like(v_c)
            _radial_tanh_bwd2_kernel[(triton.cdiv(N_vecs, 128),)](u_c, dy_c, v_c, ddy, dv2, eps, N_vecs, BLOCK_N=128)
            return ddy.view(v.shape), dv2.view(v.shape), None
        s = torch.sum(v * v, dim=-1, keepdim=True)
        g, gp, gpp = _radial_tanh_scalar_derivs_torch(s, eps)
        v_dy = torch.sum(v * dy, dim=-1, keepdim=True)
        v_u = torch.sum(v * u, dim=-1, keepdim=True)
        dy_u = torch.sum(dy * u, dim=-1, keepdim=True)
        ddy = g * u + (2.0 * gp * v_u) * v
        dv2 = (2.0 * gp) * (v_u * dy + v_dy * u) + (2.0 * gp * dy_u + 4.0 * gpp * v_dy * v_u) * v
        return ddy, dv2, None


class _RadialTanhFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v: torch.Tensor, eps: float) -> torch.Tensor:
        ctx.save_for_backward(v)
        ctx.eps = eps
        N_vecs = v.numel() // 3
        if _HAS_TRITON and v.is_cuda and v.dtype == torch.float32 and N_vecs > 0:
            v_c = v.contiguous()
            y = torch.empty_like(v_c)
            _radial_tanh_fwd_kernel[(triton.cdiv(N_vecs, 128),)](v_c, y, eps, N_vecs, BLOCK_N=128)
            return y.view(v.shape)
        r_sq = torch.sum(v * v, dim=-1, keepdim=True)
        near_mask = r_sq < 1e-4
        r_sq_safe = torch.where(near_mask, torch.ones_like(r_sq), r_sq + eps)
        r_safe = torch.sqrt(r_sq_safe)
        far = torch.tanh(r_safe) / r_safe
        r4 = r_sq * r_sq
        near = 1.0 - r_sq / 3.0 + (2.0 / 15.0) * r4 - (17.0 / 315.0) * (r4 * r_sq)
        return torch.where(near_mask, near, far) * v

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (v,) = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return _RadialTanhBackwardFunction.forward(_NOOP_CTX, dy, v, ctx.eps), None
        return _RadialTanhBackwardFunction.apply(dy, v, ctx.eps), None


def _radial_tanh(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """O(3)-equivariant C^inf radial squashing: (tanh(||v||) / ||v||) * v with analytical double-backward."""
    return _RadialTanhFunction.apply(v, float(eps))


class _C3CutoffBwdFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(dy, x)
        N = x.numel()
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and N > 0:
            x_c, dy_c = x.contiguous(), dy.contiguous()
            dx = torch.empty_like(x_c)
            _c3_cutoff_bwd1_kernel[(triton.cdiv(N, 256),)](dy_c, x_c, dx, N, BLOCK=256)
            return dx.view(x.shape)
        inside = x < 1.0
        xc = torch.where(inside, x, torch.ones_like(x))
        omx = 1.0 - xc
        du = torch.where(inside, -140.0 * (xc * xc * xc) * (omx * omx * omx), torch.zeros_like(x))
        return dy * du

    @staticmethod
    def backward(ctx, ddx: torch.Tensor):
        dy, x = ctx.saved_tensors
        N = x.numel()
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and N > 0:
            x_c, dy_c, ddx_c = x.contiguous(), dy.contiguous(), ddx.contiguous()
            ddy = torch.empty_like(x_c)
            dx2 = torch.empty_like(x_c)
            _c3_cutoff_bwd2_kernel[(triton.cdiv(N, 256),)](ddx_c, dy_c, x_c, ddy, dx2, N, BLOCK=256)
            return ddy.view(x.shape), dx2.view(x.shape)
        inside = x < 1.0
        xc = torch.where(inside, x, torch.ones_like(x))
        omx = 1.0 - xc
        omx2 = omx * omx
        du = torch.where(inside, -140.0 * (xc * xc * xc) * (omx2 * omx), torch.zeros_like(x))
        d2u = torch.where(inside, -420.0 * (xc * xc) * omx2 * (1.0 - 2.0 * xc), torch.zeros_like(x))
        return ddx * du, ddx * dy * d2u


class _C3CutoffFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        N = x.numel()
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and N > 0:
            x_c = x.contiguous()
            y = torch.empty_like(x_c)
            _c3_cutoff_fwd_kernel[(triton.cdiv(N, 256),)](x_c, y, N, BLOCK=256)
            return y.view(x.shape)
        inside = x < 1.0
        xc = torch.where(inside, x, torch.ones_like(x))
        x2 = xc * xc
        x4 = x2 * x2
        omx = 1.0 - xc
        omx2 = omx * omx
        u_lo = 1.0 - x4 * (35.0 - xc * (84.0 - xc * (70.0 - 20.0 * xc)))
        u_hi = (omx2 * omx2) * (1.0 + xc * (4.0 + xc * (10.0 + 20.0 * xc)))
        poly = torch.where(xc < 0.5, u_lo, u_hi)
        return torch.where(inside, poly, torch.zeros_like(poly))

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return _C3CutoffBwdFunction.forward(_NOOP_CTX, dy, x)
        return _C3CutoffBwdFunction.apply(dy, x)


def c3_cutoff_envelope(x: torch.Tensor) -> torch.Tensor:
    """7th-degree C^3 smooth step u(x) = 1 - 35 x^4 + 84 x^5 - 70 x^6 + 20 x^7 on [0, 1], 0 for x >= 1."""
    return _C3CutoffFunction.apply(x)


def _safe_sinc_derivs_torch(z: torch.Tensor):
    pz = math.pi * z
    s = pz * pz
    near = s < 1e-4
    p_safe = torch.where(near, torch.ones_like(pz), pz)
    sn = torch.sin(p_safe)
    cs = torch.cos(p_safe)
    inv_p = 1.0 / p_safe
    inv_p2 = inv_p * inv_p
    f_far = sn * inv_p
    fp_far = (p_safe * cs - sn) * inv_p2
    fpp_far = ((2.0 - p_safe * p_safe) * sn - 2.0 * p_safe * cs) * (inv_p2 * inv_p)
    s2 = s * s
    f_near = 1.0 - s / 6.0 + s2 / 120.0 - (s2 * s) / 5040.0
    fp_near = pz * (-(1.0 / 3.0) + s / 30.0 - s2 / 840.0)
    fpp_near = -(1.0 / 3.0) + s / 10.0 - s2 / 168.0
    return (
        torch.where(near, f_near, f_far),
        math.pi * torch.where(near, fp_near, fp_far),
        (math.pi * math.pi) * torch.where(near, fpp_near, fpp_far),
    )


class _SafeSincBwdFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(dy, z)
        N = z.numel()
        if _HAS_TRITON and z.is_cuda and z.dtype == torch.float32 and N > 0:
            z_c, dy_c = z.contiguous(), dy.contiguous()
            dz = torch.empty_like(z_c)
            _safe_sinc_bwd1_kernel[(triton.cdiv(N, 256),)](dy_c, z_c, dz, N, BLOCK=256)
            return dz.view(z.shape)
        _, df, _ = _safe_sinc_derivs_torch(z)
        return dy * df

    @staticmethod
    def backward(ctx, ddz: torch.Tensor):
        dy, z = ctx.saved_tensors
        N = z.numel()
        if _HAS_TRITON and z.is_cuda and z.dtype == torch.float32 and N > 0:
            z_c, dy_c, ddz_c = z.contiguous(), dy.contiguous(), ddz.contiguous()
            ddy = torch.empty_like(z_c)
            dz2 = torch.empty_like(z_c)
            _safe_sinc_bwd2_kernel[(triton.cdiv(N, 256),)](ddz_c, dy_c, z_c, ddy, dz2, N, BLOCK=256)
            return ddy.view(z.shape), dz2.view(z.shape)
        _, df, d2f = _safe_sinc_derivs_torch(z)
        return ddz * df, ddz * dy * d2f


class _SafeSincFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(z)
        N = z.numel()
        if _HAS_TRITON and z.is_cuda and z.dtype == torch.float32 and N > 0:
            z_c = z.contiguous()
            y = torch.empty_like(z_c)
            _safe_sinc_fwd_kernel[(triton.cdiv(N, 256),)](z_c, y, N, BLOCK=256)
            return y.view(z.shape)
        f, _, _ = _safe_sinc_derivs_torch(z)
        return f

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (z,) = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return _SafeSincBwdFunction.forward(_NOOP_CTX, dy, z)
        return _SafeSincBwdFunction.apply(dy, z)


def safe_sinc(z: torch.Tensor) -> torch.Tensor:
    """Normalized sinc(z) = sin(pi * z) / (pi * z) with exact C^inf double-backward through z = 0."""
    return _SafeSincFunction.apply(z)


class _SymTracelessFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M: torch.Tensor) -> torch.Tensor:
        orig_shape = M.shape
        C = orig_shape[-1]
        N_mats = M.numel() // (9 * max(C, 1))
        if _HAS_TRITON and M.is_cuda and M.dtype == torch.float32 and N_mats > 0 and C > 0:
            M_c = M.contiguous()
            out = torch.empty_like(M_c)
            BLOCK_C = min(max(triton.next_power_of_2(C), 1), 128)
            _sym_traceless_kernel[(N_mats, triton.cdiv(C, BLOCK_C))](M_c, out, N_mats, C=C, BLOCK_C=BLOCK_C)
            return out.view(orig_shape)
        sym = 0.5 * (M + M.transpose(-3, -2))
        tr = (sym[..., 0, 0, :] + sym[..., 1, 1, :] + sym[..., 2, 2, :]) / 3.0
        eye = torch.eye(3, device=M.device, dtype=M.dtype).view(*([1] * (M.ndim - 3)), 3, 3, 1)
        return sym - tr.unsqueeze(-2).unsqueeze(-2) * eye

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not torch.is_grad_enabled():
            return _SymTracelessFunction.forward(_NOOP_CTX, grad_out)
        return _SymTracelessFunction.apply(grad_out)


def sym_traceless(M: torch.Tensor) -> torch.Tensor:
    """Projects a tensor of shape (..., 3, 3, C) onto symmetric traceless l=2+ Cartesian tensors."""
    return _SymTracelessFunction.apply(M)


def batch_3x3_inv_and_det(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the regularized adjugate quotient and floored determinant."""
    C = torch.linalg.cross(A.roll(-1, dims=-2), A.roll(-2, dims=-2), dim=-1)
    det = torch.sum(A[..., 0, :] * C[..., 0, :], dim=-1)
    det_safe = det.clamp(min=1e-8)
    inv_A = C.transpose(-1, -2) / det_safe.unsqueeze(-1).unsqueeze(-1)
    return inv_A, det_safe


def _erf_over_sqrt_derivs_torch(u: torch.Tensor):
    c = 2.0 / math.sqrt(math.pi)
    near = u <= 4e-4
    u_safe = torch.where(near, torch.ones_like(u), u)
    x = torch.sqrt(u_safe)
    erf_x = torch.erf(x)
    exp_u = torch.exp(-u_safe)
    inv_u = 1.0 / u_safe
    inv_x = 1.0 / x
    f_far = erf_x * inv_x
    fp_far = 0.5 * (c * x * exp_u - erf_x) * inv_u * inv_x
    fpp_far = 0.25 * (3.0 * erf_x - c * x * exp_u * (3.0 + 2.0 * u_safe)) * inv_u * inv_u * inv_x
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    f_near = c * (1.0 - u / 3.0 + u2 / 10.0 - u3 / 42.0 + u4 / 216.0)
    fp_near = c * (-(1.0 / 3.0) + u / 5.0 - u2 / 14.0 + u3 / 54.0 - u4 / 264.0)
    fpp_near = c * ((1.0 / 5.0) - u / 7.0 + u2 / 18.0 - u3 / 66.0)
    return torch.where(near, f_near, f_far), torch.where(near, fp_near, fp_far), torch.where(near, fpp_near, fpp_far)


class _ErfOverSqrtBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(dy, u)
        N = u.numel()
        if _HAS_TRITON and u.is_cuda and u.dtype == torch.float32 and N > 0:
            u_c, dy_c = u.contiguous(), dy.contiguous()
            du = torch.empty_like(u_c)
            _erf_over_sqrt_bwd1_kernel[(triton.cdiv(N, 256),)](dy_c, u_c, du, N, BLOCK=256)
            return du.view(u.shape)
        _, fp, _ = _erf_over_sqrt_derivs_torch(u)
        return dy * fp

    @staticmethod
    def backward(ctx, ddu: torch.Tensor):
        dy, u = ctx.saved_tensors
        N = u.numel()
        if _HAS_TRITON and u.is_cuda and u.dtype == torch.float32 and N > 0:
            u_c, dy_c, ddu_c = u.contiguous(), dy.contiguous(), ddu.contiguous()
            ddy = torch.empty_like(u_c)
            du2 = torch.empty_like(u_c)
            _erf_over_sqrt_bwd2_kernel[(triton.cdiv(N, 256),)](ddu_c, dy_c, u_c, ddy, du2, N, BLOCK=256)
            return ddy.view(u.shape), du2.view(u.shape)
        _, fp, fpp = _erf_over_sqrt_derivs_torch(u)
        return ddu * fp, ddu * dy * fpp


class _ErfOverSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(u)
        N = u.numel()
        if _HAS_TRITON and u.is_cuda and u.dtype == torch.float32 and N > 0:
            u_c = u.contiguous()
            y = torch.empty_like(u_c)
            _erf_over_sqrt_fwd_kernel[(triton.cdiv(N, 256),)](u_c, y, N, BLOCK=256)
            return y.view(u.shape)
        f, _, _ = _erf_over_sqrt_derivs_torch(u)
        return f

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (u,) = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return _ErfOverSqrtBwd.forward(_NOOP_CTX, dy, u)
        return _ErfOverSqrtBwd.apply(dy, u)


def soft_erf_over_r(d_sq: torch.Tensor, inv_root2_sigma: torch.Tensor) -> torch.Tensor:
    """C^inf evaluation of erf(a * d) / d where a = inv_root2_sigma and d = sqrt(d_sq)."""
    a = inv_root2_sigma
    return a * _ErfOverSqrt.apply((a * a) * d_sq)


class _SwiGLUBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, g: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(dy, g, v)
        N = g.numel()
        if _HAS_TRITON and g.is_cuda and g.dtype == torch.float32 and N > 0 and g.shape == v.shape == dy.shape:
            dy_c, g_c, v_c = dy.contiguous(), g.contiguous(), v.contiguous()
            dg = torch.empty_like(g_c)
            dv = torch.empty_like(v_c)
            _swiglu_bwd1_kernel[(triton.cdiv(N, 256),)](dy_c, g_c, v_c, dg, dv, N, BLOCK=256)
            return dg.view(g.shape), dv.view(v.shape)
        sig = torch.sigmoid(g)
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        return dy * v * dsilu, dy * silu

    @staticmethod
    def backward(ctx, d_dg: torch.Tensor, d_dv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dy, g, v = ctx.saved_tensors
        N = g.numel()
        ddg_in = torch.zeros_like(g) if d_dg is None else d_dg
        ddv_in = torch.zeros_like(v) if d_dv is None else d_dv
        if _HAS_TRITON and g.is_cuda and g.dtype == torch.float32 and N > 0 and g.shape == v.shape == dy.shape:
            ddg_c, ddv_c = ddg_in.contiguous(), ddv_in.contiguous()
            dy_c, g_c, v_c = dy.contiguous(), g.contiguous(), v.contiguous()
            ddy = torch.empty_like(g_c)
            dg2 = torch.empty_like(g_c)
            dv2 = torch.empty_like(g_c)
            _swiglu_bwd2_kernel[(triton.cdiv(N, 256),)](ddg_c, ddv_c, dy_c, g_c, v_c, ddy, dg2, dv2, N, BLOCK=256)
            return ddy.view(g.shape), dg2.view(g.shape), dv2.view(v.shape)
        sig = torch.sigmoid(g)
        oms = 1.0 - sig
        silu = g * sig
        dsilu = sig * (1.0 + g * oms)
        d2silu = sig * oms * (2.0 + g * (1.0 - 2.0 * sig))
        return ddg_in * v * dsilu + ddv_in * silu, dy * (ddg_in * v * d2silu + ddv_in * dsilu), dy * ddg_in * dsilu


class _SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(g, v)
        N = g.numel()
        if _HAS_TRITON and g.is_cuda and g.dtype == torch.float32 and N > 0 and g.shape == v.shape:
            g_c, v_c = g.contiguous(), v.contiguous()
            y = torch.empty_like(g_c)
            _swiglu_fwd_kernel[(triton.cdiv(N, 256),)](g_c, v_c, y, N, BLOCK=256)
            return y.view(g.shape)
        return F.silu(g) * v

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g, v = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return _SwiGLUBackwardFunction.forward(_NOOP_CTX, dy, g, v)
        return _SwiGLUBackwardFunction.apply(dy, g, v)


def fused_swiglu(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _SwiGLUFunction.apply(g, v)


class _EdgeNodeSwiGLUBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, dy: torch.Tensor, eg: torch.Tensor, ev: torch.Tensor,
        ng_src: torch.Tensor, ng_dst: torch.Tensor, nv_src: torch.Tensor | None, nv_dst: torch.Tensor,
        graph: SplatGraphCSR,
    ):
        has_nvs = nv_src is not None
        ctx.has_nvs = has_nvs
        ctx.graph = graph
        if has_nvs:
            ctx.save_for_backward(dy, eg, ev, ng_src, ng_dst, nv_src, nv_dst)
        else:
            ctx.save_for_backward(dy, eg, ev, ng_src, ng_dst, nv_dst)

        E, D = eg.shape
        M = graph.M
        if _HAS_TRITON and eg.is_cuda and eg.dtype == torch.float32 and E > 0:
            dy_s = dy if dy.stride(-1) == 1 else dy.contiguous()
            eg_s = eg if eg.stride(-1) == 1 else eg.contiguous()
            ev_s = ev if ev.stride(-1) == 1 else ev.contiguous()
            ngs_s = ng_src if ng_src.stride(-1) == 1 else ng_src.contiguous()
            ngd_s = ng_dst if ng_dst.stride(-1) == 1 else ng_dst.contiguous()
            nvd_s = nv_dst if nv_dst.stride(-1) == 1 else nv_dst.contiguous()
            nvs_s = (nv_src if nv_src.stride(-1) == 1 else nv_src.contiguous()) if has_nvs else nvd_s
            dg = torch.empty((E, D), device=eg.device, dtype=eg.dtype)
            dv = torch.empty((E, D), device=eg.device, dtype=eg.dtype)
            BLOCK_D = min(triton.next_power_of_2(D), 256)
            _edge_node_swiglu_bwd1_edge_kernel[(E, triton.cdiv(D, BLOCK_D))](
                dy_s, dy_s.stride(0), eg_s, eg_s.stride(0), ev_s, ev_s.stride(0),
                ngs_s, ngs_s.stride(0), ngd_s, ngd_s.stride(0), nvs_s, nvs_s.stride(0), nvd_s, nvd_s.stride(0),
                graph.src, graph.dst, dg, dv,
                D=D, HAS_NVS=has_nvs, BLOCK_D=BLOCK_D,
            )
        else:
            g = eg + ng_src.index_select(0, graph.src) + ng_dst.index_select(0, graph.dst)
            v = ev + (nv_src.index_select(0, graph.src) if has_nvs else 0.0) + nv_dst.index_select(0, graph.dst)
            sig = torch.sigmoid(g)
            dg = dy * v * (sig * (1.0 + g * (1.0 - sig)))
            dv = dy * (g * sig)

        d_ngs = triton_csr_seg_sum(dg, graph.src, graph.src_ptr, None, M)
        d_ngd = triton_csr_seg_sum(dg, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        d_nvs = triton_csr_seg_sum(dv, graph.src, graph.src_ptr, None, M) if has_nvs else None
        d_nvd = triton_csr_seg_sum(dv, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        return dg, dv, d_ngs, d_ngd, d_nvs, d_nvd

    @staticmethod
    def backward(ctx, d_deg, d_dev, d_dngs, d_dngd, d_dnvs, d_dnvd):
        has_nvs = ctx.has_nvs
        graph = ctx.graph
        if has_nvs:
            dy, eg, ev, ng_src, ng_dst, nv_src, nv_dst = ctx.saved_tensors
        else:
            dy, eg, ev, ng_src, ng_dst, nv_dst = ctx.saved_tensors
            nv_src = None

        E, D = eg.shape
        M = graph.M
        z_e = lambda t, ref: torch.zeros_like(ref) if t is None else t
        d_deg = z_e(d_deg, eg); d_dev = z_e(d_dev, ev)
        d_dngs = z_e(d_dngs, ng_src); d_dngd = z_e(d_dngd, ng_dst); d_dnvd = z_e(d_dnvd, nv_dst)
        if has_nvs:
            d_dnvs = z_e(d_dnvs, nv_src)

        if _HAS_TRITON and eg.is_cuda and eg.dtype == torch.float32 and E > 0:
            dy_c, eg_c, ev_c = dy.contiguous(), eg.contiguous(), ev.contiguous()
            ngs_c, ngd_c, nvd_c = ng_src.contiguous(), ng_dst.contiguous(), nv_dst.contiguous()
            nvs_c = nv_src.contiguous() if has_nvs else nvd_c
            d_dnvs_c = d_dnvs.contiguous() if has_nvs else d_dnvd.contiguous()
            grad_dy = torch.empty_like(eg_c)
            grad_g = torch.empty_like(eg_c)
            grad_v = torch.empty_like(ev_c)
            BLOCK_D = min(triton.next_power_of_2(D), 256)
            _edge_node_swiglu_bwd2_edge_kernel[(E, triton.cdiv(D, BLOCK_D))](
                d_deg.contiguous(), d_dev.contiguous(),
                d_dngs.contiguous(), d_dngd.contiguous(), d_dnvs_c, d_dnvd.contiguous(),
                dy_c, eg_c, ev_c, ngs_c, ngd_c, nvs_c, nvd_c,
                graph.src, graph.dst, grad_dy, grad_g, grad_v,
                D=D, HAS_NVS=has_nvs, BLOCK_D=BLOCK_D,
            )
        else:
            g = eg + ng_src.index_select(0, graph.src) + ng_dst.index_select(0, graph.dst)
            v = ev + (nv_src.index_select(0, graph.src) if has_nvs else 0.0) + nv_dst.index_select(0, graph.dst)
            d_dg = d_deg + d_dngs.index_select(0, graph.src) + d_dngd.index_select(0, graph.dst)
            d_dv = d_dev + (d_dnvs.index_select(0, graph.src) if has_nvs else 0.0) + d_dnvd.index_select(0, graph.dst)
            sig = torch.sigmoid(g)
            oms = 1.0 - sig
            silu = g * sig
            dsilu = sig * (1.0 + g * oms)
            d2silu = sig * oms * (2.0 + g * (1.0 - 2.0 * sig))
            grad_dy = d_dv * silu + d_dg * v * dsilu
            grad_g = dy * (d_dg * v * d2silu + d_dv * dsilu)
            grad_v = dy * d_dg * dsilu

        grad_ngs = triton_csr_seg_sum(grad_g, graph.src, graph.src_ptr, None, M)
        grad_ngd = triton_csr_seg_sum(grad_g, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        grad_nvs = triton_csr_seg_sum(grad_v, graph.src, graph.src_ptr, None, M) if has_nvs else None
        grad_nvd = triton_csr_seg_sum(grad_v, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        return grad_dy, grad_g, grad_v, grad_ngs, grad_ngd, grad_nvs, grad_nvd, None


class _EdgeNodeSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, eg, ev, ng_src, ng_dst, nv_src, nv_dst, graph: SplatGraphCSR) -> torch.Tensor:
        has_nvs = nv_src is not None
        ctx.has_nvs = has_nvs
        ctx.graph = graph
        if has_nvs:
            ctx.save_for_backward(eg, ev, ng_src, ng_dst, nv_src, nv_dst)
        else:
            ctx.save_for_backward(eg, ev, ng_src, ng_dst, nv_dst)

        E, D = eg.shape
        if _HAS_TRITON and eg.is_cuda and eg.dtype == torch.float32 and E > 0:
            eg_s = eg if eg.stride(-1) == 1 else eg.contiguous()
            ev_s = ev if ev.stride(-1) == 1 else ev.contiguous()
            ngs_s = ng_src if ng_src.stride(-1) == 1 else ng_src.contiguous()
            ngd_s = ng_dst if ng_dst.stride(-1) == 1 else ng_dst.contiguous()
            nvd_s = nv_dst if nv_dst.stride(-1) == 1 else nv_dst.contiguous()
            nvs_s = (nv_src if nv_src.stride(-1) == 1 else nv_src.contiguous()) if has_nvs else nvd_s
            y = torch.empty((E, D), device=eg.device, dtype=eg.dtype)
            BLOCK_D = min(triton.next_power_of_2(D), 256)
            _edge_node_swiglu_fwd_kernel[(E, triton.cdiv(D, BLOCK_D))](
                eg_s, eg_s.stride(0), ev_s, ev_s.stride(0),
                ngs_s, ngs_s.stride(0), ngd_s, ngd_s.stride(0), nvs_s, nvs_s.stride(0), nvd_s, nvd_s.stride(0),
                graph.src, graph.dst, y,
                D=D, HAS_NVS=has_nvs, BLOCK_D=BLOCK_D,
            )
            return y
        g = eg + ng_src.index_select(0, graph.src) + ng_dst.index_select(0, graph.dst)
        v = ev + (nv_src.index_select(0, graph.src) if has_nvs else 0.0) + nv_dst.index_select(0, graph.dst)
        return F.silu(g) * v

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if ctx.has_nvs:
            eg, ev, ng_src, ng_dst, nv_src, nv_dst = ctx.saved_tensors
        else:
            eg, ev, ng_src, ng_dst, nv_dst = ctx.saved_tensors
            nv_src = None
        if not torch.is_grad_enabled():
            deg, dev, dngs, dngd, dnvs, dnvd = _EdgeNodeSwiGLUBackwardFunction.forward(
                _NOOP_CTX, dy, eg, ev, ng_src, ng_dst, nv_src, nv_dst, ctx.graph
            )
            return deg, dev, dngs, dngd, dnvs, dnvd, None
        deg, dev, dngs, dngd, dnvs, dnvd = _EdgeNodeSwiGLUBackwardFunction.apply(
            dy, eg, ev, ng_src, ng_dst, nv_src, nv_dst, ctx.graph
        )
        return deg, dev, dngs, dngd, dnvs, dnvd, None


def fused_edge_node_swiglu(eg, ev, ng_src, ng_dst, nv_src, nv_dst, graph: SplatGraphCSR) -> torch.Tensor:
    return _EdgeNodeSwiGLUFunction.apply(eg, ev, ng_src, ng_dst, nv_src, nv_dst, graph)


def _reduce_like(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dims = [i for i in range(x.ndim) if target.shape[i] == 1 and x.shape[i] > 1]
    return x.sum(dim=dims, keepdim=True) if dims else x


def _unsqueeze_dims(x: torch.Tensor, dims: tuple[int, ...], ndim: int) -> torch.Tensor:
    pos_dims = sorted(d if d >= 0 else ndim + d for d in dims)
    for d in pos_dims:
        x = x.unsqueeze(d)
    return x


class _FusedRMSNormBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, x: torch.Tensor, gamma: torch.Tensor, eps: float, linear_mix: float, need_dgam: bool = True):
        ctx.save_for_backward(dy, x, gamma)
        ctx.eps = eps
        ctx.linear_mix = linear_mix
        orig_shape = x.shape
        C = gamma.numel()
        N_rows = x.size(0)
        D = math.prod(orig_shape[1:])
        K = D // C
        if N_rows == 0:
            return torch.zeros_like(x), (torch.zeros_like(gamma) if need_dgam else None)

        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and D <= 1024:
            x_c = x.contiguous().view(N_rows, D)
            dy_c = dy.contiguous().view(N_rows, D)
            gam_c = gamma.contiguous()
            dx = torch.empty_like(x_c)
            dgam_part = torch.empty_like(x_c) if need_dgam else dx
            BLOCK_D = triton.next_power_of_2(D)
            _rms_norm_bwd1_kernel[(N_rows,)](
                dy_c, x_c, gam_c, dx, dgam_part,
                D=D, C=C, eps=eps, linear_mix=linear_mix, HAS_MIX=(linear_mix > 0.0), BLOCK_D=BLOCK_D,
                COMPUTE_DGAM=need_dgam,
            )
            if not need_dgam:
                return dx.view(orig_shape), None
            dgamma = dgam_part.view(N_rows, K, C).sum(dim=(0, 1)) if K > 1 else dgam_part.sum(dim=0)
            return dx.view(orig_shape), dgamma

        x_2d = x.reshape(N_rows, D)
        dy_2d = dy.reshape(N_rows, D)
        gam_rep = gamma.view(1, 1, C).expand(N_rows, K, C).reshape(N_rows, D)
        ms = torch.mean(x_2d * x_2d, dim=-1, keepdim=True)
        inv1 = torch.rsqrt(ms + eps)
        inv3 = inv1 * inv1 * inv1
        om = 1.0 - linear_mix
        s = om * inv1 + linear_mix if linear_mix > 0.0 else inv1
        c1 = -om * inv3 / D
        g = dy_2d * gam_rep
        p = torch.sum(x_2d * g, dim=-1, keepdim=True)
        dx = (s * g + (c1 * p) * x_2d).view(orig_shape)
        dgam_elem = ((x_2d * dy_2d) * s).view(N_rows, K, C)
        dgamma = dgam_elem.sum(dim=(0, 1))
        return dx, dgamma

    @staticmethod
    def backward(ctx, d_dx: torch.Tensor, d_dgamma: torch.Tensor):
        dy, x, gamma = ctx.saved_tensors
        eps = ctx.eps
        linear_mix = ctx.linear_mix
        orig_shape = x.shape
        C = gamma.numel()
        N_rows = x.size(0)
        D = math.prod(orig_shape[1:])
        K = D // C
        if N_rows == 0:
            return torch.zeros_like(dy), torch.zeros_like(x), torch.zeros_like(gamma), None, None

        u_in = torch.zeros_like(x) if d_dx is None else d_dx
        w_in = torch.zeros_like(gamma) if d_dgamma is None else d_dgamma

        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and D <= 1024:
            x_c = x.contiguous().view(N_rows, D)
            dy_c = dy.contiguous().view(N_rows, D)
            u_c = u_in.contiguous().view(N_rows, D)
            gam_c = gamma.contiguous()
            w_c = w_in.contiguous()
            ddy = torch.empty_like(x_c)
            dx2 = torch.empty_like(x_c)
            dgam2_part = torch.empty_like(x_c)
            BLOCK_D = triton.next_power_of_2(D)
            _rms_norm_bwd2_kernel[(N_rows,)](
                u_c, w_c, dy_c, x_c, gam_c, ddy, dx2, dgam2_part,
                D=D, C=C, eps=eps, linear_mix=linear_mix, HAS_MIX=(linear_mix > 0.0), BLOCK_D=BLOCK_D
            )
            dgam2 = dgam2_part.view(N_rows, K, C).sum(dim=(0, 1)) if K > 1 else dgam2_part.sum(dim=0)
            return ddy.view(orig_shape), dx2.view(orig_shape), dgam2, None, None

        x_2d = x.reshape(N_rows, D)
        dy_2d = dy.reshape(N_rows, D)
        u_2d = u_in.reshape(N_rows, D)
        gam_rep = gamma.view(1, 1, C).expand(N_rows, K, C).reshape(N_rows, D)
        w_rep = w_in.view(1, 1, C).expand(N_rows, K, C).reshape(N_rows, D)

        ms = torch.mean(x_2d * x_2d, dim=-1, keepdim=True)
        inv1 = torch.rsqrt(ms + eps)
        inv2 = inv1 * inv1
        inv3 = inv1 * inv2
        inv5 = inv3 * inv2
        om = 1.0 - linear_mix
        s = om * inv1 + linear_mix if linear_mix > 0.0 else inv1
        c1 = -om * inv3 / D
        c2 = (3.0 * om * inv5) / (D * D)

        g = dy_2d * gam_rep
        h = dy_2d * w_rep
        p = torch.sum(x_2d * g, dim=-1, keepdim=True)
        q = torch.sum(x_2d * u_2d, dim=-1, keepdim=True)
        r = torch.sum(g * u_2d, dim=-1, keepdim=True)
        k = torch.sum(x_2d * h, dim=-1, keepdim=True)

        su_q = s * u_2d + (c1 * q) * x_2d
        ddy = (gam_rep * su_q + (w_rep * x_2d) * s).view(orig_shape)
        dgam2 = (dy_2d * su_q).view(N_rows, K, C).sum(dim=(0, 1))
        dx2 = (c1 * (q * g + (r + k) * x_2d + p * u_2d) + (c2 * p * q) * x_2d + s * h).view(orig_shape)
        return ddy, dx2, dgam2, None, None


class _FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, eps: float, linear_mix: float) -> torch.Tensor:
        ctx.save_for_backward(x, gamma)
        ctx.eps = eps
        ctx.linear_mix = linear_mix
        orig_shape = x.shape
        N_rows = x.size(0)
        if N_rows == 0:
            return x.clone()
        D = math.prod(orig_shape[1:])
        C = gamma.numel()
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and D <= 1024:
            x_c = x.contiguous().view(N_rows, D)
            y_c = torch.empty_like(x_c)
            BLOCK_D = triton.next_power_of_2(D)
            _rms_norm_fwd_kernel[(N_rows,)](
                x_c, gamma.contiguous(), y_c,
                D=D, C=C, eps=eps, linear_mix=linear_mix, HAS_MIX=(linear_mix > 0.0), BLOCK_D=BLOCK_D
            )
            return y_c.view(orig_shape)

        K = D // C
        x_2d = x.reshape(N_rows, D)
        ms = torch.mean(x_2d * x_2d, dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(ms + eps)
        scale = (1.0 - linear_mix) * inv_rms + linear_mix if linear_mix > 0.0 else inv_rms
        y = (x_2d * scale).view(N_rows, K, C) * gamma.view(1, 1, C)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, gamma = ctx.saved_tensors
        if not torch.is_grad_enabled():
            dx, dgamma = _FusedRMSNormBackwardFunction.forward(
                _NOOP_CTX, dy, x, gamma, ctx.eps, ctx.linear_mix, ctx.needs_input_grad[1]
            )
            return dx, dgamma, None, None
        dx, dgamma = _FusedRMSNormBackwardFunction.apply(dy, x, gamma, ctx.eps, ctx.linear_mix)
        return dx, dgamma, None, None


def fused_o3_rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float, linear_mix: float) -> torch.Tensor:
    return _FusedRMSNormFunction.apply(x, gamma, float(eps), float(linear_mix))

def _can_mid_collapse(t: torch.Tensor) -> bool:
    ma = t.shape[1:-1]
    if len(ma) <= 1 or all(s == 1 for s in ma):
        return True
    for d in range(1, t.ndim - 2):
        if t.stride(d) != t.size(d + 1) * t.stride(d + 1):
            return False
    return True


def _can_3d(a: torch.Tensor, b: torch.Tensor, C: int) -> bool:
    if a.ndim != b.ndim or a.ndim < 2 or b.shape[-1] != C or a.shape[-1] not in (1, C):
        return False
    ma = a.shape[1:-1]
    mb = b.shape[1:-1]
    if not (ma == mb or all(s == 1 for s in ma) or all(s == 1 for s in mb)):
        return False
    return _can_mid_collapse(a) and _can_mid_collapse(b)


def _as_3d_view(t: torch.Tensor, K: int, C_expected: int) -> tuple[torch.Tensor, int, int, int, bool]:
    """Views (N, *mid, C_or_1) as 3D (N, K_or_1, C_or_1) without copying when spatial dims are contiguous."""
    N = t.size(0)
    Ca = t.shape[-1]
    mid = t.shape[1:-1]
    K_t = 1
    for s in mid:
        K_t *= s
    if len(mid) == 1:
        t3 = t
    elif K_t == 1:
        t3 = torch.as_strided(t, (N, 1, Ca), (t.stride(0), 0, t.stride(-1)))
    else:
        t3 = torch.as_strided(t, (N, K_t, Ca), (t.stride(0), t.stride(-2), t.stride(-1)))
    s0, s1, s2 = t3.stride(0), (0 if K_t == 1 and K > 1 else t3.stride(1)), (0 if Ca == 1 and C_expected > 1 else t3.stride(2))
    return t3, s0, s1, s2, (Ca == 1 and C_expected > 1)


class _FastCSRMulScatterBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, graph: SplatGraphCSR):
        ctx.save_for_backward(grad_out, a, b)
        ctx.graph = graph
        E = b.size(0)
        C = max(a.shape[-1], b.shape[-1])
        K = math.prod(grad_out.shape[1:-1])
        if _HAS_TRITON and grad_out.is_cuda and grad_out.dtype == torch.float32 and E > 0 and C <= 128 and _can_3d(a, b, C) and (grad_out.ndim <= 3 or grad_out.is_contiguous()):
            g3, sg0, sg1, sg2, _ = _as_3d_view(grad_out, K, C)
            a3, sa0, sa1, sa2, ca_one = _as_3d_view(a, K, C)
            b3, sb0, sb1, sb2, _ = _as_3d_view(b, K, C)
            kb_one = (b3.size(1) == 1 and K > 1)
            da = torch.empty(a.shape, device=a.device, dtype=a.dtype)
            db = torch.empty(b.shape, device=b.device, dtype=b.dtype)
            BLOCK_C = triton.next_power_of_2(C)
            _strided_mul_scatter_edge_bwd_kernel[(E,)](
                g3, sg0, sg1, sg2,
                a3, sa0, sa1, sa2,
                b3, sb0, sb1, sb2,
                graph.src, da, db,
                K=K, C=C, CA_ONE=ca_one, KB_ONE=kb_one, BLOCK_C=BLOCK_C,
            )
            return da, db

        g_e = grad_out.index_select(0, graph.src)
        return _reduce_like(g_e * b, a), _reduce_like(g_e * a, b)

    @staticmethod
    def backward(ctx, d_da: torch.Tensor, d_db: torch.Tensor):
        grad_out, a, b = ctx.saved_tensors
        graph = ctx.graph
        E = b.size(0)
        M = graph.M
        C = max(a.shape[-1], b.shape[-1])
        K = math.prod(grad_out.shape[1:-1])
        if (
            _HAS_TRITON
            and grad_out.is_cuda
            and grad_out.dtype == torch.float32
            and E > 0
            and M > 0
            and C <= 128
            and _can_3d(a, b, C)
            and _can_3d(d_da, d_db, C)
            and (grad_out.ndim <= 3 or grad_out.is_contiguous())
        ):
            g3, sg0, sg1, sg2, _ = _as_3d_view(grad_out, K, C)
            a3, sa0, sa1, sa2, ca_one = _as_3d_view(a, K, C)
            b3, sb0, sb1, sb2, _ = _as_3d_view(b, K, C)
            dda3, sda0, sda1, sda2, _ = _as_3d_view(d_da, K, C)
            ddb3, sdb0, sdb1, sdb2, _ = _as_3d_view(d_db, K, C)
            kb_one = (b3.size(1) == 1 and K > 1)

            d_grad_out = torch.empty(grad_out.shape, device=grad_out.device, dtype=grad_out.dtype)
            BLOCK_C = triton.next_power_of_2(C)
            _strided_csr_addcmul_scatter_kernel[(M, K * triton.cdiv(C, BLOCK_C))](
                dda3, sda0, sda1, sda2,
                b3, sb0, sb1, sb2,
                a3, sa0, sa1, sa2,
                ddb3, sdb0, sdb1, sdb2,
                graph.src_ptr, graph.src_ptr, d_grad_out,
                K=K, C=C, A_IS_NODE=False, BLOCK_C=BLOCK_C,
            )
            d_a = torch.empty(a.shape, device=a.device, dtype=a.dtype)
            d_b = torch.empty(b.shape, device=b.device, dtype=b.dtype)
            _strided_mul_scatter_edge_bwd_kernel[(E,)](
                g3, sg0, sg1, sg2,
                dda3, sda0, sda1, sda2,
                ddb3, sdb0, sdb1, sdb2,
                graph.src, d_a, d_b,
                K=K, C=C, CA_ONE=ca_one, KB_ONE=kb_one, BLOCK_C=BLOCK_C,
            )
            return d_grad_out, d_a, d_b, None

        tmp = d_da * b
        tmp.addcmul_(d_db, a)
        d_grad_out = triton_csr_seg_sum(tmp, graph.src, graph.src_ptr, None, M)
        g_e = grad_out.index_select(0, graph.src)
        return d_grad_out, _reduce_like(g_e * d_db, a), _reduce_like(g_e * d_da, b), None


class _FastCSRMulScatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.graph = graph
        E = b.size(0)
        M = graph.M
        C = max(a.shape[-1], b.shape[-1])
        mid = a.shape[1:-1] if math.prod(a.shape[1:-1]) >= math.prod(b.shape[1:-1]) else b.shape[1:-1]
        K = 1
        for s in mid:
            K *= s
        if _HAS_TRITON and a.is_cuda and a.dtype == torch.float32 and E > 0 and M > 0 and _can_3d(a, b, C):
            a3, sa0, sa1, sa2, _ = _as_3d_view(a, K, C)
            b3, sb0, sb1, sb2, _ = _as_3d_view(b, K, C)
            out = torch.empty((M, *mid, C), device=a.device, dtype=a.dtype)
            BLOCK_C = min(triton.next_power_of_2(C), 128)
            _strided_csr_mul_scatter_fwd_kernel[(M, K * triton.cdiv(C, BLOCK_C))](
                a3, sa0, sa1, sa2,
                b3, sb0, sb1, sb2,
                graph.src_ptr, graph.src_ptr, out,
                K=K, C=C, A_IS_NODE=False, BLOCK_C=BLOCK_C,
            )
            return out
        return triton_csr_seg_sum(a * b, graph.src, graph.src_ptr, None, M)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        if not torch.is_grad_enabled():
            da, db = _FastCSRMulScatterBwd.forward(_NOOP_CTX, grad_out, a, b, ctx.graph)
            return da, db, None
        da, db = _FastCSRMulScatterBwd.apply(grad_out, a, b, ctx.graph)
        return da, db, None


def fast_csr_mul_index_add(a: torch.Tensor, b: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _FastCSRMulScatter.apply(a, b, graph)


class _FastCSRNodeMulScatterBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, a_node: torch.Tensor, b_edge: torch.Tensor, graph: SplatGraphCSR):
        ctx.save_for_backward(grad_out, a_node, b_edge)
        ctx.graph = graph
        E = b_edge.size(0)
        M = graph.M
        C = max(a_node.shape[-1], b_edge.shape[-1])
        K = math.prod(grad_out.shape[1:-1])
        if (
            _HAS_TRITON
            and grad_out.is_cuda
            and grad_out.dtype == torch.float32
            and E > 0
            and M > 0
            and C <= 128
            and _can_3d(a_node, b_edge, C)
            and (grad_out.ndim <= 3 or grad_out.is_contiguous())
        ):
            g3, sg0, sg1, sg2, _ = _as_3d_view(grad_out, K, C)
            a3, sa0, sa1, sa2, ca_one = _as_3d_view(a_node, K, C)
            b3, sb0, sb1, sb2, _ = _as_3d_view(b_edge, K, C)
            kb_one = (b3.size(1) == 1 and K > 1)
            da = torch.empty(a_node.shape, device=a_node.device, dtype=a_node.dtype)
            db = torch.empty(b_edge.shape, device=b_edge.device, dtype=b_edge.dtype)
            BLOCK_C = triton.next_power_of_2(C)
            _strided_node_mul_scatter_bwd_da_kernel[(M, K)](
                g3, sg0, sg1, sg2,
                b3, sb0, sb1, sb2,
                graph.src, graph.dst_ptr, graph.dst_perm, da,
                K=K, C=C, CA_ONE=ca_one, BLOCK_C=BLOCK_C,
            )
            _strided_node_mul_scatter_bwd_db_kernel[(E,)](
                g3, sg0, sg1, sg2,
                a3, sa0, sa1, sa2,
                graph.src, graph.dst, db,
                K=K, C=C, KB_ONE=kb_one, BLOCK_C=BLOCK_C,
            )
            return da, db

        g_e = grad_out.index_select(0, graph.src)
        da_e = _reduce_like(g_e * b_edge, a_node)
        da = triton_csr_seg_sum(da_e, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        db = _reduce_like(g_e * a_node.index_select(0, graph.dst), b_edge)
        return da, db

    @staticmethod
    def backward(ctx, d_da: torch.Tensor, d_db: torch.Tensor):
        grad_out, a_node, b_edge = ctx.saved_tensors
        graph = ctx.graph
        E = b_edge.size(0)
        M = graph.M
        C = max(a_node.shape[-1], b_edge.shape[-1])
        K = math.prod(grad_out.shape[1:-1])
        if (
            _HAS_TRITON
            and grad_out.is_cuda
            and grad_out.dtype == torch.float32
            and E > 0
            and M > 0
            and C <= 128
            and _can_3d(a_node, b_edge, C)
            and (grad_out.ndim <= 3 or grad_out.is_contiguous())
        ):
            g3, sg0, sg1, sg2, _ = _as_3d_view(grad_out, K, C)
            a3, sa0, sa1, sa2, ca_one = _as_3d_view(a_node, K, C)
            b3, sb0, sb1, sb2, _ = _as_3d_view(b_edge, K, C)
            dda3, sda0, sda1, sda2, _ = _as_3d_view(d_da, K, C)
            ddb3, sdb0, sdb1, sdb2, _ = _as_3d_view(d_db, K, C)
            kb_one = (b3.size(1) == 1 and K > 1)
            BLOCK_C = triton.next_power_of_2(C)

            d_grad_out = torch.empty(grad_out.shape, device=grad_out.device, dtype=grad_out.dtype)
            _strided_csr_addcmul_scatter_kernel[(M, K * triton.cdiv(C, BLOCK_C))](
                dda3, sda0, sda1, sda2,
                b3, sb0, sb1, sb2,
                a3, sa0, sa1, sa2,
                ddb3, sdb0, sdb1, sdb2,
                graph.src_ptr, graph.dst, d_grad_out,
                K=K, C=C, A_IS_NODE=True, BLOCK_C=BLOCK_C,
            )
            d_a = torch.empty(a_node.shape, device=a_node.device, dtype=a_node.dtype)
            d_b = torch.empty(b_edge.shape, device=b_edge.device, dtype=b_edge.dtype)
            _strided_node_mul_scatter_bwd_da_kernel[(M, K)](
                g3, sg0, sg1, sg2,
                ddb3, sdb0, sdb1, sdb2,
                graph.src, graph.dst_ptr, graph.dst_perm, d_a,
                K=K, C=C, CA_ONE=ca_one, BLOCK_C=BLOCK_C,
            )
            _strided_node_mul_scatter_bwd_db_kernel[(E,)](
                g3, sg0, sg1, sg2,
                dda3, sda0, sda1, sda2,
                graph.src, graph.dst, d_b,
                K=K, C=C, KB_ONE=kb_one, BLOCK_C=BLOCK_C,
            )
            return d_grad_out, d_a, d_b, None

        tmp = d_da.index_select(0, graph.dst) * b_edge
        tmp.addcmul_(a_node.index_select(0, graph.dst), d_db)
        d_grad_out = triton_csr_seg_sum(tmp, graph.src, graph.src_ptr, None, M)
        g_e = grad_out.index_select(0, graph.src)
        d_a = triton_csr_seg_sum(_reduce_like(g_e * d_db, a_node), graph.dst, graph.dst_ptr, graph.dst_perm, M)
        d_b = _reduce_like(g_e * d_da.index_select(0, graph.dst), b_edge)
        return d_grad_out, d_a, d_b, None


class _FastCSRNodeMulScatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_node: torch.Tensor, b_edge: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
        ctx.save_for_backward(a_node, b_edge)
        ctx.graph = graph
        E = b_edge.size(0)
        M = graph.M
        C = max(a_node.shape[-1], b_edge.shape[-1])
        mid = a_node.shape[1:-1] if math.prod(a_node.shape[1:-1]) >= math.prod(b_edge.shape[1:-1]) else b_edge.shape[1:-1]
        K = 1
        for s in mid:
            K *= s
        if _HAS_TRITON and _HAS_TRITON and a_node.is_cuda and a_node.dtype == torch.float32 and E > 0 and M > 0 and _can_3d(a_node, b_edge, C):
            a3, sa0, sa1, sa2, _ = _as_3d_view(a_node, K, C)
            b3, sb0, sb1, sb2, _ = _as_3d_view(b_edge, K, C)
            out = torch.empty((M, *mid, C), device=a_node.device, dtype=a_node.dtype)
            BLOCK_C = min(triton.next_power_of_2(C), 128)
            _strided_csr_mul_scatter_fwd_kernel[(M, K * triton.cdiv(C, BLOCK_C))](
                a3, sa0, sa1, sa2,
                b3, sb0, sb1, sb2,
                graph.src_ptr, graph.dst, out,
                K=K, C=C, A_IS_NODE=True, BLOCK_C=BLOCK_C,
            )
            return out
        return triton_csr_seg_sum(a_node.index_select(0, graph.dst) * b_edge, graph.src, graph.src_ptr, None, M)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_node, b_edge = ctx.saved_tensors
        if not torch.is_grad_enabled():
            da, db = _FastCSRNodeMulScatterBwd.forward(_NOOP_CTX, grad_out, a_node, b_edge, ctx.graph)
            return da, db, None
        da, db = _FastCSRNodeMulScatterBwd.apply(grad_out, a_node, b_edge, ctx.graph)
        return da, db, None


def fast_csr_node_mul_index_add(a_node: torch.Tensor, b_edge: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _FastCSRNodeMulScatter.apply(a_node, b_edge, graph)

class _CSROuter3x3Bwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, graph: SplatGraphCSR, a_is_node: bool):
        ctx.save_for_backward(grad_out, a, b)
        ctx.graph = graph
        ctx.a_is_node = a_is_node
        E = b.size(0)
        M = graph.M
        C = b.shape[-1]
        if _HAS_TRITON and _HAS_TRITON and grad_out.is_cuda and grad_out.dtype == torch.float32 and E > 0 and M > 0 and C <= 128 and grad_out.is_contiguous():
            g9 = grad_out.view(M, 9, C)
            BLOCK_C = triton.next_power_of_2(C)
            db = torch.empty((E, 3, C), device=b.device, dtype=b.dtype)
            if a_is_node:
                da = torch.empty((M, 3, C), device=a.device, dtype=a.dtype)
                _csr_outer3x3_bwd_edge_kernel[(E,)](
                    g9, g9.stride(0), g9.stride(1), g9.stride(2),
                    a, a.stride(0), a.stride(1), a.stride(2),
                    b, b.stride(0), b.stride(1), b.stride(2),
                    graph.src, graph.dst, db, db,
                    C=C, A_IS_NODE=True, WRITE_DA_EDGE=False, BLOCK_C=BLOCK_C,
                )
                _csr_outer3x3_bwd_danode_kernel[(M,)](
                    g9, g9.stride(0), g9.stride(1), g9.stride(2),
                    b, b.stride(0), b.stride(1), b.stride(2),
                    graph.src, graph.dst_ptr, graph.dst_perm, da,
                    C=C, BLOCK_C=BLOCK_C,
                )
            else:
                da = torch.empty((E, 3, C), device=a.device, dtype=a.dtype)
                _csr_outer3x3_bwd_edge_kernel[(E,)](
                    g9, g9.stride(0), g9.stride(1), g9.stride(2),
                    a, a.stride(0), a.stride(1), a.stride(2),
                    b, b.stride(0), b.stride(1), b.stride(2),
                    graph.src, graph.src, da, db,
                    C=C, A_IS_NODE=False, WRITE_DA_EDGE=True, BLOCK_C=BLOCK_C,
                )
            return da, db

        g_e = grad_out.index_select(0, graph.src)
        a_e = a.index_select(0, graph.dst) if a_is_node else a
        da_e = torch.sum(g_e * b.unsqueeze(-3), dim=-2)
        db = torch.sum(g_e * a_e.unsqueeze(-2), dim=-3)
        da = triton_csr_seg_sum(da_e, graph.dst, graph.dst_ptr, graph.dst_perm, M) if a_is_node else da_e
        return da, db

    @staticmethod
    def backward(ctx, d_da: torch.Tensor, d_db: torch.Tensor):
        grad_out, a, b = ctx.saved_tensors
        graph = ctx.graph
        a_is_node = ctx.a_is_node
        E = b.size(0)
        M = graph.M
        C = b.shape[-1]
        if _HAS_TRITON and _HAS_TRITON and grad_out.is_cuda and grad_out.dtype == torch.float32 and E > 0 and M > 0 and C <= 128 and grad_out.is_contiguous():
            g9 = grad_out.view(M, 9, C)
            BLOCK_C = triton.next_power_of_2(C)
            # d_grad_out = outer(d_da, b) + outer(a, d_db)
            d_g1 = torch.empty((M, 9, C), device=a.device, dtype=a.dtype)
            d_g2 = torch.empty((M, 9, C), device=a.device, dtype=a.dtype)
            _csr_outer3x3_fwd_kernel[(M, 1)](
                d_da, d_da.stride(0), d_da.stride(1), d_da.stride(2),
                b, b.stride(0), b.stride(1), b.stride(2),
                graph.src_ptr, (graph.dst if a_is_node else graph.src_ptr), d_g1,
                C=C, A_IS_NODE=a_is_node, BLOCK_C=BLOCK_C,
            )
            _csr_outer3x3_fwd_kernel[(M, 1)](
                a, a.stride(0), a.stride(1), a.stride(2),
                d_db, d_db.stride(0), d_db.stride(1), d_db.stride(2),
                graph.src_ptr, (graph.dst if a_is_node else graph.src_ptr), d_g2,
                C=C, A_IS_NODE=a_is_node, BLOCK_C=BLOCK_C,
            )
            d_grad_out = (d_g1 + d_g2).view(M, 3, 3, C)
            d_b = torch.empty((E, 3, C), device=b.device, dtype=b.dtype)
            if a_is_node:
                d_a = torch.empty((M, 3, C), device=a.device, dtype=a.dtype)
                _csr_outer3x3_bwd_edge_kernel[(E,)](
                    g9, g9.stride(0), g9.stride(1), g9.stride(2),
                    d_da, d_da.stride(0), d_da.stride(1), d_da.stride(2),
                    d_db, d_db.stride(0), d_db.stride(1), d_db.stride(2),
                    graph.src, graph.dst, d_b, d_b,
                    C=C, A_IS_NODE=True, WRITE_DA_EDGE=False, BLOCK_C=BLOCK_C,
                )
                _csr_outer3x3_bwd_danode_kernel[(M,)](
                    g9, g9.stride(0), g9.stride(1), g9.stride(2),
                    d_db, d_db.stride(0), d_db.stride(1), d_db.stride(2),
                    graph.src, graph.dst_ptr, graph.dst_perm, d_a,
                    C=C, BLOCK_C=BLOCK_C,
                )
            else:
                d_a = torch.empty((E, 3, C), device=a.device, dtype=a.dtype)
                _csr_outer3x3_bwd_edge_kernel[(E,)](
                    g9, g9.stride(0), g9.stride(1), g9.stride(2),
                    d_da, d_da.stride(0), d_da.stride(1), d_da.stride(2),
                    d_db, d_db.stride(0), d_db.stride(1), d_db.stride(2),
                    graph.src, graph.src, d_a, d_b,
                    C=C, A_IS_NODE=False, WRITE_DA_EDGE=True, BLOCK_C=BLOCK_C,
                )
            return d_grad_out, d_a, d_b, None, None

        a_e = a.index_select(0, graph.dst) if a_is_node else a
        dda_e = d_da.index_select(0, graph.dst) if a_is_node else d_da
        tmp = dda_e.unsqueeze(-2) * b.unsqueeze(-3) + a_e.unsqueeze(-2) * d_db.unsqueeze(-3)
        d_grad_out = triton_csr_seg_sum(tmp, graph.src, graph.src_ptr, None, M)
        g_e = grad_out.index_select(0, graph.src)
        d_a_e = torch.sum(g_e * d_db.unsqueeze(-3), dim=-2)
        d_b = torch.sum(g_e * dda_e.unsqueeze(-2), dim=-3)
        d_a = triton_csr_seg_sum(d_a_e, graph.dst, graph.dst_ptr, graph.dst_perm, M) if a_is_node else d_a_e
        return d_grad_out, d_a, d_b, None, None


class _CSROuter3x3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, graph: SplatGraphCSR, a_is_node: bool) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.graph = graph
        ctx.a_is_node = a_is_node
        E = b.size(0)
        M = graph.M
        C = b.shape[-1]
        if _HAS_TRITON and a.is_cuda and a.dtype == torch.float32 and E > 0 and M > 0 and C <= 128:
            out = torch.empty((M, 9, C), device=a.device, dtype=a.dtype)
            BLOCK_C = triton.next_power_of_2(C)
            _csr_outer3x3_fwd_kernel[(M, 1)](
                a, a.stride(0), a.stride(1), a.stride(2),
                b, b.stride(0), b.stride(1), b.stride(2),
                graph.src_ptr, (graph.dst if a_is_node else graph.src_ptr), out,
                C=C, A_IS_NODE=a_is_node, BLOCK_C=BLOCK_C,
            )
            return out.view(M, 3, 3, C)
        a_e = a.index_select(0, graph.dst) if a_is_node else a
        return triton_csr_seg_sum(a_e.unsqueeze(-2) * b.unsqueeze(-3), graph.src, graph.src_ptr, None, M)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b = ctx.saved_tensors
        if not torch.is_grad_enabled():
            da, db = _CSROuter3x3Bwd.forward(_NOOP_CTX, grad_out.contiguous(), a, b, ctx.graph, ctx.a_is_node)
            return da, db, None, None
        da, db = _CSROuter3x3Bwd.apply(grad_out.contiguous(), a, b, ctx.graph, ctx.a_is_node)
        return da, db, None, None


def fused_csr_outer3x3(a: torch.Tensor, b: torch.Tensor, graph: SplatGraphCSR, a_is_node: bool) -> torch.Tensor:
    return _CSROuter3x3.apply(a, b, graph, a_is_node)

def _launch_edge_dot_bwd_node(
    g2: torch.Tensor,
    other3: torch.Tensor,
    so2: int,
    row_ptr: torch.Tensor,
    perm_ptr: torch.Tensor,
    other_idx_ptr: torch.Tensor,
    dn3: torch.Tensor,
    M: int,
    K: int,
    C: int,
    use_perm: bool,
    other_is_node: bool,
) -> None:
    BLOCK_C = min(triton.next_power_of_2(C), 128)
    ncb = triton.cdiv(C, BLOCK_C)
    if K == 3:
        _edge_dot_bwd_node_k3_kernel[(M, ncb)](
            g2, g2.stride(0), g2.stride(1),
            other3, other3.stride(0), other3.stride(1), so2,
            row_ptr, perm_ptr, other_idx_ptr,
            dn3, dn3.stride(0), dn3.stride(1), dn3.stride(2),
            C=C, USE_PERM=use_perm, OTHER_IS_NODE=other_is_node, BLOCK_C=BLOCK_C,
        )
    elif K == 9:
        _edge_dot_bwd_node_k9_kernel[(M, ncb)](
            g2, g2.stride(0), g2.stride(1),
            other3, other3.stride(0), other3.stride(1), so2,
            row_ptr, perm_ptr, other_idx_ptr,
            dn3, dn3.stride(0), dn3.stride(1), dn3.stride(2),
            C=C, USE_PERM=use_perm, OTHER_IS_NODE=other_is_node, BLOCK_C=BLOCK_C,
        )
    else:
        _strided_edge_dot_bwd_node_kernel[(M, K)](
            g2, g2.stride(0), g2.stride(1),
            other3, other3.stride(0), other3.stride(1), so2,
            row_ptr, perm_ptr, other_idx_ptr,
            dn3, dn3.stride(0), dn3.stride(1), dn3.stride(2),
            K=K, C=C, USE_PERM=use_perm, OTHER_IS_NODE=other_is_node, BLOCK_C=triton.next_power_of_2(C),
        )


class _R3CSREdgeSumMulBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, a_node: torch.Tensor, b_node: torch.Tensor, graph: SplatGraphCSR, dims: tuple[int, ...]):
        ctx.save_for_backward(grad_out, a_node, b_node)
        ctx.graph = graph
        ctx.dims = dims
        E = graph.src.numel()
        M = graph.M
        pos_dims = tuple(sorted(d if d >= 0 else a_node.ndim + d for d in dims))
        if _HAS_TRITON and _HAS_TRITON and a_node.is_cuda and a_node.dtype == torch.float32 and E > 0 and M > 0 and a_node.shape == b_node.shape:
            # Fast Coalesced Multi-Head Path: (M, H, D) summed over D (dim=2)
            if a_node.ndim == 3 and pos_dims == (2,) and a_node.size(1) <= 16 and a_node.size(2) <= 256:
                H, D = a_node.size(1), a_node.size(2)
                g2 = grad_out.reshape(E, H)
                da = torch.empty_like(a_node)
                db = torch.empty_like(b_node)
                BLOCK_D = triton.next_power_of_2(D)
                _mh_edge_dot_bwd_node_kernel[(M, H)](
                    g2, g2.stride(0), g2.stride(1),
                    b_node, b_node.stride(0), b_node.stride(1), b_node.stride(2),
                    graph.src_ptr, graph.src_ptr, graph.dst,
                    da, da.stride(0), da.stride(1), da.stride(2),
                    H=H, D=D, USE_PERM=False, BLOCK_D=BLOCK_D,
                )
                _mh_edge_dot_bwd_node_kernel[(M, H)](
                    g2, g2.stride(0), g2.stride(1),
                    a_node, a_node.stride(0), a_node.stride(1), a_node.stride(2),
                    graph.dst_ptr, graph.dst_perm, graph.src,
                    db, db.stride(0), db.stride(1), db.stride(2),
                    H=H, D=D, USE_PERM=True, BLOCK_D=BLOCK_D,
                )
                return da, db

            if pos_dims == tuple(range(1, a_node.ndim - 1)) and a_node.shape[-1] <= 128:
                C = a_node.shape[-1]
                K = math.prod(a_node.shape[1:-1])
                av = a_node.reshape(M, K, C)
                bv = b_node.reshape(M, K, C)
                g2 = grad_out.reshape(E, C)
                da = torch.empty_like(a_node)
                db = torch.empty_like(b_node)
                _launch_edge_dot_bwd_node(
                    g2, bv, bv.stride(2), graph.src_ptr, graph.src_ptr, graph.dst, da.reshape(M, K, C),
                    M, K, C, False, True,
                )
                _launch_edge_dot_bwd_node(
                    g2, av, av.stride(2), graph.dst_ptr, graph.dst_perm, graph.src, db.reshape(M, K, C),
                    M, K, C, True, True,
                )
                return da, db

        g = _unsqueeze_dims(grad_out, dims, a_node.ndim)
        da = triton_csr_seg_sum(_reduce_like(g * b_node.index_select(0, graph.dst), a_node), graph.src, graph.src_ptr, None, M)
        db = triton_csr_seg_sum(_reduce_like(g * a_node.index_select(0, graph.src), b_node), graph.dst, graph.dst_ptr, graph.dst_perm, M)
        return da, db

    @staticmethod
    def backward(ctx, d_da: torch.Tensor, d_db: torch.Tensor):
        grad_out, a_node, b_node = ctx.saved_tensors
        graph = ctx.graph
        dims = ctx.dims
        E = graph.src.numel()
        M = graph.M
        pos_dims = tuple(sorted(d if d >= 0 else a_node.ndim + d for d in dims))
        if _HAS_TRITON and _HAS_TRITON and a_node.is_cuda and a_node.dtype == torch.float32 and E > 0 and M > 0 and a_node.shape == b_node.shape:
            if a_node.ndim == 3 and pos_dims == (2,) and a_node.size(1) <= 16 and a_node.size(2) <= 256:
                H, D = a_node.size(1), a_node.size(2)
                g2 = grad_out.reshape(E, H)
                BLOCK_D = triton.next_power_of_2(D)
                d_grad_out = torch.empty((E, H), device=a_node.device, dtype=a_node.dtype)
                _mh_edge_dot_bwd2_dgrad_kernel[(E,)](
                    d_da, d_da.stride(0), d_da.stride(1), d_da.stride(2),
                    b_node, b_node.stride(0), b_node.stride(1), b_node.stride(2),
                    a_node, a_node.stride(0), a_node.stride(1), a_node.stride(2),
                    d_db, d_db.stride(0), d_db.stride(1), d_db.stride(2),
                    graph.src, graph.dst, d_grad_out,
                    H=H, D=D, BLOCK_D=BLOCK_D,
                )
                d_a = torch.empty_like(a_node)
                d_b = torch.empty_like(b_node)
                _mh_edge_dot_bwd_node_kernel[(M, H)](
                    g2, g2.stride(0), g2.stride(1),
                    d_db, d_db.stride(0), d_db.stride(1), d_db.stride(2),
                    graph.src_ptr, graph.src_ptr, graph.dst,
                    d_a, d_a.stride(0), d_a.stride(1), d_a.stride(2),
                    H=H, D=D, USE_PERM=False, BLOCK_D=BLOCK_D,
                )
                _mh_edge_dot_bwd_node_kernel[(M, H)](
                    g2, g2.stride(0), g2.stride(1),
                    d_da, d_da.stride(0), d_da.stride(1), d_da.stride(2),
                    graph.dst_ptr, graph.dst_perm, graph.src,
                    d_b, d_b.stride(0), d_b.stride(1), d_b.stride(2),
                    H=H, D=D, USE_PERM=True, BLOCK_D=BLOCK_D,
                )
                return d_grad_out.view(grad_out.shape), d_a, d_b, None, None

            if pos_dims == tuple(range(1, a_node.ndim - 1)) and a_node.shape[-1] <= 128:
                C = a_node.shape[-1]
                K = math.prod(a_node.shape[1:-1])
                av = a_node.reshape(M, K, C)
                bv = b_node.reshape(M, K, C)
                ddav = d_da.reshape(M, K, C)
                ddbv = d_db.reshape(M, K, C)
                g2 = grad_out.reshape(E, C)
                BLOCK_C = triton.next_power_of_2(C)
                d_grad_out = torch.empty((E, C), device=a_node.device, dtype=a_node.dtype)
                _strided_edge_dot_bwd2_dgrad_kernel[(E, 1)](
                    ddav, ddav.stride(0), ddav.stride(1), ddav.stride(2),
                    bv, bv.stride(0), bv.stride(1), bv.stride(2),
                    av, av.stride(0), av.stride(1), av.stride(2),
                    ddbv, ddbv.stride(0), ddbv.stride(1), ddbv.stride(2),
                    graph.src, graph.dst, d_grad_out,
                    K=K, C=C, B_IS_EDGE=False, BLOCK_C=BLOCK_C,
                )
                d_a = torch.empty_like(a_node)
                d_b = torch.empty_like(b_node)
                _launch_edge_dot_bwd_node(
                    g2, ddbv, ddbv.stride(2), graph.src_ptr, graph.src_ptr, graph.dst, d_a.reshape(M, K, C),
                    M, K, C, False, True,
                )
                _launch_edge_dot_bwd_node(
                    g2, ddav, ddav.stride(2), graph.dst_ptr, graph.dst_perm, graph.src, d_b.reshape(M, K, C),
                    M, K, C, True, True,
                )
                return d_grad_out.view(grad_out.shape), d_a, d_b, None, None

        tmp = d_da.index_select(0, graph.src) * b_node.index_select(0, graph.dst)
        tmp.addcmul_(a_node.index_select(0, graph.src), d_db.index_select(0, graph.dst))
        d_grad_out = tmp.sum(dim=dims)
        g = _unsqueeze_dims(grad_out, dims, a_node.ndim)
        d_a = triton_csr_seg_sum(_reduce_like(g * d_db.index_select(0, graph.dst), a_node), graph.src, graph.src_ptr, None, M)
        d_b = triton_csr_seg_sum(_reduce_like(g * d_da.index_select(0, graph.src), b_node), graph.dst, graph.dst_ptr, graph.dst_perm, M)
        return d_grad_out, d_a, d_b, None, None


class _R3CSREdgeSumMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_node: torch.Tensor, b_node: torch.Tensor, graph: SplatGraphCSR, dims: tuple[int, ...]) -> torch.Tensor:
        ctx.save_for_backward(a_node, b_node)
        ctx.graph = graph
        ctx.dims = dims
        E = graph.src.numel()
        pos_dims = tuple(sorted(d if d >= 0 else a_node.ndim + d for d in dims))
        if _HAS_TRITON and _HAS_TRITON and a_node.is_cuda and a_node.dtype == torch.float32 and E > 0 and a_node.shape == b_node.shape:
            if a_node.ndim == 3 and pos_dims == (2,) and a_node.size(1) <= 16 and a_node.size(2) <= 256:
                H, D = a_node.size(1), a_node.size(2)
                out = torch.empty((E, H), device=a_node.device, dtype=a_node.dtype)
                _mh_edge_dot_fwd_kernel[(E,)](
                    a_node, a_node.stride(0), a_node.stride(1), a_node.stride(2),
                    b_node, b_node.stride(0), b_node.stride(1), b_node.stride(2),
                    graph.src, graph.dst, out,
                    H=H, D=D, BLOCK_D=triton.next_power_of_2(D),
                )
                return out
            if pos_dims == tuple(range(1, a_node.ndim - 1)):
                M = graph.M
                C = a_node.shape[-1]
                K = math.prod(a_node.shape[1:-1])
                av = a_node.reshape(M, K, C)
                bv = b_node.reshape(M, K, C)
                out = torch.empty((E, C), device=a_node.device, dtype=a_node.dtype)
                BLOCK_C = min(triton.next_power_of_2(C), 128)
                _strided_edge_dot_fwd_kernel[(E, triton.cdiv(C, BLOCK_C))](
                    av, av.stride(0), av.stride(1), av.stride(2),
                    bv, bv.stride(0), bv.stride(1), bv.stride(2),
                    graph.src, graph.dst, out,
                    K=K, C=C, B_IS_EDGE=False, BLOCK_C=BLOCK_C,
                )
                return out
        return torch.sum(a_node.index_select(0, graph.src) * b_node.index_select(0, graph.dst), dim=dims)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_node, b_node = ctx.saved_tensors
        if not torch.is_grad_enabled():
            da, db = _R3CSREdgeSumMulBwd.forward(_NOOP_CTX, grad_out, a_node, b_node, ctx.graph, ctx.dims)
            return da, db, None, None
        da, db = _R3CSREdgeSumMulBwd.apply(grad_out, a_node, b_node, ctx.graph, ctx.dims)
        return da, db, None, None


def r3_csr_edge_sum_mul(a_node: torch.Tensor, b_node: torch.Tensor, graph: SplatGraphCSR, dim: int | tuple[int, ...] = -1) -> torch.Tensor:
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return _R3CSREdgeSumMul.apply(a_node, b_node, graph, dims)


class _R3CSRNodeEdgeSumMulBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, a_node: torch.Tensor, b_edge: torch.Tensor, graph: SplatGraphCSR, is_src: bool, dims: tuple[int, ...]):
        ctx.save_for_backward(grad_out, a_node, b_edge)
        ctx.graph = graph
        ctx.is_src = is_src
        ctx.dims = dims
        idx = graph.src if is_src else graph.dst
        row_ptr = graph.src_ptr if is_src else graph.dst_ptr
        perm = None if is_src else graph.dst_perm
        E = idx.numel()
        M = graph.M
        pos_dims = tuple(sorted(d if d >= 0 else a_node.ndim + d for d in dims))
        if (
            _HAS_TRITON
            and a_node.is_cuda
            and a_node.dtype == torch.float32
            and E > 0
            and M > 0
            and a_node.ndim == b_edge.ndim
            and pos_dims == tuple(range(1, a_node.ndim - 1))
            and a_node.shape[-1] <= 128
            and b_edge.shape[-1] in (1, a_node.shape[-1])
        ):
            C = a_node.shape[-1]
            Cb = b_edge.shape[-1]
            K = math.prod(a_node.shape[1:-1])
            av = a_node.reshape(M, K, C)
            bv = b_edge.reshape(E, K, Cb)
            sb2 = 0 if (Cb == 1 and C > 1) else bv.stride(2)
            g2 = grad_out.reshape(E, C)
            da = torch.empty_like(a_node)
            db = torch.empty_like(b_edge)
            _launch_edge_dot_bwd_node(
                g2, bv, sb2, row_ptr, (row_ptr if is_src else perm), idx, da.reshape(M, K, C),
                M, K, C, (not is_src), False,
            )
            BLOCK_C = triton.next_power_of_2(C)
            BLOCK_E = max(1, 128 // BLOCK_C)
            _strided_node_edge_dot_bwd_dbedge_kernel[(triton.cdiv(E, BLOCK_E),)](
                g2, g2.stride(0), g2.stride(1),
                av, av.stride(0), av.stride(1), av.stride(2),
                idx, db, E,
                K=K, C=C, CB_ONE=(Cb == 1 and C > 1), BLOCK_E=BLOCK_E, BLOCK_C=BLOCK_C,
            )
            return da, db

        g = _unsqueeze_dims(grad_out, dims, max(a_node.ndim, b_edge.ndim))
        da = triton_csr_seg_sum(_reduce_like(g * b_edge, a_node), idx, row_ptr, perm, M)
        db = _reduce_like(g * a_node.index_select(0, idx), b_edge)
        return da, db

    @staticmethod
    def backward(ctx, d_da: torch.Tensor, d_db: torch.Tensor):
        grad_out, a_node, b_edge = ctx.saved_tensors
        graph = ctx.graph
        is_src = ctx.is_src
        dims = ctx.dims
        idx = graph.src if is_src else graph.dst
        row_ptr = graph.src_ptr if is_src else graph.dst_ptr
        perm = None if is_src else graph.dst_perm
        E = idx.numel()
        M = graph.M
        pos_dims = tuple(sorted(d if d >= 0 else a_node.ndim + d for d in dims))
        if (
            _HAS_TRITON
            and a_node.is_cuda
            and a_node.dtype == torch.float32
            and E > 0
            and M > 0
            and a_node.ndim == b_edge.ndim
            and pos_dims == tuple(range(1, a_node.ndim - 1))
            and a_node.shape[-1] <= 128
            and b_edge.shape[-1] in (1, a_node.shape[-1])
        ):
            C = a_node.shape[-1]
            Cb = b_edge.shape[-1]
            K = math.prod(a_node.shape[1:-1])
            av = a_node.reshape(M, K, C)
            bv = b_edge.reshape(E, K, Cb)
            ddav = d_da.reshape(M, K, C)
            ddbv = d_db.reshape(E, K, Cb)
            sb2 = 0 if (Cb == 1 and C > 1) else bv.stride(2)
            sdb2 = 0 if (Cb == 1 and C > 1) else ddbv.stride(2)
            g2 = grad_out.reshape(E, C)
            BLOCK_C = triton.next_power_of_2(C)

            d_grad_out = torch.empty((E, C), device=a_node.device, dtype=a_node.dtype)
            _strided_edge_dot_bwd2_dgrad_kernel[(E, 1)](
                ddav, ddav.stride(0), ddav.stride(1), ddav.stride(2),
                bv, bv.stride(0), bv.stride(1), sb2,
                av, av.stride(0), av.stride(1), av.stride(2),
                ddbv, ddbv.stride(0), ddbv.stride(1), sdb2,
                idx, idx, d_grad_out,
                K=K, C=C, B_IS_EDGE=True, BLOCK_C=BLOCK_C,
            )
            d_a = torch.empty_like(a_node)
            d_b = torch.empty_like(b_edge)
            _launch_edge_dot_bwd_node(
                g2, ddbv, sdb2, row_ptr, (row_ptr if is_src else perm), idx, d_a.reshape(M, K, C),
                M, K, C, (not is_src), False,
            )
            BLOCK_E = max(1, 128 // BLOCK_C)
            _strided_node_edge_dot_bwd_dbedge_kernel[(triton.cdiv(E, BLOCK_E),)](
                g2, g2.stride(0), g2.stride(1),
                ddav, ddav.stride(0), ddav.stride(1), ddav.stride(2),
                idx, d_b, E,
                K=K, C=C, CB_ONE=(Cb == 1 and C > 1), BLOCK_E=BLOCK_E, BLOCK_C=BLOCK_C,
            )
            return d_grad_out.view(grad_out.shape), d_a, d_b, None, None, None

        tmp = d_da.index_select(0, idx) * b_edge
        tmp.addcmul_(a_node.index_select(0, idx), d_db)
        d_grad_out = tmp.sum(dim=dims)
        g = _unsqueeze_dims(grad_out, dims, max(a_node.ndim, b_edge.ndim))
        d_a = triton_csr_seg_sum(_reduce_like(g * d_db, a_node), idx, row_ptr, perm, M)
        d_b = _reduce_like(g * d_da.index_select(0, idx), b_edge)
        return d_grad_out, d_a, d_b, None, None, None


class _R3CSRNodeEdgeSumMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a_node: torch.Tensor, b_edge: torch.Tensor, graph: SplatGraphCSR, is_src: bool, dims: tuple[int, ...]) -> torch.Tensor:
        ctx.save_for_backward(a_node, b_edge)
        ctx.graph = graph
        ctx.is_src = is_src
        ctx.dims = dims
        idx = graph.src if is_src else graph.dst
        E = idx.numel()
        M = graph.M
        pos_dims = tuple(sorted(d if d >= 0 else a_node.ndim + d for d in dims))
        if (
            _HAS_TRITON
            and a_node.is_cuda
            and a_node.dtype == torch.float32
            and E > 0
            and M > 0
            and a_node.ndim == b_edge.ndim
            and pos_dims == tuple(range(1, a_node.ndim - 1))
            and b_edge.shape[-1] in (1, a_node.shape[-1])
        ):
            C = a_node.shape[-1]
            Cb = b_edge.shape[-1]
            K = math.prod(a_node.shape[1:-1])
            av = a_node.reshape(M, K, C)
            bv = b_edge.reshape(E, K, Cb)
            sb2 = 0 if (Cb == 1 and C > 1) else bv.stride(2)
            out = torch.empty((E, C), device=a_node.device, dtype=a_node.dtype)
            BLOCK_C = min(triton.next_power_of_2(C), 128)
            _strided_edge_dot_fwd_kernel[(E, triton.cdiv(C, BLOCK_C))](
                av, av.stride(0), av.stride(1), av.stride(2),
                bv, bv.stride(0), bv.stride(1), sb2,
                idx, idx, out,
                K=K, C=C, B_IS_EDGE=True, BLOCK_C=BLOCK_C,
            )
            return out
        return torch.sum(a_node.index_select(0, idx) * b_edge, dim=dims)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_node, b_edge = ctx.saved_tensors
        if not torch.is_grad_enabled():
            da, db = _R3CSRNodeEdgeSumMulBwd.forward(_NOOP_CTX, grad_out, a_node, b_edge, ctx.graph, ctx.is_src, ctx.dims)
            return da, db, None, None, None
        da, db = _R3CSRNodeEdgeSumMulBwd.apply(grad_out, a_node, b_edge, ctx.graph, ctx.is_src, ctx.dims)
        return da, db, None, None, None


def r3_csr_node_edge_sum_mul(a_node: torch.Tensor, b_edge: torch.Tensor, graph: SplatGraphCSR, is_src: bool, dim: int | tuple[int, ...] = -1) -> torch.Tensor:
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return _R3CSRNodeEdgeSumMul.apply(a_node, b_edge, graph, is_src, dims)

def _inv3x3_torch(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = torch.linalg.cross(S.roll(-1, dims=-2), S.roll(-2, dims=-2), dim=-1)
    det = torch.sum(S[..., 0, :] * C[..., 0, :], dim=-1)
    det_safe = det.clamp(min=1e-8)
    A = C.transpose(-1, -2) / det_safe.unsqueeze(-1).unsqueeze(-1)
    return A, det_safe, det < 1e-8


def _cofactor_jvp(S: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """Directional derivative of the 3x3 cofactor matrix, also valid at rank loss."""
    return (torch.linalg.cross(U.roll(-1, -2), S.roll(-2, -2), dim=-1)
            + torch.linalg.cross(S.roll(-1, -2), U.roll(-2, -2), dim=-1))


class _SPD3x3SolveBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gp: torch.Tensor, gl: torch.Tensor, gt: torch.Tensor, S: torch.Tensor, d: torch.Tensor):
        ctx.save_for_backward(gp, gl, S, d)
        N = S.size(0)
        if _HAS_TRITON and S.is_cuda and S.dtype == torch.float32 and N > 0:
            S_c, d_c = S.contiguous(), d.contiguous()
            gp_c, gl_c, gt_c = gp.contiguous(), gl.contiguous(), gt.contiguous()
            dS = torch.empty_like(S_c)
            dd = torch.empty_like(d_c)
            _spd3x3_solve_bwd1_kernel[(triton.cdiv(N, 128),)](gp_c, gl_c, gt_c, S_c, d_c, dS, dd, N, BLOCK=128)
            return dS, dd
        A, _, floored = _inv3x3_torch(S)
        B = A.transpose(-1, -2)
        p = torch.bmm(A, d.unsqueeze(-1)).squeeze(-1)
        q = torch.bmm(B, gp.unsqueeze(-1)).squeeze(-1)
        eye = torch.eye(3, device=S.device, dtype=S.dtype).unsqueeze(0)
        dS = gl[:, None, None] * B + gt[:, None, None] * eye - q.unsqueeze(-1) * p.unsqueeze(-2)
        # With constant denominator, dS is the cofactor differential at d gp^T.
        outer = d.unsqueeze(-1) * gp.unsqueeze(-2)
        sat = gt[:, None, None] * eye + 1e8 * _cofactor_jvp(S, outer)
        return torch.where(floored[:, None, None], sat, dS), q

    @staticmethod
    def backward(ctx, uS: torch.Tensor, ud: torch.Tensor):
        gp, gl, S, d = ctx.saved_tensors
        N = S.size(0)
        uS_in = torch.zeros_like(S) if uS is None else uS
        ud_in = torch.zeros_like(d) if ud is None else ud
        if _HAS_TRITON and S.is_cuda and S.dtype == torch.float32 and N > 0:
            S_c, d_c = S.contiguous(), d.contiguous()
            gp_c, gl_c = gp.contiguous(), gl.contiguous()
            uS_c, ud_c = uS_in.contiguous(), ud_in.contiguous()
            dgp = torch.empty_like(d_c)
            dgl = torch.empty_like(gl_c)
            dgt = torch.empty_like(gl_c)
            dS2 = torch.empty_like(S_c)
            dd2 = torch.empty_like(d_c)
            _spd3x3_solve_bwd2_kernel[(triton.cdiv(N, 128),)](
                uS_c, ud_c, gp_c, gl_c, S_c, d_c, dgp, dgl, dgt, dS2, dd2, N, BLOCK=128
            )
            return dgp, dgl, dgt, dS2, dd2
        A, _, floored = _inv3x3_torch(S)
        B = A.transpose(-1, -2)
        p = torch.bmm(A, d.unsqueeze(-1)).squeeze(-1)
        q = torch.bmm(B, gp.unsqueeze(-1)).squeeze(-1)
        w = ud_in - torch.bmm(uS_in, p.unsqueeze(-1)).squeeze(-1)
        r = torch.bmm(A, w.unsqueeze(-1)).squeeze(-1)
        utq = torch.bmm(uS_in.transpose(-1, -2), q.unsqueeze(-1)).squeeze(-1)
        z = torch.bmm(B, utq.unsqueeze(-1)).squeeze(-1)
        dgl = torch.sum(uS_in * B, dim=(-2, -1))
        dgt = uS_in[:, 0, 0] + uS_in[:, 1, 1] + uS_in[:, 2, 2]
        K = torch.bmm(torch.bmm(A, uS_in), A).transpose(-1, -2)
        dS2 = -gl[:, None, None] * K - q.unsqueeze(-1) * r.unsqueeze(-2) + z.unsqueeze(-1) * p.unsqueeze(-2)
        h = 1e8 * _cofactor_jvp(S, uS_in)
        sat_gp = (A @ ud_in.unsqueeze(-1) + h.transpose(-1, -2) @ d.unsqueeze(-1)).squeeze(-1)
        sat_d = (h @ gp.unsqueeze(-1)).squeeze(-1)
        sat_S = 1e8 * (_cofactor_jvp(uS_in, d.unsqueeze(-1) * gp.unsqueeze(-2))
                       + _cofactor_jvp(S, ud_in.unsqueeze(-1) * gp.unsqueeze(-2)))
        return (torch.where(floored[:, None], sat_gp, r), dgl.masked_fill(floored, 0), dgt,
                torch.where(floored[:, None, None], sat_S, dS2), torch.where(floored[:, None], sat_d, -z))


class _SPD3x3Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S: torch.Tensor, d: torch.Tensor):
        ctx.save_for_backward(S, d)
        N = S.size(0)
        if _HAS_TRITON and S.is_cuda and S.dtype == torch.float32 and N > 0:
            S_c, d_c = S.contiguous(), d.contiguous()
            p = torch.empty_like(d_c)
            ldet = torch.empty(N, device=S.device, dtype=S.dtype)
            tr = torch.empty(N, device=S.device, dtype=S.dtype)
            _spd3x3_solve_fwd_kernel[(triton.cdiv(N, 128),)](S_c, d_c, p, ldet, tr, N, BLOCK=128)
            return p, ldet, tr
        A, det_s, _ = _inv3x3_torch(S)
        p = torch.bmm(A, d.unsqueeze(-1)).squeeze(-1)
        tr = S[:, 0, 0] + S[:, 1, 1] + S[:, 2, 2]
        return p, torch.log(det_s), tr

    @staticmethod
    def backward(ctx, gp: torch.Tensor, gl: torch.Tensor, gt: torch.Tensor):
        S, d = ctx.saved_tensors
        gp_in = torch.zeros_like(d) if gp is None else gp
        gl_in = torch.zeros(S.size(0), device=S.device, dtype=S.dtype) if gl is None else gl
        gt_in = torch.zeros(S.size(0), device=S.device, dtype=S.dtype) if gt is None else gt
        if not torch.is_grad_enabled():
            return _SPD3x3SolveBwd.forward(_NOOP_CTX, gp_in, gl_in, gt_in, S, d)
        return _SPD3x3SolveBwd.apply(gp_in, gl_in, gt_in, S, d)


def fused_spd3x3_solve_logdet_tr(S: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (adj(S) d / D, log D, tr(S)) for D = max(det(S), 1e-8)."""
    return _SPD3x3Solve.apply(S, d)

class _GeomScalarsBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, mu: torch.Tensor, mu0: torch.Tensor, S: torch.Tensor):
        ctx.save_for_backward(g, mu, mu0, S)
        M = mu.size(0)
        if _HAS_TRITON and mu.is_cuda and mu.dtype == torch.float32 and M > 0:
            g_c, mu_c, mu0_c, S_c = g.contiguous(), mu.contiguous(), mu0.contiguous(), S.contiguous()
            dmu = torch.empty_like(mu_c)
            dmu0 = torch.empty_like(mu0_c)
            dS = torch.empty_like(S_c)
            _geom_scalars_bwd1_kernel[(triton.cdiv(M, 128),)](g_c, mu_c, mu0_c, S_c, dmu, dmu0, dS, M, BLOCK=128)
            return dmu, dmu0, dS
        gt, gl, gd = g[:, 0], g[:, 1], g[:, 2]
        disp = mu - mu0
        dmu = (2.0 * gd).unsqueeze(-1) * disp
        A, _, floored = _inv3x3_torch(S)
        gl = gl.masked_fill(floored, 0)
        eye = torch.eye(3, device=S.device, dtype=S.dtype).unsqueeze(0)
        dS = gl[:, None, None] * A.transpose(-1, -2) + gt[:, None, None] * eye
        return dmu, -dmu, dS

    @staticmethod
    def backward(ctx, umu: torch.Tensor, umu0: torch.Tensor, uS: torch.Tensor):
        g, mu, mu0, S = ctx.saved_tensors
        M = mu.size(0)
        umu_in = torch.zeros_like(mu) if umu is None else umu
        umu0_in = torch.zeros_like(mu0) if umu0 is None else umu0
        uS_in = torch.zeros_like(S) if uS is None else uS
        if _HAS_TRITON and mu.is_cuda and mu.dtype == torch.float32 and M > 0:
            umu_c, umu0_c, uS_c = umu_in.contiguous(), umu0_in.contiguous(), uS_in.contiguous()
            g_c, mu_c, mu0_c, S_c = g.contiguous(), mu.contiguous(), mu0.contiguous(), S.contiguous()
            dg = torch.empty_like(g_c)
            dmu2 = torch.empty_like(mu_c)
            dmu02 = torch.empty_like(mu0_c)
            dS2 = torch.empty_like(S_c)
            _geom_scalars_bwd2_kernel[(triton.cdiv(M, 128),)](
                umu_c, umu0_c, uS_c, g_c, mu_c, mu0_c, S_c, dg, dmu2, dmu02, dS2, M, BLOCK=128
            )
            return dg, dmu2, dmu02, dS2
        gl, gd = g[:, 1], g[:, 2]
        disp = mu - mu0
        du = umu_in - umu0_in
        dmu2 = (2.0 * gd).unsqueeze(-1) * du
        A, _, floored = _inv3x3_torch(S)
        gl = gl.masked_fill(floored, 0)
        B = A.transpose(-1, -2)
        dgt = uS_in[:, 0, 0] + uS_in[:, 1, 1] + uS_in[:, 2, 2]
        dgl = torch.sum(uS_in * B, dim=(-2, -1)).masked_fill(floored, 0)
        dgd = 2.0 * torch.sum(disp * du, dim=-1)
        dg = torch.stack([dgt, dgl, dgd], dim=-1)
        dS2 = -gl[:, None, None] * torch.bmm(torch.bmm(A, uS_in), A).transpose(-1, -2)
        return dg, dmu2, -dmu2, dS2


class _GeomScalars(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu: torch.Tensor, mu0: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(mu, mu0, S)
        M = mu.size(0)
        if _HAS_TRITON and mu.is_cuda and mu.dtype == torch.float32 and M > 0:
            mu_c, mu0_c, S_c = mu.contiguous(), mu0.contiguous(), S.contiguous()
            out = torch.empty((M, 3), device=mu.device, dtype=mu.dtype)
            _geom_scalars_fwd_kernel[(triton.cdiv(M, 128),)](mu_c, mu0_c, S_c, out, M, BLOCK=128)
            return out
        _, det_s, _ = _inv3x3_torch(S)
        tr = S[:, 0, 0] + S[:, 1, 1] + S[:, 2, 2]
        disp = mu - mu0
        return torch.stack([tr, torch.log(det_s), torch.sum(disp * disp, dim=-1)], dim=-1)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        mu, mu0, S = ctx.saved_tensors
        if not torch.is_grad_enabled():
            return _GeomScalarsBwd.forward(_NOOP_CTX, g, mu, mu0, S)
        return _GeomScalarsBwd.apply(g, mu, mu0, S)


def fused_geom_scalars(mu: torch.Tensor, mu0: torch.Tensor, Sigma: torch.Tensor) -> torch.Tensor:
    return _GeomScalars.apply(mu, mu0, Sigma)

class _ChiralSEvenBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, vti: torch.Tensor, vtj: torch.Tensor, u: torch.Tensor, graph: SplatGraphCSR):
        ctx.save_for_backward(grad_out, vti, vtj, u)
        ctx.graph = graph
        E = u.size(0)
        M = graph.M
        K2 = vti.size(2)
        T = K2 // 2
        if _HAS_TRITON and vti.is_cuda and vti.dtype == torch.float32 and E > 0 and M > 0 and T <= 64:
            g_c, u_c = grad_out.contiguous(), u.contiguous()
            da_e = torch.empty((E, 3, K2), device=u.device, dtype=u.dtype)
            db_e = torch.empty((E, 3, K2), device=u.device, dtype=u.dtype)
            du = torch.empty_like(u_c)
            _chiral_s_even_bwd1_edge_kernel[(E,)](
                g_c,
                vti, vti.stride(0), vti.stride(1), vti.stride(2),
                vtj, vtj.stride(0), vtj.stride(1), vtj.stride(2),
                u_c, graph.src, graph.dst,
                da_e, db_e, du,
                T=T, BLOCK_T=triton.next_power_of_2(T),
            )
            dvti = triton_csr_seg_sum(da_e, graph.src, graph.src_ptr, None, M)
            dvtj = triton_csr_seg_sum(db_e, graph.dst, graph.dst_ptr, graph.dst_perm, M)
            return dvti, dvtj, du

        a = vti.index_select(0, graph.src)
        b = vtj.index_select(0, graph.dst)
        ab = torch.linalg.cross(a, b, dim=-2)
        s_ps = torch.sum(ab * u.unsqueeze(-1), dim=-2)
        w = torch.empty_like(s_ps)
        w[:, 0::2] = grad_out * s_ps[:, 1::2]
        w[:, 1::2] = grad_out * s_ps[:, 0::2]
        w_u = w.unsqueeze(-2)
        da_e = w_u * torch.linalg.cross(b, u.unsqueeze(-1), dim=-2)
        db_e = w_u * torch.linalg.cross(u.unsqueeze(-1), a, dim=-2)
        du = torch.sum(w_u * ab, dim=-1)
        return (
            triton_csr_seg_sum(da_e, graph.src, graph.src_ptr, None, M),
            triton_csr_seg_sum(db_e, graph.dst, graph.dst_ptr, graph.dst_perm, M),
            du,
        )

    @staticmethod
    def backward(ctx, ua: torch.Tensor, ub: torch.Tensor, uu: torch.Tensor):
        grad_out, vti, vtj, u = ctx.saved_tensors
        graph = ctx.graph
        E = u.size(0)
        M = graph.M
        K2 = vti.size(2)
        T = K2 // 2
        ua_in = torch.zeros_like(vti) if ua is None else ua
        ub_in = torch.zeros_like(vtj) if ub is None else ub
        uu_in = torch.zeros_like(u) if uu is None else uu
        if _HAS_TRITON and vti.is_cuda and vti.dtype == torch.float32 and E > 0 and M > 0 and T <= 64:
            g_c, u_c, uu_c = grad_out.contiguous(), u.contiguous(), uu_in.contiguous()
            dg = torch.empty((E, T), device=u.device, dtype=u.dtype)
            da2_e = torch.empty((E, 3, K2), device=u.device, dtype=u.dtype)
            db2_e = torch.empty((E, 3, K2), device=u.device, dtype=u.dtype)
            du2 = torch.empty_like(u_c)
            _chiral_s_even_bwd2_edge_kernel[(E,)](
                ua_in, ua_in.stride(0), ua_in.stride(1), ua_in.stride(2),
                ub_in, ub_in.stride(0), ub_in.stride(1), ub_in.stride(2),
                uu_c, g_c,
                vti, vti.stride(0), vti.stride(1), vti.stride(2),
                vtj, vtj.stride(0), vtj.stride(1), vtj.stride(2),
                u_c, graph.src, graph.dst,
                dg, da2_e, db2_e, du2,
                T=T, BLOCK_T=triton.next_power_of_2(T),
            )
            dvti2 = triton_csr_seg_sum(da2_e, graph.src, graph.src_ptr, None, M)
            dvtj2 = triton_csr_seg_sum(db2_e, graph.dst, graph.dst_ptr, graph.dst_perm, M)
            return dg, dvti2, dvtj2, du2, None

        a = vti.index_select(0, graph.src)
        b = vtj.index_select(0, graph.dst)
        da = ua_in.index_select(0, graph.src)
        db = ub_in.index_select(0, graph.dst)
        u_e = u.unsqueeze(-1)
        du_e = uu_in.unsqueeze(-1)
        bu = torch.linalg.cross(b, u_e, dim=-2)
        ua_c = torch.linalg.cross(u_e, a, dim=-2)
        ab = torch.linalg.cross(a, b, dim=-2)
        D = torch.sum(ab * u_e, dim=-2)
        dD = torch.sum(bu * da + ua_c * db + ab * du_e, dim=-2)
        dg = D[:, 1::2] * dD[:, 0::2] + D[:, 0::2] * dD[:, 1::2]
        w = torch.empty_like(D)
        dw = torch.empty_like(D)
        w[:, 0::2] = grad_out * D[:, 1::2]; w[:, 1::2] = grad_out * D[:, 0::2]
        dw[:, 0::2] = grad_out * dD[:, 1::2]; dw[:, 1::2] = grad_out * dD[:, 0::2]
        wu, dwu = w.unsqueeze(-2), dw.unsqueeze(-2)
        dbu = torch.linalg.cross(db, u_e, dim=-2) + torch.linalg.cross(b, du_e, dim=-2)
        dua = torch.linalg.cross(du_e, a, dim=-2) + torch.linalg.cross(u_e, da, dim=-2)
        dab = torch.linalg.cross(da, b, dim=-2) + torch.linalg.cross(a, db, dim=-2)
        da2_e = dwu * bu + wu * dbu
        db2_e = dwu * ua_c + wu * dua
        du2 = torch.sum(dwu * ab + wu * dab, dim=-1)
        return (
            dg,
            triton_csr_seg_sum(da2_e, graph.src, graph.src_ptr, None, M),
            triton_csr_seg_sum(db2_e, graph.dst, graph.dst_ptr, graph.dst_perm, M),
            du2,
            None,
        )


class _ChiralSEven(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vti: torch.Tensor, vtj: torch.Tensor, u: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
        ctx.save_for_backward(vti, vtj, u)
        ctx.graph = graph
        E = u.size(0)
        K2 = vti.size(2)
        T = K2 // 2
        if _HAS_TRITON and vti.is_cuda and vti.dtype == torch.float32 and E > 0 and T <= 64:
            u_c = u.contiguous()
            out = torch.empty((E, T), device=u.device, dtype=u.dtype)
            _chiral_s_even_strided_fwd_kernel[(E,)](
                vti, vti.stride(0), vti.stride(1), vti.stride(2),
                vtj, vtj.stride(0), vtj.stride(1), vtj.stride(2),
                u_c, graph.src, graph.dst, out,
                T=T, BLOCK_T=triton.next_power_of_2(T),
            )
            return out
        s_ps = torch.sum(torch.linalg.cross(vti.index_select(0, graph.src), vtj.index_select(0, graph.dst), dim=-2) * u.unsqueeze(-1), dim=-2)
        return s_ps[:, 0::2] * s_ps[:, 1::2]

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        vti, vtj, u = ctx.saved_tensors
        if not torch.is_grad_enabled():
            dvti, dvtj, du = _ChiralSEvenBwd.forward(_NOOP_CTX, grad_out, vti, vtj, u, ctx.graph)
            return dvti, dvtj, du, None
        dvti, dvtj, du = _ChiralSEvenBwd.apply(grad_out, vti, vtj, u, ctx.graph)
        return dvti, dvtj, du, None


def fused_chiral_s_even(vti_node: torch.Tensor, vtj_node: torch.Tensor, u_soft: torch.Tensor, graph: SplatGraphCSR) -> torch.Tensor:
    return _ChiralSEven.apply(vti_node, vtj_node, u_soft, graph)

class _Block4RMSNormBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, gs, gg, gv, gq, eps_tuple, lm_tuple, need_dgam: bool = True):
        ctx.save_for_backward(dy, x, gs, gg, gv, gq)
        ctx.eps_tuple = eps_tuple
        ctx.lm_tuple = lm_tuple
        N_rows, D_TOT = x.shape
        ds, dv, dq = gs.numel(), gv.numel(), gq.numel()
        s0, s1, s2 = ds, ds + 3, ds + 3 + dv
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and N_rows > 0 and D_TOT <= 1024:
            x_c, dy_c = x.contiguous(), dy.contiguous()
            dx = torch.empty_like(x_c)
            dgam_part = torch.empty_like(x_c) if need_dgam else dx
            r3_eps = eps_tuple
            r3_lm = lm_tuple
            _block4_rms_bwd1_kernel[(N_rows,)](
                dy_c, x_c, gs.contiguous(), gg.contiguous(), gv.contiguous(), gq.contiguous(),
                dx, dgam_part,
                D_TOT=D_TOT, S0=s0, S1=s1, S2=s2, DS=ds, DV=dv, DQ=dq,
                eps_s=r3_eps[0], eps_g=r3_eps[1], eps_v=r3_eps[2], eps_q=r3_eps[3],
                lm_s=r3_lm[0], lm_g=r3_lm[1], lm_v=r3_lm[2], lm_q=r3_lm[3],
                BLOCK_D=triton.next_power_of_2(D_TOT),
                COMPUTE_DGAM=need_dgam,
            )
            if not need_dgam:
                return dx, None, None, None, None
            dgam_tot = dgam_part.sum(dim=0)
            dgs, dgg, dgv, dgq = dgam_tot.split([ds, 3, dv, dq], dim=0)
            return dx, dgs, dgg, dgv, dgq

        xs = x.split([ds, 3, dv, dq], dim=-1)
        dys = dy.split([ds, 3, dv, dq], dim=-1)
        dxs, dgams = [], []
        for xb, dyb, gamb, epsb, lmb in zip(xs, dys, (gs, gg, gv, gq), eps_tuple, lm_tuple):
            dxb, dgamb = _FusedRMSNormBackwardFunction.apply(dyb, xb, gamb, epsb, lmb)
            dxs.append(dxb)
            dgams.append(dgamb)
        return torch.cat(dxs, dim=-1), dgams[0], dgams[1], dgams[2], dgams[3]

    @staticmethod
    def backward(ctx, u, w_s, w_g, w_v, w_q):
        dy, x, gs, gg, gv, gq = ctx.saved_tensors
        eps_tuple = ctx.eps_tuple
        lm_tuple = ctx.lm_tuple
        N_rows, D_TOT = x.shape
        ds, dv, dq = gs.numel(), gv.numel(), gq.numel()
        s0, s1, s2 = ds, ds + 3, ds + 3 + dv
        u_in = torch.zeros_like(x) if u is None else u
        ws = torch.zeros_like(gs) if w_s is None else w_s
        wg = torch.zeros_like(gg) if w_g is None else w_g
        wv = torch.zeros_like(gv) if w_v is None else w_v
        wq = torch.zeros_like(gq) if w_q is None else w_q
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and N_rows > 0 and D_TOT <= 1024:
            w_all = torch.cat([ws, wg, wv, wq], dim=0).contiguous()
            x_c, dy_c, u_c = x.contiguous(), dy.contiguous(), u_in.contiguous()
            ddy = torch.empty_like(x_c)
            dx2 = torch.empty_like(x_c)
            dgam2_part = torch.empty_like(x_c)
            _block4_rms_bwd2_kernel[(N_rows,)](
                u_c, w_all, dy_c, x_c,
                gs.contiguous(), gg.contiguous(), gv.contiguous(), gq.contiguous(),
                ddy, dx2, dgam2_part,
                D_TOT=D_TOT, S0=s0, S1=s1, S2=s2, DS=ds, DV=dv, DQ=dq,
                eps_s=eps_tuple[0], eps_g=eps_tuple[1], eps_v=eps_tuple[2], eps_q=eps_tuple[3],
                lm_s=lm_tuple[0], lm_g=lm_tuple[1], lm_v=lm_tuple[2], lm_q=lm_tuple[3],
                BLOCK_D=triton.next_power_of_2(D_TOT),
            )
            dgam2_tot = dgam2_part.sum(dim=0)
            dgs2, dgg2, dgv2, dgq2 = dgam2_tot.split([ds, 3, dv, dq], dim=0)
            return ddy, dx2, dgs2, dgg2, dgv2, dgq2, None, None

        xs = x.split([ds, 3, dv, dq], dim=-1)
        dys = dy.split([ds, 3, dv, dq], dim=-1)
        us = u_in.split([ds, 3, dv, dq], dim=-1)
        ddys, dx2s, dgam2s = [], [], []
        for xb, dyb, ub, wb, gamb, epsb, lmb in zip(xs, dys, us, (ws, wg, wv, wq), (gs, gg, gv, gq), eps_tuple, lm_tuple):
            D = xb.size(-1)
            ms = torch.mean(xb * xb, dim=-1, keepdim=True)
            inv1 = torch.rsqrt(ms + epsb)
            inv2 = inv1 * inv1; inv3 = inv1 * inv2; inv5 = inv3 * inv2
            om = 1.0 - lmb
            s = om * inv1 + lmb
            c1 = -om * inv3 / D; c2 = 3.0 * om * inv5 / (D * D)
            g = dyb * gamb; h = dyb * wb
            p = torch.sum(xb * g, dim=-1, keepdim=True)
            q = torch.sum(xb * ub, dim=-1, keepdim=True)
            r = torch.sum(g * ub + xb * h, dim=-1, keepdim=True)
            su_q = s * ub + (c1 * q) * xb
            ddys.append(gamb * su_q + (wb * xb) * s)
            dx2s.append(c1 * (q * g + r * xb + p * ub) + (c2 * p * q) * xb + s * h)
            dgam2s.append((dyb * su_q).sum(dim=0))
        return torch.cat(ddys, dim=-1), torch.cat(dx2s, dim=-1), dgam2s[0], dgam2s[1], dgam2s[2], dgam2s[3], None, None


class _Block4RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gs, gg, gv, gq, eps_tuple, lm_tuple):
        ctx.save_for_backward(x, gs, gg, gv, gq)
        ctx.eps_tuple = eps_tuple
        ctx.lm_tuple = lm_tuple
        N_rows, D_TOT = x.shape
        ds, dv, dq = gs.numel(), gv.numel(), gq.numel()
        s0, s1, s2 = ds, ds + 3, ds + 3 + dv
        if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and N_rows > 0 and D_TOT <= 1024:
            x_c = x.contiguous()
            y = torch.empty_like(x_c)
            _block4_rms_fwd_kernel[(N_rows,)](
                x_c, y,
                gs.contiguous(), gg.contiguous(), gv.contiguous(), gq.contiguous(),
                D_TOT=D_TOT, S0=s0, S1=s1, S2=s2, DS=ds, DV=dv, DQ=dq,
                eps_s=eps_tuple[0], eps_g=eps_tuple[1], eps_v=eps_tuple[2], eps_q=eps_tuple[3],
                lm_s=lm_tuple[0], lm_g=lm_tuple[1], lm_v=lm_tuple[2], lm_q=lm_tuple[3],
                BLOCK_D=triton.next_power_of_2(D_TOT),
            )
            return y
        xs = x.split([ds, 3, dv, dq], dim=-1)
        ys = []
        for xb, gamb, epsb, lmb in zip(xs, (gs, gg, gv, gq), eps_tuple, lm_tuple):
            inv1 = torch.rsqrt(torch.mean(xb * xb, dim=-1, keepdim=True) + epsb)
            ys.append((xb * ((1.0 - lmb) * inv1 + lmb)) * gamb)
        return torch.cat(ys, dim=-1)

    @staticmethod
    def backward(ctx, dy):
        x, gs, gg, gv, gq = ctx.saved_tensors
        if not torch.is_grad_enabled():
            need_g = ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
            dx, dgs, dgg, dgv, dgq = _Block4RMSNormBwd.forward(
                _NOOP_CTX, dy, x, gs, gg, gv, gq, ctx.eps_tuple, ctx.lm_tuple, need_g
            )
            return dx, dgs, dgg, dgv, dgq, None, None
        dx, dgs, dgg, dgv, dgq = _Block4RMSNormBwd.apply(dy, x, gs, gg, gv, gq, ctx.eps_tuple, ctx.lm_tuple)
        return dx, dgs, dgg, dgv, dgq, None, None


def fused_block4_rms_norm(norm_mod, inv: torch.Tensor) -> torch.Tensor:
    ns, ng, nv, nq = norm_mod.norm_s, norm_mod.norm_g, norm_mod.norm_v, norm_mod.norm_q
    eps_t = (float(ns.eps), float(ng.eps), float(nv.eps), float(nq.eps))
    lm_t = (float(ns.linear_mix), float(ng.linear_mix), float(nv.linear_mix), float(nq.linear_mix))
    return _Block4RMSNorm.apply(inv, ns.gamma, ng.gamma, nv.gamma, nq.gamma, eps_t, lm_t)

class _HybridRBFBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, xi, x, env, centers, betas, freqs, need_dparam: bool = True):
        ctx.save_for_backward(dy, xi, x, env, centers, betas, freqs)
        E = xi.numel()
        H = centers.numel()
        if _HAS_TRITON and xi.is_cuda and xi.dtype == torch.float32 and E > 0 and H <= 64:
            dy_c = dy.contiguous()
            xi_c, x_c, env_c = xi.contiguous(), x.contiguous(), env.contiguous()
            c_c, b_c, f_c = centers.contiguous(), betas.contiguous(), freqs.contiguous()
            dxi = torch.empty_like(xi_c)
            dx = torch.empty_like(x_c)
            denv = torch.empty_like(env_c)
            dc_p = torch.empty((E, H), device=xi.device, dtype=xi.dtype) if need_dparam else dxi
            db_p = torch.empty((E, H), device=xi.device, dtype=xi.dtype) if need_dparam else dxi
            df_p = torch.empty((E, H), device=xi.device, dtype=xi.dtype) if need_dparam else dxi
            _hybrid_rbf_bwd1_kernel[(E,)](
                dy_c, xi_c, x_c, env_c, c_c, b_c, f_c,
                dxi, dx, denv, dc_p, db_p, df_p,
                H=H, BLOCK_H=triton.next_power_of_2(H),
                COMPUTE_DPARAM=need_dparam,
            )
            if not need_dparam:
                return dxi, dx, denv, None, None, None
            return dxi, dx, denv, dc_p.sum(dim=0), db_p.sum(dim=0), df_p.sum(dim=0)

        dy0, dy1 = dy[:, :H], dy[:, H:]
        u = xi.unsqueeze(-1) - centers
        phi = torch.exp(-betas * (u * u))
        s0, s1, _ = _safe_sinc_derivs_torch(x.unsqueeze(-1) * freqs)
        ev = env.unsqueeze(-1)
        du = dy0 * ev * (-2.0 * betas * u * phi)
        dxi = du.sum(dim=-1)
        dx = (dy1 * ev * freqs * s1).sum(dim=-1)
        denv = (dy0 * phi + dy1 * s0).sum(dim=-1)
        return dxi, dx, denv, (-du).sum(dim=0), (dy0 * ev * (-u * u * phi)).sum(dim=0), (dy1 * ev * x.unsqueeze(-1) * s1).sum(dim=0)

    @staticmethod
    def backward(ctx, uxi, ux, uenv, uc, ub, uf):
        dy, xi, x, env, centers, betas, freqs = ctx.saved_tensors
        E = xi.numel()
        H = centers.numel()
        uxi_in = torch.zeros_like(xi) if uxi is None else uxi
        ux_in = torch.zeros_like(x) if ux is None else ux
        uenv_in = torch.zeros_like(env) if uenv is None else uenv
        uc_in = torch.zeros_like(centers) if uc is None else uc
        ub_in = torch.zeros_like(betas) if ub is None else ub
        uf_in = torch.zeros_like(freqs) if uf is None else uf
        if _HAS_TRITON and xi.is_cuda and xi.dtype == torch.float32 and E > 0 and H <= 64:
            dy_c = dy.contiguous()
            xi_c, x_c, env_c = xi.contiguous(), x.contiguous(), env.contiguous()
            uxi_c, ux_c, uenv_c = uxi_in.contiguous(), ux_in.contiguous(), uenv_in.contiguous()
            c_c, b_c, f_c = centers.contiguous(), betas.contiguous(), freqs.contiguous()
            uc_c, ub_c, uf_c = uc_in.contiguous(), ub_in.contiguous(), uf_in.contiguous()
            ddy = torch.empty_like(dy_c)
            dxi2 = torch.empty_like(xi_c)
            dx2 = torch.empty_like(x_c)
            denv2 = torch.empty_like(env_c)
            dc2_p = torch.empty((E, H), device=xi.device, dtype=xi.dtype)
            db2_p = torch.empty((E, H), device=xi.device, dtype=xi.dtype)
            df2_p = torch.empty((E, H), device=xi.device, dtype=xi.dtype)
            _hybrid_rbf_bwd2_kernel[(E,)](
                uxi_c, ux_c, uenv_c, uc_c, ub_c, uf_c,
                dy_c, xi_c, x_c, env_c, c_c, b_c, f_c,
                ddy, dxi2, dx2, denv2, dc2_p, db2_p, df2_p,
                H=H, BLOCK_H=triton.next_power_of_2(H),
            )
            return ddy, dxi2, dx2, denv2, dc2_p.sum(dim=0), db2_p.sum(dim=0), df2_p.sum(dim=0)

        dy0, dy1 = dy[:, :H], dy[:, H:]
        ev = env.unsqueeze(-1); uev = uenv_in.unsqueeze(-1)
        u = xi.unsqueeze(-1) - centers
        udot = uxi_in.unsqueeze(-1) - uc_in
        u2 = u * u
        phi = torch.exp(-betas * u2)
        phi_u = -2.0 * betas * u * phi
        phi_b = -u2 * phi
        phi_uu = (4.0 * betas * betas * u2 - 2.0 * betas) * phi
        phi_ub = (2.0 * betas * u2 * u - 2.0 * u) * phi
        phi_bb = u2 * u2 * phi
        dphi = phi_u * udot + phi_b * ub_in
        ddy0 = uev * phi + ev * dphi
        du2_v = dy0 * (uev * phi_u + ev * (phi_uu * udot + phi_ub * ub_in))
        db2_v = dy0 * (uev * phi_b + ev * (phi_ub * udot + phi_bb * ub_in))

        xv = x.unsqueeze(-1); uxv = ux_in.unsqueeze(-1)
        s0, s1, s2 = _safe_sinc_derivs_torch(xv * freqs)
        psi_x = freqs * s1; psi_f = xv * s1
        psi_xx = freqs * freqs * s2; psi_xf = s1 + xv * freqs * s2; psi_ff = xv * xv * s2
        dpsi = psi_x * uxv + psi_f * uf_in
        ddy1 = uev * s0 + ev * dpsi
        dx2_v = dy1 * (uev * psi_x + ev * (psi_xx * uxv + psi_xf * uf_in))
        df2_v = dy1 * (uev * psi_f + ev * (psi_xf * uxv + psi_ff * uf_in))
        return (
            torch.cat([ddy0, ddy1], dim=-1),
            du2_v.sum(dim=-1),
            dx2_v.sum(dim=-1),
            (dy0 * dphi + dy1 * dpsi).sum(dim=-1),
            (-du2_v).sum(dim=0),
            db2_v.sum(dim=0),
            df2_v.sum(dim=0),
        )


class _HybridRBF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xi, x, env, centers, betas, freqs):
        ctx.save_for_backward(xi, x, env, centers, betas, freqs)
        E = xi.numel()
        H = centers.numel()
        if _HAS_TRITON and xi.is_cuda and xi.dtype == torch.float32 and E > 0 and H <= 64:
            xi_c, x_c, env_c = xi.contiguous(), x.contiguous(), env.contiguous()
            rbf = torch.empty((E, 2 * H), device=xi.device, dtype=xi.dtype)
            _hybrid_rbf_fwd_kernel[(E,)](
                xi_c, x_c, env_c,
                centers.contiguous(), betas.contiguous(), freqs.contiguous(),
                rbf, H=H, BLOCK_H=triton.next_power_of_2(H),
            )
            return rbf
        u = xi.unsqueeze(-1) - centers
        exp_rbf = torch.exp(-betas * (u * u))
        s0, _, _ = _safe_sinc_derivs_torch(x.unsqueeze(-1) * freqs)
        return torch.cat([exp_rbf, s0], dim=-1) * env.unsqueeze(-1)

    @staticmethod
    def backward(ctx, dy):
        xi, x, env, centers, betas, freqs = ctx.saved_tensors
        if not torch.is_grad_enabled():
            need_p = ctx.needs_input_grad[3] or ctx.needs_input_grad[4] or ctx.needs_input_grad[5]
            return _HybridRBFBwd.forward(_NOOP_CTX, dy, xi, x, env, centers, betas, freqs, need_p)
        return _HybridRBFBwd.apply(dy, xi, x, env, centers, betas, freqs)


def fused_hybrid_rbf_forward(mod, d_sq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = d_sq.dtype
    d_eff = torch.sqrt(d_sq + mod.r0 * mod.r0) - mod.r0
    x = d_eff * (1.0 / mod.d_eff_max)
    env = c3_cutoff_envelope(x)
    alpha = F.softplus(mod.raw_alpha.to(dtype=dt)) + 0.15
    xi = torch.exp((-alpha) * d_eff)
    betas = F.softplus(mod.raw_exp_betas.to(dtype=dt)) + 0.5
    centers = mod.exp_centers.to(dtype=dt)
    freqs = F.softplus(mod.raw_sinc_freqs.to(dtype=dt)) + 0.25
    rbf = _HybridRBF.apply(xi, x, env, centers, betas, freqs)
    return rbf, env

def _kdot_3d_info(a: torch.Tensor, b: torch.Tensor, dims: tuple[int, ...]):
    if a.ndim != b.ndim:
        return None
    pos_dims = tuple(sorted(d if d >= 0 else a.ndim + d for d in dims))
    N = a.size(0)
    # Case 1: 2D (N, K) summed over dim=1 -> C=1
    if a.ndim == 2 and pos_dims == (1,) and a.size(1) == b.size(1) and a.size(1) in (3, 9):
        K = a.size(1)
        return (a.unsqueeze(-1), b.unsqueeze(-1), N, K, 1, False, False, (N,))
    # Case 2: (N, *mid_K, C) summed over all middle dims 1..ndim-2
    if a.ndim >= 3 and pos_dims == tuple(range(1, a.ndim - 1)):
        Ca, Cb = a.shape[-1], b.shape[-1]
        C = max(Ca, Cb)
        if Ca not in (1, C) or Cb not in (1, C) or C > 128:
            return None
        if a.shape[1:-1] != b.shape[1:-1]:
            return None
        if a.ndim > 3 and not (a.is_contiguous() and b.is_contiguous()):
            return None
        K = math.prod(a.shape[1:-1])
        if K not in (3, 9):
            return None
        a3 = a.view(N, K, Ca) if a.ndim != 3 else a
        b3 = b.view(N, K, Cb) if b.ndim != 3 else b
        return (a3, b3, N, K, C, (Ca == 1 and C > 1), (Cb == 1 and C > 1), (N, C))
    return None


class _KDotBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_out, a, b, dims):
        ctx.save_for_backward(grad_out, a, b)
        ctx.dims = dims
        info = _kdot_3d_info(a, b, dims) if (a.is_cuda and a.dtype == torch.float32 and a.size(0) > 0) else None
        if info is not None:
            a3, b3, N, K, C, ca1, cb1, _ = info
            g2 = grad_out.reshape(N, C)
            da = torch.empty_like(a, memory_format=torch.contiguous_format)
            db = torch.empty_like(b, memory_format=torch.contiguous_format)
            sa2 = 0 if ca1 else a3.stride(2)
            sb2 = 0 if cb1 else b3.stride(2)
            BLOCK_C = triton.next_power_of_2(C)
            BLOCK_N = max(1, 128 // BLOCK_C)
            _kdot_bwd1_kernel[(triton.cdiv(N, BLOCK_N),)](
                g2, g2.stride(0), g2.stride(1),
                a3, a3.stride(0), a3.stride(1), sa2,
                b3, b3.stride(0), b3.stride(1), sb2,
                da, db, N,
                K=K, C=C, CA_ONE=ca1, CB_ONE=cb1, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            )
            return da, db
        g = _unsqueeze_dims(grad_out, dims, a.ndim)
        return _reduce_like(g * b, a), _reduce_like(g * a, b)

    @staticmethod
    def backward(ctx, d_da, d_db):
        grad_out, a, b = ctx.saved_tensors
        dims = ctx.dims
        dda_in = torch.zeros_like(a) if d_da is None else d_da
        ddb_in = torch.zeros_like(b) if d_db is None else d_db
        info = _kdot_3d_info(a, b, dims) if (a.is_cuda and a.dtype == torch.float32 and a.size(0) > 0) else None
        info_d = _kdot_3d_info(dda_in, ddb_in, dims) if info is not None else None
        if info is not None and info_d is not None:
            a3, b3, N, K, C, ca1, cb1, out_shape = info
            dda3, ddb3, _, _, _, _, _, _ = info_d
            g2 = grad_out.reshape(N, C)
            dg = torch.empty((N, C), device=a.device, dtype=a.dtype)
            da2 = torch.empty_like(a, memory_format=torch.contiguous_format)
            db2 = torch.empty_like(b, memory_format=torch.contiguous_format)
            sa2 = 0 if ca1 else a3.stride(2)
            sb2 = 0 if cb1 else b3.stride(2)
            sda2 = 0 if ca1 else dda3.stride(2)
            sdb2 = 0 if cb1 else ddb3.stride(2)
            BLOCK_C = triton.next_power_of_2(C)
            BLOCK_N = max(1, 128 // BLOCK_C)
            _kdot_bwd2_kernel[(triton.cdiv(N, BLOCK_N),)](
                dda3, dda3.stride(0), dda3.stride(1), sda2,
                ddb3, ddb3.stride(0), ddb3.stride(1), sdb2,
                g2, g2.stride(0), g2.stride(1),
                a3, a3.stride(0), a3.stride(1), sa2,
                b3, b3.stride(0), b3.stride(1), sb2,
                dg, da2, db2, N,
                K=K, C=C, CA_ONE=ca1, CB_ONE=cb1, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            )
            return dg.view(out_shape), da2, db2, None
        tmp = dda_in * b
        tmp.addcmul_(ddb_in, a)
        dg = tmp.sum(dim=dims)
        g = _unsqueeze_dims(grad_out, dims, a.ndim)
        return dg, _reduce_like(g * ddb_in, a), _reduce_like(g * dda_in, b), None


class _KDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, dims):
        ctx.save_for_backward(a, b)
        ctx.dims = dims
        info = _kdot_3d_info(a, b, dims) if (a.is_cuda and a.dtype == torch.float32 and a.size(0) > 0) else None
        if info is not None:
            a3, b3, N, K, C, ca1, cb1, out_shape = info
            out = torch.empty((N, C), device=a.device, dtype=a.dtype)
            BLOCK_C = min(triton.next_power_of_2(C), 128)
            BLOCK_N = max(1, 128 // BLOCK_C)
            sa2 = 0 if ca1 else a3.stride(2)
            sb2 = 0 if cb1 else b3.stride(2)
            _kdot_fwd_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C))](
                a3, a3.stride(0), a3.stride(1), sa2,
                b3, b3.stride(0), b3.stride(1), sb2,
                out, N, K=K, C=C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            )
            return out.view(out_shape)
        return torch.sum(a * b, dim=dims)

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        if not torch.is_grad_enabled():
            da, db = _KDotBwd.forward(_NOOP_CTX, grad_out, a, b, ctx.dims)
            return da, db, None
        da, db = _KDotBwd.apply(grad_out, a, b, ctx.dims)
        return da, db, None


def fused_kdot(a: torch.Tensor, b: torch.Tensor, dim: int | tuple[int, ...] = -1) -> torch.Tensor:
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return _KDot.apply(a, b, dims)


csr_mul_index_add = fast_csr_mul_index_add
csr_node_mul_index_add = fast_csr_node_mul_index_add
csr_edge_sum_mul = r3_csr_edge_sum_mul
csr_node_edge_sum_mul = r3_csr_node_edge_sum_mul


class _MulIndexAddBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, grad_out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(grad_out, a, b, src)
        g_e = grad_out[src]
        da = _reduce_like(g_e * b, a)
        db = _reduce_like(g_e * a, b)
        return da, db

    @staticmethod
    def backward(
        ctx, d_da: torch.Tensor, d_db: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        grad_out, a, b, src = ctx.saved_tensors
        tmp = d_da * b
        tmp.addcmul_(d_db, a)
        d_grad_out = torch.zeros_like(grad_out).index_put((src,), tmp, accumulate=True)
        del tmp
        g_e = grad_out[src]
        d_a = _reduce_like(g_e * d_db, a)
        d_b = _reduce_like(g_e.mul_(d_da), b)
        return d_grad_out, d_a, d_b, None


class _MulIndexAddFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, src: torch.Tensor, M: int) -> torch.Tensor:
        ctx.save_for_backward(a, b, src)
        prod = a * b
        out = torch.zeros(M, *prod.shape[1:], device=prod.device, dtype=prod.dtype)
        return out.index_put((src,), prod, accumulate=True)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        a, b, src = ctx.saved_tensors
        da, db = _MulIndexAddBackwardFunction.apply(grad_out, a, b, src)
        return da, db, None, None


def mul_index_add(a: torch.Tensor, b: torch.Tensor, src: torch.Tensor, M: int) -> torch.Tensor:
    return _MulIndexAddFunction.apply(a, b, src, M)


def _unsqueeze_dims(x: torch.Tensor, dims: tuple[int, ...], ndim: int) -> torch.Tensor:
    pos_dims = sorted(d if d >= 0 else ndim + d for d in dims)
    for d in pos_dims:
        x = x.unsqueeze(d)
    return x


class _SumMulBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, grad_out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dims: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(grad_out, a, b)
        ctx.dims = dims
        g = _unsqueeze_dims(grad_out, dims, a.ndim)
        return _reduce_like(g * b, a), _reduce_like(g * a, b)

    @staticmethod
    def backward(
        ctx, d_da: torch.Tensor, d_db: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        grad_out, a, b = ctx.saved_tensors
        dims = ctx.dims
        tmp = d_da * b
        tmp.addcmul_(d_db, a)
        d_grad_out = tmp.sum(dim=dims)
        del tmp
        g = _unsqueeze_dims(grad_out, dims, a.ndim)
        d_a = _reduce_like(g * d_db, a)
        d_b = _reduce_like(g * d_da, b)
        return d_grad_out, d_a, d_b, None


class _SumMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.dims = dims
        return torch.sum(a * b, dim=dims)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        a, b = ctx.saved_tensors
        da, db = _SumMulBackwardFunction.apply(grad_out, a, b, ctx.dims)
        return da, db, None


def sum_mul(a: torch.Tensor, b: torch.Tensor, dim: int | tuple[int, ...] = -1) -> torch.Tensor:
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return _SumMulFunction.apply(a, b, dims)


class _EdgeSumMulBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        grad_out: torch.Tensor,
        a_node: torch.Tensor,
        b_node: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        dims: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(grad_out, a_node, b_node, src, dst)
        ctx.dims = dims
        g = _unsqueeze_dims(grad_out, dims, a_node.ndim)
        da = torch.zeros_like(a_node).index_put((src,), _reduce_like(g * b_node[dst], a_node), accumulate=True)
        db = torch.zeros_like(b_node).index_put((dst,), _reduce_like(g * a_node[src], b_node), accumulate=True)
        return da, db

    @staticmethod
    def backward(
        ctx, d_da: torch.Tensor, d_db: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        grad_out, a_node, b_node, src, dst = ctx.saved_tensors
        dims = ctx.dims
        tmp = d_da[src] * b_node[dst]
        tmp.addcmul_(a_node[src], d_db[dst])
        d_grad_out = tmp.sum(dim=dims)
        del tmp
        g = _unsqueeze_dims(grad_out, dims, a_node.ndim)
        d_a = torch.zeros_like(a_node).index_put((src,), _reduce_like(g * d_db[dst], a_node), accumulate=True)
        d_b = torch.zeros_like(b_node).index_put((dst,), _reduce_like(g * d_da[src], b_node), accumulate=True)
        return d_grad_out, d_a, d_b, None, None, None


class _EdgeSumMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, a_node: torch.Tensor, b_node: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, dims: tuple[int, ...]
    ) -> torch.Tensor:
        ctx.save_for_backward(a_node, b_node, src, dst)
        ctx.dims = dims
        return torch.sum(a_node[src] * b_node[dst], dim=dims)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        a_node, b_node, src, dst = ctx.saved_tensors
        da, db = _EdgeSumMulBackwardFunction.apply(grad_out, a_node, b_node, src, dst, ctx.dims)
        return da, db, None, None, None


def edge_sum_mul(
    a_node: torch.Tensor, b_node: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, dim: int | tuple[int, ...] = -1
) -> torch.Tensor:
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return _EdgeSumMulFunction.apply(a_node, b_node, src, dst, dims)


class _NodeEdgeSumMulBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        grad_out: torch.Tensor,
        a_node: torch.Tensor,
        idx: torch.Tensor,
        b_edge: torch.Tensor,
        dims: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(grad_out, a_node, idx, b_edge)
        ctx.dims = dims
        g = _unsqueeze_dims(grad_out, dims, max(a_node.ndim, b_edge.ndim))
        da = torch.zeros_like(a_node).index_put((idx,), _reduce_like(g * b_edge, a_node), accumulate=True)
        db = _reduce_like(g * a_node[idx], b_edge)
        return da, db

    @staticmethod
    def backward(
        ctx, d_da: torch.Tensor, d_db: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor, None]:
        grad_out, a_node, idx, b_edge = ctx.saved_tensors
        dims = ctx.dims
        tmp = d_da[idx] * b_edge
        tmp.addcmul_(a_node[idx], d_db)
        d_grad_out = tmp.sum(dim=dims)
        del tmp
        g = _unsqueeze_dims(grad_out, dims, max(a_node.ndim, b_edge.ndim))
        d_a = torch.zeros_like(a_node).index_put((idx,), _reduce_like(g * d_db, a_node), accumulate=True)
        d_b = _reduce_like(g * d_da[idx], b_edge)
        return d_grad_out, d_a, None, d_b, None


class _NodeEdgeSumMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, a_node: torch.Tensor, idx: torch.Tensor, b_edge: torch.Tensor, dims: tuple[int, ...]
    ) -> torch.Tensor:
        ctx.save_for_backward(a_node, idx, b_edge)
        ctx.dims = dims
        return torch.sum(a_node[idx] * b_edge, dim=dims)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor, None]:
        a_node, idx, b_edge = ctx.saved_tensors
        da, db = _NodeEdgeSumMulBackwardFunction.apply(grad_out, a_node, idx, b_edge, ctx.dims)
        return da, None, db, None


def node_edge_sum_mul(
    a_node: torch.Tensor, idx: torch.Tensor, b_edge: torch.Tensor, dim: int | tuple[int, ...] = -1
) -> torch.Tensor:
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return _NodeEdgeSumMulFunction.apply(a_node, idx, b_edge, dims)


class _NodeMulIndexAddBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, grad_out: torch.Tensor, a_node: torch.Tensor, dst: torch.Tensor, b_edge: torch.Tensor, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(grad_out, a_node, dst, b_edge, src)
        g_e = grad_out[src]
        da = torch.zeros_like(a_node).index_put((dst,), _reduce_like(g_e * b_edge, a_node), accumulate=True)
        db = _reduce_like(g_e * a_node[dst], b_edge)
        return da, db

    @staticmethod
    def backward(
        ctx, d_da: torch.Tensor, d_db: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor, None]:
        grad_out, a_node, dst, b_edge, src = ctx.saved_tensors
        tmp = d_da[dst] * b_edge
        tmp.addcmul_(a_node[dst], d_db)
        d_grad_out = torch.zeros_like(grad_out).index_put((src,), tmp, accumulate=True)
        del tmp
        g_e = grad_out[src]
        d_a = torch.zeros_like(a_node).index_put((dst,), _reduce_like(g_e * d_db, a_node), accumulate=True)
        d_b = _reduce_like(g_e.mul_(d_da[dst]), b_edge)
        return d_grad_out, d_a, None, d_b, None


class _NodeMulIndexAddFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, a_node: torch.Tensor, dst: torch.Tensor, b_edge: torch.Tensor, src: torch.Tensor, M: int
    ) -> torch.Tensor:
        ctx.save_for_backward(a_node, dst, b_edge, src)
        prod = a_node[dst] * b_edge
        out = torch.zeros(M, *prod.shape[1:], device=prod.device, dtype=prod.dtype)
        return out.index_put((src,), prod, accumulate=True)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor, None, None]:
        a_node, dst, b_edge, src = ctx.saved_tensors
        da, db = _NodeMulIndexAddBackwardFunction.apply(grad_out, a_node, dst, b_edge, src)
        return da, None, db, None, None


def node_mul_index_add(
    a_node: torch.Tensor, dst: torch.Tensor, b_edge: torch.Tensor, src: torch.Tensor, M: int
) -> torch.Tensor:
    return _NodeMulIndexAddFunction.apply(a_node, dst, b_edge, src, M)


def sum_mul(a: torch.Tensor, b: torch.Tensor, dim: int | tuple[int, ...] = -1) -> torch.Tensor:
    if (_SINGLE_BWD_EVAL or (not torch.is_grad_enabled())) and max(a.numel(), b.numel()) <= 65536:
        return torch.sum(a * b, dim=dim)
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    if _kdot_3d_info(a, b, dims) is not None:
        return _KDot.apply(a, b, dims)
    return _SumMulFunction.apply(a, b, dims)



class _PerIrrepRMSNormSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, V, Q, gs, gv, gq, eps_s: float, eps_vq: float, linear_mix: float):
        ctx.save_for_backward(h, V, Q, gs, gv, gq)
        ctx.eps_s = float(eps_s)
        ctx.eps_vq = float(eps_vq)
        ctx.linear_mix = float(linear_mix)
        M, DS = h.shape
        CV = gv.numel()
        CQ = gq.numel()
        DV3 = 3 * CV
        DQ9 = 9 * CQ
        if M == 0:
            return h.clone(), V.clone(), Q.clone()
        h_c, v_c, q_c = h.contiguous(), V.contiguous(), Q.contiguous()
        ho = torch.empty_like(h_c)
        vo = torch.empty_like(v_c)
        qo = torch.empty_like(q_c)
        BLOCK_D = triton.next_power_of_2(max(DS, DV3, DQ9))
        _per_irrep_rms_fwd_kernel[(M, 3)](
            h_c, v_c, q_c, gs.contiguous(), gv.contiguous(), gq.contiguous(),
            ho, vo, qo,
            DS=DS, DV3=DV3, DQ9=DQ9, CV=CV, CQ=CQ,
            eps_s=ctx.eps_s, eps_vq=ctx.eps_vq, linear_mix=ctx.linear_mix,
            HAS_MIX=(ctx.linear_mix > 0.0), BLOCK_D=BLOCK_D,
        )
        return ho, vo, qo

    @staticmethod
    def backward(ctx, dh, dV, dQ):
        h, V, Q, gs, gv, gq = ctx.saved_tensors
        M, DS = h.shape
        CV = gv.numel()
        CQ = gq.numel()
        DV3 = 3 * CV
        DQ9 = 9 * CQ
        if M == 0:
            return torch.zeros_like(h), torch.zeros_like(V), torch.zeros_like(Q), None, None, None, None, None, None
        dh_c = (torch.zeros_like(h) if dh is None else dh).contiguous()
        dv_c = (torch.zeros_like(V) if dV is None else dV).contiguous()
        dq_c = (torch.zeros_like(Q) if dQ is None else dQ).contiguous()
        h_c, v_c, q_c = h.contiguous(), V.contiguous(), Q.contiguous()
        gh = torch.empty_like(h_c)
        gv_out = torch.empty_like(v_c)
        gq_out = torch.empty_like(q_c)
        BLOCK_D = triton.next_power_of_2(max(DS, DV3, DQ9))
        _per_irrep_rms_bwd1_kernel[(M, 3)](
            dh_c, dv_c, dq_c, h_c, v_c, q_c,
            gs.contiguous(), gv.contiguous(), gq.contiguous(),
            gh, gv_out, gq_out,
            DS=DS, DV3=DV3, DQ9=DQ9, CV=CV, CQ=CQ,
            eps_s=ctx.eps_s, eps_vq=ctx.eps_vq, linear_mix=ctx.linear_mix,
            HAS_MIX=(ctx.linear_mix > 0.0), BLOCK_D=BLOCK_D,
        )
        return gh, gv_out, gq_out, None, None, None, None, None, None


class _HeadAttnScaleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dfs, dfv, dfq, raw_filt, attn, head_col_idx, d_s: int, fv_dim: int, fq_dim: int):
        ctx.save_for_backward(dfs, dfv, dfq, raw_filt, attn, head_col_idx)
        ctx.dims = (d_s, fv_dim, fq_dim)
        E, D_TOT = raw_filt.shape
        H = attn.size(1)
        if _HAS_TRITON and raw_filt.is_cuda and raw_filt.dtype == torch.float32 and E > 0 and D_TOT <= 1024 and H <= 16:
            dfs_c = dfs.contiguous()
            dfv_c = dfv.contiguous()
            dfq_c = dfq.contiguous()
            rf_c = raw_filt.contiguous()
            at_c = attn.contiguous()
            draw = torch.empty_like(rf_c)
            dattn = torch.empty_like(at_c)
            _head_attn_scale_bwd1_kernel[(E,)](
                dfs_c, dfv_c, dfq_c, rf_c, at_c, head_col_idx,
                draw, dattn,
                D_TOT=D_TOT, D_S=d_s, FV_DIM=fv_dim, FQ_DIM=fq_dim, H=H,
                BLOCK_D=triton.next_power_of_2(D_TOT),
            )
            return draw, dattn
        dy = torch.cat([dfs, dfv, dfq], dim=-1)
        at_cols = attn.index_select(1, head_col_idx)
        draw = dy * at_cols
        dattn = torch.zeros_like(attn)
        dattn.index_add_(1, head_col_idx, dy * raw_filt)
        return draw, dattn

    @staticmethod
    def backward(ctx, u_raw, u_attn):
        dfs, dfv, dfq, raw_filt, attn, head_col_idx = ctx.saved_tensors
        d_s, fv_dim, fq_dim = ctx.dims
        dy = torch.cat([dfs, dfv, dfq], dim=-1)
        ur = torch.zeros_like(raw_filt) if u_raw is None else u_raw
        ua = torch.zeros_like(attn) if u_attn is None else u_attn
        at_cols = attn.index_select(1, head_col_idx)
        ua_cols = ua.index_select(1, head_col_idx)
        d_dy = ur * at_cols + raw_filt * ua_cols
        d_dfs, d_dfv, d_dfq = torch.split(d_dy, [d_s, fv_dim, fq_dim], dim=-1)
        d_raw = dy * ua_cols
        d_at = torch.zeros_like(attn)
        d_at.index_add_(1, head_col_idx, dy * ur)
        return d_dfs, d_dfv, d_dfq, d_raw, d_at, None, None, None, None


class _HeadAttnScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_filt, attn, head_col_idx, d_s: int, fv_dim: int, fq_dim: int):
        ctx.save_for_backward(raw_filt, attn, head_col_idx)
        ctx.dims = (d_s, fv_dim, fq_dim)
        E, D_TOT = raw_filt.shape
        H = attn.size(1)
        if _HAS_TRITON and raw_filt.is_cuda and raw_filt.dtype == torch.float32 and E > 0 and D_TOT <= 1024 and H <= 16:
            rf_c = raw_filt.contiguous()
            at_c = attn.contiguous()
            fs = torch.empty((E, d_s), device=raw_filt.device, dtype=raw_filt.dtype)
            fv = torch.empty((E, fv_dim), device=raw_filt.device, dtype=raw_filt.dtype)
            fq = torch.empty((E, fq_dim), device=raw_filt.device, dtype=raw_filt.dtype)
            _head_attn_scale_fwd_kernel[(E,)](
                rf_c, at_c, head_col_idx, fs, fv, fq,
                D_TOT=D_TOT, D_S=d_s, FV_DIM=fv_dim, FQ_DIM=fq_dim, H=H,
                BLOCK_D=triton.next_power_of_2(D_TOT),
            )
            return fs, fv, fq
        scaled = raw_filt * attn.index_select(1, head_col_idx)
        fs, fv, fq = torch.split(scaled, [d_s, fv_dim, fq_dim], dim=-1)
        return fs.contiguous(), fv.contiguous(), fq.contiguous()

    @staticmethod
    def backward(ctx, dfs, dfv, dfq):
        raw_filt, attn, head_col_idx = ctx.saved_tensors
        d_s, fv_dim, fq_dim = ctx.dims
        dfs_in = torch.zeros((raw_filt.size(0), d_s), device=raw_filt.device, dtype=raw_filt.dtype) if dfs is None else dfs
        dfv_in = torch.zeros((raw_filt.size(0), fv_dim), device=raw_filt.device, dtype=raw_filt.dtype) if dfv is None else dfv
        dfq_in = torch.zeros((raw_filt.size(0), fq_dim), device=raw_filt.device, dtype=raw_filt.dtype) if dfq is None else dfq
        if not torch.is_grad_enabled():
            draw, dattn = _HeadAttnScaleBwd.forward(
                _NOOP_CTX, dfs_in, dfv_in, dfq_in, raw_filt, attn, head_col_idx, d_s, fv_dim, fq_dim
            )
            return draw, dattn, None, None, None, None
        draw, dattn = _HeadAttnScaleBwd.apply(dfs_in, dfv_in, dfq_in, raw_filt, attn, head_col_idx, d_s, fv_dim, fq_dim)
        return draw, dattn, None, None, None, None


class _MsgHeadAttnScaleSingleBwd(torch.autograd.Function):
    """Fuses msg_head linear + head attention scaling in eval single-bwd without saving (E, 372) raw_filt."""

    @staticmethod
    def forward(ctx, swi_msg, msg_w, msg_b, attn, head_col_idx, d_s: int, fv_dim: int, fq_dim: int):
        ctx.save_for_backward(swi_msg, msg_w, msg_b, attn, head_col_idx)
        ctx.dims = (d_s, fv_dim, fq_dim)
        raw_filt = F.linear(swi_msg, msg_w, msg_b)
        E, D_TOT = raw_filt.shape
        H = attn.size(1)
        fs = torch.empty((E, d_s), device=raw_filt.device, dtype=raw_filt.dtype)
        fv = torch.empty((E, fv_dim), device=raw_filt.device, dtype=raw_filt.dtype)
        fq = torch.empty((E, fq_dim), device=raw_filt.device, dtype=raw_filt.dtype)
        if E > 0:
            _head_attn_scale_fwd_kernel[(E,)](
                raw_filt.contiguous(), attn.contiguous(), head_col_idx, fs, fv, fq,
                D_TOT=D_TOT, D_S=d_s, FV_DIM=fv_dim, FQ_DIM=fq_dim, H=H,
                BLOCK_D=triton.next_power_of_2(D_TOT),
            )
        return fs, fv, fq

    @staticmethod
    def backward(ctx, dfs, dfv, dfq):
        swi_msg, msg_w, msg_b, attn, head_col_idx = ctx.saved_tensors
        d_s, fv_dim, fq_dim = ctx.dims
        E = swi_msg.size(0)
        dev, dt = swi_msg.device, swi_msg.dtype
        if E == 0:
            return torch.zeros_like(swi_msg), None, None, torch.zeros_like(attn), None, None, None, None
        raw_filt = F.linear(swi_msg, msg_w, msg_b)
        dfs_in = torch.zeros((E, d_s), device=dev, dtype=dt) if dfs is None else dfs.contiguous()
        dfv_in = torch.zeros((E, fv_dim), device=dev, dtype=dt) if dfv is None else dfv.contiguous()
        dfq_in = torch.zeros((E, fq_dim), device=dev, dtype=dt) if dfq is None else dfq.contiguous()
        D_TOT = raw_filt.size(1)
        H = attn.size(1)
        draw = torch.empty_like(raw_filt)
        dattn = torch.empty_like(attn)
        _head_attn_scale_bwd1_kernel[(E,)](
            dfs_in, dfv_in, dfq_in, raw_filt.contiguous(), attn.contiguous(), head_col_idx,
            draw, dattn,
            D_TOT=D_TOT, D_S=d_s, FV_DIM=fv_dim, FQ_DIM=fq_dim, H=H,
            BLOCK_D=triton.next_power_of_2(D_TOT),
        )
        del raw_filt
        dswi = F.linear(draw, msg_w.t())
        return dswi, None, None, dattn, None, None, None, None


class _L1FiveBasisScatterSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u_soft, prec_d, vn_small, qj_u, B_next, fv_scaled, graph: SplatGraphCSR, Ev: int, Eq: int, Db: int):
        ctx.save_for_backward(u_soft, prec_d, vn_small, qj_u, B_next, fv_scaled)
        ctx.graph = graph
        ctx.dims = (Ev, Eq, Db)
        M = graph.M
        E = u_soft.size(0)
        C_TOT = 4 * Ev + Db
        if E == 0 or M == 0:
            return torch.zeros((M, 3, C_TOT), device=u_soft.device, dtype=u_soft.dtype)
        out = torch.empty((M, 3, C_TOT), device=u_soft.device, dtype=u_soft.dtype)
        _l1_5basis_fwd_kernel[(M, 3)](
            u_soft.contiguous(), prec_d.contiguous(),
            vn_small, vn_small.stride(0), vn_small.stride(1), vn_small.stride(2),
            qj_u.contiguous(), B_next.contiguous(), fv_scaled.contiguous(),
            graph.src_ptr, graph.dst, out,
            EV=Ev, EQ=Eq, DB=Db, C_TOT=C_TOT, BLOCK_C=triton.next_power_of_2(C_TOT),
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        u_soft, prec_d, vn_small, qj_u, B_next, fv_scaled = ctx.saved_tensors
        graph = ctx.graph
        Ev, Eq, Db = ctx.dims
        M = graph.M
        E = u_soft.size(0)
        C_TOT = 4 * Ev + Db
        if E == 0 or M == 0:
            return (
                torch.zeros_like(u_soft), torch.zeros_like(prec_d), torch.zeros_like(vn_small),
                torch.zeros_like(qj_u), torch.zeros_like(B_next), torch.zeros_like(fv_scaled),
                None, None, None, None,
            )
        g_c = grad_out.contiguous()
        fv_c = fv_scaled.contiguous()
        du = torch.empty_like(u_soft, memory_format=torch.contiguous_format)
        dp = torch.empty_like(prec_d, memory_format=torch.contiguous_format)
        dqj = torch.empty_like(qj_u, memory_format=torch.contiguous_format)
        db = torch.empty_like(B_next, memory_format=torch.contiguous_format)
        dfv = torch.empty_like(fv_c)
        dvn = torch.empty_like(vn_small, memory_format=torch.contiguous_format)
        _l1_5basis_bwd_edge_kernel[(E,)](
            g_c, u_soft.contiguous(), prec_d.contiguous(),
            vn_small, vn_small.stride(0), vn_small.stride(1), vn_small.stride(2),
            qj_u.contiguous(), B_next.contiguous(), fv_c,
            graph.src, graph.dst,
            du, dp, dqj, db, dfv,
            EV=Ev, EQ=Eq, REM=(Ev - Eq), DB=Db, C_TOT=C_TOT, BLOCK_C=triton.next_power_of_2(C_TOT),
        )
        _l1_5basis_bwd_dvn_kernel[(M, 3)](
            g_c, fv_c, graph.src, graph.dst_ptr, graph.dst_perm, dvn,
            EV=Ev, C_TOT=C_TOT, BLOCK_EV=triton.next_power_of_2(Ev),
        )
        return du, dp, dvn, dqj, db, dfv, None, None, None, None


class _EdgeSPDOverlapSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Sigma: torch.Tensor, d_mu: torch.Tensor, u_soft: torch.Tensor, graph: SplatGraphCSR, has_overlap: bool):
        ctx.save_for_backward(Sigma, d_mu, u_soft)
        ctx.graph = graph
        ctx.has_overlap = has_overlap
        E = d_mu.size(0)
        dev, dt = d_mu.device, d_mu.dtype
        prec_d = torch.empty((E, 3), device=dev, dtype=dt)
        tr_S = torch.empty((E,), device=dev, dtype=dt)
        stri = torch.empty((E,), device=dev, dtype=dt)
        strj = torch.empty((E,), device=dev, dtype=dt)
        if has_overlap:
            ldet = torch.empty((E,), device=dev, dtype=dt)
            em = torch.empty((E,), device=dev, dtype=dt)
            iov = torch.empty((E,), device=dev, dtype=dt)
            cov = torch.empty((E,), device=dev, dtype=dt)
        else:
            ldet = torch.empty(0, device=dev, dtype=dt)
            em = torch.empty(0, device=dev, dtype=dt)
            iov = torch.empty(0, device=dev, dtype=dt)
            cov = torch.empty(0, device=dev, dtype=dt)
        if E > 0:
            _edge_spd_overlap_fwd_kernel[(triton.cdiv(E, 128),)](
                Sigma.contiguous(), d_mu.contiguous(), u_soft.contiguous(),
                graph.src, graph.dst,
                prec_d, ldet, tr_S, stri, strj, em, iov, cov,
                E, HAS_OVERLAP=has_overlap, BLOCK=128,
            )
        return prec_d, ldet, tr_S, stri, strj, em, iov, cov

    @staticmethod
    def backward(ctx, gp, gldet, gtr, gstri, gstrj, gem, giov, gcov):
        Sigma, d_mu, u_soft = ctx.saved_tensors
        graph = ctx.graph
        has_overlap = ctx.has_overlap
        E = d_mu.size(0)
        M = graph.M
        dev, dt = d_mu.device, d_mu.dtype
        if E == 0:
            return torch.zeros_like(Sigma), torch.zeros_like(d_mu), torch.zeros_like(u_soft), None, None
        z1 = lambda g: (torch.zeros((E,), device=dev, dtype=dt) if g is None else g.contiguous())
        gp_c = torch.zeros((E, 3), device=dev, dtype=dt) if gp is None else gp.contiguous()
        gtr_c = z1(gtr)
        gstri_c = z1(gstri)
        gstrj_c = z1(gstrj)
        if has_overlap:
            gldet_c, gem_c, giov_c, gcov_c = z1(gldet), z1(gem), z1(giov), z1(gcov)
        else:
            gldet_c = gem_c = giov_c = gcov_c = gtr_c
        dSi = torch.empty((E, 9), device=dev, dtype=dt)
        dSj = torch.empty((E, 9), device=dev, dtype=dt)
        dd = torch.empty((E, 3), device=dev, dtype=dt)
        du = torch.empty((E, 3), device=dev, dtype=dt)
        _edge_spd_overlap_bwd1_kernel[(triton.cdiv(E, 128),)](
            gp_c, gldet_c, gtr_c, gstri_c, gstrj_c, gem_c, giov_c, gcov_c,
            Sigma.contiguous(), d_mu.contiguous(), u_soft.contiguous(),
            graph.src, graph.dst,
            dSi, dSj, dd, du,
            E, HAS_OVERLAP=has_overlap, BLOCK=128,
        )
        dSigma = (
            triton_csr_seg_sum(dSi, graph.src, graph.src_ptr, None, M)
            + triton_csr_seg_sum(dSj, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        ).view(M, 3, 3)
        return dSigma, dd, du, None, None


def spatial_hash_splat_csr(
    pos: torch.Tensor,
    batch_id: torch.Tensor,
    B: int,
    r_list: float,
    movable_mask: torch.Tensor | None = None,
    max_shift: float = 0.0,
    r_base: float | None = None,
) -> SplatGraphCSR:
    """Builds exact CSR neighbor graph in O(M) via a 32x32x32 modular GPU linked-cell hash map."""
    M = pos.size(0)
    dev = pos.device
    if M == 0:
        z_ptr = torch.zeros(1, device=dev, dtype=torch.int32)
        empty = torch.empty(0, device=dev, dtype=torch.long)
        return SplatGraphCSR(empty, empty, 0, z_ptr, z_ptr, torch.empty(0, device=dev, dtype=torch.int32), True)
    use_role = movable_mask is not None and max_shift > 0.0 and r_base is not None and r_list < 1e5
    cell_size = max(float(r_base) + 2.0 * float(max_shift), 1e-3) if use_role else max(float(r_list), 1e-3)
    inv_cell = 1.0 / (cell_size * 1.001 + 1e-4)
    head = torch.full((B * 32768,), -1, device=dev, dtype=torch.int32)
    nxt = torch.empty((M,), device=dev, dtype=torch.int32)
    pos_c = pos.contiguous()
    batch_c = batch_id.contiguous()
    _hash_insert_kernel[(triton.cdiv(M, 128),)](pos_c, batch_c, head, nxt, inv_cell, M, BLOCK=128)
    deg = torch.empty((M,), device=dev, dtype=torch.int32)
    sh_ptr = movable_mask.contiguous() if use_role else pos_c
    rb_val = float(r_base) if use_role else 0.0
    _hash_count_kernel[(M,)](
        pos_c, batch_c, sh_ptr, head, nxt, deg,
        inv_cell, float(r_list * r_list), rb_val, float(max_shift),
        USE_ROLE_BOUND=use_role, num_warps=1,
    )
    src_ptr = torch.zeros((M + 1,), device=dev, dtype=torch.int32)
    torch.cumsum(deg, dim=0, dtype=torch.int32, out=src_ptr[1:])
    E = int(src_ptr[-1].item())
    if E == 0:
        empty = torch.empty(0, device=dev, dtype=torch.long)
        return SplatGraphCSR(empty, empty, M, src_ptr, src_ptr, torch.empty(0, device=dev, dtype=torch.int32), True)
    keys = torch.empty((E,), device=dev, dtype=torch.int64)
    _hash_fill_kernel[(M,)](
        pos_c, batch_c, sh_ptr, head, nxt, src_ptr, keys,
        inv_cell, float(r_list * r_list), rb_val, float(max_shift),
        USE_ROLE_BOUND=use_role, num_warps=1,
    )
    keys_sorted = torch.sort(keys)[0]
    src = keys_sorted >> 24
    dst32 = (keys_sorted & 0xFFFFFF).to(torch.int32)
    dst = dst32.to(torch.long)
    m_range32 = torch.arange(M + 1, device=dev, dtype=torch.int32)
    dst_sorted32, dst_perm64 = torch.sort(dst32)
    dst_ptr = torch.searchsorted(dst_sorted32, m_range32, right=False).to(torch.int32)
    return SplatGraphCSR(src, dst, M, src_ptr, dst_ptr, dst_perm64.to(torch.int32), True)


class _FastLinearEval(torch.autograd.Function):
    """Single-backward GEMM + bias bypassing cublasLt addmm epilogue regression without saving x."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, wt_cached: torch.Tensor | None):
        ctx.weight = weight
        ctx.in_shape = x.shape
        x2d = x.reshape(-1, x.size(-1))
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        wt = weight.t() if wt_cached is None else wt_cached
        out = torch.mm(x2d, wt)
        if bias is not None:
            out.add_(bias)
        return out.view(*x.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g2d = grad_out.reshape(-1, grad_out.size(-1))
        if g2d.stride(-1) != 1:
            g2d = g2d.contiguous()
        dx = torch.mm(g2d, ctx.weight).view(ctx.in_shape)
        return dx, None, None, None


def _linear_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    wt_cached: torch.Tensor | None = None,
) -> torch.Tensor:
    if _SINGLE_BWD_EVAL and x.is_cuda and x.dtype == torch.float32 and weight.dtype == torch.float32 and x.numel() > 0:
        return _FastLinearEval.apply(x, weight, bias, wt_cached)
    return F.linear(x, weight, bias)


def _seq_silu_mlp(mlp: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    if _SINGLE_BWD_EVAL and x.is_cuda and x.dtype == torch.float32 and len(mlp) == 3:
        h = F.silu(_linear_fast(x, mlp[0].weight, mlp[0].bias))
        return _linear_fast(h, mlp[2].weight, mlp[2].bias)
    return mlp(x)


class _ChunkSwiGLUSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if x.stride(-1) != 1:
            x = x.contiguous()
        ctx.save_for_backward(x)
        R, D2 = x.shape
        D = D2 // 2
        y = torch.empty((R, D), device=x.device, dtype=x.dtype)
        if R > 0 and D > 0:
            BLOCK_D = min(triton.next_power_of_2(D), 256)
            _chunk_swiglu_fwd_kernel[(R, triton.cdiv(D, BLOCK_D))](x, x.stride(0), y, D=D, BLOCK_D=BLOCK_D)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        R, D2 = x.shape
        D = D2 // 2
        if R == 0 or D == 0:
            return torch.zeros_like(x)
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        dx = torch.empty((R, D2), device=x.device, dtype=x.dtype)
        BLOCK_D = min(triton.next_power_of_2(D), 256)
        _chunk_swiglu_bwd1_kernel[(R, triton.cdiv(D, BLOCK_D))](
            dy, dy.stride(0), x, x.stride(0), dx, D=D, BLOCK_D=BLOCK_D
        )
        return dx


def _chunk_swiglu_eval(x: torch.Tensor) -> torch.Tensor:
    if _SINGLE_BWD_EVAL and _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and x.ndim == 2:
        return _ChunkSwiGLUSingleBwd.apply(x)
    g, v = x.chunk(2, dim=-1)
    return fused_swiglu(g, v)


def _rbf_eval_cache(rbf: Any) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    key = (
        rbf.raw_alpha.device,
        float(rbf.d_eff_max),
        float(rbf.r0),
        rbf.raw_alpha.data_ptr(),
        rbf.raw_alpha._version,
        rbf.exp_centers.data_ptr(),
        rbf.exp_centers._version,
        rbf.raw_exp_betas.data_ptr(),
        rbf.raw_exp_betas._version,
        rbf.raw_sinc_freqs.data_ptr(),
        rbf.raw_sinc_freqs._version,
    )
    cached = getattr(rbf, "_eval_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with torch.no_grad():
        alpha = float((F.softplus(rbf.raw_alpha.float()) + 0.15).item())
        centers = rbf.exp_centers.detach().float().contiguous()
        betas = (F.softplus(rbf.raw_exp_betas.detach().float()) + 0.5).contiguous()
        freqs = (F.softplus(rbf.raw_sinc_freqs.detach().float()) + 0.25).contiguous()
        val = (alpha, centers, betas, freqs, 1.0 / rbf.d_eff_max, float(rbf.r0))
    object.__setattr__(rbf, "_eval_cache", (key, val))
    return val


class _DsqOnlyRBFSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, d_sq: torch.Tensor, rbf_mod: Any):
        d_sq_c = d_sq.contiguous()
        ctx.save_for_backward(d_sq_c)
        alpha, centers, betas, freqs, inv_dem, r0_c = _rbf_eval_cache(rbf_mod)
        ctx.rbf_vals = (alpha, centers, betas, freqs, inv_dem, r0_c, rbf_mod.n_exp)
        E = d_sq_c.numel()
        H = rbf_mod.n_exp
        rbf = torch.empty((E, 2 * H), device=d_sq.device, dtype=d_sq.dtype)
        env = torch.empty((E,), device=d_sq.device, dtype=d_sq.dtype)
        if E > 0:
            _dsq_only_rbf_fwd_kernel[(E,)](
                d_sq_c, centers, betas, freqs, alpha, inv_dem, r0_c,
                rbf, env, H=H, BLOCK_H=triton.next_power_of_2(H), num_warps=1,
            )
        return rbf, env

    @staticmethod
    def backward(ctx, grbf: torch.Tensor | None, genv: torch.Tensor | None):
        (d_sq_c,) = ctx.saved_tensors
        alpha, centers, betas, freqs, inv_dem, r0_c, H = ctx.rbf_vals
        E = d_sq_c.numel()
        if E == 0:
            return torch.zeros_like(d_sq_c), None
        grbf_c = torch.zeros((E, 2 * H), device=d_sq_c.device, dtype=d_sq_c.dtype) if grbf is None else grbf.contiguous()
        has_genv = genv is not None
        genv_c = genv.contiguous() if has_genv else grbf_c
        ddsq = torch.empty_like(d_sq_c)
        _dsq_only_rbf_bwd_kernel[(E,)](
            grbf_c, genv_c, has_genv,
            d_sq_c, centers, betas, freqs, alpha, inv_dem, r0_c,
            ddsq, H=H, BLOCK_H=triton.next_power_of_2(H), num_warps=1,
        )
        return ddsq, None


class _EdgeKinematicsRBFSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu: torch.Tensor, graph: SplatGraphCSR, r0_edge: torch.Tensor | float, rbf_mod: Any):
        E = graph.src.numel()
        dev, dt = mu.device, mu.dtype
        H = rbf_mod.n_exp
        alpha, centers, betas, freqs, inv_dem, r0_c = _rbf_eval_cache(rbf_mod)
        r0_is_tensor = isinstance(r0_edge, torch.Tensor)
        r0_t = r0_edge.contiguous() if r0_is_tensor else centers
        r0_val = r0_c if r0_is_tensor else float(r0_edge)
        d_mu = torch.empty((E, 3), device=dev, dtype=dt)
        d_sq = torch.empty((E,), device=dev, dtype=dt)
        d_soft = torch.empty((E,), device=dev, dtype=dt)
        d_eff = torch.empty((E,), device=dev, dtype=dt)
        u_soft = torch.empty((E, 3), device=dev, dtype=dt)
        u_nsq = torch.empty((E,), device=dev, dtype=dt)
        rbf = torch.empty((E, 2 * H), device=dev, dtype=dt)
        env = torch.empty((E,), device=dev, dtype=dt)
        if E > 0:
            _edge_kinematics_rbf_fwd_kernel[(E,)](
                mu.contiguous(), graph.src, graph.dst, r0_t,
                centers, betas, freqs, alpha, inv_dem, r0_val,
                d_mu, d_sq, d_soft, d_eff, u_soft, u_nsq, rbf, env,
                H=H, R0_IS_TENSOR=r0_is_tensor, BLOCK_H=triton.next_power_of_2(H), num_warps=1,
            )
        ctx.save_for_backward(d_mu, d_sq, r0_t)
        ctx.graph = graph
        ctx.meta = (alpha, centers, betas, freqs, inv_dem, r0_val, H, r0_is_tensor)
        return d_mu, d_sq, d_soft, d_eff, u_soft, u_nsq, rbf, env

    @staticmethod
    def backward(ctx, gdmu, gdsq, gdsoft, gdeff, gusoft, gunsq, grbf, genv):
        d_mu, d_sq, r0_t = ctx.saved_tensors
        graph = ctx.graph
        alpha, centers, betas, freqs, inv_dem, r0_val, H, r0_is_tensor = ctx.meta
        E = d_sq.numel()
        M = graph.M
        dev, dt = d_sq.device, d_sq.dtype
        if E == 0:
            return torch.zeros((M, 3), device=dev, dtype=dt), None, None, None
        z1 = None
        def _c1(g):
            nonlocal z1
            if g is not None:
                return g.contiguous()
            if z1 is None:
                z1 = torch.zeros((E,), device=dev, dtype=dt)
            return z1

        gdmu_c = torch.zeros((E, 3), device=dev, dtype=dt) if gdmu is None else gdmu.contiguous()
        gusoft_c = torch.zeros((E, 3), device=dev, dtype=dt) if gusoft is None else gusoft.contiguous()
        grbf_c = torch.zeros((E, 2 * H), device=dev, dtype=dt) if grbf is None else grbf.contiguous()
        ddmu = torch.empty((E, 3), device=dev, dtype=dt)
        _edge_kinematics_rbf_bwd_kernel[(E,)](
            gdmu_c, _c1(gdsq), _c1(gdsoft), _c1(gdeff), gusoft_c, _c1(gunsq), grbf_c, _c1(genv),
            d_mu, d_sq, r0_t,
            centers, betas, freqs, alpha, inv_dem, r0_val,
            ddmu, H=H, R0_IS_TENSOR=r0_is_tensor, BLOCK_H=triton.next_power_of_2(H), num_warps=1,
        )
        gmu = (
            triton_csr_seg_sum(ddmu, graph.src, graph.src_ptr, None, M)
            - triton_csr_seg_sum(ddmu, graph.dst, graph.dst_ptr, graph.dst_perm, M)
        )
        return gmu, None, None, None


class _FusedGeom34BodySingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        ve_all: torch.Tensor,
        qe_all: torch.Tensor,
        Bn: torch.Tensor,
        B_edge: torch.Tensor,
        u_soft: torch.Tensor,
        d_sq: torch.Tensor,
        d_soft_len: torch.Tensor,
        u_nsq_1d: torch.Tensor,
        iov: torch.Tensor,
        em: torch.Tensor,
        ldet: torch.Tensor,
        stri: torch.Tensor,
        strj: torch.Tensor,
        cov: torch.Tensor,
        tr_s: torch.Tensor,
        rbf_e: torch.Tensor,
        tau_sq: torch.Tensor,
        graph: SplatGraphCSR,
        has_overlap: bool,
    ):
        ve_c = ve_all.contiguous()
        qe_c = qe_all.contiguous()
        bn_c = Bn.contiguous()
        be_c = B_edge.contiguous()
        u_c = u_soft.contiguous()
        dsq_c = d_sq.contiguous()
        dsoft_c = d_soft_len.contiguous()
        unsq_c = u_nsq_1d.contiguous()
        stri_c = stri.contiguous()
        strj_c = strj.contiguous()
        tr_c = tr_s.contiguous()
        rbf_c = rbf_e.contiguous()
        if has_overlap:
            iov_c, em_c, ldet_c, cov_c = iov.contiguous(), em.contiguous(), ldet.contiguous(), cov.contiguous()
        else:
            iov_c = em_c = ldet_c = cov_c = stri_c

        E = dsq_c.numel()
        dev, dt = dsq_c.device, dsq_c.dtype
        d_geom = (6 if has_overlap else 0) + 264
        e_geom = torch.empty((E, d_geom), device=dev, dtype=dt)
        qi_u = torch.empty((E, 3, 16), device=dev, dtype=dt)
        qj_u = torch.empty((E, 3, 16), device=dev, dtype=dt)
        if E > 0:
            _geom_34body_fwd_kernel[(E,)](
                ve_c, qe_c, bn_c, be_c,
                u_c, dsq_c, dsoft_c, unsq_c,
                iov_c, em_c, ldet_c, stri_c, strj_c, cov_c, tr_c,
                rbf_c, tau_sq, graph.src, graph.dst,
                e_geom, qi_u, qj_u,
                HAS_OVERLAP=has_overlap, num_warps=1,
            )
        ctx.save_for_backward(ve_c, qe_c, bn_c, be_c, u_c, dsq_c, dsoft_c, unsq_c, stri_c, strj_c, tr_c, tau_sq)
        ctx.graph = graph
        ctx.has_overlap = has_overlap
        return e_geom, qi_u, qj_u

    @staticmethod
    def backward(ctx, ge, gqiu, gqju):
        ve_c, qe_c, bn_c, be_c, u_c, dsq_c, dsoft_c, unsq_c, stri_c, strj_c, tr_c, tau_sq = ctx.saved_tensors
        graph = ctx.graph
        has_overlap = ctx.has_overlap
        E = dsq_c.numel()
        dev, dt = dsq_c.device, dsq_c.dtype
        dve = torch.zeros_like(ve_c)
        dqe = torch.zeros_like(qe_c)
        if E == 0:
            z_ov = torch.zeros_like(stri_c) if has_overlap else None
            return (
                dve, dqe, torch.zeros_like(bn_c), torch.zeros_like(be_c),
                torch.zeros_like(u_c), torch.zeros_like(dsq_c), torch.zeros_like(dsoft_c), torch.zeros_like(unsq_c),
                z_ov, z_ov, z_ov, torch.zeros_like(stri_c), torch.zeros_like(strj_c), z_ov, torch.zeros_like(tr_c),
                torch.zeros((0, 32), device=dev, dtype=dt), None, None, None,
            )
        ge_c = ge.contiguous()
        gqiu_c = torch.zeros((E, 3, 16), device=dev, dtype=dt) if gqiu is None else gqiu.contiguous()
        gqju_c = torch.zeros((E, 3, 16), device=dev, dtype=dt) if gqju is None else gqju.contiguous()
        dbn = torch.empty_like(bn_c)
        dbe = torch.empty_like(be_c)
        du = torch.empty_like(u_c)
        ddsq = torch.empty_like(dsq_c)
        ddsoft = torch.empty_like(dsoft_c)
        dunsq = torch.empty_like(unsq_c)
        dstri = torch.empty_like(stri_c)
        dstrj = torch.empty_like(strj_c)
        dtr = torch.empty_like(tr_c)
        drbf = torch.empty((E, 32), device=dev, dtype=dt)
        if has_overlap:
            diov = torch.empty_like(stri_c)
            dem = torch.empty_like(stri_c)
            dldet = torch.empty_like(stri_c)
            dcov = torch.empty_like(stri_c)
        else:
            diov = dem = dldet = dcov = dstri
        _geom_34body_bwd_kernel[(E,)](
            ge_c, gqiu_c, gqju_c,
            ve_c, qe_c, bn_c, be_c,
            u_c, dsq_c, dsoft_c, unsq_c,
            stri_c, strj_c, tr_c, tau_sq, graph.src, graph.dst,
            dve, dqe, dbn, dbe,
            du, ddsq, ddsoft, dunsq,
            diov, dem, dldet, dstri, dstrj, dcov, dtr, drbf,
            HAS_OVERLAP=has_overlap, num_warps=1,
        )
        if not has_overlap:
            diov = dem = dldet = dcov = None
        return (
            dve, dqe, dbn, dbe, du, ddsq, ddsoft, dunsq,
            diov, dem, dldet, dstri, dstrj, dcov, dtr, drbf,
            None, None, None,
        )


class _FusedHTRBUpdateSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        g_bgate: torch.Tensor,
        wn_bgate: torch.Tensor,
        env_e: torch.Tensor,
        u_soft: torch.Tensor,
        ve_all: torch.Tensor,
        qi_u: torch.Tensor,
        qj_u: torch.Tensor,
        B_edge: torch.Tensor,
        w_b_out: torch.Tensor,
        wt_b_out: torch.Tensor,
        graph: SplatGraphCSR,
    ):
        E = u_soft.size(0)
        dev, dt = u_soft.device, u_soft.dtype
        env_c = env_e.contiguous()
        u_c = u_soft.contiguous()
        ve_c = ve_all.contiguous()
        qiu_c = qi_u.contiguous()
        qju_c = qj_u.contiguous()
        be_c = B_edge.contiguous()
        if g_bgate.stride(-1) != 1:
            g_bgate = g_bgate.contiguous()
        if wn_bgate.stride(-1) != 1:
            wn_bgate = wn_bgate.contiguous()
        raw_bg = torch.empty((E, 64), device=dev, dtype=dt)
        db_out = torch.empty((E, 3, 16), device=dev, dtype=dt)
        b_next = torch.empty((E, 3, 16), device=dev, dtype=dt)
        if E > 0:
            _htr_b_tiled_fwd_kernel[(triton.cdiv(E, 64),)](
                g_bgate, g_bgate.stride(0), wn_bgate, wn_bgate.stride(0), env_c,
                u_c, ve_c, qiu_c, qju_c, be_c, wt_b_out,
                graph.src, graph.dst, raw_bg, db_out, b_next,
                E, BM=64, num_warps=4,
            )
        ctx.save_for_backward(raw_bg, env_c, u_c, ve_c, qiu_c, qju_c, w_b_out)
        ctx.graph = graph
        return db_out, b_next

    @staticmethod
    def backward(ctx, gdb: torch.Tensor | None, gbn: torch.Tensor | None):
        raw_bg, env_c, u_c, ve_c, qiu_c, qju_c, w_b_out = ctx.saved_tensors
        graph = ctx.graph
        E = u_c.size(0)
        dev, dt = u_c.device, u_c.dtype
        dve = torch.zeros_like(ve_c)
        if E == 0:
            z_bg = torch.zeros((0, 64), device=dev, dtype=dt)
            z_q = torch.zeros_like(qiu_c)
            return z_bg, z_bg, torch.zeros_like(env_c), torch.zeros_like(u_c), dve, z_q, z_q, z_q, None, None, None
        gbn_c = torch.zeros((E, 3, 16), device=dev, dtype=dt) if gbn is None else gbn.contiguous()
        has_gdb = gdb is not None
        gdb_c = gdb.contiguous() if has_gdb else gbn_c
        dg_bg = torch.empty((E, 64), device=dev, dtype=dt)
        denv = torch.empty_like(env_c)
        du = torch.empty_like(u_c)
        dqij = torch.empty_like(qiu_c)
        dbedge = torch.empty((E, 3, 16), device=dev, dtype=dt)
        _htr_b_tiled_bwd_kernel[(triton.cdiv(E, 64),)](
            gdb_c, gbn_c, has_gdb,
            raw_bg, env_c,
            u_c, ve_c, qiu_c, qju_c, w_b_out,
            graph.src, graph.dst,
            dg_bg, denv, du, dve, dqij, dbedge,
            E, BM=64, num_warps=4,
        )
        return dg_bg, dg_bg, denv, du, dve, dqij, dqij, dbedge, None, None, None


class _FusedGraphonAttnSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qk_unscaled: torch.Tensor,
        g_attn: torch.Tensor,
        wn_attn: torch.Tensor,
        d_eff_edge: torch.Tensor,
        env_e: torch.Tensor,
        self_bias_lin: torch.Tensor,
        self_bias_add: torch.Tensor,
        head_decay: torch.Tensor,
        graph: SplatGraphCSR,
        scale: float,
    ):
        E, H = qk_unscaled.shape
        M = graph.M
        dev, dt = qk_unscaled.device, qk_unscaled.dtype
        qk_c = qk_unscaled.contiguous()
        if g_attn.stride(-1) != 1:
            g_attn = g_attn.contiguous()
        if wn_attn.stride(-1) != 1:
            wn_attn = wn_attn.contiguous()
        if self_bias_lin.stride(-1) != 1:
            self_bias_lin = self_bias_lin.contiguous()
        deff_c = d_eff_edge.contiguous()
        env_c = env_e.contiguous()
        x_raw = torch.empty((E, H), device=dev, dtype=dt)
        num = torch.empty((E, H), device=dev, dtype=dt)
        attn = torch.empty((E, H), device=dev, dtype=dt)
        inv_den = torch.empty((M, H), device=dev, dtype=dt)
        if E > 0:
            _graphon_attn_num_fwd_kernel[(E,)](
                qk_c, g_attn, g_attn.stride(0), wn_attn, wn_attn.stride(0),
                deff_c, head_decay, env_c, x_raw, num, H=H, scale=scale, num_warps=1,
            )
        if M > 0:
            _graphon_attn_norm_fwd_kernel[(M,)](
                num, self_bias_lin, self_bias_lin.stride(0), self_bias_add,
                graph.src_ptr, attn, inv_den, H=H, num_warps=1,
            )
        ctx.save_for_backward(attn, inv_den, x_raw, deff_c, self_bias_lin.contiguous(), self_bias_add, head_decay)
        ctx.graph = graph
        ctx.scale = scale
        return attn

    @staticmethod
    def backward(ctx, gattn: torch.Tensor):
        attn, inv_den, x_raw, deff_c, sb_c, sb_add, head_decay = ctx.saved_tensors
        graph = ctx.graph
        scale = ctx.scale
        E, H = attn.shape
        M = graph.M
        dev, dt = attn.device, attn.dtype
        dsbias = torch.zeros((M, H), device=dev, dtype=dt)
        if E == 0 or M == 0:
            z_e = torch.zeros((E, H), device=dev, dtype=dt)
            z_1 = torch.zeros((E,), device=dev, dtype=dt)
            return z_e, z_e, z_e, z_1, z_1, dsbias, None, None, None, None
        gat_c = gattn.contiguous()
        dot_sum = torch.empty((M, H), device=dev, dtype=dt)
        _graphon_attn_bwd_node_kernel[(M,)](
            gat_c, attn, inv_den, sb_c, sb_c.stride(0), sb_add, graph.src_ptr,
            dot_sum, dsbias, H=H, num_warps=1,
        )
        dqk = torch.empty((E, H), device=dev, dtype=dt)
        dga = torch.empty((E, H), device=dev, dtype=dt)
        ddeff = torch.empty((E,), device=dev, dtype=dt)
        denv = torch.empty((E,), device=dev, dtype=dt)
        _graphon_attn_bwd_edge_kernel[(E,)](
            gat_c, attn, inv_den, dot_sum,
            x_raw, deff_c, head_decay, graph.src,
            dqk, dga, ddeff, denv, H=H, scale=scale, num_warps=1,
        )
        return dqk, dga, dga, ddeff, denv, dsbias, None, None, None, None


class _AlgebraicMsgHeadAttnSingleBwd(torch.autograd.Function):
    """Fuses msg_head GEMM + head attention scaling with exact algebraic per-head backward (0 saved raw_filt)."""

    @staticmethod
    def forward(
        ctx,
        swi_msg: torch.Tensor,
        attn: torch.Tensor,
        wt_c: torch.Tensor,
        b_c: torch.Tensor,
        head_col_idx: torch.Tensor,
        w_perm: torch.Tensor,
        b_perm: torch.Tensor,
        col_perm: torch.Tensor,
        eg_d: torch.Tensor,
        ev_d: torch.Tensor,
        nq_d: torch.Tensor,
        nk_d: torch.Tensor,
        nv_d: torch.Tensor,
        graph: SplatGraphCSR,
        d_s: int,
        fv_dim: int,
        fq_dim: int,
    ):
        swi_c = swi_msg.contiguous()
        at_c = attn.contiguous()
        E, D_IN = swi_c.shape
        D_TOT = d_s + fv_dim + fq_dim
        H = at_c.size(1)
        dev, dt = swi_c.device, swi_c.dtype
        fs = torch.empty((E, d_s), device=dev, dtype=dt)
        fv = torch.empty((E, fv_dim), device=dev, dtype=dt)
        fq = torch.empty((E, fq_dim), device=dev, dtype=dt)
        if E > 0:
            BM = 128 if E >= 2048 else 64
            BN = 64
            grid_f = (triton.cdiv(E, BM) * triton.cdiv(D_TOT, BN),)
            _alg_msg_head_fwd_kernel[grid_f](
                swi_c, wt_c, b_c, at_c, head_col_idx,
                fs, fv, fq,
                E, D_IN=D_IN, D_TOT=D_TOT, D_S=d_s, FV_DIM=fv_dim, FQ_DIM=fq_dim,
                H=H, BM=BM, BN=BN, BK=32, num_warps=4,
            )
        recompute = E >= 300000
        ctx.recompute = recompute
        ctx.dims = (d_s, fv_dim, fq_dim, D_IN)
        if recompute:
            ctx.save_for_backward(at_c, w_perm, b_perm, col_perm, eg_d, ev_d, nq_d, nk_d, nv_d)
            ctx.graph = graph
        else:
            ctx.save_for_backward(swi_c, at_c, w_perm, b_perm, col_perm)
        return fs, fv, fq

    @staticmethod
    def backward(ctx, dfs, dfv, dfq):
        d_s, fv_dim, fq_dim, D_IN = ctx.dims
        if ctx.recompute:
            at_c, w_perm, b_perm, col_perm, eg_d, ev_d, nq_d, nk_d, nv_d = ctx.saved_tensors
            graph = ctx.graph
            E = at_c.size(0)
            swi_c = torch.empty((E, D_IN), device=at_c.device, dtype=at_c.dtype)
            if E > 0:
                BLOCK_D = min(triton.next_power_of_2(D_IN), 256)
                _edge_node_swiglu_fwd_kernel[(E, triton.cdiv(D_IN, BLOCK_D))](
                    eg_d, eg_d.stride(0), ev_d, ev_d.stride(0),
                    nq_d, nq_d.stride(0), nk_d, nk_d.stride(0),
                    nq_d, 0, nv_d, nv_d.stride(0),
                    graph.src, graph.dst, swi_c,
                    D=D_IN, HAS_NVS=False, BLOCK_D=BLOCK_D,
                )
        else:
            swi_c, at_c, w_perm, b_perm, col_perm = ctx.saved_tensors
            E = swi_c.size(0)
        H = at_c.size(1)
        dev, dt = at_c.device, at_c.dtype
        nones = (None,) * 15
        if E == 0:
            return (torch.zeros((0, D_IN), device=dev, dtype=dt), torch.zeros_like(at_c), *nones)
        dfs_c = torch.zeros((E, d_s), device=dev, dtype=dt) if dfs is None else dfs.contiguous()
        dfv_c = torch.zeros((E, fv_dim), device=dev, dtype=dt) if dfv is None else dfv.contiguous()
        dfq_c = torch.zeros((E, fq_dim), device=dev, dtype=dt) if dfq is None else dfq.contiguous()
        dswi = torch.empty((E, D_IN), device=dev, dtype=dt)
        cols_per_h = (d_s + fv_dim + fq_dim) // H
        if E >= 16384:
            dattn = torch.empty_like(at_c)
            w_perm_t = w_perm.t()
            TILE = 16384
            for e0 in range(0, E, TILE):
                e1 = min(e0 + TILE, E)
                et = e1 - e0
                dy_t = torch.cat([dfs_c[e0:e1], dfv_c[e0:e1], dfq_c[e0:e1]], dim=-1).index_select(1, col_perm)
                raw_t = torch.addmm(b_perm, swi_c[e0:e1], w_perm_t)
                dattn[e0:e1] = (dy_t * raw_t).view(et, H, cols_per_h).sum(dim=-1)
                del raw_t
                dy_t.view(et, H, cols_per_h).mul_(at_c[e0:e1].unsqueeze(-1))
                torch.mm(dy_t, w_perm, out=dswi[e0:e1])
                del dy_t
        else:
            dattn = torch.zeros_like(at_c)
            BM = 64
            BN = 64
            _alg_msg_head_bwd_kernel[(triton.cdiv(E, BM), triton.cdiv(D_IN, BN))](
                dfs_c, dfv_c, dfq_c,
                swi_c, w_perm, b_perm, col_perm, at_c,
                dswi, dattn,
                E, D_IN=D_IN, D_S=d_s, FV_DIM=fv_dim, FQ_DIM=fq_dim,
                H=H, COLS_PER_H=cols_per_h, BM=BM, BN=BN, BC=32, num_warps=4,
            )
        return (dswi, dattn, *nones)


class _L2FourBasisScatterSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u_soft, qe_all, ve_all, B_next, fq_scaled, graph: SplatGraphCSR):
        u_c = u_soft.contiguous()
        qe_c = qe_all.contiguous()
        ve_c = ve_all.contiguous()
        bn_c = B_next.contiguous()
        fq_c = fq_scaled.contiguous()
        ctx.save_for_backward(u_c, qe_c, ve_c, bn_c, fq_c)
        ctx.graph = graph
        M = graph.M
        E = u_c.size(0)
        if E == 0 or M == 0:
            return torch.zeros((M, 3, 3, 64), device=u_c.device, dtype=u_c.dtype)
        out = torch.empty((M, 3, 3, 64), device=u_c.device, dtype=u_c.dtype)
        _l2_4basis_fwd_kernel[(M,)](u_c, qe_c, ve_c, bn_c, fq_c, graph.src_ptr, graph.dst, out, num_warps=2)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        u_c, qe_c, ve_c, bn_c, fq_c = ctx.saved_tensors
        graph = ctx.graph
        E = u_c.size(0)
        dqe = torch.zeros_like(qe_c)
        dve = torch.zeros_like(ve_c)
        if E == 0 or graph.M == 0:
            return torch.zeros_like(u_c), dqe, dve, torch.zeros_like(bn_c), torch.zeros_like(fq_c), None
        du = torch.empty_like(u_c)
        dbn = torch.empty_like(bn_c)
        dfq = torch.empty_like(fq_c)
        _l2_4basis_bwd_edge_kernel[(E,)](
            grad_out.contiguous(), u_c, qe_c, ve_c, bn_c, fq_c, graph.src, graph.dst,
            du, dqe, dve, dbn, dfq, num_warps=2,
        )
        return du, dqe, dve, dbn, dfq, None


class _FusedIntraInvariantsSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hn2: torch.Tensor, tpv: torch.Tensor, tpq: torch.Tensor, d_s: int, d_v: int, d_q: int):
        hn2_c = hn2.contiguous()
        tpv_c = tpv.contiguous()
        tpq_c = tpq.contiguous()
        ctx.save_for_backward(tpv_c, tpq_c)
        ctx.dims = (d_s, d_v, d_q)
        M = hn2_c.size(0)
        out = torch.empty((M, d_s + 2 * d_v + 2 * d_q), device=hn2.device, dtype=hn2.dtype)
        if M > 0:
            _intra_invariants_fwd_kernel[(M,)](
                hn2_c, tpv_c, tpv_c.size(-1), tpq_c, out, DS=d_s, DV=d_v, DQ=d_q, num_warps=4
            )
        return out

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        tpv_c, tpq_c = ctx.saved_tensors
        d_s, d_v, d_q = ctx.dims
        M = tpv_c.size(0)
        dhn2 = torch.empty((M, d_s), device=tpv_c.device, dtype=tpv_c.dtype)
        dtpv = torch.zeros_like(tpv_c)
        dtpq = torch.empty_like(tpq_c)
        if M > 0:
            _intra_invariants_bwd_kernel[(M,)](
                gout.contiguous(), tpv_c, tpv_c.size(-1), tpq_c, dhn2, dtpv, dtpq,
                DS=d_s, DV=d_v, DQ=d_q, num_warps=4,
            )
        return dhn2, dtpv, dtpq, None, None, None


class _FusedIntraCouplingSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tpv: torch.Tensor, tpq: torch.Tensor, ffn_out: torch.Tensor, d_s: int, d_v: int, d_q: int):
        tpv_c = tpv.contiguous()
        tpq_c = tpq.contiguous()
        ffn_c = ffn_out.contiguous()
        ctx.save_for_backward(tpv_c, tpq_c, ffn_c)
        ctx.dims = (d_s, d_v, d_q)
        M = tpv_c.size(0)
        vin = torch.empty((M, 3, d_v + d_q), device=tpv.device, dtype=tpv.dtype)
        qin = torch.empty((M, 3, 3, 2 * d_q), device=tpv.device, dtype=tpv.dtype)
        if M > 0:
            _intra_coupling_fwd_kernel[(M,)](
                tpv_c, tpv_c.size(-1), tpq_c, ffn_c, vin, qin, DS=d_s, DV=d_v, DQ=d_q, num_warps=4
            )
        return vin, qin

    @staticmethod
    def backward(ctx, gvin: torch.Tensor | None, gqin: torch.Tensor | None):
        tpv_c, tpq_c, ffn_c = ctx.saved_tensors
        d_s, d_v, d_q = ctx.dims
        M = tpv_c.size(0)
        dev, dt = tpv_c.device, tpv_c.dtype
        dtpv = torch.zeros_like(tpv_c)
        if M == 0:
            return dtpv, torch.zeros_like(tpq_c), torch.zeros_like(ffn_c), None, None, None
        gvin_c = torch.zeros((M, 3, d_v + d_q), device=dev, dtype=dt) if gvin is None else gvin.contiguous()
        gqin_c = torch.zeros((M, 3, 3, 2 * d_q), device=dev, dtype=dt) if gqin is None else gqin.contiguous()
        dtpq = torch.empty_like(tpq_c)
        dgvf = torch.empty((M, d_v), device=dev, dtype=dt)
        dgqf = torch.empty((M, d_q), device=dev, dtype=dt)
        _intra_coupling_bwd_kernel[(M,)](
            gvin_c, gqin_c, tpv_c, tpv_c.size(-1), tpq_c, ffn_c,
            dtpv, dtpq, dgvf, dgqf, DS=d_s, DV=d_v, DQ=d_q, num_warps=4,
        )
        dffn = torch.cat([torch.zeros((M, d_s), device=dev, dtype=dt), dgvf, dgqf], dim=-1)
        return dtpv, dtpq, dffn, None, None, None


class _SPDCovSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw: torch.Tensor, V_cov: torch.Tensor, Q: torch.Tensor, s_min: float, d_ev: int, d_q: int, scale_v: float, scale_q: float):
        if raw.stride(-1) != 1:
            raw = raw.contiguous()
        ctx.save_for_backward(raw, V_cov, Q)
        ctx.params = (s_min, d_ev, d_q, scale_v, scale_q)
        M = raw.size(0)
        Sig = torch.empty((M, 3, 3), device=raw.device, dtype=raw.dtype)
        if M > 0:
            Q3 = Q.view(M, 9, d_q)
            BLOCK_C = triton.next_power_of_2(max(d_ev, d_q))
            _spd_cov_fwd_kernel[(M,)](
                raw, raw.stride(0),
                V_cov, V_cov.stride(0), V_cov.stride(1), V_cov.stride(2),
                Q3, Q3.stride(0), Q3.stride(1), Q3.stride(2),
                Sig, DEV=d_ev, DQ=d_q, s_min=s_min, scale_v=scale_v, scale_q=scale_q, BLOCK_C=BLOCK_C,
            )
        return Sig

    @staticmethod
    def backward(ctx, gSig: torch.Tensor):
        raw, V_cov, Q = ctx.saved_tensors
        s_min, d_ev, d_q, scale_v, scale_q = ctx.params
        M = raw.size(0)
        draw = torch.empty((M, 1 + d_ev + d_q), device=raw.device, dtype=raw.dtype)
        dvc = torch.empty((M, 3, d_ev), device=raw.device, dtype=raw.dtype)
        dq = torch.empty((M, 3, 3, d_q), device=raw.device, dtype=raw.dtype)
        if M > 0:
            Q3 = Q.view(M, 9, d_q)
            BLOCK_C = triton.next_power_of_2(max(d_ev, d_q))
            _spd_cov_bwd_kernel[(M,)](
                gSig.contiguous(), raw, raw.stride(0),
                V_cov, V_cov.stride(0), V_cov.stride(1), V_cov.stride(2),
                Q3, Q3.stride(0), Q3.stride(1), Q3.stride(2),
                draw, dvc, dq, DEV=d_ev, DQ=d_q, s_min=s_min, scale_v=scale_v, scale_q=scale_q, BLOCK_C=BLOCK_C,
            )
        return draw, dvc, dq, None, None, None, None, None


class _LayerInvariantsSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu: torch.Tensor, mu0: torch.Tensor, Sigma: torch.Tensor, h: torch.Tensor, V: torch.Tensor, Q: torch.Tensor):
        mu_c = mu.contiguous()
        mu0_c = mu0.contiguous()
        S_c = Sigma.contiguous()
        h_c = h.contiguous()
        V_c = V.contiguous()
        Q_c = Q.contiguous()
        ctx.save_for_backward(mu_c, mu0_c, S_c, V_c, Q_c)
        M, DS = h_c.shape
        DV = V_c.size(-1)
        DQ = Q_c.size(-1)
        ctx.dims = (DS, DV, DQ)
        out = torch.empty((M, DS + 3 + DV + DQ), device=h.device, dtype=h.dtype)
        if M > 0:
            _layer_inv_fwd_kernel[(M,)](mu_c, mu0_c, S_c, h_c, V_c, Q_c, out, DS=DS, DV=DV, DQ=DQ, num_warps=4)
        return out

    @staticmethod
    def backward(ctx, gout: torch.Tensor):
        mu_c, mu0_c, S_c, V_c, Q_c = ctx.saved_tensors
        DS, DV, DQ = ctx.dims
        M = mu_c.size(0)
        dmu = torch.empty_like(mu_c)
        dmu0 = torch.empty_like(mu0_c)
        dS = torch.empty_like(S_c)
        dh = torch.empty((M, DS), device=mu_c.device, dtype=mu_c.dtype)
        dV = torch.empty_like(V_c)
        dQ = torch.empty_like(Q_c)
        if M > 0:
            _layer_inv_bwd_kernel[(M,)](
                gout.contiguous(), mu_c, mu0_c, S_c, V_c, Q_c,
                dmu, dmu0, dS, dh, dV, dQ, DS=DS, DV=DV, DQ=DQ, num_warps=4,
            )
        return dmu, dmu0, dS, dh, dV, dQ


class _FlashLRSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu_b: torch.Tensor, sig_sq: torch.Tensor, qw: torch.Tensor, cw: torch.Tensor, n_roles: int, exclude_intra: bool, splat_norm_sq: float):
        mu_c = mu_b.contiguous()
        sig_c = sig_sq.contiguous()
        qw_c = qw.contiguous()
        cw_c = cw.contiguous()
        ctx.save_for_backward(mu_c, sig_c, qw_c, cw_c)
        ctx.params = (n_roles, exclude_intra, splat_norm_sq)
        B, M, C = qw_c.shape
        e_out = torch.zeros(B, device=mu_c.device, dtype=mu_c.dtype)
        BM = 32 if M <= 128 else 64
        BN = BM
        _flash_lr_fwd_kernel[(B, triton.cdiv(M, BM))](
            mu_c, sig_c, qw_c, cw_c, e_out,
            M, C=C, N_ROLES=n_roles, EXCLUDE_INTRA=exclude_intra, BM=BM, BN=BN, num_warps=4,
        )
        return e_out * (1.0 / splat_norm_sq)

    @staticmethod
    def backward(ctx, ge: torch.Tensor):
        mu_c, sig_c, qw_c, cw_c = ctx.saved_tensors
        n_roles, exclude_intra, splat_norm_sq = ctx.params
        B, M, C = qw_c.shape
        ge_scaled = (ge * (1.0 / splat_norm_sq)).contiguous()
        dmu = torch.empty_like(mu_c)
        dsig = torch.empty_like(sig_c)
        dqw = torch.empty_like(qw_c)
        dcw = torch.empty_like(cw_c)
        BM = 32 if M <= 128 else 64
        BN = BM
        _flash_lr_bwd_kernel[(B, triton.cdiv(M, BM))](
            ge_scaled, mu_c, sig_c, qw_c, cw_c,
            dmu, dsig, dqw, dcw,
            M, C=C, N_ROLES=n_roles, EXCLUDE_INTRA=exclude_intra, BM=BM, BN=BN, num_warps=4,
        )
        return dmu, dsig, dqw, dcw, None, None, None


class _CovalentCoreEdgeSingleBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        R: torch.Tensor,
        Z_flat: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        rcov_f32: torch.Tensor,
        zpow_f32: torch.Tensor,
        B: int,
        N: int,
        alpha_sr: float,
        r0: float,
        pref: float,
    ):
        R_c = R.contiguous().view(B * N, 3)
        Z_c = Z_flat.contiguous()
        ctx.save_for_backward(R_c, Z_c, src, dst, rcov_f32, zpow_f32)
        ctx.meta = (R.shape, B, N, alpha_sr, r0, pref)
        E_atom = src.numel()
        e_out = torch.zeros(B, device=R.device, dtype=R.dtype)
        if E_atom > 0:
            _cov_core_edge_fwd_kernel[(triton.cdiv(E_atom, 128),)](
                R_c, Z_c, src, dst, rcov_f32, zpow_f32, e_out,
                E_atom, N, alpha_sr, r0, pref, BLOCK=128,
            )
        return e_out

    @staticmethod
    def backward(ctx, ge: torch.Tensor):
        R_c, Z_c, src, dst, rcov_f32, zpow_f32 = ctx.saved_tensors
        r_shape, B, N, alpha_sr, r0, pref = ctx.meta
        E_atom = src.numel()
        dR = torch.zeros_like(R_c)
        if E_atom > 0:
            _cov_core_edge_bwd_kernel[(triton.cdiv(E_atom, 128),)](
                ge.contiguous(), R_c, Z_c, src, dst, rcov_f32, zpow_f32, dR,
                E_atom, N, alpha_sr, r0, pref, BLOCK=128,
            )
        return dR.view(r_shape), None, None, None, None, None, None, None, None, None, None


def _jit_spd_covariance(
    raw: torch.Tensor,
    V_cov: torch.Tensor,
    Q: torch.Tensor,
    eye3: torch.Tensor,
    s_min: float,
    d_ev: int,
    d_q: int,
    scale_v: float,
    scale_q: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    eye = eye3.to(dtype=raw.dtype).unsqueeze(0)
    r_iso, r_v, r_q = torch.split(raw, [1, d_ev, d_q], dim=-1)
    s_iso = s_min + F.softplus(r_iso)
    gam_v = F.softplus(r_v) * scale_v
    vn = torch.sqrt(sum_mul(V_cov, V_cov, dim=1).unsqueeze(1) + 1e-6)
    Vu = V_cov / (1.0 + vn)
    L = s_iso.unsqueeze(-1) * eye + torch.bmm(Vu * gam_v.unsqueeze(1), Vu.transpose(1, 2))
    gam_q = torch.tanh(r_q) * scale_q
    qn = torch.sqrt(sum_mul(Q, Q, dim=(1, 2)).view(-1, 1, 1, d_q) + 1e-6)
    Qu = (Q / (1.0 + qn)).reshape(-1, 9, d_q)
    L = L + torch.bmm(Qu, gam_q.unsqueeze(-1)).view(-1, 3, 3)
    Sigma = torch.bmm(L, L.transpose(1, 2))
    return L, Sigma


def _jit_fourier_and_3body(
    log_tau_shells: torch.Tensor,
    stretch_i: torch.Tensor,
    stretch_j: torch.Tensor,
    tr_S_sum: torch.Tensor,
    d_sq: torch.Tensor,
    d_soft_len: torch.Tensor,
    u_col: torch.Tensor,
    u_nsq_1d: torch.Tensor,
    vd_u_i: torch.Tensor,
    vd_u_j: torch.Tensor,
    vd_dot: torch.Tensor,
    vt_dot: torch.Tensor,
    qf_i: torch.Tensor,
    qf_j: torch.Tensor,
    pi_l: torch.Tensor,
    pj_l: torch.Tensor,
    qi_u: torch.Tensor,
    qj_u: torch.Tensor,
    Bn: torch.Tensor,
    B_edge: torch.Tensor,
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
    tau_sq = torch.exp(2.0 * log_tau_shells.to(dtype=d_sq.dtype)).unsqueeze(0)
    sig_par = (stretch_i + stretch_j).unsqueeze(-1) + tau_sq
    sig_iso = (tr_S_sum * (1.0 / 3.0)).unsqueeze(-1) + tau_sq
    inv_sig_par = 1.0 / sig_par
    I_f0 = torch.exp(-0.5 * d_sq.unsqueeze(-1) * inv_sig_par) * torch.rsqrt(sig_par) / sig_iso
    scale_dip = d_soft_len.unsqueeze(-1) * inv_sig_par
    dip_i = vd_u_i * scale_dip
    dip_j = vd_u_j * scale_dip
    I_f1 = I_f0 * (vd_dot / sig_iso - dip_i * dip_j)
    I_f2 = I_f0 * (0.5 * (qf_i + qf_j) + qf_i * qf_j)

    u_nsq = u_nsq_1d.unsqueeze(-1)
    trans_cos = vt_dot * u_nsq - pi_l * pj_l
    qi_uu = sum_mul(qi_u, u_col, dim=-2)
    qj_uu = sum_mul(qj_u, u_col, dim=-2)
    q_perp_dot = sum_mul(qi_u, qj_u, dim=-2) * u_nsq - qi_uu * qj_uu
    bi_u = sum_mul(Bn, u_col, dim=-2)
    b_mag = torch.sqrt(sum_mul(B_edge, B_edge, dim=-2) + 1e-8)
    return I_f0, I_f1, I_f2, trans_cos, qi_uu, qj_uu, q_perp_dot, bi_u, b_mag


def _jit_attn_num_and_anchor(
    qk: torch.Tensor,
    g_attn: torch.Tensor,
    wn_attn: torch.Tensor,
    d_eff_edge: torch.Tensor,
    raw_head_decay: torch.Tensor,
    env_e: torch.Tensor,
    self_bias_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_decay = F.softplus(raw_head_decay.to(dtype=qk.dtype)).unsqueeze(0)
    logits = 8.0 * torch.tanh((qk + g_attn + wn_attn) * 0.125) - d_eff_edge.unsqueeze(-1) * head_decay
    num = env_e.unsqueeze(-1) * torch.exp(logits)
    self_anchor = torch.exp(4.0 * torch.tanh(self_bias_raw * 0.25))
    return num, self_anchor


def _jit_intra_splat_invariants(
    U1: torch.Tensor, U2: torch.Tensor, Q1: torch.Tensor, Q2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    u2_norm = torch.sqrt(sum_mul(U2, U2, dim=1) + 1e-8)
    u12_dot = sum_mul(U1, U2, dim=1)
    q2_norm = torch.sqrt(sum_mul(Q2, Q2, dim=(1, 2)) + 1e-8)
    q12_dot = sum_mul(Q1, Q2, dim=(1, 2))
    return u2_norm, u12_dot, q2_norm, q12_dot


