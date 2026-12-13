import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "results/pareto/qm7x_timing_manifest_s123.json"
DEFAULT_CACHE = Path(os.environ.get("QM7X_CACHE_DIR", Path(os.environ.get("TUCIP_OUTPUT_DIR", "outputs")) / "qm7x_cache"))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v[min(idx, len(v) - 1)])


def run_torch_comparator(model_name: str, manifest: dict, cache_dir: Path, n_warmup: int, n_iters: int) -> dict:
    import torch
    from torch_geometric.nn import radius_graph

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    if model_name in ("schnet", "painn"):
        import schnetpack as spk
        from schnetpack import properties

        if model_name == "schnet":
            rep = spk.representation.SchNet(
                n_atom_basis=128, n_interactions=6,
                radial_basis=spk.nn.GaussianRBF(50, 5.0), cutoff_fn=spk.nn.CosineCutoff(5.0),
            ).to(device).eval()
            rcut = 5.0
        else:
            rep = spk.representation.PaiNN(
                n_atom_basis=128, n_interactions=6,
                radial_basis=spk.nn.GaussianRBF(20, 5.0), cutoff_fn=spk.nn.CosineCutoff(5.0),
            ).to(device).eval()
            rcut = 5.0
        head = spk.atomistic.Atomwise(n_in=128, output_key="energy").to(device).eval()
        n_params = sum(p.numel() for p in rep.parameters()) + sum(p.numel() for p in head.parameters())

        def run_ef(R_flat: torch.Tensor, Z_flat: torch.Tensor):
            N = R_flat.size(0)
            pos = R_flat.detach().requires_grad_(True)
            batch_v = torch.zeros(N, device=device, dtype=torch.long)
            ei = radius_graph(pos, r=rcut, batch=batch_v, max_num_neighbors=1000)
            rij = pos.index_select(0, ei[1]) - pos.index_select(0, ei[0])
            inp = {
                properties.Z: Z_flat,
                properties.R: pos,
                properties.idx_i: ei[0].int(),
                properties.idx_j: ei[1].int(),
                properties.Rij: rij,
                properties.n_atoms: torch.tensor([N], device=device, dtype=torch.int32),
                properties.idx_m: batch_v,
            }
            out = head(rep(inp))
            f = -torch.autograd.grad(out["energy"].sum(), pos, create_graph=False)[0]
            return out["energy"], f
    elif model_name == "spookynet":
        if "sklearn" not in sys.modules:
            sys.modules["sklearn"] = types.ModuleType("sklearn")
            sys.modules["sklearn.neighbors"] = types.ModuleType("sklearn.neighbors")
            sys.modules["sklearn.neighbors"].BallTree = object
        from spookynet import SpookyNet

        rcut = 5.291772105638412
        spooky = SpookyNet(
            num_features=128, num_basis_functions=16, num_modules=6, cutoff=rcut,
            use_zbl_repulsion=True, use_electrostatics=True, use_d4_dispersion=True, use_irreps=True,
        ).to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in spooky.parameters())
        spooky.eval()
        Q0 = torch.zeros(1, device=device, dtype=torch.float32)
        S0 = torch.zeros(1, device=device, dtype=torch.float32)

        def run_ef(R_flat: torch.Tensor, Z_flat: torch.Tensor):
            N = R_flat.size(0)
            pos = R_flat.detach().requires_grad_(True)
            batch_v = torch.zeros(N, device=device, dtype=torch.long)
            ei = radius_graph(pos, r=rcut, batch=batch_v, max_num_neighbors=1000)
            e, f, *_ = spooky.energy_and_forces(
                Z=Z_flat, Q=Q0, S=S0, R=pos, idx_i=ei[0], idx_j=ei[1],
                num_batch=1, batch_seg=batch_v, create_graph=False,
            )
            return e, f
    else:
        raise ValueError(model_name)

    ptr = np.load(cache_dir / "ptr.npy")
    Z_all = np.load(cache_dir / "Z.npy")
    R_all = np.load(cache_dir / "R.npy", mmap_mode="r")

    panels_out = {}
    for panel_key in ("test_known", "test_unknown"):
        frames = manifest[panel_key]["frames"]
        medians, weights = [], []
        max_peak_gib = 0.0
        failed = 0
        for f in frames:
            fi = int(f["frame_idx"])
            a0, a1 = int(ptr[fi]), int(ptr[fi + 1])
            R_flat = torch.as_tensor(np.array(R_all[a0:a1], copy=True), dtype=torch.float32, device=device).contiguous()
            Z_flat = torch.as_tensor(np.array(Z_all[a0:a1], copy=True), dtype=torch.long, device=device).contiguous()
            try:
                for _ in range(n_warmup):
                    e, frc = run_ef(R_flat, Z_flat)
                    del e, frc
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                times_ms = np.empty(n_iters, dtype=np.float64)
                finite_ok = True
                for it in range(n_iters):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    e, frc = run_ef(R_flat, Z_flat)
                    torch.cuda.synchronize(device)
                    times_ms[it] = (time.perf_counter() - t0) * 1000.0
                    if it == 0:
                        finite_ok = bool(torch.isfinite(e).all().item() and torch.isfinite(frc).all().item())
                    del e, frc
                peak_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0**3))
                if finite_ok:
                    medians.append(float(np.median(times_ms)))
                    weights.append(float(f["weight"]))
                    max_peak_gib = max(max_peak_gib, peak_gib)
                else:
                    failed += 1
            except Exception:
                failed += 1
        panels_out[panel_key] = {
            "n_selected": len(frames),
            "n_ok": len(medians),
            "failed_frames": failed,
            "coverage": round(len(medians) / max(len(frames), 1), 4),
            "weighted_median_ms": round(weighted_median(np.array(medians), np.array(weights)), 4) if medians else None,
            "max_peak_allocated_gib": round(max_peak_gib, 4) if medians else None,
        }
    return {
        "model": model_name,
        "n_params": int(n_params),
        "framework": f"torch=={torch.__version__}",
        "precision": "strict float32 (allow_tf32=False)",
        "manifest_sha256": manifest.get("manifest_sha256"),
        "timing_b1": panels_out,
    }


def run_so3krates_qm7x(F: int, manifest: dict, cache_dir: Path, n_warmup: int, n_iters: int) -> dict:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
    import jax
    import jax.numpy as jnp

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    from so3krates_bench_utils import (
        build_so3krates_edges,
        check_finite_energy_forces,
        init_so3krates_model,
    )

    jax.config.update("jax_default_matmul_precision", "highest")
    r_cut = 5.0

    ptr = np.load(cache_dir / "ptr.npy")
    Z_all = np.load(cache_dir / "Z.npy")
    R_all = np.load(cache_dir / "R.npy", mmap_mode="r")

    fi0 = int(manifest["test_known"]["frames"][0]["frame_idx"])
    R0 = np.array(R_all[int(ptr[fi0]):int(ptr[fi0 + 1])], dtype=np.float32)
    Z0 = np.array(Z_all[int(ptr[fi0]):int(ptr[fi0 + 1])], dtype=np.int32)
    net, params, meta = init_so3krates_model(
        F=F,
        init_z=Z0,
        init_pos=R0,
        r_cut=r_cut,
        n_layer=6,
        degrees=(1, 2, 3),
        seed=0,
    )
    n_params = meta["n_trainable_params"]

    def _ef(p, R, z, idx_i, idx_j):
        def _energy(pos):
            out = net.apply(p, {"R": pos, "z": z, "idx_i": idx_i, "idx_j": idx_j})
            return jnp.sum(out["E"])
        e, g = jax.value_and_grad(_energy)(R)
        return e, -g

    ef_jit = jax.jit(_ef)

    panels_out = {}
    for panel_key in ("test_known", "test_unknown"):
        frames = manifest[panel_key]["frames"]
        medians, weights = [], []
        failed = 0
        frame_failures = []
        for f in frames:
            fi = int(f["frame_idx"])
            R_np = np.array(R_all[int(ptr[fi]):int(ptr[fi + 1])], dtype=np.float32)
            Z_j = jnp.asarray(np.array(Z_all[int(ptr[fi]):int(ptr[fi + 1])], dtype=np.int32))
            R_j = jnp.asarray(R_np)
            try:
                e = frc = None
                for _ in range(n_warmup):
                    ii, jj = build_so3krates_edges(R_np, r_cut)
                    e, frc = ef_jit(params, R_j, Z_j, jnp.asarray(ii), jnp.asarray(jj))
                    e.block_until_ready()
                    frc.block_until_ready()
                if e is None:
                    ii, jj = build_so3krates_edges(R_np, r_cut)
                    e, frc = ef_jit(params, R_j, Z_j, jnp.asarray(ii), jnp.asarray(jj))
                    e.block_until_ready()
                    frc.block_until_ready()
                finite_ok, _, _ = check_finite_energy_forces(e, frc)
                if not finite_ok:
                    failed += 1
                    frame_failures.append({"frame_idx": fi, "error": "nonfinite_energy_or_forces"})
                    continue
                times_ms = np.empty(n_iters, dtype=np.float64)
                for it in range(n_iters):
                    t0 = time.perf_counter()
                    ii, jj = build_so3krates_edges(R_np, r_cut)
                    e, frc = ef_jit(params, R_j, Z_j, jnp.asarray(ii), jnp.asarray(jj))
                    e.block_until_ready()
                    frc.block_until_ready()
                    times_ms[it] = (time.perf_counter() - t0) * 1000.0
                    if it == 0:
                        finite_ok, _, _ = check_finite_energy_forces(e, frc)
                if finite_ok:
                    finite_ok, _, _ = check_finite_energy_forces(e, frc)
                if finite_ok:
                    medians.append(float(np.median(times_ms)))
                    weights.append(float(f["weight"]))
                else:
                    failed += 1
                    frame_failures.append({"frame_idx": fi, "error": "nonfinite_energy_or_forces"})
            except Exception as exc:
                failed += 1
                frame_failures.append({"frame_idx": fi, "error": f"{type(exc).__name__}: {exc}"})
        stats = jax.devices("gpu")[0].memory_stats() or {}
        peak_gib = round(float(stats["peak_bytes_in_use"]) / (1024.0**3), 4) if "peak_bytes_in_use" in stats else None
        panels_out[panel_key] = {
            "n_selected": len(frames),
            "n_ok": len(medians),
            "failed_frames": failed,
            "frame_failures": frame_failures,
            "coverage": round(len(medians) / max(len(frames), 1), 4),
            "weighted_median_ms": round(weighted_median(np.array(medians), np.array(weights)), 4) if medians else None,
            "max_peak_allocated_gib": peak_gib,
        }
    return {
        "model": f"so3krates_f{F}",
        "n_params": int(n_params),
        "n_trainable_params": int(meta["n_trainable_params"]),
        "n_record_buffers_excluded": int(meta["n_record_buffers"]),
        "init_mode": meta["init_mode"],
        "sphc_normalization": meta["sphc_normalization"],
        "weight_scale": meta["weight_scale"],
        "framework": f"jax=={jax.__version__}, mlff==0.3.0",
        "precision": "strict float32 (jax_default_matmul_precision=highest)",
        "manifest_sha256": manifest.get("manifest_sha256"),
        "timing_b1": panels_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QM7-X 200-frame comparator timing benchmark")
    ap.add_argument("--model", choices=["schnet", "painn", "spookynet", "so3krates_f132", "so3krates_f264"], required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n-warmup", type=int, default=25)
    ap.add_argument("--n-iters", type=int, default=120)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    if args.model.startswith("so3krates_f"):
        F = int(args.model.split("_f")[1])
        res = run_so3krates_qm7x(F, manifest, args.cache_dir, args.n_warmup, args.n_iters)
    else:
        res = run_torch_comparator(args.model, manifest, args.cache_dir, args.n_warmup, args.n_iters)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n")
    tk, tu = res["timing_b1"]["test_known"], res["timing_b1"]["test_unknown"]
    print(
        f"[{args.model}] known={tk['weighted_median_ms']} ms ({tk['max_peak_allocated_gib']} GiB) | "
        f"unseen={tu['weighted_median_ms']} ms ({tu['max_peak_allocated_gib']} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
