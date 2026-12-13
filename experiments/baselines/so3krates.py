import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np


def load_8_structures(xyz_path: Path) -> list[dict]:
    import ase.io

    atoms_list = ase.io.read(str(xyz_path), index=":")
    out = []
    for at in atoms_list:
        out.append(
            {
                "key": str(at.info.get("name", f"sys_{len(at)}")),
                "n_atoms": int(len(at)),
                "coords": np.asarray(at.get_positions(), dtype=np.float32),
                "z": np.asarray(at.get_atomic_numbers(), dtype=np.int32),
            }
        )
    return out


def _finite_check_dict(is_finite: bool, energy_val: float, max_abs_force: float) -> dict:
    return {
        "is_finite": bool(is_finite),
        "energy": round(energy_val, 6) if np.isfinite(energy_val) else None,
        "max_abs_force": round(max_abs_force, 6) if np.isfinite(max_abs_force) else None,
    }


def run_single_system(xyz_path: Path, F: int, n_layer: int, r_cut: float, sys_key: str, n_warmup: int, n_iters: int) -> dict:
    from so3krates_bench_utils import (
        build_so3krates_edges,
        check_finite_energy_forces,
        init_so3krates_model,
    )
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_default_matmul_precision", "highest")
    structures = {s["key"]: s for s in load_8_structures(xyz_path)}
    s = structures[sys_key]
    R_np = s["coords"]
    net, params, meta = init_so3krates_model(
        F=F,
        init_z=s["z"],
        init_pos=R_np,
        r_cut=r_cut,
        n_layer=n_layer,
        degrees=(1, 2, 3),
        seed=0,
    )
    R_j = jnp.asarray(R_np, dtype=jnp.float32)
    z_j = jnp.asarray(s["z"], dtype=jnp.int32)

    def _ef(p, R, z, idx_i, idx_j):
        def _energy(pos):
            out = net.apply(p, {"R": pos, "z": z, "idx_i": idx_i, "idx_j": idx_j})
            return jnp.sum(out["E"])
        e, g = jax.value_and_grad(_energy)(R)
        return e, -g

    ef_jit = jax.jit(_ef)
    e = f = None
    for _ in range(n_warmup):
        ii, jj = build_so3krates_edges(R_np, r_cut)
        e, f = ef_jit(params, R_j, z_j, jnp.asarray(ii), jnp.asarray(jj))
        e.block_until_ready()
        f.block_until_ready()

    if e is None:
        ii, jj = build_so3krates_edges(R_np, r_cut)
        e, f = ef_jit(params, R_j, z_j, jnp.asarray(ii), jnp.asarray(jj))
        e.block_until_ready()
        f.block_until_ready()

    is_finite, energy_val, max_abs_force = check_finite_energy_forces(e, f)
    if is_finite:
        times_ms = np.empty(n_iters, dtype=np.float64)
        for it in range(n_iters):
            t0 = time.perf_counter()
            ii, jj = build_so3krates_edges(R_np, r_cut)
            e, f = ef_jit(params, R_j, z_j, jnp.asarray(ii), jnp.asarray(jj))
            e.block_until_ready()
            f.block_until_ready()
            times_ms[it] = (time.perf_counter() - t0) * 1000.0
        is_finite, energy_val, max_abs_force = check_finite_energy_forces(e, f)

    stats = jax.devices("gpu")[0].memory_stats() or {}
    peak_bytes = stats.get("peak_bytes_in_use")
    peak_mib = round(float(peak_bytes) / (1024.0 * 1024.0), 2) if peak_bytes is not None else None
    finite_info = _finite_check_dict(is_finite, energy_val, max_abs_force)

    if not is_finite:
        profile = {
            "status": "failed",
            "n_atoms": s["n_atoms"],
            "forces_from_energy_gradient": True,
            "n_record_buffers_excluded": meta["n_record_buffers"],
            "error": "nonfinite_energy_or_forces",
            "finite_check": finite_info,
            "peak_allocated_b1_mib": peak_mib,
            "peak_allocated_b1_gib": round(peak_mib / 1024.0, 4) if peak_mib is not None else None,
        }
    else:
        med_ms = float(np.median(times_ms))
        p25, p75 = float(np.percentile(times_ms, 25)), float(np.percentile(times_ms, 75))
        steps_per_sec = 1000.0 / med_ms
        profile = {
            "status": "ok",
            "n_atoms": s["n_atoms"],
            "forces_from_energy_gradient": True,
            "n_record_buffers_excluded": meta["n_record_buffers"],
            "finite_check": finite_info,
            "single_struct_median_ms": round(med_ms, 4),
            "single_struct_mean_ms": round(float(np.mean(times_ms)), 4),
            "single_struct_iqr_ms": round(p75 - p25, 4),
            "single_struct_p05_ms": round(float(np.percentile(times_ms, 5)), 4),
            "single_struct_p95_ms": round(float(np.percentile(times_ms, 95)), 4),
            "single_md_steps_per_sec": round(steps_per_sec, 2),
            "single_md_ns_per_day_at_0p5fs": round((steps_per_sec * 86400.0 * 0.5) / 1e6, 3),
            "single_md_ns_per_day_at_1fs": round((steps_per_sec * 86400.0 * 1.0) / 1e6, 3),
            "peak_allocated_b1_mib": peak_mib,
            "peak_allocated_b1_gib": round(peak_mib / 1024.0, 4) if peak_mib is not None else None,
            "raw_times_ms": [round(float(t), 4) for t in times_ms],
        }

    return {
        "n_trainable_params": meta["n_trainable_params"],
        "n_allocated_params": meta["n_trainable_params"],
        "n_record_buffers_excluded": meta["n_record_buffers"],
        "init_mode": meta["init_mode"],
        "meta": meta,
        "jax_version": jax.__version__,
        "gpu_name": str(jax.devices("gpu")[0].device_kind),
        "profile": profile,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SO3krates 8-system JAX GPU benchmark (isolated per-system VRAM)")
    ap.add_argument("--structures-xyz", type=Path, default=Path(__file__).resolve().parents[2] / "results/pareto/benchmark_structures_8sys.xyz")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--n-warmup", type=int, default=25)
    ap.add_argument("--n-iters", type=int, default=120)
    ap.add_argument("--single-F", type=int, default=None)
    ap.add_argument("--single-system", type=str, default=None)
    args = ap.parse_args()

    if args.single_F is not None and args.single_system is not None:
        res = run_single_system(args.structures_xyz, args.single_F, 6, 5.0, args.single_system, args.n_warmup, args.n_iters)
        print("JSON_RESULT:" + json.dumps(res))
        return

    structures = load_8_structures(args.structures_xyz)
    models_out = {}
    hw = {}
    for F in (132, 264):
        profiles = {}
        model_meta = None
        record_buffers_by_system = {}
        jax_ver = None
        print(f"\n=== [so3krates_f{F}] SO3krates (F={F}, 6L, r_cut=5.0) ===", flush=True)
        for s in structures:
            env = os.environ.copy()
            env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--structures-xyz", str(args.structures_xyz),
                "--single-F", str(F),
                "--single-system", s["key"],
                "--n-warmup", str(args.n_warmup),
                "--n-iters", str(args.n_iters),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode == 0:
                line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON_RESULT:")][-1]
                payload = json.loads(line.split("JSON_RESULT:", 1)[1])
                model_meta = payload["meta"]
                record_buffers_by_system[s["key"]] = payload["n_record_buffers_excluded"]
                jax_ver = payload["jax_version"]
                hw = {
                    "gpu_name": payload["gpu_name"],
                    "jax_version": jax_ver,
                    "precision": "strict float32 (jax_default_matmul_precision=highest)",
                }
                rec = payload["profile"]
                profiles[s["key"]] = rec
                if rec.get("status") == "ok":
                    print(
                        f"  {s['key']:30s} (N={s['n_atoms']:4d}) | "
                        f"B=1: {rec['single_struct_median_ms']:7.2f} ms (IQR {rec['single_struct_iqr_ms']:5.2f}) | "
                        f"VRAM: {rec['peak_allocated_b1_mib']} MiB ({rec['peak_allocated_b1_gib']} GiB)",
                        flush=True,
                    )
                else:
                    print(
                        f"  {s['key']:30s} (N={s['n_atoms']:4d}) | "
                        f"{str(rec.get('status', 'failed')).upper()} ({rec.get('error', 'unknown')})",
                        flush=True,
                    )
            else:
                err = (proc.stderr or proc.stdout)[-200:]
                st = "oom" if ("resource_exhausted" in err.lower() or "out of memory" in err.lower()) else "failed"
                profiles[s["key"]] = {"status": st, "n_atoms": s["n_atoms"], "error": err}
                print(f"  {s['key']:30s} (N={s['n_atoms']:4d}) | {st.upper()}", flush=True)

        n_trainable = model_meta["n_trainable_params"] if model_meta is not None else None
        init_mode = model_meta["init_mode"] if model_meta is not None else "official_mlff_random_init_sphc_zeros"
        models_out[f"so3krates_f{F}"] = {
            "key": f"so3krates_f{F}",
            "label": f"SO3krates (F={F}, 6L)",
            "family": "SO3krates",
            "benchmarks": ["MD22", "QM7-X"],
            "k_bond_splats": None,
            "cutoff_ang": 5.0,
            "forces_from_energy_gradient": True,
            "n_trainable_params": n_trainable,
            "n_allocated_params": n_trainable,
            "n_record_buffers_excluded": record_buffers_by_system,
            "init_mode": init_mode,
            "sphc_normalization": None,
            "weight_scale": 1.0,
            "framework": f"jax=={jax_ver}, mlff==0.3.0",
            "precision": "strict float32 (jax_default_matmul_precision=highest)",
            "architecture_config": {
                "F": F,
                "n_layer": 6,
                "degrees": [1, 2, 3],
                "r_cut": 5.0,
                "n_rbf": 32,
                "sphc_normalization": None,
            },
            "accuracy": {},
            "profiles": profiles,
        }

    models_out["so3krates_nonlocal"] = {
        "key": "so3krates_nonlocal",
        "label": "SO3krates (non-local)",
        "family": "SO3krates",
        "status": "unsupported",
        "reason": "NotImplementedError in thorben-frank/mlff==0.3.0 So3kratesLayer (line 51)",
    }

    doc = {"hardware": hw, "models": models_out}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
