#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARETO_JSON = REPO_ROOT / "results" / "pareto" / "pareto_speed_memory_accuracy.json"
DEFAULT_OPT_JSON = REPO_ROOT / "results" / "pareto" / "optimization_results.json"

UNIFIED_RUN_ID = "final_unified_6round_confirmation_optABDE_tuci_and_mace"
SO3_RECONCILED_RUN_ID = "final_so3krates_official_init_reconciled"
PARITY_RUN_ID = "final_trained_checkpoint_parity_optABDE_tiled"
PARITY_REVISION = "revision-parity"
QM7X_MANIFEST_SHA256 = "cb73bf2ff7bc891ba1fc9eb33dcb550408763a8aec88800b5bc2b3cd9900d964"

UNIFIED_MODELS = ("tuci_k0", "tuci_k1", "tuci_k2", "mace_md22")
STRUCTURES_8SYS = (
    "aspirin_21at",
    "Ac-Ala3-NHMe_42at",
    "buckyball-catcher_148at",
    "chignolin_166at",
    "double-walled_nanotube_370at",
    "crambin_637at",
    "ubiquitin_1231at",
    "solvated_chignolin_2002at",
)
DEFAULT_ROUND_ORDERS = [
    ["tuci_k0", "tuci_k1", "tuci_k2", "mace_md22"],
    ["mace_md22", "tuci_k2", "tuci_k1", "tuci_k0"],
    ["tuci_k1", "mace_md22", "tuci_k0", "tuci_k2"],
    ["tuci_k2", "tuci_k0", "mace_md22", "tuci_k1"],
    ["tuci_k0", "mace_md22", "tuci_k2", "tuci_k1"],
    ["tuci_k1", "tuci_k2", "tuci_k0", "mace_md22"],
]
SO3KRATES_EXPECTED_PARAMS = {
    "so3krates_f132": 607537,
    "so3krates_f264": 2277865,
}
HISTORICAL_RUN_IDS = (
    "phase1_aa_noise_tuci_k1",
    "phase2_qm7x_baseline",
    "phase2_dpa4_air_baseline",
    "optA_projection_tuci_k1",
    "optAB_skip_final_edges_tuci_k1",
    "optABC_compact_csr_tuci_k1",
    "optABD_frozen_inference_tuci_k1",
    "optABDE_cublas_msg_bwd_tuci_k1",
    "final_6round_tuci_k1_mace",
    "final_6round_tuci_k0_mace",
    "final_6round_tuci_k2",
    "phase2_extended_comparators_schnet_spookynet_so3krates",
    "increment1_trained_checkpoint_parity_optABD",
    "increment2_qm7x_200frame_comparators",
    "increment3_qm7x_opt_and_cuda_graph_investigation",
    "increment4_optABDE_tiled_msg_bwd_tuci_k1",
    "increment5_matched_dpa4_vs_optimized_tuci_cu130",
    "final_6round_optABDE_tuci_k1_mace",
    "final_6round_optABDE_tuci_k0_mace",
    "final_6round_optABDE_tuci_k2",
    "final_trained_checkpoint_parity_optABDE_tiled",
    "final_so3krates_qm7x_resolved_100pct_coverage",
)
SPICE_CHECKPOINT_PATHS = {
    f"ep{n}": REPO_ROOT / "results" / "spice" / f"k1_ep{n}" / "spice_full951k_seed0" / "panel_results.json"
    for n in (16, 32, 48, 64)
}


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def resolve_git_sha(repo_root: Path) -> str:
    """Return current git HEAD SHA or mark the revision as unavailable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    except Exception:
        return "unknown"


def upsert_run(opt_data: dict, run_entry: dict) -> None:
    """Insert or replace a run entry by run_id while preserving existing order."""
    runs = opt_data.setdefault("runs", [])
    rid = run_entry["run_id"]
    for idx, existing in enumerate(runs):
        if existing.get("run_id") == rid:
            runs[idx] = run_entry
            return
    runs.append(run_entry)


def find_run(opt_data: dict, run_id: str) -> dict | None:
    """Look up a run dict in optimization_results by run_id."""
    for run in opt_data.get("runs", []):
        if run.get("run_id") == run_id:
            return run
    return None


def load_spice_accuracy_table() -> dict[str, dict[str, float]]:
    """Load rounded SPICE macro7 and weighted metrics from disk JSONs from measured panels only."""
    table = {}
    for ep, path in SPICE_CHECKPOINT_PATHS.items():
        doc = json.loads(path.read_text(encoding="utf-8"))
        m7 = doc["panels"]["macro_7panel_mean"]
        wt = doc["panels"]["overall_all_50k"]
        table[f"{ep}_macro7"] = {
            "energy_mae_mev_per_atom": round(float(m7["energy_mae_mev_per_atom"]), 3),
            "force_mae_mev_per_ang": round(float(m7["force_mae_mev_per_ang"]), 2),
        }
        table[f"{ep}_weighted"] = {
            "energy_mae_mev_per_atom": round(float(wt["energy_mae_mev_per_atom"]), 3),
            "force_mae_mev_per_ang": round(float(wt["force_mae_mev_per_ang"]), 2),
        }
    return table


def reconcile_spice_accuracy(pareto_data: dict) -> None:
    """Ensure tuci_k1.accuracy.spice_mace_off contains all four distinct SPICE checkpoints."""
    k1 = pareto_data.get("models", {}).get("tuci_k1")
    if k1 is None:
        raise KeyError("Missing 'tuci_k1' in pareto_speed_memory_accuracy.json")
    acc = k1.setdefault("accuracy", {})
    acc["spice_mace_off"] = load_spice_accuracy_table()


def _summarize_round_profile(r_prof: dict) -> dict:
    if r_prof.get("status") == "oom":
        return {
            "status": "oom",
            "median_ms": None,
            "mean_ms": None,
            "p05_ms": None,
            "p95_ms": None,
            "iqr_ms": None,
            "peak_b1_mib": None,
            "oom_stage": r_prof.get("oom_stage", "single_b1"),
        }
    return {
        "status": str(r_prof.get("status")),
        "median_ms": round(float(r_prof["single_struct_median_ms"]), 4),
        "mean_ms": round(float(r_prof["single_struct_mean_ms"]), 4),
        "p05_ms": round(float(r_prof["single_struct_p05_ms"]), 4),
        "p95_ms": round(float(r_prof["single_struct_p95_ms"]), 4),
        "iqr_ms": round(float(r_prof["single_struct_iqr_ms"]), 4),
        "peak_b1_mib": round(float(r_prof["peak_allocated_b1_mib"]), 2),
        "batched_ms_per_struct": r_prof.get("batched_ms_per_struct"),
        "batch_status": r_prof.get("batch_status"),
    }


def _pool_system_profiles(model_key: str, sys_key: str, round_recs: list[dict], expected_iters: int) -> dict:
    statuses = [rec.get("status") for rec in round_recs]
    r0 = round_recs[0]
    if all(st == "oom" for st in statuses):
        oom_stages = {rec.get("oom_stage", "single_b1") for rec in round_recs}
        if len(oom_stages) != 1:
            raise ValueError(f"Inconsistent oom_stage for {model_key}/{sys_key}: {oom_stages}")
        return {
            "status": "oom",
            "n_atoms": int(r0["n_atoms"]),
            "n_splats": r0.get("n_splats"),
            "forces_from_energy_gradient": bool(r0["forces_from_energy_gradient"]),
            "single_struct_median_ms": None,
            "peak_allocated_b1_mib": None,
            "peak_allocated_b1_gib": None,
            "batch_size_throughput": int(r0["batch_size_throughput"]),
            "batched_ms_per_struct": None,
            "batched_structs_per_sec": None,
            "peak_allocated_batch_mib": None,
            "oom_stage": next(iter(oom_stages)),
            "n_confirmation_rounds": len(round_recs),
        }

    if not all(st == "ok" for st in statuses):
        raise ValueError(f"Mixed or invalid round statuses for {model_key}/{sys_key}: {statuses}")

    pooled_raw: list[float] = []
    per_round_medians: list[float] = []
    for r_idx, rec in enumerate(round_recs):
        raw = rec.get("raw_times_ms")
        if not isinstance(raw, list) or len(raw) != expected_iters:
            got_len = len(raw) if isinstance(raw, list) else None
            raise ValueError(
                f"Expected {expected_iters} raw_times_ms samples in round {r_idx} for {model_key}/{sys_key}, got {got_len}"
            )
        pooled_raw.extend(float(x) for x in raw)
        per_round_medians.append(round(float(rec["single_struct_median_ms"]), 4))

    pooled = np.asarray(pooled_raw, dtype=np.float64)
    if not np.isfinite(pooled).all():
        raise ValueError(f"Non-finite timing sample in pooled array for {model_key}/{sys_key}")

    med_ms = round(float(np.median(pooled)), 4)
    mean_ms = round(float(np.mean(pooled)), 4)
    p05_ms = round(float(np.percentile(pooled, 5)), 4)
    p95_ms = round(float(np.percentile(pooled, 95)), 4)
    p25_ms = float(np.percentile(pooled, 25))
    p75_ms = float(np.percentile(pooled, 75))
    iqr_ms = round(p75_ms - p25_ms, 4)

    steps_per_sec = round(1000.0 / med_ms, 2)
    ns_1fs = round((1000.0 / med_ms) * 86400.0 / 1e6, 4)
    ns_0p5fs = round((1000.0 / med_ms) * 86400.0 * 0.5 / 1e6, 4)

    peak_b1_mib = round(float(np.median([float(rec["peak_allocated_b1_mib"]) for rec in round_recs])), 2)
    peak_b1_gib = round(peak_b1_mib / 1024.0, 4)
    act_b1_mib = round(float(np.median([float(rec["activation_overhead_b1_mib"]) for rec in round_recs])), 2)

    bs = int(r0["batch_size_throughput"])
    batch_statuses = {rec.get("batch_status") for rec in round_recs}
    if batch_statuses == {"ok_b1"}:
        batch_status = "ok_b1"
        batched_ms = med_ms
        batched_sps = round(1000.0 / batched_ms, 2)
        peak_batch_mib = peak_b1_mib
    elif batch_statuses == {"ok"}:
        batch_status = "ok"
        batched_ms = round(float(np.median([float(rec["batched_ms_per_struct"]) for rec in round_recs])), 4)
        batched_sps = round(1000.0 / batched_ms, 2)
        peak_batch_mib = round(float(np.median([float(rec["peak_allocated_batch_mib"]) for rec in round_recs])), 2)
    elif len(batch_statuses) == 1 and str(next(iter(batch_statuses))).startswith("oom_b"):
        batch_status = str(next(iter(batch_statuses)))
        batched_ms = None
        batched_sps = None
        peak_batch_mib = None
    else:
        raise ValueError(f"Inconsistent batch_status across rounds for {model_key}/{sys_key}: {batch_statuses}")

    n_rounds = len(round_recs)
    return {
        "status": "ok",
        "n_atoms": int(r0["n_atoms"]),
        "n_splats": r0.get("n_splats"),
        "forces_from_energy_gradient": bool(r0["forces_from_energy_gradient"]),
        "single_struct_median_ms": med_ms,
        "single_struct_mean_ms": mean_ms,
        "single_struct_iqr_ms": iqr_ms,
        "single_struct_p05_ms": p05_ms,
        "single_struct_p95_ms": p95_ms,
        "single_md_steps_per_sec": steps_per_sec,
        "single_md_ns_per_day_at_0p5fs": ns_0p5fs,
        "single_md_ns_per_day_at_1fs": ns_1fs,
        "peak_allocated_b1_mib": peak_b1_mib,
        "peak_allocated_b1_gib": peak_b1_gib,
        "activation_overhead_b1_mib": act_b1_mib,
        "batch_size_throughput": bs,
        "batched_ms_per_struct": batched_ms,
        "batched_structs_per_sec": batched_sps,
        "peak_allocated_batch_mib": peak_batch_mib,
        "batch_status": batch_status,
        "aggregation_method": f"pooled_{n_rounds}rounds_x_{expected_iters}iters",
        "n_confirmation_rounds": n_rounds,
        "n_pooled_iters": int(len(pooled)),
        "per_round_medians_ms": per_round_medians,
    }


def reconcile_unified(pareto_data: dict, opt_data: dict, unified_dir: Path) -> None:
    """Aggregate 6-round unified TUCI + MACE confirmation runs into Pareto and opt JSONs."""
    manifest_path = unified_dir / "run_manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_xyz_sha = opt_data.get("manifests", {}).get("eight_system_xyz_sha256")
        if expected_xyz_sha and manifest.get("structures_xyz_sha256") != expected_xyz_sha:
            raise ValueError(
                f"Unified manifest XYZ SHA mismatch: {manifest.get('structures_xyz_sha256')} != {expected_xyz_sha}"
            )
        round_orders = manifest.get("round_orders", DEFAULT_ROUND_ORDERS)
        expected_iters = int(manifest.get("n_iters", 120))
    else:
        round_orders = DEFAULT_ROUND_ORDERS
        expected_iters = 120

    if len(round_orders) != 6:
        raise ValueError(f"Unified confirmation requires 6 rounds, found {len(round_orders)}")

    round_docs: list[dict[str, dict]] = []
    round_summaries: list[dict] = []
    for r_idx, order in enumerate(round_orders):
        docs_r: dict[str, dict] = {}
        summary_models: dict[str, dict] = {}
        for m in UNIFIED_MODELS:
            if manifest.get("round_files", {}).get(str(r_idx), {}).get(m):
                fpath = Path(manifest["round_files"][str(r_idx)][m])
                if not fpath.exists():
                    fpath = unified_dir / f"round{r_idx}_{m}.json"
            else:
                fpath = unified_dir / f"round{r_idx}_{m}.json"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing unified round file: {fpath}")
            doc = json.loads(fpath.read_text(encoding="utf-8"))
            if m not in doc.get("models", {}):
                raise KeyError(f"Model '{m}' missing in {fpath}")
            docs_r[m] = doc
            profs = doc["models"][m].get("profiles", {})
            summary_models[m] = {sk: _summarize_round_profile(profs[sk]) for sk in STRUCTURES_8SYS}
        round_docs.append(docs_r)
        round_summaries.append({"round": r_idx, "order": list(order), "models": summary_models})

    first_device = round_docs[0][round_orders[0][0]].get("device")
    if first_device:
        pareto_data["device"] = first_device

    unified_profiles: dict[str, dict[str, dict]] = {}
    for m in UNIFIED_MODELS:
        pooled_profs: dict[str, dict] = {}
        for sk in STRUCTURES_8SYS:
            round_recs = [round_docs[r][m]["models"][m]["profiles"][sk] for r in range(6)]
            pooled_profs[sk] = _pool_system_profiles(m, sk, round_recs, expected_iters)
        unified_profiles[m] = pooled_profs

        r0_m = round_docs[0][m]["models"][m]
        existing_acc = pareto_data.get("models", {}).get(m, {}).get("accuracy", {})
        pareto_data.setdefault("models", {})[m] = {
            "key": m,
            "label": r0_m["label"],
            "family": r0_m["family"],
            "benchmarks": r0_m["benchmarks"],
            "k_bond_splats": r0_m.get("k_bond_splats"),
            "cutoff_ang": r0_m["cutoff_ang"],
            "forces_from_energy_gradient": bool(r0_m["forces_from_energy_gradient"]),
            "n_trainable_params": int(r0_m["n_trainable_params"]),
            "n_allocated_params": int(r0_m["n_allocated_params"]),
            "torch_version": r0_m["torch_version"],
            "architecture_config": r0_m["architecture_config"],
            "accuracy": existing_acc if existing_acc else r0_m.get("accuracy", {}),
            "profiles": pooled_profs,
        }

    vs_mace: dict[str, dict[str, dict]] = {}
    mace_profs = unified_profiles["mace_md22"]
    for tuci_key in ("tuci_k0", "tuci_k1", "tuci_k2"):
        per_sys: dict[str, dict] = {}
        t_profs = unified_profiles[tuci_key]
        for sk in STRUCTURES_8SYS:
            tp = t_profs[sk]
            mp = mace_profs[sk]
            t_ok = tp["status"] == "ok"
            m_ok = mp["status"] == "ok"
            if t_ok and m_ok:
                t_ms = float(tp["single_struct_median_ms"])
                m_ms = float(mp["single_struct_median_ms"])
                t_mib = float(tp["peak_allocated_b1_mib"])
                m_mib = float(mp["peak_allocated_b1_mib"])
                per_sys[sk] = {
                    "status": "ok",
                    "tuci_median_ms": t_ms,
                    "mace_median_ms": m_ms,
                    "speedup_vs_mace": round(m_ms / t_ms, 4),
                    "latency_delta_pct": round((t_ms / m_ms - 1.0) * 100.0, 4),
                    "tuci_peak_b1_mib": t_mib,
                    "mace_peak_b1_mib": m_mib,
                    "memory_reduction_pct": round((1.0 - t_mib / m_mib) * 100.0, 4),
                    "memory_ratio_vs_mace": round(m_mib / t_mib, 4),
                    "memory_delta_pct": round((t_mib / m_mib - 1.0) * 100.0, 4),
                }
            else:
                if t_ok and not m_ok:
                    cmp_status = "mace_oom"
                elif not t_ok and m_ok:
                    cmp_status = "tuci_oom"
                else:
                    cmp_status = "both_oom"
                per_sys[sk] = {
                    "status": cmp_status,
                    "tuci_median_ms": tp["single_struct_median_ms"] if t_ok else None,
                    "mace_median_ms": mp["single_struct_median_ms"] if m_ok else None,
                    "speedup_vs_mace": None,
                    "latency_delta_pct": None,
                    "tuci_peak_b1_mib": tp["peak_allocated_b1_mib"] if t_ok else None,
                    "mace_peak_b1_mib": mp["peak_allocated_b1_mib"] if m_ok else None,
                    "memory_reduction_pct": None,
                    "memory_ratio_vs_mace": None,
                    "memory_delta_pct": None,
                }
        vs_mace[tuci_key] = per_sys

    run_entry = {
        "run_id": UNIFIED_RUN_ID,
        "code_sha": pareto_data.get("tuci_confirmed_code_sha", PARITY_REVISION),
        "measured_at_commit": manifest.get("git_sha") or resolve_git_sha(REPO_ROOT),
        "panel": "eight_system_scaling",
        "execution_mode": "unified_balanced_6rounds_x_120iters_pooled",
        "manifest_sha256": manifest.get("structures_xyz_sha256")
        or opt_data.get("manifests", {}).get("eight_system_xyz_sha256"),
        "environment": manifest.get("environment", {}),
        "models": unified_profiles,
        "vs_mace_md22": vs_mace,
        "round_summaries": round_summaries,
        "status": "ok",
    }
    upsert_run(opt_data, run_entry)
    cf = opt_data.setdefault("consolidated_final", {})
    cf["total_recorded_runs"] = len(opt_data["runs"])
    cf["six_round_optABDE_confirmed"] = True


def _strip_raw_times(profiles: dict[str, dict]) -> dict[str, dict]:
    cleaned: dict[str, dict] = {}
    for sk in STRUCTURES_8SYS:
        if sk not in profiles:
            raise KeyError(f"Missing 8-system profile '{sk}' in SO3krates output")
        prof = deepcopy(profiles[sk])
        prof.pop("raw_times_ms", None)
        if prof.get("status") == "failed":
            raise ValueError(f"Non-finite or failed SO3krates profile for '{sk}': {prof}")
        fc = prof.get("finite_check")
        if prof.get("status") == "ok" and isinstance(fc, dict) and fc.get("is_finite") is not True:
            raise ValueError(f"Non-finite finite_check in SO3krates profile for '{sk}': {fc}")
        cleaned[sk] = prof
    return cleaned


def reconcile_so3krates(
    pareto_data: dict,
    opt_data: dict,
    so3_8sys_path: Path | None,
    so3_qm7x_f132_path: Path | None,
    so3_qm7x_f264_path: Path | None,
) -> None:
    """Reconcile official-init SO3krates 8-system and QM7-X runs into Pareto and opt JSONs."""
    existing_run = find_run(opt_data, SO3_RECONCILED_RUN_ID)
    so3_run = deepcopy(existing_run) if existing_run is not None else {
        "run_id": SO3_RECONCILED_RUN_ID,
        "code_sha": resolve_git_sha(REPO_ROOT),
        "panel": "eight_system_scaling_and_qm7x_b1_timing",
        "execution_mode": "isolated_per_system_and_200frame_qm7x",
        "init_mode": "official_mlff_random_init_sphc_zeros",
        "sphc_normalization": None,
        "weight_scale": 1.0,
        "eight_system_manifest_sha256": opt_data.get("manifests", {}).get("eight_system_xyz_sha256"),
        "qm7x_manifest_sha256": QM7X_MANIFEST_SHA256,
        "status": "ok",
    }

    if so3_8sys_path is not None:
        doc8 = json.loads(so3_8sys_path.read_text(encoding="utf-8"))
        models8 = doc8.get("models", {})
        eight_sys_clean: dict[str, dict] = {}
        for mk, exp_params in SO3KRATES_EXPECTED_PARAMS.items():
            if mk not in models8:
                raise KeyError(f"Missing '{mk}' in {so3_8sys_path}")
            mrec = deepcopy(models8[mk])
            got_train = int(mrec.get("n_trainable_params") or 0)
            if got_train != exp_params:
                raise ValueError(f"Parameter count mismatch for {mk} in {so3_8sys_path}: {got_train} != {exp_params}")
            if mrec.get("sphc_normalization") is not None:
                raise ValueError(f"Expected sphc_normalization=None for {mk}, got {mrec.get('sphc_normalization')}")
            if float(mrec.get("weight_scale", -1.0)) != 1.0:
                raise ValueError(f"Expected weight_scale=1.0 for {mk}, got {mrec.get('weight_scale')}")
            clean_profiles = _strip_raw_times(mrec.get("profiles", {}))
            mrec["profiles"] = clean_profiles
            mrec["n_trainable_params"] = exp_params
            mrec["n_allocated_params"] = exp_params
            mrec["sphc_normalization"] = None
            mrec["weight_scale"] = 1.0
            existing_acc = pareto_data.get("models", {}).get(mk, {}).get("accuracy", {})
            if existing_acc:
                mrec["accuracy"] = existing_acc
            pareto_data.setdefault("models", {})[mk] = mrec
            eight_sys_clean[mk] = deepcopy(mrec)

        nonlocal_rec = models8.get("so3krates_nonlocal") or pareto_data.get("models", {}).get("so3krates_nonlocal")
        if nonlocal_rec is None or nonlocal_rec.get("status") != "unsupported":
            raise ValueError("so3krates_nonlocal must remain status='unsupported'")
        pareto_data["models"]["so3krates_nonlocal"] = deepcopy(nonlocal_rec)
        eight_sys_clean["so3krates_nonlocal"] = deepcopy(nonlocal_rec)
        so3_run["eight_system_models"] = eight_sys_clean
        if doc8.get("hardware"):
            so3_run["hardware"] = doc8["hardware"]
            jax_ver = doc8["hardware"].get("jax_version")
            if jax_ver:
                opt_data.setdefault("hardware", {}).setdefault("jax_env", {})["jax"] = jax_ver

    qm7x_map = {
        "so3krates_f132": so3_qm7x_f132_path,
        "so3krates_f264": so3_qm7x_f264_path,
    }
    comparators = dict(so3_run.get("comparators", {}))
    for mk, path in qm7x_map.items():
        if path is None:
            continue
        qdoc = json.loads(path.read_text(encoding="utf-8"))
        exp_params = SO3KRATES_EXPECTED_PARAMS[mk]
        got_params = int(qdoc.get("n_trainable_params") or qdoc.get("n_params") or 0)
        if got_params != exp_params:
            raise ValueError(f"QM7-X parameter mismatch for {mk} in {path}: {got_params} != {exp_params}")
        if int(qdoc.get("n_params") or 0) != exp_params:
            raise ValueError(f"QM7-X n_params mismatch for {mk} in {path}: {qdoc.get('n_params')} != {exp_params}")
        if qdoc.get("manifest_sha256") != QM7X_MANIFEST_SHA256:
            raise ValueError(f"QM7-X manifest SHA mismatch for {mk} in {path}: {qdoc.get('manifest_sha256')}")
        if qdoc.get("sphc_normalization") is not None or float(qdoc.get("weight_scale", -1.0)) != 1.0:
            raise ValueError(f"QM7-X official init metadata mismatch for {mk} in {path}")
        comparators[mk] = qdoc

    if comparators:
        so3_run["comparators"] = comparators
        covs = []
        for mk in SO3KRATES_EXPECTED_PARAMS:
            if mk in comparators:
                for pkey in ("test_known", "test_unknown"):
                    cov = comparators[mk].get("timing_b1", {}).get(pkey, {}).get("coverage")
                    if cov is not None:
                        covs.append(float(cov))
        if covs:
            opt_data.setdefault("consolidated_final", {})["so3krates_qm7x_coverage"] = min(covs)

    upsert_run(opt_data, so3_run)
    opt_data.setdefault("consolidated_final", {})["total_recorded_runs"] = len(opt_data["runs"])


def _check_profile_metrics(mk: str, sk: str, prof: dict, errors: list[str]) -> None:
    st = prof.get("status")
    if st not in {"ok", "oom", "unsupported", "failed"}:
        errors.append(f"[Check 6] {mk}/{sk}: invalid status {st!r}")
        return
    if st == "oom":
        if prof.get("single_struct_median_ms") is not None or prof.get("peak_allocated_b1_mib") is not None:
            errors.append(f"[Check 6] {mk}/{sk}: oom profile must have None latency/memory")
        return
    if st == "failed":
        if prof.get("single_struct_median_ms") is not None:
            errors.append(f"[Check 6] {mk}/{sk}: failed profile must have None latency")
        return
    if st != "ok":
        return

    med = prof.get("single_struct_median_ms")
    p05 = prof.get("single_struct_p05_ms")
    p95 = prof.get("single_struct_p95_ms")
    iqr = prof.get("single_struct_iqr_ms")
    sps = prof.get("single_md_steps_per_sec")
    mib = prof.get("peak_allocated_b1_mib")
    gib = prof.get("peak_allocated_b1_gib")
    if any(v is None or not math.isfinite(float(v)) for v in (med, p05, p95, iqr, sps, mib, gib)):
        errors.append(f"[Check 1] {mk}/{sk}: non-finite or missing numeric fields on ok profile")
        return
    if not (p05 <= med <= p95):
        errors.append(f"[Check 1] {mk}/{sk}: violated p05<=median<=p95 ({p05}, {med}, {p95})")
    if iqr < 0:
        errors.append(f"[Check 1] {mk}/{sk}: negative IQR ({iqr})")
    exp_sps = 1000.0 / float(med)
    if abs(float(sps) - exp_sps) > 0.05:
        errors.append(f"[Check 1] {mk}/{sk}: single_md_steps_per_sec {sps} != 1000/{med} ({exp_sps:.4f})")
    exp_gib = float(mib) / 1024.0
    if abs(float(gib) - exp_gib) > 1e-3:
        errors.append(f"[Check 1] {mk}/{sk}: peak_allocated_b1_gib {gib} != {mib}/1024 ({exp_gib:.4f})")
    if prof.get("batch_status") == "ok_b1":
        if prof.get("batched_ms_per_struct") != med:
            errors.append(
                f"[Check 1] {mk}/{sk}: ok_b1 batched_ms_per_struct ({prof.get('batched_ms_per_struct')}) != median ({med})"
            )
        if prof.get("peak_allocated_batch_mib") != mib:
            errors.append(
                f"[Check 1] {mk}/{sk}: ok_b1 peak_allocated_batch_mib ({prof.get('peak_allocated_batch_mib')}) != {mib}"
            )
        if prof.get("batched_structs_per_sec") != sps:
            errors.append(
                f"[Check 1] {mk}/{sk}: ok_b1 batched_structs_per_sec ({prof.get('batched_structs_per_sec')}) != {sps}"
            )


def _validate_models_and_statuses(models: dict, opt_data: dict, errors: list[str]) -> None:
    """Validate Check 1 numeric invariants and Check 6 status distinctions across all models."""
    for mk, mrec in models.items():
        if mrec.get("status") == "unsupported":
            continue
        if "status" in mrec and mrec["status"] not in {"ok", "oom", "unsupported", "failed"}:
            errors.append(f"[Check 6] model {mk}: invalid model status {mrec['status']!r}")
        for sk, prof in mrec.get("profiles", {}).items():
            _check_profile_metrics(mk, sk, prof, errors)

    if models.get("so3krates_nonlocal", {}).get("status") != "unsupported":
        errors.append("[Check 6] so3krates_nonlocal must have status='unsupported'")
    if opt_data.get("comparator_availability", {}).get("so3krates_nonlocal") != "unsupported":
        errors.append("[Check 6] comparator_availability.so3krates_nonlocal must be 'unsupported'")
    for oom_mk in ("tuci_k2", "mace_md22"):
        p_2002 = models.get(oom_mk, {}).get("profiles", {}).get("solvated_chignolin_2002at", {})
        if p_2002.get("status") != "oom":
            errors.append(f"[Check 6] {oom_mk}/solvated_chignolin_2002at must have status='oom', got {p_2002.get('status')!r}")


def _validate_unified_ratios(models: dict, opt_data: dict, errors: list[str]) -> None:
    """Validate Check 2 unified confirmation speedups and memory reductions against Pareto medians."""
    unified_run = find_run(opt_data, UNIFIED_RUN_ID)
    if unified_run is None:
        errors.append(f"[Check 2] Missing unified confirmation run '{UNIFIED_RUN_ID}' in optimization_results.json")
        return
    vs_mace = unified_run.get("vs_mace_md22", {})
    run_models = unified_run.get("models", {})
    mace_profs = models.get("mace_md22", {}).get("profiles", {})
    for mk_chk in UNIFIED_MODELS:
        for sk in STRUCTURES_8SYS:
            p_prof = models.get(mk_chk, {}).get("profiles", {}).get(sk, {})
            u_prof = run_models.get(mk_chk, {}).get(sk, {})
            if u_prof.get("single_struct_median_ms") != p_prof.get("single_struct_median_ms"):
                errors.append(f"[Check 2] unified run {mk_chk}/{sk} median mismatch vs pareto")
            if u_prof.get("peak_allocated_b1_mib") != p_prof.get("peak_allocated_b1_mib"):
                errors.append(f"[Check 2] unified run {mk_chk}/{sk} peak_b1_mib mismatch vs pareto")
    for tuci_key in ("tuci_k0", "tuci_k1", "tuci_k2"):
        t_profs = models.get(tuci_key, {}).get("profiles", {})
        for sk in STRUCTURES_8SYS:
            tp = t_profs.get(sk, {})
            mp = mace_profs.get(sk, {})
            cmp_rec = vs_mace.get(tuci_key, {}).get(sk)
            if cmp_rec is None:
                errors.append(f"[Check 2] Missing vs_mace_md22[{tuci_key}][{sk}]")
                continue
            if tp.get("status") == "ok" and mp.get("status") == "ok":
                exp_spd = float(mp["single_struct_median_ms"]) / float(tp["single_struct_median_ms"])
                exp_mem = (1.0 - float(tp["peak_allocated_b1_mib"]) / float(mp["peak_allocated_b1_mib"])) * 100.0
                got_spd = cmp_rec.get("speedup_vs_mace")
                got_mem = cmp_rec.get("memory_reduction_pct")
                if got_spd is None or abs(float(got_spd) - exp_spd) / max(abs(exp_spd), 1e-12) * 100.0 > 0.02:
                    errors.append(f"[Check 2] {tuci_key}/{sk} speedup mismatch: got {got_spd}, expected {exp_spd:.4f}")
                if got_mem is None or abs(float(got_mem) - exp_mem) > 0.02:
                    errors.append(
                        f"[Check 2] {tuci_key}/{sk} memory_reduction_pct mismatch: got {got_mem}, expected {exp_mem:.4f}"
                    )
            elif cmp_rec.get("speedup_vs_mace") is not None or cmp_rec.get("memory_reduction_pct") is not None:
                errors.append(f"[Check 2] {tuci_key}/{sk}: expected None speedup/memory on oom")


def _validate_so3krates_params(models: dict, opt_data: dict, errors: list[str]) -> None:
    """Validate Check 3 SO3krates trainable parameter counts and official init metadata."""
    so3_run = find_run(opt_data, SO3_RECONCILED_RUN_ID)
    if so3_run is None:
        errors.append(f"[Check 3/qm7x] Missing reconciled SO3krates run '{SO3_RECONCILED_RUN_ID}' in optimization_results.json")
    for mk, exp_p in SO3KRATES_EXPECTED_PARAMS.items():
        mrec = models.get(mk, {})
        if mrec.get("n_trainable_params") != exp_p or mrec.get("n_allocated_params") != exp_p:
            errors.append(
                f"[Check 3/pareto] pareto {mk} params ({mrec.get('n_trainable_params')}/{mrec.get('n_allocated_params')}) != {exp_p}"
            )
        if mrec.get("sphc_normalization") is not None or mrec.get("weight_scale") != 1.0:
            errors.append(
                f"[Check 3/pareto] pareto {mk} missing official init metadata (sphc_normalization=None, weight_scale=1.0)"
            )
        if so3_run is not None:
            qrec = so3_run.get("comparators", {}).get(mk)
            if qrec is None:
                errors.append(f"[Check 3/qm7x] '{SO3_RECONCILED_RUN_ID}' missing QM7-X comparator '{mk}'")
            elif qrec.get("n_params") != exp_p or qrec.get("n_trainable_params") != exp_p:
                errors.append(
                    f"[Check 3/qm7x] opt {mk} QM7-X params ({qrec.get('n_params')}/{qrec.get('n_trainable_params')}) != {exp_p}"
                )


def _validate_parity_and_qm7x(opt_data: dict, errors: list[str]) -> None:
    """Validate Check 4 trained checkpoint parity and Check 5 QM7-X manifest SHAs."""
    parity_run = find_run(opt_data, PARITY_RUN_ID)
    if parity_run is None:
        errors.append(f"[Check 4] Missing parity run '{PARITY_RUN_ID}'")
    else:
        if parity_run.get("code_sha") != PARITY_REVISION:
            errors.append(f"[Check 4] {PARITY_RUN_ID} code_sha {parity_run.get('code_sha')} != {PARITY_REVISION}")
        if parity_run.get("status") != "pass":
            errors.append(f"[Check 4] {PARITY_RUN_ID} status {parity_run.get('status')} != 'pass'")
        ckpts = parity_run.get("checkpoints", {})
        if len(ckpts) != 8:
            errors.append(f"[Check 4] {PARITY_RUN_ID} expected 8 checkpoints, got {len(ckpts)}")
        for cname, crec in ckpts.items():
            if crec.get("finite") is not True or crec.get("pass_2e5_std") is not True:
                errors.append(f"[Check 4] {PARITY_RUN_ID} checkpoint '{cname}' failed parity/finiteness")

    if opt_data.get("manifests", {}).get("qm7x_timing_manifest_sha256") != QM7X_MANIFEST_SHA256:
        errors.append("[Check 5] optimization_results.manifests.qm7x_timing_manifest_sha256 mismatch")
    for run in opt_data.get("runs", []):
        rid = run.get("run_id", "")
        panel = run.get("panel", "")
        if "qm7x" not in rid and "qm7x" not in panel:
            continue
        checked_any = False
        if isinstance(run.get("checkpoints"), list):
            for c in run["checkpoints"]:
                checked_any = True
                if c.get("manifest_sha256") != QM7X_MANIFEST_SHA256:
                    errors.append(f"[Check 5] {rid} checkpoint '{c.get('label')}' manifest mismatch")
        if isinstance(run.get("comparators"), dict):
            for cmk, cval in run["comparators"].items():
                checked_any = True
                if cval.get("manifest_sha256") != QM7X_MANIFEST_SHA256:
                    errors.append(f"[Check 5] {rid} comparator '{cmk}' manifest mismatch")
        if "qm7x_manifest_sha256" in run:
            checked_any = True
            if run["qm7x_manifest_sha256"] != QM7X_MANIFEST_SHA256:
                errors.append(f"[Check 5] {rid} qm7x_manifest_sha256 mismatch")
        if not checked_any:
            errors.append(f"[Check 5] {rid} is a QM7-X timing run without manifest_sha256 entries")


def _validate_spice_and_history(models: dict, opt_data: dict, errors: list[str]) -> None:
    """Validate Check 7 distinct SPICE checkpoints and Check 8 historical run retention."""
    spice = models.get("tuci_k1", {}).get("accuracy", {}).get("spice_mace_off", {})
    req_spice = (
        "ep16_macro7", "ep16_weighted",
        "ep32_macro7", "ep32_weighted",
        "ep48_macro7", "ep48_weighted",
        "ep64_macro7", "ep64_weighted",
    )
    missing_spice = [k for k in req_spice if k not in spice]
    if missing_spice:
        errors.append(f"[Check 7] Missing SPICE keys in tuci_k1.accuracy.spice_mace_off: {missing_spice}")
    else:
        expected_spice = load_spice_accuracy_table()
        for k in req_spice:
            if spice[k] != expected_spice[k]:
                errors.append(f"[Check 7] SPICE {k} value {spice[k]} != expected {expected_spice[k]}")
        macro_vals = [
            (spice[f"ep{e}_macro7"]["energy_mae_mev_per_atom"], spice[f"ep{e}_macro7"]["force_mae_mev_per_ang"])
            for e in (16, 32, 48, 64)
        ]
        wt_vals = [
            (spice[f"ep{e}_weighted"]["energy_mae_mev_per_atom"], spice[f"ep{e}_weighted"]["force_mae_mev_per_ang"])
            for e in (16, 32, 48, 64)
        ]
        if len(set(macro_vals)) != 4:
            errors.append(f"[Check 7] SPICE macro7 checkpoints are not all distinct: {macro_vals}")
        if len(set(wt_vals)) != 4:
            errors.append(f"[Check 7] SPICE weighted checkpoints are not all distinct: {wt_vals}")

    seen_ids = [r.get("run_id") for r in opt_data.get("runs", [])]
    seen_set = set(seen_ids)
    if len(seen_ids) != len(seen_set):
        errors.append("[Check 8] Duplicate run_id entries detected in optimization_results.runs")
    missing_hist = [rid for rid in HISTORICAL_RUN_IDS if rid not in seen_set]
    if missing_hist:
        errors.append(f"[Check 8] Missing historical run_id(s): {missing_hist}")


def collect_validation_errors(pareto_data: dict, opt_data: dict) -> list[str]:
    """Run all 8 integrity checks across Pareto and optimization JSONs and return error messages."""
    errors: list[str] = []
    models = pareto_data.get("models", {})
    _validate_models_and_statuses(models, opt_data, errors)
    _validate_unified_ratios(models, opt_data, errors)
    _validate_so3krates_params(models, opt_data, errors)
    _validate_parity_and_qm7x(opt_data, errors)
    _validate_spice_and_history(models, opt_data, errors)
    return errors


def validate_all(pareto_data: dict, opt_data: dict) -> None:
    """Validate all 8 invariants across Pareto and optimization data, raising AssertionError on failure."""
    errors = collect_validation_errors(pareto_data, opt_data)
    if errors:
        raise AssertionError(f"Validation failed with {len(errors)} error(s):\n- " + "\n- ".join(errors))


def _check_partial_scope_errors(
    errors: list[str],
    has_unified: bool,
    has_so3_8sys: bool,
    has_so3_qm7x: bool,
) -> list[str]:
    """Filter errors strictly attributable to already-reconciled or invariant sections."""
    if has_unified and has_so3_8sys and has_so3_qm7x:
        return errors
    fatal: list[str] = []
    for err in errors:
        if err.startswith("[Check 2]") and not has_unified:
            continue
        if err.startswith("[Check 3/pareto]") and not has_so3_8sys:
            continue
        if err.startswith("[Check 3/qm7x]") and not has_so3_qm7x:
            continue
        if err.startswith("[Check 1]"):
            if not has_unified and any(f" {m}/" in err for m in UNIFIED_MODELS):
                continue
            if not has_so3_8sys and (" so3krates_f132/" in err or " so3krates_f264/" in err):
                continue
        fatal.append(err)
    return fatal


def main() -> None:
    """Reconcile unified confirmation, SO3krates, and SPICE metadata and validate outputs."""
    parser = argparse.ArgumentParser(description="Reconcile and validate Pareto and optimization JSON ledgers")
    parser.add_argument("--pareto-json", type=Path, default=DEFAULT_PARETO_JSON)
    parser.add_argument("--opt-json", type=Path, default=DEFAULT_OPT_JSON)
    parser.add_argument("--unified-dir", type=Path, default=None)
    parser.add_argument("--so3krates-8sys", type=Path, default=None)
    parser.add_argument("--so3krates-qm7x-f132", type=Path, default=None)
    parser.add_argument("--so3krates-qm7x-f264", type=Path, default=None)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if not args.validate_only:
        for path in (args.pareto_json, args.opt_json):
            if (REPO_ROOT / "results") in path.resolve().parents:
                parser.error("Use --validate-only or specify writable copies of both ledgers outside results/.")
    pareto_data = json.loads(args.pareto_json.read_text(encoding="utf-8"))
    opt_data = json.loads(args.opt_json.read_text(encoding="utf-8"))

    if args.validate_only:
        try:
            validate_all(pareto_data, opt_data)
        except AssertionError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        print("VALIDATION PASSED: all 8 checks satisfied.", flush=True)
        return

    if args.unified_dir is not None:
        reconcile_unified(pareto_data, opt_data, args.unified_dir)
    if args.so3krates_8sys is not None or args.so3krates_qm7x_f132 is not None or args.so3krates_qm7x_f264 is not None:
        reconcile_so3krates(
            pareto_data,
            opt_data,
            args.so3krates_8sys,
            args.so3krates_qm7x_f132,
            args.so3krates_qm7x_f264,
        )
    reconcile_spice_accuracy(pareto_data)

    pareto_data["last_updated_cst"] = datetime.now(ZoneInfo("America/Chicago")).isoformat()

    all_errors = collect_validation_errors(pareto_data, opt_data)
    has_unified = args.unified_dir is not None or find_run(opt_data, UNIFIED_RUN_ID) is not None
    so3_run = find_run(opt_data, SO3_RECONCILED_RUN_ID)
    has_so3_8sys = args.so3krates_8sys is not None or (
        so3_run is not None and "eight_system_models" in so3_run
    )
    has_so3_qm7x = (
        args.so3krates_qm7x_f132 is not None and args.so3krates_qm7x_f264 is not None
    ) or (
        so3_run is not None
        and "so3krates_f132" in so3_run.get("comparators", {})
        and "so3krates_f264" in so3_run.get("comparators", {})
    )
    fatal_errors = _check_partial_scope_errors(all_errors, has_unified, has_so3_8sys, has_so3_qm7x)
    if fatal_errors:
        print(
            "ABORTING WRITE due to validation failure(s):\n- " + "\n- ".join(fatal_errors),
            file=sys.stderr,
        )
        sys.exit(1)

    write_json_atomic(args.pareto_json, pareto_data)
    write_json_atomic(args.opt_json, opt_data)
    print(f"Reconciled and saved {args.pareto_json} and {args.opt_json}", flush=True)

    if all_errors:
        print(
            "[WARN] Partial reconciliation complete; pending global checks until remaining inputs are provided:\n- "
            + "\n- ".join(all_errors),
            flush=True,
        )
    else:
        print("VALIDATION PASSED: all 8 checks satisfied.", flush=True)


if __name__ == "__main__":
    main()
