import argparse
import gc
import hashlib
import io
import json
import lzma
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from qm7x_dipole_probe import load_qm7x_prod_checkpoint
from tucip.data.qm7x import (
    DEFAULT_QM7X_CACHE_DIR,
    DEFAULT_QM7X_RAW_DIR,
    QM7X_SET_IDS,
    PackedQM7XDataset,
    build_or_load_qm7x_splits,
    compute_per_frame_element_counts,
)
from train_qm7x import evaluate_qm7x_ddp_or_single

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "results/pareto/qm7x_timing_manifest_s123.json"
PUBLISHED_UNKNOWN_IDMOLS = [
    1771, 1805, 1824, 2020, 2085, 2117, 3019, 3108, 3190, 3217, 3257, 3329, 3531,
    4010, 4181, 4319, 4713, 5174, 5370, 5580, 5891, 6315, 6583, 6809, 7020,
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v[min(idx, len(v) - 1)])


def build_or_load_timing_manifest(
    cache_dir: Path,
    manifest_path: Path,
    split_seed: int = 123,
    n_per_panel: int = 100,
    rng_seed: int = 0,
) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())

    splits = build_or_load_qm7x_splits(cache_dir=cache_dir, split_seed=split_seed)
    ptr = np.load(cache_dir / "ptr.npy")
    idmol = np.load(cache_dir / "idmol.npy")
    atom_counts = np.diff(ptr)

    test_known_idx = np.asarray(splits["test_known_idx"], dtype=np.int64)
    test_unknown_idx = np.asarray(splits["test_unknown_idx"], dtype=np.int64)
    assert len(test_known_idx) == 10100 and len(test_unknown_idx) == 10100
    assert len(np.intersect1d(test_known_idx, test_unknown_idx)) == 0

    unseen_mols = sorted(set(int(x) for x in idmol[test_unknown_idx]))
    assert unseen_mols == sorted(PUBLISHED_UNKNOWN_IDMOLS), "Unseen test graph IDs mismatch"

    rng = np.random.default_rng(rng_seed)

    # Unseen: 4 distinct conformations per graph (25 * 4 = 100)
    per_graph = n_per_panel // len(unseen_mols)
    unseen_frames = []
    for mid in unseen_mols:
        cand = np.sort(test_unknown_idx[idmol[test_unknown_idx] == mid])
        chosen = np.sort(rng.choice(cand, size=per_graph, replace=False))
        for fi in chosen:
            unseen_frames.append(
                {
                    "frame_idx": int(fi),
                    "idmol": int(mid),
                    "n_atoms": int(atom_counts[fi]),
                    "weight": 1.0 / (len(unseen_mols) * per_graph),
                }
            )

    # Known: stratify proportionally by atom count and maximize distinct graph coverage
    known_ac = atom_counts[test_known_idx]
    uniq_ac, counts_ac = np.unique(known_ac, return_counts=True)
    raw_alloc = counts_ac / counts_ac.sum() * n_per_panel
    alloc = np.floor(raw_alloc).astype(int)
    rem = n_per_panel - int(alloc.sum())
    if rem > 0:
        frac_order = np.argsort(-(raw_alloc - alloc))
        for k in frac_order[:rem]:
            alloc[k] += 1

    known_frames = []
    used_mols: set[int] = set()
    for ac_val, n_pick, total_in_stratum in zip(uniq_ac, alloc, counts_ac):
        if n_pick <= 0:
            continue
        stratum_idx = np.sort(test_known_idx[known_ac == ac_val])
        by_mol: dict[int, list[int]] = defaultdict(list)
        for fi in stratum_idx:
            by_mol[int(idmol[fi])].append(int(fi))
        fresh_mols = [m for m in sorted(by_mol.keys()) if m not in used_mols]
        old_mols = [m for m in sorted(by_mol.keys()) if m in used_mols]
        rng.shuffle(fresh_mols)
        rng.shuffle(old_mols)
        chosen_fis: list[int] = []
        for m in fresh_mols + old_mols:
            if len(chosen_fis) >= n_pick:
                break
            fi = int(rng.choice(by_mol[m]))
            chosen_fis.append(fi)
            used_mols.add(m)
        if len(chosen_fis) < n_pick:
            leftover = [int(fi) for fi in stratum_idx if int(fi) not in set(chosen_fis)]
            extra = rng.choice(leftover, size=n_pick - len(chosen_fis), replace=False)
            chosen_fis.extend(int(x) for x in extra)
        stratum_weight = float(total_in_stratum) / float(len(test_known_idx))
        for fi in sorted(chosen_fis):
            known_frames.append(
                {
                    "frame_idx": int(fi),
                    "idmol": int(idmol[fi]),
                    "n_atoms": int(atom_counts[fi]),
                    "weight": stratum_weight / float(n_pick),
                }
            )

    split_npz = cache_dir / f"qm7x_protocol_splits_s{split_seed}.npz"
    manifest = {
        "split_seed": split_seed,
        "rng_seed": rng_seed,
        "split_npz_sha256": sha256_bytes(split_npz.read_bytes()),
        "n_test_known_panel": int(len(test_known_idx)),
        "n_test_unknown_panel": int(len(test_unknown_idx)),
        "published_unknown_idmols": unseen_mols,
        "test_known": {
            "n_selected": len(known_frames),
            "n_distinct_graphs": len({f["idmol"] for f in known_frames}),
            "frames": known_frames,
        },
        "test_unknown": {
            "n_selected": len(unseen_frames),
            "n_distinct_graphs": len({f["idmol"] for f in unseen_frames}),
            "frames": unseen_frames,
        },
    }
    payload = json.dumps(manifest, indent=2) + "\n"
    manifest["manifest_sha256"] = sha256_bytes(payload.encode("utf-8"))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def time_qm7x_panel(
    model,
    ptr: np.ndarray,
    Z_all: np.ndarray,
    R_all: np.ndarray,
    frames: list[dict],
    device: torch.device,
    n_warmup: int = 25,
    n_iters: int = 120,
) -> dict:
    per_frame = []
    medians = []
    weights = []
    max_peak_gib = 0.0
    failed = 0

    for f in frames:
        fi = int(f["frame_idx"])
        a0, a1 = int(ptr[fi]), int(ptr[fi + 1])
        n_atoms = a1 - a0
        R_flat = torch.as_tensor(np.array(R_all[a0:a1], copy=True), dtype=torch.float32, device=device).contiguous()
        Z_flat = torch.as_tensor(np.array(Z_all[a0:a1], copy=True), dtype=torch.long, device=device).contiguous()
        atom_batch = torch.zeros(n_atoms, dtype=torch.long, device=device)

        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        try:
            for _ in range(n_warmup):
                e, frc = model.forward_packed(
                    R_flat, Z_flat, atom_batch, n_graphs=1,
                    compute_forces=True, return_standardized=True,
                    atoms_are_contiguous=True, max_atoms_in_batch=n_atoms,
                )
                del e, frc
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            times_ms = np.empty(n_iters, dtype=np.float64)
            finite_ok = True
            for it in range(n_iters):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                e, frc = model.forward_packed(
                    R_flat, Z_flat, atom_batch, n_graphs=1,
                    compute_forces=True, return_standardized=True,
                    atoms_are_contiguous=True, max_atoms_in_batch=n_atoms,
                )
                torch.cuda.synchronize(device)
                times_ms[it] = (time.perf_counter() - t0) * 1000.0
                if it == 0:
                    finite_ok = bool(torch.isfinite(e).all().item() and torch.isfinite(frc).all().item())
                del e, frc

            peak_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0**3))
            med_ms = float(np.median(times_ms))
            p25, p75 = float(np.percentile(times_ms, 25)), float(np.percentile(times_ms, 75))
            p95 = float(np.percentile(times_ms, 95))
            if not finite_ok:
                failed += 1
            else:
                medians.append(med_ms)
                weights.append(float(f["weight"]))
                max_peak_gib = max(max_peak_gib, peak_gib)
            per_frame.append(
                {
                    "frame_idx": fi,
                    "idmol": int(f["idmol"]),
                    "n_atoms": n_atoms,
                    "weight": float(f["weight"]),
                    "median_ms": round(med_ms, 4),
                    "iqr_ms": round(p75 - p25, 4),
                    "p95_ms": round(p95, 4),
                    "peak_allocated_gib": round(peak_gib, 4),
                    "finite": finite_ok,
                    "status": "ok" if finite_ok else "nonfinite",
                }
            )
        except Exception as exc:
            failed += 1
            per_frame.append(
                {
                    "frame_idx": fi,
                    "idmol": int(f["idmol"]),
                    "n_atoms": n_atoms,
                    "weight": float(f["weight"]),
                    "status": "oom" if "out of memory" in str(exc).lower() else "failed",
                    "error": str(exc)[:200],
                }
            )
        del R_flat, Z_flat, atom_batch

    return {
        "n_selected": len(frames),
        "n_ok": len(medians),
        "failed_frames": failed,
        "coverage": round(len(medians) / max(len(frames), 1), 4),
        "weighted_median_ms": round(weighted_median(np.array(medians), np.array(weights)), 4) if medians else None,
        "max_peak_allocated_gib": round(max_peak_gib, 4) if medians else None,
        "frames": per_frame,
    }


def load_test_forces_in_memory(cache_dir: Path, raw_dir: Path, splits: dict, ptr: np.ndarray, idmol: np.ndarray) -> np.ndarray:
    f_npy = cache_dir / "F_tot.npy"
    if f_npy.exists():
        return np.load(f_npy, mmap_mode="r")
    import h5py

    target_idx = np.unique(np.concatenate([splits["test_known_idx"], splits["test_unknown_idx"]]))
    target_set = set(target_idx.tolist())
    target_mols = set(idmol[target_idx].tolist())
    F_tot = np.zeros((int(ptr[-1]), 3), dtype=np.float32)
    fi = 0
    for sid in QM7X_SET_IDS:
        with lzma.open(raw_dir / f"{sid}.xz", "rb") as fz:
            buf = io.BytesIO(fz.read())
        with h5py.File(buf, "r") as h5:
            for mk in sorted((k for k in h5.keys() if k.isdigit()), key=int):
                mid = int(mk)
                mgrp = h5[mk]
                n_m = len(mgrp)
                if mid not in target_mols:
                    fi += n_m
                    continue
                for ck_name in sorted(mgrp.keys()):
                    if fi in target_set:
                        a0, a1 = int(ptr[fi]), int(ptr[fi + 1])
                        F_tot[a0:a1] = np.asarray(mgrp[ck_name]["totFOR"], dtype=np.float32)
                    fi += 1
    return F_tot


def main() -> None:
    ap = argparse.ArgumentParser(description="QM7-X B=1 timing & full-panel accuracy benchmark")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--cache-dir", type=Path, default=Path(DEFAULT_QM7X_CACHE_DIR))
    ap.add_argument("--raw-dir", type=Path, default=Path(DEFAULT_QM7X_RAW_DIR))
    ap.add_argument("--n-warmup", type=int, default=25)
    ap.add_argument("--n-iters", type=int, default=120)
    ap.add_argument("--verify-accuracy", action="store_true")
    ap.add_argument("--accuracy-only", action="store_true",
                    help="Score a selected checkpoint on both test panels without timing or training.")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu" if args.accuracy_only and not torch.cuda.is_available() else "cuda:0")
    manifest = None
    if not args.accuracy_only:
        manifest = build_or_load_timing_manifest(args.cache_dir, args.manifest)
        if sha256_bytes((args.cache_dir / "qm7x_protocol_splits_s123.npz").read_bytes()) != manifest["split_npz_sha256"]:
            raise ValueError("Timing manifest does not match the cached split.")
    ptr = np.load(args.cache_dir / "ptr.npy")
    Z_all = np.load(args.cache_dir / "Z.npy")
    R_all = np.load(args.cache_dir / "R.npy", mmap_mode="r")

    ckpt_sha = sha256_bytes(args.checkpoint.read_bytes())
    model, ck, refs = load_qm7x_prod_checkpoint(args.checkpoint, device=device)
    model.eval()

    out = {
        "label": args.label,
        "checkpoint_sha256": ckpt_sha,
        "epoch": ck.get("epoch"),
        "hardware": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "precision": "strict float32 (allow_tf32=False)",
        },
    }
    if manifest is not None:
        out["manifest_sha256"] = manifest["manifest_sha256"]
        out["timing_b1"] = {
            panel: time_qm7x_panel(model, ptr, Z_all, R_all, manifest[panel]["frames"], device,
                                  args.n_warmup, args.n_iters)
            for panel in ("test_known", "test_unknown")
        }
    if args.verify_accuracy or args.accuracy_only:
        splits = build_or_load_qm7x_splits(cache_dir=args.cache_dir, split_seed=123)
        E_tot = np.load(args.cache_dir / "E_tot.npy")
        idmol = np.load(args.cache_dir / "idmol.npy")
        elem_counts_all = compute_per_frame_element_counts(ptr, Z_all)
        F_tot = load_test_forces_in_memory(args.cache_dir, args.raw_dir, splits, ptr, idmol)
        acc = {}
        for panel_name, split_key in (("test_known_10100", "test_known_idx"), ("test_unknown_10100", "test_unknown_idx")):
            ds = PackedQM7XDataset(ptr, Z_all, R_all, F_tot, E_tot, idmol, splits[split_key], refs, elem_counts_all)
            acc[panel_name] = evaluate_qm7x_ddp_or_single(
                model, ds, refs, device, eval_max_atoms=1500, max_graphs=74, num_workers=0,
                rank=0, world_size=1, eval_max_splat_pairs=115000, k_bond_splats=1,
            )
        out["accuracy_full_panels"] = acc

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {args.label} results to {args.output}")


if __name__ == "__main__":
    main()
