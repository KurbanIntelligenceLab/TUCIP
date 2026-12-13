import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_worker(repo: Path, out_npz: Path) -> None:
    import ase.io
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    from tucip import TUCIP as ASGFForRMD17V10
    from tucip.data.spice import ASGFMultiMolV10
    from tucip.data.qm7x import DEFAULT_QM7X_CACHE_DIR
    from tucip.common import get_output_dir
    from qm7x_dipole_probe import load_qm7x_prod_checkpoint

    xyz = {str(a.info["name"]): a for a in ase.io.read(str(repo / "results/pareto/benchmark_structures_8sys.xyz"), index=":")}
    out = {}

    def _eval_std_ckpt(key: str, ckpt_path: Path, sys_name: str):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ck.get("ema_state_dict") or ck.get("model_state_dict") or ck.get("model") or ck
        cfg = ck.get("config", {})
        m = ASGFForRMD17V10(
            k_bond_splats=int(cfg.get("k_bond_splats", 1)),
            d_ffn=int(cfg.get("d_ffn", 201)),
            r_max=float(cfg.get("r_max", 5.5)),
            long_range=bool(cfg.get("long_range", True)),
            anisotropic=bool(cfg.get("anisotropic", True)),
            overlap_features=bool(cfg.get("overlap_features", True)),
        ).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        at = xyz[sys_name]
        R = torch.as_tensor(np.asarray(at.get_positions(), dtype=np.float32), device=device).unsqueeze(0).contiguous()
        Z = torch.as_tensor(np.asarray(at.get_atomic_numbers(), dtype=np.int64), device=device).unsqueeze(0).contiguous()
        e_std, f_std = m(R, Z, compute_forces=True, return_standardized=True)
        e_phys, f_phys = m(R, Z, compute_forces=True, return_standardized=False)
        out[f"{key}__e_std"] = e_std.detach().cpu().numpy()
        out[f"{key}__f_std"] = f_std.detach().cpu().numpy()
        out[f"{key}__e_phys"] = e_phys.detach().cpu().numpy()
        out[f"{key}__f_phys"] = f_phys.detach().cpu().numpy()
        del m
        torch.cuda.empty_cache()

    base_out = get_output_dir()
    _eval_std_ckpt("md22_buckyball_seed0", base_out / "md22/buckyball-catcher_seed0/checkpoints/best.pt", "buckyball-catcher_148at")
    _eval_std_ckpt("md22_nanotube_seed0", base_out / "md22/double-walled_nanotube_seed0/checkpoints/best.pt", "double-walled_nanotube_370at")
    _eval_std_ckpt("chignolin_seed0", base_out / "chignolin/chignolin_seed0/checkpoints/best.pt", "chignolin_166at")

    # QM7-X checkpoints via forward_packed on real QM7-X frames
    cache_dir = DEFAULT_QM7X_CACHE_DIR
    ptr = np.load(cache_dir / "ptr.npy")
    Z_all = np.load(cache_dir / "Z.npy")
    R_all = np.load(cache_dir / "R.npy", mmap_mode="r")
    manifest = json.loads((Path(__file__).resolve().parents[2] / "results/pareto/qm7x_timing_manifest_s123.json").read_text())
    fi_k = int(manifest["test_known"]["frames"][0]["frame_idx"])
    fi_u = int(manifest["test_unknown"]["frames"][0]["frame_idx"])

    for qkey, qckpt in (
        ("qm7x_100k_seed0", base_out / "qm7x/qm7x_screen100k_v10_qm7x_adapted_seed0/checkpoints/best.pt"),
        ("qm7x_3p6m_seed0", base_out / "qm7x/qm7x_full3p6m_v10_qm7x_prod_seed0/checkpoints/best.pt"),
    ):
        qm, _, refs = load_qm7x_prod_checkpoint(qckpt, device=device)
        qm.eval()
        for split_tag, fi in (("known", fi_k), ("unseen", fi_u)):
            a0, a1 = int(ptr[fi]), int(ptr[fi + 1])
            n_at = a1 - a0
            R_flat = torch.as_tensor(np.array(R_all[a0:a1], copy=True), dtype=torch.float32, device=device).contiguous()
            Z_flat = torch.as_tensor(np.array(Z_all[a0:a1], copy=True), dtype=torch.long, device=device).contiguous()
            ab = torch.zeros(n_at, dtype=torch.long, device=device)
            e_std, f_std = qm.forward_packed(
                R_flat, Z_flat, ab, n_graphs=1, compute_forces=True, return_standardized=True,
                atoms_are_contiguous=True, max_atoms_in_batch=n_at,
            )
            scale_mev = float(refs.residual_std) * 1000.0
            out[f"{qkey}_{split_tag}__e_std"] = e_std.detach().cpu().numpy()
            out[f"{qkey}_{split_tag}__f_std"] = f_std.detach().cpu().numpy()
            out[f"{qkey}_{split_tag}__e_phys"] = (e_std.detach().cpu().numpy() * scale_mev)
            out[f"{qkey}_{split_tag}__f_phys"] = (f_std.detach().cpu().numpy() * scale_mev)
        del qm
        torch.cuda.empty_cache()

    # SPICE 64-epoch seed-0 checkpoint via forward_packed on Ac-Ala3-NHMe_42at
    sp_ckpt = base_out / "spice/k1_ep64/spice_full951k_seed0/checkpoints/best.pt"
    sck = torch.load(sp_ckpt, map_location=device, weights_only=False)
    scfg = sck.get("config", {})
    sm = ASGFMultiMolV10(
        max_z=100,
        hidden_dim=int(scfg.get("hidden_dim", 196)),
        num_vec_channels=int(scfg.get("num_vec_channels", 72)),
        num_quad_channels=int(scfg.get("num_quad_channels", 32)),
        k_bond_splats=int(scfg.get("k_bond_splats", 1)),
        num_layers=int(scfg.get("num_layers", 6)),
        d_edge=int(scfg.get("d_edge", 64)),
        d_bond_vec=int(scfg.get("d_bond_vec", 16)),
        num_fourier_shells=int(scfg.get("num_fourier_shells", 8)),
        num_radial=int(scfg.get("num_radial", 32)),
        num_heads=int(scfg.get("num_heads", 4)),
        d_ffn=int(scfg.get("d_ffn", 201)),
        r_max=float(scfg.get("r_max", 5.5)),
        eps_vq=float(scfg.get("eps_vq", 0.025)),
        cov_s_cap=float(scfg.get("cov_s_cap", 3.5)),
        full_norm_mix=float(scfg.get("full_norm_mix", 0.15)),
        readout_gate=str(scfg.get("readout_gate", "swiglu")),
        direct_forces=False,
    ).to(device)
    sm.load_state_dict(sck.get("ema_state_dict") or sck.get("model_state_dict") or sck["model"], strict=True)
    sm.eval()
    at_sp = xyz["Ac-Ala3-NHMe_42at"]
    R_sp = torch.as_tensor(np.asarray(at_sp.get_positions(), dtype=np.float32), device=device).contiguous()
    Z_sp = torch.as_tensor(np.asarray(at_sp.get_atomic_numbers(), dtype=np.int64), device=device).contiguous()
    ab_sp = torch.zeros(len(at_sp), dtype=torch.long, device=device)
    e_sp_std, f_sp_std = sm.forward_packed(
        R_sp, Z_sp, ab_sp, n_graphs=1, compute_forces=True, return_standardized=True,
        atoms_are_contiguous=True, max_atoms_in_batch=len(at_sp),
    )
    e_sp_phys, f_sp_phys = sm.forward_packed(
        R_sp, Z_sp, ab_sp, n_graphs=1, compute_forces=True, return_standardized=False,
        atoms_are_contiguous=True, max_atoms_in_batch=len(at_sp),
    )
    out["spice_ep64_seed0__e_std"] = e_sp_std.detach().cpu().numpy()
    out["spice_ep64_seed0__f_std"] = f_sp_std.detach().cpu().numpy()
    out["spice_ep64_seed0__e_phys"] = e_sp_phys.detach().cpu().numpy()
    out["spice_ep64_seed0__f_phys"] = f_sp_phys.detach().cpu().numpy()

    np.savez(out_npz, **out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Trained-checkpoint numerical parity check between BASE and CAND")
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--candidate", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--worker-repo", type=Path, default=None)
    ap.add_argument("--worker-out", type=Path, default=None)
    args = ap.parse_args()

    if args.worker_repo is not None:
        sys.path.insert(0, str(args.worker_repo / "src"))
        run_worker(args.worker_repo, args.worker_out)
        return

    if not all((args.base, args.candidate, args.output)):
        ap.error("--base, --candidate and --output are required")
    import tempfile
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = []
    with tempfile.TemporaryDirectory() as work:
        for repo in (args.base.resolve(), args.candidate.resolve()):
            if not (repo / "src/tucip").is_dir():
                ap.error(f"Missing package in {repo}")
            save_as = Path(work) / "predictions.npz"
            subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-repo", str(repo),
                 "--worker-out", str(save_as)], check=True,
            )
            with np.load(save_as) as data:
                arrays.append(dict(data))
    bd, cd = arrays
    if not bd or bd.keys() != cd.keys() or any(bd[k].shape != cd[k].shape for k in bd):
        raise ValueError("Incompatible outputs from the two packages")
    keys = sorted({k.split("__")[0] for k in bd})
    report = {}
    for k in keys:
        e_std_diff = float(np.max(np.abs(bd[f"{k}__e_std"] - cd[f"{k}__e_std"])))
        f_std_diff = float(np.max(np.abs(bd[f"{k}__f_std"] - cd[f"{k}__f_std"])))
        e_phys_diff = float(np.max(np.abs(bd[f"{k}__e_phys"] - cd[f"{k}__e_phys"])))
        f_phys_diff = float(np.max(np.abs(bd[f"{k}__f_phys"] - cd[f"{k}__f_phys"])))
        finite = bool(np.all(np.isfinite(cd[f"{k}__e_phys"])) and np.all(np.isfinite(cd[f"{k}__f_phys"])))
        report[k] = {
            "max_abs_e_std": e_std_diff,
            "max_abs_f_std": f_std_diff,
            "max_abs_e_phys": e_phys_diff,
            "max_abs_f_phys": f_phys_diff,
            "finite": finite,
            "pass_2e5_std": bool(finite and e_std_diff < 2e-5 and f_std_diff < 2e-5),
        }
        print(f"  {k:28s} | std dE={e_std_diff:.3e}, dF={f_std_diff:.3e} | phys dE={e_phys_diff:.3e}, dF={f_phys_diff:.3e} | PASS={report[k]['pass_2e5_std']}")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    assert all(v["pass_2e5_std"] for v in report.values()), "Parity check failed on at least one trained checkpoint"
    print("ALL TRAINED CHECKPOINT PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
