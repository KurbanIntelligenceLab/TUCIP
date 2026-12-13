"""Recompute selected benchmark statistics from recorded data using only Python."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def verify_files(root):
    manifest = read(root / "results/manifest.json")
    files = manifest["files"]
    paths = {item["path"] for item in files}
    actual = {p.relative_to(root).as_posix() for name in ("results", "splits")
              for p in (root / name).rglob("*") if p.is_file() and p.name != ".DS_Store"}
    actual -= {"results/README.md", "results/manifest.json"}
    require(len(paths) == len(files) == manifest["file_count"], "Duplicate or missing entries")
    require(paths == actual, f"Inventory mismatch: {sorted(paths ^ actual)}")
    total = 0
    for item in files:
        data = (root / item["path"]).read_bytes()
        require(len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"],
                f"Content mismatch: {item['path']}")
        total += len(data)
    require(total == manifest["total_bytes"], "Incorrect byte total")
    print(f"Verified {len(files)} files, {total:,} bytes")


def spice(results):
    log = read(results / "spice/k1_ep64/spice_full951k_seed0/training_log.json")
    checkpoints = [(c["epoch"], c["step_in_epoch"]) for c in log["subepoch_checkpoints"]]
    expected = [(ep, step) for ep in range(1, 65)
                for step in ((4800, 9600, 14400) if ep <= 32 else (3500, 7000, 10500, 14000))]
    require(checkpoints == expected, "SPICE validation intervals")
    for epoch in (16, 32, 48, 64):
        panel = read(results / f"spice/k1_ep{epoch}/spice_full951k_seed0/panel_results.json")
        rows = panel["panels"]
        subsets = [v for k, v in rows.items() if k not in ("macro_7panel_mean", "overall_all_50k")]
        require(len(subsets) == 7 and panel["best_epoch"] == epoch and panel["seed"] == 0,
                f"SPICE panel identity at epoch {epoch}")
        require(sum(x["n_test"] for x in subsets) == 50195 and not any(x["n_nonfinite"] for x in subsets),
                f"SPICE coverage at epoch {epoch}")
        metrics = []
        for key, count in (("energy_mae_mev_per_atom", "n_test"), ("force_mae_mev_per_ang", "n_force_components")):
            macro = mean(x[key] for x in subsets)
            weighted = sum(x[key] * x[count] for x in subsets) / sum(x[count] for x in subsets)
            require(math.isclose(macro, rows["macro_7panel_mean"][key]) and
                    math.isclose(weighted, rows["overall_all_50k"][key]), f"SPICE {epoch} {key}")
            metrics.append(f"{macro:.6f} ({weighted:.6f})")
        print(f"SPICE epoch {epoch}, Macro-7 (weighted), meV/atom and meV/Å: " + ", ".join(metrics))


def qm7x(results):
    runs = sorted((results / "qm7x").glob("*/training_log.json"))
    require(len(runs) == 4, "Incomplete QM7-X training records")
    for path in runs:
        log = read(path)
        panel = read(path.with_name("panel_results.json"))
        full = log["mode"] == "full3p6m"
        warmup = 0.1 if full else 1.0
        epochs = 8 if full else 20
        checks = log.get("subepoch_checkpoints", [])
        require(len(log["history"]) == epochs, f"Incomplete history in {path}")
        for row in log["history"]:
            epoch = row["epoch"]
            steps = row["updates_per_rank"] + row["nonfinite_batches"]
            interval = 15000 if epoch == 1 and log["seed"] == 0 else 10000
            within = [c for c in checks if c["epoch"] == epoch]
            expected = list(range(interval, steps - 999, interval)) if full else []
            require([c["step_in_epoch"] for c in within] == expected, f"Validation interval in {path}")
            for record in [*within, row]:
                progress = epoch - 1 + (record.get("step_in_epoch", steps) - 1) / steps
                if progress < warmup:
                    lr = 1e-5 + 0.00079 * progress / warmup
                else:
                    phase = (progress - warmup) / (epochs - warmup)
                    lr = 1e-5 + 0.000395 * (1 + math.cos(math.pi * phase))
                require(math.isclose(lr, record["lr"], abs_tol=1e-12), f"Learning rate in {path}")
        candidates = [r for r in [*log["history"], *checks]
                      if not (r["val_known"]["n_nonfinite"] or r["val_unseen_mols"]["n_nonfinite"])]
        best = min(candidates, key=lambda r: r["val_score_mev"])
        tag = best["epoch"]
        if "step_in_epoch" in best:
            tag = f"{tag}.{best['step_in_epoch']}"
        require(tag == log["best_epoch"] == panel.get("best_epoch", panel.get("epoch")),
                f"QM7-X checkpoint selection in {path}")
        print(f"QM7-X {log['mode']}, seed {log['seed']}, selected checkpoint {tag}")


def controls(results):
    dipoles = read(results / "diagnostics/qm7x_frozen_dipole_probe.json")["per_seed"]
    graph_ids = None
    scores = []
    for name in ("mobile_16", "recentered_nuc_16", "backbone_pca16"):
        per_seed = []
        for seed in ("0", "1", "2"):
            graphs = dipoles[seed]["probes"][name]["test_unknown_25graphs"]["per_graph"]
            ids = {g["idmol"] for g in graphs}
            if graph_ids is None:
                graph_ids = ids
            require(ids == graph_ids and len(ids) == len(graphs) == 25, "Unmatched dipole graphs")
            per_seed.append(mean(g["dipole_vec_mae_eA"] for g in graphs))
        scores.append(mean(per_seed))
    print("QM7-X dipole MAE (eÅ), mobile / nuclear / backbone:", *(f"{x:.6f}" for x in scores))
    print("Mobile reduction vs nuclear and backbone:", *(f"{1 - scores[0]/x:.1%}" for x in scores[1:]))
    for variant in ("md22", "ablations/md22/no_4body_triple", "ablations/md22/no_edge_8shell"):
        rows = [read(results / variant / f"Ac-Ala3-NHMe_seed{s}/panel_results.json")["all_held_out"]
                for s in range(3)]
        require(all(r["n_test"] == 79109 and r["n_nonfinite"] == 0 for r in rows), variant)
        print(f"{variant} force MAE (meV/Å): {mean(r['force_mae_mev_per_ang'] for r in rows):.6f}")


def transfer(results):
    folder = results / "transfer"
    model = read(folder / "spice_tuci_s66x8_s66a8_ep64.json")
    summary = read(folder / "spice_tuci_3b69_s66a8_ep48_ep64_summary.json")
    trimers = summary["three_body_3b69"]["ep64"]
    baselines = [read(folder / f"baselines/{name}/predictions.json") for name in ("mace_off23_l", "maceles_off")]
    references = [{r["geom_id"]: r["ref_begdb_kcal_mol"] for r in b["s66x8_radial"]} for b in baselines]
    require(len(references[0]) == 528 and references[0] == references[1], "BEGDB reference mismatch")
    for key, rows in (
        ("s66x8_radial", model["s66x8_radial_per_geometry"]),
        ("s66a8_angular", model["s66a8_angular_per_geometry"]),
        ("three_body_3b69", trimers["per_trimer"]),
    ):
        grouped, metrics, ids = [], [], []
        for dataset in [rows, *(b[key] for b in baselines)]:
            groups = defaultdict(list)
            identities = set()
            for r in dataset:
                if key == "three_body_3b69":
                    label = r["crystal_id"]
                    idx = r["geom_code"]
                    err = r["pred_3body_kcal_mol"] - r["ref_3body_kcal_mol"]
                else:
                    label = r["complex_idx"]
                    radial = key == "s66x8_radial"
                    idx = r["geom_id"] if radial else r["orientation"]
                    ref = references[0][idx] if radial else r["ref_interaction_kcal_mol"]
                    err = r["pred_interaction_kcal_mol"] - ref
                identities.add((label, idx))
                groups[label].append(err)
            count, size = (23, 3) if key == "three_body_3b69" else (66, 8)
            require(len(identities) == len(dataset) == count * size and len(groups) == count and
                    all(len(g) == size for g in groups.values()), f"Invalid coverage for {key}")
            ids.append(identities)
            if key == "s66x8_radial":
                scores = {k: mean(e**2 for e in group) for k, group in groups.items()}
                metrics.append(math.sqrt(mean(scores.values())))
            else:
                scores = {}
                for k, group in groups.items():
                    center = mean(group) if key == "s66a8_angular" else 0
                    scores[k] = mean(abs(e - center) for e in group)
                metrics.append(mean(scores.values()))
            grouped.append(scores)
        require(ids[0] == ids[1] == ids[2], f"Unmatched geometries for {key}")
        a, b, c = grouped
        wins = sum(a[k] < min(b[k], c[k]) for k in a)
        print(f"{key} (kcal/mol), TUCIP / MACE-OFF23(L) / MACELES-OFF:",
              *(f"{m:.6f}" for m in metrics), f"joint wins {wins}/{len(a)}")
    ablation = read(folder / "spice_k_ablation_3b69_s66_summary.json")
    mae = [mean(abs(r["pred_3body_kcal_mol"] - r["ref_3body_kcal_mol"])
                for r in ablation[k]["three_body_3b69"]["per_trimer"]) for k in ("k0_ep32", "k1_ep32")]
    print(f"3B-69 at epoch 32, k=1 reduction vs k=0: {1 - mae[1] / mae[0]:.1%}")


def dynamics(results):
    folder = results / "dynamics"
    for suffix, key in (("", "buckyball_catcher_148at"), ("_chig_mine", "chignolin_166at")):
        doc = read(folder / f"tucip_nve_md_k012_10ps_3seeds{suffix}.json")
        if suffix:
            require(doc["chig_init_frame_idx"] == 243, "Wrong Chignolin initial frame")
        drifts = []
        for i in range(3):
            seeds = doc[key][f"TUCIP_{i}"]
            require(len(seeds) == 3 and all(v["nonfinite_steps"] == 0 and v["n_steps"] == 20000
                                             for v in seeds.values()), f"Incomplete NVE {key}")
            drifts.append(mean(abs(v["energy_drift_slope_mev_per_atom_ps"]) for v in seeds.values()))
        print(f"{key} mean absolute NVE drift (meV/atom/ps), k=0/1/2:", *(f"{v:.6f}" for v in drifts))
    nvt = read(folder / "tucip1_ac_ala3_300ps_nvt_hr.json")
    hist = [h for s in nvt["seeds"].values() for h in s["hr_per_replica"]]
    require(len(hist) == 15 and all(len(h) == len(nvt["hr_ref"]) for h in hist), "NVT coverage")
    pooled = sum(abs(mean(values) - ref) for values, ref in zip(zip(*hist), nvt["hr_ref"])) * nvt["bin_width_ang"]
    print(f"NVT stable {sum(s['stable_count'] for s in nvt['seeds'].values())}/15, pooled error {pooled:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    verify_files(args.root)
    for check in (spice, qm7x, controls, transfer, dynamics):
        check(args.root / "results")


if __name__ == "__main__":
    main()
