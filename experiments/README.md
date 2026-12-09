# TUCIP Experiments

This directory contains all training, ablation, mechanistic evaluation, and baseline benchmarking scripts corresponding to the TUCIP paper.

## Dataset Setup

Raw datasets are not stored in this repository. Point `TUCIP_DATA_DIR` (defaults to `./data`) and optionally `TUCIP_OUTPUT_DIR` (defaults to `./outputs`) to your local directories, or pass `--data-root` / `--output-dir` directly:

```bash
export TUCIP_DATA_DIR=/path/to/datasets
export TUCIP_OUTPUT_DIR=/path/to/outputs
```

Expected dataset locations under `$TUCIP_DATA_DIR` (or explicit flags):

- **MD22** (`$TUCIP_DATA_DIR/MD22/<system>/md22_<system>.npz`): official sGDML archives; deterministic splits are provided in `splits/md22/`.
- **Chignolin** (`$TUCIP_DATA_DIR/Chignolin/chignolin.npz`): 9,543-conformation REMD DFT dataset; deterministic LSRM 7:1:2 split (`split_seed=1`) is provided in `splits/chignolin/`.
- **QM7-X** (`$TUCIP_DATA_DIR/QM7X/raw/`): Zenodo v2.0 archive (`doi:10.5281/zenodo.4288677`, requires `pip install ".[qm7x]"`).
- **SPICE-MACE-OFF** (`$TUCIP_DATA_DIR/SPICE/SPICE-MACE-OFF`): Apollo archive (`doi:10.17863/CAM.107445`).

## Training (`experiments/train/`)

- `train_md22.py` — Train and evaluate $\text{TUCIP}$ on any of the 7 MD22 systems (`--molecule`, `--seed`, `--recipe tucip_mae`).
- `train_chignolin.py` — Train and evaluate $\text{TUCIP}$ on unfragmented 166-atom Chignolin (`--split-protocol lsrm_712 --split-seed 1`).
- `train_qm7x.py` — Train $\text{TUCIP}_{\text{QM7X}}$ on the zero-leakage 3.6M train / 360k val / 25-graph unknown-molecule protocol (supports 100k screening and DDP).
- `train_spice.py` — Train $\text{TUCIP}_{\text{MultiMol}}$ on 10-element SPICE-MACE-OFF across `k_bond_splats in {0, 1, 2}` with dynamic atom/pair graph packing and DDP.

## Ablations & Multi-Seed Queues (`experiments/ablations/`)

- `run_ablations.py` — Parameter-matched ablation suite (`atoms_only`, `no_long_range`, `valence_on_nucleus`, `no_overlap`, `isotropic`, `two_valence`) on MD22 (`--dataset md22 --molecule Ac-Ala3-NHMe --data-root ...`).
- `run_benchmarks.py` — Idempotent multi-seed orchestrator across MD22 and Chignolin (`--datasets all --seeds 0 1 2`).

## Mechanistic & Scaling Evaluations (`experiments/eval/`)

- `chignolin_contacts.py` — Stratifies Chignolin held-out force errors across the $1\,\text{\AA}\times 1\,\text{\AA}$ backbone hydrogen-bond distance grid.
- `qm7x_dipole_probe.py` — Fits a frozen 16-weight equivariant dipole probe on QM7-X checkpoints trained solely on $(E, \mathbf{F})$.
- `spice_s66.py` — Zero-shot S66x8 radial dissociation and S66a8 angular orientation evaluator for frozen SPICE checkpoints.
- `spice_3b69_s66a8.py` — Evaluates 3B-69 non-additive three-body crystal trimer energies and BEGDB S66a8/S66x8 metrics.
- `s66_separation.py` — Rigid center-of-mass separation (10 to $100\,\text{\AA}$) and intermolecular cloud-charge neutrality test on S66x8 equilibrium dimers.
- `lr_diagnostics.py` — Audits $C_{\mathrm{lr}}=16$ channel SVD rank, chemical specialization, whole-graph vs. per-monomer neutrality, and $E_{\mathrm{lr}}$ runtime/VRAM share.
- `nve_md.py` — Microcanonical Velocity Verlet NVE conservation and $\text{C}_{60}$ rotor dynamics on buckyball-catcher.
- `pareto_tucip.py` — Contention-free single-structure and batched latency/peak-VRAM profiler across the $\text{TUCIP}$ family.

## Same-Hardware Baselines (`experiments/baselines/`)

- `transfer_baselines.py` — Evaluates external pretrained checkpoints (`MACE-OFF23(L)`, `MACELES-OFF`) on identical S66x8, S66a8, and 3B-69 geometries and float64 subtraction logic.
- `pareto_baselines.py` — Benchmarks external MLIP baselines (MACE, Equiformer, ViSNet, GotenNet-B, TorchMD-Net, PaiNN, MACE-OFF23, MACELES-OFF, eSEN) on identical structures and single-precision settings.

These two baseline scripts require external upstream model packages (`mace-torch`, `les`, `fairchem`, `gotennet`, `torchmd-net`, `schnetpack`, `torch_geometric`, `ase`, `e3nn`) installed separately in a dedicated baseline environment.
