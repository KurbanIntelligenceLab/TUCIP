# TUCIP Numerical Results & Split Manifests

All recorded numerical evidence from the TUCIP study is stored here in JSON format (plus the 8-system benchmark coordinate file in `pareto/`). Every file in `results/` and `splits/` is inventoried with its byte size and SHA-256 digest in [`manifest.json`](manifest.json).

## Deduplicated Split Manifests (`../splits/`)

- `splits/md22/<system>/split.json` — Deterministic train/val/test index partitions (`split_seed=123`, `md22_mace`) shared identically across all three training seeds and all MD22 ablation runs.
- `splits/chignolin/split_lsrm_712_seed1.json` — Deterministic 7:1:2 (`6,680 / 954 / 1,909`) index partition shared across all Chignolin seeds and ablations.

## Result Families (`results/`)

- `md22/<system>_seed{0,1,2}/` — Per-seed `panel_results.json`, `reference_energies.json`, and `training_log.json` across all seven MD22 systems for default $\text{TUCIP}_1$.
- `chignolin/` — Per-seed `panel_results.json`, `reference_energies.json`, and `training_log.json` (`chignolin_seed{0,1,2}`), plus `chignolin_backbone_contact_bins.json` containing the 2D backbone hydrogen-bond error stratification.
- `qm7x/` — Full 3.6M-frame three-seed records (`qm7x_full3p6m_v10_qm7x_prod_seed{0,1,2}`) and the 100k-frame 20-epoch data-efficiency screen (`qm7x_screen100k_v10_qm7x_adapted_seed0`), including per-run `split_manifest.json`, `reference_energies.json`, `training_log.json`, and `panel_results.json`.
- `spice/` — 32-epoch 10-element SPICE-MACE-OFF training and held-out 7-subset evaluation records for `k0_ep32` ($\text{TUCIP}_0$), `k1_ep32` ($\text{TUCIP}_1$), and `k2_ep32` ($\text{TUCIP}_2$).
- `ablations/md22/` — Parameter-matched ablation summaries (`ablation_summary*.json`) and per-variant, per-seed logs/panels across `atoms_only`, `no_long_range`, `valence_on_nucleus`, `no_overlap`, `isotropic`, and `two_valence`.
- `ablations/chignolin/` — Chignolin $k \in \{0, 2\}$ parameter-matched ablation summaries (`ablation_summary_k0.json`, `ablation_summary_k2.json`) and three-seed logs/panels.
- `transfer/` — Zero-shot coupled-cluster transfer records for frozen 32-epoch $\text{TUCIP}_1$: `spice_tuci_s66x8_s66a8_ep32.json` (S66x8 radial & S66a8 angular), `spice_tuci_3b69_s66a8_summary.json` (3B-69 non-additive three-body & S66a8/S66x8 summaries), `s66x8_separation_test.json` (rigid 10–100 $\text{\AA}$ separation test), and same-hardware baseline evaluations in `baselines/{mace_off23_l,maceles_off}/`.
- `diagnostics/` — Frozen three-seed QM7-X 16-channel dipole probe (`qm7x_frozen_dipole_probe.json`), $C_{\mathrm{lr}}=16$ rank/specialization/neutrality/$E_{\mathrm{lr}}$-share audit (`tuci_lr_channel_and_neutrality_audit.json`), and buckyball-catcher microcanonical NVE MD conservation log (`tuci_nve_md_conservation.json`).
- `pareto/` — Contention-free RTX 5090 latency and peak-VRAM profiles for the $\text{TUCIP}$ tunable family (`tuci_pareto_latency_memory.json`), the 16-model cross-baseline scaling matrix (`pareto_speed_memory_accuracy.json`), and the shared benchmark geometry archive (`benchmark_structures_8sys.xyz`).
