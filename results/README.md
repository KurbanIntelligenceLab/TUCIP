# Recorded results

From the repository root, run `python experiments/eval/verify_results.py` to check every file and recompute selected metrics from the archived records. The [experiment guide](../experiments/README.md) covers training and evaluation with external datasets and checkpoints.

[manifest.json](manifest.json) inventories 319 result files and [eight split files](../splits), totaling 36,489,185 bytes. It excludes this guide and itself. Each entry gives the path, size and SHA-256. Of the 327 files, 311 retain their original bytes. The other 16 include `source_bytes`, `source_sha256` and `transformation` for path and label changes. Their numerical fields are unchanged. Historical code identifiers in the scaling ledgers use stable revision labels. Checkpoint and data digests identify the original artifacts. Paths embedded in historical records describe the run environment. Use the paths in this guide to locate the released files.

## SPICE-MACE-OFF

The [epoch 64 panel](spice/k1_ep64/spice_full951k_seed0/panel_results.json) is the main result for one mobile cloud per atom. Each row below uses seed 0 and 50,195 test structures across the same seven subsets. Macro-7 gives each subset equal weight. Pooled energy weights by frames and pooled force weights by Cartesian force components.

| Epoch | Macro-7 energy MAE (meV/atom) | Macro-7 force MAE (meV/Å) | Pooled energy MAE (meV/atom) | Pooled force MAE (meV/Å) |
| ---: | ---: | ---: | ---: | ---: |
| [16](spice/k1_ep16/spice_full951k_seed0/panel_results.json) | 0.126598 | 3.668962 | 0.174092 | 5.299834 |
| [32](spice/k1_ep32/spice_full951k_seed0/panel_results.json) | 0.104565 | 3.159223 | 0.141994 | 4.664073 |
| [48](spice/k1_ep48/spice_full951k_seed0/panel_results.json) | 0.092748 | 2.890060 | 0.128138 | 4.345437 |
| [64](spice/k1_ep64/spice_full951k_seed0/panel_results.json) | 0.086109 | 2.786207 | 0.120291 | 4.211160 |

The [full training log](spice/k1_ep64/spice_full951k_seed0/training_log.json) spans all four cycles. Shared split and reference records live under `spice/k{0,1,2}_ep32/spice_full951k_seed0/`. The [split manifest](spice/k1_ep32/spice_full951k_seed0/split_manifest.json) gives source and shard hashes, subset counts and exclusions.

Use **epoch 16** to compare [zero](spice/k0_ep16), [one](spice/k1_ep16) and [two](spice/k2_ep16) mobile clouds. The [two-cloud continuation](spice/k2_ep32) stops at epoch 17 without a final test panel. The [zero-cloud diagnostic](spice/k0_norm_mix_015) stops after six epochs with 24 nonfinite validation predictions at normalization mixing 0.15. The completed zero-cloud runs use 0.0.

## Transfer to intermolecular interactions

The [radial and angular predictions](transfer/spice_tuci_s66x8_s66a8_ep64.json) and [trimer results](transfer/spice_tuci_3b69_s66a8_ep48_ep64_summary.json) use the frozen SPICE model. The comparison uses the [MACE-OFF23(L)](transfer/baselines/mace_off23_l) and [MACELES-OFF](transfer/baselines/maceles_off) predictions measured on the same geometries. All errors are in kcal/mol.

| Metric | Geometries | TUCIP at epoch 64 | MACE-OFF23(L) | MACELES-OFF |
| --- | ---: | ---: | ---: | ---: |
| S66x8 radial RMSE against BEGDB | 528 | 0.210214 | 0.356597 | 0.480967 |
| S66a8 angular MAE after centering each complex | 528 | 0.057439 | 0.097370 | 0.108587 |
| 3B-69 nonadditive energy MAE | 69 | 0.078815 | 0.227648 | 0.216184 |

The radial file also reports 0.206972 RMSE with its native DESS references. For the table, the verifier joins the predictions to the shared BEGDB values by geometry ID. Use `checkpoint_identity.selected_epoch` and the checkpoint digest for S66 at epochs 48 and 64. Their historical `run_stage` text still says 32. The [matched epoch 32 comparison](transfer/spice_k_ablation_3b69_s66_summary.json) gives a 32.7% reduction in 3B-69 MAE for one mobile cloud versus zero. The separate [epoch 23 separation test](transfer/s66x8_separation_test.json) failed its maximum residual interaction criterion.

## Molecular accuracy and controls

| Records | How to read them |
| --- | --- |
| [MD22](md22) and [Chignolin](chignolin) | Each seed directory contains a panel, training log and energy references. Use `all_held_out` for test errors. The seven MD22 systems use split seed 123. Chignolin uses seed 1 with 6,680 training, 954 validation and 1,909 test frames. |
| [MD22 controls](ablations/md22) | The six original controls have logs and panels. The added `no_4body_triple` and `no_edge_8shell` runs retain only three panels each. All nine Ac-Ala3-NHMe panels have 79,109 test frames each. Mean force MAEs are 2.1492 for the default, 2.1903 without the triple term and 2.3292 without the shell features, in meV/Å. The two added controls lack the original widths, run configurations and split indices. Their runner settings are reconstructions. |
| [Chignolin controls](ablations/chignolin) | `atoms_only` and `two_valence` hold three-seed cloud-count comparisons. [Contact bins](chignolin/chignolin_backbone_contact_bins.json) stratify backbone errors. |
| [QM7-X](qm7x) | The three `full3p6m` runs distinguish known graphs from 25 held-out graphs. Validation selected the end of epoch 8 for seed 0 and steps 20,000 and 10,000 of epoch 8 for seeds 1 and 2, respectively. The `screen100k` run has one seed. Its test panel was evaluated separately after selecting epoch 20 on validation data. |
| [Dipole probe](diagnostics/qm7x_frozen_dipole_probe.json) | Average over the same 25 graphs and three seeds. MAEs in eÅ are 0.086035 for mobile positions, 0.101797 after recentering on nuclei and 0.126210 for the 16-component backbone probe. The [channel analysis](diagnostics/tuci_lr_channel_and_neutrality_audit.json) reports specialization, neutrality and long-range contributions. |

## Dynamics

The [first-frame NVE record](dynamics/tucip_nve_md_k012_10ps_3seeds.json) supplies buckyball-catcher results. Its Chignolin runs include a nonfinite step at zero mobile clouds, seed 1. Five other first-frame runs had absolute drifts above one million meV/atom/ps despite finite values. That record retains the original `Infinity` token, which strict JSON readers may reject. For the Chignolin comparison use the [minimum-energy initialization](dynamics/tucip_nve_md_k012_10ps_3seeds_chig_mine.json) at held-out frame 243. Each reported drift averages the absolute energy slopes of three seeds over 20,000 steps at 0.5 fs.

The [Ac-Ala3-NHMe NVT record](dynamics/tucip1_ac_ala3_300ps_nvt_hr.json) contains five replicas per seed at 500 K. All 15 completed the stability check. The pooled pair-distance histogram error is 0.058909. The two-block reference difference is 0.052811.

For new runs, a nonfinite NVE trajectory records the failed step and leaves drift undefined. The NVT runner leaves pooled error undefined if any replica has no equilibrated samples. Both cases use JSON `null` for the missing values.

## Inference benchmarks

Run `python experiments/eval/reconcile_scaling.py --validate-only` for the [scaling matrix](pareto/pareto_speed_memory_accuracy.json) and [24-run ledger](pareto/optimization_results.json). The matrix includes 23 model keys. Interpret the status of each cell before comparing methods. Literature values embedded in accuracy tables are distinct from locally measured profiles.

The final RTX 5090 comparison used [eight fixed structures](pareto/benchmark_structures_8sys.xyz), six rounds and 120 timed calls per round. The stored summaries retain round statistics and pooled measurements. Round medians alone cannot reconstruct the 720 individual samples. For the 2,002-atom system read `models.tuci_k0.profiles.solvated_chignolin_2002at` for batch-one latency and peak allocated memory. The [QM7-X timing manifest](pareto/qm7x_timing_manifest_s123.json) identifies 100 known and 100 unseen examples.

The [family profiles](pareto/tuci_pareto_latency_memory.json) and [short conservation runs](diagnostics/tuci_nve_md_conservation.json) retain historical aspirin rows. The current single-system runners cover MD22 and Chignolin. The eight-structure benchmark includes the archived aspirin geometry.
