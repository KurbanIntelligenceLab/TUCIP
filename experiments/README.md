# Running TUCIP experiments

Use the repository root for the commands below. To check existing results without training or downloading data, start with the [results guide](../results/README.md).

```bash
python -m pip install -e ".[dev,qm7x]"
export TUCIP_DATA_DIR="$PWD/data"
export TUCIP_OUTPUT_DIR="$PWD/outputs"
export MD22_SPLITS_DIR="$PWD/splits/md22"
export CHIGNOLIN_SPLITS_DIR="$PWD/splits/chignolin"
```

Use a fresh output directory for a new experiment. The trainers write logs, references, panels and checkpoints there. The CUDA experiments use strict FP32 with TF32 disabled. For the accelerated path install `python -m pip install ".[triton]"` with a compatible CUDA build of PyTorch. Some evaluation and profiling scripts require CUDA. Use `--help` to inspect individual flags.

## Data

| Dataset | Files under `$TUCIP_DATA_DIR` | Protocol |
| --- | --- | --- |
| [MD22](https://sgdml.org/#datasets) | `MD22/<system>/md22_<system>.npz` | Use the seven [system names](../splits/md22). The loader checks the sGDML fingerprint when present and compares the generated index order with the frozen partitions. |
| [Chignolin](https://github.com/microsoft/AI2BMD/tree/ViSNet/chignolin_data) | [chignolin.npz](https://raw.githubusercontent.com/microsoft/AI2BMD/ViSNet/chignolin_data/raw/chignolin.npz) in `Chignolin/` | Use the 9,543-frame raw archive. The loader verifies SHA-256 and converts gradients to forces. |
| [QM7-X v2](https://zenodo.org/records/4288677) | `QM7X/raw/` containing `1000.xz` through `8000.xz` in steps of 1,000 and `DupMols.dat` | The loader checks the compressed inputs and creates a local cache. |
| [SPICE-MACE-OFF](https://www.repository.cam.ac.uk/items/d50227cd-194f-4ba4-aeb7-2643a69f025f) | `SPICE/SPICE-MACE-OFF/` containing the two extracted XYZ files below | Cambridge repository DOI [10.17863/CAM.107498](https://doi.org/10.17863/CAM.107498). |

### Prepare SPICE

[SPICE 1.1.1 on Zenodo](https://zenodo.org/records/7258940) is the original HDF5 dataset. The benchmark uses the extended XYZ files from the Cambridge MACE-OFF23 distribution. Download both archives and extract the named files into the same directory.

| Direct download | Extracted file |
| --- | --- |
| [Training archive](https://api.repository.cam.ac.uk/server/api/core/bitstreams/b185b5ab-91cf-489a-9302-63bfac42824a/content) | `train_large_neut_no_bad_clean.xyz` |
| [Test archive](https://api.repository.cam.ac.uk/server/api/core/bitstreams/cb8351dd-f09c-413f-921c-67a702a7f0c5/content) | `test_large_neut_all.xyz` |

```bash
python experiments/train/index_spice.py
python experiments/train/train_spice.py --mode full951k --prepare-only
```

The index builder checks each file's size and SHA-256 against the [source manifest](../results/spice/k1_ep32/spice_full951k_seed0/split_manifest.json) and creates `spice_index.sqlite` beside the XYZ files. Run it once. The second command builds memory-mapped arrays. Before training, compare the generated `$TUCIP_OUTPUT_DIR/spice_full951k_cache/spice_full951k_s123_manifest.json` with the recorded split, including subset counts and shard digests. With split seed 123 the target counts are 903,166 training, 47,546 validation and 50,195 test frames after excluding 25 test overlaps and 267 duplicates.

## MD22 and Chignolin

The multi-seed runner sets weight decay to 0.005, uses a four-frame effective batch and chooses the per-system epoch budget. Run the first command to inspect a single planned run. The second command trains all systems for seeds 0, 1 and 2.

```bash
python experiments/ablations/run_benchmarks.py --datasets md22 --molecules Ac-Ala3-NHMe --seeds 0 --dry-run
python experiments/ablations/run_benchmarks.py --datasets all --seeds 0 1 2
```

For a single Ac-Ala3-NHMe run and its two additional controls, use the following commands. The controls use reconstructed feed-forward widths of 209 without the triple term and 214 without the shell features. The [archived panels](../results/ablations/md22) establish the errors but omit the original training configurations. Override the widths with `--d-ffn` on `train_md22.py` and use a separate output directory for each configuration.

```bash
python experiments/train/train_md22.py --molecule Ac-Ala3-NHMe --seed 0 --epochs 200 --weight-decay 0.005
python experiments/ablations/run_ablations.py --dataset md22 --data-root "$TUCIP_DATA_DIR/MD22" --molecule Ac-Ala3-NHMe --variants no_4body_triple no_edge_8shell --epochs 200
```

Omit `--variants` for the six original MD22 controls. For the three-seed dynamics comparisons, first run the default models and the following zero- and two-cloud controls.

```bash
python experiments/ablations/run_ablations.py --dataset md22 --data-root "$TUCIP_DATA_DIR/MD22" --molecule buckyball-catcher --variants atoms_only two_valence
for seed in 0 1 2; do
  python experiments/train/train_chignolin.py --seed "$seed" --epochs 114 --k-bond-splats 0 --d-ffn 204 --output-dir "$TUCIP_OUTPUT_DIR/ablations/chignolin/atoms_only"
  python experiments/train/train_chignolin.py --seed "$seed" --epochs 114 --k-bond-splats 2 --d-ffn 198 --output-dir "$TUCIP_OUTPUT_DIR/ablations/chignolin/two_valence"
done
python experiments/eval/chignolin_contacts.py
python experiments/eval/nve_clouds.py --chig-init min_energy
python experiments/eval/nvt_ac_ala3.py
```

The NVE default uses 20,000 steps of 0.5 fs and starts Chignolin at the lowest-energy test frame. For the first-frame control pass `--chig-init first --output "$TUCIP_OUTPUT_DIR/dynamics/nve_first.json"`. The NVT default uses five replicas per seed, 600,000 steps of 0.5 fs and 500 K.

## QM7-X

The full run reserves 25 unseen graphs before drawing training and validation frames. Run the frozen dipole probe after training all three seeds. The smaller run selects a checkpoint by validation score. Score its two test panels separately after selection.

```bash
for seed in 0 1 2; do
  first=10000
  if [ "$seed" = 0 ]; then first=15000; fi
  python experiments/train/train_qm7x.py --mode full3p6m --variant v10_qm7x_prod --seed "$seed" --epochs 8 --evaluate-test \
    --warmup-epochs 0.1 --ckpt-every-steps 10000 --first-epoch-ckpt-every-steps "$first"
done
python experiments/eval/qm7x_dipole_probe.py
python experiments/train/train_qm7x.py --mode screen100k --variant v10_qm7x_adapted --seed 0 --epochs 20
python experiments/eval/qm7x_benchmark.py --accuracy-only --label screen100k \
  --checkpoint "$TUCIP_OUTPUT_DIR/qm7x/qm7x_screen100k_v10_qm7x_adapted_seed0/checkpoints/best.pt" \
  --output "$TUCIP_OUTPUT_DIR/qm7x/screen100k_test.json"
```

The full runs used a 0.1-epoch warmup, the screen used one epoch, and seed 0 of the full runs used a 15,000-step validation interval in its first epoch. The other full-run intervals were 10,000 steps. These settings reproduce the rates and selection intervals in the logs. The commands use the current default batch limits. The historical limits were not recorded, so batch order and step counts can differ. In particular, the full run averaged about 1,069 atoms per training step in epoch 1, above the current 850-atom cap. New training logs save the batch limits under `run_settings`.

## SPICE training and transfer

Run the following Bash block after preparing the cache. The four cycles use two CUDA devices, seed 0 and one mobile cloud per atom. Each continuation reads `last.pt`, including optimizer, EMA, clipping and training history. The block keeps the earlier checkpoints in their own directories and refuses to overwrite a cycle. To resume an interrupted cycle, repeat its training command with the same flags and existing output directory.

```bash
(
  set -eu
  previous=""
  for cycle in "1 16 0.0008 0.00001 0.000016 4800" "17 32 0.00025 0.000005 0.00001 4800" "33 48 0.00018 0.000003 0.000005 3500" "49 64 0.0001 0.000002 0.000003 3500"; do
    read -r start end peak floor warm interval <<< "$cycle"
    out="$TUCIP_OUTPUT_DIR/spice/k1_ep$end"
    ckpt="$out/spice_full951k_seed0/checkpoints"
    if [ -e "$out" ]; then echo "Output exists at $out" >&2; exit 1; fi
    mkdir -p "$ckpt"
    if [ -n "$previous" ]; then cp "$previous/last.pt" "$previous/best.pt" "$ckpt/"; fi
    torchrun --standalone --nproc-per-node=2 experiments/train/train_spice.py \
      --mode full951k --seed 0 --split-seed 123 --k-bond-splats 1 --d-ffn 201 \
      --epochs "$end" --schedule-epochs "$end" --cycle-start-epoch "$start" \
      --lr "$peak" --min-lr "$floor" --warmup-start-lr "$warm" --warmup-epochs 1 \
      --ckpt-every-steps "$interval" --max-atoms 1650 --max-splat-pairs 145000 --max-graphs 88 \
      --eps-vq 0.025 --cov-s-cap 3.5 --full-norm-mix 0.15 \
      --lambda-e 2 --lambda-f 200 --ema-decay 0.9998 --stage2-energy-mult 4 \
      --stage2-ema-decay 0.9995 --output-dir "$out" --resume
    previous="$ckpt"
  done
)
```

For matched cloud-count controls replace the first cycle's model flags using this table. Keep the sampler at one mobile cloud and use a fresh directory for each run. The zero-cloud comparison also has a second cycle ending at epoch 32.

| Output under `$TUCIP_OUTPUT_DIR/spice/` | `--k-bond-splats` | `--d-ffn` | `--full-norm-mix` | `--sampler-k-bond-splats` | `--microbatch-splits` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `k0_ep16` | 0 | 204 | 0 | 1 | 1 |
| `k1_ep16` | 1 | 201 | 0.15 | 1 | 1 |
| `k2_ep16` | 2 | 198 | 0.15 | 1 | 3 |

For transfer, place `DESS66x8.zip` ([DESS](https://doi.org/10.1038/s41597-021-00833-x)), `ct200523a_si_003.zip` ([S66a8](https://doi.org/10.1021/ct200523a)) and `begdb_S66x8.zip` ([BEGDB S66x8](https://doi.org/10.1021/ct2002946)) in `$TUCIP_OUTPUT_DIR/s66_eval/raw_data/`. Place the [3B-69](https://doi.org/10.1021/acs.jctc.5b00281) Cuby files `3b69_dataset.yaml`, `3b69_geoms.yaml` and `geoms/*.xyz` in `$TUCIP_OUTPUT_DIR/3b69_eval/raw_data/`.

```bash
python experiments/eval/spice_s66.py
python experiments/eval/spice_3b69_s66a8.py --epoch 64
```

These commands share the epoch 64 checkpoint. The second checks its digest against the S66 predictions. For a different model pass `--checkpoint` to both, `--output-dir` to the first and the matching `--epoch`, `--s66-json` and `--output` to the second. The historical separation test requires `s66_separation.py --checkpoint` with a separately saved epoch 23 checkpoint. The channel audit in `lr_diagnostics.py` uses the epoch 32 model, the three full QM7-X runs and the eight-system XYZ supplied via `--pareto-xyz`. Specify `--out-json` for the audit.

## Baselines and scaling

The two baseline prediction sets can be checked without their model packages.

```bash
python experiments/baselines/transfer_baselines.py --verify-only --model mace_off23_l --output-root results/transfer/baselines
python experiments/baselines/transfer_baselines.py --verify-only --model maceles_off --output-root results/transfer/baselines
python experiments/eval/reconcile_scaling.py --validate-only
```

For fresh predictions, omit `--verify-only` and write to a new directory. Install the relevant model package and ASE in a separate environment. MACELES-OFF also requires `--maceles-checkpoint`. The baseline runner uses the original epoch 32 TUCIP records for its historical comparisons. [verify_results.py](eval/verify_results.py) recomputes the epoch 64 comparison from the saved per-geometry predictions.

For the eight-system GPU measurement use a Git checkout with CUDA, ASE, `mace-torch`, `e3nn` and CUDA-compatible builds of `torch-cluster` and `torch-geometric`. Run `python experiments/baselines/scaling_rounds.py --out-dir "$TUCIP_OUTPUT_DIR/scaling"` on an idle device. It records raw times in six balanced rounds. For a new comparison, copy both scaling ledgers outside `results/` and pass the copies to `reconcile_scaling.py` via `--pareto-json` and `--opt-json` with `--unified-dir` set to the new run directory.

[pareto_baselines.py](baselines/pareto_baselines.py) profiles individual model groups. [so3krates.py](baselines/so3krates.py) and [qm7x_comparators.py](baselines/qm7x_comparators.py) require the corresponding external model environments. [checkpoint_parity.py](eval/checkpoint_parity.py) compares two checkouts using `--base`, `--candidate` and `--output` with a common absolute `TUCIP_OUTPUT_DIR`, the trained checkpoints, ASE and the prepared QM7-X cache.
