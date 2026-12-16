# Tunable Unbound Clouds for Interatomic Potentials

[Paper (PDF)](https://arxiv.org/pdf/2612.21153) · [Hugging Face](https://huggingface.co/kurbanintelligencelab/TUCIP)

**Can Polat**<sup>a</sup>, **Mustafa Kurban**<sup>b,c</sup>, **Erchin Serpedin**<sup>a</sup>, and **Hasan Kurban**<sup>d,b</sup>

<sup>a</sup> Department of Electrical and Computer Engineering, Texas A&M University, College Station, Texas, USA.<br>
<sup>b</sup> Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar.<br>
<sup>c</sup> Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey.<br>
<sup>d</sup> College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar.

**TUCIP** is a conservative $O(3)$-equivariant interatomic potential trained on energies and forces. Each atom anchors an anisotropic Gaussian cloud and carries $k$ mobile valence clouds. Their positions and shapes determine local overlap, electrostatic screening and dispersion. The default model uses one mobile cloud per atom. Setting $k=0$ reduces the cost of force evaluation.

[Experiment guide](experiments/README.md) · [Recorded results](results/README.md) · [Mathematical checks](theory/TUCIP.lean)

## Selected results

| Measurement | Configuration | Result |
| --- | --- | --- |
| [SPICE-MACE-OFF](results/spice/k1_ep64/spice_full951k_seed0/panel_results.json) mean over seven subsets | $k=1$, epoch 64, seed 0 | Energy MAE 0.0861 meV/atom and force MAE 2.7862 meV/Å |
| [QM7-X dipole probe](results/diagnostics/qm7x_frozen_dipole_probe.json) on 25 unseen molecular graphs | Frozen model, three seeds | Keeping the learned charge positions reduced dipole MAE by 15.5% compared with moving the same charges to the nuclei |
| [Energy and forces on 2,002 atoms](results/pareto/pareto_speed_memory_accuracy.json) | $k=0$, one solvated protein, RTX 5090 | 91.36 ms median latency and 4.52 GiB peak allocated memory |

These are recorded measurements. The [results guide](results/README.md) defines the averages, controls and measurement conditions.

## Install and run

Use Python 3.10 or later. From a checkout of this repository, install the package and test dependencies.

```bash
python -m pip install ".[dev,qm7x]"
```

The example uses randomly initialized weights to check the interface. Supply trained weights for physical predictions.

```python
import torch
from tucip import TUCIP

model = TUCIP(k_bond_splats=1).prepare_for_inference()
positions = torch.tensor([[[0., 0., 0.], [0.958, 0., 0.], [-0.240, 0.927, 0.]]])
atomic_numbers = torch.tensor([[8, 1, 1]])
energy, forces = model(positions, atomic_numbers, compute_forces=True)
print(energy.shape, forces.shape)
```

Coordinates are in Å. The model computes forces as the negative position gradient of the energy. Conservative force evaluation freezes parameter gradients in evaluation mode. Calling `model.train()` restores their previous settings. For the nuclear-only benchmark use `TUCIP(k_bond_splats=0, d_ffn=204)`.

The core package supports PyTorch on CPU. Install `.[triton]` for the fused CUDA kernels on a supported GPU. The packed variants are `TUCIPMultiMol` and `TUCIPQM7X`. Raw training data and trained weights are external inputs.

## Verify

```bash
python experiments/eval/verify_results.py
python experiments/eval/reconcile_scaling.py --validate-only
python -m pytest -q -rs tests
```

The first command uses only the Python standard library. It checks the evidence inventory and recomputes selected statistics. The second checks the scaling records with NumPy. The test suite covers symmetry, force derivatives, packed evaluation, checkpoint loading, split reconstruction and training utilities. Dataset-dependent tests use local archives when available.

The [Lean file](theory/TUCIP.lean) checks mathematical statements in exact real arithmetic under the hypotheses stated there. In a Lean 4.33.1 project with mathlib at `0df444a360eaa60ab8c11dca51a86af692955474`, run `lake env lean /path/to/TUCIP/theory/TUCIP.lean`.

## Citation

```bibtex
@misc{polat2026tunable,
  title={Tunable Unbound Clouds for Interatomic Potentials},
  author={Can Polat and Mustafa Kurban and Erchin Serpedin and Hasan Kurban},
  year={2026},
  eprint={2612.21153},
  archivePrefix={arXiv},
  primaryClass={cond-mat.mtrl-sci},
  url={https://arxiv.org/abs/2612.21153},
}
```

## License

Released under the [MIT License](LICENSE).
