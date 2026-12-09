# TUCIP: Tunable Unbound Clouds for Interatomic Potentials

**Can Polat**<sup>a</sup>, **Mustafa Kurban**<sup>b,c</sup>, **Erchin Serpedin**<sup>a</sup>, and **Hasan Kurban**<sup>d</sup>

<sup>a</sup> Department of Electrical and Computer Engineering, Texas A&M University, College Station, Texas, USA.<br>
<sup>b</sup> Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar.<br>
<sup>c</sup> Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey.<br>
<sup>d</sup> College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar.

## Abstract

Molecular interactions arise from extended electron distributions rather than point nuclei: local shape directs covalent overlap, while finite width and off-nuclear shift govern electrostatics and polarization. Point-atom potentials separate local bonding from external long-range modules (often needing fixed widths, dipole labels, or fragmentation), whereas explicit density models rely on grids or density supervision instead of fast conservative forces. We introduce **TUCIP** (*Tunable Unbound Clouds for Interatomic Potentials*), an exact $O(3)$-equivariant conservative potential pairing each atom with an anchored anisotropic 3D Gaussian nuclear cloud and $k \ge 0$ mobile valence clouds ($\text{TUCIP}_k$). Trained solely on energies and forces, one cloud geometry unifies analytical local overlap with finite-width global Coulomb and dispersion interactions while recovering spherical nuclear-only clouds as a special case. Across supramolecular complexes, unfragmented folded proteins, unseen chemical graphs, and broad ten-element benchmarks (MD22, Chignolin, QM7-X, and SPICE-MACE-OFF), default $\text{TUCIP}_1$ consistently matches or outperforms specialized local and long-range baselines while capturing transferable molecular dipoles and zero-shot radial, angular, and three-body intermolecular physics. Varying cloud anisotropy and valence count $k$ further exposes a tunable accuracy–cost frontier, scaling conservative force evaluation smoothly to thousand-atom proteins where nuclear-only $\text{TUCIP}_0$ runs $3.7\times$ faster with $85\%$ less memory than MACE. By bridging electronic-structure intuition and fast conservative neural potentials, TUCIP provides a strong general-purpose foundation for multiscale molecular modeling.

## Overview

`tucip` provides:

- The self-contained `TUCIP` (`k_bond_splats = 0, 1, 2, ...`) architecture, including `TUCIPMultiMol` and `TUCIPQM7X` packed multi-molecule variants (`src/tucip/model.py`, `src/tucip/data/`).
- Fused forward, first-backward, and second-backward sparse-graph Triton autograd kernels with automatic PyTorch fallbacks for CPU/macOS execution (`src/tucip/kernels.py`).
- Guarded strict-FP32 (`allow_tf32 = False`) training utilities, $O(3)$ equivariance and gradient audits, EMA calibration, and deterministic dataset protocols (`src/tucip/common.py`, `src/tucip/training.py`).
- Reproducible training, ablation, mechanistic evaluation, and same-hardware baseline scripts (`experiments/`), deterministic dataset splits (`splits/`), and recorded JSON evidence with SHA-256 inventory (`results/`).

## Installation

```bash
git clone https://github.com/KurbanIntelligenceLab/TUCIP.git
cd TUCIP
pip install .
```

Optional extras:

- `pip install ".[qm7x]"` — `h5py` for reading QM7-X HDF5 archives
- `pip install ".[triton]"` — `triton` for CUDA fused second-order sparse-graph kernels
- `pip install ".[viz]"` — `matplotlib` for plotting scripts
- `pip install ".[dev]"` — `pytest` for running the verification suite

## Minimal Usage

```python
import torch
from tucip import TUCIP

model = TUCIP(k_bond_splats=1, direct_forces=False)  # 4,994,168 active trainable params
model.eval()

# Single batch of 6 atoms (coordinates in Angstrom, atomic numbers Z)
R = torch.randn(1, 6, 3, requires_grad=True)
Z = torch.tensor([[6, 6, 8, 1, 1, 1]])

energy, forces = model(R, Z, compute_forces=True)  # F = -dE/dR
print("Energy shape:", energy.shape, "Forces shape:", forces.shape)
```

For nuclear-only high-throughput dynamics ($\text{TUCIP}_0$), pass `k_bond_splats=0, d_ffn=204`.

## Verification

Run the test suite (verifies parameter counts, `state_dict` compatibility, proper/improper $O(3)$ equivariance, finite-difference conservative force exactness, packed vs. single-molecule parity, and mechanistic invariants):

```bash
pytest tests/
```

(Tests that inspect unshipped raw archives such as `chignolin.npz` are automatically skipped when local datasets are not mounted.)

## Repository Layout

```text
TUCIP/
  src/tucip/          Core model, Triton/PyTorch kernels, training & data protocols
  experiments/        Training, ablation, mechanistic evaluation, and baseline scripts
  splits/             Deduplicated deterministic train/val/test split manifests
  results/            Recorded JSON outputs, descriptions, and SHA-256 manifest
  tests/              Unit and mechanistic verification suite
  pyproject.toml      Package metadata and optional dependency extras
  LICENSE             MIT License
```

See [experiments/README.md](experiments/README.md) for dataset setup and runner commands, and [results/README.md](results/README.md) for a guide to the recorded numerical artifacts.

## Citation

```bibtex
@misc{polat2026tucip,
  title  = {TUCIP: Tunable Unbound Clouds for Interatomic Potentials},
  author = {Polat, Can and Kurban, Mustafa and Serpedin, Erchin and Kurban, Hasan},
  year   = {2026},
  url    = {https://github.com/KurbanIntelligenceLab/TUCIP}
}
```

## License

Released under the [MIT License](LICENSE).
