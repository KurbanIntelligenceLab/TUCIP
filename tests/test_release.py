"""Regression tests for the public data, evaluation and training interfaces."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys

import pytest
import torch

from tucip import TUCIP
from tucip.common import SplitArtifact
from tucip.data.chignolin import build_chignolin_split
from tucip.data.md22 import MD22_MOLECULES, _check_frozen_split, build_md22_split, md22_split_sizes
from tucip.training import resolve_ablation_variant_label


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_partitions():
    path = ROOT / "splits/chignolin/split_lsrm_712_seed1.json"
    assert SplitArtifact.from_dict(json.loads(path.read_text())["split"]) == build_chignolin_split()
    for molecule in MD22_MOLECULES:
        path = ROOT / "splits/md22" / molecule / "split.json"
        frozen = SplitArtifact.from_dict(json.loads(path.read_text())["split"])
        generated = build_md22_split(frozen.n_total, md22_split_sizes(molecule, frozen.n_total))
        assert generated == frozen
        _check_frozen_split(generated, path)
        with pytest.raises(ValueError, match="test_idx"):
            _check_frozen_split(replace(generated, test_idx=generated.test_idx[::-1]), path)


def test_inference_and_reload(device):
    torch.manual_seed(29)
    model = TUCIP().to(device)
    model.energy_bias.requires_grad_(False)
    flags = [p.requires_grad for p in model.parameters()]
    z = torch.tensor([[6, 8, 1, 1]], device=device)
    r = torch.randn(1, 4, 3, device=device)
    before = model.eval()(r.clone(), z, compute_forces=True)
    assert not any(p.requires_grad for p in model.parameters())
    model.train()
    assert [p.requires_grad for p in model.parameters()] == flags
    state = model.state_dict()
    state["energy_bias"] = state["energy_bias"] + 1
    model.prepare_for_inference()
    model.load_state_dict(state, strict=True)
    assert [p.requires_grad for p in model.parameters()] == flags
    energy, forces = model.prepare_for_inference()(r.clone(), z, compute_forces=True)
    torch.testing.assert_close(energy, before[0] + 1)
    torch.testing.assert_close(forces, before[1])
    assert [p.requires_grad for p in model.train().parameters()] == flags


@pytest.mark.parametrize("feature,width,count", [
    ("edge_8shell", 214, 4_996_028),
    ("4body_triple", 209, 4_991_000),
])
def test_backbone_controls(device, feature, width, count):
    flags = {f"use_{feature}": False}
    assert resolve_ablation_variant_label(**flags) == f"no_{feature}"
    model = TUCIP(d_ffn=width, **flags).to(device)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    stationary = TUCIP(k_bond_splats=0, **flags).to(device).prepare_for_inference()
    r = torch.randn(1, 4, 3, device=device)
    z = torch.tensor([[6, 8, 1, 1]], device=device)
    for value in stationary(r, z, compute_forces=True):
        assert torch.isfinite(value).all()


def test_refresh_accuracy_preserves_measurements(tmp_path):
    output = tmp_path / "family.json"
    output.write_text(json.dumps({"device": {}, "family_latency_and_memory": [{"ms": 5}]}))
    command = [sys.executable, str(ROOT / "experiments/eval/pareto_tucip.py"),
               "--refresh-accuracy-only", "--output", str(output)]
    subprocess.run(command, cwd=tmp_path, check=True, env=dict(os.environ, TUCIP_OUTPUT_DIR=str(ROOT / "results")))
    saved = output.read_bytes()
    table = json.loads(saved)
    assert table["family_latency_and_memory"] == [{"ms": 5}]
    row = table["completed_accuracy_by_system"]["Ac-Ala3-NHMe"]["anisotropic_k1"]
    assert row["seeds"] == [0, 1, 2]
    assert row["mean_test_force_mae_mev_per_ang"] == 2.1492
    run = subprocess.run(command, cwd=tmp_path, env=dict(os.environ, TUCIP_OUTPUT_DIR=str(tmp_path)))
    assert run.returncode != 0
    assert output.read_bytes() == saved


def test_spice_index_offsets_and_duplicate_geometry(tmp_path):
    from tucip.data.spice import _parse_spice_xyz_chunk

    index = runpy.run_path(str(ROOT / "experiments/train/index_spice.py"))
    frame = b'2\nsmiles="CO" config_type="DES370K Dimers" energy=-1.5\nC 0 0 0 1 2 3\nO 1 0 0 2 3 4\n'
    other = frame.replace(b"O 1", b"O 2").replace(b'"DES370K Dimers"', b'PubChem')
    sources = {}
    for part, name, chunk in (("train", index["SPICE_TRAIN_XYZ"], frame + other),
                              ("test", index["SPICE_TEST_XYZ"], frame.replace(b"-1.5", b"-0.5"))):
        (tmp_path / name).write_bytes(chunk)
        sources[part] = {"path": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()}
    with pytest.raises(ValueError, match="Source differs"):
        index["build_index"](tmp_path, {**sources, "test": {**sources["test"], "sha256": "bad"}})
    path = index["build_index"](tmp_path, sources)
    db = sqlite3.connect(path)
    try:
        rows = db.execute("SELECT part, offset, length, geometry, subset FROM frames ORDER BY part, ordinal").fetchall()
        assert rows[0][3] == rows[1][3] != rows[2][3]
        assert rows[1][4] == "DES370K Dimers" and rows[2][4] == "PubChem"
        for part, offset, length, _, _ in rows:
            data = (tmp_path / sources[part]["path"]).read_bytes()[offset:offset + length]
            z, pos, energy, *_ = _parse_spice_xyz_chunk(data)
            assert z.tolist() == [6, 8] and pos.shape == (2, 3)
            assert energy == (-1.5 if part == "train" else -0.5)
    finally:
        db.close()
    with pytest.raises(FileExistsError):
        index["build_index"](tmp_path, sources)
