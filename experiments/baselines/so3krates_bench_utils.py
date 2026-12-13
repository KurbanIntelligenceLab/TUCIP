from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree


def patch_mlff_geometry_embed_none() -> None:
    """Allow GeometryEmbed.setup with sphc_normalization=None under jax>=0.12."""
    from mlff.nn.embed.embed import GeometryEmbed

    if getattr(GeometryEmbed.setup, "_patched_sphc_none", False):
        return

    orig_setup = GeometryEmbed.setup

    def _patched_setup(self) -> None:
        if self.sphc_normalization is None:
            object.__setattr__(self, "sphc_normalization", 1.0)  # placeholder avoids jnp.float32(None) crash
            try:
                orig_setup(self)
            finally:
                object.__setattr__(self, "sphc_normalization", None)
            self._lambda = None  # triggers official _init_sphc_zeros in __call__
        else:
            orig_setup(self)

    _patched_setup._patched_sphc_none = True
    GeometryEmbed.setup = _patched_setup


def build_so3krates_edges(positions: np.ndarray, r_cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Build directed neighbor pairs within r_cut, returning -1 padding if empty."""
    coords = np.asarray(positions, dtype=np.float32)
    pairs = cKDTree(coords).query_pairs(r=float(r_cut), output_type="ndarray")
    if len(pairs) == 0:
        return np.array([-1], dtype=np.int32), np.array([-1], dtype=np.int32)
    idx_i = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int32)
    idx_j = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int32)
    return idx_i, idx_j


def init_so3krates_model(
    F: int,
    init_z: np.ndarray,
    init_pos: np.ndarray,
    r_cut: float = 5.0,
    n_layer: int = 6,
    degrees: tuple[int, ...] = (1, 2, 3),
    seed: int = 0,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Initialize official mlff So3krates with sphc_normalization=None and return trainable params."""
    from mlff.nn.representation import So3krates
    from mlff.properties import md17_property_keys

    jax.config.update("jax_default_matmul_precision", "highest")
    patch_mlff_geometry_embed_none()

    deg_list = [int(d) for d in degrees]
    net = So3krates(
        F=int(F),
        n_layer=int(n_layer),
        prop_keys=md17_property_keys,
        geometry_embed_kwargs={
            "degrees": deg_list,
            "r_cut": float(r_cut),
            "sphc_normalization": None,
        },
    )

    pos_np = np.asarray(init_pos, dtype=np.float32)
    z_np = np.asarray(init_z, dtype=np.int32)
    ii0, jj0 = build_so3krates_edges(pos_np, float(r_cut))
    init_inputs = {
        "R": jnp.asarray(pos_np, dtype=jnp.float32),
        "z": jnp.asarray(z_np, dtype=jnp.int32),
        "idx_i": jnp.asarray(ii0, dtype=jnp.int32),
        "idx_j": jnp.asarray(jj0, dtype=jnp.int32),
    }

    variables = net.init(jax.random.PRNGKey(int(seed)), init_inputs)
    params_only = {"params": variables["params"]}  # exclude per-atom/pair sown 'record' buffers
    n_trainable_params = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(variables["params"])))
    n_record_buffers = int(sum(int(x.size) for x in jax.tree_util.tree_leaves(variables.get("record", {}))))
    collections = sorted(str(k) for k in variables.keys())

    meta_dict = {
        "F": int(F),
        "n_layer": int(n_layer),
        "r_cut": float(r_cut),
        "degrees": deg_list,
        "sphc_normalization": None,
        "init_mode": "official_mlff_random_init_sphc_zeros",
        "weight_scale": 1.0,
        "n_trainable_params": n_trainable_params,
        "n_record_buffers": n_record_buffers,
        "variable_collections": collections,
    }
    return net, params_only, meta_dict


def check_finite_energy_forces(energy: Any, forces: Any) -> tuple[bool, float, float]:
    """Check finiteness of predicted energy and forces and return summary scalars."""
    e_arr = np.asarray(energy, dtype=np.float64)
    f_arr = np.asarray(forces, dtype=np.float64)
    is_finite = bool(np.isfinite(e_arr).all() and np.isfinite(f_arr).all())
    energy_val = float(e_arr.reshape(-1)[0]) if e_arr.size == 1 else float(np.sum(e_arr))
    max_abs_force = float(np.max(np.abs(f_arr))) if f_arr.size > 0 else 0.0
    return is_finite, energy_val, max_abs_force
