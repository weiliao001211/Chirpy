"""k-Wave Python adapter with an explicit, model-independent reference speed.

k-wave-python 0.6.2 otherwise selects max(sound_speed) at every setup. Keeping
the specified reference fixed is required by Chirpy's pressure Born kernels.
The upstream solver and its time-stepping equations remain unchanged.
"""
import copy

import numpy as np
from kwave.kspaceFirstOrder import (
    _expand_for_pml_outside, _normalize_pml, _resolve_dtype, _strip_pml,
)
from kwave.solvers.kspace_solver import Simulation as _Simulation
from kwave.solvers.validation import validate_simulation


class Simulation(_Simulation):
    """Use the requested reference before constructing PML and k-space factors."""

    def _setup_pml(self):
        reference = getattr(self.medium, "sound_speed_ref", None)
        if reference is not None:
            if isinstance(reference, str):
                reductions = {"min": self.xp.min, "max": self.xp.max, "mean": self.xp.mean}
                self.c_ref = float(reductions[reference.strip().lower()](self.c0))
            else:
                self.c_ref = float(reference)
            if not np.isfinite(self.c_ref) or self.c_ref <= 0:
                raise ValueError("sound_speed_ref must be finite and positive.")
        super()._setup_pml()


def simulate(grid, medium, source, sensor, *, pml_size, pml_alpha,
             pml_inside=False, use_sg=True, use_kspace=True, smooth_p0=True,
             device="cpu", dtype=None, quiet=True, **_):
    """Upstream Python dispatch with the reference-aware Simulation class."""
    ndim = grid.dim
    pml_size = _normalize_pml(pml_size, ndim)
    pml_alpha = _normalize_pml(pml_alpha, ndim, "pml_alpha")
    validate_simulation(grid, medium, source, sensor, pml_size=pml_size)
    if not pml_inside:
        grid, medium, source, sensor = _expand_for_pml_outside(
            grid, medium, source, sensor, pml_size,
        )
    if smooth_p0 and source.p0 is not None and ndim >= 2:
        from kwave.utils.filters import smooth
        source = copy.copy(source)
        source.p0 = smooth(np.asarray(source.p0, dtype=float).reshape(tuple(grid.N)), restore_max=True)
    result = Simulation(
        grid, medium, source, sensor, device=device, dtype=_resolve_dtype(dtype),
        pml_size=pml_size, pml_alpha=pml_alpha, use_sg=use_sg,
        use_kspace=use_kspace, smooth_p0=False, quiet=quiet,
    ).run()
    return result if pml_inside else _strip_pml(result, pml_size, ndim)
