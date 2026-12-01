"""Public compatibility and cache behavior across the WaveOperator refactor."""

from types import SimpleNamespace

import numpy as np
import pytest

from chirpy.data import ImageData
from chirpy.geometry import ImageGrid2D, TransducerArray2D, GeometryConfigurator
from chirpy.optimization.algorithm import CG_Time
from chirpy.optimization.operator import WaveOperator
from chirpy.signals import GaussianModulatedPulse


def operator(backend="python", encoded=False):
    grid = ImageGrid2D(nx=24, ny=24, dx=1e-3, dy=1e-3)
    array = TransducerArray2D.from_ring_array_2D(grid, r=8e-3, n=8, snap_to_grid=True)
    geometry = GeometryConfigurator(grid, array)
    geometry.select_tx(indices=[0, 4])
    geometry.configure_acceptance(delta=-1)
    return WaveOperator(
        dict(
            sound_speed=np.full((24, 24), 1500.0, np.float32),
            alpha_coeff=np.zeros((24, 24), np.float32),
            alpha_mode="no_dispersion",
        ),
        15e-6,
        geom_config=geometry,
        pulse=GaussianModulatedPulse(f0=3e5),
        c_ref=1500.0,
        pml_size=4,
        pml_alpha=2.0,
        kwave_backend=backend,
        use_encoding=encoded,
        record_full_wf=False,
        use_tqdm=False,
    )


def test_legacy_progress_and_zero_absorption_cpp():
    op = operator("cpp")
    assert op.kwave_backend == "cpp"
    assert op.medium.alpha_mode is None
    assert not op._progress.cfg.enabled


def test_cache_tracks_pulse_and_encoding_and_clear_retains_observations():
    op = operator(encoded=True)
    op.enc_weights = np.array([1.0, -1.0], np.float32)
    op.enc_delays = np.zeros(2, np.int32)
    op.forward(op.model_c)
    assert op._cache_matches_current_medium()
    op.enc_weights[0] *= -1
    assert not op._cache_matches_current_medium()
    op.enc_weights[0] *= -1
    assert op._cache_matches_current_medium()
    op.pulse = np.roll(op.pulse, 2, axis=-1)
    assert not op._cache_matches_current_medium()
    op.set_obs(np.zeros((2, 8, op.nt_record)))
    observed = op.get_field("obs_data").copy()
    op.clear_cache()
    assert op._cache is None
    np.testing.assert_array_equal(op.get_field("obs_data"), observed)
    with pytest.raises(KeyError, match="fwd_data"):
        op.get_field("fwd_data")


class LegacyQuadratic:
    def __init__(self):
        self._op = SimpleNamespace(use_encoding=False)
        self._ge = SimpleNamespace(_op=self._op)
        self.last_misfit = np.nan

    def value(self, model, *, kind):
        self.last_misfit = float(0.5 * np.sum((model - 1490.0) ** 2))
        return self.last_misfit

    def gradient(self, model, *, kind):
        self.value(model, kind=kind)
        return model - 1490.0


def test_default_cg_accepts_original_gradient_without_born_api():
    fun = LegacyQuadratic()
    grid = ImageGrid2D(nx=4, ny=4, dx=1e-3)
    model = ImageData(np.full((4, 4), 1500.0), grid=grid)
    before = fun.value(model.array, kind="c")
    solver = CG_Time()
    solver.solve(fun, model, kind="c", n_iter=2, verbose=False)
    assert fun.value(model.array, kind="c") < before
    assert solver.get_record()["accepted"].all()


def test_explicit_born_still_requires_a_directional_derivative():
    fun = LegacyQuadratic()
    model = ImageData(np.full((4, 4), 1500.0))
    with pytest.raises(AttributeError, match="directional_data_perturbation"):
        CG_Time(step_mode="born").solve(fun, model, kind="c", n_iter=1, verbose=False)
