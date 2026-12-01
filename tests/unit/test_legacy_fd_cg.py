"""The original complex-slowness CG uses the current Helmholtz Jacobian."""

import numpy as np
import pytest

from chirpy.data import AcquisitionData, ImageData
from chirpy.geometry import ImageGrid2D, TransducerArray2D, GeometryConfigurator
from chirpy.optimization.algorithm.cg import CG
from chirpy.optimization.function import NonlinearLS
from chirpy.optimization.gradient.adjoint_helmholtz import HelmholtzAdjointGrad
from chirpy.optimization.operator import HelmholtzOperator


def problem(custom_kernel):
    grid = ImageGrid2D(nx=24, ny=24, dx=1e-3)
    array = TransducerArray2D.from_ring_array_2D(grid, r=9e-3, n=8, snap_to_grid=True)
    geom = GeometryConfigurator(grid, array)
    geom.configure_acceptance(delta=0)
    options = dict(
        geom_config=geom,
        sign_conv=-1,
        pml_size=3e-3,
        pml_alpha=2.0,
        stencil_vmin=1400.0,
        stencil_vmax=1600.0,
    )
    op = HelmholtzOperator(freq=1.2e5, **options)
    truth = np.full(grid.shape, 1 / 1500.0 + 1j * 1e-7)
    truth[10:14, 10:14] = 1 / 1470.0 + 1j * 2e-7
    observed = op.forward(truth).copy()
    acq = AcquisitionData(
        observed[..., None], grid=grid, tx_array=array, freqs=np.array([1.2e5])
    )
    op = HelmholtzOperator(data=acq, f_idx=0, **options)
    kernel = (
        (
            lambda m, o: (
                8 * np.pi**2 * o.frequency**2 * o.get_field("PML") / o.get_field("V")
            )
        )
        if custom_kernel
        else None
    )
    grad = HelmholtzAdjointGrad(op, deriv_fn=kernel)
    return grid, op, grad, observed


@pytest.mark.parametrize("custom_kernel", [False, True])
@pytest.mark.parametrize("phase", [False, True])
def test_reduced_jacobian_matches_finite_differences(custom_kernel, phase):
    grid, op, grad, observed = problem(custom_kernel)
    op._atten_phase = phase
    model = np.full(grid.shape, 1 / 1490.0 + 1j * 1.2e-7)
    direction = np.random.default_rng(5).standard_normal(grid.shape) * 1e-6
    kind = "alpha0" if phase else "s"
    gradient = grad.evaluate(model, observed)
    actual = grad.directional_data_perturbation(model, direction, kind=kind)
    residual = op.get_field("scaling")[:, None] * op.forward(model) - observed
    slope = float(np.vdot(gradient, direction).real)
    data_slope = float(np.vdot(residual, actual).real)
    assert abs(slope - data_slope) / max(abs(data_slope), 1e-30) < 0.005

    def prediction(m):
        grad.evaluate(m, observed)
        return op.get_field("scaling")[:, None] * op.forward(m)

    perturbation = (1j if phase else 1.0) * direction
    epsilon = 0.03
    reference = (
        prediction(model + epsilon * perturbation)
        - prediction(model - epsilon * perturbation)
    ) / (2 * epsilon)
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    assert error < 0.01


def test_original_cg_updates_internal_attenuation_with_the_correct_sign():
    grid, op, grad, observed = problem(True)
    model = ImageData(np.full(grid.shape, 1 / 1500.0 + 0j), grid=grid)
    objective = NonlinearLS(op, grad_eval=grad)
    op._atten_phase = True
    objective.gradient(model.array)
    before = objective.last_misfit
    solver = CG()
    solver.solve(objective, model, n_iter=1, mode="imag")
    assert objective.last_misfit < before
    assert np.isfinite(model.array).all()
    assert solver.get_record()["atten"].shape[:2] == grid.shape
