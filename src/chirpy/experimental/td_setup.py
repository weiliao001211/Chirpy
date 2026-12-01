"""Shared construction for time-domain workers, independent of demo scripts."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from chirpy.data import AcquisitionData
from chirpy.geometry import ImageGrid2D, TransducerArray2D, GeometryConfigurator
from chirpy.optimization.operator import WaveOperator
from chirpy.optimization.gradient.time_grad_gpu_chunck import AdjointStateGrad
from chirpy.optimization.function import NonlinearLS
from chirpy.signals import GaussianModulatedPulse
from chirpy.utils.progress import Progress, ProgressConfig
from .td_streaming import SteppedAdjointStateGrad


@dataclass
class TimeDomainOptions:
    """Execution options shared by the controller and its workers."""
    use_gpu: bool = True
    use_encoding: bool = False
    use_offgrid: bool = False
    n_groups: int = 8
    k: int = 1
    born_k: int = 1
    seed: int = 7
    tau_fraction: float = 0.1
    acceptance_delta: int = 32
    cfl: float = 0.2
    grad_stride: int = 4
    born_tx_count: int | None = 32
    time_chunk: int = 32
    inversion_mode: str = 'joint'
    alpha_grad_backend: str = 'pressure'
    alpha_born_backend: str = 'source_p'

    def worker_settings(self):
        # Curvature sampling belongs to the controller; workers receive its Tx indices.
        return dict(
            USE_GPU=self.use_gpu, USE_ENCODING=self.use_encoding,
            USE_OFFGRID=self.use_offgrid,
            INVERSION_MODE=self.inversion_mode, MAX_CFL=self.cfl,
            ACCEPTANCE_DELTA=self.acceptance_delta,
            N_GROUPS=self.n_groups, K=self.k, BORN_K=self.born_k,
            ENCODING_SEED=self.seed, ENCODING_TAU_FRACTION=self.tau_fraction,
            STEP_GRADIENT=True, STEP_BORN=True, GRAD_FRAME_STRIDE=self.grad_stride,
            BORN_TX_COUNT=None, GRAD_TIME_CHUNK=self.time_chunk,
            SOURCE_ESTIMATION=False, CACHE_FORWARD_WF=False,
            ALPHA_GRAD_BACKEND=self.alpha_grad_backend,
            ALPHA_BORN_BACKEND=self.alpha_born_backend,
        )


def _check_reference(reference, use_gpu):
    """Retain the existing small backend-reference check before worker propagation."""
    from chirpy.optimization.operator._kwave_python import Simulation
    c = np.full((17, 17), 1500., dtype=np.float32)
    c[8, 8] = 1580.
    mask = np.zeros(c.shape, dtype=bool)
    mask[6, 6] = True
    sim = Simulation(
        SimpleNamespace(N=c.shape, spacing=(.5e-3, .5e-3), Nt=2, dt=1e-8),
        SimpleNamespace(sound_speed=c, sound_speed_ref=reference, density=1000.),
        SimpleNamespace(p_mask=mask, p=np.ones((1, 2), np.float32), p_mode='additive'),
        SimpleNamespace(mask=mask, record=['p_final']),
        pml_size=(3, 3), pml_alpha=(2., 2.),
        device='gpu' if use_gpu else 'cpu', dtype=np.float32, quiet=True,
    )
    sim.setup()
    if float(sim.c_ref) != float(reference):
        raise RuntimeError('The k-Wave backend did not honor sound_speed_ref. Use the same corrected backend as acquisition.')


def build_context(setup, models, observations, pulse, settings, *, grad_type=None):
    """Worker-only construction; the demo defines its modules explicitly."""
    c, alpha = models
    encoded = settings['USE_ENCODING']
    _check_reference(setup.reference, settings['USE_GPU'])

    grid = ImageGrid2D(xi=setup.x, yi=setup.y)
    flags = np.ones(setup.positions.shape[1], dtype=bool)
    array = TransducerArray2D(positions=setup.positions, is_tx=flags, is_rx=flags)
    geometry = GeometryConfigurator(grid, array, use_offgrid=settings.get("USE_OFFGRID", False))
    geometry.select_tx(indices=setup.tx_ids)
    geometry.configure_acceptance(delta=settings['ACCEPTANCE_DELTA'])
    acq = AcquisitionData(array=observations, grid=grid, tx_array=array,
                          time=setup.time, c0=setup.reference)
    pulse_config = {k: v for k, v in setup.source.items() if k != 'type'}
    op = WaveOperator(
        data=acq, geom_config=geometry,
        pulse=GaussianModulatedPulse(**pulse_config), time_axis=setup.time,
        record_time=float(setup.time[-1]),
        medium_params=dict(sound_speed=c, alpha_coeff=alpha, alpha_power=setup.exponent,
                           alpha_mode=None if setup.physics == 'atten_disp' else 'no_dispersion',
                           sound_speed_ref=setup.reference),
        c_ref=setup.reference, cfl=settings['MAX_CFL'], use_gpu=settings['USE_GPU'],
        kwave_backend="python",
        use_encoding=encoded, encoding_seed=settings['ENCODING_SEED'],
        record_full_wf=encoded,
        tau_max=settings['ENCODING_TAU_FRACTION'] * float(setup.time[-1]) if encoded else 0.0,
        pml_size=setup.pml_size, pml_alpha=setup.pml_alpha, pml_inside=False,
        progress=Progress(ProgressConfig(enabled=False)),
    )
    if op.nt_record != len(pulse) or not np.array_equal(op.observation_time_axis, setup.time):
        raise ValueError('Worker time axis does not match the sampled source and observations.')
    op.pulse = np.pad(np.asarray(pulse, np.float32)[None], ((0, 0), (0, op.nt-len(pulse))))

    evaluator = grad_type or (AdjointStateGrad if encoded else SteppedAdjointStateGrad)
    kwargs = dict(
        K=settings['K'], born_K=settings['BORN_K'], seed=settings['ENCODING_SEED'],
        streaming=True, source_estimation=False, cache_forward_wf=False,
        # A later joint stage may release attenuation from zero. Keep the complete c derivative.
        lossless=settings['INVERSION_MODE'] == 'c_only' and not np.any(alpha),
        time_chunk=settings['GRAD_TIME_CHUNK'],
        alpha_grad_backend=settings['ALPHA_GRAD_BACKEND'],
        alpha_born_backend=settings['ALPHA_BORN_BACKEND'],
    )
    if encoded:
        kwargs['n_groups'] = settings['N_GROUPS']
    else:
        kwargs.update(step_gradient=settings['STEP_GRADIENT'], step_born=settings['STEP_BORN'],
                      grad_stride=settings['GRAD_FRAME_STRIDE'], born_tx_count=None)
    grad = evaluator(op, **kwargs)
    fun = NonlinearLS(op, grad_eval=grad, normalize=False, sync_value=True, reuse_last=True)
    return SimpleNamespace(op=op, grad=grad, ge=grad, fun=fun)
