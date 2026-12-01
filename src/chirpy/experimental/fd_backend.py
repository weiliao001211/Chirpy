"""Helmholtz objective, discrete adjoint and Born products for frequency-domain inversion."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing as mp
import time
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import hankel1

from chirpy.geometry import GeometryConfigurator, ImageGrid2D, TransducerArray2D
from chirpy.optimization.gradient.adjoint_helmholtz import HelmholtzAdjointGrad as _CoreHelmholtzAdjointGrad
from chirpy.optimization.operator.functions.HelmholtzSolver import HelmholtzSolver
from chirpy.optimization.operator.functions.ringingRemovalFilt import ringingRemovalFilt
from chirpy.optimization.operator.helmholtz import HelmholtzOperator as _CoreHelmholtzOperator


class FrequencyWorker:
    """One factorization per GPU at a time. Receiver spectra stay in element order."""

    def __init__(self, s, device):
        self.s = s
        self.device = device
        if device is not None:
            import cupy as cp
            cp.cuda.Device(device).use()
        self.solver = self.cached = None
        pad = s.pad
        self.inner = (slice(pad, -pad if pad else None),) * 2
        self.x = s.x[0] + (np.arange(len(s.x) + 2 * pad) - pad) * s.dx
        self.y = s.y[0] + (np.arange(len(s.y) + 2 * pad) - pad) * s.dy
        self.shape = (len(self.y), len(self.x))

        grid = ImageGrid2D(xi=self.x, yi=self.y)
        flags = np.ones(s.positions.shape[1], dtype=bool)
        array = TransducerArray2D(positions=s.positions, is_tx=flags, is_rx=flags)
        geom = GeometryConfigurator(grid, array, use_offgrid=s.offgrid)
        if s.offgrid:
            lin, weights = geom.elem_grid_mapper.support_arrays()
            rows, slots = np.nonzero(lin >= 0)
            cols, weights = lin[rows, slots], weights[rows, slots]
        else:
            cols = geom.elem_lin_idx
            rows = np.arange(len(cols))
            weights = np.ones(len(cols))
        self.rx = csr_matrix((weights.astype(np.float32), (rows, cols)),
                             shape=(len(flags), int(np.prod(self.shape))))
        self.tx = self.rx[s.tx_ids].T.tocsc()
        self.conversion = float(_CoreHelmholtzOperator.alpha_db_to_internal(1., s.exponent))

    def _factor(self, fi, c, a):
        if self.cached is not None:
            old_fi, old_c, old_a = self.cached
            if fi == old_fi and np.array_equal(c, old_c) and np.array_equal(a, old_a):
                return
        self.solver = self.cached = None
        s = self.s
        freq = s.freqs[fi]
        c_pad = np.pad(np.asarray(c, np.float64), s.pad, constant_values=s.reference)
        a_pad = np.pad(np.asarray(a, np.float64), s.pad) * self.conversion
        print(f"[FD LU] {freq/1e6:.6f} MHz | GPU={self.device}", flush=True)
        self.solver = HelmholtzSolver(
            self.x, self.y, c_pad, a_pad, freq, +1, s.pml_alpha, s.pad * s.dx,
            canUseGPU=self.device is not None, attenuation_model="power_law",
            alpha_power=s.exponent, alpha_mode=s.alpha_mode,
            stencil_vmin=s.stencil_bounds[0], stencil_vmax=s.stencil_bounds[1],
            power_law_k2=s.power_law_k2,
        )
        if self.device is not None and not self.solver.canUseGPU:
            raise RuntimeError("HelmholtzSolver did not enable GPU block LU.")
        self.cached = fi, np.array(c, copy=True), np.array(a, copy=True)

    def _kernels(self, kinds):
        hs = self.solver
        info = SimpleNamespace(
            _sign=1,
            _cache=SimpleNamespace(HS=hs, attenuation_model=hs.attenuation_model,
                                   alpha_power=hs.alpha_power, alpha_mode=hs.alpha_mode,
                                   power_law_k2=hs.power_law_k2),
            get_field={"freq": hs.f, "PML": hs.PML}.__getitem__,
        )
        internal = hs.s + 1j * hs.alpha_param
        return [_CoreHelmholtzAdjointGrad._external_deriv_fn(
            hs.s if kind == "c" and self.s.lossless_c else internal, info, kind,
        ) for kind in kinds]

    def _field(self, rhs, *, adjoint=False):
        return self.solver.solve(rhs, adjoint=adjoint, return_virt=False)[0]

    def _predict(self, shot_slice, amplitude):
        rhs = self.tx[:, shot_slice].toarray().reshape((*self.shape, -1), order="F")
        wf = self._field(rhs * np.complex64(amplitude))
        return wf, self._sample(wf)

    def _sample(self, wf):
        return (self.rx @ wf.reshape((self.rx.shape[1], -1), order="F")).T

    def predict(self, fi, c, a, amplitude):
        self._factor(fi, c, a)
        prediction = np.empty(self.s.mask.shape, dtype=np.complex128)
        for first in range(0, len(self.s.tx_ids), self.s.tx_batch_size):
            rows = slice(first, first + self.s.tx_batch_size)
            prediction[rows] = self._predict(rows, amplitude)[1]
        return np.where(self.s.mask, prediction, 0.)

    def calibrate(self, fi):
        """Fit discrete unit-node water response to the outgoing analytical Green function."""
        s = self.s
        self._factor(fi, np.full(s.shape, s.reference), np.zeros(s.shape))
        ids = np.unique(np.arange(min(4, len(s.tx_ids))) * len(s.tx_ids) // min(4, len(s.tx_ids)))
        _, raw = self._predict(ids, 1.0)
        delta = s.positions[:, s.tx_ids[ids], None] - s.positions[:, None, :]
        distance = np.linalg.norm(delta, axis=0)
        mask = s.mask[ids] & (distance > 0)
        if not np.any(mask):
            raise ValueError("No non-self water paths available for calibration.")
        greens = 0.25j * hankel1(0, (2. * np.pi * s.freqs[fi] / s.reference) * distance[mask])
        kappa = np.vdot(greens, raw[mask]) / np.vdot(greens, greens)
        if not np.isfinite(kappa) or abs(kappa) <= np.finfo(np.float64).tiny:
            raise FloatingPointError(f"Invalid water calibration at {s.freqs[fi]/1e6:.6f} MHz.")
        self.solver = self.cached = None
        return kappa

    def evaluate(self, fi, c, a, amplitude, observed, kinds, directions=None, tx_subset=None):
        s = self.s
        started = time.perf_counter()
        shots = np.arange(len(s.tx_ids)) if tx_subset is None else np.asarray(tx_subset)
        if (shots.ndim != 1 or shots.size == 0 or shots.dtype.kind not in "iu"
                or np.any(shots < 0) or np.any(shots >= len(s.tx_ids))
                or np.unique(shots).size != shots.size):
            raise ValueError("tx_subset must contain distinct valid Tx row indices.")
        self._factor(fi, c, a)
        kernels = self._kernels(kinds)
        phi = 0.
        grad = [np.zeros(s.shape, np.float64) for _ in kinds]
        residuals = np.empty((len(shots), observed.shape[1]), dtype=np.complex128)
        perturbations = [np.empty_like(residuals) for _ in kinds] if directions is not None else []
        if directions is not None:
            virtual = [kernel * np.pad(direction, s.pad)
                       for kernel, direction in zip(kernels, directions)]
        mass_context = SimpleNamespace(_cache=SimpleNamespace(HS=self.solver))

        for first in range(0, len(shots), s.tx_batch_size):
            rows = slice(first, first + s.tx_batch_size)
            tx_rows = shots[rows]
            wf, pred = self._predict(tx_rows, amplitude)
            mask = s.mask[tx_rows]
            p = np.where(mask, pred, 0.).astype(np.complex128)
            obs = observed[tx_rows]
            if s.source_estimation:
                energy = np.sum(abs(p)**2, axis=1)
                scaling = np.divide(np.sum(p.conj() * obs, axis=1), energy,
                                    out=np.zeros(len(p), complex), where=energy > 0)
            else:
                scaling = np.ones(len(p), dtype=np.complex128)
            r = np.where(mask, scaling[:, None] * p - obs, 0.)
            residuals[rows] = r
            if directions is None:
                phi += .5 * np.vdot(r, r).real
                if kinds:
                    rhs = (self.rx.T @ r.T).reshape(wf.shape, order="F")
                    lam = self._field(rhs, adjoint=True)
                    for j in range(wf.shape[-1]):
                        lm = _CoreHelmholtzAdjointGrad._apply_k2_mass_adjoint_to_lambda(lam[..., j], mass_context)
                        product = np.conj(scaling[j] * wf[..., j]) * lm
                        for g, kernel in zip(grad, kernels):
                            g -= (np.conj(kernel) * product).real[self.inner]
            else:
                for d, kernel in zip(perturbations, virtual):
                    source = _CoreHelmholtzOperator.apply_k2_mass_to_source(mass_context, kernel[..., None] * wf)
                    q = np.where(mask, -self._sample(self._field(source)), 0.).astype(np.complex128)
                    if s.source_estimation:
                        num = np.sum(q.conj() * r + scaling[:, None] * p.conj() * q, axis=1)
                        derivative = np.divide(-num, energy, out=np.zeros_like(scaling), where=energy > 0)
                        q = scaling[:, None] * q + derivative[:, None] * p
                    d[rows] = q
        result = (float(phi), grad, residuals, perturbations)
        if (not np.isfinite(phi) or not all(np.isfinite(v).all()
                for v in [*grad, residuals, *perturbations])):
            raise FloatingPointError(f"Nonfinite Helmholtz result at {s.freqs[fi]/1e6:.6f} MHz.")
        label = "Born" if directions is not None else "gradient" if kinds else "misfit"
        print(f"[FD {label.upper()}] {s.freqs[fi]/1e6:.6f} MHz | GPU={self.device} | "
              f"{len(shots)} Tx | batch={s.tx_batch_size} | "
              f"{time.perf_counter()-started:.2f}s", flush=True)
        return result


def _init_worker(s, device):
    global _worker
    _worker = FrequencyWorker(s, device)


def _worker_job(method, args):
    return getattr(_worker, method)(*args)


class FrequencyPool:
    def __init__(self, s, devices, *, frequencies=None, medium_params=None,
                 pml_size=12, pml_alpha=2., source_estimation=True, tx_batch_size=32,
                 stencil_bounds=(1400., 1600.), power_law_k2='full'):
        # Existing main scripts pass their setup directly. Demos may instead
        # pass GeometryConfigurator and ordinary physical parameters.
        if frequencies is not None:
            geom, med = s, dict(medium_params or {})
            grid = geom.grid
            s = SimpleNamespace(
                x=grid.xi, y=grid.yi, dx=grid.dx, dy=grid.dy, shape=grid.shape,
                positions=geom.tx_array.positions, tx_ids=geom.get_tx_elem_indices(),
                mask=geom.get_elem_mask(), offgrid=geom.is_offgrid(),
                freqs=np.asarray(frequencies, dtype=float), pad=pml_size, pml_alpha=pml_alpha,
                reference=float(med.get('sound_speed_ref', 1500.)),
                exponent=float(med.get('alpha_power', 1.5)), alpha_mode=med.get('alpha_mode'),
                power_law_k2=power_law_k2, stencil_bounds=stencil_bounds,
                source_estimation=source_estimation, tx_batch_size=tx_batch_size,
                # Joint inversion may release attenuation from a zero start.
                lossless_c=False,
            )
        self.s, self.devices = s, tuple(devices)

    def __enter__(self):
        if len(self.devices) <= 1:
            self.local = FrequencyWorker(self.s, next(iter(self.devices), None))
        else:
            with ExitStack() as setup:
                self.executors = [setup.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=mp.get_context("spawn"),
                    initializer=_init_worker, initargs=(self.s, dev),
                )) for dev in self.devices]
                self.stack = setup.pop_all()
        return self

    def __exit__(self, *args):
        if len(self.devices) > 1:
            self.stack.close()
        else:
            self.local = None

    def run(self, method, jobs):
        if len(self.devices) <= 1:
            return [getattr(self.local, method)(*job) for job in jobs]
        futures = [self.executors[job[0] % len(self.devices)].submit(_worker_job, method, job)
                   for job in jobs]
        return [future.result() for future in futures]


class HelmholtzOperator:
    """Frequency selection, model state, and Helmholtz worker dispatch."""

    def __init__(self, pool, source, observations):
        self.pool, self.source, self.observations = pool, source, observations
        self.use_encoding = False
        self.dt = 1.0

    @property
    def sound_speed(self):
        return self.model_c

    @property
    def alpha_coeff(self):
        return self.model_a

    def _update_medium_from_model(self, model, kind):
        name = {"c": "model_c", "alpha": "model_a"}[kind]
        setattr(self, name, np.array(model, copy=True))

    def set_step(self, indices, c, a):
        self.indices = np.array(indices, copy=True)
        self._update_medium_from_model(c, "c")
        self._update_medium_from_model(a, "alpha")

    def run(self, c, a, kinds, directions=None, tx_subset=None):
        jobs = [
            (int(i), c, a, self.source[i], self.observations[..., i], kinds, directions)
            for i in self.indices
        ]
        if tx_subset is not None:
            jobs = [(*job, tx_subset) for job in jobs]
        return self.pool.run("evaluate", jobs)

    def forward(self, model, *, kind='c'):
        self._update_medium_from_model(model, kind)
        jobs = [(int(i), self.model_c, self.model_a, self.source[i]) for i in self.indices]
        return np.stack(self.pool.run('predict', jobs), axis=-1)


class HelmholtzAdjointGrad:
    """Existing adjoint gradients, source projection derivatives and Born products."""

    def __init__(self, op, *, born_tx_count=None, tx_ids=None, gradient_filter_setup=None):
        self._op = op
        self.pool, self.source, self.observations = op.pool, op.source, op.observations
        observations = self.observations
        n_tx = len(observations)
        if n_tx < 1 or (born_tx_count is not None and
                        (type(born_tx_count) is not int or born_tx_count < 1)):
            raise ValueError("born_tx_count must be a positive integer or None; at least one Tx is required.")
        count = n_tx if born_tx_count is None else min(born_tx_count, n_tx)
        self.born_tx = np.arange(count, dtype=int) * n_tx // count
        self.born_scale = n_tx / count
        self.dt = 1.0
        self.tx_ids = np.arange(n_tx) if tx_ids is None else np.asarray(tx_ids, dtype=int)
        if self.tx_ids.shape != (n_tx,):
            raise ValueError("tx_ids must give one physical element ID for each observation row.")
        if self.born_scale != 1.0:
            print(f"[BORN] fixed physical Tx IDs: {self.tx_ids[self.born_tx].tolist()}", flush=True)
        self.last_misfit = np.nan
        self._filter_setup = gradient_filter_setup
        self._gradient_parts = None
        self._gradient_indices = None
        self.gradient_preconditioner = (self._filter_direction_gradient
                                        if gradient_filter_setup is not None else None)

    @property
    def indices(self):
        return self._op.indices

    def _update_medium_from_model(self, model, kind):
        self._op._update_medium_from_model(model, kind)

    def _run(self, c, a, kinds, directions=None, tx_subset=None):
        return self._op.run(c, a, kinds, directions, tx_subset)

    def _models(self, m, kind):
        return (m, self._op.model_a) if kind == "c" else (self._op.model_c, m)

    def _gradient(self, c, a, kinds):
        self._update_medium_from_model(c, "c")
        self._update_medium_from_model(a, "alpha")
        jobs = self._run(c, a, kinds)
        self.last_misfit = sum(result[0] for result in jobs)
        r = np.stack([result[2] for result in jobs])
        self._last_residuals_for_born = r.view(np.float64)
        parts = list(zip(*(result[1] for result in jobs)))
        if self.gradient_preconditioner is not None:
            self._gradient_parts = dict(zip(kinds, parts))
            self._gradient_indices = self.indices.copy()
        return [sum(values) for values in parts]

    def _filter_direction_gradient(self, gradient, *, kind, active_mask=None):
        """Legacy per-frequency ringing removal for the CG search gradient.

        True gradients, residuals, Born products and values remain unchanged.
        Active boundary entries are removed before and after the spatial filter.
        """
        if (self._gradient_parts is None or kind not in self._gradient_parts
                or not np.array_equal(self.indices, self._gradient_indices)):
            raise RuntimeError("Evaluate the matching gradient before filtering its search direction.")
        s = self._filter_setup
        mean_velocity = float(np.mean(self._op.model_c))
        result = np.zeros_like(gradient, dtype=np.float64)
        for fi, part in zip(self.indices, self._gradient_parts[kind]):
            part = np.array(part, dtype=np.float64, copy=True)
            if active_mask is not None:
                part[active_mask] = 0.0
            result += ringingRemovalFilt(s.x, s.y, part, mean_velocity,
                                          float(s.freqs[fi]), .75, np.inf)
        return result

    def evaluate(self, m, *, kind):
        return self._gradient(*self._models(m, kind), (kind,))[0]

    def evaluate_joint(self, c, a):
        return tuple(self._gradient(c, a, ("c", "alpha")))

    def directional_data_perturbation(self, m, direction, *, kind, src_tol=0.,
                                      average_over_last_encodings=True, return_per_encoding=False):
        jobs = self._run(*self._models(m, kind), (kind,), (direction,))
        # Real/imag packing preserves the complex Euclidean norm in CG_Time/SGD.
        return np.stack([result[3][0] for result in jobs]).view(np.float64)

    def sampled_born_data(self, m, direction, *, kind, src_tol=0.):
        subset = self.born_tx if self.born_scale != 1.0 else None
        jobs = self._run(*self._models(m, kind), (kind,), (direction,), tx_subset=subset)
        return np.stack([result[3][0] for result in jobs]).view(np.float64)

    def build_joint_born_step_system(self, c, a, dc, da, *, src_tol=0.,
                                     average_over_last_encodings=True, damping=0., verbose=False):
        subset = self.born_tx if self.born_scale != 1.0 else None
        jobs = self._run(c, a, ("c", "alpha"), (dc, da), tx_subset=subset)
        normal = np.eye(2) * damping
        rhs = np.zeros(2)
        for _, _, residual, (jc, ja) in jobs:
            j = np.stack((jc.ravel(), ja.ravel()))
            normal += self.born_scale * (j.conj() @ j.T).real
            rhs -= self.born_scale * (j.conj() @ residual.ravel()).real
        if verbose:
            print(f"[FD BORN] {len(self.born_tx)}/{len(self.tx_ids)} Tx | scale={self.born_scale:g}\n"
                  f"[FD BORN] A={normal}\n[FD BORN] b={rhs}", flush=True)
        return normal, rhs


class NonlinearLS:
    """Least-squares value and the optimizer interface for a frequency operator."""

    def __init__(self, operator, source=None, observations=None, *, grad_eval=None,
                 born_tx_count=None, tx_ids=None, gradient_filter_setup=None):
        # Preserve the original NonlinearLS(pool, source, observations) API.
        self._op = (operator if isinstance(operator, HelmholtzOperator)
                    else HelmholtzOperator(operator, source, observations))
        self._ge = grad_eval if grad_eval is not None else HelmholtzAdjointGrad(
            self._op, born_tx_count=born_tx_count, tx_ids=tx_ids,
            gradient_filter_setup=gradient_filter_setup)
        if self._ge._op is not self._op:
            raise ValueError('The objective and gradient must share the same frequency operator.')
        self.last_misfit = np.nan

    def __getattr__(self, name):
        # Existing main scripts also access Born sampling and gradient diagnostics here.
        return getattr(object.__getattribute__(self, '_ge'), name)

    def set_step(self, indices, c, a):
        self._op.set_step(indices, c, a)

    def gradient(self, m, *, kind):
        result = self._ge.evaluate(m, kind=kind)
        self.last_misfit = self._ge.last_misfit
        return result

    def gradient_joint(self, c, a):
        result = self._ge.evaluate_joint(c, a)
        self.last_misfit = self._ge.last_misfit
        return result

    def value(self, m, *, kind):
        op = self._op
        op._update_medium_from_model(m, kind)
        self.last_misfit = sum(result[0] for result in op.run(op.model_c, op.model_a, ()))
        return self.last_misfit


# Compatibility with existing experiment scripts.
FrequencyOperator = HelmholtzOperator
FrequencyAdjointGrad = HelmholtzAdjointGrad
FrequencyObjective = NonlinearLS
