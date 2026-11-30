"""Persistent CUDA workers for non-encoded time-domain shots."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import multiprocessing as mp
import os
from types import SimpleNamespace

import numpy as np

from .td_streaming import SteppedAdjointStateGrad, _simulation, _receivers
from chirpy.optimization.function import NonlinearLS


def _init_worker(device, setup, models, observations, pulse, settings):
    # Spawned workers enter their device before constructing the operator.
    if device is not None:
        import cupy as cp
        cp.cuda.Device(device).use()

    from .td_setup import build_context
    global _worker
    _worker = build_context(setup, models, observations, pulse, settings)
    _worker.grad.set_residual_callback(None)
    op = _worker.op
    # These extra full copies are only used by set_tx_subset and get_field.
    # The worker's shard and receiver order are fixed for its lifetime.
    op._obs_elem_full = None
    op._fields.pop("obs_data", None)
    print(f"[WORKER] pid={os.getpid()} | GPU={device} | Tx={op.n_tx}", flush=True)


def _worker_ready():
    return os.getpid()


def _run_shard(action, c, a, arguments):
    op, grad, fun = _worker.op, _worker.grad, _worker.fun
    op._update_medium_from_model(c, kind="c")
    op._update_medium_from_model(a, kind="alpha")
    if action == "gradient":
        kinds, stride = arguments
        grad.grad_stride = stride
        totals = grad._stepped_gradient(kinds)
        residuals = grad._last_residuals_for_born
        grad._last_residuals_for_born = None
        return totals, residuals.astype(np.float32, copy=False)
    if action == "value" and op._is_offgrid():
        value = 0.0
        for tx in range(op.n_tx):
            rx = grad._rx_mask_for_tx_current(tx)
            mask, pulse = op._build_source_for_tx(tx)
            sim, _ = _simulation(op, mask, pulse, rx)
            while sim.t < op.nt:
                sim.step()
            residual = _receivers(op, sim, rx, tx_idx=tx) - op.obs_data_full[tx]
            residual[~grad._accept_vec_for_tx(tx)] = 0.0
            weight = fun._weight_elem_for_streaming_tx(
                tx, n_rx_full=op.n_rx_full, n_rx_elem=op.n_rx_full, nt=op.nt)
            weighted = residual * weight
            value += 0.5 * float(np.vdot(weighted, weighted).real)
        return value
    if action == "value":
        return fun._value_streaming(c if arguments == "c" else a, kind=arguments)

    indices, directions, src_tol, residuals = arguments
    if action == "born_data":
        return np.stack([data[0] for _, data in grad._born_shots(indices, directions, src_tol)])
    if action == "joint_born":
        normal = np.zeros((2, 2), dtype=np.float64)
        rhs = np.zeros(2, dtype=np.float64)
        for residual, (_, data) in zip(
            residuals, grad._born_shots(indices, directions, src_tol), strict=True,
        ):
            j = np.asarray(data, dtype=np.float64).reshape(2, -1)
            normal += j @ j.T
            rhs -= j @ residual.ravel()
        return normal, rhs
    raise ValueError(f"Unknown worker operation: {action}")


class ShotWorkers:
    """One persistent process per shard, with each process pinned to one GPU."""

    @classmethod
    def from_operator(cls, op, *, devices, processes_per_gpu=1, n_groups=8, k=1,
                      seed=7, grad_stride=4):
        """Workers inherit geometry, sampled source and physics from the visible operator."""
        from .td_setup import TimeDomainOptions
        grid = op._geom.grid
        time = op.observation_time_axis
        setup = SimpleNamespace(
            x=grid.xi, y=grid.yi, positions=op._geom.tx_array.positions,
            tx_ids=op.tx_elem_indices, time=time, reference=op.c_ref,
            exponent=float(op.medium.alpha_power),
            physics='atten_disp' if op.medium.alpha_mode is None else 'atten_nodisp',
            # Actual samples below are authoritative, including a filtered pulse.
            source=(op._pulse_info['attrs'] if op._pulse_info['Type'] == 'GaussianModulatedPulse' else {}),
            pml_size=op.pml_x_size, pml_alpha=op.pml_x_alpha,
        )
        options = TimeDomainOptions(
            use_gpu=op.use_gpu, use_encoding=op.use_encoding,
            use_offgrid=op._is_offgrid(), acceptance_delta=op._geom.delta,
            n_groups=n_groups, k=k, born_k=k, seed=seed, grad_stride=grad_stride,
            tau_fraction=op.tau_max / float(time[-1]) if op.use_encoding else 0.,
            cfl=op.c_ref * op.dt / min(op.dx, op.dy),
        )
        return cls(tuple(devices), processes_per_gpu, setup, (op.model_c, op.model_a),
                   np.asarray(op.obs_data_full[:, op.idx_elem2kw, :op.nt_record], dtype=np.float32),
                   op.pulse[0, :op.nt_record].copy(), options.worker_settings())

    def __init__(self, devices, processes_per_gpu, s, models, observations, pulse, settings):
        self.n_tx = len(s.tx_ids)
        # Contiguous shards keep residual rows and the global Born subset in
        # the original Tx order. Round-robin workers across the GPU IDs.
        self.devices = (devices * processes_per_gpu)[:self.n_tx]
        self.shards = np.array_split(np.arange(self.n_tx), len(self.devices))
        self.setup = s
        self.models = models
        self.observations = observations
        self.pulse = pulse
        self.settings = settings

    def __enter__(self):
        self.stack = ExitStack()
        self.executors = []
        context = mp.get_context("spawn")
        try:
            ready = {}
            for worker, (device, rows) in enumerate(zip(self.devices, self.shards)):
                state = SimpleNamespace(**vars(self.setup))
                state.tx_ids = self.setup.tx_ids[rows]
                executor = self.stack.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=context, initializer=_init_worker,
                    initargs=(device, state, self.models, self.observations[rows], self.pulse, self.settings),
                ))
                self.executors.append(executor)
                ready[executor.submit(_worker_ready)] = worker
            self._receive(ready, "startup")
        except BaseException:
            self.stack.close()
            raise
        finally:
            self.observations = None
        return self

    def __exit__(self, exc_type, exc, tb):
        return self.stack.__exit__(exc_type, exc, tb)

    def _receive(self, pending, action):
        results = {}
        for future in as_completed(pending):
            worker = pending[future]
            try:
                results[worker] = future.result()
            except Exception as exc:
                for task in pending:
                    task.cancel()
                raise RuntimeError(
                    f"TD {action} failed on worker {worker + 1} (GPU {self.devices[worker]}): {exc}"
                ) from exc
        return [results[worker] for worker in sorted(results)]

    def run(self, action, op, arguments):
        pending = {
            self.executors[i].submit(_run_shard, action, op.model_c, op.model_a, args): i
            for i, args in arguments
        }
        return self._receive(pending, action)

    def born(self, action, op, indices, directions, src_tol, residuals=None):
        indices = np.asarray(indices, dtype=np.intp)
        arguments = []
        for i, rows in enumerate(self.shards):
            selected = indices[(indices >= rows[0]) & (indices <= rows[-1])]
            if selected.size:
                r = None if residuals is None else residuals[selected]
                arguments.append((i, (selected - rows[0], directions, src_tol, r)))
        print(f"[TD PARALLEL] {action} | {indices.size}/{self.n_tx} Tx | "
              f"{len(arguments)} workers", flush=True)
        return self.run(action, op, arguments)


class ParallelAdjointStateGrad(SteppedAdjointStateGrad):
    def __init__(self, op, *, workers, **kwargs):
        super().__init__(op, **kwargs)
        self._workers = workers

    def _stepped_gradient(self, kinds):
        print(f"[TD PARALLEL] gradient | {self._op.n_tx} Tx | "
              f"{len(self._workers.shards)} workers | {'+'.join(kinds)}", flush=True)
        parts = self._workers.run(
            "gradient", self._op,
            [(i, (kinds, self.grad_stride)) for i in range(len(self._workers.shards))],
        )
        totals, residuals = zip(*parts)
        self._last_residuals_for_born = np.concatenate(residuals, axis=0)
        if self._residual_callback is not None:
            self._residual_callback(self._last_residuals_for_born.astype(np.float64))
        return tuple(np.sum(blocks, axis=0, dtype=np.float64) for blocks in zip(*totals))

    def _born_shots(self, indices, directions, src_tol):
        # Single-parameter Jv feeds the existing CG/SGD diagnostics and step.
        parts = self._workers.born("born_data", self._op, indices, directions, src_tol)
        for tx, data in zip(indices, (row for part in parts for row in part), strict=True):
            yield tx, [data]

    def build_joint_born_step_system(self, c, alpha, d_c, d_alpha, *, src_tol=0.0,
                                     average_over_last_encodings=True, damping=0.0, verbose=True):
        op = self._op
        op._update_medium_from_model(c, kind="c")
        op._update_medium_from_model(alpha, kind="alpha")
        if self._last_residuals_for_born is None:
            raise RuntimeError("Evaluate the joint gradient before computing a Born step.")
        parts = self._workers.born(
            "joint_born", op, self.born_tx, {"c": d_c, "alpha": d_alpha},
            src_tol, self._last_residuals_for_born,
        )
        matrices, vectors = zip(*parts)
        normal = np.sum(matrices, axis=0)
        rhs = np.sum(vectors, axis=0)
        scale = self.dt * self.born_scale
        normal *= scale
        rhs *= scale
        normal += damping * np.eye(2)
        if verbose:
            print(f"[TD-BORN] A={normal}\n[TD-BORN] b={rhs}", flush=True)
        return normal, rhs

    def objective_value(self, m, kind):
        self._op._update_medium_from_model(m, kind=kind)
        return sum(self._workers.run(
            "value", self._op, [(i, kind) for i in range(len(self._workers.shards))],
        ))


class ParallelNonlinearLS(NonlinearLS):
    def _value_streaming(self, m, *, kind):
        return self._ge.objective_value(m, kind)
