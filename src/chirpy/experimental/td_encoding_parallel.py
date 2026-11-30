"""Parallel first-order grouped encoding, using the original GPU gradient/Born.

The controller draws codes. Each persistent worker owns only the physical
observations of groups assigned to it; it runs the existing CUDA evaluator.
No second-order/stepped gradient kernel is substituted here.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import multiprocessing as mp
import time
from types import SimpleNamespace

import numpy as np

from chirpy.optimization._source_encoding import GroupedEncoding
from chirpy.optimization.gradient.base import GradientEvaluator
from chirpy.optimization.gradient.time_grad_gpu_chunck import AdjointStateGrad
from chirpy.optimization.function import NonlinearLS
from .td_parallel import ShotWorkers as ReceiveMixin


class AssignedEncodingGrad(AdjointStateGrad):
    """Only code selection changes; forward, adjoint and Born stay inherited."""
    def _draw_encoding(self, row):
        w, d = self.assigned_encodings[row]
        return w.copy(), d.copy()


def _build_context(setup, models, observations, pulse, settings, count):
    from .td_setup import build_context
    local = dict(settings, USE_ENCODING=True, N_GROUPS=1, K=count,
                 BORN_K=min(settings['BORN_K'], count))
    return build_context(setup, models, observations, pulse, local,
                         grad_type=AssignedEncodingGrad)


def _init(device, setup, models, pulse, settings, assignments, factory):
    if device is not None:
        import cupy as cp
        cp.cuda.Device(device).use()
    global _contexts
    _contexts = []
    for group, rows, tx_rows, observations in assignments:
        state = SimpleNamespace(**vars(setup))
        state.tx_ids = setup.tx_ids[tx_rows]
        ctx = factory(state, models, observations, pulse, settings, len(rows))
        ctx.group, ctx.rows, ctx.tx_rows = group, rows, tx_rows
        _contexts.append(ctx)


def _ready():return True


def _release(ctx):
    if not ctx.ge._cache_forward_wf:
        ctx.op._cache = None
        for name in ('wf_fwd', 'wf_adj', 'fwd_data', 'fwd_data_kw'):
            ctx.op._fields.pop(name, None)


def _job(action, c, a, weights, delays, weight, selected, arguments):
    results = []
    for ctx in _contexts:
        op, ge, fun = ctx.op, ctx.ge, ctx.fun
        state = None
        if action == 'gradient_probe':
            # Reuse the existing reference-based cache guard for optional
            # same-code CG beta; do not discard CACHE_FORWARD_WF histories.
            from chirpy.optimization.algorithm.cg_time_joint import CG_Time_Joint
            state = CG_Time_Joint._snapshot_gradient_state(None, fun)
        op._update_medium_from_model(c, kind='c')
        op._update_medium_from_model(a, kind='alpha')
        codes = [(weights[row, ctx.tx_rows].copy(), delays[row, ctx.tx_rows].copy()) for row in ctx.rows]
        ge.assigned_encodings = codes
        ge._w = fun._w = weight
        if action in ('gradient', 'gradient_probe'):
            kinds = arguments
            if kinds == ('c', 'alpha'):data = fun.gradient_joint(c, a)
            else:data = (fun.gradient(c if kinds[0] == 'c' else a, kind=kinds[0]),)
            residual = ge._last_residuals_for_born
            results.append((ctx.rows, data, np.asarray(residual, np.float64)))
            ge._last_residuals_for_born = None
        elif action == 'value':
            kind = arguments
            value = fun._value_reuse_last(c if kind == 'c' else a, codes, kind=kind)
            results.append((ctx.rows, value))
        else:
            local = np.flatnonzero(np.isin(ctx.rows, selected))
            if not len(local):continue
            # The global Born selection is a prefix of sample-major rows;
            # within each group/shard this remains a prefix of its own codes.
            if not np.array_equal(local, np.arange(len(local))):
                raise ValueError('Born sampling must preserve the code prefix in every group')
            ge._last_encodings = codes
            ge._born_K = len(local)
            if action == 'born_data':
                direction, kind, src_tol = arguments
                data = ge.directional_data_perturbation(c if kind == 'c' else a, direction,
                    kind=kind, src_tol=src_tol, return_per_encoding=True)
            elif action == 'joint_born':
                dc, da, residual, src_tol = arguments
                ge._last_residuals_for_born = np.stack([residual[int(row)] for row in ctx.rows[local]])
                data = ge.build_joint_born_step_system(c, a, dc, da, src_tol=src_tol,
                    damping=0., verbose=False)
                ge._last_residuals_for_born = None
            else:raise ValueError(action)
            results.append((ctx.rows[local], data))
        if state is not None:
            CG_Time_Joint._restore_gradient_state(None, fun, state)
        _release(ctx)
    return results


class EncodingWorkers(ReceiveMixin):
    def __init__(self, devices, processes_per_gpu, setup, models, observations, pulse,
                 settings, *, context_factory=_build_context):
        self.layout = GroupedEncoding(len(setup.tx_ids), settings['N_GROUPS'], settings['K'])
        self.devices = (devices * processes_per_gpu)[:self.layout.size]
        self.shards = np.array_split(np.arange(self.layout.size), len(self.devices))
        self.setup, self.models, self.observations = setup, models, observations
        self.pulse, self.settings, self.factory = pulse, settings, context_factory

    def __enter__(self):
        self.stack, self.executors = ExitStack(), []
        try:
            pending = {}
            for i, (device, rows) in enumerate(zip(self.devices, self.shards)):
                assignments = []
                for group in np.unique(self.layout.row_group_ids[rows]):
                    code_rows = rows[self.layout.row_group_ids[rows] == group]
                    tx_rows = self.layout.groups[group]
                    assignments.append((int(group), code_rows, tx_rows, self.observations[tx_rows]))
                executor = self.stack.enter_context(ProcessPoolExecutor(max_workers=1,
                    mp_context=mp.get_context('spawn'), initializer=_init,
                    initargs=(device, self.setup, self.models, self.pulse, self.settings, assignments, self.factory)))
                self.executors.append(executor)
                pending[executor.submit(_ready)] = i
            self._receive(pending, 'first-order encoded startup')
        except BaseException:self.stack.close();raise
        finally:self.observations = None
        return self

    def run(self, action, op, weights, delays, weight, *, selected=None, arguments=None):
        pending = {}
        for i, rows in enumerate(self.shards):
            if selected is not None and not np.intersect1d(rows, selected).size:continue
            args = arguments
            if action == 'joint_born':
                dc, da, residual, src_tol = arguments
                # Transfer only this worker's selected residual rows, rather
                # than broadcasting the entire encoded data tensor to all GPUs.
                required = np.intersect1d(rows, selected)
                args = dc, da, {int(row):residual[row] for row in required}, src_tol
            pending[self.executors[i].submit(_job, action, op.model_c, op.model_a,
                weights, delays, weight, selected, args)] = i
        return [item for part in self._receive(pending, action) for item in part]


class ParallelEncodingGrad(AdjointStateGrad):
    """Aggregate the unchanged per-code gradients in global sample-major order."""
    def __init__(self, op, *, workers, K, born_K, n_groups, seed=None, weight=1.,
                 source_estimation=False, cache_forward_wf=False, **unused):
        if source_estimation:raise ValueError('Parallel encoding requires a known source')
        GradientEvaluator.__init__(self)
        self.attach_operator(op)
        self._op, self._workers, self.dt, self._w = op, workers, op.dt, weight
        self.encoding_layout = GroupedEncoding(op.n_tx, n_groups, K)
        self._K, self._born_K = self.encoding_layout.size, n_groups * born_K
        self._rng = np.random.default_rng(seed)
        self._streaming = True
        self._remote_observations = True
        self._use_source_estimation = self._full_SE = False
        self._cache_forward_wf = bool(cache_forward_wf)
        self._residual_callback = self._last_encodings = self._last_scalings = None
        self._last_residuals_for_born = None
        self._last_pred_for_born = self._last_obs_for_born = self._last_accept_masks_for_born = None
        self.clear_last_forward_wf_for_born()
        self._calls = {}

    def _start(self, name):
        self._calls[name] = self._calls.get(name, 0) + 1
        print(f'[ENC] {name} #{self._calls[name]} start | {self.encoding_layout.n_groups} groups, '
              f'{self._K} super-sources | {len(self._workers.shards)} workers', flush=True)
        return time.perf_counter()

    def _end(self, name, start):
        print(f'[ENC] {name} #{self._calls[name]} done | {time.perf_counter()-start:.1f}s', flush=True)

    def _draw_codes(self):
        return list(zip(*(self.encoding_layout.draw_one(self._rng, row, self._op.tau_step)
                          for row in range(self._K))))

    def _codes(self, encodings=None):
        if encodings is None:
            weights, delays = self._draw_codes()
        else:weights, delays = zip(*encodings)
        weights, delays = np.asarray(weights, np.float32), np.asarray(delays, np.int32)
        self.encoding_layout.validate(weights, delays)
        return weights, delays

    def _evaluate(self, kinds, encodings=None, *, probe=False):
        weights, delays = self._codes(encodings)
        self._last_encodings = [(w.copy(), d.copy()) for w, d in zip(weights, delays)]
        self._op.enc_weights, self._op.enc_delays = weights[-1].copy(), delays[-1].copy()
        start = self._start('gradient')
        parts = self._workers.run('gradient_probe' if probe else 'gradient',
            self._op, weights, delays, self._w, arguments=kinds)
        totals = [np.zeros_like(self._op.model_c, np.float64) for _ in kinds]
        residual = np.empty((self._K, 1, self._op.n_rx_full, self._op.nt), np.float64)
        for rows, gradients, r in parts:
            for total, gradient in zip(totals, gradients):total += len(rows) * gradient / self._K
            residual[rows] = r
        self._last_residuals_for_born = residual
        if self._residual_callback is not None:self._residual_callback(residual)
        self._end('gradient', start)
        return tuple(totals)

    def evaluate(self, m, q=None, *, kind='c'):
        if q is not None:raise ValueError('Encoded gradients calculate their own residuals')
        self._op._update_medium_from_model(m, kind=kind)
        return self._evaluate((kind,))[0]

    gradient = evaluate

    def evaluate_joint(self, c, a):
        self._op._update_medium_from_model(c, kind='c')
        self._op._update_medium_from_model(a, kind='alpha')
        return self._evaluate(('c', 'alpha'))

    def _born_codes(self, average):
        if not self._last_encodings:raise RuntimeError('Evaluate the encoded gradient before Born')
        if not average:raise ValueError('Grouped Born requires average_over_last_encodings=True')
        return self._codes(self._last_encodings), np.arange(self._born_K)

    def directional_data_perturbation(self, m, direction, *, kind, src_tol=0.,
                                     average_over_last_encodings=True, return_per_encoding=False, **unused):
        self._op._update_medium_from_model(m, kind=kind)
        (weights, delays), selected = self._born_codes(average_over_last_encodings)
        start = self._start('born')
        parts = self._workers.run('born_data', self._op, weights, delays, self._w,
            selected=selected, arguments=(direction, kind, src_tol))
        data = np.empty((len(selected), 1, self._op.n_rx_full, self._op.nt), np.float64)
        for rows, values in parts:data[rows] = values
        self._end('born', start)
        return data if return_per_encoding else data.mean(axis=0)

    def build_joint_born_step_system(self, c, alpha, d_c, d_alpha, *, src_tol=0.,
                                    average_over_last_encodings=True, damping=0., verbose=False):
        self._op._update_medium_from_model(c, kind='c')
        self._op._update_medium_from_model(alpha, kind='alpha')
        if self._last_residuals_for_born is None:raise RuntimeError('Restore base residual before Born')
        (weights, delays), selected = self._born_codes(average_over_last_encodings)
        start = self._start('joint_born')
        parts = self._workers.run('joint_born', self._op, weights, delays, self._w, selected=selected,
            arguments=(d_c, d_alpha, self._last_residuals_for_born, src_tol))
        normal, rhs = np.zeros((2, 2)), np.zeros(2)
        for rows, (A, b) in parts:
            normal += len(rows) * A / len(selected)
            rhs += len(rows) * b / len(selected)
        normal += damping * np.eye(2)
        self._end('joint_born', start)
        return normal, rhs


class ParallelEncodingLS(NonlinearLS):
    def _value_reuse_last(self, m, enc_list, *, kind):
        self._op._update_medium_from_model(m, kind=kind)
        weights, delays = self._ge._codes(enc_list)
        start = self._ge._start('value')
        parts = self._ge._workers.run('value', self._op, weights, delays, self._w, arguments=kind)
        value = sum(len(rows) * loss for rows, loss in parts) / self._ge._K
        self._ge._end('value', start)
        return value + self._eval_reg(m, kind)[0]

    def _value_fresh_K(self, m, K, *, kind):
        if K != self._ge._K:raise ValueError('Value and gradient must use the configured grouped code count')
        # Keep objective and gradient RNGs independent, as in the serial path.
        plan = self._ge.encoding_layout
        codes = [plan.draw_one(self._rng, row, self._op.tau_step) for row in range(K)]
        return self._value_reuse_last(m, codes, kind=kind)

    def gradient_on_encodings(self, m, enc_list, *, kind):
        self._op._update_medium_from_model(m, kind=kind)
        return self._ge._evaluate((kind,), enc_list, probe=True)[0] + self._eval_reg(m, kind)[1]

    def gradient_joint_on_encodings(self, c, a, enc_list):
        self._op._update_medium_from_model(c, kind='c')
        self._op._update_medium_from_model(a, kind='alpha')
        gc, ga = self._ge._evaluate(('c', 'alpha'), enc_list, probe=True)
        return gc + self._eval_reg(c, 'c')[1], ga + self._eval_reg(a, 'alpha')[1]
