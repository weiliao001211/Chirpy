"""Non-encoded pressure gradients and Born steps for time-domain inversion.

The time stencils match time_grad_gpu_chunck.py. Wavefields stay on the
simulation device. k-Wave Python 0.6.2 supplies the time integrator and PML.
"""
from __future__ import annotations

import time

import numpy as np
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import _expand_for_pml_outside
from chirpy.optimization.operator._kwave_python import Simulation
from kwave.utils.conversion import db2neper

from chirpy.optimization.algorithm import CG_Time, SGD
from chirpy.optimization.gradient.time_grad_gpu_chunck import (
    AdjointStateGrad, _is_no_dispersion_mode,
)


def _host(array, xp):
    return array if xp is np else xp.asnumpy(array)


def _simulation(op, mask, source_rows, rx_mask=None):
    source = kSource()
    source.mask = source.p_mask = mask
    source.p = op._pmat_internal_f_to_kwave_c(mask, source_rows)
    source.p_mode = op.src_mode
    sensor = kSensor(mask=rx_mask, record=["p"] if rx_mask is not None else ["p_final"])
    grid, medium = op._grid_tpl, op.medium
    pml = (op.pml_y_size, op.pml_x_size)
    if not op.pml_inside:
        grid, medium, source, sensor = _expand_for_pml_outside(grid, medium, source, sensor, pml)
        interior = tuple(slice(n, -n if n else None) for n in pml)
    else:
        interior = (slice(None), slice(None))
    sim = Simulation(
        grid, medium, source, sensor,
        device=op._kwave_device, dtype=op._kwave_dtype,
        pml_size=pml, pml_alpha=(op.pml_y_alpha, op.pml_x_alpha),
        use_sg=True, use_kspace=True, smooth_p0=False, quiet=True,
    ).setup()
    return sim, interior


def _receivers(op, sim, rx_mask, tx_idx=None):
    """Same receiver row permutation and zero padding as WaveOperator."""
    lin_f = op._mask_lin_f(rx_mask)
    if op._is_offgrid():
        rows = op._select_sensor_rows_c_as_internal_f(
            _host(sim.sensor_data["p"], sim.xp), rx_mask, lin_f)
        return op._grid_receiver_to_element_full(rows, lin_f, tx_idx=tx_idx).astype(np.float32)
    out = np.zeros((op.n_rx_full, op.nt), dtype=np.float32)
    out[np.searchsorted(op._rx_lin_idx_full, lin_f)] = op._select_sensor_rows_c_as_internal_f(
        _host(sim.sensor_data["p"], sim.xp), rx_mask, lin_f
    )
    return out


class _PressureKernels:
    def __init__(self, grad, xp, kinds):
        self.xp = xp
        self.kinds = kinds
        op = grad._op
        self.dt = op.dt
        self.nt = op.nt
        self.inv_dt2 = 1.0 / (self.dt * self.dt)
        self.c_absorption = "c" in kinds and not grad._lossless
        self.c_main = xp.asarray(grad._build_kernel("c")[0]) if "c" in kinds else None

        if self.c_absorption or "alpha" in kinds:
            c = xp.asarray(op.model_c, dtype=xp.float32)
            y = float(op.medium.alpha_power)
            tan = float(np.tan(np.pi * y / 2.0))
            self.dispersion = abs(tan) >= 1e-7 and not _is_no_dispersion_mode(op.medium.alpha_mode)
            ky = 2.0 * xp.pi * xp.fft.fftfreq(op.ny, d=op.dy)
            kx = 2.0 * xp.pi * xp.fft.fftfreq(op.nx, d=op.dx)
            k2 = ky[:, None] ** 2 + kx[None, :] ** 2
            self.l1 = None if abs(y / 2.0) < 1e-12 else (k2 ** (y / 2.0)).astype(xp.float32)
            self.l2 = (k2 ** ((y + 1.0) / 2.0)).astype(xp.float32) if self.dispersion else None
            if self.c_absorption:
                a = xp.asarray(db2neper(op.model_a, y), dtype=xp.float32)
                self.c_abs = -2.0 * a * (y - 1.0) * c ** (y - 2.0)
                self.c_disp = 2.0 * a * y * c ** (y - 1.0) * tan if self.dispersion else None
            if "alpha" in kinds:
                self.a_abs = xp.asarray(grad._build_kernel("alpha")[1])
                self.a_disp = self.a_abs * c * tan if self.dispersion else None

    def _space(self, frame, multiplier):
        if multiplier is None:
            return frame
        fft = self.xp.fft
        return fft.ifft2(fft.fft2(frame) * multiplier).real.astype(self.xp.float32)

    def frames(self, sim, interior, stride):
        # The legacy centered stencils look one frame ahead. k-Wave allocates
        # a new pressure array on each step, so four references suffice.
        pressure = [None] * 4
        for n in range(0, self.nt, stride):
            while sim.t <= min(n + 1, self.nt - 1):
                slot = sim.t % 4
                sim.step()
                pressure[slot] = sim.p[interior]
            prev2 = pressure[max(n - 2, 0) % 4]
            prev = pressure[max(n - 1, 0) % 4]
            cur = pressure[n % 4]
            next_frame = pressure[min(n + 1, self.nt - 1) % 4]
            out = []
            if "c" in self.kinds:
                qc = self.xp.zeros_like(cur)
                if 2 <= n < self.nt - 1:
                    d2_now = (next_frame - 2.0 * cur + prev) * self.inv_dt2
                    d2_prev = (cur - 2.0 * prev + prev2) * self.inv_dt2
                    qc = self.c_main * (0.5 * (d2_now + d2_prev))
                if self.c_absorption:
                    dp = (next_frame - prev) / (2.0 * self.dt)
                    if n > 0:
                        dp = 0.5 * (dp + (cur - prev2) / (2.0 * self.dt))
                    qc += self.c_abs * self._space(dp, self.l1)
                    if self.c_disp is not None:
                        qc += self.c_disp * self._space(0.5 * (cur + prev), self.l2)
                out.append(qc)
            if "alpha" in self.kinds:
                # The previous-index backward stencil repeats p[1]-p[0]
                # at its first three indices, as in the dense path.
                if n < 2:
                    dp = (pressure[1] - pressure[0]) / self.dt
                else:
                    dp = (prev - prev2) / self.dt
                qa = -self.a_abs * self._space(dp, self.l1)
                if self.a_disp is not None:
                    qa += self.a_disp * self._space(prev, self.l2)
                out.append(qa)
            yield n, out
        # The last sampled derivative may precede the last receiver sample.
        while sim.t < self.nt:
            sim.step()


class _PressureInjection:
    """Update the pressure source at k-Wave's split-density injection point."""

    def __init__(self, op, scatter, interior, kind):
        xp = scatter.xp
        self.sim = scatter
        self.interior = interior
        self.dt = op.dt
        self.trapezoid = kind == "c"
        self.integral = xp.zeros_like(scatter.p[interior])
        self.buffer = xp.zeros_like(scatter.p)
        self.csrc = xp.asarray(op._kwave_pressure_source_scale_map())
        self.scales = [
            2 * self.dt / (scatter.ndim * scatter.c0[interior] * di)
            for di in scatter.spacing
        ]
        increments = self.increments = [None] * scatter.ndim
        scatter._source_p_ops = [
            lambda t, field, axis=axis: field + increments[axis]
            for axis in range(scatter.ndim)
        ]

    def step(self, rhs):
        self.integral += rhs
        integral = self.integral - 0.5 * rhs if self.trapezoid else self.integral
        source_p = (integral * self.dt) / self.csrc
        self.buffer[self.interior] = source_p * self.scales[0]
        self.increments[0] = self.sim._diff(self.buffer, self.sim.source_kappa)
        if self.sim.spacing[0] == self.sim.spacing[1]:
            self.increments[1] = self.increments[0]
        else:
            self.buffer[self.interior] = source_p * self.scales[1]
            self.increments[1] = self.sim._diff(self.buffer, self.sim.source_kappa)
        self.sim.step()


class SteppedAdjointStateGrad(AdjointStateGrad):
    """Optional streaming paths. The parent still provides the dense paths."""

    def __init__(self, op, *, step_gradient, step_born, grad_stride, born_tx_count, **kwargs):
        super().__init__(op, **kwargs)
        self.step_gradient = step_gradient
        self.step_born = step_born
        self.grad_stride = grad_stride
        count = op.n_tx if born_tx_count is None else min(born_tx_count, op.n_tx)
        self.born_tx = np.arange(count, dtype=int) * op.n_tx // count
        self.born_scale = op.n_tx / count
        if self.born_scale != 1.0:
            print(f"[BORN] fixed physical Tx IDs: {op.tx_elem_indices[self.born_tx].tolist()}", flush=True)

    def _streaming_grad(self, m, kind):
        if not self.step_gradient:
            return super()._streaming_grad(m, kind)
        self._op._update_medium_from_model(m, kind=kind)
        return self._stepped_gradient((kind,))[0]

    def _streaming_joint_grad(self, c, alpha):
        if not self.step_gradient:
            return super()._streaming_joint_grad(c, alpha)
        self._op._update_medium_from_model(c, kind="c")
        self._op._update_medium_from_model(alpha, kind="alpha")
        return self._stepped_gradient(("c", "alpha"))

    def _stepped_gradient(self, kinds):
        op = self._op
        if op.obs_data_full is None:
            raise RuntimeError("Call set_obs() before gradient evaluation.")
        stride = self.grad_stride
        shape = (op.ny, op.nx)
        residuals = np.empty((op.n_tx, op.n_rx_full, op.nt), dtype=np.float32)
        kernels = cache = totals = None
        print(f"[TD-GRAD] stepped {'+'.join(kinds)} | {op.n_tx} Tx | derivative stride={stride}", flush=True)

        for tx in range(op.n_tx):
            started = time.perf_counter()
            rx = self._rx_mask_for_tx_current(tx)
            mask, pulse = op._build_source_for_tx(tx)
            forward, interior = _simulation(op, mask, pulse, rx)
            xp = forward.xp
            if kernels is None:
                kernels = _PressureKernels(self, xp, kinds)
                cache = xp.empty((len(kinds), (op.nt + stride - 1) // stride, *shape), dtype=xp.float32)
                totals = [xp.zeros(shape, dtype=xp.float32) for _ in kinds]
            for n, frames in kernels.frames(forward, interior, stride):
                for block, frame in zip(cache, frames):
                    block[n // stride] = frame
            r = _receivers(op, forward, rx, tx_idx=tx) - op.obs_data_full[tx].astype(np.float32)
            del forward
            r[~self._accept_vec_for_data_order(tx)] = 0
            r = (r * self._w).astype(np.float32, copy=False)
            residuals[tx] = self._data_order_to_element_order(r)
            if op._is_offgrid():
                residual_grid = op._element_residual_to_grid_residual(
                    r, op._mask_lin_f(rx), tx_idx=tx)
            else:
                pos = np.searchsorted(op._rx_lin_idx_full, op._mask_lin_f(rx))
                residual_grid = r[pos]
            joint = len(kinds) == 2
            mode = "rect_cumsum" if joint else self._adjoint_source_integral_for_kind(kinds[0])
            source = op._integrate_adjoint_receiver_source(residual_grid[:, ::-1], mode=mode)
            source = op._apply_inverse_pressure_source_scaling_at_mask(source / op._src_scale, rx)
            adjoint, interior = _simulation(op, rx, source)

            shot = [xp.zeros(shape, dtype=xp.float32) for _ in kinds]
            previous = xp.zeros(shape, dtype=xp.float32) if joint else None
            weight = stride * op.dt
            for n in range(op.nt - 1, -1, -1):
                adjoint.step()
                lam = adjoint.p[interior]
                if n % stride == 0:
                    if joint:
                        # Trapezoidal adjoint = average of this and the previous
                        # step of the rectangular adjoint in propagation order.
                        shot[0] += (0.5 * weight) * (lam + previous) * cache[0, n // stride]
                        shot[1] += weight * lam * cache[1, n // stride]
                    else:
                        shot[0] += weight * lam * cache[0, n // stride]
                previous = lam
            for total, result in zip(totals, shot):
                total += result
            if xp is not np:
                xp.cuda.get_current_stream().synchronize()
            print(f"[TD-GRAD] shot {tx + 1}/{op.n_tx} | {time.perf_counter() - started:.2f}s", flush=True)
            del adjoint

        self._last_residuals_for_born = residuals
        if self._residual_callback is not None:
            self._residual_callback(residuals.astype(np.float64))
        return tuple(_host(total, xp).astype(np.float64) for total in totals)

    def _born_shots(self, indices, directions, src_tol):
        op = self._op
        kinds = tuple(directions)
        stepped = self.step_born and src_tol == 0.0
        kernels = None
        directions = {k: np.asarray(d, dtype=np.float32) for k, d in directions.items()}
        for kind, direction in directions.items():
            if direction.shape != (op.ny, op.nx):
                raise ValueError(f"Invalid Born direction shape for {kind}: {direction.shape}")
        print(f"[TD-BORN] {'stepped' if stepped else 'dense'} {'+'.join(kinds)} | "
              f"{len(indices)}/{op.n_tx} Tx", flush=True)
        for count, tx in enumerate(indices, start=1):
            started = time.perf_counter()
            rx = self._rx_mask_for_tx_current(tx)
            if stepped:
                mask, pulse = op._build_source_for_tx(tx)
                forward, interior = _simulation(op, mask, pulse)
                xp = forward.xp
                if kernels is None:
                    kernels = _PressureKernels(self, xp, kinds)
                    directions = {k: xp.asarray(d) for k, d in directions.items()}
                empty = np.zeros_like(mask)
                empty_rows = np.empty((0, op.nt), dtype=np.float32)
                injectors = []
                for kind in kinds:
                    scatter, inner = _simulation(op, empty, empty_rows, rx)
                    injectors.append(_PressureInjection(op, scatter, inner, kind))
                for _, frames in kernels.frames(forward, interior, 1):
                    for injector, frame, direction in zip(injectors, frames, directions.values()):
                        injector.step(frame * direction)
                data = [_receivers(op, i.sim, rx, tx_idx=tx)[op.idx_elem2kw] for i in injectors]
                del forward, injectors, injector, scatter
            else:
                u, _ = op._forward_shot(tx_idx=tx, rx_mask_tx=rx, full_wf=True)
                data = []
                for kind in kinds:
                    rhs = self._build_born_source_single(u, directions[kind], kind=kind)
                    # An identically zero direction contributes a zero column.
                    if np.any(rhs):
                        src = self._born_rhs_to_kwave_pressure_source(
                            rhs, source_integral=self._born_source_integral_for_kind(kind),
                        )
                        _, pred = op.linearized_forward_shot(src, tx_idx=tx, src_tol=src_tol)
                        data.append(pred[0])
                        del src
                    else:
                        data.append(np.zeros((op.n_rx_full, op.nt), dtype=np.float32))
                    del rhs
                del u
            print(f"[TD-BORN] shot {count}/{len(indices)} | {time.perf_counter() - started:.2f}s", flush=True)
            yield tx, data

    def directional_data_perturbation(self, m, direction, *, kind, src_tol=0.0,
                                      average_over_last_encodings=True,
                                      return_sources=False, return_per_encoding=False):
        # Keep the public Jv operation all-Tx, including when Born step sampling
        # is enabled. Callers requesting explicit source arrays use the old path.
        if not self.step_born or return_sources:
            return super().directional_data_perturbation(
                m, direction, kind=kind, src_tol=src_tol,
                average_over_last_encodings=average_over_last_encodings,
                return_sources=return_sources, return_per_encoding=return_per_encoding,
            )
        self._check_born_supported(kind=kind)
        self._op._update_medium_from_model(m, kind=kind)
        return np.stack([
            data[0] for _, data in self._born_shots(range(self._op.n_tx), {kind: direction}, src_tol)
        ]).astype(np.float64)

    def sampled_born_data(self, model, direction, *, kind, src_tol=0.0):
        self._check_born_supported(kind=kind)
        self._op._update_medium_from_model(model, kind=kind)
        return np.stack([
            data[0] for _, data in self._born_shots(self.born_tx, {kind: direction}, src_tol)
        ]).astype(np.float64)

    def build_joint_born_step_system(self, c, alpha, d_c, d_alpha, *, src_tol=0.0,
                                     average_over_last_encodings=True, damping=0.0, verbose=True):
        if not self.step_born and self.born_scale == 1.0:
            return super().build_joint_born_step_system(
                c, alpha, d_c, d_alpha, src_tol=src_tol,
                average_over_last_encodings=average_over_last_encodings,
                damping=damping, verbose=verbose,
            )
        op = self._op
        op._update_medium_from_model(c, kind="c")
        op._update_medium_from_model(alpha, kind="alpha")
        if self._last_residuals_for_born is None:
            raise RuntimeError("Evaluate the joint gradient before computing a Born step.")
        normal = np.zeros((2, 2), dtype=np.float64)
        rhs = np.zeros(2, dtype=np.float64)
        for tx, data in self._born_shots(self.born_tx, {"c": d_c, "alpha": d_alpha}, src_tol):
            j = np.asarray(data, dtype=np.float64).reshape(2, -1)
            r = self._last_residuals_for_born[tx].ravel()
            normal += j @ j.T
            rhs -= j @ r
        normal *= self.dt * self.born_scale
        rhs *= self.dt * self.born_scale
        normal += damping * np.eye(2)
        if verbose:
            print(f"[TD-BORN] A={normal}\n[TD-BORN] b={rhs}", flush=True)
        return normal, rhs


def _sampled_scalar(fun, m, d, g, kind, src_tol=0.0):
    ge = fun._ge
    jd = ge.sampled_born_data(m, d, kind=kind, src_tol=src_tol)
    num = -float(np.vdot(g, d).real)
    den = float(np.vdot(jd, jd).real) * ge.dt * ge.born_scale
    return num, den, jd


class SampledBornCG(CG_Time):
    """Compatibility name. CG_Time now handles backend-provided sampling."""
    pass


class SampledBornSGD(SGD):
    def _born_alpha_single(self, fun, m, d, g, *, kind, verbose=False):
        if fun._ge.born_scale == 1.0:
            return super()._born_alpha_single(fun, m, d, g, kind=kind, verbose=verbose)
        num, den, _ = _sampled_scalar(fun, m, d, g, kind, self._src_tol)
        raw = num / den if np.isfinite(den) and den > np.finfo(float).tiny and np.isfinite(num) and num > 0 else 0.0
        if verbose:
            print(f"    Born sampled curvature={den:.6e} | full numerator={num:.6e} | step={raw:.6e}")
        return self._cap_scalar_step(raw, d, kind=kind), den, num, np.array([den])
