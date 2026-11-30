from __future__ import annotations
import numpy as np
from typing import Callable, Optional, Union, List, Tuple, Any

from chirpy.optimization.gradient.base import GradientEvaluator
from chirpy.optimization._source_encoding import GroupedEncoding
from chirpy.optimization.operator.wave_operator import WaveOperator
import time
from kwave.utils.conversion import db2neper
try:
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.kWaveSimulation_helper.create_absorption_variables import (
        create_absorption_variables,
    )
    _KWAVE_ALPHA_HELPER_AVAILABLE = True
except Exception:
    kWaveGrid = None
    kWaveMedium = None
    create_absorption_variables = None
    _KWAVE_ALPHA_HELPER_AVAILABLE = False
from chirpy.optimization.operator.alpha_born_tangent import (
    alpha_born_tangent_data,
    alpha_born_tangent_data_encoded,
    record_background_p_v_shot,
)
from chirpy.optimization.gradient.alpha_tangent_adjoint import (
    alpha_tangent_adjoint_gradient_data,
    alpha_tangent_adjoint_gradient_data_encoded,
    alpha_tangent_adjoint_gradient_shot,
)

try:
    import cupy as cp

    _GPU_AVAILABLE = True
except ImportError:
    cp = None
    _GPU_AVAILABLE = False


def _alpha_mode_to_string(alpha_mode: Any) -> str:
    """Normalize k-Wave alpha_mode strings/enums for robust comparisons.

    k-wave-python may store alpha_mode as a plain string, an Enum whose
    ``value`` is ``"no_dispersion"``, or an Enum-like object whose string
    representation is e.g. ``AlphaMode.NO_DISPERSION``.
    """
    if alpha_mode is None:
        return ""

    value = getattr(alpha_mode, "value", None)
    if value is not None:
        return str(value).strip().lower()

    name = getattr(alpha_mode, "name", None)
    if name is not None:
        return str(name).strip().lower()

    return str(alpha_mode).strip().lower()


def _is_no_dispersion_mode(alpha_mode: Any) -> bool:
    mode = _alpha_mode_to_string(alpha_mode)

    return (
        mode == "no_dispersion"
        or mode.endswith(".no_dispersion")
        or "no_dispersion" in mode
    )


class AdjointStateGrad(GradientEvaluator):
    SE_GRADIENT_REVISION = "reduced_adjoint_2026_08_18"
    ENCODING_BORN_REVISION = "se_recompute_2026_08_18"

    def __init__(
            self,
            op: WaveOperator,
            *,
            K: int | None = None,
            born_K: int | None = None,
            n_groups: int = 1,
            weight: Union[int, float, np.ndarray] = 1.0,
            seed: int | None = None,
            kernel_c_fn: Callable[[np.ndarray, WaveOperator], np.ndarray] | None = None,
            kernel_a_fn: Callable[[np.ndarray, WaveOperator], np.ndarray] | None = None,
            use_first_deriv_product: bool = False,
            streaming: bool = True,
            source_estimation: bool = False,
            full_SE: bool = False,
            lossless: bool = True,
            time_chunk: Optional[int] = None,
            reg: float = 0.0,
            cache_forward_wf: bool = False,
            alpha_born_backend: str = "tangent", # tangent / source_p
            alpha_born_rho_ac_mode: str = "p_over_c2",
            alpha_grad_backend: str = "tangent_adjoint", # tangent_adjoint / pressure
            alpha_pressure_use_kwave_helper: bool = False,
    ) -> None:
        if not _GPU_AVAILABLE:
            raise RuntimeError(
                "This GPU-based AdjointStateGrad implementation requires cupy."
            )

        super().__init__(deriv_fn=None)
        self.attach_operator(op)
        self._op = op

        if K is not None:
            self._K = int(K)
        else:
            kd = getattr(op, "K_default", None)
            if kd is not None and int(kd) > 1:
                self._K = int(kd)
            else:
                self._K = None

        if born_K is None:
            self._born_K = None
        else:
            self._born_K = int(born_K)
            if self._born_K <= 0:
                raise ValueError("born_K must be positive or None")
            if self._K is not None and self._born_K > int(self._K):
                raise ValueError(
                    f"born_K must be <= K. Got born_K={self._born_K}, K={self._K}."
                )

        self.encoding_layout = None
        if getattr(op, "use_encoding", False):
            self.encoding_layout = GroupedEncoding(op.n_tx, n_groups, self._K or 1)
            self._K = self.encoding_layout.size
            if self._born_K is not None:
                self._born_K *= self.encoding_layout.n_groups

        self._rng = np.random.default_rng(seed)
        self._kc = kernel_c_fn or self._default_kernel_c
        self._ka = kernel_a_fn or self._default_kernel_a
        self._w = weight
        self._use_first_deriv_product = bool(use_first_deriv_product)
        self.dt = op.dt

        self._last_encodings: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None

        self._streaming = bool(streaming)
        self._use_source_estimation = bool(source_estimation)
        self._full_SE = bool(full_SE)
        self._lossless = bool(lossless)
        self._cache_forward_wf = bool(cache_forward_wf)
        self._alpha_born_backend = str(alpha_born_backend).lower()
        self._alpha_born_rho_ac_mode = str(alpha_born_rho_ac_mode)
        self._alpha_grad_backend = str(alpha_grad_backend).lower()
        self._alpha_pressure_use_kwave_helper = bool(alpha_pressure_use_kwave_helper)

        if self._alpha_born_backend not in ("source_p", "tangent"):
            raise ValueError(
                "alpha_born_backend must be 'source_p' or 'tangent'."
            )

        if self._alpha_born_rho_ac_mode not in (
            "p_over_c2",
            "pressure_relation_fixed_point_1",
        ):
            raise ValueError(
                "alpha_born_rho_ac_mode must be 'p_over_c2' or "
                "'pressure_relation_fixed_point_1'."
            )
        if self._alpha_grad_backend not in ("pressure", "tangent_adjoint"):
            raise ValueError(
                "alpha_grad_backend must be 'pressure' or 'tangent_adjoint'."
            )

        if time_chunk is not None and time_chunk <= 0:
            raise ValueError("time_chunk must be positive or None")
        self._time_chunk: Optional[int] = int(time_chunk) if time_chunk is not None else None

        self._use_cuda_grad = True

        mode = "lam_t*u_t" if self._use_first_deriv_product else "lam*u_tt"
        print(
            "[AdjointStateGrad] Init → "
            f"use_encoding={getattr(op, 'use_encoding', False)}, "
            f"total_codes={self._K}, "
            f"groups={self.encoding_layout.n_groups if self.encoding_layout else 1}, "
            f"born_K={self._born_K if self._born_K is not None else self._K}, "
            f"grad_mode={mode}, streaming={self._streaming}, "
            f"source_estimation={self._use_source_estimation}, "
            f"full_SE={self._full_SE}, "
            f"lossless={self._lossless}, "
            f"time_chunk={self._time_chunk}, "
            f"cache_forward_wf={self._cache_forward_wf}, "
            f"cuda_grad={self._use_cuda_grad}, "
            f"reg={reg:.3e}, "
            f"alpha_born_backend={self._alpha_born_backend}, "
            f"alpha_grad_backend={self._alpha_grad_backend}, "
            f"alpha_pressure_use_kwave_helper={self._alpha_pressure_use_kwave_helper} (legacy/no-op for pressure path), "
            f"rho_ac_mode={self._alpha_born_rho_ac_mode}"
        )

        self._residual_callback: Optional[Callable[[np.ndarray], None]] = None
        self._source_prior_weight = float(reg)
        self._last_scalings: Optional[List[np.ndarray]] = None

        # Cached unscaled prediction / observation data for full source-estimation Jv.
        self._last_pred_for_born: Optional[List[np.ndarray]] = None
        self._last_obs_for_born: Optional[List[np.ndarray]] = None
        self._last_accept_masks_for_born: Optional[List[Optional[np.ndarray]]] = None

        # Raw forward fields are only needed when full_SE=True and source_p Born
        # must build the unscaled Jv before applying the reduced source update.
        self._last_forward_wf_raw_for_born: Optional[List[np.ndarray]] = None

        # Cached residuals actually used by adjoint / Born step.
        # For encoding, shape is usually (K, 1, n_rx, nt), element order.
        # Important: this is weighted residual res = res_raw * self._w.
        self._last_residuals_for_born: Optional[np.ndarray] = None

        # Born / Jv forward-wavefield cache.
        self._last_forward_wf_for_born: Optional[List[np.ndarray]] = None
        self._last_forward_wf_kind: Optional[str] = None

        # For kind='c' or 'alpha': np.ndarray.
        # For kind='joint': tuple(c_array, alpha_array).
        self._last_forward_wf_model: Optional[Any] = None
        self._last_forward_wf_mode: Optional[str] = None

    # ---------------------- small helpers ------------------------- #
    @staticmethod
    def _free_gpu_cache() -> None:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    def clear_last_forward_wf_for_born(self) -> None:
        self._last_forward_wf_for_born = None
        self._last_forward_wf_raw_for_born = None
        self._last_forward_wf_kind = None
        self._last_forward_wf_model = None
        self._last_forward_wf_mode = None

    def _draw_encoding(self, row):
        return self.encoding_layout.draw_one(
            self._rng, row, int(getattr(self._op, "tau_step", 0))
        )

    def _select_born_encodings(
            self,
            enc_list: List[Tuple[np.ndarray, np.ndarray]],
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Select the subset of cached/current source encodings used by Born/Jv.

        By default, born_K is None, so Born uses the same number of encodings
        as the gradient/value cache. If born_K is set, only the first born_K
        encodings per group are used (sample-major layout). This keeps
        Born residuals, forward wavefields and
        encoding weights/delays consistent with the gradient cache while
        reducing the number of expensive Born solves.
        """
        if self._born_K is None:
            return enc_list

        if self._born_K > len(enc_list):
            raise ValueError(
                f"born_K={self._born_K} exceeds available encodings "
                f"({len(enc_list)}). Run gradient with K>=born_K first."
            )

        return enc_list[: self._born_K]

    def _use_alpha_tangent_adjoint_grad(self, kind: str) -> bool:
        return (
            kind == "alpha"
            and self._alpha_grad_backend == "tangent_adjoint"
        )

    def _use_joint_alpha_tangent_adjoint_grad(self) -> bool:
        return self._alpha_grad_backend == "tangent_adjoint"

    def _adjoint_source_integral_for_kind(self, kind: str) -> str:
        if kind == "alpha" and self._alpha_grad_backend == "pressure":
            return "rect_cumsum"

        return "trapezoid"

    def _born_source_integral_for_kind(self, kind: str) -> str:
        if kind == "alpha" and self._alpha_born_backend == "source_p":
            return "rect_cumsum"

        return "trapezoid"

    @staticmethod
    def _shift_prev_gpu(field_gpu: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(field_gpu, dtype=cp.float32)

        if field_gpu.shape[0] > 1:
            out[1:] = field_gpu[:-1]
            out[0] = field_gpu[0]
        else:
            out[0] = field_gpu[0]

        return out

    @staticmethod
    def _d_dt_backward_prev_gpu(field_gpu: cp.ndarray, dt: float) -> cp.ndarray:
        nt = field_gpu.shape[0]

        d_back = cp.empty_like(field_gpu, dtype=cp.float32)

        if nt > 1:
            d_back[1:] = (field_gpu[1:] - field_gpu[:-1]) / float(dt)
            d_back[0] = d_back[1]
        else:
            d_back[0] = 0.0

        out = cp.empty_like(field_gpu, dtype=cp.float32)

        if nt > 1:
            out[1:] = d_back[:-1]
            out[0] = d_back[0]
        else:
            out[0] = d_back[0]

        return out

    @staticmethod
    def _shift_half_backward_gpu(field_gpu: cp.ndarray) -> cp.ndarray:
        """
        Half-backward time alignment:

            out[t] = 0.5 * (field[t] + field[t-1]),  t >= 1
            out[0] = field[0]

        This is used to align c-absorption / c-dispersion correction terms
        with the same time grid as the half-backward c lossless term.
        """
        out = cp.empty_like(field_gpu, dtype=cp.float32)

        if field_gpu.shape[0] > 1:
            out[1:] = 0.5 * (field_gpu[1:] + field_gpu[:-1])
            out[0] = field_gpu[0]
        else:
            out[0] = field_gpu[0]

        return out


    def _d_dt_center_half_backward_gpu(
        self,
        field_gpu: cp.ndarray,
        dt: float,
    ) -> cp.ndarray:
        """
        Centered first time derivative followed by half-backward alignment:

            d_center[t] = (field[t+1] - field[t-1]) / (2 dt)
            out[t]      = 0.5 * (d_center[t] + d_center[t-1])

        This corresponds to the tested alignment:
            dL1 = center_halfback
        """
        d_center_gpu = self._d_dt(field_gpu, dt)
        return self._shift_half_backward_gpu(d_center_gpu)


    def _joint_cache_matches_current_model(self) -> bool:
        op = self._op

        if self._last_forward_wf_model is None:
            return False
        if not isinstance(self._last_forward_wf_model, tuple):
            return False
        if len(self._last_forward_wf_model) != 2:
            return False

        c_cached, a_cached = self._last_forward_wf_model

        return (
            np.array_equal(np.asarray(op.model_c), np.asarray(c_cached))
            and np.array_equal(np.asarray(op.model_a), np.asarray(a_cached))
        )

    def _can_reuse_born_forward_wf(
        self,
        m: np.ndarray,
        *,
        kind: str,
        mode: str,
    ) -> bool:
        """
        Check whether cached forward wavefields can be reused for Born / Jv.

        Supports two cases:

        1. Single-parameter cache:
              _last_forward_wf_kind == kind

        2. Joint cache:
              _last_forward_wf_kind == "joint"
              kind in ("c", "alpha")
              current op.model_c / op.model_a match cached joint model
        """
        if not self._cache_forward_wf:
            return False
        if self._last_forward_wf_for_born is None:
            return False
        if self._last_forward_wf_mode != mode:
            return False
        if self._last_forward_wf_model is None:
            return False

        if self._last_forward_wf_kind == kind:
            return np.array_equal(np.asarray(m), np.asarray(self._last_forward_wf_model))

        if self._last_forward_wf_kind == "joint" and kind in ("c", "alpha"):
            return self._joint_cache_matches_current_model()

        return False

    def _can_reuse_joint_born_forward_wf(
        self,
        c: np.ndarray,
        alpha: np.ndarray,
        *,
        mode: str,
    ) -> bool:
        if not self._cache_forward_wf:
            return False
        if self._last_forward_wf_for_born is None:
            return False
        if self._last_forward_wf_kind != "joint":
            return False
        if self._last_forward_wf_mode != mode:
            return False
        if self._last_forward_wf_model is None:
            return False
        if not isinstance(self._last_forward_wf_model, tuple):
            return False
        if len(self._last_forward_wf_model) != 2:
            return False

        c_cached, a_cached = self._last_forward_wf_model
        return (
            np.array_equal(np.asarray(c), np.asarray(c_cached))
            and np.array_equal(np.asarray(alpha), np.asarray(a_cached))
        )

    # ---------------------- public small API ------------------------- #
    def get_last_encodings(self) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
        return self._last_encodings

    def clear_last_encodings(self) -> None:
        self._last_encodings = None
        self._last_scalings = None
        self._last_pred_for_born = None
        self._last_obs_for_born = None
        self._last_accept_masks_for_born = None
        self._last_residuals_for_born = None
        self.clear_last_forward_wf_for_born()

    def get_last_scalings(self) -> Optional[List[np.ndarray]]:
        return self._last_scalings

    def clear_last_scalings(self) -> None:
        self._last_scalings = None
        self._last_pred_for_born = None
        self._last_obs_for_born = None
        self._last_accept_masks_for_born = None

    # ------------------------------------------------------------------ #
    def evaluate(
            self, m: np.ndarray, q: Optional[np.ndarray] = None, *, kind: str
    ) -> np.ndarray:
        if kind not in ("c", "alpha"):
            raise ValueError("kind must be 'c' or 'alpha'")

        print(
            "[AdjointStateGrad] evaluate() — "
            f"use_encoding={getattr(self._op, 'use_encoding', False)}, "
            f"K={self._K}, residual={'provided' if q is not None else 'None'}, kind={kind}"
        )

        time_start = time.time()
        g_out = self._core_grad(m, q, kind)
        g_max, g_min = float(np.max(np.abs(g_out))), float(np.min(np.abs(g_out)))
        time_end = time.time()

        print(
            f"[AdjointStateGrad] evaluate() done : "
            f"|g|_max={g_max:.3e}, |g|_min={g_min:.3e} | done in {time_end - time_start:.2f}s"
        )
        return g_out

    gradient = evaluate

    # ------------------------------------------------------------------ #
    def _build_kernel(
            self, kind: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        op = self._op
        c_cur = op.model_c

        if kind == "c":
            K = self._kc(c_cur, op).astype(np.float32, copy=False)
            return K, None

        y = float(getattr(op.medium, "alpha_power"))
        c0 = c_cur.astype(np.float32, copy=False)

        conv_a = np.float32(db2neper(1.0, y))
        # lpha kernel, absorption coefficient.
        # This is signed: d tau / d alpha = 2 * conv * c^(y-1).
        # The dispersion coefficient is built inside _accum_a_core as
        # d eta / d alpha = 2 * conv * c^y * tan(pi*y/2).
        K1 = (2.0 * conv_a * np.power(c0, y - 1.0)).astype(np.float32, copy=False)
        return None, K1

    # ------------------------------------------------------------------ #
    def _estimate_source_scale(
            self,
            pred: np.ndarray,
            obs: np.ndarray,
            *,
            kind: str,
            accept_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred = np.asarray(pred, dtype=np.float32)
        obs = np.asarray(obs, dtype=np.float32)

        if pred.shape != obs.shape:
            raise ValueError(
                f"_estimate_source_scale: shape mismatch pred={pred.shape}, obs={obs.shape}"
            )

        Tx, n_rx, nt = pred.shape
        nf = nt // 2 + 1

        if accept_mask is not None:
            mask = np.asarray(accept_mask, dtype=np.float32)
            if mask.shape != (Tx, n_rx):
                raise ValueError(
                    f"accept_mask must have shape (Tx, n_rx) = {(Tx, n_rx)}, "
                    f"got {mask.shape}"
                )
        else:
            mask = None

        rx_chunk = 128
        if rx_chunk <= 0:
            rx_chunk = n_rx
        rx_chunk = min(rx_chunk, n_rx)

        num_gpu = cp.zeros((Tx, nf), dtype=cp.complex64)
        den_gpu = cp.zeros((Tx, nf), dtype=cp.float32)

        for r0 in range(0, n_rx, rx_chunk):
            r1 = min(n_rx, r0 + rx_chunk)

            pred_blk = cp.asarray(pred[:, r0:r1, :])
            obs_blk = cp.asarray(obs[:, r0:r1, :])

            Fm_f_blk = cp.fft.rfft(pred_blk, axis=-1)
            d_f_blk = cp.fft.rfft(obs_blk, axis=-1)

            if mask is None:
                num_gpu += cp.sum(d_f_blk * cp.conj(Fm_f_blk), axis=1)
                den_gpu += cp.sum(cp.abs(Fm_f_blk) ** 2, axis=1)
            else:
                mask_blk = cp.asarray(mask[:, r0:r1])
                mask_blk = mask_blk[..., None]
                num_gpu += cp.sum(mask_blk * d_f_blk * cp.conj(Fm_f_blk), axis=1)
                den_gpu += cp.sum(mask_blk * cp.abs(Fm_f_blk) ** 2, axis=1)

            del pred_blk, obs_blk, Fm_f_blk, d_f_blk
            cp.cuda.runtime.deviceSynchronize()

        if self._source_prior_weight > 0.0:
            den_mean = cp.mean(den_gpu)
            lambda_reg = self._source_prior_weight * den_mean
            scaling_f_gpu = (num_gpu + lambda_reg) / (den_gpu + lambda_reg + 1e-15)
        else:
            scaling_f_gpu = num_gpu / (den_gpu + 1e-15)

        pred_scaled = np.empty_like(pred, dtype=np.float32)
        res_time = np.empty_like(pred, dtype=np.float32)

        for r0 in range(0, n_rx, rx_chunk):
            r1 = min(n_rx, r0 + rx_chunk)

            pred_blk = cp.asarray(pred[:, r0:r1, :])
            obs_blk = cp.asarray(obs[:, r0:r1, :])

            Fm_f_blk = cp.fft.rfft(pred_blk, axis=-1)
            d_f_blk = cp.fft.rfft(obs_blk, axis=-1)

            Fm_f_scaled_blk = Fm_f_blk * scaling_f_gpu[:, None, :]
            res_f_blk = Fm_f_scaled_blk - d_f_blk

            if mask is not None:
                mask_blk = cp.asarray(mask[:, r0:r1])[..., None]
                res_f_blk = res_f_blk * mask_blk

            pred_scaled_blk_t = cp.fft.irfft(Fm_f_scaled_blk, n=nt, axis=-1)
            res_blk_t = cp.fft.irfft(res_f_blk, n=nt, axis=-1)

            pred_scaled[:, r0:r1, :] = cp.asnumpy(pred_scaled_blk_t.astype(cp.float32))
            res_time[:, r0:r1, :] = cp.asnumpy(res_blk_t.astype(cp.float32))

            del pred_blk, obs_blk, Fm_f_blk, d_f_blk, Fm_f_scaled_blk, res_f_blk
            del pred_scaled_blk_t, res_blk_t
            cp.cuda.runtime.deviceSynchronize()

        scaling_f = cp.asnumpy(scaling_f_gpu)

        del num_gpu, den_gpu, scaling_f_gpu
        cp.cuda.runtime.deviceSynchronize()
        self._free_gpu_cache()

        return pred_scaled, scaling_f, res_time

    @staticmethod
    def _apply_scaling_to_u(
            u_tx: np.ndarray,
            scaling_f_tx: np.ndarray,
    ) -> np.ndarray:
        u_tx = np.asarray(u_tx, dtype=np.float32)
        scaling_f_tx = np.asarray(scaling_f_tx)

        nt, ny, nx = u_tx.shape
        n_space = ny * nx

        nf_expected = nt // 2 + 1
        if scaling_f_tx.shape[0] != nf_expected:
            raise ValueError(
                f"_apply_scaling_to_u: nf mismatch, got scaling_f_tx={scaling_f_tx.shape[0]}, "
                f"expected {nf_expected} for nt={nt}"
            )

        u_flat = u_tx.reshape(nt, n_space)
        out_flat = np.empty_like(u_flat, dtype=np.float32)

        scaling_gpu = cp.asarray(scaling_f_tx)

        space_chunk = 8192
        if space_chunk <= 0:
            space_chunk = n_space
        space_chunk = min(space_chunk, n_space)

        for s0 in range(0, n_space, space_chunk):
            s1 = min(n_space, s0 + space_chunk)

            block_np = u_flat[:, s0:s1]
            block_gpu = cp.asarray(block_np)

            U_f_blk = cp.fft.rfft(block_gpu, axis=0)
            nf_blk = U_f_blk.shape[0]

            if nf_blk != scaling_gpu.shape[0]:
                raise RuntimeError(
                    f"_apply_scaling_to_u: internal nf mismatch: {nf_blk} vs {scaling_gpu.shape[0]}"
                )

            U_f_filtered_blk = U_f_blk * scaling_gpu[:, None]
            block_filtered_gpu = cp.fft.irfft(U_f_filtered_blk, n=nt, axis=0)

            out_flat[:, s0:s1] = cp.asnumpy(block_filtered_gpu.astype(cp.float32))

            del block_np, block_gpu, U_f_blk, U_f_filtered_blk, block_filtered_gpu
            cp.cuda.runtime.deviceSynchronize()

        del scaling_gpu
        cp.cuda.runtime.deviceSynchronize()
        AdjointStateGrad._free_gpu_cache()

        out = out_flat.reshape(nt, ny, nx)
        return out


    def _apply_source_scaling_to_data(
            self,
            data: np.ndarray,
            scaling_f: np.ndarray,
            *,
            adjoint: bool = False,
    ) -> np.ndarray:
        """
        Apply frequency-domain source-estimation scaling to receiver data.

        For the reduced source-estimation objective, this supplies the exact
        data-space factors used by every sound-speed/attenuation branch:

            gradient:
                J_m^T (s^* r_SE)

            fixed-scale part of Born/Jv:
                s J_m d_m

        Parameters
        ----------
        data:
            Time-domain receiver data. Accepted shapes:
                (Tx, n_rx, nt), (1, n_rx, nt), or (n_rx, nt).

        scaling_f:
            Frequency-domain source scale. Accepted shapes:
                (Tx, nf), (1, nf), or (nf,).

        adjoint:
            If True, apply conj(scaling_f). If False, apply scaling_f.
        """
        arr = np.asarray(data, dtype=np.float32)

        squeeze_tx = False
        if arr.ndim == 2:
            arr = arr[None, :, :]
            squeeze_tx = True

        if arr.ndim != 3:
            raise ValueError(
                "_apply_source_scaling_to_data expects data with shape "
                f"(Tx, n_rx, nt) or (n_rx, nt), got {arr.shape}"
            )

        Tx, n_rx, nt = arr.shape
        nf = nt // 2 + 1

        sf = np.asarray(scaling_f)
        if sf.ndim == 1:
            sf = sf[None, :]

        if sf.ndim != 2:
            raise ValueError(
                f"scaling_f must have shape (Tx, nf), (1, nf), or (nf,), got {sf.shape}"
            )

        if sf.shape[-1] != nf:
            raise ValueError(
                f"scaling_f nf mismatch: got {sf.shape[-1]}, expected {nf} for nt={nt}"
            )

        if sf.shape[0] == 1 and Tx > 1:
            sf = np.repeat(sf, Tx, axis=0)

        if sf.shape[0] != Tx:
            raise ValueError(
                f"scaling_f Tx mismatch: got {sf.shape[0]}, expected {Tx}"
            )

        out = np.empty_like(arr, dtype=np.float32)

        rx_chunk = 128
        rx_chunk = min(rx_chunk, n_rx)

        sf_gpu = cp.asarray(sf)
        if adjoint:
            sf_gpu = cp.conj(sf_gpu)

        for r0 in range(0, n_rx, rx_chunk):
            r1 = min(n_rx, r0 + rx_chunk)

            blk = cp.asarray(arr[:, r0:r1, :])
            F = cp.fft.rfft(blk, axis=-1)
            F *= sf_gpu[:, None, :]
            blk_out = cp.fft.irfft(F, n=nt, axis=-1)

            out[:, r0:r1, :] = cp.asnumpy(blk_out.astype(cp.float32))

            del blk, F, blk_out
            cp.cuda.runtime.deviceSynchronize()

        del sf_gpu
        cp.cuda.runtime.deviceSynchronize()
        self._free_gpu_cache()

        if squeeze_tx:
            return out[0]

        return out

    @staticmethod
    def _as_tx_data(arr: np.ndarray, *, name: str) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(arr, dtype=np.float32)
        squeezed = False

        if arr.ndim == 2:
            arr = arr[None, :, :]
            squeezed = True

        if arr.ndim != 3:
            raise ValueError(
                f"{name} must have shape (Tx, n_rx, nt) or (n_rx, nt), got {arr.shape}"
            )

        return arr, squeezed

    def _append_source_estimation_born_cache(
        self,
        pred: np.ndarray,
        obs: np.ndarray,
        accept_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Cache unscaled prediction/observation data for full_SE Born/Jv."""
        if not (self._use_source_estimation and self._full_SE):
            return

        if self._last_pred_for_born is None:
            self._last_pred_for_born = []
        if self._last_obs_for_born is None:
            self._last_obs_for_born = []
        if self._last_accept_masks_for_born is None:
            self._last_accept_masks_for_born = []

        pred_arr, _ = self._as_tx_data(pred, name="pred")
        obs_arr, _ = self._as_tx_data(obs, name="obs")

        if pred_arr.shape != obs_arr.shape:
            raise ValueError(
                f"pred/obs cache shape mismatch: pred={pred_arr.shape}, obs={obs_arr.shape}"
            )

        if accept_mask is not None:
            mask = np.asarray(accept_mask, dtype=np.float32)
            if mask.ndim == 1:
                mask = mask[None, :]
            if mask.shape != pred_arr.shape[:2]:
                raise ValueError(
                    f"accept_mask cache shape mismatch: got {mask.shape}, "
                    f"expect {pred_arr.shape[:2]}"
                )
            mask = mask.copy()
        else:
            mask = None

        self._last_pred_for_born.append(pred_arr.copy())
        self._last_obs_for_born.append(obs_arr.copy())
        self._last_accept_masks_for_born.append(mask)

    def _reset_source_estimation_born_cache(self) -> None:
        if self._use_source_estimation and self._full_SE:
            self._last_pred_for_born = []
            self._last_obs_for_born = []
            self._last_accept_masks_for_born = []
        else:
            self._last_pred_for_born = None
            self._last_obs_for_born = None
            self._last_accept_masks_for_born = None

    def _source_estimation_cache_at(self, idx: int):
        if self._last_scalings is None:
            raise RuntimeError(
                "source-estimation Born/Jv requires cached scalings. Run gradient first."
            )
        if idx >= len(self._last_scalings):
            raise RuntimeError(
                f"source-estimation scaling cache is too short: idx={idx}, "
                f"len={len(self._last_scalings)}"
            )

        scaling_f = self._last_scalings[idx]

        if not self._full_SE:
            return scaling_f, None, None, None

        if self._source_prior_weight > 0.0:
            raise NotImplementedError(
                "full_SE=True currently supports source_prior_weight/reg=0 only. "
                "Set reg=0 or use full_SE=False."
            )

        if self._last_pred_for_born is None or self._last_obs_for_born is None:
            raise RuntimeError(
                "full_SE=True requires cached unscaled prediction/observation data. "
                "Run gradient first."
            )
        if idx >= len(self._last_pred_for_born) or idx >= len(self._last_obs_for_born):
            raise RuntimeError(
                f"full_SE cache is too short: idx={idx}, "
                f"pred_len={len(self._last_pred_for_born)}, "
                f"obs_len={len(self._last_obs_for_born)}"
            )

        pred = self._last_pred_for_born[idx]
        obs = self._last_obs_for_born[idx]

        mask = None
        if self._last_accept_masks_for_born is not None and idx < len(self._last_accept_masks_for_born):
            mask = self._last_accept_masks_for_born[idx]

        return scaling_f, pred, obs, mask

    def _apply_source_estimation_cache_to_delta(
        self,
        delta: np.ndarray,
        idx: int,
    ) -> np.ndarray:
        scaling_f, pred, obs, mask = self._source_estimation_cache_at(idx)
        return self._apply_source_estimation_to_raw_delta(
            delta,
            scaling_f,
            pred=pred,
            obs=obs,
            accept_mask=mask,
        )

    def _apply_full_source_estimation_to_data(
        self,
        delta: np.ndarray,
        pred: np.ndarray,
        obs: np.ndarray,
        scaling_f: np.ndarray,
        *,
        accept_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Apply the full reduced source-estimation Jacobian to a raw Jv.

            J_SE v = s Jv + ds[v] F

        Here `pred` is the unscaled predicted data F(m), `obs` is d, and
        `scaling_f` is the current least-squares source scale s(f).  No extra
        wave solve is performed; this is only FFT/IFFT and receiver reductions.
        """
        delta_arr, squeezed = self._as_tx_data(delta, name="delta")
        pred_arr, _ = self._as_tx_data(pred, name="pred")
        obs_arr, _ = self._as_tx_data(obs, name="obs")

        if pred_arr.shape != obs_arr.shape:
            raise ValueError(
                f"pred/obs shape mismatch: pred={pred_arr.shape}, obs={obs_arr.shape}"
            )
        if delta_arr.shape != pred_arr.shape:
            raise ValueError(
                f"delta/pred shape mismatch: delta={delta_arr.shape}, pred={pred_arr.shape}"
            )

        Tx, n_rx, nt = delta_arr.shape
        nf = nt // 2 + 1

        sf = np.asarray(scaling_f)
        if sf.ndim == 1:
            sf = sf[None, :]
        if sf.ndim != 2:
            raise ValueError(
                f"scaling_f must have shape (Tx, nf), (1, nf), or (nf,), got {sf.shape}"
            )
        if sf.shape[-1] != nf:
            raise ValueError(
                f"scaling_f nf mismatch: got {sf.shape[-1]}, expected {nf} for nt={nt}"
            )
        if sf.shape[0] == 1 and Tx > 1:
            sf = np.repeat(sf, Tx, axis=0)
        if sf.shape[0] != Tx:
            raise ValueError(
                f"scaling_f Tx mismatch: got {sf.shape[0]}, expected {Tx}"
            )

        if accept_mask is not None:
            mask_np = np.asarray(accept_mask, dtype=np.float32)
            if mask_np.ndim == 1:
                mask_np = mask_np[None, :]
            if mask_np.shape[0] == 1 and Tx > 1:
                mask_np = np.repeat(mask_np, Tx, axis=0)
            if mask_np.shape != (Tx, n_rx):
                raise ValueError(
                    f"accept_mask shape mismatch: got {mask_np.shape}, expect {(Tx, n_rx)}"
                )
        else:
            mask_np = None

        rx_chunk = min(128, n_rx)

        sf_gpu = cp.asarray(sf)
        num_gpu = cp.zeros((Tx, nf), dtype=cp.complex64)
        den_gpu = cp.zeros((Tx, nf), dtype=cp.float32)
        dnum_gpu = cp.zeros((Tx, nf), dtype=cp.complex64)
        dden_gpu = cp.zeros((Tx, nf), dtype=cp.float32)

        for r0 in range(0, n_rx, rx_chunk):
            r1 = min(n_rx, r0 + rx_chunk)

            F_blk = cp.fft.rfft(cp.asarray(pred_arr[:, r0:r1, :]), axis=-1)
            d_blk = cp.fft.rfft(cp.asarray(obs_arr[:, r0:r1, :]), axis=-1)
            J_blk = cp.fft.rfft(cp.asarray(delta_arr[:, r0:r1, :]), axis=-1)

            if mask_np is not None:
                mask_blk = cp.asarray(mask_np[:, r0:r1])[..., None]
                F_use = F_blk * mask_blk
                d_use = d_blk * mask_blk
                J_use = J_blk * mask_blk
            else:
                F_use = F_blk
                d_use = d_blk
                J_use = J_blk

            num_gpu += cp.sum(d_use * cp.conj(F_use), axis=1)
            den_gpu += cp.sum(cp.abs(F_use) ** 2, axis=1)
            dnum_gpu += cp.sum(d_use * cp.conj(J_use), axis=1)
            dden_gpu += 2.0 * cp.real(cp.sum(J_use * cp.conj(F_use), axis=1))

            del F_blk, d_blk, J_blk, F_use, d_use, J_use
            if mask_np is not None:
                del mask_blk
            cp.cuda.runtime.deviceSynchronize()

        tiny = np.float32(1e-15)
        den_safe = den_gpu + tiny
        dgamma_gpu = (dnum_gpu * den_gpu - num_gpu * dden_gpu) / (den_safe * den_safe)

        out = np.empty_like(delta_arr, dtype=np.float32)

        for r0 in range(0, n_rx, rx_chunk):
            r1 = min(n_rx, r0 + rx_chunk)

            F_blk = cp.fft.rfft(cp.asarray(pred_arr[:, r0:r1, :]), axis=-1)
            J_blk = cp.fft.rfft(cp.asarray(delta_arr[:, r0:r1, :]), axis=-1)

            Jred_blk = sf_gpu[:, None, :] * J_blk + dgamma_gpu[:, None, :] * F_blk

            if mask_np is not None:
                mask_blk = cp.asarray(mask_np[:, r0:r1])[..., None]
                Jred_blk = Jred_blk * mask_blk

            out_blk = cp.fft.irfft(Jred_blk, n=nt, axis=-1)
            out[:, r0:r1, :] = cp.asnumpy(out_blk.astype(cp.float32))

            del F_blk, J_blk, Jred_blk, out_blk
            if mask_np is not None:
                del mask_blk
            cp.cuda.runtime.deviceSynchronize()

        del sf_gpu, num_gpu, den_gpu, dnum_gpu, dden_gpu, den_safe, dgamma_gpu
        cp.cuda.runtime.deviceSynchronize()
        self._free_gpu_cache()

        if squeezed:
            return out[0]
        return out

    def _apply_source_estimation_to_raw_delta(
        self,
        delta: np.ndarray,
        scaling_f: np.ndarray,
        *,
        pred: Optional[np.ndarray] = None,
        obs: Optional[np.ndarray] = None,
        accept_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply fixed or full source-estimation mapping to an unscaled Jv."""
        if not self._use_source_estimation:
            return np.asarray(delta, dtype=np.float64)

        if not self._full_SE:
            return self._apply_source_scaling_to_data(
                delta,
                scaling_f,
                adjoint=False,
            ).astype(np.float64, copy=False)

        if pred is None or obs is None:
            raise RuntimeError(
                "full_SE=True requires pred and obs for reduced Jv. Run gradient first."
            )

        return self._apply_full_source_estimation_to_data(
            delta,
            pred,
            obs,
            scaling_f,
            accept_mask=accept_mask,
        ).astype(np.float64, copy=False)

    def _d2_dt_half_backward(self, u_gpu: cp.ndarray, dt: float) -> cp.ndarray:
        """
        Half-backward second time derivative:

            u_tt_hb[n] = 0.5 * (u_tt_center[n] + u_tt_center[n-1])

        Valid mainly for n = 2, ..., nt-2.
        Invalid boundary samples are left as zero, matching the external test logic.
        """
        nt = u_gpu.shape[0]
        out = cp.zeros_like(u_gpu, dtype=cp.float32)

        if nt < 4:
            return out

        dt2 = dt * dt

        u_tt_center = cp.zeros_like(u_gpu, dtype=cp.float32)

        # centered u_tt[k], valid k = 1, ..., nt-2
        u_tt_center[1:nt - 1] = (
            u_gpu[2:nt]
            - 2.0 * u_gpu[1:nt - 1]
            + u_gpu[0:nt - 2]
        ) / dt2

        # half-backward, valid n = 2, ..., nt-2
        out[2:nt - 1] = 0.5 * (
            u_tt_center[2:nt - 1]
            + u_tt_center[1:nt - 2]
        )

        return out.astype(cp.float32)

    # ------------------------------------------------------------------ #
    def _accum_c_absorption_terms(
            self,
            u_gpu: cp.ndarray,
            lam_gpu: cp.ndarray,
    ) -> cp.ndarray:
        """
        Additional c-gradient terms induced by attenuation in the high-order
        pressure-only alpha model.

        This is the c-derivative counterpart of _accum_a_core:

            absorption:
                halfback{ d/dt[(-Delta)^(y/2) p] }[n]

            dispersion:
                halfback{ (-Delta)^((y + 1)/2) p }[n]

            adjoint:
                lambda[n]

        Coefficients are differentiated from:

            tau(c, alpha) = -2 * conv * alpha * c^(y-1)
            eta(c, alpha) =  2 * conv * alpha * c^y * tan(pi*y/2)

        hence:

            d tau / d c = -2 * conv * alpha * (y-1) * c^(y-2)
            d eta / d c =  2 * conv * alpha * y * c^(y-1) * tan(pi*y/2)
        """
        op = self._op
        dt = self.dt

        c_gpu = cp.asarray(op.model_c, dtype=cp.float32)
        y = float(getattr(op.medium, "alpha_power"))

        alpha_phys = db2neper(op.model_a, y)
        alpha_gpu = cp.asarray(alpha_phys, dtype=cp.float32)

        nt = u_gpu.shape[0]

        # ------------------------------------------------------------
        # High-order pressure-only operators:
        #
        # k-Wave Lrho uses:
        #   L1 = (-Delta)^(y/2 - 1)
        #   L2 = (-Delta)^((y - 1)/2)
        #
        # But the pressure-only second-order equation contains L ∇² p,
        # so one extra (-Delta) is required:
        #   L1 = (-Delta)^(y/2)
        #   L2 = (-Delta)^((y + 1)/2)
        # ------------------------------------------------------------
        L1u_gpu = self._frac_laplacian_space_gpu(
            u_gpu,
            op,
            power=y / 2.0,
            time_chunk=self._time_chunk,
        )

        L2u_gpu = self._frac_laplacian_space_gpu(
            u_gpu,
            op,
            power=(y + 1.0) / 2.0,
            time_chunk=self._time_chunk,
        )

        # Absorption term uses centered d/dt[L1 p], then half-backward alignment.
        dL1u_dt_gpu = self._d_dt_center_half_backward_gpu(L1u_gpu, dt)

        # Dispersion term uses half-backward alignment.
        L2u_hb_gpu = self._shift_half_backward_gpu(L2u_gpu)

        kappa1_gpu = (
            -2.0 * alpha_gpu * (y - 1.0) * (c_gpu ** (y - 2.0))
        ).astype(cp.float32)

        tan_value = float(np.tan(np.pi * y / 2.0))
        if abs(tan_value) < 1e-7:
            tan_value = 0.0
        tan_factor = cp.asarray(tan_value, dtype=cp.float32)

        alpha_mode = getattr(op.medium, "alpha_mode", None)
        if _is_no_dispersion_mode(alpha_mode):
            kappa2_gpu = cp.zeros_like(kappa1_gpu, dtype=cp.float32)
        else:
            kappa2_gpu = (
                2.0 * alpha_gpu * y * (c_gpu ** (y - 1.0)) * tan_factor
            ).astype(cp.float32)

        g_abs_gpu = cp.zeros_like(c_gpu, dtype=cp.float32)

        for t in range(nt):
            kernel_t = (
                kappa1_gpu * dL1u_dt_gpu[t]
                + kappa2_gpu * L2u_hb_gpu[t]
            )

            g_abs_gpu += dt * lam_gpu[t] * kernel_t

        del c_gpu, alpha_gpu, L1u_gpu, L2u_gpu, dL1u_dt_gpu, L2u_hb_gpu
        del kappa1_gpu, kappa2_gpu, tan_factor
        cp.cuda.runtime.deviceSynchronize()

        return g_abs_gpu.astype(cp.float32)

    # ------------------------------------------------------------------ #
    def _accum_c_core(
            self,
            u_gpu: cp.ndarray,
            lam_gpu: cp.ndarray,
            K_gpu: cp.ndarray,
    ) -> cp.ndarray:
        dt = self.dt
        nt = u_gpu.shape[0]

        g_gpu = cp.zeros_like(K_gpu, dtype=cp.float32)

        if self._use_first_deriv_product:
            for t in range(nt):
                if t == 0:
                    u_prev = u_gpu[0]
                    u_next = u_gpu[1] if nt > 1 else u_gpu[0]

                    lam_prev = lam_gpu[0]
                    lam_next = lam_gpu[1] if nt > 1 else lam_gpu[0]
                elif t == nt - 1:
                    u_prev = u_gpu[nt - 2] if nt > 1 else u_gpu[0]
                    u_next = u_gpu[nt - 1]

                    lam_prev = lam_gpu[nt - 2] if nt > 1 else lam_gpu[0]
                    lam_next = lam_gpu[nt - 1]
                else:
                    u_prev = u_gpu[t - 1]
                    u_next = u_gpu[t + 1]

                    lam_prev = lam_gpu[t - 1]
                    lam_next = lam_gpu[t + 1]

                u_t_t = (u_next - u_prev) / (2.0 * dt)
                lam_t_t = (lam_next - lam_prev) / (2.0 * dt)

                integrand_t = lam_t_t * u_t_t * K_gpu
                weight = dt * (0.5 if (t == 0 or t == nt - 1) else 1.0)
                g_gpu -= weight * integrand_t
        else:
            u_tt_hb_gpu = self._d2_dt_half_backward(u_gpu, dt)

            for t in range(2, nt - 1):
                integrand_t = lam_gpu[t] * u_tt_hb_gpu[t] * K_gpu
                weight = dt
                g_gpu += weight * integrand_t

            del u_tt_hb_gpu

#             for t in range(nt):
#                 if t == 0:
#                     u_prev = u_gpu[0]
#                     u_curr = u_gpu[0]
#                     u_next = u_gpu[1] if nt > 1 else u_gpu[0]
#                 elif t == nt - 1:
#                     u_prev = u_gpu[nt - 2] if nt > 1 else u_gpu[0]
#                     u_curr = u_gpu[nt - 1]
#                     u_next = u_gpu[nt - 1]
#                 else:
#                     u_prev = u_gpu[t - 1]
#                     u_curr = u_gpu[t]
#                     u_next = u_gpu[t + 1]

#                 u_tt_t = (u_next - 2.0 * u_curr + u_prev) / (dt * dt)
#                 integrand_t = lam_gpu[t] * u_tt_t * K_gpu
#                 weight = dt * (0.5 if (t == 0 or t == nt - 1) else 1.0)
#                 g_gpu += weight * integrand_t

        if not self._lossless:
            g_gpu = g_gpu + self._accum_c_absorption_terms(u_gpu, lam_gpu)

        return g_gpu

    # ------------------------------------------------------------------ #
    def _accum_a_core(
            self,
            u_gpu: cp.ndarray,
            lam_gpu: cp.ndarray,
            K1_gpu: cp.ndarray,
    ) -> cp.ndarray:
        """
        High-order pressure-only alpha gradient accumulation.

        k-Wave's absorption operator L acts on acoustic density rho with
        low-order powers:

            (-Delta)^(y/2 - 1)
            (-Delta)^((y - 1)/2)

        After eliminating the first-order variables and writing the
        pressure-only second-order operator, the attenuation part appears as
        L ∇² p. Therefore one extra (-Delta) is required:

            absorption:
                backward_dt_prev[(-Delta)^(y/2) p][n]

            dispersion:
                prev[(-Delta)^((y + 1)/2) p][n]

            adjoint:
                lambda[n]

        Kernel convention:

            K1 = 2 * conv * c^(y-1)
            K2 = 2 * conv * c^y * tan(pi*y/2)

        and

            g_alpha = - absorption_term + dispersion_term

        The legacy alpha_pressure_use_kwave_helper flag is intentionally not
        used in this pressure-only path, because the k-Wave helper multipliers
        correspond to the low-order Lrho operators.
        """
        op = self._op
        y = float(getattr(op.medium, "alpha_power"))
        dt = self.dt
        nt = u_gpu.shape[0]

        c_gpu = cp.asarray(op.model_c, dtype=cp.float32)

        # ------------------------------------------------------------
        # High-order pressure-only operators:
        #   L1 = (-Delta)^(y/2)
        #   L2 = (-Delta)^((y + 1)/2)
        # ------------------------------------------------------------
        L1u_gpu = self._frac_laplacian_space_gpu(
            u_gpu,
            op,
            power=y / 2.0,
            time_chunk=self._time_chunk,
        )

        L2u_gpu = self._frac_laplacian_space_gpu(
            u_gpu,
            op,
            power=(y + 1.0) / 2.0,
            time_chunk=self._time_chunk,
        )

        # Absorption term uses the empirically verified pressure-form
        # alignment: backward derivative shifted to the previous sample.
        dL1u_dt_gpu = self._d_dt_backward_prev_gpu(L1u_gpu, dt)
        L2u_prev_gpu = self._shift_prev_gpu(L2u_gpu)

        tan_value = float(np.tan(np.pi * y / 2.0))
        if abs(tan_value) < 1e-7:
            tan_value = 0.0
        tan_factor = cp.asarray(tan_value, dtype=cp.float32)

        alpha_mode = getattr(op.medium, "alpha_mode", None)
        if _is_no_dispersion_mode(alpha_mode):
            K2_gpu = cp.zeros_like(K1_gpu, dtype=cp.float32)
        else:
            K2_gpu = (K1_gpu * c_gpu * tan_factor).astype(cp.float32)

        g_gpu = cp.zeros_like(c_gpu, dtype=cp.float32)

        for t in range(nt):
            # Sign convention verified by FD tests:
            #   g = -absorption + dispersion
            # Time alignment:
            #   K1 uses backward_dt_prev(L1u)
            #   K2 uses shift_prev(L2u)
            #   lambda is paired at the same time index
            integrand_t = (
                -K1_gpu * dL1u_dt_gpu[t]
                + K2_gpu * L2u_prev_gpu[t]
            )

            g_gpu += dt * lam_gpu[t] * integrand_t

        del c_gpu, L1u_gpu, L2u_gpu, dL1u_dt_gpu, L2u_prev_gpu
        del K2_gpu, tan_factor
        cp.cuda.runtime.deviceSynchronize()

        return g_gpu.astype(cp.float32)

    # ------------------------------------------------------------------ #
    def _grad_from_iterator(
            self,
            shot_iter,
            kind: str,
            *,
            use_callback: bool,
    ) -> np.ndarray:
        op = self._op
        K_cpu, K1_cpu = self._build_kernel(kind)

        if kind == "c":
            if K_cpu is None:
                raise RuntimeError("Kernel K is None for kind='c'")
            K_gpu = cp.asarray(K_cpu, dtype=cp.float32)
            g_gpu = cp.zeros_like(K_gpu, dtype=cp.float32)
            K1_gpu = None
        else:
            if K1_cpu is None:
                raise RuntimeError("Kernel K1 is None for kind='alpha'")
            K1_gpu = cp.asarray(K1_cpu, dtype=cp.float32)
            g_gpu = cp.zeros_like(K1_gpu, dtype=cp.float32)
            K_gpu = None

        r_list: List[np.ndarray] = []

        for idx, item in enumerate(shot_iter):
            if len(item) == 3:
                u_tx_np, lam_tx_np, r_tx_elem = item
                t0 = None
            else:
                u_tx_np, lam_tx_np, r_tx_elem, t0 = item

            u_tx_gpu = cp.asarray(u_tx_np, dtype=cp.float32)
            lam_tx_gpu = cp.asarray(lam_tx_np, dtype=cp.float32)

            if kind == "c":
                g_gpu = g_gpu + self._accum_c_core(u_tx_gpu, lam_tx_gpu, K_gpu)
            else:
                g_gpu = g_gpu + self._accum_a_core(u_tx_gpu, lam_tx_gpu, K1_gpu)

            if use_callback and r_tx_elem is not None:
                r_list.append(r_tx_elem[None])

            del u_tx_gpu, lam_tx_gpu
            cp.cuda.runtime.deviceSynchronize()

            t1 = time.time()
            if t0 is not None:
                print(
                    f"[TD-Grad]  ➤ processed shot #{idx + 1}/{op.n_tx} in {t1 - t0:.2f}s"
                )

        if use_callback and r_list:
            r_stack = np.concatenate(r_list, axis=0).astype(
                np.float64,
                copy=False,
            )
            self._last_residuals_for_born = r_stack
            if self._residual_callback is not None:
                self._residual_callback(r_stack)

        g = cp.asnumpy(g_gpu).astype(np.float64)
        return g

    # ------------------------------------------------------------------ #
    def _iter_cached_shots(self, res: np.ndarray, kind: str):
        op = self._op
        WF = op.get_forward_fields().astype(np.float32)

        adj_mode = self._adjoint_source_integral_for_kind(kind)

        for tx in range(WF.shape[0]):
            u_tx = WF[tx]
            lam_tx = op.adjoint(
                res[tx: tx + 1],
                adjoint_source_integral=adj_mode,
            )
            yield u_tx, lam_tx, None

    def _iter_streaming_shots(self, m: np.ndarray, kind: str):
        op = self._op

        op._update_medium_from_model(m, kind=kind)

        if op.obs_data_full is None:
            raise RuntimeError(
                "obs_data_full is None; call set_obs() before gradient evaluation."
            )

        obs_data = op.obs_data_full
        n_tx = op.n_tx

        print(f"[TD-Grad] streaming non-encoding, Tx={n_tx}")

        for tx in range(n_tx):
            rx_mask_tx_grid = self._rx_mask_for_tx_current(tx)
            accept_vec_data = self._accept_vec_for_data_order(tx)
            accept_mask_tx = accept_vec_data[None, :].astype(np.float32)

            t0 = time.time()
            u_tx, rec_data = op._forward_shot(
                tx_idx=tx,
                rx_mask_tx=rx_mask_tx_grid,
                full_wf=True,
            )
            rec_data = np.asarray(rec_data, dtype=np.float32)
            t1 = time.time()
            print(
                f"[TD-Grad] Forward shot #{tx + 1}/{n_tx} done in {t1 - t0:.2f}s"
            )

            d_tx_data = np.asarray(obs_data[tx], dtype=np.float32)

            if rec_data.shape != (op.n_rx_full, op.nt):
                raise ValueError(
                    f"streaming rec shape mismatch, got {rec_data.shape}, "
                    f"expect {(op.n_rx_full, op.nt)}."
                )

            if d_tx_data.shape != (op.n_rx_full, op.nt):
                raise ValueError(
                    f"streaming obs shape mismatch, got {d_tx_data.shape}, "
                    f"expect {(op.n_rx_full, op.nt)}."
                )

            if self._use_source_estimation:
                pred_tx = rec_data[None, :, :]
                obs_tx = d_tx_data[None, :, :]

                _pred_tx_scaled, scaling_f, res_tx = self._estimate_source_scale(
                    pred_tx,
                    obs_tx,
                    kind=kind,
                    accept_mask=accept_mask_tx,
                )

                r_tx_data = res_tx[0].astype(np.float32, copy=False)
                r_tx_data[~accept_vec_data, :] = 0.0

                if self._last_scalings is not None:
                    self._last_scalings.append(scaling_f[0].copy())

                if self._full_SE:
                    pred_tx_elem = self._data_order_to_element_order(rec_data)[None, :, :]
                    obs_tx_elem = self._data_order_to_element_order(d_tx_data)[None, :, :]
                    accept_mask_elem = self._accept_vec_for_tx(tx)[None, :].astype(np.float32)
                    self._append_source_estimation_born_cache(
                        pred_tx_elem,
                        obs_tx_elem,
                        accept_mask_elem,
                    )
                    if (
                        self._cache_forward_wf
                        and self._last_forward_wf_raw_for_born is not None
                    ):
                        self._last_forward_wf_raw_for_born.append(
                            np.asarray(u_tx, dtype=np.float32).copy()
                        )

                # The reduced gradient is J^T S^* r. Keep the finite-time
                # forward wavefield raw and apply the exact data-space
                # adjoint source filter to the weighted objective residual.
                q_objective_data = (r_tx_data * self._w).astype(
                    np.float32,
                    copy=False,
                )
                q_gradient_data = self._apply_source_scaling_to_data(
                    q_objective_data,
                    scaling_f[0],
                    adjoint=True,
                ).astype(np.float32, copy=False)
                q_gradient_data[~accept_vec_data, :] = 0.0
            else:
                r_tx_data = (rec_data - d_tx_data).astype(np.float32, copy=False)
                r_tx_data[~accept_vec_data, :] = 0.0

                q_objective_data = (r_tx_data * self._w).astype(
                    np.float32,
                    copy=False,
                )
                q_gradient_data = q_objective_data

            if self._cache_forward_wf and self._last_forward_wf_for_born is not None:
                self._last_forward_wf_for_born.append(
                    np.asarray(u_tx, dtype=np.float32).copy()
                )

            t3 = time.time()
            lam_tx = op._adjoint_shot(
                tx_idx=tx,
                residual_tx_kw=q_gradient_data,
                adjoint_source_integral=self._adjoint_source_integral_for_kind(kind),
            )
            t4 = time.time()

            print(
                f"[TD-Grad] Adjoint shot #{tx + 1}/{n_tx} done in {t4 - t3:.2f}s"
            )

            r_tx_elem = self._data_order_to_element_order(q_objective_data)

            yield u_tx, lam_tx, r_tx_elem, t0

    # ------------------------------------------------------------------ #
    def _core_grad(
            self, m: np.ndarray, q: Optional[np.ndarray], kind: str
    ) -> np.ndarray:
        op = self._op

        if getattr(op, "use_encoding", False):
            if q is not None:
                raise ValueError("q must be None when encoding is enabled")

            K_eff = self._K if self._K else 1
            g_sum = np.zeros_like(m, np.float64)
            print(f"[TD-Grad] grouped averaging (groups={self.encoding_layout.n_groups}, "
                  f"K/group={self.encoding_layout.K}, total={K_eff}, kind={kind})")

            self._last_encodings = []
            self._last_scalings = []
            self._last_residuals_for_born = None
            self._reset_source_estimation_born_cache()
            res_list: List[np.ndarray] = []

            if self._cache_forward_wf:
                self._last_forward_wf_for_born = []
                self._last_forward_wf_raw_for_born = [] if (self._use_source_estimation and self._full_SE) else None
                self._last_forward_wf_kind = kind
                self._last_forward_wf_model = np.array(m, copy=True)
                self._last_forward_wf_mode = "encoding"
            else:
                self.clear_last_forward_wf_for_born()

            for k in range(K_eff):
                op.enc_weights, op.enc_delays = self._draw_encoding(k)

                op.renew_encoded_obs()

                self._last_encodings.append(
                    (op.enc_weights.copy(), op.enc_delays.copy())
                )

                Fm = op.forward(m, kind=kind)
                obs = op.get_field("obs_data")

                if self._use_source_estimation:
                    Fm_scaled, scaling_f, res_raw = self._estimate_source_scale(
                        Fm,
                        obs,
                        kind=kind,
                        accept_mask=None,
                    )

                    self._last_scalings.append(scaling_f[0].copy())
                    self._append_source_estimation_born_cache(Fm, obs, None)

                    cache = op._cache
                    if (
                        self._cache_forward_wf
                        and self._full_SE
                        and self._last_forward_wf_raw_for_born is not None
                        and cache is not None
                        and cache.WF is not None
                    ):
                        self._last_forward_wf_raw_for_born.append(
                            cache.WF[0].astype(np.float32, copy=True)
                        )

                    res_for_born = (res_raw * self._w).astype(
                        np.float32,
                        copy=False,
                    )
                    # All parameter/back-end branches use the same exact
                    # reduced-gradient identity J^T S^* r. The forward
                    # wavefield remains raw; only the data-space adjoint
                    # residual is source filtered.
                    res_for_grad = self._apply_source_scaling_to_data(
                        res_for_born,
                        scaling_f,
                        adjoint=True,
                    ).astype(np.float32, copy=False)
                else:
                    res_raw = Fm - obs
                    res_for_born = (res_raw * self._w).astype(
                        np.float32,
                        copy=False,
                    )
                    res_for_grad = res_for_born

                if self._cache_forward_wf:
                    cache = op._cache
                    if cache is None or cache.WF is None:
                        raise RuntimeError(
                            "Forward cache is not available for Born wavefield caching."
                        )
                    self._last_forward_wf_for_born.append(
                        cache.WF[0].astype(np.float32, copy=True)
                    )

                # Important: cache the objective residual used by Born step.
                # The gradient uses S^* r_SE, while Born data is returned in
                # the reduced data space, so the step residual remains r_SE.
                res_list.append(res_for_born)

                g_k = self._single_grad(m, res_for_grad, kind)
                g_sum += g_k

                print(
                    f"   ➤ group #{k % self.encoding_layout.n_groups + 1}/{self.encoding_layout.n_groups}, "
                    f"encoding #{k // self.encoding_layout.n_groups + 1}/{self.encoding_layout.K}  "
                    f"|g_k|_max={np.max(np.abs(g_k)):.3e}"
                )

            if res_list:
                res_stack = np.stack(res_list, axis=0).astype(np.float64, copy=False)
                self._last_residuals_for_born = res_stack
            else:
                res_stack = None
                self._last_residuals_for_born = None

            if self._residual_callback is not None:
                if K_eff > 1 and res_stack is not None:
                    self._residual_callback(res_stack)
                elif res_list:
                    self._residual_callback(res_list[0])

            return g_sum / float(K_eff)

        self._last_encodings = None
        self._last_scalings = [] if self._use_source_estimation else None
        self._last_residuals_for_born = None
        self._reset_source_estimation_born_cache()

        if self._streaming:
            if q is not None:
                raise ValueError(
                    "q must be None when streaming is enabled "
                    "(residual is computed inside evaluator)."
                )

            if self._cache_forward_wf:
                self._last_forward_wf_for_born = []
                self._last_forward_wf_raw_for_born = [] if (self._use_source_estimation and self._full_SE) else None
                self._last_forward_wf_kind = kind
                self._last_forward_wf_model = np.array(m, copy=True)
                self._last_forward_wf_mode = "streaming"
            else:
                self.clear_last_forward_wf_for_born()

            return self._streaming_grad(m, kind)

        self.clear_last_forward_wf_for_born()

        if q is None:
            raise ValueError(
                "q cannot be None when encoding is disabled and streaming is False"
            )

        return self._single_grad(m, q, kind)

    # ------------------------------------------------------------------ #
    def _single_grad(self, m: np.ndarray, res: np.ndarray, kind: str) -> np.ndarray:

        if self._use_alpha_tangent_adjoint_grad(kind):
            return self._single_alpha_tangent_adjoint_grad(m, res)


        op = self._op

        need_fwd = (op._cache is None) or (op.get_forward_fields() is None)
        if not need_fwd:
            if kind == "c":
                m_cast = m.astype(op.model_c.dtype, copy=False)
                need_fwd = not np.array_equal(m_cast, op.model_c)
            else:
                m_cast = m.astype(op.model_a.dtype, copy=False)
                need_fwd = not np.array_equal(m_cast, op.model_a)

        if need_fwd:
            print(f"[TD-Grad]   (re)running forward({kind}) to refresh cache")
            op.forward(m, kind=kind)

        return self._grad_from_iterator(
            self._iter_cached_shots(res, kind),
            kind=kind,
            use_callback=False,
        )

    def _single_joint_c_grad_from_res(
        self,
        res: np.ndarray,
    ) -> np.ndarray:
        """
        Compute only gc = J_c^T res using the existing pressure-adjoint path.

        This is used by joint gradient when alpha uses the new tangent adjoint.
        """
        return self._grad_from_iterator(
            self._iter_cached_shots(res, "c"),
            kind="c",
            use_callback=False,
        )

    def _streaming_grad(self, m: np.ndarray, kind: str) -> np.ndarray:

        if self._use_alpha_tangent_adjoint_grad(kind):
            return self._streaming_alpha_tangent_adjoint_grad(m)

        return self._grad_from_iterator(
            self._iter_streaming_shots(m, kind),
            kind=kind,
            use_callback=True,
        )

    def _single_alpha_tangent_adjoint_grad(
        self,
        m: np.ndarray,
        res: np.ndarray,
    ) -> np.ndarray:
        op = self._op

        op._update_medium_from_model(m, kind="alpha")

        res = np.asarray(res, dtype=np.float32)

        if getattr(op, "use_encoding", False):
            return alpha_tangent_adjoint_gradient_data_encoded(
                op,
                res,
                enc_list=[(op.enc_weights.copy(), op.enc_delays.copy())],
                rho_ac_mode=self._alpha_born_rho_ac_mode,
                use_cupy=True,
                require_staggered_velocity=True,
                return_per_encoding=False,
                renew_encoded_obs=False,
            ).astype(np.float64, copy=False)

        return alpha_tangent_adjoint_gradient_data(
            op,
            res,
            rho_ac_mode=self._alpha_born_rho_ac_mode,
            use_cupy=True,
            require_staggered_velocity=True,
            return_per_shot=False,
        ).astype(np.float64, copy=False)


    def _operator_uses_offgrid(self) -> bool:
        op = self._op

        if hasattr(op, "_is_offgrid"):
            return bool(op._is_offgrid())

        return bool(
            getattr(op, "use_offgrid_transducers", False)
            or getattr(getattr(op, "_geom", None), "use_offgrid", False)
        )

    def _rx_mask_for_tx_current(self, tx_idx: int) -> np.ndarray:
        """
        Receiver grid mask for one active transmitter in the operator's
        current geometry mode.

        Snapped mode returns the historical snapped receiver mask.
        Off-grid mode returns the union grid-support mask of the accepted
        receiver elements.
        """
        op = self._op
        tx_idx = int(tx_idx)

        if hasattr(op, "_rx_mask_for_tx"):
            return op._rx_mask_for_tx(tx_idx).astype(bool, copy=False)

        if self._operator_uses_offgrid():
            return op._geom.build_rx_mask_for_tx_offgrid(tx_idx).astype(bool)

        return op._geom.build_rx_mask_for_tx(tx_idx).astype(bool)

    def _accept_vec_for_tx(self, tx_idx: int) -> np.ndarray:
        """
        Element-order receiver acceptance vector for one active transmitter.
        """
        op = self._op

        if hasattr(op._geom, "get_elem_mask"):
            mask = np.asarray(op._geom.get_elem_mask(), dtype=bool)
        else:
            mask = np.asarray(op._geom.elem_mask, dtype=bool)

        if mask.ndim != 2:
            raise ValueError("Geometry elem_mask must be a 2-D TX×RX mask.")

        if not (0 <= int(tx_idx) < mask.shape[0]):
            raise IndexError("tx_idx out of range for elem_mask.")

        allow = mask[int(tx_idx)].astype(bool, copy=True)

        if allow.shape != (op.n_rx_full,):
            raise ValueError(
                f"acceptance vector shape mismatch: got {allow.shape}, "
                f"expect {(op.n_rx_full,)}"
            )

        return allow

    def _accept_vec_for_data_order(self, tx_idx: int) -> np.ndarray:
        """
        Receiver acceptance vector in the order used by WaveOperator receiver
        data for the current geometry mode.

        Off-grid public data is already element-order. Snapped public/internal
        data in this file is k-Wave receiver order, so the element acceptance
        mask must be permuted with idx_kw2elem.
        """
        op = self._op
        accept_elem = self._accept_vec_for_tx(int(tx_idx))

        if self._operator_uses_offgrid():
            return accept_elem

        return accept_elem[op.idx_kw2elem].astype(bool, copy=False)

    def _data_order_to_element_order(self, data: np.ndarray) -> np.ndarray:
        """Convert one-shot receiver data from current internal data order to element order."""
        op = self._op
        arr = np.asarray(data)

        if arr.shape != (op.n_rx_full, op.nt):
            raise ValueError(
                f"receiver data shape mismatch, got {arr.shape}, "
                f"expect {(op.n_rx_full, op.nt)}"
            )

        if self._operator_uses_offgrid():
            return arr

        return arr[op.idx_elem2kw, :]

    def _element_order_to_data_order(self, data: np.ndarray) -> np.ndarray:
        """Convert one-shot receiver data from element order to current internal data order."""
        op = self._op
        arr = np.asarray(data)

        if arr.shape != (op.n_rx_full, op.nt):
            raise ValueError(
                f"receiver data shape mismatch, got {arr.shape}, "
                f"expect {(op.n_rx_full, op.nt)}"
            )

        if self._operator_uses_offgrid():
            return arr

        return arr[op.idx_kw2elem, :]

    def _rx_grid_lin_for_tangent_shot(self, tx_idx: int) -> np.ndarray:
        """
        Receiver grid-support linear indices for one shot.

        Off-grid:
            union support of the accepted receiver elements.

        Snapped:
            full snapped receiver list, matching the historical
            alpha_tangent_adjoint_gradient_shot default.
        """
        op = self._op

        if self._operator_uses_offgrid():
            if hasattr(op, "_rx_mask_for_tx"):
                mask = op._rx_mask_for_tx(int(tx_idx))
            else:
                mask = op._geom.build_rx_mask_for_tx_offgrid(int(tx_idx))

            return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

        return np.asarray(op._rx_lin_idx_full, dtype=np.int64).ravel()

    def _alpha_tangent_residual_to_grid_for_shot(
        self,
        residual_elem_full: np.ndarray,
        *,
        tx_idx: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Convert an element-order residual for one active TX to the residual
        representation expected by alpha_tangent_adjoint_gradient_shot(...).

        Off-grid:
            residual_elem_full -> M_rx^T residual on receiver grid support,
            and return the corresponding residual_lin.

        Snapped:
            return k-Wave receiver order with residual_lin=None so the
            existing snapped path uses op._rx_lin_idx_full.
        """
        op = self._op
        residual_elem_full = np.asarray(residual_elem_full, dtype=np.float32)

        if residual_elem_full.shape != (op.n_rx_full, op.nt):
            raise ValueError(
                f"residual_elem_full shape mismatch, got {residual_elem_full.shape}, "
                f"expect {(op.n_rx_full, op.nt)}"
            )

        if self._operator_uses_offgrid():
            lin = self._rx_grid_lin_for_tangent_shot(int(tx_idx))

            if hasattr(op, "_element_residual_to_grid_residual"):
                residual_grid = op._element_residual_to_grid_residual(
                    residual_elem_full,
                    lin,
                    tx_idx=int(tx_idx),
                )
            else:
                allow = self._accept_vec_for_tx(int(tx_idx))
                residual_used = residual_elem_full[allow, :]
                residual_grid = op._geom.active_rx_element_residual_to_grid_residual(
                    residual_used,
                    lin,
                    tx_idx=int(tx_idx),
                    dtype=np.float32,
                )

            return residual_grid.astype(np.float32, copy=False), lin

        residual_kw = residual_elem_full[op.idx_kw2elem, :].astype(
            np.float32,
            copy=False,
        )
        return residual_kw, None


    def _streaming_alpha_tangent_adjoint_grad(
        self,
        m: np.ndarray,
    ) -> np.ndarray:
        op = self._op

        if getattr(op, "use_encoding", False):
            raise RuntimeError(
                "_streaming_alpha_tangent_adjoint_grad is for non-encoding mode."
            )

        op._update_medium_from_model(m, kind="alpha")

        if op.obs_data_full is None:
            raise RuntimeError(
                "obs_data_full is None; call set_obs() before gradient evaluation."
            )

        g_sum = np.zeros((op.ny, op.nx), dtype=np.float64)
        r_list: List[np.ndarray] = []

        use_offgrid = self._operator_uses_offgrid()

        print(f"[TD-Grad] streaming alpha tangent-adjoint, Tx={op.n_tx}")

        for tx in range(op.n_tx):
            t0 = time.time()

            bg = record_background_p_v_shot(
                op,
                tx_idx=tx,
                require_staggered_velocity=True,
            )

            if "rec_kw" in bg:
                rec_data = np.asarray(bg["rec_kw"], dtype=np.float32)
            elif "data_kw" in bg:
                rec_data = np.asarray(bg["data_kw"], dtype=np.float32)
            else:
                rx_mask_tx_grid = self._rx_mask_for_tx_current(tx)

                _, rec_data = op._forward_shot(
                    tx_idx=tx,
                    rx_mask_tx=rx_mask_tx_grid,
                    full_wf=False,
                )
                rec_data = np.asarray(rec_data, dtype=np.float32)

            d_tx_data = np.asarray(op.obs_data_full[tx], dtype=np.float32)

            accept_vec_data = self._accept_vec_for_data_order(tx)
            accept_mask_tx = accept_vec_data[None, :].astype(np.float32)

            if rec_data.shape != (op.n_rx_full, op.nt):
                raise ValueError(
                    f"streaming alpha tangent rec shape mismatch, got {rec_data.shape}, "
                    f"expect {(op.n_rx_full, op.nt)}. "
                    "record_background_p_v_shot() must return receiver data in "
                    "the current WaveOperator data order."
                )

            if d_tx_data.shape != (op.n_rx_full, op.nt):
                raise ValueError(
                    f"streaming alpha tangent obs shape mismatch, got {d_tx_data.shape}, "
                    f"expect {(op.n_rx_full, op.nt)}."
                )

            if self._use_source_estimation:
                pred_tx = rec_data[None, :, :]
                obs_tx = d_tx_data[None, :, :]

                _pred_tx_scaled, scaling_f, res_tx = self._estimate_source_scale(
                    pred_tx,
                    obs_tx,
                    kind="alpha",
                    accept_mask=accept_mask_tx,
                )

                r_tx_data = res_tx[0].astype(np.float32, copy=False)
                r_tx_data[~accept_vec_data, :] = 0.0

                if self._last_scalings is not None:
                    self._last_scalings.append(scaling_f[0].copy())

                if self._full_SE:
                    pred_tx_elem = self._data_order_to_element_order(rec_data)[None, :, :]
                    obs_tx_elem = self._data_order_to_element_order(d_tx_data)[None, :, :]
                    accept_mask_elem = self._accept_vec_for_tx(tx)[None, :].astype(np.float32)
                    self._append_source_estimation_born_cache(
                        pred_tx_elem,
                        obs_tx_elem,
                        accept_mask_elem,
                    )

                r_tx_for_born_data = (r_tx_data * self._w).astype(
                    np.float32,
                    copy=False,
                )

                # Exact reduced alpha gradient: J_alpha^T S^* r_SE.
                q_tx_data = self._apply_source_scaling_to_data(
                    r_tx_for_born_data,
                    scaling_f[0],
                    adjoint=True,
                ).astype(np.float32, copy=False)
                q_tx_data[~accept_vec_data, :] = 0.0
            else:
                r_tx_data = (rec_data - d_tx_data).astype(np.float32, copy=False)
                r_tx_data[~accept_vec_data, :] = 0.0

                q_tx_data = (r_tx_data * self._w).astype(np.float32, copy=False)
                r_tx_for_born_data = q_tx_data

            q_tx_elem = self._data_order_to_element_order(q_tx_data).astype(
                np.float32,
                copy=False,
            )
            r_tx_elem_for_born = self._data_order_to_element_order(
                r_tx_for_born_data
            ).astype(np.float32, copy=False)

            residual_for_adj, residual_lin = self._alpha_tangent_residual_to_grid_for_shot(
                q_tx_elem,
                tx_idx=tx,
            )

            g_tx = alpha_tangent_adjoint_gradient_shot(
                op,
                p0_tyx=bg["p"],
                vx0_tyx=bg["vx"],
                vy0_tyx=bg["vy"],
                residual_kw=residual_for_adj,
                residual_lin=residual_lin,
                rho_ac_mode=self._alpha_born_rho_ac_mode,
                use_cupy=True,
            )

            g_sum += g_tx

            r_list.append(r_tx_elem_for_born[None])

            if self._cache_forward_wf and self._last_forward_wf_for_born is not None:
                self._last_forward_wf_for_born.append(
                    np.asarray(bg["p"], dtype=np.float32).copy()
                )

            print(
                f"[TD-Grad]  ➤ alpha tangent-adjoint shot #{tx + 1}/{op.n_tx} "
                f"in {time.time() - t0:.2f}s | |g_tx|max={np.max(np.abs(g_tx)):.3e}"
            )

        if r_list:
            r_stack = np.concatenate(r_list, axis=0).astype(
                np.float64,
                copy=False,
            )
            self._last_residuals_for_born = r_stack
            if self._residual_callback is not None:
                self._residual_callback(r_stack)

        return g_sum.astype(np.float64, copy=False)


    def _streaming_joint_grad(
        self,
        c: np.ndarray,
        alpha: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Streaming non-encoding joint gradient.

        Computes:

            gc = J_c^T r
            ga = J_alpha^T r

        at the same joint model (c, alpha), using the same residual r.

        If alpha_grad_backend='tangent_adjoint':
            - gc uses the pressure-adjoint path with k-Wave adjoint field lambda
            - ga uses the first-order alpha tangent-adjoint backend
            - both share the same forward pressure p and residual

        Off-grid note
        -------------
        Public receiver data remains in element order. For the alpha
        tangent-adjoint backend, element residuals are converted internally to
        grid-support residuals through M_rx^T before calling
        alpha_tangent_adjoint_gradient_shot(...).
        """
        op = self._op

        if getattr(op, "use_encoding", False):
            raise RuntimeError(
                "_streaming_joint_grad is for non-encoding mode."
            )

        op._update_medium_from_model(c, kind="c")
        op._update_medium_from_model(alpha, kind="alpha")

        if op.obs_data_full is None:
            raise RuntimeError(
                "obs_data_full is None; call set_obs() before joint gradient evaluation."
            )

        Kc_cpu, Ka_cpu = self._build_kernels_joint()

        Kc_gpu = cp.asarray(Kc_cpu, dtype=cp.float32)
        gc_gpu = cp.zeros_like(Kc_gpu, dtype=cp.float32)

        use_alpha_tangent = self._use_joint_alpha_tangent_adjoint_grad()
        use_offgrid = self._operator_uses_offgrid()

        if use_alpha_tangent:
            Ka_gpu = None
            ga_sum = np.zeros((op.ny, op.nx), dtype=np.float64)
        else:
            Ka_gpu = cp.asarray(Ka_cpu, dtype=cp.float32)
            ga_gpu = cp.zeros_like(Ka_gpu, dtype=cp.float32)
            ga_sum = None

        r_list: List[np.ndarray] = []

        print(f"[TD-Grad-Joint] streaming non-encoding, Tx={op.n_tx}")

        for tx in range(op.n_tx):
            t0 = time.time()

            accept_vec_data = self._accept_vec_for_data_order(tx)
            rx_mask_tx_grid = self._rx_mask_for_tx_current(tx)

            accept_mask_tx = accept_vec_data[None, :].astype(np.float32)

            # ------------------------------------------------------------
            # Forward background field.
            #
            # For alpha tangent-adjoint, use record_background_p_v_shot()
            # so that p/v and receiver data come from the same full-grid run.
            #
            # Off-grid background recording returns public element-order
            # receiver data. Snapped mode keeps the historical k-Wave order.
            # ------------------------------------------------------------
            if use_alpha_tangent:
                bg = record_background_p_v_shot(
                    op,
                    tx_idx=tx,
                    require_staggered_velocity=True,
                )

                u_tx = np.asarray(bg["p"], dtype=np.float32)

                if "rec_kw" in bg:
                    rec_data = np.asarray(bg["rec_kw"], dtype=np.float32)
                elif "data_kw" in bg:
                    rec_data = np.asarray(bg["data_kw"], dtype=np.float32)
                else:
                    raise RuntimeError(
                        "record_background_p_v_shot() did not return rec_kw/data_kw. "
                        "Please make sure the updated alpha_born_tangent backend "
                        "returns receiver data to avoid an extra forward."
                    )

            else:
                u_tx, rec_data = op._forward_shot(
                    tx_idx=tx,
                    rx_mask_tx=rx_mask_tx_grid,
                    full_wf=True,
                )
                rec_data = np.asarray(rec_data, dtype=np.float32)

            d_tx_data = np.asarray(op.obs_data_full[tx], dtype=np.float32)

            if rec_data.shape != (op.n_rx_full, op.nt):
                raise ValueError(
                    f"streaming joint rec shape mismatch, got {rec_data.shape}, "
                    f"expect {(op.n_rx_full, op.nt)}."
                )

            if d_tx_data.shape != (op.n_rx_full, op.nt):
                raise ValueError(
                    f"streaming joint obs shape mismatch, got {d_tx_data.shape}, "
                    f"expect {(op.n_rx_full, op.nt)}."
                )

            if self._use_source_estimation:
                pred_tx = rec_data[None, :, :]
                obs_tx = d_tx_data[None, :, :]

                _pred_tx_scaled, scaling_f, res_tx = self._estimate_source_scale(
                    pred_tx,
                    obs_tx,
                    kind="joint",
                    accept_mask=accept_mask_tx,
                )

                r_tx_data = res_tx[0].astype(np.float32, copy=False)
                r_tx_data[~accept_vec_data, :] = 0.0

                if self._last_scalings is not None:
                    self._last_scalings.append(scaling_f[0].copy())

                if self._full_SE:
                    pred_tx_elem = self._data_order_to_element_order(rec_data)[None, :, :]
                    obs_tx_elem = self._data_order_to_element_order(d_tx_data)[None, :, :]
                    accept_mask_elem = self._accept_vec_for_tx(tx)[None, :].astype(np.float32)
                    self._append_source_estimation_born_cache(
                        pred_tx_elem,
                        obs_tx_elem,
                        accept_mask_elem,
                    )
                    if (
                        self._cache_forward_wf
                        and self._last_forward_wf_raw_for_born is not None
                    ):
                        self._last_forward_wf_raw_for_born.append(
                            np.asarray(u_tx, dtype=np.float32).copy()
                        )

                q_objective_tx_data = (r_tx_data * self._w).astype(
                    np.float32,
                    copy=False,
                )
                # Sound speed and both attenuation backends use the same
                # data-space adjoint filter S*. The shared background
                # pressure/velocity fields remain unscaled.
                q_tx_data = self._apply_source_scaling_to_data(
                    q_objective_tx_data,
                    scaling_f[0],
                    adjoint=True,
                ).astype(np.float32, copy=False)
                q_tx_data[~accept_vec_data, :] = 0.0
                q_alpha_tx_data = q_tx_data
            else:
                r_tx_data = (rec_data - d_tx_data).astype(np.float32, copy=False)
                r_tx_data[~accept_vec_data, :] = 0.0

                q_objective_tx_data = (r_tx_data * self._w).astype(
                    np.float32,
                    copy=False,
                )
                q_tx_data = q_objective_tx_data
                q_alpha_tx_data = q_tx_data

            if use_offgrid:
                r_tx_elem_for_born = q_objective_tx_data
            else:
                r_tx_elem_for_born = q_objective_tx_data[op.idx_elem2kw, :]

            # ------------------------------------------------------------
            # c-gradient part: pressure adjoint.
            #
            # Snapped mode passes k-Wave-order residuals, off-grid mode
            # passes element-order residuals; WaveOperator._adjoint_shot()
            # handles the off-grid M_rx^T conversion internally.
            # ------------------------------------------------------------
            lam_c_tx = op._adjoint_shot(
                tx_idx=tx,
                residual_tx_kw=q_tx_data,
                adjoint_source_integral="trapezoid",
            ).astype(np.float32, copy=False)

            u_tx_gpu = cp.asarray(u_tx, dtype=cp.float32)
            lam_c_tx_gpu = cp.asarray(lam_c_tx, dtype=cp.float32)

            gc_tx_gpu = self._accum_c_core(
                u_tx_gpu,
                lam_c_tx_gpu,
                Kc_gpu,
            )
            gc_gpu += gc_tx_gpu

            gc_tx_max = float(cp.asnumpy(cp.max(cp.abs(gc_tx_gpu))))

            # ------------------------------------------------------------
            # alpha-gradient part.
            # ------------------------------------------------------------
            if use_alpha_tangent:
                if use_offgrid:
                    q_alpha_tx_elem = q_alpha_tx_data
                else:
                    q_alpha_tx_elem = q_alpha_tx_data[op.idx_elem2kw, :]

                residual_for_alpha, residual_lin = (
                    self._alpha_tangent_residual_to_grid_for_shot(
                        q_alpha_tx_elem,
                        tx_idx=tx,
                    )
                )

                ga_tx = alpha_tangent_adjoint_gradient_shot(
                    op,
                    p0_tyx=bg["p"],
                    vx0_tyx=bg["vx"],
                    vy0_tyx=bg["vy"],
                    residual_kw=residual_for_alpha,
                    residual_lin=residual_lin,
                    rho_ac_mode=self._alpha_born_rho_ac_mode,
                    use_cupy=True,
                ).astype(np.float64, copy=False)

                ga_sum += ga_tx
                ga_tx_max = float(np.max(np.abs(ga_tx)))

            else:
                lam_a_tx = op._adjoint_shot(
                    tx_idx=tx,
                    residual_tx_kw=q_alpha_tx_data,
                    adjoint_source_integral="rect_cumsum",
                ).astype(np.float32, copy=False)

                lam_a_tx_gpu = cp.asarray(lam_a_tx, dtype=cp.float32)

                ga_tx_gpu = self._accum_a_core(
                    u_tx_gpu,
                    lam_a_tx_gpu,
                    Ka_gpu,
                )
                ga_gpu += ga_tx_gpu

                ga_tx_max = float(cp.asnumpy(cp.max(cp.abs(ga_tx_gpu))))

                del lam_a_tx, lam_a_tx_gpu, ga_tx_gpu

            r_list.append(r_tx_elem_for_born[None])

            if self._cache_forward_wf and self._last_forward_wf_for_born is not None:
                self._last_forward_wf_for_born.append(
                    np.asarray(u_tx, dtype=np.float32).copy()
                )

            t1 = time.time()

            print(
                f"[TD-Grad-Joint] ➤ processed shot #{tx + 1}/{op.n_tx} "
                f"in {t1 - t0:.2f}s | "
                f"|gc_tx|max={gc_tx_max:.3e}, "
                f"|ga_tx|max={ga_tx_max:.3e}"
            )

            del u_tx, rec_data, d_tx_data, r_tx_data
            del q_objective_tx_data, q_tx_data, q_alpha_tx_data
            del r_tx_elem_for_born, lam_c_tx, u_tx_gpu, lam_c_tx_gpu, gc_tx_gpu

            if use_alpha_tangent:
                del bg, ga_tx

            cp.cuda.runtime.deviceSynchronize()
            self._free_gpu_cache()

        if r_list:
            r_stack = np.concatenate(r_list, axis=0).astype(np.float64, copy=False)
            self._last_residuals_for_born = r_stack
        else:
            r_stack = None
            self._last_residuals_for_born = None

        if self._residual_callback is not None and r_stack is not None:
            self._residual_callback(r_stack)

        gc = cp.asnumpy(gc_gpu).astype(np.float64)

        if use_alpha_tangent:
            ga = ga_sum.astype(np.float64, copy=False)
        else:
            ga = cp.asnumpy(ga_gpu).astype(np.float64)
            del ga_gpu

        del Kc_gpu, gc_gpu

        if Ka_gpu is not None:
            del Ka_gpu

        cp.cuda.runtime.deviceSynchronize()
        self._free_gpu_cache()

        return gc, ga

    # ------------------------------------------------------------------ #
    @staticmethod
    def _d_dt(field_gpu: cp.ndarray, dt: float) -> cp.ndarray:
        pad = cp.pad(field_gpu, ((1, 1), (0, 0), (0, 0)), mode="edge")
        out = (pad[2:] - pad[:-2]) / (2.0 * dt)
        del pad
        return out

    @staticmethod
    def _d2_dt(field_gpu: cp.ndarray, dt: float) -> cp.ndarray:
        pad = cp.pad(field_gpu, ((1, 1), (0, 0), (0, 0)), mode="edge")
        out = (pad[2:] - 2.0 * pad[1:-1] + pad[:-2]) / (dt * dt)
        del pad
        return out


    @staticmethod
    def _default_kernel_c(c: np.ndarray, _: WaveOperator) -> np.ndarray:
        c32 = c.astype(np.float32, copy=False)
        return (2.0 / (c32 * c32 * c32)).astype(np.float32)

    @staticmethod
    def _default_kernel_a(c: np.ndarray, _: WaveOperator) -> np.ndarray:
        return (2.0 * np.ones_like(c, np.float32))

    def set_residual_callback(self, fn: Callable[[np.ndarray], None]):
        self._residual_callback = fn

    # ------------------------------------------------------------------ #
    @staticmethod
    def _as_2d_array(x: Any, target_shape: Tuple[int, int], name: str) -> np.ndarray:
        arr = np.asarray(x)

        if arr.ndim == 0:
            return np.full(target_shape, float(arr), dtype=np.float32)

        arr = np.squeeze(arr)

        if arr.shape == target_shape:
            return arr.astype(np.float32, copy=False)

        if arr.T.shape == target_shape:
            return arr.T.astype(np.float32, copy=False)

        raise ValueError(
            f"{name} has unexpected shape {arr.shape}, target_shape={target_shape}."
        )

    @staticmethod
    def _ensure_k2_gpu_for_op(op, ny: int, nx: int) -> cp.ndarray:
        if (
            not hasattr(op, "_k2_gpu")
            or getattr(op._k2_gpu, "shape", None) != (ny, nx)
        ):
            kx = 2.0 * cp.pi * cp.fft.fftfreq(nx, d=op.dx)
            ky = 2.0 * cp.pi * cp.fft.fftfreq(ny, d=op.dy)
            kx2 = kx[cp.newaxis, :] ** 2
            ky2 = ky[:, cp.newaxis] ** 2
            op._k2_gpu = (kx2 + ky2).astype(cp.float32)
        return op._k2_gpu


    def _kwave_alpha_low_order_multipliers_gpu(self, op) -> Tuple[cp.ndarray, cp.ndarray]:
        """
        Return k-Wave helper based low-order spectral multipliers:

            abs_mult  = nabla1  ~ (-Delta)^(y/2 - 1)
            disp_mult = nabla2  ~ (-Delta)^((y-1)/2)

        This is used for the pressure-only second-order alpha formula.
        It preserves k-Wave's absorption variable convention but does not
        multiply by k^2.
        """
        if not _KWAVE_ALPHA_HELPER_AVAILABLE:
            raise RuntimeError(
                "alpha_pressure_use_kwave_helper=True requires k-Wave helper "
                "create_absorption_variables, but it is not available."
            )

        ny, nx = int(op.ny), int(op.nx)
        y = float(getattr(op.medium, "alpha_power"))
        alpha_mode = _alpha_mode_to_string(getattr(op.medium, "alpha_mode", None))

        key = (
            ny,
            nx,
            float(op.dy),
            float(op.dx),
            float(y),
            alpha_mode,
        )

        if not hasattr(op, "_alpha_low_order_helper_cache"):
            op._alpha_low_order_helper_cache = {}

        if key not in op._alpha_low_order_helper_cache:
            kgrid = kWaveGrid([ny, nx], [op.dy, op.dx])

            c_np = np.asarray(op.model_c, dtype=np.float32)
            a_np = np.asarray(op.model_a, dtype=np.float32)

            medium = kWaveMedium(
                sound_speed=c_np,
                density=np.full_like(c_np, 1000.0, dtype=np.float32),
                alpha_coeff=a_np,
                alpha_power=y,
            )

            if alpha_mode:
                medium.alpha_mode = alpha_mode

            try:
                nabla1, nabla2, _, _ = create_absorption_variables(
                    kgrid,
                    medium,
                    "absorbing",
                )
            except TypeError:
                nabla1, nabla2, _, _ = create_absorption_variables(
                    kgrid=kgrid,
                    medium=medium,
                    equation_of_state="absorbing",
                )

            target_shape = (ny, nx)
            nabla1 = self._as_2d_array(nabla1, target_shape, "nabla1")
            nabla2 = self._as_2d_array(nabla2, target_shape, "nabla2")

            op._alpha_low_order_helper_cache[key] = (nabla1, nabla2)

        nabla1_np, nabla2_np = op._alpha_low_order_helper_cache[key]

        cache_key_gpu = ("gpu", key)
        if not hasattr(op, "_alpha_low_order_helper_gpu_cache"):
            op._alpha_low_order_helper_gpu_cache = {}

        gpu_cache = op._alpha_low_order_helper_gpu_cache
        if cache_key_gpu not in gpu_cache:
            abs_mult_gpu = cp.asarray(nabla1_np, dtype=cp.float32)
            disp_mult_gpu = cp.asarray(nabla2_np, dtype=cp.float32)
            gpu_cache[cache_key_gpu] = (abs_mult_gpu, disp_mult_gpu)

        return gpu_cache[cache_key_gpu]

    @staticmethod
    def _apply_spectral_multiplier_space_gpu(
            field_gpu: cp.ndarray,
            multiplier_gpu: cp.ndarray,
            time_chunk: Optional[int] = None,
    ) -> cp.ndarray:
        nt = field_gpu.shape[0]

        if time_chunk is None or time_chunk >= nt:
            F = cp.fft.fft2(field_gpu, axes=(1, 2))
            F *= multiplier_gpu[cp.newaxis, :, :]
            out_gpu = cp.fft.ifft2(F, axes=(1, 2)).real.astype(cp.float32)
            del F
            return out_gpu

        out_gpu = cp.empty_like(field_gpu, dtype=cp.float32)
        chunk = int(time_chunk)

        for t0 in range(0, nt, chunk):
            t1 = min(nt, t0 + chunk)
            F_chunk = cp.fft.fft2(field_gpu[t0:t1], axes=(1, 2))
            F_chunk *= multiplier_gpu[cp.newaxis, :, :]
            out_gpu[t0:t1] = cp.fft.ifft2(F_chunk, axes=(1, 2)).real.astype(cp.float32)
            del F_chunk

        return out_gpu

    @staticmethod
    def _frac_laplacian_space_gpu(
            field_gpu: cp.ndarray,
            op,
            power: float,
            time_chunk: Optional[int] = None,
    ) -> cp.ndarray:
        if abs(power) < 1e-12:
            return field_gpu

        nt, ny, nx = field_gpu.shape
        dx, dy = op.dx, op.dy

        if not hasattr(op, "_k2_gpu"):
            kx = 2.0 * cp.pi * cp.fft.fftfreq(nx, d=dx)
            ky = 2.0 * cp.pi * cp.fft.fftfreq(ny, d=dy)
            kx2 = kx[cp.newaxis, :] ** 2
            ky2 = ky[:, cp.newaxis] ** 2
            op._k2_gpu = kx2 + ky2

        k2 = op._k2_gpu
        eps = 1e-12

        if not hasattr(op, "_frac_factor_cache"):
            op._frac_factor_cache = {}

        key = float(power)
        if key not in op._frac_factor_cache:
            k2_safe = cp.maximum(k2, eps)
            factor = k2_safe ** power
            factor = cp.where(k2 < eps, 0.0, factor)
            factor = factor.astype(cp.float32)
            op._frac_factor_cache[key] = factor
        else:
            factor = op._frac_factor_cache[key]

        if time_chunk is None or time_chunk >= nt:
            F = cp.fft.fft2(field_gpu, axes=(1, 2))
            F *= factor[cp.newaxis, :, :]
            out_gpu = cp.fft.ifft2(F, axes=(1, 2)).real.astype(cp.float32)
            del F
            return out_gpu

        out_gpu = cp.empty_like(field_gpu, dtype=cp.float32)
        chunk = int(time_chunk)

        for t0 in range(0, nt, chunk):
            t1 = min(nt, t0 + chunk)
            F_chunk = cp.fft.fft2(field_gpu[t0:t1], axes=(1, 2))
            F_chunk *= factor[cp.newaxis, :, :]
            out_gpu[t0:t1] = cp.fft.ifft2(F_chunk, axes=(1, 2)).real.astype(cp.float32)
            del F_chunk

        return out_gpu

    # ------------------------------------------------------------------ #
    # Joint gradient
    # ------------------------------------------------------------------ #
    def evaluate_joint(
        self,
        c: np.ndarray,
        alpha: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:


        print(
            "[AdjointStateGrad] evaluate_joint() — "
            f"use_encoding={getattr(self._op, 'use_encoding', False)}, "
            f"K={self._K}"
        )

        time_start = time.time()
        gc, ga = self._core_grad_joint(c, alpha)

        time_end = time.time()
        print(
            "[AdjointStateGrad] evaluate_joint() done : "
            f"|gc|max={np.max(np.abs(gc)):.3e}, "
            f"|ga|max={np.max(np.abs(ga)):.3e} | "
            f"done in {time_end - time_start:.2f}s"
        )

        return gc, ga

    def _build_kernels_joint(self) -> Tuple[np.ndarray, np.ndarray]:
        op = self._op
        c_cur = op.model_c.astype(np.float32, copy=False)

        Kc = self._kc(c_cur, op).astype(np.float32, copy=False)

        y = float(getattr(op.medium, "alpha_power"))
        conv_a = np.float32(db2neper(1.0, y))
        # alpha absorption coefficient.
        # Signed d tau / d alpha = 2 * conv * c^(y-1).
        Ka = (2.0 * conv_a * np.power(c_cur, y - 1.0)).astype(np.float32, copy=False)

        return Kc, Ka

    def _grad_joint_from_iterator(
        self,
        shot_iter,
        *,
        use_callback: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        op = self._op

        Kc_cpu, Ka_cpu = self._build_kernels_joint()

        Kc_gpu = cp.asarray(Kc_cpu, dtype=cp.float32)
        Ka_gpu = cp.asarray(Ka_cpu, dtype=cp.float32)

        gc_gpu = cp.zeros_like(Kc_gpu, dtype=cp.float32)
        ga_gpu = cp.zeros_like(Ka_gpu, dtype=cp.float32)

        r_list: List[np.ndarray] = []

        for idx, item in enumerate(shot_iter):
            if len(item) == 3:
                u_tx_np, lam_tx_np, r_tx_elem = item
                t0 = None
            else:
                u_tx_np, lam_tx_np, r_tx_elem, t0 = item

            u_tx_gpu = cp.asarray(u_tx_np, dtype=cp.float32)
            lam_tx_gpu = cp.asarray(lam_tx_np, dtype=cp.float32)

            gc_gpu = gc_gpu + self._accum_c_core(u_tx_gpu, lam_tx_gpu, Kc_gpu)
            ga_gpu = ga_gpu + self._accum_a_core(u_tx_gpu, lam_tx_gpu, Ka_gpu)

            if use_callback and r_tx_elem is not None:
                r_list.append(r_tx_elem[None])

            del u_tx_gpu, lam_tx_gpu
            cp.cuda.runtime.deviceSynchronize()

            if t0 is not None:
                t1 = time.time()
                print(
                    f"[TD-Grad-Joint] ➤ processed shot #{idx + 1}/{op.n_tx} "
                    f"in {t1 - t0:.2f}s"
                )

        if use_callback and r_list:
            r_stack = np.concatenate(r_list, axis=0).astype(
                np.float64,
                copy=False,
            )
            self._last_residuals_for_born = r_stack
            if self._residual_callback is not None:
                self._residual_callback(r_stack)

        gc = cp.asnumpy(gc_gpu).astype(np.float64)
        ga = cp.asnumpy(ga_gpu).astype(np.float64)

        del Kc_gpu, Ka_gpu, gc_gpu, ga_gpu
        cp.cuda.runtime.deviceSynchronize()
        self._free_gpu_cache()

        return gc, ga

    def _core_grad_joint(
        self,
        c: np.ndarray,
        alpha: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        op = self._op

        op._update_medium_from_model(c, kind="c")
        op._update_medium_from_model(alpha, kind="alpha")

        if getattr(op, "use_encoding", False):

            K_eff = self._K if self._K else 1

            gc_sum = np.zeros_like(c, dtype=np.float64)
            ga_sum = np.zeros_like(alpha, dtype=np.float64)

            print(f"[TD-Grad-Joint] grouped averaging (groups={self.encoding_layout.n_groups}, "
                  f"K/group={self.encoding_layout.K}, total={K_eff})")

            self._last_encodings = []
            self._last_scalings = []
            self._last_residuals_for_born = None
            self._reset_source_estimation_born_cache()
            res_list: List[np.ndarray] = []

            if self._cache_forward_wf:
                self._last_forward_wf_for_born = []
                self._last_forward_wf_raw_for_born = [] if (self._use_source_estimation and self._full_SE) else None
                self._last_forward_wf_kind = "joint"
                self._last_forward_wf_model = (
                    np.array(c, copy=True),
                    np.array(alpha, copy=True),
                )
                self._last_forward_wf_mode = "encoding"
            else:
                self.clear_last_forward_wf_for_born()

            for k in range(K_eff):
                op.enc_weights, op.enc_delays = self._draw_encoding(k)

                op.renew_encoded_obs()

                self._last_encodings.append(
                    (op.enc_weights.copy(), op.enc_delays.copy())
                )

                op._update_medium_from_model(c, kind="c")
                op._update_medium_from_model(alpha, kind="alpha")

                Fm = op.forward(c, kind="c")
                obs = op.get_field("obs_data")

                if self._use_source_estimation:
                    Fm_scaled, scaling_f, res_raw = self._estimate_source_scale(
                        Fm,
                        obs,
                        kind="joint",
                        accept_mask=None,
                    )

                    self._last_scalings.append(scaling_f[0].copy())
                    self._append_source_estimation_born_cache(Fm, obs, None)

                    cache = op._cache
                    if (
                        self._cache_forward_wf
                        and self._full_SE
                        and self._last_forward_wf_raw_for_born is not None
                        and cache is not None
                        and cache.WF is not None
                    ):
                        self._last_forward_wf_raw_for_born.append(
                            cache.WF[0].astype(np.float32, copy=True)
                        )

                    res_for_born = (res_raw * self._w).astype(
                        np.float32,
                        copy=False,
                    )
                    res_for_gradient = self._apply_source_scaling_to_data(
                        res_for_born,
                        scaling_f,
                        adjoint=True,
                    ).astype(np.float32, copy=False)
                    res_for_pressure = res_for_gradient
                    res_for_alpha = res_for_gradient
                else:
                    res_raw = Fm - obs
                    res_for_born = (res_raw * self._w).astype(
                        np.float32,
                        copy=False,
                    )
                    res_for_pressure = res_for_born
                    res_for_alpha = res_for_born

                if self._cache_forward_wf:
                    cache = op._cache
                    if cache is None or cache.WF is None:
                        raise RuntimeError(
                            "Forward cache is not available for Born wavefield caching."
                        )
                    self._last_forward_wf_for_born.append(
                        cache.WF[0].astype(np.float32, copy=True)
                    )

                # Important: cache the objective residual used by Born step.
                # Both gradients use S^* r_SE, while Born data is returned in
                # the reduced data space, so the step residual remains r_SE.
                res_list.append(res_for_born)

                if self._use_joint_alpha_tangent_adjoint_grad():
                    gc_k = self._single_joint_c_grad_from_res(res_for_pressure)

                    ga_k = self._single_alpha_tangent_adjoint_grad(
                        alpha,
                        res_for_alpha,
                    )
                else:
                    # pressure-path joint gradient uses the same forward field
                    # but separate adjoint-source integrations:
                    #   c     -> trapezoid
                    #   alpha -> rect_cumsum
                    gc_k = self._single_joint_c_grad_from_res(res_for_pressure)
                    ga_k = self._single_grad(alpha, res_for_alpha, "alpha")

                gc_sum += gc_k
                ga_sum += ga_k

                print(
                    f"   ➤ group #{k % self.encoding_layout.n_groups + 1}/{self.encoding_layout.n_groups}, "
                    f"encoding #{k // self.encoding_layout.n_groups + 1}/{self.encoding_layout.K} "
                    f"|gc_k|max={np.max(np.abs(gc_k)):.3e}, "
                    f"|ga_k|max={np.max(np.abs(ga_k)):.3e}"
                )

            if res_list:
                res_stack = np.stack(res_list, axis=0).astype(np.float64, copy=False)
                self._last_residuals_for_born = res_stack
            else:
                res_stack = None
                self._last_residuals_for_born = None

            if self._residual_callback is not None:
                if K_eff > 1 and res_stack is not None:
                    self._residual_callback(res_stack)
                elif res_list:
                    self._residual_callback(res_list[0])

            return gc_sum / float(K_eff), ga_sum / float(K_eff)

        if self._streaming:
            self._last_encodings = None
            self._last_scalings = [] if self._use_source_estimation else None
            self._last_residuals_for_born = None
            self._reset_source_estimation_born_cache()

            if self._cache_forward_wf:
                self._last_forward_wf_for_born = []
                self._last_forward_wf_raw_for_born = [] if (self._use_source_estimation and self._full_SE) else None
                self._last_forward_wf_kind = "joint"
                self._last_forward_wf_model = (
                    np.array(c, copy=True),
                    np.array(alpha, copy=True),
                )
                self._last_forward_wf_mode = "streaming"
            else:
                self.clear_last_forward_wf_for_born()

            return self._streaming_joint_grad(c, alpha)

    # ------------------------------------------------------------------ #
    # Born / Jv helpers
    # ------------------------------------------------------------------ #
    def _check_born_supported(self, *, kind: Optional[str] = None) -> None:
        """
        Validate the state needed by Born/Jv.

        With source_estimation=True and full_SE=False, we keep the historical
        fixed-source-scale Born:

            Jv_SE ≈ s(m) * Jv

        With full_SE=True, Born/Jv returns the reduced source-estimation
        perturbation:

            Jv_SE = s(m) * Jv + ds[v] * F(m)

        Forward-wavefield caching is an optimization, not a requirement.
        Every source_p branch can recompute its background wavefield when
        cache_forward_wf=False: once per encoding, once per streaming Tx, or
        once for a non-streaming full forward solve.

        Alpha tangent Born records its own p/v background. It has the same
        source-estimation cache requirements but does not use the pressure-
        wavefield cache.
        """
        if kind is not None and kind not in ("c", "alpha"):
            raise ValueError("kind must be 'c', 'alpha', or None")

        if not self._use_source_estimation:
            return

        if self._last_scalings is None or len(self._last_scalings) == 0:
            raise RuntimeError(
                "Born / Jv with source_estimation=True requires cached "
                "source-estimation scalings. Run gradient first."
            )

        if self._full_SE:
            if self._source_prior_weight > 0.0:
                raise NotImplementedError(
                    "full_SE=True currently supports source_prior_weight/reg=0 only. "
                    "Set reg=0 or use full_SE=False."
                )
            if self._last_pred_for_born is None or self._last_obs_for_born is None:
                raise RuntimeError(
                    "full_SE=True requires cached unscaled prediction/observation "
                    "data. Run gradient first."
                )
            n_scale = len(self._last_scalings)
            n_pred = len(self._last_pred_for_born)
            n_obs = len(self._last_obs_for_born)
            if n_pred != n_scale or n_obs != n_scale:
                raise RuntimeError(
                    "Inconsistent full_SE cache lengths: "
                    f"scalings={n_scale}, predictions={n_pred}, observations={n_obs}. "
                    "Run gradient again before Born / Jv."
                )

        if getattr(self._op, "use_encoding", False):
            if self._last_encodings is None or len(self._last_encodings) == 0:
                raise RuntimeError(
                    "Encoding Born / Jv with source_estimation=True requires "
                    "cached encodings. Run gradient first."
                )

            enc_list = self._select_born_encodings(self._last_encodings)
            n_required = len(enc_list)
            if len(self._last_scalings) < n_required:
                raise RuntimeError(
                    "Encoding Born / Jv cache mismatch: "
                    f"need {n_required} source scalings, got "
                    f"{len(self._last_scalings)}. Run gradient again."
                )

            if self._full_SE and (
                len(self._last_pred_for_born) < n_required
                or len(self._last_obs_for_born) < n_required
            ):
                raise RuntimeError(
                    "Encoding full_SE Born / Jv cache is shorter than the "
                    f"selected encoding ensemble (K={n_required})."
                )


    def _born_rhs_to_kwave_pressure_source(
        self,
        q_rhs_tyx: np.ndarray,
        *,
        source_integral: str = "trapezoid",
    ) -> np.ndarray:
        op = self._op
        q = np.asarray(q_rhs_tyx, dtype=np.float32)

        if q.shape != (op.nt, op.ny, op.nx):
            raise ValueError(
                f"q_rhs_tyx shape mismatch, got {q.shape}, "
                f"expect {(op.nt, op.ny, op.nx)}"
            )

        if source_integral == "trapezoid":
            p_int = (np.cumsum(q, axis=0) - 0.5 * q) * self.dt
        elif source_integral == "rect_cumsum":
            p_int = np.cumsum(q, axis=0) * self.dt
        else:
            raise ValueError(
                "source_integral must be 'trapezoid' or 'rect_cumsum'. "
                f"Got {source_integral!r}."
            )

        p_src = op._apply_inverse_pressure_source_scaling(p_int)

        return p_src.astype(np.float32, copy=False)


    def _build_born_source_single(
        self,
        u_tx: np.ndarray,
        direction: np.ndarray,
        *,
        kind: str,
    ) -> np.ndarray:
        op = self._op

        if kind not in ("c", "alpha"):
            raise ValueError("kind must be 'c' or 'alpha'")

        u_tx = np.asarray(u_tx, dtype=np.float32)
        dm = np.asarray(direction, dtype=np.float32)

        if u_tx.shape != (op.nt, op.ny, op.nx):
            raise ValueError(
                f"u_tx shape mismatch, got {u_tx.shape}, "
                f"expect {(op.nt, op.ny, op.nx)}"
            )
        if dm.shape != (op.ny, op.nx):
            raise ValueError(
                f"direction shape mismatch, got {dm.shape}, "
                f"expect {(op.ny, op.nx)}"
            )

        u_gpu = cp.asarray(u_tx, dtype=cp.float32)
        dm_gpu = cp.asarray(dm, dtype=cp.float32)

        if kind == "c":
            Kc_cpu, _ = self._build_kernel("c")
            if Kc_cpu is None:
                raise RuntimeError("Kc kernel is None for kind='c'")
            Kc_gpu = cp.asarray(Kc_cpu, dtype=cp.float32)

            # u_tt_gpu = self._d2_dt(u_gpu, self.dt)
            u_tt_gpu = self._d2_dt_half_backward(u_gpu, self.dt)
            q_gpu = (dm_gpu[None, :, :] * Kc_gpu[None, :, :] * u_tt_gpu)

            if not self._lossless:
                c_gpu = cp.asarray(op.model_c, dtype=cp.float32)
                y = float(getattr(op.medium, "alpha_power"))

                alpha_phys = db2neper(op.model_a, y)
                alpha_gpu = cp.asarray(alpha_phys, dtype=cp.float32)

                # ------------------------------------------------------------
                # High-order pressure-only operators:
                #   L1 = (-Delta)^(y/2)
                #   L2 = (-Delta)^((y + 1)/2)
                # ------------------------------------------------------------
                L1u_gpu = self._frac_laplacian_space_gpu(
                    u_gpu,
                    op,
                    power=y / 2.0,
                    time_chunk=self._time_chunk,
                )

                L2u_gpu = self._frac_laplacian_space_gpu(
                    u_gpu,
                    op,
                    power=(y + 1.0) / 2.0,
                    time_chunk=self._time_chunk,
                )

                # Use the same empirically verified c-alignment as the c-gradient:
                #   dL1 uses center_dt + halfback
                #   L2 uses halfback
                #   paired with lambda[t] in the adjoint accumulation

                dL1u_dt_gpu = self._d_dt_center_half_backward_gpu(L1u_gpu, self.dt)
                L2u_hb_gpu = self._shift_half_backward_gpu(L2u_gpu)

                kappa1_gpu = (
                    -2.0 * alpha_gpu * (y - 1.0) * (c_gpu ** (y - 2.0))
                ).astype(cp.float32)

                tan_value = float(np.tan(np.pi * y / 2.0))
                if abs(tan_value) < 1e-7:
                    tan_value = 0.0
                tan_factor = cp.asarray(tan_value, dtype=cp.float32)

                alpha_mode = getattr(op.medium, "alpha_mode", None)
                if _is_no_dispersion_mode(alpha_mode):
                    kappa2_gpu = cp.zeros_like(kappa1_gpu, dtype=cp.float32)
                else:
                    kappa2_gpu = (
                        2.0 * alpha_gpu * y * (c_gpu ** (y - 1.0)) * tan_factor
                    ).astype(cp.float32)

                q_gpu += dm_gpu[None, :, :] * (
                    kappa1_gpu[None, :, :] * dL1u_dt_gpu
                    + kappa2_gpu[None, :, :] * L2u_hb_gpu
                )

                del c_gpu, alpha_gpu, L1u_gpu, L2u_gpu, dL1u_dt_gpu, L2u_hb_gpu
                del kappa1_gpu, kappa2_gpu, tan_factor

            del Kc_gpu, u_tt_gpu

        else:
            _, K1_cpu = self._build_kernel("alpha")
            if K1_cpu is None:
                raise RuntimeError("K1 kernel is None for kind='alpha'")
            K1_gpu = cp.asarray(K1_cpu, dtype=cp.float32)

            y = float(getattr(op.medium, "alpha_power"))
            c_gpu = cp.asarray(op.model_c, dtype=cp.float32)

            # ------------------------------------------------------------
            # High-order pressure-only operators:
            #   L1 = (-Delta)^(y/2)
            #   L2 = (-Delta)^((y + 1)/2)
            # ------------------------------------------------------------
            L1u_gpu = self._frac_laplacian_space_gpu(
                u_gpu,
                op,
                power=y / 2.0,
                time_chunk=self._time_chunk,
            )

            L2u_gpu = self._frac_laplacian_space_gpu(
                u_gpu,
                op,
                power=(y + 1.0) / 2.0,
                time_chunk=self._time_chunk,
            )

            dL1u_dt_gpu = self._d_dt_backward_prev_gpu(L1u_gpu, self.dt)

            tan_value = float(np.tan(np.pi * y / 2.0))
            if abs(tan_value) < 1e-7:
                tan_value = 0.0
            tan_factor = cp.asarray(tan_value, dtype=cp.float32)

            alpha_mode = getattr(op.medium, "alpha_mode", None)
            if _is_no_dispersion_mode(alpha_mode):
                K2_gpu = cp.zeros_like(K1_gpu, dtype=cp.float32)
            else:
                K2_gpu = (K1_gpu * c_gpu * tan_factor).astype(cp.float32)

            # Keep the same empirically verified pressure-form alignment
            # as the alpha gradient:
            #   K1 uses backward_dt_prev(L1u)
            #   K2 uses shift_prev(L2u)
            L2u_prev_gpu = self._shift_prev_gpu(L2u_gpu)

            q_gpu = dm_gpu[None, :, :] * (
                -K1_gpu[None, :, :] * dL1u_dt_gpu
                + K2_gpu[None, :, :] * L2u_prev_gpu
            )

            del K1_gpu, c_gpu, L1u_gpu, L2u_gpu, dL1u_dt_gpu
            del L2u_prev_gpu, K2_gpu, tan_factor

        q_tx = cp.asnumpy(q_gpu).astype(np.float32, copy=False)

        del u_gpu, dm_gpu, q_gpu
        cp.cuda.runtime.deviceSynchronize()
        self._free_gpu_cache()

        return q_tx

    def build_born_sources(
        self,
        m: np.ndarray,
        direction: np.ndarray,
        *,
        kind: str,
    ) -> np.ndarray:
        self._check_born_supported(kind=kind)

        op = self._op
        direction = np.asarray(direction, dtype=np.float32)

        if direction.shape != (op.ny, op.nx):
            raise ValueError(
                f"direction shape mismatch, got {direction.shape}, "
                f"expect {(op.ny, op.nx)}"
            )

        op._update_medium_from_model(m, kind=kind)

        if getattr(op, "use_encoding", False):
            old_w = None if op.enc_weights is None else op.enc_weights.copy()
            old_d = None if op.enc_delays is None else op.enc_delays.copy()
            old_full = op.record_full_wf

            if self._last_encodings:
                enc_list = [
                    (w.copy(), d.copy()) for (w, d) in self._last_encodings
                ]
            else:
                if old_w is None or old_d is None:
                    raise RuntimeError(
                        "No encoding is available. Run gradient/value once or "
                        "set op.enc_weights/op.enc_delays before building Born sources."
                    )
                enc_list = [(old_w.copy(), old_d.copy())]

            enc_list = self._select_born_encodings(enc_list)
            wf_cache = (
                self._last_forward_wf_raw_for_born
                if (self._use_source_estimation and self._full_SE)
                else self._last_forward_wf_for_born
            )
            reuse_wf = (
                self._can_reuse_born_forward_wf(
                    m,
                    kind=kind,
                    mode="encoding",
                )
                and wf_cache is not None
                and len(wf_cache) >= len(enc_list)
            )

            q_list = []
            try:
                op.record_full_wf = True
                for k, (w_enc, d_enc) in enumerate(enc_list):
                    op.enc_weights = w_enc.copy()
                    op.enc_delays = d_enc.copy()
                    if op.obs_data_full is not None:
                        op.renew_encoded_obs()

                    if reuse_wf:
                        u_enc = wf_cache[k]
                    else:
                        op.forward(m, kind=kind)
                        forward_fields = op.get_forward_fields()
                        if forward_fields.shape[0] != 1:
                            raise RuntimeError(
                                "Encoded forward wavefield must have one encoded "
                                f"source axis, got {forward_fields.shape}."
                            )
                        u_enc = forward_fields[0].astype(
                            np.float32,
                            copy=False,
                        )

                    q_rhs = self._build_born_source_single(
                        u_enc,
                        direction,
                        kind=kind,
                    )
                    q_src = self._born_rhs_to_kwave_pressure_source(
                        q_rhs,
                        source_integral=self._born_source_integral_for_kind(kind),
                    )
                    q_list.append(q_src.astype(np.float32, copy=False))

                    del q_rhs
                    if not reuse_wf:
                        del forward_fields, u_enc
                    cp.cuda.runtime.deviceSynchronize()
                    self._free_gpu_cache()
            finally:
                op.record_full_wf = old_full
                op.enc_weights = old_w
                op.enc_delays = old_d
                if old_w is not None and op.obs_data_full is not None:
                    op.renew_encoded_obs()

            return np.stack(q_list, axis=0).astype(np.float32, copy=False)

        if self._streaming:
            q_list = []

            if self._can_reuse_born_forward_wf(m, kind=kind, mode="streaming"):
                for u_tx in self._last_forward_wf_for_born:
                    q_tx_rhs = self._build_born_source_single(
                        u_tx,
                        direction,
                        kind=kind,
                    )
                    q_tx_src = self._born_rhs_to_kwave_pressure_source(
                        q_tx_rhs,
                        source_integral=self._born_source_integral_for_kind(kind),
                    )
                    q_list.append(q_tx_src)
                    del q_tx_rhs
                return np.stack(q_list, axis=0).astype(np.float32, copy=False)

            for tx in range(op.n_tx):
                rx_mask_tx = self._rx_mask_for_tx_current(tx)
                u_tx, _ = op._forward_shot(
                    tx_idx=tx,
                    rx_mask_tx=rx_mask_tx,
                    full_wf=True,
                )
                q_tx_rhs = self._build_born_source_single(
                    u_tx,
                    direction,
                    kind=kind,
                )
                q_tx_src = self._born_rhs_to_kwave_pressure_source(
                        q_tx_rhs,
                        source_integral=self._born_source_integral_for_kind(kind),
                    )
                q_list.append(q_tx_src)
                del q_tx_rhs, u_tx

            return np.stack(q_list, axis=0).astype(np.float32, copy=False)

        op.ensure_forward_cache(full_wf=True)
        WF = op.get_forward_fields().astype(np.float32)

        q_list = []
        for tx in range(WF.shape[0]):
            q_tx_rhs = self._build_born_source_single(
                WF[tx],
                direction,
                kind=kind,
            )
            q_tx_src = self._born_rhs_to_kwave_pressure_source(
                        q_tx_rhs,
                        source_integral=self._born_source_integral_for_kind(kind),
                    )
            q_list.append(q_tx_src)
            del q_tx_rhs

        return np.stack(q_list, axis=0).astype(np.float32, copy=False)

    def directional_data_perturbation(
        self,
        m: np.ndarray,
        direction: np.ndarray,
        *,
        kind: str,
        src_tol: float = 0.0,
        average_over_last_encodings: bool = True,
        return_sources: bool = False,
        return_per_encoding: bool = False,
    ):
        self._check_born_supported(kind=kind)

        op = self._op
        direction = np.asarray(direction, dtype=np.float32)

        if kind not in ("c", "alpha"):
            raise ValueError("kind must be 'c' or 'alpha'")
        if direction.shape != (op.ny, op.nx):
            raise ValueError(
                f"direction shape mismatch, got {direction.shape}, "
                f"expect {(op.ny, op.nx)}"
            )

        op._update_medium_from_model(m, kind=kind)

        # ------------------------------------------------------------
        # Accurate tangent-linear alpha Born backend.
        #
        # This branch replaces only alpha Jv. It does not affect:
        #   - c Born
        #   - normal value/gradient
        #   - old source.p backend when alpha_born_backend='source_p'
        #
        # Non-encoding:
        #   records p+staggered v one Tx at a time, so it is streaming-like.
        #
        # Encoding:
        #   records p+staggered v for each encoded super-source, then averages
        #   over the same encoding list used by value/gradient.
        # ------------------------------------------------------------
        if kind == "alpha" and self._alpha_born_backend == "tangent":
            if return_sources:
                raise NotImplementedError(
                    "return_sources=True is not supported for "
                    "alpha_born_backend='tangent', because this backend does "
                    "not construct k-Wave pressure source fields."
                )

            if getattr(op, "use_encoding", False):
                if average_over_last_encodings and self._last_encodings:
                    enc_list = [
                        (w.copy(), d.copy()) for (w, d) in self._last_encodings
                    ]
                else:
                    if op.enc_weights is None or op.enc_delays is None:
                        raise RuntimeError(
                            "No encoding available. Run gradient/value once or set "
                            "op.enc_weights/op.enc_delays before calling "
                            "directional_data_perturbation()."
                        )

                    enc_list = [(op.enc_weights.copy(), op.enc_delays.copy())]

                enc_list = self._select_born_encodings(enc_list)

                # If source estimation is enabled, always get per-encoding
                # Jd first so each encoding can be scaled by its own s_k(f).
                delta = alpha_born_tangent_data_encoded(
                    op,
                    direction,
                    enc_list=enc_list,
                    rho_ac_mode=self._alpha_born_rho_ac_mode,
                    use_cupy=True,
                    require_staggered_velocity=True,
                    return_per_encoding=(return_per_encoding or self._use_source_estimation),
                )

                if self._use_source_estimation:
                    if self._last_scalings is None:
                        raise RuntimeError(
                            "alpha tangent Born with source_estimation=True requires "
                            "cached source scalings. Run gradient first."
                        )

                    delta_stack = np.asarray(delta, dtype=np.float64)

                    if delta_stack.ndim != 4:
                        raise RuntimeError(
                            "alpha_born_tangent_data_encoded must return shape "
                            f"(K, 1, n_rx, nt) when source_estimation=True, got {delta_stack.shape}"
                        )

                    scaling_list = self._last_scalings
                    if self._born_K is not None:
                        scaling_list = scaling_list[: len(enc_list)]

                    if len(scaling_list) != delta_stack.shape[0]:
                        raise RuntimeError(
                            "Scaling/Born K mismatch: "
                            f"len(scaling_list)={len(scaling_list)}, "
                            f"delta K={delta_stack.shape[0]}"
                        )

                    scaled_list = []
                    for kk in range(delta_stack.shape[0]):
                        if self._full_SE:
                            delta_k = self._apply_source_estimation_cache_to_delta(
                                delta_stack[kk, 0],
                                kk,
                            )
                        else:
                            delta_k = self._apply_source_scaling_to_data(
                                delta_stack[kk, 0],
                                scaling_list[kk],
                                adjoint=False,
                            )
                        scaled_list.append(delta_k[None, None, :, :])

                    delta_stack = np.concatenate(
                        scaled_list,
                        axis=0,
                    ).astype(np.float64, copy=False)

                    if return_per_encoding:
                        return delta_stack

                    return np.mean(delta_stack, axis=0).astype(np.float64, copy=False)

                return delta.astype(np.float64, copy=False)

            delta = alpha_born_tangent_data(
                op,
                direction,
                rho_ac_mode=self._alpha_born_rho_ac_mode,
                use_cupy=True,
                require_staggered_velocity=True,
            )

            if self._use_source_estimation:
                if self._last_scalings is None:
                    raise RuntimeError(
                        "alpha tangent Born with source_estimation=True requires "
                        "cached source scalings. Run gradient first."
                    )

                if len(self._last_scalings) == delta.shape[0]:
                    scaling_arr = np.stack(self._last_scalings, axis=0)
                elif len(self._last_scalings) == 1:
                    scaling_arr = self._last_scalings[0]
                else:
                    raise RuntimeError(
                        "Scaling/Born shot mismatch: "
                        f"len(_last_scalings)={len(self._last_scalings)}, "
                        f"delta shots={delta.shape[0]}"
                    )

                if self._full_SE:
                    if len(self._last_scalings) == delta.shape[0]:
                        delta_list = []
                        for tx in range(delta.shape[0]):
                            delta_tx = self._apply_source_estimation_cache_to_delta(
                                delta[tx],
                                tx,
                            )
                            delta_list.append(delta_tx[None, :, :])
                        delta = np.concatenate(delta_list, axis=0)
                    elif len(self._last_scalings) == 1:
                        delta = self._apply_source_estimation_cache_to_delta(
                            delta,
                            0,
                        )
                    else:
                        raise RuntimeError(
                            "full_SE scaling/Born shot mismatch: "
                            f"len(_last_scalings)={len(self._last_scalings)}, "
                            f"delta shots={delta.shape[0]}"
                        )
                else:
                    delta = self._apply_source_scaling_to_data(
                        delta,
                        scaling_arr,
                        adjoint=False,
                    )

            return delta.astype(np.float64, copy=False)


        if getattr(op, "use_encoding", False):
            old_w = None if op.enc_weights is None else op.enc_weights.copy()
            old_d = None if op.enc_delays is None else op.enc_delays.copy()

            if average_over_last_encodings and self._last_encodings:
                enc_list = [
                    (w.copy(), d.copy()) for (w, d) in self._last_encodings
                ]
            else:
                if op.enc_weights is None or op.enc_delays is None:
                    raise RuntimeError(
                        "No encoding available. Run gradient/value once or set "
                        "enc_weights/enc_delays before calling directional_data_perturbation()."
                    )
                enc_list = [(op.enc_weights.copy(), op.enc_delays.copy())]

            enc_list = self._select_born_encodings(enc_list)

            wf_cache = (
                self._last_forward_wf_raw_for_born
                if (self._use_source_estimation and self._full_SE)
                else self._last_forward_wf_for_born
            )

            reuse_wf = (
                average_over_last_encodings
                and self._can_reuse_born_forward_wf(m, kind=kind, mode="encoding")
                and self._last_encodings is not None
                and wf_cache is not None
                and len(wf_cache) >= len(enc_list)
            )

            delta_list = []
            source_list = [] if return_sources else None

            K_eff = len(enc_list)

            t_born_all0 = time.time()
            t_forward_total = 0.0
            t_source_total = 0.0
            t_linearized_total = 0.0
            t_misc_total = 0.0

            print(
                f"[TD-Born] K-loop averaging start  "
                f"(K={K_eff}, kind={kind}, reuse_wf={reuse_wf})"
            )

            old_full = op.record_full_wf
            try:
                op.record_full_wf = True

                for k, (w_enc, d_enc) in enumerate(enc_list):
                    t_k0 = time.time()

                    op.enc_weights = w_enc.copy()
                    op.enc_delays = d_enc.copy()
                    if op.obs_data_full is not None:
                        op.renew_encoded_obs()

                    # ---------- forward wavefield ----------
                    t_fwd0 = time.time()

                    if reuse_wf:
                        WF0 = wf_cache[k]
                    else:
                        op.forward(m, kind=kind)
                        forward_fields = op.get_forward_fields()
                        if forward_fields.shape[0] != 1:
                            raise RuntimeError(
                                "Encoded forward wavefield must have one encoded "
                                f"source axis, got {forward_fields.shape}."
                            )
                        WF0 = forward_fields[0].astype(np.float32, copy=False)

                    t_fwd1 = time.time()
                    t_forward_total += (t_fwd1 - t_fwd0)

                    # ---------- build source.p ----------
                    t_src0 = time.time()

                    q0_rhs = self._build_born_source_single(
                        WF0,
                        direction,
                        kind=kind,
                    )
                    q0_src = self._born_rhs_to_kwave_pressure_source(
                        q0_rhs,
                        source_integral=self._born_source_integral_for_kind(kind),
                    )
                    source_fields = q0_src[None, ...]

                    t_src1 = time.time()
                    t_source_total += (t_src1 - t_src0)

                    # ---------- k-Wave linearized forward ----------
                    t_lin0 = time.time()

                    _, delta_d_k = op.linearized_forward(
                        source_fields,
                        full_wf=False,
                        src_tol=src_tol,
                    )

                    delta_d_k = np.asarray(delta_d_k)
                    expected_shape = (1, op.n_rx_full, op.nt)
                    if delta_d_k.shape != expected_shape:
                        raise RuntimeError(
                            "Encoded Born data shape mismatch: "
                            f"got {delta_d_k.shape}, expected {expected_shape}."
                        )

                    t_lin1 = time.time()
                    t_linearized_total += (t_lin1 - t_lin0)

                    if self._use_source_estimation:
                        if self._full_SE:
                            delta_d_k = self._apply_source_estimation_cache_to_delta(
                                delta_d_k,
                                k,
                            )
                        else:
                            delta_d_k = self._apply_source_scaling_to_data(
                                delta_d_k,
                                self._last_scalings[k],
                                adjoint=False,
                            )

                    delta_list.append(delta_d_k.astype(np.float64, copy=False))

                    if return_sources:
                        source_list.append(q0_src.astype(np.float32, copy=True))

                    t_misc0 = time.time()

                    del q0_rhs, q0_src, source_fields, delta_d_k
                    if not reuse_wf:
                        del forward_fields, WF0

                    cp.cuda.runtime.deviceSynchronize()

                    t_misc1 = time.time()
                    t_misc_total += (t_misc1 - t_misc0)

                    t_k1 = time.time()

                    print(
                        f"[TD-Born]  ➤ encoding #{k + 1}/{K_eff} "
                        f"kind={kind}, "
                        f"forward={t_fwd1 - t_fwd0:.2f}s, "
                        f"source={t_src1 - t_src0:.2f}s, "
                        f"linearized={t_lin1 - t_lin0:.2f}s, "
                        f"total={t_k1 - t_k0:.2f}s"
                    )

            finally:
                op.record_full_wf = old_full
                op.enc_weights = old_w
                op.enc_delays = old_d
                if getattr(op, "use_encoding", False) and old_w is not None and op.obs_data_full is not None:
                    op.renew_encoded_obs()

            t_born_all1 = time.time()

            print(
                f"[TD-Born] K-loop done | "
                f"kind={kind}, K={K_eff}, reuse_wf={reuse_wf}, "
                f"total={t_born_all1 - t_born_all0:.2f}s, "
                f"mean/K={(t_born_all1 - t_born_all0) / max(K_eff, 1):.2f}s, "
                f"forward={t_forward_total:.2f}s, "
                f"source={t_source_total:.2f}s, "
                f"linearized={t_linearized_total:.2f}s, "
                f"misc={t_misc_total:.2f}s"
            )

            delta_stack = np.stack(delta_list, axis=0).astype(np.float64, copy=False)

            cp.cuda.runtime.deviceSynchronize()
            self._free_gpu_cache()

            if return_per_encoding:
                if return_sources:
                    source_arr = np.stack(source_list, axis=0).astype(
                        np.float32,
                        copy=False,
                    )
                    return delta_stack, source_arr
                return delta_stack

            delta_d = np.mean(delta_stack, axis=0).astype(np.float64, copy=False)

            if return_sources:
                source_arr = np.stack(source_list, axis=0).astype(
                    np.float32,
                    copy=False,
                )
                return delta_d, source_arr
            return delta_d

        if self._streaming:
            q_list = [] if return_sources else None
            dd_list = []

            wf_cache = (
                self._last_forward_wf_raw_for_born
                if (self._use_source_estimation and self._full_SE)
                else self._last_forward_wf_for_born
            )

            reuse_wf = (
                self._can_reuse_born_forward_wf(
                    m,
                    kind=kind,
                    mode="streaming",
                )
                and wf_cache is not None
            )

            print(f"[TD-Born] streaming non-encoding, Tx={op.n_tx}, kind={kind}")

            for tx in range(op.n_tx):
                t0 = time.time()

                rx_mask_tx = self._rx_mask_for_tx_current(tx)

                if reuse_wf:
                    u_tx = wf_cache[tx]
                    t1 = t0
                else:
                    u_tx, _ = op._forward_shot(
                        tx_idx=tx,
                        rx_mask_tx=rx_mask_tx,
                        full_wf=True,
                    )
                    t1 = time.time()

                    print(
                        f"[TD-Born] Forward shot #{tx + 1}/{op.n_tx} done in {t1 - t0:.2f}s"
                    )

                q_tx_rhs = self._build_born_source_single(
                    u_tx,
                    direction,
                    kind=kind,
                )
                q_tx_src = self._born_rhs_to_kwave_pressure_source(
                    q_tx_rhs,
                    source_integral=self._born_source_integral_for_kind(kind),
                )

                _, delta_d_tx = op.linearized_forward_shot(
                    q_tx_src,
                    tx_idx=tx,
                    full_wf=False,
                    src_tol=src_tol,
                )

                t2 = time.time()

                print(
                    f"[TD-Born] Linearized shot #{tx + 1}/{op.n_tx} done in {t2 - t1:.2f}s"
                )

                if return_sources:
                    q_list.append(q_tx_src.astype(np.float32, copy=True))

                if self._use_source_estimation:
                    if self._full_SE:
                        delta_d_tx = self._apply_source_estimation_cache_to_delta(
                            delta_d_tx,
                            tx,
                        )
                    else:
                        delta_d_tx = self._apply_source_scaling_to_data(
                            delta_d_tx,
                            self._last_scalings[tx],
                            adjoint=False,
                        )

                dd_list.append(delta_d_tx.astype(np.float64, copy=False))

                t3 = time.time()

                print(
                    f"[TD-Born]  ➤ processed shot #{tx + 1}/{op.n_tx} in {t3 - t0:.2f}s"
                )

                del q_tx_rhs, q_tx_src, delta_d_tx
                if not reuse_wf:
                    del u_tx
                cp.cuda.runtime.deviceSynchronize()
                self._free_gpu_cache()

            delta_d = np.concatenate(dd_list, axis=0)

            if return_sources:
                source_arr = np.stack(q_list, axis=0)
                return delta_d, source_arr
            return delta_d

        op.ensure_forward_cache(full_wf=True)
        WF = op.get_forward_fields().astype(np.float32, copy=False)

        q_list = [] if return_sources else None
        dd_list = []

        for tx in range(WF.shape[0]):
            q_tx_rhs = self._build_born_source_single(
                WF[tx],
                direction,
                kind=kind,
            )
            q_tx_src = self._born_rhs_to_kwave_pressure_source(
                        q_tx_rhs,
                        source_integral=self._born_source_integral_for_kind(kind),
                    )

            source_fields = q_tx_src[None, ...]
            _, delta_d_tx = op.linearized_forward(
                source_fields,
                full_wf=False,
                src_tol=src_tol,
            )

            if self._use_source_estimation:
                if self._full_SE:
                    delta_d_tx = self._apply_source_estimation_cache_to_delta(
                        delta_d_tx,
                        tx,
                    )
                else:
                    delta_d_tx = self._apply_source_scaling_to_data(
                        delta_d_tx,
                        self._last_scalings[tx],
                        adjoint=False,
                    )

            if return_sources:
                q_list.append(q_tx_src.astype(np.float32, copy=True))

            dd_list.append(delta_d_tx.astype(np.float64, copy=False))

            del q_tx_rhs, q_tx_src, source_fields, delta_d_tx
            cp.cuda.runtime.deviceSynchronize()
            self._free_gpu_cache()

        delta_d = np.concatenate(dd_list, axis=0)

        if return_sources:
            source_fields = np.stack(q_list, axis=0).astype(np.float32, copy=False)
            return delta_d, source_fields
        return delta_d

    # ------------------------------------------------------------------ #
    # Joint Born 2x2 step system
    # ------------------------------------------------------------------ #
    def build_joint_born_step_system(
            self,
            c: np.ndarray,
            alpha: np.ndarray,
            d_c: np.ndarray,
            d_alpha: np.ndarray,
            *,
            src_tol: float = 0.0,
            average_over_last_encodings: bool = True,
            damping: float = 0.0,
            verbose: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build the 2x2 joint Born step system using separate Jc and Ja calls.

        Current convention:

            A_ij = mean_k <J_i d_i, J_j d_j>_dt
            b_i  = mean_k <r, J_i d_i>_dt

        Then:

            step = solve(A, b)

        Important:
        - c Born stays on the original source.p / k-Wave linearized_forward path.
        - alpha Born goes through directional_data_perturbation(..., kind='alpha'),
          which uses alpha_born_backend='tangent' if enabled.
        """
        self._check_born_supported()

        op = self._op

        c = np.asarray(c)
        alpha = np.asarray(alpha)
        d_c = np.asarray(d_c, dtype=np.float32)
        d_alpha = np.asarray(d_alpha, dtype=np.float32)

        if c.shape != (op.ny, op.nx):
            raise ValueError(f"c shape mismatch, got {c.shape}, expect {(op.ny, op.nx)}")
        if alpha.shape != (op.ny, op.nx):
            raise ValueError(f"alpha shape mismatch, got {alpha.shape}, expect {(op.ny, op.nx)}")
        if d_c.shape != (op.ny, op.nx):
            raise ValueError(f"d_c shape mismatch, got {d_c.shape}, expect {(op.ny, op.nx)}")
        if d_alpha.shape != (op.ny, op.nx):
            raise ValueError(f"d_alpha shape mismatch, got {d_alpha.shape}, expect {(op.ny, op.nx)}")

        op._update_medium_from_model(c, kind="c")
        op._update_medium_from_model(alpha, kind="alpha")

        if not getattr(op, "use_encoding", False):
            if not self._streaming:
                raise NotImplementedError(
                    "build_joint_born_step_system() currently supports non-encoding "
                    "only when streaming=True."
                )

            res_all = self._last_residuals_for_born
            if res_all is None:
                raise RuntimeError(
                    "No cached residuals for streaming joint Born system. "
                    "Run evaluate_joint(c, alpha) immediately before this call."
                )

            res_all = np.asarray(res_all, dtype=np.float64)

            if res_all.ndim != 3:
                raise ValueError(
                    f"_last_residuals_for_born must have shape "
                    f"(n_tx, n_rx, nt) in streaming mode, got {res_all.shape}"
                )

            if res_all.shape[0] != op.n_tx:
                raise ValueError(
                    f"Streaming residual Tx mismatch: residual Tx={res_all.shape[0]}, "
                    f"op.n_tx={op.n_tx}"
                )

            # ------------------------------------------------------------
            # Streaming / non-encoding joint Born system.
            #
            # Reuse directional_data_perturbation() so that source-estimation
            # handling remains centralized:
            #   full_SE=False -> fixed source scale s Jv
            #   full_SE=True  -> full reduced J_SE v = s Jv + ds[v]F
            #
            # Residuals cached by _streaming_joint_grad() are already in
            # element order and include the objective weight self._w.
            # ------------------------------------------------------------
            Jc_all = self.directional_data_perturbation(
                c,
                d_c,
                kind="c",
                src_tol=src_tol,
                average_over_last_encodings=False,
                return_sources=False,
                return_per_encoding=False,
            )

            Ja_all = self.directional_data_perturbation(
                alpha,
                d_alpha,
                kind="alpha",
                src_tol=src_tol,
                average_over_last_encodings=False,
                return_sources=False,
                return_per_encoding=False,
            )

            Jc_all = np.asarray(Jc_all, dtype=np.float64)
            Ja_all = np.asarray(Ja_all, dtype=np.float64)

            if Jc_all.ndim != 3:
                raise RuntimeError(
                    f"Jc_all should have shape (n_tx, n_rx, nt) in streaming mode, "
                    f"got {Jc_all.shape}"
                )

            if Ja_all.ndim != 3:
                raise RuntimeError(
                    f"Ja_all should have shape (n_tx, n_rx, nt) in streaming mode, "
                    f"got {Ja_all.shape}"
                )

            if Jc_all.shape != res_all.shape:
                raise RuntimeError(
                    f"Jc_all/res_all shape mismatch: "
                    f"Jc={Jc_all.shape}, res={res_all.shape}"
                )

            if Ja_all.shape != res_all.shape:
                raise RuntimeError(
                    f"Ja_all/res_all shape mismatch: "
                    f"Ja={Ja_all.shape}, res={res_all.shape}"
                )

            A = np.zeros((2, 2), dtype=np.float64)
            b = np.zeros(2, dtype=np.float64)

            for tx in range(op.n_tx):
                r_tx = res_all[tx]
                jc_tx = Jc_all[tx]
                ja_tx = Ja_all[tx]

                A[0, 0] += np.sum(jc_tx * jc_tx) * self.dt
                A[0, 1] += np.sum(jc_tx * ja_tx) * self.dt
                A[1, 1] += np.sum(ja_tx * ja_tx) * self.dt

                b[0] += -np.sum(r_tx * jc_tx) * self.dt
                b[1] += -np.sum(r_tx * ja_tx) * self.dt

                if verbose:
                    print(
                        f"[Joint Born system] streaming shot #{tx + 1}/{op.n_tx} | "
                        f"|Jc|max={np.max(np.abs(jc_tx)):.3e}, "
                        f"|Ja|max={np.max(np.abs(ja_tx)):.3e}, "
                        f"|r|max={np.max(np.abs(r_tx)):.3e}"
                    )

            A[1, 0] = A[0, 1]

            if damping > 0.0:
                A = A + float(damping) * np.eye(2, dtype=np.float64)

            if verbose:
                print("[Joint Born system] A =")
                print(A)
                print("[Joint Born system] b =", b)

            return A, b

        if average_over_last_encodings and self._last_encodings:
            enc_list = [(w.copy(), d.copy()) for (w, d) in self._last_encodings]
        else:
            if op.enc_weights is None or op.enc_delays is None:
                raise RuntimeError(
                    "No encoding available. Run evaluate_joint(c, alpha) once before "
                    "calling build_joint_born_step_system()."
                )
            enc_list = [(op.enc_weights.copy(), op.enc_delays.copy())]

        enc_list = self._select_born_encodings(enc_list)
        K_eff = len(enc_list)

        res_stack = self._last_residuals_for_born
        if res_stack is None:
            raise RuntimeError(
                "No cached residuals for joint Born system. "
                "Run evaluate_joint(c, alpha) immediately before this call."
            )

        res_stack = np.asarray(res_stack, dtype=np.float64)

        if res_stack.ndim != 4:
            raise ValueError(
                f"_last_residuals_for_born must have shape (K, 1, n_rx, nt), got {res_stack.shape}"
            )

        if res_stack.shape[0] < K_eff:
            raise ValueError(
                f"Residual cache K mismatch: residual K={res_stack.shape[0]}, encoding K={K_eff}"
            )
        if res_stack.shape[0] != K_eff:
            res_stack = res_stack[:K_eff].astype(np.float64, copy=False)

        # ------------------------------------------------------------
        # Important:
        # We do not manually build q_c + q_alpha anymore.
        # Instead:
        #   Jc = old c directional_data_perturbation()
        #   Ja = new alpha directional_data_perturbation()
        # ------------------------------------------------------------
        Jc_stack = self.directional_data_perturbation(
            c,
            d_c,
            kind="c",
            src_tol=src_tol,
            average_over_last_encodings=average_over_last_encodings,
            return_sources=False,
            return_per_encoding=True,
        )

        Ja_stack = self.directional_data_perturbation(
            alpha,
            d_alpha,
            kind="alpha",
            src_tol=src_tol,
            average_over_last_encodings=average_over_last_encodings,
            return_sources=False,
            return_per_encoding=True,
        )

        Jc_stack = np.asarray(Jc_stack, dtype=np.float64)
        Ja_stack = np.asarray(Ja_stack, dtype=np.float64)

        if Jc_stack.ndim != 4:
            raise RuntimeError(
                f"Jc_stack should have shape (K, 1, n_rx, nt), got {Jc_stack.shape}"
            )

        if Ja_stack.ndim != 4:
            raise RuntimeError(
                f"Ja_stack should have shape (K, 1, n_rx, nt), got {Ja_stack.shape}"
            )

        if Jc_stack.shape != res_stack.shape:
            raise RuntimeError(
                f"Jc_stack/res_stack shape mismatch: Jc={Jc_stack.shape}, res={res_stack.shape}"
            )

        if Ja_stack.shape != res_stack.shape:
            raise RuntimeError(
                f"Ja_stack/res_stack shape mismatch: Ja={Ja_stack.shape}, res={res_stack.shape}"
            )

        A_sum = np.zeros((2, 2), dtype=np.float64)
        b_sum = np.zeros(2, dtype=np.float64)

        for k in range(K_eff):
            r_k = res_stack[k]
            jc_k = Jc_stack[k]
            ja_k = Ja_stack[k]

            A_sum[0, 0] += np.sum(jc_k * jc_k) * self.dt
            A_sum[0, 1] += np.sum(jc_k * ja_k) * self.dt
            A_sum[1, 1] += np.sum(ja_k * ja_k) * self.dt

            b_sum[0] += -np.sum(r_k * jc_k) * self.dt
            b_sum[1] += -np.sum(r_k * ja_k) * self.dt

            if verbose:
                print(
                    f"[Joint Born system] encoding #{k + 1}/{K_eff} | "
                    f"|Jc|max={np.max(np.abs(jc_k)):.3e}, "
                    f"|Ja|max={np.max(np.abs(ja_k)):.3e}, "
                    f"|r|max={np.max(np.abs(r_k)):.3e}"
                )

        A = A_sum / float(K_eff)
        b = b_sum / float(K_eff)

        A[1, 0] = A[0, 1]

        if damping > 0.0:
            A = A + float(damping) * np.eye(2, dtype=np.float64)

        if verbose:
            print("[Joint Born system] A =")
            print(A)
            print("[Joint Born system] b =", b)

        return A, b
