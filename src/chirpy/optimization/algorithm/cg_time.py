from __future__ import annotations
from typing import Optional, Dict, List, Tuple, Any
import numpy as np

from chirpy.data.image_data import ImageData
from chirpy.optimization.function.least_squares import NonlinearLS
from chirpy.optimization.algorithm.base import Optimizer
from chirpy.optimization.algorithm._box_projection import (
    project_box_gradient, project_box_direction, clip_model_inplace, pr_fr_beta, direction_gradient,
    alpha_bounds,
    VEL_MIN as _VEL_MIN, VEL_MAX as _VEL_MAX,
    ALPHA_MIN as _ALPHA_FLOOR, ALPHA_MAX as _ALPHA_CEIL,
)
from chirpy.optimization.algorithm._cg_acceptance import (
    accept_step, trial_value, set_cached_misfit, prepare_gradient, take_prepared_gradient,
)
from chirpy.utils.visualizer_multi_mode import Visualizer
from chirpy.utils.progress import Progress, ProgressConfig
from kwave.utils.conversion import db2neper

# ---------------- Constants ---------------- #
_ALPHA_FALLBACK = 10.0


class CG_Time(Optimizer):
    """
    Non-linear conjugate gradient optimizer with Polak–Ribière direction.

    This optimizer supports two parameter kinds:
    - 'c'     : sound speed (velocity), clipped to [_VEL_MIN, _VEL_MAX]
    - 'alpha' : attenuation, clipped to [_ALPHA_FLOOR, _ALPHA_CEIL]

    Step modes
    ----------
    ``step_mode="auto"`` (default) uses Born steps when the gradient provides
    directional data perturbations, and Armijo backtracking for legacy gradients.
    Explicit ``step_mode="born"`` requires that capability.

    ``step_mode="born"`` uses the continuous-time least-squares Born step

        Phi(m) = 0.5 * sum_t ||r(t)||^2 * dt,

    the Born / tangent-linear closed-form step is

        alpha = - <g, d> / ( ||J d||^2 * dt )

    where
        g   : current gradient in model space, already including time integration
        d   : current CG search direction
        Jd  : directional data perturbation
        dt  : time step

    For source encoding with K realizations, the data denominator is

        mean_k ||J_k d||^2 * dt

    not

        || mean_k J_k d ||^2 * dt.

    ``step_mode="fixed"`` skips ``Jd`` and chooses the step directly from the
    requested physical update:

        alpha = delta / max(|d|)

    Before acceptance retries, every non-zero direction has
    ``max(|alpha * d|) == delta``.

    Notes
    -----
    - Explicit Born/fixed modes use the existing non-increase check.
      Legacy/explicit Armijo mode uses sufficient decrease with c1/shrink/max_ls.
      Explicit Born/fixed unencoded updates check objective increase, including
      the final step: two halvings for CG, six for steepest descent. Encoded
      Born/fixed updates skip candidate objectives unless check_encoded_step=True.
      Rejection of deterministic steepest descent stops with stalled=True.
    - ``born`` mode requires the gradient evaluator attached to ``fun`` to
      implement ``directional_data_perturbation(...)``.
      For non-encoded data, a backend exposing ``sampled_born_data(...)`` and
      ``born_scale > 1`` supplies sampled curvature automatically. The backend
      selects the transmitters; the numerator still uses the full gradient.
    - In ``born`` mode, ``delta`` is a safety cap.
    - In ``fixed`` mode, ``delta`` is the requested per-iteration maximum
      physical model update.
    - Boundary-outward gradient entries are projected out before beta and
      the step calculation. CG history is projected onto the current feasible
      directions too. Recorded ``grad`` is the projected gradient.
    - An optional ``fun.gradient_preconditioner`` changes the search gradient
      and beta history only; Born numerators and acceptance use true derivatives.
    - ``allow_negative_alpha=True`` restores signed, unconstrained attenuation:
      no attenuation clipping or near-zero snapping. The default stays bounded.
    """

    def __init__(
        self,
        *,
        c1: float = 1e-4,
        shrink: float = 0.5,
        max_ls: int = 10,
        viz: Optional[Visualizer] = None,
        progress: Progress | None = None,
        delta: float | None = None,
        step_mode: str = "auto",
        recompute_prev_grad_for_beta: bool = False,
        allow_negative_alpha: bool = False,
        check_encoded_step: bool = False,
    ):
        self._c1, self._sh, self._mls = float(c1), float(shrink), int(max_ls)

        # state
        self._d = None
        self._g_prev = None
        self._m_prev = None
        self._last_alpha = _ALPHA_FALLBACK
        self._last_born_info = {}
        self._prepared_gradient = None
        self._stalled = False

        self._rec = {
            "vel": [],
            "atten": [],
            "grad": [],
            "search": [],
            "misfit": [],
            "alpha": [],
            "alpha_init": [],
            "beta": [],
            "backtracks": [],
            "accepted": [],
            "stalled": [],
            "born_num": [],
            "born_den": [],
            "gd": [],
            "alpha_raw": [],
            "delta_d_rms": [],
            "delta_d_max": [],
            "step_inf": [],
            "model_update_inf": [],
            "den_per_k_min": [],
            "den_per_k_max": [],
            "den_per_k_mean": [],
            "rd_dt": [],
            "adjoint_mismatch": [],
            "adjoint_rel_mismatch": [],
        }

        self._viz = viz
        self._progress = progress or Progress(ProgressConfig(enabled=False))
        self._delta = float(delta) if delta is not None else None
        mode = str(step_mode).strip().lower()
        aliases = {
            "auto": "auto",
            "armijo": "armijo",
            "born": "born",
            "fixed": "fixed",
            "fix": "fixed",
            "fix_step": "fixed",
        }
        if mode not in aliases:
            raise ValueError(
                "step_mode must be 'auto', 'armijo', 'born' or 'fixed' "
                "(aliases: 'fix', 'fix_step')."
            )
        self._step_mode = aliases[mode]
        if self._delta is not None and self._delta <= 0.0:
            raise ValueError("delta must be positive or None.")
        if self._step_mode == "fixed" and self._delta is None:
            raise ValueError(
                "CG_Time step_mode='fixed' requires a positive delta."
            )
        self._recompute_prev_grad_for_beta = bool(recompute_prev_grad_for_beta)
        self._allow_negative_alpha = bool(allow_negative_alpha)
        self._check_encoded_step = bool(check_encoded_step)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _stat(arr: np.ndarray) -> str:
        a = np.abs(arr.ravel())
        return f"RMS={np.sqrt((a * a).mean()):.3e} |max|={a.max():.3e}"

    @staticmethod
    def _beta(g: np.ndarray, g_prev: np.ndarray) -> float:
        """Polak–Ribière beta with Fletcher–Reeves upper bound."""
        return pr_fr_beta(g, g_prev)

    @staticmethod
    def _clip_inplace(arr: np.ndarray, *, kind: str, allow_negative_alpha=False) -> None:
        clip_model_inplace(arr, kind=kind, allow_negative_alpha=allow_negative_alpha)

    @staticmethod
    def _bounds(kind: str, *, allow_negative_alpha=False) -> tuple[float, float]:
        if kind == "c":
            return _VEL_MIN, _VEL_MAX
        return alpha_bounds(allow_negative_alpha)

    @classmethod
    def _project_gradient(cls, gradient, model, *, kind: str, allow_negative_alpha=False):
        return project_box_gradient(model, gradient, *cls._bounds(kind, allow_negative_alpha=allow_negative_alpha))

    @staticmethod
    def _uses_encoding(fun: NonlinearLS) -> bool:
        op = getattr(fun, "_op", None)
        if op is None:
            ge = getattr(fun, "_ge", None)
            op = getattr(ge, "_op", None) if ge is not None else None
        return bool(getattr(op, "use_encoding", False))

    @staticmethod
    def _get_last_encodings(fun: NonlinearLS):
        ge = getattr(fun, "_ge", None)
        if ge is not None and hasattr(ge, "get_last_encodings"):
            return ge.get_last_encodings()
        return None

    @staticmethod
    def _sync_medium(fun: NonlinearLS, m: np.ndarray, *, kind: str) -> None:
        op = getattr(fun, "_op", None)
        if op is None:
            ge = getattr(fun, "_ge", None)
            op = getattr(ge, "_op", None) if ge is not None else None
        upd = getattr(op, "_update_medium_from_model", None) if op is not None else None
        if callable(upd):
            upd(m, kind=kind)

    def _snapshot_gradient_state(self, fun: NonlinearLS) -> Dict[str, Any]:
        """
        Snapshot the current gradient/Born state by reference.

        This is used by the same-encoding beta path.  The current gradient
        g_{xi_k}(m_k) has already prepared the current residual / encoding /
        source-estimation / forward-wavefield caches used by the subsequent
        Born step.  We temporarily evaluate g_{xi_k}(m_{k-1}) to compute beta,
        then restore this snapshot so Born/Jv still corresponds to m_k.

        Large arrays are intentionally kept by reference, not deep-copied.
        The fixed-encoding helper replaces cache containers when evaluating
        the previous point, so the current containers remain valid.
        """
        ge = getattr(fun, "_ge", None)
        op = getattr(fun, "_op", None)
        if op is None and ge is not None:
            op = getattr(ge, "_op", None)

        state: Dict[str, Any] = {
            "op_present": op is not None,
            "op_enc_weights": None,
            "op_enc_delays": None,
            "op_fields_present": False,
            "op_fields": None,
            "op_cache_present": False,
            "op_cache": None,
            "fun_last_misfit_present": hasattr(fun, "_last_misfit"),
            "fun_last_misfit": getattr(fun, "_last_misfit", None),
            "fun_cache_present": hasattr(fun, "_cache"),
            "fun_cache": getattr(fun, "_cache", None),
            "ge_attrs": {},
        }

        if op is not None:
            state["op_enc_weights"] = None if op.enc_weights is None else op.enc_weights.copy()
            state["op_enc_delays"] = None if op.enc_delays is None else op.enc_delays.copy()
            state["op_fields_present"] = hasattr(op, "_fields")
            state["op_fields"] = dict(getattr(op, "_fields", {})) if hasattr(op, "_fields") else None
            state["op_cache_present"] = hasattr(op, "_cache")
            state["op_cache"] = getattr(op, "_cache", None)

        if ge is not None:
            attrs = (
                "_last_encodings",
                "_last_scalings",
                "_last_residuals_for_born",
                "_last_pred_for_born",
                "_last_obs_for_born",
                "_last_accept_masks_for_born",
                "_last_forward_wf_for_born",
                "_last_forward_wf_raw_for_born",
                "_last_forward_wf_kind",
                "_last_forward_wf_model",
                "_last_forward_wf_mode",
            )
            for name in attrs:
                if hasattr(ge, name):
                    state["ge_attrs"][name] = (True, getattr(ge, name))
                else:
                    state["ge_attrs"][name] = (False, None)

        return state

    def _restore_gradient_state(self, fun: NonlinearLS, state: Dict[str, Any]) -> None:
        """Restore a state produced by _snapshot_gradient_state()."""
        ge = getattr(fun, "_ge", None)
        op = getattr(fun, "_op", None)
        if op is None and ge is not None:
            op = getattr(ge, "_op", None)

        if op is not None and state.get("op_present", False):
            op.enc_weights = (
                None
                if state.get("op_enc_weights", None) is None
                else state["op_enc_weights"].copy()
            )
            op.enc_delays = (
                None
                if state.get("op_enc_delays", None) is None
                else state["op_enc_delays"].copy()
            )
            if (getattr(op, "use_encoding", False) and op.enc_weights is not None
                    and not getattr(ge, "_remote_observations", False)):
                op.renew_encoded_obs()

            if state.get("op_fields_present", False) and state.get("op_fields") is not None:
                op._fields = dict(state["op_fields"])

            if state.get("op_cache_present", False):
                op._cache = state.get("op_cache", None)

        if ge is not None:
            for name, (present, value) in state.get("ge_attrs", {}).items():
                if present:
                    setattr(ge, name, value)
                elif hasattr(ge, name):
                    delattr(ge, name)

        if state.get("fun_last_misfit_present", False):
            fun._last_misfit = state.get("fun_last_misfit", None)
        if state.get("fun_cache_present", False):
            fun._cache = state.get("fun_cache", None)

    def _finalize_fixed_encoding_gradient(
        self,
        fun: NonlinearLS,
        m: np.ndarray,
        g: np.ndarray,
        *,
        kind: str,
    ) -> np.ndarray:
        """Apply the same regularization / normalization convention as NonlinearLS.gradient when available."""
        eval_reg = getattr(fun, "_eval_reg", None)
        if callable(eval_reg):
            reg_val, reg_grad = eval_reg(m, kind)
            g = np.asarray(g, dtype=np.float64) + np.asarray(reg_grad, dtype=np.float64)
            try:
                fun._last_misfit = float(fun.last_misfit) + float(reg_val)
            except Exception:
                pass
        else:
            g = np.asarray(g, dtype=np.float64)

        if getattr(fun, "normalize", False):
            mval = float(np.max(np.abs(g)))
            if mval > 0.0:
                g = g / mval

        return g.astype(np.float64, copy=False)

    def _gradient_same_encoding_single(
        self,
        fun: NonlinearLS,
        m: np.ndarray,
        enc_list,
        *,
        kind: str,
    ) -> np.ndarray:
        """
        Compute g_{xi}(m) using a supplied encoding list.

        This is used only for the optional same-encoding beta.  It mirrors the
        encoding branch of AdjointStateGrad._core_grad, including fixed/full
        source-estimation caches, but uses enc_list instead of drawing new
        random encodings.
        """
        if not self._uses_encoding(fun):
            g = fun.gradient(m, kind=kind)
            if np.iscomplexobj(g):
                raise TypeError("CG_Time expects a real gradient from fun.gradient(...).")
            return np.asarray(g, dtype=np.float64)

        if not enc_list:
            raise RuntimeError("Encoding mode is enabled, but enc_list is empty.")

        ge = getattr(fun, "_ge", None)
        op = getattr(fun, "_op", None)
        if ge is None or op is None:
            raise RuntimeError("CG_Time same-encoding beta requires fun._ge and fun._op.")

        if hasattr(fun, "gradient_on_encodings"):
            return np.asarray(fun.gradient_on_encodings(m, enc_list, kind=kind), dtype=np.float64)

        K_eff = len(enc_list)
        weight = getattr(ge, "_w", getattr(fun, "_w", 1.0))
        use_se = bool(getattr(ge, "_use_source_estimation", False))
        full_se = bool(getattr(ge, "_full_SE", False))
        cache_forward_wf = bool(getattr(ge, "_cache_forward_wf", False))

        old_w = None if op.enc_weights is None else op.enc_weights.copy()
        old_d = None if op.enc_delays is None else op.enc_delays.copy()

        ge._last_encodings = []
        ge._last_scalings = []
        ge._last_residuals_for_born = None
        if hasattr(ge, "_reset_source_estimation_born_cache"):
            ge._reset_source_estimation_born_cache()
        res_list: List[np.ndarray] = []

        if cache_forward_wf:
            ge._last_forward_wf_for_born = []
            if hasattr(ge, "_last_forward_wf_raw_for_born"):
                ge._last_forward_wf_raw_for_born = [] if (use_se and full_se) else None
            ge._last_forward_wf_kind = kind
            ge._last_forward_wf_model = np.array(m, copy=True)
            ge._last_forward_wf_mode = "encoding"
        else:
            if hasattr(ge, "clear_last_forward_wf_for_born"):
                ge.clear_last_forward_wf_for_born()

        g_sum = np.zeros_like(m, dtype=np.float64)

        try:
            for kk, (w_enc, d_enc) in enumerate(enc_list):
                op.enc_weights = np.asarray(w_enc, dtype=np.float32).copy()
                op.enc_delays = np.asarray(d_enc, dtype=np.int32).copy()
                op.renew_encoded_obs()
                ge._last_encodings.append((op.enc_weights.copy(), op.enc_delays.copy()))

                Fm = op.forward(m, kind=kind)
                obs = op.get_field("obs_data")

                if use_se:
                    _Fm_scaled, scaling_f, res_raw = ge._estimate_source_scale(
                        Fm,
                        obs,
                        kind=kind,
                        accept_mask=None,
                    )
                    ge._last_scalings.append(scaling_f[0].copy())

                    if hasattr(ge, "_append_source_estimation_born_cache"):
                        ge._append_source_estimation_born_cache(Fm, obs, None)

                    cache = getattr(op, "_cache", None)
                    if (
                        cache_forward_wf
                        and full_se
                        and hasattr(ge, "_last_forward_wf_raw_for_born")
                        and ge._last_forward_wf_raw_for_born is not None
                        and cache is not None
                        and getattr(cache, "WF", None) is not None
                    ):
                        ge._last_forward_wf_raw_for_born.append(
                            cache.WF[0].astype(np.float32, copy=True)
                        )

                    if (
                        hasattr(ge, "_use_alpha_tangent_adjoint_grad")
                        and ge._use_alpha_tangent_adjoint_grad(kind)
                    ):
                        res_for_grad = ge._apply_source_scaling_to_data(
                            res_raw,
                            scaling_f,
                            adjoint=True,
                        )
                    else:
                        res_for_grad = res_raw
                        cache = getattr(op, "_cache", None)
                        if cache is not None and getattr(cache, "WF", None) is not None:
                            cache.WF[0] = ge._apply_scaling_to_u(
                                cache.WF[0],
                                scaling_f[0],
                            )
                            op._fields["wf_fwd"] = cache.WF
                else:
                    res_raw = Fm - obs
                    res_for_grad = res_raw

                if cache_forward_wf:
                    cache = getattr(op, "_cache", None)
                    if cache is None or getattr(cache, "WF", None) is None:
                        raise RuntimeError("Forward cache is not available for Born wavefield caching.")
                    ge._last_forward_wf_for_born.append(
                        cache.WF[0].astype(np.float32, copy=True)
                    )

                res = res_for_grad * weight
                res_for_born = res_raw * weight
                res_list.append(np.asarray(res_for_born, dtype=np.float64))

                g_k = ge._single_grad(m, res, kind)
                g_sum += np.asarray(g_k, dtype=np.float64)

            if res_list:
                res_stack = np.stack(res_list, axis=0).astype(np.float64, copy=False)
                ge._last_residuals_for_born = res_stack
            else:
                res_stack = None
                ge._last_residuals_for_born = None

            cb = getattr(ge, "_residual_callback", None)
            if cb is not None:
                if K_eff > 1 and res_stack is not None:
                    cb(res_stack)
                elif res_list:
                    cb(res_list[0])

            return self._finalize_fixed_encoding_gradient(
                fun,
                m,
                g_sum / float(K_eff),
                kind=kind,
            )

        finally:
            op.enc_weights = old_w
            op.enc_delays = old_d
            if getattr(op, "use_encoding", False) and old_w is not None:
                op.renew_encoded_obs()

    @staticmethod
    def _apply_weight(data: np.ndarray, weight) -> np.ndarray:
        """
        Apply objective data weight with numpy broadcasting.

        Parameters
        ----------
        data : np.ndarray
            Typically shape (Tx, Rx, nt)
        weight : scalar or np.ndarray
            Same semantics as in NonlinearLS / gradient evaluator.
        """
        if isinstance(weight, (int, float, np.number)):
            return np.asarray(data, dtype=np.float64) * float(weight)
        return np.asarray(data, dtype=np.float64) * np.asarray(weight, dtype=np.float64)

    @staticmethod
    def _coerce_model_array(value, shape: tuple[int, ...]) -> Optional[np.ndarray]:
        """
        Convert a model-like value to an ndarray matching `shape`.

        This is intentionally permissive because different operators store
        medium fields either as arrays, ImageData-like objects, dictionaries,
        or scalar homogeneous values.
        """
        if value is None:
            return None

        if hasattr(value, "array"):
            value = value.array

        try:
            arr = np.asarray(value)
        except Exception:
            return None

        if arr.ndim == 0:
            try:
                return np.full(shape, float(arr), dtype=np.float32)
            except Exception:
                return None

        if arr.shape == shape:
            return arr.astype(np.float32, copy=True)

        if arr.ndim == 3:
            for idx in (-1, 0):
                try:
                    sl = arr[..., idx]
                except Exception:
                    continue
                if sl.shape == shape:
                    return sl.astype(np.float32, copy=True)

        return None

    @classmethod
    def _lookup_model_array(cls, fun: NonlinearLS, shape: tuple[int, ...], names: tuple[str, ...]) -> Optional[np.ndarray]:
        """
        Look for a model field in the gradient evaluator / operator.

        The current optimized parameter is still overwritten by m.array in
        _snapshot_models(...), so this lookup is mainly for the non-updated
        companion field, e.g. alpha during c-only inversion.
        """
        ge = getattr(fun, "_ge", None)
        op = getattr(ge, "_op", None) if ge is not None else None

        containers = [
            fun,
            ge,
            op,
            getattr(op, "medium", None) if op is not None else None,
            getattr(op, "_medium", None) if op is not None else None,
            getattr(op, "medium_params", None) if op is not None else None,
            getattr(op, "_medium_params", None) if op is not None else None,
            getattr(ge, "medium", None) if ge is not None else None,
            getattr(ge, "_medium", None) if ge is not None else None,
            getattr(ge, "medium_params", None) if ge is not None else None,
            getattr(ge, "_medium_params", None) if ge is not None else None,
        ]

        for obj in containers:
            if obj is None:
                continue

            if isinstance(obj, dict):
                for name in names:
                    if name in obj:
                        arr = cls._coerce_model_array(obj.get(name), shape)
                        if arr is not None:
                            return arr
                continue

            for name in names:
                if hasattr(obj, name):
                    arr = cls._coerce_model_array(getattr(obj, name), shape)
                    if arr is not None:
                        return arr

        return None

    def _snapshot_models(self, fun: NonlinearLS, m: ImageData, *, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Snapshot both velocity and attenuation at the current iteration.

        For the actively optimized parameter, m.array is the source of truth.
        For the companion parameter that is not being updated in this CG_Time
        run, try to read the current/fixed value from fun._ge._op or related
        medium containers. If no companion field can be found, fall back to
        zeros to preserve the old no-error behavior.
        """
        shape = tuple(m.array.shape)

        vel = self._lookup_model_array(
            fun,
            shape,
            (
                "sound_speed",
                "c",
                "vel",
                "velocity",
                "_sound_speed",
                "_c",
                "_vel",
                "_velocity",
            ),
        )
        atten = self._lookup_model_array(
            fun,
            shape,
            (
                "alpha_coeff",
                "alpha",
                "atten",
                "attenuation",
                "_alpha_coeff",
                "_alpha",
                "_atten",
                "_attenuation",
            ),
        )

        if kind == "c":
            vel = np.asarray(m.array, dtype=np.float32).copy()
        elif kind == "alpha":
            atten = np.asarray(m.array, dtype=np.float32).copy()

        if vel is None:
            vel = np.zeros_like(m.array, dtype=np.float32)
        if atten is None:
            atten = np.zeros_like(m.array, dtype=np.float32)

        return vel.astype(np.float32, copy=False), atten.astype(np.float32, copy=False)

    def _cap_alpha_by_delta(self, alpha: float, d: np.ndarray, *, verb: bool = False) -> float:
        """
        Optional safety cap:
            max |alpha * d|_inf <= delta
        """
        if self._delta is None:
            return float(alpha)

        d_inf = float(np.max(np.abs(d)))
        if d_inf <= 0.0:
            return 0.0

        alpha_cap = float(self._delta / d_inf)
        if abs(alpha) > alpha_cap:
            alpha_new = float(np.sign(alpha) * alpha_cap)
            if verb:
                print(
                    f"    alpha capped by delta: raw={alpha:.3e}, "
                    f"cap={alpha_cap:.3e}, used={alpha_new:.3e}"
                )
            return alpha_new
        return float(alpha)

    def _fixed_alpha(self, d: np.ndarray, *, verb: bool = False) -> float:
        """
        Choose a positive step so max(|alpha * d|) equals delta.

        This path does not evaluate Jd and therefore does not run a Born
        forward calculation.
        """
        if self._delta is None:
            raise RuntimeError(
                "CG_Time fixed step requires a positive delta."
            )

        d_inf = float(np.max(np.abs(d)))
        if not np.isfinite(d_inf) or d_inf <= 0.0:
            if verb:
                print("    fixed step: zero/non-finite direction -> alpha=0")
            return 0.0

        alpha = float(self._delta / d_inf)
        if verb:
            print(
                f"    fixed alpha      : {alpha:.3e} "
                f"(target max update={self._delta:.3e})"
            )
        return alpha

    def _born_alpha(
        self,
        fun: NonlinearLS,
        m: np.ndarray,
        d: np.ndarray,
        g: np.ndarray,
        *,
        kind: str,
        verb: bool = False,
    ) -> tuple[float, np.ndarray | None]:
        """
        Compute Born closed-form step size for the continuous-time LS objective:

            Phi(m) = 0.5 * sum_t ||r(t)||^2 * dt

        Born step:

            alpha = - <g, d> / ( ||J d||^2 * dt )

        For encoding K>1:

            data denominator = mean_k ||J_k d||^2 * dt

        not:

            || mean_k J_k d ||^2 * dt
        """
        if not np.any(d):
            self._last_born_info = {
                "born_num": 0.0, "born_den": 0.0, "gd": 0.0, "alpha_raw": 0.0,
                "rd_dt": 0.0, "adjoint_mismatch": 0.0, "adjoint_rel_mismatch": 0.0,
            }
            return 0.0, None

        ge = getattr(fun, "_ge", None)
        if ge is None or not hasattr(ge, "directional_data_perturbation"):
            raise AttributeError(
                "Born step requires fun._ge.directional_data_perturbation(...)."
            )

        op = getattr(ge, "_op", None)
        use_encoding = bool(getattr(op, "use_encoding", False))
        dt = float(getattr(op, "dt", getattr(ge, "dt", 1.0)))
        sampled_born = getattr(ge, "sampled_born_data", None)
        born_scale = float(getattr(ge, "born_scale", 1.0))
        use_sampling = not use_encoding and callable(sampled_born) and born_scale > 1.0

        if use_sampling:
            delta_d = sampled_born(m, d, kind=kind, src_tol=0.0)
            dt = float(getattr(ge, "dt", dt))
        elif use_encoding:
            delta_d = ge.directional_data_perturbation(
                m=m,
                direction=d,
                kind=kind,
                return_per_encoding=True,
            )
        else:
            delta_d = ge.directional_data_perturbation(
                m=m,
                direction=d,
                kind=kind,
            )

        delta_d_arr = np.asarray(delta_d) if use_sampling else np.asarray(delta_d, dtype=np.float64)

        gd = float(np.vdot(g.ravel("F"), d.ravel("F")).real)
        num = -gd

        den_per_k = None
        den_per_k_min = np.nan
        den_per_k_max = np.nan
        den_per_k_mean = np.nan

        if use_sampling:
            den = float(np.vdot(delta_d_arr, delta_d_arr).real) * dt * born_scale
            if verb:
                print(f"    dt               : {dt:.3e}")
                print(f"    born denominator : {den:.3e} (= sampled curvature * {born_scale:g})")
        elif use_encoding and delta_d_arr.ndim == 4:
            # encoding per-realization case:
            # shape = (K, 1, n_rx, nt)
            #
            # continuous-time data inner product:
            #   ||J_k d||^2_dt = sum_t ||J_k d(t)||^2 * dt
            den_per_k = np.sum(delta_d_arr ** 2, axis=(1, 2, 3)) * dt
            den = float(np.mean(den_per_k))

            den_per_k_min = float(np.min(den_per_k))
            den_per_k_max = float(np.max(den_per_k))
            den_per_k_mean = float(np.mean(den_per_k))

            if verb:
                print(f"    dt               : {dt:.3e}")
                print(
                    f"    born denominator : {den:.3e} "
                    f"(= mean_k ||J_k d||^2 * dt, K={delta_d_arr.shape[0]})"
                )
                print(
                    f"    den_per_k        : "
                    f"min={den_per_k_min:.3e}, "
                    f"max={den_per_k_max:.3e}, "
                    f"mean={den_per_k_mean:.3e}"
                )
        else:
            # non-encoding case:
            # shape = (n_tx, n_rx, nt)
            #
            # Also covers fallback cases where an older directional_data_perturbation()
            # does not support return_per_encoding=True.
            den = float(np.sum(delta_d_arr ** 2) * dt)

            if verb:
                print(f"    dt               : {dt:.3e}")
                if use_encoding:
                    print(
                        f"    born denominator : {den:.3e} "
                        f"(= ||J d||^2 * dt, encoding fallback / single returned perturbation)"
                    )
                else:
                    print(f"    born denominator : {den:.3e} (= ||J d||^2 * dt)")

        if verb:
            print(f"    <g,d>            : {gd:.3e}")
            print(f"    born numerator   : {num:.3e} (= -<g,d>)")

        # --------------------------------------------------------------
        # Adjoint consistency diagnostic: <r, Jd>_dt versus <g, d>
        # --------------------------------------------------------------
        # Sampled Jd and the complete residual are different data spaces.
        # Their product must not be reported as a full adjoint consistency test.
        res_for_born = None if use_sampling else getattr(ge, "_last_residuals_for_born", None)

        rd_dt = np.nan
        adjoint_mismatch = np.nan
        adjoint_rel_mismatch = np.nan

        if verb:
            if res_for_born is None:
                reason = "sampled curvature" if use_sampling else "no cached residuals"
                print(f"    <r,Jd>_dt        : unavailable ({reason})")
            else:
                r_arr = np.asarray(res_for_born, dtype=np.float64)

                if use_encoding and delta_d_arr.ndim == 4:
                    if r_arr.shape == delta_d_arr.shape:
                        # continuous-time data inner product:
                        #   <r, Jd>_dt = sum_t r(t) Jd(t) * dt
                        rd_per_k = np.sum(r_arr * delta_d_arr, axis=(1, 2, 3)) * dt
                        rd = float(np.mean(rd_per_k))

                        rd_dt = rd
                        adjoint_mismatch = rd - gd
                        adjoint_rel_mismatch = abs(rd - gd) / (abs(gd) + 1e-30)

                        print(f"    <r,Jd>_dt mean   : {rd:.3e}")
                        print(
                            f"    <r,Jd>_dt per_k  : "
                            f"min={float(np.min(rd_per_k)):.3e}, "
                            f"max={float(np.max(rd_per_k)):.3e}, "
                            f"mean={float(np.mean(rd_per_k)):.3e}"
                        )
                        print(f"    adjoint mismatch : {rd - gd:.3e} (= <r,Jd>_dt - <g,d>)")
                        print(
                            f"    rel mismatch     : "
                            f"{abs(rd - gd) / (abs(gd) + 1e-30):.3e}"
                        )

                        if abs(rd) > 0.0:
                            print(
                                f"    gd / rd_dt       : "
                                f"{gd / (rd + 1e-300):.3e}"
                            )
                    else:
                        print(
                            "    <r,Jd>_dt        : unavailable "
                            f"(shape mismatch: residual={r_arr.shape}, Jd={delta_d_arr.shape})"
                        )
                else:
                    if r_arr.shape == delta_d_arr.shape:
                        rd = float(np.sum(r_arr * delta_d_arr) * dt)

                        rd_dt = rd
                        adjoint_mismatch = rd - gd
                        adjoint_rel_mismatch = abs(rd - gd) / (abs(gd) + 1e-30)

                        print(f"    <r,Jd>_dt        : {rd:.3e}")
                        print(f"    adjoint mismatch : {rd - gd:.3e} (= <r,Jd>_dt - <g,d>)")
                        print(
                            f"    rel mismatch     : "
                            f"{abs(rd - gd) / (abs(gd) + 1e-30):.3e}"
                        )

                        if abs(rd) > 0.0:
                            print(
                                f"    gd / rd_dt       : "
                                f"{gd / (rd + 1e-300):.3e}"
                            )
                    else:
                        print(
                            "    <r,Jd>_dt        : unavailable "
                            f"(shape mismatch: residual={r_arr.shape}, Jd={delta_d_arr.shape})"
                        )
        else:
            if res_for_born is not None:
                r_arr = np.asarray(res_for_born, dtype=np.float64)

                if use_encoding and delta_d_arr.ndim == 4:
                    if r_arr.shape == delta_d_arr.shape:
                        rd_per_k = np.sum(r_arr * delta_d_arr, axis=(1, 2, 3)) * dt
                        rd = float(np.mean(rd_per_k))

                        rd_dt = rd
                        adjoint_mismatch = rd - gd
                        adjoint_rel_mismatch = abs(rd - gd) / (abs(gd) + 1e-30)
                else:
                    if r_arr.shape == delta_d_arr.shape:
                        rd = float(np.sum(r_arr * delta_d_arr) * dt)

                        rd_dt = rd
                        adjoint_mismatch = rd - gd
                        adjoint_rel_mismatch = abs(rd - gd) / (abs(gd) + 1e-30)

        born_info = {
            "born_num": float(num),
            "born_den": float(den),
            "gd": float(gd),
            "alpha_raw": np.nan,
            "den_per_k_min": float(den_per_k_min),
            "den_per_k_max": float(den_per_k_max),
            "den_per_k_mean": float(den_per_k_mean),
            "rd_dt": float(rd_dt),
            "adjoint_mismatch": float(adjoint_mismatch),
            "adjoint_rel_mismatch": float(adjoint_rel_mismatch),
        }

        if not np.isfinite(den) or den <= np.finfo(np.float64).tiny:
            if verb:
                print("    born denominator too small/non-finite -> alpha=0")
            born_info["alpha_raw"] = 0.0
            self._last_born_info = born_info
            return 0.0, delta_d

        alpha_raw = num / den
        born_info["alpha_raw"] = float(alpha_raw)

        if not np.isfinite(alpha_raw):
            if verb:
                print("    born alpha non-finite -> alpha=0")
            alpha_raw = 0.0
            born_info["alpha_raw"] = 0.0

        alpha = self._cap_alpha_by_delta(alpha_raw, d, verb=verb)

        if verb:
            print(f"    born alpha       : {alpha:.3e}")

        self._last_born_info = born_info

        return float(alpha), delta_d

    # ------------------------------------------------------------------ #
    def _step(  # noqa: C901
        self,
        g_raw: np.ndarray,
        m: ImageData,
        fun: NonlinearLS,
        *,
        kind: str,
        verb: bool = False,
        last: bool = False,
    ):
        """
        Perform one CG iteration using the configured step mode.

        Unencoded final steps evaluate the candidate objective without an
        adjoint. Encoded updates skip this by default; opt-in checks reuse
        the current encoding batch.
        """
        if verb:
            print("  -- CG_Time step begin --")
            print("    raw grad :", self._stat(g_raw))

        if np.iscomplexobj(g_raw):
            raise TypeError(
                "CG_Time expects a real gradient. Did the gradient evaluator return complex?"
            )

        g, active = self._project_gradient(g_raw, m.array, kind=kind,
                                           allow_negative_alpha=self._allow_negative_alpha)
        g_direction = direction_gradient(fun, g, kind=kind, active=active)
        filtered = callable(getattr(fun, "gradient_preconditioner", None))
        if filtered:
            g_direction, _ = self._project_gradient(g_direction, m.array, kind=kind,
                                                     allow_negative_alpha=self._allow_negative_alpha)
        filter_fallback = False
        misfit_before = float(fun.last_misfit)

        if verb:
            print("    chosen grad:", self._stat(g), f"(kind={kind})")
            print(f"    bound-active components: {np.count_nonzero(active)}")

        # --------------------------------------------------------------
        # search direction
        # --------------------------------------------------------------
        if self._d is None:
            beta, d = 0.0, -g_direction
            beta_source = "first-step"
            if verb:
                print("    first step -> steepest descent")
        else:
            g_prev_for_beta = self._g_prev
            beta_source = "stored previous gradient"

            if (
                self._recompute_prev_grad_for_beta
                and self._m_prev is not None
                and self._uses_encoding(fun)
            ):
                enc_list = self._get_last_encodings(fun)
                if not enc_list:
                    raise RuntimeError(
                        "CG_Time same-encoding beta requires the current gradient "
                        "to cache encodings. Run with an AdjointStateGrad that "
                        "stores get_last_encodings()."
                    )

                cur_state = self._snapshot_gradient_state(fun)
                try:
                    g_prev_for_beta = self._gradient_same_encoding_single(
                        fun,
                        self._m_prev,
                        enc_list,
                        kind=kind,
                    )
                finally:
                    self._restore_gradient_state(fun, cur_state)
                    self._sync_medium(fun, m.array, kind=kind)

                beta_source = "same-encoding previous gradient"

            if self._m_prev is not None:
                g_prev_for_beta, _ = self._project_gradient(
                    g_prev_for_beta, self._m_prev, kind=kind,
                    allow_negative_alpha=self._allow_negative_alpha,
                )
            beta = self._beta(g_direction, g_prev_for_beta)
            d = -g_direction + beta * self._d

        # Gradient projection alone does not remove boundary-outward history.
        d = project_box_direction(m.array, d,
                                  *self._bounds(kind, allow_negative_alpha=self._allow_negative_alpha),
                                  active=active)
        gd_try = float(np.vdot(g, d).real)
        if not np.isfinite(gd_try) or gd_try >= 0.0:
            beta, d = 0.0, -g_direction
            beta_source = "reset-to-steepest"
            if verb:
                print("    lost descent -> reset direction")
            if filtered:
                gd_filtered = float(np.vdot(g, d).real)
                if not np.isfinite(gd_filtered) or gd_filtered >= 0.0:
                    d = -g
                    filter_fallback = True
                    beta_source = "unfiltered-descent-fallback"
                    if verb:
                        print("    filtered direction is not descent -> use true gradient and clear history")

        if verb:
            print(f"    beta source = {beta_source}")
            print(f"    beta = {beta:.3e}, dir {self._stat(d)}")

        # --------------------------------------------------------------
        # Step length
        # --------------------------------------------------------------
        step_mode = self._step_mode
        if step_mode == "auto":
            step_mode = ("born" if callable(getattr(getattr(fun, "_ge", None),
                                                  "directional_data_perturbation", None))
                         else "armijo")
        if step_mode == "fixed":
            alpha = self._fixed_alpha(d, verb=verb)
            delta_d = None
            self._last_born_info = {}
        elif step_mode == "armijo":
            alpha = self._last_alpha if self._last_alpha > 0 else _ALPHA_FALLBACK
            delta_d = None
            self._last_born_info = {}
        else:
            alpha, delta_d = self._born_alpha(
                fun,
                m.array,
                d,
                g,
                kind=kind,
                verb=verb,
            )

        if delta_d is None:
            dd_rms = np.nan
            dd_max = np.nan
        else:
            dd_abs = np.abs(np.asarray(delta_d).ravel())
            dd_rms = (
                float(np.sqrt(np.mean(dd_abs * dd_abs)))
                if dd_abs.size > 0
                else 0.0
            )
            dd_max = float(dd_abs.max()) if dd_abs.size > 0 else 0.0
        if verb and delta_d is not None:
            print(f"    delta_d         : RMS={dd_rms:.3e} |max|={dd_max:.3e}")

        # --------------------------------------------------------------
        # A restarted steepest direction needs a larger retry budget: repeating
        # the same deterministic rejected direction on the next call cannot help.
        # Deterministic non-final steps reuse the gradient already needed at
        # the next model. Final/encoded trials use value-only forwards.
        # --------------------------------------------------------------
        m_old = m.array.copy()
        alpha_init = float(alpha)
        encoded = self._uses_encoding(fun)
        trial_gradient = None

        def evaluate(candidate_step):
            nonlocal trial_gradient
            m.array[...] = m_old + float(candidate_step) * d
            self._clip_inplace(m.array, kind=kind, allow_negative_alpha=self._allow_negative_alpha)
            self._sync_medium(fun, m.array, kind=kind)
            if hasattr(fun, "_cache"):
                fun._cache = None
            if not last and not encoded:
                trial_gradient = fun.gradient(m.array, kind=kind)
                return float(fun.last_misfit)
            return trial_value(fun, m.array, kind=kind)

        steepest = (beta == 0.0)
        if encoded and not self._check_encoded_step and step_mode != "armijo":
            candidate = m_old + float(alpha)*d
            accepted = bool(np.isfinite(candidate).all() and np.isfinite(alpha))
            retries, accepted_step = 0, float(alpha) if accepted else 0.
            misfit_after = np.nan if accepted else misfit_before
            if accepted:
                m.array[...] = candidate
                self._clip_inplace(m.array, kind=kind, allow_negative_alpha=self._allow_negative_alpha)
                self._sync_medium(fun, m.array, kind=kind)
                if hasattr(fun, '_cache'):fun._cache = None
                set_cached_misfit(fun,np.nan)
            if verb:print('    encoded update: skip objective acceptance; keep bounds/finite checks')
        else:
            accepted_step, misfit_after, retries, accepted = accept_step(
                alpha, misfit_before, evaluate,
                max_backtracks=(self._mls - 1 if step_mode == "armijo" else 6 if steepest else 2),
                verbose=verb,
                armijo_slope=float(np.vdot(g, d).real) if step_mode == "armijo" else None,
                c1=self._c1, shrink=self._sh if step_mode == "armijo" else .5,
            )
        self._stalled = (not accepted) and steepest and not encoded
        alpha = float(accepted_step)
        if not accepted:
            m.array[...] = m_old
            self._sync_medium(fun, m.array, kind=kind)
            if hasattr(fun, "_cache"):
                fun._cache = None
            set_cached_misfit(fun, misfit_before)

        if not last and not self._stalled:
            if encoded or not accepted:
                # Fresh encodings are still drawn for the next iteration;
                # their objective is not used for this acceptance decision.
                g_new = fun.gradient(m.array, kind=kind)
            elif trial_gradient is not None:
                g_new = trial_gradient
            else:
                g_new = g_raw
            if np.iscomplexobj(g_new):
                raise TypeError(
                    "CG_Time expects a real gradient from fun.gradient(..., kind=...)."
                )
        else:
            g_new = g_raw

        restart = retries > 0 or not accepted or filter_fallback
        self._m_prev = m_old
        self._g_prev = None if restart else g_direction.copy()
        self._d = None if restart else d.copy()
        self._last_alpha = alpha
        self._rec["alpha_init"].append(alpha_init)
        self._rec["alpha"].append(alpha)
        self._rec["backtracks"].append(retries)
        self._rec["accepted"].append(accepted)
        self._rec["stalled"].append(self._stalled)
        step_inf = float(np.max(np.abs(alpha * d)))
        model_update_inf = float(np.max(np.abs(m.array - m_old)))

        # --------------------------------------------------------------
        # record
        # --------------------------------------------------------------
        vel_rec, atten_rec = self._snapshot_models(fun, m, kind=kind)
        self._rec["vel"].append(vel_rec.copy())
        self._rec["atten"].append(atten_rec.copy())

        self._rec["grad"].append(g.copy())
        self._rec["search"].append(d.copy())
        self._rec["misfit"].append([misfit_before, misfit_after])
        self._rec["beta"].append(float(beta))

        born_info = getattr(self, "_last_born_info", {})
        self._rec["born_num"].append(float(born_info.get("born_num", np.nan)))
        self._rec["born_den"].append(float(born_info.get("born_den", np.nan)))
        self._rec["gd"].append(float(born_info.get("gd", np.nan)))
        self._rec["alpha_raw"].append(float(born_info.get("alpha_raw", np.nan)))
        self._rec["delta_d_rms"].append(float(dd_rms))
        self._rec["delta_d_max"].append(float(dd_max))
        self._rec["step_inf"].append(float(step_inf))
        self._rec["model_update_inf"].append(float(model_update_inf))
        self._rec["den_per_k_min"].append(float(born_info.get("den_per_k_min", np.nan)))
        self._rec["den_per_k_max"].append(float(born_info.get("den_per_k_max", np.nan)))
        self._rec["den_per_k_mean"].append(float(born_info.get("den_per_k_mean", np.nan)))
        self._rec["rd_dt"].append(float(born_info.get("rd_dt", np.nan)))
        self._rec["adjoint_mismatch"].append(float(born_info.get("adjoint_mismatch", np.nan)))
        self._rec["adjoint_rel_mismatch"].append(float(born_info.get("adjoint_rel_mismatch", np.nan)))

        if np.isnan(misfit_after):
            title = f"misfit: {misfit_before:.3e} -> None"
        else:
            title = f"misfit: {misfit_before:.3e} -> {misfit_after:.3e}"

        if self._viz is not None:
            vel_est, atten_est = self._snapshot_models(fun, m, kind=kind)

            self._viz.update(
                vel_est=vel_est,
                atten_est=atten_est,
                grad=g,
                search_dir=d,
                title=title,
            )

        if verb:
            print(f"    chosen alpha = {alpha:.3e}")
            print("    delta|m|_inf =", float(np.max(np.abs(alpha * d))))
            if np.isnan(misfit_after):
                print(f"    misfit: {misfit_before:.3e} -> None")
            else:
                print(f"    misfit: {misfit_before:.3e} -> {misfit_after:.3e}")
            print("  -- CG_Time step end --\n")

        return g_new

    # ------------------------------------------------------------------ #
    def solve(
        self,
        fun: NonlinearLS,
        m0: ImageData,
        *,
        n_iter: int = 10,
        kind: str,
        verbose: bool = True,
        prepare_next_gradient: bool = False,
    ):
        """
        Run CG_Time with the configured step mode.

        The model m0.array is updated in place.
        """
        if kind not in ("c", "alpha"):
            raise ValueError("kind must be 'c' or 'alpha'")
        if n_iter <= 0:
            return m0
        if self._stalled:
            print("    stalled: review the setup and call clear_history() before restarting")
            return m0

        if self._step_mode == "born":
            ge = getattr(fun, "_ge", None)
            if ge is None or not hasattr(
                ge,
                "directional_data_perturbation",
            ):
                raise AttributeError(
                    "CG_Time Born step requires "
                    "fun._ge.directional_data_perturbation(...)."
                )

        # Evaluate the gradient at a feasible model, matching subsequent steps.
        self._clip_inplace(m0.array, kind=kind, allow_negative_alpha=self._allow_negative_alpha)
        if prepare_next_gradient and self._uses_encoding(fun):
            raise ValueError("prepare_next_gradient requires a fixed non-encoded objective")
        # The preceding update may already have computed this very gradient
        # to check its candidate. Consume it instead of doing a second solve.
        prepared = self._prepared_gradient
        self._prepared_gradient = None
        g = take_prepared_gradient(prepared, fun, (m0.array,), kind=kind)
        prepared = None
        if g is None:
            g = fun.gradient(m0.array, kind=kind)
        elif verbose:
            print("    reusing next gradient / forward / Born cache from preceding update")
        if np.iscomplexobj(g):
            raise TypeError(
                "CG_Time expects a real gradient from fun.gradient(..., kind=...)."
            )
        misfit0 = float(fun.last_misfit)

        print("=" * 72)
        print(
            f"CG_Time (PR + {self._step_mode} step)  "
            f"iter={n_iter}  kind={kind}\n"
            f"misfit={misfit0:.3e}\n"
            f"delta={self._delta}\n"
            f"recompute_prev_grad_for_beta={self._recompute_prev_grad_for_beta}"
        )

        it = self._progress.iter(
            range(1, n_iter + 1),
            total=n_iter,
            desc=f"CG_Time[{kind}]",
            unit="iter",
        )

        for k in it:
            is_last = (k == n_iter) and not prepare_next_gradient
            if verbose:
                print(f"==== Iter {k}/{n_iter} ====")

            g = self._step(g, m0, fun, kind=kind, verb=verbose, last=is_last)
            if self._stalled:
                print("    steepest-descent backtracking exhausted -> stop (stalled, not converged)")
                break

            if hasattr(it, "set_postfix"):
                try:
                    it.set_postfix(
                        {
                            "Phi": f"{float(fun.last_misfit):.3e}",
                            "alpha": f"{float(self._last_alpha):.2e}",
                        }
                    )
                except Exception:
                    pass

        if prepare_next_gradient and not self._stalled:
            self._prepared_gradient = prepare_gradient(fun, g, (m0.array,), kind=kind)
        return m0

    # ------------------------------------------------------------------ #
    def get_record(self):
        rec_out: Dict[str, np.ndarray] = {}
        scalar_keys = (
            "alpha",
            "alpha_init",
            "beta",
            "backtracks",
            "accepted",
            "stalled",
            "born_num",
            "born_den",
            "gd",
            "alpha_raw",
            "delta_d_rms",
            "delta_d_max",
            "step_inf",
            "model_update_inf",
            "den_per_k_min",
            "den_per_k_max",
            "den_per_k_mean",
            "rd_dt",
            "adjoint_mismatch",
            "adjoint_rel_mismatch",
        )

        if self._rec["misfit"]:
            for k, v in self._rec.items():
                if k == "misfit":
                    rec_out[k] = np.stack(v, axis=1)
                elif k in scalar_keys:
                    dtype = bool if k in ("accepted", "stalled") else int if k == "backtracks" else float
                    rec_out[k] = np.array(v, dtype=dtype)
                else:
                    rec_out[k] = np.stack(v, axis=2)
        else:
            rec_out["misfit"] = np.empty((2, 0))
            for k in ("vel", "atten", "grad", "search"):
                rec_out[k] = np.empty((0,))
            for k in scalar_keys:
                rec_out[k] = np.empty((0,), dtype=float)
        return rec_out

    def save_record(self, filename: str) -> None:
        rec = self.get_record()
        np.savez(filename, **rec)
        print(f"Record saved to {filename}")

    def clear_history(self):
        """Reset directions, prepared gradient and stall state; keep records."""
        self._d = None
        self._g_prev = None
        self._m_prev = None
        self._last_alpha = _ALPHA_FALLBACK
        self._last_born_info = {}
        self._prepared_gradient = None
        self._stalled = False

    def reset(self):
        """Reset CG history and clear the recorder."""
        self.clear_history()
        for k in self._rec:
            self._rec[k].clear()
