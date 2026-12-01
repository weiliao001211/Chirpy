from __future__ import annotations
from typing import Optional, Dict, Tuple, List, Any
import numpy as np

from chirpy.data.image_data import ImageData
from chirpy.optimization.function.least_squares import NonlinearLS
from chirpy.optimization.algorithm.base import Optimizer
from chirpy.optimization.algorithm._box_projection import (
    project_box_gradient, project_box_direction, clip_model_inplace, pr_fr_beta, direction_gradient,
    alpha_bounds,
    VEL_MIN as _VEL_MIN, VEL_MAX as _VEL_MAX,
    ALPHA_MIN as _ALPHA_MIN, ALPHA_MAX as _ALPHA_MAX,
    ALPHA_ZERO_EPS as _ALPHA_ZERO_EPS,
)
from chirpy.optimization.algorithm._cg_acceptance import (
    accept_step, trial_value, set_cached_misfit, prepare_gradient, take_prepared_gradient,
)
from chirpy.utils.visualizer_multi_mode import Visualizer
from chirpy.utils.progress import Progress, ProgressConfig

# ---------------- Constants ---------------- #
_STEP_FALLBACK = 1e-2


class CG_Time_Joint(Optimizer):
    """
    Joint nonlinear CG for simultaneous update of (c, alpha).

    This version uses only ONE scaling method:

        user-defined parameter scaling.

    No block RMS balancing.
    No parameter-range automatic normalization.
    No gradient normalization.
    No BB.
    No Armijo. Unencoded candidate objectives are checked even on the last step;
    encoded updates skip that check by default (check_encoded_step=False). Failures
    get two halvings for CG or six when both block betas are zero. A rejected
    deterministic steepest step sets stalled=True and stops this solve.

    Parameter scaling
    -----------------
    We define optimization variables

        z_c     = c     / c_scale
        z_alpha = alpha / alpha_scale

    Therefore

        c     = c_scale     * z_c
        alpha = alpha_scale * z_alpha

    By chain rule,

        g_z_c     = c_scale     * g_c
        g_z_alpha = alpha_scale * g_alpha

    The PR-CG direction is built in z-space:

        d_z_c = -g_z_c + beta_c * d_z_c_prev
        d_z_alpha = -g_z_alpha + beta_alpha * d_z_alpha_prev

    Each block has its own PR-FR coefficient and descent check. On the first
    iteration both coefficients are zero. Their values do not depend on the
    other block's units or gradient magnitude.

    Then converted back to physical parameter direction:

        d_c     = c_scale     * d_z_c
        d_alpha = alpha_scale * d_z_alpha

    The Born system is always built in physical data space using d_c and
    d_alpha.

    Gradients are projected at the physical parameter bounds before beta and
    parameter scaling. CG history is projected before the Born system too.
    Recorded gradients are the projected gradients used by the optimizer.

    Step modes
    ----------
    ``step_mode="born"`` uses the multi-parameter Born step below.

    ``step_mode="fixed"`` skips the Born system and normalizes each physical
    search-direction block independently:

        step_c     = delta_c     / max(|d_c|)
        step_alpha = delta_alpha / max(|d_alpha|)

    Before acceptance retries, each non-zero block receives its configured
    maximum physical update.

    Multi-parameter Born step
    -------------------------
    Given physical directions d_c and d_alpha, the gradient evaluator must
    provide:

        ge.build_joint_born_step_system(c, alpha, d_c, d_alpha)

    returning a 2x2 system:

        A step = b

    with:

        step = [step_c, step_alpha]^T

    The physical update is:

        c     <- c     + step_c     * d_c
        alpha <- alpha + step_alpha * d_alpha

    Required gradient evaluator interface
    -------------------------------------
    The NonlinearLS object must expose fun._ge, and fun._ge must implement:

        build_joint_born_step_system(
            c,
            alpha,
            d_c,
            d_alpha,
            src_tol=...,
            average_over_last_encodings=True,
            verbose=...
        )

    Usually, the gradient evaluator should be run with cache_forward_wf=True
    so the Born step can reuse the forward wavefields from evaluate_joint().
    """

    def __init__(
        self,
        *,
        viz: Optional[Visualizer] = None,
        progress: Progress | None = None,
        delta: float | None = None,
        delta_c: float | None = None,
        delta_alpha: float | None = None,
        step_mode: str = "born",
        ls_kind: str = "c",
        src_tol: float = 0.0,
        average_over_last_encodings: bool = True,
        reset_on_non_descent: bool = True,
        recompute_prev_grad_for_beta: bool = False,
        use_param_scaling: bool = False,
        c_scale: float = 1,
        alpha_scale: float = 1,
        allow_negative_alpha: bool = False,
        check_encoded_step: bool = False,
    ):
        """
        Parameters
        ----------
        viz : Visualizer, optional
            Optional visualizer.

        progress : Progress, optional
            Optional progress wrapper.

        delta : float, optional
            Global safety cap on max absolute physical update:
                max(|delta_c_update|, |delta_alpha_update|) <= delta

        delta_c : float, optional
            Safety cap on velocity update:
                max(|step_c * d_c|) <= delta_c

        delta_alpha : float, optional
            Safety cap on attenuation update in Born mode, or fixed maximum
            attenuation update in fixed mode:
                max(|step_alpha * d_alpha|) <= delta_alpha

        step_mode : {"born", "fixed"}
            ``born`` computes the 2x2 Born step system. ``fixed`` skips all
            Born/Jd calculations and applies blockwise normalized updates.

        ls_kind : {"c", "alpha"}
            Selects which block is passed to value() after syncing both model
            blocks for candidate acceptance checks.

        src_tol : float
            Sparsification threshold passed to the Born / linearized forward.

        average_over_last_encodings : bool
            If True, reuse the same K encodings from the last joint gradient.

        reset_on_non_descent : bool
            If True, reset the CG direction to steepest descent when the PR
            direction is not a descent direction.

        recompute_prev_grad_for_beta : bool
            If True in source-encoding mode, recompute the previous accepted
            joint gradient with the current encoding when evaluating the PR
            beta. This reduces beta noise from changing encodings while keeping
            the following Born step on the current gradient/Born cache.

        use_param_scaling : bool
            If True, build CG in scaled parameter space:

                z_c     = c     / c_scale
                z_alpha = alpha / alpha_scale

            If False, build CG directly in physical space.

        c_scale : float
            User-defined scale for sound speed. Example: 400.0 if c roughly
            varies over 1300-1700 m/s.

        alpha_scale : float
            User-defined scale for attenuation. Example: 10.0 if alpha roughly
            varies over 0-10.

        allow_negative_alpha : bool
            False keeps attenuation in [0, 10]. True restores the legacy signed
            variable without clipping or near-zero snapping; speed bounds stay active.
        """
        if ls_kind not in ("c", "alpha"):
            raise ValueError("ls_kind must be 'c' or 'alpha'")

        self._ls_kind = ls_kind
        self._viz = viz
        self._progress = progress or Progress(ProgressConfig(enabled=False))

        self._delta = float(delta) if delta is not None else None
        self._delta_c = float(delta_c) if delta_c is not None else None
        self._delta_a = float(delta_alpha) if delta_alpha is not None else None

        mode = str(step_mode).strip().lower()
        aliases = {
            "born": "born",
            "fixed": "fixed",
            "fix": "fixed",
            "fix_step": "fixed",
        }
        if mode not in aliases:
            raise ValueError(
                "step_mode must be 'born' or 'fixed' "
                "(aliases: 'fix', 'fix_step')."
            )
        self._step_mode = aliases[mode]

        if self._delta is not None and self._delta <= 0.0:
            raise ValueError("delta must be positive or None.")
        if self._delta_c is not None and self._delta_c <= 0.0:
            raise ValueError("delta_c must be positive or None.")
        if self._delta_a is not None and self._delta_a <= 0.0:
            raise ValueError("delta_alpha must be positive or None.")
        if self._step_mode == "fixed":
            if self._delta_c is None and self._delta is None:
                raise ValueError(
                    "CG_Time_Joint fixed step requires delta_c or delta."
                )
            if self._delta_a is None and self._delta is None:
                raise ValueError(
                    "CG_Time_Joint fixed step requires delta_alpha or delta."
                )

        self._src_tol = float(src_tol)
        if self._src_tol < 0.0:
            raise ValueError("src_tol must be non-negative.")

        self._average_over_last_encodings = bool(average_over_last_encodings)
        self._reset_on_non_descent = bool(reset_on_non_descent)
        self._recompute_prev_grad_for_beta = bool(recompute_prev_grad_for_beta)
        self._allow_negative_alpha = bool(allow_negative_alpha)
        self._check_encoded_step = bool(check_encoded_step)

        self._use_param_scaling = bool(use_param_scaling)
        self._c_scale = float(c_scale)
        self._a_scale = float(alpha_scale)

        if self._c_scale <= 0.0:
            raise ValueError("c_scale must be positive.")
        if self._a_scale <= 0.0:
            raise ValueError("alpha_scale must be positive.")

        # If use_param_scaling=True:
        #   _d_prev and _g_prev live in z-space.
        # Else:
        #   _d_prev and _g_prev live in physical space.
        self._d_prev: Optional[np.ndarray] = None
        self._g_prev: Optional[np.ndarray] = None

        # Previous accepted physical model.  Used only for optional
        # same-encoding PR beta in source-encoding mode.
        self._prev_c: Optional[np.ndarray] = None
        self._prev_a: Optional[np.ndarray] = None

        # Last accepted two-parameter step vector [step_c, step_alpha].
        self._last_step = np.array([_STEP_FALLBACK, _STEP_FALLBACK], dtype=float)
        self._prepared_gradient = None
        self._stalled = False

        self._rec = {
            "vel": [],
            "atten": [],
            "grad_c": [],
            "grad_a": [],
            "grad_z_c": [],
            "grad_z_a": [],
            "search_c": [],
            "search_a": [],
            "search_z_c": [],
            "search_z_a": [],
            "misfit": [],
            "step": [],
            "step_init": [],
            "born_A": [],
            "born_b": [],
            "beta": [],
            "beta_c": [],
            "beta_a": [],
            "backtracks": [],
            "accepted": [],
            "stalled": [],
            "c_scale": [],
            "alpha_scale": [],
        }

    # ---------------- helpers ---------------- #
    @staticmethod
    def _stat(arr: np.ndarray) -> str:
        a = np.abs(np.asarray(arr).ravel())
        if a.size == 0:
            return "RMS=0.000e+00 |max|=0.000e+00"
        return f"RMS={np.sqrt((a * a).mean()):.3e} |max|={a.max():.3e}"

    @staticmethod
    def _pack(c: np.ndarray, a: np.ndarray) -> np.ndarray:
        return np.stack([c, a], axis=0)

    @staticmethod
    def _unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if x.ndim < 3 or x.shape[0] != 2:
            raise ValueError(f"Joint tensor must have shape (2, ...), got {x.shape}")
        return x[0], x[1]

    @staticmethod
    def _clip_inplace(c: np.ndarray, a: np.ndarray, *, allow_negative_alpha=False) -> None:
        clip_model_inplace(c, kind="c")
        clip_model_inplace(a, kind="alpha", allow_negative_alpha=allow_negative_alpha)

    @classmethod
    def _project_gradient(cls, gradient, c, a, *, allow_negative_alpha=False):
        gc, ga = cls._unpack(gradient)
        gc, active_c = project_box_gradient(c, gc, _VEL_MIN, _VEL_MAX)
        ga, active_a = project_box_gradient(a, ga, *alpha_bounds(allow_negative_alpha))
        return cls._pack(gc, ga), cls._pack(active_c, active_a)

    @classmethod
    def _project_direction(cls, direction, c, a, active, *, allow_negative_alpha=False):
        dc, da = cls._unpack(direction)
        active_c, active_a = cls._unpack(active)
        return cls._pack(
            project_box_direction(c, dc, _VEL_MIN, _VEL_MAX, active=active_c),
            project_box_direction(a, da, *alpha_bounds(allow_negative_alpha), active=active_a),
        )

    @staticmethod
    def _beta_pr_fr(g: np.ndarray, g_prev: np.ndarray) -> float:
        return pr_fr_beta(g, g_prev)

    # ---------------- parameter scaling transforms ---------------- #
    def _grad_phys_to_opt(self, g_phys: np.ndarray) -> np.ndarray:
        """
        Convert physical gradient to optimization-space gradient.

        If parameter scaling is enabled:

            z_c     = c     / c_scale
            z_alpha = alpha / alpha_scale

        so

            g_z_c     = c_scale     * g_c
            g_z_alpha = alpha_scale * g_alpha
        """
        if not self._use_param_scaling:
            return g_phys.copy()

        gc, ga = self._unpack(g_phys)
        return self._pack(
            self._c_scale * gc,
            self._a_scale * ga,
        )

    def _dir_opt_to_phys(self, d_opt: np.ndarray) -> np.ndarray:
        """
        Convert optimization-space direction to physical-space direction.

        If parameter scaling is enabled:

            d_c     = c_scale     * d_z_c
            d_alpha = alpha_scale * d_z_alpha
        """
        if not self._use_param_scaling:
            return d_opt.copy()

        dz_c, dz_a = self._unpack(d_opt)
        return self._pack(
            self._c_scale * dz_c,
            self._a_scale * dz_a,
        )

    # ---------------- objective / gradient ---------------- #
    def _sync_medium(self, fun: NonlinearLS, c: np.ndarray, a: np.ndarray) -> None:
        op = getattr(fun, "_op", None)
        upd = getattr(op, "_update_medium_from_model", None)
        if callable(upd):
            upd(c, kind="c")
            upd(a, kind="alpha")

    def _value(self, fun: NonlinearLS, c: np.ndarray, a: np.ndarray) -> float:
        """Candidate objective with both blocks synced and encodings fixed."""
        self._sync_medium(fun, c, a)
        if self._ls_kind == "c":
            return trial_value(fun, c, kind="c")
        return trial_value(fun, a, kind="alpha")

    def _grad_joint(self, fun: NonlinearLS, c: np.ndarray, a: np.ndarray) -> np.ndarray:
        """
        Compute joint gradient and return packed tensor:

            g[0] = grad_c
            g[1] = grad_alpha
        """
        self._sync_medium(fun, c, a)

        if hasattr(fun, "gradient_joint"):
            gc, ga = fun.gradient_joint(c, a)
        else:
            gc = fun.gradient(c, kind="c")
            self._sync_medium(fun, c, a)
            ga = fun.gradient(a, kind="alpha")

        if np.iscomplexobj(gc) or np.iscomplexobj(ga):
            raise TypeError("CG_Time_Joint expects real gradients for both c and alpha.")

        return self._pack(
            np.asarray(gc, dtype=np.float64),
            np.asarray(ga, dtype=np.float64),
        )


    # ---------------- fixed-encoding beta helpers ---------------- #
    @staticmethod
    def _uses_encoding(fun: NonlinearLS) -> bool:
        op = getattr(fun, "_op", None)
        ge = getattr(fun, "_ge", None)
        if op is None and ge is not None:
            op = getattr(ge, "_op", None)
        return bool(getattr(op, "use_encoding", False))

    @staticmethod
    def _get_last_encodings(fun: NonlinearLS):
        ge = getattr(fun, "_ge", None)
        if ge is None:
            return None
        if hasattr(ge, "get_last_encodings"):
            return ge.get_last_encodings()
        return getattr(ge, "_last_encodings", None)

    def _snapshot_gradient_state(self, fun: NonlinearLS) -> Dict[str, Any]:
        """
        Snapshot current gradient/Born cache by reference.

        The same-encoding beta path temporarily evaluates the previous accepted
        model with the current encodings.  That evaluation overwrites the
        gradient evaluator caches.  We restore this snapshot before the Born
        2x2 step so the Born system still corresponds to the current model.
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
            "op_model_c_present": False,
            "op_model_c": None,
            "op_model_a_present": False,
            "op_model_a": None,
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
            state["op_model_c_present"] = hasattr(op, "model_c")
            state["op_model_c"] = None if not hasattr(op, "model_c") else np.asarray(op.model_c).copy()
            state["op_model_a_present"] = hasattr(op, "model_a")
            state["op_model_a"] = None if not hasattr(op, "model_a") else np.asarray(op.model_a).copy()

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
            if state.get("op_model_c_present", False) and state.get("op_model_c") is not None:
                upd = getattr(op, "_update_medium_from_model", None)
                if callable(upd):
                    upd(state["op_model_c"], kind="c")
                else:
                    op.model_c = state["op_model_c"]

            if state.get("op_model_a_present", False) and state.get("op_model_a") is not None:
                upd = getattr(op, "_update_medium_from_model", None)
                if callable(upd):
                    upd(state["op_model_a"], kind="alpha")
                else:
                    op.model_a = state["op_model_a"]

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

    def _finalize_joint_gradient(
        self,
        fun: NonlinearLS,
        c: np.ndarray,
        a: np.ndarray,
        gc: np.ndarray,
        ga: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply the same regularization / normalization convention when available."""
        eval_reg = getattr(fun, "_eval_reg", None)

        if callable(eval_reg):
            reg_c, reg_gc = eval_reg(c, "c")
            reg_a, reg_ga = eval_reg(a, "alpha")
            gc = np.asarray(gc, dtype=np.float64) + np.asarray(reg_gc, dtype=np.float64)
            ga = np.asarray(ga, dtype=np.float64) + np.asarray(reg_ga, dtype=np.float64)
            try:
                fun._last_misfit = float(fun.last_misfit) + float(reg_c) + float(reg_a)
            except Exception:
                pass
        else:
            gc = np.asarray(gc, dtype=np.float64)
            ga = np.asarray(ga, dtype=np.float64)

        if getattr(fun, "normalize", False):
            mval = max(float(np.max(np.abs(gc))), float(np.max(np.abs(ga))))
            if mval > 0.0:
                gc = gc / mval
                ga = ga / mval

        return np.asarray(gc, dtype=np.float64), np.asarray(ga, dtype=np.float64)

    def _gradient_same_encoding_joint(
        self,
        fun: NonlinearLS,
        c: np.ndarray,
        a: np.ndarray,
        enc_list,
    ) -> np.ndarray:
        """
        Compute g_{xi}(c, alpha) using a supplied encoding list.

        This is used only for same-encoding PR beta.  The caches left by this
        helper are for the supplied model; callers that need the current model
        cache for Born/Jv must snapshot and restore around this call.
        """
        if not self._uses_encoding(fun):
            return self._grad_joint(fun, c, a)

        if not enc_list:
            raise RuntimeError("Encoding mode is enabled, but enc_list is empty.")

        ge = getattr(fun, "_ge", None)
        op = getattr(fun, "_op", None)
        if op is None and ge is not None:
            op = getattr(ge, "_op", None)
        if ge is None or op is None:
            raise RuntimeError("CG_Time_Joint same-encoding beta requires fun._ge and fun._op.")

        if hasattr(fun, "gradient_joint_on_encodings"):
            return np.stack(fun.gradient_joint_on_encodings(c, a, enc_list)).astype(np.float64)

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
            ge._last_forward_wf_kind = "joint"
            ge._last_forward_wf_model = (
                np.array(c, copy=True),
                np.array(a, copy=True),
            )
            ge._last_forward_wf_mode = "encoding"
        else:
            if hasattr(ge, "clear_last_forward_wf_for_born"):
                ge.clear_last_forward_wf_for_born()

        gc_sum = np.zeros_like(c, dtype=np.float64)
        ga_sum = np.zeros_like(a, dtype=np.float64)

        try:
            for w_enc, d_enc in enc_list:
                op.enc_weights = np.asarray(w_enc).copy()
                op.enc_delays = np.asarray(d_enc).copy()
                op.renew_encoded_obs()
                ge._last_encodings.append((op.enc_weights.copy(), op.enc_delays.copy()))

                op._update_medium_from_model(c, kind="c")
                op._update_medium_from_model(a, kind="alpha")

                Fm = op.forward(c, kind="c")
                obs = op.get_field("obs_data")

                if use_se:
                    _Fm_scaled, scaling_f, res_raw = ge._estimate_source_scale(
                        Fm,
                        obs,
                        kind="joint",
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

                    res_for_pressure = res_raw

                    if (
                        hasattr(ge, "_use_joint_alpha_tangent_adjoint_grad")
                        and ge._use_joint_alpha_tangent_adjoint_grad()
                    ):
                        res_for_alpha = ge._apply_source_scaling_to_data(
                            res_raw,
                            scaling_f,
                            adjoint=True,
                        )
                    else:
                        res_for_alpha = res_raw

                    cache = getattr(op, "_cache", None)
                    if cache is not None and getattr(cache, "WF", None) is not None:
                        cache.WF[0] = ge._apply_scaling_to_u(
                            cache.WF[0],
                            scaling_f[0],
                        )
                        op._fields["wf_fwd"] = cache.WF
                else:
                    res_raw = Fm - obs
                    res_for_pressure = res_raw
                    res_for_alpha = res_raw

                if cache_forward_wf:
                    cache = getattr(op, "_cache", None)
                    if cache is None or getattr(cache, "WF", None) is None:
                        raise RuntimeError("Forward cache is not available for Born wavefield caching.")
                    ge._last_forward_wf_for_born.append(
                        cache.WF[0].astype(np.float32, copy=True)
                    )

                res_pressure = res_for_pressure * weight
                res_alpha = res_for_alpha * weight
                res_for_born = res_raw * weight
                res_list.append(np.asarray(res_for_born, dtype=np.float64))

                if (
                    hasattr(ge, "_use_joint_alpha_tangent_adjoint_grad")
                    and ge._use_joint_alpha_tangent_adjoint_grad()
                ):
                    gc_k = ge._single_joint_c_grad_from_res(res_pressure)
                    ga_k = ge._single_alpha_tangent_adjoint_grad(a, res_alpha)
                else:
                    gc_k = ge._single_joint_c_grad_from_res(res_pressure)
                    ga_k = ge._single_grad(a, res_alpha, "alpha")

                gc_sum += np.asarray(gc_k, dtype=np.float64)
                ga_sum += np.asarray(ga_k, dtype=np.float64)

            res_stack = np.stack(res_list, axis=0).astype(np.float64, copy=False)
            ge._last_residuals_for_born = res_stack

            cache_from_residual = getattr(fun, "cache_from_residual", None)
            if callable(cache_from_residual):
                if K_eff > 1:
                    cache_from_residual(res_stack)
                else:
                    cache_from_residual(res_stack[0])

            cb = getattr(ge, "_residual_callback", None)
            if cb is not None:
                if K_eff > 1:
                    cb(res_stack)
                else:
                    cb(res_stack[0])

            gc, ga = self._finalize_joint_gradient(
                fun,
                c,
                a,
                gc_sum / float(K_eff),
                ga_sum / float(K_eff),
            )
            return self._pack(gc, ga)

        finally:
            op.enc_weights = old_w
            op.enc_delays = old_d
            if getattr(op, "use_encoding", False) and old_w is not None:
                op.renew_encoded_obs()


    # ---------------- direction ---------------- #
    def _build_direction(
        self,
        g_phys: np.ndarray,
        *,
        c: np.ndarray,
        a: np.ndarray,
        active: np.ndarray,
        g_direction_phys: Optional[np.ndarray] = None,
        g_prev_for_beta_opt: Optional[np.ndarray] = None,
        verb: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """
        Build PR-CG direction.

        Returns
        -------
        d_phys : np.ndarray
            Packed physical direction, shape (2, ny, nx).

        d_opt : np.ndarray
            Packed optimization-space direction.
            If use_param_scaling=True, this is z-space direction.

        g_opt : np.ndarray
            Packed optimization-space search gradient, optionally preconditioned.
            If use_param_scaling=True, this is z-space gradient.

        beta : np.ndarray
            Separate PR-FR coefficients [beta_c, beta_alpha].

        beta_source : str
            Description of which previous gradient was used for beta.
        """
        self._direction_filter_fallback = False
        g_opt = self._grad_phys_to_opt(g_phys if g_direction_phys is None else g_direction_phys)

        if self._d_prev is None or self._g_prev is None:
            beta = np.zeros(2)
            d_opt = -g_opt
            beta_source = "first-step"
            if verb:
                print("    first step -> steepest descent")
        else:
            if g_prev_for_beta_opt is not None:
                g_prev_beta = g_prev_for_beta_opt
                beta_source = "same-encoding previous gradient"
            else:
                g_prev_beta = self._g_prev
                if self._prev_c is not None and self._prev_a is not None:
                    # Positive parameter scales preserve the projection signs.
                    g_prev_beta, _ = self._project_gradient(
                        g_prev_beta, self._prev_c, self._prev_a,
                        allow_negative_alpha=self._allow_negative_alpha,
                    )
                beta_source = "stored previous gradient"

            beta = np.array([
                self._beta_pr_fr(g_opt[0], g_prev_beta[0]),
                self._beta_pr_fr(g_opt[1], g_prev_beta[1]),
            ])
            d_opt = -g_opt + beta[:, None, None] * self._d_prev

        d_opt = self._project_direction(d_opt, c, a, active,
                                         allow_negative_alpha=self._allow_negative_alpha)
        d_phys = self._dir_opt_to_phys(d_opt)

        if self._reset_on_non_descent:
            for block, name in enumerate(("c", "alpha")):
                gd = float(np.vdot(g_phys[block], d_phys[block]).real)
                if not np.isfinite(gd) or gd >= 0.0:
                    beta[block] = 0.0
                    d_opt[block] = -g_opt[block]
                    if verb:
                        print(f"    lost descent in {name} -> reset this block")
                    if g_direction_phys is not None:
                        candidate = self._dir_opt_to_phys(d_opt)[block]
                        gd_filtered = float(np.vdot(g_phys[block], candidate).real)
                        if not np.isfinite(gd_filtered) or gd_filtered >= 0.0:
                            true_opt = self._grad_phys_to_opt(g_phys)
                            g_opt[block] = true_opt[block]
                            d_opt[block] = -true_opt[block]
                            self._direction_filter_fallback = True
                            if verb:
                                print(f"    filtered {name} direction is not descent -> use true gradient")
            d_phys = self._dir_opt_to_phys(d_opt)

        return d_phys, d_opt, g_opt, beta, beta_source

    # ---------------- Born step ---------------- #
    def _get_gradient_evaluator(self, fun: NonlinearLS):
        ge = getattr(fun, "_ge", None)
        if ge is None:
            raise AttributeError(
                "CG_Time_Joint Born step requires fun._ge."
            )
        if not hasattr(ge, "build_joint_born_step_system"):
            raise AttributeError(
                "CG_Time_Joint Born step requires "
                "fun._ge.build_joint_born_step_system(...)."
            )
        return ge

    def _solve_born_system(
        self,
        A: np.ndarray,
        b: np.ndarray,
        *,
        nonnegative_steps: Optional[np.ndarray] = None,
        verb: bool = False,
    ) -> np.ndarray:
        """
        Solve 2x2 Born system A step = b.

        Falls back to least squares if A is singular or ill-conditioned.
        If reversing a block direction would leave an active model bound,
        solve the same quadratic with that block's step constrained >= 0.
        """
        A = np.asarray(A, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)

        if A.shape != (2, 2):
            raise ValueError(f"A must have shape (2, 2), got {A.shape}")
        if b.shape != (2,):
            raise ValueError(f"b must have shape (2,), got {b.shape}")

        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            if verb:
                print("    Born system contains non-finite values -> step=[0, 0]")
            return np.zeros(2, dtype=np.float64)

        try:
            cond_A = float(np.linalg.cond(A))
        except Exception:
            cond_A = np.inf

        try:
            if np.isfinite(cond_A) and cond_A < 1e14:
                step = np.linalg.solve(A, b)
                method = "solve"
            else:
                step = np.linalg.lstsq(A, b, rcond=None)[0]
                method = "lstsq"
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(A, b, rcond=None)[0]
            method = "lstsq"

        step = np.asarray(step, dtype=np.float64)

        if not np.all(np.isfinite(step)):
            if verb:
                print("    Born step contains non-finite values -> step=[0, 0]")
            return np.zeros(2, dtype=np.float64)

        if nonnegative_steps is not None:
            constrained = np.asarray(nonnegative_steps, dtype=bool)
            if constrained.shape != (2,):
                raise ValueError("nonnegative_steps must have shape (2,)")
            if np.any(step[constrained] < 0.0):
                # In 2-D a constrained quadratic minimizer is either the
                # feasible unconstrained point, on a constrained axis, or zero.
                candidates = [np.zeros(2, dtype=np.float64)]
                for fixed in np.flatnonzero(constrained):
                    free = 1 - fixed
                    candidate = np.zeros(2, dtype=np.float64)
                    if A[free, free] > np.finfo(np.float64).tiny:
                        candidate[free] = b[free] / A[free, free]
                    if (np.all(np.isfinite(candidate))
                            and np.all(candidate[constrained] >= 0.0)):
                        candidates.append(candidate)
                step = min(candidates, key=lambda s: float(.5 * s @ A @ s - b @ s))
                method += "+boundary-feasible"

        if verb:
            print(f"    Born solve method : {method}")
            print(f"    cond(A)           : {cond_A:.3e}")
            print(f"    raw Born step     : step_c={step[0]:.3e}, step_alpha={step[1]:.3e}")

        return step

    def _cap_step_vector(
        self,
        step: np.ndarray,
        d_phys: np.ndarray,
        *,
        verb: bool = False,
    ) -> np.ndarray:
        """
        Optional safety caps on physical update size.

        step[0] controls c update:
            delta_c_update = step[0] * d_c

        step[1] controls alpha update:
            delta_alpha_update = step[1] * d_alpha
        """
        step = np.asarray(step, dtype=np.float64).copy()
        d_c, d_a = self._unpack(d_phys)

        raw_step = step.copy()

        if self._delta_c is not None:
            d_c_inf = float(np.max(np.abs(d_c)))
            if d_c_inf > 0.0:
                cap_c = self._delta_c / d_c_inf
                if abs(step[0]) > cap_c:
                    step[0] = np.sign(step[0]) * cap_c

        if self._delta_a is not None:
            d_a_inf = float(np.max(np.abs(d_a)))
            if d_a_inf > 0.0:
                cap_a = self._delta_a / d_a_inf
                if abs(step[1]) > cap_a:
                    step[1] = np.sign(step[1]) * cap_a

        if self._delta is not None:
            update_c = step[0] * d_c
            update_a = step[1] * d_a
            update_inf = float(
                max(
                    np.max(np.abs(update_c)),
                    np.max(np.abs(update_a)),
                )
            )

            if update_inf > self._delta and update_inf > 0.0:
                scale = self._delta / update_inf
                step *= scale
                if verb:
                    print(
                        f"    global delta cap : update_inf={update_inf:.3e}, "
                        f"delta={self._delta:.3e}, scale={scale:.3e}"
                    )

        if verb and not np.allclose(raw_step, step):
            print(
                f"    capped Born step  : "
                f"raw=({raw_step[0]:.3e}, {raw_step[1]:.3e}) -> "
                f"used=({step[0]:.3e}, {step[1]:.3e})"
            )

        return step

    def _fixed_step_vector(
        self,
        d_phys: np.ndarray,
        *,
        verb: bool = False,
    ) -> np.ndarray:
        """
        Normalize each physical direction block to its configured update.

        This path does not build the 2x2 Born system and does not evaluate Jd.
        """
        dc, da = self._unpack(d_phys)
        target_c = self._delta_c if self._delta_c is not None else self._delta
        target_a = self._delta_a if self._delta_a is not None else self._delta

        if target_c is None or target_a is None:
            raise RuntimeError(
                "Joint fixed step requires delta_c/delta_alpha or a "
                "global delta fallback."
            )

        dc_inf = float(np.max(np.abs(dc)))
        da_inf = float(np.max(np.abs(da)))

        step_c = (
            float(target_c / dc_inf)
            if np.isfinite(dc_inf) and dc_inf > 0.0
            else 0.0
        )
        step_a = (
            float(target_a / da_inf)
            if np.isfinite(da_inf) and da_inf > 0.0
            else 0.0
        )

        step = np.array([step_c, step_a], dtype=np.float64)
        step = self._cap_step_vector(step, d_phys, verb=False)

        if verb:
            print(
                f"    fixed step       : "
                f"step_c={step[0]:.3e}, step_alpha={step[1]:.3e}"
            )
            print(
                f"    fixed targets    : "
                f"delta_c={target_c:.3e}, delta_alpha={target_a:.3e}"
            )

        return step

    def _born_step_vector(
        self,
        fun: NonlinearLS,
        c: np.ndarray,
        a: np.ndarray,
        d_phys: np.ndarray,
        *,
        verb: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build and solve the multi-parameter Born step system.

        Returns
        -------
        step : np.ndarray
            Accepted/capped step vector [step_c, step_alpha].

        step_raw : np.ndarray
            Raw solution of A step = b before safety caps.

        A, b : np.ndarray
            Born system and RHS.
        """
        if not np.any(d_phys):
            return np.zeros(2), np.zeros(2), np.zeros((2, 2)), np.zeros(2)

        ge = self._get_gradient_evaluator(fun)

        d_c, d_a = self._unpack(d_phys)

        A, b = ge.build_joint_born_step_system(
            c,
            a,
            d_c,
            d_a,
            src_tol=self._src_tol,
            average_over_last_encodings=self._average_over_last_encodings,
            verbose=verb,
        )

        # A negative 2x2 coefficient can reverse a feasible CG direction.
        # Restrict only blocks that actually move inward from a model bound;
        # the original unconstrained solve is retained for interior blocks.
        alpha_min, alpha_max = alpha_bounds(self._allow_negative_alpha)
        nonnegative = np.array([
            np.any(((c <= _VEL_MIN) & (d_c > 0.0))
                   | ((c >= _VEL_MAX) & (d_c < 0.0))),
            np.any(((a <= alpha_min) & (d_a > 0.0))
                   | ((a >= alpha_max) & (d_a < 0.0))),
        ])
        step_raw = self._solve_born_system(A, b, nonnegative_steps=nonnegative, verb=verb)
        step = self._cap_step_vector(step_raw, d_phys, verb=verb)

        return step, step_raw, A, b

    # ---------------- one CG step ---------------- #
    def _step(
        self,
        fun: NonlinearLS,
        c_img: ImageData,
        a_img: ImageData,
        g_phys: np.ndarray,
        *,
        f_before: float,
        verb: bool = False,
        last: bool = False,
    ) -> Tuple[np.ndarray, float]:
        """One joint PR-CG iteration using the configured step mode."""
        c = c_img.array
        a = a_img.array
        self._clip_inplace(c, a, allow_negative_alpha=self._allow_negative_alpha)
        g_phys, active = self._project_gradient(g_phys, c, a,
                                                allow_negative_alpha=self._allow_negative_alpha)
        g_direction_phys = None
        if callable(getattr(fun, "gradient_preconditioner", None)):
            g_direction_phys = self._pack(
                direction_gradient(fun, g_phys[0], kind="c", active=active[0]),
                direction_gradient(fun, g_phys[1], kind="alpha", active=active[1]),
            )
            g_direction_phys, _ = self._project_gradient(g_direction_phys, c, a,
                                                         allow_negative_alpha=self._allow_negative_alpha)

        g_prev_for_beta_opt: Optional[np.ndarray] = None

        if (
            self._recompute_prev_grad_for_beta
            and self._uses_encoding(fun)
            and self._prev_c is not None
            and self._prev_a is not None
            and self._d_prev is not None
            and self._g_prev is not None
        ):
            enc_list = self._get_last_encodings(fun)
            if not enc_list:
                raise RuntimeError(
                    "Encoding mode is enabled, but the current joint gradient "
                    "did not store encodings for same-encoding beta."
                )

            state = self._snapshot_gradient_state(fun)
            try:
                g_prev_same_phys = self._gradient_same_encoding_joint(
                    fun,
                    self._prev_c,
                    self._prev_a,
                    enc_list,
                )
            finally:
                self._restore_gradient_state(fun, state)

            g_prev_same_phys, _ = self._project_gradient(
                g_prev_same_phys, self._prev_c, self._prev_a,
                allow_negative_alpha=self._allow_negative_alpha,
            )
            g_prev_for_beta_opt = self._grad_phys_to_opt(g_prev_same_phys)

        d_phys, d_opt, g_opt, beta, beta_source = self._build_direction(
            g_phys,
            c=c, a=a, active=active,
            g_direction_phys=g_direction_phys,
            g_prev_for_beta_opt=g_prev_for_beta_opt,
            verb=verb,
        )

        gd0 = float(np.vdot(g_phys, d_phys).real)

        gc, ga = self._unpack(g_phys)
        dc, da = self._unpack(d_phys)
        gzc, gza = self._unpack(self._grad_phys_to_opt(g_phys))
        dzc, dza = self._unpack(d_opt)

        if verb:
            print("  -- CG_Time_Joint step begin --")
            print("    grad_c physical :", self._stat(gc))
            print("    grad_a physical :", self._stat(ga))
            print(f"    bound-active components: {np.count_nonzero(active)}")
            print(f"    param scaling   : {self._use_param_scaling}")
            print(f"    c_scale         : {self._c_scale:.3e}")
            print(f"    alpha_scale     : {self._a_scale:.3e}")

            if self._use_param_scaling:
                print("    grad_c z-space  :", self._stat(gzc))
                print("    grad_a z-space  :", self._stat(gza))
                print("    dir_c z-space   :", self._stat(dzc))
                print("    dir_a z-space   :", self._stat(dza))

            print(f"    Phi0            : {f_before:.3e}")
            print(f"    beta_c          : {beta[0]:.3e}")
            print(f"    beta_alpha      : {beta[1]:.3e}")
            print(f"    beta source     : {beta_source}")
            print(f"    <g,d_phys>      : {gd0:.3e}")
            print("    dir_c physical  :", self._stat(dc))
            print("    dir_a physical  :", self._stat(da))

        if self._step_mode == "fixed":
            step = self._fixed_step_vector(d_phys, verb=verb)
            step_raw = step.copy()
            A = np.full((2, 2), np.nan, dtype=np.float64)
            b = np.full(2, np.nan, dtype=np.float64)
        else:
            step, step_raw, A, b = self._born_step_vector(
                fun,
                c,
                a,
                d_phys,
                verb=verb,
            )

        c_old = c.astype(np.float64, copy=True)
        a_old = a.astype(np.float64, copy=True)
        encoded = self._uses_encoding(fun)
        trial_gradient = None

        def evaluate(candidate_step):
            nonlocal trial_gradient
            c_img.array[...] = c_old + candidate_step[0] * dc
            a_img.array[...] = a_old + candidate_step[1] * da
            self._clip_inplace(c_img.array, a_img.array,
                               allow_negative_alpha=self._allow_negative_alpha)
            if hasattr(fun, "_cache"):
                fun._cache = None
            if not last and not encoded:
                trial_gradient = self._grad_joint(fun, c_img.array, a_img.array)
                return float(fun.last_misfit)
            return self._value(fun, c_img.array, a_img.array)

        steepest = not np.any(beta)
        if encoded and not self._check_encoded_step:
            candidate_c, candidate_a = c_old+step[0]*dc, a_old+step[1]*da
            accepted = bool(np.isfinite(step).all() and np.isfinite(candidate_c).all()
                            and np.isfinite(candidate_a).all())
            retries, f_after = 0, np.nan if accepted else f_before
            if accepted:
                c_img.array[...] = candidate_c; a_img.array[...] = candidate_a
                self._clip_inplace(c_img.array, a_img.array, allow_negative_alpha=self._allow_negative_alpha)
                self._sync_medium(fun, c_img.array, a_img.array)
                if hasattr(fun, '_cache'):fun._cache = None
                set_cached_misfit(fun,np.nan)
            else:step = np.zeros(2)
            if verb:print('    encoded update: skip objective acceptance; keep bounds/finite checks')
        else:
            step, f_after, retries, accepted = accept_step(
                step, f_before, evaluate,
                max_backtracks=6 if steepest else 2, verbose=verb,
            )
        self._stalled = (not accepted) and steepest and not encoded
        if not accepted:
            c_img.array[...] = c_old
            a_img.array[...] = a_old
            self._sync_medium(fun, c_img.array, a_img.array)
            if hasattr(fun, "_cache"):
                fun._cache = None
            set_cached_misfit(fun, f_before)

        if not last and not self._stalled:
            if encoded or not accepted:
                # The next gradient may draw new encodings. Its objective is
                # kept separate from the fixed-encoding acceptance value.
                g_new = self._grad_joint(fun, c_img.array, a_img.array)
            elif trial_gradient is not None:
                g_new = trial_gradient
            else:
                g_new = g_phys
        else:
            g_new = g_phys

        restart = retries > 0 or not accepted or self._direction_filter_fallback
        self._d_prev = None if restart else d_opt.copy()
        self._g_prev = None if restart else g_opt.copy()
        self._prev_c = c_old
        self._prev_a = a_old
        self._last_step = step.copy()
        step_c, step_a = map(float, step)

        self._rec["step_init"].append(step_raw.copy())
        self._rec["step"].append(step.copy())
        self._rec["born_A"].append(np.asarray(A, dtype=np.float64).copy())
        self._rec["born_b"].append(np.asarray(b, dtype=np.float64).copy())
        self._rec["beta"].append(beta.copy())
        self._rec["beta_c"].append(float(beta[0]))
        self._rec["beta_a"].append(float(beta[1]))
        self._rec["backtracks"].append(retries)
        self._rec["accepted"].append(accepted)
        self._rec["stalled"].append(self._stalled)
        self._rec["c_scale"].append(float(self._c_scale))
        self._rec["alpha_scale"].append(float(self._a_scale))

        self._rec["vel"].append(c_img.array.copy())
        self._rec["atten"].append(a_img.array.copy())
        self._rec["grad_c"].append(gc.copy())
        self._rec["grad_a"].append(ga.copy())
        self._rec["grad_z_c"].append(gzc.copy())
        self._rec["grad_z_a"].append(gza.copy())
        self._rec["search_c"].append(dc.copy())
        self._rec["search_a"].append(da.copy())
        self._rec["search_z_c"].append(dzc.copy())
        self._rec["search_z_a"].append(dza.copy())
        self._rec["misfit"].append([f_before, f_after])

        if self._viz is not None:
            if np.isnan(f_after):
                title = f"misfit: {f_before:.3e} -> None"
            else:
                title = f"misfit: {f_before:.3e} -> {f_after:.3e}"

            self._viz.update(
                vel_est=c_img.array,
                atten_est=a_img.array,
                grad=g_phys,
                search_dir=d_phys,
                title=title,
            )

        if verb:
            update_c = step_c * dc
            update_a = step_a * da

            dc_inf = float(np.max(np.abs(update_c)))
            da_inf = float(np.max(np.abs(update_a)))
            dx_inf = float(max(dc_inf, da_inf))

            print(f"    chosen step_c     = {step_c:.3e}")
            print(f"    chosen step_alpha = {step_a:.3e}")
            print(f"    delta|x|_inf      = {dx_inf:.3e}")
            print(f"    delta|c|_inf      = {dc_inf:.3e}")
            print(f"    delta|alpha|_inf  = {da_inf:.3e}")

            if np.isnan(f_after):
                print(f"    misfit: {f_before:.3e} -> None")
            else:
                print(f"    misfit: {f_before:.3e} -> {f_after:.3e}")

            print("  -- CG_Time_Joint step end --\n")

        # For a subsequent iteration, f_cur must correspond to g_new even if
        # its fresh encoding differs from the acceptance encoding above.
        return g_new, float(fun.last_misfit)

    # ---------------- solve ---------------- #
    def solve(
        self,
        fun: NonlinearLS,
        c0: ImageData,
        a0: ImageData,
        *,
        n_iter: int = 10,
        verbose: bool = True,
        prepare_next_gradient: bool = False,
    ) -> Tuple[ImageData, ImageData]:
        """Run joint PR-CG with the configured step mode."""
        if n_iter <= 0:
            return c0, a0
        if self._stalled:
            print("    stalled: review the setup and call clear_history() before restarting")
            return c0, a0

        if self._step_mode == "born":
            ge = self._get_gradient_evaluator(fun)
        else:
            ge = getattr(fun, "_ge", None)

        self._clip_inplace(c0.array, a0.array, allow_negative_alpha=self._allow_negative_alpha)

        # Initial joint gradient.
        # This should also cache residuals / encodings / forward wavefields
        # inside the gradient evaluator for the Born step.
        if prepare_next_gradient and self._uses_encoding(fun):
            raise ValueError("prepare_next_gradient requires a fixed non-encoded objective")
        prepared = self._prepared_gradient
        self._prepared_gradient = None
        g = take_prepared_gradient(prepared, fun, (c0.array, a0.array), kind="joint")
        prepared = None
        if g is None:
            g = self._grad_joint(fun, c0.array, a0.array)
        elif verbose:
            print("    reusing next gradient / forward / Born cache from preceding update")
        f_cur = float(fun.last_misfit)

        # self._d_prev = None
        # self._g_prev = None

        print("=" * 72)
        print(
            f"CG_Time_Joint (PR + {self._step_mode} step)  iter={n_iter}\n"
            f"misfit={f_cur:.3e} | ls_kind={self._ls_kind}\n"
            f"src_tol={self._src_tol:.3e}\n"
            f"average_over_last_encodings={self._average_over_last_encodings}\n"
            f"recompute_prev_grad_for_beta={self._recompute_prev_grad_for_beta}\n"
            f"delta={self._delta} | delta_c={self._delta_c} | delta_alpha={self._delta_a}\n"
            f"use_param_scaling={self._use_param_scaling}\n"
            f"c_scale={self._c_scale:.3e} | alpha_scale={self._a_scale:.3e}\n"
            f"gradient_evaluator="
            f"{ge.__class__.__name__ if ge is not None else None}"
        )

        it = self._progress.iter(
            range(1, n_iter + 1),
            total=n_iter,
            desc="CG_Time_Joint[c+alpha]",
            unit="iter",
        )

        for k in it:
            is_last = (k == n_iter) and not prepare_next_gradient

            if verbose:
                print(f"==== Iter {k}/{n_iter} ====")

            g, f_after = self._step(
                fun,
                c0,
                a0,
                g,
                f_before=f_cur,
                verb=verbose,
                last=is_last,
            )
            if self._stalled:
                print("    steepest-descent step rejected after six halvings -> stop (stalled, not converged)")
                break

            if not np.isnan(f_after):
                f_cur = float(f_after)

            if hasattr(it, "set_postfix"):
                try:
                    it.set_postfix(
                        {
                            "Phi": f"{f_cur:.3e}",
                            "step_c": f"{float(self._last_step[0]):.2e}",
                            "step_a": f"{float(self._last_step[1]):.2e}",
                        }
                    )
                except Exception:
                    pass

        if prepare_next_gradient and not self._stalled:
            self._prepared_gradient = prepare_gradient(fun, g, (c0.array, a0.array), kind="joint")
        return c0, a0

    # ---------------- records ---------------- #
    def get_record(self) -> Dict[str, np.ndarray]:
        rec_out: Dict[str, np.ndarray] = {}

        if self._rec["vel"]:
            rec_out["vel"] = np.stack(self._rec["vel"], axis=2)
            rec_out["atten"] = np.stack(self._rec["atten"], axis=2)

            rec_out["grad_c"] = np.stack(self._rec["grad_c"], axis=2)
            rec_out["grad_a"] = np.stack(self._rec["grad_a"], axis=2)
            rec_out["grad_z_c"] = np.stack(self._rec["grad_z_c"], axis=2)
            rec_out["grad_z_a"] = np.stack(self._rec["grad_z_a"], axis=2)

            rec_out["search_c"] = np.stack(self._rec["search_c"], axis=2)
            rec_out["search_a"] = np.stack(self._rec["search_a"], axis=2)
            rec_out["search_z_c"] = np.stack(self._rec["search_z_c"], axis=2)
            rec_out["search_z_a"] = np.stack(self._rec["search_z_a"], axis=2)

            rec_out["misfit"] = np.stack(self._rec["misfit"], axis=1)

            # shape: (n_iter, 2)
            rec_out["step"] = np.stack(self._rec["step"], axis=0)
            rec_out["step_init"] = np.stack(self._rec["step_init"], axis=0)

            # shape: (n_iter, 2, 2), (n_iter, 2)
            rec_out["born_A"] = np.stack(self._rec["born_A"], axis=0)
            rec_out["born_b"] = np.stack(self._rec["born_b"], axis=0)

            rec_out["beta"] = np.asarray(self._rec["beta"], dtype=float).reshape(-1, 2)
            rec_out["c_scale"] = np.array(self._rec["c_scale"], dtype=float)
            rec_out["alpha_scale"] = np.array(self._rec["alpha_scale"], dtype=float)
        else:
            rec_out["vel"] = np.empty((0,))
            rec_out["atten"] = np.empty((0,))

            rec_out["grad_c"] = np.empty((0,))
            rec_out["grad_a"] = np.empty((0,))
            rec_out["grad_z_c"] = np.empty((0,))
            rec_out["grad_z_a"] = np.empty((0,))

            rec_out["search_c"] = np.empty((0,))
            rec_out["search_a"] = np.empty((0,))
            rec_out["search_z_c"] = np.empty((0,))
            rec_out["search_z_a"] = np.empty((0,))

            rec_out["misfit"] = np.empty((2, 0))
            rec_out["step"] = np.empty((0, 2), dtype=float)
            rec_out["step_init"] = np.empty((0, 2), dtype=float)
            rec_out["born_A"] = np.empty((0, 2, 2), dtype=float)
            rec_out["born_b"] = np.empty((0, 2), dtype=float)
            rec_out["beta"] = np.empty((0, 2), dtype=float)
            rec_out["c_scale"] = np.empty((0,), dtype=float)
            rec_out["alpha_scale"] = np.empty((0,), dtype=float)

        for key in ("beta_c", "beta_a", "backtracks", "accepted", "stalled"):
            rec_out[key] = np.asarray(self._rec[key])
        return rec_out

    def save_record(self, filename: str) -> None:
        rec = self.get_record()
        np.savez(filename, **rec)
        print(f"Record saved to {filename}")

    def clear_history(self) -> None:
        """Reset CG directions and stall state without discarding records."""
        self._d_prev = None
        self._g_prev = None
        self._prev_c = None
        self._prev_a = None
        self._last_step = np.array([_STEP_FALLBACK, _STEP_FALLBACK], dtype=float)
        self._prepared_gradient = None
        self._stalled = False

    def reset(self) -> None:
        self.clear_history()
        for k in self._rec:
            self._rec[k].clear()
