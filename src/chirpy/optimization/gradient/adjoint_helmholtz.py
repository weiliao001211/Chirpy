from __future__ import annotations
import time
import numpy as np
from typing import Callable, Optional
from chirpy.optimization.gradient.base import GradientEvaluator
from chirpy.optimization.operator.helmholtz import HelmholtzOperator


_INTERNAL_C_UPDATE_KIND = "_internal_slowness_for_c"


class HelmholtzAdjointGrad(GradientEvaluator):
    """
    Adjoint-state gradient evaluator for single-frequency Helmholtz FWI.

    External optimization variables now follow the same convention as the
    time-domain code:

        kind="c":
            m is sound speed, unit m/s.

        kind="alpha":
            m is alpha_coeff, unit dB / (MHz^y cm).

    Internally, HelmholtzOperator converts the external medium to the internal
    Helmholtz model

        m_internal stores s + i*alpha0, where alpha0 is positive.
        The Helmholtz sign convention is applied inside the solver/kernel.

    where

        s = 1 / c
        alpha0 has unit Np / (rad/s)^y / m.

    Parameters
    ----------
    op : HelmholtzOperator
    deriv_fn : Callable[[m_internal, op], K], optional
        Optional custom sensitivity kernel K(x). If not provided, the kernel
        is selected automatically from the operator attenuation model and kind.
    source_estimation : bool, default True
        If True, estimate one complex source correction per active Tx/frequency
        using least squares, residual = a_s F_s - d_s. If False, use the
        source amplitude already built into the operator and residual = F_s - d_s.
    use_stencil_mass : bool, default True
        If True, apply the adjoint 9-point k2 mass weighting used by the
        optimized Helmholtz stencil before forming the gradient correlation.
        This makes the discrete gradient consistent with HelmholtzSolver's
        9-point k2 interpolation. Set False only for legacy/local-diagonal tests.

    Notes
    -----
    For kind="alpha", the returned gradient is with respect to external
    alpha_coeff in dB/(MHz^y cm), not internal alpha0.
    """

    def __init__(
            self,
            op: HelmholtzOperator,
            *,
            deriv_fn: Callable[[np.ndarray, HelmholtzOperator], np.ndarray] | None = None,
            source_estimation: bool = True,
            use_stencil_mass: bool = True,
    ):
        # No deriv_fn passed into base — override evaluate() directly
        super().__init__(deriv_fn=None)
        self.attach_operator(op)
        self._op = op

        # Keep custom kernel support. If deriv_fn is provided, it is used as-is
        # and the old _atten_phase multiplication is preserved for compatibility.
        self._custom_deriv_fn = deriv_fn
        self._use_source_estimation = bool(source_estimation)
        self._use_stencil_mass = bool(use_stencil_mass)

        self._last_residuals_for_born: Optional[np.ndarray] = None

        print(
            "[HelmholtzAdjointGrad] Init → "
            f"source_estimation={self._use_source_estimation}, "
            f"use_stencil_mass={self._use_stencil_mass}, "
            f"custom_deriv_fn={self._custom_deriv_fn is not None}"
        )

    # ------------------------------------------------------------------ #
    # small helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _stat(arr: np.ndarray) -> str:
        a = np.abs(np.asarray(arr).ravel())
        if a.size == 0:
            return "RMS=0.000e+00 |max|=0.000e+00"
        return f"RMS={np.sqrt((a * a).mean()):.3e} |max|={a.max():.3e}"

    @staticmethod
    def _is_no_dispersion(alpha_mode: object) -> bool:
        if alpha_mode is None:
            return False
        value = getattr(alpha_mode, "value", None)
        if value is not None:
            mode = str(value).lower()
        else:
            mode = str(alpha_mode).lower()
        return mode == "no_dispersion" or mode.endswith(".no_dispersion") or "no_dispersion" in mode

    @staticmethod
    def _alpha_db_to_internal_scale(op: HelmholtzOperator) -> float:
        """
        Chain-rule factor:

            d alpha0_internal / d alpha_coeff_db

        where external alpha_coeff_db has unit dB/(MHz^y cm), and internal
        alpha0 has unit Np/(rad/s)^y/m.
        """
        if op._cache is not None:
            y = float(getattr(op._cache, "alpha_unit_power", getattr(op._cache, "alpha_power", 1.0)))
        else:
            y = float(op._alpha_unit_power())

        return float(
            np.log(10.0)
            / 20.0
            * 100.0
            / ((2.0 * np.pi * 1e6) ** y)
        )

    def _normalize_kind(self, kind: Optional[str], model: np.ndarray | None = None) -> str:
        """
        Normalize requested gradient kind.

        New interface:
            kind="c"     : external sound speed c.
            kind="alpha" : external alpha_coeff in dB/(MHz^y cm).

        Backward compatibility:
            complex models use internal "s" or "alpha0", selected by
            op._atten_phase. Real models use external "c" or "alpha".
            otherwise use "c".
        """
        if kind is None:
            if model is not None and np.iscomplexobj(np.asarray(model)):
                return "alpha0" if bool(self._op._atten_phase) else "s"

            if bool(self._op._atten_phase):
                return "alpha"

            return "c"

        k = str(kind).lower()

        if k == _INTERNAL_C_UPDATE_KIND:
            return _INTERNAL_C_UPDATE_KIND

        if k in {"c", "vel", "velocity", "sound_speed", "sound-speed", "real"}:
            return "c"

        if k in {"alpha", "alpha_coeff", "atten", "attenuation", "imag"}:
            return "alpha"

        if k in {"s", "slow", "slowness", "m_real"}:
            return "s"

        if k in {"alpha0", "alpha_internal", "m_imag"}:
            return "alpha0"

        raise ValueError(
            "`kind` must be one of 'c'/'sound_speed', 'alpha'/'alpha_coeff', "
            "'s'/'slowness', or 'alpha0'. "
            f"Got kind={kind!r}."
        )

    def _ensure_forward(
            self,
            model: np.ndarray,
            *,
            kind: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Ensure the operator cache is built for the requested external/internal
        model and return (predicted_data, internal_model).
        """
        if kind == "c":
            pred = self._op.forward(model, kind="c")
        elif kind == _INTERNAL_C_UPDATE_KIND:
            pred = self._op.forward(model, kind=_INTERNAL_C_UPDATE_KIND)
        elif kind == "alpha":
            pred = self._op.forward(model, kind="alpha")
        elif kind in {"s", "alpha0"}:
            arr = np.asarray(model)
            if np.iscomplexobj(arr):
                pred = self._op.forward(arr, kind=None)
            else:
                raise ValueError(
                    f"kind={kind!r} requires a complex internal model when used directly."
                )
        else:
            raise ValueError(f"Unsupported kind={kind!r}.")

        m_internal = self._op.get_field("model")
        return pred, m_internal

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def evaluate(
            self,
            model: np.ndarray,
            data: np.ndarray,
            kind: Optional[str] = None,
    ) -> np.ndarray:
        """
        Compute the adjoint-state gradient.

        Parameters
        ----------
        model:
            kind="c"     : sound speed, unit m/s.
            kind="alpha" : alpha_coeff, unit dB/(MHz^y cm).
            kind="s"/"alpha0" are kept only for low-level compatibility.

        data:
            Observed frequency-domain data on active receivers, shape (Tx,Rx).

        kind:
            "c" or "alpha" for the new external interface.
        """
        kind_eff = self._normalize_kind(kind, model)
        display_kind = "c" if kind_eff == _INTERNAL_C_UPDATE_KIND else kind_eff
        print(
            "[HelmholtzAdjointGrad] evaluate() — "
            f"source_estimation={self._use_source_estimation}, "
            f"kind={display_kind}"
        )

        t0 = time.time()

        pred, m_internal = self._ensure_forward(model, kind=kind_eff)
        WF = self._op.get_field("WF")  # (ny, nx, Tx)

        obs = np.asarray(data, dtype=np.complex128)
        if obs.shape != pred.shape:
            raise ValueError(
                f"Observed data shape mismatch: got {obs.shape}, expect {pred.shape}."
            )

        if self._custom_deriv_fn is None:
            K = self._external_deriv_fn(m_internal, self._op, kind_eff)
            apply_old_atten_phase = False
        else:
            # Backward-compatible path for externally supplied kernels.
            K = self._custom_deriv_fn(m_internal, self._op)  # (ny, nx)
            apply_old_atten_phase = bool(self._op._atten_phase)

        VS = K[..., None] * WF  # (ny, nx, Tx)

        ny, nx, n_tx = VS.shape
        ADJ_SRC = np.zeros_like(VS)
        if self._use_source_estimation:
            scaling = np.zeros((n_tx,), np.complex128)
        else:
            scaling = np.ones((n_tx,), np.complex128)

        residual = np.zeros_like(pred, dtype=np.complex128)

        for s in range(n_tx):
            idx = np.where(self._op._mask[s])[0]
            if idx.size:
                sim = WF[:, :, s].ravel(order="F")[self._op._gid[idx]]

                if self._use_source_estimation:
                    scaling[s] = np.vdot(sim, obs[s, idx]) / (
                        np.vdot(sim, sim) + 1e-30
                    )

                res_s = scaling[s] * sim - obs[s, idx]
                residual[s, idx] = res_s

                ys, xs = np.unravel_index(self._op._gid[idx], (ny, nx), order="F")
                ADJ_SRC[ys, xs, s] = res_s

        # cache scaling and residuals for Born/diagnostics
        self._op._cache.scaling = scaling  # type: ignore
        self._last_residuals_for_born = residual.copy()

        ADJ_WV, _ = self._op.adjoint(ADJ_SRC)

        # correlation to form gradient
        grad = np.empty((ny, nx, n_tx), np.float64)
        sgn = np.sign(self._op._sign)

        for s in range(n_tx):
            vsrc = VS[:, :, s] * scaling[s]

            # Only preserve the old phase hack when a custom deriv_fn is supplied.
            # The built-in kernels already include the correct alpha phase and
            # chain-rule scaling for external variables.
            if apply_old_atten_phase:
                vsrc = 1j * sgn * vsrc

            if self._use_stencil_mass:
                lam = self._apply_k2_mass_adjoint_to_lambda(
                    ADJ_WV[:, :, s],
                    self._op,
                )
            else:
                lam = ADJ_WV[:, :, s]

            grad[:, :, s] = -np.real(np.conj(vsrc) * lam)

        g_out = grad.sum(axis=2)

        t1 = time.time()
        print(
            "[HelmholtzAdjointGrad] evaluate() done : "
            f"|g| {self._stat(g_out)} | "
            f"res {self._stat(residual)} | "
            f"done in {t1 - t0:.2f}s"
        )

        return g_out

    gradient = evaluate

    def directional_data_perturbation(
            self,
            m: np.ndarray,
            direction: np.ndarray,
            *,
            kind: str,
            return_per_encoding: bool = False,
    ) -> np.ndarray:
        """
        Compute directional data perturbation J d for Born closed-form step.

        This mirrors the time-domain optimizer interface.  The optimizer should
        call this method instead of constructing Born sources itself.

        When source estimation is enabled, return the exact directional
        derivative of the source-estimated predicted data:

            d(a_s F_s)[d] = a_s J_s d + da_s[d] F_s.

        Parameters
        ----------
        m:
            Current external model:
                kind="c"     : sound speed, unit m/s.
                kind="alpha" : alpha_coeff, unit dB/(MHz^y cm).

        direction:
            Search direction in the same external units as m.

        kind:
            "c" or "alpha".

        return_per_encoding:
            Kept for API compatibility with time-domain CG.  Frequency-domain
            non-encoding path returns a single Tx×Rx array.
        """
        kind_eff = self._normalize_kind(kind, m)
        display_kind = "c" if kind_eff == _INTERNAL_C_UPDATE_KIND else kind_eff

        print(
            "[HelmholtzAdjointGrad] directional_data_perturbation() — "
            f"kind={display_kind}, return_per_encoding={return_per_encoding}"
        )

        t0 = time.time()

        pred, m_internal = self._ensure_forward(m, kind=kind_eff)

        WF = self._op.get_field("WF")
        if self._custom_deriv_fn is None:
            K = self._external_deriv_fn(m_internal, self._op, kind_eff)
        else:
            K = self._custom_deriv_fn(m_internal, self._op)
            if bool(self._op._atten_phase):
                K = 1j * np.sign(self._op._sign) * K

        ny, nx, n_tx = WF.shape
        d = np.asarray(direction, dtype=np.float64)

        if d.shape != (ny, nx):
            raise ValueError(
                f"direction shape mismatch: got {d.shape}, expect {(ny, nx)}."
            )

        local_pert_src = (K[..., None] * WF) * d.reshape(ny, nx, 1)

        if self._use_stencil_mass:
            pert_src = self._op.apply_k2_mass_to_source(local_pert_src)
        else:
            pert_src = local_pert_src

        # Unscaled simulated-data perturbation:
        #
        #     delta_f = J_f d.
        #
        # Source estimation is handled below because its optimal complex
        # coefficient also changes with the model.
        delta_f = self._op.linearized_forward_from_source(
            pert_src,
            scaling=None,
        )

        if not self._use_source_estimation:
            delta_d = delta_f
        else:
            if self._op._cache is None:
                raise RuntimeError("forward() must be called first")

            scaling = getattr(self._op._cache, "scaling", None)
            if scaling is None:
                raise RuntimeError(
                    "Source scaling is unavailable. evaluate() must be called "
                    "before directional_data_perturbation()."
                )

            residual = self._last_residuals_for_born
            if residual is None:
                raise RuntimeError(
                    "Source-estimated residuals are unavailable. evaluate() must "
                    "be called before directional_data_perturbation()."
                )

            scaling = np.asarray(scaling, dtype=np.complex128).reshape(-1)
            residual = np.asarray(residual, dtype=np.complex128)

            if scaling.size != n_tx:
                raise ValueError(
                    f"scaling length mismatch: got {scaling.size}, expect {n_tx}."
                )

            if residual.shape != pred.shape:
                raise ValueError(
                    f"residual shape mismatch: got {residual.shape}, "
                    f"expect {pred.shape}."
                )

            delta_d = np.zeros_like(delta_f, dtype=np.complex128)

            for s in range(n_tx):
                idx = np.where(self._op._mask[s])[0]
                if idx.size == 0:
                    continue

                f_s = np.asarray(pred[s, idx], dtype=np.complex128)
                q_s = np.asarray(delta_f[s, idx], dtype=np.complex128)
                r_s = np.asarray(residual[s, idx], dtype=np.complex128)
                a_s = complex(scaling[s])

                ff = float(np.vdot(f_s, f_s).real) + 1e-30

                # For
                #
                #     a_s = <F_s, d_s> / <F_s, F_s>,
                #     r_s = a_s F_s - d_s,
                #
                # the exact directional derivative of a_s is
                #
                #     da_s[d] =
                #         -( <J_s d, r_s> + a_s <F_s, J_s d> )
                #         / <F_s, F_s>.
                da_s = -(
                    np.vdot(q_s, r_s)
                    + a_s * np.vdot(f_s, q_s)
                ) / ff

                # Exact reduced/source-estimated Jacobian-vector product:
                #
                #     J_red d = a_s J_s d + da_s[d] F_s.
                delta_d[s, idx] = a_s * q_s + da_s * f_s

        t1 = time.time()
        print(
            "[HelmholtzAdjointGrad] directional_data_perturbation() done : "
            f"Jd {self._stat(delta_d)} | done in {t1 - t0:.2f}s"
        )

        return delta_d

    # ------------------------------------------------------------------ #
    # k2 mass adjoint
    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_k2_mass_adjoint_to_lambda(
            lam: np.ndarray,
            op: HelmholtzOperator,
    ) -> np.ndarray:
        """
        Apply the adjoint of the optimized 9-point k2 mass interpolation.

        HelmholtzSolver's matrix does not use a purely local C*k2*u term.
        The k2 value at node j contributes to the center row, four axial
        neighbor rows, and four diagonal neighbor rows with weights
        (1-d-e), d/4, and e/4.  Therefore the discrete adjoint-state
        gradient must correlate K*u with M^H*lambda rather than lambda.
        """
        if op._cache is None:
            raise RuntimeError("forward() must be called first")

        HS = op._cache.HS
        d = float(HS.d)
        e = float(HS.e)

        L = np.asarray(lam, dtype=np.complex128)
        if L.ndim != 2:
            raise ValueError(
                "_apply_k2_mass_adjoint_to_lambda expects a 2-D adjoint field, "
                f"got shape {L.shape}."
            )

        # Transpose of the interior-row restriction in the Born source.
        # Adjoint boundary values can be nonzero even though forward ones
        # vanish, since the matrix's boundary equations are identity rows.
        L = L.copy()
        L[[0, -1], :] = 0
        L[:, [0, -1]] = 0

        out = (1.0 - d - e) * L.copy()

        # Axial neighbors.  This matches the y,x array convention used by
        # HelmholtzSolver while preserving the previously FD-validated indexing.
        out[1:, :] += (d / 4.0) * L[:-1, :]
        out[:-1, :] += (d / 4.0) * L[1:, :]
        out[:, 1:] += (d / 4.0) * L[:, :-1]
        out[:, :-1] += (d / 4.0) * L[:, 1:]

        # Diagonal neighbors.
        out[1:, 1:] += (e / 4.0) * L[:-1, :-1]
        out[1:, :-1] += (e / 4.0) * L[:-1, 1:]
        out[:-1, 1:] += (e / 4.0) * L[1:, :-1]
        out[:-1, :-1] += (e / 4.0) * L[1:, 1:]

        return out

    # ------------------------------------------------------------------ #
    # sensitivity kernels
    # ------------------------------------------------------------------ #
    @staticmethod
    def _external_deriv_fn(
            model_internal: np.ndarray,
            op: HelmholtzOperator,
            kind: str,
    ) -> np.ndarray:
        """
        Sensitivity kernel with respect to the external optimization variable.

        kind="c":
            K = PML * d(k^2)/dc

        kind="alpha":
            K = PML * d(k^2)/d(alpha_coeff_db)
              = PML * d(k^2)/d(alpha0) * d(alpha0)/d(alpha_coeff_db)

        kind="s" and kind="alpha0" are internal compatibility modes.
        """
        if kind == _INTERNAL_C_UPDATE_KIND:
            return HelmholtzAdjointGrad._default_deriv_fn(
                model_internal,
                op,
                kind="s",
            )

        if kind == "c":
            return HelmholtzAdjointGrad._default_deriv_fn(
                model_internal,
                op,
                kind="c",
            )

        if kind == "alpha":
            K_alpha0 = HelmholtzAdjointGrad._default_deriv_fn(
                model_internal,
                op,
                kind="alpha",
            )
            return K_alpha0 * HelmholtzAdjointGrad._alpha_db_to_internal_scale(op)

        if kind == "s":
            return HelmholtzAdjointGrad._default_deriv_fn(
                model_internal,
                op,
                kind="s",
            )

        if kind == "alpha0":
            return HelmholtzAdjointGrad._default_deriv_fn(
                model_internal,
                op,
                kind="alpha",
            )

        raise ValueError(f"Unsupported kind={kind!r}.")

    @staticmethod
    def _default_deriv_fn(
            model: np.ndarray,
            op: HelmholtzOperator,
            kind: str = "s",
    ) -> np.ndarray:
        """
        Internal sensitivity kernel K(x) = PML * ∂k²/∂parameter.

        For linear model:
            k² = omega² * (s + i*sign*alpha0)²

            K_s      = PML * 2*omega²*(s + i*alpha0)
            K_alpha0 = PML * 2*i*sign*omega²*(s + i*sign*alpha0)

        For power-law model:
            full (default):
                k² = (omega*s + alpha0*B*omega^y)²
            first_order (legacy):
                k² = omega²*s² + 2*alpha0*s*B*omega^(y+1)

            B = i*sign                           if alpha_mode="no_dispersion"
            B = tan(pi*y/2) + i*sign             otherwise

            K_s      = PML * [2*omega²*s + 2*alpha0*B*omega^(y+1)]
                for both choices, because the alpha0² term is independent of s.
            K_alpha0 = PML * [2*s*B*omega^(y+1)
                              + 2*alpha0*B²*omega^(2*y)]   for full
            K_alpha0 = PML * [2*s*B*omega^(y+1)]           for first_order

        For sound speed c:
            s = 1/c
            ∂/∂c = ∂/∂s * (-1/c²) = ∂/∂s * (-s²)
        """
        freq = op.get_field("freq")
        omega = 2.0 * np.pi * freq
        pml = op.get_field("PML")

        s = np.real(model)
        alpha_param = np.imag(model)

        attenuation_model = getattr(op._cache, "attenuation_model", "linear")
        alpha_power = getattr(op._cache, "alpha_power", 1.0)
        alpha_mode = getattr(op._cache, "alpha_mode", None)

        attenuation_model = str(attenuation_model).lower()

        atten_sign = float(np.sign(op._sign))
        if atten_sign == 0.0:
            atten_sign = 1.0

        if attenuation_model == "linear":
            # model stores positive alpha0 in imag(model); signConvention
            # determines the imaginary attenuation sign in the Helmholtz
            # equation, matching the original linear implementation.
            z = s + 1j * atten_sign * alpha_param

            K_s = pml * (2.0 * (omega ** 2) * z)

            if kind == "s":
                return K_s

            if kind == "alpha":
                return 1j * atten_sign * K_s

            if kind == "c":
                return -(s ** 2) * K_s

            raise ValueError(f"Unsupported kind={kind!r} for linear model.")

        if attenuation_model == "power_law":
            # model stores positive alpha0 in imag(model).  The dispersive
            # real part is independent of signConvention; the imaginary
            # attenuation part follows signConvention.
            alpha0 = alpha_param
            y_power = float(alpha_power)
            # Caches from before this option used the first-order formula.
            # New operators always record the solver's actual selection.
            k2_mode = getattr(op._cache, "power_law_k2", "first_order")
            if k2_mode not in {"full", "first_order"}:
                raise ValueError("`power_law_k2` must be 'full' or 'first_order'.")

            if HelmholtzAdjointGrad._is_no_dispersion(alpha_mode):
                disp = 0.0
            else:
                if np.isclose(y_power, 1.0):
                    raise ValueError(
                        "alpha_power y=1 is singular for the KK tan(pi*y/2) term. "
                        "Use alpha_mode='no_dispersion' or implement the special y=1 KK relation."
                    )
                disp = np.tan(np.pi * y_power / 2.0)

            B = disp + 1j * atten_sign
            omega_y1 = omega ** (y_power + 1.0)

            K_s = pml * (
                2.0 * (omega ** 2) * s
                + 2.0 * alpha0 * B * omega_y1
            )

            if kind == "s":
                return K_s

            if kind == "alpha":
                d_k2_dalpha0 = 2.0 * s * B * omega_y1
                if k2_mode == "full":
                    d_k2_dalpha0 = d_k2_dalpha0 + (
                        2.0 * alpha0 * (B ** 2) * (omega ** (2.0 * y_power))
                    )
                return pml * d_k2_dalpha0

            if kind == "c":
                return -(s ** 2) * K_s

            raise ValueError(f"Unsupported kind={kind!r} for power_law model.")

        raise ValueError(f"Unknown attenuation_model: {attenuation_model!r}")

    def set_residual_callback(self, fn: Callable[[np.ndarray], float]) -> None:
        """Optional hook used by some Function wrappers; not needed here."""
        self._res_cb = fn  # store for compatibility; not used in this class
