"""
chirpy.optimization.operator.helmholtz
==========================================

Single-frequency operator that wraps an internal
:pyclass:`functions.HelmholtzSolver`.

External code should **only** interact with the Helmholtz solver via the following interfaces:

* ``forward(m, kind=...)`` - Produces simulated complex Tx x Rx data F(m)
* ``solve(src, adjoint=False)`` - Solves forward or adjoint wave equation for arbitrary source
* ``get_field(key)`` - Read-only access to cache:
  ``WF`` ``VSRC`` ``scaling`` ``obs_data``
  ``PML`` ``V`` ``freq`` ``k`` ``k2`` ``source_amplitude`` ``stencil_vmin`` ``stencil_vmax``
  ``power_law_k2`` (``"full"`` or ``"first_order"`` for power-law attenuation)

Deprecated interfaces ``residual`` / ``backproj`` have been removed;
their functionality is now part of
:pyclass:`NonlinearLS` and :pyclass:`HelmholtzAdjointGrad`.
"""

from __future__ import annotations
import numpy as np
from types import SimpleNamespace
from chirpy.data import AcquisitionData
from chirpy.optimization.operator.base import Operator
from chirpy.optimization.operator.functions.HelmholtzSolver import (
    HelmholtzSolver,
)  # internal only
from chirpy.utils.progress import Progress, ProgressConfig
from chirpy.geometry import GeometryConfigurator


_INTERNAL_C_UPDATE_KIND = "_internal_slowness_for_c"


class HelmholtzOperator(Operator):
    """Forward/adjoint Helmholtz operator for one discrete frequency.

    For attenuation_model="power_law", power_law_k2="full" (default)
    squares the complete complex wavenumber. Use "first_order" to retain
    the legacy coefficient with the alpha0-squared term omitted.
    This option does not change attenuation_model="linear".
    """

    # ------------------------------------------------------------------ #
    def __init__(
        self,
        data: AcquisitionData | None = None,
        geom_config: GeometryConfigurator | None = None,
        f_idx: int | None = None,
        *,
        freq: float | None = None,
        sign_conv: int,
        pml_alpha: float,
        pml_size: float,
        use_gpu: bool = False,
        progress: Progress | None = None,
        medium_params: dict | None = None,
        attenuation_model: str = "linear",  # linear / power_law
        alpha_power: float = 1.0,
        alpha_mode: str | None = None,      # None / no_dispersion
        source_amplitude: complex | np.ndarray | None = None,
        source_spectrum: complex | np.ndarray | None = None,
        stencil_vmin: float | None = None,
        stencil_vmax: float | None = None,
        power_law_k2: str = "full",
    ):

        if geom_config is None:
            if data is None:
                raise ValueError("Either geom_config or data must be provided.")
            geom = GeometryConfigurator(data.grid, data.tx_array)
        else:
            geom = geom_config

        self._geom = geom

        if freq is not None:
            self._freq = float(freq)
        else:
            if f_idx is None or data is None or not hasattr(data, "freqs"):
                raise ValueError(
                    "Either `freq` must be provided, or `data` with `freqs` and `f_idx`."
                )
            self._freq = float(data.freqs[f_idx])

        self._sign = int(sign_conv)
        self._a0 = float(pml_alpha)
        self._L_PML = float(pml_size)

        self._attenuation_model = str(attenuation_model).lower()
        self._power_law_k2 = str(power_law_k2).strip().lower()

        if self._attenuation_model not in {"linear", "power_law"}:
            raise ValueError("`attenuation_model` must be either 'linear' or 'power_law'.")
        if self._power_law_k2 not in {"full", "first_order"}:
            raise ValueError("`power_law_k2` must be 'full' or 'first_order'.")

        # --- geometry / indexing via GeometryConfigurator ------------- #
        tx_keep = self._geom.get_tx_elem_indices()
        rx_lin_idx = self._geom.get_rx_lin_idx()
        mask = self._geom.get_elem_mask()

        tx_roles = self._geom.get_tx_role_indices()
        rx_roles = self._geom.get_rx_role_indices()

        self._x_idx, self._y_idx = self._geom.get_tx_grid_indices()

        if data is not None and data.array is not None and f_idx is not None:
            rec_f = self._resolve_observed_data(data.array, f_idx, tx_roles, rx_roles)
        else:
            rec_f = None

        self._tx_keep = tx_keep
        self._mask = mask
        self._gid = rx_lin_idx
        self._REC_f = rec_f

        img_grid = self._geom.grid
        self.ny, self.nx = img_grid.shape
        self._xi, self._yi = img_grid.xi, img_grid.yi
        self.n_tx, self.n_rx = mask.shape

        # --- medium ---------------------------------------------------- #
        med = dict(medium_params or {})
        c0 = 1500.0

        med.setdefault(
            "sound_speed",
            np.full((self.ny, self.nx), c0, np.float32),
        )
        med.setdefault(
            "alpha_coeff",
            np.zeros((self.ny, self.nx), np.float32),
        )
        med.setdefault("alpha_power", alpha_power)
        if alpha_mode is not None:
            med.setdefault("alpha_mode", alpha_mode)
        else:
            med.setdefault("alpha_mode", None)

        self._alpha_power = float(med.get("alpha_power", alpha_power))
        self._alpha_mode = med.get("alpha_mode", alpha_mode)

        if self._alpha_mode not in {None, "no_dispersion"}:
            raise ValueError("`alpha_mode` must be None or 'no_dispersion'.")

        if (
            self._attenuation_model == "power_law"
            and self._alpha_mode != "no_dispersion"
            and np.isclose(self._alpha_power, 1.0)
        ):
            raise ValueError(
                "alpha_power y=1 is singular for the KK tan(pi*y/2) term. "
                "Use alpha_mode='no_dispersion' or implement the special y=1 KK relation."
            )

        self.model_c = self._coerce_medium_array(
            med.get("sound_speed"),
            name="sound_speed",
            dtype=np.float32,
        )
        self.model_a = self._coerce_medium_array(
            med.get("alpha_coeff"),
            name="alpha_coeff",
            dtype=np.float32,
        )

        self.medium = SimpleNamespace(
            sound_speed=self.model_c,
            alpha_coeff=self.model_a,
            alpha_power=self._alpha_power,
            alpha_mode=self._alpha_mode,
        )

        if source_amplitude is not None and source_spectrum is not None:
            raise ValueError(
                "Provide only one of source_amplitude or source_spectrum. "
                "They are aliases for the complex source value at this frequency."
            )
        self._source_input = source_amplitude if source_amplitude is not None else source_spectrum

        self._stencil_vmin = None if stencil_vmin is None else float(stencil_vmin)
        self._stencil_vmax = None if stencil_vmax is None else float(stencil_vmax)

        if (
            self._stencil_vmin is not None
            and self._stencil_vmax is not None
            and self._stencil_vmin > self._stencil_vmax
        ):
            raise ValueError("stencil_vmin must be <= stencil_vmax.")

        self._source_amplitude = self._normalize_source_amplitude(self._source_input)

        self._cache: SimpleNamespace | None = None
        self._atten_phase = False

        self.canUseGPU = use_gpu
        self._progress = progress or Progress(ProgressConfig(enabled=False))

        medium_info = ", ".join(
            [
                self._format_medium_param("sound_speed", self.model_c),
                self._format_medium_param("alpha_coeff", self.model_a),
                self._format_medium_param("alpha_power", self._alpha_power),
                self._format_medium_param("alpha_mode", self._alpha_mode),
            ]
        )

        source_info = (
            "source=unit_point"
            if self._source_input is None
            else "source=custom"
        )

        print(
            "[HelmholtzOperator] Init → "
            f"Tx={self.n_tx}, Rx={self.n_rx}, f={self._freq / 1e6:.3f}MHz, "
            f"grid=({self.ny}×{self.nx}), "
            f"pml={self._L_PML:.3e}m, pml_alpha={self._a0:.3e}, "
            f"attenuation_model={self._attenuation_model}, "
            f"power_law_k2={self._power_law_k2}, "
            f"alpha_unit_power={self._alpha_unit_power():.6g}, "
            f"alpha_mode={self._alpha_mode!r}, "
            f"gpu={self.canUseGPU}, "
            f"{source_info}, "
            f"medium=({medium_info})"
        )

    # ------------------------------------------------------------------ #
    # public helpers
    # ------------------------------------------------------------------ #

    def _coerce_medium_array(
        self,
        value,
        *,
        name: str,
        dtype=np.float32,
    ) -> np.ndarray:
        arr = np.asarray(value, dtype=dtype)

        if arr.ndim == 0:
            return np.full((self.ny, self.nx), float(arr), dtype=dtype)

        if arr.shape != (self.ny, self.nx):
            raise ValueError(
                f"{name} shape mismatch: got {arr.shape}, expect {(self.ny, self.nx)}."
            )

        return arr.astype(dtype, copy=True)

    @staticmethod
    def _format_medium_param(name: str, value) -> str:
        if value is None:
            return f"{name}=None"

        if isinstance(value, str):
            return f"{name}={value!r}"

        arr = np.asarray(value)

        if arr.ndim == 0:
            return f"{name}={float(arr):.6e}"

        return (
            f"{name}: shape={arr.shape}, "
            f"min={float(np.min(arr)):.6e}, "
            f"max={float(np.max(arr)):.6e}"
        )

    def _alpha_unit_power(self) -> float:
        if self._attenuation_model == "power_law":
            return float(self._alpha_power)
        return 1.0

    @staticmethod
    def alpha_db_to_internal(alpha_db: np.ndarray, y: float) -> np.ndarray:
        return (
            np.asarray(alpha_db, dtype=np.float64)
            * np.log(10.0)
            / 20.0
            * 100.0
            / ((2.0 * np.pi * 1e6) ** float(y))
        )

    @staticmethod
    def alpha_internal_to_db(alpha0: np.ndarray, y: float) -> np.ndarray:
        return (
            np.asarray(alpha0, dtype=np.float64)
            * ((2.0 * np.pi * 1e6) ** float(y))
            / 100.0
            * 20.0
            / np.log(10.0)
        )

    def _medium_to_internal_model(self) -> np.ndarray:
        c = np.asarray(self.model_c, dtype=np.float64)
        a_db = np.asarray(self.model_a, dtype=np.float64)

        if c.shape != (self.ny, self.nx):
            raise ValueError(
                f"sound_speed shape mismatch: got {c.shape}, expect {(self.ny, self.nx)}."
            )

        if a_db.shape != (self.ny, self.nx):
            raise ValueError(
                f"alpha_coeff shape mismatch: got {a_db.shape}, expect {(self.ny, self.nx)}."
            )

        y = self._alpha_unit_power()
        s = 1.0 / c
        alpha0 = self.alpha_db_to_internal(a_db, y)

        # Store positive internal attenuation alpha0 in imag(model).
        # The Fourier/sign convention is applied by HelmholtzSolver and
        # HelmholtzAdjointGrad, not by changing the sign of alpha0 here.
        return (s + 1j * alpha0).astype(np.complex128, copy=False)

    def _internal_model_to_medium(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray(m, dtype=np.complex128)

        if m.shape != (self.ny, self.nx):
            raise ValueError(
                f"internal model shape mismatch: got {m.shape}, expect {(self.ny, self.nx)}."
            )

        s = np.real(m)
        if np.any(s <= 0.0):
            raise ValueError("Real slowness must be positive.")

        c = 1.0 / s
        alpha0 = np.imag(m)
        a_db = self.alpha_internal_to_db(alpha0, self._alpha_unit_power())

        return c.astype(np.float32, copy=False), a_db.astype(np.float32, copy=False)

    def _update_medium_from_model(self, model: np.ndarray, *, kind: str) -> None:
        if kind not in ("c", "alpha", _INTERNAL_C_UPDATE_KIND):
            raise ValueError("kind must be 'c' or 'alpha'")

        if kind == _INTERNAL_C_UPDATE_KIND:
            # Private frequency-domain implementation detail:
            # CG receives/returns sound speed publicly, but updates slowness
            # internally to preserve the original Helmholtz parameter scaling.
            arr = self._coerce_medium_array(
                model,
                name="internal_slowness",
                dtype=np.float32,
            )
            if np.any(arr <= 0.0):
                raise ValueError("Internal slowness must be positive.")
            self.model_c = (1.0 / arr).astype(np.float32, copy=False)
            self.medium.sound_speed = self.model_c
            return

        arr = self._coerce_medium_array(
            model,
            name=("sound_speed" if kind == "c" else "alpha_coeff"),
            dtype=np.float32,
        )

        if kind == "c":
            self.model_c = arr
            self.medium.sound_speed = self.model_c
        else:
            self.model_a = arr
            self.medium.alpha_coeff = self.model_a


    def _normalize_source_amplitude(self, source: complex | np.ndarray | None) -> np.ndarray:
        if source is None:
            return np.ones((self.n_tx,), dtype=np.complex128)

        arr = np.asarray(source, dtype=np.complex128)

        if arr.ndim == 0:
            return np.full((self.n_tx,), complex(arr), dtype=np.complex128)

        arr = np.squeeze(arr)
        if arr.ndim != 1:
            raise ValueError(
                "source_amplitude/source_spectrum must be a scalar complex "
                f"or a 1-D array with length n_tx={self.n_tx}; got shape {arr.shape}."
            )

        if arr.size == 1:
            return np.full((self.n_tx,), complex(arr[0]), dtype=np.complex128)

        if arr.size != self.n_tx:
            raise ValueError(
                "source_amplitude/source_spectrum length mismatch: "
                f"got {arr.size}, expected n_tx={self.n_tx}."
            )

        return arr.astype(np.complex128, copy=True)

    @property
    def source_amplitude(self) -> np.ndarray:
        return self._source_amplitude.copy()

    @source_amplitude.setter
    def source_amplitude(self, value: complex | np.ndarray | None) -> None:
        self._source_input = value
        self._source_amplitude = self._normalize_source_amplitude(value)
        self._cache = None

    @property
    def frequency(self) -> float:
        return self._freq

    @frequency.setter
    def frequency(self, value: float) -> None:
        self._freq = float(value)
        self._cache = None

    def clear_cache(self) -> None:
        """
        Release the current factorization and wavefield cache.

        The external medium state (``model_c`` and ``model_a``) is preserved.
        This is used by the multi-frequency streaming wrapper to keep only one
        frequency factorization resident at a time.
        """
        self._cache = None

    def get_field(self, name: str):
        if self._cache is None:
            raise RuntimeError("forward() must be called first")
        try:
            return getattr(self._cache, name)
        except AttributeError as exc:
            raise KeyError(name) from exc

    def _solve(self, src: np.ndarray, *, adjoint: bool = False):
        if self._cache is None:
            raise RuntimeError("forward() must be called first")
        return self._cache.HS.solve(src, adjoint=adjoint)

    def apply_k2_mass_to_source(self, src: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("forward() must be called first")

        HS = self._cache.HS
        d = float(HS.d)
        e = float(HS.e)

        Q = np.asarray(src, dtype=np.complex128)
        out = (1.0 - d - e) * Q.copy()

        out[1:, ...] += (d / 4.0) * Q[:-1, ...]
        out[:-1, ...] += (d / 4.0) * Q[1:, ...]
        out[:, 1:, ...] += (d / 4.0) * Q[:, :-1, ...]
        out[:, :-1, ...] += (d / 4.0) * Q[:, 1:, ...]

        out[1:, 1:, ...] += (e / 4.0) * Q[:-1, :-1, ...]
        out[1:, :-1, ...] += (e / 4.0) * Q[:-1, 1:, ...]
        out[:-1, 1:] += (e / 4.0) * Q[1:, :-1, ...]
        out[:-1, :-1, ...] += (e / 4.0) * Q[1:, 1:, ...]

        # The outer matrix rows impose u=0, independent of k^2. They must
        # never receive a parameter-dependent Born source.
        out[[0, -1], ...] = 0
        out[:, [0, -1], ...] = 0

        return out

    def linearized_forward_from_source(
        self,
        pert_src: np.ndarray,
        *,
        scaling: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("forward() must be called first")

        src = np.asarray(pert_src, dtype=np.complex128)
        if src.shape != (self.ny, self.nx, self.n_tx):
            raise ValueError(
                f"pert_src shape mismatch: got {src.shape}, "
                f"expect {(self.ny, self.nx, self.n_tx)}."
            )

        PERT_WV, _ = self._solve(src, adjoint=False)
        dREC = -self._extract_data(PERT_WV)

        if scaling is not None:
            sc = np.asarray(scaling, dtype=np.complex128).reshape(-1)
            if sc.size != self.n_tx:
                raise ValueError(
                    f"scaling length mismatch: got {sc.size}, expect {self.n_tx}."
                )
            dREC = dREC * sc[:, None]

        return dREC

    def forward(self, m: np.ndarray | None = None, kind: str | None = None) -> np.ndarray:
        if kind is None:
            if m is None:
                m_internal = self._medium_to_internal_model()
            else:
                arr = np.asarray(m)
                if np.iscomplexobj(arr):
                    c, a_db = self._internal_model_to_medium(arr)
                    self.model_c = c
                    self.model_a = a_db
                    self.medium.sound_speed = self.model_c
                    self.medium.alpha_coeff = self.model_a
                    m_internal = np.asarray(arr, dtype=np.complex128)
                else:
                    self._update_medium_from_model(arr, kind="c")
                    m_internal = self._medium_to_internal_model()
        else:
            k = str(kind).lower()
            if k == _INTERNAL_C_UPDATE_KIND:
                self._update_medium_from_model(m, kind=_INTERNAL_C_UPDATE_KIND)
            elif k in {"c", "vel", "velocity", "sound_speed", "sound-speed"}:
                self._update_medium_from_model(m, kind="c")
            elif k in {"alpha", "alpha_coeff", "atten", "attenuation"}:
                self._update_medium_from_model(m, kind="alpha")
            else:
                raise ValueError(
                    "kind must be None, 'c'/'sound_speed', or 'alpha'/'alpha_coeff'. "
                    f"Got kind={kind!r}."
                )
            m_internal = self._medium_to_internal_model()

        if self._cache is None or not np.array_equal(m_internal, self._cache.model):
            self._build_cache(m_internal)

        return self._extract_data(self._cache.WF)

    def adjoint(self, src: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is None:
            raise RuntimeError("forward() must be called first")

        with self._progress.task(
            total=1, desc="Helmholtz adjoint", unit="solve"
        ) as upd:
            ADJ_WF, VSRC = self._solve(src, adjoint=True)
            upd(1)

        self._cache.ADJ_WF = ADJ_WF
        self._cache.ADJ_VSRC = VSRC
        return ADJ_WF, VSRC

    def _build_cache(self, m: np.ndarray) -> None:
        m = np.asarray(m, dtype=np.complex128)

        if m.shape != (self.ny, self.nx):
            raise ValueError(
                f"internal model shape mismatch: got {m.shape}, expect {(self.ny, self.nx)}."
            )

        s_real = np.real(m)
        if np.any(s_real <= 0.0):
            raise ValueError("Real slowness must be positive.")

        vel = 1.0 / s_real
        alpha0 = np.imag(m)

        atten = alpha0
        atten_db = self.alpha_internal_to_db(alpha0, self._alpha_unit_power())

        print(
            "[HelmholtzOperator] Build cache → "
            f"f={self._freq / 1e6:.3f}MHz, "
            f"model={self._attenuation_model}, "
            f"power_law_k2={self._power_law_k2}, "
            f"c: min={float(np.min(vel)):.3f}, max={float(np.max(vel)):.3f} m/s, "
            f"alpha_coeff: min={float(np.min(atten_db)):.3e}, "
            f"max={float(np.max(atten_db)):.3e} dB/(MHz^{self._alpha_unit_power():.3g} cm)"
        )

        if self.canUseGPU:
            with self._progress.task(total=self.nx, desc="Block-LU", unit="col") as upd:
                HS = HelmholtzSolver(
                    self._xi,
                    self._yi,
                    vel,
                    atten,
                    self._freq,
                    self._sign,
                    self._a0,
                    self._L_PML,
                    canUseGPU=True,
                    progress_cb=upd,
                    attenuation_model=self._attenuation_model,
                    alpha_power=self._alpha_power,
                    alpha_mode=self._alpha_mode,
                    stencil_vmin=self._stencil_vmin,
                    stencil_vmax=self._stencil_vmax,
                    power_law_k2=self._power_law_k2,
                )
        else:
            HS = HelmholtzSolver(
                self._xi,
                self._yi,
                vel,
                atten,
                self._freq,
                self._sign,
                self._a0,
                self._L_PML,
                canUseGPU=False,
                progress_cb=None,
                attenuation_model=self._attenuation_model,
                alpha_power=self._alpha_power,
                alpha_mode=self._alpha_mode,
                stencil_vmin=self._stencil_vmin,
                stencil_vmax=self._stencil_vmax,
                power_law_k2=self._power_law_k2,
            )

        SRC = np.zeros((self.ny, self.nx, self.n_tx), np.complex128)
        for s, (ix, iy) in enumerate(zip(self._x_idx, self._y_idx)):
            SRC[iy, ix, s] = self._source_amplitude[s]

        with self._progress.task(
            total=1, desc="Helmholtz forward", unit="solve"
        ) as upd:
            WF, VSRC = HS.solve(SRC, adjoint=False)
            upd(1)

        model_c, model_a = self._internal_model_to_medium(m)

        self.model_c = model_c
        self.model_a = model_a
        self.medium.sound_speed = self.model_c
        self.medium.alpha_coeff = self.model_a
        self.medium.alpha_power = self._alpha_power
        self.medium.alpha_mode = self._alpha_mode

        self._cache = SimpleNamespace(
            model=m.copy(),
            model_c=self.model_c.copy(),
            model_a=self.model_a.copy(),
            alpha0=alpha0.copy(),
            HS=HS,
            WF=WF,
            VSRC=VSRC,
            VSRC_kind="s",
            scaling=None,
            obs_data=self._REC_f,
            PML=HS.PML,
            V=HS.V,
            freq=HS.f,
            attenuation_model=self._attenuation_model,
            power_law_k2=HS.power_law_k2,
            alpha_power=self._alpha_power,
            alpha_unit_power=self._alpha_unit_power(),
            alpha_mode=self._alpha_mode,
            slowness=s_real.copy(),
            atten=alpha0.copy(),
            alpha_coeff=self.model_a.copy(),
            source_amplitude=self._source_amplitude.copy(),
            stencil_vmin=HS.stencil_vmin,
            stencil_vmax=HS.stencil_vmax,
            k=HS.k,
            k2=HS.k2,
        )

    def _extract_data(self, WF: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_tx, self.n_rx), np.complex128)
        for s in range(self.n_tx):
            idx = self._mask[s]
            out[s, idx] = WF[:, :, s].ravel(order="F")[self._gid[idx]]
        return out

    @staticmethod
    def _resolve_observed_data(
        array: np.ndarray | None,
        f_idx: int,
        tx_idx: np.ndarray,
        rx_idx: np.ndarray,
    ) -> np.ndarray | None:
        if array is None:
            return None

        arr = np.asarray(array)
        if arr.size == 0:
            return None

        if arr.ndim == 3:
            arr = arr[..., f_idx]
        elif arr.ndim != 2:
            raise ValueError("Acquisition array must be 2-D or 3-D")

        if arr.shape[0] <= tx_idx.max() or arr.shape[1] <= rx_idx.max():
            raise ValueError("Tx/Rx indices out of range for acquisition array shape.")

        arr = arr[np.ix_(tx_idx, rx_idx)]
        return arr.astype(np.complex128, copy=False)
