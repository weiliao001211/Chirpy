"""Public time-domain wave operator.

WaveOperator owns model/data state and preserves the original Chirpy API.
Its internal components handle acquisition, k-Wave propagation and linearization.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import numpy as np
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor

from chirpy.data import AcquisitionData
from chirpy.geometry import GeometryConfigurator
from chirpy.signals import Pulse, GaussianModulatedPulse
from chirpy.utils.progress import Progress, ProgressConfig
from .base import Operator
from ._wave_acquisition import WaveAcquisition
from ._wave_backend import KWaveBackend
from ._wave_propagation import WavePropagation
from ._wave_linearization import WaveLinearization


class WaveOperator(Operator):
    """Forward, adjoint and Born propagation for a 2-D acoustic medium.

    Public traces use (Tx, Rx, time) in physical element order. Recorded
    wavefields use (Tx, time, y, x). Existing positional medium_params and
    record_time arguments, and the legacy use_tqdm option, remain supported.

    The Python backend supports streaming and fixed-reference propagation.
    The C++ backend retains custom-binary support. Geometry, source encoding,
    time-axis policy and receiver ordering are shared by both backends.
    """

    PACKED_SOURCE_API_REVISION = "direct_c_order_2026_08_18"
    TIME_AXIS_API_REVISION = "explicit_time_axis_2026_10_04"

    def __init__(
        self,
        medium_params: dict | None = None,
        record_time: float | None = None,
        *,
        data: AcquisitionData | None = None,
        geom_config: GeometryConfigurator | None = None,
        tau_max: float = 0.0,
        use_encoding: bool = False,
        drop_self_rx: bool = False,
        record_full_wf: bool = True,
        time_axis: np.ndarray | None = None,
        cfl: float = 0.3,
        c_ref: float = 1580,
        pml_size: int = 10,
        pml_alpha: float = 10.0,
        encoding_seed: Optional[int] = None,
        pulse: Pulse | None = None,
        scale_source_terms: bool = True,
        src_mode: str = "additive",
        pml_inside: bool = False,
        kwave_backend: str = "cpp",
        use_gpu: bool = False,
        verbose: bool = False,
        progress: Progress | None = None,
        binary_path: Path = None,
        use_tqdm: bool | None = None,
    ):
        super().__init__()
        if record_time is None:
            raise TypeError("record_time is required")
        if geom_config is None:
            if data is None:
                raise ValueError("Either geom_config or data must be provided.")
            geom_config = GeometryConfigurator(data.grid, data.tx_array)
        self._geom = geom_config
        if drop_self_rx and (not use_encoding):
            self._geom.configure_acceptance(delta=0)
        self._acquisition = WaveAcquisition(self)
        self._backend = KWaveBackend(self)
        self._propagation = WavePropagation(self)
        self._linearization = WaveLinearization(self)
        self._fields: Dict[str, np.ndarray] = {}
        self._cache: Optional[SimpleNamespace] = None
        self.verbose = bool(verbose)
        self._progress = progress or Progress(ProgressConfig(enabled=bool(use_tqdm)))
        self.src_mode = str(src_mode).lower()
        self._src_scale = 1.0
        self.img_grid = self._geom.grid
        self.nx, self.ny = (self.img_grid.nx, self.img_grid.ny)
        self.dx, self.dy = self.img_grid.spacing
        self.grid = kWaveGrid(N=[self.ny, self.nx], spacing=[self.dy, self.dx])
        self.tx_array = self._geom.tx_array
        self.c_ref = float(c_ref)
        self._backend.configure(
            kwave_backend=kwave_backend,
            use_gpu=use_gpu,
            pml_size=pml_size,
            pml_alpha=pml_alpha,
            pml_inside=pml_inside,
            binary_path=binary_path,
            scale_source_terms=scale_source_terms,
        )
        medium = dict(medium_params or {})
        medium.setdefault(
            "sound_speed", np.full((self.ny, self.nx), 1500.0, np.float32)
        )
        medium.setdefault("density", np.full((self.ny, self.nx), 1000.0, np.float32))
        medium.setdefault("alpha_coeff", np.zeros((self.ny, self.nx), np.float32))
        medium.setdefault("alpha_power", 1.01)
        if self.kwave_backend == "cpp" and np.all(
            np.asarray(medium["alpha_coeff"]) == 0
        ):
            medium.pop("alpha_mode", None)
        self.medium = kWaveMedium(**medium)
        self.model_c = np.array(self.medium.sound_speed, dtype=np.float32, copy=True)
        self.model_a = np.array(self.medium.alpha_coeff, dtype=np.float32, copy=True)
        self._acquisition._configure_time_grid(
            record_time=record_time,
            tau_max=tau_max,
            c_ref=c_ref,
            cfl=cfl,
            use_encoding=use_encoding,
            time_axis=time_axis,
            data=data,
        )
        self.use_offgrid_transducers = bool(
            self._geom.is_offgrid()
            if hasattr(self._geom, "is_offgrid")
            else getattr(self._geom, "use_offgrid", False)
        )
        self.tx_elem_indices = self._geom.get_tx_elem_indices()
        self.n_tx = self.tx_elem_indices.size
        self.tx_pos = self.tx_array.positions[:, self.tx_elem_indices].astype(float)
        self._tx_elem_indices_full = self.tx_elem_indices.copy()
        self._n_tx_full = int(self.n_tx)
        self._tx_pos_full = self.tx_pos.copy()
        self._rx_elem_indices = np.asarray(
            self._geom.get_rx_elem_indices(), dtype=np.int64
        )
        self.n_rx_full = self.n_rx = int(self._rx_elem_indices.size)
        self._acquisition._refresh_geometry_runtime()
        self.use_encoding = bool(use_encoding)
        self.drop_self_rx = bool(drop_self_rx)
        self.rng = np.random.default_rng(encoding_seed)
        self.enc_weights: Optional[np.ndarray] = None
        self.enc_delays: Optional[np.ndarray] = None
        pulse = (
            pulse
            if pulse is not None
            else GaussianModulatedPulse(f0=500000.0, frac_bw=0.75, amp=1.0)
        )
        sampled = pulse.sample(self.dt, self.nt)
        sampled = np.pad(sampled, (0, max(0, self.nt - sampled.size)))[: self.nt]
        self.pulse = sampled[np.newaxis].astype(np.float32)
        self._pulse_info = {"Type": type(pulse).__name__, "attrs": dict(pulse.__dict__)}
        self.record_full_wf = bool(record_full_wf)
        self.snk_rx = kSensor(mask=self.rx_mask, record=["p"])
        self.obs_data_full = self._obs_elem_full = None
        if data is not None and data.array is not None:
            if data.array.shape[:2] != (self.n_tx, self.n_rx_full):
                raise ValueError(
                    "AcquisitionData Tx/Rx dimensions do not match the geometry."
                )
            observations = data.array.astype(np.float64, copy=False)
            self._acquisition.set_obs(observations)
            if not self.use_encoding:
                self._obs_elem_full = observations.copy()
        print(
            f"[WaveOperator] Tx={self.n_tx}, Rx={self.n_rx_full}, grid=({self.ny}, {self.nx}), nt={self.nt}, dt={self.dt:.3e}s, backend={self.kwave_backend}/{self._kwave_device}, enc={self.use_encoding}"
        )

    def forward(self, model: np.ndarray, *, kind: str = "c") -> np.ndarray:
        """Predict receiver traces for the supplied sound-speed or attenuation model."""
        return self._propagation.forward(model, kind=kind)

    def simulate(self, *, time_axis=None) -> AcquisitionData:
        """Simulate the current medium and return an AcquisitionData container."""
        return self._propagation.simulate(time_axis=time_axis)

    def adjoint(
        self, residual: np.ndarray, *, adjoint_source_integral: str = "trapezoid"
    ) -> np.ndarray:
        """Back-propagate receiver residuals and return adjoint pressure wavefields."""
        return self._propagation.adjoint(
            residual, adjoint_source_integral=adjoint_source_integral
        )

    def set_obs(self, data_tx_rx_t: np.ndarray) -> None:
        """Attach observed traces in element order, padding encoded records as needed."""
        return self._acquisition.set_obs(data_tx_rx_t)

    def get_field(self, key: str) -> np.ndarray:
        """Read a named observation, prediction or recorded wavefield."""
        if key not in self._fields:
            raise KeyError(f"field '{key}' not found")
        return self._fields[key]

    def get_forward_fields(self) -> np.ndarray:
        """Return the cached forward fields in (Tx, time, y, x) order."""
        return self._propagation.get_forward_fields()

    def clear_cache(self):
        """Release wavefields and prediction caches, retaining the observed data."""
        self._propagation.clear_cache()

    def ensure_forward_cache(self, *, full_wf: bool = True) -> None:
        """Ensure the current model and source have the requested recorded fields."""
        return self._propagation.ensure_forward_cache(full_wf=full_wf)

    def set_tx_subset(self, tx_role_indices: Optional[np.ndarray]) -> None:
        """Select a subset of the initial physical transmitters and observations."""
        return self._acquisition.set_tx_subset(tx_role_indices)

    def get_encoded_obs(self) -> np.ndarray:
        """Build encoded observations from physical-shot data and the current codes."""
        return self._acquisition.get_encoded_obs()

    def renew_encoded_obs(self):
        """Refresh encoded observations after changing encoding weights or delays."""
        return self._acquisition.renew_encoded_obs()

    def run_custom_source_field(
        self,
        source_field_tyx: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Run the backend with a user-supplied distributed pressure source."""
        return self._linearization.run_custom_source_field(
            source_field_tyx,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
            full_wf=full_wf,
            src_tol=src_tol,
        )

    def run_custom_source_packed(
        self,
        source_mask: np.ndarray,
        p_mat: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        full_wf: bool = False,
        source_rows_order: str = "F",
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Run the backend with a source mask and packed time series."""
        return self._linearization.run_custom_source_packed(
            source_mask,
            p_mat,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
            full_wf=full_wf,
            source_rows_order=source_rows_order,
        )

    def linearized_forward_packed_shot(
        self,
        source_mask: np.ndarray,
        p_mat: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
        full_wf: bool = False,
        source_rows_order: str = "F",
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Propagate a packed source without allocating a dense source field."""
        return self._linearization.linearized_forward_packed_shot(
            source_mask,
            p_mat,
            tx_idx=tx_idx,
            full_wf=full_wf,
            source_rows_order=source_rows_order,
        )

    def linearized_forward_shot(
        self,
        source_field_tyx: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Propagate one distributed source and sample the physical receivers."""
        return self._linearization.linearized_forward_shot(
            source_field_tyx, tx_idx=tx_idx, full_wf=full_wf, src_tol=src_tol
        )

    def linearized_forward(
        self, source_fields: np.ndarray, *, full_wf: bool = False, src_tol: float = 0.0
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Propagate distributed Born sources using the current medium."""
        return self._linearization.linearized_forward(
            source_fields, full_wf=full_wf, src_tol=src_tol
        )

    def get_linearized_forward_fields(self) -> np.ndarray:
        """Return the last recorded linearized pressure wavefields."""
        return self._linearization.get_linearized_forward_fields()

    def run_adjoint_source_field(
        self,
        adjoint_p_source_field_tyx: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        src_tol: float = 0.0,
    ) -> np.ndarray:
        """Back-propagate a distributed source on the current grid."""
        return self._linearization.run_adjoint_source_field(
            adjoint_p_source_field_tyx,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
            src_tol=src_tol,
        )

    def adjoint_with_pressure_source_field(
        self,
        residual: Optional[np.ndarray] = None,
        pressure_source_field: Optional[np.ndarray] = None,
        *,
        src_tol: float = 0.0,
        inverse_residual_source_scaling: bool = True,
    ) -> np.ndarray:
        """Combine receiver and distributed adjoint sources for second-order operations."""
        return self._linearization.adjoint_with_pressure_source_field(
            residual,
            pressure_source_field,
            src_tol=src_tol,
            inverse_residual_source_scaling=inverse_residual_source_scaling,
        )

    def get_hessian_adjoint_fields(self) -> np.ndarray:
        """Return pressure fields recorded by the second-order adjoint."""
        return self._linearization.get_hessian_adjoint_fields()

    def _update_medium_from_model(self, model: np.ndarray, *, kind: str) -> None:
        if kind not in ("c", "alpha"):
            raise ValueError("kind must be 'c' or 'alpha'")
        arr = np.asarray(model, dtype=np.float32)
        if arr.shape != (self.ny, self.nx):
            raise ValueError(
                f"{kind} shape mismatch, got {arr.shape}, expect {(self.ny, self.nx)}"
            )
        if kind == "c":
            self.medium.sound_speed = arr
            self.model_c = arr
        else:
            self.medium.alpha_coeff = arr
            self.model_a = arr

    def _n_rx_print(self, tx_idx: Optional[int] = None) -> int:
        if tx_idx is None:
            return self.n_rx_full
        if self._is_offgrid():
            return int(np.count_nonzero(self._geom.elem_mask[int(tx_idx)]))
        rx_mask_tx = self._geom.build_rx_mask_for_tx(tx_idx)
        return int(rx_mask_tx.sum())

    def _configure_time_grid(
        self, *, record_time, tau_max, c_ref, cfl, use_encoding, time_axis, data=None
    ) -> None:
        return self._acquisition._configure_time_grid(
            record_time=record_time,
            tau_max=tau_max,
            c_ref=c_ref,
            cfl=cfl,
            use_encoding=use_encoding,
            time_axis=time_axis,
            data=data,
        )

    def _xy2idx(self, xy) -> Tuple[int, int]:
        return self._acquisition._xy2idx(xy)

    def _is_offgrid(self) -> bool:
        return self._acquisition._is_offgrid()

    def _refresh_geometry_runtime(self) -> None:
        return self._acquisition._refresh_geometry_runtime()

    def _rx_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        return self._acquisition._rx_mask_for_tx(tx_idx)

    def _src_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        return self._acquisition._src_mask_for_tx(tx_idx)

    def _rx_element_positions_for_tx(self, tx_idx: Optional[int]) -> np.ndarray:
        return self._acquisition._rx_element_positions_for_tx(tx_idx)

    def _grid_receiver_to_element_full(
        self,
        grid_data: np.ndarray,
        grid_lin: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
    ) -> np.ndarray:
        return self._acquisition._grid_receiver_to_element_full(
            grid_data, grid_lin, tx_idx=tx_idx
        )

    def _element_residual_to_grid_residual(
        self,
        residual_elem_full: np.ndarray,
        grid_lin: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
    ) -> np.ndarray:
        return self._acquisition._element_residual_to_grid_residual(
            residual_elem_full, grid_lin, tx_idx=tx_idx
        )

    def _build_source_for_tx(self, tx_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        return self._acquisition._build_source_for_tx(tx_idx)

    def _build_encoded_source(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._acquisition._build_encoded_source()

    def _shift_right(self, arr: np.ndarray, d: int) -> np.ndarray:
        return self._acquisition._shift_right(arr, d)

    @staticmethod
    def _reshape(raw, nt, ny, nx):
        return KWaveBackend._reshape(raw, nt, ny, nx)

    def _sensor_raw_to_grid_rows(self, raw: np.ndarray, n_sensor: int) -> np.ndarray:
        return self._backend._sensor_raw_to_grid_rows(raw, n_sensor)

    def _mask_lin_f(self, mask: np.ndarray) -> np.ndarray:
        return self._backend._mask_lin_f(mask)

    def _mask_lin_c(self, mask: np.ndarray) -> np.ndarray:
        return self._backend._mask_lin_c(mask)

    def _lin_f_to_c(self, lin_f: np.ndarray | int) -> np.ndarray:
        return self._backend._lin_f_to_c(lin_f)

    def _lin_c_to_f(self, lin_c: np.ndarray | int) -> np.ndarray:
        return self._backend._lin_c_to_f(lin_c)

    def _pmat_internal_f_to_kwave_c(
        self, src_mask: np.ndarray, p_mat_f: np.ndarray
    ) -> np.ndarray:
        return self._backend._pmat_internal_f_to_kwave_c(src_mask, p_mat_f)

    def _select_sensor_rows_c_as_internal_f(
        self, p_rows_c: np.ndarray, raw_mask: np.ndarray, lin_desired_f: np.ndarray
    ) -> np.ndarray:
        return self._backend._select_sensor_rows_c_as_internal_f(
            p_rows_c, raw_mask, lin_desired_f
        )

    def _full_grid_rows_c_to_wf(self, p_rows_c: np.ndarray) -> np.ndarray:
        return self._backend._full_grid_rows_c_to_wf(p_rows_c)

    def _kwave_pressure_source_scale_map(self) -> np.ndarray:
        return self._backend._kwave_pressure_source_scale_map()

    def _apply_inverse_pressure_source_scaling(
        self, p_field_tyx: np.ndarray
    ) -> np.ndarray:
        return self._backend._apply_inverse_pressure_source_scaling(p_field_tyx)

    def _apply_inverse_pressure_source_scaling_at_mask(
        self, p_src: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        return self._backend._apply_inverse_pressure_source_scaling_at_mask(p_src, mask)

    def _integrate_adjoint_receiver_source(
        self, q_rev: np.ndarray, *, mode: str = "trapezoid"
    ) -> np.ndarray:
        return self._backend._integrate_adjoint_receiver_source(q_rev, mode=mode)

    def _kwave_cpp_binary_name(self) -> str:
        return self._backend._kwave_cpp_binary_name()

    @staticmethod
    def _known_kwave_hdf5_macos_issue(exc: BaseException) -> str | None:
        return KWaveBackend._known_kwave_hdf5_macos_issue(exc)

    def _reraise_known_kwave_cpp_issue(
        self, exc: BaseException, *, binary_path: Path | None = None
    ) -> None:
        return self._backend._reraise_known_kwave_cpp_issue(
            exc, binary_path=binary_path
        )

    def _kwave_unified_kwargs(self) -> dict:
        return self._backend._kwave_unified_kwargs()

    def _run_sim(
        self,
        src_mask,
        p_mat,
        *,
        full_wf: bool,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        source_rows_order: str = "F",
    ):
        return self._backend._run_sim(
            src_mask,
            p_mat,
            full_wf=full_wf,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
            source_rows_order=source_rows_order,
        )

    def _forward_shot(
        self, tx_idx: int, *, rx_mask_tx: np.ndarray, full_wf: bool
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        return self._propagation._forward_shot(
            tx_idx, rx_mask_tx=rx_mask_tx, full_wf=full_wf
        )

    def _forward_impl(self) -> np.ndarray:
        return self._propagation._forward_impl()

    def _adjoint_shot(
        self,
        tx_idx: int,
        residual_tx_kw: np.ndarray,
        *,
        adjoint_source_integral: str = "trapezoid",
    ) -> np.ndarray:
        return self._propagation._adjoint_shot(
            tx_idx, residual_tx_kw, adjoint_source_integral=adjoint_source_integral
        )

    def _cache_matches_current_medium(self) -> bool:
        return self._propagation._cache_matches_current_medium()

    def _source_field_to_mask_and_pmat(
        self, source_field_tyx: np.ndarray, *, tol: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._linearization._source_field_to_mask_and_pmat(
            source_field_tyx, tol=tol
        )

    @staticmethod
    def _has_active_source_field(
        source_field_tyx: np.ndarray, *, tol: float = 0.0
    ) -> bool:
        return WaveLinearization._has_active_source_field(source_field_tyx, tol=tol)

    def _receiver_residual_kw_to_adjoint_p_source_field(
        self,
        residual_kw: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        inverse_source_scaling: bool = True,
        tx_idx: Optional[int] = None,
    ) -> np.ndarray:
        return self._linearization._receiver_residual_kw_to_adjoint_p_source_field(
            residual_kw,
            sensor_mask_override=sensor_mask_override,
            inverse_source_scaling=inverse_source_scaling,
            tx_idx=tx_idx,
        )

    def _adjoint_shot_with_pressure_source_field(
        self,
        tx_idx: int,
        residual_tx_kw: Optional[np.ndarray] = None,
        pressure_source_field_tyx: Optional[np.ndarray] = None,
        *,
        src_tol: float = 0.0,
        inverse_residual_source_scaling: bool = True,
    ) -> np.ndarray:
        return self._linearization._adjoint_shot_with_pressure_source_field(
            tx_idx,
            residual_tx_kw,
            pressure_source_field_tyx,
            src_tol=src_tol,
            inverse_residual_source_scaling=inverse_residual_source_scaling,
        )
