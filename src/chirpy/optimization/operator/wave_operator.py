from __future__ import annotations

import contextlib
import copy
import os
import shutil
import subprocess
import tempfile
import kwave
import os
import time
from types import SimpleNamespace
from typing import Dict, Optional, Tuple
import numpy as np
from pathlib import Path

from chirpy.data import AcquisitionData
from chirpy.optimization.operator.base import Operator
from chirpy.optimization.operator._kwave_order import (
    kwave_output_order, kwave_source_order, reorder_rows_for_mask, resolve_kwave_version,
)
from chirpy.signals import Pulse, GaussianModulatedPulse
from chirpy.utils.progress import Progress, ProgressConfig
from chirpy.geometry import GeometryConfigurator

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
from chirpy.optimization.operator._kwave_python import simulate as _python_simulation
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions
try:
    from kwave.compat import options_to_kwargs
except Exception:  # pragma: no cover - kept only for clear runtime error on unsupported versions
    options_to_kwargs = None


# =========================================================================
#   main operator
# =========================================================================
def _patch_cpp_simulation_stale_hdf5():
    """
    Work around k-wave-python CppSimulation._write_hdf5 not removing stale
    HDF5 files before writing, causing "name already exists" errors when the
    same temp path is reused.
    """
    from kwave.solvers.cpp_simulation import CppSimulation

    _orig_write = CppSimulation._write_hdf5

    def _patched_write(self, filepath):
        if os.path.exists(filepath):
            os.remove(filepath)
        _orig_write(self, filepath)

    CppSimulation._write_hdf5 = _patched_write


_patch_cpp_simulation_stale_hdf5()


class WaveOperator(Operator):
    """
    k-Wave 2D forward/adjoint operator with optional source encoding.

    This operator wraps k-wave-python's unified C++ and Python backends to provide:
    - Forward simulation producing sensor traces, optionally full wavefields.
    - Adjoint backpropagation from sensor residuals.
    - Optional source encoding using ±1 weights and integer sample delays.
    - Element-order ↔ k-Wave-order receiver mapping.
    - Linearized / Born forward solves from custom distributed sources.
    - Second-order adjoint helpers for full Hessian-vector products.
    """

    PACKED_SOURCE_API_REVISION = "direct_c_order_2026_08_18"

    # ------------------------------------------------------------------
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
    ):
        super().__init__()

        if record_time is None:
            raise TypeError("record_time is required")

        self.kwave_backend = str(kwave_backend).lower()
        if self.kwave_backend not in {"cpp", "python"}:
            raise ValueError(
                f"kwave_backend must be either 'cpp' or 'python', got {kwave_backend!r}"
            )
        if self.kwave_backend == "python" and binary_path is not None:
            raise ValueError(
                "binary_path is only supported when kwave_backend='cpp'; "
                "the Python backend uses the in-process NumPy/CuPy solver."
            )
        env_binary_path = None
        if self.kwave_backend == "cpp" and binary_path is None:
            env_value = os.environ.get("CHIRPY_KWAVE_BIN")
            if env_value:
                candidate = Path(env_value).expanduser()
                if candidate.is_file():
                    env_binary_path = candidate
        self.binary_path = (
            Path(binary_path).expanduser()
            if binary_path is not None
            else env_binary_path
        )
        self._kwave_device = "gpu" if use_gpu else "cpu"
        self._use_custom_cpp_binary = (
            self.kwave_backend == "cpp" and self.binary_path is not None
        )
        self._custom_binary_tmpdir: tempfile.TemporaryDirectory | None = None
        self._staged_binary_path: Path | None = None
        if self._use_custom_cpp_binary:
            self._custom_binary_tmpdir = tempfile.TemporaryDirectory(
                prefix="chirpy_kwave_bin_"
            )
            staged_binary = (
                Path(self._custom_binary_tmpdir.name) / self._kwave_cpp_binary_name()
            )
            shutil.copy2(self.binary_path, staged_binary)
            staged_binary.chmod(staged_binary.stat().st_mode | 0o755)
            self._staged_binary_path = staged_binary

        self._kwave_version = resolve_kwave_version(kwave)
        self._kwave_output_order = kwave_output_order(
            self._kwave_version, docstring=getattr(kspaceFirstOrder, "__doc__", None)
        )
        self._kwave_source_order = kwave_source_order(
            self._kwave_version,
            backend=self.kwave_backend,
            docstring=getattr(kspaceFirstOrder, "__doc__", None),
        )


        if geom_config is None:
            if data is None:
                raise ValueError("Either geom_config or data must be provided.")
            geom = GeometryConfigurator(data.grid, data.tx_array)
        else:
            geom = geom_config

        if drop_self_rx and not use_encoding:
            geom.configure_acceptance(delta=0)

        self._geom = geom

        # ---------- cache / field pool -------------------------------
        self._fields: Dict[str, np.ndarray] = {}

        # ---------- 1. grid ------------------------------------------
        img_grid = geom.grid
        self.nx, self.ny = img_grid.nx, img_grid.ny
        self.dx, self.dy = img_grid.spacing
        self.grid = kWaveGrid(N=[self.ny, self.nx], spacing=[self.dy, self.dx])
        self.img_grid = img_grid

        # ---------- 2. medium ----------------------------------------
        med = dict(medium_params or {})
        tx_array = self._geom.tx_array
        self.tx_array = tx_array
        self.c_ref = float(c_ref)

        c0 = 1500.0
        med.setdefault("sound_speed", np.full((self.ny, self.nx), c0, np.float32))
        med.setdefault("density", np.full((self.ny, self.nx), 1000.0, np.float32))
        med.setdefault("alpha_coeff", np.zeros((self.ny, self.nx), np.float32))
        med.setdefault("alpha_power", 1.01)
        # med.setdefault("alpha_mode", "no_dispersion")

        self.medium = kWaveMedium(**med)

        self.model_c = np.array(self.medium.sound_speed, dtype=np.float32, copy=True)
        self.model_a = np.array(self.medium.alpha_coeff, dtype=np.float32, copy=True)

        def _format_medium_param(name: str, value) -> str:
            if value is None:
                return f"{name}=None"

            arr = np.asarray(value)

            if value is None:
                return f"{name}=None"

            if isinstance(value, str):
                return f"{name}={value!r}"

            if arr.ndim == 0:
                return f"{name}={float(arr):.6e}"

            if arr.ndim == 1:
                return (
                    f"{name}: shape={arr.shape}, "
                    f"min={float(np.min(arr)):.6e}, "
                    f"max={float(np.max(arr)):.6e}"
                )

            if arr.ndim == 2:
                return (
                    f"{name}: shape={arr.shape}, "
                    f"min={float(np.min(arr)):.6e}, "
                    f"max={float(np.max(arr)):.6e}"
                )

            return (
                f"{name}: shape={arr.shape}, "
                f"min={float(np.min(arr)):.6e}, "
                f"max={float(np.max(arr)):.6e}"
            )
        medium_info = ", ".join(
            [
                _format_medium_param("sound_speed", self.medium.sound_speed),
                _format_medium_param("density", self.medium.density),
                _format_medium_param("alpha_coeff", self.medium.alpha_coeff),
                _format_medium_param("alpha_power", self.medium.alpha_power),
                _format_medium_param(
                    "alpha_mode",
                    getattr(self.medium, "alpha_mode", None),
                ),
            ]
        )

        # ---------- 3. time axis -------------------------------------
        self._configure_time_grid(
            record_time=record_time, tau_max=tau_max, c_ref=c_ref, cfl=cfl,
            use_encoding=use_encoding, time_axis=time_axis, data=data,
        )

        # ---------- 4. k-Wave backend options -------------------------
        #
        # k-wave-python >= 0.6 uses the unified API:
        #
        #     kspaceFirstOrder(..., backend="python", device="gpu"/"cpu")
        #
        # IMPORTANT: keep the old SimulationOptions / ExecutionOptions objects
        # and convert them with kwave.compat.options_to_kwargs at _run_sim().
        # This preserves the legacy numerical configuration as much as the
        # unified API allows, especially PML, use_sg, use_kspace, smooth_p0,
        # and execution backend/device.
        #
        # Notes:
        # - SimulationOptions.scale_source_terms is preserved here exactly as an
        #   old-style numerical option.  k-wave-python's unified API does not
        #   expose every legacy option as a top-level function argument, so
        #   _kwave_unified_kwargs() uses options_to_kwargs() first and then
        #   normalises the kwargs accepted by the installed kspaceFirstOrder().
        # - save_to_disk=True was necessary for the old C++ wrapper, but for the
        #   pure Python backend we must not request save-only/HDF5 execution.
        self.pml_x_size = int(pml_size)
        self.pml_y_size = int(pml_size)
        self.pml_x_alpha = float(pml_alpha)
        self.pml_y_alpha = float(pml_alpha)
        self.pml_inside = bool(pml_inside)
        self.use_gpu = bool(use_gpu)
        self._kwave_backend = self.kwave_backend
        self._kwave_device = "gpu" if self.use_gpu else "cpu"
        self._kwave_dtype = np.float32
        self._binary_path = None if self._staged_binary_path is None else str(self._staged_binary_path)
        self._scale_source_terms = bool(scale_source_terms)

        self.sim_opts = SimulationOptions(
            save_to_disk=False,
            pml_x_size=self.pml_x_size,
            pml_y_size=self.pml_y_size,
            pml_x_alpha=self.pml_x_alpha,
            pml_y_alpha=self.pml_y_alpha,
            scale_source_terms=self._scale_source_terms,
            data_cast="single",
            pml_inside=self.pml_inside,
            use_sg=True,
            use_kspace=True,
            smooth_p0=True,
        )

        self.exec_opts = SimulationExecutionOptions(
            is_gpu_simulation=self.use_gpu,
            binary_path=self._binary_path,
            backend=("python" if self.kwave_backend == "python" else
                     "CUDA" if self.use_gpu else "OMP"),
            show_sim_log=bool(verbose),
            verbose_level=(1 if verbose else 0),
        )

        # ---------- 5. geometry --------------------------------------
        self.use_offgrid_transducers = bool(
            self._geom.is_offgrid()
            if hasattr(self._geom, "is_offgrid")
            else getattr(self._geom, "use_offgrid", False)
        )

        self.tx_elem_indices = geom.get_tx_elem_indices()
        self.n_tx = self.tx_elem_indices.size
        self.tx_pos = self.tx_array.positions[:, self.tx_elem_indices].astype(float)

        self._tx_elem_indices_full = self.tx_elem_indices.copy()
        self._n_tx_full = int(self.n_tx)
        self._tx_pos_full = self.tx_pos.copy()

        self._rx_elem_indices = np.asarray(
            geom.get_rx_elem_indices(),
            dtype=np.int64,
        )
        self.n_rx_full = int(self._rx_elem_indices.size)
        self.n_rx = self.n_rx_full

        self._refresh_geometry_runtime()

        self.use_encoding = bool(use_encoding)
        self.drop_self_rx = bool(drop_self_rx)
        self.rng = np.random.default_rng(encoding_seed)
        self.enc_weights: Optional[np.ndarray] = None
        self.enc_delays: Optional[np.ndarray] = None

        # ---------- 7. pulse -----------------------------------------
        if pulse is None:
            default_pulse = GaussianModulatedPulse(f0=5e5, frac_bw=0.75, amp=1.0)
            w = default_pulse.sample(self.dt, self.nt)
            pulse = default_pulse
        else:
            w = pulse.sample(self.dt, self.nt)

        self._pulse_info = {
            "Type": pulse.__class__.__name__,
            "attrs": dict(pulse.__dict__),
        }

        if w.size < self.nt:
            w = np.pad(w, (0, self.nt - w.size))
        elif w.size > self.nt:
            w = w[: self.nt]

        self.pulse = w[np.newaxis, :].astype(np.float32)

        # ---------- 8. sensors ---------------------------------------
        self.record_full_wf = bool(record_full_wf)
        self.snk_rx = kSensor(mask=self.rx_mask, record=["p"])

        # ---------- 9. runtime cache ---------------------------------
        self._cache: Optional[SimpleNamespace] = None
        self.obs_data_full: Optional[np.ndarray] = None
        self._obs_elem_full: Optional[np.ndarray] = None

        # ---------- 10. observations ---------------------------------
        if data is not None and data.array is not None:
            if data.array.shape[0] != self.n_tx:
                print(
                    f"[TDO-FWD][ERROR] Tx dim mismatch: "
                    f"got {data.array.shape[0]}, expect {self.n_tx}"
                )
                raise ValueError("Tx dimension mismatch in AcquisitionData")

            if data.array.shape[1] != self.n_rx_full:
                print(
                    f"[TDO-FWD][ERROR] Rx dim mismatch: "
                    f"got {data.array.shape[1]}, expect {self.n_rx_full}"
                )
                raise ValueError(
                    f"AcquisitionData second dim must be {self.n_rx_full}."
                )

            obs_elem = data.array.astype(np.float64, copy=False)
            self.set_obs(obs_elem)

            if not self.use_encoding:
                # Keep the immutable full observation tensor in the same
                # element order as AcquisitionData. set_tx_subset() slices
                # only its Tx axis and passes the result back to set_obs(),
                # which performs the element -> k-Wave Rx-order conversion.
                self._obs_elem_full = obs_elem.copy()

        # ---------- 11. misc -----------------------------------------
        self.src_mode = str(src_mode).lower()
        self._src_scale = 1.0 if scale_source_terms else 1.0

        print(
            "[WaveOperator] Init → "
            f"Tx={self.n_tx}, Rx={self.n_rx_full}, nt={self.nt}, dt={self.dt:.3e}s, "
            f"grid=({self.ny}×{self.nx},{self.dy:.2e}×{self.dx:.2e}m), "
            f"c_ref={self.c_ref:.1f}m/s, cfl={cfl}, pml={pml_size}, "
            f"enc={self.use_encoding}, tau_max={self.tau_max:.3e}s, "
            f"dsrx={self.drop_self_rx}, full_wf={self.record_full_wf}, "
            f"src_mode={self.src_mode}, rx_order=element, "
            f"backend={self._kwave_backend}/{self._kwave_device}, "
            f"scale_source_terms={self._scale_source_terms}, "
            f"pulse={self._pulse_info}, "
            f"medium=({medium_info})"
        )

        self.verbose = verbose
        self._progress = progress or Progress(ProgressConfig(enabled=False))

    def _configure_time_grid(
        self, *, record_time, tau_max, c_ref, cfl, use_encoding, time_axis, data=None
    ) -> None:
        """Use a CFL grid or an explicit, unpadded observation time axis."""
        self.record_time = float(record_time)
        self.tau_max = max(float(tau_max), 0.0)
        if not np.isfinite(self.record_time) or self.record_time < 0:
            raise ValueError("record_time must be finite and non-negative.")
        if not np.isfinite(float(tau_max)):
            raise ValueError("tau_max must be finite.")

        if time_axis is None:
            self.time_axis_mode = "cfl"
            self.grid.makeTime(c_ref, cfl, self.record_time + self.tau_max)
            self.nt = int(self.grid.Nt)
            self.dt = float(self.grid.dt)
            self.tau_step = int(round(self.tau_max / self.dt))
            self.nt_record = self.nt - self.tau_step
            self.time_axis = np.linspace(0, self.nt * self.dt, self.nt, endpoint=False)
            self.observation_time_axis = self.time_axis[:self.nt_record].copy()
        else:
            t = np.array(time_axis, dtype=np.float64, copy=True)
            if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all():
                raise ValueError("time_axis must be a finite 1-D array with at least two samples.")
            differences = np.diff(t)
            self.dt = float(np.mean(differences))
            if not np.isfinite(self.dt) or self.dt <= 0:
                raise ValueError("time_axis must have a finite, positive sampling interval.")
            if t[0] != 0 or np.any(differences <= 0):
                raise ValueError("time_axis must start at zero and strictly increase.")
            tolerance = max(1e-15, self.dt * 1e-9)
            if not np.allclose(differences, self.dt, rtol=1e-6, atol=tolerance):
                raise ValueError("time_axis must be uniformly sampled for k-Wave.")
            if not np.isclose(self.record_time, t[-1], rtol=1e-9, atol=tolerance):
                raise ValueError("record_time must equal the last observation time sample.")
            data_time = getattr(data, "time", None)
            if data_time is not None:
                data_time = np.asarray(data_time, dtype=np.float64)
                if (data_time.shape != t.shape
                        or not np.allclose(data_time, t, rtol=1e-9, atol=tolerance)):
                    raise ValueError("time_axis must match AcquisitionData.time.")
            self.time_axis_mode = "custom"
            self.nt_record = int(t.size)
            self.tau_step = int(round(self.tau_max / self.dt)) if use_encoding else 0
            self.nt = self.nt_record + self.tau_step
            self.grid.setTime(self.nt, self.dt)
            self.observation_time_axis = t
            self.time_axis = np.concatenate((
                t, t[-1] + np.arange(1, self.tau_step + 1, dtype=np.float64) * self.dt
            ))
            print(
                f"[TIME] WaveOperator custom axis: observed Nt={self.nt_record}, "
                f"dt={self.dt:.9e}s, encoding pad={self.tau_step}, total Nt={self.nt}"
            )
        if self.nt_record <= 0:
            raise ValueError(
                f"Invalid time configuration: nt={self.nt}, tau_step={self.tau_step}"
            )
        self._grid_tpl = copy.deepcopy(self.grid)




    # ================================================================
    # helpers
    # ================================================================
    def _xy2idx(self, xy) -> Tuple[int, int]:
        return self.img_grid.coord2index(*xy)

    @staticmethod
    def _reshape(raw, nt, ny, nx):
        """
        Compatibility helper kept for external callers.

        Inside this WaveOperator, full-grid k-wave-python Python-backend output
        is reshaped by _full_grid_rows_c_to_wf().  This helper keeps the old
        F-order behaviour for any legacy internal use outside _run_sim().
        """
        return raw.reshape((nt, ny, nx), order="F")

    def _sensor_raw_to_grid_rows(
        self,
        raw: np.ndarray,
        n_sensor: int,
    ) -> np.ndarray:
        """
        Normalize k-Wave sensor output to shape (n_sensor, nt).

        k-Wave may return:
            (nt,)              when n_sensor == 1
            (n_sensor, nt)
            (nt, n_sensor)

        Off-grid receiver interpolation always expects:
            (n_sensor, nt)
        """
        arr = np.asarray(raw)
        n_sensor = int(n_sensor)

        if n_sensor == 0:
            return np.zeros((0, self.nt), dtype=arr.dtype)

        if arr.ndim == 1:
            if n_sensor != 1:
                raise ValueError(
                    "1-D sensor output is only valid for n_sensor=1, "
                    f"got raw.shape={arr.shape}, n_sensor={n_sensor}."
                )
            if arr.size != self.nt:
                raise ValueError(
                    f"1-D sensor output length mismatch: got {arr.size}, "
                    f"expected nt={self.nt}."
                )
            return arr.reshape(1, self.nt)

        if arr.ndim == 2:
            if arr.shape == (n_sensor, self.nt):
                return arr

            if arr.shape == (self.nt, n_sensor):
                return arr.T

            if n_sensor == 1 and arr.size == self.nt:
                return arr.reshape(1, self.nt)

        raise ValueError(
            "Cannot normalize k-Wave sensor output to (n_sensor, nt): "
            f"raw.shape={arr.shape}, n_sensor={n_sensor}, nt={self.nt}."
        )

    # ------------------------------------------------------------------
    # Order-conversion helpers
    # ------------------------------------------------------------------
    # chirpy GeometryConfigurator / ElementGridMapper keep the original
    # MATLAB/F-order linear-index convention:
    #
    #     lin_f = iy + ix * ny
    #
    # k-wave-python >= 0.6 Python backend uses C-order row order for boolean
    # source/sensor masks:
    #
    #     lin_c = ix + iy * nx
    #
    # To avoid changing external interfaces and geometry classes, all public
    # WaveOperator data remain in the old internal convention.  Only _run_sim()
    # converts sparse source rows and sensor output rows at the k-Wave boundary.
    def _mask_lin_f(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)

        if mask.shape != (self.ny, self.nx):
            raise ValueError(
                f"mask shape mismatch, got {mask.shape}, expect {(self.ny, self.nx)}"
            )

        return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

    def _mask_lin_c(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)

        if mask.shape != (self.ny, self.nx):
            raise ValueError(
                f"mask shape mismatch, got {mask.shape}, expect {(self.ny, self.nx)}"
            )

        return np.flatnonzero(mask.flatten(order="C")).astype(np.int64)

    def _lin_f_to_c(self, lin_f: np.ndarray | int) -> np.ndarray:
        lin_f_arr = np.asarray(lin_f, dtype=np.int64)
        iy, ix = np.unravel_index(lin_f_arr, (self.ny, self.nx), order="F")
        return np.ravel_multi_index((iy, ix), (self.ny, self.nx), order="C").astype(
            np.int64,
            copy=False,
        )

    def _lin_c_to_f(self, lin_c: np.ndarray | int) -> np.ndarray:
        lin_c_arr = np.asarray(lin_c, dtype=np.int64)
        iy, ix = np.unravel_index(lin_c_arr, (self.ny, self.nx), order="C")
        return np.ravel_multi_index((iy, ix), (self.ny, self.nx), order="F").astype(
            np.int64,
            copy=False,
        )

    def _pmat_internal_f_to_kwave_c(
        self,
        src_mask: np.ndarray,
        p_mat_f: np.ndarray,
    ) -> np.ndarray:
        """
        Convert sparse source.p rows from internal F-order mask order to
        k-wave-python Python-backend C-order mask order.

        All source builders in this class still return rows ordered according
        to mask.flatten(order='F').  kspaceFirstOrder(..., backend='python')
        expects rows ordered according to mask.flatten(order='C').
        """
        p_f = np.asarray(p_mat_f, dtype=np.float32)

        if p_f.ndim == 1:
            p_f = p_f.reshape(1, -1)

        if p_f.ndim != 2:
            raise ValueError(
                f"p_mat must be 2D with shape (n_source, nt), got {p_f.shape}"
            )

        if p_f.shape[1] != self.nt:
            raise ValueError(
                f"p_mat time length mismatch, got {p_f.shape[1]}, expect nt={self.nt}"
            )

        lin_f = self._mask_lin_f(src_mask)
        lin_c_sorted = self._mask_lin_c(src_mask)

        if p_f.shape[0] != lin_f.size:
            raise RuntimeError(
                "Source row mismatch before k-Wave boundary conversion: "
                f"p_mat has {p_f.shape[0]} rows, mask has {lin_f.size} active "
                "points in internal F-order."
            )

        if lin_f.size == 0:
            return np.zeros((0, self.nt), dtype=np.float32)

        # For each C-order active grid point, find the corresponding row in
        # the internal F-order p_mat.
        lin_f_for_c_order = self._lin_c_to_f(lin_c_sorted)
        row_pos = np.searchsorted(lin_f, lin_f_for_c_order)

        if (
            row_pos.size != lin_f_for_c_order.size
            or np.any(row_pos < 0)
            or np.any(row_pos >= lin_f.size)
            or np.any(lin_f[row_pos] != lin_f_for_c_order)
        ):
            raise RuntimeError("Failed to map internal F-order source rows to C-order.")

        p_c = p_f[row_pos, :]

        return np.ascontiguousarray(p_c, dtype=np.float32)

    def _select_sensor_rows_c_as_internal_f(
        self,
        p_rows_c: np.ndarray,
        raw_mask: np.ndarray,
        lin_desired_f: np.ndarray,
    ) -> np.ndarray:
        """
        Select k-wave-python C-order sensor rows and return them in the order
        of the requested internal F-order linear indices.
        """
        rows_c = np.asarray(p_rows_c)
        lin_desired_f = np.asarray(lin_desired_f, dtype=np.int64)

        raw_lin_c = self._mask_lin_c(raw_mask)

        if rows_c.shape[0] != raw_lin_c.size:
            raise RuntimeError(
                "Sensor output row mismatch: "
                f"k-Wave returned {rows_c.shape[0]} rows, "
                f"raw_mask has {raw_lin_c.size} active C-order points."
            )

        if lin_desired_f.size == 0:
            return np.zeros((0, self.nt), dtype=rows_c.dtype)

        lin_desired_c = self._lin_f_to_c(lin_desired_f)
        row_pos = np.searchsorted(raw_lin_c, lin_desired_c)

        if (
            row_pos.size != lin_desired_c.size
            or np.any(row_pos < 0)
            or np.any(row_pos >= raw_lin_c.size)
            or np.any(raw_lin_c[row_pos] != lin_desired_c)
        ):
            raise RuntimeError(
                "Requested receiver rows are not contained in the current "
                "k-Wave sensor mask."
            )

        return rows_c[row_pos, :]

    def _full_grid_rows_c_to_wf(self, p_rows_c: np.ndarray) -> np.ndarray:
        """
        Convert full-grid C-order sensor rows from k-wave-python Python backend
        to the public/internal wavefield shape (nt, ny, nx).
        """
        rows_c = np.asarray(p_rows_c)

        if rows_c.shape != (self.ny * self.nx, self.nt):
            raise ValueError(
                "Full-grid sensor output shape mismatch, got "
                f"{rows_c.shape}, expect {(self.ny * self.nx, self.nt)}"
            )

        wf = rows_c.reshape(
            self.ny,
            self.nx,
            self.nt,
            order="C",
        ).transpose(2, 0, 1)

        return wf.astype(np.float32, copy=False)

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


    def _kwave_pressure_source_scale_map(self) -> np.ndarray:
        """
        k-Wave pressure-source to mass-source scaling map.

        For a hand-built domain RHS q(x,t), if we want k-Wave to realise

            effective RHS = q,

        then the pressure source passed to k-Wave should be

            source.p = integral(q dt) / Csrc,

        where Csrc is the pressure-source scaling used internally by k-Wave.

        In 2D, using the same convention as the k-Wave manual,

            Csrc = (2 / (N * c)) * (1/dx + 1/dy),  N=2.

        For dx == dy, this reduces to

            Csrc = 2 / (c * dx).
        """
        c = np.asarray(self.model_c, dtype=np.float32)

        ndim = 2.0
        csrc = (2.0 / (ndim * c)) * (
            1.0 / float(self.dx) + 1.0 / float(self.dy)
        )

        return csrc.astype(np.float32, copy=False)

    def _apply_inverse_pressure_source_scaling(
        self,
        p_field_tyx: np.ndarray,
    ) -> np.ndarray:
        p = np.asarray(p_field_tyx, dtype=np.float32)

        if p.shape != (self.nt, self.ny, self.nx):
            raise ValueError(
                f"p_field_tyx shape mismatch, got {p.shape}, "
                f"expect {(self.nt, self.ny, self.nx)}"
            )

        csrc = self._kwave_pressure_source_scale_map()
        return (p / csrc[None, :, :]).astype(np.float32, copy=False)

    def _apply_inverse_pressure_source_scaling_at_mask(
        self,
        p_src: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Apply inverse k-Wave pressure-source scaling to a sparse source defined
        on a boolean mask.

        Parameters
        ----------
        p_src:
            Sparse pressure source array with shape (n_source_points, nt).

        mask:
            Boolean source mask on the image grid. The ordering is assumed to be
            the same as k-Wave / MATLAB column-major order, i.e. flatten(order='F').

        Returns
        -------
        np.ndarray
            Scaled sparse pressure source with the same shape as p_src.
        """
        csrc_map = self._kwave_pressure_source_scale_map().astype(np.float32)

        lin_src = np.flatnonzero(mask.flatten(order="F"))
        csrc = csrc_map.flatten(order="F")[lin_src].astype(np.float32, copy=False)

        if p_src.shape[0] != csrc.shape[0]:
            raise RuntimeError(
                "Sparse source scaling mismatch: "
                f"p_src has {p_src.shape[0]} source points, "
                f"but mask gives {csrc.shape[0]} points."
            )

        return (p_src / csrc[:, None]).astype(np.float32, copy=False)

    def _integrate_adjoint_receiver_source(
        self,
        q_rev: np.ndarray,
        *,
        mode: str = "trapezoid",
    ) -> np.ndarray:
        """
        Integrate a time-reversed receiver residual into a k-Wave pressure source.

        mode="trapezoid" preserves the existing adjoint convention used by the
        lossless c-gradient. mode="rect_cumsum" is used by the pressure-form
        alpha gradient, based on the finite-difference alignment tests.
        """
        q_rev = np.asarray(q_rev, dtype=np.float32)

        if mode == "trapezoid":
            return ((np.cumsum(q_rev, axis=1) - 0.5 * q_rev) * self.dt).astype(
                np.float32,
                copy=False,
            )

        if mode == "rect_cumsum":
            return (np.cumsum(q_rev, axis=1) * self.dt).astype(
                np.float32,
                copy=False,
            )

        raise ValueError(
            "mode must be 'trapezoid' or 'rect_cumsum'. "
            f"Got {mode!r}."
        )


    def _is_offgrid(self) -> bool:
        return bool(getattr(self, "use_offgrid_transducers", False))

    def _refresh_geometry_runtime(self) -> None:
        """
        Refresh source/receiver masks and receiver-order maps after geometry
        selection changes.

        In snapped mode, k-Wave receiver order and element order can differ, so
        idx_elem2kw / idx_kw2elem preserve the original mapping.

        In off-grid mode, public data are always kept in element order. The
        internal k-Wave receiver mask is a grid-support mask and is not exposed
        through idx_elem2kw / idx_kw2elem.
        """
        if self._is_offgrid():
            self.src_mask = self._geom.build_src_mask_full_offgrid()
            lin_idx = np.flatnonzero(self.src_mask.flatten(order="F"))
            self._row_map: Dict[int, int] = {
                int(idx): int(k) for k, idx in enumerate(lin_idx)
            }

            self.rx_mask = self._geom.build_rx_mask_full_offgrid()

            self._rx_grid_lin_idx_full = np.flatnonzero(
                self.rx_mask.flatten(order="F")
            ).astype(np.int64)

            # Kept for compatibility with existing internals. In off-grid mode
            # this is grid-support order, not element receiver order.
            self._rx_lin_idx_full = self._rx_grid_lin_idx_full
            self._rx_lin_idx = self._rx_lin_idx_full
            self.n_rx_grid_full = int(self._rx_grid_lin_idx_full.size)

            self._rx_elem_indices = np.asarray(
                self._geom.get_rx_elem_indices(),
                dtype=np.int64,
            )
            self.n_rx_full = int(self._rx_elem_indices.size)
            self.n_rx = self.n_rx_full

            # Public data are already element ordered in off-grid mode.
            self.idx_elem2kw = np.arange(self.n_rx_full, dtype=np.int64)
            self.idx_kw2elem = np.arange(self.n_rx_full, dtype=np.int64)

            return

        self.src_mask = self._geom.build_src_mask_full()
        lin_idx = np.flatnonzero(self.src_mask.flatten(order="F"))
        self._row_map = {int(idx): int(k) for k, idx in enumerate(lin_idx)}

        self.rx_mask = self._geom.build_rx_mask_full()

        self._rx_lin_idx_full = np.flatnonzero(
            self.rx_mask.flatten(order="F")
        ).astype(np.int64)
        self._rx_grid_lin_idx_full = self._rx_lin_idx_full
        self.n_rx_grid_full = int(self._rx_lin_idx_full.size)

        self.n_rx_full = int(self.rx_mask.sum())
        self._rx_lin_idx = self._rx_lin_idx_full
        self.n_rx = self.n_rx_full

        rx_elem_indices = self._geom.get_rx_elem_indices()
        self._rx_elem_indices = np.asarray(rx_elem_indices, dtype=np.int64)
        lin_each = self._geom.elem_lin_idx[rx_elem_indices].astype(np.int64)

        lin_full = self._rx_lin_idx_full
        self.idx_elem2kw = np.searchsorted(lin_full, lin_each).astype(np.int64)

        self.idx_kw2elem = np.empty(self.n_rx_full, dtype=np.int64)
        self.idx_kw2elem[self.idx_elem2kw] = np.arange(
            self.n_rx_full,
            dtype=np.int64,
        )

    def _rx_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        if self._is_offgrid():
            return self._geom.build_rx_mask_for_tx_offgrid(tx_idx)
        return self._geom.build_rx_mask_for_tx(tx_idx)

    def _src_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        if self._is_offgrid():
            return self._geom.build_src_mask_for_tx_offgrid(tx_idx)
        return self._geom.build_src_mask_for_tx(tx_idx)

    def _rx_element_positions_for_tx(self, tx_idx: Optional[int]) -> np.ndarray:
        if tx_idx is None:
            return np.arange(self.n_rx_full, dtype=np.int64)

        allow = self._geom.elem_mask[int(tx_idx)]
        return np.nonzero(allow)[0].astype(np.int64)

    def _grid_receiver_to_element_full(
        self,
        grid_data: np.ndarray,
        grid_lin: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Convert k-Wave grid-support receiver data to public element-order data.

        Snapped mode should not normally call this helper. It is specifically
        for off-grid receiver interpolation.
        """
        elem_used = self._geom.grid_data_to_active_rx_element_data(
            grid_data,
            grid_lin,
            tx_idx=tx_idx,
            dtype=np.float64,
        )

        if tx_idx is None:
            return elem_used.astype(np.float64, copy=False)

        elem_full = np.zeros((self.n_rx_full, self.nt), dtype=np.float64)
        pos = self._rx_element_positions_for_tx(tx_idx)

        if elem_used.shape[0] != pos.size:
            raise RuntimeError(
                "Off-grid receiver interpolation mismatch: "
                f"got {elem_used.shape[0]} element traces, expected {pos.size}."
            )

        elem_full[pos, :] = elem_used
        return elem_full

    def _element_residual_to_grid_residual(
        self,
        residual_elem_full: np.ndarray,
        grid_lin: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply the transpose of the off-grid receiver interpolation:
            element residual -> grid-support residual.
        """
        residual_elem_full = np.asarray(residual_elem_full, dtype=np.float32)

        if residual_elem_full.shape != (self.n_rx_full, self.nt):
            raise ValueError(
                f"residual element shape mismatch, got {residual_elem_full.shape}, "
                f"expect {(self.n_rx_full, self.nt)}"
            )

        if tx_idx is None:
            residual_used = residual_elem_full
        else:
            pos = self._rx_element_positions_for_tx(tx_idx)
            residual_used = residual_elem_full[pos, :]

        return self._geom.active_rx_element_residual_to_grid_residual(
            residual_used,
            grid_lin,
            tx_idx=tx_idx,
            dtype=np.float32,
        ).astype(np.float32, copy=False)

    def _build_source_for_tx(
        self,
        tx_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._is_offgrid():
            pulse_single = (self.pulse[0] / self._src_scale).astype(
                np.float32,
                copy=True,
            )

            src_mask, p_mat, _ = self._geom.build_offgrid_source_for_tx(
                tx_idx,
                pulse_single,
                dtype=np.float32,
            )

            return src_mask, p_mat

        src_mask_single = np.zeros_like(self.src_mask)

        x, y = self.tx_pos[:, tx_idx]
        ix, iy = self._xy2idx((x, y))

        src_mask_single[iy, ix] = True

        pulse_single = (self.pulse / self._src_scale).astype(np.float32, copy=True)

        return src_mask_single, pulse_single

    def _build_encoded_source(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.enc_weights is None or self.enc_delays is None:
            raise RuntimeError("Encoding vectors are not initialized.")

        if self._is_offgrid():
            elem_signals = np.zeros((self.n_tx, self.nt), dtype=np.float32)

            for i, (w, d) in enumerate(zip(self.enc_weights, self.enc_delays)):
                if w == 0:
                    continue
                d = int(d)

                end = d + self.pulse.shape[1]
                if end > self.nt:
                    end = self.nt

                seg_len = end - d

                if seg_len > 0:
                    elem_signals[i, d:end] += (
                        float(w) * self.pulse[0, :seg_len] / self._src_scale
                    )

            src_mask, p_mat, _ = self._geom.build_offgrid_source_for_tx_elements(
                self.tx_elem_indices,
                elem_signals,
                dtype=np.float32,
            )

            return src_mask, p_mat

        p_mat = np.zeros((self.src_mask.sum(), self.nt), np.float32)

        for w, d, (x, y) in zip(
            self.enc_weights,
            self.enc_delays,
            self.tx_pos.T,
        ):
            if w == 0:
                continue
            ix, iy = self._xy2idx((x, y))
            row = self._row_map[iy + ix * self.ny]

            end = d + self.pulse.shape[1]
            if end > self.nt:
                end = self.nt

            seg_len = end - d

            if seg_len > 0:
                p_mat[row, d:end] = (
                    w * self.pulse[0, :seg_len] / self._src_scale
                )

        return self.src_mask, p_mat


    # ================================================================
    # observation helpers
    # ================================================================
    def set_obs(self, data_tx_rx_t: np.ndarray) -> None:
        if data_tx_rx_t.shape[0] != self.n_tx:
            print(
                f"[TDO-OBS][ERROR] Tx dim mismatch: "
                f"got {data_tx_rx_t.shape[0]}, expect {self.n_tx}"
            )
            raise ValueError("Tx dimension mismatch in set_obs()")

        if data_tx_rx_t.shape[1] != self.n_rx_full:
            print(
                f"[TDO-OBS][ERROR] Rx dim mismatch: "
                f"got {data_tx_rx_t.shape[1]}, expect {self.n_rx_full}"
            )
            raise ValueError(
                f"Expected obs to have n_rx={self.n_rx_full}, "
                f"got {data_tx_rx_t.shape[1]}"
            )

        nt_obs = data_tx_rx_t.shape[-1]
        pad_len = 0

        if self.use_encoding:
            if nt_obs != self.nt_record:
                raise ValueError(
                    f"[TDO-OBS][ERROR] Encoding mode expects obs nt={self.nt_record}, "
                    f"got nt={nt_obs}."
                )

            pad_len = self.nt - nt_obs

            if pad_len < 0:
                raise ValueError(
                    f"[TDO-OBS][ERROR] Internal nt/nt_record mismatch: "
                    f"nt={self.nt}, nt_record={self.nt_record}"
                )

            if pad_len > 0:
                data_tx_rx_t = np.pad(
                    data_tx_rx_t,
                    ((0, 0), (0, 0), (0, pad_len)),
                )
        else:
            if nt_obs != self.nt:
                raise ValueError(
                    f"[TDO-OBS][ERROR] Non-encoding mode expects obs nt={self.nt}, "
                    f"got nt={nt_obs}."
                )

        data_kw = data_tx_rx_t[:, self.idx_kw2elem, :]
        self.obs_data_full = data_kw.astype(np.float64, copy=False)

        if self.use_encoding:
            if self.enc_weights is not None:
                self.renew_encoded_obs()
            else:
                enc_kw = self.obs_data_full
                self._fields["obs_data"] = enc_kw[:, self.idx_elem2kw, :]
                self._fields["obs_data_kw"] = enc_kw
        else:
            self._fields["obs_data"] = self.obs_data_full[:, self.idx_elem2kw, :]
            self._fields["obs_data_kw"] = self.obs_data_full

        Tx, Rx, nt_final = data_tx_rx_t.shape
        mode = "enc" if self.use_encoding else "seq"
        print(
            f"[TDO-OBS] set_obs | mode={mode}, shape={Tx}×{Rx}×{nt_final}, "
            f"order=element, pad={pad_len} samp"
        )

    def _shift_right(self, arr: np.ndarray, d: int) -> np.ndarray:
        if d == 0:
            return arr
        return np.pad(arr, ((0, 0), (d, 0)))[:, : self.nt]

    def get_encoded_obs(self) -> np.ndarray:
        if (
            self.obs_data_full is None
            or self.enc_weights is None
            or self.enc_delays is None
        ):
            raise RuntimeError("obs_data_full or encoding vectors not ready")

        enc = np.zeros((1, self.n_rx_full, self.nt), dtype=self.obs_data_full.dtype)

        for w, d, shot in zip(self.enc_weights, self.enc_delays, self.obs_data_full):
            if w == 0:
                continue
            enc += w * self._shift_right(shot, int(d))

        return enc

    def renew_encoded_obs(self):
        if self.use_encoding:
            enc_kw = self.get_encoded_obs()
            self._fields["obs_data"] = enc_kw[:, self.idx_elem2kw, :]
            self._fields["obs_data_kw"] = enc_kw

    def get_field(self, key: str) -> np.ndarray:
        if key not in self._fields:
            raise KeyError(f"field '{key}' not found")
        return self._fields[key]

    def _n_rx_print(self, tx_idx: Optional[int] = None) -> int:
        if tx_idx is None:
            return self.n_rx_full

        if self._is_offgrid():
            return int(np.count_nonzero(self._geom.elem_mask[int(tx_idx)]))

        rx_mask_tx = self._geom.build_rx_mask_for_tx(tx_idx)
        return int(rx_mask_tx.sum())

    def _kwave_cpp_binary_name(self) -> str:
        binary_name = (
            "kspaceFirstOrder-CUDA"
            if self._kwave_device == "gpu"
            else "kspaceFirstOrder-OMP"
        )
        if kwave.PLATFORM == "windows":
            binary_name += ".exe"
        return binary_name


    @staticmethod
    def _known_kwave_hdf5_macos_issue(exc: BaseException) -> str | None:
        stderr = getattr(exc, "stderr", "") or ""
        stdout = getattr(exc, "stdout", "") or ""
        text = "\n".join(part for part in (str(exc), stderr, stdout) if part)
        if "Library not loaded" in text and "libhdf5" in text and ".dylib" in text:
            return (
                "k-Wave C++ backend failed to start on macOS because the binary "
                "could not load its HDF5 dylib. With k-wave-python>=0.6.2 this "
                "usually means the selected binary is stale or was built against "
                'a different local HDF5 install. Use `kwave_backend="python"` '
                "for the in-process solver, reinstall k-wave-python, or point "
                "Chirpy at a working custom C++ binary via `binary_path` / "
                "`CHIRPY_KWAVE_BIN`."
            )
        return None


    def _reraise_known_kwave_cpp_issue(
        self, exc: BaseException, *, binary_path: Path | None = None
    ) -> None:
        message = self._known_kwave_hdf5_macos_issue(exc)
        if message is None:
            return
        if binary_path is not None:
            message = f"{message} Attempted binary: {binary_path}."
        raise RuntimeError(message) from exc


    def _kwave_unified_kwargs(self) -> dict:
        """
        Build keyword arguments for k-wave-python >= 0.6 unified
        kspaceFirstOrder(...).

        We still construct the legacy SimulationOptions /
        SimulationExecutionOptions objects, then convert them with
        kwave.compat.options_to_kwargs().  However, for a 2D grid,
        options_to_kwargs() can return legacy 3-component PML tuples
        (x/y/z).  The unified kspaceFirstOrder() normalises PML by kgrid.dim
        and therefore accepts only a scalar or a 1-to-2 element sequence for
        this 2D WaveOperator.  We explicitly overwrite PML kwargs with the
        2D values used by this operator.

        Internal grid order is kWaveGrid(N=[ny, nx], spacing=[dy, dx]), so
        length-2 PML tuples follow (y, x).
        """
        if options_to_kwargs is None:
            raise RuntimeError(
                "kwave.compat.options_to_kwargs is unavailable. "
                "Please use k-wave-python >= 0.6."
            )

        kwargs = options_to_kwargs(
            simulation_options=self.sim_opts,
            execution_options=self.exec_opts,
        )

        # Drop legacy per-axis PML kwargs if the compatibility bridge created
        # them.  The unified API wants pml_size / pml_alpha.
        for key in (
            "pml_x_size",
            "pml_y_size",
            "pml_z_size",
            "pml_x_alpha",
            "pml_y_alpha",
            "pml_z_alpha",
        ):
            kwargs.pop(key, None)

        # IMPORTANT:
        # kWaveGrid was constructed as N=[ny, nx], spacing=[dy, dx].
        # Therefore the 2D unified API tuple order should be (y, x).
        kwargs["pml_size"] = (
            int(self.pml_y_size),
            int(self.pml_x_size),
        )
        kwargs["pml_alpha"] = (
            float(self.pml_y_alpha),
            float(self.pml_x_alpha),
        )
        kwargs["pml_inside"] = bool(self.pml_inside)

        # Preserve the old SimulationOptions numerical defaults explicitly.
        # These are accepted by kspaceFirstOrder() in k-wave-python 0.6.x.
        kwargs["use_sg"] = True
        kwargs["use_kspace"] = True
        kwargs["smooth_p0"] = True

        # Respect the selected backend independently of the execution device.
        kwargs["backend"] = self._kwave_backend
        kwargs["device"] = self._kwave_device
        kwargs["quiet"] = not self.verbose
        kwargs["debug"] = False
        kwargs["save_only"] = False

        # Match SimulationOptions(data_cast="single") for the pure Python solver.
        # k-wave-python 0.6.2 accepts dtype; unsupported kwargs are filtered below.
        kwargs["dtype"] = self._kwave_dtype

        if self._binary_path is not None:
            kwargs["binary_path"] = self._binary_path

        # Keep only parameters accepted by the installed kspaceFirstOrder().
        # This avoids failures if options_to_kwargs returns legacy-only keys.
        try:
            import inspect

            sig = inspect.signature(kspaceFirstOrder)
            accepted = set(sig.parameters.keys())
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        except Exception:
            pass

        if self.verbose:
            print(
                "[WaveOperator] kspaceFirstOrder kwargs → "
                f"pml_size={kwargs.get('pml_size')}, "
                f"pml_alpha={kwargs.get('pml_alpha')}, "
                f"pml_inside={kwargs.get('pml_inside')}, "
                f"backend={kwargs.get('backend')}, "
                f"device={kwargs.get('device')}, "
                f"dtype={kwargs.get('dtype')}"
            )

        return kwargs

    # ================================================================
    # k-Wave low-level wrapper
    # ================================================================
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
        """
        Low-level k-Wave wrapper.

        Public/internal convention:
            - source p_mat is ordered by src_mask.flatten(order='F')
            - receiver rows returned by this method are ordered exactly as the
              old WaveOperator expected
            - full wavefield is returned as (nt, ny, nx)

        k-wave-python Python backend convention:
            - source.p rows follow mask.flatten(order='C')
            - sensor output rows follow mask.flatten(order='C')

        This method is the boundary where the two conventions are converted.
        """
        src_mask = np.asarray(src_mask, dtype=bool)

        if src_mask.shape != (self.ny, self.nx):
            raise ValueError(
                f"src_mask shape mismatch, got {src_mask.shape}, "
                f"expect {(self.ny, self.nx)}"
            )

        source_rows_order = str(source_rows_order).upper()
        if source_rows_order == "F":
            # Existing public/internal convention.
            p_mat_kw = self._pmat_internal_f_to_kwave_c(src_mask, p_mat)
        elif source_rows_order == "C":
            # Accelerated packed Born sources can be constructed directly in
            # the row order consumed by the Python k-Wave backend.  This
            # avoids a second source-sized host allocation and permutation.
            p_mat_kw = np.asarray(p_mat, dtype=np.float32)
            expected = (int(np.count_nonzero(src_mask)), self.nt)
            if p_mat_kw.shape != expected:
                raise ValueError(
                    f"C-order p_mat shape mismatch, got {p_mat_kw.shape}, "
                    f"expect {expected}"
                )
            p_mat_kw = np.ascontiguousarray(p_mat_kw, dtype=np.float32)
        else:
            raise ValueError(
                "source_rows_order must be 'F' or 'C', "
                f"got {source_rows_order!r}"
            )

        p_mat_kw = reorder_rows_for_mask(
            p_mat_kw, src_mask, from_order="C", to_order=self._kwave_source_order,
        )

        grid = copy.deepcopy(self._grid_tpl)
        medium = copy.deepcopy(self.medium)

        ks = kSource()
        ks.mask = ks.p_mask = src_mask
        ks.p = p_mat_kw
        ks.p_mode = self.src_mode

        if full_wf:
            raw_mask = np.ones((self.ny, self.nx), dtype=bool)
        else:
            raw_mask = (
                np.asarray(sensor_mask_override, dtype=bool)
                if sensor_mask_override is not None
                else np.asarray(self.rx_mask, dtype=bool)
            )

        if raw_mask.shape != (self.ny, self.nx):
            raise ValueError(
                f"sensor mask shape mismatch, got {raw_mask.shape}, "
                f"expect {(self.ny, self.nx)}"
            )

        sensor = kSensor(mask=raw_mask, record=["p"])

        try:
            solve = _python_simulation if self.kwave_backend == "python" else kspaceFirstOrder
            out = solve(
                grid, medium, ks, sensor, **self._kwave_unified_kwargs(),
            )
        except subprocess.CalledProcessError as exc:
            binary = self.binary_path
            if self.kwave_backend == "cpp" and binary is None:
                binary = Path(kwave.BINARY_PATH) / self._kwave_cpp_binary_name()
            self._reraise_known_kwave_cpp_issue(exc, binary_path=binary)
            raise

        raw = self._sensor_raw_to_grid_rows(out["p"], n_sensor=int(raw_mask.sum()))
        raw = reorder_rows_for_mask(
            raw, raw_mask, from_order=self._kwave_output_order, to_order="C",
        )

        # ------------------------------------------------------------------
        # full wavefield path
        # ------------------------------------------------------------------
        if full_wf:
            p_rows_full_c = self._sensor_raw_to_grid_rows(
                raw,
                n_sensor=self.ny * self.nx,
            )

            wf = self._full_grid_rows_c_to_wf(p_rows_full_c)

            if self._is_offgrid():
                if sensor_mask_override is None:
                    lin_cur_f = self._rx_grid_lin_idx_full
                else:
                    lin_cur_f = self._mask_lin_f(sensor_mask_override)

                rec_grid = self._select_sensor_rows_c_as_internal_f(
                    p_rows_full_c,
                    raw_mask,
                    lin_cur_f,
                )

                rec_full = self._grid_receiver_to_element_full(
                    rec_grid,
                    lin_cur_f,
                    tx_idx=receiver_tx_idx,
                )

                return wf, rec_full

            if sensor_mask_override is None:
                lin_cur_f = self._rx_lin_idx_full

                rec_full = self._select_sensor_rows_c_as_internal_f(
                    p_rows_full_c,
                    raw_mask,
                    lin_cur_f,
                )
            else:
                lin_full_f = self._rx_lin_idx_full
                lin_cur_f = self._mask_lin_f(sensor_mask_override)

                rec_used = self._select_sensor_rows_c_as_internal_f(
                    p_rows_full_c,
                    raw_mask,
                    lin_cur_f,
                )

                pos = np.searchsorted(lin_full_f, lin_cur_f)

                if (
                    pos.size != lin_cur_f.size
                    or np.any(pos < 0)
                    or np.any(pos >= lin_full_f.size)
                    or np.any(lin_full_f[pos] != lin_cur_f)
                ):
                    raise RuntimeError(
                        "Tx-specific receiver mask contains points outside "
                        "the full receiver mask."
                    )

                rec_full = np.zeros(
                    (self.n_rx_full, self.nt),
                    dtype=rec_used.dtype,
                )
                rec_full[pos, :] = rec_used

            return wf, rec_full

        # ------------------------------------------------------------------
        # receiver-only path
        # ------------------------------------------------------------------
        p_rows_c = self._sensor_raw_to_grid_rows(
            raw,
            n_sensor=int(np.count_nonzero(raw_mask)),
        )

        if self._is_offgrid():
            if sensor_mask_override is None:
                lin_cur_f = self._rx_grid_lin_idx_full
            else:
                lin_cur_f = self._mask_lin_f(sensor_mask_override)

            rec_grid = self._select_sensor_rows_c_as_internal_f(
                p_rows_c,
                raw_mask,
                lin_cur_f,
            )

            rec_full = self._grid_receiver_to_element_full(
                rec_grid,
                lin_cur_f,
                tx_idx=receiver_tx_idx,
            )

            return None, rec_full

        if sensor_mask_override is None:
            lin_cur_f = self._rx_lin_idx_full

            rec = self._select_sensor_rows_c_as_internal_f(
                p_rows_c,
                raw_mask,
                lin_cur_f,
            )

            return None, rec

        lin_full_f = self._rx_lin_idx_full
        lin_cur_f = self._mask_lin_f(sensor_mask_override)

        rec_used = self._select_sensor_rows_c_as_internal_f(
            p_rows_c,
            raw_mask,
            lin_cur_f,
        )

        pos = np.searchsorted(lin_full_f, lin_cur_f)

        if (
            pos.size != lin_cur_f.size
            or np.any(pos < 0)
            or np.any(pos >= lin_full_f.size)
            or np.any(lin_full_f[pos] != lin_cur_f)
        ):
            raise RuntimeError(
                "Tx-specific receiver mask contains points outside the full "
                "receiver mask."
            )

        rec_full = np.zeros((self.n_rx_full, self.nt), dtype=rec_used.dtype)
        rec_full[pos, :] = rec_used

        return None, rec_full

    # ================================================================
    # single-shot helpers
    # ================================================================
    def _forward_shot(
        self,
        tx_idx: int,
        *,
        rx_mask_tx: np.ndarray,
        full_wf: bool,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        if self.use_encoding:
            raise RuntimeError("_forward_shot only valid when use_encoding=False")

        src_mask_single, pulse_single = self._build_source_for_tx(tx_idx)

        wf_tx, rec_kw = self._run_sim(
            src_mask_single,
            pulse_single,
            full_wf=full_wf,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=(tx_idx if self._is_offgrid() else None),
        )

        return wf_tx, rec_kw

    # ================================================================
    # forward
    # ================================================================
    def forward(self, model: np.ndarray, *, kind: str = "c") -> np.ndarray:
        self._update_medium_from_model(model, kind=kind)
        return self._forward_impl()

    def _forward_impl(self) -> np.ndarray:
        if self.use_encoding and self.enc_weights is None:
            self.enc_weights = self.rng.choice([-1, 1], self.n_tx).astype(np.float32)
            self.enc_delays = (
                self.rng.integers(0, self.tau_step + 1, self.n_tx, dtype=np.int32)
                if self.tau_step > 0
                else np.zeros(self.n_tx, np.int32)
            )

            if self.obs_data_full is not None:
                self.renew_encoded_obs()

        WF_list = []
        REC_list = []
        full = self.record_full_wf

        if self.use_encoding:
            with self._progress.task(total=1, desc="Forward(enc)", unit="run") as upd:
                t0 = time.time()

                src_mask_enc, p_mat = self._build_encoded_source()

                wf, rec_kw = self._run_sim(
                    src_mask_enc,
                    p_mat,
                    full_wf=full,
                    sensor_mask_override=None,
                    receiver_tx_idx=None,
                )

                if wf is not None:
                    WF_list.append(wf)

                REC_list.append(rec_kw[None])
                upd(1)

            elapsed = time.time() - t0

            dmin = int(np.min(self.enc_delays)) if self.enc_delays is not None else 0
            dmax = int(np.max(self.enc_delays)) if self.enc_delays is not None else 0

            print(
                f"[TDO-FWD] enc | nt={self.nt}, rx={self._n_rx_print()}, "
                f"delays={dmin * self.dt * 1e6:.1f}-{dmax * self.dt * 1e6:.1f} µs | "
                f"done in {elapsed:.2f}s"
            )

        else:
            t_sum = 0.0
            t_all_start = time.time()

            tx_iterator = self._progress.iter(
                range(self.n_tx),
                total=self.n_tx,
                desc="Forward",
                unit="shot",
            )

            for i in tx_iterator:
                start_i = time.time()

                rx_mask_tx = self._rx_mask_for_tx(i)

                wf, rec_kw = self._forward_shot(
                    tx_idx=i,
                    rx_mask_tx=rx_mask_tx,
                    full_wf=full,
                )

                if full and wf is not None:
                    WF_list.append(wf)

                REC_list.append(rec_kw[None])

                t_sum += time.time() - start_i

            total = time.time() - t_all_start
            mean_shot = t_sum / self.n_tx if self.n_tx > 0 else 0.0

            print(
                f"[TDO-FWD] Done | shots={self.n_tx}, "
                f"total={total:.2f}s, mean/shot={mean_shot:.2f}s"
            )

        Fm_kw = np.concatenate(REC_list, axis=0).astype(np.float64)
        Fm = Fm_kw[:, self.idx_elem2kw, :]

        self._cache = SimpleNamespace(
            model_c=self.model_c.copy(),
            model_a=self.model_a.copy(),
            WF=(np.stack(WF_list) if WF_list else None),
            has_full_wf=bool(full and len(WF_list) > 0),
            fwd_data_kw=Fm_kw.copy(),
            fwd_data=Fm.copy(),
        )

        self._fields["fwd_data"] = Fm
        self._fields["fwd_data_kw"] = Fm_kw

        if full and WF_list:
            self._fields["wf_fwd"] = self._cache.WF

        return Fm

    # ================================================================
    # adjoint
    # ================================================================
    def _adjoint_shot(
        self,
        tx_idx: int,
        residual_tx_kw: np.ndarray,
        *,
        adjoint_source_integral: str = "trapezoid",
    ) -> np.ndarray:
        if self.use_encoding:
            raise RuntimeError("_adjoint_shot only valid when use_encoding=False")

        rx_mask_tx = self._rx_mask_for_tx(tx_idx)

        if self._is_offgrid():
            lin_cur = np.flatnonzero(rx_mask_tx.flatten(order="F")).astype(np.int64)
            q_used = self._element_residual_to_grid_residual(
                residual_tx_kw,
                lin_cur,
                tx_idx=tx_idx,
            )
            q_rev_used = q_used[:, ::-1].astype(np.float32, copy=False)
        else:
            lin_full = self._rx_lin_idx_full
            lin_cur = np.flatnonzero(rx_mask_tx.flatten(order="F"))
            pos = np.searchsorted(lin_full, lin_cur)

            q_rev_used = residual_tx_kw[pos][:, ::-1].astype(np.float32, copy=False)

        p_src = self._integrate_adjoint_receiver_source(
            q_rev_used,
            mode=adjoint_source_integral,
        )
        p_src = p_src / self._src_scale

        p_src = self._apply_inverse_pressure_source_scaling_at_mask(
            p_src,
            rx_mask_tx,
        )

        wf, _ = self._run_sim(
            rx_mask_tx,
            p_src,
            full_wf=True,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=(tx_idx if self._is_offgrid() else None),
        )

        lam_tx = wf[::-1].astype(np.float32)

        return lam_tx

    def adjoint(
        self,
        residual: np.ndarray,
        *,
        adjoint_source_integral: str = "trapezoid",
    ) -> np.ndarray:
        lam = np.zeros((self.nt, self.ny, self.nx), np.float32)

        residual_kw = residual[:, self.idx_kw2elem, :].astype(np.float32, copy=False)

        if self.use_encoding:
            with self._progress.task(total=1, desc="Forward(enc)", unit="run") as upd:
                t0 = time.time()

                if self._is_offgrid():
                    # In off-grid mode, residual_kw[0] is still public
                    # element-order receiver data. The encoded adjoint source
                    # must be placed on the off-grid receiver support grid:
                    #
                    #     q_grid = M_rx^T q_element
                    #
                    # before time reversal, trapezoid integration, and k-Wave
                    # pressure-source scaling are applied.
                    q_used = self._element_residual_to_grid_residual(
                        residual_kw[0],
                        self._rx_grid_lin_idx_full,
                        tx_idx=None,
                    )
                    q_rev = q_used[:, ::-1].astype(np.float32, copy=False)
                else:
                    q_rev = residual_kw[0][:, ::-1].astype(np.float32, copy=False)

                p_src = self._integrate_adjoint_receiver_source(
                    q_rev,
                    mode=adjoint_source_integral,
                )
                p_src = p_src / self._src_scale

                p_src = self._apply_inverse_pressure_source_scaling_at_mask(
                    p_src,
                    self.rx_mask,
                )

                wf, _ = self._run_sim(
                    self.rx_mask,
                    p_src,
                    full_wf=True,
                    receiver_tx_idx=None,
                )

                lam += wf[::-1]
                upd(1)

            elapsed = time.time() - t0

            print(
                f"[TDO-ADJ] enc | nt={self.nt}, rx={self._n_rx_print()} | "
                f"done in {elapsed:.2f}s"
            )

        else:
            N = residual_kw.shape[0]

            t_sum = 0.0
            t_all_start = time.time()

            tx_iterator = self._progress.iter(
                range(N),
                total=N,
                desc="Adjoint",
                unit="shot",
            )

            for tx in tx_iterator:
                start_i = time.time()

                lam_tx = self._adjoint_shot(
                    tx_idx=tx,
                    residual_tx_kw=residual_kw[tx],
                    adjoint_source_integral=adjoint_source_integral,
                )

                lam += lam_tx

                t_sum += time.time() - start_i

            total = time.time() - t_all_start
            mean_shot = t_sum / N if N > 0 else 0.0

            print(
                f"[TDO-ADJ] Done | shots={N}, "
                f"total={total:.2f}s, mean/shot={mean_shot:.2f}s"
            )

        lam = lam.astype(np.float64)
        self._fields["wf_adj"] = lam

        return lam

    # ================================================================
    # public hooks
    # ================================================================
    def get_forward_fields(self) -> np.ndarray:
        if self._cache is None or self._cache.WF is None:
            raise RuntimeError("forward(record_full_wf=True) was not run")
        return self._cache.WF

    def simulate(self, *, time_axis=None) -> AcquisitionData:
        t0 = time.time()

        data = self._forward_impl()
        t_fwd = time.time() - t0

        if time_axis is None:
            time_axis = self.time_axis

        acq = AcquisitionData(
            array=data,
            tx_array=self.tx_array,
            grid=self.img_grid,
            time=time_axis,
        )

        Tx, Rx, nt = data.shape

        print(
            f"[TDO-SIM] simulate | forward={t_fwd:.2f}s → "
            f"AcquisitionData(Tx={Tx}, Rx={Rx}, nt={nt})"
        )

        return acq

    # ================================================================
    # Tx sub-sampling
    # ================================================================
    def set_tx_subset(self, tx_role_indices: Optional[np.ndarray]) -> None:
        """
        Select rows of the operator's initial Tx axis.

        ``tx_role_indices`` are zero-based indices into the Tx axis supplied
        when this WaveOperator was constructed. They are not global transducer
        element IDs. Passing None restores the complete initial Tx set.
        """
        if self.use_encoding:
            raise RuntimeError("set_tx_subset is only supported when use_encoding=False")

        if self._obs_elem_full is None:
            raise RuntimeError(
                "Full observations not stored; set_tx_subset requires non-encoding "
                "initialization with data."
            )

        if tx_role_indices is None:
            tx_idx = np.arange(self._n_tx_full, dtype=np.int64)
        else:
            tx_idx = np.asarray(tx_role_indices, dtype=np.int64).ravel()

            if tx_idx.size == 0:
                raise ValueError("tx_role_indices must contain at least one Tx")

            if np.any(tx_idx < 0) or np.any(tx_idx >= self._n_tx_full):
                raise ValueError("tx_role_indices out of range")

            if np.unique(tx_idx).size != tx_idx.size:
                raise ValueError("tx_role_indices must not contain duplicates")

        # Map the requested initial-axis indices through the exact element IDs
        # active at operator construction. Using geom.tx_all here would be
        # wrong whenever the geometry had already selected/reordered Tx.
        elem_subset = self._tx_elem_indices_full[tx_idx]

        self._geom.select_tx(indices=elem_subset)

        self.tx_elem_indices = self._geom.get_tx_elem_indices()
        self.n_tx = self.tx_elem_indices.size
        self.tx_pos = self.tx_array.positions[:, self.tx_elem_indices].astype(float)

        self._refresh_geometry_runtime()

        obs_subset = self._obs_elem_full[tx_idx, :, :]
        self.set_obs(obs_subset)

        self._cache = None

        print(f"[WaveOperator] set_tx_subset → Tx={self.n_tx}/{self._n_tx_full}")

    # ================================================================
    # born / linearized forward helpers
    # ================================================================
    def _cache_matches_current_medium(self) -> bool:
        if self._cache is None:
            return False

        mc = getattr(self._cache, "model_c", None)
        ma = getattr(self._cache, "model_a", None)

        if mc is None or ma is None:
            return False

        return np.array_equal(mc, self.model_c) and np.array_equal(ma, self.model_a)

    def ensure_forward_cache(self, *, full_wf: bool = True) -> None:
        need_run = False

        if not self._cache_matches_current_medium():
            need_run = True
        elif full_wf and (
            self._cache is None
            or getattr(self._cache, "WF", None) is None
            or not bool(getattr(self._cache, "has_full_wf", False))
        ):
            need_run = True

        if not need_run:
            return

        old_full = self.record_full_wf

        try:
            if full_wf:
                self.record_full_wf = True

            self._forward_impl()

        finally:
            self.record_full_wf = old_full

    def _source_field_to_mask_and_pmat(
        self,
        source_field_tyx: np.ndarray,
        *,
        tol: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(source_field_tyx, dtype=np.float32)

        if q.shape != (self.nt, self.ny, self.nx):
            raise ValueError(
                f"source_field_tyx shape mismatch, got {q.shape}, "
                f"expect {(self.nt, self.ny, self.nx)}"
            )

        activity = np.max(np.abs(q), axis=0) > float(tol)

        if not np.any(activity):
            raise ValueError(
                "Custom source field has no active grid points. "
                "Check source construction or reduce src_tol."
            )

        src_mask = activity.astype(bool, copy=False)

        q_flat = q.reshape(self.nt, self.ny * self.nx, order="F")
        lin_idx = np.flatnonzero(src_mask.flatten(order="F"))
        p_mat = q_flat[:, lin_idx].T

        return src_mask, np.ascontiguousarray(p_mat, dtype=np.float32)

    def run_custom_source_field(
        self,
        source_field_tyx: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        src_mask, p_mat = self._source_field_to_mask_and_pmat(
            source_field_tyx,
            tol=src_tol,
        )

        wf, rec_kw = self._run_sim(
            src_mask,
            p_mat,
            full_wf=full_wf,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
        )

        return wf, rec_kw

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
        """Run an already packed pressure source without rebuilding it.

        By default, ``p_mat`` uses the operator's internal Fortran source-row
        order.  ``source_rows_order='C'`` accepts rows already ordered as
        ``flatnonzero(source_mask.flatten(order='C'))`` and passes them to the
        Python k-Wave backend without a source-sized permutation.

        Existing dense-source methods remain unchanged.
        """
        mask = np.asarray(source_mask, dtype=bool)
        packed = np.asarray(p_mat, dtype=np.float32)

        if mask.shape != (self.ny, self.nx):
            raise ValueError(
                f"source_mask shape mismatch, got {mask.shape}, "
                f"expect {(self.ny, self.nx)}"
            )
        if packed.ndim != 2:
            raise ValueError(
                f"p_mat must have shape (n_source, nt), got {packed.shape}"
            )
        n_source = int(np.count_nonzero(mask))
        if packed.shape != (n_source, self.nt):
            raise ValueError(
                f"p_mat shape mismatch, got {packed.shape}, "
                f"expect {(n_source, self.nt)}"
            )
        if n_source == 0:
            raise ValueError("source_mask has no active source points")

        source_rows_order = str(source_rows_order).upper()
        if source_rows_order not in {"F", "C"}:
            raise ValueError(
                "source_rows_order must be 'F' or 'C', "
                f"got {source_rows_order!r}"
            )

        return self._run_sim(
            mask,
            np.ascontiguousarray(packed, dtype=np.float32),
            full_wf=full_wf,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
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
        """Linearized forward solve from an already packed pressure source.

        The returned receiver data follow the same public element order and
        shape convention as :meth:`linearized_forward_shot`.
        """
        if self.use_encoding:
            if tx_idx is not None:
                raise ValueError("tx_idx must be None when use_encoding=True")

            wf, rec_kw = self.run_custom_source_packed(
                source_mask,
                p_mat,
                sensor_mask_override=None,
                receiver_tx_idx=None,
                full_wf=full_wf,
                source_rows_order=source_rows_order,
            )
        else:
            if tx_idx is None:
                raise ValueError("tx_idx must be provided when use_encoding=False")
            if tx_idx < 0 or tx_idx >= self.n_tx:
                raise ValueError(f"tx_idx out of range: {tx_idx}")

            rx_mask_tx = self._rx_mask_for_tx(int(tx_idx))
            wf, rec_kw = self.run_custom_source_packed(
                source_mask,
                p_mat,
                sensor_mask_override=rx_mask_tx,
                receiver_tx_idx=(int(tx_idx) if self._is_offgrid() else None),
                full_wf=full_wf,
                source_rows_order=source_rows_order,
            )

        delta_d_elem = rec_kw[self.idx_elem2kw, :][None, :, :]
        return wf, delta_d_elem

    def linearized_forward_shot(
        self,
        source_field_tyx: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        if self.use_encoding:
            if tx_idx is not None:
                raise ValueError("tx_idx must be None when use_encoding=True")

            wf, rec_kw = self.run_custom_source_field(
                source_field_tyx,
                sensor_mask_override=None,
                receiver_tx_idx=None,
                full_wf=full_wf,
                src_tol=src_tol,
            )

            delta_d_elem = rec_kw[self.idx_elem2kw, :][None, :, :]

            return wf, delta_d_elem

        if tx_idx is None:
            raise ValueError("tx_idx must be provided when use_encoding=False")

        if tx_idx < 0 or tx_idx >= self.n_tx:
            raise ValueError(f"tx_idx out of range: {tx_idx}")

        rx_mask_tx = self._rx_mask_for_tx(tx_idx)

        wf, rec_kw = self.run_custom_source_field(
            source_field_tyx,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=(tx_idx if self._is_offgrid() else None),
            full_wf=full_wf,
            src_tol=src_tol,
        )

        delta_d_elem = rec_kw[self.idx_elem2kw, :][None, :, :]

        return wf, delta_d_elem

    def linearized_forward(
        self,
        source_fields: np.ndarray,
        *,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        sf = np.asarray(source_fields, dtype=np.float32)

        if sf.ndim == 3:
            sf = sf[None, ...]

        if sf.ndim != 4:
            raise ValueError(
                f"source_fields must have ndim=3 or 4, got shape {sf.shape}"
            )

        n_shots, nt, ny, nx = sf.shape

        if (nt, ny, nx) != (self.nt, self.ny, self.nx):
            raise ValueError(
                f"source_fields spatial/time shape mismatch, got {(nt, ny, nx)}, "
                f"expect {(self.nt, self.ny, self.nx)}"
            )

        WF_list = []
        REC_list = []

        if self.use_encoding:
            if n_shots != 1:
                raise ValueError(
                    f"encoding mode expects 1 source field, got n_shots={n_shots}"
                )

            with self._progress.task(total=1, desc="Born(enc)", unit="run") as upd:
                t0 = time.time()

                wf, delta_d_elem = self.linearized_forward_shot(
                    sf[0],
                    tx_idx=None,
                    full_wf=full_wf,
                    src_tol=src_tol,
                )

                REC_list.append(delta_d_elem)

                if full_wf and wf is not None:
                    WF_list.append(wf)

                upd(1)

            elapsed = time.time() - t0

            print(
                f"[TDO-BORN] enc | nt={self.nt}, rx={self.n_rx_full} | "
                f"done in {elapsed:.2f}s"
            )

        else:
            if n_shots != self.n_tx:
                raise ValueError(
                    f"sequential mode expects n_shots={self.n_tx}, got {n_shots}"
                )

            t_sum = 0.0
            t_all_start = time.time()

            shot_iterator = self._progress.iter(
                range(self.n_tx),
                total=self.n_tx,
                desc="Born",
                unit="shot",
            )

            for tx in shot_iterator:
                start_i = time.time()

                wf, delta_d_elem = self.linearized_forward_shot(
                    sf[tx],
                    tx_idx=tx,
                    full_wf=full_wf,
                    src_tol=src_tol,
                )

                REC_list.append(delta_d_elem)

                if full_wf and wf is not None:
                    WF_list.append(wf)

                t_sum += time.time() - start_i

            total = time.time() - t_all_start
            mean_shot = t_sum / self.n_tx if self.n_tx > 0 else 0.0

            print(
                f"[TDO-BORN] Done | shots={self.n_tx}, "
                f"total={total:.2f}s, mean/shot={mean_shot:.2f}s"
            )

        delta_d = np.concatenate(REC_list, axis=0).astype(np.float64, copy=False)
        WF_lin = np.stack(WF_list, axis=0) if (full_wf and WF_list) else None

        self._fields["born_data"] = delta_d

        if WF_lin is not None:
            self._fields["wf_born"] = WF_lin

        return WF_lin, delta_d

    def get_linearized_forward_fields(self) -> np.ndarray:
        if "wf_born" not in self._fields:
            raise RuntimeError(
                "No linearized wavefield stored. "
                "Call linearized_forward(..., full_wf=True) first."
            )
        return self._fields["wf_born"]

    # ================================================================
    # second-order / Hessian adjoint helpers
    # ================================================================
    @staticmethod
    def _has_active_source_field(
        source_field_tyx: np.ndarray,
        *,
        tol: float = 0.0,
    ) -> bool:
        q = np.asarray(source_field_tyx)

        if q.size == 0:
            return False

        return bool(np.max(np.abs(q)) > float(tol))

    def _receiver_residual_kw_to_adjoint_p_source_field(
        self,
        residual_kw: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        inverse_source_scaling: bool = True,
        tx_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Convert receiver residuals into a distributed adjoint pressure-source
        field in simulation-time order.

        In snapped mode, residual_kw is in k-Wave receiver order. In off-grid
        mode, public data are stored in element order and are first mapped to
        grid-support receiver residuals through M_rx^T.
        """
        r = np.asarray(residual_kw, dtype=np.float32)

        if r.shape != (self.n_rx_full, self.nt):
            raise ValueError(
                f"residual_kw shape mismatch, got {r.shape}, "
                f"expect {(self.n_rx_full, self.nt)}"
            )

        if self._is_offgrid():
            if sensor_mask_override is None:
                lin_cur = self._rx_grid_lin_idx_full
            else:
                mask = np.asarray(sensor_mask_override, dtype=bool)

                if mask.shape != (self.ny, self.nx):
                    raise ValueError(
                        f"sensor_mask_override shape mismatch, got {mask.shape}, "
                        f"expect {(self.ny, self.nx)}"
                    )

                lin_cur = np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

            q_used = self._element_residual_to_grid_residual(
                r,
                lin_cur,
                tx_idx=tx_idx,
            )
            q_rev_used = q_used[:, ::-1].astype(np.float32, copy=False)

        else:
            if sensor_mask_override is None:
                lin_cur = self._rx_lin_idx_full
                pos = np.arange(self.n_rx_full, dtype=np.int64)
            else:
                mask = np.asarray(sensor_mask_override, dtype=bool)

                if mask.shape != (self.ny, self.nx):
                    raise ValueError(
                        f"sensor_mask_override shape mismatch, got {mask.shape}, "
                        f"expect {(self.ny, self.nx)}"
                    )

                lin_full = self._rx_lin_idx_full
                lin_cur = np.flatnonzero(mask.flatten(order="F"))
                pos = np.searchsorted(lin_full, lin_cur)

            q_rev_used = r[pos, ::-1].astype(np.float32, copy=False)

        p_src_used = (np.cumsum(q_rev_used, axis=1) - 0.5 * q_rev_used) * self.dt
        p_src_used = p_src_used / self._src_scale

        p_field_flat = np.zeros((self.nt, self.ny * self.nx), dtype=np.float32)
        p_field_flat[:, lin_cur] = p_src_used.T

        p_field_tyx = p_field_flat.reshape(
            self.nt,
            self.ny,
            self.nx,
            order="F",
        )

        p_field_tyx = p_field_tyx.astype(np.float32, copy=False)

        if inverse_source_scaling:
            p_field_tyx = self._apply_inverse_pressure_source_scaling(p_field_tyx)

        return p_field_tyx

    def run_adjoint_source_field(
        self,
        adjoint_p_source_field_tyx: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        src_tol: float = 0.0,
    ) -> np.ndarray:
        """
        Run an adjoint solve from an already-formed pressure source field.

        The input must already be in simulation-time order and already follow
        the k-Wave pressure-source convention.

        The returned wavefield is reversed back to forward-time order.
        """
        p_field = np.asarray(adjoint_p_source_field_tyx, dtype=np.float32)

        if p_field.shape != (self.nt, self.ny, self.nx):
            raise ValueError(
                f"adjoint_p_source_field_tyx shape mismatch, got {p_field.shape}, "
                f"expect {(self.nt, self.ny, self.nx)}"
            )

        if not self._has_active_source_field(p_field, tol=src_tol):
            return np.zeros((self.nt, self.ny, self.nx), dtype=np.float64)

        wf, _ = self.run_custom_source_field(
            p_field,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
            full_wf=True,
            src_tol=src_tol,
        )

        lam = wf[::-1].astype(np.float64, copy=False)

        self._fields["wf_adj_custom"] = lam

        return lam

    def _adjoint_shot_with_pressure_source_field(
        self,
        tx_idx: int,
        residual_tx_kw: Optional[np.ndarray] = None,
        pressure_source_field_tyx: Optional[np.ndarray] = None,
        *,
        src_tol: float = 0.0,
        inverse_residual_source_scaling: bool = True,
    ) -> np.ndarray:
        """
        Per-shot adjoint solve with:

            receiver residual source
          + already-converted domain pressure source

        This method does not change _adjoint_shot().
        It only reuses the same receiver-source construction and adds an
        optional domain pressure-source field.
        """
        if self.use_encoding:
            raise RuntimeError(
                "_adjoint_shot_with_pressure_source_field is only valid when "
                "use_encoding=False"
            )

        if tx_idx < 0 or tx_idx >= self.n_tx:
            raise ValueError(f"tx_idx out of range: {tx_idx}")

        rx_mask_tx = self._rx_mask_for_tx(tx_idx).astype(bool)

        p_field = np.zeros((self.nt, self.ny, self.nx), dtype=np.float32)

        if residual_tx_kw is not None:
            p_field += self._receiver_residual_kw_to_adjoint_p_source_field(
                residual_tx_kw,
                sensor_mask_override=rx_mask_tx,
                inverse_source_scaling=inverse_residual_source_scaling,
                tx_idx=(tx_idx if self._is_offgrid() else None),
            )

        if pressure_source_field_tyx is not None:
            ps = np.asarray(pressure_source_field_tyx, dtype=np.float32)

            if ps.shape != (self.nt, self.ny, self.nx):
                raise ValueError(
                    f"pressure_source_field_tyx shape mismatch, got {ps.shape}, "
                    f"expect {(self.nt, self.ny, self.nx)}"
                )

            p_field += ps

        lam_tx = self.run_adjoint_source_field(
            p_field,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=(tx_idx if self._is_offgrid() else None),
            src_tol=src_tol,
        )

        return lam_tx.astype(np.float32, copy=False)

    def adjoint_with_pressure_source_field(
        self,
        residual: Optional[np.ndarray] = None,
        pressure_source_field: Optional[np.ndarray] = None,
        *,
        src_tol: float = 0.0,
        inverse_residual_source_scaling: bool = True,
    ) -> np.ndarray:
        """
        Back-propagate receiver residual plus already-converted domain
        pressure source field.

        This method does not change adjoint().
        It is only an additional helper for full Hessian-vector products.

        Parameters
        ----------
        residual:
            Receiver-space adjoint source in element order.

            Encoding:
                shape (1, n_rx_full, nt)

            Non-encoding:
                shape (n_tx, n_rx_full, nt)

        pressure_source_field:
            Already-converted pressure source field.

            Encoding:
                shape (nt, ny, nx)

            Non-encoding:
                either shape (nt, ny, nx), reused for all Tx,
                or shape (n_tx, nt, ny, nx), one source per Tx.

        src_tol:
            Source sparsification threshold.

        Returns
        -------
        lam:
            Adjoint wavefield in forward-time order, shape (nt, ny, nx).
            In non-encoding mode, summed over Tx.
        """
        if residual is None and pressure_source_field is None:
            raise ValueError(
                "At least one of residual or pressure_source_field must be provided."
            )

        if self.use_encoding:
            p_field = np.zeros((self.nt, self.ny, self.nx), dtype=np.float32)

            if residual is not None:
                residual_arr = np.asarray(residual, dtype=np.float32)

                if residual_arr.ndim != 3 or residual_arr.shape[0] != 1:
                    raise ValueError(
                        "Encoding adjoint_with_pressure_source_field expects "
                        f"residual shape (1, n_rx, nt), got {residual_arr.shape}"
                    )

                if residual_arr.shape[-1] != self.nt:
                    raise ValueError(
                        f"Encoding residual nt mismatch, got {residual_arr.shape[-1]}, "
                        f"expect {self.nt}"
                    )

                if residual_arr.shape[1] != self.n_rx_full:
                    raise ValueError(
                        f"Encoding residual Rx dim mismatch, got {residual_arr.shape[1]}, "
                        f"expect {self.n_rx_full}"
                    )

                residual_kw = residual_arr[:, self.idx_kw2elem, :]

                p_field += self._receiver_residual_kw_to_adjoint_p_source_field(
                    residual_kw[0],
                    sensor_mask_override=None,
                    inverse_source_scaling=inverse_residual_source_scaling,
                    tx_idx=None,
                )

            if pressure_source_field is not None:
                ps = np.asarray(pressure_source_field, dtype=np.float32)

                if ps.shape != (self.nt, self.ny, self.nx):
                    raise ValueError(
                        f"pressure_source_field shape mismatch, got {ps.shape}, "
                        f"expect {(self.nt, self.ny, self.nx)}"
                    )

                p_field += ps

            lam = self.run_adjoint_source_field(
                p_field,
                sensor_mask_override=None,
                receiver_tx_idx=None,
                src_tol=src_tol,
            ).astype(np.float64, copy=False)

            self._fields["wf_adj_hessian"] = lam

            return lam

        residual_kw_all = None

        if residual is not None:
            residual_arr = np.asarray(residual, dtype=np.float32)

            if residual_arr.ndim != 3:
                raise ValueError(
                    f"Non-encoding residual must have shape (n_tx, n_rx, nt), "
                    f"got {residual_arr.shape}"
                )

            if residual_arr.shape[0] != self.n_tx:
                raise ValueError(
                    f"Non-encoding residual Tx mismatch, got {residual_arr.shape[0]}, "
                    f"expect {self.n_tx}"
                )

            if residual_arr.shape[1] != self.n_rx_full:
                raise ValueError(
                    f"Non-encoding residual Rx dim mismatch, got {residual_arr.shape[1]}, "
                    f"expect {self.n_rx_full}"
                )

            if residual_arr.shape[-1] != self.nt:
                raise ValueError(
                    f"Non-encoding residual nt mismatch, got {residual_arr.shape[-1]}, "
                    f"expect {self.nt}"
                )

            residual_kw_all = residual_arr[:, self.idx_kw2elem, :]

        ps_arr = None

        if pressure_source_field is not None:
            ps_arr = np.asarray(pressure_source_field, dtype=np.float32)

            if ps_arr.shape == (self.nt, self.ny, self.nx):
                pass
            elif ps_arr.shape == (self.n_tx, self.nt, self.ny, self.nx):
                pass
            else:
                raise ValueError(
                    f"pressure_source_field shape mismatch, got {ps_arr.shape}, "
                    f"expect {(self.nt, self.ny, self.nx)} or "
                    f"{(self.n_tx, self.nt, self.ny, self.nx)}"
                )

        lam = np.zeros((self.nt, self.ny, self.nx), dtype=np.float32)

        for tx in range(self.n_tx):
            residual_tx_kw = None if residual_kw_all is None else residual_kw_all[tx]

            if ps_arr is None:
                ps_tx = None
            elif ps_arr.ndim == 3:
                ps_tx = ps_arr
            else:
                ps_tx = ps_arr[tx]

            lam_tx = self._adjoint_shot_with_pressure_source_field(
                tx_idx=tx,
                residual_tx_kw=residual_tx_kw,
                pressure_source_field_tyx=ps_tx,
                src_tol=src_tol,
                inverse_residual_source_scaling=inverse_residual_source_scaling,
            )

            lam += lam_tx.astype(np.float32, copy=False)

        lam = lam.astype(np.float64, copy=False)

        self._fields["wf_adj_hessian"] = lam

        return lam

    def get_hessian_adjoint_fields(self) -> np.ndarray:
        if "wf_adj_hessian" not in self._fields:
            raise RuntimeError(
                "No Hessian adjoint wavefield stored. "
                "Call adjoint_with_pressure_source_field(...) first."
            )

        return self._fields["wf_adj_hessian"]
