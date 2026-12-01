"""k-Wave configuration, source scaling, solver execution and data layout."""

from __future__ import annotations
import copy
import os
import shutil
import subprocess
import tempfile
import kwave
from typing import Optional
import numpy as np
from pathlib import Path
from chirpy.optimization.operator._kwave_order import (
    reorder_rows_for_mask,
    kwave_output_order,
    kwave_source_order,
    resolve_kwave_version,
)
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
from chirpy.optimization.operator._kwave_python import simulate as _python_simulation
from chirpy.optimization.operator._kwave_python import Simulation
from kwave.kspaceFirstOrder import _expand_for_pml_outside
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions


class _CppSubprocess:
    """Decode k-Wave's UTF-8 logs independently of the process locale."""

    def run(self, *args, **kwargs):
        if kwargs.get("text") or kwargs.get("universal_newlines"):
            kwargs.setdefault("encoding", "utf-8")
            kwargs.setdefault("errors", "replace")
        return subprocess.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(subprocess, name)


def _patch_cpp_simulation_io():
    """
    Handle upstream UTF-8 logs and stale HDF5 files without changing the
    installed k-Wave package or the application's process-wide locale.
    """
    from kwave.solvers import cpp_simulation

    # Scope this adapter to k-Wave's module; do not change subprocess.run or
    # the locale for the rest of the application.
    if not isinstance(cpp_simulation.subprocess, _CppSubprocess):
        cpp_simulation.subprocess = _CppSubprocess()
    CppSimulation = cpp_simulation.CppSimulation

    if getattr(CppSimulation._write_hdf5, "_chirpy_stale_file_fix", False):
        return
    _orig_write = CppSimulation._write_hdf5

    def _patched_write(self, filepath):
        if os.path.exists(filepath):
            os.remove(filepath)
        _orig_write(self, filepath)

    _patched_write._chirpy_stale_file_fix = True
    CppSimulation._write_hdf5 = _patched_write


class KWaveBackend:
    def __init__(self, operator):
        self.operator = operator

    def configure(
        self,
        *,
        kwave_backend,
        use_gpu,
        pml_size,
        pml_alpha,
        pml_inside,
        binary_path,
        scale_source_terms,
    ):
        """Configure a backend once, retaining legacy option attributes."""
        op = self.operator
        op.kwave_backend = str(kwave_backend).lower()
        if op.kwave_backend not in {"cpp", "python"}:
            raise ValueError("kwave_backend must be 'cpp' or 'python'.")
        if op.kwave_backend == "python" and binary_path is not None:
            raise ValueError("binary_path is only supported when kwave_backend='cpp'.")
        op.use_gpu = bool(use_gpu)
        op._kwave_backend = op.kwave_backend
        op._kwave_device = "gpu" if op.use_gpu else "cpu"
        op._kwave_dtype = np.float32
        if binary_path is None and op.kwave_backend == "cpp":
            candidate = Path(os.environ.get("CHIRPY_KWAVE_BIN", "")).expanduser()
            binary_path = candidate if candidate.is_file() else None
        op.binary_path = (
            Path(binary_path).expanduser() if binary_path is not None else None
        )
        op._use_custom_cpp_binary = (
            op.kwave_backend == "cpp" and op.binary_path is not None
        )
        op._custom_binary_tmpdir = op._staged_binary_path = None
        if op.kwave_backend == "cpp":
            _patch_cpp_simulation_io()
        if op._use_custom_cpp_binary:
            op._custom_binary_tmpdir = tempfile.TemporaryDirectory(
                prefix="chirpy_kwave_bin_"
            )
            op._staged_binary_path = (
                Path(op._custom_binary_tmpdir.name) / self._kwave_cpp_binary_name()
            )
            shutil.copy2(op.binary_path, op._staged_binary_path)
            op._staged_binary_path.chmod(op._staged_binary_path.stat().st_mode | 0o755)
        op._binary_path = (
            str(op._staged_binary_path) if op._staged_binary_path is not None else None
        )
        op._kwave_version = resolve_kwave_version(kwave)
        doc = getattr(kspaceFirstOrder, "__doc__", None)
        op._kwave_output_order = kwave_output_order(op._kwave_version, docstring=doc)
        op._kwave_source_order = kwave_source_order(
            op._kwave_version, backend=op.kwave_backend, docstring=doc
        )
        op.pml_x_size = op.pml_y_size = int(pml_size)
        op.pml_x_alpha = op.pml_y_alpha = float(pml_alpha)
        op.pml_inside = bool(pml_inside)
        op._scale_source_terms = bool(scale_source_terms)
        op.sim_opts = SimulationOptions(
            save_to_disk=False,
            pml_x_size=op.pml_x_size,
            pml_y_size=op.pml_y_size,
            pml_x_alpha=op.pml_x_alpha,
            pml_y_alpha=op.pml_y_alpha,
            scale_source_terms=op._scale_source_terms,
            data_cast="single",
            pml_inside=op.pml_inside,
            use_sg=True,
            use_kspace=True,
            smooth_p0=True,
        )
        op.exec_opts = SimulationExecutionOptions(
            is_gpu_simulation=op.use_gpu,
            binary_path=op._binary_path,
            backend="python"
            if op.kwave_backend == "python"
            else "CUDA"
            if op.use_gpu
            else "OMP",
            show_sim_log=op.verbose,
            verbose_level=1 if op.verbose else 0,
        )

    def create_simulation(self, mask, source_rows, rx_mask=None):
        """Prepare the same Python time-stepper used by full propagation."""
        op = self.operator
        source = kSource()
        source.mask = source.p_mask = mask
        source.p = self._pmat_internal_f_to_kwave_c(mask, source_rows)
        source.p_mode = op.src_mode
        sensor = kSensor(
            mask=rx_mask, record=["p"] if rx_mask is not None else ["p_final"]
        )
        grid, medium = op._grid_tpl, op.medium
        pml = (op.pml_y_size, op.pml_x_size)
        if not op.pml_inside:
            grid, medium, source, sensor = _expand_for_pml_outside(
                grid, medium, source, sensor, pml
            )
            interior = tuple(slice(n, -n if n else None) for n in pml)
        else:
            interior = (slice(None), slice(None))
        sim = Simulation(
            grid,
            medium,
            source,
            sensor,
            device=op._kwave_device,
            dtype=op._kwave_dtype,
            pml_size=pml,
            pml_alpha=(op.pml_y_alpha, op.pml_x_alpha),
            use_sg=True,
            use_kspace=True,
            smooth_p0=False,
            quiet=True,
        ).setup()
        return sim, interior

    @staticmethod
    def _reshape(raw, nt, ny, nx):
        """
        Compatibility helper kept for external callers.

        Inside this WaveOperator, full-grid k-wave-python Python-backend output
        is reshaped by _full_grid_rows_c_to_wf().  This helper keeps the old
        F-order behaviour for any legacy internal use outside _run_sim().
        """
        return raw.reshape((nt, ny, nx), order="F")

    def _sensor_raw_to_grid_rows(self, raw: np.ndarray, n_sensor: int) -> np.ndarray:
        """
        Normalize k-Wave sensor output to shape (n_sensor, nt).

        k-Wave may return:
            (nt,)              when n_sensor == 1
            (n_sensor, nt)
            (nt, n_sensor)

        Off-grid receiver interpolation always expects:
            (n_sensor, nt)
        """
        op = self.operator
        arr = np.asarray(raw)
        n_sensor = int(n_sensor)
        if n_sensor == 0:
            return np.zeros((0, op.nt), dtype=arr.dtype)
        if arr.ndim == 1:
            if n_sensor != 1:
                raise ValueError(
                    f"1-D sensor output is only valid for n_sensor=1, got raw.shape={arr.shape}, n_sensor={n_sensor}."
                )
            if arr.size != op.nt:
                raise ValueError(
                    f"1-D sensor output length mismatch: got {arr.size}, expected nt={op.nt}."
                )
            return arr.reshape(1, op.nt)
        if arr.ndim == 2:
            if arr.shape == (n_sensor, op.nt):
                return arr
            if arr.shape == (op.nt, n_sensor):
                return arr.T
            if n_sensor == 1 and arr.size == op.nt:
                return arr.reshape(1, op.nt)
        raise ValueError(
            f"Cannot normalize k-Wave sensor output to (n_sensor, nt): raw.shape={arr.shape}, n_sensor={n_sensor}, nt={op.nt}."
        )

    def _mask_lin_f(self, mask: np.ndarray) -> np.ndarray:
        op = self.operator
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (op.ny, op.nx):
            raise ValueError(
                f"mask shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
            )
        return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

    def _mask_lin_c(self, mask: np.ndarray) -> np.ndarray:
        op = self.operator
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (op.ny, op.nx):
            raise ValueError(
                f"mask shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
            )
        return np.flatnonzero(mask.flatten(order="C")).astype(np.int64)

    def _lin_f_to_c(self, lin_f: np.ndarray | int) -> np.ndarray:
        op = self.operator
        lin_f_arr = np.asarray(lin_f, dtype=np.int64)
        iy, ix = np.unravel_index(lin_f_arr, (op.ny, op.nx), order="F")
        return np.ravel_multi_index((iy, ix), (op.ny, op.nx), order="C").astype(
            np.int64, copy=False
        )

    def _lin_c_to_f(self, lin_c: np.ndarray | int) -> np.ndarray:
        op = self.operator
        lin_c_arr = np.asarray(lin_c, dtype=np.int64)
        iy, ix = np.unravel_index(lin_c_arr, (op.ny, op.nx), order="C")
        return np.ravel_multi_index((iy, ix), (op.ny, op.nx), order="F").astype(
            np.int64, copy=False
        )

    def _pmat_internal_f_to_kwave_c(
        self, src_mask: np.ndarray, p_mat_f: np.ndarray
    ) -> np.ndarray:
        """
        Convert sparse source.p rows from internal F-order mask order to
        k-wave-python Python-backend C-order mask order.

        All source builders in this class still return rows ordered according
        to mask.flatten(order='F').  kspaceFirstOrder(..., backend='python')
        expects rows ordered according to mask.flatten(order='C').
        """
        op = self.operator
        p_f = np.asarray(p_mat_f, dtype=np.float32)
        if p_f.ndim == 1:
            p_f = p_f.reshape(1, -1)
        if p_f.ndim != 2:
            raise ValueError(
                f"p_mat must be 2D with shape (n_source, nt), got {p_f.shape}"
            )
        if p_f.shape[1] != op.nt:
            raise ValueError(
                f"p_mat time length mismatch, got {p_f.shape[1]}, expect nt={op.nt}"
            )
        lin_f = self._mask_lin_f(src_mask)
        lin_c_sorted = self._mask_lin_c(src_mask)
        if p_f.shape[0] != lin_f.size:
            raise RuntimeError(
                f"Source row mismatch before k-Wave boundary conversion: p_mat has {p_f.shape[0]} rows, mask has {lin_f.size} active points in internal F-order."
            )
        if lin_f.size == 0:
            return np.zeros((0, op.nt), dtype=np.float32)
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
        self, p_rows_c: np.ndarray, raw_mask: np.ndarray, lin_desired_f: np.ndarray
    ) -> np.ndarray:
        """
        Select k-wave-python C-order sensor rows and return them in the order
        of the requested internal F-order linear indices.
        """
        op = self.operator
        rows_c = np.asarray(p_rows_c)
        lin_desired_f = np.asarray(lin_desired_f, dtype=np.int64)
        raw_lin_c = self._mask_lin_c(raw_mask)
        if rows_c.shape[0] != raw_lin_c.size:
            raise RuntimeError(
                f"Sensor output row mismatch: k-Wave returned {rows_c.shape[0]} rows, raw_mask has {raw_lin_c.size} active C-order points."
            )
        if lin_desired_f.size == 0:
            return np.zeros((0, op.nt), dtype=rows_c.dtype)
        lin_desired_c = self._lin_f_to_c(lin_desired_f)
        row_pos = np.searchsorted(raw_lin_c, lin_desired_c)
        if (
            row_pos.size != lin_desired_c.size
            or np.any(row_pos < 0)
            or np.any(row_pos >= raw_lin_c.size)
            or np.any(raw_lin_c[row_pos] != lin_desired_c)
        ):
            raise RuntimeError(
                "Requested receiver rows are not contained in the current k-Wave sensor mask."
            )
        return rows_c[row_pos, :]

    def _full_grid_rows_c_to_wf(self, p_rows_c: np.ndarray) -> np.ndarray:
        """
        Convert full-grid C-order sensor rows from k-wave-python Python backend
        to the public/internal wavefield shape (nt, ny, nx).
        """
        op = self.operator
        rows_c = np.asarray(p_rows_c)
        if rows_c.shape != (op.ny * op.nx, op.nt):
            raise ValueError(
                f"Full-grid sensor output shape mismatch, got {rows_c.shape}, expect {(op.ny * op.nx, op.nt)}"
            )
        wf = rows_c.reshape(op.ny, op.nx, op.nt, order="C").transpose(2, 0, 1)
        return wf.astype(np.float32, copy=False)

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
        op = self.operator
        c = np.asarray(op.model_c, dtype=np.float32)
        ndim = 2.0
        csrc = 2.0 / (ndim * c) * (1.0 / float(op.dx) + 1.0 / float(op.dy))
        return csrc.astype(np.float32, copy=False)

    def _apply_inverse_pressure_source_scaling(
        self, p_field_tyx: np.ndarray
    ) -> np.ndarray:
        op = self.operator
        p = np.asarray(p_field_tyx, dtype=np.float32)
        if p.shape != (op.nt, op.ny, op.nx):
            raise ValueError(
                f"p_field_tyx shape mismatch, got {p.shape}, expect {(op.nt, op.ny, op.nx)}"
            )
        csrc = self._kwave_pressure_source_scale_map()
        return (p / csrc[None, :, :]).astype(np.float32, copy=False)

    def _apply_inverse_pressure_source_scaling_at_mask(
        self, p_src: np.ndarray, mask: np.ndarray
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
                f"Sparse source scaling mismatch: p_src has {p_src.shape[0]} source points, but mask gives {csrc.shape[0]} points."
            )
        return (p_src / csrc[:, None]).astype(np.float32, copy=False)

    def _integrate_adjoint_receiver_source(
        self, q_rev: np.ndarray, *, mode: str = "trapezoid"
    ) -> np.ndarray:
        """
        Integrate a time-reversed receiver residual into a k-Wave pressure source.

        mode="trapezoid" preserves the existing adjoint convention used by the
        lossless c-gradient. mode="rect_cumsum" is used by the pressure-form
        alpha gradient, based on the finite-difference alignment tests.
        """
        op = self.operator
        q_rev = np.asarray(q_rev, dtype=np.float32)
        if mode == "trapezoid":
            return ((np.cumsum(q_rev, axis=1) - 0.5 * q_rev) * op.dt).astype(
                np.float32, copy=False
            )
        if mode == "rect_cumsum":
            return (np.cumsum(q_rev, axis=1) * op.dt).astype(np.float32, copy=False)
        raise ValueError(f"mode must be 'trapezoid' or 'rect_cumsum'. Got {mode!r}.")

    def _kwave_cpp_binary_name(self) -> str:
        op = self.operator
        binary_name = (
            "kspaceFirstOrder-CUDA"
            if op._kwave_device == "gpu"
            else "kspaceFirstOrder-OMP"
        )
        if kwave.PLATFORM == "windows":
            binary_name += ".exe"
        return binary_name

    @staticmethod
    def _known_kwave_hdf5_macos_issue(exc: BaseException) -> str | None:
        stderr = getattr(exc, "stderr", "") or ""
        stdout = getattr(exc, "stdout", "") or ""
        text = "\n".join((part for part in (str(exc), stderr, stdout) if part))
        if "Library not loaded" in text and "libhdf5" in text and (".dylib" in text):
            return 'k-Wave C++ backend failed to start on macOS because the binary could not load its HDF5 dylib. With k-wave-python>=0.6.2 this usually means the selected binary is stale or was built against a different local HDF5 install. Use `kwave_backend="python"` for the in-process solver, reinstall k-wave-python, or point Chirpy at a working custom C++ binary via `binary_path` / `CHIRPY_KWAVE_BIN`.'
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
        """Translate the supported configuration directly to the pinned unified API."""
        op = self.operator
        kwargs = dict(
            pml_size=(op.pml_y_size, op.pml_x_size),
            pml_alpha=(op.pml_y_alpha, op.pml_x_alpha),
            pml_inside=op.pml_inside,
            use_sg=op.sim_opts.use_sg,
            use_kspace=op.sim_opts.use_kspace,
            smooth_p0=op.sim_opts.smooth_p0,
            backend=op.kwave_backend,
            device=op._kwave_device,
            quiet=not op.verbose,
            debug=False,
            save_only=False,
            dtype=op._kwave_dtype,
        )
        if op._binary_path is not None:
            kwargs["binary_path"] = op._binary_path
        return kwargs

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
        op = self.operator
        src_mask = np.asarray(src_mask, dtype=bool)
        if src_mask.shape != (op.ny, op.nx):
            raise ValueError(
                f"src_mask shape mismatch, got {src_mask.shape}, expect {(op.ny, op.nx)}"
            )
        source_rows_order = str(source_rows_order).upper()
        if source_rows_order == "F":
            p_mat_kw = self._pmat_internal_f_to_kwave_c(src_mask, p_mat)
        elif source_rows_order == "C":
            p_mat_kw = np.asarray(p_mat, dtype=np.float32)
            expected = (int(np.count_nonzero(src_mask)), op.nt)
            if p_mat_kw.shape != expected:
                raise ValueError(
                    f"C-order p_mat shape mismatch, got {p_mat_kw.shape}, expect {expected}"
                )
            p_mat_kw = np.ascontiguousarray(p_mat_kw, dtype=np.float32)
        else:
            raise ValueError(
                f"source_rows_order must be 'F' or 'C', got {source_rows_order!r}"
            )
        p_mat_kw = reorder_rows_for_mask(
            p_mat_kw, src_mask, from_order="C", to_order=op._kwave_source_order
        )
        grid = copy.deepcopy(op._grid_tpl)
        medium = copy.deepcopy(op.medium)
        ks = kSource()
        ks.mask = ks.p_mask = src_mask
        ks.p = p_mat_kw
        ks.p_mode = op.src_mode
        if full_wf:
            raw_mask = np.ones((op.ny, op.nx), dtype=bool)
        else:
            raw_mask = (
                np.asarray(sensor_mask_override, dtype=bool)
                if sensor_mask_override is not None
                else np.asarray(op.rx_mask, dtype=bool)
            )
        if raw_mask.shape != (op.ny, op.nx):
            raise ValueError(
                f"sensor mask shape mismatch, got {raw_mask.shape}, expect {(op.ny, op.nx)}"
            )
        sensor = kSensor(mask=raw_mask, record=["p"])
        try:
            solve = (
                _python_simulation if op.kwave_backend == "python" else kspaceFirstOrder
            )
            out = solve(grid, medium, ks, sensor, **self._kwave_unified_kwargs())
        except subprocess.CalledProcessError as exc:
            binary = op.binary_path
            if op.kwave_backend == "cpp" and binary is None:
                binary = Path(kwave.BINARY_PATH) / self._kwave_cpp_binary_name()
            self._reraise_known_kwave_cpp_issue(exc, binary_path=binary)
            raise
        raw = self._sensor_raw_to_grid_rows(out["p"], n_sensor=int(raw_mask.sum()))
        raw = reorder_rows_for_mask(
            raw, raw_mask, from_order=op._kwave_output_order, to_order="C"
        )
        if full_wf:
            p_rows_full_c = self._sensor_raw_to_grid_rows(raw, n_sensor=op.ny * op.nx)
            wf = self._full_grid_rows_c_to_wf(p_rows_full_c)
            if op._acquisition._is_offgrid():
                if sensor_mask_override is None:
                    lin_cur_f = op._rx_grid_lin_idx_full
                else:
                    lin_cur_f = self._mask_lin_f(sensor_mask_override)
                rec_grid = self._select_sensor_rows_c_as_internal_f(
                    p_rows_full_c, raw_mask, lin_cur_f
                )
                rec_full = op._acquisition._grid_receiver_to_element_full(
                    rec_grid, lin_cur_f, tx_idx=receiver_tx_idx
                )
                return (wf, rec_full)
            if sensor_mask_override is None:
                lin_cur_f = op._rx_lin_idx_full
                rec_full = self._select_sensor_rows_c_as_internal_f(
                    p_rows_full_c, raw_mask, lin_cur_f
                )
            else:
                lin_full_f = op._rx_lin_idx_full
                lin_cur_f = self._mask_lin_f(sensor_mask_override)
                rec_used = self._select_sensor_rows_c_as_internal_f(
                    p_rows_full_c, raw_mask, lin_cur_f
                )
                pos = np.searchsorted(lin_full_f, lin_cur_f)
                if (
                    pos.size != lin_cur_f.size
                    or np.any(pos < 0)
                    or np.any(pos >= lin_full_f.size)
                    or np.any(lin_full_f[pos] != lin_cur_f)
                ):
                    raise RuntimeError(
                        "Tx-specific receiver mask contains points outside the full receiver mask."
                    )
                rec_full = np.zeros((op.n_rx_full, op.nt), dtype=rec_used.dtype)
                rec_full[pos, :] = rec_used
            return (wf, rec_full)
        p_rows_c = self._sensor_raw_to_grid_rows(
            raw, n_sensor=int(np.count_nonzero(raw_mask))
        )
        if op._acquisition._is_offgrid():
            if sensor_mask_override is None:
                lin_cur_f = op._rx_grid_lin_idx_full
            else:
                lin_cur_f = self._mask_lin_f(sensor_mask_override)
            rec_grid = self._select_sensor_rows_c_as_internal_f(
                p_rows_c, raw_mask, lin_cur_f
            )
            rec_full = op._acquisition._grid_receiver_to_element_full(
                rec_grid, lin_cur_f, tx_idx=receiver_tx_idx
            )
            return (None, rec_full)
        if sensor_mask_override is None:
            lin_cur_f = op._rx_lin_idx_full
            rec = self._select_sensor_rows_c_as_internal_f(
                p_rows_c, raw_mask, lin_cur_f
            )
            return (None, rec)
        lin_full_f = op._rx_lin_idx_full
        lin_cur_f = self._mask_lin_f(sensor_mask_override)
        rec_used = self._select_sensor_rows_c_as_internal_f(
            p_rows_c, raw_mask, lin_cur_f
        )
        pos = np.searchsorted(lin_full_f, lin_cur_f)
        if (
            pos.size != lin_cur_f.size
            or np.any(pos < 0)
            or np.any(pos >= lin_full_f.size)
            or np.any(lin_full_f[pos] != lin_cur_f)
        ):
            raise RuntimeError(
                "Tx-specific receiver mask contains points outside the full receiver mask."
            )
        rec_full = np.zeros((op.n_rx_full, op.nt), dtype=rec_used.dtype)
        rec_full[pos, :] = rec_used
        return (None, rec_full)
