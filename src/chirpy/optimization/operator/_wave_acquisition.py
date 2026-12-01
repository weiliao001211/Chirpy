"""Time axes, array mapping, source construction and observed-data ordering."""

from __future__ import annotations
import copy
from typing import Dict, Optional, Tuple
import numpy as np


class WaveAcquisition:
    def __init__(self, operator):
        self.operator = operator

    def _configure_time_grid(
        self, *, record_time, tau_max, c_ref, cfl, use_encoding, time_axis, data=None
    ) -> None:
        """Use a CFL grid or an explicit, unpadded observation time axis."""
        op = self.operator
        op.record_time = float(record_time)
        op.tau_max = max(float(tau_max), 0.0)
        if not np.isfinite(op.record_time) or op.record_time < 0:
            raise ValueError("record_time must be finite and non-negative.")
        if not np.isfinite(float(tau_max)):
            raise ValueError("tau_max must be finite.")
        if time_axis is None:
            op.time_axis_mode = "cfl"
            op.grid.makeTime(c_ref, cfl, op.record_time + op.tau_max)
            op.nt = int(op.grid.Nt)
            op.dt = float(op.grid.dt)
            op.tau_step = int(round(op.tau_max / op.dt))
            op.nt_record = op.nt - op.tau_step
            op.time_axis = np.linspace(0, op.nt * op.dt, op.nt, endpoint=False)
            op.observation_time_axis = op.time_axis[: op.nt_record].copy()
        else:
            t = np.array(time_axis, dtype=np.float64, copy=True)
            if t.ndim != 1 or t.size < 2 or (not np.isfinite(t).all()):
                raise ValueError(
                    "time_axis must be a finite 1-D array with at least two samples."
                )
            differences = np.diff(t)
            op.dt = float(np.mean(differences))
            if not np.isfinite(op.dt) or op.dt <= 0:
                raise ValueError(
                    "time_axis must have a finite, positive sampling interval."
                )
            if t[0] != 0 or np.any(differences <= 0):
                raise ValueError("time_axis must start at zero and strictly increase.")
            tolerance = max(1e-15, op.dt * 1e-09)
            if not np.allclose(differences, op.dt, rtol=1e-06, atol=tolerance):
                raise ValueError("time_axis must be uniformly sampled for k-Wave.")
            if not np.isclose(op.record_time, t[-1], rtol=1e-09, atol=tolerance):
                raise ValueError(
                    "record_time must equal the last observation time sample."
                )
            data_time = getattr(data, "time", None)
            if data_time is not None:
                data_time = np.asarray(data_time, dtype=np.float64)
                if data_time.shape != t.shape or not np.allclose(
                    data_time, t, rtol=1e-09, atol=tolerance
                ):
                    raise ValueError("time_axis must match AcquisitionData.time.")
            op.time_axis_mode = "custom"
            op.nt_record = int(t.size)
            op.tau_step = int(round(op.tau_max / op.dt)) if use_encoding else 0
            op.nt = op.nt_record + op.tau_step
            op.grid.setTime(op.nt, op.dt)
            op.observation_time_axis = t
            op.time_axis = np.concatenate(
                (t, t[-1] + np.arange(1, op.tau_step + 1, dtype=np.float64) * op.dt)
            )
            print(
                f"[TIME] WaveOperator custom axis: observed Nt={op.nt_record}, dt={op.dt:.9e}s, encoding pad={op.tau_step}, total Nt={op.nt}"
            )
        if op.nt_record <= 0:
            raise ValueError(
                f"Invalid time configuration: nt={op.nt}, tau_step={op.tau_step}"
            )
        op._grid_tpl = copy.deepcopy(op.grid)

    def _xy2idx(self, xy) -> Tuple[int, int]:
        op = self.operator
        return op.img_grid.coord2index(*xy)

    def _is_offgrid(self) -> bool:
        op = self.operator
        return bool(getattr(op, "use_offgrid_transducers", False))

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
        op = self.operator
        if self._is_offgrid():
            op.src_mask = op._geom.build_src_mask_full_offgrid()
            lin_idx = np.flatnonzero(op.src_mask.flatten(order="F"))
            op._row_map: Dict[int, int] = {
                int(idx): int(k) for k, idx in enumerate(lin_idx)
            }
            op.rx_mask = op._geom.build_rx_mask_full_offgrid()
            op._rx_grid_lin_idx_full = np.flatnonzero(
                op.rx_mask.flatten(order="F")
            ).astype(np.int64)
            op._rx_lin_idx_full = op._rx_grid_lin_idx_full
            op._rx_lin_idx = op._rx_lin_idx_full
            op.n_rx_grid_full = int(op._rx_grid_lin_idx_full.size)
            op._rx_elem_indices = np.asarray(
                op._geom.get_rx_elem_indices(), dtype=np.int64
            )
            op.n_rx_full = int(op._rx_elem_indices.size)
            op.n_rx = op.n_rx_full
            op.idx_elem2kw = np.arange(op.n_rx_full, dtype=np.int64)
            op.idx_kw2elem = np.arange(op.n_rx_full, dtype=np.int64)
            return
        op.src_mask = op._geom.build_src_mask_full()
        lin_idx = np.flatnonzero(op.src_mask.flatten(order="F"))
        op._row_map = {int(idx): int(k) for k, idx in enumerate(lin_idx)}
        op.rx_mask = op._geom.build_rx_mask_full()
        op._rx_lin_idx_full = np.flatnonzero(op.rx_mask.flatten(order="F")).astype(
            np.int64
        )
        op._rx_grid_lin_idx_full = op._rx_lin_idx_full
        op.n_rx_grid_full = int(op._rx_lin_idx_full.size)
        op.n_rx_full = int(op.rx_mask.sum())
        op._rx_lin_idx = op._rx_lin_idx_full
        op.n_rx = op.n_rx_full
        rx_elem_indices = op._geom.get_rx_elem_indices()
        op._rx_elem_indices = np.asarray(rx_elem_indices, dtype=np.int64)
        lin_each = op._geom.elem_lin_idx[rx_elem_indices].astype(np.int64)
        lin_full = op._rx_lin_idx_full
        op.idx_elem2kw = np.searchsorted(lin_full, lin_each).astype(np.int64)
        op.idx_kw2elem = np.empty(op.n_rx_full, dtype=np.int64)
        op.idx_kw2elem[op.idx_elem2kw] = np.arange(op.n_rx_full, dtype=np.int64)

    def _rx_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        op = self.operator
        if self._is_offgrid():
            return op._geom.build_rx_mask_for_tx_offgrid(tx_idx)
        return op._geom.build_rx_mask_for_tx(tx_idx)

    def _src_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        op = self.operator
        if self._is_offgrid():
            return op._geom.build_src_mask_for_tx_offgrid(tx_idx)
        return op._geom.build_src_mask_for_tx(tx_idx)

    def _rx_element_positions_for_tx(self, tx_idx: Optional[int]) -> np.ndarray:
        op = self.operator
        if tx_idx is None:
            return np.arange(op.n_rx_full, dtype=np.int64)
        allow = op._geom.elem_mask[int(tx_idx)]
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
        op = self.operator
        elem_used = op._geom.grid_data_to_active_rx_element_data(
            grid_data, grid_lin, tx_idx=tx_idx, dtype=np.float64
        )
        if tx_idx is None:
            return elem_used.astype(np.float64, copy=False)
        elem_full = np.zeros((op.n_rx_full, op.nt), dtype=np.float64)
        pos = self._rx_element_positions_for_tx(tx_idx)
        if elem_used.shape[0] != pos.size:
            raise RuntimeError(
                f"Off-grid receiver interpolation mismatch: got {elem_used.shape[0]} element traces, expected {pos.size}."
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
        op = self.operator
        residual_elem_full = np.asarray(residual_elem_full, dtype=np.float32)
        if residual_elem_full.shape != (op.n_rx_full, op.nt):
            raise ValueError(
                f"residual element shape mismatch, got {residual_elem_full.shape}, expect {(op.n_rx_full, op.nt)}"
            )
        if tx_idx is None:
            residual_used = residual_elem_full
        else:
            pos = self._rx_element_positions_for_tx(tx_idx)
            residual_used = residual_elem_full[pos, :]
        return op._geom.active_rx_element_residual_to_grid_residual(
            residual_used, grid_lin, tx_idx=tx_idx, dtype=np.float32
        ).astype(np.float32, copy=False)

    def _build_source_for_tx(self, tx_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        op = self.operator
        if self._is_offgrid():
            pulse_single = (op.pulse[0] / op._src_scale).astype(np.float32, copy=True)
            src_mask, p_mat, _ = op._geom.build_offgrid_source_for_tx(
                tx_idx, pulse_single, dtype=np.float32
            )
            return (src_mask, p_mat)
        src_mask_single = np.zeros_like(op.src_mask)
        x, y = op.tx_pos[:, tx_idx]
        ix, iy = self._xy2idx((x, y))
        src_mask_single[iy, ix] = True
        pulse_single = (op.pulse / op._src_scale).astype(np.float32, copy=True)
        return (src_mask_single, pulse_single)

    def _build_encoded_source(self) -> Tuple[np.ndarray, np.ndarray]:
        op = self.operator
        if op.enc_weights is None or op.enc_delays is None:
            raise RuntimeError("Encoding vectors are not initialized.")
        if self._is_offgrid():
            elem_signals = np.zeros((op.n_tx, op.nt), dtype=np.float32)
            for i, (w, d) in enumerate(zip(op.enc_weights, op.enc_delays)):
                if w == 0:
                    continue
                d = int(d)
                end = d + op.pulse.shape[1]
                if end > op.nt:
                    end = op.nt
                seg_len = end - d
                if seg_len > 0:
                    elem_signals[i, d:end] += (
                        float(w) * op.pulse[0, :seg_len] / op._src_scale
                    )
            src_mask, p_mat, _ = op._geom.build_offgrid_source_for_tx_elements(
                op.tx_elem_indices, elem_signals, dtype=np.float32
            )
            return (src_mask, p_mat)
        p_mat = np.zeros((op.src_mask.sum(), op.nt), np.float32)
        for w, d, (x, y) in zip(op.enc_weights, op.enc_delays, op.tx_pos.T):
            if w == 0:
                continue
            ix, iy = self._xy2idx((x, y))
            row = op._row_map[iy + ix * op.ny]
            end = d + op.pulse.shape[1]
            if end > op.nt:
                end = op.nt
            seg_len = end - d
            if seg_len > 0:
                p_mat[row, d:end] = w * op.pulse[0, :seg_len] / op._src_scale
        return (op.src_mask, p_mat)

    def set_obs(self, data_tx_rx_t: np.ndarray) -> None:
        op = self.operator
        if data_tx_rx_t.shape[0] != op.n_tx:
            print(
                f"[TDO-OBS][ERROR] Tx dim mismatch: got {data_tx_rx_t.shape[0]}, expect {op.n_tx}"
            )
            raise ValueError("Tx dimension mismatch in set_obs()")
        if data_tx_rx_t.shape[1] != op.n_rx_full:
            print(
                f"[TDO-OBS][ERROR] Rx dim mismatch: got {data_tx_rx_t.shape[1]}, expect {op.n_rx_full}"
            )
            raise ValueError(
                f"Expected obs to have n_rx={op.n_rx_full}, got {data_tx_rx_t.shape[1]}"
            )
        nt_obs = data_tx_rx_t.shape[-1]
        pad_len = 0
        if op.use_encoding:
            if nt_obs != op.nt_record:
                raise ValueError(
                    f"[TDO-OBS][ERROR] Encoding mode expects obs nt={op.nt_record}, got nt={nt_obs}."
                )
            pad_len = op.nt - nt_obs
            if pad_len < 0:
                raise ValueError(
                    f"[TDO-OBS][ERROR] Internal nt/nt_record mismatch: nt={op.nt}, nt_record={op.nt_record}"
                )
            if pad_len > 0:
                data_tx_rx_t = np.pad(data_tx_rx_t, ((0, 0), (0, 0), (0, pad_len)))
        elif nt_obs != op.nt:
            raise ValueError(
                f"[TDO-OBS][ERROR] Non-encoding mode expects obs nt={op.nt}, got nt={nt_obs}."
            )
        data_kw = data_tx_rx_t[:, op.idx_kw2elem, :]
        op.obs_data_full = data_kw.astype(np.float64, copy=False)
        if op.use_encoding:
            if op.enc_weights is not None:
                self.renew_encoded_obs()
            else:
                enc_kw = op.obs_data_full
                op._fields["obs_data"] = enc_kw[:, op.idx_elem2kw, :]
                op._fields["obs_data_kw"] = enc_kw
        else:
            op._fields["obs_data"] = op.obs_data_full[:, op.idx_elem2kw, :]
            op._fields["obs_data_kw"] = op.obs_data_full
        Tx, Rx, nt_final = data_tx_rx_t.shape
        mode = "enc" if op.use_encoding else "seq"
        print(
            f"[TDO-OBS] set_obs | mode={mode}, shape={Tx}×{Rx}×{nt_final}, order=element, pad={pad_len} samp"
        )

    def _shift_right(self, arr: np.ndarray, d: int) -> np.ndarray:
        op = self.operator
        if d == 0:
            return arr
        return np.pad(arr, ((0, 0), (d, 0)))[:, : op.nt]

    def get_encoded_obs(self) -> np.ndarray:
        op = self.operator
        if op.obs_data_full is None or op.enc_weights is None or op.enc_delays is None:
            raise RuntimeError("obs_data_full or encoding vectors not ready")
        enc = np.zeros((1, op.n_rx_full, op.nt), dtype=op.obs_data_full.dtype)
        for w, d, shot in zip(op.enc_weights, op.enc_delays, op.obs_data_full):
            if w == 0:
                continue
            enc += w * self._shift_right(shot, int(d))
        return enc

    def renew_encoded_obs(self):
        op = self.operator
        if op.use_encoding:
            enc_kw = self.get_encoded_obs()
            op._fields["obs_data"] = enc_kw[:, op.idx_elem2kw, :]
            op._fields["obs_data_kw"] = enc_kw

    def set_tx_subset(self, tx_role_indices: Optional[np.ndarray]) -> None:
        """
        Select rows of the operator's initial Tx axis.

        ``tx_role_indices`` are zero-based indices into the Tx axis supplied
        when this WaveOperator was constructed. They are not global transducer
        element IDs. Passing None restores the complete initial Tx set.
        """
        op = self.operator
        if op.use_encoding:
            raise RuntimeError(
                "set_tx_subset is only supported when use_encoding=False"
            )
        if op._obs_elem_full is None:
            raise RuntimeError(
                "Full observations not stored; set_tx_subset requires non-encoding initialization with data."
            )
        if tx_role_indices is None:
            tx_idx = np.arange(op._n_tx_full, dtype=np.int64)
        else:
            tx_idx = np.asarray(tx_role_indices, dtype=np.int64).ravel()
            if tx_idx.size == 0:
                raise ValueError("tx_role_indices must contain at least one Tx")
            if np.any(tx_idx < 0) or np.any(tx_idx >= op._n_tx_full):
                raise ValueError("tx_role_indices out of range")
            if np.unique(tx_idx).size != tx_idx.size:
                raise ValueError("tx_role_indices must not contain duplicates")
        elem_subset = op._tx_elem_indices_full[tx_idx]
        op._geom.select_tx(indices=elem_subset)
        op.tx_elem_indices = op._geom.get_tx_elem_indices()
        op.n_tx = op.tx_elem_indices.size
        op.tx_pos = op.tx_array.positions[:, op.tx_elem_indices].astype(float)
        self._refresh_geometry_runtime()
        obs_subset = op._obs_elem_full[tx_idx, :, :]
        self.set_obs(obs_subset)
        op._cache = None
        print(f"[WaveOperator] set_tx_subset → Tx={op.n_tx}/{op._n_tx_full}")
