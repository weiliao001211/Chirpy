"""Distributed-source, Born and second-order propagation operations."""

from __future__ import annotations
import time
from typing import Optional, Tuple
import numpy as np


class WaveLinearization:
    def __init__(self, operator):
        self.operator = operator

    def _source_field_to_mask_and_pmat(
        self, source_field_tyx: np.ndarray, *, tol: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        op = self.operator
        q = np.asarray(source_field_tyx, dtype=np.float32)
        if q.shape != (op.nt, op.ny, op.nx):
            raise ValueError(
                f"source_field_tyx shape mismatch, got {q.shape}, expect {(op.nt, op.ny, op.nx)}"
            )
        activity = np.max(np.abs(q), axis=0) > float(tol)
        if not np.any(activity):
            raise ValueError(
                "Custom source field has no active grid points. Check source construction or reduce src_tol."
            )
        src_mask = activity.astype(bool, copy=False)
        q_flat = q.reshape(op.nt, op.ny * op.nx, order="F")
        lin_idx = np.flatnonzero(src_mask.flatten(order="F"))
        p_mat = q_flat[:, lin_idx].T
        return (src_mask, np.ascontiguousarray(p_mat, dtype=np.float32))

    def run_custom_source_field(
        self,
        source_field_tyx: np.ndarray,
        *,
        sensor_mask_override: Optional[np.ndarray] = None,
        receiver_tx_idx: Optional[int] = None,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        op = self.operator
        src_mask, p_mat = self._source_field_to_mask_and_pmat(
            source_field_tyx, tol=src_tol
        )
        wf, rec_kw = op._backend._run_sim(
            src_mask,
            p_mat,
            full_wf=full_wf,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
        )
        return (wf, rec_kw)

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
        op = self.operator
        mask = np.asarray(source_mask, dtype=bool)
        packed = np.asarray(p_mat, dtype=np.float32)
        if mask.shape != (op.ny, op.nx):
            raise ValueError(
                f"source_mask shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
            )
        if packed.ndim != 2:
            raise ValueError(
                f"p_mat must have shape (n_source, nt), got {packed.shape}"
            )
        n_source = int(np.count_nonzero(mask))
        if packed.shape != (n_source, op.nt):
            raise ValueError(
                f"p_mat shape mismatch, got {packed.shape}, expect {(n_source, op.nt)}"
            )
        if n_source == 0:
            raise ValueError("source_mask has no active source points")
        source_rows_order = str(source_rows_order).upper()
        if source_rows_order not in {"F", "C"}:
            raise ValueError(
                f"source_rows_order must be 'F' or 'C', got {source_rows_order!r}"
            )
        return op._backend._run_sim(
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
        op = self.operator
        if op.use_encoding:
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
            if tx_idx < 0 or tx_idx >= op.n_tx:
                raise ValueError(f"tx_idx out of range: {tx_idx}")
            rx_mask_tx = op._acquisition._rx_mask_for_tx(int(tx_idx))
            wf, rec_kw = self.run_custom_source_packed(
                source_mask,
                p_mat,
                sensor_mask_override=rx_mask_tx,
                receiver_tx_idx=int(tx_idx) if op._acquisition._is_offgrid() else None,
                full_wf=full_wf,
                source_rows_order=source_rows_order,
            )
        delta_d_elem = rec_kw[op.idx_elem2kw, :][None, :, :]
        return (wf, delta_d_elem)

    def linearized_forward_shot(
        self,
        source_field_tyx: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
        full_wf: bool = False,
        src_tol: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        op = self.operator
        if op.use_encoding:
            if tx_idx is not None:
                raise ValueError("tx_idx must be None when use_encoding=True")
            wf, rec_kw = self.run_custom_source_field(
                source_field_tyx,
                sensor_mask_override=None,
                receiver_tx_idx=None,
                full_wf=full_wf,
                src_tol=src_tol,
            )
            delta_d_elem = rec_kw[op.idx_elem2kw, :][None, :, :]
            return (wf, delta_d_elem)
        if tx_idx is None:
            raise ValueError("tx_idx must be provided when use_encoding=False")
        if tx_idx < 0 or tx_idx >= op.n_tx:
            raise ValueError(f"tx_idx out of range: {tx_idx}")
        rx_mask_tx = op._acquisition._rx_mask_for_tx(tx_idx)
        wf, rec_kw = self.run_custom_source_field(
            source_field_tyx,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=tx_idx if op._acquisition._is_offgrid() else None,
            full_wf=full_wf,
            src_tol=src_tol,
        )
        delta_d_elem = rec_kw[op.idx_elem2kw, :][None, :, :]
        return (wf, delta_d_elem)

    def linearized_forward(
        self, source_fields: np.ndarray, *, full_wf: bool = False, src_tol: float = 0.0
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        op = self.operator
        sf = np.asarray(source_fields, dtype=np.float32)
        if sf.ndim == 3:
            sf = sf[None, ...]
        if sf.ndim != 4:
            raise ValueError(
                f"source_fields must have ndim=3 or 4, got shape {sf.shape}"
            )
        n_shots, nt, ny, nx = sf.shape
        if (nt, ny, nx) != (op.nt, op.ny, op.nx):
            raise ValueError(
                f"source_fields spatial/time shape mismatch, got {(nt, ny, nx)}, expect {(op.nt, op.ny, op.nx)}"
            )
        WF_list = []
        REC_list = []
        if op.use_encoding:
            if n_shots != 1:
                raise ValueError(
                    f"encoding mode expects 1 source field, got n_shots={n_shots}"
                )
            with op._progress.task(total=1, desc="Born(enc)", unit="run") as upd:
                t0 = time.time()
                wf, delta_d_elem = self.linearized_forward_shot(
                    sf[0], tx_idx=None, full_wf=full_wf, src_tol=src_tol
                )
                REC_list.append(delta_d_elem)
                if full_wf and wf is not None:
                    WF_list.append(wf)
                upd(1)
            elapsed = time.time() - t0
            print(
                f"[TDO-BORN] enc | nt={op.nt}, rx={op.n_rx_full} | done in {elapsed:.2f}s"
            )
        else:
            if n_shots != op.n_tx:
                raise ValueError(
                    f"sequential mode expects n_shots={op.n_tx}, got {n_shots}"
                )
            t_sum = 0.0
            t_all_start = time.time()
            shot_iterator = op._progress.iter(
                range(op.n_tx), total=op.n_tx, desc="Born", unit="shot"
            )
            for tx in shot_iterator:
                start_i = time.time()
                wf, delta_d_elem = self.linearized_forward_shot(
                    sf[tx], tx_idx=tx, full_wf=full_wf, src_tol=src_tol
                )
                REC_list.append(delta_d_elem)
                if full_wf and wf is not None:
                    WF_list.append(wf)
                t_sum += time.time() - start_i
            total = time.time() - t_all_start
            mean_shot = t_sum / op.n_tx if op.n_tx > 0 else 0.0
            print(
                f"[TDO-BORN] Done | shots={op.n_tx}, total={total:.2f}s, mean/shot={mean_shot:.2f}s"
            )
        delta_d = np.concatenate(REC_list, axis=0).astype(np.float64, copy=False)
        WF_lin = np.stack(WF_list, axis=0) if full_wf and WF_list else None
        op._fields["born_data"] = delta_d
        if WF_lin is not None:
            op._fields["wf_born"] = WF_lin
        return (WF_lin, delta_d)

    def get_linearized_forward_fields(self) -> np.ndarray:
        op = self.operator
        if "wf_born" not in op._fields:
            raise RuntimeError(
                "No linearized wavefield stored. Call linearized_forward(..., full_wf=True) first."
            )
        return op._fields["wf_born"]

    @staticmethod
    def _has_active_source_field(
        source_field_tyx: np.ndarray, *, tol: float = 0.0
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
        op = self.operator
        r = np.asarray(residual_kw, dtype=np.float32)
        if r.shape != (op.n_rx_full, op.nt):
            raise ValueError(
                f"residual_kw shape mismatch, got {r.shape}, expect {(op.n_rx_full, op.nt)}"
            )
        if op._acquisition._is_offgrid():
            if sensor_mask_override is None:
                lin_cur = op._rx_grid_lin_idx_full
            else:
                mask = np.asarray(sensor_mask_override, dtype=bool)
                if mask.shape != (op.ny, op.nx):
                    raise ValueError(
                        f"sensor_mask_override shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
                    )
                lin_cur = np.flatnonzero(mask.flatten(order="F")).astype(np.int64)
            q_used = op._acquisition._element_residual_to_grid_residual(
                r, lin_cur, tx_idx=tx_idx
            )
            q_rev_used = q_used[:, ::-1].astype(np.float32, copy=False)
        else:
            if sensor_mask_override is None:
                lin_cur = op._rx_lin_idx_full
                pos = np.arange(op.n_rx_full, dtype=np.int64)
            else:
                mask = np.asarray(sensor_mask_override, dtype=bool)
                if mask.shape != (op.ny, op.nx):
                    raise ValueError(
                        f"sensor_mask_override shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
                    )
                lin_full = op._rx_lin_idx_full
                lin_cur = np.flatnonzero(mask.flatten(order="F"))
                pos = np.searchsorted(lin_full, lin_cur)
            q_rev_used = r[pos, ::-1].astype(np.float32, copy=False)
        p_src_used = (np.cumsum(q_rev_used, axis=1) - 0.5 * q_rev_used) * op.dt
        p_src_used = p_src_used / op._src_scale
        p_field_flat = np.zeros((op.nt, op.ny * op.nx), dtype=np.float32)
        p_field_flat[:, lin_cur] = p_src_used.T
        p_field_tyx = p_field_flat.reshape(op.nt, op.ny, op.nx, order="F")
        p_field_tyx = p_field_tyx.astype(np.float32, copy=False)
        if inverse_source_scaling:
            p_field_tyx = op._backend._apply_inverse_pressure_source_scaling(
                p_field_tyx
            )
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
        op = self.operator
        p_field = np.asarray(adjoint_p_source_field_tyx, dtype=np.float32)
        if p_field.shape != (op.nt, op.ny, op.nx):
            raise ValueError(
                f"adjoint_p_source_field_tyx shape mismatch, got {p_field.shape}, expect {(op.nt, op.ny, op.nx)}"
            )
        if not self._has_active_source_field(p_field, tol=src_tol):
            return np.zeros((op.nt, op.ny, op.nx), dtype=np.float64)
        wf, _ = self.run_custom_source_field(
            p_field,
            sensor_mask_override=sensor_mask_override,
            receiver_tx_idx=receiver_tx_idx,
            full_wf=True,
            src_tol=src_tol,
        )
        lam = wf[::-1].astype(np.float64, copy=False)
        op._fields["wf_adj_custom"] = lam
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
        op = self.operator
        if op.use_encoding:
            raise RuntimeError(
                "_adjoint_shot_with_pressure_source_field is only valid when use_encoding=False"
            )
        if tx_idx < 0 or tx_idx >= op.n_tx:
            raise ValueError(f"tx_idx out of range: {tx_idx}")
        rx_mask_tx = op._acquisition._rx_mask_for_tx(tx_idx).astype(bool)
        p_field = np.zeros((op.nt, op.ny, op.nx), dtype=np.float32)
        if residual_tx_kw is not None:
            p_field += self._receiver_residual_kw_to_adjoint_p_source_field(
                residual_tx_kw,
                sensor_mask_override=rx_mask_tx,
                inverse_source_scaling=inverse_residual_source_scaling,
                tx_idx=tx_idx if op._acquisition._is_offgrid() else None,
            )
        if pressure_source_field_tyx is not None:
            ps = np.asarray(pressure_source_field_tyx, dtype=np.float32)
            if ps.shape != (op.nt, op.ny, op.nx):
                raise ValueError(
                    f"pressure_source_field_tyx shape mismatch, got {ps.shape}, expect {(op.nt, op.ny, op.nx)}"
                )
            p_field += ps
        lam_tx = self.run_adjoint_source_field(
            p_field,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=tx_idx if op._acquisition._is_offgrid() else None,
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
        op = self.operator
        if residual is None and pressure_source_field is None:
            raise ValueError(
                "At least one of residual or pressure_source_field must be provided."
            )
        if op.use_encoding:
            p_field = np.zeros((op.nt, op.ny, op.nx), dtype=np.float32)
            if residual is not None:
                residual_arr = np.asarray(residual, dtype=np.float32)
                if residual_arr.ndim != 3 or residual_arr.shape[0] != 1:
                    raise ValueError(
                        f"Encoding adjoint_with_pressure_source_field expects residual shape (1, n_rx, nt), got {residual_arr.shape}"
                    )
                if residual_arr.shape[-1] != op.nt:
                    raise ValueError(
                        f"Encoding residual nt mismatch, got {residual_arr.shape[-1]}, expect {op.nt}"
                    )
                if residual_arr.shape[1] != op.n_rx_full:
                    raise ValueError(
                        f"Encoding residual Rx dim mismatch, got {residual_arr.shape[1]}, expect {op.n_rx_full}"
                    )
                residual_kw = residual_arr[:, op.idx_kw2elem, :]
                p_field += self._receiver_residual_kw_to_adjoint_p_source_field(
                    residual_kw[0],
                    sensor_mask_override=None,
                    inverse_source_scaling=inverse_residual_source_scaling,
                    tx_idx=None,
                )
            if pressure_source_field is not None:
                ps = np.asarray(pressure_source_field, dtype=np.float32)
                if ps.shape != (op.nt, op.ny, op.nx):
                    raise ValueError(
                        f"pressure_source_field shape mismatch, got {ps.shape}, expect {(op.nt, op.ny, op.nx)}"
                    )
                p_field += ps
            lam = self.run_adjoint_source_field(
                p_field,
                sensor_mask_override=None,
                receiver_tx_idx=None,
                src_tol=src_tol,
            ).astype(np.float64, copy=False)
            op._fields["wf_adj_hessian"] = lam
            return lam
        residual_kw_all = None
        if residual is not None:
            residual_arr = np.asarray(residual, dtype=np.float32)
            if residual_arr.ndim != 3:
                raise ValueError(
                    f"Non-encoding residual must have shape (n_tx, n_rx, nt), got {residual_arr.shape}"
                )
            if residual_arr.shape[0] != op.n_tx:
                raise ValueError(
                    f"Non-encoding residual Tx mismatch, got {residual_arr.shape[0]}, expect {op.n_tx}"
                )
            if residual_arr.shape[1] != op.n_rx_full:
                raise ValueError(
                    f"Non-encoding residual Rx dim mismatch, got {residual_arr.shape[1]}, expect {op.n_rx_full}"
                )
            if residual_arr.shape[-1] != op.nt:
                raise ValueError(
                    f"Non-encoding residual nt mismatch, got {residual_arr.shape[-1]}, expect {op.nt}"
                )
            residual_kw_all = residual_arr[:, op.idx_kw2elem, :]
        ps_arr = None
        if pressure_source_field is not None:
            ps_arr = np.asarray(pressure_source_field, dtype=np.float32)
            if ps_arr.shape == (op.nt, op.ny, op.nx):
                pass
            elif ps_arr.shape == (op.n_tx, op.nt, op.ny, op.nx):
                pass
            else:
                raise ValueError(
                    f"pressure_source_field shape mismatch, got {ps_arr.shape}, expect {(op.nt, op.ny, op.nx)} or {(op.n_tx, op.nt, op.ny, op.nx)}"
                )
        lam = np.zeros((op.nt, op.ny, op.nx), dtype=np.float32)
        for tx in range(op.n_tx):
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
        op._fields["wf_adj_hessian"] = lam
        return lam

    def get_hessian_adjoint_fields(self) -> np.ndarray:
        op = self.operator
        if "wf_adj_hessian" not in op._fields:
            raise RuntimeError(
                "No Hessian adjoint wavefield stored. Call adjoint_with_pressure_source_field(...) first."
            )
        return op._fields["wf_adj_hessian"]
