"""Forward/adjoint orchestration and wavefield-cache ownership."""

from __future__ import annotations
import time
from types import SimpleNamespace
from typing import Optional, Tuple
import numpy as np
from chirpy.data import AcquisitionData


class WavePropagation:
    def __init__(self, operator):
        self.operator = operator

    def _forward_shot(
        self, tx_idx: int, *, rx_mask_tx: np.ndarray, full_wf: bool
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        op = self.operator
        if op.use_encoding:
            raise RuntimeError("_forward_shot only valid when use_encoding=False")
        src_mask_single, pulse_single = op._acquisition._build_source_for_tx(tx_idx)
        wf_tx, rec_kw = op._backend._run_sim(
            src_mask_single,
            pulse_single,
            full_wf=full_wf,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=tx_idx if op._acquisition._is_offgrid() else None,
        )
        return (wf_tx, rec_kw)

    def forward(self, model: np.ndarray, *, kind: str = "c") -> np.ndarray:
        op = self.operator
        op._update_medium_from_model(model, kind=kind)
        return self._forward_impl()

    def _forward_impl(self) -> np.ndarray:
        op = self.operator
        if op.use_encoding and op.enc_weights is None:
            op.enc_weights = op.rng.choice([-1, 1], op.n_tx).astype(np.float32)
            op.enc_delays = (
                op.rng.integers(0, op.tau_step + 1, op.n_tx, dtype=np.int32)
                if op.tau_step > 0
                else np.zeros(op.n_tx, np.int32)
            )
            if op.obs_data_full is not None:
                op._acquisition.renew_encoded_obs()
        WF_list = []
        REC_list = []
        full = op.record_full_wf
        if op.use_encoding:
            with op._progress.task(total=1, desc="Forward(enc)", unit="run") as upd:
                t0 = time.time()
                src_mask_enc, p_mat = op._acquisition._build_encoded_source()
                wf, rec_kw = op._backend._run_sim(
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
            dmin = int(np.min(op.enc_delays)) if op.enc_delays is not None else 0
            dmax = int(np.max(op.enc_delays)) if op.enc_delays is not None else 0
            print(
                f"[TDO-FWD] enc | nt={op.nt}, rx={op._n_rx_print()}, delays={dmin * op.dt * 1000000.0:.1f}-{dmax * op.dt * 1000000.0:.1f} µs | done in {elapsed:.2f}s"
            )
        else:
            t_sum = 0.0
            t_all_start = time.time()
            tx_iterator = op._progress.iter(
                range(op.n_tx), total=op.n_tx, desc="Forward", unit="shot"
            )
            for i in tx_iterator:
                start_i = time.time()
                rx_mask_tx = op._acquisition._rx_mask_for_tx(i)
                wf, rec_kw = self._forward_shot(
                    tx_idx=i, rx_mask_tx=rx_mask_tx, full_wf=full
                )
                if full and wf is not None:
                    WF_list.append(wf)
                REC_list.append(rec_kw[None])
                t_sum += time.time() - start_i
            total = time.time() - t_all_start
            mean_shot = t_sum / op.n_tx if op.n_tx > 0 else 0.0
            print(
                f"[TDO-FWD] Done | shots={op.n_tx}, total={total:.2f}s, mean/shot={mean_shot:.2f}s"
            )
        Fm_kw = np.concatenate(REC_list, axis=0).astype(np.float64)
        Fm = Fm_kw[:, op.idx_elem2kw, :]
        op._cache = SimpleNamespace(
            model_c=op.model_c.copy(),
            model_a=op.model_a.copy(),
            WF=np.stack(WF_list) if WF_list else None,
            has_full_wf=bool(full and len(WF_list) > 0),
            fwd_data_kw=Fm_kw.copy(),
            fwd_data=Fm.copy(),
        )
        op._cache.source_state = self._source_state()
        op._fields["fwd_data"] = Fm
        op._fields["fwd_data_kw"] = Fm_kw
        if full and WF_list:
            op._fields["wf_fwd"] = op._cache.WF
        return Fm

    def _adjoint_shot(
        self,
        tx_idx: int,
        residual_tx_kw: np.ndarray,
        *,
        adjoint_source_integral: str = "trapezoid",
    ) -> np.ndarray:
        op = self.operator
        if op.use_encoding:
            raise RuntimeError("_adjoint_shot only valid when use_encoding=False")
        rx_mask_tx = op._acquisition._rx_mask_for_tx(tx_idx)
        if op._acquisition._is_offgrid():
            lin_cur = np.flatnonzero(rx_mask_tx.flatten(order="F")).astype(np.int64)
            q_used = op._acquisition._element_residual_to_grid_residual(
                residual_tx_kw, lin_cur, tx_idx=tx_idx
            )
            q_rev_used = q_used[:, ::-1].astype(np.float32, copy=False)
        else:
            lin_full = op._rx_lin_idx_full
            lin_cur = np.flatnonzero(rx_mask_tx.flatten(order="F"))
            pos = np.searchsorted(lin_full, lin_cur)
            q_rev_used = residual_tx_kw[pos][:, ::-1].astype(np.float32, copy=False)
        p_src = op._backend._integrate_adjoint_receiver_source(
            q_rev_used, mode=adjoint_source_integral
        )
        p_src = p_src / op._src_scale
        p_src = op._backend._apply_inverse_pressure_source_scaling_at_mask(
            p_src, rx_mask_tx
        )
        wf, _ = op._backend._run_sim(
            rx_mask_tx,
            p_src,
            full_wf=True,
            sensor_mask_override=rx_mask_tx,
            receiver_tx_idx=tx_idx if op._acquisition._is_offgrid() else None,
        )
        lam_tx = wf[::-1].astype(np.float32)
        return lam_tx

    def adjoint(
        self, residual: np.ndarray, *, adjoint_source_integral: str = "trapezoid"
    ) -> np.ndarray:
        op = self.operator
        lam = np.zeros((op.nt, op.ny, op.nx), np.float32)
        residual_kw = residual[:, op.idx_kw2elem, :].astype(np.float32, copy=False)
        if op.use_encoding:
            with op._progress.task(total=1, desc="Forward(enc)", unit="run") as upd:
                t0 = time.time()
                if op._acquisition._is_offgrid():
                    q_used = op._acquisition._element_residual_to_grid_residual(
                        residual_kw[0], op._rx_grid_lin_idx_full, tx_idx=None
                    )
                    q_rev = q_used[:, ::-1].astype(np.float32, copy=False)
                else:
                    q_rev = residual_kw[0][:, ::-1].astype(np.float32, copy=False)
                p_src = op._backend._integrate_adjoint_receiver_source(
                    q_rev, mode=adjoint_source_integral
                )
                p_src = p_src / op._src_scale
                p_src = op._backend._apply_inverse_pressure_source_scaling_at_mask(
                    p_src, op.rx_mask
                )
                wf, _ = op._backend._run_sim(
                    op.rx_mask, p_src, full_wf=True, receiver_tx_idx=None
                )
                lam += wf[::-1]
                upd(1)
            elapsed = time.time() - t0
            print(
                f"[TDO-ADJ] enc | nt={op.nt}, rx={op._n_rx_print()} | done in {elapsed:.2f}s"
            )
        else:
            N = residual_kw.shape[0]
            t_sum = 0.0
            t_all_start = time.time()
            tx_iterator = op._progress.iter(
                range(N), total=N, desc="Adjoint", unit="shot"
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
                f"[TDO-ADJ] Done | shots={N}, total={total:.2f}s, mean/shot={mean_shot:.2f}s"
            )
        lam = lam.astype(np.float64)
        op._fields["wf_adj"] = lam
        return lam

    def get_forward_fields(self) -> np.ndarray:
        op = self.operator
        if op._cache is None or op._cache.WF is None:
            raise RuntimeError("forward(record_full_wf=True) was not run")
        return op._cache.WF

    def simulate(self, *, time_axis=None) -> AcquisitionData:
        op = self.operator
        t0 = time.time()
        data = self._forward_impl()
        t_fwd = time.time() - t0
        if time_axis is None:
            time_axis = op.time_axis
        acq = AcquisitionData(
            array=data, tx_array=op.tx_array, grid=op.img_grid, time=time_axis
        )
        Tx, Rx, nt = data.shape
        print(
            f"[TDO-SIM] simulate | forward={t_fwd:.2f}s → AcquisitionData(Tx={Tx}, Rx={Rx}, nt={nt})"
        )
        return acq

    def _cache_matches_current_medium(self) -> bool:
        op = self.operator
        if op._cache is None:
            return False
        mc = getattr(op._cache, "model_c", None)
        ma = getattr(op._cache, "model_a", None)
        if mc is None or ma is None:
            return False
        if not (np.array_equal(mc, op.model_c) and np.array_equal(ma, op.model_a)):
            return False
        saved = getattr(op._cache, "source_state", None)
        # External legacy gradient caches may only contain the model fields.
        return saved is None or all(
            np.array_equal(a, b) for a, b in zip(saved, self._source_state())
        )

    def _source_state(self):
        op = self.operator
        return tuple(
            np.array(value, copy=True)
            for value in (
                op.pulse,
                op.enc_weights,
                op.enc_delays,
                op.tx_elem_indices,
                op._rx_elem_indices,
                (op.dt, op.nt, op.use_encoding),
            )
        )

    def clear_cache(self):
        """Release propagation results while retaining observations and geometry."""
        op = self.operator
        op._cache = None
        for key in tuple(op._fields):
            if key != "obs_data":
                op._fields.pop(key, None)

    def ensure_forward_cache(self, *, full_wf: bool = True) -> None:
        op = self.operator
        need_run = False
        if not self._cache_matches_current_medium():
            need_run = True
        elif full_wf and (
            op._cache is None
            or getattr(op._cache, "WF", None) is None
            or (not bool(getattr(op._cache, "has_full_wf", False)))
        ):
            need_run = True
        if not need_run:
            return
        old_full = op.record_full_wf
        try:
            if full_wf:
                op.record_full_wf = True
            self._forward_impl()
        finally:
            op.record_full_wf = old_full
