from __future__ import annotations

import numpy as np
from types import SimpleNamespace
from typing import Union, Optional, List, Tuple, Callable

from chirpy.optimization.operator.base import Operator
from chirpy.optimization.function.base import Function
from chirpy.optimization.gradient.base import GradientEvaluator


class NonlinearLS(Function):
    """
    Weighted least-squares objective with optional source-encoding sync.

    - residual(): deterministic helper r = F(m) - d (non-encoding path)
    - value():    Phi = 0.5 * || w * r ||^2 (+ optional regularization)
    - gradient(): delegates to provided GradientEvaluator

    Encoding + source estimation (strict Armijo scaling):
      value() will re-estimate the optimal frequency-domain scaling at EACH trial m
      (i.e., no cached scalings are used).
    """

    def __init__(
        self,
        op: Operator,
        *,
        grad_eval: GradientEvaluator,
        weight: Union[int, float, np.ndarray] = 1.0,
        sync_value: Optional[bool] = True,
        reuse_last: bool = True,
        K_value: Optional[int] = None,
        seed: Optional[int] = None,
        normalize: bool = False,
        reg_fn: Optional[Callable[[np.ndarray, Optional[str]], float]] = None,
        reg_grad_fn: Optional[Callable[[np.ndarray, Optional[str]], np.ndarray]] = None,
        reg_weight: float = 0.0,
    ):
        if isinstance(weight, (int, float)) and weight <= 0:
            raise ValueError("weight must be positive")

        self._op = op
        self._ge = grad_eval
        self._w = weight
        self._cache: SimpleNamespace | None = None

        self._sync_value = True if sync_value is None else bool(sync_value)
        self._reuse_last = bool(reuse_last)

        if K_value is None:
            ge_K = getattr(self._ge, "_K", None)
            self._K_value = int(ge_K) if (ge_K and ge_K > 1) else None
        else:
            self._K_value = int(K_value) if K_value > 0 else None

        self._rng = np.random.default_rng(seed)
        self.normalize = bool(normalize)

        if hasattr(self._ge, "_w"):
            self._ge._w = weight

        self._last_misfit: Optional[float] = None

        if hasattr(grad_eval, "set_residual_callback"):
            grad_eval.set_residual_callback(self.cache_from_residual)

        self._reg_fn = reg_fn
        self._reg_grad_fn = reg_grad_fn
        self._lam = float(reg_weight)

    # ------------------------- public API ------------------------------ #
    def set_sync_value(self, flag: bool) -> None:
        self._sync_value = bool(flag)

    def set_reuse_last(self, flag: bool) -> None:
        self._reuse_last = bool(flag)

    def set_K_value(self, K: Optional[int]) -> None:
        self._K_value = int(K) if (K is not None and K > 0) else None

    @property
    def last_misfit(self) -> float:
        if self._last_misfit is None:
            raise RuntimeError("No misfit cached. Call value(m) or gradient(m) first.")
        return self._last_misfit

    # ------------------------- regularization -------------------------- #
    def _eval_reg(self, m: np.ndarray, kind: Optional[str]) -> Tuple[float, np.ndarray]:
        if self._lam <= 0.0 or self._reg_fn is None or self._reg_grad_fn is None:
            return 0.0, np.zeros_like(m, dtype=np.float64)
        R = float(self._reg_fn(m, kind))
        gR = self._reg_grad_fn(m, kind).astype(np.float64, copy=False)
        return self._lam * R, self._lam * gR

    # ------------------------- weighting helpers ----------------------- #
    def _weight_elem_for_streaming_tx(
        self,
        tx: int,
        *,
        n_rx_full: int,
        n_rx_elem: int,
        nt: int,
    ) -> Union[float, np.ndarray]:
        w = self._w
        if isinstance(w, (int, float, np.number)):
            return float(w)

        w_arr = np.asarray(w)

        # Slice per-tx if present
        if w_arr.ndim >= 3 and w_arr.shape[0] == getattr(self._op, "n_tx", 0):
            w_tx = w_arr[tx]
        elif w_arr.ndim >= 3 and w_arr.shape[0] == 1:
            w_tx = w_arr[0]
        else:
            w_tx = w_arr

        idx = getattr(self._op, "idx_elem2kw", None)

        # Exact element-order weights
        if w_tx.shape == (n_rx_elem, nt):
            return w_tx
        if w_tx.shape == (n_rx_elem,):
            return w_tx[:, None]

        # kw-order weights (map to element order if possible)
        if idx is not None:
            if w_tx.shape == (n_rx_full, nt):
                return w_tx[idx, :]
            if w_tx.shape == (n_rx_full,):
                return w_tx[idx][:, None]

        # Fallback: rely on numpy broadcasting with (n_rx_elem, nt)
        return w_tx

    # ------------------------- strict scaling (estimation) ------------- #
    @staticmethod
    def _strict_scaled_residual_np(
        pred: np.ndarray,
        obs: np.ndarray,
        *,
        prior_weight: float = 0.0,
        accept_mask: Optional[np.ndarray] = None,
        eps: float = 1e-15,
    ) -> np.ndarray:
        """
        Compute residual r = s*(pred) - obs where s is the optimal complex per-frequency scaling
        (per-Tx, per-frequency) in the least-squares sense.

        pred, obs: (Tx, Rx, nt) or (1, Rx, nt)
        accept_mask: (Tx, Rx) float/bool mask. If provided, only accepted receivers contribute
                     to scaling; residual outside accepted receivers is zeroed.
        prior_weight: if >0, uses s = (num + λ)/(den + λ), with λ = prior_weight * mean(den).
        Returns:
            res_time: same shape as pred/obs, float32
        """
        pred = np.asarray(pred, dtype=np.float32)
        obs = np.asarray(obs, dtype=np.float32)

        if pred.shape != obs.shape:
            raise ValueError(f"strict scaling: shape mismatch pred={pred.shape}, obs={obs.shape}")

        Tx, Rx, nt = pred.shape
        nf = nt // 2 + 1

        if accept_mask is not None:
            mask = np.asarray(accept_mask, dtype=np.float32)
            if mask.shape != (Tx, Rx):
                raise ValueError(f"accept_mask must have shape {(Tx, Rx)}, got {mask.shape}")
            mask3 = mask[:, :, None]  # (Tx, Rx, 1)
        else:
            mask3 = None

        pred_f = np.fft.rfft(pred, axis=-1)  # (Tx, Rx, nf)
        obs_f = np.fft.rfft(obs, axis=-1)    # (Tx, Rx, nf)

        if mask3 is None:
            num = np.sum(obs_f * np.conj(pred_f), axis=1)          # (Tx, nf)
            den = np.sum(np.abs(pred_f) ** 2, axis=1).real         # (Tx, nf)
        else:
            num = np.sum(mask3 * obs_f * np.conj(pred_f), axis=1)  # (Tx, nf)
            den = np.sum(mask3 * (np.abs(pred_f) ** 2), axis=1).real  # (Tx, nf)

        if prior_weight > 0.0:
            den_mean = float(np.mean(den))
            lam = float(prior_weight) * den_mean
            s = (num + lam) / (den + lam + eps)  # (Tx, nf)
        else:
            s = num / (den + eps)  # (Tx, nf)

        pred_f_scaled = pred_f * s[:, None, :]         # (Tx, Rx, nf)
        res_f = pred_f_scaled - obs_f                  # (Tx, Rx, nf)

        if mask3 is not None:
            res_f = res_f * mask3

        res_t = np.fft.irfft(res_f, n=nt, axis=-1).astype(np.float32, copy=False)
        return res_t

    # ------------------------- deterministic residual ------------------ #
    def residual(self, m: np.ndarray, *, kind: str = None) -> np.ndarray:
        Fm = self._op.forward(m, kind=kind)
        D = self._op.get_field("obs_data")
        self._cache = SimpleNamespace(model=m.copy(), F=Fm, kind=kind)
        return Fm - D

    # ------------------------- streaming-consistent value -------------- #
    def _value_streaming(self, m: np.ndarray, *, kind: str) -> float:
        """
        Streaming non-encoding value.
        NOTE: this path may call grad_eval._estimate_source_scale (GPU) if enabled.
        """
        op = self._op
        ge = self._ge

        if op.obs_data_full is None:
            raise RuntimeError("obs_data_full is None; call set_obs() before value().")

        if hasattr(op, "_update_medium_from_model"):
            op._update_medium_from_model(m, kind=kind)

        obs_kw = op.obs_data_full  # (Tx, n_rx_full, nt)
        n_tx = op.n_tx
        n_rx_full = int(obs_kw.shape[1])
        nt = int(obs_kw.shape[2])

        idx_elem2kw = getattr(op, "idx_elem2kw", None)
        if idx_elem2kw is None:
            raise RuntimeError("Streaming value() requires op.idx_elem2kw for element-order misfit.")
        n_rx_elem = int(len(idx_elem2kw))

        use_se = bool(getattr(ge, "_use_source_estimation", False))

        Phi = 0.0
        for tx in range(n_tx):
            rx_mask_tx_grid = op._geom.build_rx_mask_for_tx(tx).astype(bool)
            rx_mask_flat = rx_mask_tx_grid.flatten(order="F")
            accept_vec = rx_mask_flat[op._rx_lin_idx_full]  # (n_rx_full,)
            accept_mask_tx = accept_vec[None, :].astype(np.float32)

            fwd_out = op._forward_shot(
                tx_idx=tx,
                rx_mask_tx=rx_mask_tx_grid,
                full_wf=False,
            )
            if isinstance(fwd_out, (tuple, list)) and len(fwd_out) >= 2:
                rec_kw = fwd_out[1]
            else:
                raise RuntimeError("op._forward_shot must return (u_tx, rec_kw) in streaming mode.")

            d_tx_kw = obs_kw[tx]

            if use_se:
                pred_tx = rec_kw[None, :, :].astype(np.float32, copy=False)
                obs_tx = d_tx_kw[None, :, :].astype(np.float32, copy=False)
                _, _, res_tx = ge._estimate_source_scale(
                    pred_tx, obs_tx, kind=kind, accept_mask=accept_mask_tx
                )
                r_tx_kw = res_tx[0]
            else:
                r_tx_kw = (rec_kw - d_tx_kw).astype(np.float32, copy=False)

            r_tx_kw[~accept_vec, :] = 0.0
            r_tx_elem = r_tx_kw[idx_elem2kw, :]  # (n_rx_elem, nt)

            w_elem = self._weight_elem_for_streaming_tx(
                tx, n_rx_full=n_rx_full, n_rx_elem=n_rx_elem, nt=nt
            )
            rw = r_tx_elem * w_elem
            Phi += 0.5 * float(np.vdot(rw, rw).real)

        return float(Phi)

    # ------------------------- objective value ------------------------- #
    def value(self, m: np.ndarray, *, kind: str = None) -> float:
        use_enc = bool(getattr(self._op, "use_encoding", False))
        use_streaming = bool(getattr(self._ge, "_streaming", False))

        # encoding path
        if use_enc:
            enc_list = (
                self._ge.get_last_encodings()
                if hasattr(self._ge, "get_last_encodings")
                else None
            )

            if self._sync_value and self._reuse_last and enc_list:
                mis = self._value_reuse_last(m, enc_list, kind=kind)
                self._last_misfit = mis
                return mis

            K_grad = getattr(self._ge, "_K", None) or 0
            if self._K_value is not None:
                K_eff = int(self._K_value)
            elif K_grad > 0:
                K_eff = int(K_grad)
            else:
                K_eff = 1

            mis = self._value_fresh_K(m, K_eff, kind=kind)
            self._last_misfit = mis
            return mis

        # streaming non-encoding
        if use_streaming:
            data_mis = self._value_streaming(m, kind=kind)
            reg_val, _ = self._eval_reg(m, kind)
            mis = float(data_mis) + float(reg_val)
            self._last_misfit = mis
            return mis

        # deterministic fallback (non-encoding, non-streaming)
        r = self.residual(m, kind=kind)
        rw = r * self._w
        data_mis = 0.5 * np.vdot(rw, rw).real

        reg_val, _ = self._eval_reg(m, kind)
        mis = float(data_mis) + float(reg_val)
        self._last_misfit = mis
        return mis

    # ------------------------- gradient ------------------------------- #
    def gradient(self, m: np.ndarray, *, kind: str = None) -> np.ndarray:
        use_enc = bool(getattr(self._op, "use_encoding", False))
        use_streaming = bool(getattr(self._ge, "_streaming", False))

        if use_enc:
            g = self._ge.evaluate(m, None, kind=kind)

            reg_val, reg_grad = self._eval_reg(m, kind)
            if self._last_misfit is None:
                self._last_misfit = reg_val
            else:
                self._last_misfit += reg_val

            g = g.astype(np.float64, copy=False) + reg_grad

            if self.normalize:
                mval = np.max(np.abs(g))
                if mval > 0:
                    g = g / mval
            return g

        if use_streaming:
            g = self._ge.evaluate(m, None, kind=kind)

            reg_val, reg_grad = self._eval_reg(m, kind)
            if self._last_misfit is None:
                self._last_misfit = reg_val
            else:
                self._last_misfit += reg_val

            g = g.astype(np.float64, copy=False) + reg_grad

            if self.normalize:
                mval = np.max(np.abs(g))
                if mval > 0:
                    g = g / mval
            return g

        # deterministic non-streaming, non-encoding path
        if (
                self._cache is None
                or (getattr(self._cache, "kind", None) != kind)
                or (not np.array_equal(self._cache.model, m))
        ):
            _ = self.residual(m, kind=kind)  # fills self._cache.F
        Fm = self._cache.F
        D = self._op.get_field("obs_data")

        op = self._op
        is_helmholtz = (
                op.__class__.__name__ == "HelmholtzOperator"
        )

        if is_helmholtz:
            # ---- Helmholtz-only path ----

            # 1) call gradient evaluator using OBSERVED data
            g = self._ge.evaluate(m, D, kind=kind)  # evaluate caches op._cache.scaling

            # 2) compute misfit from the SAME scaled residual r = s*F - D
            s = op.get_field("scaling")  # (Tx,) complex

            r_scaled = np.zeros_like(Fm)
            for tx in range(Fm.shape[0]):
                idx = op._mask[tx]
                if np.any(idx):
                    r_scaled[tx, idx] = s[tx] * Fm[tx, idx] - D[tx, idx]

            rw = r_scaled * self._w
            data_mis = 0.5 * np.vdot(rw, rw).real

        else:
            # --- original behavior for all other operators ---
            r = (Fm - D)
            q = r * self._w
            data_mis = 0.5 * np.vdot(q, q).real
            g = self._ge.evaluate(m, q, kind=kind)

        reg_val, reg_grad = self._eval_reg(m, kind)
        self._last_misfit = float(data_mis) + float(reg_val)

        g = g.astype(np.float64, copy=False) + reg_grad
        if self.normalize:
            mval = np.max(np.abs(g))
            if mval > 0:
                g = g / mval
        return g

    # ======================= internal helpers ============================ #
    def _value_reuse_last(
        self,
        m: np.ndarray,
        enc_list: List[Tuple[np.ndarray, np.ndarray]],
        *,
        kind: str = None,
    ) -> float:
        """
        Encoding value evaluation reusing the given enc_list.

        If source estimation is enabled, this computes STRICT scaling at the current m
        (no cached scalings are used).
        """
        op = self._op
        ge = self._ge
        use_se = bool(getattr(ge, "_use_source_estimation", False))
        prior_w = float(getattr(ge, "_source_prior_weight", 0.0))

        wbak, dbak = getattr(op, "enc_weights", None), getattr(op, "enc_delays", None)
        try:
            vals: List[float] = []
            for (w_enc, d_enc) in enc_list:
                op.enc_weights = w_enc.copy()
                op.enc_delays = d_enc.copy()
                op.renew_encoded_obs()

                Fm = op.forward(m, kind=kind)        # (1, n_rx, nt)
                D = op.get_field("obs_data")         # (1, n_rx, nt)

                if use_se:
                    r = self._strict_scaled_residual_np(
                        Fm, D, prior_weight=prior_w, accept_mask=None
                    )
                else:
                    r = (Fm - D).astype(np.float32, copy=False)

                rw = r * self._w
                vals.append(0.5 * float(np.vdot(rw, rw).real))

            data_mis = float(np.mean(vals))
            reg_val, _ = self._eval_reg(m, kind)
            return float(data_mis) + float(reg_val)

        finally:
            op.enc_weights, op.enc_delays = wbak, dbak
            if getattr(op, "use_encoding", False) and wbak is not None:
                op.renew_encoded_obs()

    def _value_fresh_K(self, m: np.ndarray, K: int, *, kind: str) -> float:
        """
        Fresh-K value evaluation.

        If source estimation is enabled, this performs STRICT scaling at each trial
        (no cached scalings are used).
        """
        op = self._op
        ge = self._ge
        use_se = bool(getattr(ge, "_use_source_estimation", False))
        prior_w = float(getattr(ge, "_source_prior_weight", 0.0))

        tau = int(getattr(op, "tau_step", 0))
        wbak, dbak = getattr(op, "enc_weights", None), getattr(op, "enc_delays", None)
        try:
            vals: List[float] = []
            layout = getattr(ge, "encoding_layout", None)
            if layout is not None and K % layout.n_groups:
                raise ValueError("Fresh grouped value sampling requires a whole number of codes per group")
            for row in range(K):
                if layout is not None:
                    op.enc_weights, op.enc_delays = layout.draw_one(self._rng, row % layout.size, tau)
                else:
                    op.enc_weights = self._rng.choice([-1, 1], op.n_tx).astype(np.float32)
                    op.enc_delays = (
                        self._rng.integers(0, tau + 1, op.n_tx, dtype=np.int32)
                        if tau > 0
                        else np.zeros(op.n_tx, np.int32)
                    )
                op.renew_encoded_obs()

                Fm = op.forward(m, kind=kind)
                D = op.get_field("obs_data")

                if use_se:
                    r = self._strict_scaled_residual_np(
                        Fm, D, prior_weight=prior_w, accept_mask=None
                    )
                else:
                    r = (Fm - D).astype(np.float32, copy=False)

                rw = r * self._w
                vals.append(0.5 * float(np.vdot(rw, rw).real))

            data_mis = float(np.mean(vals))
            reg_val, _ = self._eval_reg(m, kind)
            return float(data_mis) + float(reg_val)

        finally:
            op.enc_weights, op.enc_delays = wbak, dbak
            if getattr(op, "use_encoding", False) and wbak is not None:
                op.renew_encoded_obs()

    def value_from_residual(self, r: np.ndarray) -> float:
        rw = r * self._w
        return 0.5 * np.vdot(rw, rw).real

    def cache_from_residual(self, r: np.ndarray) -> float:
        rw = r * self._w

        K = getattr(self._ge, "_K", None) or 0
        if (
            getattr(self._op, "use_encoding", False)
            and K > 1
            and r.ndim >= 1
            and r.shape[0] == K
        ):
            axes = tuple(range(1, rw.ndim))
            per_k = 0.5 * np.sum(np.abs(rw) ** 2, axis=axes)
            mis = float(np.mean(per_k))
        else:
            mis = 0.5 * np.vdot(rw, rw).real

        self._last_misfit = float(mis)
        return float(mis)


    def gradient_joint(
        self,
        c: np.ndarray,
        alpha: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Joint gradient:
            returns (dPhi/dc, dPhi/dalpha)

        Requires grad_eval.evaluate_joint().
        """
        if not hasattr(self._ge, "evaluate_joint"):
            raise AttributeError("grad_eval does not implement evaluate_joint().")

        # Sync joint medium first
        if hasattr(self._op, "_update_medium_from_model"):
            self._op._update_medium_from_model(c, kind="c")
            self._op._update_medium_from_model(alpha, kind="alpha")

        gc, ga = self._ge.evaluate_joint(c, alpha)

        gc = gc.astype(np.float64, copy=False)
        ga = ga.astype(np.float64, copy=False)

        # Optional regularization per block
        _, reg_gc = self._eval_reg(c, "c")
        _, reg_ga = self._eval_reg(alpha, "alpha")

        gc = gc + reg_gc
        ga = ga + reg_ga

        if self.normalize:
            mc = np.max(np.abs(gc))
            ma = np.max(np.abs(ga))

            if mc > 0:
                gc = gc / mc
            if ma > 0:
                ga = ga / ma

        return gc, ga
