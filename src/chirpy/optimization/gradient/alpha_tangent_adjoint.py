from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from kwave.utils.conversion import db2neper

from chirpy.optimization.operator.alpha_born_tangent import (
    record_background_p_v_shot,
    record_background_p_v_encoded,
)

try:
    import cupy as cp

    _GPU_AVAILABLE = True
except ImportError:
    cp = None
    _GPU_AVAILABLE = False


# =============================================================================
# Public API
# =============================================================================


def alpha_tangent_adjoint_gradient_data(
    op,
    residual_elem: np.ndarray,
    *,
    rho_ac_mode: str = "p_over_c2",
    use_cupy: bool = True,
    require_staggered_velocity: bool = True,
    return_per_shot: bool = False,
) -> np.ndarray:
    """
    Compute alpha gradient using the discrete adjoint of the first-order
    alpha tangent-linear solver, non-encoding mode.

    This is the transpose counterpart of alpha_born_tangent_data(...).

    Parameters
    ----------
    op:
        WaveOperator with use_encoding=False.

    residual_elem:
        Weighted residual in element receiver order.

        Expected shape:
            (n_tx, n_rx_full, nt)

        This should already include any LS weight. The function computes:

            g = sum_tx J_alpha_tx^T residual_tx

    rho_ac_mode:
        Background acoustic density reconstruction mode.

        - "p_over_c2"
        - "pressure_relation_fixed_point_1"

    use_cupy:
        Use CuPy backend. The validated path is CuPy.

    require_staggered_velocity:
        Passed to record_background_p_v_shot(...).

    return_per_shot:
        If False, return summed gradient, shape (ny, nx).
        If True, return per-shot gradients, shape (n_tx, ny, nx).

    Returns
    -------
    g:
        Alpha gradient in model grid order.
    """
    if getattr(op, "use_encoding", False):
        raise RuntimeError(
            "alpha_tangent_adjoint_gradient_data is for non-encoding mode. "
            "Use alpha_tangent_adjoint_gradient_data_encoded for source encoding."
        )

    _check_rho_ac_mode(rho_ac_mode)

    residual_elem = np.asarray(residual_elem, dtype=np.float32)

    if residual_elem.shape != (op.n_tx, op.n_rx_full, op.nt):
        raise ValueError(
            f"residual_elem shape mismatch, got {residual_elem.shape}, "
            f"expect {(op.n_tx, op.n_rx_full, op.nt)}"
        )

    g_list: List[np.ndarray] = []

    t_sum = 0.0
    t_all_start = time.time()

    shot_iterator = op._progress.iter(
        range(op.n_tx),
        total=op.n_tx,
        desc="AlphaAdj",
        unit="shot",
    )

    for tx_idx in shot_iterator:
        start_i = time.time()

        bg = record_background_p_v_shot(
            op,
            tx_idx=tx_idx,
            require_staggered_velocity=require_staggered_velocity,
        )

        residual_kw, residual_lin = _prepare_residual_grid_for_shot(
            op,
            residual_elem[tx_idx],
            tx_idx=tx_idx,
        )

        g_tx = alpha_tangent_adjoint_gradient_shot(
            op,
            p0_tyx=bg["p"],
            vx0_tyx=bg["vx"],
            vy0_tyx=bg["vy"],
            residual_kw=residual_kw,
            residual_lin=residual_lin,
            rho_ac_mode=rho_ac_mode,
            use_cupy=use_cupy,
        )

        g_list.append(g_tx[None, :, :].astype(np.float64, copy=False))

        elapsed_i = time.time() - start_i
        t_sum += elapsed_i

        print(
            f"[TDO-ADJ] alpha tangent shot #{tx_idx + 1}/{op.n_tx} "
            f"done in {elapsed_i:.2f}s | |g_tx|max={np.max(np.abs(g_tx)):.3e}"
        )

    total = time.time() - t_all_start
    mean_shot = t_sum / op.n_tx if op.n_tx > 0 else 0.0

    print(
        f"[TDO-ADJ] alpha tangent Done | shots={op.n_tx}, "
        f"total={total:.2f}s, mean/shot={mean_shot:.2f}s"
    )

    g_stack = np.concatenate(g_list, axis=0).astype(np.float64, copy=False)

    if return_per_shot:
        return g_stack

    return np.sum(g_stack, axis=0).astype(np.float64, copy=False)


def alpha_tangent_adjoint_gradient_data_encoded(
    op,
    residuals_elem: np.ndarray,
    *,
    enc_list: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    rho_ac_mode: str = "p_over_c2",
    use_cupy: bool = True,
    require_staggered_velocity: bool = True,
    return_per_encoding: bool = False,
    renew_encoded_obs: bool = True,
) -> np.ndarray:
    """
    Compute encoded alpha gradient using the discrete adjoint of the
    first-order alpha tangent-linear solver.

    This is the transpose counterpart of alpha_born_tangent_data_encoded(...).

    Parameters
    ----------
    op:
        WaveOperator with use_encoding=True.

    residuals_elem:
        Weighted encoded residuals in element receiver order.

        Accepted shapes:
            (K, 1, n_rx_full, nt)
            (1, n_rx_full, nt)
            (n_rx_full, nt)

        If enc_list is None, K is assumed to be 1 and current op.enc_weights /
        op.enc_delays are used.

    enc_list:
        Optional list of encoding pairs:
            [(weights_0, delays_0), ..., (weights_K, delays_K)]

        If None, uses current op.enc_weights and op.enc_delays as one encoding.

    rho_ac_mode:
        Background acoustic density reconstruction mode.

        - "p_over_c2"
        - "pressure_relation_fixed_point_1"

    return_per_encoding:
        If False, return mean gradient over encodings, shape (ny, nx).
        If True, return stack, shape (K, ny, nx).

    renew_encoded_obs:
        Same convention as alpha_born_tangent_data_encoded(...).

    Returns
    -------
    g:
        Mean encoded alpha gradient, or per-encoding stack.
    """
    if not getattr(op, "use_encoding", False):
        raise RuntimeError(
            "alpha_tangent_adjoint_gradient_data_encoded requires op.use_encoding=True."
        )

    _check_rho_ac_mode(rho_ac_mode)

    residuals = _normalize_encoded_residuals(residuals_elem, op)

    if enc_list is None:
        if op.enc_weights is None or op.enc_delays is None:
            raise RuntimeError(
                "No encoding available. Provide enc_list or set "
                "op.enc_weights/op.enc_delays first."
            )

        enc_list = [(op.enc_weights.copy(), op.enc_delays.copy())]

    if len(enc_list) != residuals.shape[0]:
        raise ValueError(
            f"Encoding / residual K mismatch: len(enc_list)={len(enc_list)}, "
            f"residuals K={residuals.shape[0]}"
        )

    old_w = None if op.enc_weights is None else op.enc_weights.copy()
    old_d = None if op.enc_delays is None else op.enc_delays.copy()

    g_list: List[np.ndarray] = []

    t_sum = 0.0
    t_all_start = time.time()

    try:
        for k, (w_enc, d_enc) in enumerate(enc_list):
            t0 = time.time()

            op.enc_weights = np.asarray(w_enc, dtype=np.float32).copy()
            op.enc_delays = np.asarray(d_enc, dtype=np.int32).copy()

            if renew_encoded_obs and op.obs_data_full is not None:
                op.renew_encoded_obs()

            bg = record_background_p_v_encoded(
                op,
                require_staggered_velocity=require_staggered_velocity,
            )

            # residuals[k, 0] is element receiver order.
            residual_kw, residual_lin = _prepare_residual_grid_for_encoded(
                op,
                residuals[k, 0],
            )

            g_k = alpha_tangent_adjoint_gradient_shot(
                op,
                p0_tyx=bg["p"],
                vx0_tyx=bg["vx"],
                vy0_tyx=bg["vy"],
                residual_kw=residual_kw,
                residual_lin=residual_lin,
                rho_ac_mode=rho_ac_mode,
                use_cupy=use_cupy,
            )

            g_list.append(g_k[None, :, :].astype(np.float64, copy=False))

            elapsed = time.time() - t0
            t_sum += elapsed

            print(
                f"[TDO-ADJ] alpha tangent enc #{k + 1}/{len(enc_list)} "
                f"done in {elapsed:.2f}s | |g_k|max={np.max(np.abs(g_k)):.3e}"
            )

    finally:
        op.enc_weights = old_w
        op.enc_delays = old_d

        if (
            renew_encoded_obs
            and getattr(op, "use_encoding", False)
            and old_w is not None
            and old_d is not None
            and op.obs_data_full is not None
        ):
            op.renew_encoded_obs()

    total = time.time() - t_all_start
    mean_enc = t_sum / len(enc_list) if enc_list else 0.0

    print(
        f"[TDO-ADJ] alpha tangent encoded Done | K={len(enc_list)}, "
        f"total={total:.2f}s, mean/enc={mean_enc:.2f}s"
    )

    g_stack = np.concatenate(g_list, axis=0).astype(np.float64, copy=False)

    if return_per_encoding:
        return g_stack

    return np.mean(g_stack, axis=0).astype(np.float64, copy=False)


def alpha_tangent_adjoint_gradient_shot(
    op,
    *,
    p0_tyx: np.ndarray,
    vx0_tyx: np.ndarray,
    vy0_tyx: np.ndarray,
    residual_kw: np.ndarray,
    residual_lin: Optional[np.ndarray] = None,
    rho_ac_mode: str = "p_over_c2",
    use_cupy: bool = True,
) -> np.ndarray:
    """
    Compute one-shot alpha gradient in model grid order using the discrete
    transpose of alpha_born_tangent_shot(...).

    It computes J_alpha^T r for the tangent recurrence:

        delta_v^{n+1/2}
            = delta_v^{n-1/2} - dt/rho0 * grad(delta_p^n)

        delta_rho^{n+1}
            = delta_rho^n - dt*rho0*div(delta_v^{n+1/2})

        delta_p^{n+1}
            = c^2 [
                delta_rho^{n+1}
                + tau * L1(rho0 * div(delta_v^{n+1/2}))
                - eta * L2(delta_rho^{n+1})
                + delta_tau * L1(rho0 * div(v0^{n+1/2}))
                - delta_eta * L2(rho_ac0^{n+1})
            ]

        rec[:, n] = M delta_p^{n+1}

    The data inner product is dt * sum residual * rec, so residual injection
    includes dt.
    """
    xp = _get_xp(use_cupy)

    if xp is not cp:
        raise RuntimeError(
            "alpha_tangent_adjoint_gradient_shot currently requires CuPy. "
            "Call with use_cupy=True on a CUDA-enabled environment."
        )

    _check_rho_ac_mode(rho_ac_mode)
    _check_field_shape(op, p0_tyx, "p0_tyx")
    _check_field_shape(op, vx0_tyx, "vx0_tyx")
    _check_field_shape(op, vy0_tyx, "vy0_tyx")

    residual_kw_np = np.asarray(residual_kw, dtype=np.float32)

    if residual_lin is None:
        residual_lin_np = np.asarray(op._rx_lin_idx_full, dtype=np.int64)
    else:
        residual_lin_np = np.asarray(residual_lin, dtype=np.int64).ravel()

    if residual_kw_np.shape != (residual_lin_np.size, op.nt):
        raise ValueError(
            f"residual_kw shape mismatch, got {residual_kw_np.shape}, "
            f"expect {(residual_lin_np.size, op.nt)}"
        )

    y = float(getattr(op.medium, "alpha_power"))
    alpha_mode = getattr(op.medium, "alpha_mode", "")
    conv = float(db2neper(1.0, y))

    c_np = np.asarray(op.model_c, dtype=np.float32)
    alpha_np = np.asarray(op.model_a, dtype=np.float32)
    rho0_np = _get_density_map(op)

    c = xp.asarray(c_np)
    c2 = (c * c).astype(xp.float32)
    alpha = xp.asarray(alpha_np)
    rho0 = xp.asarray(rho0_np)

    p0 = xp.asarray(np.asarray(p0_tyx, dtype=np.float32))
    vx0 = xp.asarray(np.asarray(vx0_tyx, dtype=np.float32))
    vy0 = xp.asarray(np.asarray(vy0_tyx, dtype=np.float32))
    r_kw = xp.asarray(residual_kw_np)

    # Match alpha_born_tangent_shot convention:
    # tau, eta are linear in op.model_a, where op.model_a is k-Wave alpha_coeff.
    tau = (
        -2.0
        * conv
        * alpha
        * (c ** (y - 1.0))
    ).astype(xp.float32)

    d_tau_d_alpha = (
        -2.0
        * conv
        * (c ** (y - 1.0))
    ).astype(xp.float32)

    if _is_no_dispersion_mode(alpha_mode):
        # Match k-Wave alpha_mode='no_dispersion':
        # remove the dispersion branch from both the background operator
        # and the explicit alpha derivative term.
        eta = xp.zeros_like(tau, dtype=xp.float32)
        d_eta_d_alpha = xp.zeros_like(tau, dtype=xp.float32)
        eta_is_zero = True
    else:
        tan_factor = float(np.tan(np.pi * y / 2.0))
        if abs(tan_factor) < 1e-7:
            tan_factor = 0.0

        eta = (
            2.0
            * conv
            * alpha
            * (c ** y)
            * tan_factor
        ).astype(xp.float32)

        d_eta_d_alpha = (
            2.0
            * conv
            * (c ** y)
            * tan_factor
        ).astype(xp.float32)

        eta_is_zero = tan_factor == 0.0

    L1_power = y / 2.0 - 1.0
    L2_power = (y - 1.0) / 2.0

    KX, KY, K, kappa = _make_k_operators(
        nx=op.nx,
        ny=op.ny,
        dx=op.dx,
        dy=op.dy,
        dt=op.dt,
        c_ref=op.c_ref,
        xp=xp,
    )

    (
        mx_grad,
        my_grad,
        mx_div,
        my_div,
        M_L1,
        M_L2,
    ) = _make_spectral_multipliers(
        KX=KX,
        KY=KY,
        K=K,
        kappa=kappa,
        dx=op.dx,
        dy=op.dy,
        L1_power=L1_power,
        L2_power=L2_power,
        xp=xp,
    )

    rho_ac0 = _compute_background_rho_ac(
        op,
        p0=p0,
        vx0=vx0,
        vy0=vy0,
        c2=c2,
        rho0=rho0,
        tau=tau,
        eta=eta,
        KX=KX,
        KY=KY,
        K=K,
        kappa=kappa,
        rho_ac_mode=rho_ac_mode,
        xp=xp,
    )

    rho0_is_constant, rho0_const = _is_constant_numpy_array(rho0_np)

    rx_y, rx_x = _receiver_yx_from_kw_order(op, residual_lin_np)
    rx_y_xp = xp.asarray(rx_y)
    rx_x_xp = xp.asarray(rx_x)

    bar_p = xp.zeros((op.ny, op.nx), dtype=xp.float32)
    bar_vx = xp.zeros((op.ny, op.nx), dtype=xp.float32)
    bar_vy = xp.zeros((op.ny, op.nx), dtype=xp.float32)
    bar_rho = xp.zeros((op.ny, op.nx), dtype=xp.float32)

    g = xp.zeros((op.ny, op.nx), dtype=xp.float64)

    dt = float(op.dt)

    for n in range(op.nt - 1, -1, -1):
        # ------------------------------------------------------------------
        # Data residual injection:
        #
        # rec[:, n] = delta_p[rx_y, rx_x]
        # data inner product = dt * sum residual * rec
        # ------------------------------------------------------------------
        vals = r_kw[:, n].astype(xp.float32) * np.float32(dt)
        xp.add.at(bar_p, (rx_y_xp, rx_x_xp), vals)

        # ------------------------------------------------------------------
        # Reverse pressure relation:
        #
        # delta_p = c^2 * inside
        # ------------------------------------------------------------------
        bar_inside = (c2 * bar_p).astype(xp.float32)
        bar_p_old = xp.zeros_like(bar_p, dtype=xp.float32)

        # ------------------------------------------------------------------
        # Explicit alpha terms:
        #
        # inside contains:
        #   delta_tau * L1(rho0 * div(v0))
        #   - delta_eta * L2(rho_ac0)
        # ------------------------------------------------------------------
        VX0 = _fft2(vx0[n], xp)
        VY0 = _fft2(vy0[n], xp)
        F_div_v0 = VX0 * mx_div + VY0 * my_div

        if rho0_is_constant:
            B_tau = rho0_const * _apply_frac_laplacian_from_fft(
                F_div_v0,
                M_L1,
                xp,
            )
        else:
            div_v0 = _ifft2(F_div_v0, xp).real.astype(xp.float32)
            B_tau = _apply_frac_laplacian_with_multiplier(
                rho0 * div_v0,
                M_L1,
                xp,
            )

        g += (
            d_tau_d_alpha.astype(xp.float64)
            * B_tau.astype(xp.float64)
            * bar_inside.astype(xp.float64)
        )

        if not eta_is_zero:
            B_eta = _apply_frac_laplacian_with_multiplier(
                rho_ac0[n],
                M_L2,
                xp,
            )

            g += (
                -d_eta_d_alpha.astype(xp.float64)
                * B_eta.astype(xp.float64)
                * bar_inside.astype(xp.float64)
            )

            del B_eta

        # ------------------------------------------------------------------
        # Dynamic pressure relation terms:
        #
        # inside contains:
        #   delta_rho
        #   + tau * L1(rho0 * div(delta_v))
        #   - eta * L2(delta_rho)
        # ------------------------------------------------------------------
        bar_rho = bar_rho + bar_inside

        if rho0_is_constant:
            # Reverse of:
            #   tau * rho0_const * L1(div(delta_v))
            bar_div = rho0_const * _apply_frac_laplacian_with_multiplier(
                (tau * bar_inside).astype(xp.float32),
                M_L1,
                xp,
            )
        else:
            # Reverse of:
            #   tau * L1(rho0 * div(delta_v))
            bar_A_tau = _apply_frac_laplacian_with_multiplier(
                (tau * bar_inside).astype(xp.float32),
                M_L1,
                xp,
            )
            bar_div = (rho0 * bar_A_tau).astype(xp.float32)
            del bar_A_tau

        if not eta_is_zero:
            # Reverse of:
            #   - eta * L2(delta_rho)
            bar_rho_eta = _apply_frac_laplacian_with_multiplier(
                (-eta * bar_inside).astype(xp.float32),
                M_L2,
                xp,
            )

            bar_rho = bar_rho + bar_rho_eta
            del bar_rho_eta

        # ------------------------------------------------------------------
        # Reverse density update:
        #
        # delta_rho_new = delta_rho_old - dt*rho0*div(delta_v_new)
        # ------------------------------------------------------------------
        bar_div = bar_div - np.float32(dt) * rho0 * bar_rho

        # ------------------------------------------------------------------
        # Reverse divergence:
        #
        # div(delta_v_new) = D_x vx_new + D_y vy_new
        # ------------------------------------------------------------------
        bar_vx = bar_vx + _apply_spectral_adjoint(bar_div, mx_div, xp)
        bar_vy = bar_vy + _apply_spectral_adjoint(bar_div, my_div, xp)

        # ------------------------------------------------------------------
        # Reverse momentum update:
        #
        # vx_new = vx_old - dt/rho0 * gradx(delta_p_old)
        # vy_new = vy_old - dt/rho0 * grady(delta_p_old)
        # ------------------------------------------------------------------
        tmp_x = (-np.float32(dt) / rho0) * bar_vx
        tmp_y = (-np.float32(dt) / rho0) * bar_vy

        bar_p_old = bar_p_old + _apply_spectral_adjoint(tmp_x, mx_grad, xp)
        bar_p_old = bar_p_old + _apply_spectral_adjoint(tmp_y, my_grad, xp)

        bar_p = bar_p_old

        del vals, bar_inside, bar_p_old
        del VX0, VY0, F_div_v0, B_tau, bar_div, tmp_x, tmp_y

        if n % 250 == 0:
            xp.cuda.runtime.deviceSynchronize()

    g_np = _to_numpy(g).astype(np.float64, copy=False)

    del c, c2, alpha, rho0, p0, vx0, vy0, r_kw
    del tau, eta, d_tau_d_alpha, d_eta_d_alpha
    del KX, KY, K, kappa
    del mx_grad, my_grad, mx_div, my_div, M_L1, M_L2
    del rho_ac0, rx_y_xp, rx_x_xp
    del bar_p, bar_vx, bar_vy, bar_rho, g

    _free_gpu_if_needed(xp)

    return g_np


# =============================================================================
# Internal helpers: alpha-mode handling
# =============================================================================


def _is_no_dispersion_mode(alpha_mode) -> bool:
    """
    Return True when k-Wave alpha_mode requests absorption without dispersion.

    k-wave-python may store alpha_mode either as a plain string or as an enum
    whose value/name contains "no_dispersion".  Keep this helper local so the
    tangent adjoint stays compatible with both representations.
    """
    if alpha_mode is None:
        return False

    value = getattr(alpha_mode, "value", alpha_mode)
    text = str(value).lower()

    if "no_dispersion" in text:
        return True

    name = getattr(alpha_mode, "name", "")
    return "no_dispersion" in str(name).lower()


# =============================================================================
# Internal helpers: off-grid receiver residual injection
# =============================================================================


def _is_offgrid(op) -> bool:
    geom = getattr(op, "_geom", None)
    if geom is not None and hasattr(geom, "is_offgrid"):
        return bool(geom.is_offgrid())
    if geom is not None and hasattr(geom, "use_offgrid"):
        return bool(geom.use_offgrid)
    return False


def _rx_grid_lin_for_shot(op, tx_idx: int) -> np.ndarray:
    if _is_offgrid(op):
        mask = op._geom.build_rx_mask_for_tx_offgrid(int(tx_idx))
        return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

    mask = op._geom.build_rx_mask_for_tx(int(tx_idx))
    return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)


def _rx_grid_lin_for_encoded(op) -> np.ndarray:
    if _is_offgrid(op):
        if hasattr(op, "_rx_grid_lin_idx_full"):
            return np.asarray(op._rx_grid_lin_idx_full, dtype=np.int64).ravel()
        if hasattr(op._geom, "get_rx_grid_lin_idx_offgrid"):
            return np.asarray(op._geom.get_rx_grid_lin_idx_offgrid(), dtype=np.int64).ravel()
        mask = op._geom.build_rx_mask_full_offgrid()
        return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

    return np.asarray(op._rx_lin_idx_full, dtype=np.int64).ravel()


def _prepare_residual_grid_for_shot(
    op,
    residual_elem_tx: np.ndarray,
    *,
    tx_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    residual_elem_tx = np.asarray(residual_elem_tx, dtype=np.float32)

    if residual_elem_tx.shape != (op.n_rx_full, op.nt):
        raise ValueError(
            f"single-shot residual shape mismatch, got {residual_elem_tx.shape}, "
            f"expect {(op.n_rx_full, op.nt)}"
        )

    if _is_offgrid(op):
        lin = _rx_grid_lin_for_shot(op, tx_idx)
        residual_grid = op._geom.active_rx_element_residual_to_grid_residual(
            residual_elem_tx,
            lin,
            tx_idx=tx_idx,
            dtype=np.float32,
        )
        return residual_grid.astype(np.float32, copy=False), lin

    lin = _rx_grid_lin_for_shot(op, tx_idx)
    allow = op._geom.get_elem_mask()[int(tx_idx)]
    residual_used_elem = residual_elem_tx[allow, :]

    # Convert element order -> k-Wave/sensor grid order for the accepted receiver mask.
    if residual_used_elem.shape[0] == lin.size:
        # In the common single-pair / already-aligned case this is sufficient.
        residual_grid = residual_used_elem
    else:
        residual_grid = residual_elem_tx[op.idx_kw2elem, :]

    return residual_grid.astype(np.float32, copy=False), lin


def _prepare_residual_grid_for_encoded(
    op,
    residual_elem: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    residual_elem = np.asarray(residual_elem, dtype=np.float32)

    if residual_elem.shape != (op.n_rx_full, op.nt):
        raise ValueError(
            f"encoded residual shape mismatch, got {residual_elem.shape}, "
            f"expect {(op.n_rx_full, op.nt)}"
        )

    lin = _rx_grid_lin_for_encoded(op)

    if _is_offgrid(op):
        residual_grid = op._geom.active_rx_element_residual_to_grid_residual(
            residual_elem,
            lin,
            tx_idx=None,
            dtype=np.float32,
        )
        return residual_grid.astype(np.float32, copy=False), lin

    residual_grid = residual_elem[op.idx_kw2elem, :]
    return residual_grid.astype(np.float32, copy=False), lin


# =============================================================================
# Internal helpers: residual shape / validation
# =============================================================================


def _normalize_encoded_residuals(residuals_elem: np.ndarray, op) -> np.ndarray:
    arr = np.asarray(residuals_elem, dtype=np.float32)

    if arr.shape == (op.n_rx_full, op.nt):
        return arr[None, None, :, :].astype(np.float32, copy=False)

    if arr.shape == (1, op.n_rx_full, op.nt):
        return arr[None, :, :, :].astype(np.float32, copy=False)

    if arr.ndim == 4 and arr.shape[1:] == (1, op.n_rx_full, op.nt):
        return arr.astype(np.float32, copy=False)

    raise ValueError(
        "residuals_elem must have one of shapes "
        f"(n_rx, nt)={(op.n_rx_full, op.nt)}, "
        f"(1, n_rx, nt)={(1, op.n_rx_full, op.nt)}, or "
        f"(K, 1, n_rx, nt). Got {arr.shape}."
    )


def _check_rho_ac_mode(rho_ac_mode: str) -> None:
    if rho_ac_mode not in ("p_over_c2", "pressure_relation_fixed_point_1"):
        raise ValueError(
            "rho_ac_mode must be 'p_over_c2' or "
            "'pressure_relation_fixed_point_1'."
        )


def _check_field_shape(op, field: np.ndarray, name: str) -> None:
    arr = np.asarray(field)

    if arr.shape != (op.nt, op.ny, op.nx):
        raise ValueError(
            f"{name} shape mismatch, got {arr.shape}, "
            f"expect {(op.nt, op.ny, op.nx)}"
        )


def _get_density_map(op) -> np.ndarray:
    rho = getattr(op.medium, "density", None)

    if rho is None:
        return np.full((op.ny, op.nx), 1000.0, dtype=np.float32)

    rho = np.asarray(rho, dtype=np.float32)

    if rho.ndim == 0:
        return np.full((op.ny, op.nx), float(rho), dtype=np.float32)

    if rho.shape != (op.ny, op.nx):
        raise ValueError(
            f"medium.density shape mismatch, got {rho.shape}, "
            f"expect {(op.ny, op.nx)}"
        )

    return rho.astype(np.float32, copy=False)


def _receiver_yx_from_kw_order(
    op,
    lin_override: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if lin_override is None:
        lin = np.asarray(op._rx_lin_idx_full, dtype=np.int64)
    else:
        lin = np.asarray(lin_override, dtype=np.int64).ravel()

    iy = lin % int(op.ny)
    ix = lin // int(op.ny)

    return iy.astype(np.int64), ix.astype(np.int64)


def _is_constant_numpy_array(arr: np.ndarray) -> Tuple[bool, float]:
    arr_np = np.asarray(arr, dtype=np.float32)

    if arr_np.size == 0:
        return False, 0.0

    value = float(arr_np.flat[0])
    return bool(np.all(arr_np == value)), value


# =============================================================================
# Internal helpers: spectral operators
# =============================================================================


def _get_xp(use_cupy: bool):
    if use_cupy and _GPU_AVAILABLE:
        return cp

    return np


def _to_numpy(x):
    if _GPU_AVAILABLE and isinstance(x, cp.ndarray):
        return cp.asnumpy(x)

    return np.asarray(x)


def _free_gpu_if_needed(xp) -> None:
    if _GPU_AVAILABLE and xp is cp:
        cp.cuda.runtime.deviceSynchronize()
        # Keep memory pool warm; this file may be called per shot / encoding.
        # Explicit free here can make loops much slower.
        # cp.get_default_memory_pool().free_all_blocks()
        # cp.get_default_pinned_memory_pool().free_all_blocks()


def _make_k_operators(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    dt: float,
    c_ref: float,
    xp,
):
    kx_np = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky_np = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)

    KX_np, KY_np = np.meshgrid(kx_np, ky_np, indexing="xy")
    K_np = np.sqrt(KX_np**2 + KY_np**2)

    # np.sinc(z) = sin(pi*z)/(pi*z).
    # k-Wave kappa = sinc(c_ref * k * dt / 2).
    kappa_np = np.sinc((float(c_ref) * K_np * float(dt)) / (2.0 * np.pi))

    KX = xp.asarray(KX_np.astype(np.float32))
    KY = xp.asarray(KY_np.astype(np.float32))
    K = xp.asarray(K_np.astype(np.float32))
    kappa = xp.asarray(kappa_np.astype(np.float32))

    return KX, KY, K, kappa


def _make_spectral_multipliers(
    *,
    KX,
    KY,
    K,
    kappa,
    dx: float,
    dy: float,
    L1_power: float,
    L2_power: float,
    xp,
):
    mx_grad = 1j * KX * kappa * xp.exp(1j * KX * float(dx) / 2.0)
    my_grad = 1j * KY * kappa * xp.exp(1j * KY * float(dy) / 2.0)

    mx_div = 1j * KX * kappa * xp.exp(-1j * KX * float(dx) / 2.0)
    my_div = 1j * KY * kappa * xp.exp(-1j * KY * float(dy) / 2.0)

    mx_grad = mx_grad.astype(xp.complex64)
    my_grad = my_grad.astype(xp.complex64)
    mx_div = mx_div.astype(xp.complex64)
    my_div = my_div.astype(xp.complex64)

    M_L1 = _make_frac_laplacian_multiplier(K=K, power=L1_power, xp=xp)
    M_L2 = _make_frac_laplacian_multiplier(K=K, power=L2_power, xp=xp)

    return mx_grad, my_grad, mx_div, my_div, M_L1, M_L2


def _make_frac_laplacian_multiplier(*, K, power: float, xp):
    if abs(power) < 1e-15:
        return None

    multiplier = xp.zeros_like(K, dtype=xp.float32)
    mask = K > 0
    multiplier[mask] = K[mask] ** (2.0 * float(power))

    return multiplier.astype(xp.float32)


def _fft2(x, xp):
    return xp.fft.fft2(x, axes=(-2, -1))


def _ifft2(x, xp):
    return xp.fft.ifft2(x, axes=(-2, -1))


def _apply_frac_laplacian_with_multiplier(field_yx, M, xp):
    f = field_yx.astype(xp.float32, copy=False)

    if M is None:
        return f

    F = _fft2(f, xp)
    return _ifft2(F * M, xp).real.astype(xp.float32)


def _apply_frac_laplacian_from_fft(F, M, xp):
    if M is None:
        return _ifft2(F, xp).real.astype(xp.float32)

    return _ifft2(F * M, xp).real.astype(xp.float32)


def _apply_spectral_adjoint(bar_y, multiplier, xp):
    """
    Adjoint of:

        y = real(ifft2(multiplier * fft2(x)))

    under the real Euclidean inner product.
    """
    B = _fft2(bar_y.astype(xp.float32), xp)
    x_bar = _ifft2(B * xp.conj(multiplier), xp).real.astype(xp.float32)
    return x_bar


def _spectral_div_v(
    vx_yx,
    vy_yx,
    *,
    mx_div,
    my_div,
    xp,
):
    VX = _fft2(vx_yx, xp)
    VY = _fft2(vy_yx, xp)
    div = _ifft2(VX * mx_div + VY * my_div, xp).real.astype(xp.float32)
    return div


# =============================================================================
# Internal helpers: background acoustic density
# =============================================================================


def _compute_background_rho_ac(
    op,
    *,
    p0,
    vx0,
    vy0,
    c2,
    rho0,
    tau,
    eta,
    KX,
    KY,
    K,
    kappa,
    rho_ac_mode: str,
    xp,
):
    """
    Reconstruct/approximate background acoustic density rho_ac0.

    Modes
    -----
    p_over_c2:
        rho_ac0 ≈ p0 / c^2.

    pressure_relation_fixed_point_1:
        One-step inversion of:
            p = c^2 * (rho - L(rho, v))

        using:
            rho ≈ p / c^2 + L(p / c^2, v)

        where:
            L = -tau * L1(rho0 * div(v)) + eta * L2(rho)
    """
    rho_base = p0 / c2[None, :, :]

    if rho_ac_mode == "p_over_c2":
        return rho_base.astype(xp.float32)

    if rho_ac_mode != "pressure_relation_fixed_point_1":
        raise ValueError(
            "rho_ac_mode must be 'p_over_c2' or "
            "'pressure_relation_fixed_point_1'."
        )

    y = float(getattr(op.medium, "alpha_power"))
    L1_power = y / 2.0 - 1.0
    L2_power = (y - 1.0) / 2.0

    (
        _mx_grad,
        _my_grad,
        mx_div,
        my_div,
        M_L1,
        M_L2,
    ) = _make_spectral_multipliers(
        KX=KX,
        KY=KY,
        K=K,
        kappa=kappa,
        dx=op.dx,
        dy=op.dy,
        L1_power=L1_power,
        L2_power=L2_power,
        xp=xp,
    )

    rho0_np = _get_density_map(op)
    rho0_is_constant, rho0_const = _is_constant_numpy_array(rho0_np)

    eta_is_zero = bool(float(xp.asnumpy(xp.max(xp.abs(eta)))) == 0.0) if xp is cp else bool(np.max(np.abs(eta)) == 0.0)

    out = xp.empty_like(rho_base, dtype=xp.float32)

    for n in range(op.nt):
        VX0 = _fft2(vx0[n], xp)
        VY0 = _fft2(vy0[n], xp)
        F_div_v0 = VX0 * mx_div + VY0 * my_div

        if rho0_is_constant:
            L1_div_v0 = rho0_const * _apply_frac_laplacian_from_fft(
                F_div_v0,
                M_L1,
                xp,
            )
        else:
            div_v0 = _ifft2(F_div_v0, xp).real.astype(xp.float32)
            L1_div_v0 = _apply_frac_laplacian_with_multiplier(
                rho0 * div_v0,
                M_L1,
                xp,
            )
            del div_v0

        L = -tau * L1_div_v0

        if not eta_is_zero:
            L2_rho_base = _apply_frac_laplacian_with_multiplier(
                rho_base[n],
                M_L2,
                xp,
            )
            L = L + eta * L2_rho_base
            del L2_rho_base

        out[n] = (rho_base[n] + L).astype(xp.float32)

        del VX0, VY0, F_div_v0, L1_div_v0, L

    del _mx_grad, _my_grad, mx_div, my_div, M_L1, M_L2

    return out.astype(xp.float32)
