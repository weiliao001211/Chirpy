from __future__ import annotations

import contextlib
import copy
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.conversion import db2neper
import time

try:
    import cupy as cp

    _GPU_AVAILABLE = True
except ImportError:
    cp = None
    _GPU_AVAILABLE = False


# =============================================================================
# Public API
# =============================================================================


def alpha_born_tangent_data(
    op,
    delta_alpha: np.ndarray,
    *,
    rho_ac_mode: str = "p_over_c2",
    use_cupy: bool = True,
    require_staggered_velocity: bool = True,
    return_background: bool = False,
) -> np.ndarray | Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
    """
    Compute alpha Born data using an external tangent-linear first-order solver.

    This function is intended to replace the old alpha Born route:

        q_alpha -> source.p additive -> op.linearized_forward(...)

    for accurate alpha Jv / Born data.

    It computes the tangent-linear propagation:

        delta_vx, delta_vy, delta_rho, delta_p

    using the k-Wave-style pressure-density relation:

        p = c^2 (rho - L)

    where:

        L = -tau * L1(rho0 * div(v)) + eta * L2(rho)

    and the linearized pressure relation is:

        delta_p = c^2 [
            delta_rho
            + tau       * L1(rho0 * div(delta_v))
            - eta       * L2(delta_rho)
            + delta_tau * L1(rho0 * div(v0))
            - delta_eta * L2(rho_ac0)
        ]

    Parameters
    ----------
    op:
        WaveOperator instance.

    delta_alpha:
        Alpha perturbation direction, shape (ny, nx), in k-Wave alpha_coeff
        units, dB/(MHz^y cm).

    rho_ac_mode:
        Background acoustic density reconstruction mode.

        - "p_over_c2":
            rho_ac0 ≈ p0 / c^2. Fast and already accurate in tests.
        - "pressure_relation_fixed_point_1":
            One-step pressure-relation correction. Slightly more expensive.

    use_cupy:
        Use CuPy if available.

    require_staggered_velocity:
        If True, require k-Wave to return staggered ux/uy from record=["p", "u"].
        This is the validated accurate mode.

    return_background:
        If True, also return the recorded p/v background fields for each shot.

    Returns
    -------
    data_elem:
        Alpha Born data in element receiver order, shape (n_tx, n_rx_full, nt).

    Notes
    -----
    Non-encoding mode is processed shot-by-shot, so this is streaming-like:
    one Tx background p/v is recorded and processed at a time.

    For encoding, use `alpha_born_tangent_data_encoded`.
    """
    if getattr(op, "use_encoding", False):
        raise RuntimeError(
            "alpha_born_tangent_data is for non-encoding mode. "
            "Use alpha_born_tangent_data_encoded for source encoding."
        )

    direction = _validate_direction(op, delta_alpha)

    data_kw_list: List[np.ndarray] = []
    bg_list: List[Dict[str, np.ndarray]] = []

    # Make sure medium is consistent with op.model_c/op.model_a before running.
    # Caller is expected to have called op._update_medium_from_model(m, kind).
    t_sum = 0.0
    t_all_start = time.time()

    shot_iterator = op._progress.iter(
        range(op.n_tx),
        total=op.n_tx,
        desc="Born",
        unit="shot",
    )

    for tx_idx in shot_iterator:
        start_i = time.time()

        bg = record_background_p_v_shot(
            op,
            tx_idx=tx_idx,
            require_staggered_velocity=require_staggered_velocity,
        )

        rec_kw = alpha_born_tangent_shot(
            op,
            p0_tyx=bg["p"],
            vx0_tyx=bg["vx"],
            vy0_tyx=bg["vy"],
            delta_alpha=direction,
            rho_ac_mode=rho_ac_mode,
            use_cupy=use_cupy,
            tx_idx=tx_idx,
        )

        data_kw_list.append(rec_kw[None, :, :].astype(np.float64, copy=False))

        if return_background:
            bg_list.append(bg)

        t_sum += time.time() - start_i

    total = time.time() - t_all_start
    mean_shot = t_sum / op.n_tx if op.n_tx > 0 else 0.0

    print(
        f"[TDO-BORN] alpha tangent Done | shots={op.n_tx}, "
        f"total={total:.2f}s, mean/shot={mean_shot:.2f}s"
    )

    data_kw = np.concatenate(data_kw_list, axis=0).astype(np.float64, copy=False)

    # Convert k-Wave receiver order -> element order.
    # In off-grid mode alpha_born_tangent_shot already returns element-order data.
    if _is_offgrid(op):
        data_elem = data_kw.astype(np.float64, copy=False)
    else:
        data_elem = data_kw[:, op.idx_elem2kw, :].astype(np.float64, copy=False)

    if return_background:
        return data_elem, bg_list

    return data_elem


def alpha_born_tangent_data_encoded(
    op,
    delta_alpha: np.ndarray,
    *,
    enc_list: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    rho_ac_mode: str = "p_over_c2",
    use_cupy: bool = True,
    require_staggered_velocity: bool = True,
    return_per_encoding: bool = False,
    renew_encoded_obs: bool = True,
) -> np.ndarray:
    """
    Compute encoded alpha Born data using the tangent-linear backend.

    The encoded route is:

        encoded super-source
        -> k-Wave forward recording p + staggered v
        -> tangent-linear alpha Born
        -> encoded delta data

    This matches the encoded objective, because the tangent-linear alpha Born
    equation is linear with respect to the background source field.

    Parameters
    ----------
    op:
        WaveOperator with use_encoding=True.

    delta_alpha:
        Alpha perturbation direction, shape (ny, nx).

    enc_list:
        Optional list of encoding pairs:

            [(weights_0, delays_0), ..., (weights_K, delays_K)]

        If None, uses current op.enc_weights and op.enc_delays as one encoding.

    rho_ac_mode:
        Background acoustic density reconstruction mode.

    return_per_encoding:
        If False:
            return mean over encodings, shape (1, n_rx_full, nt), element order.

        If True:
            return stack, shape (K, 1, n_rx_full, nt), element order.

    renew_encoded_obs:
        If True and op.obs_data_full exists, calls op.renew_encoded_obs() after
        changing encoding weights/delays. This keeps op encoded observation state
        consistent for external code, although this function itself does not
        require obs data.

    Returns
    -------
    delta:
        Encoded alpha Born data in element receiver order.
    """
    if not getattr(op, "use_encoding", False):
        raise RuntimeError(
            "alpha_born_tangent_data_encoded requires op.use_encoding=True."
        )

    direction = _validate_direction(op, delta_alpha)

    if enc_list is None:
        if op.enc_weights is None or op.enc_delays is None:
            raise RuntimeError(
                "No encoding available. Provide enc_list or set "
                "op.enc_weights/op.enc_delays first."
            )

        enc_list = [(op.enc_weights.copy(), op.enc_delays.copy())]

    old_w = None if op.enc_weights is None else op.enc_weights.copy()
    old_d = None if op.enc_delays is None else op.enc_delays.copy()

    delta_list: List[np.ndarray] = []

    try:
        for w_enc, d_enc in enc_list:
            t0 = time.time()

            op.enc_weights = np.asarray(w_enc, dtype=np.float32).copy()
            op.enc_delays = np.asarray(d_enc, dtype=np.int32).copy()

            if renew_encoded_obs and op.obs_data_full is not None:
                op.renew_encoded_obs()

            bg = record_background_p_v_encoded(
                op,
                require_staggered_velocity=require_staggered_velocity,
            )

            rec_kw = alpha_born_tangent_shot(
                op,
                p0_tyx=bg["p"],
                vx0_tyx=bg["vx"],
                vy0_tyx=bg["vy"],
                delta_alpha=direction,
                rho_ac_mode=rho_ac_mode,
                use_cupy=use_cupy,
            )

            # rec_kw: (n_rx_kw, nt) in snapped mode.
            # In off-grid mode alpha_born_tangent_shot already returns element-order data.
            if _is_offgrid(op):
                rec_elem = rec_kw[None, :, :]
            else:
                rec_elem = rec_kw[op.idx_elem2kw, :][None, :, :]
            delta_list.append(rec_elem.astype(np.float64, copy=False))

            elapsed = time.time() - t0

            print(
                f"[TDO-BORN] alpha tangent enc | nt={op.nt}, rx={op.n_rx_full} | "
                f"done in {elapsed:.2f}s"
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

    delta_stack = np.stack(delta_list, axis=0)  # (K, 1, n_rx, nt)

    if return_per_encoding:
        return delta_stack.astype(np.float64, copy=False)

    return np.mean(delta_stack, axis=0).astype(np.float64, copy=False)


def alpha_born_tangent_shot(
    op,
    *,
    p0_tyx: np.ndarray,
    vx0_tyx: np.ndarray,
    vy0_tyx: np.ndarray,
    delta_alpha: np.ndarray,
    rho_ac_mode: str = "p_over_c2",
    use_cupy: bool = True,
    tx_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Compute one-shot alpha Born data in k-Wave receiver order.

    Parameters
    ----------
    op:
        WaveOperator.

    p0_tyx, vx0_tyx, vy0_tyx:
        Background pressure and staggered particle velocity fields, shape
        (nt, ny, nx).

    delta_alpha:
        Alpha perturbation direction, shape (ny, nx), in k-Wave alpha_coeff
        units.

    rho_ac_mode:
        - "p_over_c2"
        - "pressure_relation_fixed_point_1"

    Returns
    -------
    rec_kw:
        Alpha Born data in k-Wave receiver order, shape (n_rx_full, nt).
    """
    xp = _get_xp(use_cupy)

    _check_field_shape(op, p0_tyx, "p0_tyx")
    _check_field_shape(op, vx0_tyx, "vx0_tyx")
    _check_field_shape(op, vy0_tyx, "vy0_tyx")

    direction = _validate_direction(op, delta_alpha)

    y = float(getattr(op.medium, "alpha_power"))
    alpha_mode = str(getattr(op.medium, "alpha_mode", "")).lower()

    conv = float(db2neper(1.0, y))

    c_np = np.asarray(op.model_c, dtype=np.float32)
    alpha_np = np.asarray(op.model_a, dtype=np.float32)
    rho0_np = _get_density_map(op)

    c = xp.asarray(c_np)
    c2 = c * c
    alpha = xp.asarray(alpha_np)
    rho0 = xp.asarray(rho0_np)
    dm = xp.asarray(direction)

    p0 = xp.asarray(np.asarray(p0_tyx, dtype=np.float32))
    vx0 = xp.asarray(np.asarray(vx0_tyx, dtype=np.float32))
    vy0 = xp.asarray(np.asarray(vy0_tyx, dtype=np.float32))

    tau = (-2.0 * conv * alpha * (c ** (y - 1.0))).astype(xp.float32)
    delta_tau = (-2.0 * conv * dm * (c ** (y - 1.0))).astype(xp.float32)

    if _is_no_dispersion_mode(alpha_mode):
        # Match k-Wave alpha_mode='no_dispersion':
        # keep absorption through tau / delta_tau, but remove the dispersion
        # branch eta / delta_eta entirely. This is especially important near
        # alpha_power = 1, where tan(pi*y/2) is singular.
        eta = xp.zeros_like(tau, dtype=xp.float32)
        delta_eta = xp.zeros_like(tau, dtype=xp.float32)
        eta_is_zero = True
        delta_eta_is_zero = True
    else:
        tan_factor = float(np.tan(np.pi * y / 2.0))

        # For y=2, tan(pi) should be zero, but floating roundoff can produce
        # tiny nonzero values.
        if abs(tan_factor) < 1e-7:
            tan_factor = 0.0

        eta = (2.0 * conv * alpha * (c ** y) * tan_factor).astype(xp.float32)
        delta_eta = (2.0 * conv * dm * (c ** y) * tan_factor).astype(xp.float32)
        eta_is_zero = tan_factor == 0.0
        delta_eta_is_zero = tan_factor == 0.0

    # L1 = (-Delta)^(y/2 - 1)
    # L2 = (-Delta)^((y-1)/2)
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

    bg_source_alpha = _precompute_alpha_background_source(
        op,
        vx0=vx0,
        vy0=vy0,
        rho_ac0=rho_ac0,
        rho0=rho0,
        rho0_is_constant=rho0_is_constant,
        rho0_const=rho0_const,
        delta_tau=delta_tau,
        delta_eta=delta_eta,
        mx_div=mx_div,
        my_div=my_div,
        M_L1=M_L1,
        M_L2=M_L2,
        delta_eta_is_zero=delta_eta_is_zero,
        xp=xp,
    )

    delta_vx = xp.zeros((op.ny, op.nx), dtype=xp.float32)
    delta_vy = xp.zeros((op.ny, op.nx), dtype=xp.float32)
    delta_rho = xp.zeros((op.ny, op.nx), dtype=xp.float32)
    delta_p = xp.zeros((op.ny, op.nx), dtype=xp.float32)

    if _is_offgrid(op):
        rx_lin = _receiver_lin_for_current_geometry(op, tx_idx=tx_idx)
        rx_y, rx_x = _yx_from_lin(op, rx_lin)
        n_rx_sample = int(rx_lin.size)
    else:
        rx_lin = np.asarray(op._rx_lin_idx_full, dtype=np.int64)
        rx_y, rx_x = _receiver_yx_from_kw_order(op)
        n_rx_sample = int(op.n_rx_full)

    rx_y_xp = xp.asarray(rx_y)
    rx_x_xp = xp.asarray(rx_x)

    rec_grid_xp = xp.empty((n_rx_sample, op.nt), dtype=xp.float32)

    # Initial delta_p is zero, so its FFT is exactly zero. Keeping this cached
    # avoids one full FFT at the start of every time step.
    P = xp.zeros((op.ny, op.nx), dtype=xp.complex64)

    for n in range(op.nt):
        # Momentum update:
        #
        #   delta_v^{n+1/2}
        #       = delta_v^{n-1/2} - dt / rho0 * grad(delta_p^n)
        gradx_p = _ifft2(P * mx_grad, xp).real.astype(xp.float32)
        grady_p = _ifft2(P * my_grad, xp).real.astype(xp.float32)

        delta_vx = delta_vx - (float(op.dt) / rho0) * gradx_p
        delta_vy = delta_vy - (float(op.dt) / rho0) * grady_p

        # Density update:
        #
        #   delta_rho^{n+1}
        #       = delta_rho^n - dt * rho0 * div(delta_v^{n+1/2})
        VX = _fft2(delta_vx, xp)
        VY = _fft2(delta_vy, xp)
        F_div_delta_v = VX * mx_div + VY * my_div
        div_delta_v = _ifft2(F_div_delta_v, xp).real.astype(xp.float32)

        delta_rho = delta_rho - float(op.dt) * rho0 * div_delta_v

        # Pressure-density relation linearization:
        #
        #   delta_p = c^2 [
        #       delta_rho
        #       + tau       * L1(rho0 * div(delta_v))
        #       - eta       * L2(delta_rho)
        #       + delta_tau * L1(rho0 * div(v0))
        #       - delta_eta * L2(rho_ac0)
        #   ]
        if rho0_is_constant:
            L1_div_delta_v = rho0_const * _apply_frac_laplacian_from_fft(
                F_div_delta_v,
                M_L1,
                xp,
            )
        else:
            L1_div_delta_v = _apply_frac_laplacian_with_multiplier(
                rho0 * div_delta_v,
                M_L1,
                xp,
            )

        if eta_is_zero:
            inside = (
                delta_rho
                + tau * L1_div_delta_v
                + bg_source_alpha[n]
            )
        else:
            L2_delta_rho = _apply_frac_laplacian_with_multiplier(
                delta_rho,
                M_L2,
                xp,
            )

            inside = (
                delta_rho
                + tau * L1_div_delta_v
                - eta * L2_delta_rho
                + bg_source_alpha[n]
            )

        delta_p = c2 * inside

        rec_grid_xp[:, n] = delta_p[rx_y_xp, rx_x_xp]

        # Cache FFT(delta_p^n) for the next momentum update.
        P = _fft2(delta_p, xp)

    rec_grid = _to_numpy(rec_grid_xp).astype(np.float64, copy=False)

    _free_gpu_if_needed(xp)

    if _is_offgrid(op):
        return _grid_receiver_to_element_full(
            op,
            rec_grid,
            rx_lin,
            tx_idx=tx_idx,
        ).astype(np.float64, copy=False)

    return rec_grid

def record_background_p_v_shot(
    op,
    *,
    tx_idx: int,
    require_staggered_velocity: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Run one normal single-shot k-Wave forward simulation and record full-grid
    pressure plus particle velocity.

    Returns
    -------
    dict:
        p:
            Pressure field, shape (nt, ny, nx).

        vx, vy:
            Particle velocity fields, shape (nt, ny, nx).

        velocity_mode:
            "staggered" or "non_staggered".

        rec_kw:
            Receiver pressure data reconstructed from full-grid p, in k-Wave
            receiver order, shape (n_rx_full, nt).
    """
    pulse_single = _pulse_for_tx_full(op, tx_idx)

    if _is_offgrid(op):
        src_mask_single, p_mat, _src_lin = op._geom.build_offgrid_source_for_tx(
            tx_idx,
            pulse_single,
            dtype=np.float32,
        )
    else:
        src_mask_single = np.zeros_like(op.src_mask, dtype=bool)

        x, y = op.tx_pos[:, tx_idx]
        ix, iy = op._xy2idx((x, y))
        src_mask_single[iy, ix] = True

        p_mat = pulse_single[None, :].astype(np.float32, copy=False)

    return _run_full_grid_p_v_forward(
        op,
        src_mask=src_mask_single,
        source_p=p_mat,
        require_staggered_velocity=require_staggered_velocity,
        receiver_tx_idx=tx_idx,
    )


def record_background_p_v_encoded(
    op,
    *,
    require_staggered_velocity: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Run one encoded-super-source k-Wave forward simulation and record full-grid
    pressure plus particle velocity.

    Requires
    --------
    op.enc_weights:
        Encoding weights, shape (n_tx,).

    op.enc_delays:
        Encoding integer delays in samples, shape (n_tx,).

    Returns
    -------
    Same dictionary as `record_background_p_v_shot`.
    """
    if op.enc_weights is None or op.enc_delays is None:
        raise RuntimeError(
            "record_background_p_v_encoded requires op.enc_weights and "
            "op.enc_delays."
        )

    weights = np.asarray(op.enc_weights, dtype=np.float32)
    delays = np.asarray(op.enc_delays, dtype=np.int32)

    if weights.shape[0] != op.n_tx or delays.shape[0] != op.n_tx:
        raise ValueError(
            f"Encoding size mismatch: weights={weights.shape}, delays={delays.shape}, "
            f"expected n_tx={op.n_tx}"
        )

    if _is_offgrid(op):
        tx_elems = op._geom.get_tx_elem_indices()
        elem_signals = np.zeros((op.n_tx, int(op.nt)), dtype=np.float32)

        for tx_idx in range(op.n_tx):
            pulse0 = _pulse_for_tx_full(op, tx_idx)
            pulse_full = _delayed_waveform(
                pulse0,
                delay=int(delays[tx_idx]),
                nt=int(op.nt),
            )
            elem_signals[tx_idx, :] = float(weights[tx_idx]) * pulse_full

        src_mask, p_mat, _src_lin = op._geom.build_offgrid_source_for_tx_elements(
            tx_elems,
            elem_signals,
            dtype=np.float32,
        )

        return _run_full_grid_p_v_forward(
            op,
            src_mask=src_mask,
            source_p=p_mat,
            require_staggered_velocity=require_staggered_velocity,
            receiver_tx_idx=None,
        )

    src_mask = np.zeros_like(op.src_mask, dtype=bool)

    # First build active encoded source mask.
    tx_lin: List[int] = []

    for tx_idx in range(op.n_tx):
        x, y = op.tx_pos[:, tx_idx]
        ix, iy = op._xy2idx((x, y))

        src_mask[iy, ix] = True
        tx_lin.append(int(iy + ix * op.ny))

    # k-Wave source rows follow source mask flatten(order="F") order.
    lin_src = np.flatnonzero(src_mask.flatten(order="F"))
    row_map = {int(lin): row for row, lin in enumerate(lin_src)}

    p_mat = np.zeros((lin_src.size, op.nt), dtype=np.float32)

    base_pulse = np.asarray(op.pulse, dtype=np.float32)

    if base_pulse.ndim == 2:
        if base_pulse.shape[0] == 1:
            base_pulse = base_pulse[0]
        else:
            # If op.pulse already has rows per Tx, use the corresponding row.
            pass

    for tx_idx in range(op.n_tx):
        if base_pulse.ndim == 1:
            pulse = base_pulse.copy()
        elif base_pulse.ndim == 2:
            pulse = base_pulse[tx_idx].copy()
        else:
            raise ValueError(f"Unsupported pulse shape: {base_pulse.shape}")

        pulse = (pulse / op._src_scale).astype(np.float32, copy=False)

        delay = int(delays[tx_idx])

        # Build a waveform with exact length op.nt.
        pulse0 = np.asarray(pulse, dtype=np.float32).ravel()
        pulse_full = np.zeros(int(op.nt), dtype=np.float32)

        delay = int(delays[tx_idx])

        if delay >= 0:
            src_start = 0
            dst_start = delay
        else:
            src_start = -delay
            dst_start = 0

        if src_start < pulse0.size and dst_start < int(op.nt):
            n_copy = min(pulse0.size - src_start, int(op.nt) - dst_start)
            if n_copy > 0:
                pulse_full[dst_start: dst_start + n_copy] = pulse0[src_start: src_start + n_copy]

        pulse_full *= float(weights[tx_idx])

        row = row_map[tx_lin[tx_idx]]
        p_mat[row, :] += pulse_full

    return _run_full_grid_p_v_forward(
        op,
        src_mask=src_mask,
        source_p=p_mat,
        require_staggered_velocity=require_staggered_velocity,
    )


# =============================================================================
# Internal helpers: k-Wave full-grid forward
# =============================================================================




# =============================================================================
# Internal helpers: k-Wave Python backend boundary conversion
# =============================================================================


def _kwave_pml_size(op) -> Tuple[int, int]:
    return (
        int(getattr(op, "pml_y_size", getattr(op, "pml_size", 10))),
        int(getattr(op, "pml_x_size", getattr(op, "pml_size", 10))),
    )


def _kwave_pml_alpha(op) -> Tuple[float, float]:
    return (
        float(getattr(op, "pml_y_alpha", getattr(op, "pml_alpha", 10.0))),
        float(getattr(op, "pml_x_alpha", getattr(op, "pml_alpha", 10.0))),
    )


def _mask_lin_f(op, mask: np.ndarray) -> np.ndarray:
    if hasattr(op, "_mask_lin_f"):
        return np.asarray(op._mask_lin_f(mask), dtype=np.int64)

    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (op.ny, op.nx):
        raise ValueError(
            f"mask shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
        )

    return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)


def _mask_lin_c(op, mask: np.ndarray) -> np.ndarray:
    if hasattr(op, "_mask_lin_c"):
        return np.asarray(op._mask_lin_c(mask), dtype=np.int64)

    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (op.ny, op.nx):
        raise ValueError(
            f"mask shape mismatch, got {mask.shape}, expect {(op.ny, op.nx)}"
        )

    return np.flatnonzero(mask.flatten(order="C")).astype(np.int64)


def _lin_c_to_f(op, lin_c: np.ndarray | int) -> np.ndarray:
    if hasattr(op, "_lin_c_to_f"):
        return np.asarray(op._lin_c_to_f(lin_c), dtype=np.int64)

    lin_c_arr = np.asarray(lin_c, dtype=np.int64)
    iy, ix = np.unravel_index(lin_c_arr, (op.ny, op.nx), order="C")
    return np.ravel_multi_index((iy, ix), (op.ny, op.nx), order="F").astype(
        np.int64,
        copy=False,
    )


def _pmat_internal_f_to_kwave_c(
    op,
    src_mask: np.ndarray,
    source_p: np.ndarray,
) -> np.ndarray:
    """
    Convert source.p rows from internal F-order mask order to
    k-wave-python Python-backend C-order mask order.
    """
    if hasattr(op, "_pmat_internal_f_to_kwave_c"):
        return np.asarray(
            op._pmat_internal_f_to_kwave_c(src_mask, source_p),
            dtype=np.float32,
        )

    p_f = np.asarray(source_p, dtype=np.float32)

    if p_f.ndim == 1:
        p_f = p_f.reshape(1, -1)

    if p_f.ndim != 2:
        raise ValueError(
            f"source_p must be 2D with shape (n_source, nt), got {p_f.shape}"
        )

    if p_f.shape[1] != op.nt:
        raise ValueError(
            f"source_p time length mismatch, got {p_f.shape[1]}, expect nt={op.nt}"
        )

    lin_f = _mask_lin_f(op, src_mask)
    lin_c_sorted = _mask_lin_c(op, src_mask)

    if p_f.shape[0] != lin_f.size:
        raise RuntimeError(
            "Source row mismatch before k-Wave boundary conversion: "
            f"source_p has {p_f.shape[0]} rows, mask has {lin_f.size} active "
            "points in internal F-order."
        )

    if lin_f.size == 0:
        return np.zeros((0, op.nt), dtype=np.float32)

    lin_f_for_c_order = _lin_c_to_f(op, lin_c_sorted)
    row_pos = np.searchsorted(lin_f, lin_f_for_c_order)

    if (
        row_pos.size != lin_f_for_c_order.size
        or np.any(row_pos < 0)
        or np.any(row_pos >= lin_f.size)
        or np.any(lin_f[row_pos] != lin_f_for_c_order)
    ):
        raise RuntimeError("Failed to map internal F-order source rows to C-order.")

    return np.ascontiguousarray(p_f[row_pos, :], dtype=np.float32)


def _sensor_raw_to_grid_rows(raw: np.ndarray, *, nt: int, n_sensor: int) -> np.ndarray:
    """
    Normalize k-wave-python sensor output to shape (n_sensor, nt).
    """
    arr = np.asarray(raw)
    n_sensor = int(n_sensor)

    if n_sensor == 0:
        return np.zeros((0, nt), dtype=arr.dtype)

    if arr.ndim == 1:
        if n_sensor != 1:
            raise ValueError(
                "1-D sensor output is only valid for n_sensor=1, "
                f"got raw.shape={arr.shape}, n_sensor={n_sensor}."
            )
        if arr.size != nt:
            raise ValueError(
                f"1-D sensor output length mismatch: got {arr.size}, expected nt={nt}."
            )
        return arr.reshape(1, nt)

    if arr.ndim == 2:
        if arr.shape == (n_sensor, nt):
            return arr
        if arr.shape == (nt, n_sensor):
            return arr.T
        if n_sensor == 1 and arr.size == nt:
            return arr.reshape(1, nt)

    raise ValueError(
        "Cannot normalize k-Wave sensor output to (n_sensor, nt): "
        f"raw.shape={arr.shape}, n_sensor={n_sensor}, nt={nt}."
    )


def _full_grid_rows_c_to_wf(rows_c: np.ndarray, *, nt: int, ny: int, nx: int) -> np.ndarray:
    """
    Convert full-grid C-order sensor rows to (nt, ny, nx).
    """
    rows = np.asarray(rows_c)

    if rows.shape != (ny * nx, nt):
        raise ValueError(
            f"Full-grid output shape mismatch, got {rows.shape}, "
            f"expect {(ny * nx, nt)}."
        )

    return rows.reshape(ny, nx, nt, order="C").transpose(2, 0, 1).astype(
        np.float32,
        copy=False,
    )


def _run_full_grid_p_v_forward(
    op,
    *,
    src_mask: np.ndarray,
    source_p: np.ndarray,
    require_staggered_velocity: bool,
    receiver_tx_idx: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Low-level helper to call k-Wave with a full-grid sensor and record p/v.

    Important convention
    --------------------
    The rest of chirpy still uses the original internal F-order grid-linear
    convention:

        lin_f = iy + ix * ny

    k-wave-python >= 0.6 Python backend uses C-order boolean-mask row order:

        lin_c = ix + iy * nx

    This helper is therefore a k-Wave boundary:
        internal F-order source_p -> k-Wave C-order source.p
        k-Wave C-order full-grid rows -> internal (nt, ny, nx) fields

    The returned p/v fields and rec_kw keep the same convention/interface as
    the old tangent backend.
    """
    src_mask = np.asarray(src_mask, dtype=bool)

    if src_mask.shape != (op.ny, op.nx):
        raise ValueError(
            f"src_mask shape mismatch, got {src_mask.shape}, "
            f"expect {(op.ny, op.nx)}"
        )

    source_p_kw = _pmat_internal_f_to_kwave_c(op, src_mask, source_p)

    record_trials = [
        ["p", "u"],
        ["p", "u_non_staggered"],
    ]

    last_error: Optional[BaseException] = None

    for record_list in record_trials:
        grid = copy.deepcopy(op._grid_tpl)
        medium = copy.deepcopy(op.medium)

        ks = kSource()
        ks.mask = ks.p_mask = src_mask.astype(bool, copy=False)
        ks.p = np.ascontiguousarray(source_p_kw, dtype=np.float32)
        ks.p_mode = op.src_mode

        sensor = kSensor(
            mask=np.ones((op.ny, op.nx), dtype=bool),
            record=record_list,
        )

        try:
            out = kspaceFirstOrder(
                grid,
                medium,
                ks,
                sensor,
                pml_size=_kwave_pml_size(op),
                pml_alpha=_kwave_pml_alpha(op),
                pml_inside=bool(getattr(op, "pml_inside", False)),
                use_sg=True,
                use_kspace=True,
                smooth_p0=True,
                backend=str(getattr(op, "_kwave_backend", "python")),
                device=str(getattr(op, "_kwave_device", "gpu" if getattr(op, "use_gpu", True) else "cpu")),
                dtype=getattr(op, "_kwave_dtype", np.float32),
                save_only=False,
                quiet=(not bool(getattr(op, "verbose", False))),
                debug=False,
                binary_path=getattr(op, "_binary_path", None),
            )

            keys = set(out.keys())

            p = _reshape_kwave_field(out["p"], nt=op.nt, ny=op.ny, nx=op.nx)

            # Keep the original verified image-axis convention used by this
            # tangent backend: k-Wave ux maps to image-y velocity and uy maps
            # to image-x velocity.
            if "ux" in keys and "uy" in keys:
                vy = _reshape_kwave_field(out["ux"], nt=op.nt, ny=op.ny, nx=op.nx)
                vx = _reshape_kwave_field(out["uy"], nt=op.nt, ny=op.ny, nx=op.nx)
                velocity_mode = "staggered_image_xy"

            elif "ux_non_staggered" in keys and "uy_non_staggered" in keys:
                if require_staggered_velocity:
                    raise RuntimeError(
                        "k-Wave did not return staggered ux/uy. It returned only "
                        "ux_non_staggered/uy_non_staggered, but the tangent alpha "
                        "Born backend requires staggered velocity for validated accuracy."
                    )

                vy = _reshape_kwave_field(
                    out["ux_non_staggered"],
                    nt=op.nt,
                    ny=op.ny,
                    nx=op.nx,
                )
                vx = _reshape_kwave_field(
                    out["uy_non_staggered"],
                    nt=op.nt,
                    ny=op.ny,
                    nx=op.nx,
                )
                velocity_mode = "non_staggered_image_xy"

            else:
                raise RuntimeError(f"No velocity fields found in k-Wave output: {sorted(keys)}")

            # Reconstruct receiver data from full-grid pressure using the
            # internal F-order convention.  This is valid because p has already
            # been converted back to physical (nt, ny, nx) layout.
            flat_p = p.reshape(op.nt, op.ny * op.nx, order="F")

            if _is_offgrid(op):
                rx_lin = _receiver_lin_for_current_geometry(
                    op,
                    tx_idx=receiver_tx_idx,
                )
                rec_grid = flat_p[:, rx_lin].T.astype(np.float64, copy=False)
                rec_kw = _grid_receiver_to_element_full(
                    op,
                    rec_grid,
                    rx_lin,
                    tx_idx=receiver_tx_idx,
                ).astype(np.float64, copy=False)
            else:
                rec_kw = flat_p[:, op._rx_lin_idx_full].T.astype(np.float64, copy=False)

            return {
                "p": p.astype(np.float32, copy=False),
                "vx": vx.astype(np.float32, copy=False),
                "vy": vy.astype(np.float32, copy=False),
                "velocity_mode": velocity_mode,
                "record_list": record_list,
                "rec_kw": rec_kw,
            }

        except BaseException as e:
            last_error = e

    raise RuntimeError(
        "Full-grid p/v recording failed. "
        f"Last error: {repr(last_error)}"
    )


# =============================================================================
# Internal helpers: off-grid source / receiver mapping
# =============================================================================


def _is_offgrid(op) -> bool:
    """Return whether WaveOperator geometry uses off-grid element mapping."""
    try:
        return bool(op._is_offgrid())
    except Exception:
        pass

    geom = getattr(op, "_geom", None)
    if geom is None:
        geom = getattr(op, "geom_config", None)

    if geom is None:
        return False

    try:
        return bool(geom.is_offgrid())
    except Exception:
        return bool(getattr(geom, "use_offgrid", False))


def _pulse_for_tx_full(op, tx_idx: int) -> np.ndarray:
    """
    Return source pulse for one active transmitter, scaled by op._src_scale and
    padded/truncated to exact length op.nt.
    """
    base = np.asarray(op.pulse, dtype=np.float32)

    if base.ndim == 1:
        pulse = base
    elif base.ndim == 2:
        if base.shape[0] == 1:
            pulse = base[0]
        else:
            pulse = base[int(tx_idx)]
    else:
        raise ValueError(f"Unsupported pulse shape: {base.shape}")

    pulse = (np.asarray(pulse, dtype=np.float32).ravel() / float(op._src_scale)).astype(
        np.float32,
        copy=False,
    )

    out = np.zeros(int(op.nt), dtype=np.float32)
    n = min(out.size, pulse.size)
    if n > 0:
        out[:n] = pulse[:n]

    return out


def _delayed_waveform(pulse: np.ndarray, *, delay: int, nt: int) -> np.ndarray:
    """
    Build a waveform of exact length nt by applying an integer sample delay.

    Positive delay shifts the pulse later. Negative delay crops the beginning.
    """
    pulse0 = np.asarray(pulse, dtype=np.float32).ravel()
    out = np.zeros(int(nt), dtype=np.float32)

    delay = int(delay)

    if delay >= 0:
        src_start = 0
        dst_start = delay
    else:
        src_start = -delay
        dst_start = 0

    if src_start < pulse0.size and dst_start < int(nt):
        n_copy = min(pulse0.size - src_start, int(nt) - dst_start)
        if n_copy > 0:
            out[dst_start: dst_start + n_copy] = pulse0[src_start: src_start + n_copy]

    return out


def _receiver_lin_for_current_geometry(
    op,
    *,
    tx_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Return receiver grid-support linear indices for the current geometry.

    Snapped mode:
        op._rx_lin_idx_full.

    Off-grid mode:
        full receiver support for encoded/all-RX data, or TX-specific receiver
        support when tx_idx is provided.
    """
    if not _is_offgrid(op):
        return np.asarray(op._rx_lin_idx_full, dtype=np.int64)

    if tx_idx is None:
        if hasattr(op, "_rx_grid_lin_idx_full"):
            return np.asarray(op._rx_grid_lin_idx_full, dtype=np.int64)

        if hasattr(op._geom, "get_rx_grid_lin_idx_offgrid"):
            return np.asarray(op._geom.get_rx_grid_lin_idx_offgrid(), dtype=np.int64)

        mask = op._geom.build_rx_mask_full_offgrid()
        return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

    mask = op._geom.build_rx_mask_for_tx_offgrid(int(tx_idx))
    return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)


def _grid_receiver_to_element_full(
    op,
    rec_grid: np.ndarray,
    rx_lin: np.ndarray,
    *,
    tx_idx: Optional[int] = None,
) -> np.ndarray:
    """
    Convert receiver grid-support traces to element receiver traces.

    For TX-specific non-encoding shots, GeometryConfigurator returns only the
    accepted receiver subset. This helper pads it back to (n_rx_full, nt), so
    external alpha Born data keeps the same element-order interface as
    WaveOperator.forward().
    """
    rec_grid = np.asarray(rec_grid)

    if rec_grid.ndim == 1:
        rec_grid = rec_grid[None, :]

    elem_used = op._geom.grid_data_to_active_rx_element_data(
        rec_grid,
        np.asarray(rx_lin, dtype=np.int64),
        tx_idx=tx_idx,
        dtype=np.float64,
    )

    elem_used = np.asarray(elem_used, dtype=np.float64)

    if tx_idx is None:
        if elem_used.shape != (op.n_rx_full, op.nt):
            elem_used = elem_used.reshape((op.n_rx_full, op.nt))
        return elem_used

    full = np.zeros((op.n_rx_full, op.nt), dtype=np.float64)

    elem_mask = op._geom.get_elem_mask()
    allow = np.asarray(elem_mask[int(tx_idx)], dtype=bool)

    if int(np.count_nonzero(allow)) != elem_used.shape[0]:
        raise ValueError(
            "TX-specific off-grid receiver conversion mismatch: "
            f"accepted receivers={np.count_nonzero(allow)}, "
            f"elem_used.shape={elem_used.shape}."
        )

    full[allow, :] = elem_used
    return full


def _sample_receiver_data_from_field(
    op,
    field_yx,
    *,
    rx_lin: np.ndarray,
    tx_idx: Optional[int],
    xp,
) -> np.ndarray:
    """
    Sample a model-grid pressure field at receiver support nodes and convert it
    to element receiver order when off-grid is enabled.

    This helper is intentionally used outside the time loop only for NumPy
    conversion paths. The main tangent loop samples support nodes on the GPU and
    converts after the loop for speed.
    """
    iy, ix = _yx_from_lin(op, rx_lin)
    rec_grid = _to_numpy(field_yx[xp.asarray(iy), xp.asarray(ix)])
    rec_grid = np.asarray(rec_grid, dtype=np.float64)[:, None]

    if _is_offgrid(op):
        return _grid_receiver_to_element_full(
            op,
            rec_grid,
            rx_lin,
            tx_idx=tx_idx,
        )

    return rec_grid


def _yx_from_lin(op, lin: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lin = np.asarray(lin, dtype=np.int64)
    iy = lin % int(op.ny)
    ix = lin // int(op.ny)
    return iy.astype(np.int64), ix.astype(np.int64)



# =============================================================================
# Internal helpers: validation and fields
# =============================================================================



def _is_no_dispersion_mode(alpha_mode) -> bool:
    """
    Robustly detect k-Wave alpha_mode='no_dispersion'.

    k-wave-python may store alpha_mode either as a plain string or as an enum
    whose string representation looks like "AlphaMode.NO_DISPERSION". Treat
    both forms as no-dispersion.
    """
    if alpha_mode is None:
        return False

    value = getattr(alpha_mode, "value", alpha_mode)
    s = str(value).strip().lower()

    return (
        s == "no_dispersion"
        or s.endswith(".no_dispersion")
        or "no_dispersion" in s
    )

def _validate_direction(op, delta_alpha: np.ndarray) -> np.ndarray:
    direction = np.asarray(delta_alpha, dtype=np.float32)

    if direction.shape != (op.ny, op.nx):
        raise ValueError(
            f"delta_alpha shape mismatch, got {direction.shape}, "
            f"expect {(op.ny, op.nx)}"
        )

    return direction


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


def _reshape_kwave_field(raw: np.ndarray, *, nt: int, ny: int, nx: int) -> np.ndarray:
    """
    Reshape full-grid k-wave-python Python-backend output to (nt, ny, nx).

    For full-grid boolean sensors, k-wave-python >= 0.6 returns rows in
    C-order, i.e. mask.flatten(order='C').  This helper converts those rows
    back to the internal physical image layout used by chirpy.
    """
    arr = np.asarray(raw)

    # Most common Python backend full-grid sensor layout:
    #   (ny*nx, nt), rows in C-order.
    if arr.ndim == 2:
        if arr.shape == (ny * nx, nt):
            return _full_grid_rows_c_to_wf(arr, nt=nt, ny=ny, nx=nx)

        if arr.shape == (nt, ny * nx):
            return _full_grid_rows_c_to_wf(arr.T, nt=nt, ny=ny, nx=nx)

    if arr.ndim == 3:
        if arr.shape == (nt, ny, nx):
            return arr.astype(np.float32, copy=False)

        if arr.shape == (ny, nx, nt):
            return np.moveaxis(arr, -1, 0).astype(np.float32, copy=False)

    raise ValueError(f"Cannot reshape k-Wave field with shape {arr.shape}")


def _receiver_yx_from_kw_order(op) -> Tuple[np.ndarray, np.ndarray]:
    lin = np.asarray(op._rx_lin_idx_full, dtype=np.int64)

    # Fortran/column-major index for array shape (ny, nx):
    #
    #   lin = iy + ix * ny
    iy = lin % int(op.ny)
    ix = lin // int(op.ny)

    return iy.astype(np.int64), ix.astype(np.int64)


# =============================================================================
# Internal helpers: backend selection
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
        # Keep CuPy memory pools warm across shots/encodings. Freeing them here
        # forces expensive reallocations in the next tangent solve.
        # cp.get_default_memory_pool().free_all_blocks()
        # cp.get_default_pinned_memory_pool().free_all_blocks()



def _is_constant_numpy_array(arr: np.ndarray) -> Tuple[bool, float]:
    arr_np = np.asarray(arr, dtype=np.float32)

    if arr_np.size == 0:
        return False, 0.0

    value = float(arr_np.flat[0])
    return bool(np.all(arr_np == value)), value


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
    """
    Precompute all spectral multipliers used repeatedly inside the tangent loop.

    This avoids rebuilding exp(±ik dx/2), exp(±ik dy/2), and fractional
    Laplacian masks at every time step.
    """
    mx_grad = 1j * KX * kappa * xp.exp(1j * KX * float(dx) / 2.0)
    my_grad = 1j * KY * kappa * xp.exp(1j * KY * float(dy) / 2.0)

    mx_div = 1j * KX * kappa * xp.exp(-1j * KX * float(dx) / 2.0)
    my_div = 1j * KY * kappa * xp.exp(-1j * KY * float(dy) / 2.0)

    M_L1 = _make_frac_laplacian_multiplier(K=K, power=L1_power, xp=xp)
    M_L2 = _make_frac_laplacian_multiplier(K=K, power=L2_power, xp=xp)

    return mx_grad, my_grad, mx_div, my_div, M_L1, M_L2


def _make_frac_laplacian_multiplier(*, K, power: float, xp):
    if abs(power) < 1e-15:
        return None

    multiplier = xp.zeros_like(K, dtype=xp.float32)
    mask = K > 0
    multiplier[mask] = K[mask] ** (2.0 * float(power))

    return multiplier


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


def _precompute_alpha_background_source(
    op,
    *,
    vx0,
    vy0,
    rho_ac0,
    rho0,
    rho0_is_constant: bool,
    rho0_const: float,
    delta_tau,
    delta_eta,
    mx_div,
    my_div,
    M_L1,
    M_L2,
    delta_eta_is_zero: bool,
    xp,
):
    """
    Precompute the background-only alpha source term:

        delta_tau * L1(rho0 * div(v0)) - delta_eta * L2(rho_ac0)

    This term is independent of the tangent fields, so doing it once before
    the propagation loop avoids two background FFT chains per time step inside
    the main recurrence.
    """
    src = xp.empty((op.nt, op.ny, op.nx), dtype=xp.float32)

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

        if delta_eta_is_zero:
            src[n] = delta_tau * L1_div_v0
        else:
            L2_rho_ac0 = _apply_frac_laplacian_with_multiplier(
                rho_ac0[n],
                M_L2,
                xp,
            )
            src[n] = delta_tau * L1_div_v0 - delta_eta * L2_rho_ac0

    return src


# =============================================================================
# Internal helpers: spectral operators
# =============================================================================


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


def _fft2(x, xp):
    return xp.fft.fft2(x, axes=(-2, -1))


def _ifft2(x, xp):
    return xp.fft.ifft2(x, axes=(-2, -1))


def _spectral_grad_p(
    p_yx,
    *,
    KX,
    KY,
    kappa,
    dx: float,
    dy: float,
    xp,
):
    """
    k-Wave-style staggered pressure gradient.

    Validated setting:
        multiplier = i*k*kappa*exp(+i*k*dx/2)
    """
    mx = 1j * KX * kappa * xp.exp(1j * KX * float(dx) / 2.0)
    my = 1j * KY * kappa * xp.exp(1j * KY * float(dy) / 2.0)

    P = _fft2(p_yx, xp)

    gx = _ifft2(P * mx, xp).real.astype(xp.float32)
    gy = _ifft2(P * my, xp).real.astype(xp.float32)

    return gx, gy


def _spectral_div_v(
    vx_yx,
    vy_yx,
    *,
    KX,
    KY,
    kappa,
    dx: float,
    dy: float,
    xp,
):
    """
    k-Wave-style staggered velocity divergence.

    Validated setting:
        multiplier = i*k*kappa*exp(-i*k*dx/2)
    """
    mx = 1j * KX * kappa * xp.exp(-1j * KX * float(dx) / 2.0)
    my = 1j * KY * kappa * xp.exp(-1j * KY * float(dy) / 2.0)

    VX = _fft2(vx_yx, xp)
    VY = _fft2(vy_yx, xp)

    div = _ifft2(VX * mx + VY * my, xp).real.astype(xp.float32)

    return div


def _frac_laplacian(field_yx, *, K, power: float, xp):
    """
    Apply (-Delta)^power using |k|^(2*power).

    For k = 0:
    - power == 0: multiplier is 1.
    - power != 0: multiplier is 0 to avoid singular mean component.
    """
    f = field_yx.astype(xp.float32)

    if abs(power) < 1e-15:
        return f

    multiplier = xp.zeros_like(K, dtype=xp.float32)
    mask = K > 0

    multiplier[mask] = K[mask] ** (2.0 * float(power))

    F = _fft2(f, xp)
    out = _ifft2(F * multiplier, xp).real.astype(xp.float32)

    return out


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
        One-step diagnostic inversion of:

            p = c^2 * (rho - L(rho, v))

        using:

            rho ≈ p / c^2 + L(p / c^2, v)

        In tests this was slightly better but not dramatically different.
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

    rho_out = xp.empty_like(rho_base, dtype=xp.float32)

    for n in range(op.nt):
        div_v0 = _spectral_div_v(
            vx0[n],
            vy0[n],
            KX=KX,
            KY=KY,
            kappa=kappa,
            dx=op.dx,
            dy=op.dy,
            xp=xp,
        )

        L1_div_v0 = _frac_laplacian(
            rho0 * div_v0,
            K=K,
            power=L1_power,
            xp=xp,
        )

        L2_rho_base = _frac_laplacian(
            rho_base[n],
            K=K,
            power=L2_power,
            xp=xp,
        )

        L_base = -tau * L1_div_v0 + eta * L2_rho_base
        rho_out[n] = rho_base[n] + L_base

    return rho_out.astype(xp.float32)
