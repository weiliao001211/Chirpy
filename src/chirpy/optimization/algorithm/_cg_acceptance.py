"""Infrequent half-step retries, with objectives evaluated on one encoding."""
from __future__ import annotations

import numpy as np


def prepare_gradient(fun, gradient, models, *, kind):
    """Keep the next deterministic gradient and its live Born cache in RAM.

    No PDE cache is copied or serialized. The driver must retain these caches
    until the next call. A resume simply recomputes its initial gradient.
    """
    op, ge = getattr(fun, "_op", None), getattr(fun, "_ge", None)
    if bool(getattr(op, "use_encoding", False)):
        raise ValueError("Cross-call gradient reuse requires a fixed deterministic objective.")
    return dict(
        fun=fun, kind=kind, gradient=np.array(gradient, copy=True),
        models=tuple(np.array(m, copy=True) for m in models),
        medium=tuple(None if getattr(op, name, None) is None else
                     np.array(getattr(op, name), copy=True) for name in ("model_c", "model_a")),
        indices=None if getattr(fun, "indices", None) is None else np.array(fun.indices, copy=True),
        misfit=float(fun.last_misfit),
        residual=getattr(ge, "_last_residuals_for_born", None),
        op_cache=getattr(op, "_cache", None),
    )


def take_prepared_gradient(prepared, fun, models, *, kind):
    """Return a reusable gradient only while its model/data/Born cache match."""
    if prepared is None or prepared["fun"] is not fun or prepared["kind"] != kind:
        return None
    if len(models) != len(prepared["models"]) or any(
        not np.array_equal(m, old) for m, old in zip(models, prepared["models"])
    ):
        return None
    op, ge = getattr(fun, "_op", None), getattr(fun, "_ge", None)
    if bool(getattr(op, "use_encoding", False)):
        return None
    for name, old in zip(("model_c", "model_a"), prepared["medium"]):
        current = getattr(op, name, None)
        if (current is None) != (old is None) or (old is not None and not np.array_equal(current, old)):
            return None
    indices = getattr(fun, "indices", None)
    if (indices is None) != (prepared["indices"] is None):
        return None
    if indices is not None and not np.array_equal(indices, prepared["indices"]):
        return None
    if (getattr(ge, "_last_residuals_for_born", None) is not prepared["residual"]
            or getattr(op, "_cache", None) is not prepared["op_cache"]
            or float(fun.last_misfit) != prepared["misfit"]):
        return None
    return prepared["gradient"]


def set_cached_misfit(fun, value):
    """Support both NonlinearLS's property and the FD adapter's attribute."""
    if hasattr(fun, "_last_misfit"):
        fun._last_misfit = float(value)
    else:
        fun.last_misfit = float(value)


def trial_value(fun, model, *, kind):
    """Evaluate only the objective, keeping the current gradient's encodings.

    Do not record full wavefields for a value-only forward. Never draw a fresh
    encoding for an acceptance decision. Non-encoding FD objectives use their
    regular public value interface.
    """
    op = getattr(fun, "_op", None)
    ge = getattr(fun, "_ge", None)
    encoded = bool(getattr(op, "use_encoding", False))
    record_wf = getattr(op, "record_full_wf", None)
    try:
        if record_wf is not None:
            op.record_full_wf = False
        if encoded:
            encodings = ge.get_last_encodings() if hasattr(ge, "get_last_encodings") else None
            reuse = getattr(fun, "_value_reuse_last", None)
            if not encodings or not callable(reuse):
                raise RuntimeError("CG acceptance requires value evaluation with the current encodings.")
            value = float(reuse(model, encodings, kind=kind))
            set_cached_misfit(fun, value)
            return value
        return float(fun.value(model, kind=kind))
    finally:
        if record_wf is not None:
            op.record_full_wf = record_wf


def accept_step(step, before, evaluate, *, max_backtracks=2, verbose=False,
                armijo_slope=None, c1=1e-4, shrink=.5):
    """Try the original step and up to max_backtracks halvings, then reject.

    evaluate(step) applies a trial model and returns its objective. A rejected
    step is returned as zero; the caller restores its model and optimizer state.
    NaN/Inf are failures. With armijo_slope, use sufficient decrease; otherwise
    retain the non-increase check used by explicit Born/fixed steps.
    """
    if not np.isfinite(before):
        raise FloatingPointError("CG acceptance requires a finite pre-update objective.")
    step = np.array(step, dtype=np.float64, copy=True)
    if max_backtracks < 0 or not 0 < shrink < 1:
        raise ValueError('Backtracking requires non-negative retries and 0 < shrink < 1.')
    if not np.any(step):
        return step, float(before), 0, True
    for retries in range(max_backtracks + 1):
        after = float(evaluate(step))
        limit = before if armijo_slope is None else before + c1 * float(np.sum(step * armijo_slope))
        if np.isfinite(after) and after <= limit:
            return step, after, retries, True
        if verbose:
            print(f"    acceptance: Phi_trial={after:.6e} > Phi0={before:.6e} or nonfinite")
        if retries < max_backtracks:
            step *= shrink
            if verbose:
                print(f"    acceptance: halve step ({retries + 1}/{max_backtracks})")
    if verbose:
        print("    acceptance: reject update; restore previous model")
    return np.zeros_like(step), float(before), max_backtracks, False
