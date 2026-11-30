"""Common bounds, projected directions and stable PR-FR coefficients."""
from __future__ import annotations

import numpy as np


# Shared by the paper TD and FD drivers (both use CG_Time/CG_Time_Joint).
VEL_MIN, VEL_MAX = 1300.0, 1700.0
ALPHA_MIN, ALPHA_MAX = 0.0, 10.0
ALPHA_ZERO_EPS = 1e-8


def pr_fr_beta(gradient, previous):
    """PR+ with FR upper bound, invariant to a common gradient-unit scale.

    Normalize both vectors by one common factor instead of adding an absolute
    machine epsilon to their squared norm, which can suppress small-unit blocks.
    """
    g = np.asarray(gradient, dtype=np.float64)
    old = np.asarray(previous, dtype=np.float64)
    scale = max(float(np.max(np.abs(g))), float(np.max(np.abs(old))))
    if not np.isfinite(scale) or scale == 0.0:
        return 0.0
    g, old = g / scale, old / scale
    denom = float(np.vdot(old, old).real)
    if denom <= np.finfo(np.float64).tiny:
        return 0.0
    pr = float(np.vdot(g, g - old).real) / denom
    fr = float(np.vdot(g, g).real) / denom
    beta = max(0.0, min(pr, fr))
    return beta if np.isfinite(beta) else 0.0


def direction_gradient(fun, gradient, *, kind, active=None):
    """Optional search-gradient preconditioning, separate from the LS derivative.

    The Born numerator and descent checks must keep using the true gradient.
    Frequency objectives may supply a per-frequency ringing-removal hook.
    """
    hook = getattr(fun, "gradient_preconditioner", None)
    if not callable(hook):
        return gradient
    result = np.asarray(hook(gradient, kind=kind, active_mask=active))
    if np.iscomplexobj(result) or result.shape != gradient.shape or not np.isfinite(result).all():
        raise ValueError("Gradient preconditioner must return a finite real array of the same shape.")
    result = np.array(result, dtype=np.float64, copy=True)
    if active is not None:
        result[active] = 0.0
    return result


def alpha_bounds(allow_negative_alpha=False):
    """Default bounded attenuation or the legacy signed/unconstrained variable."""
    return (-np.inf, np.inf) if allow_negative_alpha else (ALPHA_MIN, ALPHA_MAX)


def clip_model_inplace(model, *, kind, allow_negative_alpha=False):
    """Clip physical values and snap attenuation dust; leave legacy alpha untouched."""
    if kind == "c":
        np.clip(model, VEL_MIN, VEL_MAX, out=model)
    elif kind == "alpha":
        if not allow_negative_alpha:
            np.clip(model, ALPHA_MIN, ALPHA_MAX, out=model)
            model[np.abs(model) < ALPHA_ZERO_EPS] = 0.0
    else:
        raise ValueError("kind must be 'c' or 'alpha'")


def project_box_gradient(model, gradient, lower, upper):
    """Return the projected gradient and the boundary-active component mask.

    A positive gradient at the lower bound gives an outward negative-gradient
    direction; a negative gradient at the upper bound gives an outward one.
    Zero-gradient boundary entries are also active so old CG history cannot
    move these stationary coordinates. Interior and inward gradients are kept.
    The supplied gradient is never changed in place.
    """
    model = np.asarray(model)
    g = np.array(gradient, dtype=np.float64, copy=True)
    active = ((model <= lower) & (g >= 0.0)) | ((model >= upper) & (g <= 0.0))
    g[active] = 0.0
    return g, active


def project_box_direction(model, direction, lower, upper, *, active=None):
    """Remove active coordinates and boundary-outward CG history components.

    Applying this after the CG recurrence keeps the Born perturbation in the
    same feasible direction that will actually be used for the model update.
    Clipping the finite trial model is still required for newly crossed bounds.
    """
    model = np.asarray(model)
    d = np.array(direction, dtype=np.float64, copy=True)
    blocked = ((model <= lower) & (d < 0.0)) | ((model >= upper) & (d > 0.0))
    if active is not None:
        blocked |= np.asarray(active, dtype=bool)
    d[blocked] = 0.0
    return d
