"""
sphalde/collapse/esscher.py
---------------------------
Normalization of the saddle-point density PDF.

Two prescriptions impose int P = <rho> = 1 on the raw PDF P~_R:

* "rescale" (default; Uhlemann et al. 2016, pyLDT-cosmo):
      P_R(rho) = P~_R(rho s) s / N,   N = int P~,  s = int rho P~ / N
  (solve_scale_tab, P_rescaled_tab)

* "esscher": exponential tilt

    P~_R(rho)   = sqrt[(Psi'' + Psi'/rho) / (2 pi s2)] exp(-Psi / s2)
    P_R(rho)    = exp(-c rho) P~_R(rho) / Z(c)
    Z(c)        = int d rho exp(-c rho) P~_R(rho)
    F(c)        = <rho>_c - 1 = 0          -> c_*
    F'(c)       = -Var_c(rho) < 0          -> unique root

Integrals use the trapezoidal rule on the tabulated rho grid; the tilt is
found with Brent's method (tolerances 1e-12).

`table` is the dict returned by pdf_ldt_analytic.compute_Psi_analytic
(keys "rho", "Psi", "sqrt_arg"); s2 is the width parameter, equal to
sigma_L^2(R, z) unless it is calibrated externally (calibrate_s2_tab).
"""
import numpy as np
from scipy.optimize import brentq

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def P_tilde_tab(table, s2):
    """Raw saddle-point PDF P~_R(rho) on table['rho']."""
    prefactor   = np.sqrt(table["sqrt_arg"] / (2.0 * np.pi * s2))
    exponential = np.exp(-table["Psi"] / s2)
    return prefactor * exponential


def _weights(c, table, s2):
    rho = table["rho"]
    return rho, np.exp(-c * rho) * P_tilde_tab(table, s2)


def F_tab(c, table, s2):
    """F(c) = <rho>_c - 1."""
    rho, w = _weights(c, table, s2)
    return _trapezoid(rho * w, rho) / _trapezoid(w, rho) - 1.0


def F_prime_tab(c, table, s2):
    """F'(c) = -Var_c(rho)."""
    rho, w = _weights(c, table, s2)
    Z = _trapezoid(w, rho)
    m1 = _trapezoid(rho * w, rho) / Z
    m2 = _trapezoid(rho**2 * w, rho) / Z
    return -(m2 - m1**2)


def find_bracket_c(table, s2, lo0=-1.0, hi0=1.0, factor=2.0, max_iter=60):
    """Widen [lo, hi] until F changes sign (F is monotonic)."""
    lo, hi = lo0, hi0
    for _ in range(max_iter):
        if F_tab(lo, table, s2) * F_tab(hi, table, s2) < 0:
            return lo, hi
        lo *= factor
        hi *= factor
    raise RuntimeError("No bracket found for the tilt parameter c")


def solve_c_tab(table, s2, c_bracket=None):
    """Tilt parameter c_* with <rho>_c = 1 (Brent, tol 1e-12)."""
    lo, hi = c_bracket if c_bracket is not None else find_bracket_c(table, s2)
    return brentq(lambda c: F_tab(c, table, s2), lo, hi, xtol=1e-12, rtol=1e-12)


def P_final_tab(table, c, s2):
    """Tilted PDF P_R(rho), normalised and with <rho> = 1."""
    rho, w = _weights(c, table, s2)
    return w / _trapezoid(w, rho)


def var_ln_rho_tab(table, c, s2):
    """Var(ln rho) of the tilted PDF."""
    rho = table["rho"]
    P = P_final_tab(table, c, s2)
    m1 = _trapezoid(np.log(rho) * P, rho)
    m2 = _trapezoid(np.log(rho)**2 * P, rho)
    return m2 - m1**2


def calibrate_s2_tab(table, var_target, s2_bracket=(1e-4, 5.0)):
    """
    Optional external calibration: s2 such that the tilted PDF reproduces
    a measured Var(ln rho). Returns (s2_*, c_*).
    """
    def G(s2):
        return var_ln_rho_tab(table, solve_c_tab(table, s2), s2) - var_target
    lo, hi = s2_bracket
    if G(lo) * G(hi) > 0:
        raise RuntimeError(f"No sign change of G in s2_bracket {s2_bracket}")
    s2_star = brentq(G, lo, hi, xtol=1e-10, rtol=1e-10)
    return s2_star, solve_c_tab(table, s2_star)


def moments_check(rho, P):
    """(int P drho, <rho>) on a tabulated PDF."""
    return _trapezoid(P, rho), _trapezoid(rho * P, rho)


__all__ = ["P_tilde_tab", "F_tab", "F_prime_tab", "find_bracket_c",
           "solve_c_tab", "P_final_tab", "var_ln_rho_tab",
           "calibrate_s2_tab", "moments_check"]


# ------------------------------------------------------------------
# Rescaling normalization (Uhlemann et al. 2016; pyLDT-cosmo)
# ------------------------------------------------------------------
def solve_scale_tab(table, s2):
    """Scale s = <rho>/N of the raw PDF; s = 1 when P~ already has <rho> = 1."""
    rho = table["rho"]
    Pt = P_tilde_tab(table, s2)
    N = _trapezoid(Pt, rho)
    M = _trapezoid(rho * Pt, rho)
    return M / N, N


def P_rescaled_tab(table, s2, scale=None, N=None):
    """
    P_R(rho) = P~_R(rho * s) * s / N  on table['rho'].

    P~ is interpolated in (ln rho, ln P~); outside the tabulated range it is
    set to zero. Then int P = 1 and <rho> = 1 up to the tail beyond the grid.
    """
    rho = table["rho"]
    Pt = P_tilde_tab(table, s2)
    if scale is None or N is None:
        scale, N = solve_scale_tab(table, s2)
    lnP = np.log(np.clip(Pt, 1e-300, None))
    x = np.log(rho * scale)
    P = np.exp(np.interp(x, np.log(rho), lnP, left=-np.inf, right=-np.inf))
    return P * scale / N
