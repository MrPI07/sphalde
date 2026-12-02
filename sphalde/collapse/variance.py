"""
sphalde/collapse/variance.py
----------------------------
Linear variance of the density field smoothed with a spherical top-hat.

    sigma_L^2(R, z) = int_0^inf dk/(2 pi^2) k^2 P_L(k, z) W^2(kR)
    W(x)            = 3 (sin x - x cos x) / x^3

Numerical details:
  - W(x) uses its Taylor expansion 1 - x^2/10 for |x| < 1e-5 to avoid
    catastrophic cancellation;
  - the k integral uses the trapezoidal rule on the supplied k grid;
  - the variance is evaluated for a whole array of radii at once, so
    P_L(k, z) is computed once per redshift and reused for every R.

The module is model-agnostic: it only needs P_L(k, z) already evaluated
on k_arr, whether it comes from CLASS (class_pk), from the symbolic fit
(symbolic_pklin) or from the rescaling of Eq. (PL_rescaling).

Units: k in h/Mpc, R in Mpc/h, P(k) in (Mpc/h)^3.
"""
import numpy as np

# numpy >= 2.0 renamed trapz -> trapezoid
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

X_SMALL = 1.0e-5   # below this |x| the Taylor expansion of W is used


def W_tophat(x):
    """
    Fourier transform of the spherical top-hat window, W(x), x = kR.

    Parameters
    ----------
    x : float or array_like

    Returns
    -------
    np.ndarray with the same shape as x.
    """
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < X_SMALL

    # closed form; x_safe avoids division by zero where the series is used
    x_safe = np.where(small, 1.0, x)
    W_full = 3.0 * (np.sin(x_safe) - x_safe * np.cos(x_safe)) / x_safe**3

    # Taylor series for small x
    W_series = 1.0 - x**2 / 10.0

    return np.where(small, W_series, W_full)


def sigma2_L_batch(R_arr, Pk_z, k_arr):
    """
    Linear variance sigma_L^2(R, z) for an array of radii.

    Parameters
    ----------
    R_arr : float or array_like
        Smoothing radii [Mpc/h].
    Pk_z : array_like
        Linear power spectrum P_L(k, z) evaluated on k_arr [(Mpc/h)^3].
    k_arr : array_like
        Wavenumber grid [h/Mpc]. It must cover the scales that
        contribute to the integral for the radii of interest.

    Returns
    -------
    np.ndarray of shape (len(R_arr),).
    """
    R_arr = np.atleast_1d(np.asarray(R_arr, dtype=float))
    k_arr = np.asarray(k_arr, dtype=float)
    Pk_z = np.asarray(Pk_z, dtype=float)

    x = np.outer(R_arr, k_arr)                                     # (n_R, n_k)
    W = W_tophat(x)                                                 # (n_R, n_k)
    integrand = (k_arr**2 * Pk_z)[None, :] * W**2 / (2.0 * np.pi**2)
    return _trapezoid(integrand, k_arr, axis=1)                     # (n_R,)


def sigma_L(R, Pk_z, k_arr):
    """
    Convenience wrapper: rms fluctuation sigma_L(R, z) = sqrt(sigma_L^2).
    Accepts a scalar or an array of radii; returns a float for a scalar R.
    """
    s = np.sqrt(sigma2_L_batch(R, Pk_z, k_arr))
    return float(s[0]) if np.isscalar(R) else s


__all__ = ["W_tophat", "sigma2_L_batch", "sigma_L", "X_SMALL"]
