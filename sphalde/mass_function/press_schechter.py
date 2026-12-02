"""
mass_function/press_schechter.py
---------------------------------
Halo mass function (Press-Schechter) and halo number counts.

    sigma(M, z) = sigma_0(M) D(z),      D(0) = 1
    nu          = delta_c(z) / sigma(M, z)
    dn/dM       = (rho_m0 / M^2) f(nu) |d ln sigma / d ln M|
    f_PS(nu)    = sqrt(2/pi) nu exp(-nu^2/2)

    dV/dz dOmega = D_H r^2(z) / E(z),   r(z) = D_H int_0^z dz'/E(z')

    N^bin(z)         = 4 pi dV/dz dOmega int_{M_lo}^{M_hi} (dn/dM) dM
    N(z, M > M_inf)  = int_0^z dz' N^bin(z'; M_inf, M_max)

Units: masses in h^-1 M_sun, lengths in h^-1 Mpc, number densities in
(h^-1 Mpc)^-3. In these units D_H = c/H0 = 2997.92458 h^-1 Mpc and
rho_m0 = 2.77536627e11 Omega_m (h^-1 M_sun)(h^-1 Mpc)^-3, independent of h.
N^bin and N are full-sky counts (the 4 pi is included).

sigma_0(M) can be computed in two ways (see make_sigma):
  - "fit": Viana & Liddle (1996) fitting formula with the Sugiyama (1995)
           shape parameter (the original method of the C++ code);
  - "pk" : directly from a linear power spectrum P(k, z=0), with the same
           top-hat variance used by the LDT module (collapse/variance.py).

Corrections with respect to the previous version
------------------------------------------------
  1. |d ln sigma/d ln M| had an extra factor 1/3 on the gamma term; it is now
     the exact derivative of sigma_0(M).
  2. gamma(M) uses log10 (Viana & Liddle 1996); the natural log gave
     sigma_0(M) errors of up to ~26% at 1e16 h^-1 M_sun.
  3. rho_m0 is computed from the model's Omega_m (before: a fixed constant
     equal to rho_m0 for Omega_m = 0.3074).
  4. dV/dz dOmega had an extra factor 1/a, and mixed Mpc with h^-1 Mpc.
"""
import warnings
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.interpolate import interp1d, CubicSpline

# ------------------------------------------------------------------ #
#  CONSTANTS                                                          #
# ------------------------------------------------------------------ #
RHO_CRIT_H2 = 2.77536627e11   # rho_crit0 / h^2   [M_sun Mpc^-3]
D_HUBBLE_H  = 2997.92458      # c / H0            [h^-1 Mpc]
SIGMA8_DEF  = 0.8083          # Planck 2018 (value used by the C++ code)


def rho_m0(Om_m: float) -> float:
    """Present mean matter density [(h^-1 M_sun) (h^-1 Mpc)^-3]."""
    return RHO_CRIT_H2 * Om_m


def lagrangian_radius(M, Om_m: float):
    """R(M) = (3M / 4 pi rho_m0)^(1/3)   [h^-1 Mpc]."""
    return (3.0 * np.asarray(M, dtype=float) / (4.0 * np.pi * rho_m0(Om_m)))**(1.0/3.0)


# ------------------------------------------------------------------ #
#  sigma_0(M): FITTING FORMULA                                        #
# ------------------------------------------------------------------ #

class SigmaFit:
    """
    Viana & Liddle (1996):
        sigma_0(M) = sigma8 (M/M8)^(-gamma(M)/3)
        gamma(M)   = (0.3 Gamma + 0.2) [2.92 + log10(M/M8)/3]
        Gamma      = Omega_m h exp(-Omega_b - Omega_b/Omega_m)
        M8         = (4 pi/3) 8^3 rho_m0 ~ 5.95e14 Omega_m h^-1 M_sun
    """
    method = "fit"

    def __init__(self, Om_m: float, Om_b: float, h: float,
                 sigma8: float = SIGMA8_DEF):
        self.Om_m, self.Om_b, self.h, self.sigma8 = Om_m, Om_b, h, sigma8
        self.M8    = 6.0e14 * Om_m
        self.Gamma = Om_m * h * np.exp(-Om_b - Om_b / Om_m)
        self._A    = 0.3 * self.Gamma + 0.2

    def gamma(self, M):
        return self._A * (2.92 + np.log10(np.asarray(M, dtype=float) / self.M8) / 3.0)

    def sigma0(self, M):
        M = np.asarray(M, dtype=float)
        return self.sigma8 * (M / self.M8)**(-self.gamma(M) / 3.0)

    def dlnsigma_dlnM(self, M):
        """d ln sigma_0 / d ln M = -(1/3)[gamma + A log10(M/M8)/3]  (< 0)."""
        M = np.asarray(M, dtype=float)
        return -(self.gamma(M) + self._A * np.log10(M / self.M8) / 3.0) / 3.0


# ------------------------------------------------------------------ #
#  sigma_0(M): FROM A LINEAR POWER SPECTRUM                           #
# ------------------------------------------------------------------ #

class SigmaPk:
    """
    sigma_0(M) from P_L(k, z=0) with a top-hat window. The spectrum is
    rescaled so that sigma(8 h^-1 Mpc) = sigma8; only its shape matters.
    ln sigma vs ln M is tabulated and splined, so d ln sigma/d ln M comes
    from the spline derivative.
    """
    method = "pk"

    def __init__(self, k, Pk, Om_m: float, sigma8: float = SIGMA8_DEF,
                 M_min: float = 1e6, M_max: float = 1e18, n_M: int = 400):
        from sphalde.collapse.variance import sigma2_L_batch
        k  = np.asarray(k, dtype=float)
        Pk = np.asarray(Pk, dtype=float)
        s8_in = np.sqrt(sigma2_L_batch(8.0, Pk, k)[0])
        self.Pk_norm = Pk * (sigma8 / s8_in)**2
        self.k, self.Om_m, self.sigma8 = k, Om_m, sigma8

        lnM = np.linspace(np.log(M_min), np.log(M_max), n_M)
        R   = lagrangian_radius(np.exp(lnM), Om_m)
        lns = 0.5 * np.log(sigma2_L_batch(R, self.Pk_norm, k))
        self._spl = CubicSpline(lnM, lns)
        self.M_range = (M_min, M_max)

    def sigma0(self, M):
        return np.exp(self._spl(np.log(np.asarray(M, dtype=float))))

    def dlnsigma_dlnM(self, M):
        return self._spl(np.log(np.asarray(M, dtype=float)), 1)


def make_sigma(method: str, Om_m: float, Om_b: float, h: float,
               sigma8: float = SIGMA8_DEF, n_s: float = 0.9665,
               k=None, Pk=None):
    """
    Factory for sigma_0(M).
        method = "fit" -> SigmaFit
        method = "pk"  -> SigmaPk; uses (k, Pk) if given, otherwise the
                          symbolic emulator of Bartlett et al. (2023).
    """
    if method == "fit":
        return SigmaFit(Om_m, Om_b, h, sigma8)
    if method == "pk":
        if k is None or Pk is None:
            from sphalde.collapse.symbolic_pklin import plin_emulated
            k  = np.logspace(-4, 2, 4000)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Pk = plin_emulated(k, sigma8=sigma8, Om=Om_m, Ob=Om_b,
                                   h=h, ns=n_s)
        return SigmaPk(k, Pk, Om_m, sigma8)
    raise ValueError(f"sigma method '{method}' not recognised (use 'fit' or 'pk')")


# ------------------------------------------------------------------ #
#  MULTIPLICITY FUNCTION AND dn/dM                                    #
# ------------------------------------------------------------------ #

def f_PS(nu):
    """Press-Schechter multiplicity function."""
    nu = np.asarray(nu, dtype=float)
    return np.sqrt(2.0 / np.pi) * nu * np.exp(-0.5 * nu**2)


def dndM_generic(M, dc, D, sigma, f_nu, Om_m):
    """dn/dM = (rho_m0/M^2) f(nu) |d ln sigma/d ln M|."""
    M   = np.asarray(M, dtype=float)
    sig = sigma.sigma0(M) * D
    nu  = dc / sig
    return rho_m0(Om_m) / M**2 * f_nu(nu) * np.abs(sigma.dlnsigma_dlnM(M))


def dndM_PS(M, dc, D, Om_m, Om_b, h=0.6766, sigma8=SIGMA8_DEF, sigma=None):
    """
    Press-Schechter dn/dM [(h^-1 Mpc)^-3 (h^-1 M_sun)^-1].
    If `sigma` is not given, the Viana & Liddle fit is used.
    """
    if sigma is None:
        sigma = SigmaFit(Om_m, Om_b, h, sigma8)
    return dndM_generic(M, dc, D, sigma, f_PS, Om_m)


# ------------------------------------------------------------------ #
#  PRESS-SCHECHTER CLASS                                              #
# ------------------------------------------------------------------ #

class PressSchechter:
    """
    Press-Schechter mass function and halo number counts.

    Parameters
    ----------
    cosmo  : FlatFLRW
    z_arr, dc_arr, D_arr : arrays from SphericalCollapseSolver.compute_all
        (delta_c(z) and D(z) with D(0)=1); interpolated with cubic splines.
    sigma  : SigmaFit | SigmaPk | None. If None it is built with
        make_sigma(sigma_method, ...) and the given sigma8.
    sigma8 : float, sigma8 of this model (see the normalisation options
        in run.py).
    sigma_method : "fit" | "pk"
    n_s    : spectral index (only for sigma_method="pk" without a P(k))
    """

    multiplicity = staticmethod(f_PS)
    name = "PS"

    def __init__(self, cosmo, z_arr, dc_arr, D_arr, sigma=None,
                 sigma8: float = SIGMA8_DEF, sigma_method: str = "fit",
                 n_s: float = 0.9665, z_max_volume: float = None):
        self.cosmo = cosmo
        self.Om_m  = cosmo.de_model.Om_m
        self.Om_b  = cosmo.de_model.Om_b
        self.h     = cosmo.H0 / 100.0
        self.sigma = sigma if sigma is not None else make_sigma(
            sigma_method, self.Om_m, self.Om_b, self.h, sigma8, n_s)

        z_arr  = np.asarray(z_arr, dtype=float)
        order  = np.argsort(z_arr)
        z_s, dc_s, D_s = z_arr[order], np.asarray(dc_arr)[order], np.asarray(D_arr)[order]
        kind = 'cubic' if len(z_s) >= 4 else 'linear'
        self._dc_interp = interp1d(z_s, dc_s, kind=kind, bounds_error=False,
                                   fill_value=(dc_s[0], dc_s[-1]))
        self._D_interp  = interp1d(z_s, D_s, kind=kind, bounds_error=False,
                                   fill_value=(D_s[0], D_s[-1]))
        self.z_max = float(z_s[-1])

        # r(z) in h^-1 Mpc: one cumulative integral, then a spline
        zmax_v = z_max_volume or max(self.z_max, 1.0) * 1.05
        zg  = np.linspace(0.0, zmax_v, 4001)
        invE = 1.0 / np.array([cosmo.E(z) for z in zg])
        self._r_spline = CubicSpline(zg, D_HUBBLE_H * cumulative_trapezoid(invE, zg, initial=0.0))
        self._zmax_v = zmax_v

    # ---------------------------------------------------------------- #
    def delta_c(self, z):
        return float(self._dc_interp(z))

    def D(self, z):
        return float(self._D_interp(z))

    def dndM(self, M, dc, D):
        """dn/dM at (M, z) given delta_c(z) and D(z)."""
        return dndM_generic(M, dc, D, self.sigma, self.multiplicity, self.Om_m)

    def dndM_z(self, M, z):
        """dn/dM at redshift z (uses the interpolated delta_c and D)."""
        return self.dndM(M, self.delta_c(z), self.D(z))

    # ---------------------------------------------------------------- #
    def comoving_distance(self, z):
        """r(z) [h^-1 Mpc]."""
        if z > self._zmax_v:
            val, _ = quad(lambda zp: 1.0 / self.cosmo.E(zp), 0.0, z, limit=200)
            return D_HUBBLE_H * val
        return float(self._r_spline(z))

    def comoving_volume_element(self, z: float) -> float:
        """dV/dz dOmega = D_H r^2(z) / E(z)   [(h^-1 Mpc)^3 sr^-1]."""
        if z <= 0.0:
            return 0.0
        return D_HUBBLE_H * self.comoving_distance(z)**2 / self.cosmo.E(z)

    # ---------------------------------------------------------------- #
    def _integrate_mass(self, dc, D, M_lo, M_hi):
        """int_{M_lo}^{M_hi} (dn/dM) dM, integrated in ln M."""
        def integrand(u):
            M = np.exp(u)
            return M * self.dndM(M, dc, D)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            val, _ = quad(integrand, np.log(M_lo), np.log(M_hi),
                          limit=200, epsabs=0.0, epsrel=1e-6)
        return val

    def n_of_M(self, z, M_lo, M_hi):
        """Comoving number density of halos in [M_lo, M_hi] at z [(h^-1 Mpc)^-3]."""
        return self._integrate_mass(self.delta_c(z), self.D(z), float(M_lo), float(M_hi))

    def N_bin(self, z: float, mass_bins) -> list:
        """
        N^bin(z) = dN/dz = 4 pi dV/dz dOmega int (dn/dM) dM  for each bin.
        Full-sky number of halos per unit redshift.
        """
        if z <= 0.0:
            return [0.0] * len(mass_bins)
        dc, D = self.delta_c(z), self.D(z)
        dV = self.comoving_volume_element(z)
        return [4.0 * np.pi * dV * self._integrate_mass(dc, D, float(lo), float(hi))
                for lo, hi in mass_bins]

    def N_total(self, z_max: float, M_inf: float, M_max: float = 1e16) -> float:
        """
        N(z_max, M > M_inf) = int_0^z_max dz N^bin(z; M_inf, M_max),
        evaluated with adaptive quadrature (exact reference; for many
        redshifts use N_cumulative).
        """
        if z_max <= 0.0:
            return 0.0
        f = lambda z: self.N_bin(z, [(M_inf, M_max)])[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            val, _ = quad(f, 0.0, z_max, limit=200, epsabs=0.0, epsrel=1e-5)
        return val

    def N_cumulative(self, z_out, M_mins, M_max: float = 1e16, n_z: int = 600):
        """
        N(z, M > M_inf) on an array of redshifts and several M_inf, from a
        single cumulative integral of N^bin on a fine grid (much faster
        than calling N_total for each z). Returns shape (len(z_out), len(M_mins)).
        """
        z_out = np.atleast_1d(np.asarray(z_out, dtype=float))
        zg = np.linspace(0.0, float(z_out.max()), n_z)
        out = np.zeros((len(z_out), len(M_mins)))
        for j, M_inf in enumerate(M_mins):
            dNdz = np.array([self.N_bin(z, [(M_inf, M_max)])[0] for z in zg])
            Ncum = cumulative_trapezoid(dNdz, zg, initial=0.0)
            out[:, j] = np.interp(z_out, zg, Ncum)
        return out

    def N_total_array(self, z_array, M_mins, M_max: float = 1e16):
        """Alias of N_cumulative (kept for compatibility)."""
        return self.N_cumulative(z_array, M_mins, M_max)
