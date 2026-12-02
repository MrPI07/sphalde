"""
sphalde/collapse/class_pk.py
----------------------------
Linear matter power spectrum of the reference LambdaCDM cosmology from the
Boltzmann code CLASS (Python wrapper classy, optional dependency).

SPHALDE uses CLASS only for P_L(k, z_i) of the reference cosmology; the
spectrum of each model is then obtained by rescaling with its own growth
factor (power_spectrum.LinearPowerSpectrum, Eq. PL_rescaling of the paper).
"""
import numpy as np

try:
    from classy import Class
except ImportError:
    Class = None   # the module imports without classy; it fails only if CLASS is used


def class_params(H0, Om_m, Om_b, n_s, sigma8, z_max_pk, N_ur=3.046, k_max=20.0):
    """
    CLASS input parameters for a flat LambdaCDM reference cosmology with
    massless neutrinos, normalized to sigma8 at z = 0.

    H0 in km/s/Mpc; k_max in h/Mpc; z_max_pk is the highest redshift at
    which P(k) will be requested (the initial redshift z_i).
    """
    return {
        "H0": H0,
        "Omega_b": Om_b,
        "Omega_cdm": Om_m - Om_b,
        "n_s": n_s,
        "sigma8": sigma8,
        "N_ur": N_ur,
        "N_ncdm": 0,
        "output": "mPk",
        "P_k_max_h/Mpc": k_max,
        "z_max_pk": z_max_pk,
    }


def init_class(params, verbose=True):
    """
    Run CLASS with the given parameters and return the computed instance.

    Call cosmo.struct_cleanup() when it is no longer needed, to free the
    memory held by CLASS, in particular when several instances are created
    in the same process.
    """
    if Class is None:
        raise ImportError("classy (CLASS) is not installed in this environment.")

    cosmo = Class()
    cosmo.set(params)
    cosmo.compute()

    if verbose:
        Omega_m = cosmo.Omega_b() + cosmo.Omega0_cdm()
        print(f"CLASS: h = {cosmo.h():.4f}, sigma8 = {cosmo.sigma8():.5f}, "
              f"Omega_m = {Omega_m:.4f}, Omega_Lambda = {cosmo.Omega_Lambda():.4f}, "
              f"Omega_r = {cosmo.Omega_r():.3e}")
    return cosmo


def get_pk_lcdm(cosmo, k_arr, z, h_val):
    """
    P(k, z) from CLASS in (Mpc/h)^3, for k_arr in h/Mpc.

    Uses the vectorized cosmo.get_pk_array when the installed classy provides
    it, and otherwise falls back to one call of cosmo.pk() per wavenumber.
    """
    k_phys = np.asarray(k_arr, dtype=float) * h_val     # 1/Mpc, the units of CLASS

    if hasattr(cosmo, "get_pk_array"):
        z_arr = np.array([z], dtype=float)
        pk_flat = cosmo.get_pk_array(k_phys, z_arr, len(k_phys), len(z_arr), 0)
        Pk_z = np.asarray(pk_flat).reshape(len(z_arr), len(k_phys))[0] * h_val**3
    else:
        Pk_z = np.array([cosmo.pk(k, z) for k in k_phys]) * h_val**3
    return Pk_z


__all__ = ["class_params", "init_class", "get_pk_lcdm"]
