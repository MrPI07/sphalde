"""
sphalde/collapse/pdf_ldt_analytic.py
------------------------------------
Density PDF from Large Deviation Theory with analytic derivatives of the
rate function (paper, Sec. III.B and IV.E).

Instead of tabulating Psi(rho) and differentiating a spline of it twice,
which is unstable near collapse, the code
  1. splines S(R, z) = sigma_L^2(R, z) in (ln S, ln R)  -> S, S', S''
  2. interpolates tau(mu), mu = ln rho, monotonically    -> tau, tau', tau''
  3. combines both with the chain rule (Eqs. dPsi, d2Psi, dS of the paper)
     to obtain Psi, Psi' and Psi'' without differentiating Psi itself.

The calculation is split in two stages:
  prepare_epoch_setup  expensive, once per (model, z): backscaling of the
                       tau grid, tau(mu) and sigma_L^2(R);
  pdf_at_R             cheap, once per radius: Psi, its derivatives, the raw
                       PDF and its normalization.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from sphalde.collapse.esscher import (solve_c_tab, P_final_tab, moments_check,
                                      P_tilde_tab, solve_scale_tab, P_rescaled_tab)
from sphalde.collapse.variance import sigma2_L_batch


# ============================================================
# 1. Smooth sigma_L^2(R, z): S(R), S'(R), S''(R) from a log-log spline
# ============================================================
def build_sigma2L_loglog_spline(R_grid, sigma2_L_grid):
    """
    Cubic spline of ln sigma_L^2 versus ln R.

    R_grid must cover the Lagrangian radii R_L = R rho^(1/3) needed for the
    rho grid, with margin; for example
        R_grid = np.logspace(log10(R*rho_min**(1/3)) - 0.5, log10(R*rho_max**(1/3)) + 0.5, 400).
    Returns an object with methods S(R), S_prime(R) = dS/dR and S_second(R) = d^2S/dR^2.
    """
    lnR = np.log(R_grid)
    lnS = np.log(sigma2_L_grid)
    order = np.argsort(lnR)
    spl_lnS_lnR = CubicSpline(lnR[order], lnS[order])

    class Sigma2LSmooth:
        def _g_and_derivs(self, R):
            lnR_eval = np.log(R)
            g   = spl_lnS_lnR(lnR_eval)
            gp  = spl_lnS_lnR(lnR_eval, 1)   # dg/d(lnR)
            gpp = spl_lnS_lnR(lnR_eval, 2)   # d^2g/d(lnR)^2
            return np.exp(g), gp, gpp

        def S(self, R):
            S, _, _ = self._g_and_derivs(R)
            return S

        def S_prime(self, R):
            """dS/dR"""
            S, gp, _ = self._g_and_derivs(R)
            return S * gp / R

        def S_second(self, R):
            """d^2S/dR^2"""
            S, gp, gpp = self._g_and_derivs(R)
            return (S / R**2) * (gp**2 + gpp - gp)

    return Sigma2LSmooth()


# ============================================================
# 2. tau(mu), mu = ln rho: monotone interpolation and its derivatives
# ============================================================
def despike_table(mu, tau, mad_threshold=8.0, verbose=True):
    """
    Flag single-point outliers in the raw table tau(mu) from the backscaling,
    i.e. points far from the linear interpolation between their two
    neighbours. Such a point would otherwise create a jump in the second
    derivative of the interpolant, visible as a spike in P(rho).

    Returns a boolean mask of the points to keep.
    """
    n = len(mu)
    if n < 3:
        return np.ones(n, dtype=bool)
    tau_lin = np.full(n, np.nan)
    tau_lin[1:-1] = tau[:-2] + (tau[2:] - tau[:-2]) * (mu[1:-1] - mu[:-2]) / (mu[2:] - mu[:-2])
    residual = np.abs(tau[1:-1] - tau_lin[1:-1])
    scale = np.median(np.abs(np.diff(tau)))

    mask = np.ones(n, dtype=bool)
    mask[1:-1] = ~(residual > mad_threshold * scale)
    n_out = (~mask).sum()
    if n_out > 0 and verbose:
        print(f"  despike_table: dropping {n_out} single-point outlier(s) of tau(mu)")
        for idx in np.where(~mask)[0]:
            print(f"    mu={mu[idx]:.4f}  rho={np.exp(mu[idx]):.4f}  tau={tau[idx]:.6f}  "
                  f"(linear prediction: {tau_lin[idx]:.6f})")
    return mask


def build_tau_mu_interp(res_dict, rho_max_valid=1e3, verbose=True, n_uniform=6000):
    """
    Monotone interpolant of tau(mu), mu = ln rho, from the backscaling output
    res_dict = {'tau': ..., 'rho': ...}.

    The points are (a) cleaned of non-finite or unphysical values
    (rho <= 0 or rho > rho_max_valid), (b) sorted, made strictly monotonic and
    cleaned of single-point outliers, (c) interpolated with PCHIP, and
    (d) resampled on a uniform grid in mu, on which the final PCHIP is built.
    Step (d) matters because the PCHIP slope formula is ill-conditioned where
    the node spacing changes abruptly, which would produce a jump in tau''.

    Returns {'interp', 'd1', 'd2', 'mu_min', 'mu_max'}.
    """
    tau_t = np.asarray(res_dict["tau"])
    rho_t = np.asarray(res_dict["rho"])

    valid = (rho_t > 0) & (rho_t < rho_max_valid) & np.isfinite(rho_t) & np.isfinite(tau_t)
    tau_t = tau_t[valid]
    mu_t = np.log(rho_t[valid])

    order = np.argsort(mu_t)
    mu_s, tau_s = mu_t[order], tau_t[order]
    mu_s, idx_unique = np.unique(mu_s, return_index=True)
    tau_s = tau_s[idx_unique]

    mask_mono = np.concatenate(([True], np.diff(mu_s) > 0))
    n_drop = (~mask_mono).sum()
    if n_drop > 0 and verbose:
        print(f"  build_tau_mu_interp: dropping {n_drop} non-monotonic points")
    mu_s, tau_s = mu_s[mask_mono], tau_s[mask_mono]

    keep = despike_table(mu_s, tau_s, verbose=verbose)
    mu_s, tau_s = mu_s[keep], tau_s[keep]

    raw = PchipInterpolator(mu_s, tau_s, extrapolate=False)            # irregular nodes
    mu_u = np.linspace(mu_s[0], mu_s[-1], n_uniform)
    interp = PchipInterpolator(mu_u, raw(mu_u), extrapolate=False)     # uniform nodes

    return {"interp": interp, "d1": interp.derivative(1), "d2": interp.derivative(2),
            "mu_min": mu_u[0], "mu_max": mu_u[-1]}


def tau_and_derivs(tau_mu_obj, rho):
    """
    tau(rho), tau'(rho) and tau''(rho) from tau(mu) with the chain rule:
      tau'(rho)  = tau_mu / rho
      tau''(rho) = (tau_mumu - tau_mu) / rho^2
    """
    mu = np.log(rho)
    tau      = tau_mu_obj["interp"](mu)
    tau_mu   = tau_mu_obj["d1"](mu)
    tau_mumu = tau_mu_obj["d2"](mu)
    return tau, tau_mu / rho, (tau_mumu - tau_mu) / rho**2


# ============================================================
# 3. Analytic Psi, Psi', Psi''
# ============================================================
def despike_array_1d(rho, y, window=7, mad_threshold=6.0, verbose=True, name="y"):
    """
    Replace points of y that deviate from the local median (window points on
    each side) by more than mad_threshold median absolute deviations, by linear
    interpolation between their clean neighbours. A final safeguard against
    isolated noise in Psi'', whatever its origin.
    """
    n = len(y)
    y_clean = y.copy()
    outlier = np.zeros(n, dtype=bool)

    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        neigh = np.concatenate([y[lo:i], y[i+1:hi]])
        if len(neigh) < 3:
            continue
        med = np.median(neigh)
        mad = np.median(np.abs(neigh - med)) + 1e-300
        if np.abs(y[i] - med) > mad_threshold * mad * 1.4826:
            outlier[i] = True

    n_out = outlier.sum()
    if n_out > 0:
        if verbose:
            print(f"  despike_array_1d({name}): {n_out} point(s) replaced as local outliers")
            for i in np.where(outlier)[0]:
                print(f"    rho={rho[i]:.5f}  {name}={y[i]:.5f}")
        good = np.where(~outlier)[0]
        y_clean[outlier] = np.interp(rho[outlier], rho[good], y[good])
    return y_clean


def compute_Psi_analytic(rho_arr, R_euler, C, sigma2L_smooth, tau_mu_obj,
                         verbose=True, mad_threshold=3.0):
    """
    Rate function and its derivatives on rho_arr (Eqs. rate_function, dPsi,
    d2Psi, dS of the paper).

    rho_arr        : rho grid
    R_euler        : Eulerian radius R [Mpc/h]
    C              : sigma_L^2(R, z)
    sigma2L_smooth : output of build_sigma2L_loglog_spline (S, S', S'')
    tau_mu_obj     : output of build_tau_mu_interp (tau, tau', tau'')

    Returns {'rho', 'Psi', 'Psi_prime', 'Psi_second', 'sqrt_arg'}, where
    sqrt_arg = Psi'' + Psi'/rho is bounded below by 1e-10.
    """
    rho = np.atleast_1d(np.asarray(rho_arr, dtype=float))

    mu = np.log(rho)
    inside = (mu >= tau_mu_obj["mu_min"]) & (mu <= tau_mu_obj["mu_max"])
    n_outside = (~inside).sum()
    if n_outside > 0 and verbose:
        print(f"  compute_Psi_analytic: {n_outside}/{len(rho)} points outside the "
              f"range of tau(mu), dropped")
    rho = rho[inside]

    R_L = R_euler * rho**(1.0/3.0)
    dRL  = R_L / (3.0*rho)
    d2RL = -2.0*R_L / (9.0*rho**2)

    S    = sigma2L_smooth.S(R_L)
    S_R  = sigma2L_smooth.S_prime(R_L)
    S_RR = sigma2L_smooth.S_second(R_L)
    S_prime  = S_R * dRL
    S_second = S_RR * dRL**2 + S_R * d2RL

    tau, tau_p, tau_pp = tau_and_derivs(tau_mu_obj, rho)

    Psi = (C / (2.0*S)) * tau**2
    Psi_prime = C * (tau*tau_p/S - tau**2 * S_prime / (2.0*S**2))
    Psi_second = C * (
        (tau_p**2 + tau*tau_pp)/S
        - 2.0*tau*tau_p*S_prime/S**2
        - tau**2 * S_second / (2.0*S**2)
        + tau**2 * S_prime**2 / S**3
    )

    Psi_second = despike_array_1d(rho, Psi_second, mad_threshold=mad_threshold,
                                  verbose=verbose, name="Psi_second")

    sqrt_arg_raw = Psi_second + Psi_prime/rho
    n_neg = np.sum(sqrt_arg_raw < 0)
    if n_neg > 0 and verbose:
        print(f"  compute_Psi_analytic: {n_neg}/{len(rho)} points "
              f"({100*n_neg/len(rho):.2f}%) with negative Psi'' + Psi'/rho (clipped)")
    sqrt_arg = np.clip(sqrt_arg_raw, 1e-10, None)

    return {"rho": rho, "Psi": Psi, "Psi_prime": Psi_prime,
            "Psi_second": Psi_second, "sqrt_arg": sqrt_arg}


def P_tilde_analytic(table, s2):
    """Raw saddle-point PDF (Eq. raw_pdf) from the output of compute_Psi_analytic."""
    return P_tilde_tab(table, s2)


# ============================================================
# 4. Two-stage pipeline
# ============================================================
def prepare_epoch_setup(z_ev, bs_solver, tau_grid, Pk_z_func, k_arr, R_grid,
                        sigma2_L_batch_func=sigma2_L_batch, margin=0.999,
                        verbose=False):
    """
    Expensive stage, once per (model, z): solves the backscaling problem for
    every point of tau_grid below margin * tau_c(z) (about 3000 nonlinear
    integrations), builds tau(mu) and the spline of sigma_L^2(R). Neither
    depends on the Eulerian radius, so the setup serves any number of radii.

    Pk_z_func(z) must return P_L(k, z) on k_arr; R_grid is the grid of radii
    for the variance spline.
    """
    tau_c = bs_solver.find_tau_critical(z_eval=z_ev)
    tau_used = np.asarray(tau_grid)
    tau_used = tau_used[tau_used < margin * tau_c]
    if verbose:
        print(f"  tau_c(z={z_ev}) = {tau_c:.6f}  ->  {len(tau_used)}/{len(tau_grid)} points kept")

    Pk_z = Pk_z_func(z_ev)
    sigma2L_smooth = build_sigma2L_loglog_spline(R_grid, sigma2_L_batch_func(R_grid, Pk_z, k_arr))

    mapping = bs_solver.solve(tau_used, verbose=False, z_eval=z_ev)
    tau_mu_obj = build_tau_mu_interp(mapping, verbose=verbose)

    return {"sigma2L_smooth": sigma2L_smooth, "tau_mu_obj": tau_mu_obj, "z_eval": z_ev,
            "tau_c": tau_c, "mapping": mapping}


def pdf_at_R(setup, rho_arr, R_euler, solve_c_tab_func=solve_c_tab,
             P_final_tab_func=P_final_tab, mad_threshold=3.0,
             verbose=False, normalization="rescale"):
    """
    Cheap stage, once per radius: normalized PDF at R_euler from a setup of
    prepare_epoch_setup.

    normalization:
      "rescale" (default): P(rho) = P~(s rho) s/N (Uhlemann et al. 2016;
                           pyLDT-cosmo); the scale s is returned in "scale".
      "esscher":           exponential tilt exp(-c rho); c_* is returned in "c_star".
    """
    sigma2L_smooth = setup["sigma2L_smooth"]
    C = sigma2L_smooth.S(R_euler)

    table = compute_Psi_analytic(rho_arr, R_euler, C, sigma2L_smooth, setup["tau_mu_obj"],
                                 verbose=verbose, mad_threshold=mad_threshold)
    if normalization == "rescale":
        scale, N = solve_scale_tab(table, C)
        P_final = P_rescaled_tab(table, C, scale, N)
        c_star = np.nan
    elif normalization == "esscher":
        c_star = solve_c_tab_func(table, C)
        P_final = P_final_tab_func(table, c_star, C)
        scale = np.nan
    else:
        raise ValueError(f"normalization must be 'rescale' or 'esscher', not {normalization!r}")

    return {"rho": table["rho"], "P_final": P_final, "P_tilde": P_tilde_tab(table, C),
            "normalization": normalization, "scale": scale, "c_star": c_star,
            "C": C, "R_euler": R_euler, "z_eval": setup["z_eval"], "Psi": table["Psi"]}


def assemble_pipeline(z_ev, R_euler, rho_arr, bs_solver, tau_grid, Pk_z_func, k_arr,
                      R_grid, sigma2_L_batch_func=sigma2_L_batch,
                      solve_c_tab_func=solve_c_tab, P_final_tab_func=P_final_tab,
                      verbose=False, margin=0.999, mad_threshold=3.0,
                      normalization="rescale"):
    """
    Both stages for a single (z, R). For several radii at the same (model, z),
    call prepare_epoch_setup once and pdf_at_R for each radius instead.
    """
    setup = prepare_epoch_setup(z_ev, bs_solver, tau_grid, Pk_z_func, k_arr, R_grid,
                                sigma2_L_batch_func, margin, verbose)
    return pdf_at_R(setup, rho_arr, R_euler, solve_c_tab_func, P_final_tab_func,
                    mad_threshold, verbose, normalization)


# ============================================================
# 5. Default grids
# ============================================================
def default_tau_grid(tau_max=1.615385, n=3000, tau_min=-12.0,
                     h_void=3.0e-2, h_coll=2.6e-4, tau0=0.598, width=0.437):
    """
    Grid of tau with smoothly varying spacing, dense near collapse.

    The local spacing follows a hyperbolic tangent between h_void in voids and
    h_coll near collapse,
        ln Delta(tau) = ln h_coll + ln(h_void/h_coll) [1 - tanh((tau - tau0)/width)]/2,
    with Delta ~ 5e-3 at tau = 0.5 and ~ 5e-4 at tau = 1. The points follow from
    integrating 1/Delta and are rescaled to n points.

    An abrupt change of spacing (or a kink in the spacing) becomes a jump in
    tau'' through the PCHIP interpolation of tau(mu), and hence a spike in
    Psi'' and in P_R(rho). Points above margin * tau_c(z) are dropped later,
    in prepare_epoch_setup.
    """
    t_fine = np.linspace(tau_min, tau_max, 200001)
    logh = np.log(h_coll) + np.log(h_void/h_coll)*0.5*(1.0 - np.tanh((t_fine - tau0)/width))
    dens = np.exp(-logh)                               # points per unit tau
    cum = np.concatenate([[0.0], np.cumsum(0.5*(dens[1:] + dens[:-1])*np.diff(t_fine))])
    cum /= cum[-1]
    return np.interp(np.linspace(0.0, 1.0, n), cum, t_fine)


def default_rho_grid():
    """Default rho grid, 0.04 <= rho <= 295 (about 6000 points)."""
    return np.unique(np.concatenate([
        np.linspace(0.04, 0.105, 1000),
        np.linspace(0.105, 0.9, 1000),
        np.linspace(0.9, 1.5, 1000),
        np.linspace(1.5, 7.0, 1000),
        np.linspace(7.0, 20.0, 1000),
        np.linspace(20.0, 295.0, 1000),
    ]))


# ============================================================
# 6. Lognormal consistency test (same numerical path as the pipeline)
# ============================================================
def lognormal_pdf(rho, sigma2):
    """Lognormal PDF with <rho> = 1 and Var(ln rho) = sigma2."""
    rho = np.asarray(rho, dtype=float)
    return (np.exp(-(np.log(rho) + 0.5*sigma2)**2 / (2.0*sigma2))
            / (np.sqrt(2.0*np.pi*sigma2) * rho))


def lognormal_test(sigma2=0.5, rho_arr=None, R_euler=10.0, n_tab=3000,
                   verbose=False, normalization="rescale"):
    """
    Test of the numerical path of the PDF (interpolation of tau(mu), analytic
    derivatives, safeguards, normalization) against an exact solution.

    With the mapping tau(rho) = ln rho + sigma2/2 and a scale-independent
    variance S(R) = C = sigma2, one has Psi = tau^2/2 and
    Psi'' + Psi'/rho = 1/rho^2, so the saddle-point PDF is exactly the
    lognormal with <rho> = 1: the expected scale is s = 1 (rescaling) and the
    expected tilt c_* = 0 (Esscher).

    Returns {'rho', 'P_num', 'P_exact', 'max_rel_err' (where P > 1e-6 max P),
    'scale', 'c_star', 'norm', 'mean'}.
    """
    if rho_arr is None:
        rho_arr = np.logspace(np.log10(0.02), np.log10(60.0), 4000)
    # raw table playing the role of the backscaling output
    rho_tab = np.logspace(np.log10(rho_arr.min()) - 0.1, np.log10(rho_arr.max()) + 0.1, n_tab)
    res = {"tau": np.log(rho_tab) + 0.5*sigma2, "rho": rho_tab}
    tau_mu = build_tau_mu_interp(res, rho_max_valid=np.inf, verbose=verbose)

    R_grid = np.logspace(-1, 3, 200)
    smooth = build_sigma2L_loglog_spline(R_grid, np.full_like(R_grid, sigma2))
    C = sigma2

    table = compute_Psi_analytic(rho_arr, R_euler, C, smooth, tau_mu, verbose=verbose)
    if normalization == "rescale":
        scale, N = solve_scale_tab(table, C)
        P_num = P_rescaled_tab(table, C, scale, N)
        c_star = np.nan
    else:
        c_star = solve_c_tab(table, C)
        P_num = P_final_tab(table, c_star, C)
        scale = np.nan
    rho = table["rho"]
    P_ex = lognormal_pdf(rho, sigma2)
    norm, mean = moments_check(rho, P_num)
    m = P_ex > 1e-6 * P_ex.max()
    return {"rho": rho, "P_num": P_num, "P_exact": P_ex,
            "max_rel_err": float(np.max(np.abs(P_num[m]/P_ex[m] - 1.0))),
            "scale": float(scale), "c_star": float(c_star),
            "norm": float(norm), "mean": float(mean)}
