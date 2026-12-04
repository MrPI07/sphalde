"""
sphalde/collapse/solver.py
--------------------------
Spherical-collapse solvers (paper, Secs. II and IV.C).

SphericalCollapseSolver
    delta_c(z_c), Delta_vir(z_c) and the linear growth factor D(z), by
    bisection on the initial amplitude whose nonlinear solution diverges at
    the collapse epoch. Used by the halo statistics.

BackscalingSolver
    The nonlinear mapping rho(tau; z) between the linearly extrapolated
    contrast tau and the nonlinear density, and the critical value tau_c(z).
    Used by the LDT density PDF.

Both solvers share the same low-level integrators. Loops over redshifts or
over values of tau run in parallel with ProcessPoolExecutor; the workers are
module-level functions so that they can be pickled.

    SphericalCollapseSolver(cosmo, n_workers=6)     # 6 processes
    SphericalCollapseSolver(cosmo, n_workers=None)  # all cores
    SphericalCollapseSolver(cosmo, n_workers=1)     # serial (debugging)
"""
import os
import copy
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.integrate import solve_ivp
from sphalde.cosmology.background import FlatFLRW
from sphalde.collapse.equations import odes_linear, odes_nonlinear

# ------------------------------------------------------------------ #
#  Numerical parameters (read at call time; see set_numerics)         #
# ------------------------------------------------------------------ #
X_INI     = np.log(1.0e-7)     # start of the delta_c integration, a_ini = 1e-7
THRESHOLD = 1.0e8              # collapse threshold, delta_NL >= THRESHOLD

RTOL_NL, ATOL_NL, MAX_STEP_NL = 1e-7, 1e-9, 0.05     # nonlinear equation
RTOL_L,  ATOL_L,  MAX_STEP_L  = 1e-10, 1e-12, 0.02   # linear equation
N_TURNAROUND = 500                                   # grid used to locate turnaround
ROOT_METHOD  = "brent"     # delta_c and tau_c: "brent" (collapse time) or "bisect" (v1.1.0)
BRENT_XTOL   = 1.0e-10     # tolerance of Brent's method: on ln(dnli) for delta_c, on tau for tau_c

_NUMERICS = ("X_INI", "THRESHOLD", "RTOL_NL", "ATOL_NL", "MAX_STEP_NL",
             "RTOL_L", "ATOL_L", "MAX_STEP_L", "N_TURNAROUND", "ROOT_METHOD", "BRENT_XTOL")


def get_numerics():
    """Current values of the numerical parameters of the collapse solvers."""
    return {k: globals()[k] for k in _NUMERICS}


def set_numerics(**kw):
    """
    Change numerical parameters of the collapse solvers (for convergence
    tests), for example
        old = set_numerics(RTOL_NL=1e-8, THRESHOLD=1e9, X_INI=np.log(1e-8))
        ...
        set_numerics(**old)        # restore
    Returns the previous values. The solvers pass the current values to
    their worker processes (see _process_pool), whatever the start method
    ('fork', 'spawn' or 'forkserver').
    """
    old = {}
    for k, v in kw.items():
        if k not in _NUMERICS:
            raise KeyError(f"{k} is not a numerical parameter; options: {_NUMERICS}")
        old[k] = globals()[k]
        globals()[k] = v
    return old


def _apply_numerics(numerics: dict):
    """Initializer of the worker processes: apply the parent's numerical parameters."""
    set_numerics(**numerics)


def _process_pool(n_workers: int, mp_context=None) -> ProcessPoolExecutor:
    """
    Process pool whose workers start with the numerical parameters of the
    parent process. With 'spawn' (macOS, Windows) or 'forkserver' (Linux
    from Python 3.14) the workers import this module afresh, so values set
    with set_numerics would otherwise be lost.
    """
    return ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context,
                               initializer=_apply_numerics, initargs=(get_numerics(),))


# ------------------------------------------------------------------ #
#  Initial conditions                                                 #
# ------------------------------------------------------------------ #
def _f_ini(cosmo, x_ini: float) -> float:
    """
    Initial growth rate d ln delta / d ln a of the growing mode at x_ini
    (Eq. f_ini of the paper). With radiation, the Meszaros solution gives
        f_ini = (3/2) y / (1 + (3/2) y),   y = a_ini / a_eq,   a_eq = Om_r0/Om_m0,
    which tends to 1 deep in matter domination and to 0 deep in radiation
    domination. Without radiation it returns exactly 1.
    """
    Om_r0 = getattr(cosmo, "Om_r", 0.0)
    if Om_r0 <= 0.0:
        return 1.0
    y_ini = np.exp(x_ini) / (Om_r0 / cosmo.Om_m)
    return 1.5*y_ini/(1.0 + 1.5*y_ini)


# ------------------------------------------------------------------ #
#  Low-level integrators                                              #
# ------------------------------------------------------------------ #
def _collapse_event(threshold: float = None):
    """
    Terminal event delta_NL = threshold (default THRESHOLD, read when the
    integration starts). Integrating past the threshold towards the
    singularity only costs ever smaller steps until the integrator gives up,
    and does not change whether the perturbation has collapsed.
    """
    if threshold is None:
        threshold = THRESHOLD

    def event(x, y):
        return y[0] - threshold
    event.terminal = True
    event.direction = 1.0
    return event


def _integrate_nl(dnli, x_fin, cosmo, x_ini=None, rtol=None, atol=None, ms=None,
                  meszaros_ic=False):
    """
    delta_NL at x_fin for the initial amplitude dnli at x_ini (default X_INI).
    meszaros_ic: initial derivative f_ini * dnli (Meszaros) instead of dnli.

    The integration stops when delta_NL reaches THRESHOLD; the perturbation
    has then collapsed before (or at) x_fin and THRESHOLD is returned, so that
    the tests delta_NL >= THRESHOLD and rho = 1 + delta_NL > THRESHOLD hold.
    """
    if x_ini is None:
        x_ini = X_INI
    rtol = RTOL_NL if rtol is None else rtol
    atol = ATOL_NL if atol is None else atol
    ms   = MAX_STEP_NL if ms is None else ms
    f0 = _f_ini(cosmo, x_ini) if meszaros_ic else 1.0
    event = _collapse_event()
    sol = solve_ivp(lambda x, y: odes_nonlinear(x, y, cosmo),
                    (x_ini, x_fin), [dnli, f0*dnli],
                    method="RK45", rtol=rtol, atol=atol, max_step=ms, events=event)
    if sol.status == 1:                     # stopped by the collapse event
        return max(float(sol.y[0, -1]), THRESHOLD)
    return sol.y[0, -1]


def _integrate_l(dnli, x_fin, cosmo, x_ini=None, rtol=None, atol=None, ms=None,
                 meszaros_ic=False):
    """delta_L at x_fin; same arguments as _integrate_nl."""
    if x_ini is None:
        x_ini = X_INI
    rtol = RTOL_L if rtol is None else rtol
    atol = ATOL_L if atol is None else atol
    ms   = MAX_STEP_L if ms is None else ms
    f0 = _f_ini(cosmo, x_ini) if meszaros_ic else 1.0
    sol = solve_ivp(lambda x, y: odes_linear(x, y, cosmo),
                    (x_ini, x_fin), [dnli, f0*dnli],
                    method="RK45", rtol=rtol, atol=atol, max_step=ms)
    return sol.y[0, -1]


# ------------------------------------------------------------------ #
#  Bisection on the initial amplitude                                 #
# ------------------------------------------------------------------ #
#
# Root finding (default, method="brent"). Instead of the yes/no test
# delta_NL(x_c) >= THRESHOLD, which only allows bisection, each integration
# returns a continuous measure of how early or late the perturbation
# collapses,
#
#     F(amplitude) = x_hit - x_c,
#
# with x_hit the e-fold at which delta_NL reaches the threshold. It is exact
# (event time) when the perturbation collapses before x_c, and its
# first-order estimate (ln T - ln delta)/(d ln delta/dx) at x_c otherwise, so
# that F is continuous with a continuous first derivative at the root and
# decreases monotonically with the amplitude. For delta_c the root is sought
# in ln(amplitude), in which F is nearly linear (exactly so in EdS far from
# collapse, where delta grows as a), so Brent's method needs far fewer
# integrations than the ~37 of the bisection. ROOT_METHOD = "bisect" (or
# method="bisect") keeps the original algorithm, for comparison and
# convergence tests.


def _collapse_offset(amp, x_fin, cosmo, x_ini=None, meszaros_ic=True, threshold=None):
    """
    F = x_hit - x_fin for the nonlinear perturbation of initial amplitude amp:
    <= 0 (exact) if delta_NL reaches the threshold before x_fin, > 0 (first-order
    estimate) otherwise.
    """
    if x_ini is None:
        x_ini = X_INI
    if threshold is None:
        threshold = THRESHOLD
    f0 = _f_ini(cosmo, x_ini) if meszaros_ic else 1.0
    sol = solve_ivp(lambda x, y: odes_nonlinear(x, y, cosmo),
                    (x_ini, x_fin), [amp, f0*amp], method="RK45",
                    rtol=RTOL_NL, atol=ATOL_NL, max_step=MAX_STEP_NL,
                    events=_collapse_event(threshold))
    if sol.status == 1:                                   # collapsed before x_fin
        return float(sol.t_events[0][0]) - x_fin
    d, dp = sol.y[0, -1], sol.y[1, -1]
    if not (np.isfinite(d) and np.isfinite(dp)) or d <= 0.0 or dp <= 0.0:
        return 1.0e3                                      # far from collapse
    return min((np.log(threshold) - np.log(d)) / (dp / d), 1.0e3)


def _brent_collapse(F, lo, hi, widen_lo, widen_hi, xtol=None):
    """
    Root of the decreasing function F (F(lo) > 0 > F(hi)) with Brent's method,
    after widening the bracket with widen_lo / widen_hi. Each value of F is
    computed once. Returns (root, number of evaluations of F).
    """
    from scipy.optimize import brentq
    cache = {}

    def Fc(v):
        if v not in cache:
            cache[v] = F(v)
        return cache[v]

    while Fc(hi) > 0.0:
        hi = widen_hi(hi)
    while Fc(lo) <= 0.0:
        lo = widen_lo(lo)
    root = brentq(Fc, lo, hi, xtol=BRENT_XTOL if xtol is None else xtol,
                  rtol=4.0*np.finfo(float).eps, maxiter=200)
    return root, len(cache)


def find_delta_ini(x_collapse, cosmo, n_iter=35, verbose=False, meszaros_ic=True,
                   method=None):
    """
    Initial amplitude dnli for which delta_NL reaches THRESHOLD at x_collapse,
    and the linearly extrapolated contrast at that epoch, delta_c = delta_L(x_collapse).

    method="brent": Brent's method on the collapse time (see above).
    method="bisect": the original bisection on the amplitude, with n_iter steps.
    method=None (default): ROOT_METHOD ("brent" unless changed with set_numerics).

    Returns {'dnli': ..., 'dc': ..., 'n_eval': number of nonlinear integrations}.
    """
    lo, hi = 1.0e-8, 1.0e-3
    method = ROOT_METHOD if method is None else method
    if method == "brent":
        F = lambda u: _collapse_offset(np.exp(u), x_collapse, cosmo, meszaros_ic=meszaros_ic)
        ln5 = np.log(5.0)
        u_star, n_eval = _brent_collapse(F, np.log(lo), np.log(hi),
                                         lambda u: u - ln5, lambda u: u + ln5)
        dnli_star = float(np.exp(u_star))
    elif method == "bisect":
        nl = lambda d: _integrate_nl(d, x_collapse, cosmo, meszaros_ic=meszaros_ic)
        n_eval = 0
        while nl(hi) < THRESHOLD:
            hi *= 5.0; n_eval += 1
        while nl(lo) >= THRESHOLD:
            lo /= 5.0; n_eval += 1
        n_eval += 2
        for _ in range(n_iter):
            mid = 0.5*(lo + hi)
            if nl(mid) >= THRESHOLD:
                hi = mid
            else:
                lo = mid
        n_eval += n_iter
        dnli_star = 0.5*(lo + hi)
    else:
        raise ValueError(f"method must be 'brent' or 'bisect', not {method!r}")

    dc = _integrate_l(dnli_star, x_collapse, cosmo, meszaros_ic=meszaros_ic)

    if verbose:
        print(f"  a_c={np.exp(x_collapse):.5f}  dnli*={dnli_star:.4e}  dc={dc:.8f}"
              f"  ({n_eval} integrations)")
    return {"dnli": dnli_star, "dc": dc, "n_eval": n_eval}


# ------------------------------------------------------------------ #
#  Workers (module level, picklable)                                  #
# ------------------------------------------------------------------ #
def _worker_virialization(args):
    """
    Delta_vir and y_vir = R_vir/R_ta for one collapse redshift (Eqs. eta_vir,
    y_vir, delta_vir of the paper), given the initial amplitude dnli.
    """
    z, dnli, cosmo = args[:3]
    meszaros_ic = args[3] if len(args) > 3 else True
    x_c    = -np.log(1.0 + z)
    x_scan = np.linspace(x_c, X_INI, N_TURNAROUND)

    # a single nonlinear integration with dense output, stopped at THRESHOLD
    f0  = _f_ini(cosmo, X_INI) if meszaros_ic else 1.0
    sol = solve_ivp(lambda x, y: odes_nonlinear(x, y, cosmo),
                    (X_INI, x_c), [dnli, f0*dnli], method="RK45",
                    rtol=RTOL_NL, atol=ATOL_NL, max_step=MAX_STEP_NL, dense_output=True,
                    events=_collapse_event())
    # delta diverges near collapse: keep only points inside the solution
    x_scan   = x_scan[x_scan <= sol.t[-1]]
    dnl_vals = sol.sol(x_scan)[0]
    # turnaround: minimum of (1 + delta_NL) a^-3, i.e. maximum radius
    y_vals   = np.log((1.0 + dnl_vals) / np.exp(x_scan)**3)

    idx_ta = int(np.argmin(y_vals))
    x_ta   = x_scan[idx_ta]
    dnl_ta = dnl_vals[idx_ta]
    a_ta, a_c = np.exp(x_ta), np.exp(x_c)

    _, w_c,  _, _, _, g_c  = cosmo.cosmologic_quantities(x_c)
    _, w_ta, _, _, _, g_ta = cosmo.cosmologic_quantities(x_ta)
    Om_m0 = cosmo.de_model.Om_m
    Om_de0 = cosmo.de_model.Om_de

    denom     = (1.0 + dnl_ta) * Om_m0 * a_ta**(-3)
    eta_c     = -(1.0 + 3.0*w_c)  * Om_de0 * g_c  / denom
    eta_ta    = -(1.0 + 3.0*w_ta) * Om_de0 * g_ta / denom
    y_vir     = (1.0 - eta_c/2.0) / (2.0 + eta_ta - 3.0*eta_c/2.0)
    Delta_vir = (1.0 + dnl_ta) * (a_c/a_ta)**3 * y_vir**(-3.0)
    return z, Delta_vir, y_vir


def _worker_full(args):
    """delta_c and virialization for one collapse redshift."""
    z, cosmo = args[:2]
    meszaros_ic = args[2] if len(args) > 2 else True
    x_c = -np.log(1.0 + z)
    ci  = find_delta_ini(x_c, cosmo, meszaros_ic=meszaros_ic)
    _, Delta_vir, y_vir = _worker_virialization((z, ci["dnli"], cosmo, meszaros_ic))
    return z, ci["dc"], Delta_vir, y_vir


# ------------------------------------------------------------------ #
#  Radiation                                                          #
# ------------------------------------------------------------------ #
def with_radiation(cosmo: FlatFLRW, include: bool, Om_r: float = None) -> FlatFLRW:
    """
    Copy of cosmo with radiation added (include=True) or removed (include=False)
    through DarkEnergyModel.set_radiation; the original model is not modified.
    With include=True, a model without radiation of its own gets Om_r or, if
    Om_r is None, the Omega_r0 already given to the model with set_radiation
    (the pipeline gives the one for the H0 and N_eff of the configuration) or,
    failing that, Omega_r0(h) for cosmo.H0 with N_eff = 3.046.
    """
    from sphalde.models.base_model import omega_r_from_h
    m = copy.copy(cosmo.de_model)
    if Om_r is None and getattr(m, "_Om_r_given", None) is None:
        Om_r = omega_r_from_h(cosmo.H0 / 100.0)
    m.set_radiation(include, Om_r)
    return FlatFLRW(H0=cosmo.H0, de_model=m)


# ------------------------------------------------------------------ #
#  SphericalCollapseSolver                                            #
# ------------------------------------------------------------------ #
class SphericalCollapseSolver:
    """
    Collapse quantities as functions of the collapse redshift.

    Parameters
    ----------
    cosmo       : FlatFLRW
    n_workers   : int or None. None uses all cores; 1 runs serially.
    meszaros_ic : growing-mode initial condition of Eq. f_ini (default True).
    radiation   : False (default) removes radiation from the background of any
                  model, the standard convention for delta_c and halo
                  statistics (delta_c tends to its EdS value at high z);
                  True keeps it.
    """

    def __init__(self, cosmo: FlatFLRW, n_workers: int = None,
                 meszaros_ic: bool = True, radiation: bool = False):
        self.radiation   = radiation
        self.cosmo       = with_radiation(cosmo, radiation)
        self.n_workers   = n_workers if n_workers is not None else os.cpu_count()
        self.meszaros_ic = meszaros_ic

    def compute_delta_c(self, z_collapse, verbose=False):
        """delta_c and the initial amplitude for one collapse redshift."""
        x_c = -np.log(1.0 + z_collapse)
        return find_delta_ini(x_c, self.cosmo, verbose=verbose, meszaros_ic=self.meszaros_ic)

    def compute_growth_factor(self, z_array, verbose=False):
        """
        D(z) = delta_L(a)/delta_L(a=1), normalized to D(0) = 1, from one linear
        integration with dense output of the growing mode from X_INI.

        The equation is linear, so the initial amplitude only sets the
        normalization, which cancels in the ratio; a unit amplitude keeps the
        error control relative (rtol) rather than absolute (atol).
        """
        if verbose:
            print(f"  Computing D(z) [{self.cosmo.de_model.name}]")
        z_arr = np.atleast_1d(np.asarray(z_array, dtype=float))
        f0  = _f_ini(self.cosmo, X_INI) if self.meszaros_ic else 1.0
        sol = solve_ivp(lambda x, y: odes_linear(x, y, self.cosmo),
                        (X_INI, 0.0), [1.0, f0],
                        method="RK45", rtol=RTOL_L, atol=ATOL_L,
                        max_step=MAX_STEP_L, dense_output=True)
        return sol.sol(-np.log(1.0 + z_arr))[0] / sol.y[0, -1]

    def compute_virialization(self, z_collapse, ci_result=None, verbose=False):
        """Delta_vir and y_vir for one collapse redshift."""
        if ci_result is None:
            ci_result = find_delta_ini(-np.log(1.0 + z_collapse), self.cosmo,
                                       verbose=verbose, meszaros_ic=self.meszaros_ic)
        _, Delta_vir, y_vir = _worker_virialization(
            (z_collapse, ci_result["dnli"], self.cosmo, self.meszaros_ic))
        return {"Delta_vir": Delta_vir, "y_vir": y_vir}

    def evolve_perturbations(self, z_collapse, n_points=300):
        """delta_L(a) and delta_NL(a) of the perturbation that collapses at z_collapse."""
        x_c  = -np.log(1.0 + z_collapse)
        dnli = find_delta_ini(x_c, self.cosmo, meszaros_ic=self.meszaros_ic)["dnli"]
        x_arr = np.linspace(X_INI, x_c, n_points)
        m = self.meszaros_ic
        dL_arr  = np.array([_integrate_l(dnli, x, self.cosmo, meszaros_ic=m) for x in x_arr])
        dNL_arr = np.array([_integrate_nl(dnli, x, self.cosmo, meszaros_ic=m) for x in x_arr])
        return {"x": x_arr, "a": np.exp(x_arr), "z": np.exp(-x_arr) - 1.0,
                "delta_L": dL_arr, "delta_NL": dNL_arr}

    def compute_all(self, z_array, verbose=True):
        """
        delta_c(z), D(z), Delta_vir(z) and y_vir(z) on z_array; each redshift
        is sent to a separate process.

        Returns {'z', 'delta_c', 'D', 'D_over_a', 'Delta_vir', 'y_vir'}.
        """
        z_array = np.asarray(z_array, dtype=float)
        n = len(z_array)
        if verbose:
            print(f"\n  Workers: {self.n_workers}  |  redshifts: {n}"
                  f"  |  model: {self.cosmo.de_model.name}")

        D_arr = self.compute_growth_factor(z_array, verbose=verbose)
        D_over_a = D_arr*(z_array + 1.0)

        dc_arr, Dvir_arr, yvir_arr = np.zeros(n), np.zeros(n), np.zeros(n)
        args_list = [(z, self.cosmo, self.meszaros_ic) for z in z_array]
        t0 = time.time()

        def store(res):
            z_res, dc, Dv, yv = res
            idx = np.argmin(np.abs(z_array - z_res))
            dc_arr[idx], Dvir_arr[idx], yvir_arr[idx] = dc, Dv, yv
            return z_res, dc, Dv

        if self.n_workers == 1:
            for i, args in enumerate(args_list):
                z_res, dc, Dv = store(_worker_full(args))
                if verbose:
                    print(f"  [{i+1}/{n}] z={z_res:.3f}  dc={dc:.6f}  Dvir={Dv:.3f}  "
                          f"({time.time()-t0:.0f}s)        ", end="\r")
        else:
            done = 0
            with _process_pool(self.n_workers) as ex:
                futures = [ex.submit(_worker_full, a) for a in args_list]
                for fut in as_completed(futures):
                    z_res, dc, Dv = store(fut.result())
                    done += 1
                    if verbose:
                        elapsed = time.time() - t0
                        eta = elapsed/done*(n - done)
                        print(f"  {done}/{n}  z={z_res:.3f}  dc={dc:.6f}  Dvir={Dv:.3f}  "
                              f"{elapsed:.0f}s, about {eta:.0f}s left    ", end="\r")

        if verbose:
            print(f"\n  Done in {time.time()-t0:.1f}s ({self.n_workers} workers)")

        return {"z": z_array, "delta_c": dc_arr, "D": D_arr, "D_over_a": D_over_a,
                "Delta_vir": Dvir_arr, "y_vir": yvir_arr}


# ------------------------------------------------------------------ #
#  Backscaling (paper, Sec. II.E)                                     #
# ------------------------------------------------------------------ #
#
# Given a target tau = delta_L(a(z_eval)), the initial amplitude is
# delta_ini = tau / G_linear(z_eval), with G_linear the linear amplification
# of the reference amplitude a_ini between a_ini and the evaluation epoch.
# Both equations are then integrated from a_ini to a(z_eval), giving
# rho = 1 + delta_NL(a(z_eval)). For EdS the mapping can be compared with
# the analytic approximation rho(tau) = (1 - tau/nu)^(-nu), nu = 21/13.

A_INI_BS = 1.0e-4    # start of the backscaling integration


def compute_G_linear(cosmo, a_ini: float = A_INI_BS, z_eval: float = 0.0) -> float:
    """
    G_linear(z_eval) = delta_L,ref(a(z_eval)) / a_ini (Eq. G_linear), where
    delta_L,ref solves the linear equation from delta = a_ini at a_ini with the
    growing-mode initial derivative.
    """
    delta_final = _integrate_l(a_ini, -np.log(1.0 + z_eval), cosmo, x_ini=np.log(a_ini),
                               meszaros_ic=True)
    return delta_final / a_ini


def solve_tau(tau: float, cosmo, G_linear: float = None,
              a_ini: float = A_INI_BS, z_eval: float = 0.0) -> dict:
    """
    Backscaling for one target tau = delta_L(a(z_eval)): delta_ini = tau/G_linear
    (Eq. delta_ini_backscaling), then the linear and nonlinear equations are
    integrated from a_ini to a(z_eval). G_linear must correspond to the same
    z_eval; it is computed if None.

    Returns {'tau', 'z_eval', 'delta_ini', 'delta_L_final', 'rho'}.
    """
    x_ini = np.log(a_ini)
    x_fin = -np.log(1.0 + z_eval)
    if G_linear is None:
        G_linear = compute_G_linear(cosmo, a_ini, z_eval=z_eval)

    delta_ini = tau / G_linear
    delta_L_final  = _integrate_l(delta_ini, x_fin, cosmo, x_ini=x_ini, meszaros_ic=True)
    delta_NL_final = _integrate_nl(delta_ini, x_fin, cosmo, x_ini=x_ini, meszaros_ic=True)

    return {"tau": float(tau), "z_eval": float(z_eval), "delta_ini": float(delta_ini),
            "delta_L_final": float(delta_L_final), "rho": float(1.0 + delta_NL_final)}


def _worker_tau(args):
    """One value of tau; returns (index, result) so that the input order can be restored."""
    idx, tau, cosmo, G_linear, a_ini, z_eval = args
    return idx, solve_tau(tau, cosmo, G_linear=G_linear, a_ini=a_ini, z_eval=z_eval)


class BackscalingSolver:
    """
    Nonlinear mapping rho(tau; z) by backscaling.

    Parameters
    ----------
    cosmo     : FlatFLRW
    n_workers : int or None. Parallel processes over the array of tau;
                None uses all cores, 1 runs serially.
    a_ini     : start of the integration (default 1e-4).
    radiation : True (default) keeps radiation in the background of any model,
                since it dominates at a_ini = 1e-4: the model's own Omega_r0 if
                it has one, otherwise Omega_r0(h). False removes it (for tests,
                e.g. analytic EdS).
    """

    def __init__(self, cosmo: FlatFLRW, n_workers: int = None,
                 a_ini: float = A_INI_BS, radiation: bool = True):
        self.radiation = radiation
        self.cosmo     = with_radiation(cosmo, radiation)
        self.n_workers = n_workers if n_workers is not None else os.cpu_count()
        self.a_ini     = a_ini
        self._G_linear_cache = {}        # {z_eval: G_linear}

    @property
    def G_linear(self) -> float:
        """G_linear at z_eval = 0."""
        return self.get_G_linear(0.0)

    def get_G_linear(self, z_eval: float = 0.0) -> float:
        """G_linear(z_eval), computed once per z_eval and cached."""
        if z_eval not in self._G_linear_cache:
            self._G_linear_cache[z_eval] = compute_G_linear(self.cosmo, self.a_ini, z_eval=z_eval)
        return self._G_linear_cache[z_eval]

    def solve(self, tau, verbose: bool = True, z_eval: float = 0.0) -> dict:
        """
        Backscaling for a scalar or an array of targets tau = delta_L(a(z_eval)).

        Returns a dict with 'tau', 'z_eval', 'delta_ini', 'delta_L_final' and
        'rho' = 1 + delta_NL(a(z_eval)): floats for a scalar tau, arrays in the
        input order otherwise.
        """
        is_scalar = np.isscalar(tau)
        tau_arr = np.atleast_1d(np.asarray(tau, dtype=float))
        n = len(tau_arr)
        G = self.get_G_linear(z_eval)

        if verbose:
            print(f"\n  Backscaling [{self.cosmo.de_model.name}]  |  a_ini={self.a_ini:.1e}"
                  f"  |  z_eval={z_eval}  |  G_linear={G:.6e}  |  {n} value(s) of tau"
                  f"  |  {self.n_workers} workers")

        args_list = [(i, t, self.cosmo, G, self.a_ini, z_eval) for i, t in enumerate(tau_arr)]
        if self.n_workers == 1 or n == 1:
            raw = [_worker_tau(a) for a in args_list]
        else:
            raw = []
            with _process_pool(self.n_workers) as ex:
                futures = [ex.submit(_worker_tau, a) for a in args_list]
                for fut in as_completed(futures):
                    raw.append(fut.result())
        raw.sort(key=lambda r: r[0])
        results = [r[1] for r in raw]

        out = {k: np.array([r[k] for r in results])
               for k in ("tau", "z_eval", "delta_ini", "delta_L_final", "rho")}
        if verbose:
            print(f"  Done: {int(np.sum(np.isfinite(out['rho'])))}/{n} finite values of rho")
        if is_scalar:
            return {k: float(v[0]) for k, v in out.items()}
        return out

    def compute_growth_factor_and_rate(self, z_array, verbose: bool = False,
                                       z_fin: float = 0.0):
        """
        D(z) normalized to D(a_ini) = 1, and f(z) = d ln D/d ln a, from one linear
        integration with dense output from a_ini to a(z_fin). z_fin must not
        exceed min(z_array).

        Returns (D, f) as arrays.
        """
        if verbose:
            print(f"  Computing D(z) by backscaling [{self.cosmo.de_model.name}]")
        z_arr = np.atleast_1d(np.asarray(z_array, dtype=float))
        x_ini = np.log(self.a_ini)
        x_fin = -np.log(1.0 + z_fin)

        dp0 = _f_ini(self.cosmo, x_ini) * self.a_ini
        sol = solve_ivp(lambda x, y: odes_linear(x, y, self.cosmo),
                        (x_ini, x_fin), [self.a_ini, dp0], method="RK45",
                        rtol=RTOL_L, atol=ATOL_L, max_step=MAX_STEP_L, dense_output=True)

        delta_ini = sol.sol(x_ini)[0]
        state = sol.sol(-np.log(1.0 + z_arr))          # (2, n): [delta, delta']
        return state[0] / delta_ini, state[1] / state[0]

    def find_tau_critical(self, tau_lo: float = 1.0, tau_hi: float = 1.70,
                          rho_threshold: float = None,
                          n_iter: int = 40, z_eval: float = 0.0,
                          method: str = None) -> float:
        """
        Critical value tau_c(z_eval) above which rho(tau) diverges, i.e. reaches
        the collapse threshold rho_threshold (default THRESHOLD). In EdS it
        equals delta_c; see the paper, Sec. V, for the comparison with
        SphericalCollapseSolver.

        method="brent": Brent's method on the collapse time, as in
        find_delta_ini. method="bisect": the original bisection on tau, with
        n_iter steps. method=None (default): ROOT_METHOD.
        """
        if rho_threshold is None:
            rho_threshold = THRESHOLD
        lo, hi = tau_lo, tau_hi
        G = self.get_G_linear(z_eval)
        method = ROOT_METHOD if method is None else method

        if method == "brent":
            x_ini, x_fin = np.log(self.a_ini), -np.log(1.0 + z_eval)
            F = lambda t: _collapse_offset(t / G, x_fin, self.cosmo, x_ini=x_ini,
                                           meszaros_ic=True, threshold=rho_threshold - 1.0)
            tau_c, _ = _brent_collapse(F, lo, hi, lambda t: t - 0.25, lambda t: t + 0.25)
            return float(tau_c)
        if method != "bisect":
            raise ValueError(f"method must be 'brent' or 'bisect', not {method!r}")

        def diverges(t):
            r = solve_tau(t, self.cosmo, G_linear=G, a_ini=self.a_ini, z_eval=z_eval)["rho"]
            return (not np.isfinite(r)) or r > rho_threshold

        while not diverges(hi):          # widen the bracket if needed
            hi += 0.25
        while diverges(lo):
            lo -= 0.25
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            if diverges(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def evolve_perturbations(self, tau: float, n_points: int = 300,
                             z_fin: float = 0.0) -> dict:
        """delta_L(a) and delta_NL(a) from a_ini to a(z_fin) for the target tau at z_fin."""
        delta_ini = tau / self.get_G_linear(z_fin)
        x_ini = np.log(self.a_ini)
        x_arr = np.linspace(x_ini, -np.log(1.0 + z_fin), n_points)
        dL_arr  = np.array([_integrate_l(delta_ini, x, self.cosmo, x_ini=x_ini, meszaros_ic=True)
                            for x in x_arr])
        dNL_arr = np.array([_integrate_nl(delta_ini, x, self.cosmo, x_ini=x_ini, meszaros_ic=True)
                            for x in x_arr])
        return {"x": x_arr, "a": np.exp(x_arr), "z": np.exp(-x_arr) - 1.0,
                "delta_L": dL_arr, "delta_NL": dNL_arr, "tau": tau, "delta_ini": delta_ini}
