"""
tests/test_validation.py
------------------------
Fast validation tests of SPHALDE (about one minute on two cores).

    python tests/test_validation.py        # or: pytest tests/

Each test compares a code output with an analytic result or with an
independent calculation, and fails if the difference exceeds a tolerance.
"""
import os, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)          # run without installing the package

from sphalde.models import get_model
from sphalde.cosmology import FlatFLRW
from sphalde.collapse import SphericalCollapseSolver, BackscalingSolver, lognormal_test
from sphalde.mass_function import PressSchechter, SigmaFit, make_sigma, rho_m0

H0 = 67.66
EDS_DELTA_C = 3.0 / 20.0 * (12.0 * np.pi)**(2.0/3.0)    # 1.68647
EDS_DELTA_VIR = 18.0 * np.pi**2                          # 177.65


def _eds():
    """EdS as built by default (with radiation); the solvers adjust it."""
    return FlatFLRW(H0, get_model("EdS"))


def _eds_pure():
    """EdS without radiation, for comparison with analytic results."""
    return FlatFLRW(H0, get_model("EdS").set_radiation(False))


def test_eds_delta_c():
    dc = SphericalCollapseSolver(_eds(), n_workers=1).compute_delta_c(0.0)["dc"]
    assert abs(dc / EDS_DELTA_C - 1) < 2e-4, dc


def test_eds_virialization():
    s = SphericalCollapseSolver(_eds(), n_workers=1)
    v = s.compute_virialization(0.0)
    assert abs(v["y_vir"] - 0.5) < 1e-10, v
    assert abs(v["Delta_vir"] / EDS_DELTA_VIR - 1) < 1e-3, v


def test_eds_backscaling_tau_c():
    tc = BackscalingSolver(_eds(), n_workers=1, radiation=False).find_tau_critical()
    assert abs(tc / EDS_DELTA_C - 1) < 2e-4, tc


def test_eds_growth():
    bs = BackscalingSolver(_eds(), n_workers=1, radiation=False)
    z = np.array([0.0, 1.0, 5.0])
    D, f = bs.compute_growth_factor_and_rate(z)
    assert np.allclose(D / D[0], 1.0 / (1.0 + z), rtol=1e-6), D
    assert np.allclose(f, 1.0, rtol=1e-6), f


def test_wcdm_limit_is_lcdm():
    c1 = FlatFLRW(H0, get_model("LCDM"))
    c2 = FlatFLRW(H0, get_model("wCDM", w0=-1.0))
    c3 = FlatFLRW(H0, get_model("CPL", w0=-1.0, wa=0.0))
    d = [SphericalCollapseSolver(c, n_workers=1).compute_delta_c(0.5)["dc"] for c in (c1, c2, c3)]
    assert abs(d[1] - d[0]) < 1e-10 and abs(d[2] - d[0]) < 1e-10, d


def test_dynamic_model_closure():
    m = get_model("NonAbelian")
    assert abs(m.Om_m + m.Om_de + m.Om_r - 1.0) < 1e-6
    for x in (0.0, np.log(1e-2), np.log(1e-4)):
        _, _, Om, _, Ode, _ = m.cosmologic_quantities(x)
        assert abs(Om - float(m._Om_spline(x))) < 1e-3, (x, Om)
        assert abs(Ode - float(m._Ode_spline(x))) < 1e-3, (x, Ode)


def test_radiation_rule_all_models():
    """
    Radiation rule, for every model and any way of using it: models carry
    radiation by default; SphericalCollapseSolver removes it and
    BackscalingSolver guarantees it, without modifying the original model.
    """
    for name in ("EdS", "LCDM", "wCDM", "CPL", "NonAbelian"):
        c = FlatFLRW(H0, get_model(name))
        assert c.de_model.Om_r > 0.0, name
        s = SphericalCollapseSolver(c, n_workers=1)
        b = BackscalingSolver(c, n_workers=1)
        assert s.cosmo.de_model.Om_r == 0.0, name
        assert b.cosmo.de_model.Om_r > 0.0, name
        assert c.de_model.Om_r > 0.0, name             # original unchanged
        for m in (s.cosmo.de_model, b.cosmo.de_model):
            assert abs(m.Om_m + m.Om_de + m.Om_r - 1.0) < 1e-6, name
    # a model built explicitly without radiation receives it in the backscaling
    c0 = FlatFLRW(H0, get_model("LCDM", Om_r=0.0))
    assert BackscalingSolver(c0, n_workers=1).cosmo.de_model.Om_r > 0.0


def test_radiation_follows_H0_and_Neff():
    """
    Omega_r0 follows the H0 and N_eff of the configuration in every stage,
    while a model's own radiation (explicit Om_r, or evolved by NonAbelian)
    is kept.
    """
    from sphalde.pipeline import load_config, build_cosmo
    from sphalde.models import omega_r_from_h
    cfg = load_config()
    cfg["cosmology"].update(H0=73.0, N_eff=4.0)
    expected = omega_r_from_h(0.73, 4.0)
    for name in ("EdS", "LCDM", "wCDM", "CPL"):
        for rad in (True, False):
            c = build_cosmo(cfg, name, radiation=rad)
            assert abs(c.de_model.Om_r - (expected if rad else 0.0)) < 1e-15, (name, rad)
            m = BackscalingSolver(c, n_workers=1).cosmo.de_model
            assert abs(m.Om_r / expected - 1) < 1e-12, (name, rad, m.Om_r)
            assert abs(m.Om_m + m.Om_de + m.Om_r - 1.0) < 1e-12, name
    # without the pipeline: Omega_r0(h) for the H0 of FlatFLRW
    m = BackscalingSolver(FlatFLRW(73.0, get_model("LCDM")), n_workers=1).cosmo.de_model
    assert abs(m.Om_r / omega_r_from_h(0.73) - 1) < 1e-12, m.Om_r
    # the model's own radiation is kept
    m = BackscalingSolver(FlatFLRW(73.0, get_model("LCDM", Om_r=5e-5)), n_workers=1).cosmo.de_model
    assert m.Om_r == 5e-5
    na = build_cosmo(cfg, "NonAbelian", radiation=True).de_model
    assert na.owns_radiation and abs(na.Om_r - get_model("NonAbelian").Om_r) < 1e-15


def test_numerics_reach_spawned_workers():
    """set_numerics reaches worker processes started with 'spawn' (macOS, Windows)."""
    import multiprocessing as mp
    from sphalde.collapse import solver as S
    old = S.set_numerics(THRESHOLD=1.0e7, RTOL_NL=1.0e-8)
    try:
        with S._process_pool(1, mp_context=mp.get_context("spawn")) as ex:
            got = ex.submit(S.get_numerics).result()
    finally:
        S.set_numerics(**old)
    assert got["THRESHOLD"] == 1.0e7 and got["RTOL_NL"] == 1.0e-8, got


def test_collapse_event():
    """An amplitude that collapses before x_fin returns at least THRESHOLD; one that does not, less."""
    from sphalde.collapse import solver as S
    c = S.with_radiation(_eds(), False)
    dnli = S.find_delta_ini(0.0, c)["dnli"]
    assert S._integrate_nl(1.5 * dnli, 0.0, c) >= S.THRESHOLD
    assert S._integrate_nl(0.9 * dnli, 0.0, c) < S.THRESHOLD


def test_brent_matches_bisection():
    """
    Brent's method on the collapse time gives the same delta_c and tau_c as
    the original bisection (within its precision, ~1e-7) with far fewer
    nonlinear integrations.
    """
    from sphalde.collapse import solver as S
    c = S.with_radiation(FlatFLRW(H0, get_model("LCDM")), False)
    b = S.find_delta_ini(0.0, c, method="bisect")
    r = S.find_delta_ini(0.0, c)
    assert abs(r["dc"] / b["dc"] - 1) < 2e-7, (r["dc"], b["dc"])
    assert r["n_eval"] <= 16 < b["n_eval"], (r["n_eval"], b["n_eval"])
    bs = BackscalingSolver(FlatFLRW(H0, get_model("LCDM")), n_workers=1)
    tb, tr = bs.find_tau_critical(method="bisect"), bs.find_tau_critical()
    assert abs(tr / tb - 1) < 1e-9, (tr, tb)


def test_nonabelian_hubble_crosscheck():
    """
    E(a) from the dark energy density [g(a) from w_DE] against the
    independent result E(N) = exp[-int (1+q) dN], and conservation of
    Omega_m E^2 a^3 and Omega_r E^2 a^4 along the solution.
    """
    from scipy.integrate import solve_ivp, cumulative_trapezoid
    m = get_model("NonAbelian")
    ic = m._initial_conditions()
    sol = solve_ivp(m._dynamic_eq, (ic["x0"], 0.0), ic["y0"], method="RK45",
                    rtol=1e-10, atol=1e-12, dense_output=True)
    N = np.linspace(ic["x0"], 0.0, 20001)
    Y = sol.sol(N); al = m._alpha
    q = 0.5*(1 + Y[0]**2*(1 - 12*al*Y[3]**4) + Y[1]**2 - Y[2]**2 + Y[4])
    lnE = -cumulative_trapezoid(1 + q, N, initial=0.0); lnE -= lnE[-1]
    E_q = np.exp(lnE)
    E_22 = np.array([m.cosmologic_quantities(n)[0] for n in N])
    assert np.max(np.abs(E_22/E_q - 1)) < 1e-6
    Om_m = 1 - Y[0]**2*(1 + 4*al*Y[3]**4) - Y[1]**2 - Y[2]**2 - Y[4]
    for c in (Om_m*E_q**2*np.exp(3*N), Y[4]*E_q**2*np.exp(4*N)):
        assert np.max(np.abs(c/c[-1] - 1)) < 1e-6


def test_sigma_derivatives():
    Om, h = 0.3103, 0.6766
    Ob = (0.02234 / 0.14205) * Om
    for sig in (SigmaFit(Om, Ob, h), make_sigma("pk", Om, Ob, h)):
        M = np.array([1e12, 1e14, 1e16]); e = 1e-4
        num = (np.log(sig.sigma0(M*np.exp(e))) - np.log(sig.sigma0(M*np.exp(-e)))) / (2*e)
        assert np.allclose(sig.dlnsigma_dlnM(M), num, rtol=1e-5), sig.method


def test_press_schechter_mass_fraction():
    from scipy.special import erfc
    from scipy.integrate import quad
    c = FlatFLRW(H0, get_model("LCDM"))
    z = np.array([0.0, 1.0, 2.0, 3.0]); dc = np.full(4, EDS_DELTA_C)
    ps = PressSchechter(c, z, dc, 1.0/(1.0+z), sigma_method="pk")
    M1, M2 = 1e12, 1e15
    num = quad(lambda u: np.exp(2*u) * ps.dndM(np.exp(u), EDS_DELTA_C, 1.0) / rho_m0(c.Om_m),
               np.log(M1), np.log(M2), epsrel=1e-9)[0]
    nu = lambda M: EDS_DELTA_C / ps.sigma.sigma0(M)
    ana = erfc(nu(M1)/np.sqrt(2)) - erfc(nu(M2)/np.sqrt(2))
    assert abs(num / ana - 1) < 1e-6, (num, ana)


def test_volume_element_eds():
    z = np.array([0.0, 1.0, 2.0, 3.0])
    ps = PressSchechter(_eds_pure(), z, np.full(4, EDS_DELTA_C), 1.0/(1.0+z))
    DH = 2997.92458
    for zz in (0.5, 1.0, 3.0):
        r = 2*DH*(1 - 1/np.sqrt(1+zz))
        assert abs(ps.comoving_volume_element(zz) / (DH*r**2/(1+zz)**1.5) - 1) < 1e-6


def test_lognormal_pdf_pipeline():
    r = lognormal_test(sigma2=0.5)                       # rescaling (default)
    assert r["max_rel_err"] < 1e-4, r["max_rel_err"]
    assert abs(r["scale"] - 1) < 1e-5, r["scale"]
    assert abs(r["norm"] - 1) < 1e-6 and abs(r["mean"] - 1) < 1e-6
    r = lognormal_test(sigma2=0.5, normalization="esscher")
    assert r["max_rel_err"] < 1e-4, r["max_rel_err"]
    assert abs(r["c_star"]) < 1e-5, r["c_star"]
    assert abs(r["norm"] - 1) < 1e-8 and abs(r["mean"] - 1) < 1e-8


def test_cpl_default_is_desi():
    """Default CPL: DESI DR2 BAO + CMB + DES-Y5 best fit."""
    m = get_model("CPL")
    assert (m.w0, m.wa) == (-0.752, -0.86)


def test_nonabelian_initial_conditions():
    """omega_i defaults to 0, can be changed, and a failed integration raises a clear error."""
    from sphalde.models.nonabelian import NonAbelian
    assert NonAbelian()._omega_i == 0.0
    m0 = NonAbelian()
    assert m0.a_spline_max >= 9.99 and abs(m0.w_z(-0.9) + 1) < 0.01   # w_DE down to 1 + z = 0.1
    assert np.isnan(m0.w_z(-0.95))                       # no extrapolation beyond a_max
    import warnings
    with warnings.catch_warnings():                      # 3e-27 stops at a ~ 1.8 (expected warning)
        warnings.simplefilter("ignore")
        m = get_model("NonAbelian", omega_i=3e-27)      # omega = m^2/H^2 (Guarnizo et al.)
    assert m._omega_i == 3e-27 and abs(m.Om_m + m.Om_de + m.Om_r - 1) < 1e-8
    assert abs(m.w(0.0) - m0.w(0.0)) > 0.1               # the mass term changes w_DE
    # comparison option: the Mathematica notebook of Guarnizo et al. (Fig. 12)
    mm = NonAbelian(omega_i=3e-27, mass_force=False, N_ini=-19.0)
    assert abs(mm.w_z(-0.9) + 0.80) < 0.01 and abs(mm.Om_m - 0.304) < 0.005
    try:
        NonAbelian(omega_i=1e-26)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a failed background integration should raise RuntimeError")


def test_packaged_config():
    """The configuration shipped with the package equals config/cosmology.yaml and loads."""
    from sphalde.pipeline import default_config_path, load_config
    with open(default_config_path()) as f1, open(os.path.join(ROOT, "config", "cosmology.yaml")) as f2:
        assert f1.read() == f2.read(), "update sphalde/data/cosmology.yaml"
    cfg = load_config()
    cpl = [m for m in cfg["models"] if m["name"] == "CPL"][0]
    assert cpl["params"] == {"w0": -0.752, "wa": -0.86}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {name}: {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
