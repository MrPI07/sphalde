"""
tests/convergence.py: numerical convergence tests of SPHALDE (paper, Sec. V).

Changes one numerical parameter at a time and measures how far the outputs
move from the default configuration:

  collapse (SphericalCollapseSolver): delta_c and Delta_vir at z_c = 0, 1, 3
  backscaling (BackscalingSolver):    tau_c(z=0)
  PDF (LCDM, z = 0, R = 10 Mpc/h, the most nonlinear case): P_R(rho) and the scale s
  redshift interpolation: delta_c(z) interpolated from a coarser grid

Usage (from the repository root):
    python tests/convergence.py                    # full run (about 9 min)
    python tests/convergence.py --quick            # no PDF and no z test (about 20 s)
    python tests/convergence.py --workers 6 --out convergence_results.json

The solvers pass the changed parameters to their worker processes, whatever
the multiprocessing start method (fork, spawn or forkserver).
"""
import os
import sys
import json
import time
import argparse

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from sphalde.pipeline import load_config, build_cosmo                 # noqa: E402
from sphalde.collapse import (SphericalCollapseSolver, BackscalingSolver,  # noqa: E402
                      LinearPowerSpectrum, prepare_epoch_setup, pdf_at_R,
                      default_tau_grid, default_rho_grid)
from sphalde.collapse import solver as S                                       # noqa: E402
from sphalde.collapse.esscher import moments_check                        # noqa: E402

# ---------------------------------------------------------------------------
# Variants: (name, changes in sphalde.collapse.solver, PDF options, what to recompute)
# ---------------------------------------------------------------------------
VARIANTS = [
    ("rtol_NL / 10",        {"RTOL_NL": 1e-8, "ATOL_NL": 1e-10}, {}, ("collapse", "tau_c", "pdf")),
    ("rtol_NL x 10",        {"RTOL_NL": 1e-6, "ATOL_NL": 1e-8},  {}, ("collapse", "tau_c", "pdf")),
    ("max_step_NL / 2",     {"MAX_STEP_NL": 0.025},              {}, ("collapse", "tau_c", "pdf")),
    ("rtol_L x 100",        {"RTOL_L": 1e-8, "ATOL_L": 1e-10},   {}, ("collapse", "tau_c", "pdf")),
    ("max_step_L x 2",      {"MAX_STEP_L": 0.04},                {}, ("collapse", "tau_c", "pdf")),
    ("threshold 1e7",          {"THRESHOLD": 1e7},                  {}, ("collapse", "tau_c")),
    ("threshold 1e9",          {"THRESHOLD": 1e9},                  {}, ("collapse", "tau_c")),
    ("collapse a_ini 1e-6",  {"X_INI": np.log(1e-6)},             {}, ("collapse",)),
    ("collapse a_ini 1e-8",  {"X_INI": np.log(1e-8)},             {}, ("collapse",)),
    ("turnaround 2000 pts", {"N_TURNAROUND": 2000},              {}, ("collapse",)),
    ("Brent xtol x 100",    {"BRENT_XTOL": 1e-8},                {}, ("collapse", "tau_c")),
    ("bisection (v1.1.0)",  {"ROOT_METHOD": "bisect"},           {}, ("collapse", "tau_c")),
    ("backscaling a_ini 1e-5", {}, {"a_ini_bs": 1e-5},              ("tau_c", "pdf")),
    ("tau grid 1500",     {}, {"n_tau": 1500},                    ("pdf",)),
    ("tau grid 6000",     {}, {"n_tau": 6000},                    ("pdf",)),
    ("rho grid x 2",      {}, {"rho_refine": True},               ("pdf",)),
]


def refine(x):
    """Insert the midpoint between every pair of grid points."""
    return np.sort(np.concatenate([x, 0.5*(x[1:] + x[:-1])]))


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a)/np.asarray(b) - 1.0)))


def main():
    ap = argparse.ArgumentParser(description="Numerical convergence tests of SPHALDE")
    ap.add_argument("--model", default="LCDM")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="skip the PDF and the redshift-interpolation test")
    ap.add_argument("--out", default="convergence_results.json")
    args = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, "config", "cosmology.yaml"))
    cc = cfg["cosmology"]
    Z_C = [0.0, 1.0, 3.0]
    R_PDF, Z_PDF = 10.0, 0.0
    do_pdf = not args.quick

    cosmo_c = build_cosmo(cfg, args.model, radiation=False)   # collapse: no radiation (convention)
    cosmo_b = build_cosmo(cfg, args.model, radiation=True)    # backscaling: with radiation

    def run_collapse():
        r = SphericalCollapseSolver(cosmo_c, n_workers=args.workers).compute_all(np.array(Z_C), verbose=False)
        return np.asarray(r["delta_c"]), np.asarray(r["Delta_vir"])

    def run_tau_c(a_ini_bs=cfg["pdf"]["a_ini"]):
        return BackscalingSolver(cosmo_b, n_workers=args.workers, a_ini=a_ini_bs).find_tau_critical(z_eval=Z_PDF)

    def run_pdf(a_ini_bs=cfg["pdf"]["a_ini"], n_tau=3000, rho_refine=False):
        bs = BackscalingSolver(cosmo_b, n_workers=args.workers, a_ini=a_ini_bs)
        Pk = LinearPowerSpectrum.from_symbolic(bs, bs, z_ini=cfg["pdf"]["z_ini"], sigma8=cc["sigma8"],
                                               Om_m=cc["Om_m"], h=cc["H0"]/100, n_s=cc["n_s"])
        rho = default_rho_grid()
        if rho_refine:
            rho = refine(rho)
        Rg = np.logspace(np.log10(R_PDF*rho.min()**(1/3)) - 0.5, np.log10(R_PDF*rho.max()**(1/3)) + 0.5, 400)
        st = prepare_epoch_setup(Z_PDF, bs, default_tau_grid(n=n_tau), Pk, Pk.k, Rg)
        o = pdf_at_R(st, rho, R_PDF)
        norm, mean = moments_check(o["rho"], o["P_final"])
        return {"rho": o["rho"], "P": o["P_final"], "s": float(o["scale"]), "norm": norm, "mean": mean}

    def pdf_diff(p, base):
        m = (base["rho"] >= 0.15) & (base["rho"] <= 8) & (base["P"] > 1e-3*base["P"].max())
        Pi = np.exp(np.interp(np.log(base["rho"][m]), np.log(p["rho"]), np.log(np.clip(p["P"], 1e-300, None))))
        return float(np.max(np.abs(Pi/base["P"][m] - 1.0)))

    t0 = time.time()
    print(f"Model {args.model}; default parameters: {S.get_numerics()}")
    print("Baseline ...", flush=True)
    base = {"collapse": run_collapse(), "tau_c": run_tau_c()}
    if do_pdf:
        base["pdf"] = run_pdf()
    print(f"  delta_c = {base['collapse'][0]},  Delta_vir = {base['collapse'][1]},  tau_c = {base['tau_c']:.6f}")
    if do_pdf:
        print(f"  PDF: s = {base['pdf']['s']:.6f}, int P = {base['pdf']['norm']:.8f}, <rho> = {base['pdf']['mean']:.8f}")

    rows = []
    for name, numerics, popt, parts in VARIANTS:
        if "pdf" in parts and not do_pdf and parts == ("pdf",):
            continue
        ts = time.time()
        old = S.set_numerics(**numerics)
        try:
            row = {"variant": name}
            if "collapse" in parts:
                dc, dv = run_collapse()
                row["delta_c"] = rel(dc, base["collapse"][0])
                row["Delta_vir"] = rel(dv, base["collapse"][1])
            if "tau_c" in parts:
                row["tau_c"] = rel(run_tau_c(popt.get("a_ini_bs", cfg["pdf"]["a_ini"])), base["tau_c"])
            if "pdf" in parts and do_pdf:
                p = run_pdf(**popt)
                row["P_R"] = pdf_diff(p, base["pdf"])
                row["s"] = abs(p["s"]/base["pdf"]["s"] - 1)
        finally:
            S.set_numerics(**old)
        rows.append(row)
        print(f"  {name:24s} done ({time.time()-ts:.0f} s)", flush=True)

    # Redshift interpolation: delta_c on a grid with twice the step of run.py (dN = 0.02),
    # interpolated with a cubic spline and compared with direct values at the midpoints.
    zinterp = None
    if do_pdf:
        N_coarse = np.arange(0.0, -np.log(1 + 3.0) - 1e-9, -0.02)
        N_mid = N_coarse[:-1] - 0.01
        sol = SphericalCollapseSolver(cosmo_c, n_workers=args.workers)
        dc_coarse = np.asarray(sol.compute_all(np.exp(-N_coarse) - 1, verbose=False)["delta_c"])
        dc_mid = np.asarray(sol.compute_all(np.exp(-N_mid) - 1, verbose=False)["delta_c"])
        spl = CubicSpline(N_coarse[::-1], dc_coarse[::-1])
        zinterp = rel(spl(N_mid), dc_mid)
        print("  redshift interpolation   done")

    # ---------------- table ----------------
    cols = ["delta_c", "Delta_vir", "tau_c", "P_R", "s"]
    print("\nMaximum relative difference from the default configuration")
    print(f"{'variant':26s}" + "".join(f"{c:>11s}" for c in cols))
    for r in rows:
        print(f"{r['variant']:26s}" + "".join(f"{r[c]:11.1e}" if c in r else f"{'-':>11s}" for c in cols))
    if zinterp is not None:
        print(f"\nInterpolation of delta_c(z) from dN = 0.02 (twice the default step): {zinterp:.1e}")
    print(f"\nTotal time: {time.time()-t0:.0f} s")

    out = {"model": args.model, "z_c": Z_C, "pdf": {"z": Z_PDF, "R": R_PDF} if do_pdf else None,
           "defaults": {k: v if isinstance(v, str) else float(v) for k, v in S.get_numerics().items()},
           "baseline": {"delta_c": base["collapse"][0].tolist(), "Delta_vir": base["collapse"][1].tolist(),
                        "tau_c": float(base["tau_c"]),
                        **({"s": base["pdf"]["s"], "norm": float(base["pdf"]["norm"]),
                            "mean": float(base["pdf"]["mean"])} if do_pdf else {})},
           "variants": rows, "z_interpolation": zinterp}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
