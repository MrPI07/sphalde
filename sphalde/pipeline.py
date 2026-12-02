"""
sphalde/pipeline.py
-------------------
SPHALDE driver: background, spherical collapse, halo statistics and the
LDT density PDF for one or several dark energy models.

Every stage reads its settings from a YAML configuration file (the default
one ships with the package; write a copy with `sphalde --write-config`);
the command line overrides the most common ones. The same functions can be
used from Python or a notebook:

    from sphalde.pipeline import load_config, run, run_model
    results = run(load_config())                 # all models in the config
    res = run_model(load_config(), "CPL", {"w0": -0.752, "wa": -0.86})

Command line (after `pip install sphalde`; `python run.py` from a clone of
the repository is equivalent)
------------
    sphalde                                        # everything in the config
    sphalde --write-config my_config.yaml          # copy the default config
    sphalde --config my_config.yaml
    sphalde --models LCDM CPL --tasks collapse halos
    sphalde --models CPL --param CPL.w0=-0.752 --param CPL.wa=-0.86
    sphalde --models wCDM --w0 -0.8                # shortcut for w0/wa
    sphalde --models NonAbelian --omega-i 5e-29    # shortcut for NonAbelian.omega_i
    sphalde --tasks pdf --pdf-z 0 1 --pdf-R 10 20
    sphalde --quick                                # coarse grids (testing)
    sphalde --list-models

Outputs (in output.dir/<label>/ for each model, plus comparison plots in
output.dir/ when several models are run):
    background.dat, collapse.dat, hmf_<MF>.dat, counts_<MF>.dat,
    mapping_z<z>.dat, pdf_z<z>_R<R>.dat, pdf_summary.dat, *.png
    output.dir/run_summary.json  (configuration, sigma8, timings, versions)
"""
import sys, os, json, time, argparse, inspect, platform, warnings, shutil
from copy import deepcopy
from importlib import resources

import numpy as np
import yaml

from sphalde.models import get_model, ALL_MODELS
from sphalde.models.base_model import omega_r_from_h, DarkEnergyModel
from sphalde.models.dynamic_base import DynamicDEModel
from sphalde.cosmology.background import FlatFLRW
from sphalde.collapse.solver import SphericalCollapseSolver, BackscalingSolver, find_delta_ini
from sphalde.collapse.power_spectrum import LinearPowerSpectrum
from sphalde.collapse.pdf_ldt_analytic import (
    prepare_epoch_setup, pdf_at_R, default_tau_grid, default_rho_grid,
)
from sphalde.collapse.esscher import moments_check
from sphalde.mass_function import MASS_FUNCTIONS, make_sigma

TASKS = ("background", "collapse", "halos", "pdf")


# ================================================================== #
#  CONFIGURATION                                                      #
# ================================================================== #

DEFAULTS = {
    "cosmology": {"H0": 67.66, "Om_m": 0.3103, "sigma8": 0.8083,
                  "n_s": 0.9665, "radiation": True, "N_eff": 3.046},
    "models": [{"name": "LCDM"}],
    "tasks": ["background", "collapse", "halos"],
    "n_workers": None,
    "collapse": {"z_max": 10.4, "dlna": 0.01, "meszaros_ic": True, "radiation": False},
    "halos": {"mass_functions": ["PS", "ST"], "sigma_method": "pk",
              "sigma8_normalization": "delta_c_ratio",
              "mass_bins": [[1e13, 1e14], [1e14, 1e15], [1e15, 1e16]],
              "M_inf_limits": [1e13, 1e14, 1e15], "M_max": 1e16,
              "z_max_counts": 4.0, "dndM_redshifts": [0.0, 0.5, 1.0, 2.0],
              "dndM_mass_range": [1e12, 1e16, 200]},
    "pdf": {"z_eval": [0.0], "radii": [10.0], "a_ini": 1e-4, "z_ini": 19.0,
            "pk_source": "symbolic", "margin": 0.999, "radiation": True},
    "output": {"dir": "outputs", "save_data": True, "plots": True},
}


def _merge(base, new):
    out = deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _version() -> str:
    from sphalde import __version__
    return __version__


def default_config_path() -> str:
    """Path of the default configuration file shipped with the package."""
    return str(resources.files("sphalde").joinpath("data", "cosmology.yaml"))


def load_config(path: str = None) -> dict:
    """Read the YAML file (default: the one shipped with the package) and fill missing keys with DEFAULTS."""
    if path is None:
        path = default_config_path()
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    # compatibility with the old format: model: {name, params}
    if "models" not in cfg and "model" in cfg:
        cfg["models"] = [cfg.pop("model")]
    return _numeric(_merge(DEFAULTS, cfg))


def _numeric(obj):
    """PyYAML reads '1.0e13' (no sign in the exponent) as a string: convert."""
    if isinstance(obj, dict):
        return {k: _numeric(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_numeric(v) for v in obj]
    if isinstance(obj, str):
        try:
            return float(obj) if any(c in obj for c in ".eE") and obj[0] in "+-.0123456789" else obj
        except ValueError:
            return obj
    return obj


def model_label(name: str, params: dict = None) -> str:
    """LCDM, CPL_w0-0.9_wa0.3, ... (safe for file names)."""
    if not params:
        return name
    return name + "_" + "_".join(f"{k}{v:g}" if isinstance(v, (int, float)) else f"{k}{v}"
                                 for k, v in sorted(params.items()))


def build_model(config: dict, name: str, params: dict = None, radiation: bool = None):
    """
    Instantiate a model and set its radiation.

    Om_m from the configuration is injected into every constructor that
    accepts it (explicit model params take precedence); Om_de follows from
    flatness in the base class. Every model carries radiation by default;
    it is then set with model.set_radiation(), which works for ANY model,
    whether or not its constructor accepts Om_r. The solvers apply the
    same rule again (SphericalCollapseSolver removes radiation,
    BackscalingSolver guarantees it), so it also holds outside run.py:

      radiation=False -> Omega_r0 = 0 (its share goes to Omega_DE0)
      radiation=True  -> the model's own Omega_r0 if it has one (dynamical
                         models that evolve it, e.g. NonAbelian), otherwise
                         Omega_r0 from T_CMB and N_eff
      radiation=None  -> cosmology.radiation

    Each stage passes its own setting (see stage_radiation).
    """
    params = dict(params or {})
    cls = ALL_MODELS[name]
    accepted = inspect.signature(cls.__init__).parameters
    cc = config["cosmology"]
    rad = cc.get("radiation", True) if radiation is None else radiation
    Om_m = params.get("Om_m", cc["Om_m"])
    inject = {"Om_m": Om_m}
    for key, val in inject.items():
        if key in accepted and key not in params:
            params[key] = val
    model = get_model(name, **params)

    own_bg = type(model).cosmologic_quantities not in (
        DarkEnergyModel.cosmologic_quantities, DynamicDEModel.cosmologic_quantities)
    if own_bg:
        warnings.warn(f"{name} overrides cosmologic_quantities: check that it uses "
                      "self.Om_r so that the radiation setting is applied", stacklevel=2)
    Om_r = omega_r_from_h(cc["H0"] / 100.0, cc.get("N_eff", 3.046))
    return model.set_radiation(bool(rad), Om_r)


def build_cosmo(config: dict, name: str = None, params: dict = None,
                radiation: bool = None) -> FlatFLRW:
    if name is None:
        name, params = config["models"][0]["name"], config["models"][0].get("params")
    return FlatFLRW(H0=config["cosmology"]["H0"],
                    de_model=build_model(config, name, params, radiation))


def stage_radiation(config: dict, stage: str) -> bool:
    """
    Radiation setting of each stage:
      background -> cosmology.radiation
      collapse   -> collapse.radiation (default False: standard convention for
                    delta_c and halo statistics, delta_c -> EdS at high z;
                    applied to EVERY model, dynamical ones included)
      pdf        -> pdf.radiation (default True: radiation dominates at the
                    backscaling a_ini = 1e-4; applied to EVERY model, also
                    those whose constructor does not accept Om_r)
    cosmology.radiation = False switches it off everywhere.
    """
    if not config["cosmology"].get("radiation", True):
        return False
    if stage == "collapse":
        return bool(config["collapse"].get("radiation", False))
    if stage == "pdf":
        return bool(config["pdf"].get("radiation", True))
    return True


def collapse_z_grid(config: dict) -> np.ndarray:
    """Collapse redshifts, uniform in ln a from z=0 to z_max (as in the C++ loop)."""
    c = config["collapse"]
    x = np.arange(0.0, -np.log(1.0 + c["z_max"]) - 1e-12, -c["dlna"])
    return np.exp(-x) - 1.0


# ================================================================== #
#  STAGES                                                             #
# ================================================================== #

def stage_background(cosmo: FlatFLRW, z_max: float = 20.0, n: int = 600) -> dict:
    zp1 = np.logspace(-1, np.log10(1.0 + z_max), n)      # includes the future
    x = -np.log(zp1)
    q = np.array([cosmo.cosmologic_quantities(xi) for xi in x])
    return {"z": zp1 - 1.0, "E": q[:, 0], "w": q[:, 1], "Om_m": q[:, 2],
            "Om_r": q[:, 3], "Om_de": q[:, 4], "g": q[:, 5]}


def stage_collapse(cosmo, config, n_workers, verbose=True) -> dict:
    z = collapse_z_grid(config)
    rad = stage_radiation(config, "collapse")
    solver = SphericalCollapseSolver(cosmo, n_workers=n_workers,
                                     meszaros_ic=config["collapse"]["meszaros_ic"],
                                     radiation=rad)
    res = solver.compute_all(z, verbose=verbose)
    # growth rate f = dln D/dln a from one dense linear integration
    bs = BackscalingSolver(cosmo, n_workers=1, a_ini=config["pdf"]["a_ini"], radiation=rad)
    _, f = bs.compute_growth_factor_and_rate(z)
    res["f"] = f
    res["a"] = 1.0 / (1.0 + z)
    res["D_over_a"] = res["D"] * (1.0 + z)
    return res


_DC_LCDM_CACHE = {}


def delta_c_lcdm0(config) -> float:
    """delta_c(z=0) of the reference LCDM model with the same Om_m and Om_r."""
    cc = config["cosmology"]
    rad = stage_radiation(config, "collapse")
    key = (cc["Om_m"], rad, cc["H0"], config["collapse"]["meszaros_ic"])
    if key not in _DC_LCDM_CACHE:
        ref = build_cosmo(config, "LCDM", radiation=rad)
        _DC_LCDM_CACHE[key] = SphericalCollapseSolver(
            ref, n_workers=1, meszaros_ic=config["collapse"]["meszaros_ic"],
            radiation=rad).compute_delta_c(0.0)["dc"]
    return _DC_LCDM_CACHE[key]


def model_sigma8(config, dc0_model: float) -> float:
    s8 = config["cosmology"]["sigma8"]
    norm = config["halos"]["sigma8_normalization"]
    if norm == "fixed":
        return s8
    if norm == "delta_c_ratio":
        return s8 * dc0_model / delta_c_lcdm0(config)
    raise ValueError(f"sigma8_normalization '{norm}' not recognised")


def stage_halos(cosmo, coll, config, verbose=True) -> dict:
    ch = config["halos"]
    z = coll["z"]
    s8 = model_sigma8(config, coll["delta_c"][0])
    m = cosmo.de_model
    sigma = make_sigma(ch["sigma_method"], m.Om_m, m.Om_b, cosmo.H0 / 100.0,
                       s8, config["cosmology"]["n_s"])
    bins = [(float(a), float(b)) for a, b in ch["mass_bins"]]
    M_mins = [float(v) for v in ch["M_inf_limits"]]
    M_max = float(ch["M_max"])
    z_cnt = z[(z > 0) & (z <= ch["z_max_counts"] + 1e-9)]
    Mlo, Mhi, nM = ch["dndM_mass_range"]
    M_arr = np.logspace(np.log10(float(Mlo)), np.log10(float(Mhi)), int(nM))

    out = {"sigma8": s8, "M": M_arr, "z_dndM": np.asarray(ch["dndM_redshifts"], float),
           "z_counts": z_cnt}
    for mf_name in ch["mass_functions"]:
        t0 = time.time()
        MF = MASS_FUNCTIONS[mf_name](cosmo, z, coll["delta_c"], coll["D"], sigma=sigma)
        dndM = np.array([MF.dndM_z(M_arr, zz) for zz in out["z_dndM"]])
        Nbin = np.array([MF.N_bin(zz, bins) for zz in z_cnt])
        Ninf = MF.N_cumulative(z_cnt, M_mins, M_max)
        out[mf_name] = {"dndM": dndM, "N_bin": Nbin, "N_inf": Ninf}
        if verbose:
            print(f"    {mf_name}: dn/dM, N_bin, N(>M) in {time.time()-t0:.1f}s")
    return out


def reference_lcdm_bs(config, n_workers):
    ref = build_cosmo(config, "LCDM", radiation=stage_radiation(config, "pdf"))
    return BackscalingSolver(ref, n_workers=n_workers, a_ini=config["pdf"]["a_ini"],
                             radiation=stage_radiation(config, "pdf"))


def stage_pdf(cosmo, config, n_workers, quick=False, verbose=True, bs_lcdm=None) -> dict:
    cp = config["pdf"]
    bs = BackscalingSolver(cosmo, n_workers=n_workers, a_ini=cp["a_ini"],
                           radiation=stage_radiation(config, "pdf"))
    bs_ref = bs_lcdm if bs_lcdm is not None else reference_lcdm_bs(config, n_workers)
    cc = config["cosmology"]
    if cp["pk_source"] == "class":
        from sphalde.collapse.class_pk import init_class, class_params
        m_ref = build_model(config, "LCDM")
        params = class_params(cc["H0"], cc["Om_m"], m_ref.Om_b, cc["n_s"], cc["sigma8"],
                              z_max_pk=cp["z_ini"], N_ur=cc.get("N_eff", 3.046))
        Pk = LinearPowerSpectrum.from_class(init_class(params, verbose=False), bs, cp["z_ini"])
    else:
        Pk = LinearPowerSpectrum.from_symbolic(
            bs, bs_ref, z_ini=cp["z_ini"], sigma8=cc["sigma8"], Om_m=cc["Om_m"],
            h=cc["H0"] / 100.0, n_s=cc["n_s"])

    tau_grid = default_tau_grid()
    rho = default_rho_grid()
    if quick:
        tau_grid = tau_grid[::3]
        rho = rho[::4]
    radii = [float(r) for r in cp["radii"]]
    Rg = np.logspace(np.log10(min(radii) * rho.min()**(1/3)) - 0.5,
                     np.log10(max(radii) * rho.max()**(1/3)) + 0.5, 400)

    out = {"mapping": {}, "pdf": {}, "summary": []}
    for zev in cp["z_eval"]:
        t0 = time.time()
        setup = prepare_epoch_setup(float(zev), bs, tau_grid, Pk, Pk.k, Rg,
                                    margin=cp["margin"], verbose=False)
        out["mapping"][float(zev)] = setup["mapping"]
        out.setdefault("tau_c", {})[float(zev)] = setup["tau_c"]
        for R in radii:
            r = pdf_at_R(setup, rho, R, normalization=cp.get("normalization", "rescale"))
            norm, mean = moments_check(r["rho"], r["P_final"])
            out["pdf"][(float(zev), R)] = r
            npar = r["scale"] if r["normalization"] == "rescale" else r["c_star"]
            out["summary"].append([float(zev), R, r["C"], npar, norm, mean])
        if verbose:
            print(f"    PDF z={zev}: {len(radii)} radii in {time.time()-t0:.1f}s")
    out["summary"] = np.array(out["summary"])
    return out


# ================================================================== #
#  OUTPUT                                                             #
# ================================================================== #

def _save(path, cols, header):
    np.savetxt(path, np.column_stack(cols), header=header, fmt="%.10e")


def save_results(res: dict, outdir: str, config: dict):
    os.makedirs(outdir, exist_ok=True)
    if "background" in res:
        b = res["background"]
        _save(os.path.join(outdir, "background.dat"),
              [b[k] for k in ("z", "E", "w", "Om_m", "Om_r", "Om_de", "g")],
              "z  E(z)  w_DE  Omega_m  Omega_r  Omega_DE  g_DE")
    if "collapse" in res:
        c = res["collapse"]
        _save(os.path.join(outdir, "collapse.dat"),
              [c[k] for k in ("z", "delta_c", "D", "f", "D_over_a", "Delta_vir", "y_vir")],
              "z  delta_c  D(z)[D(0)=1]  f(z)  D/a  Delta_vir  y_vir")
    if "halos" in res:
        h = res["halos"]
        ch = config["halos"]
        for mf in ch["mass_functions"]:
            d = h[mf]
            _save(os.path.join(outdir, f"hmf_{mf}.dat"), [h["M"]] + list(d["dndM"]),
                  f"sigma8 = {h['sigma8']:.6f}   units: M [h^-1 Msun], dn/dM [(h^-1 Mpc)^-3 (h^-1 Msun)^-1]\n"
                  "M  " + "  ".join(f"dndM_z{z:g}" for z in h["z_dndM"]))
            hb = ["Nbin_%.0e_%.0e" % tuple(b) for b in ch["mass_bins"]]
            hi = ["N_gt_%.0e" % m for m in ch["M_inf_limits"]]
            _save(os.path.join(outdir, f"counts_{mf}.dat"),
                  [h["z_counts"]] + list(d["N_bin"].T) + list(d["N_inf"].T),
                  "full-sky counts: N_bin = dN/dz, N_gt = N(<z, M>M_inf)\nz  " + "  ".join(hb + hi))
    if "pdf" in res:
        p = res["pdf"]
        for zev, mp in p["mapping"].items():
            if mp is not None:
                _save(os.path.join(outdir, f"mapping_z{zev:g}.dat"),
                      [mp["tau"], mp["rho"], mp["delta_ini"]], "tau  rho  delta_ini")
        for (zev, R), r in p["pdf"].items():
            _save(os.path.join(outdir, f"pdf_z{zev:g}_R{R:g}.dat"),
                  [r["rho"], r["P_final"], r["Psi"]], "rho  P_R(rho)  Psi_R(rho)")
        _save(os.path.join(outdir, "pdf_summary.dat"), list(p["summary"].T),
              "z  R[h^-1 Mpc]  sigma2_L(R)  scale_or_c_star  int_P  mean_rho")


# ================================================================== #
#  PLOTS                                                              #
# ================================================================== #

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_model(res: dict, outdir: str, label: str):
    plt = _plt()
    if "collapse" in res or "background" in res:
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        fig.suptitle(label)
        if "background" in res:
            b = res["background"]
            ax[0, 0].semilogx(1 + b["z"], b["w"]); ax[0, 0].set_ylabel(r"$w_{\rm DE}$")
            for k, s in (("Om_m", r"$\Omega_m$"), ("Om_de", r"$\Omega_{\rm DE}$"), ("Om_r", r"$\Omega_r$")):
                ax[0, 1].semilogx(1 + b["z"], b[k], label=s)
            ax[0, 1].legend(); ax[0, 0].set_xlabel("1+z"); ax[0, 1].set_xlabel("1+z")
        if "collapse" in res:
            c = res["collapse"]
            for a, k, s, ref in ((ax[0, 2], "delta_c", r"$\delta_c$", 1.68647),
                                 (ax[1, 0], "D_over_a", r"$D/a$", 1.0),
                                 (ax[1, 1], "Delta_vir", r"$\Delta_{\rm vir}$", 18*np.pi**2),
                                 (ax[1, 2], "f", r"$f=d\ln D/d\ln a$", 1.0)):
                a.plot(c["z"], c[k]); a.axhline(ref, ls="--", c="gray", lw=0.8)
                a.set_ylabel(s); a.set_xlabel("z")
        for a in ax.flat:
            a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "collapse.png"), dpi=130); plt.close(fig)

    if "halos" in res:
        h = res["halos"]
        mfs = [k for k in MASS_FUNCTIONS if k in h]
        fig, ax = plt.subplots(len(mfs), 3, figsize=(15, 4.5*len(mfs)), squeeze=False)
        for i, mf in enumerate(mfs):
            for j, z in enumerate(h["z_dndM"]):
                ax[i, 0].loglog(h["M"], h["M"] * h[mf]["dndM"][j], label=f"z={z:g}")
            ax[i, 0].set_ylabel(r"$dn/d\ln M\ [h^3{\rm Mpc}^{-3}]$"); ax[i, 0].legend()
            ax[i, 0].set_ylim(1e-12, None); ax[i, 0].set_title(f"{mf}, $\\sigma_8$={h['sigma8']:.4f}")
            ax[i, 1].semilogy(h["z_counts"], h[mf]["N_bin"]); ax[i, 1].set_ylabel(r"$dN/dz$ (full sky)")
            ax[i, 2].semilogy(h["z_counts"], h[mf]["N_inf"]); ax[i, 2].set_ylabel(r"$N(<z, >M_{\rm inf})$")
            for a in ax[i]:
                a.grid(alpha=0.3)
            ax[i, 0].set_xlabel(r"$M\ [h^{-1}M_\odot]$"); ax[i, 1].set_xlabel("z"); ax[i, 2].set_xlabel("z")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "halos.png"), dpi=130); plt.close(fig)

    if "pdf" in res:
        p = res["pdf"]
        zs = sorted({k[0] for k in p["pdf"]})
        fig, ax = plt.subplots(1, len(zs), figsize=(6*len(zs), 4.5), squeeze=False)
        for i, z in enumerate(zs):
            for (zz, R), r in sorted(p["pdf"].items()):
                if zz == z:
                    ax[0, i].semilogx(r["rho"], r["P_final"], label=f"R={R:g}")
            ax[0, i].set_title(f"z={z:g}"); ax[0, i].set_xlabel(r"$\rho$")
            ax[0, i].set_ylabel(r"$P_R(\rho)$"); ax[0, i].legend(); ax[0, i].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "pdf.png"), dpi=130); plt.close(fig)


def plot_comparison(all_res: dict, outdir: str):
    """Ratios to the first model (or LCDM if present)."""
    plt = _plt()
    labels = list(all_res)
    ref = "LCDM" if "LCDM" in all_res else labels[0]
    R0 = all_res[ref]
    if all("collapse" in r for r in all_res.values()):
        fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
        for lab in labels:
            c = all_res[lab]["collapse"]
            ax[0].plot(c["z"], c["delta_c"], label=lab)
            ax[1].plot(c["z"], c["D_over_a"], label=lab)
            ax[2].plot(c["z"], c["Delta_vir"], label=lab)
            if "background" in all_res[lab]:
                b = all_res[lab]["background"]; m = b["z"] <= 10
                ax[3].plot(b["z"][m], b["w"][m], label=lab)
        for a, s in zip(ax, (r"$\delta_c$", r"$D/a$", r"$\Delta_{\rm vir}$", r"$w_{\rm DE}$")):
            a.set_ylabel(s); a.set_xlabel("z"); a.grid(alpha=0.3); a.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "comparison_collapse.png"), dpi=130); plt.close(fig)
    if all("halos" in r for r in all_res.values()):
        mfs = [k for k in MASS_FUNCTIONS if k in R0["halos"]]
        fig, ax = plt.subplots(1, len(mfs) + 1, figsize=(6*(len(mfs)+1), 4.3))
        h0 = R0["halos"]
        # z=0 is uninformative with sigma8_normalization=delta_c_ratio
        # (equal abundance today by construction): show z closest to 1
        jz = int(np.argmin(np.abs(h0["z_dndM"] - 1.0)))
        for lab in labels:
            h = all_res[lab]["halos"]
            for i, mf in enumerate(mfs):
                ax[i].semilogx(h["M"], h[mf]["dndM"][jz] / h0[mf]["dndM"][jz], label=lab)
            ax[-1].plot(h["z_counts"], h[mfs[0]]["N_inf"][:, 1] / h0[mfs[0]]["N_inf"][:, 1], label=lab)
        for i, mf in enumerate(mfs):
            ax[i].set_title(f"{mf}, z={h0['z_dndM'][jz]:g}"); ax[i].set_ylabel(f"dn/dM / {ref}")
            ax[i].set_xlabel(r"$M\ [h^{-1}M_\odot]$")
        ax[-1].set_ylabel(f"N(>M_inf[1]) / {ref}  ({mfs[0]})"); ax[-1].set_xlabel("z")
        for a in ax:
            a.grid(alpha=0.3); a.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "comparison_halos.png"), dpi=130); plt.close(fig)
    if all("pdf" in r for r in all_res.values()):
        keys = sorted(R0["pdf"]["pdf"])
        k0 = keys[0]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
        r0 = R0["pdf"]["pdf"][k0]
        for lab in labels:
            r = all_res[lab]["pdf"]["pdf"][k0]
            ax[0].semilogx(r["rho"], r["P_final"], label=lab)
            Pi = np.interp(r0["rho"], r["rho"], r["P_final"])
            ax[1].semilogx(r0["rho"], 100 * (Pi / r0["P_final"] - 1), label=lab)
        ax[0].set_ylabel(r"$P_R(\rho)$"); ax[1].set_ylabel(f"% difference vs {ref}")
        for a in ax:
            a.set_xlabel(r"$\rho$"); a.grid(alpha=0.3); a.legend(fontsize=8)
        ax[0].set_title(f"z={k0[0]:g}, R={k0[1]:g}")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "comparison_pdf.png"), dpi=130); plt.close(fig)


# ================================================================== #
#  DRIVERS                                                            #
# ================================================================== #

def _resolve_tasks(tasks):
    tasks = [t for t in TASKS if t in set(tasks)]
    if "halos" in tasks and "collapse" not in tasks:
        tasks.insert(tasks.index("halos"), "collapse")
    return tasks


def run_model(config: dict, name: str, params: dict = None, tasks=None,
              quick: bool = False, verbose: bool = True, bs_lcdm=None) -> dict:
    """Run the requested stages for one model and return a dict of results."""
    tasks = _resolve_tasks(tasks or config["tasks"])
    n_workers = config.get("n_workers")
    # one background per stage: radiation can differ (see stage_radiation)
    cosmo = build_cosmo(config, name, params, stage_radiation(config, "background"))
    cosmo_coll = build_cosmo(config, name, params, stage_radiation(config, "collapse"))
    cosmo_pdf = build_cosmo(config, name, params, stage_radiation(config, "pdf"))
    label = model_label(name, params)
    m = cosmo.de_model
    if verbose:
        print(f"\n{'='*64}\n  {label}:  Om_m={m.Om_m:.5f}  Om_de={m.Om_de:.5f}  "
              f"Om_r={m.Om_r:.3e}  w0={m.w(0.0):.4f}\n"
              f"  Om_r in collapse/halos = {cosmo_coll.de_model.Om_r:.3e},  "
              f"in PDF = {cosmo_pdf.de_model.Om_r:.3e}\n{'='*64}")
    res = {"label": label, "name": name, "params": params or {},
           "Om_m": m.Om_m, "Om_de": m.Om_de, "Om_r": m.Om_r, "timing": {}}
    t_all = time.time()
    if "background" in tasks:
        t0 = time.time(); res["background"] = stage_background(cosmo)
        res["timing"]["background"] = time.time() - t0
    if "collapse" in tasks:
        t0 = time.time(); res["collapse"] = stage_collapse(cosmo_coll, config, n_workers, verbose)
        res["timing"]["collapse"] = time.time() - t0
    if "halos" in tasks:
        t0 = time.time(); res["halos"] = stage_halos(cosmo_coll, res["collapse"], config, verbose)
        res["timing"]["halos"] = time.time() - t0
    if "pdf" in tasks:
        t0 = time.time()
        res["pdf"] = stage_pdf(cosmo_pdf, config, n_workers, quick, verbose, bs_lcdm)
        res["timing"]["pdf"] = time.time() - t0
    res["timing"]["total"] = time.time() - t_all

    out = config["output"]
    mdir = os.path.join(out["dir"], label)
    if out["save_data"]:
        save_results(res, mdir, config)
    if out["plots"]:
        os.makedirs(mdir, exist_ok=True)
        plot_model(res, mdir, label)
    if verbose:
        print("  timings [s]: " + ", ".join(f"{k}={v:.1f}" for k, v in res["timing"].items()))
    return res


def run(config: dict = None, models=None, tasks=None, quick: bool = False,
        verbose: bool = True) -> dict:
    """
    Run every model in `models` (default: config["models"]).
    Returns {label: results}. Writes run_summary.json and comparison plots.
    """
    config = config or load_config()
    models = models or config["models"]
    tasks = _resolve_tasks(tasks or config["tasks"])
    if quick:
        config = deepcopy(config)
        config["collapse"]["dlna"] = max(config["collapse"]["dlna"], 0.05)
    os.makedirs(config["output"]["dir"], exist_ok=True)

    bs_lcdm = reference_lcdm_bs(config, config.get("n_workers")) if "pdf" in tasks else None
    all_res = {}
    for mc in models:
        r = run_model(config, mc["name"], mc.get("params"), tasks, quick, verbose, bs_lcdm)
        all_res[r["label"]] = r

    if len(all_res) > 1 and config["output"]["plots"]:
        plot_comparison(all_res, config["output"]["dir"])

    summary = {
        "config": config, "tasks": tasks, "quick": quick,
        "radiation": {st: stage_radiation(config, st) for st in ("background", "collapse", "pdf")},
        "models": {lab: {"name": r["name"], "params": r["params"], "Om_m": r["Om_m"],
                         "Om_de": r["Om_de"], "Om_r": r["Om_r"], "timing_s": r["timing"],
                         "delta_c0": float(r["collapse"]["delta_c"][0]) if "collapse" in r else None,
                         "Delta_vir0": float(r["collapse"]["Delta_vir"][0]) if "collapse" in r else None,
                         "sigma8": r["halos"]["sigma8"] if "halos" in r else None}
                   for lab, r in all_res.items()},
        "environment": {"sphalde": __import__("sphalde").__version__,
                        "python": platform.python_version(), "numpy": np.__version__,
                        "scipy": __import__("scipy").__version__,
                        "n_workers": config.get("n_workers") or os.cpu_count()},
    }
    with open(os.path.join(config["output"]["dir"], "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    if verbose:
        print(f"\n  Results in: {os.path.abspath(config['output']['dir'])}")
    return all_res


# backwards compatibility with the old API
def run_multiple(model_list, config=None, **kw):
    return run(config, models=model_list, verbose=kw.get("verbose", True))


# ================================================================== #
#  CLI                                                                #
# ================================================================== #

def _parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="SPHALDE: spherical collapse, halo statistics and LDT density PDF",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("Outputs")[0])
    p.add_argument("--config", default=None,
                   help="YAML configuration file (default: the one shipped with the package)")
    p.add_argument("--write-config", metavar="PATH",
                   help="write a copy of the default configuration file to PATH and exit")
    p.add_argument("--models", nargs="+", metavar="MODEL",
                   help="models to run (default: those in the config)")
    p.add_argument("--param", action="append", default=[], metavar="MODEL.KEY=VALUE",
                   help="model parameter, e.g. --param CPL.w0=-0.752 (repeatable)")
    p.add_argument("--w0", type=float, help="shortcut: w0 for wCDM/CPL")
    p.add_argument("--wa", type=float, help="shortcut: wa for CPL")
    p.add_argument("--omega-i", type=float, dest="omega_i",
                   help="shortcut: initial omega = m^2/H^2 (mass term) for NonAbelian")
    p.add_argument("--tasks", nargs="+", choices=TASKS, help="stages to run")
    p.add_argument("--mf", nargs="+", choices=list(MASS_FUNCTIONS), help="mass functions")
    p.add_argument("--sigma-method", choices=["pk", "fit"], help="sigma(M): from P(k) or fit")
    p.add_argument("--sigma8-norm", choices=["delta_c_ratio", "fixed"])
    p.add_argument("--no-radiation", action="store_true", help="Omega_r = 0 in every stage")
    p.add_argument("--collapse-radiation", action="store_true",
                   help="include radiation in delta_c / halos (default: off, delta_c -> EdS at high z)")
    p.add_argument("--pdf-z", nargs="+", type=float, help="redshifts for the PDF")
    p.add_argument("--pdf-R", nargs="+", type=float, help="radii [h^-1 Mpc] for the PDF")
    p.add_argument("--workers", type=int, help="parallel processes (1 = serial)")
    p.add_argument("--outdir", help="output directory")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="coarse grids (dlna=0.05, 1/3 of the tau grid): for testing")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--version", action="version", version=f"SPHALDE {_version()}")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    if a.write_config:
        if os.path.exists(a.write_config):
            raise SystemExit(f"{a.write_config} already exists; choose another name")
        shutil.copyfile(default_config_path(), a.write_config)
        print(f"Default configuration written to {a.write_config}")
        return None
    if a.list_models:
        print("Available models:", ", ".join(ALL_MODELS))
        return None
    cfg = load_config(a.config)
    if a.workers is not None: cfg["n_workers"] = a.workers
    if a.mf: cfg["halos"]["mass_functions"] = a.mf
    if a.sigma_method: cfg["halos"]["sigma_method"] = a.sigma_method
    if a.sigma8_norm: cfg["halos"]["sigma8_normalization"] = a.sigma8_norm
    if a.no_radiation: cfg["cosmology"]["radiation"] = False
    if a.collapse_radiation: cfg["collapse"]["radiation"] = True
    if a.pdf_z: cfg["pdf"]["z_eval"] = a.pdf_z
    if a.pdf_R: cfg["pdf"]["radii"] = a.pdf_R
    if a.outdir: cfg["output"]["dir"] = a.outdir
    if a.no_plots: cfg["output"]["plots"] = False

    if a.models:
        known = {m["name"]: m.get("params", {}) for m in cfg["models"]}
        models = [{"name": n, "params": dict(known.get(n, {}))} for n in a.models]
    else:
        models = [{"name": m["name"], "params": dict(m.get("params") or {})} for m in cfg["models"]]
    for m in models:
        if m["name"] not in ALL_MODELS:
            raise SystemExit(f"Unknown model '{m['name']}'. Available: {list(ALL_MODELS)}")
        if a.w0 is not None and m["name"] in ("wCDM", "CPL"):
            m["params"]["w0"] = a.w0
        if a.wa is not None and m["name"] in ("CPL",):
            m["params"]["wa"] = a.wa
        if a.omega_i is not None and m["name"] == "NonAbelian":
            m["params"]["omega_i"] = a.omega_i
    for item in a.param:
        try:
            lhs, val = item.split("=", 1); mname, key = lhs.split(".", 1)
        except ValueError:
            raise SystemExit(f"--param must be MODEL.KEY=VALUE, got '{item}'")
        for m in models:
            if m["name"] == mname:
                m["params"][key] = _parse_value(val)

    return run(cfg, models=models, tasks=a.tasks, quick=a.quick, verbose=not a.quiet)


def cli():
    """Entry point of the `sphalde` command."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()


if __name__ == "__main__":
    cli()
