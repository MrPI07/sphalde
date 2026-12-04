# Changelog

All notable changes to SPHALDE are listed here. Versions follow
[semantic versioning](https://semver.org).

## [1.2.0] - 2026-12-04

### Fixed
- Omega_r0 now follows the `H0` and `N_eff` of the configuration. Before, every
  model kept the default value for h = 0.6766 and N_eff = 3.046, because the
  constructors passed it as if it were the model's own radiation. Outside the
  pipeline, `BackscalingSolver` uses Omega_r0(h) for the H0 of `FlatFLRW`. A
  model's own radiation is still kept: an explicit `Om_r > 0` in the
  constructor, or the one evolved by a dynamical model (NonAbelian); see
  `DarkEnergyModel.owns_radiation`. With the default configuration nothing
  changes.
- Values set with `set_numerics` reach the worker processes with any
  multiprocessing start method. Before, they were inherited only with `fork`,
  so with `spawn` (macOS, Windows) or `forkserver` (Linux from Python 3.14)
  `tests/convergence.py` compared the default settings with themselves.

### Changed
- The nonlinear integrations stop when delta_NL reaches the collapse
  threshold, instead of running towards the singularity until the integrator
  gives up; `_integrate_nl` then returns the threshold. delta_c, Delta_vir and
  tau_c are unchanged.
- delta_c and tau_c are found with Brent's method on the collapse time
  instead of a bisection on the yes/no collapse test: each nonlinear
  integration returns x_hit − x_c (the e-fold at which delta_NL reaches the
  threshold, minus the target one; exact from the event when it collapses
  earlier, first-order estimate otherwise), and the root is sought in
  ln(amplitude) for delta_c and in tau for tau_c. About 10–14 integrations
  per redshift instead of 37 for delta_c, 3–4 times faster in total; tau_c
  is about 8 times faster. delta_c moves by up to 6e-8 and Delta_vir by up to
  2e-7: this is the error of the 35-step bisection, since Brent's result
  agrees with a 60-step bisection to 1e-11; tau_c moves by less than 1e-11.
  `ROOT_METHOD = "bisect"` (with `set_numerics`, or `method="bisect"` in
  `find_delta_ini` and `find_tau_critical`) restores the original algorithm;
  `tests/convergence.py` compares both, and the tolerance `BRENT_XTOL`.
  `find_delta_ini` also returns `n_eval`, the number of nonlinear integrations.
- `SphericalCollapseSolver.compute_growth_factor` no longer runs a bisection
  to choose the initial amplitude of the linear equation. D(z) changes by
  less than 1e-11.
- The constructors of `LCDM`, `WCDM`, `CPL` and `DynamicDEModel` take
  `Om_r=None` by default (the default Omega_r0, replaced by the solvers and
  the pipeline).

## [1.1.0] - 2026-11-27

### Changed
- The default CPL model is now the best fit of DESI DR2 BAO + CMB + DES-Y5
  supernovae, (w0, wa) = (−0.752, −0.86) (DESI Collaboration 2025,
  arXiv:2503.14738), in `CPL()`, the configuration file, the notebooks and the
  pyLDT-cosmo comparison script.
- The driver moved from `run.py` to the module `sphalde.pipeline`; `run.py`
  remains as a thin wrapper for clones of the repository, so
  `python run.py ...` works as before.

### Added
- Installation from PyPI: `pip install sphalde`, with the `sphalde` command
  (same options as `run.py`) and the default configuration shipped with the
  package (`sphalde --write-config` copies it; `--config` selects another file).
- Initial conditions of the non-Abelian model as constructor parameters
  (`omega_i`, `x_i`, `y_i`, `zeta_i`, `Omega_ri`, `alpha`, `z_ini`); the default
  is still `omega_i = 0`. `omega_i` is the mass parameter m²/H² of Guarnizo et
  al. (2020, Eq. 22), as in their figures; the normalized mass term starts at
  zeta_i·sqrt(omega_i). They can be set from Python, the configuration file,
  `--param NonAbelian.omega_i=...` or the shortcut `--omega-i`. Notebook 01
  uses the value of Guarnizo et al. (2020, Eq. 74), `omega_i = 5e-29`.
- `NonAbelian(mass_force=False, N_ini=...)`, for comparison only, reproduces
  the Mathematica notebook behind Fig. 12 of Guarnizo et al. (2020), which
  omits the mass-term force +w²/zeta in the x' equation and starts each curve
  at a different e-fold; notebook 01 compares it with the published equations.
- Dynamical models integrate their background into the future, up to `a_max`
  (default 10, i.e. 1 + z = 0.1); `model.w_z(z)` gives w_DE for any z >= z_min
  (z = -0.9 for 1 + z = 0.1), with NaN outside the integrated range instead of
  an extrapolation. Present-day values are still read at a = 1.
- A clear error when the background system of a dynamical model cannot be
  integrated up to a = 1 (and a warning if it stops between a = 1 and a_max).
- `sphalde --version`; GitHub workflow that publishes each release to PyPI.
- Notebook cells that print the rows of Tables III and V of the paper; the halo
  figure of notebook 01 uses the redshift step of the driver (Δln a = 0.01).

## [1.0.0] - 2026-11-25

First public release of SPHALDE (Spherical collapse, halos and LDT density PDF for Dark Energy), accompanying the SPHALDE paper.

### Features
- Spherical collapse in homogeneous dark energy models: δ_c(z), Δ_vir(z) with the dark energy virial correction, D(z) and f(z), with Mészáros initial conditions when radiation is present.
- Press–Schechter and Sheth–Tormen mass functions, σ8 normalization by the ratio of δ_c(0), and full-sky cluster counts.
- Backscaling solver for the nonlinear mapping ρ(τ; z) and the critical value τ_c(z).
- LDT matter-density PDF with analytic derivatives of the rate function; normalization by rescaling of ρ (default) or Esscher tilt.
- Linear P(k) from the symbolic expression of Bartlett et al. (2023), rescaled with the model's growth from z_i = 19; optional CLASS input.
- Models: EdS, ΛCDM, wCDM, CPL and the massive non-Abelian SU(2) model.
- Command-line driver `run.py` with a YAML configuration and parallel execution over redshifts and values of τ.
- Validation tests, numerical convergence tests and a comparison with pyLDT-cosmo.

### Installation
    git clone https://github.com/MrPI07/sphalde.git
    cd sphalde
    python -m pip install -e .

Requires Python ≥ 3.10, numpy, scipy, matplotlib and pyyaml. Released under the MIT license.
