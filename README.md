# SPHALDE
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24756256.svg)](https://doi.org/10.5281/zenodo.24756256)
[![tests](https://github.com/MrPI07/sphalde/actions/workflows/tests.yml/badge.svg)](https://github.com/MrPI07/sphalde/actions/workflows/tests.yml)

**Spherical collapse, halos and LDT density PDF for Dark Energy**

SPHALDE is a Python code for nonlinear spherical collapse in homogeneous dark
energy models. From a single description of the background expansion it
computes

- the collapse threshold δ_c(z), the virial overdensity Δ_vir(z) (with the
  dark energy correction to the virial theorem) and the linear growth D(z), f(z);
- Press–Schechter and Sheth–Tormen halo mass functions and full-sky cluster
  counts, per mass bin and above a mass threshold;
- the matter-density PDF in spheres from Large Deviation Theory, using the
  full nonlinear mapping ρ(τ; z) of each model obtained by backscaling.

Radiation is part of every model's background. δ_c and the halo statistics
follow the standard convention and are computed without it; the backscaling
always includes it, because it dominates at the initial scale factor
a_ini = 1e-4.

Models included: Einstein–de Sitter (analytic test), ΛCDM, wCDM, CPL and the
massive non-Abelian SU(2) model. The default CPL model is the best fit of DESI
DR2 BAO + CMB + DES-Y5 supernovae, (w0, wa) = (−0.752, −0.86)
([DESI Collaboration 2025](https://arxiv.org/abs/2503.14738)). A new model needs
only w(a) or, for a dynamical model, its background equations (see
`sphalde/models/`).

## Installation

Python 3.10 or newer.

```bash
pip install sphalde                   # numpy, scipy, matplotlib, pyyaml
pip install "sphalde[colossus]"       # adds COLOSSUS (comparison of mass functions)
```

To run the notebooks and tests, or to modify the code, install from a clone:

```bash
git clone https://github.com/MrPI07/sphalde.git
cd sphalde
python -m pip install -e ".[test,notebooks]"   # adds pytest, jupyter and colossus
```

The linear power spectrum comes by default from the symbolic expression of
Bartlett et al. (2023), so neither CLASS nor CAMB is required. CLASS (`classy`)
can be used instead with `pdf.pk_source: class` in the configuration.

## Quick start

The `sphalde` command runs the whole calculation with the default
configuration, which ships with the package:

```bash
sphalde --list-models
sphalde --models LCDM CPL --quick               # coarse grids, a few minutes
sphalde --write-config my_config.yaml           # copy the default configuration
sphalde --config my_config.yaml                 # everything in your configuration
```

Common options:

```bash
sphalde --models CPL --param CPL.w0=-0.752 --param CPL.wa=-0.86
sphalde --models wCDM --w0 -0.8
sphalde --models NonAbelian --omega-i 5e-29     # initial omega = m^2/H^2 of the non-Abelian model
sphalde --tasks collapse halos --workers 6
sphalde --tasks pdf --pdf-z 0 1 --pdf-R 10 20
```

From a clone of the repository, `python run.py` is equivalent to `sphalde`
and reads `config/cosmology.yaml`; `python tests/test_validation.py` runs the
validation tests (about 15 s).

Each model writes its tables and plots to `outputs/<model>/`, and
`outputs/run_summary.json` records the configuration, σ8, timings and
software versions.

From Python:

```python
import numpy as np
from sphalde import get_model, FlatFLRW
from sphalde.collapse import SphericalCollapseSolver

cosmo = FlatFLRW(67.66, get_model("CPL"))          # w0 = -0.752, wa = -0.86
res = SphericalCollapseSolver(cosmo, n_workers=4).compute_all(np.array([0.0, 1.0, 2.0]))
print(res["delta_c"], res["Delta_vir"])
```

Dynamical models take their initial conditions as arguments, e.g.
`get_model("NonAbelian", omega_i=5e-29)`, with `omega_i` = m²/H² at the initial
redshift (Guarnizo et al. 2020); the default `omega_i = 0` switches off the
mass term. `model.w_z(z)` gives w_DE down to 1 + z = 0.1 (z = -0.9).

The whole pipeline is also available from Python:

```python
from sphalde.pipeline import load_config, run_model
res = run_model(load_config(), "CPL", tasks=["collapse", "halos"])
```

The LDT PDF is computed in two stages: `prepare_epoch_setup` (once per model
and redshift) and `pdf_at_R` (once per radius). See
`notebooks/02_backscaling_ldt_pdf.ipynb` for a complete example.

## Repository layout

```
sphalde/
  models/          dark energy models (DarkEnergyModel, DynamicDEModel)
  cosmology/       flat FLRW background
  collapse/        collapse and backscaling solvers, linear P(k), variance, LDT PDF
  mass_function/   Press–Schechter, Sheth–Tormen, sigma(M), cluster counts
  pipeline.py      driver of the full calculation (the `sphalde` command)
  data/            default configuration (copy of config/cosmology.yaml)
run.py             command-line driver for a clone of the repository
config/            cosmology.yaml (all settings)
tests/             test_validation.py (pytest), convergence.py
notebooks/         examples that also produce the paper figures
comparison/pyldt/  comparison with pyLDT-cosmo (Cataneo et al. 2022)
```

## Tests

`tests/test_validation.py` checks the code against analytic results and
independent calculations: δ_c, Δ_vir and the growth factor in EdS, the
ΛCDM limits of wCDM and CPL, the closure and Hubble rate of the non-Abelian
model, the radiation rule, the derivatives of σ(M), the Press–Schechter mass
fraction, the comoving volume element and a lognormal test of the PDF
pipeline. Run it with `pytest` or `python tests/test_validation.py`.

`tests/convergence.py` changes one numerical parameter at a time (integrator
tolerances, collapse threshold, initial scale factor, τ and ρ grids) and
reports how much δ_c, Δ_vir, τ_c and the PDF move:

```bash
python tests/convergence.py --quick     # about 2 minutes
python tests/convergence.py             # 10-20 minutes
```

## Citation

If you use SPHALDE, please cite the paper and the version of the code archived
in Zenodo. See `CITATION.cff`.

## License

MIT; see `LICENSE`. `sphalde/collapse/symbolic_pklin.py` is adapted from
[symbolic_pofk](https://github.com/DeaglanBartlett/symbolic_pofk)
(MIT, © 2024 Deaglan J. Bartlett).
