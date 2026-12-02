# Comparison with pyLDT-cosmo

This folder reproduces the comparison between SPHALDE and pyLDT-cosmo
(Cataneo et al. 2022) in Sec. V of the paper. It contains the scripts that
produce the pyLDT-cosmo PDFs and the output used in the paper (`pyldt_out/`),
so the comparison cell of `notebooks/02_backscaling_pdf_ldt.ipynb` runs
without installing pyLDT-cosmo.

## What is compared

| | pyLDT-cosmo | SPHALDE |
|---|---|---|
| Mapping rho(tau) | EdS spherical collapse for every model | full spherical collapse of the model (backscaling) |
| Normalization | rescaling of rho so that int P = <rho> = 1 | the same rescaling (default); Esscher tilt as an option |
| Linear P(k) | CAMB (CPL through `ppf`) | symbolic emulator rescaled with the model's D(z) from z_i = 19 |
| Nonlinear variance | calibrated on Quijote (published version) | none: pure LDT |

`run_pyldt.py` writes two sets of PDFs:

1. **Pure LDT** (`pure_*`): the variance of the log-density field is set equal
   to the linear variance, s2_mu = sigma_L^2(R). No calibration enters, so the
   differences with SPHALDE come only from the mapping and P(k). This is the
   main comparison.
2. **Published configuration** (`calib_*`, R = 10 Mpc/h only): s2_mu
   calibrated on Quijote for the fiducial cosmology of Cataneo et al. and
   rescaled to ours with the lognormal approximation of the package.

Models: LCDM and CPL (w0 = -0.752, wa = -0.86, the DESI DR2 BAO + CMB + DES-Y5
best fit; called `wcdm` in pyLDT-cosmo), at
z = 0 and 1, and R = 10, 20 and 30 Mpc/h. Cosmology: H0 = 67.66,
Omega_m = 0.3103, Omega_b = 0.0488, n_s = 0.9665, with A_s set so that
sigma8 = 0.8083 in LCDM; CPL uses the same A_s.

## Installation

pyLDT-cosmo 1.0.4 pins `numpy==1.19.5`, `scipy==1.6.2` and `camb==1.3.0`,
which need Python 3.9 or older, so it gets its own conda environment:

```bash
sudo apt install gfortran                      # camb 1.3.0 is compiled
conda create -n pyldt python=3.9 -y
conda activate pyldt
python -m pip install "setuptools<70" wheel    # camb 1.3.0 uses pkg_resources
python -m pip install --no-build-isolation camb==1.3.0
python -m pip install pyLDT-cosmo==1.0.4
```

Julia, PyJulia and diffeqpy are not needed (see below).

## Running

```bash
conda activate pyldt
cd comparison/pyldt
PYTHONPATH=pyldt_nojulia python check_nojulia.py      # validate the Julia replacement
PYTHONPATH=pyldt_nojulia python run_pyldt.py          # write pyldt_out/
```

Each step takes a few seconds. `PYTHONPATH=pyldt_nojulia` is required: without
it Python loads the real PyJulia and fails.

`pyldt_out/` then holds 17 files: `pure_{lcdm,wcdm}_z{0,1}_R{10,20,30}.dat`,
`calib_{lcdm,wcdm}_z{0,1}_R10.dat` and `sigma2.json` (sigma_L^2(R, z) from
pyLDT-cosmo and the A_s used). Each `.dat` file has two columns, rho and
P(rho), over 0.1 <= rho <= 9.

## Replacing Julia with scipy

pyLDT-cosmo uses Julia, through PyJulia and diffeqpy, only to integrate three
ordinary differential equations. We could not run it with Julia on a current
system: with Julia 1.10, PyJulia fails to load PyCall in the
`compiled_modules=False` mode that pyLDT-cosmo enables in conda environments
(LoadError, then a segmentation fault); with Julia 1.6, recent glibc versions
refuse to load `libjulia.so` because it requests an executable stack, and after
clearing that flag PyJulia again ends in a segmentation fault.

`pyldt_nojulia/` replaces both packages:

- `julia/`: when pyLDT-cosmo passes the Julia source of a right-hand side to
  `Main.eval`, the module recognizes the function by name (`rhs_gr`,
  `growth_fr`, `growth_dgp`) and returns the same equation transcribed to
  numpy, term by term.
- `diffeqpy/`: integrates with `scipy.integrate.solve_ivp` (DOP853, an
  eighth-order Runge-Kutta method) instead of Tsit5 from
  DifferentialEquations.jl.

No file of pyLDT-cosmo is modified. For LCDM and CPL only `rhs_gr`, the EdS
spherical evolution, is used; the f(R) and nDGP growth equations are
transcribed because pyLDT-cosmo runs them on import.

pyLDT-cosmo integrates with tolerances of 1e-6. With DOP853 at that tolerance,
the integration error, amplified by the fifth-order spline of tau(rho) in the
second derivative of the rate function, makes the square-root argument of the
PDF prefactor negative near rho = 1.7, and the PDF becomes NaN. The
replacement therefore integrates with a relative tolerance of 1e-10 and an
absolute tolerance of 1e-12.

With this change, pyLDT-cosmo reproduces the reference PDFs distributed with
the package (computed by its authors with Julia; LCDM, R = 10 Mpc/h,
z = 0, 0.5, 1) to a maximum relative difference of 3.7e-5, two orders of
magnitude below the differences measured between SPHALDE and pyLDT-cosmo.

## License

`pyldt_nojulia/` transcribes the ordinary differential equations of
pyLDT-cosmo (Copyright (c) 2020 Matteo Cataneo, MIT License). Its license
notice is reproduced in the `LICENSE` file at the root of this repository.
