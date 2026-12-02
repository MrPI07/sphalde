"""
Minimal replacement for PyJulia, to run pyLDT-cosmo without Julia.

pyLDT-cosmo uses Julia only to define, through Main.eval, three ODE right-hand
sides (spherical evolution in EdS and linear growth in f(R) and nDGP) and to
integrate them with diffeqpy. Here Main.eval recognizes each function by name
and returns the same equation written with numpy; diffeqpy/__init__.py
integrates it with scipy. The rest of pyLDT-cosmo (CAMB, mcfit, rate function,
PDF) is unchanged.

The equations are transcribed from pyLDT-cosmo (Cataneo et al. 2022,
https://github.com/mcataneo/pyLDT-cosmo), Copyright (c) 2020 Matteo Cataneo,
MIT License; see the LICENSE file at the root of the SPHALDE repository.
"""
import numpy as np


def rhs_gr(dy, y, p, x):
    Omega_m, deltai, xi = p
    Omega_L = 1. - Omega_m
    H = np.sqrt(Omega_m*np.exp(-3*x) + Omega_L)
    H2 = Omega_m*np.exp(-3*x) + Omega_L
    dH = -(3*np.exp(-3*x)*Omega_m)/(2*H)
    delta_NL = (1. + deltai)/(np.exp(xi - x)*y[0] + 1.)**3 - 1.
    dy[0] = y[1]
    dy[1] = (-(dH/H)*y[1] - 0.5*((Omega_m*np.exp(-3*x) - 2.*Omega_L)/H2)*y[0]
             - 0.5*Omega_m*np.exp(-3*x)/H2*(np.exp(x - xi) + y[0])*delta_NL)


def growth_fr(dy, y, p, x):
    Om0, fR0, n, k = p
    Omega_m = Om0/(Om0 + np.exp(3*x)*(1 - Om0))
    Omega_L = 1 - Omega_m
    m2 = ((1/2997.92458)**2*(Om0*np.exp(-3*x) + 4*(1 - Om0))**(n + 2)
          / (abs(fR0)*(n + 1)*(4 - 3*Om0)**(n + 1)))
    eps = k**2/(3*(k**2 + m2*np.exp(2*x)))
    dy[0] = y[1]
    dy[1] = -(2.5 + 1.5*Omega_L)*y[1] - 1.5*(2*Omega_L - Omega_m*eps)*y[0]


def growth_dgp(dy, y, p, x):
    Om0, rcH0 = p
    Omega_m = Om0/(Om0 + np.exp(3*x)*(1 - Om0))
    Omega_L = 1 - Omega_m
    Om3x = Om0*np.exp(-3*x)
    beta = 1 + 2*rcH0*np.sqrt(Om3x + (1 - Om0))*(1 - Om3x/(2*(Om3x + (1 - Om0))))
    eps = 1/(3*beta)
    dy[0] = y[1]
    dy[1] = -(2.5 + 1.5*Omega_L)*y[1] - 1.5*(2*Omega_L - Omega_m*eps)*y[0]


_FUNCS = {"rhs_gr": rhs_gr, "growth_fr": growth_fr, "growth_dgp": growth_dgp}


class _Main:
    def eval(self, src):
        for name, f in _FUNCS.items():
            if f"function {name}(" in src:
                return f
        raise NotImplementedError("Unrecognized Julia function:\n" + src)


Main = _Main()
