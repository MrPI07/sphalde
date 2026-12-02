"""
Minimal replacement for diffeqpy.de using scipy.integrate.solve_ivp (DOP853),
with rtol <= 1e-10 and atol <= 1e-12. Used to run pyLDT-cosmo (Cataneo et al.
2022, MIT License, Copyright (c) 2020 Matteo Cataneo) without Julia; see the
LICENSE file at the root of the SPHALDE repository.
"""
import numpy as np
from scipy.integrate import solve_ivp


class _Problem:
    def __init__(self, f, u0, tspan, p):
        self.f, self.u0, self.tspan, self.p = f, np.asarray(u0, float), tuple(tspan), p


class _Solution:
    def __init__(self, sol, save_everystep, save_start):
        self._sol = sol
        if save_everystep:
            ys = sol.y.T
            self.u = [list(r) for r in (ys if save_start else ys[1:])]
        else:
            self.u = [list(sol.y[:, -1])]

    def __call__(self, t):
        return self._sol.sol(t)


class _DE:
    def ODEProblem(self, f, u0, tspan, p):
        return _Problem(f, u0, tspan, p)

    def solve(self, prob, save_everystep=True, save_start=True,
              abstol=1e-6, reltol=1e-3, **kw):
        def rhs(x, y):
            dy = np.zeros_like(y)
            prob.f(dy, y, prob.p, x)
            return dy
        sol = solve_ivp(rhs, prob.tspan, prob.u0, method="DOP853",
                        rtol=min(reltol, 1e-10), atol=min(abstol, 1e-12), dense_output=True)
        return _Solution(sol, save_everystep, save_start)


de = _DE()
