"""
sphalde/models/dynamic_base.py
------------------------------
Base class for models whose dark energy obeys its own system of differential
equations, so that w(a) is known only numerically.

On instantiation the class
    1. integrates the system once, from its initial epoch to x = 0;
    2. builds cubic splines of w(x), Omega_m(x) and Omega_DE(x);
    3. computes g(x) by quadrature of w and splines it;
after which w() and f_de() are spline evaluations.

The system is also integrated into the future, up to a = a_max (default 10,
i.e. 1 + z = 0.1), so that w_DE can be evaluated beyond today, e.g.

    m.w_z([2.0, 0.0, -0.5, -0.9])      # w_DE at z = 2, 0, -0.5, -0.9 (1 + z = 0.1)

The present-day density parameters are always read at a = 1. If the
integration cannot reach a_max (for instance because the gauge-field amplitude
of the non-Abelian model crosses zero, where the variables are singular), the
splines stop at the last point reached, with a warning, and w_z returns NaN
beyond it (no extrapolation); if it cannot reach a = 1, an error is raised.
"""
import warnings

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from sphalde.models.base_model import DarkEnergyModel

class DynamicDEModel(DarkEnergyModel):
    """
    Dark energy model defined by an autonomous system in x = ln a.

    Subclasses implement:
        _initial_conditions()   -> {'x0': float, 'y0': array}
        _dynamic_eq(x, z)       right-hand side of the system
        _extract_w(z), _extract_Om_m(z), _extract_Om_de(z)
        _extract_Om_r(z)        optional, if the system evolves radiation
    """

    N_SPLINE = 500   # interpolation points between the initial epoch and a = 1
    A_MAX    = 10.0  # default end of the integration (1 + z = 0.1)

    def __init__(self, name: str, Om_m: float, Om_de: float, Om_r: float = None,
                 a_max: float = None):
        super().__init__(name=name, Om_m=Om_m, Om_de=Om_de, Om_r  = Om_r)
        self.a_max = float(self.A_MAX if a_max is None else a_max)
        if self.a_max < 1.0:
            raise ValueError("a_max must be >= 1 (the splines must contain today)")
        self._splines_built = False
        self._build_splines()

    def _dynamic_eq(self, x: float, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _initial_conditions(self) -> dict:
        """Return {'x0': float, 'y0': np.ndarray}."""
        raise NotImplementedError

    def _extract_w(self, z: np.ndarray) -> float:
        """Equation of state from the state vector z."""
        raise NotImplementedError

    def _extract_Om_m(self, z: np.ndarray) -> float:
        raise NotImplementedError

    def _extract_Om_de(self, z: np.ndarray) -> float:
        raise NotImplementedError

    def _extract_Om_r(self, z: np.ndarray):
        """
        Optional. If the system evolves radiation, return Omega_r from the
        state z, so that Omega_r0 is read from the solution and E(a) includes
        radiation consistently. By default returns None (the Om_r passed to the
        constructor is used).
        """
        return None

    def _build_splines(self):
        """Integrate the system and build the splines of w, Omega_m, Omega_DE and g."""
        ic   = self._initial_conditions()
        x0   = ic["x0"]
        y0   = ic["y0"]
        x_end = np.log(self.a_max)

        # output grid: N_SPLINE points up to today (x = 0 is a node) and the same
        # spacing from today to x_end
        x_past = np.linspace(x0, 0.0, self.N_SPLINE)
        dx     = x_past[1] - x_past[0]
        n_fut  = int(np.ceil(x_end / dx)) if x_end > 0 else 0
        x_arr  = np.concatenate([x_past, np.linspace(0.0, x_end, n_fut + 1)[1:]])
        i_today = self.N_SPLINE - 1

        # integrate the autonomous system
        sol = solve_ivp(
            fun      = lambda x, z: self._dynamic_eq(x, z),
            t_span   = (x0, x_end),
            y0       = y0,
            method   = "RK45",
            t_eval   = x_arr,
            rtol     = 1e-10,
            atol     = 1e-12,
            max_step = abs(x_end - x0) / 200,
        )

        n_ok = sol.y.shape[1]
        if n_ok <= i_today:
            raise RuntimeError(
                f"{self.name}: the background system could not be integrated to a = 1 "
                f"(stopped at a = {np.exp(sol.t[-1]):.3e}: {sol.message}). "
                "Check the initial conditions.")
        if n_ok < len(x_arr):
            warnings.warn(f"{self.name}: the background could only be integrated to "
                          f"a = {np.exp(x_arr[n_ok - 1]):.3f} (requested a_max = {self.a_max:g}); "
                          "the splines stop there", stacklevel=3)
            x_arr = x_arr[:n_ok]
        self.a_spline_max = float(np.exp(x_arr[-1]))

        # w, Omega_m and Omega_DE along the solution
        w_arr    = np.array([self._extract_w(sol.y[:, i])
                             for i in range(len(x_arr))])
        Om_arr   = np.array([self._extract_Om_m(sol.y[:, i])
                             for i in range(len(x_arr))])
        Ode_arr  = np.array([self._extract_Om_de(sol.y[:, i])
                             for i in range(len(x_arr))])

        # splines
        self._w_spline   = CubicSpline(x_arr, w_arr,   extrapolate=False)   # NaN outside
        self._Om_spline  = CubicSpline(x_arr, Om_arr,  extrapolate=True)
        self._Ode_spline = CubicSpline(x_arr, Ode_arr, extrapolate=True)

        # g(x) = exp(-3x) exp(3 int_x^0 w dx'), by adaptive quadrature over the w spline
        w_int_arr = np.zeros(len(x_arr))
        for i, xi in enumerate(x_arr):
            w_int_arr[i], _ = quad(
                lambda xp: float(self._w_spline(xp)),
                xi, 0.0, limit=300
            )
        g_arr = np.exp(-3.0 * x_arr) * np.exp(3.0 * w_int_arr)
        self._g_spline = CubicSpline(x_arr, g_arr, extrapolate=True)

        # present-day density parameters from the solution
        self._Om_m0  = float(self._Om_spline(0.0))
        self._Om_de0 = float(self._Ode_spline(0.0))
        self.Om_m    = self._Om_m0
        self.Om_de   = self._Om_de0

        # if the system evolves radiation, Omega_r0 is also read from the
        # solution, so that Om_m0 + Om_de0 + Om_r0 = 1; it is then the model's
        # own radiation, kept by set_radiation(True)
        Om_r_end = self._extract_Om_r(sol.y[:, i_today])
        if Om_r_end is not None:
            self.Om_r = float(Om_r_end)
            self._owns_radiation = self.Om_r > 0.0
        self.Om_b = (0.02234 / 0.14205) * self.Om_m

        self._splines_built = True

    # ------------------------------------------------------------------ #
    #  Public interface: spline evaluations                               #
    # ------------------------------------------------------------------ #

    def w(self, x: float) -> float:
        """w_DE at x = ln a (NaN outside the integrated range)."""
        return float(self._w_spline(x))

    def w_z(self, z):
        """
        w_DE as a function of redshift; z may be negative (future) down to
        z_min = 1/a_spline_max - 1, e.g. z = -0.9 for 1 + z = 0.1. Accepts
        scalars or arrays; returns NaN outside the integrated range.
        """
        z = np.asarray(z, dtype=float)
        out = self._w_spline(-np.log1p(z))
        return float(out) if out.ndim == 0 else out

    @property
    def z_min(self) -> float:
        """Smallest redshift (largest a) covered by the splines."""
        return 1.0 / self.a_spline_max - 1.0

    def f_de(self, x: float) -> float:
        return float(self._g_spline(x))

    def cosmologic_quantities(self, x: float):
        """Background quantities at x = ln a, from the present-day values and the g spline."""
        a   = np.exp(x)
        ga  = self.f_de(x)
        eos = self.w(x)
        E2  = self.Om_r / a**4 + self.Om_m / a**3 + self.Om_de * ga
        E_a = np.sqrt(max(E2, 1e-30))
        OmegaM  = self.Om_m  / (a**3 * E2)
        OmegaR  = self.Om_r  / (a**4 * E2)
        OmegaDE = self.Om_de * ga / E2
        return E_a, eos, OmegaM, OmegaR, OmegaDE, ga
