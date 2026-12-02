"""
Nonlinear spherical collapse, backscaling and the LDT density PDF.

classy (CLASS) is optional: class_pk imports without it and fails only if
CLASS is actually used.
"""
from sphalde.collapse.equations import odes_linear, odes_nonlinear
from sphalde.collapse.solver import (
    SphericalCollapseSolver,
    BackscalingSolver,
    find_delta_ini,
    solve_tau,
    THRESHOLD,
    with_radiation,
    get_numerics,
    set_numerics,
)
from sphalde.collapse.variance import W_tophat, sigma2_L_batch, sigma_L
from sphalde.collapse.esscher import (
    P_tilde_tab, solve_c_tab, P_final_tab, solve_scale_tab, P_rescaled_tab,
    moments_check, var_ln_rho_tab, calibrate_s2_tab,
)
from sphalde.collapse.power_spectrum import LinearPowerSpectrum, growth_spline
from sphalde.collapse.pdf_ldt_analytic import (
    build_sigma2L_loglog_spline,
    build_tau_mu_interp,
    compute_Psi_analytic,
    P_tilde_analytic,
    prepare_epoch_setup,
    pdf_at_R,
    assemble_pipeline,
    default_tau_grid,
    default_rho_grid,
    lognormal_pdf,
    lognormal_test,
)
from sphalde.collapse.class_pk import class_params, init_class, get_pk_lcdm

__all__ = [
    "odes_linear", "odes_nonlinear",
    "SphericalCollapseSolver", "BackscalingSolver",
    "find_delta_ini", "solve_tau", "THRESHOLD", "with_radiation",
    "get_numerics", "set_numerics",
    "W_tophat", "sigma2_L_batch", "sigma_L",
    "P_tilde_tab", "solve_c_tab", "P_final_tab", "solve_scale_tab", "P_rescaled_tab",
    "moments_check", "var_ln_rho_tab", "calibrate_s2_tab",
    "LinearPowerSpectrum", "growth_spline",
    "build_sigma2L_loglog_spline", "build_tau_mu_interp",
    "compute_Psi_analytic", "P_tilde_analytic",
    "prepare_epoch_setup", "pdf_at_R", "assemble_pipeline",
    "default_tau_grid", "default_rho_grid",
    "lognormal_pdf", "lognormal_test",
    "class_params", "init_class", "get_pk_lcdm",
]
