"""
run_pyldt.py: pyLDT-cosmo PDFs (Cataneo et al. 2022) for comparison with SPHALDE.

Runs in the pyLDT-cosmo environment (Python 3.9), not in the SPHALDE one,
with the scipy replacement for Julia (folder pyldt_nojulia/) first on the path:
    conda activate pyldt
    PYTHONPATH=pyldt_nojulia python run_pyldt.py

Writes to pyldt_out/:
  pure_<model>_z<z>_R<R>.dat    "pure" LDT: the variance of the log-density field is
                                set equal to the linear variance, s2_mu = sigma_L^2(R),
                                so the remaining differences with SPHALDE are the
                                mapping (EdS in pyLDT, full in SPHALDE), the
                                normalization and P(k).
  calib_<model>_z<z>_R10.dat    published configuration: s2_mu calibrated on Quijote
                                for the fiducial cosmology of Cataneo et al. and
                                rescaled to our cosmology (R = 10 Mpc/h only, the
                                value shipped with the package).
  sigma2.json                   sigma_L^2(R, z) from pyLDT (CAMB), the A_s and the
                                CPL parameters (w0, wa) used.
Models: lcdm, wcdm (CPL with w0 = -0.752, wa = -0.86, the DESI DR2 BAO +
CMB + DES-Y5 best fit used as the main CPL model of SPHALDE).
"""
import os
import json
import time
import numpy as np
import camb

trapz = getattr(np, "trapz", None) or np.trapezoid

t0 = time.time()
import pyLDT_cosmo.pyLDT as pyLDT
print(f"pyLDT loaded in {time.time()-t0:.0f} s")

OUT = "pyldt_out"
os.makedirs(OUT, exist_ok=True)

# ---- SPHALDE reference cosmology ----
H0, OM, NS, S8 = 67.66, 0.3103, 0.9665, 0.8083
OB = (0.02234 / 0.14205) * OM                # same Omega_b as SPHALDE
W0, WA = -0.752, -0.86
Z = [0.0, 1.0]
R = [10.0, 20.0, 30.0]
RHO = np.linspace(0.1, 9.0, 900)             # valid range of the pyLDT PDFs


def sigma8_camb(As):
    ombh2 = OB * (H0/100)**2
    omch2 = OM * (H0/100)**2 - ombh2
    p = camb.CAMBparams()
    p.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, mnu=0., tau=0.09)
    p.InitPower.set_params(As=As, ns=NS)
    p.set_matter_power(redshifts=[0.], kmax=20)
    return float(camb.get_results(p).get_sigma8()[-1])


# A_s such that sigma8(z=0) = 0.8083 in LCDM; CPL uses the same A_s (same early universe)
As = 2.1e-9 * (S8 / sigma8_camb(2.1e-9))**2
print(f"A_s = {As:.5e}  ->  sigma8(LCDM) = {sigma8_camb(As):.5f}")

cosmo = {"Omega_m": OM, "Omega_b": OB, "A_s": As, "n_s": NS, "h": H0, "w0": W0, "wa": WA}
# (in pyLDT the key 'h' is H0 in km/s/Mpc)


def save(fname, rho, pdf):
    np.savetxt(os.path.join(OUT, fname), np.column_stack([rho, pdf]),
               header="rho  P(rho)", fmt="%.8e")


# ---------- (1) pure LDT: s2_mu = sigma_L^2(R) ----------
m = pyLDT.matter_pdf(cosmo, Z, R, np.ones((len(R), len(Z))))
sig2 = {}
sig2["lcdm"], _, _ = m.sigma2_lcdm(cosmo)
sig2["wcdm"] = m.sigma2_wcdm(cosmo)

info = {"A_s": As, "w0": W0, "wa": WA, "z": Z, "R": R, "sigma2_L": {}}
for model, s2fun in sig2.items():
    s2 = np.array([[float(s2fun[j](r)) for j in range(len(Z))] for r in R])
    info["sigma2_L"][model] = s2.tolist()
    pdf_mat = m.get_pdf(s2, s2fun)            # sigma2(R)/s2_mu = 1
    for i, r in enumerate(R):
        for j, z in enumerate(Z):
            P = pdf_mat[i][j](RHO)
            save(f"pure_{model}_z{z:g}_R{r:g}.dat", RHO, P)
            norm = trapz(P, RHO); mean = trapz(RHO*P, RHO)
            print(f"pure  {model}  z={z:g}  R={r:g}: sigma2_L={s2[i, j]:.5f}  "
                  f"int P={norm:.6f}  <rho>={mean:.6f}  (over 0.1<rho<9)")

# ---------- (2) published configuration (calibrated s2_mu, R = 10) ----------
fid = {"Omega_m": 0.31315, "Omega_b": 0.0492, "A_s": 2.0968e-9, "n_s": 0.9652, "h": 67.37}
z_cal = [0.0, 0.5, 1.0]
s2_mu_fid = np.array([[0.391930, 0.252758, 0.166748]])     # from the pyLDT-cosmo test
mc = pyLDT.matter_pdf(fid, z_cal, [10.0], s2_mu_fid)
pdf_cal = mc.compute_pdf(cosmo, models=["lcdm", "wcdm"])
for model in ("lcdm", "wcdm"):
    for j, z in enumerate(z_cal):
        if z not in Z:
            continue
        save(f"calib_{model}_z{z:g}_R10.dat", RHO, pdf_cal[model][0][j](RHO))

with open(os.path.join(OUT, "sigma2.json"), "w") as f:
    json.dump(info, f, indent=2)
print(f"Done in {time.time()-t0:.0f} s. Files in {OUT}/")
