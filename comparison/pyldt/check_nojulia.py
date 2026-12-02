"""
check_nojulia.py: checks the scipy replacement for Julia against the reference
PDFs shipped with pyLDT-cosmo (produced by its authors with Julia).
    PYTHONPATH=pyldt_nojulia python check_nojulia.py
"""
import os
import numpy as np
import pyLDT_cosmo
import pyLDT_cosmo.pyLDT as pyLDT
import julia
assert "pyldt_nojulia" in julia.__file__, "The replacement is not being used: check PYTHONPATH"

B = os.path.join(os.path.dirname(pyLDT_cosmo.__file__), "benchmarks")
rho = np.loadtxt(os.path.join(B, "rho.dat"))
fid = {'Omega_m': 0.31315, 'Omega_b': 0.0492, 'A_s': 2.0968e-9, 'n_s': 0.9652, 'h': 67.37}
m = pyLDT.matter_pdf(fid, [0., 0.5, 1.], [10.], np.array([[0.391930, 0.252758, 0.166748]]))
pdf = m.compute_pdf(fid)
for j, z in enumerate(["0.0", "0.5", "1.0"]):
    ref = np.loadtxt(os.path.join(B, f"pdf_lcdm_z{z}_R10.dat"))
    P = pdf['lcdm'][0][j](rho)
    ok = ref > 1e-3*ref.max()
    print(f"z={z}: max |P/P_ref - 1| = {np.abs(P/ref - 1)[ok].max():.2e}   "
          f"max |P - P_ref| = {np.abs(P - ref).max():.2e}")
