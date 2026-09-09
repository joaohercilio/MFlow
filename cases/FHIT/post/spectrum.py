"""Forced phase: energy spectrum against Pope's model and the CBC experiment.

Both comparisons are made in Kolmogorov variables, which is what makes the
experimental data usable here: the collapse is a statement about the inertial
and dissipative ranges, and carries no assumption about how the field was
produced or about how it would decay.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (ROOT, FORCED, CBC, DK, ACCENT, BLACK, GREY, nu,
                    turbulence, spectra, pope)

# Comte-Bellot and Corrsin (1971), Tables 3 and 4: station, eps, Re_lambda
STATIONS = [(4740.0, 71.6), (633.0, 65.3), (174.0, 60.7)]
NU_CBC   = 0.15
MARKERS  = ["o", "s", "^"]

T_STAT = 100_000

q = turbulence(FORCED)
s, shells = spectra(FORCED)

E = shells[s >= T_STAT].mean(axis=0)
kappa = DK * np.arange(E.size)

w = q["step"] >= T_STAT
eps, eta, L = q["eps"][w].mean(), q["eta"][w].mean(), q["L"][w].mean()
Rel = q["Rel"][w].mean()

Ek = E[1:] / DK                                     # spectral density
kappa = kappa[1:]
uEta = (eps * nu ** 5) ** 0.25

print("espectro medio da fase forcada")
print(f"  {(s >= T_STAT).sum()} amostras, {E.size} cascas")
print(f"  soma E(k) = {E.sum():.4e}   Ek = {q['Ek'][w].mean():.4e}")
print(f"  Re_lambda = {Rel:.1f} +- {100 * q['Rel'][w].std() / Rel:.0f} %")
print(f"  eta = {eta:.3f}   L = {L:.1f}   L/eta = {L / eta:.0f}   kmax*eta = {kappa[-1] * eta:.2f}")

cbc = np.loadtxt(CBC)

fig, ax = plt.subplots(figsize=(3.6, 3.0))
ax.loglog(kappa * eta, Ek / uEta, color=ACCENT, lw=1.1, zorder=3,
          label=rf"MR-LBM (FP32), $\mathrm{{Re}}_\lambda = {Rel:.1f}$")
kp = np.logspace(np.log10(kappa[0]), np.log10(kappa[-1]), 300)
ax.loglog(kp * eta, pope(kp, eps, eta, L) / uEta, color=GREY, lw=1.0,
          ls=(0, (3, 1.8)), zorder=2, label="Pope, eq. (6.246)")

for n, (e_cbc, rel) in enumerate(STATIONS):
    E_c, m = cbc[:, 1 + n], ~np.isnan(cbc[:, 1 + n])
    eta_c = (NU_CBC ** 3 / e_cbc) ** 0.25
    ax.loglog(cbc[m, 0] * eta_c, E_c[m] / (e_cbc * NU_CBC ** 5) ** 0.25,
              MARKERS[n], color=BLACK, ms=2.6, markerfacecolor="none",
              markeredgewidth=0.6, ls="none", zorder=4,
              label=rf"CBC (1971), $\mathrm{{Re}}_\lambda = {rel}$")

ax.set_xlabel(r"$\kappa\eta$")
ax.set_ylabel(r"$E(\kappa)\,/\,(\varepsilon\nu^{5})^{1/4}$")
ax.legend(loc="lower left")
fig.savefig(ROOT / "post" / "spectrum.pdf")

fig, ax = plt.subplots(figsize=(3.6, 2.8))
ax.loglog(kappa * eta, eps ** (-2 / 3) * kappa ** (5 / 3) * Ek, color=ACCENT,
          lw=1.1, zorder=3,
          label=rf"MR-LBM (FP32), $\mathrm{{Re}}_\lambda = {Rel:.1f}$")

for n, (e_cbc, rel) in enumerate(STATIONS):
    E_c, m = cbc[:, 1 + n], ~np.isnan(cbc[:, 1 + n])
    eta_c = (NU_CBC ** 3 / e_cbc) ** 0.25
    ax.loglog(cbc[m, 0] * eta_c,
              e_cbc ** (-2 / 3) * cbc[m, 0] ** (5 / 3) * E_c[m],
              MARKERS[n], color=BLACK, ms=2.6, markerfacecolor="none",
              markeredgewidth=0.6, ls="none", zorder=4,
              label=rf"CBC (1971), $\mathrm{{Re}}_\lambda = {rel}$")

ax.axhline(1.5, color=GREY, lw=1.0, ls=(0, (3, 1.8)), zorder=2,
           label=r"$C_K = 1.5$")
ax.set_xlabel(r"$\kappa\eta$")
ax.set_ylabel(r"$\varepsilon^{-2/3}\kappa^{5/3}E(\kappa)$")
ax.set_ylim(1e-3, 5)
ax.legend(loc="lower left")
fig.savefig(ROOT / "post" / "spectrum_compensated.pdf")
print("  -> post/spectrum.pdf, post/spectrum_compensated.pdf")
