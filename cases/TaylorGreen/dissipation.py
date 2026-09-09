"""Taylor-Green vortex at Re = 1600: dissipation rate against a spectral DNS.

The simulated curve is the total decay of the kinetic energy, -dk/dt, which also
collects whatever numerical dissipation the scheme adds. The resolved viscous
dissipation 2 nu <S_ij S_ij>, equal to 2 nu times the enstrophy for an
incompressible periodic flow, is reported on the terminal: their difference is
the numerical dissipation.
"""

import pathlib

import numpy as np
import matplotlib as mpl

mpl.use("pdf")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
CASE = HERE / "1600" / "560" / "turbulence.dat"
DNS  = HERE / "DNS" / "spectral_Re1600_512.txt"
OUT  = HERE / "dissipation.pdf"

N, RE = 560, 1600

L     = N / (2 * np.pi)        # box length over 2 pi, in lattice units
u0    = 1 / L                  # diffusive scaling: Ma fixed by the grid
nu    = 1 / RE
nodes = N ** 3

BLACK, ACCENT = "#000000", "#C1272D"

mpl.rcParams.update({
    "figure.figsize":       (3.9, 2.85),
    "figure.dpi":           600,
    "savefig.dpi":          600,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.02,
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
    "font.family":          "STIXGeneral",
    "mathtext.fontset":     "stix",
    "font.size":            8,
    "axes.labelsize":       9,
    "legend.fontsize":      7.5,
    "xtick.labelsize":      8,
    "ytick.labelsize":      8,
    "axes.linewidth":       0.6,
    "lines.linewidth":      1.0,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "xtick.top":            True,
    "ytick.right":          True,
    "xtick.major.width":    0.6,
    "ytick.major.width":    0.6,
    "xtick.minor.width":    0.45,
    "ytick.minor.width":    0.45,
    "xtick.major.size":     3.2,
    "ytick.major.size":     3.2,
    "xtick.minor.size":     1.8,
    "ytick.minor.size":     1.8,
    "xtick.minor.visible":  True,
    "ytick.minor.visible":  True,
    "legend.frameon":       False,
    "legend.handlelength":  1.7,
    "legend.handletextpad": 0.5,
    "legend.labelspacing":  0.35,
    "legend.borderaxespad": 0.0,
})


def simulation():
    """Returns t*, -dk/dt and 2 nu <S_ij S_ij>, all non-dimensional."""
    step, energy, strain = np.loadtxt(CASE, unpack=True)

    t   = step / L ** 2
    k   = energy / (nodes * u0 ** 2)
    eps = strain / nodes * L / u0 ** 3

    return t, -np.gradient(k, t), eps


def spectral():
    """Returns t* and -dk/dt, non-dimensional."""
    t, _, decay, _ = np.loadtxt(DNS, unpack=True)

    return t, decay


t, decay, strain = simulation()
td, decayd = spectral()

fig, ax = plt.subplots()

ax.plot(td, decayd, color=BLACK, lw=1.1, zorder=2,
        label="Wang et al. (2013) $-$ Spectral")
ax.plot(t, decay, color=ACCENT, lw=0.0, marker="o", markersize=2.6,
        markevery=6, markerfacecolor="none", markeredgewidth=0.7, zorder=3,
        label="MR-LBM (FP32)")

ax.set_xlabel(r"$t^{*}$")
ax.set_ylabel(r"$-\,\mathrm{d}k/\mathrm{d}t$")
ax.set_xlim(0, 20)
ax.set_ylim(0, 0.0150)
ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.99))

# inset: the peak, upper right, clear of the decaying tail
axi = ax.inset_axes([0.665, 0.520, 0.320, 0.420])
axi.plot(td, decayd, color=BLACK, lw=0.9, zorder=2)
axi.plot(t, decay, color=ACCENT, lw=0.0, marker="o", markersize=2.2,
         markevery=2, markerfacecolor="none", markeredgewidth=0.6, zorder=3)
axi.set_xlim(8, 10)
axi.set_ylim(0.0104, 0.0134)
axi.set_xticks([8, 9, 10])
axi.set_yticks([0.011, 0.012, 0.013])
axi.tick_params(labelsize=6, width=0.45, length=2.0, pad=1.5)
axi.tick_params(which="minor", length=1.1)
for spine in axi.spines.values():
    spine.set_linewidth(0.45)

fig.savefig(OUT)

gap = 100 * (decay.max() - strain.max()) / decay.max()
print(OUT)
print(f"  pico  MR-LBM   {decay.max():.5f}  em t* = {t[np.argmax(decay)]:.2f}")
print(f"  pico  spectral {decayd.max():.5f}  em t* = {td[np.argmax(decayd)]:.2f}")
print(f"  desvio no pico {100*(decay.max()-decayd.max())/decayd.max():+.2f} %")
print(f"  dissipacao numerica no pico  {gap:.2f} %"
      f"   [(-dk/dt) - 2nu<S_ij S_ij>]")
