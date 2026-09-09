"""Plane Poiseuille flow: velocity profile against the analytical solution.

The channel is driven by a uniform body force F = 8 nu U / H^2, so that the
analytical steady profile is the parabola u/U = 4 (y/H)(1 - y/H) with unit peak.
"""

import pathlib

import numpy as np
import pyvista as pv
import matplotlib as mpl

mpl.use("pdf")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
CASE = HERE / "128"
OUT  = HERE / "profile.pdf"

N, RE = 128, 10

H = 1.0
h = H / (N - 1)
U = h                           # diffusive scaling: u_lattice = U h / H

BLACK, ACCENT = "#000000", "#C1272D"

mpl.rcParams.update({
    "figure.figsize":       (3.4, 3.0),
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

mesh = pv.read(sorted(CASE.glob("output/step_*.vti"))[-1])
nx, ny, nz = mesh.dimensions
u = mesh["u"].reshape(nz, ny, nx, 3)[..., 0].mean(axis=(0, 2)) / U
y = np.arange(ny) / (ny - 1)

eta = np.linspace(0, 1, 400)

# every fourth node, always including both walls
shown = np.unique(np.r_[np.arange(0, ny, 4), ny - 1])

fig, ax = plt.subplots()

ax.plot(eta, 4 * eta * (1 - eta), color=BLACK, lw=1.0, zorder=2,
        label="Analytical")
ax.plot(y[shown], u[shown], color=ACCENT, lw=0.0, marker="o", markersize=2.4,
        markerfacecolor="none", markeredgewidth=0.7, zorder=3,
        label="MR-LBM (FP32)")

ax.set_xlabel(r"$y/H$")
ax.set_ylabel(r"$u/U$")
ax.set_xlim(-0.035, 1.035)          # margin so the wall nodes clear the frame
ax.set_ylim(-0.045, 1.06)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.04))

fig.savefig(OUT)

exact = 4 * y * (1 - y)
print(OUT)
print(f"  u_max/U      {u.max():.6f}")
print(f"  erro rel max {np.abs(u - exact).max():.2e}")
print(f"  u na parede  {u[0]:.2e}")
