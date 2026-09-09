"""Unsteady Couette flow: velocity profiles against the analytical series.

The flow starts from rest and the plate at y = H is impulsively set to U. The
analytical solution is the Fourier series obtained by separation of variables,
    u/U = eta + (2/pi) sum_k [ (-1)^k / k ] sin(k pi eta) exp(-k^2 pi^2 t*)
with eta = y/H and t* = nu t / H^2.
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

H  = 1.0
nu = 1 / RE
h  = H / (N - 1)
U  = h                          # diffusive scaling: u_lattice = U h / H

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


def analytical(eta, t, terms=400):
    k = np.arange(1, terms + 1)[:, None]
    return eta + (2 / np.pi) * np.sum(
        ((-1) ** k / k) * np.sin(k * np.pi * eta) * np.exp(-(k ** 2) * np.pi ** 2 * t),
        axis=0)


def snapshot(path):
    """Returns the diffusive time nu t / H^2 and the profile normalised by U."""
    mesh = pv.read(path)
    nx, ny, nz = mesh.dimensions
    profile = mesh["u"].reshape(nz, ny, nx, 3)[..., 0].mean(axis=(0, 2))

    step = int(path.stem.split("_")[1])

    return nu * step * h ** 2 / H ** 2, profile / U


# the six instants of the transient, then the steady state at t* = 1
STEPS = [2688, 5376, 8064, 10752, 13440, 16128, 161280]

files = [CASE / "output" / f"step_{n:06d}.vti" for n in STEPS]
eta = np.linspace(0, 1, 400)

fig, ax = plt.subplots()

for n, path in enumerate(files):
    t, u = snapshot(path)
    y = np.arange(len(u)) / (len(u) - 1)

    ax.plot(analytical(eta, t), eta, color=BLACK, lw=0.9, zorder=2,
            label="Analytical" if n == 0 else None)
    ax.plot(u, y, color=ACCENT, lw=0.0, marker="o", markersize=2.4,
            markevery=6, markerfacecolor="none", markeredgewidth=0.7, zorder=3,
            label="MR-LBM (FP32)" if n == 0 else None)

    print(f"  t* = {t:.4f}   erro rel max = {np.abs(u - analytical(y, t)).max():.3e}")

ax.set_xlabel(r"$u/U$")
ax.set_ylabel(r"$y/H$")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.99))

# the profiles fan out from the impulsive start towards the linear steady state
ax.annotate("", xy=(0.295, 0.52), xytext=(0.032, 0.52),
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color=BLACK,
                            shrinkA=0, shrinkB=0, mutation_scale=6))
ax.text(0.315, 0.52, r"$t^{*}$", ha="left", va="center", fontsize=8)
ax.text(0.97, 0.215,
        "$t^{*} = 0.017$, $0.033$, $0.050$,\n$0.067$, $0.083$, $0.100$",
        ha="right", va="center", fontsize=7.5, linespacing=1.5)
ax.text(0.615, 0.545, r"$t^{*} = 1$", ha="left", va="top", fontsize=7.5,
        rotation=39, rotation_mode="anchor")

fig.savefig(OUT)
print(OUT)
