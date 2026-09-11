"""Shared style and readers for the lid-driven cavity post-processing."""

import pathlib
import sys

import numpy as np
import matplotlib as mpl

mpl.use("pdf")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parameters import (N, RE, U0, L, nu, STEPS_PER_T, T_TRANSIENT, BATCH,   # noqa: E402
                        STATIONS, node)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASE = ROOT / f"{N}"
DATA = ROOT / "data"

BLACK, ACCENT, GREY = "#000000", "#C1272D", "#7F7F7F"

mpl.rcParams.update({
    "figure.dpi": 600, "savefig.dpi": 600, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.frameon": False, "legend.handlelength": 1.7,
    "legend.handletextpad": 0.5, "legend.labelspacing": 0.35,
    "legend.borderaxespad": 0.0,
})


def probes():
    """Every probe record: name -> (t*, u[n, 3]), velocity scaled by U0."""
    out = {}
    for path in sorted((CASE / "probes").glob("*.dat")):
        d = np.loadtxt(path)
        if d.ndim < 2 or len(d) < 2:
            continue
        out[path.stem] = (d[:, 0] / STEPS_PER_T, d[:, 2:5] / U0)
    return out


def probe_position(name):
    """Node coordinates of a probe, from the header of its record."""
    with open(CASE / "probes" / f"{name}.dat") as f:
        head = f.readline()
    return tuple(int(v) for v in head[head.index("(") + 1:head.index(")")].split(","))


class Statistics:
    """The averaged fields, from the accumulators post/accumulate.py wrote.

    Arrays are indexed [z, y, x]. Velocities are scaled by U0, the stresses by
    U0^2 and the dissipation by U0^3 / L, so every field is dimensionless.
    """

    def __init__(self, path=CASE / "vti" / "statistics.npz"):
        if not path.exists():
            raise SystemExit(f"{path} not found: run post/accumulate.py first")
        raw = np.load(path)

        n = self.samples = int(raw["samples"])
        self.step = int(raw["step"])
        self.u = raw["u"] / U0
        self.R = raw["M_uu"] / (n - 1) / U0 ** 2           # xx yy zz xy xz yz
        self.S = raw["S"] / (U0 / L)
        self.eps = 2 * nu * raw["M_SS"] / (n - 1) / (U0 ** 3 / L)

    @property
    def urms(self):
        return np.sqrt(np.maximum(self.R[0:3], 0))

    def eta(self):
        """Kolmogorov length in lattice units; inf where nothing dissipates."""
        eps = self.eps * U0 ** 3 / L
        with np.errstate(divide="ignore"):
            return (nu ** 3 / eps) ** 0.25


def anisotropy(R):
    """Anisotropy tensor b and the Lumley invariants (xi, eta) of stresses R[6, ...]."""
    trace = R[0] + R[1] + R[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.stack([
            np.stack([R[0] / trace - 1 / 3, R[3] / trace, R[4] / trace]),
            np.stack([R[3] / trace, R[1] / trace - 1 / 3, R[5] / trace]),
            np.stack([R[4] / trace, R[5] / trace, R[2] / trace - 1 / 3]),
        ])                                                  # [3, 3, ...]
    b = np.moveaxis(b, (0, 1), (-2, -1))
    xi = np.cbrt(np.linalg.det(b) / 2)
    eta = np.sqrt((b ** 2).sum(axis=(-2, -1)) / 6)
    return b, xi, eta


def lumley_triangle(ax, lw=0.8):
    xb = np.linspace(-1 / 6, 1 / 3, 400)
    ax.plot(xb, np.sqrt(1 / 27 + 2 * xb ** 3), color=BLACK, lw=lw)
    ax.plot([0, 1 / 3], [0, 1 / 3], color=BLACK, lw=lw)
    ax.plot([0, -1 / 6], [0, 1 / 6], color=BLACK, lw=lw)
    ax.text(0.255, 0.240, "one component", fontsize=5.5, ha="left", va="center")
    ax.text(-0.150, 0.130, "two components", fontsize=5.5, ha="right", va="center")
    ax.text(0.065, 0.207, "axisymmetric", fontsize=5.5, ha="center", va="bottom")
    ax.text(0.000, -0.018, "isotropic", fontsize=5.5, ha="center", va="top")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\xi$", labelpad=1)
    ax.set_ylabel(r"$\eta$", labelpad=1)
    ax.set_xlim(-0.31, 0.43)
    ax.set_ylim(-0.060, 0.372)
    ax.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
