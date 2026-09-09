"""Shared style and reduction helpers for the FHIT post-processing."""

import pathlib
import sys

import numpy as np
import matplotlib as mpl

mpl.use("pdf")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parameters import N, U0, RE, nu                                   # noqa: E402

ROOT   = pathlib.Path(__file__).resolve().parents[1]
FORCED = ROOT / f"{N}" / "forced" / "globalQuantities"
DECAY  = ROOT / f"{N}" / "decay" / "globalQuantities"
CBC    = ROOT / "data" / "comte_bellot_corrsin_1971.dat"

NODES = N ** 3
DK    = 2 * np.pi / N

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


def turbulence(directory):
    """Per-node quantities from turbulence.dat, with the derived scales."""
    d = np.loadtxt(directory / "turbulence.dat")

    q = {"step": d[:, 0]}
    q["Ek"], q["eps"], q["FdotU"] = (d[:, k] / NODES for k in (1, 2, 3))
    q["R"] = d[:, 4:] / NODES

    q["urms"] = np.sqrt(2 * q["Ek"] / 3)
    q["eta"]  = (nu ** 3 / q["eps"]) ** 0.25
    q["Rel"]  = np.sqrt(15 * q["urms"] ** 4 / (nu * q["eps"]))
    q["L"]    = q["urms"] ** 3 / q["eps"]

    return q


def spectra(directory):
    """Returns the step of every sample and the shell energies E(k)."""
    d = np.loadtxt(directory / "spectrum.dat", skiprows=1)
    d = np.atleast_2d(d)

    return d[:, 0], d[:, 1:]


def anisotropy(R):
    """Reynolds stress anisotropy tensor and the two Lumley invariants."""
    trace = R[:, 0] + R[:, 1] + R[:, 2]

    b = np.empty((len(R), 3, 3))
    b[:, 0, 0], b[:, 1, 1], b[:, 2, 2] = (R[:, k] / trace - 1 / 3 for k in (0, 1, 2))
    b[:, 0, 1] = b[:, 1, 0] = R[:, 3] / trace
    b[:, 0, 2] = b[:, 2, 0] = R[:, 4] / trace
    b[:, 1, 2] = b[:, 2, 1] = R[:, 5] / trace

    return b, np.cbrt(np.linalg.det(b) / 2), np.sqrt((b ** 2).sum(axis=(1, 2)) / 6)


def pope(kappa, eps, eta, L, CK=1.5):
    """Pope's model spectrum, eq. (6.246) of Turbulent Flows."""
    fL   = (kappa * L / np.sqrt((kappa * L) ** 2 + 6.78)) ** (5 / 3 + 2)
    fEta = np.exp(-5.2 * (((kappa * eta) ** 4 + 0.40 ** 4) ** 0.25 - 0.40))

    return CK * eps ** (2 / 3) * kappa ** (-5 / 3) * fL * fEta
