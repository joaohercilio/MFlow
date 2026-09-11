"""Centreline profiles in the symmetry plane against Prasad & Koseff (1989).

Mean velocity, RMS and Reynolds shear stress along

    the vertical centreline   (1/2, y, 1/2)   read through ux, plotted vs y
    the horizontal centreline (x, 1/2, 1/2)   read through uy, plotted vs x

Each panel shares one axis between the position and the value, as in Fig. 8
of Ferrari et al. (2024). The digitised reference was traced off plots of
"mean, 10 x RMS and 500 x <u'v'>", so it already carries those factors and the
simulation is magnified the same way. Prasad & Koseff measured Re = 3200,
7500 and 10000; a run at any other Re is plotted alone.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import ROOT, DATA, ACCENT, BLACK, RE, N, Statistics, node

MAGNIFY = {"rms": 10.0, "uv": 500.0}


def reference(name, position_first):
    """Digitised curve as (position in [0, 1], value), or None."""
    path = DATA / f"{name}_{RE}_1.csv"
    if not path.exists():
        return None
    d = np.genfromtxt(path, delimiter=",", skip_header=1)
    pos, val = (d[:, 0], d[:, 1]) if position_first else (d[:, 1], d[:, 0])
    return 0.5 * (pos + 1), val


s = Statistics()
mid = node(0.5)
coord = np.arange(N) / (N - 1)

# vertical centreline reads u_x and is plotted against y, so its value goes on
# the x axis; the horizontal one reads u_y against x. Fields are indexed [z, y, x]
vy = {"u": s.u[0, mid, :, mid], "rms": s.urms[0, mid, :, mid], "uv": s.R[3, mid, :, mid]}
hx = {"u": s.u[1, mid, mid, :], "rms": s.urms[1, mid, mid, :], "uv": s.R[3, mid, mid, :]}

print(f"perfis: {s.samples} amostras ate o passo {s.step}, Re = {RE}, N = {N}")
print(f"  <u_x>/U0 na vertical: min {vy['u'].min():+.4f}   u_rms max {vy['rms'].max():.4f}")
print(f"  <u_y>/U0 na horizontal: min {hx['u'].min():+.4f}   u_rms max {hx['rms'].max():.4f}")

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

panels = [
    ("u",   1.0,             "ux_cy",    "uy_cx",
     r"$\langle u_x\rangle/U_0$", r"$\langle u_y\rangle/U_0$"),
    ("rms", MAGNIFY["rms"],  "uxRMS_cy", "uyRMS_cx",
     r"$10\,u_{x,\mathrm{rms}}/U_0$", r"$10\,u_{y,\mathrm{rms}}/U_0$"),
    ("uv",  MAGNIFY["uv"],   "uxuy_cy",  "uxuy_cx",
     r"$500\,\langle u_x'u_y'\rangle/U_0^2$", r"$500\,\langle u_x'u_y'\rangle/U_0^2$"),
]

for ax, (key, g, ref_y, ref_x, xlabel, ylabel) in zip(axes, panels):
    ax.plot(g * vy[key], coord, color=ACCENT, lw=1.0, zorder=3, label="MR-LBM, vertical")
    ax.plot(coord, g * hx[key], color=BLACK, lw=1.0, zorder=3, label="MR-LBM, horizontal")

    r = reference(ref_y, position_first=False)
    if r is not None:
        ax.plot(r[1], r[0], "o", ms=2.8, mfc="none", mec=ACCENT, mew=0.6, ls="none",
                zorder=4, label="Prasad & Koseff, vertical")
    r = reference(ref_x, position_first=True)
    if r is not None:
        ax.plot(r[0], r[1], "s", ms=2.6, mfc="none", mec=BLACK, mew=0.6, ls="none",
                zorder=4, label="Prasad & Koseff, horizontal")

    ax.set_xlabel(r"$x/L$,  " + xlabel, labelpad=2)
    ax.set_ylabel(r"$y/L$,  " + ylabel, labelpad=2)
    ax.axhline(0, color=BLACK, lw=0.4, zorder=1)
    ax.axvline(0, color=BLACK, lw=0.4, zorder=1)

axes[0].set_xlim(-0.6, 1.05)
axes[0].set_ylim(-0.6, 1.05)
axes[0].legend(loc="lower right", fontsize=6)

fig.subplots_adjust(wspace=0.38)
fig.savefig(ROOT / "post" / "profiles.pdf")
print("  -> post/profiles.pdf")
