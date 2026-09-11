"""Anisotropy of the Reynolds stresses: where the cavity is close to isotropic.

Two views of the same tensor b_ij = R_ij / R_kk - delta_ij / 3:

  lumley_probes.pdf   one point per probe on the Lumley triangle, from the
                      time record of each probe after the transient
  lumley_field.pdf    the invariant eta_b = sqrt(-II_b / 3) of the averaged
                      field on the symmetry plane z = 1/2: zero is isotropic,
                      the boundaries of the triangle are 1/3 (one component)
                      and 1/6 (two components). Nodes are also binned onto the
                      triangle, which is the realisability check.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from common import (ROOT, ACCENT, BLACK, GREY, N, T_TRANSIENT, node, probes, Statistics,
                    anisotropy, lumley_triangle)

# ---- probes -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.5))
lumley_triangle(ax)

rows = []
for name, (t, u) in probes().items():
    w = t >= T_TRANSIENT
    if w.sum() < 100:
        continue
    c = np.cov(u[w].T, ddof=0)
    R = np.array([c[0, 0], c[1, 1], c[2, 2], c[0, 1], c[0, 2], c[1, 2]])
    _, xi, eta = anisotropy(R)
    rows.append((name, xi, eta))
    station = name[0] in "vh"
    ax.plot(xi, eta, "s" if station else "o", ms=3.0 if station else 2.6,
            mfc="none" if station else ACCENT, mec=BLACK if station else "none",
            mew=0.6, zorder=4)

ax.plot([], [], "s", ms=3.0, mfc="none", mec=BLACK, mew=0.6, label="centreline stations")
ax.plot([], [], "o", ms=2.6, mfc=ACCENT, mec="none", label="quarter-point grid")
ax.legend(loc="upper left", bbox_to_anchor=(0.015, 1.0), fontsize=6,
          handlelength=1.2, handletextpad=0.4, labelspacing=0.25)
fig.savefig(ROOT / "post" / "lumley_probes.pdf")

rows.sort(key=lambda r: r[2])
print(f"anisotropia nas sondas ({len(rows)}), do mais isotropico ao menos:")
for name, xi, eta in rows[:5]:
    print(f"  {name:<6s} xi = {xi:+.3f}   eta = {eta:.3f}")
print("  ...")
for name, xi, eta in rows[-5:]:
    print(f"  {name:<6s} xi = {xi:+.3f}   eta = {eta:.3f}")

# ---- field ------------------------------------------------------------------
s = Statistics()
mid = node(0.5)
b, xi, eta = anisotropy(s.R[:, mid, :, :])                 # plane z = 1/2, [y, x]

fig, ax = plt.subplots(figsize=(3.2, 3.0))
coord = np.arange(N) / (N - 1)
im = ax.pcolormesh(coord, coord, eta, cmap="Greys", vmin=0, vmax=1 / 3, rasterized=True,
                   shading="nearest")
ax.contour(coord, coord, eta, levels=[0.10], colors=ACCENT, linewidths=0.5)
ax.set_aspect("equal")
ax.set_xlabel(r"$x/L$", labelpad=1)
ax.set_ylabel(r"$y/L$", labelpad=1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 1 / 6, 1 / 3])
bar.ax.set_yticklabels(["0", "1/6", "1/3"])
bar.set_label(r"$\eta$", labelpad=1)
bar.outline.set_linewidth(0.6)
fig.savefig(ROOT / "post" / "lumley_field.pdf")

# every fluid node of the cavity on the triangle
_, xi3, eta3 = anisotropy(s.R)
ok = np.isfinite(xi3) & np.isfinite(eta3)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
h, xe, ye = np.histogram2d(xi3[ok].ravel(), eta3[ok].ravel(), bins=[140, 90],
                           range=[[-0.2, 0.36], [0, 0.36]])
ax.pcolormesh(xe, ye, np.ma.masked_equal(h.T, 0), cmap="Greys", norm=LogNorm(),
              rasterized=True)
lumley_triangle(ax)
fig.savefig(ROOT / "post" / "lumley_nodes.pdf")

outside = (eta3[ok] > np.sqrt(1 / 27 + 2 * np.clip(xi3[ok], -1 / 6, 1 / 3) ** 3) + 1e-3).mean()
print(f"campo: eta mediano no plano z = 1/2 = {np.nanmedian(eta):.3f}, "
      f"fracao dos nos fora do triangulo = {outside:.2e}")
print("  -> post/lumley_probes.pdf, post/lumley_field.pdf, post/lumley_nodes.pdf")
