"""Local Kolmogorov length and whether the grid resolves it everywhere.

eta = (nu^3 / eps)^(1/4) with eps the turbulent dissipation 2 nu <s'_ab s'_ab>
of the fluctuating strain rate, node by node. In lattice units dx = 1, so
eta itself is the cells-per-Kolmogorov-length ratio eta+ and the strict DNS
criterion is eta+ >= 1 (Pope). A single eta from the volume-averaged
dissipation hides the walls, where the dissipation peaks, so the map is the
minimum along z of eta+ at each (x, y): the grid must resolve the worst node
of every column.

The first node layer sits on the wall, where the strain rate from the moments
depends on the boundary treatment; its eta+ is reported separately.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from common import ROOT, ACCENT, BLACK, N, RE, nu, U0, L, Statistics

s = Statistics()
eta = s.eta()                                        # [z, y, x], inf where eps = 0
eps = s.eps * U0 ** 3 / L

interior = np.zeros(eta.shape, bool)
interior[1:-1, 1:-1, 1:-1] = True
finite = np.isfinite(eta)

eta_global = (nu ** 3 / eps[finite].mean()) ** 0.25
eta_in = eta[interior & finite]
eta_wall = eta[~interior & finite]

print(f"escala de Kolmogorov, Re = {RE}, N = {N}, {s.samples} amostras")
print(f"  eta+ da dissipacao media no volume   {eta_global:.3f}")
print(f"  eta+ local, interior: mediana {np.median(eta_in):.3f}   "
      f"percentil 0.1% {np.percentile(eta_in, 0.1):.3f}   minimo {eta_in.min():.3f}")
print(f"  eta+ local, camada de parede: minimo {eta_wall.min():.3f}")
print(f"  nos do interior com eta+ < 1: {(eta_in < 1).mean():.2e}")

k = np.unravel_index(np.argmin(np.where(interior & finite, eta, np.inf)), eta.shape)
print(f"  ponto mais exigente do interior: (x, y, z)/L = "
      f"({k[2] / L:.2f}, {k[1] / L:.2f}, {k[0] / L:.2f})")

# eta / L is a property of the flow, so eta+ scales with N - 1
for target in (1.0, 0.5, 0.32):
    print(f"  N para eta+ >= {target:.2f} em todo o interior: "
          f"{int(np.ceil((N - 1) * target / eta_in.min())) + 1}")

# ---- map: minimum along z, red below 1 and grey above -----------------------
column = np.where(finite, eta, np.inf)[1:-1, 1:-1, 1:-1].min(axis=0)   # interior only, [y, x]
column = np.where(np.isfinite(column), column, np.nan)

edges = [0, 0.5, 0.75, 1.0, 1.5, 2, 3, 5, 10, 100]
colors = ["#B0121B", "#D63B3B", "#EF8A8A", "#9E9E9E", "#8A8A8A", "#767676", "#616161",
          "#4A4A4A", "#303030"]
cmap = ListedColormap(colors)
norm = BoundaryNorm(edges, cmap.N)

fig, ax = plt.subplots(figsize=(3.2, 3.0))
coord = np.arange(1, N - 1) / (N - 1)
im = ax.pcolormesh(coord, coord, column, cmap=cmap, norm=norm, rasterized=True,
                   shading="nearest")
ax.contour(coord, coord, column, levels=[1.0], colors=BLACK, linewidths=0.6)
ax.set_aspect("equal")
ax.set_xlabel(r"$x/L$", labelpad=1)
ax.set_ylabel(r"$y/L$", labelpad=1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0.5, 1, 2, 5, 10])
bar.set_label(r"$\min_z\,\eta/\Delta x$", labelpad=1)
bar.outline.set_linewidth(0.6)
fig.savefig(ROOT / "post" / "kolmogorov.pdf")
print("  -> post/kolmogorov.pdf")
