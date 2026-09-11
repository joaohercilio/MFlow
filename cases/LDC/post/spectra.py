"""Frequency spectra at the ten centreline stations, Figs. 14 and 15 of
Ferrari et al. (2024).

The vertical stations are read through ux and the horizontal ones through uy.
Welch's estimate: segments of NPERSEG samples with a Hann window and 50%
overlap, averaged. Frequency in units of 1/t*, the density in U0^2 t*.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from common import (ROOT, ACCENT, BLACK, GREY, STEPS_PER_T, T_TRANSIENT, STATIONS,
                    probes)

SEGMENT = 25.0                                  # t* per Welch segment

records = probes()
fs = None

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
styles = [(BLACK, "-"), (ACCENT, "-"), (GREY, "-"), (ACCENT, (0, (3, 1.5))), (BLACK, (0, (3, 1.5)))]

for ax, line, comp, label in ((axes[0], "v", 0, "u_x"), (axes[1], "h", 1, "u_y")):
    for (tag, frac), (color, ls) in zip(STATIONS.items(), styles):
        name = f"{line}{tag}"
        if name not in records:
            continue
        t, u = records[name]
        w = t >= T_TRANSIENT
        fs = 1 / np.median(np.diff(t))                          # samples per t*
        nperseg = int(SEGMENT * fs)
        if w.sum() < 2 * nperseg:
            fs = None
            continue
        f, p = welch(u[w, comp] - u[w, comp].mean(), fs=fs, nperseg=nperseg, window="hann")
        ax.loglog(f[1:], p[1:], color=color, ls=ls, lw=0.8,
                  label=rf"${tag}/128$")
    ax.set_xlabel(r"$f\,L/U_0$")
    ax.text(0.97, 0.95, rf"${label}$", transform=ax.transAxes, ha="right", va="top")

# the float32 probe record bottoms out around 1e-14 U0^2 t*; nothing below is signal
axes[0].set_ylim(1e-13, None)
axes[0].set_ylabel(r"$E_{uu}(f)\,/\,(U_0^2\,L/U_0)$")
axes[0].legend(loc="lower left", fontsize=6, title="station", title_fontsize=6)
fig.subplots_adjust(wspace=0.08)
fig.savefig(ROOT / "post" / "spectra.pdf")

if fs is None:
    print(f"espectros: menos de {2 * SEGMENT:.0f} t* apos o transiente; nada plotado")
else:
    print(f"espectros: {fs:.1f} amostras/t*, Nyquist {fs / 2:.1f}/t*, "
          f"segmentos de {SEGMENT:.0f} t*")
print("  -> post/spectra.pdf")
