"""Forced phase: energy balance and return to isotropy."""

import numpy as np
import matplotlib.pyplot as plt

from common import (ROOT, FORCED, ACCENT, BLACK, GREY, turbulence, anisotropy)

T_STAT = 100_000

q = turbulence(FORCED)
s = q["step"]
window = s >= T_STAT

Te = (q["L"] / q["urms"])[window].mean()

print("fase forcada")
print(f"  giro de grande escala L/u_rms = {Te:.0f} passos")
print(f"  janela estatistica            = {(s[-1] - T_STAT) / Te:.0f} giros, {window.sum()} amostras")
for k, fmt in (("Ek", ".4e"), ("eps", ".4e"), ("FdotU", ".4e"),
               ("urms", ".5f"), ("eta", ".3f"), ("Rel", ".1f"), ("L", ".1f")):
    print(f"  {k:<6s} = {q[k][window].mean():{fmt}}  +- {100 * q[k][window].std() / q[k][window].mean():.1f} %")

# ---- energy balance ------------------------------------------------------
residual = np.abs(q["eps"] / (-np.gradient(q["Ek"], s) + q["FdotU"]) - 1)
print(f"  |eps / (-dEk/dt + <F.u>) - 1| mediano = {np.median(residual[window]):.2e}")

fig, ax = plt.subplots(figsize=(3.8, 2.5))
ax.plot(s / Te, residual, color=ACCENT, lw=0.5, alpha=0.30)
w = 15
ax.plot((s / Te)[w - 1:], np.convolve(residual, np.ones(w) / w, mode="valid"),
        color=ACCENT, lw=1.0)
ax.axvline(T_STAT / Te, color=GREY, lw=0.7, ls=(0, (3, 2)))
ax.set_xlabel(r"$t^{*}$")
ax.set_ylabel(r"$\left|\ \frac{\varepsilon}"
              r"{-\,\mathrm{d}k/\mathrm{d}t\ +\ \langle \mathbf{F}\cdot\mathbf{u}\rangle}"
              r"\ -\ 1\right|$", fontsize=10, labelpad=2)
ax.set_xlim(0, (s / Te)[-1])
ax.set_ylim(0, 0.05)
fig.savefig(ROOT / "post" / "balance.pdf")

# ---- Lumley triangle -----------------------------------------------------
b, x, y = anisotropy(q["R"])
print(f"  anisotropia: x = {x[window].mean():+.4f} +- {x[window].std():.4f}   "
      f"y = {y[window].mean():.4f} +- {y[window].std():.4f}")

fig, ax = plt.subplots(figsize=(3.4, 2.5))

xb = np.linspace(-1 / 6, 1 / 3, 400)
ax.plot(xb, np.sqrt(1 / 27 + 2 * xb ** 3), color=BLACK, lw=0.8)   # axisymmetric limit
ax.plot([0, 1 / 3], [0, 1 / 3], color=BLACK, lw=0.8)              # one-component limit
ax.plot([0, -1 / 6], [0, 1 / 6], color=BLACK, lw=0.8)             # two-component limit

# the anisotropic Taylor-Green start relaxes onto a cloud around the isotropic
# vertex; linking consecutive samples of that cloud would carry no information
ax.plot(x[~window], y[~window], color=GREY, lw=0.5, alpha=0.75, zorder=2,
        label="transient")
ax.plot(x[window], y[window], ls="none", marker="o", ms=1.5, mfc=ACCENT,
        mec="none", alpha=0.28, zorder=3)
ax.plot([], [], ls="none", marker="o", ms=2.4, mfc=ACCENT, mec="none",
        label="stationary")
ax.plot(x[0], y[0], "o", ms=3.4, markerfacecolor="w", markeredgecolor=BLACK,
        markeredgewidth=0.8, zorder=6, label="start")

ax.text(0.250, 0.237, "one component", fontsize=5.5, ha="left", va="center")
ax.text(-0.145, 0.127, "two components", fontsize=5.5, ha="right", va="center")
ax.text(0.065, 0.207, "axisymmetric", fontsize=5.5, ha="center", va="bottom")
ax.text(0.000, -0.018, "isotropic", fontsize=5.5, ha="center", va="top")

ax.set_aspect("equal")
ax.set_xlabel(r"$\xi$", labelpad=1)
ax.set_ylabel(r"$\eta$", labelpad=1)
ax.set_xlim(-0.31, 0.43)
ax.set_ylim(-0.060, 0.372)
ax.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
ax.set_yticks([0.0, 0.1, 0.2, 0.3])
ax.legend(loc="upper left", bbox_to_anchor=(0.015, 1.0), fontsize=6,
          handlelength=1.2, handletextpad=0.4, labelspacing=0.25)

fig.savefig(ROOT / "post" / "lumley.pdf")
print("  -> post/balance.pdf, post/lumley.pdf")
