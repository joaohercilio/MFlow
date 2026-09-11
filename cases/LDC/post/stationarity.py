"""Stop criterion of the cavity run, from the probe records.

For every probe and velocity component the record after the transient is cut
into batches of BATCH t*. Batches longer than twice the integral time are
independent, so the scatter of their means is the honest standard error:

    SE = s_B / sqrt(B),   s_B = standard deviation of the B batch means.

Applied to the squared fluctuation (u - <u>)^2 this is the standard error of
the Reynolds stress <u'u'>, the slowest statistic. The run has converged when
SE / <u'u'> <= TOL at every probe. A component whose variance is small next to
the largest one in the cavity is judged against that floor instead of its own
value, so a quiet corner cannot hold the run hostage.

Reported and not gated: the lag-1 correlation between batches (near zero when
the batch is long enough), the integral time and the -1/N_eff bias, which is
the square of the random error and therefore always the smaller of the two.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (ROOT, ACCENT, BLACK, GREY, STEPS_PER_T, T_TRANSIENT, BATCH, probes)

TOL   = 0.05
FLOOR = 0.05          # fraction of the largest <u'u'> a component is judged against


def integral_time(x):
    """tau in samples: 1 + 2 sum rho(k), the sum cut at the first zero crossing."""
    x = x - x.mean()
    c0 = (x * x).mean()
    if c0 <= 0:
        return 1.0
    s = 0.0
    for k in range(1, len(x) // 4):
        rk = (x[:-k] * x[k:]).mean() / c0
        if rk <= 0:
            break
        s += rk
    return 1 + 2 * s


def batches(t, x):
    """Means of the complete batches of x, BATCH t* each, after the transient."""
    j = np.floor((t - T_TRANSIENT) / BATCH).astype(int)
    keep = (t >= T_TRANSIENT) & (j < j[t >= T_TRANSIENT].max())    # drop the open last batch
    j, x = j[keep], x[keep]
    return np.array([x[j == b].mean() for b in range(j.max() + 1)])


records = probes()
rows = []
qmax = 0.0

for name, (t, u) in records.items():
    w = t >= T_TRANSIENT
    if w.sum() < 10:
        continue
    for c, comp in enumerate("xyz"):
        x = u[w, c]
        f = (x - x.mean()) ** 2
        m = batches(t, u[:, c])
        q = batches(t, (u[:, c] - x.mean()) ** 2)
        if len(q) < 3:
            continue
        B = len(q)
        tau = integral_time(x)
        rows.append({
            "probe": name, "comp": comp, "B": B,
            "mean": x.mean(), "se_mean": m.std(ddof=1) / np.sqrt(B),
            "uu": f.mean(), "se_uu": q.std(ddof=1) / np.sqrt(B),
            "lag1": np.corrcoef(q[:-1], q[1:])[0, 1] if B > 3 else np.nan,
            "tau": tau / (len(x) / (t[w][-1] - t[w][0])),          # in t*
            "neff": len(x) / tau,
        })
        qmax = max(qmax, f.mean())

if not rows:
    raise SystemExit(f"fewer than 3 complete batches of {BATCH} t* after t* = {T_TRANSIENT}")

for r in rows:
    r["rel"] = r["se_uu"] / max(r["uu"], FLOOR * qmax)

rows.sort(key=lambda r: -r["rel"])
worst = rows[0]
B = worst["B"]
t_end = max(t[-1] for t, _ in records.values())

print(f"cavidade: {len(records)} sondas, t* = {t_end:.1f}, transiente {T_TRANSIENT} t*, "
      f"lotes de {BATCH} t* -> B = {B}")
print()
print(f"{'sonda':<6s} {'c':>1s} {'<u>/U0':>9s} {'SE':>8s} {'<uu>/U0^2':>10s} {'SE/<uu>':>8s} "
      f"{'lag1':>6s} {'tau t*':>7s} {'N_eff':>6s} {'1/N_eff':>8s}")
for r in rows[:12]:
    print(f"{r['probe']:<6s} {r['comp']:>1s} {r['mean']:>9.4f} {r['se_mean']:>8.1e} "
          f"{r['uu']:>10.3e} {r['rel']:>8.1%} {r['lag1']:>6.2f} {r['tau']:>7.1f} "
          f"{r['neff']:>6.0f} {1 / r['neff']:>8.1%}")
if len(rows) > 12:
    print(f"... {len(rows) - 12} linhas mais folgadas omitidas")
print()

taus = np.array([r["tau"] for r in rows])
lag = np.array([r["lag1"] for r in rows])
print(f"tempo integral: mediana {np.median(taus):.1f} t*, pior {taus.max():.1f} t*  "
      f"(lote = {BATCH} t*, precisa > 2 tau)")
print(f"lag-1 entre lotes: mediana {np.nanmedian(lag):+.2f}, pior {np.nanmax(np.abs(lag)):.2f}")
print(f"vies -1/N_eff: pior {1 / min(r['neff'] for r in rows):.1%}   "
      f"(erro aleatorio pior {worst['rel']:.1%})")
print()

if worst["rel"] <= TOL:
    print(f"CRITERIO FECHADO: pior SE/<u'u'> = {worst['rel']:.1%} <= {TOL:.0%} "
          f"({worst['probe']} {worst['comp']})")
else:
    need = int(np.ceil(B * (worst["rel"] / TOL) ** 2))
    extra = (need - B) * BATCH
    print(f"CRITERIO ABERTO: pior SE/<u'u'> = {worst['rel']:.1%} > {TOL:.0%} "
          f"({worst['probe']} {worst['comp']})")
    print(f"  extrapolando 1/sqrt(B): {need} lotes -> mais {extra} t* = "
          f"{int(extra * STEPS_PER_T)} passos em nSteps"
          + ("   (com poucos lotes a extrapolacao e grosseira)" if B < 15 else ""))

# ---- figure: the worst probe, raw record and batch means -------------------
t, u = records[worst["probe"]]
c = "xyz".index(worst["comp"])
w = t >= T_TRANSIENT
x = u[:, c]
mean = x[w].mean()
f = (x - mean) ** 2
q = batches(t, f)
tb = T_TRANSIENT + BATCH * (np.arange(len(q)) + 0.5)

fig, axes = plt.subplots(2, 1, figsize=(3.6, 3.4), sharex=True)
axes[0].plot(t, x, color=GREY, lw=0.4)
axes[0].plot(tb, batches(t, x), "o", ms=2.6, color=ACCENT, zorder=3)
axes[0].axhline(mean, color=BLACK, lw=0.6, ls=(0, (3, 2)))
axes[0].set_ylabel(rf"$u_{worst['comp']}/U_0$")

axes[1].plot(t, f, color=GREY, lw=0.4)
axes[1].plot(tb, q, "o", ms=2.6, color=ACCENT, zorder=3)
axes[1].axhline(f[w].mean(), color=BLACK, lw=0.6, ls=(0, (3, 2)))
axes[1].set_ylabel(rf"$(u_{worst['comp']}')^2/U_0^2$")
axes[1].set_xlabel(r"$t^{*}$")
axes[1].set_ylim(0, None)
for ax in axes:
    ax.axvline(T_TRANSIENT, color=GREY, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlim(0, t[-1])
fig.savefig(ROOT / "post" / "stationarity.pdf")
print(f"  -> post/stationarity.pdf ({worst['probe']} {worst['comp']})")
