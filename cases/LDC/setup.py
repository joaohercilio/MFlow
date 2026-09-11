"""Writes N/case.dict: the lid, the sampling schedule and the 36 probes."""

import pathlib

from parameters import (N, U0, tau, STEPS_PER_T, T_TRANSIENT, T_SAMPLING, PROBE_INTERVAL,
                        VTI_INTERVAL, CHECKPOINT_T, STATIONS, node)

OUT = pathlib.Path(__file__).resolve().parent / f"{N}"
OUT.mkdir(exist_ok=True)

mid = node(0.5)

# ten stations of Ferrari et al. (2024), Figs. 14 and 15: five on each centreline
probes = {}
for tag, frac in STATIONS.items():
    probes[f"v{tag}"] = (mid, node(frac), mid)         # vertical line, ux
    probes[f"h{tag}"] = (node(frac), mid, mid)         # horizontal line, uy

# a 3 x 3 x 3 grid at the quarter points, for the anisotropy map and the stop
# criterion; its centre would repeat v64 and h64, so it is left out
for i, fx in enumerate((0.25, 0.5, 0.75), start=1):
    for j, fy in enumerate((0.25, 0.5, 0.75), start=1):
        for k, fz in enumerate((0.25, 0.5, 0.75), start=1):
            if (i, j, k) == (2, 2, 2):
                continue
            probes[f"g{i}{j}{k}"] = (node(fx), node(fy), node(fz))

# step counts, rounded to the snapshot interval so every schedule lines up
start = int(round(T_TRANSIENT * STEPS_PER_T / VTI_INTERVAL)) * VTI_INTERVAL
steps = start + int(round(T_SAMPLING * STEPS_PER_T / VTI_INTERVAL)) * VTI_INTERVAL
checkpoint = int(round(CHECKPOINT_T * STEPS_PER_T / VTI_INTERVAL)) * VTI_INTERVAL

lines = [
    "geometry", "{", f"    nx              {N};", f"    ny              {N};",
    f"    nz              {N};", "}", "",
    "collision", "{", f"    tau             {tau:.8f};", "}", "",
    "timeControl", "{", f"    nSteps          {steps};", "}", "",
    "boundaries", "{",
    "    xMin            wall;", "    xMax            wall;",
    "    yMin            wall;", f"    yMax            movingWall {U0} 0 0;",
    "    zMin            wall;", "    zMax            wall;", "}", "",
    "vti", "{",
    f"    writeInterval   {VTI_INTERVAL};", f"    startStep       {start};",
    "    fields          (u);", "}", "",
    "globalQuantities", "{",
    f"    conservation    {{ writeInterval    {PROBE_INTERVAL * 8}; }}",
    f"    turbulence      {{ writeInterval    {PROBE_INTERVAL * 8}; }}", "}", "",
    "probes", "{", f"    writeInterval   {PROBE_INTERVAL};",
]
lines += [f"    {name:<8s}        {x} {y} {z};" for name, (x, y, z) in probes.items()]
lines += ["}", "", "checkpoint", "{", f"    writeInterval   {checkpoint};", "}", ""]

(OUT / "case.dict").write_text("\n".join(lines))

print(f"{OUT / 'case.dict'}: {len(probes)} probes, snapshots from step {start}, "
      f"{steps} steps = {steps / STEPS_PER_T:.0f} t*, checkpoint every {checkpoint} steps")
