"""Folds the velocity snapshots into the averaged fields, once.

Reads every vti/step_*.vti from the transient on and accumulates, by Welford's
running update in float64,

    <u_i>            mean velocity
    M_ij             co-moments of the velocity, R_ij = M_ij / (n - 1)
    <S_ij>, M_SS     mean strain rate and the co-moment of its fluctuation,
                     eps = 2 nu M_SS / (n - 1)

with S_ij from central differences of the snapshot (one-sided on the walls).
The result is cached as statistics.npz next to the snapshots; the other
scripts read that through common.Statistics.
"""

import sys
import time

import numpy as np
import pyvista as pv

from common import CASE, N, STEPS_PER_T, T_TRANSIENT

OFF = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]          # xx yy zz xy xz yz

files = sorted(CASE.glob("vti/step_*.vti"))
files = [f for f in files if int(f.stem.split("_")[1]) >= T_TRANSIENT * STEPS_PER_T]
if not files:
    sys.exit(f"no snapshot at or after t* = {T_TRANSIENT} in {CASE / 'vti'}")

shape = (N, N, N)
mean_u = np.zeros((3,) + shape)
M_uu = np.zeros((6,) + shape)
mean_S = np.zeros((6,) + shape)
M_SS = np.zeros(shape)

started = time.time()
for n, path in enumerate(files, start=1):
    u = pv.read(path)["u"].reshape(shape + (3,)).astype(np.float64)
    u = np.moveaxis(u, -1, 0)                                    # [3, z, y, x]

    # velocity gradient du_i/dx_j; np.gradient returns derivatives along z, y, x
    grad = [np.gradient(u[i]) for i in range(3)]                 # grad[i][axis], axis 0 = z
    S = np.stack([0.5 * (grad[i][2 - j] + grad[j][2 - i]) for i, j in OFF])

    inv = 1.0 / n
    d_old = u - mean_u
    mean_u += d_old * inv
    d_new = u - mean_u
    M_uu += np.stack([d_old[i] * d_new[j] for i, j in OFF])

    d_old = S - mean_S
    mean_S += d_old * inv
    d_new = S - mean_S
    M_SS += (d_old[:3] * d_new[:3]).sum(axis=0) + 2 * (d_old[3:] * d_new[3:]).sum(axis=0)

    if n % 25 == 0 or n == len(files):
        print(f"  {n:4d}/{len(files)} snapshots, {time.time() - started:5.0f} s", flush=True)

np.savez(CASE / "vti" / "statistics.npz", samples=len(files),
         step=int(files[-1].stem.split("_")[1]),
         u=mean_u.astype(np.float32), M_uu=M_uu.astype(np.float32),
         S=mean_S.astype(np.float32), M_SS=M_SS.astype(np.float32))
print(f"  -> {CASE / 'vti' / 'statistics.npz'}: {len(files)} samples")
