"""Lid-driven cubic cavity: lattice parameters and the sampling plan.

The lid is the yMax face and moves along +x, so the symmetry plane is z = 1/2
and the two centrelines Prasad & Koseff measured on are

    vertical    (1/2, y, 1/2)   read through ux
    horizontal  (x, 1/2, 1/2)   read through uy

Lengths are taken between wall nodes, L = N - 1, and the convective time is
t* = t U0 / L.

The transient is left out by construction rather than detected: the old solver
measured it at 19 t* for Re = 3200, so the velocity snapshots the statistics
are built from start at 40 t*. One snapshot per t* is enough: the integral time
is 6 to 11 t*, so denser sampling adds no independent information. The stop
criterion is evaluated afterwards from the probe records (post/stationarity.py)
on batches of BATCH t*, which must exceed twice the integral time.
"""

import os

import numpy as np

# LDC_N and LDC_T override the resolution and the sampling length, for the
# quick runs that exercise the post-processing
N   = int(os.environ.get("LDC_N", 256))
RE  = 3200
U0  = 0.05

L   = N - 1
nu  = U0 * L / RE
tau = 0.5 + 3 * nu
Ma  = U0 * np.sqrt(3)

STEPS_PER_T = L / U0                     # one convective time, in steps

T_TRANSIENT = 40                         # t* discarded before any statistic
T_SAMPLING  = int(os.environ.get("LDC_T", 400))   # t* of sampling in the first run
BATCH       = 20                         # t* per batch of the stop criterion

PROBE_INTERVAL = 64                      # steps; ~80 samples per t*, Nyquist ~40 / t*
CHECKPOINT_T   = 50                      # t* between checkpoints

# one velocity snapshot per t* (201 MB each at N = 256), on a multiple of the
# probe interval so the two schedules line up
VTI_INTERVAL = int(round(STEPS_PER_T / PROBE_INTERVAL)) * PROBE_INTERVAL

# the paper's ten spectrum stations, as fractions of L along each centreline
STATIONS = {"1": 1 / 128, "5": 5 / 128, "64": 64 / 128, "123": 123 / 128, "127": 127 / 128}


def node(fraction, n=N):
    """Nearest node to a fraction of the wall-to-wall length, kept off the wall nodes."""
    return int(np.clip(round(fraction * (n - 1)), 1, n - 2))


if __name__ == "__main__":
    print(f"N       = {N}")
    print(f"Re      = {RE}")
    print(f"U0      = {U0}      Ma = {Ma:.4f}")
    print(f"nu      = {nu:.8f}")
    print(f"tau     = {tau:.8f}")
    print(f"t*      = {STEPS_PER_T:.0f} steps")
    print(f"probes  every {PROBE_INTERVAL} steps = {STEPS_PER_T / PROBE_INTERVAL:.1f} samples / t*")
    print(f"vti     every {VTI_INTERVAL} steps = {STEPS_PER_T / VTI_INTERVAL:.2f} snapshots / t*")
    print(f"run     = {T_TRANSIENT} + {T_SAMPLING} t*")
