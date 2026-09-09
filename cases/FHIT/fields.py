"""Writes the initial field and the forcing field of the FHIT case.

Both files land in 128/forced/. The forcing is stationary, so the same file
serves the whole run; the decay phase simply omits it.
"""

import numpy as np

from parameters import N, U0, F0

cs2 = 1 / 3
OUT = "192/forced"

k = 2 * np.pi / N
i = np.arange(N)[None, None, :]
j = np.arange(N)[None, :, None]

# ---- initial condition: Taylor-Green vortices ----------------------------
with open(f"{OUT}/taylorGreen.raw", "wb") as f:
    plane = np.empty((N, N, 4), dtype=np.float32)

    for iz in range(N):
        x, y, z = k * i[0], k * j[0], k * iz

        plane[..., 0] = 1.0 + (U0 ** 2 / 16 / cs2) * (np.cos(2 * x) + np.cos(2 * y)) \
                                                   * (2 + np.cos(2 * z))
        plane[..., 1] =  U0 * np.sin(x) * np.cos(y) * np.cos(z)
        plane[..., 2] = -U0 * np.cos(x) * np.sin(y) * np.cos(z)
        plane[..., 3] = 0.0

        plane.tofile(f)

# ---- forcing: Eq. (7), stationary and divergence free --------------------
with open(f"{OUT}/force.raw", "wb") as f:
    plane = np.empty((N, N, 3), dtype=np.float32)

    for iz in range(N):
        plane[..., 0] = F0 * np.sin(2 * np.pi * j / N)      # Fx(i,j,k) = F0 sin(2 pi j / Ny)
        plane[..., 1] = F0 * np.sin(2 * np.pi * iz / N)     # Fy(i,j,k) = F0 sin(2 pi k / Nz)
        plane[..., 2] = F0 * np.sin(2 * np.pi * i / N)      # Fz(i,j,k) = F0 sin(2 pi i / Nx)

        plane.tofile(f)

print(f"{OUT}/taylorGreen.raw  {4 * N ** 3 * 4 / 2 ** 20:.0f} MiB")
print(f"{OUT}/force.raw        {3 * N ** 3 * 4 / 2 ** 20:.0f} MiB")
