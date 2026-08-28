import numpy as np

nx = ny = nz = 384
Re = 2500
T = 20

L       = nx/(2*np.pi)
h       = 1/L
nu      = 1/Re
tau     = 0.5 + 3*nu
u0      = Re*nu/L
N_STEPS = round(T/h**2)

print("tau = ", tau)
print("u0 = ",u0)
print("N_STEPS = ",N_STEPS)

z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")

kx, ky, kz = 2 * np.pi * x / nx, 2 * np.pi * y / ny, 2 * np.pi * z / nz

ux =  u0 * np.sin(kx) * np.cos(ky) * np.cos(kz)
uy = -u0 * np.cos(kx) * np.sin(ky) * np.cos(kz)
uz = np.zeros_like(ux)

rho = 1.0 + (u0 * u0 / 16.0) * (np.cos(2 * kx) + np.cos(2 * ky)) * (2 + np.cos(2 * kz))

k = 2 * np.pi / nx

sxx = u0 * k * np.cos(kx) * np.cos(ky) * np.cos(kz)
sxy = np.zeros_like(sxx)
sxz = -0.5 * u0 * k * np.sin(kx) * np.cos(ky) * np.sin(kz)
syy = -sxx
syz = 0.5 * u0 * k * np.cos(kx) * np.sin(ky) * np.sin(kz)
szz = np.zeros_like(sxx)

field = np.stack([rho, ux, uy, uz, sxx, sxy, sxz, syy, syz, szz], axis=-1).astype(np.float32)

field.tofile("taylorGreen.raw")

