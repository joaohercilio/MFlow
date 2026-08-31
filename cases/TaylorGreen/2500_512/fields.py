import numpy as np

nx = ny = nz = 512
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

# Coordenadas 1D: o campo 3D e' gerado por broadcasting, um plano z por vez,
# para nao alocar ~30 GiB de arrays 3D intermediarios.
kx = (2 * np.pi / nx) * np.arange(nx)              # shape (nx,)  -> eixo x
ky = (2 * np.pi / ny) * np.arange(ny)[:, None]     # shape (ny,1) -> eixo y

k = 2 * np.pi / nx

plane = np.empty((ny, nx, 10), dtype=np.float32)

with open("taylorGreen.raw", "wb") as f:
    for iz in range(nz):
        kz = 2 * np.pi * iz / nz

        ux =  u0 * np.sin(kx) * np.cos(ky) * np.cos(kz)
        uy = -u0 * np.cos(kx) * np.sin(ky) * np.cos(kz)

        rho = 1.0 + (u0 * u0 / 16.0) * (np.cos(2 * kx) + np.cos(2 * ky)) * (2 + np.cos(2 * kz))

        sxx = u0 * k * np.cos(kx) * np.cos(ky) * np.cos(kz)
        sxz = -0.5 * u0 * k * np.sin(kx) * np.cos(ky) * np.sin(kz)
        syz = 0.5 * u0 * k * np.cos(kx) * np.sin(ky) * np.sin(kz)

        plane[..., 0] = rho
        plane[..., 1] = ux
        plane[..., 2] = uy
        plane[..., 3] = 0.0      # uz
        plane[..., 4] = sxx
        plane[..., 5] = 0.0      # sxy
        plane[..., 6] = sxz
        plane[..., 7] = -sxx     # syy
        plane[..., 8] = syz
        plane[..., 9] = 0.0      # szz

        plane.tofile(f)
