import glob
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

U = 1
L = 1
Re = 10

nu = 1/Re
F = 8*nu*U/L**2
tau = 3*nu + 0.5
nu_latt = (tau - 0.5)/3

N = np.array([16, 32, 64])

h = L/(N - 1)
delta = h**2
u_latt = U*delta/h
F_latt = F*delta**2/h

def load_profile(directory):
    mesh = pv.read(sorted(glob.glob(f"{directory}/output/*.vti"))[-1])
    nx, ny, nz = mesh.dimensions
    return mesh["u"].reshape(nz, ny, nx, 3)[..., 0].mean(axis=(0, 2))

error = np.zeros(len(N))

for i, n in enumerate(N):
    profile = load_profile(str(n))

    y = np.arange(n)
    exact = F_latt[i]/(2*nu_latt)*y*(n - 1 - y)

    error[i] = np.sqrt(np.sum((profile - exact)[1:-1]**2)/np.sum(exact[1:-1]**2))

    plt.plot(y/(n - 1), profile/u_latt[i], "o", label=f"${n}$")

plt.plot(np.linspace(0, 1, 200), 4*np.linspace(0, 1, 200)*(1 - np.linspace(0, 1, 200)), "k", label="analítico")
plt.xlabel("$y/H$")
plt.ylabel("$u/u_{max}$")
plt.legend()
plt.show()

plt.loglog(N, error, "o-", label="erro")
plt.loglog(N, error[0]*(N[0]/N), "k--", label=r"$O(\Delta x)$")
plt.loglog(N, error[0]*(N[0]/N)**2, "k:", label=r"$O(\Delta x^2)$")

plt.xticks(N, N)
plt.xlabel("$N$")
plt.ylabel("erro")
plt.legend()
plt.show()
