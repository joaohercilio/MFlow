import glob
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

U = 1
L = 1
Re = 10
t_star = 0.1

nu = 1/Re
tau = 3*nu + 0.5
nu_latt = (tau - 0.5)/3

N = np.array([16, 32, 64])

h = L/(N - 1)
delta = h**2
u_latt = U*delta/h

def load_profile(directory):
    mesh = pv.read(sorted(glob.glob(f"{directory}/output/*.vti"))[-1])
    nx, ny, nz = mesh.dimensions
    return mesh["u"].reshape(nz, ny, nx, 3)[..., 0].mean(axis=(0, 2))

def stokes(eta, t, terms=200):
    u = np.array(eta, dtype=float)
    for k in range(1, terms + 1):
        u += (2/np.pi)*((-1)**k/k)*np.sin(k*np.pi*eta)*np.exp(-k**2*np.pi**2*t)
    return u

error = np.zeros(len(N))
phi = np.zeros(len(N))

for i, n in enumerate(N):
    profile = load_profile(str(n))

    y = np.arange(n)
    exact = u_latt[i]*stokes(y/(n - 1), t_star)

    error[i] = np.sqrt(np.sum((profile - exact)[1:-1]**2)/np.sum(exact[1:-1]**2))
    phi[i] = np.trapezoid(profile, y/(n - 1))/u_latt[i]

    plt.plot(y/(n - 1), profile/u_latt[i], "o", label=f"${n}$")

eta = np.linspace(0, 1, 400)
plt.plot(eta, stokes(eta, t_star), "k", label="analítico")
plt.xlabel("$y/H$")
plt.ylabel("$u/U$")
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


# ========= GCI

fine = N[::-1]

h = L/(fine - 1)
phi = phi[::-1]

r21, r32 = h[1]/h[0], h[2]/h[1]
e21, e32 = phi[1] - phi[0], phi[2] - phi[1]

R = e21/e32
s = np.sign(R)

p = 2.0
for _ in range(100):
    q = np.log((r21**p - s)/(r32**p - s))
    p = abs(np.log(abs(e32/e21)) + q)/np.log(r21)

ext = (r21**p*phi[0] - phi[1])/(r21**p - 1)
gci = 1.25*abs(e21/phi[0])/(r21**p - 1)
gci32 = 1.25*abs(e32/phi[1])/(r32**p - 1)

print(f"erro   = {error}")
print(f"R = {R:.4f}   p = {p:.4f}   ext = {ext:.6f}   GCI = {100*gci:.3f} %")
print(f"assintotico: GCI32/(r21^p*GCI21) = {gci32/(r21**p*gci):.4f}")

if not 0 < R < 1:
    print("R fora de (0, 1): convergencia nao monotonica, GCI sem significado")
