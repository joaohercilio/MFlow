import numpy as np

U = 1
L = 1
Re = 10
T = 20

nu = 1/Re
tau = 3*nu + 0.5

N = np.array([16, 32, 64])

h = L/(N - 1)
delta = h**2

u_latt = U*delta/h

N_STEPS = T/delta

print("tau = ", tau)
for i in range(len(N)):
    print(f"N = {N[i]:3d}   u_latt = {u_latt[i]:.6f}   Ma = {u_latt[i]*np.sqrt(3):.3f}   N_STEPS = {N_STEPS[i]:.0f}")
