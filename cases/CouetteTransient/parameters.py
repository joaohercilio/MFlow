import numpy as np

U = 1
L = 1
Re = 10
t_star = 0.1

nu = 1/Re
tau = 3*nu + 0.5

N = np.array([16, 32, 64])

h = L/(N - 1)
delta = h**2

u_latt = U*delta/h

T = t_star*L**2/nu
N_STEPS = T/delta

# nos dentro da profundidade de difusao sqrt(nu*t)
layer = np.sqrt(t_star)*(N - 1)/L

print("tau = ", tau)
print(f"amostragem em t* = {t_star}  (permanente em t* ~ 1, ou seja T = {T:.0f})")
for i in range(len(N)):
    print(f"N = {N[i]:3d}   u_latt = {u_latt[i]:.6f}   Ma = {u_latt[i]*np.sqrt(3):.3f}   "
          f"N_STEPS = {N_STEPS[i]:.0f}   camada = {layer[i]:.1f} nos")
