"""Forced homogeneous isotropic turbulence: lattice parameters.

Follows the setup of the reference paper: Taylor-Green initial condition, held
by the stationary divergence-free forcing of its Eq. (7), whose amplitude is

    F0 = Cf rho U0^2 / N ,   Cf = 0.2 .

The Reynolds number here is the box one, Re = U0 N / nu, which is what sets the
viscosity. Two scalings follow from this parametrisation and were confirmed by
pilot runs at 128 and 192:

    u_rms does not depend on N, since F0 N = Cf U0^2 is fixed
    Re_lambda ~ sqrt(Re), and does not depend on N either
    eta ~ N Re^(-3/4)

so Re alone sets the Taylor-scale Reynolds number and N alone buys resolution.
Re = 2303 was chosen to land on Re_lambda = 71.6, the first station of
Comte-Bellot and Corrsin (1971), which the decay phase is compared against.
"""

import numpy as np

N   = 192
U0  = 0.043
RE  = 2303
CF  = 0.2

nu   = U0 * N / RE
tau  = 0.5 + 3 * nu
F0   = CF * U0 ** 2 / N
Ma   = U0 * np.sqrt(3)

print(f"N       = {N}")
print(f"nu      = {nu:.8f}")
print(f"tau     = {tau:.8f}")
print(f"F0      = {F0:.8e}")
print(f"Ma      = {Ma:.4f}")
print()
print("resolucao: em unidades de rede dx = 1, entao eta/dx >= 1 equivale a")
print(f"    eps <= nu^3 = {nu ** 3:.4e}")
print()
print("apos a rodada, de globalQuantities/turbulence.dat (some as colunas / N^3):")
print("    u_rms     = sqrt(2 Ek / 3)")
print("    eta       = (nu^3 / eps)^(1/4)")
print("    Re_lambda = sqrt(15 u_rms^4 / (nu eps))")
print()
print("medido nas pilotos, na janela estatistica:")
print("    N = 128, Re = 2500:  Re_lambda = 74.6   eta/dx = 0.75")
print("    N = 192, Re = 2303:  Re_lambda = 72.8   eta/dx = 1.18")
print()
print("o giro de grande escala L/u_rms vale ~7450 passos, entao a janela")
print("estatistica precisa de algumas centenas de milhares de passos")
