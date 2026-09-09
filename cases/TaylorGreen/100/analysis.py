import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def load_turbulence_file(path):
    return pd.read_csv(path, sep=r"\s+", comment="#", names = ["step", "energy", "dissipation"])

def normalize(df, n):
    L, N = n/(2*np.pi), n**3
    u0 = 1/L
    df["time"] = df["step"]*u0/L
    df["energy"] /= N*u0**2
    df["dissipation"] *= L/(N*u0**3)
    return df

n = np.array([64, 128, 256])

df = {k: normalize(load_turbulence_file(f"{k}/globalQuantities/turbulence.dat"), k) for k in n}

for k in n:
    plt.plot(df[k]["time"], df[k]["dissipation"], label=f"${k}^3$")

plt.xlabel("$t^*$")
plt.ylabel(r"$\varepsilon$")
plt.xlim(0, 20)
plt.ylim(0)
plt.legend()
plt.show()

for k in n:
    plt.plot(df[k]["time"], df[k]["energy"], label=f"${k}^3$")

plt.xlabel("$t^*$")
plt.ylabel("$E_k$")
plt.xlim(0, 20)
plt.ylim(0)
plt.legend()
plt.show()


# ========= GCI

fine = n[::-1]

h = 2*np.pi/fine
phi = np.array([df[k]["dissipation"].max() for k in fine])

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

print(f"phi (fina -> grossa) = {phi}")
print(f"R = {R:.4f}   p = {p:.4f}   ext = {ext:.8f}   GCI = {100*gci:.3f} %")
print(f"assintotico: GCI32/(r21^p*GCI21) = {gci32/(r21**p*gci):.4f}")

if not 0 < R < 1:
    print("R fora de (0, 1): convergencia nao monotonica, GCI sem significado")
