import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def load_turbulence_file(path):
    return pd.read_csv(path, sep=r"\s+", comment="#", names = ["step", "energy", "dissipation"])

def load_dns_file(path):
    return pd.read_csv(path, sep=r"\s+", comment="#", usecols=[0, 1, 3], names = ["time", "energy", "dissipation"])

def normalize(df, n):
    L, N = n/(2*np.pi), n**3
    u0 = 1/L
    df["time"] = df["step"]*u0/L
    df["energy"] /= N*u0**2
    df["dissipation"] *= L/(N*u0**3)
    return df

n = np.array([128, 256, 384])

df = {k: normalize(load_turbulence_file(f"2500_{k}/globalQuantities/turbulence.dat"), k) for k in n}
df_dns = load_dns_file("DNS/TGV_Re2500.dat")

plt.plot(df_dns["time"], df_dns["dissipation"], "k", label="DNS 768$^3$")
for k in n:
    plt.plot(df[k]["time"], df[k]["dissipation"], label=f"${k}^3$")

plt.xlabel("$t^*$")
plt.ylabel(r"$\varepsilon$")
plt.xlim(0,20)
plt.ylim(0)
plt.legend()
plt.show()

plt.plot(df_dns["time"], df_dns["energy"], "k", label="DNS 768$^3$")
for k in n:
    plt.plot(df[k]["time"], df[k]["energy"], label=f"${k}^3$")

plt.xlabel("$t^*$")
plt.ylabel("$E_k$")
plt.xlim(0,20)
plt.ylim(0)
plt.legend()
plt.show()

# ========= ERRO


def error(df, dns):
    def rms(a, b):
        return np.sqrt(np.sum((a - b)**2) / np.sum(b**2))

    energy = np.interp(dns["time"], df["time"], df["energy"])
    dissipation = np.interp(dns["time"], df["time"], df["dissipation"])

    return 0.5*(rms(energy, dns["energy"]) + rms(dissipation, dns["dissipation"]))

e = np.array([error(df[k], df_dns) for k in n])

plt.loglog(n, e, "o-", label="erro")
plt.loglog(n, e[0]*(n[0]/n), "k--", label=r"$O(\Delta)$")
plt.loglog(n, e[0]*(n[0]/n)**2, "k:", label=r"$O(\Delta^2)$")

plt.xticks(n, n)
plt.xlabel("$n$")
plt.ylabel("erro")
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

print(f"R = {R:.4f}   p = {p:.4f}   ext = {ext:.6f}   GCI = {100*gci:.2f} %")



# ========= MASS

def load_conservation_file(path):
    return pd.read_csv(path, sep=r"\s+", comment="#", names = ["step", "mass", "px", "py", "pz"])

conservation = load_conservation_file("2500_128/globalQuantities/conservation.dat")

m = conservation["mass"]

plt.plot(conservation["step"]*(2*np.pi/128)**2, m/m[0] - 1, label="128$^3$")

plt.xlabel("$t^*$")
plt.ylabel(r"$\Delta m/m_0$")
plt.legend()
plt.show()
