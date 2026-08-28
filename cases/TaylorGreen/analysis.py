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

path_128 = "2500_128/globalQuantities/turbulence.dat"
path_256 = "2500_256/globalQuantities/turbulence.dat"
path_384 = "2500_384/globalQuantities/turbulence.dat"
path_dns = "DNS/TGV_Re2500.dat"

df_128 = normalize(load_turbulence_file(path_128), 128)
df_256 = normalize(load_turbulence_file(path_256), 256)
df_384 = normalize(load_turbulence_file(path_384), 384)
df_dns = load_dns_file(path_dns)

plt.plot(df_dns["time"], df_dns["dissipation"], "k", label="DNS 768$^3$")
plt.plot(df_128["time"], df_128["dissipation"], label="128$^3$")
plt.plot(df_256["time"], df_256["dissipation"], label="256$^3$")
plt.plot(df_384["time"], df_384["dissipation"], label="384$^3$")

plt.xlabel("$t^*$")
plt.ylabel(r"$\varepsilon$")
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

error_128 = error(df_128, df_dns)
error_256 = error(df_256, df_dns)
error_384 = error(df_384, df_dns)

n = np.array([128, 256, 384])
e = np.array([error_128, error_256, error_384])

plt.loglog(n, e, "o-", label="erro")
plt.loglog(n, e[0]*(n[0]/n), "k--", label=r"$O(\Delta)$")
plt.loglog(n, e[0]*(n[0]/n)**2, "k:", label=r"$O(\Delta^2)$")

plt.xticks(n, n)
plt.xlabel("$n$")
plt.ylabel("erro")
plt.legend()
plt.show()
