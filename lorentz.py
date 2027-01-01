#!/usr/bin/env python3
"""
Ajuste de Lorentzianas aos picos do espectro do GOLF e calculo das
separacoes observadas, com comparacao com o modelo (GYRE).

Uso (dentro da pasta solar-mesa-24.08.1, depois de correr o golf.py):
    python3 lorentz.py calib1_pm1

A lista PICOS em baixo tem a identificacao (l, n, frequencia aproximada) dos
picos a ajustar. E um ponto de partida: confirma-a no grafico
golf_espectro_zoom_<serie>.png e justifica-a no relatorio (ver as regras
de identificacao no comentario).

Resultados:
    lorentz_ajustes_<serie>.png   -> cada pico com o ajuste
    lorentz_<serie>.csv           -> l, n, nu0, erro, largura, ...
    obs_vs_modelo_<serie>.png     -> nu_obs - nu_modelo e diagrama echelle
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

MODELO = "modos_p.csv"
MEIA_JANELA = 4.0     # uHz de cada lado do pico usados no ajuste
SUAVIZAR = 8          # pontos (~0.5 uHz) de media movel antes do ajuste: o espectro
                      # bruto tem picos de ruido muito estreitos que "enganam" o ajuste

# Identificacao dos picos: (l, n, frequencia aproximada em uHz).
# Regras usadas (Sol visto como estrela, so l = 0-3 sao visiveis):
#  - os picos repetem-se a cada ~135 uHz (grande separacao);
#  - l=0 e l=2 aparecem em pares proximos, com l=2 ~9 uHz ABAIXO de l=0,
#    e nu(n,2) ~ nu(n+1,0) - d02, por isso o l=2 de um par tem n uma unidade menor;
#  - l=1 fica a meio caminho entre dois l=0 (~Delta_nu/2) e e o mais forte no GOLF;
#  - l=3 (fraco) fica ~16 uHz abaixo do l=1 correspondente, com n uma unidade menor.
#  - n: numeracao habitual dos modos solares (o l=0 perto de 3034 uHz tem n=21).
PICOS = [
    # l=0
    (0, 17, 2496.1), (0, 18, 2629.7), (0, 19, 2764.4), (0, 20, 2898.8),
    (0, 21, 3033.6), (0, 22, 3168.6), (0, 23, 3303.0), (0, 24, 3439.0),
    (0, 25, 3574.9), (0, 26, 3710.2),
    # l=1
    (1, 17, 2559.4), (1, 18, 2693.5), (1, 19, 2828.1), (1, 20, 2964.0),
    (1, 21, 3098.0), (1, 22, 3233.3), (1, 23, 3368.8), (1, 24, 3503.6),
    (1, 25, 3640.3), (1, 26, 3776.9),
    # l=2
    (2, 16, 2485.8), (2, 17, 2620.7), (2, 18, 2755.2), (2, 19, 2890.3),
    (2, 20, 3024.2), (2, 21, 3159.2), (2, 22, 3295.9), (2, 23, 3430.8),
    (2, 24, 3567.2), (2, 25, 3701.6),
    # l=3 (fracos; podes retira-los se o ajuste falhar)
    (3, 19, 2948.0), (3, 20, 3081.5), (3, 21, 3218.7),
]
CORES = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}


def lorentz(x, A, x0, gamma, B):
    """Lorentziana do guiao, (1/pi)(G/2)/((x-x0)^2+(G/2)^2), com area A e fundo B."""
    return A / np.pi * (0.5 * gamma) / ((x - x0) ** 2 + (0.5 * gamma) ** 2) + B


def ajustar(f, p, nu_aprox):
    j = np.abs(f - nu_aprox) <= MEIA_JANELA
    x = f[j]
    y = np.convolve(p, np.ones(SUAVIZAR) / SUAVIZAR, mode="same")[j]
    x0 = x[np.argmax(y)]
    B0 = np.median(y)
    gamma0 = 1.0
    A0 = max((y.max() - B0) * np.pi * gamma0 / 2, 1e-6)
    par, cov = curve_fit(lorentz, x, y, p0=[A0, x0, gamma0, B0],
                         bounds=([0, x.min(), 0.2, 0], [np.inf, x.max(), 6.0, np.inf]),
                         maxfev=20000)
    err = np.sqrt(np.diag(cov))
    return par, err, x, y


def main():
    serie = sys.argv[1] if len(sys.argv) > 1 else "calib1_pm1"
    npz = f"golf_espectro_{serie}.npz"
    if not os.path.exists(npz):
        sys.exit(f"Nao encontrei {npz}. Corre primeiro: python3 golf.py {serie}")
    d = np.load(npz)
    f, p = d["freq_uHz"], d["psd"]

    resultados = []
    ncol = 6
    nlin = int(np.ceil(len(PICOS) / ncol))
    fig, axs = plt.subplots(nlin, ncol, figsize=(3 * ncol, 2.2 * nlin))
    axs = axs.ravel()
    print(f"{'l':>2s} {'n':>3s} {'nu0 [uHz]':>11s} {'erro':>7s} {'Gamma':>7s}")
    for k, (l, n, nu_ap) in enumerate(PICOS):
        try:
            par, err, x, y = ajustar(f, p, nu_ap)
        except Exception as e:
            print(f"{l:2d} {n:3d}  ajuste falhou ({e})")
            continue
        A, x0, g, B = par
        resultados.append((l, n, x0, err[1], g, err[2], A, B))
        print(f"{l:2d} {n:3d} {x0:11.3f} {err[1]:7.3f} {g:7.3f}")
        ax = axs[k]
        ax.plot(x, y, lw=0.5, color="0.5")
        xx = np.linspace(x.min(), x.max(), 400)
        ax.plot(xx, lorentz(xx, *par), color=CORES[l], lw=1.2)
        ax.set_title(rf"$\ell={l}$, n={n}: {x0:.2f} $\mu$Hz", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axs[len(PICOS):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"lorentz_ajustes_{serie}.png", dpi=150)

    r = np.array(resultados)
    np.savetxt(f"lorentz_{serie}.csv", r, delimiter=",",
               header="l,n,nu0_uHz,erro_nu0,Gamma_uHz,erro_Gamma,area,fundo",
               comments="", fmt=["%d", "%d", "%.4f", "%.4f", "%.4f", "%.4f", "%.4e", "%.4e"])
    L, N, NU, ENU = r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2], r[:, 3]

    # ---------- grande separacao observada: declive de nu vs n para cada l
    print("\nGrande separacao observada (declive de nu vs n):")
    for l in sorted(set(L)):
        s = L == l
        if s.sum() >= 3:
            (dnu, b), cov = np.polyfit(N[s], NU[s], 1, cov=True)
            print(f"   l={l}: dnu = {dnu:.2f} +/- {np.sqrt(cov[0, 0]):.2f} uHz ({s.sum()} modos)")
    x = N + 0.5 * L
    (dnu_all, b_all), cov = np.polyfit(x, NU, 1, cov=True)
    print(f"   todos (nu = dnu (n + l/2 + eps)): dnu = {dnu_all:.2f} +/- "
          f"{np.sqrt(cov[0, 0]):.2f} uHz, eps = {b_all / dnu_all:.3f}")

    def obs(l, n):
        s = (L == l) & (N == n)
        return (NU[s][0], ENU[s][0]) if s.any() else (np.nan, np.nan)

    for (la, lb), nome in [((0, 2), "d02"), ((1, 3), "d13")]:
        vals = []
        for n in sorted(set(N[L == la])):
            a, ea = obs(la, n)
            bb, eb = obs(lb, n - 1)
            if np.isfinite(a) and np.isfinite(bb):
                vals.append(a - bb)
        if vals:
            print(f"Pequena separacao observada {nome}: media = {np.mean(vals):.2f} uHz "
                  f"({len(vals)} pares)")

    # ---------- comparacao com o modelo
    if not os.path.exists(MODELO):
        print(f"\n(nao encontrei {MODELO}; corre o frequencias.py para comparar com o modelo)")
        return
    mod = np.loadtxt(MODELO, delimiter=",", skiprows=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    print("\nComparacao com o modelo (nu_obs - nu_modelo, mesmo l e n):")
    for l in sorted(set(L)):
        s = L == l
        dif, nus = [], []
        for n, nu in zip(N[s], NU[s]):
            m = (mod[:, 0] == l) & (mod[:, 1] == n)
            if m.any():
                dif.append(nu - mod[m, 2][0]); nus.append(nu)
        if dif:
            a1.plot(nus, dif, "o-", ms=4, color=CORES[l], label=rf"$\ell={l}$")
            print(f"   l={l}: media = {np.mean(dif):7.2f} uHz, "
                  f"de {min(dif):.2f} a {max(dif):.2f} uHz")
        a2.plot(NU[s] % dnu_all, NU[s], "o", color=CORES[l], label=rf"obs $\ell={l}$")
        mm = mod[(mod[:, 0] == l) & (mod[:, 2] > NU.min() - 100) & (mod[:, 2] < NU.max() + 100)]
        a2.plot(mm[:, 2] % dnu_all, mm[:, 2], "x", color=CORES[l], alpha=0.6,
                label=rf"modelo $\ell={l}$")
    a1.axhline(0, color="k", lw=0.8)
    a1.set_xlabel(r"$\nu_{obs}$ [$\mu$Hz]")
    a1.set_ylabel(r"$\nu_{obs} - \nu_{modelo}$ [$\mu$Hz]")
    a1.set_title("Diferenca observado - modelo")
    a1.legend(); a1.grid(alpha=0.3)
    a2.set_xlim(0, dnu_all)
    a2.set_xlabel(rf"$\nu$ mod {dnu_all:.2f} $\mu$Hz")
    a2.set_ylabel(r"$\nu$ [$\mu$Hz]")
    a2.set_title("Diagrama echelle: GOLF (o) e modelo (x)")
    a2.legend(fontsize=7, ncol=2); a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"obs_vs_modelo_{serie}.png", dpi=150)

    print(f"\nGraficos: lorentz_ajustes_{serie}.png, obs_vs_modelo_{serie}.png")
    print(f"Tabela:   lorentz_{serie}.csv")


if __name__ == "__main__":
    main()
