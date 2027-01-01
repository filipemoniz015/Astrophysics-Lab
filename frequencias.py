#!/usr/bin/env python3
"""
Analise das frequencias de oscilacao calculadas pelo GYRE (freqs_summary.txt).

Uso (dentro da pasta solar-mesa-24.08.1):
    python3 frequencias.py

Faz:
  1. grafico frequencia vs. grau l           -> freq_vs_l.png
  2. grande separacao dnu = nu(n+1,l) - nu(n,l) -> grande_separacao.png
     e ajuste assintotico nu = dnu*(n + l/2 + eps) na janela escolhida
  3. pequena separacao d02 = nu(n,0) - nu(n-1,2)
                       d13 = nu(n,1) - nu(n-1,3) -> pequena_separacao.png
  4. diagrama echelle (nu mod dnu vs nu)       -> echelle.png
  5. tabela dos modos p                        -> modos_p.csv
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FICHEIRO = "freqs_summary.txt"
HISTORY = "LOGS/gs98/history.data"   # so para comparar com o delta_nu de escala
NU_MIN, NU_MAX = 2000.0, 4000.0      # janela em uHz (perto de nu_max ~ 3000 uHz)
CORES = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}


def ler_gyre(path):
    """Le as linhas com 6 numeros: Re(freq), Im(freq), l, n_g, n_p, n_pg."""
    dados = []
    with open(path) as f:
        for linha in f:
            partes = linha.split()
            if len(partes) != 6:
                continue
            try:
                dados.append([float(p) for p in partes])
            except ValueError:
                continue
    d = np.array(dados)
    # ordem radial n = n_pg: para modos p e igual a n_p, exceto em l=1, onde o
    # GYRE usa a classificacao de Takata (n_pg = n_p + 1), que corresponde a
    # numeracao habitual dos modos solares.
    return {"nu": d[:, 0], "l": d[:, 2].astype(int),
            "n_g": d[:, 3].astype(int), "n": d[:, 5].astype(int)}


def delta_nu_escala(path):
    """Le o ultimo valor da coluna delta_nu do history.data, se existir."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        linhas = f.readlines()
    nomes = linhas[5].split()
    if "delta_nu" not in nomes:
        return None
    return float(linhas[-1].split()[nomes.index("delta_nu")])


def main():
    m = ler_gyre(FICHEIRO)
    p = m["n_g"] == 0                       # so modos p puros
    nu, l, n = m["nu"][p], m["l"][p], m["n"][p]
    print(f"{p.sum()} modos p (descartados {np.sum(~p)} modos g/mistos)\n")

    np.savetxt("modos_p.csv", np.column_stack([l, n, nu]), delimiter=",",
               header="l,n,freq_uHz", comments="", fmt=["%d", "%d", "%.4f"])

    # ---------- 1. frequencia vs l
    fig, ax = plt.subplots(figsize=(5, 6))
    for ll in sorted(set(l)):
        s = l == ll
        ax.plot(l[s], nu[s], "_", ms=25, mew=1.5, color=CORES.get(ll, "k"))
    ax.set_xticks(sorted(set(l)))
    ax.set_xlabel(r"grau $\ell$")
    ax.set_ylabel(r"$\nu$ [$\mu$Hz]")
    ax.set_title("Modos p do modelo (GYRE)")
    ax.axhspan(NU_MIN, NU_MAX, color="gray", alpha=0.1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("freq_vs_l.png", dpi=200)

    # ---------- 2. grande separacao
    fig, ax = plt.subplots(figsize=(8, 5))
    print("Grande separacao (janela %.0f-%.0f uHz):" % (NU_MIN, NU_MAX))
    todos_n, todos_l, todos_nu = [], [], []
    for ll in sorted(set(l)):
        s = l == ll
        nn, ff = n[s], nu[s]
        ordem = np.argsort(nn)
        nn, ff = nn[ordem], ff[ordem]
        consecutivos = np.diff(nn) == 1
        dnu = np.diff(ff)[consecutivos]
        nu_meio = (0.5 * (ff[1:] + ff[:-1]))[consecutivos]
        ax.plot(nu_meio, dnu, "o-", ms=3, color=CORES.get(ll, "k"), label=rf"$\ell={ll}$")
        j = (nu_meio > NU_MIN) & (nu_meio < NU_MAX)
        if j.any():
            print(f"   l={ll}: media dnu = {dnu[j].mean():7.2f} uHz  "
                  f"(desvio padrao {dnu[j].std():.2f}, {j.sum()} pares)")
        w = (ff > NU_MIN) & (ff < NU_MAX)
        todos_n += list(nn[w]); todos_l += [ll] * w.sum(); todos_nu += list(ff[w])

    # ajuste assintotico nu = dnu * (n + l/2) + dnu*eps  (minimos quadrados)
    x = np.array(todos_n) + 0.5 * np.array(todos_l)
    A = np.column_stack([x, np.ones_like(x)])
    (dnu_fit, b), *_ = np.linalg.lstsq(A, np.array(todos_nu), rcond=None)
    print(f"\n   Ajuste assintotico (todos os l): dnu = {dnu_fit:.2f} uHz, "
          f"eps = {b / dnu_fit:.3f}")
    escala = delta_nu_escala(HISTORY)
    if escala is not None:
        print(f"   Relacao de escala (history.data, delta_nu): {escala:.2f} uHz")
    print("   Valor solar observado (referencia): ~135 uHz\n")

    ax.axhline(dnu_fit, color="k", ls="--", lw=1, label=rf"ajuste: {dnu_fit:.1f} $\mu$Hz")
    ax.axvspan(NU_MIN, NU_MAX, color="gray", alpha=0.1)
    ax.set_xlabel(r"$\nu$ [$\mu$Hz]")
    ax.set_ylabel(r"$\Delta\nu = \nu_{n+1,\ell} - \nu_{n,\ell}$ [$\mu$Hz]")
    ax.set_title("Grande separacao")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("grande_separacao.png", dpi=200)

    # ---------- 3. pequena separacao
    def freq(ll, nn):
        s = (l == ll) & (n == nn)
        return nu[s][0] if s.any() else np.nan

    fig, ax = plt.subplots(figsize=(8, 5))
    for (la, lb), rotulo, nome in [((0, 2), r"$\delta\nu_{02}$", "d02"),
                                    ((1, 3), r"$\delta\nu_{13}$", "d13")]:
        nns = sorted(set(n[l == la]))
        x_, d_ = [], []
        for nn in nns:
            a, bb = freq(la, nn), freq(lb, nn - 1)
            if np.isfinite(a) and np.isfinite(bb):
                x_.append(a); d_.append(a - bb)
        x_, d_ = np.array(x_), np.array(d_)
        ax.plot(x_, d_, "o-", ms=3, label=rotulo)
        j = (x_ > NU_MIN) & (x_ < NU_MAX)
        if j.any():
            print(f"Pequena separacao {nome}: media = {d_[j].mean():.2f} uHz na janela")
    ax.axvspan(NU_MIN, NU_MAX, color="gray", alpha=0.1)
    ax.set_xlabel(r"$\nu$ [$\mu$Hz]")
    ax.set_ylabel(r"$\delta\nu$ [$\mu$Hz]")
    ax.set_title("Pequena separacao")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("pequena_separacao.png", dpi=200)

    # ---------- 4. diagrama echelle
    fig, ax = plt.subplots(figsize=(6, 7))
    for ll in sorted(set(l)):
        s = l == ll
        ax.plot(nu[s] % dnu_fit, nu[s], "o", ms=4, color=CORES.get(ll, "k"),
                label=rf"$\ell={ll}$")
    ax.set_xlabel(rf"$\nu$ mod {dnu_fit:.1f} $\mu$Hz")
    ax.set_ylabel(r"$\nu$ [$\mu$Hz]")
    ax.set_xlim(0, dnu_fit)
    ax.set_title("Diagrama echelle")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("echelle.png", dpi=200)

    print("\nGraficos: freq_vs_l.png, grande_separacao.png, pequena_separacao.png, echelle.png")
    print("Tabela:   modos_p.csv")


if __name__ == "__main__":
    main()
