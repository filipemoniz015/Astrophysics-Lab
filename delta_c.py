#!/usr/bin/env python3
"""
Compara o perfil da velocidade do som dos modelos MESA (GS98 e A09)
com a inversao heliosismica de Basu et al. (2009):

    dc/c = (c_obs - c_modelo) / c_modelo

Uso (dentro da pasta solar-mesa-24.08.1):
    python3 delta_c.py

Resultados:
    delta_c.png   -> grafico de dc/c em funcao de r/R
    delta_c.csv   -> tabela com os valores usados no grafico
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- caminhos
BASU = os.path.expanduser("~/SoundSpeed/basu_09.txt")
MODELOS = {"GS98": "LOGS/gs98", "A09": "LOGS/a09"}
R_BZC = 0.713  # base da zona convectiva inferida por heliosismologia (r/R)


def ler_basu(path):
    """Le r/R, c e sigma_c, ignorando cabecalhos e o fim de linha antigo do Mac."""
    with open(path) as f:
        texto = f.read().replace("\r", "\n")
    dados = []
    for linha in texto.splitlines():
        partes = linha.split()
        if len(partes) != 3:
            continue
        try:
            dados.append([float(p) for p in partes])
        except ValueError:
            continue  # linha de texto (titulo, nomes das colunas)
    d = np.array(dados)
    return d[:, 0], d[:, 1], d[:, 2]


def ultimo_profile(logdir):
    """Escolhe, pelo profiles.index, o profile do modelo mais avancado."""
    idx = np.loadtxt(os.path.join(logdir, "profiles.index"), skiprows=1, ndmin=2)
    i = np.argmax(idx[:, 0])
    modelo, numero = int(idx[i, 0]), int(idx[i, 2])
    return os.path.join(logdir, f"profile{numero}.data"), modelo


def ler_profile(path):
    """Le radius (R_sun) e csound (cm/s) de um profile do MESA."""
    d = np.genfromtxt(path, skip_header=5, names=True)
    r, c = d["radius"], d["csound"]
    ordem = np.argsort(r)
    return r[ordem], c[ordem]


def main():
    r_obs, c_obs, s_obs = ler_basu(BASU)
    print(f"Basu et al. (2009): {len(r_obs)} pontos, "
          f"r/R entre {r_obs.min():.3f} e {r_obs.max():.3f}\n")

    fig, ax = plt.subplots(figsize=(8, 5))
    tabela = [r_obs]
    cabecalho = ["r_R"]

    for nome, logdir in MODELOS.items():
        perfil, modelo = ultimo_profile(logdir)
        r, c = ler_profile(perfil)
        x = r / r.max()                   # raio fracionario do proprio modelo
        c_mod = np.interp(r_obs, x, c)    # modelo interpolado nos raios de Basu
        dc = (c_obs - c_mod) / c_mod
        erro = s_obs / c_mod

        rms = np.sqrt(np.mean(dc**2))
        i_max = np.argmax(np.abs(dc))
        print(f"{nome}: {perfil} (modelo {modelo}), R = {r.max():.4f} R_sun")
        print(f"   rms(dc/c)      = {rms:.2e}")
        print(f"   max |dc/c|     = {abs(dc[i_max]):.2e} em r/R = {r_obs[i_max]:.3f}\n")

        ax.errorbar(r_obs, dc, yerr=erro, fmt="o-", ms=3, capsize=2,
                    label=f"{nome} (rms = {rms:.1e})")
        tabela += [c_mod, dc, erro]
        cabecalho += [f"c_{nome}", f"dc_c_{nome}", f"erro_{nome}"]

    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(R_BZC, color="gray", ls=":", lw=1)
    ax.text(R_BZC + 0.005, ax.get_ylim()[1] * 0.9, "base da ZC", color="gray", fontsize=9)
    ax.set_xlabel(r"$r/R$")
    ax.set_ylabel(r"$\delta c / c = (c_{obs} - c_{modelo}) / c_{modelo}$")
    ax.set_title("Velocidade do som: modelos MESA vs. Basu et al. (2009)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("delta_c.png", dpi=200)

    np.savetxt("delta_c.csv", np.column_stack(tabela), delimiter=",",
               header=",".join(cabecalho), comments="")
    print("Grafico guardado em delta_c.png e valores em delta_c.csv")


if __name__ == "__main__":
    main()
