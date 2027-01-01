#!/usr/bin/env python3
"""
Calibracao do modelo solar: le todas as corridas feitas com o corre.sh,
mostra L, R, Teff e Z/X de cada uma aos 4,57 Ga e calcula (metodo de
Newton, com um ajuste linear) os valores de alpha e Y que devem dar
L = L_sun e R = R_sun.

Uso (dentro da pasta solar-calib):
    python3 calib.py

Resultados:
    calib_corridas.csv  -> tabela das corridas
    calib.png           -> L e R de cada corrida, com o alvo
"""
import glob
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Modelo de referencia (GS98 original), se existir nesta pasta
REFERENCIA = ("LOGS/gs98", 1.91, 0.27)
TOL_L, TOL_R = 0.005, 0.002      # calibrado se |L-1| < 0,5 % e |R-1| < 0,2 %
TEFF_SOL = 5772.0


def ultima_linha(history):
    with open(history) as f:
        linhas = f.readlines()
    nomes = linhas[5].split()
    valores = [float(v) for v in linhas[-1].split()]
    return dict(zip(nomes, valores))


def ler_corridas():
    corridas = []
    if os.path.exists(os.path.join(REFERENCIA[0], "history.data")):
        corridas.append((REFERENCIA[0], REFERENCIA[1], REFERENCIA[2]))
    for pasta in sorted(glob.glob("LOGS/calib/a*_y*")):
        m = re.search(r"a([0-9.]+)_y([0-9.]+)$", pasta)
        if m and os.path.exists(os.path.join(pasta, "history.data")):
            corridas.append((pasta, float(m.group(1)), float(m.group(2))))
    linhas = []
    for pasta, alpha, y in corridas:
        d = ultima_linha(os.path.join(pasta, "history.data"))
        X, Ys = d.get("surface_h1", np.nan), d.get("surface_he4", np.nan)
        linhas.append({
            "pasta": pasta, "alpha": alpha, "Y": y,
            "idade": d.get("star_age", np.nan),
            "L": d.get("luminosity", 10 ** d.get("log_L", np.nan)),
            "R": d.get("radius", 10 ** d.get("log_R", np.nan)),
            "Teff": 10 ** d.get("log_Teff", np.nan),
            "ZX": (1 - X - Ys) / X,
        })
    return linhas


def proxima(linhas):
    """Ajusta L e R como funcoes lineares de (Y, alpha) e resolve L = R = 1."""
    if len(linhas) < 3:
        return None
    Y = np.array([c["Y"] for c in linhas])
    A = np.array([c["alpha"] for c in linhas])
    L = np.array([c["L"] for c in linhas])
    R = np.array([c["R"] for c in linhas])
    M = np.column_stack([np.ones_like(Y), Y, A])
    if np.linalg.matrix_rank(M) < 3:
        return None                          # corridas todas na mesma linha
    # pesa mais as corridas mais perto do alvo
    w = 1.0 / (np.abs(L - 1) + np.abs(R - 1) + 0.002)
    W = np.sqrt(w)[:, None]
    cL, *_ = np.linalg.lstsq(M * W, L * W[:, 0], rcond=None)
    cR, *_ = np.linalg.lstsq(M * W, R * W[:, 0], rcond=None)
    J = np.array([[cL[1], cL[2]], [cR[1], cR[2]]])     # derivadas
    y_novo, a_novo = np.linalg.solve(J, np.array([1 - cL[0], 1 - cR[0]]))
    return y_novo, a_novo, J


def main():
    linhas = ler_corridas()
    if not linhas:
        print("Nao encontrei corridas. Corre primeiro ./corre.sh ALPHA Y")
        return

    print(f"{'corrida':28s} {'alpha':>6s} {'Y':>6s} {'L/Lsun':>8s} {'R/Rsun':>8s} "
          f"{'Teff':>6s} {'Z/X':>7s}  estado")
    for c in linhas:
        ok = abs(c["L"] - 1) < TOL_L and abs(c["R"] - 1) < TOL_R
        idade_ok = abs(c["idade"] - 4.57e9) < 1e7
        estado = "CALIBRADO" if ok else ""
        if not idade_ok:
            estado += f" (idade {c['idade']:.3e}: nao chegou a max_age?)"
        print(f"{c['pasta']:28s} {c['alpha']:6.3f} {c['Y']:6.4f} {c['L']:8.4f} "
              f"{c['R']:8.4f} {c['Teff']:6.0f} {c['ZX']:7.4f}  {estado}")

    with open("calib_corridas.csv", "w") as f:
        f.write("pasta,alpha,Y,L_Lsun,R_Rsun,Teff_K,Z_X\n")
        for c in linhas:
            f.write(f"{c['pasta']},{c['alpha']},{c['Y']},{c['L']:.5f},"
                    f"{c['R']:.5f},{c['Teff']:.1f},{c['ZX']:.5f}\n")

    r = proxima(linhas)
    print()
    if r is None:
        print("Ainda nao ha corridas suficientes para calcular a proxima.")
        print("Precisas de 3 corridas que nao tenham todas o mesmo alpha nem todas o mesmo Y,")
        print("por exemplo: referencia (1.91, 0.27), ./corre.sh 1.91 0.28 e ./corre.sh 1.81 0.27")
    else:
        y_novo, a_novo, J = r
        print("Derivadas estimadas:")
        print(f"   dL/dY = {J[0, 0]:7.3f}   dL/dalpha = {J[0, 1]:7.4f}")
        print(f"   dR/dY = {J[1, 0]:7.3f}   dR/dalpha = {J[1, 1]:7.4f}")
        print(f"\nProxima corrida prevista para L = R = 1:")
        print(f"   ./corre.sh {a_novo:.3f} {y_novo:.4f}")
        if not (0.2 < y_novo < 0.35 and 1.0 < a_novo < 3.0):
            print("   (valores fora do habitual: confirma as corridas antes de avancar)")

    # grafico
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(linhas))
    rot = [f"a={c['alpha']:.2f}\nY={c['Y']:.3f}" for c in linhas]
    for ax, chave, tol, nome in [(axs[0], "L", TOL_L, r"$L/L_\odot$"),
                                 (axs[1], "R", TOL_R, r"$R/R_\odot$")]:
        ax.plot(x, [c[chave] for c in linhas], "o-")
        ax.axhline(1, color="k", lw=0.8)
        ax.axhspan(1 - tol, 1 + tol, color="green", alpha=0.15, label="tolerancia")
        ax.set_xticks(x)
        ax.set_xticklabels(rot, fontsize=7)
        ax.set_ylabel(nome)
        ax.set_title(f"{nome} aos 4,57 Ga em cada corrida")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("calib.png", dpi=150)
    print("\nTabela: calib_corridas.csv   Grafico: calib.png")


if __name__ == "__main__":
    main()
