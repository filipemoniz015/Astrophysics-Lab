#!/usr/bin/env python3
"""
Analise das series temporais do GOLF (SOHO), 1996-04-11 a 1996-10-10.

Os ficheiros tem 4 valores por linha, lidos "across then down": 790560 pontos
com amostragem de 20 s (ver readme_data_golf.txt).

Uso (dentro da pasta solar-mesa-24.08.1):
    python3 golf.py                 # so as series temporais (passo 6b)
    python3 golf.py calib1_pm1      # series + espectro da serie escolhida (6d, 6e)

Resultados:
    golf_series.png        -> as 4 series temporais
    golf_series_zoom.png   -> 2 horas das 4 series, para ver as oscilacoes de ~5 min
    golf_espectro_<serie>.png       -> espectro de potencia 0-6000 uHz
    golf_espectro_zoom_<serie>.png  -> 2000-4000 uHz, com as frequencias do modelo
    golf_espectro_<serie>.npz       -> frequencias e potencia (para os ajustes)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PASTA = os.path.expanduser("~/DataSeries")
SERIES = ["calib1_pm1", "calib1_pm2", "calib2_pm1", "calib2_pm2"]
DT = 20.0                       # s
MODELO = "modos_p.csv"          # frequencias do GYRE (criado pelo frequencias.py)
CORES = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}


def ler(serie):
    caminho = os.path.join(PASTA, f"data2_{serie}_960411_961010.dat")
    return np.loadtxt(caminho).ravel()


def series_temporais():
    dados = {s: ler(s) for s in SERIES}
    t_dias = np.arange(len(dados[SERIES[0]])) * DT / 86400.0

    print("Estatisticas das series (velocidade):")
    print(f"{'serie':12s} {'N':>8s} {'media':>9s} {'desvio':>9s} {'min':>8s} {'max':>8s} {'zeros':>6s}")
    for s, v in dados.items():
        print(f"{s:12s} {v.size:8d} {v.mean():9.4f} {v.std():9.4f} "
              f"{v.min():8.2f} {v.max():8.2f} {np.sum(v == 0):6d}")
    print(f"\nDuracao: {t_dias[-1]:.1f} dias, dt = {DT:.0f} s, "
          f"resolucao em frequencia = {1e6 / (len(t_dias) * DT):.4f} uHz, "
          f"Nyquist = {1e6 / (2 * DT):.0f} uHz\n")

    lim = max(np.abs(v).max() for v in dados.values())
    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True, sharey=True)
    for ax, (s, v) in zip(axs, dados.items()):
        ax.plot(t_dias, v, lw=0.2)
        ax.set_ylabel("v")
        ax.set_ylim(-lim, lim)
        ax.set_title(s, fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("tempo desde 1996-04-11 [dias]")
    fig.suptitle("GOLF: series temporais de velocidade")
    fig.tight_layout()
    fig.savefig("golf_series.png", dpi=150)

    # zoom de 2 horas: as oscilacoes de ~5 minutos sao visiveis
    n2h = int(2 * 3600 / DT)
    t_min = np.arange(n2h) * DT / 60.0
    fig, ax = plt.subplots(figsize=(11, 4))
    for s, v in dados.items():
        ax.plot(t_min, v[:n2h], lw=0.8, label=s)
    ax.set_xlabel("tempo [min]")
    ax.set_ylabel("v")
    ax.set_title("Primeiras 2 horas das 4 series")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("golf_series_zoom.png", dpi=150)
    print("Graficos: golf_series.png, golf_series_zoom.png")
    return dados


def suavizar(p, n):
    """Media movel de n pontos (so para visualizacao)."""
    return np.convolve(p, np.ones(n) / n, mode="same")


def espectro(serie, v):
    v = v - v.mean()
    N = v.size
    X = np.fft.rfft(v)
    f = np.fft.rfftfreq(N, d=DT) * 1e6               # uHz
    psd = 2.0 * DT * np.abs(X) ** 2 / N * 1e-6        # (unidades de v)^2 / uHz
    np.savez_compressed(f"golf_espectro_{serie}.npz", freq_uHz=f, psd=psd)

    df = f[1] - f[0]
    n_suave = max(1, int(round(1.0 / df)))            # suavizacao de ~1 uHz

    # espectro largo
    j = (f > 0) & (f <= 6000)          # sem o ponto f = 0 (media ja removida)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(f[j], psd[j], lw=0.3, color="0.6", label="espectro")
    ax.plot(f[j], suavizar(psd, n_suave)[j], lw=0.6, color="k", label="suavizado (~1 uHz)")
    ax.set_yscale("log")
    ax.set_ylim(np.percentile(psd[j], 0.5), psd[j].max() * 2)
    ax.set_xlabel(r"$\nu$ [$\mu$Hz]")
    ax.set_ylabel(r"PSD [v$^2$/$\mu$Hz]")
    ax.set_title(f"Espectro de potencia GOLF ({serie})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"golf_espectro_{serie}.png", dpi=150)

    # zoom 2000-4000 uHz com as frequencias do modelo por cima
    j = (f >= 2000) & (f <= 4000)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(f[j], psd[j], lw=0.4, color="k")
    if os.path.exists(MODELO):
        mod = np.loadtxt(MODELO, delimiter=",", skiprows=1)
        topo = psd[j].max()
        for ll in range(4):
            nus = mod[mod[:, 0] == ll, 2]
            nus = nus[(nus >= 2000) & (nus <= 4000)]
            for k, nu in enumerate(nus):
                ax.axvline(nu, color=CORES[ll], lw=0.8, alpha=0.6,
                           label=rf"modelo $\ell={ll}$" if k == 0 else None)
        ax.set_ylim(0, topo * 1.05)
        ax.legend(loc="upper right", fontsize=8)
    else:
        print(f"(nao encontrei {MODELO}: corre primeiro o frequencias.py)")
    ax.set_xlabel(r"$\nu$ [$\mu$Hz]")
    ax.set_ylabel(r"PSD [v$^2$/$\mu$Hz]")
    ax.set_title(f"GOLF ({serie}): 2000-4000 $\\mu$Hz e frequencias do modelo")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"golf_espectro_zoom_{serie}.png", dpi=150)

    k = np.argmax(np.where((f > 1000) & (f < 6000), psd, 0))
    print(f"\nEspectro de {serie}: pico mais alto entre 1000 e 6000 uHz em {f[k]:.2f} uHz")
    print(f"Graficos: golf_espectro_{serie}.png, golf_espectro_zoom_{serie}.png")
    print(f"Dados:    golf_espectro_{serie}.npz")


def main():
    dados = series_temporais()
    if len(sys.argv) > 1:
        serie = sys.argv[1]
        if serie not in SERIES:
            sys.exit(f"Serie desconhecida '{serie}'. Escolhe uma de: {', '.join(SERIES)}")
        espectro(serie, dados[serie])


if __name__ == "__main__":
    main()
