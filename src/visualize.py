"""Gráficos estáticos (matplotlib) para el README: curva de capital y Sharpe dentro frente a
fuera de muestra por ventana."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def plot_equity(net: pd.Series, gross: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(gross.index, 100 * (1 + gross).cumprod(), color="tab:gray", linewidth=1.5, label="Sin costes")
    ax.plot(net.index, 100 * (1 + net).cumprod(), color="tab:blue", linewidth=2, label="Neto de costes")
    ax.axhline(100, color="black", linewidth=0.8)
    ax.set_title("Pares cointegrados del sector energía, operados fuera de muestra (walk-forward)")
    ax.set_ylabel("Capital (base 100)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "equity.png", dpi=150)
    plt.close(fig)


def plot_in_vs_out_of_sample(log: list[dict]) -> None:
    traded = [e for e in log if e["pairs"]]
    starts = [e["trading_start"] for e in traded]
    in_sample = np.array([e["in_sample_sharpe"] for e in traded]) * np.sqrt(252)
    out_of_sample = np.array([e["out_of_sample_sharpe"] for e in traded]) * np.sqrt(252)
    positions = np.arange(len(traded))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(positions - 0.2, in_sample, width=0.4, color="tab:orange", label="Dentro de muestra (formación)")
    ax.bar(positions + 0.2, out_of_sample, width=0.4, color="tab:blue", label="Fuera de muestra (trading)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(positions, [d.strftime("%Y-%m") for d in starts], rotation=45)
    ax.set_title("El Sharpe que tenían los pares al elegirlos frente al que dieron después")
    ax.set_ylabel("Sharpe anualizado")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "in_vs_out_of_sample.png", dpi=150)
    plt.close(fig)
