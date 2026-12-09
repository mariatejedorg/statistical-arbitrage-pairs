"""Backtest walk-forward de una cartera de pares, sin mirar el futuro.

En cada ventana de formación (pasado) se prueban todos los pares del universo, se quedan los
cointegrados con reversión más rápida y se fijan sus parámetros: ratio de cobertura, media y
desviación del spread. Con esos parámetros congelados se operan durante la ventana de trading
siguiente (futuro), que nunca intervino en la selección. Luego la ventana avanza y se repite.

Reglas por par, sobre el z-score del spread s = ln y - beta ln x:
- entrar largo (comprar y, vender beta de x) si z < -entrada; corto si z > +entrada;
- salir cuando |z| < salida (el spread ha vuelto a la media);
- la decisión se toma con el cierre del día t y la posición rige desde el día t + 1.

Retorno diario de un par, por dólar de exposición bruta (1 en y, |beta| en x):
    r_t = pos_(t-1) (r_y - beta r_x) / (1 + |beta|) - coste * |pos_t - pos_(t-1)|
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from cointegration import engle_granger
from ou import fit_ou


@dataclass(frozen=True)
class PairModel:
    y: str
    x: str
    beta: float
    mean: float
    std: float
    half_life: float
    adf_statistic: float


def positions(z: np.ndarray, entry: float, exit_: float) -> np.ndarray:
    """Posición tras el cierre de cada día (+1 largo spread, -1 corto, 0 fuera), con memoria:
    una vez dentro, se sigue dentro hasta que el z-score vuelve a la banda de salida."""
    out = np.zeros(len(z))
    current = 0.0
    for t, value in enumerate(z):
        if current == 0.0:
            if value > entry:
                current = -1.0
            elif value < -entry:
                current = 1.0
        elif abs(value) < exit_:
            current = 0.0
        out[t] = current
    return out


def pair_returns(prices: pd.DataFrame, model: PairModel, entry: float, exit_: float, cost_rate: float) -> pd.Series:
    """Retornos diarios de operar un par con parámetros fijos sobre ``prices``."""
    log_y, log_x = np.log(prices[model.y]), np.log(prices[model.x])
    z = ((log_y - model.beta * log_x) - model.mean) / model.std
    held = positions(z.to_numpy(), entry, exit_)
    held_yesterday = np.concatenate([[0.0], held[:-1]])
    spread_return = log_y.diff().fillna(0) - model.beta * log_x.diff().fillna(0)
    gross = held_yesterday * spread_return / (1 + abs(model.beta))
    costs = cost_rate * np.abs(np.diff(held, prepend=0.0))
    return pd.Series(gross.to_numpy() - costs, index=prices.index)


def select_pairs(prices: pd.DataFrame, n_pairs: int, max_half_life: float, level: float = 0.05,
                 lags: int = 1) -> tuple[list[PairModel], int]:
    """Prueba todos los pares de ``prices`` (en ambos sentidos, porque Engle-Granger no es
    simétrico) y devuelve los ``n_pairs`` cointegrados con menor vida media, junto con el
    número de pares probados (lo necesita el Sharpe deflactado)."""
    logs = np.log(prices)
    candidates, tested = [], 0
    for a, b in combinations(prices.columns, 2):
        best = None
        for y, x in ((a, b), (b, a)):
            tested += 1
            result = engle_granger(logs[y].to_numpy(), logs[x].to_numpy(), lags=lags)
            if not result.cointegrated(level):
                continue
            ou = fit_ou(result.residuals)
            if not ou.mean_reverting or ou.half_life > max_half_life:
                continue
            model = PairModel(y, x, result.beta, float(result.residuals.mean() + result.alpha),
                              float(result.residuals.std(ddof=1)), ou.half_life, result.adf_statistic)
            if best is None or model.adf_statistic < best.adf_statistic:
                best = model
        if best is not None:
            candidates.append(best)
    candidates.sort(key=lambda m: m.half_life)
    return candidates[:n_pairs], tested


def walk_forward(prices: pd.DataFrame, *, formation_days: int, trading_days: int, n_pairs: int,
                 max_half_life: float, entry: float, exit_: float, cost_rate: float) -> dict:
    """Recorre la historia en bloques formación -> trading y encadena los retornos de trading.
    Cada bloque reparte el capital a partes iguales entre los pares elegidos (si no hay
    ninguno, ese bloque queda en liquidez)."""
    returns, log, total_tested = [], [], 0
    for start in range(0, len(prices) - formation_days - trading_days + 1, trading_days):
        formation = prices.iloc[start : start + formation_days]
        trading = prices.iloc[start + formation_days : start + formation_days + trading_days]
        models, tested = select_pairs(formation, n_pairs, max_half_life)
        total_tested += tested
        if models:
            block = pd.concat([pair_returns(trading, m, entry, exit_, cost_rate) for m in models], axis=1).mean(axis=1)
        else:
            block = pd.Series(0.0, index=trading.index)
        returns.append(block)
        log.append({"trading_start": trading.index[0], "trading_end": trading.index[-1],
                    "pairs": [f"{m.y}/{m.x}" for m in models], "half_lives": [m.half_life for m in models]})
    return {"returns": pd.concat(returns), "log": log, "pairs_tested": total_tested}
