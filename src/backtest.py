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


def fit_pair(logs: pd.DataFrame, y: str, x: str, level: float = 0.05, lags: int = 1) -> tuple[PairModel, bool]:
    """Ajusta un par en un sentido (y sobre x) y dice si es cointegrado al nivel ``level``. El
    modelo se devuelve siempre: el Sharpe deflactado necesita también los pares descartados."""
    result = engle_granger(logs[y].to_numpy(), logs[x].to_numpy(), lags=lags)
    ou = fit_ou(result.residuals)
    model = PairModel(y, x, result.beta, float(result.residuals.mean() + result.alpha),
                      float(result.residuals.std(ddof=1)), ou.half_life, result.adf_statistic)
    return model, result.cointegrated(level)


def all_fits(prices: pd.DataFrame, level: float = 0.05, lags: int = 1) -> list[tuple[PairModel, bool]]:
    """Todos los pares de ``prices`` en los dos sentidos (Engle-Granger no es simétrico)."""
    logs = np.log(prices)
    return [fit_pair(logs, y, x, level, lags) for a, b in combinations(prices.columns, 2) for y, x in ((a, b), (b, a))]


def select_pairs(prices: pd.DataFrame, n_pairs: int, max_half_life: float, level: float = 0.05,
                 lags: int = 1) -> tuple[list[PairModel], int]:
    """De todos los pares probados, los ``n_pairs`` cointegrados con menor vida media (de cada
    pareja de acciones, el sentido con el ADF más negativo), y el número de pares probados."""
    fits = all_fits(prices, level, lags)
    best_by_pair: dict[frozenset, PairModel] = {}
    for model, cointegrated in fits:
        if not cointegrated or not np.isfinite(model.half_life) or model.half_life > max_half_life:
            continue
        key = frozenset((model.y, model.x))
        if key not in best_by_pair or model.adf_statistic < best_by_pair[key].adf_statistic:
            best_by_pair[key] = model
    candidates = sorted(best_by_pair.values(), key=lambda m: m.half_life)
    return candidates[:n_pairs], len(fits)


def walk_forward(prices: pd.DataFrame, *, formation_days: int, trading_days: int, n_pairs: int,
                 max_half_life: float, entry: float, exit_: float, cost_rate: float) -> dict:
    """Recorre la historia en bloques formación -> trading y encadena los retornos de trading.
    Cada bloque reparte el capital a partes iguales entre los pares elegidos (si no hay
    ninguno, ese bloque queda en liquidez).

    Además, para medir el sobreajuste, registra el Sharpe que los pares elegidos tenían dentro
    de su propia ventana de formación y el de todos los pares probados ("ensayos")."""
    returns, log, trial_sharpes, total_tested = [], [], [], 0
    for start in range(0, len(prices) - formation_days - trading_days + 1, trading_days):
        formation = prices.iloc[start : start + formation_days]
        trading = prices.iloc[start + formation_days : start + formation_days + trading_days]
        models, tested = select_pairs(formation, n_pairs, max_half_life)
        total_tested += tested
        trial_sharpes += [_sharpe(pair_returns(formation, m, entry, exit_, cost_rate)) for m, _ in all_fits(formation)]

        def portfolio(window: pd.DataFrame) -> pd.Series:
            if not models:
                return pd.Series(0.0, index=window.index)
            return pd.concat([pair_returns(window, m, entry, exit_, cost_rate) for m in models], axis=1).mean(axis=1)

        block = portfolio(trading)
        returns.append(block)
        log.append({"trading_start": trading.index[0], "trading_end": trading.index[-1],
                    "pairs": [f"{m.y}/{m.x}" for m in models], "half_lives": [m.half_life for m in models],
                    "in_sample_sharpe": _sharpe(portfolio(formation)) if models else np.nan,
                    "out_of_sample_sharpe": _sharpe(block) if models else np.nan})
    return {"returns": pd.concat(returns), "log": log, "pairs_tested": total_tested,
            "trial_sharpes": np.array(trial_sharpes)}


def _sharpe(returns: pd.Series) -> float:
    """Sharpe por periodo (0 si la serie no se mueve, por ejemplo un par que nunca operó)."""
    deviation = returns.std(ddof=1)
    return float(returns.mean() / deviation) if deviation > 0 else 0.0
