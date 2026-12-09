"""Test de cointegración de Engle-Granger (1987), escrito a mano.

Dos precios son cointegrados si, aunque cada uno vague sin rumbo (camino aleatorio), una
combinación lineal de ambos vuelve siempre a su media. Esa combinación es el "spread" que se
opera en un par. El test tiene dos pasos:

1. Regresión por MCO de un logaritmo de precio sobre el otro: ln y = alpha + beta ln x + e.
   ``beta`` es el ratio de cobertura.
2. Test de Dickey-Fuller aumentado (ADF) sobre los residuos ``e``: ¿tienen raíz unitaria
   (camino aleatorio: no cointegrados) o revierten a la media (cointegrados)?

Los valores críticos no son los de un ADF corriente: como ``beta`` se ha elegido para que los
residuos parezcan lo más estacionarios posible, hacen falta valores más exigentes. Se usan las
superficies de respuesta de MacKinnon (2010) para dos variables con constante; los tests los
comparan con los de statsmodels, que solo se usa como referencia independiente en los tests.
"""

from dataclasses import dataclass

import numpy as np

# MacKinnon (2010), tabla 2, N = 2 variables, con constante: valor crítico =
# b0 + b1 / T + b2 / T^2, para niveles del 1 %, 5 % y 10 %.
_MACKINNON_N2_CONSTANT = {
    0.01: (-3.89644, -10.9519, -22.527),
    0.05: (-3.33613, -6.1101, -6.823),
    0.10: (-3.04445, -4.2412, -2.720),
}


@dataclass(frozen=True)
class CointegrationResult:
    alpha: float
    beta: float
    adf_statistic: float
    critical_values: dict[float, float]
    residuals: np.ndarray

    def cointegrated(self, level: float = 0.05) -> bool:
        """Se rechaza la raíz unitaria de los residuos al nivel ``level``."""
        return self.adf_statistic < self.critical_values[level]


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Regresión y = alpha + beta x por mínimos cuadrados; devuelve alpha, beta y residuos."""
    design = np.column_stack([np.ones_like(x), x])
    (alpha, beta), *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(alpha), float(beta), y - alpha - beta * x


def adf_statistic(series: np.ndarray, lags: int = 1, constant: bool = False) -> float:
    """Estadístico t de gamma en la regresión de Dickey-Fuller aumentada:

        delta e_t = [c +] gamma e_(t-1) + sum_i phi_i delta e_(t-i) + error

    gamma < 0 y muy significativo => la serie revierte a la media. Sobre los residuos de una
    regresión que ya tiene constante, el ADF se hace sin constante (``constant=False``)."""
    diff = np.diff(series)
    n = len(diff) - lags
    target = diff[lags:]
    columns = [series[lags:-1]]
    columns += [diff[lags - i : len(diff) - i] for i in range(1, lags + 1)]
    if constant:
        columns.append(np.ones(n))
    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ coefficients
    sigma2 = residuals @ residuals / (n - design.shape[1])
    standard_error = np.sqrt(sigma2 * np.linalg.inv(design.T @ design)[0, 0])
    return float(coefficients[0] / standard_error)


def engle_granger_critical_values(n_obs: int) -> dict[float, float]:
    """Valores críticos de MacKinnon para el test de Engle-Granger con dos variables."""
    return {
        level: b0 + b1 / n_obs + b2 / n_obs**2 for level, (b0, b1, b2) in _MACKINNON_N2_CONSTANT.items()
    }


def engle_granger(log_y: np.ndarray, log_x: np.ndarray, lags: int = 1) -> CointegrationResult:
    """Test de Engle-Granger completo sobre dos series de logaritmos de precios."""
    alpha, beta, residuals = ols(log_y, log_x)
    statistic = adf_statistic(residuals, lags=lags, constant=False)
    return CointegrationResult(alpha, beta, statistic, engle_granger_critical_values(len(log_y)), residuals)
