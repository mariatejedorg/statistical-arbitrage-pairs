"""El spread como proceso de Ornstein-Uhlenbeck: revierte a una media con una fuerza fija.

    ds = theta (mu - s) dt + sigma dW

Observado a intervalos de un día es un AR(1): s_t = a + b s_(t-1) + e, con b = e^(-theta).
Así que basta una regresión: theta = -ln(b), mu = a / (1 - b). La vida media (cuántos días
tarda una desviación en reducirse a la mitad) es ln(2) / theta: es la cifra que dice si un par
sirve para operar (pocos días) o no (meses).
"""

from dataclasses import dataclass

import numpy as np

from cointegration import ols


@dataclass(frozen=True)
class OUFit:
    theta: float  # velocidad de reversión, por día
    mu: float  # media de largo plazo del spread
    sigma_equilibrium: float  # desviación típica estacionaria del spread
    half_life: float  # días

    @property
    def mean_reverting(self) -> bool:
        return np.isfinite(self.half_life) and self.half_life > 0


def fit_ou(spread: np.ndarray) -> OUFit:
    """Ajuste del AR(1) diario y su traducción a parámetros de Ornstein-Uhlenbeck."""
    a, b, residuals = ols(spread[1:], spread[:-1])
    if not 0 < b < 1:
        return OUFit(theta=0.0, mu=float(np.mean(spread)), sigma_equilibrium=float(np.std(spread)), half_life=np.inf)
    theta = -np.log(b)
    noise = np.std(residuals, ddof=2)
    return OUFit(
        theta=float(theta),
        mu=float(a / (1 - b)),
        sigma_equilibrium=float(noise / np.sqrt(1 - b**2)),
        half_life=float(np.log(2) / theta),
    )
