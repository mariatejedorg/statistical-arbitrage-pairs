"""¿Es el Sharpe de un backtest suerte? Tres herramientas para responderlo.

1. Sharpe probabilístico (Bailey y López de Prado, 2012): probabilidad de que el Sharpe
   verdadero supere un umbral, teniendo en cuenta la longitud de la muestra, la asimetría y
   la curtosis de los retornos (las colas gruesas hacen menos fiable un Sharpe alto).
2. Sharpe deflactado (Bailey y López de Prado, 2014): el mismo cálculo, pero con el umbral
   igual al máximo Sharpe que cabría esperar por puro azar tras probar N estrategias. Probar
   muchos pares y quedarse con los mejores infla el Sharpe; esto lo descuenta.
3. Intervalo de confianza por bootstrap estacionario (Politis y Romano, 1994): remuestrea la
   serie en bloques de longitud aleatoria para respetar su autocorrelación.
"""

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649015329


def sharpe(returns: np.ndarray) -> float:
    """Sharpe por periodo (sin anualizar): media / desviación típica."""
    returns = np.asarray(returns)
    deviation = returns.std(ddof=1)
    return float(returns.mean() / deviation) if deviation > 0 else 0.0


def probabilistic_sharpe(returns: np.ndarray, benchmark: float = 0.0) -> float:
    """PSR: P(Sharpe verdadero > ``benchmark``), ambos por periodo.

        PSR = Phi( (SR - SR*) raíz(n - 1) / raíz(1 - g3 SR + (g4 - 1)/4 SR^2) )

    con g3 la asimetría y g4 la curtosis (no la de exceso: 3 para una normal)."""
    returns = np.asarray(returns)
    estimate = sharpe(returns)
    g3, g4 = skew(returns), kurtosis(returns, fisher=False)
    denominator = np.sqrt(1 - g3 * estimate + (g4 - 1) / 4 * estimate**2)
    return float(norm.cdf((estimate - benchmark) * np.sqrt(len(returns) - 1) / denominator))


def expected_maximum_sharpe(n_trials: int, trials_variance: float) -> float:
    """Máximo Sharpe esperado entre ``n_trials`` estrategias sin ningún valor real, cuyas
    estimaciones de Sharpe tienen varianza ``trials_variance``:

        raíz(V) * ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))"""
    if n_trials <= 1:
        return 0.0
    return float(np.sqrt(trials_variance) * (
        (1 - EULER_MASCHERONI) * norm.ppf(1 - 1 / n_trials)
        + EULER_MASCHERONI * norm.ppf(1 - 1 / (n_trials * np.e))
    ))


def deflated_sharpe(returns: np.ndarray, n_trials: int, trials_variance: float) -> float:
    """DSR: el PSR con el umbral en el máximo Sharpe esperado por azar tras ``n_trials``."""
    return probabilistic_sharpe(returns, expected_maximum_sharpe(n_trials, trials_variance))


def stationary_bootstrap_sharpe(returns: np.ndarray, mean_block: float = 20.0, n_samples: int = 2000,
                                seed: int = 0) -> np.ndarray:
    """Distribución del Sharpe por bootstrap estacionario: cada muestra se construye con bloques
    consecutivos de longitud geométrica de media ``mean_block``, con vuelta al principio."""
    returns = np.asarray(returns)
    n = len(returns)
    rng = np.random.default_rng(seed)
    p = 1 / mean_block
    out = np.empty(n_samples)
    for k in range(n_samples):
        index = np.empty(n, dtype=int)
        index[0] = rng.integers(n)
        new_block = rng.random(n) < p
        jumps = rng.integers(n, size=n)
        for t in range(1, n):
            index[t] = jumps[t] if new_block[t] else (index[t - 1] + 1) % n
        out[k] = sharpe(returns[index])
    return out
