"""Tests de Engle-Granger y de Ornstein-Uhlenbeck: contra statsmodels (solo como referencia
independiente), contra pares sintéticos de parámetros conocidos y midiendo el tamaño real del
test sobre caminos aleatorios independientes."""

import numpy as np
import pytest
from statsmodels.tsa.stattools import adfuller, coint

from cointegration import adf_statistic, engle_granger, engle_granger_critical_values, ols
from ou import fit_ou



def _cointegrated_pair(n: int = 3000, beta: float = 1.3, half_life: float = 10.0, seed: int = 1):
    """ln x camino aleatorio; ln y = 0.2 + beta ln x + spread AR(1) de vida media conocida."""
    rng = np.random.default_rng(seed)
    log_x = np.cumsum(rng.normal(0, 0.02, n))
    b = 0.5 ** (1 / half_life)
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = b * spread[t - 1] + rng.normal(0, 0.01)
    return 0.2 + beta * log_x + spread, log_x, spread


# ------------------------------------------------------------------ MCO
def test_ols_is_exact_on_a_noiseless_line():
    x = np.linspace(0, 1, 20)

    alpha, beta, residuals = ols(3.0 + 2.0 * x, x)

    assert (alpha, beta) == pytest.approx((3.0, 2.0))
    assert residuals == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------ ADF
@pytest.mark.parametrize("lags", [0, 1, 2, 5])
@pytest.mark.parametrize("constant", [False, True])
def test_adf_statistic_matches_statsmodels(lags, constant):
    series = np.cumsum(np.random.default_rng(lags).normal(size=600)) * 0.1 + np.random.default_rng(9).normal(size=600)
    reference = adfuller(series, maxlag=lags, autolag=None, regression="c" if constant else "n")[0]

    assert adf_statistic(series, lags=lags, constant=constant) == pytest.approx(reference, rel=1e-10)


def test_a_mean_reverting_series_has_a_very_negative_adf_and_a_random_walk_does_not():
    _, _, spread = _cointegrated_pair()
    walk = np.cumsum(np.random.default_rng(2).normal(size=3000))

    assert adf_statistic(spread) < -5
    assert adf_statistic(walk) > -2.5


# ----------------------------------------------------------- Engle-Granger
def test_engle_granger_statistic_matches_statsmodels_coint():
    log_y, log_x, _ = _cointegrated_pair(n=800)

    reference = coint(log_y, log_x, trend="c", maxlag=1, autolag=None)

    assert engle_granger(log_y, log_x, lags=1).adf_statistic == pytest.approx(reference[0], rel=1e-10)


@pytest.mark.parametrize("n_obs", [100, 250, 500, 2000])
def test_critical_values_match_statsmodels(n_obs):
    rng = np.random.default_rng(n_obs)
    reference = coint(np.cumsum(rng.normal(size=n_obs)), np.cumsum(rng.normal(size=n_obs)), trend="c", maxlag=1,
                      autolag=None)[2]

    ours = engle_granger_critical_values(n_obs)

    assert [ours[0.01], ours[0.05], ours[0.10]] == pytest.approx(list(reference), abs=0.005)


def test_a_cointegrated_pair_is_detected_with_its_hedge_ratio():
    log_y, log_x, _ = _cointegrated_pair()

    result = engle_granger(log_y, log_x)

    assert result.cointegrated(0.01)
    assert result.beta == pytest.approx(1.3, abs=0.01)


def test_on_independent_random_walks_the_test_rejects_at_about_its_nominal_size():
    # Si el test estuviera mal calibrado (por ejemplo, con los valores críticos de un ADF normal)
    # encontraría "pares" entre series sin relación mucho más del 5 % de las veces.
    rng = np.random.default_rng(3)
    rejections = [
        engle_granger(np.cumsum(rng.normal(size=500)), np.cumsum(rng.normal(size=500))).cointegrated(0.05)
        for _ in range(1000)
    ]

    assert np.mean(rejections) == pytest.approx(0.05, abs=0.02)


def test_with_the_ordinary_adf_critical_value_the_false_positive_rate_would_be_much_higher():
    # Control del test anterior: el valor crítico del ADF corriente sin constante (~ -1.94)
    # no tiene en cuenta que beta se eligió para que los residuos parezcan estacionarios.
    rng = np.random.default_rng(4)
    statistics = [engle_granger(np.cumsum(rng.normal(size=500)), np.cumsum(rng.normal(size=500))).adf_statistic
                  for _ in range(500)]

    assert np.mean(np.array(statistics) < -1.94) > 0.25


# --------------------------------------------------------- Ornstein-Uhlenbeck
@pytest.mark.parametrize("half_life", [3.0, 10.0, 25.0])
def test_ou_fit_recovers_the_half_life_of_a_known_spread(half_life):
    _, _, spread = _cointegrated_pair(n=6000, half_life=half_life, seed=5)

    fit = fit_ou(spread)

    assert fit.half_life == pytest.approx(half_life, rel=0.15)
    assert fit.mean_reverting


def test_ou_fit_recovers_the_mean_and_the_equilibrium_volatility():
    rng = np.random.default_rng(6)
    b, noise = 0.9, 0.02
    spread = np.full(20_000, 0.5)
    for t in range(1, len(spread)):
        spread[t] = 0.5 + b * (spread[t - 1] - 0.5) + rng.normal(0, noise)

    fit = fit_ou(spread)

    assert fit.mu == pytest.approx(0.5, abs=0.01)
    assert fit.sigma_equilibrium == pytest.approx(noise / np.sqrt(1 - b**2), rel=0.03)
    assert fit.theta == pytest.approx(-np.log(b), rel=0.05)


def test_a_random_walk_has_no_finite_half_life_or_a_very_long_one():
    walk = np.cumsum(np.random.default_rng(7).normal(size=2000))

    fit = fit_ou(walk)

    assert not fit.mean_reverting or fit.half_life > 100
