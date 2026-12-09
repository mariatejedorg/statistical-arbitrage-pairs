"""Tests del backtest walk-forward (reglas, contabilidad, costes y ausencia de look-ahead) y de
las medidas de sobreajuste (Sharpe probabilístico, deflactado y bootstrap)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from backtest import PairModel, pair_returns, positions, select_pairs, walk_forward
from overfitting import (
    deflated_sharpe,
    expected_maximum_sharpe,
    probabilistic_sharpe,
    sharpe,
    stationary_bootstrap_sharpe,
)


def _universe(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Cuatro acciones: A-B cointegradas (vida media 5 días), C y D caminos independientes."""
    rng = np.random.default_rng(seed)
    log_a = np.cumsum(rng.normal(0.0002, 0.015, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.87 * spread[t - 1] + rng.normal(0, 0.01)
    log_b = 0.1 + 1.1 * log_a + spread
    log_c, log_d = np.cumsum(rng.normal(0, 0.015, (2, n)), axis=1)
    index = pd.bdate_range("2016-01-04", periods=n)
    return pd.DataFrame(np.exp(np.column_stack([log_a, log_b, log_c, log_d]) + 4), index=index, columns=list("ABCD"))


ARGS = dict(formation_days=252, trading_days=126, n_pairs=2, max_half_life=30.0, entry=2.0, exit_=0.5, cost_rate=0.0)


# ------------------------------------------------------------- reglas
def test_positions_open_beyond_the_entry_band_and_close_inside_the_exit_band():
    z = np.array([0.0, 2.5, 1.5, 0.8, 0.3, -0.1, -2.2, -1.0, -0.4, 0.0])

    assert positions(z, entry=2.0, exit_=0.5).tolist() == [0, -1, -1, -1, 0, 0, 1, 1, 0, 0]


def test_a_position_is_held_until_the_spread_comes_back_not_flipped_on_the_way():
    # De +2.5 a -2.5 sin pasar por la banda de salida: se sigue corto, no se da la vuelta.
    assert positions(np.array([2.5, 0.6, -2.5]), 2.0, 0.5).tolist() == [-1, -1, -1]


# ---------------------------------------------------------- contabilidad
def test_pair_return_is_the_hedged_spread_return_per_dollar_of_gross_exposure():
    prices = pd.DataFrame({"Y": [100.0, 101.0, 102.0], "X": [50.0, 50.0, 51.0]})
    # Media del spread enorme => z-score muy negativo todo el rato => largo desde el día 0, que
    # rige desde el día 1.
    model = PairModel("Y", "X", beta=2.0, mean=1e9, std=1.0, half_life=5.0, adf_statistic=-4.0)

    returns = pair_returns(prices, model, entry=2.0, exit_=0.5, cost_rate=0.0)

    expected_day1 = (np.log(101 / 100) - 2.0 * np.log(50 / 50)) / 3
    expected_day2 = (np.log(102 / 101) - 2.0 * np.log(51 / 50)) / 3
    assert returns.tolist() == pytest.approx([0.0, expected_day1, expected_day2])


def test_costs_are_charged_on_every_change_of_position():
    prices = _universe().iloc[:300]
    model = select_pairs(prices.iloc[:252], 1, 30.0)[0][0]

    gross = pair_returns(prices, model, 2.0, 0.5, cost_rate=0.0)
    net = pair_returns(prices, model, 2.0, 0.5, cost_rate=0.001)

    log_y, log_x = np.log(prices[model.y]), np.log(prices[model.x])
    held = positions((((log_y - model.beta * log_x) - model.mean) / model.std).to_numpy(), 2.0, 0.5)
    turnover = np.abs(np.diff(held, prepend=0.0)).sum()
    assert (gross - net).sum() == pytest.approx(0.001 * turnover)


# ------------------------------------------------------------- selección
def test_the_cointegrated_pair_is_selected_and_the_independent_ones_are_not():
    models, tested = select_pairs(_universe().iloc[:500], n_pairs=3, max_half_life=30.0)

    assert {(m.y, m.x) for m in models} <= {("A", "B"), ("B", "A")}
    assert len(models) == 1
    assert tested == 12  # 6 combinaciones de 4 acciones, en los dos sentidos
    assert models[0].half_life == pytest.approx(5.0, rel=0.4)


# ----------------------------------------------------------- walk-forward
def test_walk_forward_trades_only_out_of_sample_and_in_consecutive_blocks():
    prices = _universe()
    result = walk_forward(prices, **ARGS)

    first = result["log"][0]
    assert first["trading_start"] == prices.index[252]
    assert result["returns"].index[0] == prices.index[252]
    assert result["returns"].index.is_unique
    assert len(result["log"]) == (len(prices) - 252) // 126


def test_changing_future_prices_never_changes_past_returns():
    prices = _universe()
    cut = prices.index[700]
    altered = prices.copy()
    altered.loc[altered.index > cut] *= np.linspace(0.5, 2.0, (altered.index > cut).sum())[:, None]

    original = walk_forward(prices, **ARGS)["returns"]
    changed = walk_forward(altered, **ARGS)["returns"]

    assert original.loc[:cut].equals(changed.loc[:cut])
    assert not original.equals(changed)


def test_the_strategy_makes_money_on_a_truly_cointegrated_universe_and_costs_reduce_it():
    prices = _universe(n=2000)
    gross = walk_forward(prices, **ARGS)["returns"]
    net = walk_forward(prices, **{**ARGS, "cost_rate": 0.002})["returns"]

    assert gross.mean() > 0
    assert net.sum() < gross.sum()


# ------------------------------------------------------- Sharpe probabilístico
def test_probabilistic_sharpe_matches_the_formula_worked_out_by_hand():
    returns = np.random.default_rng(1).normal(0.001, 0.01, 500)
    sr = returns.mean() / returns.std(ddof=1)
    g3 = ((returns - returns.mean()) ** 3).mean() / returns.std(ddof=0) ** 3
    g4 = ((returns - returns.mean()) ** 4).mean() / returns.std(ddof=0) ** 4
    expected = norm.cdf(sr * np.sqrt(499) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))

    assert probabilistic_sharpe(returns) == pytest.approx(expected)
    assert sharpe(returns) == pytest.approx(sr)


def test_probabilistic_sharpe_is_about_one_half_when_the_benchmark_is_the_estimate():
    returns = np.random.default_rng(2).normal(0.001, 0.01, 500)

    assert probabilistic_sharpe(returns, benchmark=sharpe(returns)) == pytest.approx(0.5)


def _with_sharpe(sample: np.ndarray, target: float = 0.1) -> np.ndarray:
    """Reescala una muestra para que tenga exactamente el Sharpe por periodo ``target``."""
    return target + (sample - sample.mean()) / sample.std(ddof=1)


def test_fat_tails_with_no_skew_make_the_same_sharpe_less_convincing():
    # Muestras simétricas por construcción (x y -x), para aislar el efecto de la curtosis.
    rng = np.random.default_rng(3)
    normal_half, fat_half = rng.normal(size=1000), rng.standard_t(4, size=1000)
    normal = _with_sharpe(np.concatenate([normal_half, -normal_half]))
    fat = _with_sharpe(np.concatenate([fat_half, -fat_half]))

    assert sharpe(fat) == pytest.approx(sharpe(normal))
    assert probabilistic_sharpe(fat) < probabilistic_sharpe(normal)


def test_negative_skew_makes_the_same_sharpe_less_convincing_and_positive_skew_more():
    # Muchas ganancias pequeñas y alguna pérdida grande (asimetría negativa, como vender
    # volatilidad) es un perfil más peligroso que su espejo con el mismo Sharpe.
    rng = np.random.default_rng(4)
    skewed = rng.exponential(size=2000)
    negative, positive = _with_sharpe(-skewed), _with_sharpe(skewed)

    assert probabilistic_sharpe(negative) < probabilistic_sharpe(positive)


# ------------------------------------------------------- Sharpe deflactado
def test_the_expected_maximum_sharpe_grows_with_the_number_of_trials():
    values = [expected_maximum_sharpe(n, 0.01) for n in (1, 2, 10, 100, 1000)]

    assert values[0] == 0.0
    assert all(a < b for a, b in zip(values, values[1:]))


def test_the_expected_maximum_matches_a_simulation_of_worthless_strategies():
    # El máximo de N Sharpe nulos con desviación raíz(V): la fórmula debe aproximar su media.
    rng = np.random.default_rng(4)
    simulated = rng.normal(0, 0.1, size=(20_000, 50)).max(axis=1).mean()

    assert expected_maximum_sharpe(50, 0.01) == pytest.approx(simulated, rel=0.03)


def test_the_deflated_sharpe_falls_as_more_pairs_are_tried():
    returns = np.random.default_rng(5).normal(0.001, 0.01, 1000)
    values = [deflated_sharpe(returns, n, 0.002) for n in (1, 10, 100, 1000)]

    assert values[0] == pytest.approx(probabilistic_sharpe(returns))
    assert all(a > b for a, b in zip(values, values[1:]))


# ------------------------------------------------------------- bootstrap
def test_the_bootstrap_interval_contains_the_sample_sharpe_and_is_reproducible():
    returns = np.random.default_rng(6).normal(0.001, 0.01, 750)

    samples = stationary_bootstrap_sharpe(returns, n_samples=400, seed=1)

    low, high = np.percentile(samples, [2.5, 97.5])
    assert low < sharpe(returns) < high
    assert stationary_bootstrap_sharpe(returns, n_samples=400, seed=1) == pytest.approx(samples)


def test_bootstrap_dispersion_is_close_to_the_textbook_standard_error_of_sharpe():
    # Para retornos i.i.d. normales, la desviación del Sharpe estimado es ~ raíz((1 + SR^2/2) / n).
    returns = np.random.default_rng(7).normal(0.0, 0.01, 1000)

    samples = stationary_bootstrap_sharpe(returns, mean_block=1.0, n_samples=1500, seed=2)

    assert samples.std() == pytest.approx(np.sqrt(1 / 1000), rel=0.12)
