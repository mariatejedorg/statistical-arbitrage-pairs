"""Tests del pipeline completo con un universo sintético (sin red): caché de precios, análisis
de sobreajuste extremo a extremo, gráficos y dashboard.

`main.py` reutiliza las métricas del proyecto 2; esos tests se omiten si la carpeta hermana
no existe (CI de este repositorio por separado)."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data

SIBLING = Path(__file__).resolve().parents[2] / "proyecto-2-momentum-backtest" / "src" / "metrics.py"
needs_project2 = pytest.mark.skipif(not SIBLING.is_file(), reason="requiere la carpeta hermana proyecto-2-momentum-backtest")


def _universe(n: int = 1400, seed: int = 0) -> pd.DataFrame:
    """Seis acciones: dos pares cointegrados de verdad (A-B y C-D) y dos caminos independientes."""
    rng = np.random.default_rng(seed)
    columns = {}
    for leader, follower in (("A", "B"), ("C", "D")):
        log_leader = np.cumsum(rng.normal(0.0002, 0.015, n))
        spread = np.zeros(n)
        for t in range(1, n):
            spread[t] = 0.85 * spread[t - 1] + rng.normal(0, 0.01)
        columns[leader], columns[follower] = log_leader, 0.05 + 1.2 * log_leader + spread
    columns["E"], columns["F"] = np.cumsum(rng.normal(0, 0.015, (2, n)), axis=1)
    return pd.DataFrame(np.exp(pd.DataFrame(columns) + 4).to_numpy(), index=pd.bdate_range("2015-01-02", periods=n),
                        columns=list(columns))


# ------------------------------------------------------------------- caché
@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    return tmp_path


def test_a_fresh_cache_with_every_ticker_is_used_without_downloading(cache_dir, monkeypatch):
    _universe(n=10).to_csv(cache_dir / "closes.csv")
    monkeypatch.setattr(data, "download_closes", lambda *a: pytest.fail("no debe descargar"))

    assert list(data.load_or_download_closes(["A", "B"], "1y").columns) == ["A", "B"]


def test_a_cache_missing_a_ticker_triggers_a_download(cache_dir, monkeypatch):
    _universe(n=10)[["A"]].to_csv(cache_dir / "closes.csv")
    monkeypatch.setattr(data, "download_closes", lambda tickers, period: _universe(n=10)[tickers])

    assert list(data.load_or_download_closes(["A", "B"], "1y").columns) == ["A", "B"]


def test_a_failed_download_falls_back_to_the_stale_cache(cache_dir, monkeypatch):
    path = cache_dir / "closes.csv"
    _universe(n=10).to_csv(path)
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(path, (two_days_ago, two_days_ago))

    def failing(*args):
        raise ConnectionError("yfinance caído")

    monkeypatch.setattr(data, "download_closes", failing)

    assert len(data.load_or_download_closes(["A", "B"], "1y")) == 10


# ------------------------------------------------------- extremo a extremo
@pytest.fixture(scope="module")
def run_output():
    import main

    patcher = pytest.MonkeyPatch()
    patcher.setattr(main, "BOOTSTRAP_SAMPLES", 300)
    try:
        yield main.run(_universe())
    finally:
        patcher.undo()


@needs_project2
def test_on_a_genuinely_cointegrated_universe_the_strategy_works_out_of_sample(run_output):
    assert run_output["out_of_sample_sharpe"] > 1.0
    assert run_output["psr"] > 0.95
    low, high = run_output["bootstrap_interval"]
    assert low < run_output["out_of_sample_sharpe"] < high


@needs_project2
def test_the_real_pairs_are_picked_almost_every_window_and_spurious_ones_only_now_and_then(run_output):
    # Con 30 contrastes al 5 % por ventana, algún par sin relación pasa el test por azar: es
    # exactamente el problema de las comparaciones múltiples que mide el Sharpe deflactado.
    real = {"A/B", "B/A", "C/D", "D/C"}
    log = run_output["net"]["log"]
    real_per_window = [len(real & set(entry["pairs"])) for entry in log]
    spurious = [pair for entry in log for pair in entry["pairs"] if pair not in real]

    assert np.mean(real_per_window) > 1.5  # casi siempre los dos pares reales
    assert len(spurious) < sum(real_per_window) / 2


@needs_project2
def test_the_report_counts_every_pair_tried_and_costs_lower_the_result(run_output):
    windows = run_output["windows"]

    assert run_output["pairs_tested"] == windows * 30  # 15 parejas de 6 acciones, en dos sentidos
    assert run_output["performance"][0]["rentabilidad_anualizada"] < run_output["performance"][1]["rentabilidad_anualizada"]
    assert run_output["expected_max_sharpe"] > 0


@needs_project2
def test_on_a_universe_with_no_relationships_nothing_survives_the_deflation():
    import main

    rng = np.random.default_rng(11)
    noise = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.015, (1400, 6)), axis=0) + 4),
                         index=pd.bdate_range("2015-01-02", periods=1400), columns=list("ABCDEF"))
    out = main.run(noise)

    assert out["dsr"] < 0.5


# ------------------------------------------------------------------ salidas
@needs_project2
def test_charts_and_dashboard_are_written_to_a_temporary_folder(run_output, tmp_path, monkeypatch):
    import dashboard
    import visualize

    monkeypatch.setattr(visualize, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "OUTPUTS_DIR", tmp_path)

    visualize.plot_equity(run_output["net"]["returns"], run_output["gross"]["returns"])
    visualize.plot_in_vs_out_of_sample(run_output["net"]["log"])
    path = dashboard.build_dashboard(run_output)

    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["equity.png", "in_vs_out_of_sample.png"]
    assert "Statistical Arbitrage" in path.read_text(encoding="utf-8")
