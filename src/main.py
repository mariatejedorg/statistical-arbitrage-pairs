"""Punto de entrada de Statistical Arbitrage: Cointegrated Pairs.

Descarga el universo, recorre la historia en bloques formación -> trading, opera los pares
cointegrados fuera de muestra con y sin costes, y mide si el resultado sobrevive al control
del sobreajuste: Sharpe dentro frente a fuera de muestra, Sharpe probabilístico, Sharpe
deflactado por el número de pares probados e intervalo de confianza por bootstrap. Las
métricas de rendimiento se reutilizan del proyecto 2.

Se ejecuta con el intérprete propio del proyecto: ``python src/main.py``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.arbitraje_estadistico import (  # noqa: E402
    BOOTSTRAP_BLOCK,
    BOOTSTRAP_SAMPLES,
    ENTRY_Z,
    EXIT_Z,
    FORMATION_DAYS,
    HISTORY_PERIOD,
    MAX_HALF_LIFE,
    N_PAIRS,
    SEED,
    TRADING_DAYS,
    TRADING_DAYS_PER_YEAR,
    TRANSACTION_COST_BP,
    UNIVERSE,
)
from backtest import walk_forward  # noqa: E402
from dashboard import build_dashboard  # noqa: E402
from data import load_or_download_closes  # noqa: E402
from overfitting import (  # noqa: E402
    deflated_sharpe,
    expected_maximum_sharpe,
    probabilistic_sharpe,
    sharpe,
    stationary_bootstrap_sharpe,
)
from visualize import plot_equity, plot_in_vs_out_of_sample  # noqa: E402

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def _load_project2_metrics():
    """Las métricas de rendimiento del proyecto 2, cargadas por ruta, retirando y restaurando
    las entradas "config" de sys.modules y dejando sys.path como estaba."""
    path = Path(__file__).resolve().parents[2] / "proyecto-2-momentum-backtest" / "src" / "metrics.py"
    saved_path = list(sys.path)
    saved_config = {n: m for n, m in sys.modules.items() if n == "config" or n.startswith("config.")}
    for name in saved_config:
        del sys.modules[name]
    try:
        spec = importlib.util.spec_from_file_location("proyecto2_metrics", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        for name in [n for n in sys.modules if n == "config" or n.startswith("config.")]:
            del sys.modules[name]
        sys.modules.update(saved_config)
    return module


def _annualise(per_period: float) -> float:
    return per_period * np.sqrt(TRADING_DAYS_PER_YEAR)


def run(prices: pd.DataFrame) -> dict:
    """Todo el análisis sobre ``prices``, sin escribir nada."""
    settings = dict(formation_days=FORMATION_DAYS, trading_days=TRADING_DAYS, n_pairs=N_PAIRS,
                    max_half_life=MAX_HALF_LIFE, entry=ENTRY_Z, exit_=EXIT_Z)
    net = walk_forward(prices, **settings, cost_rate=TRANSACTION_COST_BP / 10_000)
    gross = walk_forward(prices, **settings, cost_rate=0.0)
    metrics = _load_project2_metrics()

    def performance(returns: pd.Series, label: str) -> dict:
        equity = 100 * (1 + returns).cumprod()
        return metrics.performance_summary(returns, equity, label)

    traded = [entry for entry in net["log"] if entry["pairs"]]
    trials_variance = float(np.var(net["trial_sharpes"]))
    returns = net["returns"].to_numpy()
    bootstrap = stationary_bootstrap_sharpe(returns, BOOTSTRAP_BLOCK, BOOTSTRAP_SAMPLES, SEED)
    return {
        "net": net, "gross": gross,
        "performance": [performance(net["returns"], "Neto de costes"), performance(gross["returns"], "Sin costes")],
        "in_sample_sharpe": _annualise(float(np.mean([e["in_sample_sharpe"] for e in traded]))),
        "out_of_sample_sharpe": _annualise(sharpe(returns)),
        "psr": probabilistic_sharpe(returns),
        "pairs_tested": net["pairs_tested"],
        "expected_max_sharpe": _annualise(expected_maximum_sharpe(net["pairs_tested"], trials_variance)),
        "dsr": deflated_sharpe(returns, net["pairs_tested"], trials_variance),
        "bootstrap_interval": [_annualise(v) for v in np.percentile(bootstrap, [2.5, 97.5])],
        "windows_traded": len(traded), "windows": len(net["log"]),
    }


def main() -> None:
    """Ejecuta todo el pipeline una vez."""
    prices = load_or_download_closes(UNIVERSE, HISTORY_PERIOD)
    out = run(prices)
    net_perf, gross_perf = out["performance"]

    print("Statistical Arbitrage: Cointegrated Pairs")
    print(f"Universe: {len(UNIVERSE)} stocks, {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"Windows with pairs traded: {out['windows_traded']} of {out['windows']}; pairs tested: {out['pairs_tested']}")
    print(f"Annual return net of costs: {net_perf['rentabilidad_anualizada']:.2%}; without costs: {gross_perf['rentabilidad_anualizada']:.2%}")
    print(f"In-sample Sharpe of the selected pairs: {out['in_sample_sharpe']:.2f}")
    print(f"Out-of-sample Sharpe (net): {out['out_of_sample_sharpe']:.2f}")
    print(f"Expected maximum Sharpe by chance after {out['pairs_tested']} trials: {out['expected_max_sharpe']:.2f}")
    print(f"Probabilistic Sharpe ratio: {out['psr']:.3f}")
    print(f"Deflated Sharpe ratio: {out['dsr']:.3f}")
    low, high = out["bootstrap_interval"]
    print(f"Bootstrap 95% interval for the Sharpe: [{low:.2f}, {high:.2f}]")
    print(f"Maximum drawdown (net): {net_perf['max_drawdown']:.2%}")

    OUTPUTS.mkdir(exist_ok=True)
    metrics = {
        "net": net_perf, "gross": gross_perf, "in_sample_sharpe": out["in_sample_sharpe"],
        "out_of_sample_sharpe": out["out_of_sample_sharpe"], "psr": out["psr"], "dsr": out["dsr"],
        "pairs_tested": out["pairs_tested"], "expected_max_sharpe": out["expected_max_sharpe"],
        "bootstrap_interval": out["bootstrap_interval"],
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    plot_equity(out["net"]["returns"], out["gross"]["returns"])
    plot_in_vs_out_of_sample(out["net"]["log"])
    build_dashboard(out)
    print("Dashboard written to outputs/dashboard.html")


if __name__ == "__main__":
    main()
