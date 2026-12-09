"""Dashboard HTML interactivo con Plotly: un único archivo en outputs/, con los colores y la
estructura del resto de dashboards del portfolio."""

from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

BLUE, ORANGE, GREEN, RED, GRAY = "#2a78d6", "#e3a648", "#1baf7a", "#e34948", "#898781"
SURFACE, PAGE_PLANE = "#fcfcfb", "#f9f9f7"
INK_PRIMARY, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRIDLINE, BASELINE, BORDER = "#e1e0d9", "#c3c2b7", "rgba(11,11,11,0.10)"
FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _layout(title: str, **extra) -> dict:
    layout = dict(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=15, color=INK_PRIMARY)),
        font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        legend=dict(font=dict(color=INK_SECONDARY, size=11), bgcolor="rgba(0,0,0,0)"), margin=dict(l=55, r=30, t=50, b=45),
    )
    layout.update(extra)
    return layout


def _axis(**extra) -> dict:
    axis = dict(gridcolor=GRIDLINE, linecolor=BASELINE, tickfont=dict(color=INK_MUTED, size=11),
                title_font=dict(color=INK_SECONDARY, size=12), zeroline=False)
    axis.update(extra)
    return axis


def _equity_figure(out: dict) -> go.Figure:
    fig = go.Figure()
    for label, returns, color in (("Sin costes", out["gross"]["returns"], GRAY), ("Neto de costes", out["net"]["returns"], BLUE)):
        fig.add_trace(go.Scatter(x=returns.index, y=100 * (1 + returns).cumprod(), mode="lines", name=label,
                                 line=dict(color=color, width=2)))
    fig.add_hline(y=100, line=dict(color=BASELINE))
    fig.update_layout(**_layout("Curva de capital fuera de muestra", xaxis=_axis(), yaxis=_axis(title="Base 100"), height=400))
    return fig


def _sharpe_figure(out: dict) -> go.Figure:
    traded = [e for e in out["net"]["log"] if e["pairs"]]
    labels = [e["trading_start"].strftime("%Y-%m") for e in traded]
    hover = ["<br>".join(e["pairs"]) for e in traded]
    fig = go.Figure([
        go.Bar(x=labels, y=[e["in_sample_sharpe"] * np.sqrt(252) for e in traded], name="Dentro de muestra",
               marker_color=ORANGE, hovertext=hover),
        go.Bar(x=labels, y=[e["out_of_sample_sharpe"] * np.sqrt(252) for e in traded], name="Fuera de muestra",
               marker_color=BLUE, hovertext=hover),
    ])
    fig.add_hline(y=out["expected_max_sharpe"], line=dict(color=RED, dash="dash"),
                  annotation_text=f"Máximo esperado por azar ({out['pairs_tested']} pares probados)")
    fig.update_layout(**_layout("Sharpe al elegir los pares frente al que dieron después", barmode="group",
                                xaxis=_axis(title="Inicio de la ventana de trading"), yaxis=_axis(title="Sharpe anualizado"),
                                height=420))
    return fig


def _trials_figure(out: dict) -> go.Figure:
    fig = go.Figure(go.Histogram(x=out["net"]["trial_sharpes"] * np.sqrt(252), nbinsx=80, marker_color=GRAY,
                                 name="Pares probados"))
    fig.add_vline(x=out["in_sample_sharpe"], line=dict(color=ORANGE, width=2), annotation_text="Elegidos (en muestra)")
    fig.add_vline(x=out["out_of_sample_sharpe"], line=dict(color=BLUE, width=2), annotation_text="Fuera de muestra")
    fig.update_layout(**_layout("Sharpe en muestra de todos los pares probados", xaxis=_axis(title="Sharpe anualizado"),
                                yaxis=_axis(title="Pares"), height=380, showlegend=False))
    return fig


def _tile(label: str, value: str, sublabel: str) -> str:
    return (f'<div class="tile"><div class="tile-label">{label}</div>'
            f'<div class="tile-value">{value}</div><div class="tile-sublabel">{sublabel}</div></div>')


def build_dashboard(out: dict) -> Path:
    net_perf, gross_perf = out["performance"]
    low, high = out["bootstrap_interval"]
    tiles = "".join([
        _tile("Rentabilidad anual neta", f"{net_perf['rentabilidad_anualizada']:+.1%}", f"sin costes {gross_perf['rentabilidad_anualizada']:+.1%}"),
        _tile("Sharpe en muestra", f"{out['in_sample_sharpe']:.2f}", "de los pares al elegirlos"),
        _tile("Sharpe fuera de muestra", f"{out['out_of_sample_sharpe']:.2f}", f"IC 95 %: [{low:.2f}, {high:.2f}]"),
        _tile("Máximo por azar", f"{out['expected_max_sharpe']:.2f}", f"tras {out['pairs_tested']} pares probados"),
        _tile("Sharpe probabilístico", f"{out['psr']:.2f}", "P(Sharpe real > 0)"),
        _tile("Sharpe deflactado", f"{out['dsr']:.2f}", "P(Sharpe real > máximo por azar)"),
    ])
    figures = [("Curva de capital", _equity_figure(out)), ("Dentro frente a fuera de muestra", _sharpe_figure(out)),
               ("Todos los pares probados", _trials_figure(out))]
    cards = "".join(
        f'<div class="card"><h2>{title}</h2>'
        f'{pio.to_html(fig, full_html=False, include_plotlyjs="cdn" if i == 0 else False, config={"displaylogo": False})}</div>'
        for i, (title, fig) in enumerate(figures)
    )
    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proyecto 19 — Statistical Arbitrage</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: {FONT_FAMILY}; margin: 0; background: {PAGE_PLANE}; color: {INK_PRIMARY}; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 24px 64px; }}
  .hero {{ background: linear-gradient(135deg, #3d1414 0%, #e34948 100%); color: #fff; padding: 48px 24px 40px; margin-bottom: 28px; }}
  .hero-inner {{ max-width: 1080px; margin: 0 auto; }}
  .hero h1 {{ font-size: 1.75rem; margin: 0 0 8px; font-weight: 700; }}
  .hero p {{ margin: 0; color: rgba(255,255,255,0.88); font-size: 0.95rem; }}
  .hero .meta {{ margin-top: 18px; font-size: 0.8rem; color: rgba(255,255,255,0.7); }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; margin: 0 0 28px; }}
  .tile {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 16px 18px; }}
  .tile-label {{ font-size: 0.72rem; color: {INK_MUTED}; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tile-value {{ font-size: 1.55rem; font-weight: 700; margin: 6px 0 2px; }}
  .tile-sublabel {{ font-size: 0.8rem; color: {INK_SECONDARY}; }}
  .card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 24px; margin-bottom: 22px; }}
  .card h2 {{ font-size: 1.05rem; margin: 0 0 16px; font-weight: 600; }}
  footer {{ text-align: center; font-size: 0.78rem; color: {INK_MUTED}; padding-top: 8px; }}
</style>
</head>
<body>
<div class="hero"><div class="hero-inner">
  <h1>Statistical Arbitrage: Cointegrated Pairs</h1>
  <p>Engle-Granger escrito a mano, pares elegidos en el pasado y operados en el futuro, con costes, y la pregunta que importa: ¿sobrevive el Sharpe a la corrección por todo lo que se probó?</p>
  <div class="meta">{out['windows_traded']} de {out['windows']} ventanas con pares · métricas de rendimiento del proyecto 2 · Última ejecución: {datetime.now().strftime("%d/%m/%Y %H:%M")}</div>
</div></div>
<div class="wrap">
<div class="tiles">{tiles}</div>
{cards}
<footer>Proyecto 19 · Roadmap Quant · Python (numpy, scipy, pandas, yfinance, Plotly)</footer>
</div>
</body>
</html>"""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out_path = OUTPUTS_DIR / "dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
