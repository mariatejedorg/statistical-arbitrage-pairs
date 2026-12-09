"""Descarga de los cierres ajustados del universo de pares con yfinance,
con la misma caché de un día y el mismo respaldo a la caché antigua que el resto del
portfolio.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

# Algunos equipos con antivirus que inspecciona el tráfico HTTPS (p. ej. Norton) rompen la
# verificación del certificado que usa yfinance. Si existe un bundle local (ver README), se
# usa con la huella TLS de un navegador; si no, la verificación estándar.
_CUSTOM_CA_BUNDLE = Path(__file__).resolve().parent.parent / ".certs" / "cacert.pem"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Los precios son una serie diaria: una caché de más de un día ya no llega a "hoy".
CACHE_MAX_AGE = timedelta(days=1)


def _build_session():
    if not _CUSTOM_CA_BUNDLE.exists():
        return None
    from curl_cffi import requests as curl_requests

    return curl_requests.Session(impersonate="chrome", verify=str(_CUSTOM_CA_BUNDLE))


def download_closes(tickers: list[str], period: str) -> pd.DataFrame:
    """Cierres diarios ajustados (dividendos incluidos) de ``tickers``, solo en las fechas en
    las que todos tienen dato: un spread se calcula con los dos precios del mismo día."""
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False, session=_build_session())
    closes = raw["Close"]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=tickers[0])
    return closes[tickers].dropna(how="any")


def load_or_download_closes(tickers: list[str], period: str) -> pd.DataFrame:
    """Usa data/closes.csv si es reciente y contiene los tickers; si no, descarga, y solo
    recurre a la caché vieja si la descarga falla."""
    DATA_DIR.mkdir(exist_ok=True)
    cache_path = DATA_DIR / "closes.csv"

    cache_is_fresh = (
        cache_path.exists()
        and datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime) < CACHE_MAX_AGE
    )
    if cache_is_fresh:
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if set(tickers).issubset(cached.columns):
            return cached[tickers]

    try:
        closes = download_closes(tickers, period)
    except Exception:
        if cache_path.exists():
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if set(tickers).issubset(cached.columns):
                return cached[tickers]
        raise

    closes.to_csv(cache_path)
    return closes
