from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


DERIBIT_BASE_URL = "https://www.deribit.com/api/v2/public"


@st.cache_data(ttl=180, show_spinner=False)
def fetch_equity_spot_and_expirations(ticker_symbol: str):
    """
    Obtiene el precio spot actual, volatilidad histórica anualizada (252 días),
    rendimiento por dividendos y fechas de vencimiento disponibles en Yahoo Finance.
    """
    symbol = ticker_symbol.strip().upper()
    tk = yf.Ticker(symbol)

    hist = tk.history(period="1y", auto_adjust=True)
    if hist is None or hist.empty:
        raise ValueError(f"No se encontraron datos de mercado en Yahoo Finance para '{symbol}'.")

    spot = float(hist["Close"].iloc[-1])
    log_rets = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    hv_annual = float(log_rets.std() * np.sqrt(252)) if len(log_rets) > 10 else 0.25

    div_yield = 0.0
    try:
        info = tk.info or {}
        raw_div = info.get("dividendYield")
        if raw_div is not None and 0 < float(raw_div) < 0.25:
            div_yield = float(raw_div)
        elif raw_div is not None and 0.25 <= float(raw_div) < 25.0:
            div_yield = float(raw_div) / 100.0
        company_name = info.get("shortName") or info.get("longName") or symbol
    except Exception:
        company_name = symbol

    expirations = list(tk.options) if tk.options else []
    if not expirations:
        raise ValueError(f"El activo '{symbol}' no posee cadena de opciones listada actualmente.")

    return {
        "symbol": symbol,
        "name": company_name,
        "spot": spot,
        "hv": hv_annual,
        "div_yield": div_yield,
        "expirations": expirations,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@st.cache_data(ttl=180, show_spinner=False)
def fetch_equity_option_chain(ticker_symbol: str, expiration: str, option_type: str = "call"):
    """Descarga y limpia la cadena de opciones real para una fecha de vencimiento en Yahoo Finance."""
    symbol = ticker_symbol.strip().upper()
    tk = yf.Ticker(symbol)
    chain = tk.option_chain(expiration)
    df_raw = chain.calls.copy() if option_type.lower() == "call" else chain.puts.copy()

    if df_raw.empty:
        raise ValueError("Cadena de opciones vacía para el vencimiento seleccionado.")

    for col in ["bid", "ask", "lastPrice", "impliedVolatility", "volume", "openInterest"]:
        if col not in df_raw.columns:
            df_raw[col] = 0.0
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce").fillna(0.0)

    # Precio representativo de mercado: Mid-Price cuando hay Bid y Ask activos; si no, Last Price
    has_quotes = (df_raw["bid"] > 0) & (df_raw["ask"] > 0)
    df_raw["midPrice"] = np.where(
        has_quotes,
        0.5 * (df_raw["bid"] + df_raw["ask"]),
        df_raw["lastPrice"],
    )
    df_raw["spreadPct"] = np.where(
        has_quotes & (df_raw["midPrice"] > 0),
        ((df_raw["ask"] - df_raw["bid"]) / df_raw["midPrice"]) * 100.0,
        0.0,
    )

    exp_dt = datetime.strptime(expiration, "%Y-%m-%d").date()
    today_dt = datetime.now(timezone.utc).date()
    days_to_exp = max((exp_dt - today_dt).days, 1)
    T_years = days_to_exp / 365.0

    df_clean = pd.DataFrame(
        {
            "contractSymbol": df_raw["contractSymbol"].astype(str),
            "strike": df_raw["strike"].astype(float),
            "bid": df_raw["bid"].astype(float),
            "ask": df_raw["ask"].astype(float),
            "last": df_raw["lastPrice"].astype(float),
            "market_price": df_raw["midPrice"].astype(float),
            "iv": df_raw["impliedVolatility"].astype(float),
            "volume": df_raw["volume"].astype(int),
            "open_interest": df_raw["openInterest"].astype(int),
            "spread_pct": df_raw["spreadPct"].astype(float),
        }
    )
    df_clean = df_clean[df_clean["market_price"] > 0].sort_values("strike").reset_index(drop=True)

    return df_clean, days_to_exp, T_years


@st.cache_data(ttl=120, show_spinner=False)
def fetch_crypto_deribit_data(currency: str = "BTC"):
    """
    Conecta en tiempo real con la API pública v2 de Deribit (sin API Key) para obtener:
      - Índice Spot USD en vivo (btc_usd / eth_usd)
      - Volatilidad histórica anualizada (365 días, mercado 24/7)
      - Libro completo de opciones activas convertido a USD y moneda nativa
    """
    curr = currency.strip().upper()
    index_name = f"{curr.lower()}_usd"

    headers = {"User-Agent": "QuantOptionsExecutiveSuite/2.0"}

    # 1. Precio Spot Index
    r_idx = requests.get(
        f"{DERIBIT_BASE_URL}/get_index_price",
        params={"index_name": index_name},
        headers=headers,
        timeout=10,
    )
    r_idx.raise_for_status()
    spot_usd = float(r_idx.json()["result"]["index_price"])

    # 2. Volatilidad Histórica (365 días) desde Deribit
    hv_annual = 0.55
    try:
        r_hv = requests.get(
            f"{DERIBIT_BASE_URL}/get_historical_volatility",
            params={"currency": curr},
            headers=headers,
            timeout=8,
        )
        if r_hv.ok:
            hv_series = r_hv.json().get("result", [])
            if hv_series:
                hv_annual = float(hv_series[-1][1]) / 100.0
    except Exception:
        pass

    # 3. Cadena completa de opciones cotizadas en Deribit
    r_book = requests.get(
        f"{DERIBIT_BASE_URL}/get_book_summary_by_currency",
        params={"currency": curr, "kind": "option"},
        headers=headers,
        timeout=12,
    )
    r_book.raise_for_status()
    summaries = r_book.json().get("result", [])

    records = []
    today_dt = datetime.now(timezone.utc).date()

    for item in summaries:
        inst_name = item.get("instrument_name", "")
        parts = inst_name.split("-")
        if len(parts) != 4:
            continue
        _, exp_str_raw, strike_str, opt_flag = parts
        try:
            exp_date = datetime.strptime(exp_str_raw, "%d%b%y").date()
            strike = float(strike_str)
        except ValueError:
            continue

        days_left = (exp_date - today_dt).days
        if days_left < 1:
            continue

        opt_type = "call" if opt_flag.upper() == "C" else "put"

        mark_coin = float(item.get("mark_price") or 0.0)
        bid_coin = float(item.get("bid_price") or 0.0)
        ask_coin = float(item.get("ask_price") or 0.0)
        last_coin = float(item.get("last") or 0.0)
        mark_iv_pct = float(item.get("mark_iv") or 0.0)

        bid_usd = bid_coin * spot_usd
        ask_usd = ask_coin * spot_usd
        last_usd = last_coin * spot_usd
        mark_usd = mark_coin * spot_usd

        if bid_usd > 0 and ask_usd > 0:
            mkt_usd = 0.5 * (bid_usd + ask_usd)
            spread_pct = ((ask_usd - bid_usd) / mkt_usd) * 100.0
        else:
            mkt_usd = mark_usd if mark_usd > 0 else last_usd
            spread_pct = 0.0

        if mkt_usd <= 0:
            continue

        records.append(
            {
                "contractSymbol": inst_name,
                "expiration": exp_date.strftime("%Y-%m-%d"),
                "days_to_exp": days_left,
                "T_years": days_left / 365.0,
                "option_type": opt_type,
                "strike": strike,
                "bid": bid_usd,
                "ask": ask_usd,
                "last": last_usd if last_usd > 0 else mark_usd,
                "market_price": mkt_usd,
                "market_price_coin": mkt_usd / spot_usd,
                "iv": mark_iv_pct / 100.0 if mark_iv_pct > 0 else hv_annual,
                "volume": float(item.get("volume") or 0.0),
                "open_interest": float(item.get("open_interest") or 0.0),
                "spread_pct": spread_pct,
            }
        )

    df_all = pd.DataFrame(records)
    if df_all.empty:
        raise ValueError(f"No se encontraron contratos activos en Deribit para {curr}.")

    expirations = sorted(df_all["expiration"].unique().tolist())

    return {
        "symbol": f"{curr}-USD",
        "currency": curr,
        "name": f"{'Bitcoin' if curr == 'BTC' else 'Ethereum'} Options (Deribit Live)",
        "spot": spot_usd,
        "hv": hv_annual,
        "div_yield": 0.0,
        "expirations": expirations,
        "chains_df": df_all,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def get_fallback_snapshot(asset_class: str = "equity"):
    """
    Snapshot institucional de respaldo en caso de desconexión a internet o firewall corporativo,
    garantizando que el portafolio sea 100% funcional en cualquier entorno de demostración.
    """
    if asset_class == "crypto":
        spot = 92500.0
        strikes = np.arange(75000, 115000, 2500, dtype=float)
        hv = 0.56
        symbol = "BTC-USD (Snapshot Demo)"
    else:
        spot = 235.0
        strikes = np.arange(195, 280, 5, dtype=float)
        hv = 0.27
        symbol = "AAPL (Snapshot Demo)"

    return {
        "symbol": symbol,
        "spot": spot,
        "strikes": strikes,
        "hv": hv,
        "T_years": 45 / 365.0,
        "days_to_exp": 45,
    }
