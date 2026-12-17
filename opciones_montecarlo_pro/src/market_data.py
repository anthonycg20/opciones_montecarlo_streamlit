from datetime import datetime, timezone, timedelta
import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


DERIBIT_BASE_URL = "https://www.deribit.com/api/v2/public"
NASDAQ_CHAIN_URL = "https://api.nasdaq.com/api/quote/{symbol}/option-chain"
MMFLOW_CHAIN_URL = "https://mmflow.ai/api/v1/options/chain"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nasdaq.com/",
}

# Las cotizaciones de opciones cambian poco en el día; un TTL mayor evita
# castigar el límite de peticiones de Yahoo desde IPs compartidas (Streamlit Cloud).
DATA_TTL = 600


def _describe_provider_error(provider: str, exc: Exception) -> str:
    """Convierte una excepción de red en un mensaje accionable para el usuario."""
    text = str(exc)
    lowered = text.lower()
    kind = type(exc).__name__

    if "429" in lowered or "too many requests" in lowered or "ratelimit" in kind.lower():
        reason = "HTTP 429 (demasiadas peticiones) desde la IP compartida del servidor"
    elif "401" in lowered or "unauthorized" in lowered or "crumb" in lowered or "invalid crumb" in lowered:
        reason = "HTTP 401 (sesión/crumb rechazado) desde la IP compartida del servidor"
    elif "403" in lowered or "forbidden" in lowered:
        reason = "HTTP 403 (acceso prohibido) desde la IP del servidor"
    elif "timed out" in lowered or "timeout" in lowered or "connection" in lowered:
        reason = "tiempo de espera / conexión agotada"
    else:
        reason = text

    return f"{provider}: {reason} [{kind}]"


def _safe_number(value) -> float:
    """Convierte valores de las APIs ('--', '$1,234.5', None) a float."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace("$", "").replace(",", "").strip()
    if text in ("", "--", "N/A", "null"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _nasdaq_chain_rows(symbol: str):
    """
    Cadena completa desde la API pública de Nasdaq (sin API key).
    Nasdaq aloja sus servidores en EE.UU., por lo que responde desde
    Streamlit Cloud incluso cuando Yahoo bloquea su IP compartida.
    Prueba 'stocks' y 'etf' porque el parámetro assetclass es obligatorio.
    """
    last_exc = None
    for asset_class in ("stocks", "etf"):
        try:
            resp = requests.get(
                NASDAQ_CHAIN_URL.format(symbol=symbol),
                params={"assetclass": asset_class, "limit": 10000},
                headers=BROWSER_HEADERS,
                timeout=25,
            )
            resp.raise_for_status()
            payload = resp.json() or {}
            data = payload.get("data") or {}
            rows = (data.get("table") or {}).get("rows") or []
            # No filtrar aquí: las filas cabecera (sin strike) traen la fecha completa
            # del vencimiento y son necesarias para construir el listado.
            if rows:
                return rows
        except Exception as exc:
            last_exc = exc
    if last_exc is not None:
        raise ConnectionError(_describe_provider_error("Nasdaq (cadena de opciones)", last_exc))
    return []


def _nasdaq_row_expiration(row, today):
    """Fecha ISO del vencimiento de una fila de Nasdaq (fecha completa o corta)."""
    label = row.get("expirygroup")
    if label:
        try:
            return datetime.strptime(label, "%B %d, %Y").date().isoformat()
        except (ValueError, TypeError):
            pass

    short = row.get("expiryDate")
    if short:
        try:
            parsed = datetime.strptime(short, "%b %d").replace(year=today.year).date()
            if parsed < today:
                parsed = parsed.replace(year=today.year + 1)
            return parsed.isoformat()
        except (ValueError, TypeError):
            pass
    return None


def _nasdaq_expirations(rows):
    """Extrae los vencimientos únicos de las filas de Nasdaq."""
    today = datetime.now(timezone.utc).date()
    expirations = []
    for row in rows:
        expiration = _nasdaq_row_expiration(row, today)
        if expiration:
            expirations.append(expiration)
    return sorted(set(expirations))


def _nasdaq_chain_dataframe(rows, expiration, option_type, spot_hint=None, div_yield_hint=0.0):
    """Convierte las filas de Nasdaq al esquema usado por la app."""
    from src.pricing_models import implied_volatility_from_price

    is_call = option_type.lower() == "call"
    prefix = "c_" if is_call else "p_"
    spot = float(spot_hint or 0.0)
    today = datetime.now(timezone.utc).date()
    exp_date = datetime.strptime(expiration, "%Y-%m-%d").date()
    T = max((exp_date - today).days, 1) / 365.0

    records = []
    for row in rows:
        if _nasdaq_row_expiration(row, today) != expiration:
            continue

        strike = _safe_number(row.get("strike"))
        bid = _safe_number(row.get(f"{prefix}Bid"))
        ask = _safe_number(row.get(f"{prefix}Ask"))
        last = _safe_number(row.get(f"{prefix}Last"))
        volume = _safe_number(row.get(f"{prefix}Volume"))
        open_interest = _safe_number(row.get(f"{prefix}Openinterest"))

        market_price = 0.5 * (bid + ask) if bid > 0 and ask > 0 else last
        if market_price <= 0:
            continue

        iv = 0.0
        if spot > 0:
            iv = implied_volatility_from_price(
                market_price, spot, strike, T, 0.0435, q=div_yield_hint, option_type=option_type
            )

        records.append(
            {
                "contractSymbol": row.get("drillDownURL", "").rsplit("/", 1)[-1].upper()
                or f"NASDAQ-{expiration}-{option_type.upper()}-{int(strike)}",
                "strike": strike,
                "bid": bid,
                "ask": ask,
                "last": last,
                "market_price": market_price,
                "iv": iv,
                "volume": int(volume),
                "open_interest": int(open_interest),
                "spread_pct": ((ask - bid) / market_price * 100.0) if bid > 0 and ask > 0 else 0.0,
            }
        )

    return pd.DataFrame(records).sort_values("strike").reset_index(drop=True)


def _get_expirations_with_retry(symbol: str, attempts: int = 3):
    """
    Obtiene los vencimientos reintentando con un Ticker nuevo en cada intento.
    Un Ticker fresco renueva cookies/crumb de Yahoo, que es justo lo que falla
    cuando la app corre en Streamlit Cloud (IP compartida en Estados Unidos).
    """
    tk = yf.Ticker(symbol)
    for attempt in range(attempts):
        try:
            tk = yf.Ticker(symbol)
            expirations = list(tk.options or [])
            if expirations:
                return expirations, tk
        except Exception:
            pass
        if attempt < attempts - 1:
            time.sleep(0.6 * (attempt + 1))
    return [], tk


def _discover_expirations_from_option_chain(
    symbol: str, weeks: int = 12, max_found: int = 5, max_seconds: float = 20.0
):
    """
    Respaldo cuando `Ticker.options` devuelve vacío: prueba los próximos viernes
    directamente con `option_chain`, que usa otro endpoint de Yahoo y a menudo
    sigue respondiendo aunque el listado de vencimientos esté bloqueado.

    Se limita el número de intentos y el tiempo total para no bloquear la app
    cuando el proveedor está caído o limitando la IP.
    """
    tk = yf.Ticker(symbol)
    today = datetime.now(timezone.utc).date()
    candidates = []
    day = today
    while len(candidates) < weeks:
        if day.weekday() == 4:  # Viernes: vencimiento estándar de opciones EE.UU.
            candidates.append(day.isoformat())
        day += timedelta(days=1)

    found = []
    deadline = time.monotonic() + max_seconds
    for expiration in candidates:
        if time.monotonic() > deadline:
            break
        try:
            chain = tk.option_chain(expiration)
            if (chain.calls is not None and not chain.calls.empty) or (
                chain.puts is not None and not chain.puts.empty
            ):
                found.append(expiration)
        except Exception:
            continue
        if len(found) >= max_found:
            break
    return found


@st.cache_data(ttl=DATA_TTL, show_spinner=False)
def fetch_equity_spot_and_expirations(ticker_symbol: str, hist_period: str = "1y", hv_days: int = 252):
    """
    Obtiene el precio spot actual, volatilidad histórica anualizada sobre la
    ventana `hist_period` (252 sesiones hábiles por año), rendimiento por
    dividendos y fechas de vencimiento disponibles en Yahoo Finance.

    Los precios y los vencimientos se consultan por separado: en Streamlit Cloud
    el endpoint de precios suele funcionar aunque el de opciones esté limitado.
    """
    symbol = ticker_symbol.strip().upper()
    tk = yf.Ticker(symbol)

    # 1. Precio e histórico (endpoint /v8/chart, normalmente accesible)
    try:
        hist = tk.history(period=hist_period, auto_adjust=True)
    except Exception as exc:
        raise ConnectionError(
            _describe_provider_error(f"Yahoo Finance no devolvió precios para '{symbol}'", exc)
        ) from exc

    if hist is None or hist.empty:
        raise ValueError(f"No se encontraron datos de mercado en Yahoo Finance para '{symbol}'.")

    spot = float(hist["Close"].iloc[-1])
    log_rets = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    hv_annual = float(log_rets.std() * np.sqrt(252)) if len(log_rets) > 10 else 0.25
    hv_observations = int(len(log_rets))

    # 2. Dividendos / nombre (información complementaria, nunca bloquea la app)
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

    # 3. Vencimientos: Yahoo con sesión fresca -> viernes -> Nasdaq (real, sin key)
    expirations, _ = _get_expirations_with_retry(symbol)
    if not expirations:
        expirations = _discover_expirations_from_option_chain(symbol)
    if not expirations:
        try:
            expirations = _nasdaq_expirations(_nasdaq_chain_rows(symbol))
        except Exception:
            expirations = []

    if not expirations:
        raise ConnectionError(
            f"Ni Yahoo Finance ni Nasdaq devolvieron vencimientos para '{symbol}'. "
            "Streamlit Cloud corre en EE.UU. y Yahoo suele bloquear su IP compartida. "
            "Usa el modo contingencia con datos manuales."
        )

    return {
        "symbol": symbol,
        "name": company_name,
        "spot": spot,
        "hv": hv_annual,
        "hv_observations": hv_observations,
        "hv_days": hv_days,
        "hv_period": hist_period,
        "div_yield": div_yield,
        "expirations": expirations,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _fetch_option_chain_with_retry(symbol: str, expiration: str, attempts: int = 3):
    """Descarga la cadena reintentando con sesiones nuevas si Yahoo limita la IP."""
    last_exc = None
    for attempt in range(attempts):
        try:
            return yf.Ticker(symbol).option_chain(expiration)
        except Exception as exc:
            last_exc = exc
        if attempt < attempts - 1:
            time.sleep(0.6 * (attempt + 1))
    raise ConnectionError(
        _describe_provider_error(f"Yahoo Finance no devolvió la cadena de '{symbol}'", last_exc)
    )


@st.cache_data(ttl=DATA_TTL, show_spinner=False)
def fetch_equity_option_chain(
    ticker_symbol: str,
    expiration: str,
    option_type: str = "call",
    spot_hint: float = None,
    div_yield_hint: float = 0.0,
):
    """
    Descarga y limpia la cadena real para un vencimiento.
    Intenta Yahoo Finance y, si su IP está bloqueada, usa Nasdaq (API pública).
    """
    symbol = ticker_symbol.strip().upper()

    try:
        chain = _fetch_option_chain_with_retry(symbol, expiration)
        df_raw = chain.calls.copy() if option_type.lower() == "call" else chain.puts.copy()
        if df_raw is None or df_raw.empty:
            raise ValueError("Cadena vacía en Yahoo Finance.")
    except Exception:
        # Respaldo real desde Nasdaq (servidores en EE.UU., sin API key)
        df_nasdaq = _nasdaq_chain_dataframe(
            _nasdaq_chain_rows(symbol), expiration, option_type, spot_hint, div_yield_hint
        )
        if df_nasdaq.empty:
            raise ValueError("Cadena de opciones vacía para el vencimiento seleccionado.")
        exp_dt = datetime.strptime(expiration, "%Y-%m-%d").date()
        days_to_exp = max((exp_dt - datetime.now(timezone.utc).date()).days, 1)
        return df_nasdaq, days_to_exp, days_to_exp / 365.0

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

    if df_clean.empty:
        df_nasdaq = _nasdaq_chain_dataframe(
            _nasdaq_chain_rows(symbol), expiration, option_type, spot_hint, div_yield_hint
        )
        if df_nasdaq.empty:
            raise ValueError(
                "La cadena existe pero ningún strike tiene precio de mercado válido en este vencimiento."
            )
        return df_nasdaq, days_to_exp, T_years

    return df_clean, days_to_exp, T_years


def _crypto_hv_from_public_history(currency: str, days: int = 365) -> float:
    """
    Volatilidad histórica anualizada de cripto sobre `days` días naturales
    usando velas públicas de Kraken (accesible desde EE.UU., sin API key).
    Para ventanas mayores a 1 año usa velas semanales para cubrir todo el periodo.
    """
    curr = currency.strip().upper()
    pair = {"BTC": "XBTUSD", "ETH": "ETHUSD"}.get(curr, f"{curr}USD")
    interval = 1440 if days <= 365 else 10080
    periods_per_year = 365.0 if interval == 1440 else 52.0

    resp = requests.get(
        "https://api.kraken.com/0/public/OHLC",
        params={"pair": pair, "interval": interval},
        headers={"User-Agent": "QuantOptionsExecutiveSuite/2.0"},
        timeout=20,
    )
    resp.raise_for_status()
    result = resp.json().get("result") or {}
    rows = next(
        (v for k, v in result.items() if k != "last" and isinstance(v, list)),
        [],
    )
    if len(rows) < 12:
        raise ValueError(f"Kraken devolvió historial insuficiente para {curr}.")

    times = np.array([float(r[0]) for r in rows])
    closes = np.array([float(r[4]) for r in rows])
    cutoff = time.time() - days * 86400.0
    mask = times >= cutoff
    if int(mask.sum()) >= 12:
        closes = closes[mask]

    log_rets = np.diff(np.log(closes))
    return float(np.std(log_rets, ddof=1) * np.sqrt(periods_per_year))


def _fetch_crypto_deribit_direct(currency: str = "BTC", hv_days: int = 365):
    """
    Conecta en tiempo real con la API pública v2 de Deribit (sin API Key) para obtener:
      - Índice Spot USD en vivo (btc_usd / eth_usd)
      - Volatilidad histórica anualizada sobre `hv_days` (365 días, mercado 24/7)
      - Libro completo de opciones activas convertido a USD y moneda nativa

    Nota: Deribit prohíbe el acceso desde Estados Unidos; Streamlit Community Cloud
    aloja todas las apps en EE.UU., por lo que este feed suele caer en contingencia.
    """
    curr = currency.strip().upper()
    index_name = f"{curr.lower()}_usd"

    headers = {"User-Agent": "QuantOptionsExecutiveSuite/2.0"}

    # 1. Precio Spot Index
    try:
        r_idx = requests.get(
            f"{DERIBIT_BASE_URL}/get_index_price",
            params={"index_name": index_name},
            headers=headers,
            timeout=15,
        )
        r_idx.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            raise ConnectionError(
                "Deribit bloquea el acceso desde Estados Unidos y Streamlit Cloud corre en EE.UU. "
                "El feed de criptomonedas no está disponible en este despliegue."
            ) from exc
        raise ConnectionError(_describe_provider_error("Deribit (spot)", exc)) from exc
    except requests.exceptions.RequestException as exc:
        raise ConnectionError(_describe_provider_error("Deribit (spot)", exc)) from exc

    spot_usd = float(r_idx.json()["result"]["index_price"])

    # 2. Volatilidad Histórica sobre la ventana elegida
    hv_annual = None
    hv_source = "Kraken OHLC (histórico público)"
    try:
        hv_annual = _crypto_hv_from_public_history(curr, hv_days)
    except Exception:
        hv_annual = None
    if hv_annual is None:
        # Respaldo: serie HV de Deribit (ventana fija de la exchange)
        hv_annual = 0.55
        hv_source = "Deribit (HV de exchange)"
        try:
            r_hv = requests.get(
                f"{DERIBIT_BASE_URL}/get_historical_volatility",
                params={"currency": curr},
                headers=headers,
                timeout=10,
            )
            if r_hv.ok:
                hv_series = r_hv.json().get("result", [])
                if hv_series:
                    hv_annual = float(hv_series[-1][1]) / 100.0
        except Exception:
            pass

    # 3. Cadena completa de opciones cotizadas en Deribit
    try:
        r_book = requests.get(
            f"{DERIBIT_BASE_URL}/get_book_summary_by_currency",
            params={"currency": curr, "kind": "option"},
            headers=headers,
            timeout=15,
        )
        r_book.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            raise ConnectionError(
                "Deribit bloquea el acceso desde Estados Unidos y Streamlit Cloud corre en EE.UU. "
                "El feed de criptomonedas no está disponible en este despliegue."
            ) from exc
        raise ConnectionError(_describe_provider_error("Deribit (libro de opciones)", exc)) from exc
    except requests.exceptions.RequestException as exc:
        raise ConnectionError(_describe_provider_error("Deribit (libro de opciones)", exc)) from exc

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
        "hv_days": hv_days,
        "hv_source": hv_source,
        "div_yield": 0.0,
        "expirations": expirations,
        "chains_df": df_all,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _fetch_crypto_aggregated(currency: str, hv_days: int = 365):
    """
    Respaldo real cuando Deribit bloquea la IP del servidor (EE.UU.).
    MM Flow recolecta el libro público de Deribit desde sus propios servidores
    y lo expone sin API key, así que Streamlit Cloud sí puede consumirlo.
    """
    curr = currency.strip().upper()
    resp = requests.get(
        MMFLOW_CHAIN_URL,
        params={"underlying": curr},
        headers={"User-Agent": "QuantOptionsExecutiveSuite/2.0"},
        timeout=25,
    )
    resp.raise_for_status()
    items = resp.json().get("data") or []
    if not items:
        raise ValueError(f"El agregador no devolvió opciones de {curr}.")

    today = datetime.now(timezone.utc).date()
    spot_usd = 0.0
    iv_sample = []
    records = []

    for item in items:
        inst = str(item.get("instrument") or "")
        parts = inst.split("-")
        if len(parts) != 4:
            continue
        _, exp_raw, strike_raw, flag = parts
        try:
            exp_date = datetime.strptime(exp_raw, "%d%b%y").date()
            strike = float(strike_raw)
        except ValueError:
            continue

        days_left = (exp_date - today).days
        if days_left < 1:
            continue

        spot_usd = float(item.get("underlyingPrice") or 0.0) or spot_usd
        mark_coin = float(item.get("markPrice") or 0.0)
        mark_usd = mark_coin * spot_usd
        if mark_usd <= 0:
            continue

        mark_iv = float(item.get("markIv") or 0.0)
        if mark_iv > 0:
            iv_sample.append(mark_iv / 100.0)

        records.append(
            {
                "contractSymbol": inst,
                "expiration": exp_date.strftime("%Y-%m-%d"),
                "days_to_exp": days_left,
                "T_years": days_left / 365.0,
                "option_type": "call" if flag.upper() == "C" else "put",
                "strike": strike,
                "bid": mark_usd,
                "ask": mark_usd,
                "last": mark_usd,
                "market_price": mark_usd,
                "market_price_coin": mark_coin,
                "iv": mark_iv / 100.0 if mark_iv > 0 else 0.0,
                "volume": float(item.get("volume24h") or 0.0),
                "open_interest": float(item.get("oi") or 0.0),
                "spread_pct": 0.0,
            }
        )

    if not records or spot_usd <= 0:
        raise ValueError(f"No se encontraron contratos válidos de {curr} en el agregador.")

    try:
        hv_agg = _crypto_hv_from_public_history(curr, hv_days)
        hv_src = "Kraken OHLC (histórico público)"
    except Exception:
        hv_agg = float(np.median(iv_sample)) if iv_sample else 0.55
        hv_src = "IV mediana del libro (agregador)"

    return {
        "symbol": f"{curr}-USD",
        "currency": curr,
        "name": f"{'Bitcoin' if curr == 'BTC' else 'Ethereum'} Options (Deribit Live vía agregador)",
        "spot": spot_usd,
        "hv": hv_agg,
        "hv_days": hv_days,
        "hv_source": hv_src,
        "div_yield": 0.0,
        "expirations": sorted({row["expiration"] for row in records}),
        "chains_df": pd.DataFrame(records),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@st.cache_data(ttl=120, show_spinner=False)
def fetch_crypto_deribit_data(currency: str = "BTC", hv_days: int = 365):
    """Deribit directo; si la IP está bloqueada, usa el agregador público (datos reales)."""
    try:
        return _fetch_crypto_deribit_direct(currency, hv_days=hv_days)
    except Exception as direct_exc:
        try:
            return _fetch_crypto_aggregated(currency, hv_days=hv_days)
        except Exception as agg_exc:
            raise ConnectionError(
                "No se pudo obtener el libro de opciones cripto ni desde Deribit "
                f"({_describe_provider_error('Deribit', direct_exc)}) ni desde el agregador "
                f"({_describe_provider_error('Agregador', agg_exc)})."
            ) from agg_exc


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
