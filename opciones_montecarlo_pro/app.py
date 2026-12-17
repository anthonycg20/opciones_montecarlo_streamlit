import streamlit as st
import numpy as np
import pandas as pd

from src.styles import (
    inject_executive_css,
    render_header,
    render_kpi_card,
    render_valuation_semaphore_card,
)
from src.market_data import (
    fetch_equity_spot_and_expirations,
    fetch_equity_option_chain,
    fetch_crypto_deribit_data,
    get_fallback_snapshot,
)
from src.pricing_models import (
    black_scholes_price,
    black_scholes_greeks,
    run_monte_carlo_valuation,
    simulate_3d_paths,
    compute_sensitivity_matrix,
)
from src.charts import (
    build_3d_surface_plot,
    build_payoff_pnl_chart,
    build_sensitivity_heatmap,
    build_terminal_distribution_chart,
    build_convergence_chart,
)
from src.exporter import (
    generate_executive_excel_report,
    generate_scenarios_csv,
)

# Configuración general de la aplicación
st.set_page_config(
    page_title="Suite Institucional de Opciones | Live Market & Monte Carlo",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_executive_css()
render_header()

# ==========================================================
# BARRA LATERAL: CONEXIÓN A MERCADO EN VIVO Y PARÁMETROS
# ==========================================================
with st.sidebar:
    st.markdown("### 🏛️ Mesa de Derivados")
    market_segment = st.radio(
        "Clase de Activo (Live Feed):",
        options=["Acciones y ETFs (Yahoo Finance)", "Criptoactivos 24/7 (Deribit Live)"],
        index=0,
    )

    option_side = st.segmented_control(
        "Tipo de Contrato:",
        options=["CALL", "PUT"],
        default="CALL",
    )
    if not option_side:
        option_side = "CALL"
    opt_type_clean = option_side.lower()

    is_crypto = "Criptoactivos" in market_segment
    # Periodo de tiempo usado para calcular la volatilidad histórica del subyacente.
    VOL_PERIOD_OPTIONS = {
        "Acciones/ETFs": [
            ("1 mes", "1mo", 21),
            ("3 meses", "3mo", 63),
            ("6 meses", "6mo", 126),
            ("1 año", "1y", 252),
            ("2 años", "2y", 504),
            ("5 años", "5y", 1260),
        ],
        "Cripto": [
            ("1 mes", None, 30),
            ("3 meses", None, 90),
            ("6 meses", None, 180),
            ("1 año", None, 365),
            ("2 años", None, 730),
            ("5 años", None, 1825),
        ],
    }
    vol_period_table = VOL_PERIOD_OPTIONS["Cripto" if is_crypto else "Acciones/ETFs"]
    vol_period_labels = [row[0] for row in vol_period_table]
    vol_period_label = st.selectbox(
        "Periodo para la Volatilidad Histórica:",
        options=vol_period_labels,
        index=3,
        help=(
            "Ventana histórica usada para calcular la volatilidad realizada del activo. "
            "Ventanas cortas reaccionan más al mercado reciente; ventanas largas son más estables."
        ),
    )
    selected_vol_row = next(row for row in vol_period_table if row[0] == vol_period_label)
    hist_period = selected_vol_row[1]
    hv_days = selected_vol_row[2]

    st.divider()

    live_connected = True
    error_feed_msg = None
    # Acciones/ETFs: 252 sesiones hábiles. Cripto: 365 días (mercado 24/7).
    calendar_days = 365.0 if is_crypto else 252.0

    # ------------------------------------------------------
    # FLUJO A: ACCIONES Y ETFs EN VIVO (YAHOO FINANCE)
    # ------------------------------------------------------
    if not is_crypto:
        preset_tickers = ["SPY", "NVDA", "AAPL", "MSFT", "QQQ", "TSLA", "AMZN", "GLD", "Personalizado..."]
        selected_preset = st.selectbox("Activo Subyacente:", preset_tickers, index=1)
        if selected_preset == "Personalizado...":
            ticker_input = st.text_input("Escribe el Ticker (ej. META, AMD, IBIT):", value="META").upper().strip()
        else:
            ticker_input = selected_preset

        if st.button("🔄 Actualizar Cotización en Vivo", use_container_width=True):
            st.cache_data.clear()

        try:
            with st.spinner(f"Conectando con mercado de opciones ({ticker_input})..."):
                eq_meta = fetch_equity_spot_and_expirations(
                    ticker_input, hist_period=hist_period, hv_days=hv_days
                )
                selected_exp = st.selectbox(
                    "Fecha de Vencimiento Oficial:",
                    options=eq_meta["expirations"],
                    index=min(2, len(eq_meta["expirations"]) - 1),
                )
                df_chain, days_to_exp, T_live = fetch_equity_option_chain(
                    ticker_input,
                    selected_exp,
                    option_type=opt_type_clean,
                    spot_hint=eq_meta["spot"],
                    div_yield_hint=eq_meta["div_yield"],
                )

            S0 = eq_meta["spot"]
            hv_live = eq_meta["hv"]
            hv_period_note = vol_period_label
            div_yield = eq_meta["div_yield"]
            asset_title = f"{eq_meta['name']} ({eq_meta['symbol']})"
            feed_timestamp = eq_meta["timestamp"]
            feed_source = "Yahoo Finance Options Feed"

            # Selección inteligente del Strike más cercano al dinero (ATM) por defecto
            atm_idx = int((df_chain["strike"] - S0).abs().idxmin())
            strike_labels = [
                f"K = ${row.strike:,.2f}  |  Mkt: ${row.market_price:,.2f}  |  OI: {row.open_interest:,}"
                for _, row in df_chain.iterrows()
            ]
            chosen_idx = st.selectbox(
                "Contrato Real (Strike K):",
                options=range(len(df_chain)),
                format_func=lambda i: strike_labels[i],
                index=atm_idx,
            )
            selected_row = df_chain.iloc[chosen_idx]

            K = float(selected_row["strike"])
            market_price = float(selected_row["market_price"])
            bid_price = float(selected_row["bid"])
            ask_price = float(selected_row["ask"])
            iv_market = float(selected_row["iv"]) if selected_row["iv"] > 0.01 else hv_live
            contract_symbol = str(selected_row["contractSymbol"])
            open_interest = int(selected_row["open_interest"])
            volume_contract = int(selected_row["volume"])
            market_price_native = None

        except Exception as exc:
            live_connected = False
            error_feed_msg = str(exc)

    # ------------------------------------------------------
    # FLUJO B: CRIPTOMONEDAS EN VIVO (DERIBIT API v2)
    # ------------------------------------------------------
    else:
        crypto_curr = st.selectbox("Criptoactivo Subyacente:", options=["BTC", "ETH"], index=0)

        if st.button("🔄 Actualizar Libro Deribit en Vivo", use_container_width=True):
            st.cache_data.clear()

        try:
            with st.spinner(f"Consultando libro de órdenes en vivo de Deribit ({crypto_curr})..."):
                cr_data = fetch_crypto_deribit_data(crypto_curr, hv_days=hv_days)

            S0 = cr_data["spot"]
            hv_live = cr_data["hv"]
            hv_period_note = vol_period_label
            div_yield = 0.0
            asset_title = cr_data["name"]
            feed_timestamp = cr_data["timestamp"]
            feed_source = "Deribit Exchange Public API v2"

            selected_exp = st.selectbox(
                "Fecha de Vencimiento Oficial:",
                options=cr_data["expirations"],
                index=min(2, len(cr_data["expirations"]) - 1),
            )

            df_chain = (
                cr_data["chains_df"]
                .query("expiration == @selected_exp and option_type == @opt_type_clean")
                .sort_values("strike")
                .reset_index(drop=True)
            )
            if df_chain.empty:
                raise ValueError("No hay strikes activos para este vencimiento en Deribit.")

            days_to_exp = int(df_chain["days_to_exp"].iloc[0])
            T_live = float(df_chain["T_years"].iloc[0])

            atm_idx = int((df_chain["strike"] - S0).abs().idxmin())
            strike_labels = [
                f"K = ${row.strike:,.0f}  |  Mkt: ${row.market_price:,.2f} ({row.market_price_coin:.4f} {crypto_curr})"
                for _, row in df_chain.iterrows()
            ]
            chosen_idx = st.selectbox(
                "Contrato Real (Strike K):",
                options=range(len(df_chain)),
                format_func=lambda i: strike_labels[i],
                index=atm_idx,
            )
            selected_row = df_chain.iloc[chosen_idx]

            K = float(selected_row["strike"])
            market_price = float(selected_row["market_price"])
            market_price_native = float(selected_row["market_price_coin"])
            bid_price = float(selected_row["bid"])
            ask_price = float(selected_row["ask"])
            iv_market = float(selected_row["iv"]) if selected_row["iv"] > 0.01 else hv_live
            contract_symbol = str(selected_row["contractSymbol"])
            open_interest = float(selected_row["open_interest"])
            volume_contract = float(selected_row["volume"])

        except Exception as exc:
            live_connected = False
            error_feed_msg = str(exc)

    # Modo Contingencia si el proveedor de datos no responde desde este entorno
    if not live_connected:
        if is_crypto:
            cause_hint = (
                "Deribit y el agregador de respaldo no respondieron desde esta IP "
                "(Deribit restringe EE.UU., donde corre Streamlit Cloud)."
            )
        else:
            cause_hint = (
                "Ni Yahoo Finance ni Nasdaq devolvieron la cadena de opciones desde esta IP. "
                "Yahoo bloquea las IPs compartidas de Streamlit Cloud; revisa el detalle técnico."
            )
        st.warning(
            f"**Modo demostración activado.** {cause_hint} "
            "Ajusta los valores manualmente o actualiza la cotización tras cambiar las dependencias."
        )
        with st.expander("Detalle técnico del error", expanded=False):
            st.code(error_feed_msg or "Sin mensaje del proveedor", language="text")
        snap = get_fallback_snapshot("crypto" if is_crypto else "equity")
        asset_title = snap["symbol"]
        S0 = st.number_input("Precio Spot S₀ ($)", min_value=1.0, value=float(snap["spot"]))
        K = st.number_input("Precio Strike K ($)", min_value=1.0, value=float(snap["spot"]))
        days_to_exp = st.slider("Días al vencimiento", 5, 365, int(snap["days_to_exp"]))
        T_live = days_to_exp / 365.0
        hv_live = snap["hv"]
        hv_period_note = "Snapshot demo"
        iv_market = snap["hv"]
        div_yield = 0.0
        selected_exp = "Snapshot-Demo"
        contract_symbol = f"DEMO-{option_side}-{int(K)}"
        bs_fallback = float(black_scholes_price(S0, K, T_live, 0.045, hv_live, option_type=opt_type_clean))
        market_price = st.number_input("Precio de Mercado Observado ($)", min_value=0.01, value=round(bs_fallback * 1.04, 2))
        bid_price, ask_price = market_price * 0.98, market_price * 1.02
        open_interest, volume_contract = 1250, 340
        feed_timestamp = "Modo Local"
        feed_source = "Contingencia Offline"
        market_price_native = None
        df_chain = pd.DataFrame()

    st.divider()
    st.markdown("### ⚙️ Calibración del Modelo")

    vol_source = st.radio(
        "Fuente de Volatilidad (σ) para Precio Justo:",
        options=[
            f"Histórica Realizada ({hv_live * 100:.2f}% · {hv_period_note})",
            f"Implícita del Contrato ({iv_market * 100:.2f}%)",
            "Personalizada (Escenario de Estrés)",
        ],
        index=0,
        help="La volatilidad histórica realizada se calcula sobre el periodo seleccionado en la barra lateral. Permite detectar si la prima actual del mercado está cara (sobrevaluada) o barata (subvaluada) respecto al comportamiento estadístico real del activo.",
    )

    if "Histórica" in vol_source:
        sigma = hv_live
    elif "Implícita" in vol_source:
        sigma = iv_market
    else:
        sigma = st.slider("Volatilidad Personalizada σ (%)", 5.0, 200.0, float(round(hv_live * 100, 1)), 0.5) / 100.0

    r_pct = st.slider("Tasa Libre de Riesgo Anual r (%)", 0.0, 15.0, 4.35, 0.05)
    r = r_pct / 100.0

    st.divider()
    st.markdown("### 🎲 Motor Monte Carlo")
    M = st.select_slider(
        "Escenarios Simulados (M):",
        options=[5_000, 10_000, 25_000, 50_000, 100_000, 250_000],
        value=50_000,
    )
    antithetic_flag = st.toggle("Reducción de Varianza (Variables Antitéticas)", value=True)
    n_paths_3d = st.slider("Trayectorias visibles en 3D", 30, 180, 85, 5)
    seed = st.number_input("Semilla Aleatoria", min_value=1, value=42, step=1)

# ==========================================================
# CÁLCULOS CUANTITATIVOS CENTRALES
# ==========================================================
call_bs = float(black_scholes_price(S0, K, T_live, r, sigma, q=div_yield, option_type="call"))
put_bs = float(black_scholes_price(S0, K, T_live, r, sigma, q=div_yield, option_type="put"))
active_bs = call_bs if opt_type_clean == "call" else put_bs

mc_res = run_monte_carlo_valuation(
    S0=S0,
    K=K,
    T=T_live,
    r=r,
    sigma=sigma,
    q=div_yield,
    M=M,
    seed=seed,
    antithetic=antithetic_flag,
)

active_mc = mc_res["call_mc"] if opt_type_clean == "call" else mc_res["put_mc"]
active_se = mc_res["se_call"] if opt_type_clean == "call" else mc_res["se_put"]
active_prob_itm = mc_res["prob_itm_call"] if opt_type_clean == "call" else mc_res["prob_itm_put"]

t_grid, S_paths = simulate_3d_paths(
    S0=S0, r=r, sigma=sigma, T=T_live, q=div_yield, n_paths=n_paths_3d, n_steps=95, seed=seed
)

spot_grid, vol_grid, price_matrix, edge_matrix = compute_sensitivity_matrix(
    S0=S0, K=K, T=T_live, r=r, sigma=sigma, q=div_yield, option_type=opt_type_clean, market_price=market_price
)

# ==========================================================
# CINTA INFORMATIVA DE MERCADO EN VIVO
# ==========================================================
native_info = (
    f" ({market_price_native:.4f} {crypto_curr})"
    if is_crypto and market_price_native is not None
    else ""
)

st.markdown(
    f"""
    <div class="market-ribbon">
        <div class="ribbon-item"><span class="lbl">Subyacente</span><span class="val">{asset_title}</span></div>
        <div class="ribbon-item"><span class="lbl">Contrato Seleccionado</span><span class="val">{contract_symbol}</span></div>
        <div class="ribbon-item"><span class="lbl">Spot en Vivo (S₀)</span><span class="val">${S0:,.2f}</span></div>
        <div class="ribbon-item"><span class="lbl">Strike (K) / Días</span><span class="val">${K:,.2f} ({days_to_exp}d)</span></div>
        <div class="ribbon-item"><span class="lbl">IV Mercado vs. HV Real ({hv_period_note})</span><span class="val">{iv_market*100:.2f}% / {hv_live*100:.2f}%</span></div>
        <div class="ribbon-item"><span class="lbl">Interés Abierto / Vol</span><span class="val">{open_interest:,} / {volume_contract:,}</span></div>
        <div class="ribbon-item"><span class="lbl">Fuente de Datos</span><span class="val">{feed_source} ({feed_timestamp})</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# TARJETA DESTACADA: SEMÁFORO DE VALUACIÓN (SUBVALUADA / SOBREVALUADA)
# ==========================================================
render_valuation_semaphore_card(
    contract_label=f"{contract_symbol} ({option_side})",
    market_price=market_price,
    fair_price_mc=active_mc,
    fair_price_bs=active_bs,
    tolerance_pct=1.5,
)

# ==========================================================
# TARJETAS KPI EJECUTIVAS (COMPARATIVA MERCADO VS MODELOS)
# ==========================================================
k1, k2, k3, k4 = st.columns(4)

with k1:
    bid_ask_sub = (
        f"Bid: ${bid_price:,.2f}  •  Ask: ${ask_price:,.2f}{native_info}"
        if bid_price > 0 or ask_price > 0
        else f"Cotización Mark oficial{native_info}"
    )
    render_kpi_card(
        f"Precio de Mercado ({option_side})",
        f"${market_price:,.2f}",
        bid_ask_sub,
        gold=True,
    )

with k2:
    render_kpi_card(
        f"Precio Justo Monte Carlo (M={M:,})",
        f"${active_mc:,.2f}",
        f"IC 95%: ±${1.96 * active_se:,.4f}  •  σ usada: {sigma*100:.2f}%",
    )

with k3:
    render_kpi_card(
        f"Precio Justo Black-Scholes ({option_side})",
        f"${active_bs:,.2f}",
        f"Par Opuesto ({'PUT' if opt_type_clean == 'call' else 'CALL'} BS): ${put_bs if opt_type_clean == 'call' else call_bs:,.2f}",
    )

with k4:
    be_preview = K + market_price if opt_type_clean == "call" else max(0.0, K - market_price)
    render_kpi_card(
        "Break-Even & Probabilidad ITM",
        f"${be_preview:,.2f}",
        f"Probabilidad ITM al vencimiento: {active_prob_itm:.2f}%",
    )

st.write("")

# ==========================================================
# PESTAÑAS DE ANÁLISIS PROFUNDO
# ==========================================================
tab_3d, tab_pnl, tab_heatmap, tab_mc_steps, tab_greeks = st.tabs(
    [
        "🌐 Superficie 3D & Trayectorias MC",
        "📈 Diagrama Payoff & P&L Neto",
        "🟦 Mapa de Calor (Sensibilidad)",
        "🧮 Metodología 3 Pasos & Convergencia",
        "📐 Griegas, Cadena Real & Exportación",
    ]
)

# --- PESTAÑA 1: SUPERFICIE 3D INTERACTIVA ---
with tab_3d:
    c_top1, c_top2 = st.columns([3, 1])
    with c_top1:
        st.markdown(
            f"**Dinámica Estocástica 3D:** Las trayectorias parten hoy en **$S_0 = \\${S0:,.2f}$** con **{T_live:.3f} años** restantes "
            f"y evolucionan sobre la superficie teórica de valoración hasta converger en la función de pago al vencimiento ($T - t = 0$)."
        )
    with c_top2:
        palette_3d = st.selectbox(
            "Paleta de Superficie 3D:",
            options=["Corporativo", "Viridis (Clásico Académico)"],
            index=0,
        )

    fig_3d = build_3d_surface_plot(
        S0=S0,
        K=K,
        T=T_live,
        r=r,
        sigma=sigma,
        q=div_yield,
        t_grid=t_grid,
        S_paths=S_paths,
        option_type=opt_type_clean,
        market_price=market_price,
        colorscale_mode="Corporativo" if "Corporativo" in palette_3d else "Viridis",
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# --- PESTAÑA 2: DIAGRAMA DE PAYOFF Y P&L AL VENCIMIENTO ---
with tab_pnl:
    col_p_ctrl, col_p_info = st.columns([1.3, 2.7])
    with col_p_ctrl:
        premium_basis = st.radio(
            "Prima pagada para cálculo de P&L:",
            options=[
                f"Prima de Mercado en Vivo (${market_price:,.2f})",
                f"Precio Justo Monte Carlo (${active_mc:,.2f})",
            ],
            index=0,
        )
    prem_used = market_price if "Mercado" in premium_basis else active_mc
    fig_pnl, breakeven_val = build_payoff_pnl_chart(S0, K, prem_used, option_type=opt_type_clean)

    with col_p_info:
        dist_be_pct = ((breakeven_val - S0) / S0) * 100.0
        st.info(
            f"**Punto de Equilibrio (Break-Even):** **${breakeven_val:,.2f}** ({dist_be_pct:+.2f}% desde el Spot actual). "
            f"La pérdida máxima está estrictamente acotada a la prima desembolsada (**-${prem_used:,.2f}** por unidad)."
        )

    st.plotly_chart(fig_pnl, use_container_width=True)

# --- PESTAÑA 3: MAPA DE CALOR INTERACTIVO ---
with tab_heatmap:
    hm_mode_label = st.radio(
        "Métrica de la Matriz de Sensibilidad:",
        options=[
            "Precio Justo Teórico de la Opción ($)",
            "Diferencial de Valor: Precio Justo Modelo menos Prima Actual de Mercado ($)",
        ],
        horizontal=True,
    )
    is_edge_hm = "Diferencial" in hm_mode_label
    fig_hm = build_sensitivity_heatmap(
        spot_grid,
        vol_grid,
        edge_matrix if is_edge_hm else price_matrix,
        mode="edge" if is_edge_hm else "price",
        option_type=opt_type_clean,
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# --- PESTAÑA 4: LOS 3 PASOS DE MONTE CARLO Y CONVERGENCIA ---
with tab_mc_steps:
    st.markdown("#### Metodología Estándar de Valoración por Simulación Estocástica")
    s1, s2, s3 = st.columns(3)

    with s1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("##### 1️⃣ Simular Escenarios ($M$)")
        st.latex(r"S_T^{(i)} = S_0 \exp\left(\left(r - q - \frac{1}{2}\sigma^2\right)T + \sigma\sqrt{T}\,Z^{(i)}\right)")
        st.caption(
            f"Media terminal simulada: **${np.mean(mc_res['ST']):,.2f}**  |  "
            f"Esperanza neutral teórica: **${S0 * np.exp((r - div_yield) * T_live):,.2f}**"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with s2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("##### 2️⃣ Evaluar Cada Pago (*Payoff*)")
        if opt_type_clean == "call":
            st.latex(r"\text{Payoff}_T^{(i)} = \max\left(S_T^{(i)} - K,\; 0\right)")
        else:
            st.latex(r"\text{Payoff}_T^{(i)} = \max\left(K - S_T^{(i)},\; 0\right)")
        st.caption(
            f"Escenarios In-The-Money: **{active_prob_itm:.2f}%**  |  "
            f"Call MC: **${mc_res['call_mc']:,.2f}** • Put MC: **${mc_res['put_mc']:,.2f}**"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with s3:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("##### 3️⃣ Promediar y Descontar")
        if opt_type_clean == "call":
            st.latex(r"\widehat{C}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^{M}\left(S_T^{(i)} - K\right)^+")
        else:
            st.latex(r"\widehat{P}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^{M}\left(K - S_T^{(i)}\right)^+")
        st.caption(
            f"Factor de descuento $e^{{-rT}}$: **{np.exp(-r * T_live):.5f}**  |  "
            f"Precio Justo estimado: **${active_mc:,.4f}**"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    ch_l, ch_r = st.columns(2)
    with ch_l:
        fig_dist = build_terminal_distribution_chart(mc_res["ST"], K, be_preview, option_type=opt_type_clean)
        st.plotly_chart(fig_dist, use_container_width=True)
    with ch_r:
        active_disc_vec = mc_res["disc_call"] if opt_type_clean == "call" else mc_res["disc_put"]
        fig_conv = build_convergence_chart(active_disc_vec, active_bs, market_price, option_type=opt_type_clean)
        st.plotly_chart(fig_conv, use_container_width=True)

# --- PESTAÑA 5: GRIEGAS, CADENA REAL Y EXPORTACIÓN ---
with tab_greeks:
    col_g, col_exp = st.columns([1.65, 1.35])

    df_greeks = black_scholes_greeks(S0, K, T_live, r, sigma, q=div_yield, calendar_days=calendar_days)

    with col_g:
        st.markdown("#### Sensibilidades Institucionales (Griegas Analíticas)")
        st.dataframe(
            df_greeks.style.format({"Call": "{:,.6f}", "Put": "{:,.6f}"}),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Verificación de Paridad Put-Call")
        st.latex(r"C_0 - P_0 = S_0 e^{-qT} - K e^{-rT}")
        rhs_parity = S0 * np.exp(-div_yield * T_live) - K * np.exp(-r * T_live)
        st.caption(
            f"Diferencial Teórico ($S_0 e^{{-qT}} - K e^{{-rT}}$): **${rhs_parity:,.4f}**  •  "
            f"Black-Scholes ($C_0 - P_0$): **${call_bs - put_bs:,.4f}**  •  "
            f"Monte Carlo ($\\widehat{{C}}_0 - \\widehat{{P}}_0$): **${mc_res['call_mc'] - mc_res['put_mc']:,.4f}**"
        )

    with col_exp:
        st.markdown("#### 📥 Centro de Exportación Ejecutiva")
        st.write(
            "Descarga el reporte financiero estructurado en **Excel (.xlsx)** (incluye Resumen Ejecutivo, "
            "Diagnóstico del Semáforo, Griegas, Matriz de Sensibilidad y Escenarios) o la base pura en **CSV**."
        )

        diff_pct_meta = ((market_price - active_mc) / max(active_mc, 1e-8)) * 100.0
        if diff_pct_meta < -1.5:
            status_str = "OPCIÓN SUBVALUADA"
        elif diff_pct_meta > 1.5:
            status_str = "OPCIÓN SOBREVALUADA"
        else:
            status_str = "EN PRECIO JUSTO"

        report_meta = {
            "symbol": asset_title,
            "contract_label": contract_symbol,
            "option_type": opt_type_clean,
            "S0": S0,
            "K": K,
            "expiration": selected_exp,
            "days_to_exp": days_to_exp,
            "sigma": sigma,
            "r": r,
            "M": M,
            "market_price": market_price,
            "bs_price": active_bs,
            "mc_price": active_mc,
            "mc_se": active_se,
            "valuation_status": status_str,
            "breakeven": be_preview,
            "prob_itm": active_prob_itm,
        }

        xlsx_bytes = generate_executive_excel_report(
            meta=report_meta,
            mc_res=mc_res,
            df_greeks=df_greeks,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            price_matrix=price_matrix,
        )

        csv_bytes = generate_scenarios_csv(
            mc_res=mc_res, K=K, market_price=market_price, option_type=opt_type_clean
        )

        st.download_button(
            label="📊 Descargar Reporte Institucional (.XLSX)",
            data=xlsx_bytes,
            file_name=f"Reporte_Valoracion_{contract_symbol}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

        st.download_button(
            label="📄 Descargar Escenarios Simulados (.CSV)",
            data=csv_bytes,
            file_name=f"Escenarios_MC_{contract_symbol}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if not df_chain.empty:
        st.divider()
        st.markdown(f"#### Cadena de Opciones en Vivo ({asset_title} • Vencimiento {selected_exp})")
        df_view = df_chain.copy()
        df_view["precio_justo_bs"] = black_scholes_price(
            S0, df_view["strike"].values, T_live, r, sigma, q=div_yield, option_type=opt_type_clean
        )
        df_view["desviacion_pct"] = (
            (df_view["market_price"] - df_view["precio_justo_bs"])
            / np.maximum(df_view["precio_justo_bs"], 1e-6)
        ) * 100.0
        df_view["estado_valuacion"] = np.where(
            df_view["desviacion_pct"] < -1.5,
            "🟢 Subvaluada",
            np.where(df_view["desviacion_pct"] > 1.5, "🔴 Sobrevaluada", "🟡 Precio Justo"),
        )

        cols_display = {
            "contractSymbol": "Contrato",
            "strike": "Strike ($)",
            "bid": "Bid ($)",
            "ask": "Ask ($)",
            "market_price": "Mercado Mid ($)",
            "precio_justo_bs": "Precio Justo Modelo ($)",
            "desviacion_pct": "Desviación (%)",
            "iv": "IV Mercado",
            "open_interest": "Open Interest",
            "estado_valuacion": "Semáforo",
        }
        df_table = df_view[list(cols_display.keys())].rename(columns=cols_display)
        st.dataframe(
            df_table.style.format(
                {
                    "Strike ($)": "${:,.2f}",
                    "Bid ($)": "${:,.2f}",
                    "Ask ($)": "${:,.2f}",
                    "Mercado Mid ($)": "${:,.2f}",
                    "Precio Justo Modelo ($)": "${:,.2f}",
                    "Desviación (%)": "{:+.2f}%",
                    "IV Mercado": "{:.2%}",
                    "Open Interest": "{:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
