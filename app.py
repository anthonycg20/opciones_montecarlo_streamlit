import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import norm
import plotly.graph_objects as go

# Configuración general de la página
st.set_page_config(
    page_title="Valoración de Opciones | Black-Scholes & Monte Carlo",
    page_icon="📈",
    layout="wide",
)

# ==========================================
# FUNCIONES MATEMÁTICAS Y DE SIMULACIÓN
# ==========================================

def black_scholes_price(S, K, tau, r, sigma, option_type="call"):
    """
    Calcula el precio exacto de Black-Scholes de forma vectorizada (soporta escalares y mallas 2D).
    tau = T - t representa el tiempo restante hasta el vencimiento.
    """
    S_arr = np.asarray(S, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)

    S_safe = np.maximum(S_arr, 1e-12)
    tau_safe = np.maximum(tau_arr, 1e-12)

    d1 = (np.log(S_safe / K) + (r + 0.5 * sigma**2) * tau_safe) / (sigma * np.sqrt(tau_safe))
    d2 = d1 - sigma * np.sqrt(tau_safe)

    if option_type.lower() == "call":
        payoff_at_expiry = np.maximum(S_arr - K, 0.0)
        bs_val = S_safe * norm.cdf(d1) - K * np.exp(-r * tau_safe) * norm.cdf(d2)
        boundary_zero_s = 0.0
    else:
        payoff_at_expiry = np.maximum(K - S_arr, 0.0)
        bs_val = K * np.exp(-r * tau_safe) * norm.cdf(-d2) - S_safe * norm.cdf(-d1)
        boundary_zero_s = K * np.exp(-r * np.maximum(tau_arr, 0.0))

    res = np.where(tau_arr <= 1e-10, payoff_at_expiry, bs_val)
    res = np.where(S_arr <= 1e-10, boundary_zero_s, res)
    return res


def black_scholes_greeks(S0, K, T, r, sigma):
    """Calcula las Griegas principales para Call y Put en t = 0."""
    if T <= 1e-10:
        return pd.DataFrame()

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    pdf_d1 = norm.pdf(d1)
    disc = np.exp(-r * T)

    greeks = {
        "Griega": [
            "Delta (Δ)",
            "Gamma (Γ)",
            "Vega (ν) [por 1%]",
            "Theta (Θ) [diario]",
            "Rho (ρ) [por 1%]",
        ],
        "Call": [
            norm.cdf(d1),
            pdf_d1 / (S0 * sigma * sqrt_T),
            (S0 * pdf_d1 * sqrt_T) / 100.0,
            (-(S0 * pdf_d1 * sigma) / (2 * sqrt_T) - r * K * disc * norm.cdf(d2)) / 365.0,
            (K * T * disc * norm.cdf(d2)) / 100.0,
        ],
        "Put": [
            norm.cdf(d1) - 1.0,
            pdf_d1 / (S0 * sigma * sqrt_T),
            (S0 * pdf_d1 * sqrt_T) / 100.0,
            (-(S0 * pdf_d1 * sigma) / (2 * sqrt_T) + r * K * disc * norm.cdf(-d2)) / 365.0,
            (-K * T * disc * norm.cdf(-d2)) / 100.0,
        ],
    }
    return pd.DataFrame(greeks)


@st.cache_data
def run_monte_carlo_terminal(S0, K, T, r, sigma, M, seed):
    """
    Ejecuta los 3 pasos de la Simulación de Monte Carlo para M escenarios finales:
    1) Proyectar S_T^(i) bajo medida neutral al riesgo
    2) Evaluar pagos (Payoffs) para Call y Put
    3) Promediar y descontar con e^(-rT)
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(M)

    # Paso 1: Simular precios finales S_T^(i)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    # Paso 2: Evaluar cada pago en cada escenario
    payoffs_call = np.maximum(ST - K, 0.0)
    payoffs_put = np.maximum(K - ST, 0.0)

    # Paso 3: Promediar y descontar a valor presente
    discount_factor = np.exp(-r * T)
    disc_call = discount_factor * payoffs_call
    disc_put = discount_factor * payoffs_put

    call_mc = float(np.mean(disc_call))
    put_mc = float(np.mean(disc_put))

    # Error estándar (95% IC = +- 1.96 * SE)
    se_call = float(np.std(disc_call, ddof=1) / np.sqrt(M))
    se_put = float(np.std(disc_put, ddof=1) / np.sqrt(M))

    return {
        "Z": Z,
        "ST": ST,
        "payoffs_call": payoffs_call,
        "payoffs_put": payoffs_put,
        "disc_call": disc_call,
        "disc_put": disc_put,
        "call_mc": call_mc,
        "put_mc": put_mc,
        "se_call": se_call,
        "se_put": se_put,
    }


@st.cache_data
def simulate_3d_trajectories(S0, r, sigma, T, n_paths_plot, n_steps, seed):
    """Genera trayectorias completas S_t para visualizar en 3D."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)

    Z = rng.standard_normal((n_paths_plot, n_steps))
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.hstack([np.zeros((n_paths_plot, 1)), np.cumsum(increments, axis=1)])
    S_paths = S0 * np.exp(log_paths)

    return t_grid, S_paths


def build_3d_surface_plot(S0, K, T, r, sigma, t_grid, S_paths, option_type="call"):
    """
    Construye el gráfico 3D combinando:
    - Superficie teórica Black-Scholes V(t, S_t)
    - Trayectorias simuladas de Monte Carlo desplazándose sobre la superficie
    - Línea roja de referencia en S_t = S0
    """
    s_max = max(2.0 * S0, 1.8 * K)
    s_mesh = np.linspace(0.0, s_max, 65)
    tau_mesh = np.linspace(0.0, T, 65)  # Tiempo restante (T - t): de T (inicio) a 0 (vencimiento)
    S_grid, TAU_grid = np.meshgrid(s_mesh, tau_mesh)

    V_surface = black_scholes_price(S_grid, K, TAU_grid, r, sigma, option_type=option_type)

    # Evaluar la altura Z de cada trayectoria simulada sobre la superficie
    tau_paths = T - t_grid  # En t=0 -> tau=T; en t=T -> tau=0 (vencimiento)
    TAU_paths_2d = np.broadcast_to(tau_paths, S_paths.shape)
    V_paths = black_scholes_price(S_paths, K, TAU_paths_2d, r, sigma, option_type=option_type)

    # Concatenar trayectorias separadas por NaN para renderizado rápido en un solo trace WebGL
    nan_col = np.full((S_paths.shape[0], 1), np.nan)
    x_lines = np.hstack([S_paths, nan_col]).ravel()
    y_lines = np.hstack([TAU_paths_2d, nan_col]).ravel()
    z_lines = np.hstack([V_paths, nan_col]).ravel()

    # Línea roja de referencia S_t = S0 a lo largo del tiempo
    s_ref = np.full_like(tau_mesh, S0)
    v_ref = black_scholes_price(s_ref, K, tau_mesh, r, sigma, option_type=option_type)
    v0 = float(black_scholes_price(S0, K, T, r, sigma, option_type=option_type))

    label_z = "Call C_t" if option_type.lower() == "call" else "Put P_t"

    fig = go.Figure()

    # 1. Superficie coloreada
    fig.add_trace(
        go.Surface(
            x=S_grid,
            y=TAU_grid,
            z=V_surface,
            colorscale="Viridis",
            opacity=0.82,
            name=f"Superficie {option_type.capitalize()}",
            showscale=True,
            colorbar=dict(title=label_z, len=0.65),
            contours=dict(
                x=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
                y=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
            ),
        )
    )

    # 2. Trayectorias de Monte Carlo en negro sobre la superficie
    fig.add_trace(
        go.Scatter3d(
            x=x_lines,
            y=y_lines,
            z=z_lines,
            mode="lines",
            line=dict(color="rgba(15, 15, 15, 0.55)", width=2),
            name="Trayectorias MC",
        )
    )

    # 3. Línea roja en S_0 y punto inicial (t=0 -> tau=T)
    fig.add_trace(
        go.Scatter3d(
            x=s_ref,
            y=tau_mesh,
            z=v_ref,
            mode="lines",
            line=dict(color="#e63946", width=5),
            name=f"Referencia S₀ = {S0:.1f}",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[S0],
            y=[T],
            z=[v0],
            mode="markers",
            marker=dict(size=6, color="#e63946", symbol="circle"),
            name=f"Precio Justo Inicial ({v0:.2f})",
        )
    )

    # Ángulo de cámara alineado con la vista clásica de valoración 3D
    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, b=0, t=35),
        legend=dict(orientation="h", yanchor="bottom", y=0.98, xanchor="left", x=0.02),
        scene=dict(
            xaxis=dict(title="Stock S_t", range=[0, s_max], backgroundcolor="rgba(245,245,245,0.5)"),
            yaxis=dict(title="Tiempo restante (T - t)", range=[0, T], backgroundcolor="rgba(245,245,245,0.5)"),
            zaxis=dict(title=label_z, backgroundcolor="rgba(245,245,245,0.5)"),
            camera=dict(eye=dict(x=-1.45, y=-1.65, z=0.85)),
            aspectmode="manual",
            aspectratio=dict(x=1.2, y=1.1, z=0.85),
        ),
    )
    return fig


# ==========================================
# BARRA LATERAL (PARÁMETROS DE ENTRADA)
# ==========================================

with st.sidebar:
    st.header("⚙️ Parámetros del Contrato")
    S0 = st.number_input("Precio actual del activo (S₀)", min_value=1.0, value=100.0, step=1.0)
    K = st.number_input("Precio de ejercicio / Strike (K)", min_value=1.0, value=100.0, step=1.0)
    T = st.slider("Tiempo al vencimiento T (años)", min_value=0.1, max_value=10.0, value=10.0, step=0.1)
    r_pct = st.slider("Tasa libre de riesgo anual r (%)", min_value=0.0, max_value=20.0, value=5.0, step=0.25)
    sigma_pct = st.slider("Volatilidad anual σ (%)", min_value=1.0, max_value=100.0, value=25.0, step=1.0)

    r = r_pct / 100.0
    sigma = sigma_pct / 100.0

    st.divider()
    st.header("🎲 Configuración Monte Carlo")
    M = st.select_slider(
        "Escenarios simulados (M)",
        options=[1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000],
        value=50_000,
    )
    n_paths_plot = st.slider("Trayectorias visibles en gráfico 3D", min_value=20, max_value=200, value=90, step=10)
    n_steps = st.slider("Pasos temporales por trayectoria", min_value=30, max_value=200, value=100, step=10)
    seed = st.number_input("Semilla aleatoria (reproducibilidad)", min_value=0, value=42, step=1)

# ==========================================
# EJECUCIÓN DE CÁLCULOS
# ==========================================

call_bs = float(black_scholes_price(S0, K, T, r, sigma, "call"))
put_bs = float(black_scholes_price(S0, K, T, r, sigma, "put"))

mc_res = run_monte_carlo_terminal(S0, K, T, r, sigma, M, seed)
t_grid, S_paths = simulate_3d_trajectories(S0, r, sigma, T, n_paths_plot, n_steps, seed)

# ==========================================
# INTERFAZ PRINCIPAL
# ==========================================

st.title("📈 Valoración de Opciones Financieras: Precio Justo y Monte Carlo")
st.caption(
    "Cálculo de opciones Europeas Call y Put mediante el modelo analítico de Black-Scholes-Merton "
    "y Simulación Estocástica de Monte Carlo neutral al riesgo."
)

# Métricas principales comparando Precio Justo (BS vs Monte Carlo)
col1, col2, col3, col4 = st.columns(4)

diff_call = mc_res["call_mc"] - call_bs
diff_put = mc_res["put_mc"] - put_bs

col1.metric("Precio Justo CALL (Black-Scholes)", f"${call_bs:,.4f}")
col2.metric(
    f"CALL Monte Carlo (M={M:,})",
    f"${mc_res['call_mc']:,.4f}",
    delta=f"{diff_call:+.4f} vs BS (±{1.96 * mc_res['se_call']:.4f})",
    delta_color="off",
)
col3.metric("Precio Justo PUT (Black-Scholes)", f"${put_bs:,.4f}")
col4.metric(
    f"PUT Monte Carlo (M={M:,})",
    f"${mc_res['put_mc']:,.4f}",
    delta=f"{diff_put:+.4f} vs BS (±{1.96 * mc_res['se_put']:.4f})",
    delta_color="off",
)

st.divider()

# Pestañas de análisis
tab_3d, tab_pasos, tab_convergencia, tab_griegas = st.tabs(
    [
        "🌐 Superficie 3D + Trayectorias MC",
        "🧮 Los 3 Pasos de Monte Carlo",
        "📊 Distribución y Convergencia",
        "📐 Griegas y Paridad Put-Call",
    ]
)

# --- PESTAÑA 1: GRÁFICO 3D ---
with tab_3d:
    col_ctrl, col_info = st.columns([1, 3])
    with col_ctrl:
        opt_view = st.radio(
            "Superficie a visualizar:",
            options=["Call", "Put"],
            horizontal=True,
        )
    with col_info:
        st.info(
            f"**Cómo leer este gráfico 3D:** Todas las trayectorias parten hoy en **Tiempo restante = {T:.1f}** "
            f"con precio **$S_0 = {S0:.1f}$** y valor justo **${call_bs if opt_view == 'Call' else put_bs:.2f}$** (punto rojo). "
            f"Al avanzar hacia el vencimiento (**Tiempo restante = 0**), cada escenario aterriza sobre el pago final de la opción."
        )

    fig_3d = build_3d_surface_plot(
        S0, K, T, r, sigma, t_grid, S_paths, option_type=opt_view.lower()
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# --- PESTAÑA 2: EXPLICACIÓN PASO A PASO ---
with tab_pasos:
    st.subheader("¿Cómo lo calcula la industria? Aplicación paso a paso")

    c_step1, c_step2, c_step3 = st.columns(3)

    with c_step1:
        st.markdown("### 1️⃣ Simular escenarios ($M$)")
        st.markdown(
            "Se proyectan posibles precios finales $S_T^{(i)}$ creciendo a tasa libre de riesgo $r$ con volatilidad $\\sigma$:"
        )
        st.latex(r"S_T^{(i)} = S_0 \exp\left(\left(r - \frac{1}{2}\sigma^2\right)T + \sigma\sqrt{T}\,Z^{(i)}\right)")
        st.write(f"- **Promedio simulado $\\bar{{S}}_T$:** `${np.mean(mc_res['ST']):,.2f}`")
        st.write(f"- **Valor esperado teórico $S_0 e^{{rT}}$:** `${S0 * np.exp(r * T):,.2f}`")

    with c_step2:
        st.markdown("### 2️⃣ Evaluar cada pago")
        st.markdown("Se calcula cuánto pagaría la opción al vencimiento en cada escenario simulado:")
        st.latex(r"\text{Call: } (S_T^{(i)} - K)^+ \quad | \quad \text{Put: } (K - S_T^{(i)})^+")
        itm_call = np.mean(mc_res["ST"] > K) * 100
        itm_put = np.mean(mc_res["ST"] < K) * 100
        st.write(f"- **Escenarios ITM Call ($S_T > K$):** `{itm_call:.2f}%`")
        st.write(f"- **Escenarios ITM Put ($S_T < K$):** `{itm_put:.2f}%`")

    with c_step3:
        st.markdown("### 3️⃣ Promediar y descontar")
        st.markdown(f"Se promedian los pagos y se descuentan a hoy con $e^{{-rT}} = {np.exp(-r*T):.4f}$:")
        st.latex(r"\widehat{C}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^{M}(S_T^{(i)} - K)^+")
        st.latex(r"\widehat{P}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^{M}(K - S_T^{(i)})^+")
        st.write(f"- **$\\widehat{{C}}_0$ estimado:** `${mc_res['call_mc']:,.4f}`")
        st.write(f"- **$\\widehat{{P}}_0$ estimado:** `${mc_res['put_mc']:,.4f}`")

    st.markdown("#### Muestra de los primeros 15 escenarios simulados")
    n_preview = min(15, M)
    df_preview = pd.DataFrame(
        {
            "Escenario (i)": np.arange(1, n_preview + 1),
            "Choque Normal Z^(i)": mc_res["Z"][:n_preview],
            "Precio Final S_T^(i)": mc_res["ST"][:n_preview],
            "Pago Call (S_T - K)+": mc_res["payoffs_call"][:n_preview],
            "Pago Put (K - S_T)+": mc_res["payoffs_put"][:n_preview],
            "Call Descontado": mc_res["disc_call"][:n_preview],
            "Put Descontado": mc_res["disc_put"][:n_preview],
        }
    )
    st.dataframe(df_preview.style.format("{:,.4f}", subset=df_preview.columns[1:]), use_container_width=True)

# --- PESTAÑA 3: DISTRIBUCIÓN Y CONVERGENCIA ---
with tab_convergencia:
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Distribución de Precios Finales $S_T^{(i)}$ vs. Strike $K$")
        p99 = float(np.percentile(mc_res["ST"], 99))
        st_filtered = mc_res["ST"][mc_res["ST"] <= p99]

        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(x=st_filtered, nbinsx=60, name="S_T simulado", marker_color="#2a9d8f", opacity=0.8)
        )
        fig_hist.add_vline(
            x=K, line_width=3, line_dash="dash", line_color="#e63946", annotation_text=f"Strike K = {K}"
        )
        fig_hist.update_layout(
            xaxis_title="Precio al vencimiento S_T (recortado al percentil 99)",
            yaxis_title="Frecuencia",
            height=400,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        st.markdown("#### Convergencia de Monte Carlo hacia Black-Scholes")
        idx_conv = np.unique(np.geomspace(50, M, num=150, dtype=int))
        cum_call = np.cumsum(mc_res["disc_call"])[idx_conv - 1] / idx_conv
        cum_put = np.cumsum(mc_res["disc_put"])[idx_conv - 1] / idx_conv

        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(x=idx_conv, y=cum_call, mode="lines", name="Call MC", line=dict(color="#1d3557")))
        fig_conv.add_hline(y=call_bs, line_dash="dot", line_color="#1d3557", annotation_text="Call BS Exacto")

        fig_conv.add_trace(go.Scatter(x=idx_conv, y=cum_put, mode="lines", name="Put MC", line=dict(color="#e76f51")))
        fig_conv.add_hline(y=put_bs, line_dash="dot", line_color="#e76f51", annotation_text="Put BS Exacto")

        fig_conv.update_layout(
            xaxis_title="Número de escenarios (M) - escala log",
            yaxis_title="Precio estimado de la opción",
            xaxis_type="log",
            height=400,
        )
        st.plotly_chart(fig_conv, use_container_width=True)

# --- PESTAÑA 4: GRIEGAS Y PARIDAD PUT-CALL ---
with tab_griegas:
    c_g1, c_g2 = st.columns([3, 2])
    with c_g1:
        st.markdown("#### Sensibilidades (Griegas Analíticas)")
        df_greeks = black_scholes_greeks(S0, K, T, r, sigma)
        st.dataframe(df_greeks.style.format({"Call": "{:,.6f}", "Put": "{:,.6f}"}), use_container_width=True)

    with c_g2:
        st.markdown("#### Verificación de Paridad Put-Call")
        st.latex(r"C_0 - P_0 = S_0 - K e^{-rT}")
        lhs_bs = call_bs - put_bs
        lhs_mc = mc_res["call_mc"] - mc_res["put_mc"]
        rhs = S0 - K * np.exp(-r * T)
        st.write(f"- **$S_0 - K e^{{-rT}}$ teórico:** `${rhs:,.4f}`")
        st.write(f"- **$C_0 - P_0$ (Black-Scholes):** `${lhs_bs:,.4f}`")
        st.write(f"- **$\\widehat{{C}}_0 - \\widehat{{P}}_0$ (Monte Carlo):** `${lhs_mc:,.4f}`")
