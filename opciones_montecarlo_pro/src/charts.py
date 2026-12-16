import numpy as np
import plotly.graph_objects as go
from src.pricing_models import black_scholes_price

NAVY = "#0F2942"
SLATE_BLUE = "#1E4976"
GOLD = "#C59B27"
FOREST_GREEN = "#15803D"
CRIMSON = "#B91C1C"
GRID_COLOR = "#E2E8F0"

CORPORATE_SURFACE_SCALE = [
    [0.00, "#0F2942"],
    [0.30, "#1E4976"],
    [0.60, "#2B7A78"],
    [0.85, "#84A98C"],
    [1.00, "#E9C46A"],
]


def _apply_corporate_layout(fig, height=440, title=None):
    fig.update_layout(
        title=(
            dict(text=title, font=dict(size=15, color=NAVY), y=0.98, x=0.02, xanchor="left")
            if title
            else None
        ),
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFCFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        margin=dict(l=58, r=35, t=78 if title else 30, b=58),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.09,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.94)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
        ),
    )
    return fig


def build_3d_surface_plot(
    S0,
    K,
    T,
    r,
    sigma,
    q,
    t_grid,
    S_paths,
    option_type="call",
    market_price=None,
    colorscale_mode="Corporativo",
):
    """
    Construye la superficie 3D teórica V(t, S_t) con las trayectorias simuladas de Monte Carlo
    desplazándose desde t=0 (Tiempo restante = T) hasta el payoff al vencimiento (Tiempo restante = 0),
    replicando la metodología de la industria y superponiendo la cotización real de mercado.
    """
    s_min = max(0.0, min(S0, K) * 0.35)
    s_max = max(S0, K) * 1.75
    s_mesh = np.linspace(s_min, s_max, 62)
    tau_mesh = np.linspace(0.0, T, 62)
    S_grid, TAU_grid = np.meshgrid(s_mesh, tau_mesh)

    V_surface = black_scholes_price(S_grid, K, TAU_grid, r, sigma, q=q, option_type=option_type)

    tau_paths = T - t_grid
    TAU_paths_2d = np.broadcast_to(tau_paths, S_paths.shape)
    V_paths = black_scholes_price(S_paths, K, TAU_paths_2d, r, sigma, q=q, option_type=option_type)

    nan_col = np.full((S_paths.shape[0], 1), np.nan)
    x_lines = np.hstack([S_paths, nan_col]).ravel()
    y_lines = np.hstack([TAU_paths_2d, nan_col]).ravel()
    z_lines = np.hstack([V_paths, nan_col]).ravel()

    s_ref = np.full_like(tau_mesh, S0)
    v_ref = black_scholes_price(s_ref, K, tau_mesh, r, sigma, q=q, option_type=option_type)
    v0_bs = float(black_scholes_price(S0, K, T, r, sigma, q=q, option_type=option_type))

    scale = CORPORATE_SURFACE_SCALE if colorscale_mode == "Corporativo" else "Viridis"
    label_z = "Call C(t, S)" if option_type.lower() == "call" else "Put P(t, S)"

    fig = go.Figure()

    fig.add_trace(
        go.Surface(
            x=S_grid,
            y=TAU_grid,
            z=V_surface,
            colorscale=scale,
            opacity=0.86,
            name=f"Superficie {option_type.upper()}",
            colorbar=dict(title=label_z, len=0.68, thickness=16),
            contours=dict(
                x=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
                y=dict(show=True, color="rgba(255,255,255,0.22)", width=1),
            ),
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=x_lines,
            y=y_lines,
            z=z_lines,
            mode="lines",
            line=dict(color="rgba(15, 23, 42, 0.52)", width=2),
            name="Trayectorias Monte Carlo",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=s_ref,
            y=tau_mesh,
            z=v_ref,
            mode="lines",
            line=dict(color=CRIMSON, width=5),
            name=f"Nivel Spot S₀ = ${S0:,.2f}",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[S0],
            y=[T],
            z=[v0_bs],
            mode="markers",
            marker=dict(size=6, color=GOLD, line=dict(color="#FFFFFF", width=2)),
            name=f"Precio Justo Modelo (${v0_bs:,.2f})",
        )
    )

    if market_price is not None and market_price > 0:
        fig.add_trace(
            go.Scatter3d(
                x=[S0],
                y=[T],
                z=[market_price],
                mode="markers",
                marker=dict(size=6, color=CRIMSON, symbol="diamond"),
                name=f"Precio Mercado Vivo (${market_price:,.2f})",
            )
        )

    fig.update_layout(
        height=620,
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B"),
        margin=dict(l=0, r=0, b=0, t=35),
        legend=dict(orientation="h", yanchor="bottom", y=0.97, xanchor="left", x=0.01),
        scene=dict(
            xaxis=dict(title="Subyacente S_t ($)", range=[s_min, s_max], backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            yaxis=dict(title="Tiempo restante T - t (años)", range=[0, T], backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            zaxis=dict(title=f"{label_z} ($)", backgroundcolor="#F8FAFC", gridcolor="#CBD5E1"),
            camera=dict(eye=dict(x=-1.45, y=-1.65, z=0.82)),
            aspectmode="manual",
            aspectratio=dict(x=1.22, y=1.1, z=0.85),
        ),
    )
    return fig


def build_payoff_pnl_chart(S0, K, premium, option_type="call"):
    """
    Construye el Diagrama de Payoff Bruto y P&L Neto al vencimiento incluyendo:
    Punto de Equilibrio (Break-even), Zona de Ganancias (verde bosque) y Zona de Pérdidas (rojo).
    """
    is_call = option_type.lower() == "call"
    breakeven = K + premium if is_call else max(0.0, K - premium)

    low_bound = max(0.0, min(S0, K, breakeven) * 0.65)
    high_bound = max(S0, K, breakeven) * 1.35
    s_range = np.linspace(low_bound, high_bound, 400)

    payoff = np.maximum(s_range - K, 0.0) if is_call else np.maximum(K - s_range, 0.0)
    pnl = payoff - premium

    pnl_profit = np.where(pnl >= 0, pnl, 0.0)
    pnl_loss = np.where(pnl <= 0, pnl, 0.0)

    fig = go.Figure()

    # Relleno Zona de Ganancia
    fig.add_trace(
        go.Scatter(
            x=s_range,
            y=pnl_profit,
            mode="lines",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor="rgba(21, 128, 61, 0.18)",
            name="Zona de Ganancia Neta",
            hoverinfo="skip",
        )
    )

    # Relleno Zona de Pérdida
    fig.add_trace(
        go.Scatter(
            x=s_range,
            y=pnl_loss,
            mode="lines",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor="rgba(185, 28, 28, 0.15)",
            name="Zona de Pérdida Neta",
            hoverinfo="skip",
        )
    )

    # Payoff Bruto
    fig.add_trace(
        go.Scatter(
            x=s_range,
            y=payoff,
            mode="lines",
            line=dict(color="#64748B", width=1.8, dash="dot"),
            name="Payoff Bruto (sin descontar prima)",
        )
    )

    # P&L Neto
    fig.add_trace(
        go.Scatter(
            x=s_range,
            y=pnl,
            mode="lines",
            line=dict(color=NAVY, width=3),
            name="P&L Neto al Vencimiento",
        )
    )

    fig.add_hline(y=0, line_width=1.3, line_color="#475569")
    fig.add_vline(
        x=K,
        line_dash="dash",
        line_color=SLATE_BLUE,
        annotation_text=f"Strike K = ${K:,.2f}",
        annotation_position="top left",
    )
    fig.add_vline(
        x=breakeven,
        line_dash="dashdot",
        line_color=FOREST_GREEN,
        annotation_text=f"Break-Even = ${breakeven:,.2f}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=S0,
        line_dash="solid",
        line_color=GOLD,
        annotation_text=f"Spot S₀ = ${S0:,.2f}",
        annotation_position="bottom right",
    )

    _apply_corporate_layout(
        fig,
        height=440,
        title=f"Perfil de Payoff y P&L Neto al Vencimiento ({option_type.upper()} • Prima Base = ${premium:,.2f})",
    )
    fig.update_xaxes(title_text="Precio del Activo al Vencimiento S_T ($)")
    fig.update_yaxes(title_text="Resultado P&L por Contrato ($)")
    return fig, breakeven


def build_sensitivity_heatmap(spot_grid, vol_grid, matrix, mode="price", option_type="call"):
    """Mapa de calor interactivo (Spot vs Volatilidad) para Precio Justo o Diferencial vs Mercado."""
    x_labels = [f"${s:,.1f}" for s in spot_grid]
    y_labels = [f"{v * 100:.1f}%" for v in vol_grid]

    if mode == "edge":
        colorscale = [
            [0.0, "#991B1B"],
            [0.25, "#FCA5A5"],
            [0.5, "#FFFFFF"],
            [0.75, "#86EFAC"],
            [1.0, "#166534"],
        ]
        zmid = 0.0
        title_txt = f"Matriz de Valor Relativo: Precio Justo Modelo menos Prima de Mercado ({option_type.upper()})"
        cbar_title = "Diferencial ($)"
    else:
        colorscale = [
            [0.0, "#F8FAFC"],
            [0.35, "#BFDBFE"],
            [0.7, "#1E4976"],
            [1.0, "#0F2942"],
        ]
        zmid = None
        title_txt = f"Matriz de Sensibilidad de Precio Justo Black-Scholes ({option_type.upper()})"
        cbar_title = "Precio ($)"

    text_vals = [[f"${val:,.2f}" if mode == "price" else f"{val:+,.2f}" for val in row] for row in matrix]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=x_labels,
            y=y_labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=11),
            colorscale=colorscale,
            zmid=zmid,
            colorbar=dict(title=cbar_title),
        )
    )
    _apply_corporate_layout(fig, height=460, title=title_txt)
    fig.update_xaxes(title_text="Escenarios de Precio Spot del Subyacente ($)")
    fig.update_yaxes(title_text="Escenarios de Volatilidad Anualizada (σ)")
    return fig


def build_terminal_distribution_chart(ST, K, breakeven, option_type="call"):
    """Histograma de precios finales simulados diferenciando escenarios ITM vs OTM."""
    p99 = float(np.percentile(ST, 99))
    st_clipped = ST[ST <= p99]
    is_call = option_type.lower() == "call"

    itm_vals = st_clipped[st_clipped > K] if is_call else st_clipped[st_clipped < K]
    otm_vals = st_clipped[st_clipped <= K] if is_call else st_clipped[st_clipped >= K]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=otm_vals,
            nbinsx=45,
            name="Out-of-the-Money (Expira $0)",
            marker_color="#94A3B8",
            opacity=0.78,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=itm_vals,
            nbinsx=45,
            name="In-the-Money (Pago Positivo)",
            marker_color=FOREST_GREEN,
            opacity=0.82,
        )
    )
    # Etiquetas en alturas distintas y con fondo opaco: aunque Strike y Break-Even
    # estén muy cerca, los textos nunca se cruzan.
    fig.add_vline(
        x=K,
        line_width=2.2,
        line_dash="dash",
        line_color=CRIMSON,
        annotation=dict(
            text=f"Strike ${K:,.1f}",
            xanchor="right",
            yanchor="bottom",
            y=0.93,
            font=dict(size=11, color=CRIMSON),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor=CRIMSON,
            borderwidth=1,
            borderpad=4,
        ),
    )
    fig.add_vline(
        x=breakeven,
        line_width=2,
        line_dash="dot",
        line_color=NAVY,
        annotation=dict(
            text=f"Break-Even ${breakeven:,.1f}",
            xanchor="left",
            yanchor="top",
            y=0.74,
            font=dict(size=11, color=NAVY),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor=NAVY,
            borderwidth=1,
            borderpad=4,
        ),
    )

    fig.update_layout(barmode="overlay")
    _apply_corporate_layout(fig, height=410, title="Distribución de Escenarios Finales S_T (Percentil 99)")
    fig.update_xaxes(title_text="Precio Final Simulado S_T ($)")
    fig.update_yaxes(title_text="Frecuencia de Escenarios")
    return fig


def build_convergence_chart(disc_payoffs, bs_exact, market_price, option_type="call"):
    """Curva de convergencia de Monte Carlo con banda de confianza al 95% frente a Black-Scholes y Mercado."""
    M = len(disc_payoffs)
    idx = np.unique(np.geomspace(60, M, num=160, dtype=int))

    csum = np.cumsum(disc_payoffs)
    csum_sq = np.cumsum(disc_payoffs**2)

    means = csum[idx - 1] / idx
    variances = np.maximum((csum_sq[idx - 1] / idx) - means**2, 0.0)
    se_vec = np.sqrt(variances / idx)

    upper = means + 1.96 * se_vec
    lower = means - 1.96 * se_vec

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([idx, idx[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(30, 73, 118, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Intervalo de Confianza 95%",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=idx,
            y=means,
            mode="lines",
            line=dict(color=NAVY, width=2.5),
            name=f"Estimador Monte Carlo ({option_type.upper()})",
        )
    )

    # Referencias en extremos opuestos y con recuadro blanco para que no se
    # superpongan con la curva de convergencia ni entre sí.
    fig.add_hline(
        y=bs_exact,
        line_dash="dash",
        line_color=GOLD,
        line_width=2,
        annotation=dict(
            text=f"Black-Scholes (${bs_exact:,.2f})",
            x=0.01,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=11, color="#8A6A0B"),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor=GOLD,
            borderwidth=1,
            borderpad=4,
        ),
    )

    if market_price is not None and market_price > 0:
        fig.add_hline(
            y=market_price,
            line_dash="dot",
            line_color=CRIMSON,
            line_width=2,
            annotation=dict(
                text=f"Mercado (${market_price:,.2f})",
                x=0.99,
                xanchor="right",
                yanchor="top",
                font=dict(size=11, color=CRIMSON),
                bgcolor="rgba(255,255,255,0.95)",
                bordercolor=CRIMSON,
                borderwidth=1,
                borderpad=4,
            ),
        )

    _apply_corporate_layout(
        fig, height=410, title="Convergencia Estocástica e Intervalo de Confianza (95%)"
    )

    # Ticks explícitos: el eje log automático mostraba "2", "5" en vez de 200, 500.
    tick_values = [100, 500, 1000, 5000, 10000, 50000, 100000, 250000]
    tick_labels = ["100", "500", "1k", "5k", "10k", "50k", "100k", "250k"]
    pairs = [
        (value, label)
        for value, label in zip(tick_values, tick_labels)
        if 60 <= value <= M
    ]
    if not pairs:
        pairs = [(60, "60"), (M, f"{M:,}")]

    fig.update_xaxes(
        title_text="Número de Escenarios Simulados (M - escala log)",
        type="log",
        tickmode="array",
        tickvals=[value for value, _ in pairs],
        ticktext=[label for _, label in pairs],
        range=[np.log10(60), np.log10(M * 1.05)],
        gridcolor=GRID_COLOR,
    )
    fig.update_yaxes(title_text="Valor Estimado de la Opción ($)")
    return fig
