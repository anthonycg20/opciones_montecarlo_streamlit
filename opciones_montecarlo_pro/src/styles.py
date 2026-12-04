import streamlit as st


def inject_executive_css():
    """Inyecta estilos CSS de línea institucional / Banca de Inversión (Clean Corporate)."""
    st.markdown(
        """
        <style>
        /* Fondo general y tipografía limpia */
        .stApp {
            background-color: #F4F6F9;
            color: #1E293B;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1420px;
        }

        /* Encabezado Institucional */
        .exec-header {
            background: linear-gradient(135deg, #0F2942 0%, #1B3B5F 100%);
            color: #FFFFFF;
            padding: 1.5rem 2rem;
            border-radius: 12px;
            border-bottom: 4px solid #C59B27;
            box-shadow: 0 6px 18px rgba(15, 41, 66, 0.12);
            margin-bottom: 1.35rem;
        }
        .exec-header-badge {
            display: inline-block;
            background-color: rgba(197, 155, 39, 0.22);
            color: #FDE68A;
            border: 1px solid rgba(197, 155, 39, 0.55);
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.22rem 0.65rem;
            border-radius: 4px;
            margin-bottom: 0.45rem;
        }
        .exec-header h1 {
            color: #FFFFFF !important;
            font-size: 1.72rem !important;
            font-weight: 700 !important;
            margin: 0 0 0.3rem 0 !important;
            letter-spacing: -0.01em;
        }
        .exec-header p {
            color: #CBD5E1 !important;
            font-size: 0.94rem !important;
            margin: 0 !important;
        }

        /* Cinta de contexto de mercado en vivo */
        .market-ribbon {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F2942;
            border-radius: 8px;
            padding: 0.75rem 1.2rem;
            margin-bottom: 1.15rem;
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
            align-items: center;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            font-size: 0.87rem;
        }
        .ribbon-item span.lbl {
            color: #64748B;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.72rem;
            letter-spacing: 0.04em;
            display: block;
        }
        .ribbon-item span.val {
            color: #0F2942;
            font-weight: 700;
            font-size: 0.96rem;
        }

        /* Tarjetas KPI Ejecutivas */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F2942;
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-card.gold-accent {
            border-top-color: #C59B27;
        }
        .kpi-title {
            color: #64748B;
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            color: #0F2942;
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .kpi-sub {
            color: #475569;
            font-size: 0.8rem;
            margin-top: 0.35rem;
        }

        /* Tarjeta Destacada: Semáforo de Valuación (Subvaluada / Sobrevaluada) */
        .valuation-semaphore {
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin: 1rem 0 1.35rem 0;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .sem-undervalued {
            background: linear-gradient(90deg, #F0FDF4 0%, #FFFFFF 65%);
            border: 1px solid #BBF7D0;
            border-left: 6px solid #15803D;
        }
        .sem-overvalued {
            background: linear-gradient(90deg, #FEF2F2 0%, #FFFFFF 65%);
            border: 1px solid #FECACA;
            border-left: 6px solid #B91C1C;
        }
        .sem-fair {
            background: linear-gradient(90deg, #FEFCE8 0%, #FFFFFF 65%);
            border: 1px solid #FDE68A;
            border-left: 6px solid #C59B27;
        }
        .sem-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.32rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .badge-green { background: #DCFCE7; color: #166534; }
        .badge-red { background: #FEE2E2; color: #991B1B; }
        .badge-amber { background: #FEF3C7; color: #92400E; }

        .sem-headline {
            font-size: 1.28rem;
            font-weight: 800;
            color: #0F2942;
            margin: 0;
        }
        .sem-desc {
            font-size: 0.88rem;
            color: #475569;
            margin: 0.2rem 0 0 0;
        }
        .sem-metrics {
            display: flex;
            gap: 1.6rem;
            text-align: right;
        }
        .sem-metric-box span.m-lbl {
            display: block;
            font-size: 0.72rem;
            text-transform: uppercase;
            font-weight: 700;
            color: #64748B;
        }
        .sem-metric-box span.m-val {
            font-size: 1.18rem;
            font-weight: 800;
            color: #0F2942;
        }

        /* Contenedores de sección blanca */
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
            margin-bottom: 1rem;
        }

        /* Estilo de Pestañas (Tabs) */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            color: #475569 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0F2942 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Renderiza el banner superior estilo Banca de Inversión."""
    st.markdown(
        """
        <div class="exec-header">
            <div class="exec-header-badge">Quantitative Derivatives Desk • Live Market Analytics</div>
            <h1>Valoración Institucional de Opciones & Simulación de Monte Carlo</h1>
            <p>Análisis de Precio Justo (Black-Scholes-Merton vs. Monte Carlo Estocástico) conectado en tiempo real a cadenas de opciones de Acciones/ETFs y Criptoactivos.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(title: str, value: str, subtitle: str, gold: bool = False):
    accent_cls = "kpi-card gold-accent" if gold else "kpi-card"
    st.markdown(
        f"""
        <div class="{accent_cls}">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_valuation_semaphore_card(
    contract_label: str,
    market_price: float,
    fair_price_mc: float,
    fair_price_bs: float,
    tolerance_pct: float = 1.5,
):
    """
    Renderiza exclusivamente la Tarjeta Destacada de Semáforo indicando si la opción
    cotiza SUBVALUADA, SOBREVALUADA o EN RANGO DE PRECIO JUSTO frente al modelo.
    """
    ref_mkt = max(market_price, 1e-8)
    diff_usd = market_price - fair_price_mc
    diff_pct = (diff_usd / max(fair_price_mc, 1e-8)) * 100.0

    if diff_pct < -tolerance_pct:
        box_cls = "sem-undervalued"
        badge_cls = "badge-green"
        dot = "🟢"
        status_text = "OPCIÓN SUBVALUADA"
        headline = f"{contract_label} cotiza con descuento frente a su Precio Justo"
        desc = (
            f"El precio actual de mercado (${market_price:,.2f}) se ubica {abs(diff_pct):.2f}% "
            f"por debajo del valor teórico estimado por Monte Carlo (${fair_price_mc:,.2f})."
        )
    elif diff_pct > tolerance_pct:
        box_cls = "sem-overvalued"
        badge_cls = "badge-red"
        dot = "🔴"
        status_text = "OPCIÓN SOBREVALUADA"
        headline = f"{contract_label} cotiza con sobreprecio frente a su Precio Justo"
        desc = (
            f"El precio actual de mercado (${market_price:,.2f}) supera en +{diff_pct:.2f}% "
            f"el valor teórico estimado por Monte Carlo (${fair_price_mc:,.2f})."
        )
    else:
        box_cls = "sem-fair"
        badge_cls = "badge-amber"
        dot = "🟡"
        status_text = "EN PRECIO JUSTO (FAIR VALUE)"
        headline = f"{contract_label} cotiza alineada con su equilibrio teórico"
        desc = (
            f"La desviación entre mercado (${market_price:,.2f}) y modelo (${fair_price_mc:,.2f}) "
            f"es de {diff_pct:+.2f}%, dentro de la banda neutral de ±{tolerance_pct:.1f}%."
        )

    sign_str = "+" if diff_usd >= 0 else "-"
    st.markdown(
        f"""
        <div class="valuation-semaphore {box_cls}">
            <div>
                <div class="sem-badge {badge_cls}">{dot} SEMÁFORO DE VALUACIÓN • {status_text}</div>
                <p class="sem-headline">{headline}</p>
                <p class="sem-desc">{desc}</p>
            </div>
            <div class="sem-metrics">
                <div class="sem-metric-box">
                    <span class="m-lbl">Mercado (Mid/Mark)</span>
                    <span class="m-val">${market_price:,.2f}</span>
                </div>
                <div class="sem-metric-box">
                    <span class="m-lbl">Precio Justo (MC)</span>
                    <span class="m-val">${fair_price_mc:,.2f}</span>
                </div>
                <div class="sem-metric-box">
                    <span class="m-lbl">Desviación Mkt vs Modelo</span>
                    <span class="m-val">{sign_str}${abs(diff_usd):,.2f} ({diff_pct:+.2f}%)</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
