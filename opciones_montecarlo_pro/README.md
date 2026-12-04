# 🏛️ Quantitative Options Valuation Suite: Live Market & Monte Carlo

Plataforma ejecutiva desarrollada en **Python y Streamlit** para la valoración en tiempo real de opciones financieras sobre **Acciones/ETFs** y **Criptoactivos (BTC/ETH)**, contrastando cotizaciones vigentes del mercado contra el modelo analítico de **Black-Scholes-Merton** y **Simulación Estocástica de Monte Carlo** con reducción de varianza.

---

## ✨ Características Principales (Portfolio Highlights)

* **Conexión Dual a Mercados en Tiempo Real (Sin API Keys):**
  * **Acciones y ETFs (`yfinance`):** Extracción en vivo de cadenas de opciones reales (`SPY`, `NVDA`, `AAPL`, `MSFT`, `QQQ`, `TSLA`, `GLD` o cualquier *ticker* listado), cálculo automático de volatilidad histórica anualizada ($\sqrt{252}$) y dividendos continuos.
  * **Criptomonedas 24/7 (`Deribit Public API v2`):** Conexión directa al libro de órdenes institucional de **Bitcoin (BTC)** y **Ethereum (ETH)**, convirtiendo primas cotizadas en moneda nativa a USD en tiempo real y ajustando el calendario continuo ($\sqrt{365}$).
* **Semáforo Ejecutivo de Valuación:** Tarjeta institucional destacada que diagnostica automáticamente si el contrato seleccionado se encuentra **Subvaluado**, **Sobrevaluado** o **En Rango de Precio Justo** frente al estimador de Monte Carlo.
* **Superficie 3D Interactiva + Trayectorias Estocásticas:** Visualización WebGL de la superficie $V(t, S_t)$ mostrando la evolución de las trayectorias simuladas hacia la curva *payoff* al vencimiento y comparando el Precio de Mercado en vivo contra el Precio Justo.
* **Suite Analítica Completa:**
  * **Diagrama de Payoff y P&L Neto:** Identificación automática del *Break-Even*, zona de beneficios netos y pérdida máxima acotada.
  * **Mapa de Calor (*Heatmap*) Interactivo:** Matriz $9 \times 9$ de sensibilidad ante choques simultáneos en Precio Spot y Volatilidad ($\sigma$).
  * **Motor Monte Carlo con Variables Antitéticas:** Reducción de varianza opcional, histograma terminal $S_T$ (ITM vs. OTM), curva de convergencia logarítmica con banda de confianza al 95%, Griegas analíticas ($\Delta, \Gamma, \nu, \Theta, \rho$) y Paridad Put-Call.
* **Reportería Descargable Institucional:** Exportación inmediata a **Excel (`.xlsx`)** con múltiples pestañas formateadas (`openpyxl`) y base de escenarios simulados en **CSV**.

---

## 📂 Arquitectura Modular del Proyecto

```text
opciones_montecarlo_pro/
├── .streamlit/
│   └── config.toml          # Configuración visual Ejecutiva / Banca de Inversión
├── src/
│   ├── __init__.py
│   ├── market_data.py       # Conectores en vivo: Yahoo Finance & Deribit Public REST API v2
│   ├── pricing_models.py    # Black-Scholes-Merton, Griegas y Monte Carlo vectorizado
│   ├── charts.py            # Gráficos interactivos Plotly (3D, Payoff P&L, Heatmap, Convergencia)
│   ├── exporter.py          # Motor de exportación de reportes institucionales Excel (.xlsx) y CSV
│   └── styles.py            # Sistema de diseño CSS corporativo y Semáforo de Valuación
├── app.py                   # Punto de entrada principal del Dashboard
├── requirements.txt         # Dependencias para despliegue local o en Streamlit Community Cloud
└── README.md                # Documentación técnica del portafolio
```

---

## 🚀 Instalación y Ejecución Local

1. **Clonar o descomprimir el repositorio y acceder a la carpeta:**
   ```bash
   cd opciones_montecarlo_pro
   ```

2. **Crear y activar un entorno virtual (recomendado):**
   ```bash
   python -m venv .venv
   # En Windows:
   .venv\Scripts\activate
   # En Linux / macOS:
   source .venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Iniciar la aplicación:**
   ```bash
   streamlit run app.py
   ```

---

## 🧮 Fundamento Matemático

Bajo la medida de probabilidad neutral al riesgo $\mathbb{Q}$, el precio del activo subyacente evoluciona siguiendo el Movimiento Browniano Geométrico:

$$S_T^{(i)} = S_0 \exp\left(\left(r - q - \frac{1}{2}\sigma^2\right)T + \sigma\sqrt{T}\,Z^{(i)}\right), \quad Z^{(i)} \sim \mathcal{N}(0,1)$$

El estimador insesgado de Monte Carlo para el precio justo hoy ($t=0$) viene dado por el valor presente del pago promedio descontado:

$$\widehat{C}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^{M}\max\left(S_T^{(i)} - K, 0\right), \qquad \widehat{P}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^{M}\max\left(K - S_T^{(i)}, 0\right)$$
