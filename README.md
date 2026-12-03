# Valoración de Opciones Financieras: Black-Scholes y Simulación de Monte Carlo

Aplicación interactiva en **Streamlit** para calcular el precio justo (*fair value*) de opciones financieras europeas (**Call** y **Put**) mediante el modelo analítico de **Black-Scholes-Merton** y **Simulación Estocástica de Monte Carlo** neutral al riesgo, incluyendo visualización interactiva 3D de la superficie de valoración junto con las trayectorias simuladas.

## Estructura del Proyecto

```text
opciones_montecarlo/
├── app.py              # Aplicación principal de Streamlit
├── requirements.txt    # Dependencias del proyecto
├── README.md           # Guía de instalación y uso
└── .gitignore          # Archivos ignorados por Git
```

## Instalación y Ejecución

1. **Crear y activar un entorno virtual (recomendado):**

   ```bash
   python -m venv .venv
   # En Windows:
   .venv\Scripts\activate
   # En Linux / macOS:
   source .venv/bin/activate
   ```

2. **Instalar las librerías necesarias:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Ejecutar la aplicación:**

   ```bash
   streamlit run app.py
   ```

## Metodología de Simulación de Monte Carlo

1. **Simular miles de escenarios ($M$):** Proyectar precios finales $S_T^{(i)}$ bajo movimiento browniano geométrico neutral al riesgo con tasa $r$ y volatilidad $\sigma$.
2. **Evaluar cada pago (*Payoff*):** Calcular $(S_T^{(i)} - K)^+$ para opciones Call y $(K - S_T^{(i)})^+$ para opciones Put.
3. **Promediar y descontar:** Obtener el valor presente descontando el promedio de pagos con el factor exponencial $e^{-rT}$.
