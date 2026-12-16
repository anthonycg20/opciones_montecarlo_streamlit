import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq


def black_scholes_price(S, K, tau, r, sigma, q=0.0, option_type="call"):
    """
    Calcula el precio justo de Black-Scholes-Merton (con rendimiento de dividendos q continuo).
    Soporta escalares y mallas multidimensionales (NumPy vectorizado).
    tau = T - t representa el tiempo restante hasta el vencimiento en años.
    """
    S_arr = np.asarray(S, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)

    S_safe = np.maximum(S_arr, 1e-12)
    tau_safe = np.maximum(tau_arr, 1e-12)
    sigma_safe = np.maximum(sigma, 1e-6)

    d1 = (np.log(S_safe / K) + (r - q + 0.5 * sigma_safe**2) * tau_safe) / (
        sigma_safe * np.sqrt(tau_safe)
    )
    d2 = d1 - sigma_safe * np.sqrt(tau_safe)

    if option_type.lower() == "call":
        payoff_expiry = np.maximum(S_arr - K, 0.0)
        bs_val = S_safe * np.exp(-q * tau_safe) * norm.cdf(d1) - K * np.exp(
            -r * tau_safe
        ) * norm.cdf(d2)
        boundary_zero_s = 0.0
    else:
        payoff_expiry = np.maximum(K - S_arr, 0.0)
        bs_val = K * np.exp(-r * tau_safe) * norm.cdf(-d2) - S_safe * np.exp(
            -q * tau_safe
        ) * norm.cdf(-d1)
        boundary_zero_s = K * np.exp(-r * np.maximum(tau_arr, 0.0))

    res = np.where(tau_arr <= 1e-10, payoff_expiry, bs_val)
    res = np.where(S_arr <= 1e-10, boundary_zero_s, res)
    return res


def implied_volatility_from_price(price, S, K, T, r, q=0.0, option_type="call"):
    """
    Invierte Black-Scholes para obtener la volatilidad implícita de una prima
    cotizada. Devuelve 0.0 si el precio es inválido o no hay solución.
    """
    try:
        price = float(price)
        S = float(S)
        K = float(K)
        T = float(T)
    except (TypeError, ValueError):
        return 0.0

    if price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return 0.0

    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    intrinsic = (
        max(S * disc_q - K * disc_r, 0.0)
        if option_type.lower() == "call"
        else max(K * disc_r - S * disc_q, 0.0)
    )
    if price <= intrinsic + 1e-9:
        return 0.0

    def error(sigma):
        model = float(
            black_scholes_price(S, K, T, r, sigma, q=q, option_type=option_type)
        )
        return model - price

    try:
        return float(brentq(error, 1e-4, 5.0, xtol=1e-7, maxiter=100))
    except (ValueError, RuntimeError):
        return 0.0


def black_scholes_greeks(S0, K, T, r, sigma, q=0.0, calendar_days=365.0):
    """Calcula las Griegas analíticas institucionales para Call y Put."""
    T_safe = max(float(T), 1e-6)
    sigma_safe = max(float(sigma), 1e-6)
    sqrt_T = np.sqrt(T_safe)

    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma_safe**2) * T_safe) / (
        sigma_safe * sqrt_T
    )
    d2 = d1 - sigma_safe * sqrt_T

    pdf_d1 = norm.pdf(d1)
    disc_r = np.exp(-r * T_safe)
    disc_q = np.exp(-q * T_safe)

    gamma_val = (disc_q * pdf_d1) / (S0 * sigma_safe * sqrt_T)
    vega_val = (S0 * disc_q * pdf_d1 * sqrt_T) / 100.0  # Cambio por +1% de volatilidad

    theta_call = (
        -(S0 * disc_q * pdf_d1 * sigma_safe) / (2.0 * sqrt_T)
        - r * K * disc_r * norm.cdf(d2)
        + q * S0 * disc_q * norm.cdf(d1)
    ) / calendar_days

    theta_put = (
        -(S0 * disc_q * pdf_d1 * sigma_safe) / (2.0 * sqrt_T)
        + r * K * disc_r * norm.cdf(-d2)
        - q * S0 * disc_q * norm.cdf(-d1)
    ) / calendar_days

    data = {
        "Sensibilidad (Griega)": [
            "Delta (Δ) — Exposición direccional",
            "Gamma (Γ) — Convexidad de Delta",
            "Vega (ν) — Impacto por +1% en σ",
            "Theta (Θ) — Decaimiento diario",
            "Rho (ρ) — Impacto por +1% en tasa r",
        ],
        "Call": [
            disc_q * norm.cdf(d1),
            gamma_val,
            vega_val,
            theta_call,
            (K * T_safe * disc_r * norm.cdf(d2)) / 100.0,
        ],
        "Put": [
            disc_q * (norm.cdf(d1) - 1.0),
            gamma_val,
            vega_val,
            theta_put,
            (-K * T_safe * disc_r * norm.cdf(-d2)) / 100.0,
        ],
    }
    return pd.DataFrame(data)


def run_monte_carlo_valuation(S0, K, T, r, sigma, q=0.0, M=50_000, seed=42, antithetic=True):
    """
    Ejecuta la Simulación de Monte Carlo siguiendo los 3 pasos estándar de la industria:
      1) Simular M escenarios de precios finales S_T^(i) bajo medida neutral al riesgo.
      2) Evaluar el pago (payoff) en cada escenario para Call y Put.
      3) Promediar y descontar con e^(-rT).
    Soporta reducción de varianza mediante Variables Antitéticas (Z y -Z).
    """
    rng = np.random.default_rng(int(seed))
    T_safe = max(float(T), 1e-6)

    if antithetic and M >= 2:
        half = M // 2
        z_half = rng.standard_normal(half)
        Z = np.concatenate([z_half, -z_half])
        if len(Z) < M:
            Z = np.concatenate([Z, rng.standard_normal(M - len(Z))])
        # Mezclar pares para que la curva de convergencia sea suave e imparcial
        perm = rng.permutation(len(Z))
        Z = Z[perm]
    else:
        Z = rng.standard_normal(M)

    # Paso 1: Proyección neutral al riesgo
    drift = (r - q - 0.5 * sigma**2) * T_safe
    diffusion = sigma * np.sqrt(T_safe) * Z
    ST = S0 * np.exp(drift + diffusion)

    # Paso 2: Evaluación de pagos al vencimiento
    payoffs_call = np.maximum(ST - K, 0.0)
    payoffs_put = np.maximum(K - ST, 0.0)

    # Paso 3: Descuento exponencial y promedio
    disc_factor = np.exp(-r * T_safe)
    disc_call = disc_factor * payoffs_call
    disc_put = disc_factor * payoffs_put

    call_mc = float(np.mean(disc_call))
    put_mc = float(np.mean(disc_put))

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
        "prob_itm_call": float(np.mean(ST > K) * 100.0),
        "prob_itm_put": float(np.mean(ST < K) * 100.0),
    }


def simulate_3d_paths(S0, r, sigma, T, q=0.0, n_paths=90, n_steps=100, seed=42):
    """Genera trayectorias completas S_t en el tiempo para la superficie 3D."""
    rng = np.random.default_rng(int(seed))
    T_safe = max(float(T), 1e-6)
    dt = T_safe / n_steps
    t_grid = np.linspace(0.0, T_safe, n_steps + 1)

    Z = rng.standard_normal((n_paths, n_steps))
    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.hstack([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)])
    S_paths = S0 * np.exp(log_paths)

    return t_grid, S_paths


def compute_sensitivity_matrix(S0, K, T, r, sigma, q=0.0, option_type="call", market_price=None):
    """
    Construye una matriz 9x9 variando Precio Spot (±20%) vs. Volatilidad (±40% relativo)
    tanto para Precio Justo como para Diferencial frente al Precio de Mercado.
    """
    spot_grid = np.linspace(S0 * 0.80, S0 * 1.20, 9)
    vol_min = max(0.05, sigma * 0.60)
    vol_max = min(2.50, max(sigma * 1.40, sigma + 0.12))
    vol_grid = np.linspace(vol_min, vol_max, 9)

    S_mesh, V_mesh = np.meshgrid(spot_grid, vol_grid)

    # Cálculo vectorizado sobre la malla S_mesh y V_mesh
    S_safe = np.maximum(S_mesh, 1e-12)
    T_safe = max(float(T), 1e-6)
    d1 = (np.log(S_safe / K) + (r - q + 0.5 * V_mesh**2) * T_safe) / (
        V_mesh * np.sqrt(T_safe)
    )
    d2 = d1 - V_mesh * np.sqrt(T_safe)

    if option_type.lower() == "call":
        price_matrix = S_safe * np.exp(-q * T_safe) * norm.cdf(d1) - K * np.exp(
            -r * T_safe
        ) * norm.cdf(d2)
    else:
        price_matrix = K * np.exp(-r * T_safe) * norm.cdf(-d2) - S_safe * np.exp(
            -q * T_safe
        ) * norm.cdf(-d1)

    edge_matrix = price_matrix - market_price if market_price is not None else None
    return spot_grid, vol_grid, price_matrix, edge_matrix
