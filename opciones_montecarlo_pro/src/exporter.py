import io
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def generate_scenarios_csv(mc_res: dict, K: float, market_price: float, option_type: str, max_rows: int = 10_000) -> bytes:
    """Genera un archivo CSV descargable con los escenarios simulados de Monte Carlo."""
    n = min(len(mc_res["ST"]), max_rows)
    is_call = option_type.lower() == "call"
    payoff = mc_res["payoffs_call"][:n] if is_call else mc_res["payoffs_put"][:n]
    disc_val = mc_res["disc_call"][:n] if is_call else mc_res["disc_put"][:n]

    df = pd.DataFrame(
        {
            "Escenario_i": np.arange(1, n + 1),
            "Choque_Normal_Z": np.round(mc_res["Z"][:n], 6),
            "Precio_Final_ST": np.round(mc_res["ST"][:n], 4),
            f"Payoff_{option_type.upper()}": np.round(payoff, 4),
            "Valor_Presente_Descontado": np.round(disc_val, 4),
            "PnL_Neto_vs_Prima_Mercado": np.round(payoff - market_price, 4),
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def generate_executive_excel_report(
    meta: dict,
    mc_res: dict,
    df_greeks: pd.DataFrame,
    spot_grid: np.ndarray,
    vol_grid: np.ndarray,
    price_matrix: np.ndarray,
    max_scenarios: int = 2_500,
) -> bytes:
    """
    Construye un libro Excel (.xlsx) institucional de múltiples pestañas con formato ejecutivo:
      1. Resumen_Ejecutivo
      2. Griegas_y_Sensibilidad
      3. Escenarios_MonteCarlo
    """
    wb = Workbook()

    navy_fill = PatternFill("solid", fgColor="0F2942")
    sub_fill = PatternFill("solid", fgColor="E2E8F0")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    green_fill = PatternFill("solid", fgColor="DCFCE7")
    red_fill = PatternFill("solid", fgColor="FEE2E2")
    amber_fill = PatternFill("solid", fgColor="FEF3C7")

    font_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    font_hdr = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_sec = Font(name="Calibri", size=11, bold=True, color="0F2942")
    font_bold = Font(name="Calibri", size=10, bold=True, color="1E293B")
    font_reg = Font(name="Calibri", size=10, color="1E293B")

    thin_side = Side(style="thin", color="CBD5E1")
    border_box = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    # ==========================================
    # HOJA 1: RESUMEN EJECUTIVO
    # ==========================================
    ws1 = wb.active
    ws1.title = "Resumen_Ejecutivo"
    ws1.views.sheetView[0].showGridLines = True

    ws1.merge_cells("B2:E2")
    ws1["B2"] = "REPORTE EJECUTIVO DE VALORACIÓN DE OPCIONES & SIMULACIÓN MONTE CARLO"
    ws1["B2"].fill = navy_fill
    ws1["B2"].font = font_title
    ws1["B2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws1.row_dimensions[2].height = 28

    summary_rows = [
        ("PARÁMETROS DEL CONTRATO Y MERCADO", None),
        ("Activo Subyacente", meta["symbol"]),
        ("Contrato Evaluado", meta["contract_label"]),
        ("Tipo de Opción", meta["option_type"].upper()),
        ("Precio Spot Actual (S0)", meta["S0"]),
        ("Precio de Ejercicio / Strike (K)", meta["K"]),
        ("Vencimiento (Fecha / Días)", f"{meta['expiration']} ({meta['days_to_exp']} días)"),
        ("Volatilidad Anualizada Aplicada (σ)", meta["sigma"]),
        ("Tasa Libre de Riesgo Anual (r)", meta["r"]),
        ("Escenarios Simulados (M)", meta["M"]),
        ("RESULTADOS DE VALORACIÓN Y SEMÁFORO", None),
        ("Precio de Mercado en Vivo (Mid / Mark)", meta["market_price"]),
        ("Precio Justo Black-Scholes-Merton", meta["bs_price"]),
        ("Precio Justo Simulación Monte Carlo", meta["mc_price"]),
        ("Error Estándar Monte Carlo (95% IC)", 1.96 * meta["mc_se"]),
        ("Diferencial Mercado vs. Monte Carlo ($)", meta["market_price"] - meta["mc_price"]),
        ("Desviación Porcentual (%)", (meta["market_price"] - meta["mc_price"]) / max(meta["mc_price"], 1e-8)),
        ("Diagnóstico Semáforo de Valuación", meta["valuation_status"]),
        ("Punto de Equilibrio (Break-Even al Vencimiento)", meta["breakeven"]),
        ("Probabilidad Neutral al Riesgo ITM (%)", meta["prob_itm"] / 100.0),
    ]

    row_idx = 4
    for label, val in summary_rows:
        if val is None:
            ws1.merge_cells(start_row=row_idx, start_column=2, end_row=row_idx, end_column=5)
            cell = ws1.cell(row=row_idx, column=2, value=label)
            cell.fill = sub_fill
            cell.font = font_sec
            ws1.row_dimensions[row_idx].height = 22
        else:
            ws1.merge_cells(start_row=row_idx, start_column=2, end_row=row_idx, end_column=3)
            ws1.merge_cells(start_row=row_idx, start_column=4, end_row=row_idx, end_column=5)
            c_lbl = ws1.cell(row=row_idx, column=2, value=label)
            c_val = ws1.cell(row=row_idx, column=4, value=val)
            c_lbl.font = font_bold
            c_val.font = font_reg
            c_val.alignment = Alignment(horizontal="right")

            if isinstance(val, float):
                if "Volatilidad" in label or "Tasa" in label or "Porcentual" in label or "Probabilidad" in label:
                    c_val.number_format = "0.00%"
                else:
                    c_val.number_format = "$#,##0.0000"
            elif isinstance(val, int):
                c_val.number_format = "#,##0"

            if label == "Diagnóstico Semáforo de Valuación":
                c_val.font = font_bold
                if "SUBVALUADA" in str(val):
                    c_val.fill = green_fill
                elif "SOBREVALUADA" in str(val):
                    c_val.fill = red_fill
                else:
                    c_val.fill = amber_fill

            for col_i in range(2, 6):
                ws1.cell(row=row_idx, column=col_i).border = border_box
        row_idx += 1

    for col_letter, width in [("A", 4), ("B", 28), ("C", 18), ("D", 18), ("E", 18)]:
        ws1.column_dimensions[col_letter].width = width

    # ==========================================
    # HOJA 2: GRIEGAS Y MATRIZ DE SENSIBILIDAD
    # ==========================================
    ws2 = wb.create_sheet("Griegas_y_Sensibilidad")
    ws2["B2"] = "SENSIBILIDADES ANALÍTICAS (GRIEGAS)"
    ws2["B2"].font = font_sec

    headers_g = list(df_greeks.columns)
    for j, h in enumerate(headers_g, start=2):
        cell = ws2.cell(row=3, column=j, value=h)
        cell.fill = navy_fill
        cell.font = font_hdr
        cell.border = border_box

    for i, r_data in df_greeks.iterrows():
        r_excel = 4 + i
        for j, col_name in enumerate(headers_g, start=2):
            val = r_data[col_name]
            c = ws2.cell(row=r_excel, column=j, value=val)
            c.font = font_reg
            c.border = border_box
            if i % 2 == 1:
                c.fill = zebra_fill
            if isinstance(val, (int, float)):
                c.number_format = "0.000000"

    start_mat = 11
    ws2.cell(row=start_mat, column=2, value="MATRIZ DE PRECIO JUSTO (SPOT vs. VOLATILIDAD)").font = font_sec

    c_corner = ws2.cell(row=start_mat + 1, column=2, value="Vol \\ Spot")
    c_corner.fill = navy_fill
    c_corner.font = font_hdr

    for j, s_val in enumerate(spot_grid, start=3):
        c = ws2.cell(row=start_mat + 1, column=j, value=float(s_val))
        c.fill = navy_fill
        c.font = font_hdr
        c.number_format = "$#,##0.0"

    for i, v_val in enumerate(vol_grid):
        r_m = start_mat + 2 + i
        cv = ws2.cell(row=r_m, column=2, value=float(v_val))
        cv.fill = sub_fill
        cv.font = font_bold
        cv.number_format = "0.0%"
        for j in range(len(spot_grid)):
            cm = ws2.cell(row=r_m, column=3 + j, value=float(price_matrix[i, j]))
            cm.font = font_reg
            cm.border = border_box
            cm.number_format = "$#,##0.00"

    ws2.column_dimensions["B"].width = 36
    for col_idx in range(3, 13):
        ws2.column_dimensions[get_column_letter(col_idx)].width = 14

    # ==========================================
    # HOJA 3: ESCENARIOS MONTE CARLO
    # ==========================================
    ws3 = wb.create_sheet("Escenarios_MonteCarlo")
    n_sc = min(len(mc_res["ST"]), max_scenarios)
    is_call = meta["option_type"].lower() == "call"
    payoffs = mc_res["payoffs_call"][:n_sc] if is_call else mc_res["payoffs_put"][:n_sc]
    disc_vals = mc_res["disc_call"][:n_sc] if is_call else mc_res["disc_put"][:n_sc]

    sc_headers = [
        "Escenario (i)",
        "Choque Estándar Z",
        "Precio Final S_T ($)",
        f"Payoff {meta['option_type'].upper()} ($)",
        "Valor Descontado Hoy ($)",
        "P&L Neto vs. Mercado ($)",
    ]
    for j, h in enumerate(sc_headers, start=1):
        c = ws3.cell(row=1, column=j, value=h)
        c.fill = navy_fill
        c.font = font_hdr

    for idx_i in range(n_sc):
        r_sc = idx_i + 2
        ws3.cell(row=r_sc, column=1, value=idx_i + 1)
        ws3.cell(row=r_sc, column=2, value=float(mc_res["Z"][idx_i])).number_format = "0.0000"
        ws3.cell(row=r_sc, column=3, value=float(mc_res["ST"][idx_i])).number_format = "$#,##0.00"
        ws3.cell(row=r_sc, column=4, value=float(payoffs[idx_i])).number_format = "$#,##0.00"
        ws3.cell(row=r_sc, column=5, value=float(disc_vals[idx_i])).number_format = "$#,##0.00"
        ws3.cell(row=r_sc, column=6, value=float(payoffs[idx_i] - meta["market_price"])).number_format = "$#,##0.00"

    ws3.freeze_panes = "A2"
    for col_idx in range(1, 7):
        ws3.column_dimensions[get_column_letter(col_idx)].width = 24

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
