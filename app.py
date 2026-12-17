from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Aportes Hídricos SIN 2027 | El Niño",
    layout="wide",
)


@st.cache_data
def load_scenarios(oni_path: str) -> pd.DataFrame:
    path = Path(oni_path)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "month_start" in df.columns:
        df["month_start"] = pd.to_datetime(df["month_start"])
    return df


@st.cache_data
def load_processed_forecasts(processed_dir: str) -> pd.DataFrame:
    p = Path(processed_dir)
    files = sorted(p.glob("forecast_2027_*.parquet"))
    files = [f for f in files if not f.name.startswith("forecast_2027_agregado_")]
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    out = pd.concat(frames, ignore_index=True)
    out["month_start"] = pd.to_datetime(out["month_start"])
    return out


@st.cache_data
def load_processed_backtest(processed_dir: str) -> pd.DataFrame:
    p = Path(processed_dir)
    files = sorted(p.glob("backtest_*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    out = pd.concat(frames, ignore_index=True)
    out["month_start"] = pd.to_datetime(out["month_start"])
    return out


def build_system_aggregate(df_fc: pd.DataFrame) -> pd.DataFrame:
    """Agrega los cuantiles mensuales de todas las cuencas para cada escenario."""
    agg = (
        df_fc.groupby(["scenario", "month_start"], as_index=False)[
            ["p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]
        ]
        .sum()
        .sort_values(["scenario", "month_start"])
    )
    return agg


def build_audit_tables(df_bt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye tablas de auditoría por cuenca y por mes calendario."""
    bt = df_bt.copy()
    bt["month"] = bt["month_start"].dt.month

    has_y_true = "y_true" in bt.columns
    has_pb10 = "pinball_p10" in bt.columns
    has_pb90 = "pinball_p90" in bt.columns

    by_basin = bt.groupby("basin_id", as_index=False).agg(
        n_obs=("abs_err_p50", "count"),
        mean_y=("y_true", "mean") if has_y_true else ("abs_err_p50", "count"),
        mae_p50=("abs_err_p50", "mean"),
        rmse_p50=("sq_err_p50", lambda s: float(np.sqrt(np.mean(s)))),
        cov_p10_p90=("in_p10_p90", lambda s: float(np.mean(s) * 100.0)),
        pinball_p10=("pinball_p10", "mean") if has_pb10 else ("abs_err_p50", "mean"),
        pinball_p90=("pinball_p90", "mean") if has_pb90 else ("abs_err_p50", "mean"),
    )

    if has_y_true:
        denom = by_basin["mean_y"].replace(0, np.nan)
        by_basin["nmae_pct"] = (by_basin["mae_p50"] / denom) * 100.0
    else:
        by_basin["mean_y"] = np.nan
        by_basin["nmae_pct"] = np.nan

    if not has_pb10:
        by_basin["pinball_p10"] = np.nan
    if not has_pb90:
        by_basin["pinball_p90"] = np.nan

    by_basin["cov_gap_pp"] = by_basin["cov_p10_p90"] - 80.0
    by_basin = by_basin.sort_values("cov_gap_pp", ascending=True).reset_index(drop=True)

    by_month = (
        bt.groupby("month", as_index=False)
        .agg(
            n_obs=("abs_err_p50", "count"),
            mae_p50=("abs_err_p50", "mean"),
            rmse_p50=("sq_err_p50", lambda s: float(np.sqrt(np.mean(s)))),
            cov_p10_p90=("in_p10_p90", lambda s: float(np.mean(s) * 100.0)),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    by_month["cov_gap_pp"] = by_month["cov_p10_p90"] - 80.0

    return by_basin, by_month


def main() -> None:
    st.title("Pronóstico Probabilístico de Aportes Hídricos al SIN (2027)")
    st.caption(
        "Análisis por cuenca/río, agregación del sistema, bandas cuantílicas (P10–P90), "
        "escenarios ONI y auditoría histórica del backtest."
    )

    with st.sidebar:
        st.header("Configuración")
        processed_dir = st.text_input("Carpeta de salidas", value="data/processed")
        oni_path = st.text_input(
            "CSV escenarios ONI 2027", value="data/external/oni_scenarios_2027.csv"
        )

    df_fc = load_processed_forecasts(processed_dir)
    df_bt = load_processed_backtest(processed_dir)
    df_oni = load_scenarios(oni_path)

    if df_fc.empty:
        st.warning(
            "No se encontraron archivos `forecast_2027_<escenario>.parquet` en `data/processed/`. "
            "Ejecuta primero `python main.py ...` para generar los pronósticos."
        )
        return

    scenarios = sorted(df_fc["scenario"].unique().tolist())
    basins = sorted(df_fc["basin_id"].unique().tolist())
    df_agg = build_system_aggregate(df_fc)

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        selected_basin = st.selectbox("Río / Cuenca", options=basins)
    with col_f2:
        selected_scenario = st.selectbox("Escenario detallado", options=scenarios)
    with col_f3:
        compare_quantile = st.selectbox(
            "Cuantil para comparar escenarios",
            options=["p50_gwh_dia", "p10_gwh_dia", "p90_gwh_dia"],
            format_func=lambda q: {
                "p50_gwh_dia": "P50 (Mediana)",
                "p10_gwh_dia": "P10 (Escenario seco / cola baja)",
                "p90_gwh_dia": "P90 (Escenario húmedo / cola alta)",
            }[q],
        )

    tab_cuenca, tab_sistema, tab_auditoria = st.tabs(
        ["Por Cuenca", "Agregación del Sistema (SIN)", "Auditoría del Backtest"]
    )

    # ------------------------------------------------------------------
    # TAB 1: VISTA POR CUENCA
    # ------------------------------------------------------------------
    with tab_cuenca:
        sub_fc = (
            df_fc[(df_fc["scenario"] == selected_scenario) & (df_fc["basin_id"] == selected_basin)]
            .sort_values("month_start")
            .copy()
        )

        k1, k2, k3 = st.columns(3)
        k1.metric("Promedio anual P50 (GWh/día)", f"{sub_fc['p50_gwh_dia'].mean():.2f}")
        k2.metric("Mínimo mensual P10 (GWh/día)", f"{sub_fc['p10_gwh_dia'].min():.2f}")
        k3.metric("Máximo mensual P90 (GWh/día)", f"{sub_fc['p90_gwh_dia'].max():.2f}")

        st.subheader(f"Banda cuantílica 2027 — {selected_basin} ({selected_scenario})")
        st.line_chart(
            sub_fc.set_index("month_start")[["p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]]
        )

        st.subheader(f"Comparación entre escenarios ({compare_quantile}) — {selected_basin}")
        sub_all_scen = df_fc[df_fc["basin_id"] == selected_basin].sort_values("month_start")
        multi_pivot = sub_all_scen.pivot(
            index="month_start", columns="scenario", values=compare_quantile
        )
        st.line_chart(multi_pivot)

        if not df_oni.empty and "scenario" in df_oni.columns:
            st.subheader("Trayectoria exógena de ONI (°C) por escenario")
            oni_pivot = df_oni.pivot(index="month_start", columns="scenario", values="oni")
            st.line_chart(oni_pivot)

        st.subheader("Tabla mensual de cuantiles y descarga CSV")
        table_df = sub_fc[
            ["scenario", "basin_id", "month_start", "p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]
        ].assign(month_start=lambda d: d["month_start"].dt.strftime("%Y-%m"))
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        csv_bytes = table_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Descargar CSV ({selected_basin} - {selected_scenario})",
            data=csv_bytes,
            file_name=f"pronostico_2027_{selected_basin}_{selected_scenario}.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 2: AGREGACIÓN DEL SISTEMA (TOTAL SIN)
    # ------------------------------------------------------------------
    with tab_sistema:
        sub_agg = df_agg[df_agg["scenario"] == selected_scenario].sort_values("month_start").copy()

        s1, s2, s3 = st.columns(3)
        s1.metric("Promedio anual SIN P50 (GWh/día)", f"{sub_agg['p50_gwh_dia'].mean():.2f}")
        s2.metric("Mínimo mensual SIN P10 (GWh/día)", f"{sub_agg['p10_gwh_dia'].min():.2f}")
        s3.metric("Máximo mensual SIN P90 (GWh/día)", f"{sub_agg['p90_gwh_dia'].max():.2f}")

        st.subheader(f"Banda cuantílica agregada del sistema 2027 ({selected_scenario})")
        st.caption(
            f"Suma de {len(basins)} cuencas disponibles para el escenario `{selected_scenario}`."
        )
        st.line_chart(
            sub_agg.set_index("month_start")[["p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]]
        )

        st.subheader(f"Comparación del sistema entre escenarios ({compare_quantile})")
        agg_pivot = df_agg.pivot(
            index="month_start", columns="scenario", values=compare_quantile
        )
        st.line_chart(agg_pivot)

        st.subheader("Tabla mensual agregada del sistema y descarga CSV")
        agg_table = sub_agg[
            ["scenario", "month_start", "p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]
        ].assign(month_start=lambda d: d["month_start"].dt.strftime("%Y-%m"))
        st.dataframe(agg_table, use_container_width=True, hide_index=True)

        agg_csv = agg_table.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Descargar CSV agregado SIN ({selected_scenario})",
            data=agg_csv,
            file_name=f"pronostico_2027_SIN_{selected_scenario}.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 3: AUDITORÍA DEL BACKTEST
    # ------------------------------------------------------------------
    with tab_auditoria:
        if df_bt.empty:
            st.info("No se encontraron archivos `backtest_*.parquet` en la carpeta seleccionada.")
            return

        st.subheader(f"Desempeño histórico en {selected_basin} ({selected_scenario})")
        sub_bt = df_bt[
            (df_bt["scenario"] == selected_scenario) & (df_bt["basin_id"] == selected_basin)
        ]
        if sub_bt.empty:
            sub_bt = df_bt[df_bt["basin_id"] == selected_basin]

        if not sub_bt.empty:
            mae = float(sub_bt["abs_err_p50"].mean())
            rmse = float(np.sqrt(sub_bt["sq_err_p50"].mean()))
            cov80 = float(sub_bt["in_p10_p90"].mean() * 100.0)
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE P50 (GWh/día)", f"{mae:.2f}")
            m2.metric("RMSE P50 (GWh/día)", f"{rmse:.2f}")
            m3.metric("Cobertura P10–P90 (%)", f"{cov80:.1f}%")

        # Usamos una copia del escenario seleccionado (o todo el backtest si no coincide) para la auditoría global
        bt_scope = df_bt[df_bt["scenario"] == selected_scenario]
        if bt_scope.empty:
            bt_scope = df_bt

        by_basin, by_month = build_audit_tables(bt_scope)

        g1, g2, g3 = st.columns(3)
        g1.metric("MAE P50 global (GWh/día)", f"{bt_scope['abs_err_p50'].mean():.2f}")
        g2.metric("RMSE P50 global (GWh/día)", f"{np.sqrt(bt_scope['sq_err_p50'].mean()):.2f}")
        g3.metric("Cobertura P10–P90 global (%)", f"{bt_scope['in_p10_p90'].mean() * 100.0:.1f}%")

        st.subheader("Auditoría por cuenca (ordenada por desviación de cobertura frente al 80%)")
        st.dataframe(
            by_basin.round(
                {
                    "mean_y": 2,
                    "mae_p50": 2,
                    "rmse_p50": 2,
                    "cov_p10_p90": 2,
                    "pinball_p10": 3,
                    "pinball_p90": 3,
                    "nmae_pct": 2,
                    "cov_gap_pp": 2,
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Auditoría por mes calendario")
        st.line_chart(by_month.set_index("month")[["cov_p10_p90"]])
        st.dataframe(
            by_month.round(
                {
                    "mae_p50": 2,
                    "rmse_p50": 2,
                    "cov_p10_p90": 2,
                    "cov_gap_pp": 2,
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
