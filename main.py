from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.backtest import rolling_backtest_basin
from src.download_xm import XMBatchDownloader
from src.features import FEATURE_COLS, build_monthly_features
from src.forecast_2027 import forecast_2027_basin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline de pronóstico probabilístico de aportes hídricos al SIN (2027)."
    )
    parser.add_argument("--metric-id", type=str, required=True, help="ID de métrica en XM (pydataxm).")
    parser.add_argument("--entity", type=str, default="Rio", help="Entidad en XM (p. ej. Rio).")
    parser.add_argument("--start-date", type=str, default="2015-01-01", help="Fecha inicial YYYY-MM-DD.")
    parser.add_argument("--end-date", type=str, default="2026-11-30", help="Fecha final YYYY-MM-DD.")
    parser.add_argument(
        "--oni-history-csv",
        type=str,
        default="data/external/oni_history.csv",
        help="CSV histórico con columnas month_start,oni.",
    )
    parser.add_argument(
        "--oni-2027-csv",
        type=str,
        default="data/external/oni_scenarios_2027.csv",
        help="CSV con escenarios 2027 y columnas month_start,scenario,oni.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Carpeta de salida para métricas y pronósticos.",
    )
    parser.add_argument("--n-boot", type=int, default=250, help="Número de réplicas bootstrap.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    downloader = XMBatchDownloader()
    df_daily = downloader.fetch_daily_series(
        metric_id=args.metric_id,
        entity=args.entity,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    if df_daily.empty:
        raise RuntimeError("No se obtuvieron datos diarios desde XM. Revisa metric-id y fechas.")

    oni_hist = pd.read_csv(args.oni_history_csv)
    oni_2027 = pd.read_csv(args.oni_2027_csv)

    # 1. Panel histórico y backtest una sola vez por cuenca (evita repetirlo por escenario)
    hist_panel = build_monthly_features(df_daily, oni_hist)

    min_rows = 24  # ajustable
    basins = []
    for basin in sorted(hist_panel["Name"].dropna().unique().tolist()):
        n = len(
            hist_panel[hist_panel["Name"] == basin].dropna(
                subset=FEATURE_COLS + ["aporte_gwh_dia", "oni"]
            )
        )
        if n >= min_rows:
            basins.append(basin)
        else:
            print(f"Saltando cuenca sin historial suficiente: {basin} ({n} filas)")

    backtest_frames = []
    for basin in basins:
        bt = rolling_backtest_basin(
            hist_panel,
            basin_id=basin,
            basin_col="Name",
            n_boot=args.n_boot,
        )
        if not bt.empty:
            backtest_frames.append(bt)


    bt_all = pd.concat(backtest_frames, ignore_index=True) if backtest_frames else pd.DataFrame()

    # 2. Pronóstico 2027 por escenario
    for scen_name, scen_df in oni_2027.groupby("scenario"):
        combined_oni = pd.concat(
            [oni_hist[["month_start", "oni"]], scen_df[["month_start", "oni"]]],
            ignore_index=True,
        )
        panel = build_monthly_features(df_daily, combined_oni)

        if not bt_all.empty:
            bt_scen = bt_all.copy()
            bt_scen["scenario"] = scen_name
            bt_scen.to_parquet(out_dir / f"backtest_{scen_name}.parquet", index=False)

        forecast_frames = []
        for basin in basins:
            fc = forecast_2027_basin(
                panel_df=panel,
                oni_2027_df=scen_df,
                basin_id=basin,
                scenario_name=scen_name,
                basin_col="Name",
                n_boot=args.n_boot,
            )
            forecast_frames.append(fc)


        if forecast_frames:
            fc_all = pd.concat(forecast_frames, ignore_index=True)
            fc_all.to_parquet(out_dir / f"forecast_2027_{scen_name}.parquet", index=False)

            agg = (
                fc_all.groupby(["scenario", "month_start"], as_index=False)[
                    ["p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]
                ]
                .sum()
            )
            agg.to_csv(out_dir / f"forecast_2027_agregado_{scen_name}.csv", index=False)

    print(f"Proceso completado. Resultados guardados en: {out_dir}")


if __name__ == "__main__":
    main()
