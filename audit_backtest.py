from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def audit_backtest(parquet_path: str | Path) -> None:
    df = pd.read_parquet(parquet_path)
    df["month_start"] = pd.to_datetime(df["month_start"])
    df["month"] = df["month_start"].dt.month

    # 1. Resumen por cuenca (incluye MAE normalizado para comparar ríos grandes vs. pequeños)
    by_basin = (
        df.groupby("basin_id", as_index=False)
        .agg(
            n_obs=("y_true", "count"),
            mean_y=("y_true", "mean"),
            mae_p50=("abs_err_p50", "mean"),
            rmse_p50=("sq_err_p50", lambda s: float(np.sqrt(np.mean(s)))),
            cov_p10_p90=("in_p10_p90", lambda s: float(np.mean(s) * 100.0)),
            pinball_p10=("pinball_p10", "mean"),
            pinball_p90=("pinball_p90", "mean"),
        )
    )
    by_basin["nmae_pct"] = (by_basin["mae_p50"] / by_basin["mean_y"].replace(0, np.nan)) * 100.0
    by_basin["cov_gap_pp"] = by_basin["cov_p10_p90"] - 80.0

    print("=== TOP 10 CUENCAS POR NMAE (%) ===")
    print(
        by_basin.sort_values("nmae_pct", ascending=False)
        .head(10)
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    print("\n=== TOP 10 CUENCAS CON COBERTURA MÁS ALEJADA DE 80% ===")
    print(
        by_basin.reindex(by_basin["cov_gap_pp"].abs().sort_values(ascending=False).index)
        .head(10)
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    # 2. Resumen por mes calendario (detecta estacionalidad del error)
    by_month = (
        df.groupby("month", as_index=False)
        .agg(
            n_obs=("y_true", "count"),
            mae_p50=("abs_err_p50", "mean"),
            rmse_p50=("sq_err_p50", lambda s: float(np.sqrt(np.mean(s)))),
            cov_p10_p90=("in_p10_p90", lambda s: float(np.mean(s) * 100.0)),
        )
    )
    print("\n=== MÉTRICAS POR MES CALENDARIO ===")
    print(by_month.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    # Todos los escenarios comparten el mismo backtest histórico
    files = sorted(Path("data/processed").glob("backtest_*.parquet"))
    if not files:
        raise FileNotFoundError("No se encontraron archivos backtest_*.parquet en data/processed")
    audit_backtest(files[0])
