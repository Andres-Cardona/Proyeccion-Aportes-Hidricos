from __future__ import annotations

import numpy as np
import pandas as pd
from pygam import GAM, s, te

FEATURE_COLS: list[str] = [
    "month",
    "aporte_lag_1",
    "aporte_lag_12",
    "aporte_roll_3m",
    "oni_lag_1",
    "oni_lag_3",
    "oni_diff_1m",
    "oni_x_sin1",
]


def build_monthly_features(
    df_daily: pd.DataFrame,
    df_oni: pd.DataFrame,
    date_col: str = "Date",
    basin_col: str = "Name",
    val_col: str = "Value",
) -> pd.DataFrame:
    """Agrega aportes diarios a escala mensual por río y construye rezagos y señales ENOS."""
    df = df_daily.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce") / 1e6
    df = df.dropna(subset=[date_col, basin_col, val_col])

    df["month_start"] = df[date_col].dt.to_period("M").dt.to_timestamp()

    monthly = (
        df.groupby(["month_start", basin_col], as_index=False)[val_col]
        .mean()
        .rename(columns={val_col: "aporte_gwh_dia"})
        .sort_values([basin_col, "month_start"])
    )

    oni = df_oni[["month_start", "oni"]].copy()
    oni["month_start"] = pd.to_datetime(oni["month_start"]).dt.to_period("M").dt.to_timestamp()
    monthly = monthly.merge(oni, on="month_start", how="left")

    m = monthly["month_start"].dt.month
    monthly["month"] = m
    monthly["sin_1"] = np.sin(2 * np.pi * m / 12.0)
    monthly["cos_1"] = np.cos(2 * np.pi * m / 12.0)

    g = monthly.groupby(basin_col)
    for lag in [1, 2, 3, 6, 12]:
        monthly[f"aporte_lag_{lag}"] = g["aporte_gwh_dia"].shift(lag)
        monthly[f"oni_lag_{lag}"] = g["oni"].shift(lag)

    monthly["aporte_roll_3m"] = g["aporte_gwh_dia"].transform(
        lambda s_val: s_val.shift(1).rolling(3, min_periods=2).mean()
    )
    monthly["oni_diff_1m"] = monthly["oni_lag_1"] - monthly["oni_lag_2"]
    monthly["oni_x_sin1"] = monthly["oni_lag_1"] * monthly["sin_1"]

    return monthly


def fit_basin_gam(train_df: pd.DataFrame) -> GAM:
    """Ajusta un GAM con estacionalidad, rezagos de aporte y señal rezagada de El Niño."""
    X = train_df[FEATURE_COLS].to_numpy()
    y = train_df["aporte_gwh_dia"].to_numpy()

    terms = (
        s(0, n_splines=12, spline_order=3)
        + s(1, n_splines=10)
        + s(2, n_splines=8)
        + s(3, n_splines=8)
        + s(4, n_splines=8)
        + s(5, n_splines=8)
        + s(6, n_splines=6)
        + te(1, 4)
    )
    return GAM(terms).fit(X, y)

