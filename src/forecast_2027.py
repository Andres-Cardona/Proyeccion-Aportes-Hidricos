from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FEATURE_COLS, fit_basin_gam


def forecast_2027_basin(
    panel_df: pd.DataFrame,
    oni_2027_df: pd.DataFrame,
    basin_id: str,
    scenario_name: str = "base",
    basin_col: str = "Name",
    n_boot: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """Pronostica 2027-01 a 2027-12 con cuantiles P10, P50 y P90 mediante bootstrap vectorizado."""
    rng = np.random.default_rng(seed)

    hist = (
        panel_df[panel_df[basin_col] == basin_id]
        .sort_values("month_start")
        .dropna(subset=FEATURE_COLS + ["aporte_gwh_dia", "oni"])
        .copy()
    )

    if hist.empty:
        return pd.DataFrame(
            columns=["scenario", "basin_id", "month_start", "p10_gwh_dia", "p50_gwh_dia", "p90_gwh_dia"]
        )

    gam = fit_basin_gam(hist)
    hist_pred = np.asarray(gam.predict(hist[FEATURE_COLS].to_numpy(dtype=float)), dtype=float)
    residuals = hist["aporte_gwh_dia"].to_numpy(dtype=float) - hist_pred
    if len(residuals) == 0:
        residuals = np.array([0.0], dtype=float)

    oni_future = oni_2027_df[["month_start", "oni"]].copy()
    oni_future["month_start"] = (
        pd.to_datetime(oni_future["month_start"]).dt.to_period("M").dt.to_timestamp()
    )
    oni_future = oni_future.sort_values("month_start").drop_duplicates(
        subset=["month_start"], keep="last"
    )
    oni_future[basin_col] = basin_id
    oni_future["aporte_gwh_dia"] = np.nan

    sim_base = (
        pd.concat(
            [
                hist[["month_start", basin_col, "aporte_gwh_dia", "oni"]],
                oni_future[["month_start", basin_col, "aporte_gwh_dia", "oni"]],
            ],
            ignore_index=True,
        )
        .sort_values("month_start")
        .drop_duplicates(subset=["month_start"], keep="last")
        .reset_index(drop=True)
    )

    n_hist = len(hist)
    y_hist = hist["aporte_gwh_dia"].to_numpy(dtype=float)
    all_oni = sim_base["oni"].to_numpy(dtype=float)
    all_dates = pd.to_datetime(sim_base["month_start"])

    future_indices = [
        i for i, dt_val in enumerate(all_dates) if i >= n_hist and dt_val.year == 2027
    ]
    n_steps = len(future_indices)
    months_2027 = [all_dates.iloc[i] for i in future_indices]

    sim_y = np.tile(y_hist, (n_boot, 1))
    sim_y = np.hstack([sim_y, np.zeros((n_boot, len(sim_base) - n_hist), dtype=float)])
    draws = np.zeros((n_boot, n_steps), dtype=float)

    for step_idx, idx in enumerate(future_indices):
        m_val = int(all_dates.iloc[idx].month)
        sin1 = float(np.sin(2.0 * np.pi * m_val / 12.0))

        a_lag1 = sim_y[:, idx - 1]
        a_lag12 = sim_y[:, idx - 12] if idx >= 12 else a_lag1
        start_roll = max(0, idx - 3)
        a_roll3 = np.mean(sim_y[:, start_roll:idx], axis=1)

        oni_l1 = float(all_oni[idx - 1])
        oni_l2 = float(all_oni[idx - 2])
        oni_l3 = float(all_oni[idx - 3])

        x_batch = np.column_stack([
            np.full(n_boot, m_val, dtype=float),
            a_lag1,
            a_lag12,
            a_roll3,
            np.full(n_boot, oni_l1, dtype=float),
            np.full(n_boot, oni_l3, dtype=float),
            np.full(n_boot, oni_l1 - oni_l2, dtype=float),
            np.full(n_boot, oni_l1 * sin1, dtype=float),
        ])

        preds = np.asarray(gam.predict(x_batch), dtype=float)
        eps = rng.choice(residuals, size=n_boot, replace=True)
        y_sim = np.maximum(0.0, preds + eps)

        sim_y[:, idx] = y_sim
        draws[:, step_idx] = y_sim

    return pd.DataFrame({
        "scenario": scenario_name,
        "basin_id": basin_id,
        "month_start": months_2027,
        "p10_gwh_dia": np.percentile(draws, 10, axis=0),
        "p50_gwh_dia": np.percentile(draws, 50, axis=0),
        "p90_gwh_dia": np.percentile(draws, 90, axis=0),
    })