from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FEATURE_COLS, fit_basin_gam


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def rolling_backtest_basin(
    panel_df: pd.DataFrame,
    basin_id: str,
    basin_col: str = "Name",
    min_train_months: int = 84,
    horizon_months: int = 12,
    n_boot: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """Evalúa pronósticos recursivos en bloques de horizonte fijo con bootstrap vectorizado."""
    rng = np.random.default_rng(seed)
    sub = (
        panel_df[panel_df[basin_col] == basin_id]
        .sort_values("month_start")
        .dropna(subset=FEATURE_COLS + ["aporte_gwh_dia", "oni"])
        .reset_index(drop=True)
    )

    records: list[dict] = []
    max_start = len(sub) - horizon_months
    if max_start < min_train_months:
        return pd.DataFrame(records)

    all_y = sub["aporte_gwh_dia"].to_numpy(dtype=float)
    all_oni = sub["oni"].to_numpy(dtype=float)
    all_months = sub["month"].to_numpy(dtype=int)
    all_dates = sub["month_start"].tolist()

    for cutoff in range(min_train_months, max_start + 1, horizon_months):
        train_df = sub.iloc[:cutoff]
        n_steps = min(horizon_months, len(sub) - cutoff)

        gam = fit_basin_gam(train_df)
        train_pred = np.asarray(gam.predict(train_df[FEATURE_COLS].to_numpy(dtype=float)), dtype=float)
        residuals = train_df["aporte_gwh_dia"].to_numpy(dtype=float) - train_pred
        if len(residuals) == 0:
            residuals = np.array([0.0], dtype=float)

        # Matriz de trayectorias simuladas: filas = réplicas bootstrap, columnas = historial + horizonte
        sim_y = np.tile(all_y[: cutoff + n_steps], (n_boot, 1))
        draws = np.zeros((n_boot, n_steps), dtype=float)

        for step_i in range(n_steps):
            idx = cutoff + step_i
            m_val = all_months[idx]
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
            draws[:, step_i] = y_sim

        y_true = all_y[cutoff : cutoff + n_steps]
        p10 = np.percentile(draws, 10, axis=0)
        p50 = np.percentile(draws, 50, axis=0)
        p90 = np.percentile(draws, 90, axis=0)

        for i in range(n_steps):
            dt_val = all_dates[cutoff + i]
            records.append({
                "basin_id": basin_id,
                "month_start": dt_val,
                "y_true": y_true[i],
                "p10": p10[i],
                "p50": p50[i],
                "p90": p90[i],
                "abs_err_p50": abs(y_true[i] - p50[i]),
                "sq_err_p50": (y_true[i] - p50[i]) ** 2,
                "in_p10_p90": float(p10[i] <= y_true[i] <= p90[i]),
                "pinball_p10": pinball_loss(np.array([y_true[i]]), np.array([p10[i]]), 0.10),
                "pinball_p90": pinball_loss(np.array([y_true[i]]), np.array([p90[i]]), 0.90),
            })

    return pd.DataFrame(records)