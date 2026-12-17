import numpy as np
import pandas as pd

from src.features import build_monthly_features


def test_lag_does_not_leak_current_month() -> None:
    dates = pd.date_range("2024-01-01", "2024-04-30", freq="D")
    df_daily = pd.DataFrame({
        "Date": dates,
        "Name": "RIO_TEST",
        "Value": np.arange(1, len(dates) + 1, dtype=float),
    })
    df_oni = pd.DataFrame({
        "month_start": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
        "oni": [0.2, 0.5, 0.8, 1.0],
    })

    out = build_monthly_features(df_daily, df_oni).sort_values("month_start").reset_index(drop=True)
    feb_row = out[out["month_start"] == "2024-02-01"].iloc[0]
    jan_val = out[out["month_start"] == "2024-01-01"].iloc[0]["aporte_gwh_dia"]

    assert np.isclose(feb_row["aporte_lag_1"], jan_val)
    assert np.isclose(feb_row["oni_lag_1"], 0.2)
