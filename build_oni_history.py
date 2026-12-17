from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

SEAS_TO_MONTH: dict[str, int] = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convierte la tabla ONI de NOAA CPC a data/external/oni_history.csv."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=NOAA_ONI_URL,
        help="Ruta local a oni.ascii.txt o URL oficial de NOAA CPC.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/external/oni_history.csv",
        help="Archivo CSV de salida.",
    )
    parser.add_argument(
        "--start-month",
        type=str,
        default="2014-01-01",
        help="Mes inicial a conservar (YYYY-MM-DD).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.source, sep=r"\s+", engine="python")
    df.columns = [c.strip().upper() for c in df.columns]

    required = {"SEAS", "YR", "ANOM"}
    if not required.issubset(df.columns):
        raise ValueError(f"Columnas esperadas {required}, encontradas: {list(df.columns)}")

    df["SEAS"] = df["SEAS"].str.strip().str.upper()
    df["month"] = df["SEAS"].map(SEAS_TO_MONTH)
    df = df.dropna(subset=["month"]).copy()

    df["YR"] = pd.to_numeric(df["YR"], errors="coerce").astype("Int64")
    df["oni"] = pd.to_numeric(df["ANOM"], errors="coerce")
    df = df.dropna(subset=["YR", "month", "oni"]).copy()

    df["month_start"] = pd.to_datetime(
        dict(year=df["YR"].astype(int), month=df["month"].astype(int), day=1)
    )

    out_df = (
        df[df["month_start"] >= pd.to_datetime(args.start_month)][["month_start", "oni"]]
        .sort_values("month_start")
        .drop_duplicates(subset=["month_start"], keep="last")
        .copy()
    )
    out_df["month_start"] = out_df["month_start"].dt.strftime("%Y-%m-%d")
    out_df["oni"] = out_df["oni"].round(2)

    out_df.to_csv(out_path, index=False)
    print(f"Generado {out_path} con {len(out_df)} filas ({out_df['month_start'].min()} a {out_df['month_start'].max()}).")


if __name__ == "__main__":
    main()
