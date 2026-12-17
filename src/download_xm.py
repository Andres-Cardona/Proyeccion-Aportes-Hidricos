from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from pydataxm import pydataxm


class XMBatchDownloader:
    """Descarga series diarias de XM en ventanas acotadas con caché en Parquet."""

    def __init__(self, cache_dir: str = "data/raw_xm", sleep_sec: float = 0.5) -> None:
        self.api = pydataxm.ReadDB()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_sec = sleep_sec

    def find_river_inflow_metric_id(self, keyword: str = "Apor") -> str:
        """Localiza el metric_id asociado a aportes por río en el catálogo de XM."""
        collections = self.api.get_collections()
        matches = collections[
            collections["MetricName"].str.contains(keyword, case=False, na=False)
        ]
        if matches.empty:
            raise ValueError(f"No se encontraron métricas con '{keyword}'.")
        print(matches[["MetricId", "MetricName", "Entity"]].head(10).to_string(index=False))
        river_matches = matches[
            matches["MetricName"].str.contains("Río|Rio", case=False, na=False)
        ]
        row = river_matches.iloc[0] if not river_matches.empty else matches.iloc[0]
        return str(row["MetricId"])

    @staticmethod
    def _date_chunks(start: date, end: date, step_days: int = 28) -> list[tuple[date, date]]:
        chunks: list[tuple[date, date]] = []
        current = start
        while current <= end:
            chunk_end = min(current + timedelta(days=step_days - 1), end)
            chunks.append((current, chunk_end))
            current = chunk_end + timedelta(days=1)
        return chunks

    def fetch_daily_series(
        self,
        metric_id: str,
        entity: str,
        start_date: str,
        end_date: str,
        step_days: int = 28,
        max_retries: int = 3,
    ) -> pd.DataFrame:
        cache_file = self.cache_dir / f"{metric_id}_{entity}_{start_date}_{end_date}.parquet"
        if cache_file.exists():
            return pd.read_parquet(cache_file)

        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        frames: list[pd.DataFrame] = []

        for d0, d1 in self._date_chunks(start, end, step_days=step_days):
            for attempt in range(1, max_retries + 1):
                try:
                    df_chunk = self.api.request_data(
                        metric_id,
                        entity,
                        d0.isoformat(),
                        d1.isoformat(),
                    )
                    if df_chunk is not None and not df_chunk.empty:
                        frames.append(df_chunk)
                    break
                except Exception as exc:
                    if attempt == max_retries:
                        raise RuntimeError(
                            f"Fallo definitivo en lote {d0}..{d1}: {exc}"
                        ) from exc
                    time.sleep(self.sleep_sec * (2**attempt))
            time.sleep(self.sleep_sec)

        if not frames:
            return pd.DataFrame()

        out = pd.concat(frames, ignore_index=True).drop_duplicates()
        out.to_parquet(cache_file, index=False)
        return out
