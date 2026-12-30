"""Convert locally obtained, appropriately adjusted daily stock/ETF CSVs.

This is an offline CSV format adapter, not a data vendor or broker client.
The source licence, corporate-action adjustment, and price conventions
must be checked by the researcher prior to interpreting returns.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def import_daily_csv(input_path: Path, output_path: Path, *, date_column: str = "Date",
                     price_column: str = "Adj Close") -> dict:
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError("Output exists; refusing to replace a market dataset")
    raw = pd.read_csv(input_path)
    if date_column not in raw or price_column not in raw:
        raise ValueError(f"Input must contain '{date_column}' and '{price_column}' columns")
    dates = pd.to_datetime(raw[date_column], utc=True, errors="raise")
    close = pd.to_numeric(raw[price_column], errors="raise").to_numpy(dtype=float)
    if len(close) < 120 or np.any(~np.isfinite(close)) or np.any(close <= 0):
        raise ValueError("Need >=120 finite, positive adjusted close observations")
    if dates.duplicated().any():
        raise ValueError("Duplicate dates in source data")
    if not dates.is_monotonic_increasing:
        raise ValueError("Source dates must be sorted ascending; do not silently reorder")
    if not dates.dt.normalize().eq(dates).all():
        raise ValueError("Daily CSV must have calendar dates only, not intraday timestamps")
    gaps = dates.diff().dropna().dt.total_seconds() / 86400
    if not gaps.ge(1).all() or gaps.gt(7).any():
        raise ValueError("Unexpected gap over seven calendar days")
    frame = pd.DataFrame({"timestamp": dates, "close": close})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    result = {"source": str(input_path), "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
              "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
              "observations": len(frame), "price_column": price_column,
              "warning": "Verify source licence and whether this price column is split/dividend adjusted. Raw close generally cannot be compared directly across corporate actions."}
    (output_path.parent / (output_path.name+".meta.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
