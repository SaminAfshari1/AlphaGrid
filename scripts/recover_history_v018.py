"""AlphaGrid v0.18: recover PRE-APRIL-2023 hourly full-OHLCV Binance spot data.

No trading, no hidden forward filling, no access to the original reserved holdout.
This tool caches raw monthly ZIPs (each paired with SHA-256), records missing or
invalid months and exports only contiguous ten-asset segments. Existing CSVs
and reports are left unchanged.

Run from the AlphaGrid project root:
  python scripts/recover_history_v018.py
  python scripts/recover_history_v018.py --offline
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from alphagrid.binance import (BinanceDataError, MAX_ZIP_BYTES,
                               archive_url, month_range, parse_monthly_zip)
from alphagrid.portfolio import make_multi_dataset

SYMBOLS = ("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "LINK", "AVAX", "DOT", "DOGE")
FIRST = "2021-01"
LAST = "2023-03"  # Never overlap original April 2023–December 2025 block.


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def retrieve(symbol: str, month: str, cache: Path, offline: bool) -> tuple[bytes | None, str]:
    path = cache / f"{symbol}USDT-1h-{month}.zip"
    metadata = path.with_suffix(".zip.sha256")
    if path.exists():
        if not metadata.exists():
            raise RuntimeError(f"Unverified cache file {path}; delete it to redownload")
        data = path.read_bytes()
        if len(data) > MAX_ZIP_BYTES or sha256(data) != metadata.read_text().strip():
            raise RuntimeError(f"Cached data hash mismatch: {path}")
        return data, "cached"
    if offline:
        return None, "uncached"
    url = archive_url(f"{symbol}USDT", month)
    request = Request(url, headers={"User-Agent": "AlphaGrid-research-v018/1.0"})
    try:
        with urlopen(request, timeout=45) as r:
            data = r.read(MAX_ZIP_BYTES + 1)
    except HTTPError as exc:
        if exc.code == 404:
            return None, "HTTP 404: archive unavailable"
        raise RuntimeError(f"HTTP error for {url}: {exc}") from exc
    except (URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(f"Network error for {url}: {exc}; rerun to resume cached months") from exc
    if len(data) > MAX_ZIP_BYTES:
        return None, "archive exceeds size limit"
    tmp = path.with_suffix(".zip.part")
    tmp.write_bytes(data)
    tmp.replace(path)
    metadata.write_text(sha256(data) + "\n", encoding="utf-8")
    return data, "downloaded"


def save_segment(segment_months: list[str], frames: dict[tuple[str, str], pd.DataFrame],
                 output: Path, number: int) -> dict:
    per_asset = {}
    time_ref = None
    for symbol in SYMBOLS:
        frame = pd.concat([frames[(symbol, m)] for m in segment_months], ignore_index=True)
        if frame["timestamp"].duplicated().any() or not frame["timestamp"].is_monotonic_increasing:
            raise ValueError(f"Bad time order for {symbol}")
        if not frame["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
            raise ValueError(f"Gap inside common segment {symbol}")
        if time_ref is None:
            time_ref = frame["timestamp"]
        elif not frame["timestamp"].equals(time_ref):
            raise ValueError(f"Timestamp mismatch for {symbol} in common segment")
        per_asset[symbol] = frame

    if len(time_ref) < 120:
        raise ValueError("Segment shorter than 120 candles")
    folder = output / f"segment_{number:03d}_{segment_months[0]}_to_{segment_months[-1]}"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing historical segment: {folder}")
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for symbol, frame in per_asset.items():
        path = folder / f"{symbol.lower()}_ohlcv.csv"
        body = frame.to_csv(index=False)
        path.write_text(body, encoding="utf-8", newline="")
        hashes[symbol] = sha256(body.encode("utf-8"))
    # Validate complete feature computation after writing.
    prices = pd.DataFrame({"timestamp": time_ref})
    for symbol, frame in per_asset.items():
        prices[symbol] = frame["close"].to_numpy()
        for col in frame.columns:
            if col not in ("timestamp", "close"):
                prices[f"{symbol}__{col}"] = frame[col].to_numpy()
    dataset = make_multi_dataset(prices, frequency="hourly", feature_set="advanced")
    assert dataset.features.shape[2] == 40
    assert np.isfinite(dataset.features).all()
    return {
        "directory": str(folder),
        "first_month": segment_months[0],
        "last_month": segment_months[-1],
        "months": segment_months,
        "candles_per_asset": len(time_ref),
        "advanced_feature_observations": len(dataset.timestamp),
        "first_timestamp": str(time_ref.iloc[0]),
        "last_timestamp": str(time_ref.iloc[-1]),
        "csv_sha256": hashes,
        "usable_for_8000_1500_1500_window": len(dataset.timestamp) >= 11000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use verified cached archives only")
    args = parser.parse_args()
    cache = Path("data/historical_cache_v018")
    output = Path("data/historical_segments_v018")
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "recovery_report.json"
    if report_path.exists():
        raise FileExistsError(f"Report already exists: {report_path}; preserve or rename previous run first")

    months = month_range(FIRST, LAST)
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    records = []
    for month in months:
        for symbol in SYMBOLS:
            print(f"{symbol:5} {month}: ", end="", flush=True)
            raw, status = retrieve(symbol, month, cache, args.offline)
            row = {"symbol": symbol, "month": month, "download_status": status,
                   "url": archive_url(f"{symbol}USDT", month)}
            if raw is None:
                row["status"] = "unavailable"
                print(status)
            else:
                row["archive_sha256"] = sha256(raw)
                try:
                    frame = parse_monthly_zip(raw, symbol=f"{symbol}USDT", month=month, full=True)
                except (BinanceDataError, ValueError, OverflowError) as exc:
                    row["status"] = "invalid"
                    row["reason"] = str(exc)
                    print(f"INVALID: {exc}")
                else:
                    frames[symbol, month] = frame
                    row["status"] = "valid"
                    row["candles"] = len(frame)
                    print(f"OK {len(frame)}")
            records.append(row)

    common = [m for m in months if all((s, m) in frames for s in SYMBOLS)]
    segments: list[list[str]] = []
    for m in common:
        if not segments or pd.Period(m, freq="M") != pd.Period(segments[-1][-1], freq="M") + 1:
            segments.append([m])
        else:
            segments[-1].append(m)

    segment_reports = []
    for i, months_in_seg in enumerate(segments, 1):
        segment_reports.append(save_segment(months_in_seg, frames, output, i))

    report = {
        "schema": "alphagrid-v018-historical-monthly-recovery-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "2021-01 through 2023-03 only; existing 2023-04 onward and reserved holdout untouched",
        "assets": list(SYMBOLS),
        "source": "Binance Vision spot monthly USDT hourly klines; complete months strictly validated",
        "records": records,
        "common_valid_months": common,
        "segments": segment_reports,
        "limitations": ["No missing data are interpolated or forward-filled",
                        "A segment requires a complete valid month for all ten assets",
                        "Older or delisted/missing Binance symbols may limit common ten-asset coverage",
                        "Do not concatenate separate segments across missing dates",
                        "Old periods previously explored are not an untouched holdout"],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(records).to_csv(output / "archive_audit.csv", index=False)
    pd.DataFrame([{k: v for k, v in x.items() if k not in ("months", "csv_sha256")}
                  for x in segment_reports]).to_csv(output / "segments.csv", index=False)
    print(f"\nValid complete months shared by all ten assets: {len(common)}/{len(months)}")
    for s in segment_reports:
        print(f"{s['directory']}: {s['candles_per_asset']} bars per asset, "
              f"{s['advanced_feature_observations']} advanced observations")
    print("Report:", report_path)
    if not segment_reports:
        print("No complete ten-asset historical segment found. Inspect archive_audit.csv; "
              "do not fill gaps or discard the audit.")


if __name__ == "__main__":
    main()
