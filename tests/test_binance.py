import csv
import hashlib
import io
import zipfile

import pandas as pd
import pytest

from alphagrid.binance import (BinanceDataError, archive_url, month_range,
                               parse_monthly_zip, save_binance_monthly)


def make_zip(symbol='BTCUSDT', month='2024-01', rows=None, use_header=False):
    start = pd.Timestamp(f'{month}-01', tz='UTC')
    next_start = start + pd.offsets.MonthBegin(1)
    unit = 1_000 if month < '2025-01' else 1_000_000
    candles = []
    for i, timestamp in enumerate(pd.date_range(start, next_start, freq='h', inclusive='left')):
        t = int(timestamp.timestamp() * unit)
        candles.append([t, 100, 105, 99, 100 + i * 0.01, 2,
                        t + 3600*unit - 1, 1, 1, 1, 1, 0])
    if rows is not None:
        candles = rows
    content = io.StringIO()
    writer = csv.writer(content)
    if use_header:
        writer.writerow(['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
                         'quote_volume', 'trades', 'taker_volume', 'taker_quote', 'ignore'])
    writer.writerows(candles)
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f'{symbol}-1h-{month}.csv', content.getvalue())
    return out.getvalue()


def test_parse_pre2025_milliseconds():
    df = parse_monthly_zip(make_zip(), symbol='BTCUSDT', month='2024-01')
    assert len(df) == 744
    assert df.iloc[0]['timestamp'] == pd.Timestamp('2024-01-01', tz='UTC')
    assert df.iloc[-1]['timestamp'] == pd.Timestamp('2024-01-31 23:00', tz='UTC')


def test_parse_post2025_microseconds_and_optional_header():
    df = parse_monthly_zip(make_zip(month='2025-02', use_header=True), symbol='BTCUSDT', month='2025-02')
    assert len(df) == 672
    assert df.iloc[-1]['timestamp'] == pd.Timestamp('2025-02-28 23:00', tz='UTC')


def test_invalid_timestamp_unit_fails():
    content = make_zip(month='2024-01')
    # Repack 2024 millisecond candles under a 2025 month filename.
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read('BTCUSDT-1h-2024-01.csv')
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('BTCUSDT-1h-2025-01.csv', raw)
    with pytest.raises(BinanceDataError):
        parse_monthly_zip(out.getvalue(), symbol='BTCUSDT', month='2025-01')


def test_validation_rejects_zip_member_traversal():
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as z:
        z.writestr('../evil.csv', 'not safe')
    with pytest.raises(BinanceDataError):
        parse_monthly_zip(output.getvalue(), symbol='BTCUSDT', month='2024-01')


def test_validate_range_and_symbol():
    assert month_range('2024-01', '2024-02') == ['2024-01', '2024-02']
    with pytest.raises(ValueError):
        month_range('2024-02', '2024-01')
    with pytest.raises(ValueError):
        month_range('2022-01', '2026-12')
    with pytest.raises(ValueError):
        archive_url('BTC/USD', '2024-01')


def test_save_multiple_months_and_provenance(tmp_path):
    source = {month:make_zip(month=month) for month in ['2024-01', '2024-02']}
    output = tmp_path / 'prices.csv'
    info = save_binance_monthly(output,symbol='BTCUSDT',start='2024-01',end='2024-02',
                                fetch_bytes=lambda url: source[url[-11:-4]])
    assert info['observations'] == 744 + 696
    assert info['csv_sha256'] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert output.with_name(output.name+'.meta.json').exists()
    with pytest.raises(FileExistsError):
        save_binance_monthly(output,symbol='BTCUSDT',start='2024-01',end='2024-02',
                             fetch_bytes=lambda url: source[url[-11:-4]])


def test_corrupt_zip_rejected():
    with pytest.raises(BinanceDataError):
        parse_monthly_zip(b'not-a-zip',symbol='BTCUSDT',month='2024-02')
