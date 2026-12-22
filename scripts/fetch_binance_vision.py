"""Survivorship-free Binance USDT-perp history from data.binance.vision (PIT rebuild, D49+).

The live API (fapi.binance.com) only serves symbols that trade TODAY -> the current
funding.csv / perp_close.csv universe is survivorship-biased. The public archive at
data.binance.vision retains FULL monthly kline + funding history for DELISTED perps
(LUNAUSDT through 2022-05, SRMUSDT, FTTUSDT, ...). This script:

  1. Discovers every USDT-margined perp that EVER existed via the S3 listing API
     (follows continuation tokens; union of the klines/ and fundingRate/ prefixes).
  2. Downloads all monthly 1d-kline zips and monthly funding-rate zips into
     data/binance_vision/{klines,funding}/<SYMBOL>/  (skips files already present,
     ~8 concurrent downloads, retries with backoff, atomic writes -> resumable).
  3. Builds tidy panels in data/binance_vision/:
       close_wide.csv       daily close       [date x symbol]
       dollarvol_wide.csv   close * volume    [date x symbol]
       funding_long.csv     per-event funding (symbol, funding_time, funding_rate)
       funding_daily_wide.csv  daily SUM of funding [date x symbol]  (same convention
                               as scripts/fetch_funding.py: resample('1D').sum())
  4. Integrity checks: LUNAUSDT must end 2022-05; BTCUSDT must span 2020-01 -> now;
     funding values spot-checked against data/funding_wide.csv on overlapping
     symbol-dates (reports max abs diff).

Only symbols ending in 'USDT' with no '_' (perps, not quarterly futures; not USDC/BUSD
pairs). Panels are RAW (no cleaning) — zero-volume placeholder handling is done
explicitly, and documented, in scripts/run_pit_rebuild.py.

Run:  ./.venv/bin/python scripts/fetch_binance_vision.py            # discover + download + build
      ./.venv/bin/python scripts/fetch_binance_vision.py --build-only   # rebuild panels from disk
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "binance_vision")
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
KLINE_PREFIX = "data/futures/um/monthly/klines/"
FUND_PREFIX = "data/futures/um/monthly/fundingRate/"
MAX_WORKERS = 8          # be polite
RETRIES = 4

KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


# ---------------------------------------------------------------- S3 helpers
_tls = threading.local()


def _session() -> requests.Session:
    """One requests.Session per worker thread -> TLS connection reuse (~5x faster than
    urllib's per-request handshake across 40k small files)."""
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
        _tls.s.headers["User-Agent"] = "quant-lab-pit-rebuild"
    return _tls.s


def _http_get(url: str, timeout: int = 60) -> bytes:
    last = None
    for i in range(RETRIES):
        try:
            r = _session().get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001 — retry any transient network error
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET failed after {RETRIES} tries: {url}: {last}")


def s3_list(prefix: str, delimiter: str = "/") -> tuple[list[str], list[str]]:
    """List one S3 prefix, following continuation tokens. Returns (keys, common_prefixes)."""
    keys, cps, token = [], [], None
    while True:
        q = {"delimiter": delimiter, "prefix": prefix, "list-type": "2", "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(_http_get(f"{S3}?{urllib.parse.urlencode(q)}").decode())
        keys += [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]
        cps += [p.find("s3:Prefix", NS).text for p in root.findall("s3:CommonPrefixes", NS)]
        trunc = root.find("s3:IsTruncated", NS)
        if trunc is None or trunc.text != "true":
            return keys, cps
        token = root.find("s3:NextContinuationToken", NS).text


def is_usdt_perp(sym: str) -> bool:
    """USDT-margined PERP: ends in USDT, no '_' (quarterlies are e.g. BTCUSDT_210625)."""
    return sym.endswith("USDT") and "_" not in sym


def discover_symbols() -> list[str]:
    _, kp = s3_list(KLINE_PREFIX)
    _, fp = s3_list(FUND_PREFIX)
    syms = {p.rstrip("/").split("/")[-1] for p in kp} | {p.rstrip("/").split("/")[-1] for p in fp}
    out = sorted(s for s in syms if is_usdt_perp(s))
    print(f"discovered {len(out)} USDT perps (of {len(syms)} listed symbols)")
    return out


def list_zip_keys(sym: str) -> dict:
    """All monthly zip keys for one symbol (klines 1d + funding). One S3 round-trip each."""
    kk, _ = s3_list(f"{KLINE_PREFIX}{sym}/1d/", delimiter="")
    fk, _ = s3_list(f"{FUND_PREFIX}{sym}/", delimiter="")
    return {"klines": [k for k in kk if k.endswith(".zip")],
            "funding": [k for k in fk if k.endswith(".zip")]}


# ---------------------------------------------------------------- download
def _local_path(key: str) -> str:
    sym, fname = key.split("/")[-3 if "/1d/" in key else -2], key.split("/")[-1]
    kind = "klines" if "/klines/" in key else "funding"
    return os.path.join(OUT, kind, sym, fname)


def download_one(key: str) -> str | None:
    """Download one zip if missing. Returns the key on FAILURE, None on success/skip."""
    dest = _local_path(key)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        data = _http_get(DL + urllib.parse.quote(key), timeout=120)
        zipfile.ZipFile(io.BytesIO(data)).testzip()      # corrupt-download guard
        tmp = dest + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)                            # atomic -> resumable
        return None
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED {key}: {e}", file=sys.stderr)
        return key


def fetch_all(refresh_manifest: bool = False) -> None:
    os.makedirs(OUT, exist_ok=True)
    man_path = os.path.join(OUT, "manifest.json")
    if os.path.exists(man_path) and not refresh_manifest:
        manifest = json.load(open(man_path))
        print(f"manifest cached: {len(manifest)} symbols (use --refresh-manifest to redo discovery)")
    else:
        symbols = discover_symbols()
        manifest = {}
        with cf.ThreadPoolExecutor(MAX_WORKERS) as ex:
            for sym, res in zip(symbols, ex.map(list_zip_keys, symbols)):
                manifest[sym] = res
        json.dump(manifest, open(man_path, "w"))
        print(f"manifest written: {len(manifest)} symbols")

    keys = [k for res in manifest.values() for lst in res.values() for k in lst]
    todo = [k for k in keys if not (os.path.exists(_local_path(k)) and os.path.getsize(_local_path(k)) > 0)]
    print(f"{len(keys)} monthly zips total; {len(keys) - len(todo)} already on disk; downloading {len(todo)}")
    failed = []
    with cf.ThreadPoolExecutor(MAX_WORKERS) as ex:
        for i, res in enumerate(ex.map(download_one, todo)):
            if res:
                failed.append(res)
            if (i + 1) % 2000 == 0:
                print(f"  ...{i + 1}/{len(todo)} done ({len(failed)} failed)")
    json.dump(failed, open(os.path.join(OUT, "failed_downloads.json"), "w"), indent=1)
    print(f"download pass complete: {len(todo) - len(failed)} ok, {len(failed)} failed "
          f"(listed in failed_downloads.json — rerun to retry)")


# ---------------------------------------------------------------- panels
def _read_zip_csv(path: str, n_cols: int) -> pd.DataFrame | None:
    try:
        with zipfile.ZipFile(path) as z:
            raw = z.read(z.namelist()[0])
    except Exception as e:  # noqa: BLE001
        print(f"  unreadable zip {path}: {e}", file=sys.stderr)
        return None
    first = raw.split(b"\n", 1)[0]
    header = 0 if not first.split(b",")[0].strip().isdigit() else None
    df = pd.read_csv(io.BytesIO(raw), header=header)
    if df.shape[1] < n_cols:
        return None
    df.columns = list(range(df.shape[1]))
    return df


def _to_dt(ts: pd.Series) -> pd.Series:
    """Binance timestamps are ms historically, MICROseconds in 2025+ files. Normalize."""
    ts = ts.astype("int64")
    return pd.to_datetime(ts.where(ts < 10 ** 14, ts // 1000), unit="ms")


def build_panels() -> None:
    kl_dir, fu_dir = os.path.join(OUT, "klines"), os.path.join(OUT, "funding")
    closes, dvols, fund_daily, fund_long = {}, {}, {}, []

    for sym in sorted(os.listdir(kl_dir)):
        parts = []
        for f in sorted(os.listdir(os.path.join(kl_dir, sym))):
            if f.endswith(".zip"):
                df = _read_zip_csv(os.path.join(kl_dir, sym, f), 6)
                if df is not None:
                    parts.append(df)
        if not parts:
            continue
        k = pd.concat(parts, ignore_index=True)
        k["date"] = _to_dt(k[0]).dt.normalize()
        k = k.drop_duplicates("date").set_index("date").sort_index()
        closes[sym] = k[4].astype(float)
        dvols[sym] = k[4].astype(float) * k[5].astype(float)

    for sym in sorted(os.listdir(fu_dir)) if os.path.isdir(fu_dir) else []:
        parts = []
        for f in sorted(os.listdir(os.path.join(fu_dir, sym))):
            if f.endswith(".zip"):
                df = _read_zip_csv(os.path.join(fu_dir, sym, f), 3)
                if df is not None:
                    parts.append(df)
        if not parts:
            continue
        fr = pd.concat(parts, ignore_index=True)
        # columns: calc_time, funding_interval_hours, last_funding_rate
        fr["t"] = _to_dt(fr[0])
        fr["rate"] = fr[2].astype(float)
        fr = fr.dropna(subset=["rate"]).drop_duplicates("t").sort_values("t")
        fund_long.append(pd.DataFrame({"symbol": sym, "funding_time": fr["t"], "funding_rate": fr["rate"]}))
        fund_daily[sym] = fr.set_index("t")["rate"].resample("1D").sum()   # = fetch_funding.py convention

    close_w = pd.DataFrame(closes).sort_index()
    dvol_w = pd.DataFrame(dvols).sort_index()
    fund_w = pd.DataFrame(fund_daily).sort_index()
    close_w.to_csv(os.path.join(OUT, "close_wide.csv"))
    dvol_w.to_csv(os.path.join(OUT, "dollarvol_wide.csv"))
    fund_w.to_csv(os.path.join(OUT, "funding_daily_wide.csv"))
    pd.concat(fund_long, ignore_index=True).to_csv(os.path.join(OUT, "funding_long.csv"), index=False)
    print(f"panels: close {close_w.shape}, dollarvol {dvol_w.shape}, funding_daily {fund_w.shape}")

    integrity_checks(close_w, fund_w)


def integrity_checks(close_w: pd.DataFrame, fund_w: pd.DataFrame) -> None:
    print("\n--- integrity checks ---")
    # 1. LUNAUSDT must END 2022-05 (delisted after the Terra collapse)
    luna_end = close_w["LUNAUSDT"].dropna().index.max()
    assert luna_end.strftime("%Y-%m") == "2022-05", f"LUNAUSDT ends {luna_end}, expected 2022-05"
    print(f"  PASS LUNAUSDT kline history ends {luna_end.date()} (delisted, retained by archive)")

    # 2. BTCUSDT must cover 2020 -> now (archive completeness)
    btc = close_w["BTCUSDT"].dropna()
    assert btc.index.min() <= pd.Timestamp("2020-01-31"), f"BTC starts {btc.index.min()}"
    assert btc.index.max() >= pd.Timestamp.now().normalize() - pd.Timedelta(days=45), \
        f"BTC ends {btc.index.max()} — archive stale?"
    print(f"  PASS BTCUSDT covers {btc.index.min().date()} .. {btc.index.max().date()}")

    # 3. funding spot-check vs the live-API cache (data/funding_wide.csv), overlapping cells
    ref_path = os.path.join(ROOT, "data", "funding_wide.csv")
    if os.path.exists(ref_path):
        ref = pd.read_csv(ref_path, index_col=0, parse_dates=True)
        common_syms = [s for s in ref.columns if s in fund_w.columns]
        common_idx = ref.index.intersection(fund_w.index)
        a = ref.loc[common_idx, common_syms]
        b = fund_w.loc[common_idx, common_syms]
        diff = (a - b).abs()
        n = diff.notna().sum().sum()
        print(f"  funding spot-check vs funding_wide.csv: {len(common_syms)} syms x "
              f"{len(common_idx)} days ({n} cells)  max|diff|={diff.max().max():.2e}  "
              f"mean|diff|={diff.mean().mean():.2e}")
        worst = diff.max().sort_values(ascending=False).head(3)
        print(f"  worst symbols: {dict(worst.round(6))}")
    else:
        print("  (data/funding_wide.csv not found — funding cross-check skipped)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true", help="skip downloads, rebuild panels")
    ap.add_argument("--fetch-only", action="store_true", help="download zips, skip panel build")
    ap.add_argument("--refresh-manifest", action="store_true", help="redo S3 discovery")
    args = ap.parse_args()
    if not args.build_only:
        fetch_all(refresh_manifest=args.refresh_manifest)
    if not args.fetch_only:
        build_panels()


if __name__ == "__main__":
    main()
