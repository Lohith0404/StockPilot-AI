"""Resolve NSE equity symbols to Upstox instrument keys using the official BOD master."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
import requests

MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/complete.json.gz"
CACHE = Path(__file__).resolve().parents[2] / "data" / "upstox_instruments.json"


def load_master(force_refresh: bool = False) -> list[dict]:
    if force_refresh or not CACHE.exists():
        response = requests.get(MASTER_URL, timeout=45)
        response.raise_for_status()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        content = response.content
        try:
            content = gzip.decompress(content)
        except OSError:
            pass
        records = json.loads(content.decode("utf-8"))
        CACHE.write_text(json.dumps(records), encoding="utf-8")
        return records
    return json.loads(CACHE.read_text(encoding="utf-8"))


def resolve_nse_equity(symbol: str) -> dict:
    wanted = symbol.strip().upper()
    records = load_master()
    matches = [r for r in records if str(r.get("segment", "")).upper() == "NSE_EQ"
               and str(r.get("trading_symbol", "")).upper() == wanted
               and str(r.get("instrument_type", "")).upper() in {"EQ", "EQUITY"}]
    if not matches:
        raise LookupError(f"No NSE equity instrument found for {wanted}. Refresh the Upstox instrument master.")
    # Prefer active, non-expired cash equity entry where the master has duplicates.
    row = matches[0]
    return {"instrument_key": row.get("instrument_key"), "trading_symbol": row.get("trading_symbol"),
            "name": row.get("name"), "isin": row.get("isin"), "exchange": "NSE"}
