"""Small Upstox V3 streaming adapter using the official Python SDK."""
from __future__ import annotations
import threading
import time
from typing import Any


class UpstoxMarketStream:
    def __init__(self, access_token: str, instrument_keys: list[str], mode: str = "full"):
        if not access_token:
            raise ValueError("Missing Upstox access token")
        if not instrument_keys:
            raise ValueError("At least one instrument key is required")
        if mode not in {"ltpc", "full", "full_d30"}:
            raise ValueError("Unsupported Upstox stream mode")
        try:
            import upstox_client
        except ImportError as exc:
            raise RuntimeError("Install the official SDK: pip install upstox-python-sdk") from exc
        config = upstox_client.Configuration()
        config.access_token = access_token
        self.client = upstox_client.ApiClient(config)
        self.streamer = upstox_client.MarketDataStreamerV3(self.client, instrument_keys, mode)
        self.latest: dict[str, Any] = {}
        self.last_error: str | None = None
        self.connected = False
        self._lock = threading.Lock()
        self.streamer.on("open", self._on_open)
        self.streamer.on("message", self._on_message)
        self.streamer.on("error", self._on_error)
        self.streamer.on("close", self._on_close)
        try:
            self.streamer.auto_reconnect(True, 5, 20)
        except Exception:
            # SDK versions differ; its default reconnect behavior remains in place.
            pass

    def _on_open(self, *_: Any) -> None:
        self.connected = True
        self.last_error = None

    @staticmethod
    def _as_dict(message: Any) -> dict[str, Any] | None:
        if isinstance(message, dict):
            return message
        for method_name in ("to_dict", "toDict", "dict"):
            method = getattr(message, method_name, None)
            if callable(method):
                try:
                    value = method()
                    if isinstance(value, dict):
                        return value
                except Exception:
                    pass
        return None

    def _on_message(self, message: Any) -> None:
        payload = self._as_dict(message)
        with self._lock:
            if payload is not None:
                feeds = payload.get("feeds", {})
                if isinstance(feeds, dict):
                    for key, value in feeds.items():
                        self.latest[key] = {"data": value, "received_at": time.time()}
                self.latest["_currentTs"] = payload.get("currentTs")
                self.latest["_type"] = payload.get("type")
            else:
                self.latest["_raw"] = str(message)[:1000]

    def _on_error(self, error: Any) -> None:
        self.last_error = str(error)

    def _on_close(self, *_: Any) -> None:
        self.connected = False

    def start(self) -> None:
        threading.Thread(target=self.streamer.connect, daemon=True).start()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"connected": self.connected, "error": self.last_error, "ticks": dict(self.latest)}

    def stop(self) -> None:
        try:
            self.streamer.disconnect()
        finally:
            self.connected = False


def extract_market_tick(feed: Any) -> dict[str, Any]:
    """Normalize the relevant fields from an Upstox V3 full/ltpc feed."""
    if not isinstance(feed, dict):
        return {}

    def find_key(node: Any, names: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            for name in names:
                if name in node and node[name] is not None:
                    return node[name]
            for value in node.values():
                found = find_key(value, names)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = find_key(value, names)
                if found is not None:
                    return found
        return None

    ltp = find_key(feed, ("ltp", "last_traded_price"))
    close = find_key(feed, ("cp", "close_price"))
    ltt = find_key(feed, ("ltt", "last_traded_time"))
    volume = find_key(feed, ("vtt", "volume_traded_today", "volume"))
    open_price = find_key(feed, ("open",))
    high = find_key(feed, ("high",))
    low = find_key(feed, ("low",))
    bid = find_key(feed, ("bidP", "bid_price"))
    ask = find_key(feed, ("askP", "ask_price"))

    def number(value: Any) -> float | None:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "ltp": number(ltp), "close": number(close), "last_trade_time": ltt,
        "volume": number(volume), "open": number(open_price),
        "high": number(high), "low": number(low),
        "best_bid": number(bid), "best_ask": number(ask),
    }
