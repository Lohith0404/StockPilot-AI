"""Upstox OAuth and REST integration for StockPilot AI.

No credentials are embedded here. The access token is supplied by the caller
and should be held only in a protected server-side session/cache.
"""
from __future__ import annotations

import os
import secrets
from urllib.parse import urlencode
from typing import Any

import requests

API_BASE = "https://api.upstox.com"
ORDER_BASE = "https://api-hft.upstox.com"
TIMEOUT = 15


class UpstoxError(RuntimeError):
    pass


def oauth_settings() -> tuple[str, str]:
    client_id = os.getenv("UPSTOX_CLIENT_ID", "").strip()
    redirect_uri = os.getenv("UPSTOX_REDIRECT_URI", "").strip()
    if not client_id or not redirect_uri:
        raise UpstoxError("Set UPSTOX_CLIENT_ID and UPSTOX_REDIRECT_URI in your .env file.")
    return client_id, redirect_uri


def authorization_url(state: str) -> str:
    client_id, redirect_uri = oauth_settings()
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
    }
    return "https://api.upstox.com/v2/login/authorization/dialog?" + urlencode(params)


def exchange_code(code: str) -> dict[str, Any]:
    client_id, redirect_uri = oauth_settings()
    client_secret = os.getenv("UPSTOX_CLIENT_SECRET", "").strip()
    if not client_secret:
        raise UpstoxError("Set UPSTOX_CLIENT_SECRET in your .env file.")
    response = requests.post(
        f"{API_BASE}/v2/login/authorization/token",
        headers={"accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=TIMEOUT,
    )
    return _json_response(response)


def _headers(token: str, version: str | None = None) -> dict[str, str]:
    if not token:
        raise UpstoxError("Upstox access token is missing. Connect your broker first.")
    h = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    if version:
        h["Api-Version"] = version
    return h


def _json_response(response: requests.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        payload = {"message": response.text[:500]}
    if not response.ok or payload.get("status") == "error":
        message = payload.get("errors") or payload.get("message") or payload
        raise UpstoxError(f"Upstox API returned HTTP {response.status_code}: {message}")
    return payload


def get_profile(token: str) -> dict[str, Any]:
    return _json_response(requests.get(f"{API_BASE}/v2/user/profile", headers=_headers(token), timeout=TIMEOUT))


def get_funds(token: str) -> dict[str, Any]:
    # V3 provides the more detailed available/unavailable-to-trade breakdown.
    return _json_response(requests.get(f"{API_BASE}/v3/user/get-funds-and-margin", headers=_headers(token, "3.0"), timeout=TIMEOUT))


def get_holdings(token: str) -> dict[str, Any]:
    return _json_response(requests.get(f"{API_BASE}/v2/portfolio/long-term-holdings", headers=_headers(token), timeout=TIMEOUT))


def get_positions(token: str) -> dict[str, Any]:
    return _json_response(requests.get(f"{API_BASE}/v2/portfolio/short-term-positions", headers=_headers(token), timeout=TIMEOUT))


def get_orders(token: str) -> dict[str, Any]:
    return _json_response(requests.get(f"{API_BASE}/v2/order/retrieve-all", headers=_headers(token), timeout=TIMEOUT))


def get_order_details(token: str, order_id: str) -> dict[str, Any]:
    return _json_response(requests.get(
        f"{API_BASE}/v2/order/details", headers=_headers(token), params={"order_id": order_id}, timeout=TIMEOUT
    ))


def place_order(
    token: str,
    *,
    instrument_token: str,
    quantity: int,
    side: str,
    order_type: str,
    product: str = "D",
    price: float = 0.0,
    validity: str = "DAY",
    is_amo: bool = False,
) -> dict[str, Any]:
    """Submit one explicitly confirmed order. Response means accepted for processing, not filled."""
    if quantity < 1:
        raise UpstoxError("Quantity must be at least one.")
    if side not in {"BUY", "SELL"}:
        raise UpstoxError("Side must be BUY or SELL.")
    if order_type not in {"MARKET", "LIMIT", "SL", "SL-M"}:
        raise UpstoxError("Unsupported order type.")
    if order_type == "LIMIT" and price <= 0:
        raise UpstoxError("A LIMIT order requires a positive limit price.")
    body = {
        "quantity": int(quantity),
        "product": product,
        "validity": validity,
        "price": float(price) if order_type == "LIMIT" else 0,
        "instrument_token": instrument_token,
        "order_type": order_type,
        "transaction_type": side,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": bool(is_amo),
        "market_protection": -1 if order_type == "MARKET" else 0,
    }
    response = requests.post(
        f"{ORDER_BASE}/v3/order/place", headers={**_headers(token), "Content-Type": "application/json"},
        json=body, timeout=TIMEOUT,
    )
    return _json_response(response)


def quote(token: str, instrument_key: str) -> dict[str, Any]:
    return _json_response(requests.get(
        f"{API_BASE}/v2/market-quote/quotes", headers=_headers(token),
        params={"instrument_key": instrument_key}, timeout=TIMEOUT,
    ))


def new_oauth_state() -> str:
    return secrets.token_urlsafe(32)
