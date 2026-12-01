# StockPilot AI — Upstox integration (Phase 1)

This upgrade preserves the existing Streamlit app, SQLite authentication/wallet, paper-trading functions, saved ML model loader, historical dataset, watchlist, assistant, and Plotly chart. It adds a separate Upstox integration layer.

## What is implemented

- Upstox OAuth authorization-code flow with per-session state validation.
- Access token held in Streamlit session state (not written to `.env`, source code, or SQLite).
- Profile, funds/margin V3, holdings, positions, and order-book REST calls.
- Upstox V3 order placement behind an explicit environment kill-switch and an in-form confirmation.
- Order response is labelled broker-accepted/pending processing, never falsely labelled filled.
- Official Upstox Python SDK MarketDataStreamerV3 adapter with reconnect configuration and tick snapshot.
- Official Upstox BOD instrument master resolver for NSE cash-equity trading symbols.
- Existing virtual wallet and paper-trading ledger remain separate from Upstox funds/orders.

## Not yet production-complete

- The selected-stock stream is displayed in the Upstox tab and genuine tick updates are plotted in a bounded live-price chart on the dashboard. The original historical candlestick chart remains based on your dataset; a persistent FastAPI/WebSocket service and intraday candle aggregation are a later phase.
- Broker order updates are queried on demand; a durable order-update consumer and database audit ledger are a later phase.
- BSE symbol resolution, multi-user encrypted token vault, automated alerts/notifications, PostgreSQL/Redis/Celery deployment, and production monitoring are not yet implemented.
- Payment initiation is intentionally not implemented. Funds are displayed from the broker; deposits/withdrawals must use Upstox-supported flows in the broker app/API, not a fabricated payment gateway.
- This does not claim SEBI/exchange compliance approval. Automated strategy execution remains disabled pending legal/broker/exchange review.

## Setup (Windows PowerShell)

1. Copy `.env.example` to `.env` and fill in the Upstox API key, API secret and exact registered redirect URI.
2. Install the additional dependencies in your existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-upstox.txt
```

3. In Upstox Developer Apps, create an app and register the exact redirect URI used by the app. For this project running on port 8516, register `http://localhost:8516/` exactly and set the same value in `UPSTOX_REDIRECT_URI`.
4. Start Streamlit:

```powershell
python -m streamlit run app.py --server.port 8516
```

5. Open the **Upstox** tab and select **Prepare secure Upstox login**. Complete login on Upstox. The access token is valid according to Upstox's token policy and may need to be regenerated on a later trading day/session.
6. Verify profile, funds, holdings and positions before enabling any order placement.

## Live order kill-switch

Live orders are disabled by default. Keep this setting:

```env
STOCKPILOT_LIVE_TRADING_ENABLED=false
```

Only set it to `true` after testing with a broker-approved setup and confirming the correct instrument, order type, product, quantity and risk. Never commit `.env` to Git.

## Credential safety

- Never share your API secret or access token in chat, screenshots, source files, or GitHub.
- OAuth credentials must be configured only in local `.env` or a production secret manager.
- Do not provide UPI PINs, banking passwords, or TOTP secrets to StockPilot.
- This local Streamlit session token storage is suitable only for local development, not a multi-user public deployment.
