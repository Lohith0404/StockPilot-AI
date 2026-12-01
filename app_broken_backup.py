from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import sqlite3
import hashlib
import secrets
import re
import html
import os
import json
from decimal import Decimal, InvalidOperation

import streamlit as st
import pandas as pd
import joblib
import yfinance as yf
import plotly.graph_objects as go

from dotenv import load_dotenv

from backend.brokers import upstox as upstox_api
from backend.services.instruments import resolve_nse_equity
from backend.services.upstox_stream import (
    UpstoxMarketStream,
    extract_market_tick
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = (
    ROOT / "data" / "processed" /
    "stock_model_ready_technical.csv"
)

DB = ROOT / "stockpilot.db"

load_dotenv(ROOT / ".env")

STARTING_CASH = 1_000_000.0

st.set_page_config(
    page_title="StockPilot AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# VERIFIED MODEL REGISTRY
# ============================================================

MODELS = {
    "Random Forest · Technical 25": (
        ROOT / "models" /
        "random_forest_direction_technical.pkl"
    ),

    "Random Forest · Reduced 20": (
        ROOT / "models" / "experiments" /
        "random_forest_20_features.pkl"
    ),

    "XGBoost · Technical 25": (
        ROOT / "models" /
        "xgboost_direction_technical.pkl"
    ),

    "XGBoost · Reduced 20": (
        ROOT / "models" / "experiments" /
        "xgboost_20_features.pkl"
    ),
}


MODEL_METADATA = {
    "Random Forest · Technical 25": {
        "family": "Random Forest",
        "features": 25,
        "role": "Primary comparison candidate",
    },

    "Random Forest · Reduced 20": {
        "family": "Random Forest",
        "features": 20,
        "role": "Reduced-feature comparison",
    },

    "XGBoost · Technical 25": {
        "family": "XGBoost",
        "features": 25,
        "role": "Secondary comparison candidate",
    },

    "XGBoost · Reduced 20": {
        "family": "XGBoost",
        "features": 20,
        "role": "Reduced-feature comparison",
    },
}


MODEL_EVALUATION = {
    "Random Forest · Technical 25": {
        "accuracy": 0.47283,
        "balanced_accuracy": 0.424198,
        "macro_f1": 0.406022,
        "weighted_f1": 0.472242,
    },

    "Random Forest · Reduced 20": {
        "accuracy": 0.47034,
        "balanced_accuracy": 0.421847,
        "macro_f1": 0.403953,
        "weighted_f1": 0.470427,
    },

    "XGBoost · Technical 25": {
        "accuracy": 0.40422,
        "balanced_accuracy": 0.433939,
        "macro_f1": 0.360588,
        "weighted_f1": 0.427634,
    },

    "XGBoost · Reduced 20": {
        "accuracy": 0.40237,
        "balanced_accuracy": 0.434905,
        "macro_f1": 0.359690,
        "weighted_f1": 0.426087,
    },
}


# ============================================================
# PREMIUM STOCKPILOT DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap'
    );

    :root {
        --bg: #050914;
        --panel: #0b1425;
        --panel2: #101e33;
        --line: rgba(130,166,210,.18);
        --text: #eaf2ff;
        --muted: #8da3bf;
        --cyan: #48e0df;
        --blue: #4b8cff;
        --green: #37d99a;
        --red: #ff6685;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 78% 0%,
                rgba(24,100,160,.22),
                transparent 34%
            ),
            radial-gradient(
                ellipse at 8% 35%,
                rgba(25,69,130,.17),
                transparent 38%
            ),
            linear-gradient(
                145deg,
                #050914 0%,
                #081225 48%,
                #050a14 100%
            );

        color: var(--text);
    }

    [data-testid="stAppViewContainer"],
    section.main,
    section.main > div {
        background: transparent !important;
    }

    [data-testid="stHeader"] {
        background: rgba(5,9,20,.85) !important;
        backdrop-filter: blur(18px);
        border-bottom: 1px solid rgba(130,166,210,.10);
    }

    [data-testid="stToolbar"],
    #MainMenu {
        visibility: hidden !important;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1540px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f4f8ff !important;
        letter-spacing: -.035em;
    }

    h1 {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
    }

    h2 {
        font-size: 1.65rem !important;
    }

    h3 {
        font-size: 1.25rem !important;
    }

    p, label, li {
        color: var(--text);
    }

    [data-testid="stCaptionContainer"],
    small {
        color: var(--muted) !important;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                #0c1a2d 0%,
                #081322 55%,
                #070e1b 100%
            ) !important;

        border-right: 1px solid rgba(89,157,220,.24);
        box-shadow: 12px 0 50px rgba(0,0,0,.22);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] label {
        font-size: .82rem !important;
        font-weight: 700;
        color: #b8cbe2 !important;
    }

    /* INPUTS */

    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    .stDateInput input {
        background: #0b1729 !important;
        color: #edf6ff !important;
        -webkit-text-fill-color: #edf6ff !important;
        border: 1px solid #263e5b !important;
        border-radius: 11px !important;
        min-height: 44px;
    }

    div[data-baseweb="select"] > div {
        background: #0b1729 !important;
        color: #edf6ff !important;
        border: 1px solid #263e5b !important;
        border-radius: 11px !important;
        min-height: 44px;
    }

    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span {
        color: #edf6ff !important;
        -webkit-text-fill-color: #edf6ff !important;
    }

    /* BUTTONS */

    .stButton button,
    .stFormSubmitButton button,
    [data-testid="stDownloadButton"] button {
        background:
            linear-gradient(
                110deg,
                #2869ee 0%,
                #168cc5 52%,
                #08a99c 100%
            ) !important;

        color: white !important;
        border: 1px solid rgba(110,205,255,.3) !important;
        border-radius: 12px !important;
        font-weight: 800 !important;
        padding: .62rem 1rem;
        min-height: 43px;

        box-shadow: 0 8px 24px rgba(22,120,210,.19);

        transition:
            transform .22s ease,
            box-shadow .22s ease,
            filter .22s ease;
    }

    .stButton button:hover,
    .stFormSubmitButton button:hover {
        transform: translateY(-2px);
        filter: brightness(1.12);
        box-shadow: 0 13px 30px rgba(30,150,230,.30) !important;
    }

    /* NAVIGATION */

    .stTabs [data-baseweb="tab-list"] {
        gap: 7px;
        background: rgba(8,17,31,.76);
        border: 1px solid rgba(112,157,205,.17);
        border-radius: 16px;
        padding: 7px;
        overflow-x: auto;
    }

    .stTabs [data-baseweb="tab"] {
        height: 44px;
        background: transparent;
        border-radius: 10px;
        color: #a9bdd5 !important;
        padding: 0 15px;
        font-weight: 700;
    }

    .stTabs [aria-selected="true"] {
        background:
            linear-gradient(
                110deg,
                rgba(42,104,224,.30),
                rgba(16,169,165,.19)
            ) !important;

        color: #f3fbff !important;
        box-shadow:
            inset 0 0 0 1px rgba(88,184,245,.34),
            0 5px 18px rgba(0,0,0,.16);
    }

    /* METRICS */

    [data-testid="stMetric"] {
        background:
            linear-gradient(
                145deg,
                rgba(17,34,57,.96),
                rgba(9,20,36,.96)
            ) !important;

        border: 1px solid rgba(105,158,210,.22) !important;
        border-radius: 16px !important;
        padding: 18px 19px !important;
        box-shadow: 0 12px 30px rgba(0,0,0,.18);
        transition: transform .22s, border-color .22s;
        min-height: 112px;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: rgba(69,205,226,.58) !important;
    }

    [data-testid="stMetricLabel"] {
        color: #8fa9c7 !important;
        font-weight: 700 !important;
        font-size: .78rem !important;
        text-transform: uppercase;
        letter-spacing: .07em;
    }

    [data-testid="stMetricValue"] {
        color: #f4f9ff !important;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
    }

    /* CHARTS AND TABLES */

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid rgba(108,154,205,.2);
        border-radius: 14px;
        overflow: hidden;
        background: #0b1728;
    }

    [data-testid="stPlotlyChart"] {
        background: rgba(13,27,46,.72);
        border: 1px solid rgba(102,157,209,.18);
        border-radius: 16px;
        padding: 8px;
    }

    [data-testid="stExpander"] {
        background: rgba(12,26,44,.78);
        border: 1px solid rgba(112,158,205,.2);
        border-radius: 13px !important;
    }

    [data-testid="stForm"] {
        background: rgba(15,31,52,.9);
        border: 1px solid rgba(105,157,209,.22);
        border-radius: 16px;
        padding: 20px;
    }

    hr {
        border-color: rgba(118,157,199,.17) !important;
    }

    /* ANIMATIONS */

    @keyframes sp-glow {
        0%, 100% {
            opacity: .55;
            transform: scale(.94);
        }

        50% {
            opacity: 1;
            transform: scale(1.08);
        }
    }

    @keyframes sp-shine {
        0% {
            transform: translateX(-150%) skewX(-18deg);
        }

        100% {
            transform: translateX(520%) skewX(-18deg);
        }
    }

    @keyframes sp-float {
        0%, 100% {
            transform: translateY(0);
        }

        50% {
            transform: translateY(-7px);
        }
    }

    @keyframes sp-spin {
        to {
            transform: rotate(360deg);
        }
    }

    .sp-premium-hero {
        position: relative;
        isolation: isolate;
        overflow: hidden;

        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;

        min-height: 174px;
        margin: 10px 0 28px;
        padding: 32px 36px;

        border: 1px solid rgba(102,184,230,.32);
        border-radius: 22px;

        background:
            radial-gradient(
                circle at 82% 45%,
                rgba(14,179,184,.23),
                transparent 24%
            ),
            radial-gradient(
                circle at 62% 0%,
                rgba(47,108,232,.28),
                transparent 36%
            ),
            linear-gradient(
                115deg,
                #0b1930 0%,
                #10294a 48%,
                #082d3c 100%
            );

        box-shadow: 0 24px 65px rgba(0,0,0,.28);
        animation: sp-float 7s ease-in-out infinite;
    }

    .sp-premium-hero:after {
        content: "";
        position: absolute;
        z-index: 0;
        top: -40%;
        bottom: -40%;
        left: -50%;
        width: 20%;

        background:
            linear-gradient(
                90deg,
                transparent,
                rgba(255,255,255,.11),
                transparent
            );

        animation: sp-shine 9s ease-in-out infinite;
        pointer-events: none;
    }

    .sp-premium-copy {
        position: relative;
        z-index: 2;
        min-width: 0;
    }

    .sp-premium-kicker {
        font-size: 10px;
        letter-spacing: 3px;
        font-weight: 800;
        color: #66e8e2;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .sp-premium-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(25px, 3vw, 38px);
        line-height: 1.1;
        font-weight: 800;
        color: #f7fbff;
    }

    .sp-premium-subtitle {
        font-size: 14px;
        color: #b8cde2;
        margin-top: 12px;
        max-width: 700px;
        line-height: 1.6;
    }

    .sp-premium-art {
        position: relative;
        z-index: 1;
        width: 145px;
        height: 105px;
        flex: 0 0 145px;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .sp-premium-orbit {
        position: absolute;
        width: 84px;
        height: 84px;
        border: 1px solid rgba(103,220,255,.65);
        border-radius: 50%;
        animation: sp-spin 12s linear infinite;
    }

    .sp-premium-orbit:before {
        content: "";
        position: absolute;
        width: 9px;
        height: 9px;
        left: 8px;
        top: 12px;
        border-radius: 50%;
        background: #6ee7ff;
        box-shadow: 0 0 18px #38bdf8;
    }

    .sp-premium-orbit.alt {
        width: 112px;
        height: 64px;
        transform: rotate(55deg);
        border-color: rgba(52,211,153,.52);
        animation: sp-spin 17s linear infinite reverse;
    }

    .sp-premium-core {
        width: 36px;
        height: 36px;
        border-radius: 12px;
        display: grid;
        place-items: center;
        color: #e0f2fe;
        font-size: 18px;
        font-weight: 900;
        background: linear-gradient(135deg,#347dff,#08b9c1);
        box-shadow: 0 0 32px rgba(56,189,248,.7);
    }

    .sp-premium-bars {
        height: 68px;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    .sp-premium-bars i {
        display: block;
        width: 7px;
        border-radius: 6px;
        background: linear-gradient(180deg,#72f4e5,#347dff);
        transform-origin: bottom;
        animation: sp-glow 1.1s ease-in-out infinite;
    }

    .sp-premium-ring {
        position: relative;
        width: 84px;
        height: 84px;
        border: 2px solid rgba(74,222,128,.72);
        border-radius: 50%;
        display: grid;
        place-items: center;
        color: #4ade80;
        font-size: 30px;
    }

    .sp-premium-star {
        font-size: 52px;
        color: #facc15;
        text-shadow: 0 0 24px rgba(250,204,21,.7);
        animation: sp-float 2.8s ease-in-out infinite;
    }

    @media(max-width:850px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.1rem 1rem 3rem;
        }

        .sp-premium-hero {
            padding: 23px;
            min-height: 140px;
        }

        .sp-premium-art {
            transform: scale(.82);
            width: 105px;
            flex-basis: 105px;
        }
    }

    @media(max-width:560px) {
        .sp-premium-art {
            display: none;
        }

        .sp-premium-title {
            font-size: 24px;
        }

        .sp-premium-hero {
            padding: 20px;
        }
    }

    @media(prefers-reduced-motion:reduce) {
        *, *:before, *:after {
            animation: none !important;
            transition: none !important;
        }
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PREMIUM HERO
# ============================================================

def render_premium_hero(
    title,
    subtitle,
    section="dashboard",
    art="orbit"
):
    safe_title = html.escape(str(title))
    safe_subtitle = html.escape(str(subtitle))

    if art == "bars":

        artwork = (
            '<div class="sp-premium-bars">' +
            ''.join(
                f'<i style="height:{height}px"></i>'
                for height in (18, 34, 25, 48, 30, 42, 21, 38, 27)
            ) +
            '</div>'
        )

    elif art == "ring":

        artwork = (
            '<div class="sp-premium-ring"><span>✓</span></div>'
        )

    elif art == "star":

        artwork = (
            '<div class="sp-premium-star">✦</div>'
        )

    else:

        artwork = (
            '<div class="sp-premium-orbit"></div>'
            '<div class="sp-premium-orbit alt"></div>'
            '<div class="sp-premium-core">↗</div>'
        )

    st.markdown(
        f"""
        <section class="sp-premium-hero">

            <div class="sp-premium-copy">

                <div class="sp-premium-kicker">
                    STOCKPILOT AI · {html.escape(str(section).upper())}
                </div>

                <div class="sp-premium-title">
                    {safe_title}
                </div>

                <div class="sp-premium-subtitle">
                    {safe_subtitle}
                </div>

            </div>

            <div class="sp-premium-art">
                {artwork}
            </div>

        </section>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextmanager
def db():

    con = sqlite3.connect(
        DB,
        check_same_thread=False
    )

    con.row_factory = sqlite3.Row

    try:
        yield con
        con.commit()

    except Exception:
        con.rollback()
        raise

    finally:
        con.close()


def init_db():

    with db() as con:

        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS users(
                username TEXT PRIMARY KEY,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                cash REAL NOT NULL DEFAULT 1000000
            );

            CREATE TABLE IF NOT EXISTS transactions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                kind TEXT NOT NULL,
                symbol TEXT,
                quantity INTEGER,
                price REAL,
                amount REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS holdings(
                username TEXT NOT NULL,
                symbol TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                avg_price REAL NOT NULL,
                PRIMARY KEY(username,symbol)
            );

            CREATE TABLE IF NOT EXISTS watchlist(
                username TEXT NOT NULL,
                symbol TEXT NOT NULL,
                PRIMARY KEY(username,symbol)
            );
            """
        )

        holding_columns = {
            row["name"]
            for row in con.execute(
                "PRAGMA table_info(holdings)"
            ).fetchall()
        }

        if "stop_loss" not in holding_columns:
            con.execute(
                "ALTER TABLE holdings ADD COLUMN stop_loss REAL"
            )

        if "target_price" not in holding_columns:
            con.execute(
                "ALTER TABLE holdings ADD COLUMN target_price REAL"
            )


# ============================================================
# AUTHENTICATION
# ============================================================

def password_hash(password, salt):

    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        200000
    ).hex()


def register_user(username, password):

    salt = secrets.token_hex(16)

    with db() as con:

        con.execute(
            """
            INSERT INTO users(
                username,
                salt,
                password_hash,
                cash
            )
            VALUES(?,?,?,?)
            """,
            (
                username,
                salt,
                password_hash(password, salt),
                STARTING_CASH
            )
        )


def login_user(username, password):

    with db() as con:

        row = con.execute(
            """
            SELECT salt,password_hash
            FROM users
            WHERE username=?
            """,
            (username,)
        ).fetchone()

    return bool(
        row and secrets.compare_digest(
            row["password_hash"],
            password_hash(password, row["salt"])
        )
    )


def user_cash(username):

    with db() as con:

        row = con.execute(
            "SELECT cash FROM users WHERE username=?",
            (username,)
        ).fetchone()

    return float(row["cash"]) if row else 0.0


# ============================================================
# TRANSACTION AND WALLET FUNCTIONS
# ============================================================

def record_tx(
    username,
    kind,
    amount,
    symbol=None,
    quantity=None,
    price=None
):

    with db() as con:

        con.execute(
            """
            INSERT INTO transactions(
                username,
                kind,
                symbol,
                quantity,
                price,
                amount,
                created_at
            )
            VALUES(?,?,?,?,?,?,?)
            """,
            (
                username,
                kind,
                symbol,
                quantity,
                price,
                amount,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )


def _money(value):

    try:

        amount = Decimal(str(value))

        if not amount.is_finite() or amount <= 0:
            return None

        return amount.quantize(Decimal("0.01"))

    except (InvalidOperation, ValueError, TypeError):

        return None


def wallet_change(username, amount, kind):

    kind = str(kind).strip().upper()

    if kind not in ("DEPOSIT", "WITHDRAW"):
        return False, "Invalid wallet operation."

    amount = _money(amount)

    if amount is None:
        return False, "Enter a valid amount greater than zero."

    with db() as con:

        con.execute("BEGIN IMMEDIATE")

        row = con.execute(
            "SELECT cash FROM users WHERE username=?",
            (username,)
        ).fetchone()

        if row is None:
            return False, "User not found."

        cash = Decimal(str(row["cash"]))

        if kind == "WITHDRAW" and amount > cash:
            return False, "Insufficient virtual balance."

        new_cash = (
            cash + amount
            if kind == "DEPOSIT"
            else cash - amount
        )

        con.execute(
            "UPDATE users SET cash=? WHERE username=?",
            (float(new_cash), username)
        )

        con.execute(
            """
            INSERT INTO transactions(
                username,
                kind,
                amount,
                created_at
            )
            VALUES(?,?,?,?)
            """,
            (
                username,
                kind,
                float(amount),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )

    return True, (
        f"{kind.title()} successful. "
        f"New balance: ₹{new_cash:,.2f}"
    )


# ============================================================
# PAPER TRADING
# ============================================================

def trade(username, symbol, qty, price, side):

    side = str(side).strip().upper()
    symbol = str(symbol).strip().upper()

    if side not in ("BUY", "SELL"):
        return False, "Order side must be BUY or SELL."

    if not re.fullmatch(r"[A-Z0-9&.-]{1,30}", symbol):
        return False, "Invalid stock symbol."

    try:

        quantity = Decimal(str(qty))
        unit_price = Decimal(str(price))

        if (
            not quantity.is_finite()
            or quantity < 1
            or quantity != quantity.to_integral_value()
        ):
            return False, "Quantity must be a whole number of at least 1."

        if not unit_price.is_finite() or unit_price <= 0:
            return False, "Enter a valid price greater than zero."

        quantity_int = int(quantity)

        unit_price = unit_price.quantize(
            Decimal("0.01")
        )

        amount = (
            quantity * unit_price
        ).quantize(Decimal("0.01"))

    except (InvalidOperation, ValueError, TypeError):

        return False, "Invalid quantity or price."

    if unit_price <= 0 or amount <= 0:
        return False, "Invalid quantity or price."

    with db() as con:

        con.execute("BEGIN IMMEDIATE")

        user = con.execute(
            "SELECT cash FROM users WHERE username=?",
            (username,)
        ).fetchone()

        if user is None:
            return False, "User not found."

        holding = con.execute(
            """
            SELECT quantity, avg_price
            FROM holdings
            WHERE username=? AND symbol=?
            """,
            (username, symbol)
        ).fetchone()

        cash = Decimal(str(user["cash"]))

        owned = (
            int(holding["quantity"])
            if holding else 0
        )

        if side == "BUY":

            if amount > cash:
                return False, "Insufficient virtual cash."

            new_qty = owned + quantity_int

            old_value = (
                Decimal(owned) *
                Decimal(str(holding["avg_price"]))
                if holding else Decimal("0")
            )

            new_avg = (
                (old_value + amount) / Decimal(new_qty)
            ).quantize(Decimal("0.01"))

            con.execute(
                "UPDATE users SET cash=? WHERE username=?",
                (float(cash - amount), username)
            )

            con.execute(
                """
                INSERT INTO holdings(
                    username,
                    symbol,
                    quantity,
                    avg_price
                )
                VALUES(?,?,?,?)

                ON CONFLICT(username,symbol)
                DO UPDATE SET
                    quantity=excluded.quantity,
                    avg_price=excluded.avg_price
                """,
                (
                    username,
                    symbol,
                    new_qty,
                    float(new_avg)
                )
            )

        else:

            if quantity_int > owned:
                return False, (
                    f"You own only {owned} shares of {symbol}."
                )

            new_qty = owned - quantity_int

            con.execute(
                "UPDATE users SET cash=? WHERE username=?",
                (float(cash + amount), username)
            )

            if new_qty == 0:

                con.execute(
                    """
                    DELETE FROM holdings
                    WHERE username=? AND symbol=?
                    """,
                    (username, symbol)
                )

            else:

                con.execute(
                    """
                    UPDATE holdings
                    SET quantity=?
                    WHERE username=? AND symbol=?
                    """,
                    (new_qty, username, symbol)
                )

        con.execute(
            """
            INSERT INTO transactions(
                username,
                kind,
                symbol,
                quantity,
                price,
                amount,
                created_at
            )
            VALUES(?,?,?,?,?,?,?)
            """,
            (
                username,
                side,
                symbol,
                quantity_int,
                float(unit_price),
                float(amount),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )

    return True, (
        f"{side.title()} order simulated: "
        f"{quantity_int} {symbol} at ₹{unit_price:,.2f}."
    )


# ============================================================
# INITIALIZE DATABASE WITHOUT RESETTING EXISTING DATA
# ============================================================

init_db()


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def get_symbols(path, modified):

    symbols = set()

    for chunk in pd.read_csv(
        path,
        usecols=["Symbol"],
        chunksize=300000
    ):

        symbols.update(
            chunk.Symbol.dropna().astype(str).unique()
        )

    return sorted(symbols)


@st.cache_data
def get_stock(path, modified, symbol, columns):

    wanted = set(columns) | {"Symbol", "Date"}

    parts = []

    for chunk in pd.read_csv(
        path,
        usecols=lambda column: column in wanted,
        chunksize=250000,
        low_memory=False
    ):

        selected = chunk[
            chunk.Symbol.astype(str) == symbol
        ]

        if not selected.empty:
            parts.append(selected)

    if not parts:
        return pd.DataFrame()

    df = pd.concat(
        parts,
        ignore_index=True
    )

    df["Date"] = pd.to_datetime(
        df.Date,
        errors="coerce"
    )

    return (
        df.dropna(subset=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )


# ============================================================
# MODEL LOADER
# ============================================================

@st.cache_resource
def get_model(path, modified):

    return joblib.load(path)


# ============================================================
# CORRECT MODEL CLASS MAPPING
# ============================================================

def label_prediction(value, labels, label_to_id=None):

    try:
        value = value.item()
    except (AttributeError, ValueError):
        pass

    if isinstance(label_to_id, dict):

        for label, class_id in label_to_id.items():

            if (
                value == class_id
                or str(value) == str(class_id)
            ):
                return str(label)

    if isinstance(labels, dict):

        reverse_labels = {
            str(class_id): str(label)
            for label, class_id in labels.items()
        }

        return reverse_labels.get(
            str(value),
            str(value)
        )

    if isinstance(labels, (list, tuple)):

        try:

            index = int(value)

            if 0 <= index < len(labels):
                return str(labels[index])

        except (ValueError, TypeError, IndexError):
            pass

    return str(value)


# ============================================================
# LIVE YAHOO QUOTE
# ============================================================

@st.cache_data(ttl=60)
def live_quote(ticker):

    try:

        history = yf.Ticker(ticker).history(
            period="1d",
            interval="1m",
            auto_adjust=False
        )

        if history.empty:

            history = yf.Ticker(ticker).history(
                period="5d",
                interval="15m",
                auto_adjust=False
            )

        history = history.dropna(
            subset=["Close"]
        )

        if history.empty:
            return None

        return {
            "price": float(history["Close"].iloc[-1]),
            "time": str(history.index[-1])
        }

    except Exception:

        return None


# ============================================================
# INTRADAY STOCK DATA
# ============================================================

@st.cache_data(ttl=60)
def get_yahoo_intraday(ticker):

    try:

        frame = yf.Ticker(ticker).history(
            period="1d",
            interval="1m",
            auto_adjust=False
        )

        if frame.empty:

            frame = yf.Ticker(ticker).history(
                period="5d",
                interval="15m",
                auto_adjust=False
            )

        if frame.empty:
            return pd.DataFrame()

        frame = frame.dropna(
            subset=["Close"]
        ).copy()

        frame.index.name = "Time"

        frame = frame.reset_index()

        if "Time" not in frame.columns:

            frame = frame.rename(
                columns={frame.columns[0]: "Time"}
            )

        return frame

    except Exception:

        return pd.DataFrame()


# ============================================================
# ANALYSIS SIGNAL ENGINE
# ============================================================

def build_analysis_signal(
    prediction,
    probabilities,
    latest_row
):

    label = str(prediction or "").strip().upper()

    confidence = max(
        (
            float(item.get("Probability", 0.0))
            for item in probabilities
        ),
        default=None
    )

    if any(
        word in label
        for word in ("UP", "BULL", "BUY", "POSITIVE")
    ):

        direction = "BULLISH"

    elif any(
        word in label
        for word in ("DOWN", "BEAR", "SELL", "NEGATIVE")
    ):

        direction = "BEARISH"

    elif any(
        word in label
        for word in ("FLAT", "HOLD", "NEUTRAL", "SIDEWAYS")
    ):

        direction = "NEUTRAL"

    else:

        direction = "UNKNOWN"

    ma5 = pd.to_numeric(
        pd.Series([latest_row.get("MA_5")]),
        errors="coerce"
    ).iloc[0]

    ma10 = pd.to_numeric(
        pd.Series([latest_row.get("MA_10")]),
        errors="coerce"
    ).iloc[0]

    rsi = pd.to_numeric(
        pd.Series([latest_row.get("RSI_14")]),
        errors="coerce"
    ).iloc[0]

    ma_available = (
        pd.notna(ma5)
        and pd.notna(ma10)
    )

    rsi_available = pd.notna(rsi)

    if direction == "NEUTRAL":

        signal = "HOLD"

        reason = (
            "The model predicts a flat or neutral direction."
        )

    elif direction == "UNKNOWN" or confidence is None:

        signal = "HOLD"

        reason = (
            "A directional class or model probability is unavailable."
        )

    elif confidence < 0.60:

        signal = "HOLD"

        reason = (
            "Model confidence is below the configured "
            "60% signal threshold."
        )

    elif direction == "BULLISH":

        confirmed = (
            (not ma_available or ma5 > ma10)
            and
            (not rsi_available or 35 <= rsi <= 70)
        )

        signal = "BUY" if confirmed else "HOLD"

        reason = (
            "Bullish model output has supporting "
            "moving-average/RSI conditions."
            if confirmed
            else
            "Bullish model output is not fully supported "
            "by the available indicator checks."
        )

    else:

        confirmed = (
            (not ma_available or ma5 < ma10)
            and
            (not rsi_available or 30 <= rsi <= 65)
        )

        signal = "SELL" if confirmed else "HOLD"

        reason = (
            "Bearish model output has supporting "
            "moving-average/RSI conditions."
            if confirmed
            else
            "Bearish model output is not fully supported "
            "by the available indicator checks."
        )

    return signal, direction, confidence, reason


# ============================================================
# EXPLAINABLE INDICATOR SCORE
# ============================================================

def build_signal_score(
    direction,
    confidence,
    latest_row
):

    ma5 = pd.to_numeric(
        pd.Series([latest_row.get("MA_5")]),
        errors="coerce"
    ).iloc[0]

    ma10 = pd.to_numeric(
        pd.Series([latest_row.get("MA_10")]),
        errors="coerce"
    ).iloc[0]

    rsi = pd.to_numeric(
        pd.Series([latest_row.get("RSI_14")]),
        errors="coerce"
    ).iloc[0]

    score = 50.0

    notes = []

    if confidence is not None:

        confidence_points = max(
            0.0,
            min(
                20.0,
                (float(confidence) - 0.5) * 40.0
            )
        )

        if direction == "BULLISH":
            score += confidence_points

        elif direction == "BEARISH":
            score -= confidence_points

        notes.append(
            f"Model probability: {float(confidence):.1%}"
        )

    if pd.notna(ma5) and pd.notna(ma10):

        if ma5 > ma10:

            score += 15

            notes.append(
                "MA_5 is above MA_10: positive short-term trend"
            )

        elif ma5 < ma10:

            score -= 15

            notes.append(
                "MA_5 is below MA_10: negative short-term trend"
            )

        else:

            notes.append(
                "MA_5 and MA_10 are equal"
            )

    else:

        notes.append(
            "Moving-average confirmation unavailable"
        )

    if pd.notna(rsi):

        if 50 <= rsi <= 70:

            score += 10

            notes.append(
                f"RSI {rsi:.1f}: positive momentum zone"
            )

        elif 30 <= rsi < 50:

            score -= 5

            notes.append(
                f"RSI {rsi:.1f}: momentum is not strong"
            )

        elif rsi > 70:

            score -= 15

            notes.append(
                f"RSI {rsi:.1f}: high/overbought zone"
            )

        else:

            score -= 10

            notes.append(
                f"RSI {rsi:.1f}: low momentum zone"
            )

    else:

        notes.append(
            "RSI confirmation unavailable"
        )

    score = max(
        0.0,
        min(100.0, score)
    )

    return score, notes


# ============================================================
# ATR RISK CALCULATOR
# ============================================================

def build_risk_plan(price, atr_pct):

    try:

        price = float(price)
        atr_pct = float(atr_pct)

        if not (
            pd.notna(price)
            and pd.notna(atr_pct)
            and price > 0
            and atr_pct > 0
        ):
            return None

        distance = price * atr_pct / 100.0

        return {
            "entry": price,
            "buy_stop": price - distance,
            "buy_target": price + 2 * distance,
            "sell_stop": price + distance,
            "sell_target": price - 2 * distance,
            "atr_pct": atr_pct
        }

    except (TypeError, ValueError):

        return None


# ============================================================
# GENUINE STOCK CHART HELPER
# ============================================================

def build_stock_candlestick_chart(
    frame,
    symbol,
    height=480
):

    required = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close"
    ]

    if frame.empty:
        return None

    if not all(
        column in frame.columns
        for column in required
    ):
        return None

    chart = frame.tail(250).copy()

    for column in [
        "Open",
        "High",
        "Low",
        "Close"
    ]:

        chart[column] = pd.to_numeric(
            chart[column],
            errors="coerce"
        )

    chart = chart.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close"
        ]
    )

    if chart.empty:
        return None

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=chart["Date"],
            open=chart["Open"],
            high=chart["High"],
            low=chart["Low"],
            close=chart["Close"],
            name=symbol,
            increasing_line_color="#22c55e",
            decreasing_line_color="#fb7185",
            increasing_fillcolor="#22c55e",
            decreasing_fillcolor="#fb7185"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=height,
        xaxis_rangeslider_visible=False,
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        font_color="#eaf2ff",
        margin=dict(
            l=15,
            r=15,
            t=30,
            b=15
        ),
        hovermode="x unified",
        title=f"{symbol} · Historical OHLC Movement"
    )

    return fig
# ============================================================
# AUTHENTICATION SCREEN
# ============================================================

def auth_screen():

    st.markdown(
        """
        <div style="
            max-width:650px;
            margin:35px auto 20px;
            padding:35px;
            background:linear-gradient(145deg,#10233e,#091426);
            border:1px solid rgba(90,170,230,.30);
            border-radius:24px;
            box-shadow:0 25px 70px rgba(0,0,0,.30);
            text-align:center;
        ">
            <div style="font-size:48px;">📈</div>
            <div style="
                font-size:32px;
                font-weight:800;
                color:#f3f8ff;
                font-family:Space Grotesk,sans-serif;
            ">
                STOCKPILOT AI
            </div>
            <div style="
                color:#9db7d5;
                margin-top:10px;
                line-height:1.7;
            ">
                Intelligent stock analysis · AI predictions ·
                Portfolio intelligence
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 1.3, 1])

    with center:

        login_tab, register_tab = st.tabs(
            ["Sign in", "Create account"]
        )

        with login_tab:

            st.subheader("Welcome back")

            username = st.text_input(
                "Username",
                key="login_username"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            if st.button(
                "Sign in to StockPilot",
                use_container_width=True,
                key="login_button"
            ):

                if not username.strip() or not password:
                    st.error("Enter your username and password.")

                elif login_user(username.strip(), password):

                    st.session_state["username"] = username.strip()
                    st.session_state["authenticated"] = True

                    st.rerun()

                else:

                    st.error("Incorrect username or password.")

        with register_tab:

            st.subheader("Create your account")

            new_username = st.text_input(
                "Choose a username",
                key="register_username"
            )

            new_password = st.text_input(
                "Create password",
                type="password",
                key="register_password"
            )

            confirm_password = st.text_input(
                "Confirm password",
                type="password",
                key="register_confirm"
            )

            st.caption(
                "Your account uses a local SQLite database."
            )

            if st.button(
                "Create StockPilot account",
                use_container_width=True,
                key="register_button"
            ):

                clean_username = new_username.strip()

                if not re.fullmatch(
                    r"[A-Za-z0-9_]{3,30}",
                    clean_username
                ):

                    st.error(
                        "Username must contain 3–30 letters, "
                        "numbers or underscores."
                    )

                elif len(new_password) < 8:

                    st.error(
                        "Password must contain at least 8 characters."
                    )

                elif new_password != confirm_password:

                    st.error("Passwords do not match.")

                else:

                    try:

                        register_user(
                            clean_username,
                            new_password
                        )

                        st.success(
                            "Account created. You can now sign in."
                        )

                    except sqlite3.IntegrityError:

                        st.error(
                            "That username already exists."
                        )

                    except Exception as exc:

                        st.error(
                            f"Account creation failed: {exc}"
                        )


# ============================================================
# STOCK SYMBOL HELPERS
# ============================================================

def yahoo_symbol(symbol):

    symbol = str(symbol).strip().upper()

    if not symbol:
        return ""

    if symbol.endswith(".NS") or symbol.endswith(".BO"):
        return symbol

    return symbol + ".NS"


def format_rupees(value):

    try:

        value = float(value)

        if not pd.notna(value):
            return "—"

        return f"₹{value:,.2f}"

    except (ValueError, TypeError):

        return "—"


def safe_float(value, default=0.0):

    try:

        result = float(value)

        if pd.notna(result):
            return result

    except (TypeError, ValueError):

        pass

    return default


# ============================================================
# MARKET DATA FALLBACK
# ============================================================

@st.cache_data(ttl=90)
def get_market_snapshot(symbol):

    ticker = yahoo_symbol(symbol)

    result = {
        "price": None,
        "previous_close": None,
        "change": None,
        "change_pct": None,
        "source": "Unavailable",
        "timestamp": None,
        "history": pd.DataFrame()
    }

    try:

        history = yf.Ticker(ticker).history(
            period="1y",
            interval="1d",
            auto_adjust=False
        )

        if history.empty:
            return result

        history = history.dropna(
            subset=["Close"]
        ).copy()

        if history.empty:
            return result

        current = safe_float(
            history["Close"].iloc[-1],
            None
        )

        previous = (
            safe_float(history["Close"].iloc[-2], None)
            if len(history) > 1
            else current
        )

        if current is None:
            return result

        change = (
            current - previous
            if previous is not None
            else 0.0
        )

        change_pct = (
            change / previous * 100
            if previous
            else 0.0
        )

        history = history.reset_index()

        if "Date" not in history.columns:
            history = history.rename(
                columns={history.columns[0]: "Date"}
            )

        result.update(
            {
                "price": current,
                "previous_close": previous,
                "change": change,
                "change_pct": change_pct,
                "source": "Yahoo Finance · Delayed",
                "timestamp": str(history["Date"].iloc[-1]),
                "history": history
            }
        )

        return result

    except Exception:

        return result


# ============================================================
# MARKET OVERVIEW CHART
# ============================================================

def render_market_chart(frame, symbol):

    if frame is None or frame.empty:

        st.warning(
            "Historical OHLC data is not available for this symbol."
        )

        return

    chart = frame.copy()

    required = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close"
    ]

    if not all(
        column in chart.columns
        for column in required
    ):

        st.warning(
            "The historical dataset does not contain all OHLC columns."
        )

        return

    chart["Date"] = pd.to_datetime(
        chart["Date"],
        errors="coerce"
    )

    for column in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]:

        if column in chart.columns:

            chart[column] = pd.to_numeric(
                chart[column],
                errors="coerce"
            )

    chart = (
        chart.dropna(
            subset=[
                "Date",
                "Open",
                "High",
                "Low",
                "Close"
            ]
        )
        .sort_values("Date")
        .tail(180)
    )

    if chart.empty:
        st.info("No valid candlestick data is available.")
        return

    chart["MA5"] = chart["Close"].rolling(5).mean()
    chart["MA10"] = chart["Close"].rolling(10).mean()

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=chart["Date"],
            open=chart["Open"],
            high=chart["High"],
            low=chart["Low"],
            close=chart["Close"],
            name="OHLC",
            increasing_line_color="#22c55e",
            decreasing_line_color="#fb7185",
            increasing_fillcolor="#22c55e",
            decreasing_fillcolor="#fb7185"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart["Date"],
            y=chart["MA5"],
            mode="lines",
            name="5-day average",
            line=dict(
                color="#38bdf8",
                width=1.6
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=chart["Date"],
            y=chart["MA10"],
            mode="lines",
            name="10-day average",
            line=dict(
                color="#fbbf24",
                width=1.6
            )
        )
    )

    fig.update_layout(
        title=f"{symbol} · Actual historical price movement",
        template="plotly_dark",
        height=480,
        paper_bgcolor="#0b1425",
        plot_bgcolor="#0b1425",
        font_color="#dceaff",
        margin=dict(l=15, r=15, t=55, b=15),
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h",
            y=1.08,
            x=0
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "responsive": True
        }
    )

    if "Volume" in chart.columns:

        volume = go.Figure()

        volume.add_trace(
            go.Bar(
                x=chart["Date"],
                y=chart["Volume"],
                name="Volume",
                marker_color="#3987d8"
            )
        )

        volume.update_layout(
            title="Trading volume",
            template="plotly_dark",
            height=190,
            paper_bgcolor="#0b1425",
            plot_bgcolor="#0b1425",
            font_color="#dceaff",
            margin=dict(l=15, r=15, t=45, b=10)
        )

        st.plotly_chart(
            volume,
            use_container_width=True,
            config={"displaylogo": False}
        )


# ============================================================
# MODEL EVALUATION CENTRE
# ============================================================

def render_model_intelligence(available, selected_model):

    st.markdown("## Model Intelligence Centre")

    st.caption(
        "Common evaluation sample: 100,000 observations from "
        "the later test period. These classification metrics "
        "are not live performance or proof of trading profitability."
    )

    rows = []

    for name, metrics in MODEL_EVALUATION.items():

        if name not in available:
            continue

        rows.append(
            {
                "Model": name,
                "Accuracy": metrics["accuracy"],
                "Balanced accuracy": metrics["balanced_accuracy"],
                "Macro F1": metrics["macro_f1"],
                "Weighted F1": metrics["weighted_f1"]
            }
        )

    if not rows:

        st.warning(
            "No verified model files were found in the configured folders."
        )

        return

    comparison = pd.DataFrame(rows)

    display = comparison.copy()

    for column in [
        "Accuracy",
        "Balanced accuracy",
        "Macro F1",
        "Weighted F1"
    ]:

        display[column] = (
            display[column] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    selected_metrics = MODEL_EVALUATION.get(
        selected_model
    )

    if selected_metrics:

        st.markdown("### Selected model performance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{selected_metrics['accuracy']:.2%}"
        )

        c2.metric(
            "Balanced accuracy",
            f"{selected_metrics['balanced_accuracy']:.2%}"
        )

        c3.metric(
            "Macro F1",
            f"{selected_metrics['macro_f1']:.2%}"
        )

        c4.metric(
            "Weighted F1",
            f"{selected_metrics['weighted_f1']:.2%}"
        )

    st.markdown("### Model comparison visualization")

    chart = go.Figure()

    for metric, color in [
        ("Accuracy", "#38bdf8"),
        ("Balanced accuracy", "#a78bfa"),
        ("Macro F1", "#34d399")
    ]:

        chart.add_trace(
            go.Bar(
                name=metric,
                x=comparison["Model"],
                y=comparison[metric] * 100
            )
        )

    chart.update_layout(
        barmode="group",
        template="plotly_dark",
        height=390,
        yaxis_title="Score (%)",
        paper_bgcolor="#0b1425",
        plot_bgcolor="#0b1425",
        font_color="#eaf2ff",
        margin=dict(l=15, r=15, t=35, b=90),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        chart,
        use_container_width=True,
        config={"displaylogo": False}
    )

    st.info(
        "The Random Forest Technical 25 model has the strongest "
        "Macro F1 in this supplied comparison. XGBoost has slightly "
        "higher balanced accuracy. Model selection should consider "
        "class-wise performance and future walk-forward testing."
    )


# ============================================================
# MODEL PREDICTION ENGINE
# ============================================================

def run_model_prediction(
    model_name,
    model_path,
    symbol,
    modified
):

    try:

        package = get_model(
            str(model_path),
            modified
        )

    except Exception as exc:

        st.error(
            f"Unable to load {model_name}: {exc}"
        )

        return None

    if not isinstance(package, dict):

        st.error(
            "The saved model package does not have the expected format."
        )

        return None

    model = package.get("model")

    features = package.get("features")

    labels = package.get(
        "labels",
        ["DOWN", "FLAT", "UP"]
    )

    label_to_id = package.get(
        "label_to_id",
        {}
    )

    if model is None or not features:

        st.error(
            "Model package is missing its model or feature list."
        )

        return None

    try:

        full = get_stock(
            str(DATA),
            modified,
            symbol,
            list(features)
        )

    except Exception as exc:

        st.error(
            f"Unable to load the model input data: {exc}"
        )

        return None

    if full.empty:

        st.warning(
            f"No historical training-format data was found for {symbol}."
        )

        return None

    missing = [
        feature
        for feature in features
        if feature not in full.columns
    ]

    if missing:

        st.error(
            "Required model features are missing: "
            + ", ".join(missing)
        )

        return None

    X = full[list(features)].copy()

    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    valid = X.notna().all(axis=1)

    X = X.loc[valid]

    if X.empty:

        st.warning(
            "The latest historical row does not contain all "
            "required model inputs."
        )

        return None

    latest_input = X.tail(1)

    try:

        raw_prediction = model.predict(
            latest_input
        )[0]

        prediction_label = label_prediction(
            raw_prediction,
            labels,
            label_to_id
        )

    except Exception as exc:

        st.error(
            f"Prediction failed: {exc}"
        )

        return None

    probabilities = []

    try:

        if hasattr(model, "predict_proba"):

            raw_probabilities = model.predict_proba(
                latest_input
            )[0]

            classes = getattr(
                model,
                "classes_",
                range(len(raw_probabilities))
            )

            for class_value, probability in zip(
                classes,
                raw_probabilities
            ):

                probabilities.append(
                    {
                        "Class": label_prediction(
                            class_value,
                            labels,
                            label_to_id
                        ),
                        "Probability": float(probability)
                    }
                )

    except Exception:

        probabilities = []

    latest_row = (
        full.loc[latest_input.index[-1]]
    )

    signal, direction, confidence, reason = (
        build_analysis_signal(
            prediction_label,
            probabilities,
            latest_row
        )
    )

    score, score_notes = build_signal_score(
        direction,
        confidence,
        latest_row
    )

    return {
        "model_name": model_name,
        "prediction": prediction_label,
        "direction": direction,
        "signal": signal,
        "confidence": confidence,
        "reason": reason,
        "probabilities": probabilities,
        "score": score,
        "score_notes": score_notes,
        "latest_row": latest_row,
        "features": list(features),
        "input": latest_input,
        "historical_data": full
    }


# ============================================================
# PREDICTION RESULT DISPLAY
# ============================================================

def render_prediction_result(result):

    if not result:
        return

    st.markdown("### AI direction prediction")

    direction = result["direction"]

    if direction == "BULLISH":
        color = "#22c55e"
        icon = "↗"

    elif direction == "BEARISH":
        color = "#fb7185"
        icon = "↘"

    else:
        color = "#fbbf24"
        icon = "→"

    st.markdown(
        f"""
        <div style="
            padding:24px;
            border-radius:18px;
            background:linear-gradient(120deg,#10233e,#0a192c);
            border:1px solid {color}66;
            box-shadow:0 12px 38px rgba(0,0,0,.20);
        ">
            <div style="
                font-size:12px;
                color:#91aaca;
                font-weight:800;
                letter-spacing:2px;
            ">
                MODEL OUTPUT
            </div>

            <div style="
                display:flex;
                align-items:center;
                gap:18px;
                margin-top:12px;
            ">
                <div style="
                    font-size:43px;
                    color:{color};
                    font-weight:900;
                ">
                    {icon}
                </div>

                <div>
                    <div style="
                        font-size:30px;
                        color:{color};
                        font-weight:900;
                    ">
                        {html.escape(direction)}
                    </div>

                    <div style="color:#d0ddef;font-size:14px;">
                        Suggested signal: {html.escape(result['signal'])}
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    confidence = result["confidence"]

    c1.metric(
        "Model confidence",
        f"{confidence:.2%}" if confidence is not None else "Unavailable"
    )

    c2.metric(
        "Indicator score",
        f"{result['score']:.1f}/100"
    )

    c3.metric(
        "Predicted class",
        result["prediction"]
    )

    st.markdown("#### Why did the model produce this result?")

    st.write(result["reason"])

    for note in result["score_notes"]:
        st.markdown(f"- {note}")

    if result["probabilities"]:

        st.markdown("#### Class probabilities")

        probability_frame = pd.DataFrame(
            result["probabilities"]
        )

        probability_frame["Probability (%)"] = (
            probability_frame["Probability"] * 100
        ).round(2)

        st.dataframe(
            probability_frame[
                ["Class", "Probability (%)"]
            ],
            use_container_width=True,
            hide_index=True
        )

        probability_chart = go.Figure(
            go.Bar(
                x=probability_frame["Class"],
                y=probability_frame["Probability"] * 100,
                text=[
                    f"{value:.1%}"
                    for value in probability_frame["Probability"]
                ],
                textposition="outside",
                marker_color=[
                    "#fb7185",
                    "#fbbf24",
                    "#22c55e"
                ][:len(probability_frame)]
            )
        )

        probability_chart.update_layout(
            template="plotly_dark",
            height=300,
            yaxis_title="Probability (%)",
            paper_bgcolor="#0b1425",
            plot_bgcolor="#0b1425",
            font_color="#eaf2ff",
            margin=dict(l=15, r=15, t=25, b=15)
        )

        st.plotly_chart(
            probability_chart,
            use_container_width=True,
            config={"displaylogo": False}
        )

    else:

        st.info(
            "This model does not expose class probabilities."
        )

    st.caption(
        "A classification prediction is not a guaranteed price forecast "
        "or a recommendation to place a live order."
    )


# ============================================================
# ATR AND TECHNICAL INDICATOR DISPLAY
# ============================================================

def render_technical_indicators(latest_row):

    st.markdown("### Technical indicator monitor")

    indicator_names = [
        ("RSI_14", "RSI 14"),
        ("MA_5", "Moving average 5"),
        ("MA_10", "Moving average 10"),
        ("MACD_PCT", "MACD"),
        ("ATR_14_PCT", "ATR percentage"),
        ("BB_PERCENT_B", "Bollinger %B"),
        ("VOLUME_RATIO_20", "Volume ratio")
    ]

    cols = st.columns(4)

    for index, (field, label) in enumerate(indicator_names):

        value = latest_row.get(field)

        if pd.isna(value):
            display_value = "Unavailable"

        else:

            try:

                numeric = float(value)

                if field in ("MA_5", "MA_10"):
                    display_value = format_rupees(numeric)

                elif field.endswith("_PCT"):
                    display_value = f"{numeric:.2f}%"

                else:
                    display_value = f"{numeric:.2f}"

            except (ValueError, TypeError):

                display_value = str(value)

        with cols[index % 4]:

            st.metric(
                label,
                display_value
            )


def render_risk_plan(latest_row, current_price):

    atr_pct = latest_row.get("ATR_14_PCT")

    if pd.isna(atr_pct):

        st.info(
            "ATR-based risk levels are unavailable for this stock."
        )

        return

    plan = build_risk_plan(
        current_price,
        atr_pct
    )

    if not plan:
        return

    st.markdown("### Volatility-based risk levels")

    a, b, c = st.columns(3)

    a.metric(
        "Reference price",
        format_rupees(plan["entry"])
    )

    b.metric(
        "ATR stop distance",
        f"{plan['atr_pct']:.2f}%"
    )

    c.metric(
        "Risk/reward assumption",
        "1 : 2"
    )

    buy_col, sell_col = st.columns(2)

    with buy_col:

        st.markdown("#### Illustrative bullish levels")

        st.metric(
            "Stop level",
            format_rupees(plan["buy_stop"])
        )

        st.metric(
            "Target level",
            format_rupees(plan["buy_target"])
        )

    with sell_col:

        st.markdown("#### Illustrative bearish levels")

        st.metric(
            "Stop level",
            format_rupees(plan["sell_stop"])
        )

        st.metric(
            "Target level",
            format_rupees(plan["sell_target"])
        )

    st.caption(
        "These are illustrative ATR calculations, not guaranteed "
        "execution prices. Account for gaps, liquidity, brokerage "
        "and slippage."
    )


# ============================================================
# USER PORTFOLIO DATA
# ============================================================

def get_holdings(username):

    with db() as con:

        rows = con.execute(
            """
            SELECT
                symbol,
                quantity,
                avg_price,
                stop_loss,
                target_price
            FROM holdings
            WHERE username=?
            ORDER BY symbol
            """,
            (username,)
        ).fetchall()

    return pd.DataFrame(
        [dict(row) for row in rows]
    )


def get_transactions(username, limit=100):

    with db() as con:

        rows = con.execute(
            """
            SELECT
                id,
                kind,
                symbol,
                quantity,
                price,
                amount,
                created_at
            FROM transactions
            WHERE username=?
            ORDER BY id DESC
            LIMIT ?
            """,
            (username, limit)
        ).fetchall()

    return pd.DataFrame(
        [dict(row) for row in rows]
    )


def get_watchlist(username):

    with db() as con:

        rows = con.execute(
            """
            SELECT symbol
            FROM watchlist
            WHERE username=?
            ORDER BY symbol
            """,
            (username,)
        ).fetchall()

    return [
        row["symbol"]
        for row in rows
    ]


def add_watchlist(username, symbol):

    symbol = str(symbol).strip().upper()

    if not re.fullmatch(
        r"[A-Z0-9&.-]{1,30}",
        symbol
    ):
        return False

    with db() as con:

        con.execute(
            """
            INSERT OR IGNORE INTO watchlist(
                username,
                symbol
            )
            VALUES(?,?)
            """,
            (username, symbol)
        )

    return True


def remove_watchlist(username, symbol):

    with db() as con:

        con.execute(
            """
            DELETE FROM watchlist
            WHERE username=? AND symbol=?
            """,
            (username, symbol)
        )


# ============================================================
# STOP-LOSS AND TARGET MONITORING
# ============================================================

def save_monitoring_levels(
    username,
    symbol,
    stop_loss,
    target_price
):

    stop_loss = (
        float(stop_loss)
        if stop_loss and float(stop_loss) > 0
        else None
    )

    target_price = (
        float(target_price)
        if target_price and float(target_price) > 0
        else None
    )

    with db() as con:

        con.execute(
            """
            UPDATE holdings
            SET stop_loss=?,
                target_price=?
            WHERE username=? AND symbol=?
            """,
            (
                stop_loss,
                target_price,
                username,
                symbol
            )
        )


def render_monitoring_alerts(username, holdings):

    if holdings.empty:
        return

    st.markdown("### Portfolio monitoring alerts")

    alerts = []

    for _, holding in holdings.iterrows():

        symbol = holding["symbol"]

        stop_loss = holding.get("stop_loss")
        target_price = holding.get("target_price")

        if pd.isna(stop_loss) and pd.isna(target_price):
            continue

        snapshot = get_market_snapshot(symbol)

        price = snapshot.get("price")

        if price is None:
            continue

        if pd.notna(stop_loss) and stop_loss > 0:

            if price <= stop_loss:

                alerts.append(
                    f"⚠️ {symbol}: price {format_rupees(price)} "
                    f"is at or below your stop-loss "
                    f"{format_rupees(stop_loss)}."
                )

        if pd.notna(target_price) and target_price > 0:

            if price >= target_price:

                alerts.append(
                    f"🎯 {symbol}: price {format_rupees(price)} "
                    f"has reached or exceeded your target "
                    f"{format_rupees(target_price)}."
                )

    if alerts:

        for alert in alerts:
            st.warning(alert)

    else:

        st.success(
            "No configured stop-loss or target levels have been triggered."
        )
# ============================================================
# WALLET SCREEN
# ============================================================

def render_wallet(username):

    render_premium_hero(
        "Your trading wallet",
        "Manage your virtual trading capital and monitor every transaction.",
        section="wallet",
        art="ring"
    )

    balance = user_cash(username)

    st.metric(
        "Available virtual balance",
        format_rupees(balance)
    )

    deposit_tab, withdraw_tab = st.tabs(
        ["Add virtual funds", "Withdraw virtual funds"]
    )

    with deposit_tab:

        with st.form("deposit_form"):

            amount = st.number_input(
                "Deposit amount (₹)",
                min_value=1.0,
                max_value=100000000.0,
                value=10000.0,
                step=1000.0
            )

            submitted = st.form_submit_button(
                "Add funds",
                use_container_width=True
            )

        if submitted:

            success, message = wallet_change(
                username,
                amount,
                "DEPOSIT"
            )

            if success:
                st.success(message)
                st.rerun()

            else:
                st.error(message)

    with withdraw_tab:

        with st.form("withdraw_form"):

            amount = st.number_input(
                "Withdrawal amount (₹)",
                min_value=1.0,
                max_value=100000000.0,
                value=1000.0,
                step=500.0
            )

            submitted = st.form_submit_button(
                "Withdraw funds",
                use_container_width=True
            )

        if submitted:

            success, message = wallet_change(
                username,
                amount,
                "WITHDRAW"
            )

            if success:
                st.success(message)
                st.rerun()

            else:
                st.error(message)

    st.divider()

    st.markdown("### Wallet activity")

    transactions = get_transactions(
        username,
        limit=200
    )

    if transactions.empty:

        st.info("Your wallet has no transactions yet.")

    else:

        wallet_transactions = transactions[
            transactions["kind"].isin(
                ["DEPOSIT", "WITHDRAW"]
            )
        ]

        if wallet_transactions.empty:

            st.info("No deposit or withdrawal history yet.")

        else:

            st.dataframe(
                wallet_transactions[
                    [
                        "kind",
                        "amount",
                        "created_at"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# PORTFOLIO SCREEN
# ============================================================

def render_portfolio(username):

    render_premium_hero(
        "Portfolio command centre",
        "Track your positions, market value, unrealized profit and risk levels.",
        section="portfolio",
        art="bars"
    )

    holdings = get_holdings(username)

    cash = user_cash(username)

    if holdings.empty:

        st.metric(
            "Available virtual cash",
            format_rupees(cash)
        )

        st.info(
            "You do not hold any stocks yet. "
            "Use the paper trading panel to create a position."
        )

        return

    positions = []

    total_invested = 0.0
    total_market_value = 0.0

    for _, holding in holdings.iterrows():

        symbol = holding["symbol"]

        quantity = int(holding["quantity"])

        average = float(holding["avg_price"])

        invested = quantity * average

        snapshot = get_market_snapshot(symbol)

        current_price = snapshot.get("price")

        if current_price is None:
            current_price = average

        market_value = quantity * current_price

        pnl = market_value - invested

        pnl_pct = (
            pnl / invested * 100
            if invested
            else 0.0
        )

        total_invested += invested
        total_market_value += market_value

        positions.append(
            {
                "Symbol": symbol,
                "Quantity": quantity,
                "Average price": average,
                "Current price": current_price,
                "Invested": invested,
                "Market value": market_value,
                "P&L": pnl,
                "P&L %": pnl_pct,
                "Stop loss": holding.get("stop_loss"),
                "Target": holding.get("target_price")
            }
        )

    portfolio = pd.DataFrame(positions)

    total_pnl = (
        total_market_value - total_invested
    )

    total_pnl_pct = (
        total_pnl / total_invested * 100
        if total_invested
        else 0.0
    )

    total_equity = (
        cash + total_market_value
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total equity",
        format_rupees(total_equity)
    )

    c2.metric(
        "Invested value",
        format_rupees(total_invested)
    )

    c3.metric(
        "Current market value",
        format_rupees(total_market_value)
    )

    c4.metric(
        "Unrealized P&L",
        format_rupees(total_pnl),
        f"{total_pnl_pct:.2f}%"
    )

    st.markdown("### Your positions")

    display = portfolio.copy()

    for column in [
        "Average price",
        "Current price",
        "Invested",
        "Market value",
        "P&L",
        "Stop loss",
        "Target"
    ]:

        display[column] = display[column].apply(
            lambda value: (
                format_rupees(value)
                if pd.notna(value)
                else "—"
            )
        )

    display["P&L %"] = (
        portfolio["P&L %"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Position allocation")

    allocation = go.Figure(
        go.Pie(
            labels=portfolio["Symbol"],
            values=portfolio["Market value"],
            hole=0.65,
            textinfo="label+percent"
        )
    )

    allocation.update_layout(
        template="plotly_dark",
        height=360,
        paper_bgcolor="#0b1425",
        font_color="#eaf2ff",
        margin=dict(l=15, r=15, t=25, b=15)
    )

    st.plotly_chart(
        allocation,
        use_container_width=True,
        config={"displaylogo": False}
    )

    st.divider()

    render_monitoring_alerts(
        username,
        holdings
    )

    st.divider()

    st.markdown("### Manage stop-loss and target levels")

    symbols = holdings["symbol"].tolist()

    selected = st.selectbox(
        "Choose a holding",
        symbols,
        key="portfolio_monitor_symbol"
    )

    selected_holding = holdings[
        holdings["symbol"] == selected
    ].iloc[0]

    current_stop = selected_holding.get("stop_loss")
    current_target = selected_holding.get("target_price")

    if pd.isna(current_stop):
        current_stop = 0.0

    if pd.isna(current_target):
        current_target = 0.0

    snapshot = get_market_snapshot(selected)

    current_price = snapshot.get("price")

    if current_price is None:
        current_price = float(selected_holding["avg_price"])

    st.caption(
        f"Current reference price: {format_rupees(current_price)}"
    )

    with st.form("monitoring_levels_form"):

        stop_value = st.number_input(
            "Stop-loss price (₹; 0 clears)",
            min_value=0.0,
            value=float(current_stop),
            step=0.05
        )

        target_value = st.number_input(
            "Target price (₹; 0 clears)",
            min_value=0.0,
            value=float(current_target),
            step=0.05
        )

        save_levels = st.form_submit_button(
            "Save monitoring levels",
            use_container_width=True
        )

    if save_levels:

        if (
            stop_value > 0
            and stop_value >= current_price
        ):

            st.error(
                "Stop-loss should be below the current reference price."
            )

        elif (
            target_value > 0
            and target_value <= current_price
        ):

            st.error(
                "Target should be above the current reference price."
            )

        elif (
            stop_value > 0
            and target_value > 0
            and stop_value >= target_value
        ):

            st.error(
                "Stop-loss must be below the target."
            )

        else:

            save_monitoring_levels(
                username,
                selected,
                stop_value,
                target_value
            )

            st.success(
                "Monitoring levels saved."
            )

            st.rerun()


# ============================================================
# WATCHLIST SCREEN
# ============================================================

def render_watchlist(username, symbols):

    render_premium_hero(
        "Market watchlist",
        "Build your own stock universe and monitor important market movements.",
        section="watchlist",
        art="star"
    )

    left, right = st.columns([2, 1])

    with left:

        new_symbol = st.text_input(
            "Add NSE stock symbol",
            placeholder="Example: RELIANCE",
            key="watchlist_new_symbol"
        )

    with right:

        st.write("")

        if st.button(
            "＋ Add stock",
            use_container_width=True
        ):

            if new_symbol.strip():

                if add_watchlist(
                    username,
                    new_symbol
                ):

                    st.success(
                        f"{new_symbol.upper()} added."
                    )

                    st.rerun()

                else:

                    st.error("Invalid stock symbol.")

    watchlist = get_watchlist(username)

    if not watchlist:

        st.info(
            "Your watchlist is empty. Add a stock to begin."
        )

        return

    rows = []

    for symbol in watchlist:

        snapshot = get_market_snapshot(symbol)

        price = snapshot.get("price")

        change = snapshot.get("change")

        change_pct = snapshot.get("change_pct")

        rows.append(
            {
                "Symbol": symbol,
                "Price": price,
                "Change": change,
                "Change %": change_pct,
                "Source": snapshot.get("source")
            }
        )

    frame = pd.DataFrame(rows)

    st.markdown("### Your tracked stocks")

    display = frame.copy()

    display["Price"] = display["Price"].apply(
        format_rupees
    )

    display["Change"] = display["Change"].apply(
        lambda value: (
            format_rupees(value)
            if pd.notna(value)
            else "—"
        )
    )

    display["Change %"] = display["Change %"].apply(
        lambda value: (
            f"{value:+.2f}%"
            if pd.notna(value)
            else "—"
        )
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Watchlist actions")

    selected = st.selectbox(
        "Select stock",
        watchlist,
        key="watchlist_selected"
    )

    action_col1, action_col2 = st.columns(2)

    with action_col1:

        if st.button(
            "View stock analysis",
            use_container_width=True
        ):

            st.session_state["selected_symbol"] = selected

            st.info(
                "Stock selected. Open the Dashboard or AI Prediction tab."
            )

    with action_col2:

        if st.button(
            "Remove from watchlist",
            use_container_width=True
        ):

            remove_watchlist(
                username,
                selected
            )

            st.success(
                f"{selected} removed."
            )

            st.rerun()


# ============================================================
# TRANSACTION HISTORY
# ============================================================

def render_transaction_history(username):

    transactions = get_transactions(
        username,
        limit=300
    )

    st.markdown("### Complete transaction history")

    if transactions.empty:

        st.info("No transactions found.")

        return

    st.dataframe(
        transactions,
        use_container_width=True,
        hide_index=True
    )

    csv_data = transactions.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download transaction history",
        data=csv_data,
        file_name="stockpilot_transactions.csv",
        mime="text/csv"
    )


# ============================================================
# LOCAL AI ASSISTANT
# ============================================================

def answer_stock_question(question, symbol, snapshot, latest_row=None):

    question = str(question).strip().lower()

    if not question:

        return (
            "Ask me about a stock, RSI, MACD, moving averages, "
            "portfolio risk or your model prediction."
        )

    price = snapshot.get("price")

    change_pct = snapshot.get("change_pct")

    if any(
        word in question
        for word in ["price", "current price", "trading at"]
    ):

        if price is None:

            return (
                f"I could not retrieve the current reference price "
                f"for {symbol}."
            )

        return (
            f"{symbol} has a retrieved reference price of "
            f"{format_rupees(price)}. "
            f"Data source: {snapshot.get('source')}."
        )

    if "rsi" in question:

        if latest_row is not None:

            value = latest_row.get("RSI_14")

            if pd.notna(value):

                value = float(value)

                if value >= 70:
                    interpretation = "the upper/overbought zone"

                elif value <= 30:
                    interpretation = "the lower/oversold zone"

                else:
                    interpretation = "the middle momentum range"

                return (
                    f"{symbol} has an RSI(14) value of {value:.2f}. "
                    f"That is in {interpretation}. RSI is a momentum "
                    f"indicator and should not be used alone."
                )

        return "RSI data is unavailable for the selected stock."

    if "macd" in question:

        if latest_row is not None:

            value = latest_row.get("MACD_HIST_PCT")

            if pd.notna(value):

                value = float(value)

                interpretation = (
                    "positive"
                    if value > 0
                    else "negative"
                    if value < 0
                    else "neutral"
                )

                return (
                    f"The MACD histogram percentage for {symbol} "
                    f"is {value:.4f}, which is {interpretation}. "
                    f"Compare it with the MACD signal and price trend."
                )

        return "MACD data is unavailable."

    if "volume" in question:

        if latest_row is not None:

            value = latest_row.get("VOLUME_RATIO_20")

            if pd.notna(value):

                return (
                    f"The 20-day volume ratio for {symbol} is "
                    f"{float(value):.2f}. A value above 1 indicates "
                    f"volume above its 20-day reference average."
                )

        return "Volume ratio information is unavailable."

    if "trend" in question or "moving average" in question:

        if latest_row is not None:

            ma5 = latest_row.get("MA_5")
            ma10 = latest_row.get("MA_10")

            if pd.notna(ma5) and pd.notna(ma10):

                if ma5 > ma10:
                    trend = "positive short-term moving-average alignment"

                elif ma5 < ma10:
                    trend = "negative short-term moving-average alignment"

                else:
                    trend = "flat moving-average alignment"

                return (
                    f"{symbol} currently shows {trend}. "
                    f"MA5: {format_rupees(ma5)}, "
                    f"MA10: {format_rupees(ma10)}."
                )

        return "Moving-average information is unavailable."

    if "change" in question or "today" in question:

        if change_pct is not None:

            return (
                f"The retrieved price change for {symbol} is "
                f"{change_pct:+.2f}%. "
                f"Source: {snapshot.get('source')}."
            )

        return "Price-change information is unavailable."

    if any(
        word in question
        for word in ["risk", "stop loss", "target"]
    ):

        return (
            "Risk management should consider volatility, liquidity, "
            "position size and your maximum acceptable loss. "
            "StockPilot can calculate illustrative ATR-based stop "
            "and target levels in the AI Prediction section."
        )

    if any(
        word in question
        for word in ["buy", "sell", "should i"]
    ):

        return (
            "I cannot guarantee whether a stock will rise or fall. "
            "Check the selected model's direction, class probabilities, "
            "technical indicators and risk levels before making a "
            "decision. Paper trading is available to test a strategy."
        )

    return (
        f"I can help analyze {symbol}. Try asking about its price, "
        f"trend, RSI, MACD, volume, risk levels or model prediction. "
        f"This assistant uses local rule-based explanations; "
        f"it is not a live generative AI service."
    )


def render_ai_assistant(
    symbol,
    snapshot,
    latest_row,
    prediction_result
):

    render_premium_hero(
        "StockPilot AI assistant",
        "Explore market data and understand technical indicators using natural-language questions.",
        section="AI ASSISTANT",
        art="orbit"
    )

    if "assistant_messages" not in st.session_state:

        st.session_state["assistant_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! Ask me about stock prices, trends, RSI, "
                    "MACD, volume or risk management."
                )
            }
        ]

    for message in st.session_state["assistant_messages"]:

        with st.chat_message(message["role"]):

            st.markdown(
                message["content"]
            )

    question = st.chat_input(
        f"Ask about {symbol}..."
    )

    if question:

        st.session_state["assistant_messages"].append(
            {
                "role": "user",
                "content": question
            }
        )

        answer = answer_stock_question(
            question,
            symbol,
            snapshot,
            latest_row
        )

        if (
            prediction_result
            and any(
                word in question.lower()
                for word in [
                    "prediction",
                    "model",
                    "signal",
                    "direction"
                ]
            )
        ):

            answer += (
                f"\n\nCurrent model direction: "
                f"{prediction_result['direction']}."
                f"\nSuggested signal: "
                f"{prediction_result['signal']}."
            )

        st.session_state["assistant_messages"].append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.rerun()

    if st.button(
        "Clear conversation",
        key="clear_assistant_chat"
    ):

        st.session_state["assistant_messages"] = []

        st.rerun()
# ============================================================
# PAPER TRADING PANEL
# ============================================================

def render_paper_trading(username, symbol, current_price):

    st.markdown("### Paper trading")

    st.caption(
        "Orders in this panel are simulated and update your "
        "StockPilot virtual wallet and holdings."
    )

    if current_price is None or current_price <= 0:

        st.warning(
            "A valid reference price is unavailable. "
            "Paper trading is disabled for this stock."
        )

        return

    st.metric(
        "Reference price",
        format_rupees(current_price)
    )

    buy_tab, sell_tab = st.tabs(
        ["Buy shares", "Sell shares"]
    )

    with buy_tab:

        with st.form("paper_buy_form"):

            buy_quantity = st.number_input(
                "Number of shares",
                min_value=1,
                max_value=1000000,
                value=1,
                step=1,
                key="paper_buy_quantity"
            )

            buy_price = st.number_input(
                "Execution price (₹)",
                min_value=0.01,
                value=float(current_price),
                step=0.05,
                key="paper_buy_price"
            )

            buy_submitted = st.form_submit_button(
                "Confirm paper BUY",
                use_container_width=True
            )

        if buy_submitted:

            success, message = trade(
                username,
                symbol,
                buy_quantity,
                buy_price,
                "BUY"
            )

            if success:

                st.success(message)
                st.rerun()

            else:

                st.error(message)

    with sell_tab:

        holdings = get_holdings(username)

        owned = 0

        if not holdings.empty:

            matching = holdings[
                holdings["symbol"] == symbol
            ]

            if not matching.empty:
                owned = int(matching.iloc[0]["quantity"])

        st.caption(
            f"Available shares to sell: {owned}"
        )

        with st.form("paper_sell_form"):

            sell_quantity = st.number_input(
                "Number of shares",
                min_value=1,
                max_value=max(1, owned),
                value=1,
                step=1,
                key="paper_sell_quantity"
            )

            sell_price = st.number_input(
                "Execution price (₹)",
                min_value=0.01,
                value=float(current_price),
                step=0.05,
                key="paper_sell_price"
            )

            sell_submitted = st.form_submit_button(
                "Confirm paper SELL",
                use_container_width=True
            )

        if sell_submitted:

            if owned < 1:

                st.error(
                    f"You do not own any {symbol} shares."
                )

            else:

                success, message = trade(
                    username,
                    symbol,
                    sell_quantity,
                    sell_price,
                    "SELL"
                )

                if success:

                    st.success(message)
                    st.rerun()

                else:

                    st.error(message)


# ============================================================
# UPSTOX CONNECTION STATUS PANEL
# ============================================================

def render_upstox_panel():

    render_premium_hero(
        "Upstox integration",
        "Broker connection status and live-trading safety controls.",
        section="BROKER",
        art="ring"
    )

    access_token = (
        os.getenv("UPSTOX_ACCESS_TOKEN")
        or st.session_state.get("upstox_access_token")
    )

    api_key = os.getenv("UPSTOX_API_KEY")

    api_secret = os.getenv("UPSTOX_API_SECRET")

    redirect_uri = os.getenv("UPSTOX_REDIRECT_URI")

    live_enabled = (
        os.getenv(
            "STOCKPILOT_LIVE_TRADING_ENABLED",
            "false"
        ).strip().lower() == "true"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Broker configuration")

        st.write(
            "Upstox API key:",
            "Configured" if api_key else "Not configured"
        )

        st.write(
            "API secret:",
            "Configured" if api_secret else "Not configured"
        )

        st.write(
            "Redirect URI:",
            "Configured" if redirect_uri else "Not configured"
        )

        st.write(
            "Access token:",
            "Available" if access_token else "Not available"
        )

    with col2:

        st.markdown("### Trading safety")

        if live_enabled:

            st.warning(
                "Live trading is enabled in the environment configuration. "
                "This application still requires explicit live-order "
                "implementation and confirmation."
            )

        else:

            st.success(
                "Live trading is disabled."
            )

        st.info(
            "Paper trading remains available independently of "
            "the broker connection."
        )

    st.divider()

    st.markdown("### Connection guidance")

    st.write(
        "Configure your Upstox API credentials and access token "
        "in your local environment file. Never share your API "
        "secret or access token in chat or screenshots."
    )

    st.code(
        """
UPSTOX_API_KEY=your_api_key
UPSTOX_API_SECRET=your_api_secret
UPSTOX_REDIRECT_URI=your_redirect_uri
UPSTOX_ACCESS_TOKEN=your_access_token

STOCKPILOT_LIVE_TRADING_ENABLED=false
        """.strip(),
        language="text"
    )

    st.caption(
        "This status panel does not submit broker orders or "
        "claim that an authenticated streaming connection exists. "
        "Your existing Upstox OAuth and streaming workflow must "
        "be connected to the actual broker functions before "
        "live data or orders can be used here."
    )

    st.markdown(
        "[Upstox developer portal](https://upstox.com/developer/api-documentation/)"
    )


# ============================================================
# DASHBOARD
# ============================================================

def render_dashboard(
    username,
    symbol,
    snapshot,
    stock,
    prediction_result
):

    render_premium_hero(
        "Market intelligence dashboard",
        "Your real-stock market overview, historical price action and portfolio signals.",
        section="DASHBOARD",
        art="bars"
    )

    current_price = snapshot.get("price")

    change = snapshot.get("change")

    change_pct = snapshot.get("change_pct")

    if current_price is None:

        st.warning(
            "The external market quote is unavailable. "
            "Historical dataset information may still be displayed."
        )

        current_price = (
            safe_float(stock["Close"].iloc[-1], 0)
            if not stock.empty and "Close" in stock.columns
            else None
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected stock",
        symbol
    )

    c2.metric(
        "Reference price",
        format_rupees(current_price)
    )

    c3.metric(
        "Price change",
        format_rupees(change),
        (
            f"{change_pct:+.2f}%"
            if change_pct is not None
            else None
        )
    )

    c4.metric(
        "Virtual wallet",
        format_rupees(user_cash(username))
    )

    st.caption(
        f"Quote source: {snapshot.get('source', 'Unavailable')} "
        f"· Retrieved time: {snapshot.get('timestamp') or 'Unavailable'}"
    )

    st.divider()

    st.markdown("### Real stock price movement")

    render_market_chart(
        stock,
        symbol
    )

    st.divider()

    st.markdown("### AI market outlook")

    if prediction_result:

        result = prediction_result

        direction = result["direction"]

        confidence = result["confidence"]

        a, b, c = st.columns(3)

        a.metric(
            "AI direction",
            direction
        )

        b.metric(
            "Suggested signal",
            result["signal"]
        )

        c.metric(
            "Model confidence",
            (
                f"{confidence:.2%}"
                if confidence is not None
                else "Unavailable"
            )
        )

        st.write(result["reason"])

    else:

        st.info(
            "The selected model prediction is not available."
        )

    st.divider()

    st.markdown("### Quick paper trading")

    render_paper_trading(
        username,
        symbol,
        current_price
    )

    st.divider()

    st.markdown("### Recent account activity")

    transactions = get_transactions(
        username,
        limit=5
    )

    if transactions.empty:

        st.info("No transactions yet.")

    else:

        st.dataframe(
            transactions,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# AI PREDICTION TAB
# ============================================================

def render_prediction_tab(
    available,
    selected_model,
    model_path,
    symbol,
    modified,
    snapshot
):

    render_premium_hero(
        "AI prediction laboratory",
        "Compare machine-learning models, inspect prediction probabilities and understand technical risk.",
        section="AI LAB",
        art="orbit"
    )

    render_model_intelligence(
        available,
        selected_model
    )

    st.divider()

    st.markdown("### Generate stock prediction")

    st.write(
        f"Selected stock: **{symbol}**"
    )

    st.write(
        f"Selected model: **{selected_model}**"
    )

    if st.button(
        "Run AI prediction",
        use_container_width=True,
        key="run_ai_prediction"
    ):

        with st.spinner(
            f"Analyzing {symbol} using {selected_model}..."
        ):

            result = run_model_prediction(
                selected_model,
                model_path,
                symbol,
                modified
            )

        if result:

            st.session_state["last_prediction"] = result

            st.success(
                "Prediction generated successfully."
            )

        else:

            st.session_state["last_prediction"] = None

    result = st.session_state.get(
        "last_prediction"
    )

    if result and result.get("model_name") == selected_model:

        st.divider()

        render_prediction_result(result)

        st.divider()

        render_technical_indicators(
            result["latest_row"]
        )

        current_price = snapshot.get("price")

        if current_price is None:
            current_price = safe_float(
                result["latest_row"].get("Close"),
                None
            )

        if current_price is not None:

            st.divider()

            render_risk_plan(
                result["latest_row"],
                current_price
            )

        st.divider()

        st.markdown("### Model input information")

        st.write(
            f"Input features: {len(result['features'])}"
        )

        with st.expander(
            "Inspect model input features"
        ):

            st.dataframe(
                result["input"],
                use_container_width=True
            )

    else:

        st.info(
            "Run a prediction to see the model's output, "
            "probabilities, indicators and risk calculations."
        )


# ============================================================
# APPLICATION MAIN
# ============================================================

def main():

    if not st.session_state.get("authenticated"):

        auth_screen()

        return

    username = st.session_state.get("username")

    if not username:

        st.session_state.clear()

        st.rerun()

        return

    # --------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------

    with st.sidebar:

        st.markdown(
            """
            <div style="
                padding:15px 8px 22px;
                border-bottom:1px solid rgba(100,160,220,.20);
                margin-bottom:20px;
            ">
                <div style="
                    font-size:25px;
                    font-weight:900;
                    color:#f2f8ff;
                    font-family:Space Grotesk,sans-serif;
                ">
                    📈 STOCKPILOT
                </div>
                <div style="
                    font-size:10px;
                    letter-spacing:3px;
                    color:#48e0df;
                    margin-top:5px;
                    font-weight:800;
                ">
                    AI MARKET INTELLIGENCE
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write(
            f"Welcome, **{username}**"
        )

        st.metric(
            "Virtual cash",
            format_rupees(user_cash(username))
        )

        st.divider()

        st.markdown("### Market selection")

        if not DATA.exists():

            st.error(
                "Processed dataset not found."
            )

            st.caption(str(DATA))

            return

        modified = DATA.stat().st_mtime

        try:

            with st.spinner(
                "Loading stock universe..."
            ):

                symbols = get_symbols(
                    str(DATA),
                    modified
                )

        except Exception as exc:

            st.error(
                f"Unable to load stock symbols: {exc}"
            )

            return

        if not symbols:

            st.error(
                "No stock symbols were found in the dataset."
            )

            return

        preferred_symbol = st.session_state.get(
            "selected_symbol",
            "RELIANCE"
        )

        if preferred_symbol not in symbols:

            preferred_symbol = symbols[0]

        symbol = st.selectbox(
            "NSE stock",
            symbols,
            index=symbols.index(preferred_symbol),
            key="stock_selector"
        )

        st.session_state["selected_symbol"] = symbol

        st.divider()

        st.markdown("### AI model")

        available = {
            name: path
            for name, path in MODELS.items()
            if path.exists()
        }

        if not available:

            st.error(
                "No configured model files were found."
            )

            st.caption(
                "Check the models directory."
            )

            return

        model_names = list(available.keys())

        default_model = (
            "Random Forest · Technical 25"
            if "Random Forest · Technical 25" in model_names
            else model_names[0]
        )

        selected_model = st.selectbox(
            "Prediction model",
            model_names,
            index=model_names.index(default_model),
            key="stockpilot_model_selector"
        )

        model_info = MODEL_METADATA.get(
            selected_model,
            {}
        )

        st.caption(
            f"{model_info.get('family', 'Model')} · "
            f"{model_info.get('features', '—')} input features"
        )

        st.divider()

        st.markdown("### Data controls")

        if st.button(
            "Refresh market data",
            use_container_width=True
        ):

            st.cache_data.clear()

            st.rerun()

        st.caption(
            "Market quotes are subject to external provider delays "
            "and availability."
        )

        st.divider()

        if st.button(
            "Sign out",
            use_container_width=True
        ):

            for key in [
                "authenticated",
                "username",
                "last_prediction",
                "assistant_messages"
            ]:

                st.session_state.pop(
                    key,
                    None
                )

            st.rerun()

    # --------------------------------------------------------
    # MARKET DATA
    # --------------------------------------------------------

    snapshot = get_market_snapshot(
        symbol
    )

    current_price = snapshot.get("price")

    # --------------------------------------------------------
    # HISTORICAL DATA
    # --------------------------------------------------------

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "MA_5",
        "MA_10",
        "RSI_14",
        "MACD_PCT",
        "MACD_HIST_PCT",
        "ATR_14_PCT",
        "BB_PERCENT_B",
        "VOLUME_RATIO_20"
    ]

    try:

        with st.spinner(
            f"Loading historical data for {symbol}..."
        ):

            stock = get_stock(
                str(DATA),
                modified,
                symbol,
                required_columns
            )

    except Exception as exc:

        st.error(
            f"Unable to load historical stock data: {exc}"
        )

        return

    if stock.empty:

        st.error(
            f"No historical records found for {symbol}."
        )

        return

    latest = stock.iloc[-1]

    if current_price is None:

        current_price = safe_float(
            latest.get("Close"),
            None
        )

    # --------------------------------------------------------
    # MODEL PREDICTION CACHE IN SESSION
    # --------------------------------------------------------

    prediction_result = st.session_state.get(
        "last_prediction"
    )

    if (
        prediction_result
        and prediction_result.get("model_name") != selected_model
    ):

        prediction_result = None

    model_path = available[selected_model]

    # --------------------------------------------------------
    # APPLICATION NAVIGATION
    # --------------------------------------------------------

    dash, lab, assistant, wallet, portfolio, watch, broker = st.tabs(
        [
            "📊 Dashboard",
            "🧠 AI Prediction",
            "💬 AI Assistant",
            "💰 Wallet",
            "💼 Portfolio",
            "⭐ Watchlist",
            "🔌 Upstox"
        ]
    )

    with dash:

        render_dashboard(
            username,
            symbol,
            snapshot,
            stock,
            prediction_result
        )

    with lab:

        render_prediction_tab(
            available,
            selected_model,
            model_path,
            symbol,
            modified,
            snapshot
        )

    with assistant:

        render_ai_assistant(
            symbol,
            snapshot,
            latest,
            prediction_result
        )

    with wallet:

        render_wallet(
            username
        )

    with portfolio:

        render_portfolio(
            username
        )

    with watch:

        render_watchlist(
            username,
            symbols
        )

    with broker:

        render_upstox_panel()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as exc:

        st.error(
            "StockPilot encountered an unexpected application error."
        )

        st.exception(exc)