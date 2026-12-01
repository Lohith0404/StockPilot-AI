from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import sqlite3
import hashlib
import secrets

import streamlit as st
import pandas as pd
import joblib
import yfinance as yf
import plotly.graph_objects as go


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "processed" / "stock_model_ready_technical.csv"

DB = ROOT / "stockpilot.db"

STARTING_CASH = 1_000_000.0

MODELS = {
    "Random Forest 22 Features":
        ROOT / "models" / "experiments" / "random_forest_22_features.pkl",

    "Random Forest 20 Features":
        ROOT / "models" / "experiments" / "random_forest_20_features.pkl",

    "Random Forest Baseline":
        ROOT / "models" / "random_forest_direction_technical.pkl",
}


st.set_page_config(
    page_title="StockPilot AI",
    page_icon="📈",
    layout="wide"
)


# ============================================================
# 2. APPLICATION DESIGN
# ============================================================

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #e5e7eb;
}

.stApp p,
.stApp label,
.stApp li {
    color: #e5e7eb;
}

h1, h2, h3, h4 {
    color: white !important;
}

[data-testid="stSidebar"] {
    background: #142238;
}

[data-testid="stMetric"] {
    background: #172b45;
    padding: 16px;
    border: 1px solid #34506f;
    border-radius: 12px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: white !important;
}

.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background: white !important;
    color: #111827 !important;
}

.stButton button {
    background: #2563eb;
    color: white !important;
    border: 0;
    border-radius: 8px;
    font-weight: 600;
}

.stButton button:hover {
    background: #1d4ed8;
}

.stTabs [data-baseweb="tab"] {
    color: #e2e8f0 !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DATABASE CONNECTION
# ============================================================

@contextmanager
def db():

    con = sqlite3.connect(
        DB,
        timeout=30,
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


def table_exists(con, table):

    result = con.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type='table' AND name=?
    """, (table,)).fetchone()

    return result is not None


def table_columns(con, table):

    return con.execute(
        f'PRAGMA table_info("{table}")'
    ).fetchall()


def needs_migration(info, required):

    columns = {
        row["name"] for row in info
    }

    if not required.issubset(columns):
        return True

    # Detect additional mandatory columns that prevent inserts.
    for row in info:

        if (
            row["name"] not in required
            and row["notnull"]
            and row["dflt_value"] is None
            and not row["pk"]
        ):
            return True

    return False


def backup_name(con, table):

    base = (
        table + "_legacy_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    name = base
    counter = 1

    while table_exists(con, name):

        name = base + "_" + str(counter)

        counter += 1

    return name


def old_value(row, names, default=None):

    for name in names:

        if name in row.keys():

            value = row[name]

            if value is not None:
                return value

    return default


# ============================================================
# 4. DATABASE TABLE CREATION
# ============================================================

def create_transactions_table(con):

    con.execute("""
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            kind TEXT NOT NULL,
            symbol TEXT,
            quantity INTEGER,
            price REAL,
            amount REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT ''
        )
    """)


def create_holdings_table(con):

    con.execute("""
        CREATE TABLE holdings (
            username TEXT NOT NULL,
            symbol TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            avg_price REAL NOT NULL,
            PRIMARY KEY(username, symbol)
        )
    """)


def create_watchlist_table(con):

    con.execute("""
        CREATE TABLE watchlist (
            username TEXT NOT NULL,
            symbol TEXT NOT NULL,
            PRIMARY KEY(username, symbol)
        )
    """)


# ============================================================
# 5. TRANSACTIONS DATABASE MIGRATION
# ============================================================

def migrate_transactions(con):

    required = {
        "id",
        "username",
        "kind",
        "symbol",
        "quantity",
        "price",
        "amount",
        "created_at"
    }

    if not table_exists(con, "transactions"):

        create_transactions_table(con)

        return

    info = table_columns(con, "transactions")

    if not needs_migration(info, required):

        return

    backup = backup_name(con, "transactions")

    con.execute(
        f'ALTER TABLE transactions RENAME TO "{backup}"'
    )

    old_rows = con.execute(
        f'SELECT * FROM "{backup}"'
    ).fetchall()

    create_transactions_table(con)

    for row in old_rows:

        username = old_value(
            row,
            ["username", "user_name", "user"],
            "unknown"
        )

        kind = old_value(
            row,
            [
                "kind",
                "transaction_type",
                "type",
                "action",
                "side"
            ],
            "LEGACY"
        )

        symbol = old_value(
            row,
            ["symbol", "stock_symbol", "ticker"]
        )

        quantity = old_value(
            row,
            ["quantity", "qty", "shares"]
        )

        price = old_value(
            row,
            ["price", "trade_price"]
        )

        amount = old_value(
            row,
            ["amount", "total_amount", "total", "value"]
        )

        if amount is None:

            try:
                amount = float(quantity) * float(price)
            except (TypeError, ValueError):
                amount = 0

        try:
            amount = float(amount)
        except (TypeError, ValueError):
            amount = 0

        created_at = old_value(
            row,
            [
                "created_at",
                "timestamp",
                "transaction_date",
                "date"
            ],
            ""
        )

        tx_id = old_value(
            row,
            ["id", "transaction_id"]
        )

        values = (
            str(username),
            str(kind),
            symbol,
            quantity,
            price,
            amount,
            str(created_at)
        )

        if tx_id is not None:

            try:

                con.execute("""
                    INSERT INTO transactions (
                        id,
                        username,
                        kind,
                        symbol,
                        quantity,
                        price,
                        amount,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (tx_id,) + values)

                continue

            except sqlite3.IntegrityError:
                pass

        con.execute("""
            INSERT INTO transactions (
                username,
                kind,
                symbol,
                quantity,
                price,
                amount,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, values)

    print(
        "Transactions migration completed. Backup:",
        backup
    )


# ============================================================
# 6. HOLDINGS DATABASE MIGRATION
# ============================================================

def migrate_holdings(con):

    required = {
        "username",
        "symbol",
        "quantity",
        "avg_price"
    }

    if not table_exists(con, "holdings"):

        create_holdings_table(con)

        return

    info = table_columns(con, "holdings")

    if not needs_migration(info, required):

        return

    backup = backup_name(con, "holdings")

    con.execute(
        f'ALTER TABLE holdings RENAME TO "{backup}"'
    )

    old_rows = con.execute(
        f'SELECT * FROM "{backup}"'
    ).fetchall()

    create_holdings_table(con)

    for row in old_rows:

        username = old_value(
            row,
            ["username", "user_name", "user"]
        )

        symbol = old_value(
            row,
            ["symbol", "stock_symbol", "ticker", "stock"]
        )

        quantity = old_value(
            row,
            ["quantity", "qty", "shares", "units"]
        )

        avg_price = old_value(
            row,
            [
                "avg_price",
                "average_price",
                "avg_buy_price",
                "purchase_price",
                "buy_price",
                "price"
            ]
        )

        if not username or not symbol or quantity is None:
            continue

        try:

            quantity = int(quantity)

            if avg_price is None:

                cost = old_value(
                    row,
                    ["cost_basis", "total_cost", "invested_amount"]
                )

                if cost is None or quantity <= 0:
                    continue

                avg_price = float(cost) / quantity

            else:

                avg_price = float(avg_price)

        except (TypeError, ValueError, ZeroDivisionError):

            continue

        if quantity <= 0 or avg_price < 0:
            continue

        symbol = str(symbol).strip().upper()

        username = str(username)

        existing = con.execute("""
            SELECT quantity, avg_price
            FROM holdings
            WHERE username=? AND symbol=?
        """, (username, symbol)).fetchone()

        if existing:

            old_qty = int(existing["quantity"])

            total_qty = old_qty + quantity

            weighted_price = (
                old_qty * float(existing["avg_price"])
                + quantity * avg_price
            ) / total_qty

            con.execute("""
                UPDATE holdings
                SET quantity=?, avg_price=?
                WHERE username=? AND symbol=?
            """, (
                total_qty,
                weighted_price,
                username,
                symbol
            ))

        else:

            con.execute("""
                INSERT INTO holdings (
                    username,
                    symbol,
                    quantity,
                    avg_price
                )
                VALUES (?, ?, ?, ?)
            """, (
                username,
                symbol,
                quantity,
                avg_price
            ))

    print(
        "Holdings migration completed. Backup:",
        backup
    )


# ============================================================
# 7. WATCHLIST DATABASE MIGRATION
# ============================================================

def migrate_watchlist(con):

    required = {
        "username",
        "symbol"
    }

    if not table_exists(con, "watchlist"):

        create_watchlist_table(con)

        return

    info = table_columns(con, "watchlist")

    if not needs_migration(info, required):

        return

    backup = backup_name(con, "watchlist")

    con.execute(
        f'ALTER TABLE watchlist RENAME TO "{backup}"'
    )

    old_rows = con.execute(
        f'SELECT * FROM "{backup}"'
    ).fetchall()

    create_watchlist_table(con)

    for row in old_rows:

        username = old_value(
            row,
            ["username", "user_name", "user"]
        )

        symbol = old_value(
            row,
            ["symbol", "stock_symbol", "ticker", "stock"]
        )

        if username and symbol:

            con.execute("""
                INSERT OR IGNORE INTO watchlist (
                    username,
                    symbol
                )
                VALUES (?, ?)
            """, (
                str(username),
                str(symbol).strip().upper()
            ))

    print(
        "Watchlist migration completed. Backup:",
        backup
    )


# ============================================================
# 8. INITIALIZE AND MIGRATE DATABASE
# ============================================================

def init_db():

    with db() as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                cash REAL NOT NULL DEFAULT 1000000
            )
        """)

        migrate_transactions(con)

        migrate_holdings(con)

        migrate_watchlist(con)

    print("StockPilot database initialization completed.")


# ============================================================
# 9. PASSWORD FUNCTIONS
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

    hashed = password_hash(password, salt)

    with db() as con:

        con.execute("""
            INSERT INTO users (
                username,
                salt,
                password_hash,
                cash
            )
            VALUES (?, ?, ?, ?)
        """, (
            username,
            salt,
            hashed,
            STARTING_CASH
        ))


def login_user(username, password):

    with db() as con:

        row = con.execute("""
            SELECT salt, password_hash
            FROM users
            WHERE username=?
        """, (username,)).fetchone()

    if not row:
        return False

    entered_hash = password_hash(
        password,
        row["salt"]
    )

    return secrets.compare_digest(
        row["password_hash"],
        entered_hash
    )


# ============================================================
# 10. WALLET FUNCTIONS
# ============================================================

def user_cash(username):

    with db() as con:

        row = con.execute("""
            SELECT cash
            FROM users
            WHERE username=?
        """, (username,)).fetchone()

    return float(row["cash"]) if row else 0.0


def wallet_change(username, amount, kind):

    if amount <= 0:

        return False, "Enter an amount greater than zero."

    if kind not in ("DEPOSIT", "WITHDRAW"):

        return False, "Invalid transaction type."

    with db() as con:

        row = con.execute("""
            SELECT cash
            FROM users
            WHERE username=?
        """, (username,)).fetchone()

        if not row:

            return False, "User not found."

        cash = float(row["cash"])

        if kind == "WITHDRAW" and amount > cash:

            return False, "Insufficient virtual balance."

        new_cash = (
            cash + amount
            if kind == "DEPOSIT"
            else cash - amount
        )

        con.execute("""
            UPDATE users
            SET cash=?
            WHERE username=?
        """, (new_cash, username))

        con.execute("""
            INSERT INTO transactions (
                username,
                kind,
                amount,
                created_at
            )
            VALUES (?, ?, ?, ?)
        """, (
            username,
            kind,
            amount,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    return True, (
        f"{kind.title()} successful. "
        f"New balance: ₹{new_cash:,.2f}"
    )


# ============================================================
# 11. PAPER TRADING
# ============================================================

def trade(username, symbol, qty, price, side):

    side = str(side).upper()

    if side not in ("BUY", "SELL"):

        return False, "Invalid order type."

    if qty < 1 or price <= 0:

        return False, "Invalid quantity or price."

    amount = qty * price

    with db() as con:

        user = con.execute("""
            SELECT cash
            FROM users
            WHERE username=?
        """, (username,)).fetchone()

        if user is None:

            return False, "User not found."

        holding = con.execute("""
            SELECT quantity, avg_price
            FROM holdings
            WHERE username=? AND symbol=?
        """, (username, symbol)).fetchone()

        cash = float(user["cash"])

        owned = (
            int(holding["quantity"])
            if holding else 0
        )

        if side == "BUY":

            if amount > cash:

                return False, "Insufficient virtual cash."

            new_qty = owned + qty

            old_value = (
                owned * float(holding["avg_price"])
                if holding else 0
            )

            avg = (old_value + amount) / new_qty

            con.execute("""
                UPDATE users
                SET cash=?
                WHERE username=?
            """, (cash - amount, username))

            con.execute("""
                INSERT INTO holdings (
                    username,
                    symbol,
                    quantity,
                    avg_price
                )
                VALUES (?, ?, ?, ?)

                ON CONFLICT(username, symbol)
                DO UPDATE SET
                    quantity=excluded.quantity,
                    avg_price=excluded.avg_price
            """, (
                username,
                symbol,
                new_qty,
                avg
            ))

        else:

            if qty > owned:

                return False, (
                    f"You own only {owned} shares of {symbol}."
                )

            new_qty = owned - qty

            con.execute("""
                UPDATE users
                SET cash=?
                WHERE username=?
            """, (cash + amount, username))

            if new_qty == 0:

                con.execute("""
                    DELETE FROM holdings
                    WHERE username=? AND symbol=?
                """, (username, symbol))

            else:

                con.execute("""
                    UPDATE holdings
                    SET quantity=?
                    WHERE username=? AND symbol=?
                """, (
                    new_qty,
                    username,
                    symbol
                ))

        con.execute("""
            INSERT INTO transactions (
                username,
                kind,
                symbol,
                quantity,
                price,
                amount,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            username,
            side,
            symbol,
            qty,
            price,
            amount,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    return True, (
        f"{side.title()} order simulated: "
        f"{qty} {symbol} at ₹{price:,.2f}."
    )


# ============================================================
# 12. INITIALIZE DATABASE BEFORE STREAMLIT MAIN
# ============================================================

init_db()


# ============================================================
# 13. DATASET FUNCTIONS
# ============================================================

@st.cache_data(show_spinner="Loading stock symbols...")
def get_symbols(path, modified):

    symbols = set()

    for chunk in pd.read_csv(
        path,
        usecols=["Symbol"],
        chunksize=300000
    ):

        symbols.update(
            chunk["Symbol"].dropna().astype(str).unique()
        )

    return sorted(symbols)


@st.cache_data(show_spinner="Loading historical stock data...")
def get_stock(path, modified, symbol, columns):

    wanted = set(columns) | {"Symbol", "Date"}

    parts = []

    for chunk in pd.read_csv(
        path,
        usecols=lambda c: c in wanted,
        chunksize=250000,
        low_memory=False
    ):

        selected = chunk[
            chunk["Symbol"].astype(str) == symbol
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
        df["Date"],
        errors="coerce"
    )

    return (
        df.dropna(subset=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )


# ============================================================
# 14. MODEL FUNCTIONS
# ============================================================

@st.cache_resource
def get_model(path, modified):

    return joblib.load(path)


def label_prediction(value, labels):

    try:
        value = value.item()
    except (AttributeError, ValueError):
        pass

    if isinstance(labels, dict):

        reverse = {
            v: k for k, v in labels.items()
        }

        return str(reverse.get(value, value))

    if isinstance(labels, (list, tuple)):

        try:
            return str(labels[int(value)])
        except (ValueError, TypeError, IndexError):
            pass

    return str(value)


# ============================================================
# 15. LIVE MARKET QUOTE
# ============================================================

@st.cache_data(ttl=60)
def live_quote(ticker):

    try:

        history = yf.Ticker(ticker).history(
            period="1d",
            interval="1m"
        )

        if history.empty:

            history = yf.Ticker(ticker).history(
                period="5d",
                interval="15m"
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
# 16. LOGIN AND REGISTRATION SCREEN
# ============================================================

def auth_screen():

    st.title("📈 StockPilot AI")

    st.subheader(
        "Welcome to your stock analysis workspace"
    )

    login_tab, register_tab = st.tabs([
        "Login",
        "Create account"
    ])

    with login_tab:

        with st.form("login_form"):

            username = st.text_input(
                "Username",
                key="login_user"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_pass"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if submitted:

            if login_user(username.strip(), password):

                st.session_state.user = username.strip()

                st.rerun()

            else:

                st.error("Invalid username or password.")

    with register_tab:

        with st.form("register_form"):

            new_user = st.text_input(
                "Choose username",
                key="reg_user"
            )

            new_pass = st.text_input(
                "Choose password",
                type="password",
                key="reg_pass"
            )

            confirm = st.text_input(
                "Confirm password",
                type="password",
                key="reg_confirm"
            )

            create = st.form_submit_button(
                "Create account",
                use_container_width=True
            )

        if create:

            if len(new_user.strip()) < 3:

                st.error(
                    "Username must contain at least 3 characters."
                )

            elif len(new_pass) < 8:

                st.error(
                    "Use a password with at least 8 characters."
                )

            elif new_pass != confirm:

                st.error("Passwords do not match.")

            else:

                try:

                    register_user(
                        new_user.strip(),
                        new_pass
                    )

                    st.success(
                        "Account created. Please log in."
                    )

                except sqlite3.IntegrityError:

                    st.error("That username already exists.")

    st.info(
        "New accounts start with ₹10,00,000 "
        "in simulated virtual cash."
    )


# ============================================================
# 17. MAIN APPLICATION
# ============================================================

def main():

    # ----------------------------------------
    # Authentication
    # ----------------------------------------

    if "user" not in st.session_state:

        auth_screen()

        return

    username = st.session_state.user

    # ----------------------------------------
    # Sidebar
    # ----------------------------------------

    with st.sidebar:

        st.title("🚀 STOCKPILOT AI")

        st.write(
            f"Logged in as **{username}**"
        )

        if st.button(
            "Log out",
            use_container_width=True
        ):

            del st.session_state.user

            st.rerun()

        st.divider()

    st.title("📈 STOCKPILOT AI")

    st.caption(
        "AI-powered stock analysis | "
        "Model predictions | Virtual trading"
    )

    # ----------------------------------------
    # Dataset validation
    # ----------------------------------------

    if not DATA.exists():

        st.error(
            f"Dataset not found: {DATA}"
        )

        st.stop()

    # ----------------------------------------
    # Model validation
    # ----------------------------------------

    available = {
        name: path
        for name, path in MODELS.items()
        if path.exists()
    }

    if not available:

        st.error(
            "No trained model files found. "
            "Check your models/experiments folder."
        )

        st.stop()

    # ----------------------------------------
    # Stock selection
    # ----------------------------------------

    try:

        symbols = get_symbols(
            str(DATA),
            DATA.stat().st_mtime
        )

    except Exception as e:

        st.error(f"Unable to load stock symbols: {e}")

        st.stop()

    if not symbols:

        st.error("No symbols found in dataset.")

        st.stop()

    with st.sidebar:

        symbol = st.selectbox(
            "Choose NSE stock",
            symbols
        )

        model_name = st.selectbox(
            "Prediction model",
            list(available.keys())
        )

        st.caption(
            "Yahoo Finance market quotes may be delayed."
        )

        st.caption(
            "Wallet and trading are simulated only."
        )

    # ----------------------------------------
    # Live quote
    # ----------------------------------------

    quote = live_quote(symbol + ".NS")

    ticker_price = (
        quote["price"] if quote else None
    )

    # ----------------------------------------
    # Historical data
    # ----------------------------------------

    basic = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return",
        "MA_5",
        "MA_10",
        "RSI_14",
        "Volatility_5",
        "BB_WIDTH_PCT",
        "ATR_14_PCT",
        "MOMENTUM_5",
        "VOLUME_RATIO_20"
    ]

    try:

        stock = get_stock(
            str(DATA),
            DATA.stat().st_mtime,
            symbol,
            basic
        )

    except Exception as e:

        st.error(f"Unable to load historical data: {e}")

        st.stop()

    if stock.empty:

        st.error(
            "No historical records found for selected stock."
        )

        st.stop()

    required_price_columns = {
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    }

    missing_price_columns = (
        required_price_columns - set(stock.columns)
    )

    if missing_price_columns:

        st.error(
            "Dataset is missing chart columns: "
            + ", ".join(sorted(missing_price_columns))
        )

        st.stop()

    latest = stock.iloc[-1]

    ref_price = float(
        ticker_price
        if ticker_price is not None
        else latest["Close"]
    )

    # ========================================================
    # 18. MODEL LOADING
    # ========================================================

    try:

        package = get_model(
            str(available[model_name]),
            available[model_name].stat().st_mtime
        )

    except Exception as e:

        st.error(f"Unable to load model: {e}")

        st.stop()

    if not isinstance(package, dict) or "model" not in package:

        st.error(
            "Selected model is not in the expected packaged format."
        )

        st.stop()

    model = package["model"]

    features = package.get("features", [])

    labels = package.get(
        "labels",
        ["DOWN", "FLAT", "UP"]
    )

    if not features:

        st.error("Model feature list is missing.")

        st.stop()

    # ----------------------------------------
    # Load model features
    # ----------------------------------------

    try:

        full = get_stock(
            str(DATA),
            DATA.stat().st_mtime,
            symbol,
            list(features)
        )

    except Exception as e:

        st.error(f"Unable to load model features: {e}")

        st.stop()

    # ========================================================
    # 19. PREDICTION
    # ========================================================

    prediction_label = None

    probabilities = []

    prediction_error = None

    missing = [
        f for f in features
        if f not in full.columns
    ] if not full.empty else list(features)

    if full.empty:

        prediction_error = (
            "Could not load the latest stock row."
        )

    elif missing:

        prediction_error = (
            "Missing model features in dataset: "
            + ", ".join(missing)
        )

    else:

        X = full.iloc[[-1]][features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        if X.isna().any().any():

            prediction_error = (
                "Latest record contains missing feature values; "
                "prediction skipped."
            )

        else:

            try:

                prediction_label = label_prediction(
                    model.predict(X)[0],
                    labels
                )

                if hasattr(model, "predict_proba"):

                    model_probabilities = model.predict_proba(X)[0]

                    model_classes = getattr(
                        model,
                        "classes_",
                        range(len(model_probabilities))
                    )

                    for cls, prob in zip(
                        model_classes,
                        model_probabilities
                    ):

                        probabilities.append({
                            "Class": label_prediction(cls, labels),
                            "Probability": float(prob)
                        })

            except Exception as e:

                prediction_error = (
                    f"Model prediction failed: {e}"
                )

    # ========================================================
    # 20. STOCK OVERVIEW
    # ========================================================

    st.markdown(
        f"### {symbol} overview"
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Reference price",
        f"₹{ref_price:,.2f}"
    )

    m2.metric(
        "Quote status",
        "Yahoo quote" if quote else "Historical close"
    )

    m3.metric(
        "Historical rows",
        f"{len(stock):,}"
    )

    m4.metric(
        "Latest dataset date",
        latest["Date"].strftime("%d %b %Y")
    )

    # ========================================================
    # 21. APPLICATION TABS
    # ========================================================

    dash, lab, assistant, wallet, portfolio, watch = st.tabs([
        "📊 Dashboard",
        "🧠 AI Prediction",
        "💬 AI Assistant",
        "💰 Wallet",
        "💼 Portfolio",
        "⭐ Watchlist"
    ])

    # ========================================================
    # 22. DASHBOARD
    # ========================================================

    with dash:

        chart = stock.tail(250)

        fig = go.Figure(
            go.Candlestick(
                x=chart["Date"],
                open=chart["Open"],
                high=chart["High"],
                low=chart["Low"],
                close=chart["Close"],
                name=symbol
            )
        )

        fig.update_layout(
            template="plotly_dark",
            height=470,
            xaxis_rangeslider_visible=False,
            paper_bgcolor="#0b1220",
            plot_bgcolor="#111c30",
            font_color="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Technical indicators")

        cols = st.columns(4)

        indicator_keys = [
            "RSI_14",
            "MA_5",
            "MA_10",
            "Volatility_5",
            "BB_WIDTH_PCT",
            "ATR_14_PCT",
            "MOMENTUM_5",
            "VOLUME_RATIO_20"
        ]

        for i, key in enumerate(indicator_keys):

            if (
                key in stock.columns
                and pd.notna(latest.get(key))
            ):

                cols[i % 4].metric(
                    key,
                    f"{latest[key]:.3f}"
                )

        st.subheader("Recent records")

        display_columns = [
            c for c in [
                "Date",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume"
            ]
            if c in stock.columns
        ]

        st.dataframe(
            stock[display_columns]
            .tail(20)
            .sort_values("Date", ascending=False),
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # 23. AI PREDICTION
    # ========================================================

    with lab:

        st.subheader("Model prediction")

        st.write(
            f"Stock: **{symbol}** | Model: **{model_name}**"
        )

        if prediction_error:

            st.error(prediction_error)

        elif prediction_label:

            st.metric(
                "Model signal",
                prediction_label
            )

            st.caption(
                "Based on the latest historical dataset row, "
                "not the live quote."
            )

            if probabilities:

                pdf = pd.DataFrame(probabilities)

                st.bar_chart(
                    pdf.set_index("Class")
                )

                st.dataframe(
                    pdf,
                    use_container_width=True,
                    hide_index=True
                )

            st.write(
                f"Model input features: {len(features)}"
            )

        st.warning(
            "Experimental model output only. "
            "Prior project evaluation did not beat the majority-class "
            "baseline. Not financial advice."
        )

    # ========================================================
    # 24. AI ASSISTANT
    # ========================================================

    with assistant:

        st.subheader("StockPilot Assistant")

        st.caption(
            "Local rule-based assistant using your dataset and saved model."
        )

        question = st.text_input(
            "Ask about this stock",
            placeholder="Example: Explain the prediction or tell me the RSI"
        )

        if st.button(
            "Ask StockPilot",
            key="ask_assistant"
        ):

            q = question.lower().strip()

            if not q:

                st.warning("Enter a question first.")

            elif any(
                word in q
                for word in [
                    "prediction",
                    "signal",
                    "forecast",
                    "model output"
                ]
            ):

                if prediction_label:

                    st.success(
                        f"{symbol}: {prediction_label}"
                    )

                    if probabilities:

                        best = max(
                            probabilities,
                            key=lambda x: x["Probability"]
                        )

                        st.write(
                            f"Highest class probability: "
                            f"{best['Class']} "
                            f"({best['Probability']:.1%})."
                        )

                else:

                    st.error(
                        prediction_error or "Prediction unavailable."
                    )

            elif "rsi" in q:

                val = latest.get("RSI_14")

                if pd.notna(val):

                    st.write(
                        f"Latest historical RSI: {val:.2f}"
                    )

                    st.write(
                        "Above 70: traditionally high; "
                        "below 30: traditionally low. "
                        "RSI alone is not a buy/sell decision."
                    )

                else:

                    st.write("RSI unavailable.")

            elif any(
                word in q
                for word in ["price", "close", "quote"]
            ):

                st.write(
                    f"Latest available reference price for "
                    f"{symbol}: ₹{ref_price:,.2f}."
                )

            elif any(
                word in q
                for word in ["trend", "moving average", "ma_"]
            ):

                st.write(
                    f"MA_5: {latest.get('MA_5', float('nan')):.2f} | "
                    f"MA_10: {latest.get('MA_10', float('nan')):.2f}"
                )

                st.write(
                    "Moving averages summarize recent historical closes; "
                    "they do not guarantee future direction."
                )

            elif "volume" in q:

                st.write(
                    f"Latest dataset volume: "
                    f"{latest.get('Volume', 0):,.0f}"
                )

            elif "feature" in q:

                st.write(
                    "Model features: " + ", ".join(features)
                )

            else:

                st.write(
                    "I can explain model signals, probabilities, RSI, "
                    "moving averages, reference price, volume "
                    "and model features."
                )

    # ========================================================
    # 25. VIRTUAL WALLET
    # ========================================================

    with wallet:

        st.subheader("Virtual wallet")

        st.caption(
            "Demo funds only. These actions do not move real money "
            "or connect to a bank."
        )

        st.metric(
            "Available virtual cash",
            f"₹{user_cash(username):,.2f}"
        )

        dep, wd = st.columns(2)

        with dep:

            st.markdown("#### Deposit virtual funds")

            deposit = st.number_input(
                "Deposit amount (₹)",
                min_value=1.0,
                value=10000.0,
                step=1000.0,
                key="deposit_amount"
            )

            if st.button(
                "Add virtual funds",
                use_container_width=True
            ):

                ok, msg = wallet_change(
                    username,
                    float(deposit),
                    "DEPOSIT"
                )

                if ok:

                    st.success(msg)

                    st.rerun()

                else:

                    st.error(msg)

        with wd:

            st.markdown("#### Withdraw virtual funds")

            withdraw = st.number_input(
                "Withdrawal amount (₹)",
                min_value=1.0,
                value=1000.0,
                step=1000.0,
                key="withdraw_amount"
            )

            if st.button(
                "Withdraw virtual funds",
                use_container_width=True
            ):

                ok, msg = wallet_change(
                    username,
                    float(withdraw),
                    "WITHDRAW"
                )

                if ok:

                    st.success(msg)

                    st.rerun()

                else:

                    st.error(msg)

        with db() as con:

            tx = pd.read_sql_query(
                """
                SELECT kind, amount, created_at
                FROM transactions
                WHERE username=?
                AND kind IN ('DEPOSIT', 'WITHDRAW')
                ORDER BY id DESC
                LIMIT 30
                """,
                con,
                params=(username,)
            )

        st.subheader("Wallet history")

        st.dataframe(
            tx,
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # 26. PORTFOLIO
    # ========================================================

    with portfolio:

        st.subheader("Paper trading")

        st.write(
            "Selected stock:",
            symbol
        )

        st.metric(
            "Current reference price",
            f"₹{ref_price:,.2f}"
        )

        qty = st.number_input(
            "Share quantity",
            min_value=1,
            value=1,
            step=1,
            key="trade_qty"
        )

        bcol, scol = st.columns(2)

        with bcol:

            if st.button(
                "BUY",
                use_container_width=True
            ):

                ok, msg = trade(
                    username,
                    symbol,
                    int(qty),
                    ref_price,
                    "BUY"
                )

                if ok:

                    st.success(msg)

                    st.rerun()

                else:

                    st.error(msg)

        with scol:

            if st.button(
                "SELL",
                use_container_width=True
            ):

                ok, msg = trade(
                    username,
                    symbol,
                    int(qty),
                    ref_price,
                    "SELL"
                )

                if ok:

                    st.success(msg)

                    st.rerun()

                else:

                    st.error(msg)

        # ----------------------------------------
        # Read holdings
        # ----------------------------------------

        with db() as con:

            holds = pd.read_sql_query(
                """
                SELECT symbol, quantity, avg_price
                FROM holdings
                WHERE username=?
                ORDER BY symbol
                """,
                con,
                params=(username,)
            )

            tx = pd.read_sql_query(
                """
                SELECT kind, symbol, quantity, price,
                       amount, created_at
                FROM transactions
                WHERE username=?
                ORDER BY id DESC
                LIMIT 50
                """,
                con,
                params=(username,)
            )

        if not holds.empty:

            reference_prices = []

            for stock_symbol in holds["symbol"]:

                q = live_quote(stock_symbol + ".NS")

                reference_prices.append(
                    q["price"] if q else None
                )

            holds["Reference price"] = reference_prices

            holds["Reference price"] = (
                holds["Reference price"].fillna(holds["avg_price"])
            )

            holds["Market value"] = (
                holds["quantity"] * holds["Reference price"]
            )

            holds["Unrealized P/L"] = (
                holds["quantity"]
                * (
                    holds["Reference price"]
                    - holds["avg_price"]
                )
            )

            st.subheader("Holdings")

            st.dataframe(
                holds,
                use_container_width=True,
                hide_index=True
            )

            total_pl = holds["Unrealized P/L"].sum()

            st.metric(
                "Portfolio unrealized P/L",
                f"₹{total_pl:,.2f}"
            )

        else:

            st.info(
                "No holdings yet. Buy a stock to start your demo portfolio."
            )

        st.subheader("Transaction history")

        st.dataframe(
            tx,
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # 27. WATCHLIST
    # ========================================================

    with watch:

        st.subheader("My watchlist")

        with db() as con:

            wl = pd.read_sql_query(
                """
                SELECT symbol
                FROM watchlist
                WHERE username=?
                ORDER BY symbol
                """,
                con,
                params=(username,)
            )

        add_symbol = st.selectbox(
            "Add a stock",
            symbols,
            key="watch_add_symbol"
        )

        if st.button("Add to watchlist"):

            with db() as con:

                con.execute("""
                    INSERT OR IGNORE INTO watchlist (
                        username,
                        symbol
                    )
                    VALUES (?, ?)
                """, (
                    username,
                    add_symbol
                ))

            st.success(
                f"{add_symbol} added."
            )

            st.rerun()

        if not wl.empty:

            rows = []

            for stock_symbol in wl["symbol"]:

                q = live_quote(stock_symbol + ".NS")

                rows.append({
                    "Symbol": stock_symbol,
                    "Latest available price": (
                        q["price"] if q else "Unavailable"
                    )
                })

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True
            )

            remove = st.selectbox(
                "Remove a stock",
                wl["symbol"].tolist(),
                key="watch_remove_symbol"
            )

            if st.button("Remove from watchlist"):

                with db() as con:

                    con.execute("""
                        DELETE FROM watchlist
                        WHERE username=? AND symbol=?
                    """, (
                        username,
                        remove
                    ))

                st.rerun()

        else:

            st.info("Your watchlist is empty.")

    # ========================================================
    # 28. FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "STOCKPILOT AI | Experimental ML predictions | "
        "Virtual trading only | Educational use"
    )


# ============================================================
# 29. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as exc:

        st.error(
            "StockPilot could not complete startup. "
            "See the error details below."
        )

        st.exception(exc)