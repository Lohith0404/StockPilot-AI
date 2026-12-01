from pathlib import Path
from datetime import datetime
import sqlite3, hashlib, secrets
import streamlit as st
import pandas as pd
import joblib
import yfinance as yf
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed' / 'stock_model_ready_technical.csv'
DB = ROOT / 'stockpilot.db'
STARTING_CASH = 1_000_000.0
MODELS = {
    'Random Forest 22 Features': ROOT / 'models' / 'experiments' / 'random_forest_22_features.pkl',
    'Random Forest 20 Features': ROOT / 'models' / 'experiments' / 'random_forest_20_features.pkl',
    'Random Forest Baseline': ROOT / 'models' / 'random_forest_direction_technical.pkl',
}

st.set_page_config(page_title='StockPilot AI', page_icon='📈', layout='wide')
st.markdown('''<style>
.stApp{background:#0b1220;color:#e5e7eb}.stApp p,.stApp label,.stApp li,.stApp [data-testid="stMarkdownContainer"]{color:#e5e7eb}
h1,h2,h3,h4{color:#fff!important}[data-testid="stSidebar"]{background:#142238}
[data-testid="stMetric"]{background:#172b45;padding:16px;border:1px solid #34506f;border-radius:12px}
[data-testid="stMetricLabel"],[data-testid="stMetricValue"]{color:#fff!important}
.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input{background:#fff!important;color:#111827!important;-webkit-text-fill-color:#111827!important;caret-color:#111827!important;border:1px solid #94a3b8!important}
.stTextInput input::placeholder,.stTextArea textarea::placeholder{color:#64748b!important;-webkit-text-fill-color:#64748b!important;opacity:1!important}
div[data-baseweb="select"]>div{background:#fff!important;color:#111827!important}div[data-baseweb="select"] input,div[data-baseweb="select"] span{color:#111827!important;-webkit-text-fill-color:#111827!important}
.stButton button{background:#2563eb;color:white!important;border:0;border-radius:8px;font-weight:600}.stButton button:hover{background:#1d4ed8}
.stTabs [data-baseweb="tab"]{color:#e2e8f0!important}.stAlert p{color:#111827!important}
</style>''', unsafe_allow_html=True)

# ---------- database ----------
def db():
    con = sqlite3.connect(DB, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.executescript('''
        CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY,salt TEXT NOT NULL,password_hash TEXT NOT NULL,cash REAL NOT NULL DEFAULT 1000000);
        CREATE TABLE IF NOT EXISTS transactions(id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT NOT NULL,kind TEXT NOT NULL,symbol TEXT,quantity INTEGER,price REAL,amount REAL NOT NULL,created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS holdings(username TEXT NOT NULL,symbol TEXT NOT NULL,quantity INTEGER NOT NULL,avg_price REAL NOT NULL,PRIMARY KEY(username,symbol));
        CREATE TABLE IF NOT EXISTS watchlist(username TEXT NOT NULL,symbol TEXT NOT NULL,PRIMARY KEY(username,symbol));
        ''')

def password_hash(password, salt):
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 200000).hex()

def register_user(username, password):
    salt = secrets.token_hex(16)
    with db() as con:
        con.execute('INSERT INTO users(username,salt,password_hash,cash) VALUES(?,?,?,?)',
                    (username, salt, password_hash(password, salt), STARTING_CASH))

def login_user(username, password):
    with db() as con:
        row = con.execute('SELECT salt,password_hash FROM users WHERE username=?', (username,)).fetchone()
    return bool(row and secrets.compare_digest(row['password_hash'], password_hash(password, row['salt'])))

def user_cash(username):
    with db() as con:
        row = con.execute('SELECT cash FROM users WHERE username=?', (username,)).fetchone()
    return float(row['cash']) if row else 0.0

def record_tx(username, kind, amount, symbol=None, quantity=None, price=None):
    with db() as con:
        con.execute('INSERT INTO transactions(username,kind,symbol,quantity,price,amount,created_at) VALUES(?,?,?,?,?,?,?)',
                    (username, kind, symbol, quantity, price, amount, datetime.now().strftime('%Y-%m-%d %H:%M:%S')))

def wallet_change(username, amount, kind):
    with db() as con:
        row = con.execute('SELECT cash FROM users WHERE username=?', (username,)).fetchone()
        if not row: return False, 'User not found.'
        cash = float(row['cash'])
        if amount <= 0: return False, 'Enter an amount greater than zero.'
        if kind == 'WITHDRAW' and amount > cash: return False, 'Insufficient virtual balance.'
        new_cash = cash + amount if kind == 'DEPOSIT' else cash - amount
        con.execute('UPDATE users SET cash=? WHERE username=?', (new_cash, username))
        con.execute('INSERT INTO transactions(username,kind,amount,created_at) VALUES(?,?,?,?)',
                    (username, kind, amount, datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    return True, f'{kind.title()} successful. New balance: ₹{new_cash:,.2f}'

def trade(username, symbol, qty, price, side):
    if qty < 1 or price <= 0: return False, 'Invalid quantity or price.'
    amount = qty * price
    with db() as con:
        user = con.execute('SELECT cash FROM users WHERE username=?', (username,)).fetchone()
        holding = con.execute('SELECT quantity,avg_price FROM holdings WHERE username=? AND symbol=?', (username,symbol)).fetchone()
        cash = float(user['cash'])
        owned = int(holding['quantity']) if holding else 0
        if side == 'BUY':
            if amount > cash: return False, 'Insufficient virtual cash.'
            new_qty = owned + qty
            avg = ((owned * float(holding['avg_price']) if holding else 0) + amount) / new_qty