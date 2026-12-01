from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import sqlite3, hashlib, secrets
import streamlit as st
import pandas as pd
import joblib
import yfinance as yf
import plotly.graph_objects as go
import os
import json

from dotenv import load_dotenv

from backend.brokers import upstox as upstox_api
from backend.services.instruments import resolve_nse_equity
from backend.services.upstox_stream import UpstoxMarketStream, extract_market_tick

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed' / 'stock_model_ready_technical.csv'
DB = ROOT / 'stockpilot.db'
load_dotenv(ROOT / '.env')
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
@contextmanager
def db():
    con = sqlite3.connect(DB, check_same_thread=False)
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
    side = str(side).upper()
    if side not in ('BUY', 'SELL'):
        return False, 'Order side must be BUY or SELL.'
    if qty < 1 or price <= 0:
        return False, 'Invalid quantity or price.'
    amount = qty * price
    with db() as con:
        user = con.execute('SELECT cash FROM users WHERE username=?', (username,)).fetchone()
        if user is None:
            return False, 'User not found.'
        holding = con.execute('SELECT quantity,avg_price FROM holdings WHERE username=? AND symbol=?', (username, symbol)).fetchone()
        cash = float(user['cash'])
        owned = int(holding['quantity']) if holding else 0
        if side == 'BUY':
            if amount > cash: return False, 'Insufficient virtual cash.'
            new_qty = owned + qty
            avg = ((owned * float(holding['avg_price']) if holding else 0) + amount) / new_qty
            con.execute('UPDATE users SET cash=? WHERE username=?', (cash-amount, username))
            con.execute('INSERT INTO holdings(username,symbol,quantity,avg_price) VALUES(?,?,?,?) ON CONFLICT(username,symbol) DO UPDATE SET quantity=excluded.quantity,avg_price=excluded.avg_price', (username,symbol,new_qty,avg))
        else:
            if qty > owned: return False, f'You own only {owned} shares of {symbol}.'
            new_qty = owned - qty
            con.execute('UPDATE users SET cash=? WHERE username=?', (cash+amount, username))
            if new_qty == 0: con.execute('DELETE FROM holdings WHERE username=? AND symbol=?', (username,symbol))
            else: con.execute('UPDATE holdings SET quantity=? WHERE username=? AND symbol=?', (new_qty,username,symbol))
        con.execute('INSERT INTO transactions(username,kind,symbol,quantity,price,amount,created_at) VALUES(?,?,?,?,?,?,?)',
                    (username,side,symbol,qty,price,amount,datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    return True, f'{side.title()} order simulated: {qty} {symbol} at ₹{price:,.2f}.'

init_db()

# ---------- data/model helpers ----------
@st.cache_data
def get_symbols(path, modified):
    symbols=set()
    for chunk in pd.read_csv(path,usecols=['Symbol'],chunksize=300000):
        symbols.update(chunk.Symbol.dropna().astype(str).unique())
    return sorted(symbols)

@st.cache_data
def get_stock(path, modified, symbol, columns):
    wanted=set(columns)|{'Symbol','Date'}; parts=[]
    for chunk in pd.read_csv(path,usecols=lambda c:c in wanted,chunksize=250000,low_memory=False):
        selected=chunk[chunk.Symbol.astype(str)==symbol]
        if not selected.empty: parts.append(selected)
    if not parts: return pd.DataFrame()
    df=pd.concat(parts,ignore_index=True); df['Date']=pd.to_datetime(df.Date,errors='coerce')
    return df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

@st.cache_resource
def get_model(path, modified): return joblib.load(path)

@st.cache_data(ttl=60)
def live_quote(ticker):
    try:
        h=yf.Ticker(ticker).history(period='1d',interval='1m')
        if h.empty: h=yf.Ticker(ticker).history(period='5d',interval='15m')
        h=h.dropna(subset=['Close'])
        if h.empty: return None
        return {'price':float(h.Close.iloc[-1]),'time':str(h.index[-1])}
    except Exception: return None

def label_prediction(value, labels):
    try: value=value.item()
    except (AttributeError,ValueError): pass
    if isinstance(labels,dict): return str({v:k for k,v in labels.items()}.get(value,value))
    if isinstance(labels,(list,tuple)):
        try: return str(labels[int(value)])
        except (ValueError,TypeError,IndexError): pass
    return str(value)

# ---------- authentication ----------
def auth_screen():
    st.title('📈 StockPilot AI')
    st.subheader('Welcome to your stock analysis workspace')
    login_tab, register_tab = st.tabs(['Login','Create account'])
    with login_tab:
        with st.form('login_form'):
            username=st.text_input('Username',key='login_user')
            password=st.text_input('Password',type='password',key='login_pass')
            submitted=st.form_submit_button('Login',use_container_width=True)
        if submitted:
            if login_user(username.strip(),password):
                st.session_state.user=username.strip(); st.rerun()
            else: st.error('Invalid username or password.')
    with register_tab:
        with st.form('register_form'):
            new_user=st.text_input('Choose username',key='reg_user')
            new_pass=st.text_input('Choose password',type='password',key='reg_pass')
            confirm=st.text_input('Confirm password',type='password',key='reg_confirm')
            create=st.form_submit_button('Create account',use_container_width=True)
        if create:
            if len(new_user.strip())<3: st.error('Username must contain at least 3 characters.')
            elif len(new_pass)<8: st.error('Use a password with at least 8 characters.')
            elif new_pass!=confirm: st.error('Passwords do not match.')
            else:
                try:
                    register_user(new_user.strip(),new_pass); st.success('Account created. Please log in.')
                except sqlite3.IntegrityError: st.error('That username already exists.')
    st.info('New accounts start with ₹10,00,000 in simulated virtual cash. No real money is deposited or withdrawn.')



def render_upstox_panel(username: str, symbol: str, trading_mode: str):
    st.subheader('Upstox broker connection')
    instrument = None
    st.caption('OAuth login is handled by Upstox. StockPilot never asks for your Upstox password, PIN or TOTP.')
    token = st.session_state.get('upstox_access_token')

    # Complete the OAuth callback only when the returned state matches this session.
    try:
        params = st.query_params
        auth_code = params.get('code')
        returned_state = params.get('state')
        if auth_code:
            expected_state = st.session_state.get('upstox_oauth_state')
            if not expected_state or not returned_state or not secrets.compare_digest(str(expected_state), str(returned_state)):
                st.error('Upstox login state did not match. Start the connection again.')
            else:
                with st.spinner('Exchanging the one-time Upstox authorization code...'):
                    result = upstox_api.exchange_code(str(auth_code))
                access_token = result.get('access_token')
                if not access_token:
                    st.error('Upstox did not return an access token.')
                else:
                    st.session_state.upstox_access_token = access_token
                    st.session_state.upstox_oauth_state = None
                    st.success('Upstox OAuth token received for this session.')
            # Remove one-time code from the visible URL after processing.
            for key in ('code', 'state'):
                if key in st.query_params:
                    del st.query_params[key]
            token = st.session_state.get('upstox_access_token')
    except Exception as exc:
        st.error(f'Upstox OAuth callback error: {exc}')

    if not token:
        st.info('Connect your Upstox account to enable live market data, account information and live orders.')
        if st.button('Prepare secure Upstox login', key='upstox_prepare_login'):
            try:
                state = upstox_api.new_oauth_state()
                st.session_state.upstox_oauth_state = state
                st.session_state.upstox_login_url = upstox_api.authorization_url(state)
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get('upstox_login_url'):
            st.link_button('Continue to Upstox login', st.session_state.upstox_login_url, use_container_width=True)
        st.caption('The redirect URI in your Upstox Developer App must exactly match UPSTOX_REDIRECT_URI in .env.')
        return

    st.success('Upstox access token is active in this browser session. It is not written to the project files.')
    c1, c2 = st.columns(2)
    with c1:
        if st.button('Check Upstox profile', key='upstox_profile'):
            try:
                profile = upstox_api.get_profile(token)
                st.session_state.upstox_profile = profile.get('data', profile)
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get('upstox_profile'):
            st.json(st.session_state.upstox_profile)
    with c2:
        if st.button('Refresh broker funds', key='upstox_funds'):
            try:
                funds = upstox_api.get_funds(token)
                st.session_state.upstox_funds = funds.get('data', funds)
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get('upstox_funds'):
            st.json(st.session_state.upstox_funds)

    st.divider()
    st.markdown('#### Genuine Upstox market stream')
    try:
        instrument = resolve_nse_equity(symbol)
        st.caption(f"Instrument: {instrument['trading_symbol']} · {instrument['instrument_key']}")
        if st.button('Start live feed for selected stock', key='upstox_start_feed'):
            old = st.session_state.get('upstox_stream')
            if old:
                try: old.stop()
                except Exception: pass
            stream = UpstoxMarketStream(token, [instrument['instrument_key']], mode='full')
            stream.start()
            st.session_state.upstox_stream = stream
            st.session_state.upstox_stream_instrument = instrument['instrument_key']
            st.success('Stream connection requested. Use Refresh feed to inspect the latest received tick.')
        if st.button('Refresh feed status', key='upstox_refresh_feed'):
            stream = st.session_state.get('upstox_stream')
            if stream:
                snapshot = stream.snapshot()
                st.write('Connected:', snapshot['connected'])
                if snapshot.get('error'): st.error(snapshot['error'])
                ticks = snapshot.get('ticks', {})
                st.json(ticks)
            else:
                st.info('No stream started in this session yet.')
    except Exception as exc:
        st.warning(f'Live stream is not ready: {exc}')

    st.divider()
    st.markdown('#### Broker holdings, positions and orders')
    a, b, c = st.columns(3)
    with a:
        if st.button('Load holdings', key='upstox_holdings'):
            try: st.session_state.upstox_holdings = upstox_api.get_holdings(token)
            except Exception as exc: st.error(str(exc))
    with b:
        if st.button('Load positions', key='upstox_positions'):
            try: st.session_state.upstox_positions = upstox_api.get_positions(token)
            except Exception as exc: st.error(str(exc))
    with c:
        if st.button('Load order book', key='upstox_orders'):
            try: st.session_state.upstox_orders = upstox_api.get_orders(token)
            except Exception as exc: st.error(str(exc))
    for label, key in [('Holdings','upstox_holdings'),('Positions','upstox_positions'),('Orders','upstox_orders')]:
        if st.session_state.get(key):
            with st.expander(label, expanded=(label == 'Orders')):
                st.json(st.session_state[key])

    st.divider()
    st.markdown('#### Live broker order ticket')
    live_enabled = (os.getenv('STOCKPILOT_LIVE_TRADING_ENABLED', 'false').lower() == 'true' and trading_mode == 'Live Broker Trading')
    if instrument is None:
        try:
            instrument = resolve_nse_equity(symbol)
        except Exception as exc:
            st.error(f'Cannot resolve this stock to an Upstox NSE instrument: {exc}')
    if trading_mode != 'Live Broker Trading':
        st.info('Select Live Broker Trading in the sidebar to open the live order ticket. Paper trading remains separate.')
    elif os.getenv('STOCKPILOT_LIVE_TRADING_ENABLED', 'false').lower() != 'true':
        st.warning('Live order placement is LOCKED. Set STOCKPILOT_LIVE_TRADING_ENABLED=true only after testing and verifying the required broker and regulatory setup.')
    with st.form('upstox_live_order_form'):
        side = st.selectbox('Transaction', ['BUY','SELL'])
        qty = st.number_input('Quantity', min_value=1, value=1, step=1)
        order_type = st.selectbox('Order type', ['MARKET','LIMIT'])
        limit_price = st.number_input('Limit price (₹; used only for LIMIT)', min_value=0.0, value=0.0, step=0.05)
        product = st.selectbox('Product', ['D','I'], format_func=lambda x: 'Delivery' if x == 'D' else 'Intraday')
        confirm = st.checkbox('I have reviewed this order and explicitly authorize submission to my Upstox account.')
        submit = st.form_submit_button('Submit REAL Upstox order', disabled=(not live_enabled or instrument is None))
    if submit:
        if not confirm:
            st.error('Order not sent: explicit confirmation is required.')
        elif order_type == 'LIMIT' and limit_price <= 0:
            st.error('Enter a valid limit price.')
        else:
            try:
                result = upstox_api.place_order(
                    token, instrument_token=instrument['instrument_key'], quantity=int(qty), side=side,
                    order_type=order_type, product=product, price=float(limit_price),
                )
                st.session_state.upstox_last_order = result
                st.warning('Broker accepted the request for processing. This does NOT mean the order is filled. Check the broker order book for final status.')
                st.json(result)
            except Exception as exc:
                st.error(f'Broker rejected or could not process the order: {exc}')

    if st.session_state.get('upstox_last_order'):
        order_data = st.session_state.upstox_last_order.get('data', {})
        order_id = order_data.get('order_id') if isinstance(order_data, dict) else None
        order_ids = order_data.get('order_ids', []) if isinstance(order_data, dict) else []
        if not order_id and order_ids:
            order_id = order_ids[0]
        if order_id and st.button('Check latest status for submitted order', key='upstox_order_status'):
            try:
                status = upstox_api.get_order_details(token, order_id)
                st.session_state.upstox_last_order_status = status
                st.json(status)
            except Exception as exc:
                st.error(f'Could not retrieve order status: {exc}')

    if st.button('Disconnect Upstox from this session', key='upstox_disconnect'):
        stream = st.session_state.get('upstox_stream')
        if stream:
            try: stream.stop()
            except Exception: pass
        for key in ('upstox_access_token','upstox_profile','upstox_funds','upstox_holdings','upstox_positions',
                    'upstox_orders','upstox_stream','upstox_last_order','upstox_last_order_status','upstox_login_url'):
            st.session_state.pop(key, None)
        st.success('Upstox session data cleared from this browser session.')
        st.rerun()

def main():
    if 'user' not in st.session_state:
        auth_screen(); return
    username=st.session_state.user
    with st.sidebar:
        st.title('🚀 STOCKPILOT AI')
        st.write(f'Logged in as **{username}**')
        if st.button('Log out',use_container_width=True):
            del st.session_state.user; st.rerun()
        st.divider()
    st.title('📈 STOCKPILOT AI')
    st.caption('AI-powered stock analysis • Model predictions • Virtual trading')
    if not DATA.exists(): st.error(f'Dataset not found: {DATA}'); st.stop()
    available={n:p for n,p in MODELS.items() if p.exists()}
    if not available: st.error('No trained model files found in the configured models folder.'); st.stop()
    symbols=get_symbols(str(DATA),DATA.stat().st_mtime)
    if not symbols: st.error('No symbols found in dataset.'); st.stop()
    with st.sidebar:
        trading_mode=st.selectbox('Trading mode', ['Paper Trading', 'Live Market Analysis', 'Live Broker Trading'], index=0, help='Paper trading is the default. Live orders require Upstox authentication and the server-side live-trading switch.')
        symbol=st.selectbox('Choose NSE stock',symbols)
        model_name=st.selectbox('Prediction model',list(available))
        st.caption('Yahoo Finance is a delayed/fallback source. Upstox is the live-feed source.')
    quote=live_quote(symbol+'.NS'); ticker_price=quote['price'] if quote else None
    live_tick = None
    upstox_token = st.session_state.get('upstox_access_token')
    active_stream = st.session_state.get('upstox_stream')
    if upstox_token and active_stream:
        try:
            selected_instrument = resolve_nse_equity(symbol)
            if st.session_state.get('upstox_stream_instrument') == selected_instrument['instrument_key']:
                stream_snapshot = active_stream.snapshot()
                stream_feed = stream_snapshot.get('ticks', {}).get(selected_instrument['instrument_key'], {}).get('data', {})
                live_tick = extract_market_tick(stream_feed)
                if live_tick.get('ltp') is not None:
                    ticker_price = live_tick['ltp']
        except Exception:
            live_tick = None
    if upstox_token and ticker_price is None:
        try:
            selected_instrument = resolve_nse_equity(symbol)
            quote_response = upstox_api.quote(upstox_token, selected_instrument['instrument_key'])
            quote_data = quote_response.get('data', {})
            if isinstance(quote_data, dict):
                quote_row = quote_data.get(selected_instrument['instrument_key'], {})
                ticker_price = quote_row.get('last_price') or quote_row.get('ltp')
        except Exception:
            pass
    basic=['Open','High','Low','Close','Volume','Daily_Return','MA_5','MA_10','RSI_14','Volatility_5','BB_WIDTH_PCT','ATR_14_PCT','MOMENTUM_5','VOLUME_RATIO_20']
    stock=get_stock(str(DATA),DATA.stat().st_mtime,symbol,basic)
    if stock.empty: st.error('No historical records found for selected stock.'); st.stop()
    latest=stock.iloc[-1]; ref_price=float(ticker_price if ticker_price is not None else latest.Close)
    if trading_mode in ('Live Broker Trading', 'Live Market Analysis') and not upstox_token:
        st.warning('Upstox is not connected. Live mode cannot use a genuine Upstox quote yet; the displayed reference may be historical or delayed.')
    if upstox_token and active_stream is None:
        st.info('Upstox is connected. Start the selected-stock market stream in the Upstox tab for continuous updates.')
    if active_stream is not None and upstox_token:
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=2000, key='stockpilot_live_tick_refresh')
        except ImportError:
            st.caption('For automatic tick refresh, install streamlit-autorefresh from requirements-upstox.txt.')
    # prediction uses exact saved package feature list; no guessed feature formulas
    package=get_model(str(available[model_name]),available[model_name].stat().st_mtime)
    model=package['model']; features=package['features']; labels=package.get('labels',['DOWN','FLAT','UP'])
    full=get_stock(str(DATA),DATA.stat().st_mtime,symbol,list(features))
    prediction_label=None; probabilities=[]; prediction_error=None
    missing=[f for f in features if f not in full.columns] if not full.empty else list(features)
    if full.empty: prediction_error='Could not load the latest stock row.'
    elif missing: prediction_error='Missing model features in dataset: '+', '.join(missing)
    else:
        X=full.iloc[[-1]][features].apply(pd.to_numeric,errors='coerce')
        if X.isna().any().any(): prediction_error='Latest record contains missing feature values; prediction skipped.'
        else:
            try:
                prediction_label=label_prediction(model.predict(X)[0],labels)
                if hasattr(model, 'predict_proba'):
                    model_probabilities = model.predict_proba(X)[0]
                    model_classes = getattr(model, 'classes_', range(len(model_probabilities)))
                    for cls, prob in zip(model_classes, model_probabilities):
                        probabilities.append({
                            'Class': label_prediction(cls, labels),
                            'Probability': float(prob)
                        })
            except Exception as e: prediction_error=f'Model prediction failed: {e}'
    st.markdown(f'### {symbol} overview')
    m1,m2,m3,m4=st.columns(4)
    m1.metric('Reference price',f'₹{ref_price:,.2f}')
    m2.metric('Quote status', 'Upstox live feed' if live_tick and live_tick.get('ltp') is not None else ('Yahoo delayed/fallback' if quote else 'Historical close'))
    m3.metric('Historical rows',f'{len(stock):,}')
    m4.metric('Latest dataset date',latest.Date.strftime('%d %b %Y'))
    dash,lab,assistant,wallet,portfolio,watch,broker=st.tabs(['📊 Dashboard','🧠 AI Prediction','💬 AI Assistant','💰 Wallet','💼 Portfolio','⭐ Watchlist','🔌 Upstox'])
    with dash:
        chart=stock.tail(250); fig=go.Figure(go.Candlestick(x=chart.Date,open=chart.Open,high=chart.High,low=chart.Low,close=chart.Close,name=symbol))
        if ticker_price is not None:
            fig.add_hline(y=ref_price, line_dash='dash', line_color='#22c55e', annotation_text=f'Latest available ₹{ref_price:,.2f}', annotation_position='top left')
        fig.update_layout(template='plotly_dark',height=470,xaxis_rangeslider_visible=False,paper_bgcolor='#0b1220',plot_bgcolor='#111c30',font_color='white')
        st.plotly_chart(fig,use_container_width=True)
        if live_tick and live_tick.get('ltp') is not None:
            st.caption(f"Upstox tick · LTP ₹{live_tick['ltp']:,.2f} · Last trade time: {live_tick.get('last_trade_time') or 'not supplied'}. Historical candles remain sourced from your existing dataset.")
            # Keep a bounded history of genuine received ticks for a visibly moving live-price chart.
            history_key = f"upstox_price_history_{symbol}"
            tick_history = st.session_state.setdefault(history_key, [])
            raw_tick_time = live_tick.get('last_trade_time')
            if isinstance(raw_tick_time, (int, float)) or (isinstance(raw_tick_time, str) and raw_tick_time.isdigit()):
                parsed_tick_time = pd.to_datetime(int(raw_tick_time), unit='ms', utc=True).tz_convert('Asia/Kolkata').tz_localize(None)
            else:
                parsed_tick_time = pd.to_datetime(raw_tick_time, errors='coerce')
            if pd.isna(parsed_tick_time):
                parsed_tick_time = pd.Timestamp.now()
            tick_time = parsed_tick_time.isoformat(timespec='seconds')
            tick_price = float(live_tick['ltp'])
            if not tick_history or tick_history[-1].get('price') != tick_price or tick_history[-1].get('time') != tick_time:
                tick_history.append({'time': tick_time, 'price': tick_price})
                del tick_history[:-300]
            if len(tick_history) >= 2:
                live_chart = pd.DataFrame(tick_history)
                live_chart['time'] = pd.to_datetime(live_chart['time'], errors='coerce')
                live_chart = live_chart.dropna(subset=['time']).set_index('time')
                st.markdown('#### Live price movement · genuine Upstox ticks')
                st.line_chart(live_chart[['price']], height=220, use_container_width=True)
            else:
                st.info('Waiting for the next genuine Upstox tick to draw the live movement chart.')
        st.subheader('Technical indicators')
        cols=st.columns(4)
        for i,key in enumerate(['RSI_14','MA_5','MA_10','Volatility_5','BB_WIDTH_PCT','ATR_14_PCT','MOMENTUM_5','VOLUME_RATIO_20']):
            if key in stock and pd.notna(latest.get(key)): cols[i%4].metric(key,f'{latest[key]:.3f}')
        st.subheader('Recent records'); st.dataframe(stock[['Date','Open','High','Low','Close','Volume']].tail(20).sort_values('Date',ascending=False),use_container_width=True,hide_index=True)
    with lab:
        st.subheader('Model prediction')
        st.write(f'Stock: **{symbol}**  |  Model: **{model_name}**')
        if prediction_error: st.error(prediction_error)
        elif prediction_label:
            st.metric('Model signal',prediction_label)
            st.caption('Based on the latest historical dataset row, not the live quote.')
            if probabilities:
                pdf=pd.DataFrame(probabilities); st.bar_chart(pdf.set_index('Class')); st.dataframe(pdf,use_container_width=True,hide_index=True)
            st.write(f'Model input features: {len(features)}')
        st.warning('Experimental model output only. Prior project evaluation did not beat the majority-class baseline. Not financial advice.')
    with assistant:
        st.subheader('StockPilot assistant')
        st.caption('This is a local rule-based assistant using your dataset and saved model, not a generative-AI chatbot.')
        question=st.text_input('Ask about this stock',placeholder='Example: Explain the prediction or tell me the RSI')
        if st.button('Ask StockPilot',key='ask_assistant'):
            q=question.lower().strip()
            if not q: st.warning('Enter a question first.')
            elif any(w in q for w in ['prediction','signal','forecast','model output']):
                if prediction_label:
                    st.success(f'{symbol}: {prediction_label}')
                    if probabilities:
                        best=max(probabilities,key=lambda x:x['Probability']); st.write(f"Highest class probability: {best['Class']} ({best['Probability']:.1%}).")
                else: st.error(prediction_error or 'Prediction unavailable.')
            elif 'rsi' in q:
                val=latest.get('RSI_14'); st.write(f'Latest historical RSI: {val:.2f}' if pd.notna(val) else 'RSI unavailable.')
                if pd.notna(val): st.write('Above 70: traditionally high; below 30: traditionally low. RSI alone is not a buy/sell decision.')
            elif any(w in q for w in ['price','close','quote']): st.write(f'Latest available reference price for {symbol}: ₹{ref_price:,.2f}.')
            elif any(w in q for w in ['trend','moving average','ma_']):
                st.write(f"MA_5: {latest.get('MA_5',float('nan')):.2f} | MA_10: {latest.get('MA_10',float('nan')):.2f}")
                st.write('These averages summarize recent historical closes; they do not guarantee future direction.')
            elif 'volume' in q: st.write(f"Latest dataset volume: {latest.get('Volume',0):,.0f}")
            elif 'feature' in q: st.write('Model features: '+', '.join(features))
            else: st.write('I can explain the model signal, probability distribution, RSI, moving averages, reference price, volume and model features.')
    with wallet:
        st.subheader('Virtual wallet')
        st.caption('Demo funds only. These actions do not move real money or connect to a bank.')
        st.metric('Available virtual cash',f'₹{user_cash(username):,.2f}')
        dep,wd=st.columns(2)
        with dep:
            st.markdown('#### Deposit virtual funds')
            deposit=st.number_input('Deposit amount (₹)',min_value=1.0,value=10000.0,step=1000.0,key='deposit_amount')
            if st.button('Add virtual funds',use_container_width=True):
                ok,msg=wallet_change(username,float(deposit),'DEPOSIT'); st.success(msg) if ok else st.error(msg); st.rerun() if ok else None
        with wd:
            st.markdown('#### Withdraw virtual funds')
            withdraw=st.number_input('Withdrawal amount (₹)',min_value=1.0,value=1000.0,step=1000.0,key='withdraw_amount')
            if st.button('Withdraw virtual funds',use_container_width=True):
                ok,msg=wallet_change(username,float(withdraw),'WITHDRAW'); st.success(msg) if ok else st.error(msg); st.rerun() if ok else None
        with db() as con: tx=pd.read_sql_query('SELECT kind,amount,created_at FROM transactions WHERE username=? AND kind IN (\'DEPOSIT\',\'WITHDRAW\') ORDER BY id DESC LIMIT 30',con,params=(username,))
        st.subheader('Wallet history'); st.dataframe(tx,use_container_width=True,hide_index=True)
    with portfolio:
        st.subheader('Paper trading')
        if trading_mode != 'Paper Trading':
            st.info('Paper BUY/SELL is paused while another mode is selected. Choose Paper Trading in the sidebar to use virtual funds.')
        else:
            st.write('Selected stock:',symbol); st.metric('Current reference price',f'₹{ref_price:,.2f}')
            qty=st.number_input('Share quantity',min_value=1,value=1,step=1,key='trade_qty')
            bcol,scol=st.columns(2)
            with bcol:
                if st.button('BUY',use_container_width=True):
                    ok,msg=trade(username,symbol,int(qty),ref_price,'BUY'); st.success(msg) if ok else st.error(msg); st.rerun() if ok else None
            with scol:
                if st.button('SELL',use_container_width=True):
                    ok,msg=trade(username,symbol,int(qty),ref_price,'SELL'); st.success(msg) if ok else st.error(msg); st.rerun() if ok else None
            with db() as con:
                holds=pd.read_sql_query('SELECT symbol,quantity,avg_price FROM holdings WHERE username=? ORDER BY symbol',con,params=(username,))
                tx=pd.read_sql_query('SELECT kind,symbol,quantity,price,amount,created_at FROM transactions WHERE username=? ORDER BY id DESC LIMIT 50',con,params=(username,))
            if not holds.empty:
                holds['Reference price']=holds.symbol.apply(lambda s: (live_quote(s+'.NS') or {}).get('price'))
                holds['Market value']=holds.quantity*holds['Reference price'].fillna(holds.avg_price)
                holds['Unrealized P/L']=holds.quantity*(holds['Reference price'].fillna(holds.avg_price)-holds.avg_price)
                st.subheader('Holdings'); st.dataframe(holds,use_container_width=True,hide_index=True)
                st.metric('Portfolio unrealized P/L',f"₹{holds['Unrealized P/L'].sum():,.2f}")
            else: st.info('No holdings yet. Buy a stock to start your demo portfolio.')
            st.subheader('Transaction history'); st.dataframe(tx,use_container_width=True,hide_index=True)
    with watch:
        st.subheader('My watchlist')
        with db() as con: wl=pd.read_sql_query('SELECT symbol FROM watchlist WHERE username=? ORDER BY symbol',con,params=(username,))
        add_symbol=st.selectbox('Add a stock',symbols,key='watch_add_symbol')
        if st.button('Add to watchlist'):
            with db() as con: con.execute('INSERT OR IGNORE INTO watchlist(username,symbol) VALUES(?,?)',(username,add_symbol))
            st.success(f'{add_symbol} added.'); st.rerun()
        if not wl.empty:
            rows=[]
            for s in wl.symbol:
                q=live_quote(s+'.NS'); rows.append({'Symbol':s,'Latest available price':q['price'] if q else 'Unavailable'})
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
            remove=st.selectbox('Remove a stock',wl.symbol.tolist(),key='watch_remove_symbol')
            if st.button('Remove from watchlist'):
                with db() as con: con.execute('DELETE FROM watchlist WHERE username=? AND symbol=?',(username,remove))
                st.rerun()
        else: st.info('Your watchlist is empty.')
    with broker:
        render_upstox_panel(username, symbol, trading_mode)
    st.divider(); st.caption('STOCKPILOT AI • AI analysis is experimental • Paper trading remains separate from broker trading • Not investment advice')

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        st.error('StockPilot could not complete startup. See the error details below.')
        st.exception(exc)
