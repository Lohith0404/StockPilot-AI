# ================================================================
# STOCKPILOT AI — COMPLETE STREAMLIT MARKET INTELLIGENCE PLATFORM
# Updated: animated 3D NSE market universe + robust market data.
#
# Database safety:
# - Never deletes, resets, or replaces stockpilot.db.
# - Creates/uses only isolated sp_* tables.
# - Legacy users table is read-only.
# - Legacy holdings and transactions are not migrated or rewritten.
# - Paper trading only; no broker connection or real orders.
# ================================================================

from __future__ import annotations

import hashlib
import hmac
import math
import os
import secrets
import sqlite3
import time
from datetime import datetime, timedelta
from urllib.parse import quote
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    import requests
    REQUESTS_AVAILABLE = True
except Exception:
    requests = None
    REQUESTS_AVAILABLE = False

try:
    import qrcode
    QR_AVAILABLE = True
except Exception:
    qrcode = None
    QR_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


# ================================ CONFIG ================================

st.set_page_config(
    page_title="StockPilot AI | Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "stockpilot.db"
# Broad NSE universe. Yahoo Finance uses .NS for NSE shares and special
# caret tickers for indices. The app keeps data symbols separate from tradable shares.
NSE_UNIVERSE = {
    "NIFTY 50": ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "ITC", "SBIN", "BHARTIARTL", "LT", "AXISBANK", "KOTAKBANK", "HINDUNILVR", "BAJFINANCE", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "ASIANPAINT", "HCLTECH", "WIPRO", "NTPC", "POWERGRID", "ONGC", "TATAMOTORS", "M&M", "TATASTEEL", "JSWSTEEL", "ADANIENT", "ADANIPORTS", "COALINDIA", "TECHM", "GRASIM", "NESTLEIND", "BAJAJ-AUTO", "BAJAJFINSV", "INDUSINDBK", "DRREDDY", "CIPLA", "DIVISLAB", "EICHERMOT", "APOLLOHOSP", "HEROMOTOCO", "BPCL", "BRITANNIA", "HINDALCO", "TATACONSUM", "SHRIRAMFIN", "TRENT", "BEL", "ETERNAL"],
    "Banking & Finance": ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "INDUSINDBK", "BANKBARODA", "PNB", "FEDERALBNK", "IDFCFIRSTB", "BAJFINANCE", "BAJAJFINSV", "SHRIRAMFIN", "CHOLAFIN", "MUTHOOTFIN"],
    "Information Technology": ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT", "COFORGE", "MPHASIS", "OFSS"],
    "Energy & Utilities": ["RELIANCE", "ONGC", "NTPC", "POWERGRID", "BPCL", "IOC", "GAIL", "ADANIGREEN", "TATAPOWER", "JSWENERGY"],
    "Automobile": ["MARUTI", "TATAMOTORS", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "TVSMOTOR", "ASHOKLEY", "BOSCHLTD", "MOTHERSON"],
    "Pharma & Healthcare": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP", "MAXHEALTH", "LUPIN", "AUROPHARMA", "ZYDUSLIFE", "TORNTPHARM"],
    "Consumer & Retail": ["ITC", "HINDUNILVR", "TITAN", "TRENT", "DMART", "ASIANPAINT", "BRITANNIA", "NESTLEIND", "TATACONSUM", "DABUR", "GODREJCP"],
    "Industrials & Metals": ["LT", "TATASTEEL", "JSWSTEEL", "HINDALCO", "COALINDIA", "ULTRACEMCO", "GRASIM", "ADANIPORTS", "BEL", "HAL", "SIEMENS", "ABB"],
}
INDEX_SYMBOLS = {"NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK", "SENSEX": "^BSESN", "INDIA VIX": "^INDIAVIX", "NIFTY IT": "^CNXIT", "NIFTY MIDCAP 50": "^NSEMDCP50"}
DEFAULT_SYMBOLS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "AXISBANK.NS"]
STARTING_CASH = 1_000_000.0
CACHE_SECONDS = 300


# ================================ THEME ================================

def inject_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root{--cyan:#35d7e8;--violet:#947cff;--green:#35d39a;--red:#ff6685}
        html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
        .stApp{
          background:
            radial-gradient(ellipse at 8% 0%,rgba(53,215,232,.18),transparent 34%),
            radial-gradient(ellipse at 92% 8%,rgba(139,124,255,.18),transparent 32%),
            radial-gradient(ellipse at 50% 100%,rgba(0,90,190,.13),transparent 42%),
            linear-gradient(145deg,#040914 0%,#091729 50%,#0b1024 100%);
          background-attachment:fixed;color:#eaf3ff
        }
        [data-testid="stHeader"]{background:rgba(5,11,20,.65)}
        [data-testid="stSidebar"]{
          background:linear-gradient(180deg,#0b1d33,#080f1e);
          border-right:1px solid rgba(105,190,220,.2)
        }
        [data-testid="stSidebar"] *{color:#dcecff}
        [data-testid="stSidebar"]{position:relative;overflow:hidden}
        [data-testid="stSidebar"]:before{content:"";position:absolute;inset:-35% -70%;pointer-events:none;
          background:linear-gradient(112deg,transparent 42%,rgba(53,215,232,.055) 49%,rgba(148,124,255,.07) 52%,transparent 59%);
          transform:translateX(-45%);animation:sidebarAurora 13s ease-in-out infinite}
        @keyframes sidebarAurora{0%,100%{transform:translateX(-45%)}50%{transform:translateX(45%)}}
        .sp-brand{position:relative;display:flex;align-items:center;gap:12px;padding:13px 11px 16px;
          border:1px solid rgba(83,214,231,.22);border-radius:16px;margin:2px 0 14px;
          background:linear-gradient(135deg,rgba(15,52,76,.86),rgba(33,26,68,.78));
          box-shadow:0 10px 28px rgba(0,0,0,.22);overflow:hidden}
        .sp-brand:after{content:"";position:absolute;left:-30%;top:0;width:28%;height:100%;
          background:linear-gradient(90deg,transparent,rgba(111,237,255,.14),transparent);transform:skewX(-22deg);
          animation:brandSweep 6s ease-in-out infinite}
        @keyframes brandSweep{0%,35%{left:-35%}75%,100%{left:125%}}
        .sp-brand-orb{width:39px;height:39px;flex:0 0 39px;border-radius:13px;display:grid;place-items:center;
          font-size:19px;font-weight:900;color:#efffff!important;background:linear-gradient(145deg,#15b9d4,#6851c7);
          box-shadow:0 0 0 5px rgba(53,215,232,.08),0 0 25px rgba(53,215,232,.25);animation:brandPulse 3.2s ease-in-out infinite}
        @keyframes brandPulse{50%{box-shadow:0 0 0 9px rgba(53,215,232,.025),0 0 31px rgba(148,124,255,.38);transform:translateY(-2px)}}
        .sp-brand-name{font:800 16px 'Space Grotesk',sans-serif;letter-spacing:.02em;color:#f4fbff!important}
        .sp-brand-sub{font-size:9px;letter-spacing:.19em;color:#7dddea!important;margin-top:3px}
        .sp-user{font-size:11px;color:#a9c1d9!important;padding:2px 4px 10px}
        .sp-nav-label{position:relative;margin:15px 0 5px;padding:0 5px;font-size:9px;font-weight:900;
          letter-spacing:.2em;color:#6f9db9!important;text-transform:uppercase}
        [data-testid="stSidebar"] [data-testid="stRadio"] > label{display:none}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]{gap:3px}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"]{position:relative;min-height:36px;
          padding:7px 10px;border:1px solid transparent;border-radius:10px;transition:all .22s ease;
          background:rgba(255,255,255,.012)}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] p{font-size:12px;font-weight:650;letter-spacing:.01em}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"]:hover{
          background:linear-gradient(90deg,rgba(53,215,232,.13),rgba(148,124,255,.10));
          border-color:rgba(85,220,239,.28);transform:translateX(3px)}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"][aria-checked="true"]{
          background:linear-gradient(100deg,rgba(20,143,166,.28),rgba(105,77,178,.25));
          border-color:rgba(91,226,242,.48);box-shadow:inset 3px 0 0 #55e6f1,0 5px 17px rgba(0,0,0,.16)}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"][aria-checked="true"] p{color:#f5fdff!important}
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] > div:first-child{display:none}
        h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em}
        h1{color:#f3f8ff}
        .hero{
          position:relative;overflow:hidden;padding:28px 32px;border-radius:23px;
          background:linear-gradient(115deg,rgba(12,43,68,.97),rgba(34,25,75,.95));
          border:1px solid rgba(83,214,231,.32);
          box-shadow:0 18px 55px rgba(0,0,0,.28);margin:4px 0 22px
        }
        .hero-kicker{color:#68e6ee;text-transform:uppercase;letter-spacing:.18em;font-size:11px;font-weight:800}
        .hero-title{font:700 34px 'Space Grotesk',sans-serif;color:#f7fbff;margin:8px 0 5px}
        .hero-sub{color:#b9cce0;font-size:14px;max-width:700px;line-height:1.6}
        .glass{
          background:linear-gradient(145deg,rgba(19,42,68,.96),rgba(10,23,42,.96));
          border:1px solid rgba(75,200,225,.22);border-radius:17px;padding:17px 19px;
          box-shadow:0 12px 30px rgba(0,0,0,.2);min-height:105px;
          transition:transform .25s ease,box-shadow .25s ease
        }
        .glass:hover{transform:translateY(-4px);box-shadow:0 18px 35px rgba(0,0,0,.32),0 0 18px rgba(53,215,232,.12)}
        .metric-label{color:#91a9c2;font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:.09em}
        .metric-value{color:#f4f8ff;font:700 24px 'Space Grotesk',sans-serif;margin-top:7px;overflow-wrap:anywhere}
        .metric-note{color:#8da7c0;font-size:11px;margin-top:5px}
        .positive{color:#45dfa8!important}.negative{color:#ff7790!important}
        div.stButton>button,div.stFormSubmitButton>button{
          border:1px solid rgba(53,215,232,.45);border-radius:11px;
          background:linear-gradient(100deg,#087f99,#4654b6,#7044b5);
          color:white;font-weight:700;transition:all .2s ease
        }
        div.stButton>button:hover,div.stFormSubmitButton>button:hover{
          border-color:#7df4ff;box-shadow:0 0 22px rgba(53,215,232,.22);transform:translateY(-2px)
        }
        .stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]{
          background:#0b1a2b!important;color:#eef7ff!important;border-color:#29445e!important
        }
        [data-testid="stDataFrame"]{border:1px solid rgba(53,190,220,.2);border-radius:13px;overflow:hidden}
        hr{border-color:rgba(118,190,220,.14)}
        .footer{color:#66819d;text-align:center;font-size:11px;padding:24px 0 9px;letter-spacing:.08em}
        .dash-intro{position:relative;padding:10px 2px 20px;overflow:hidden}
        .dash-eyebrow,.dash-section-kicker{font-size:10px;font-weight:900;letter-spacing:.2em;color:#61e6ef}
        .dash-heading{font:800 clamp(34px,5vw,58px)/.98 'Space Grotesk',sans-serif;letter-spacing:-.055em;color:#f4f8ff;margin:12px 0}
        .dash-heading span{background:linear-gradient(90deg,#53e6f2,#a28bff 70%);-webkit-background-clip:text;background-clip:text;color:transparent}
        .dash-copy{font-size:14px;color:#9eb5ce;max-width:600px}
        .dash-section-kicker{margin:28px 0 8px;color:#8b9fc0}
        .equity-panel{min-height:105px;padding:17px 20px;border-radius:17px;border:1px solid #46dce866;
          background:radial-gradient(circle at 90% 10%,#3addec24,transparent 42%),linear-gradient(130deg,#102e48,#101d39);
          box-shadow:0 12px 34px #0004}
        .equity-value{font:800 clamp(22px,2.6vw,31px) 'Space Grotesk',sans-serif;color:#f3fbff;margin-top:8px}
        .equity-foot{font-size:10px;color:#8ca8c3;margin-top:5px}
        .pnl-ribbon{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:12px 17px;margin:12px 0 4px;
          border:1px solid #7894b52b;border-radius:13px;background:linear-gradient(90deg,#10253a,#10172d)}
        .pnl-ribbon span{font-size:12px;color:#a8bed4;font-weight:700}
        .pnl-ribbon strong{font:700 17px 'Space Grotesk',sans-serif}
        .pnl-ribbon small{font-size:10px;color:#718ba6;margin-left:auto}
        @media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================ 3D MARKET SCENE ============================

def dashboard_3d_scene():
    """Complete self-contained HTML scene; rendered in a Streamlit iframe."""
    return r"""
<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#050d1d}
body{font-family:Arial,sans-serif;color:#eafaff}
.scene{position:relative;width:100%;height:390px;overflow:hidden;border-radius:22px;
 border:1px solid rgba(53,215,232,.42);
 background:radial-gradient(ellipse at 50% 48%,rgba(23,103,190,.28),transparent 38%),
 radial-gradient(ellipse at 15% 10%,rgba(0,214,255,.14),transparent 30%),
 radial-gradient(ellipse at 90% 90%,rgba(145,75,255,.18),transparent 32%),
 linear-gradient(135deg,#041226,#0c1230 55%,#061b2c);
 perspective:1000px;isolation:isolate;box-shadow:0 18px 48px #0008,inset 0 0 45px #2dbfff17}
.scene:before{content:"";position:absolute;inset:0;opacity:.35;pointer-events:none;
 background-image:radial-gradient(#b7f7ff 1px,transparent 1.5px);background-size:37px 37px;animation:stars 22s linear infinite}
@keyframes stars{to{background-position:0 148px}}
.scene:after{content:"";position:absolute;left:0;right:0;top:-35%;height:24%;z-index:8;pointer-events:none;
 background:linear-gradient(180deg,transparent,rgba(73,225,255,.10),rgba(73,225,255,.22),transparent);
 filter:blur(2px);animation:radarSweep 7s ease-in-out infinite}
@keyframes radarSweep{0%{transform:translateY(0);opacity:0}18%{opacity:1}82%{opacity:.8}100%{transform:translateY(590px);opacity:0}}
.topline{position:absolute;top:19px;left:24px;z-index:10}
.kicker{font-size:10px;letter-spacing:4px;font-weight:800;color:#65eaff}
.headline{font-size:22px;font-weight:900;letter-spacing:1px;margin-top:7px;text-shadow:0 0 18px #22bde5}
.subline{font-size:10px;color:#a9c5df;letter-spacing:2px;margin-top:5px}
.floor{position:absolute;left:-20%;bottom:-67%;width:140%;height:100%;
 background-image:linear-gradient(#32c8ff2e 1px,transparent 1px),linear-gradient(90deg,#32c8ff2e 1px,transparent 1px);
 background-size:42px 42px;transform:rotateX(65deg);transform-origin:top;
 mask-image:linear-gradient(transparent,#000 25%,transparent);animation:floorMove 5s linear infinite;z-index:0}
@keyframes floorMove{to{background-position:0 42px,0 0}}
.core-wrap{position:absolute;left:50%;top:55%;width:124px;height:124px;transform:translate(-50%,-50%);transform-style:preserve-3d;z-index:4}
.core{width:124px;height:124px;position:absolute;transform-style:preserve-3d;animation:coreSpin 13s linear infinite}
.face{position:absolute;width:124px;height:124px;display:flex;align-items:center;justify-content:center;text-align:center;
 font-weight:900;font-size:22px;letter-spacing:2px;color:#e9fdff;border:2px solid #57edffe6;
 background:linear-gradient(140deg,#15b9dc47,#6e42e65a);
 box-shadow:inset 0 0 28px #35d7e847,0 0 20px #35d7e833}
.front{transform:translateZ(62px)}.back{transform:rotateY(180deg) translateZ(62px)}
.right{transform:rotateY(90deg) translateZ(62px);font-size:13px}.left{transform:rotateY(-90deg) translateZ(62px);font-size:13px}
.top{transform:rotateX(90deg) translateZ(62px)}.bottom{transform:rotateX(-90deg) translateZ(62px)}
@keyframes coreSpin{from{transform:rotateX(-24deg) rotateY(0)}to{transform:rotateX(336deg) rotateY(360deg)}}
.ring{position:absolute;left:50%;top:55%;width:250px;height:250px;border:1px solid #41deffa6;border-radius:50%;
 transform-style:preserve-3d;z-index:2;box-shadow:0 0 18px #35d7e822}
.ring.a{transform:translate(-50%,-50%) rotateX(68deg);animation:ringA 9s linear infinite}
.ring.b{width:300px;height:300px;border-color:#a375ffa6;transform:translate(-50%,-50%) rotateY(68deg);animation:ringB 13s linear infinite}
.ring.c{width:195px;height:195px;border-color:#37e0a37a;transform:translate(-50%,-50%) rotateX(76deg) rotateY(22deg);animation:ringA 16s linear infinite reverse}
@keyframes ringA{to{transform:translate(-50%,-50%) rotateX(68deg) rotateZ(360deg)}}
@keyframes ringB{to{transform:translate(-50%,-50%) rotateY(68deg) rotateZ(360deg)}}
.stock{position:absolute;z-index:7;padding:8px 11px;border:1px solid #57e6ff77;border-radius:10px;
 background:#05182ecc;color:#c8f8ff;font-size:11px;font-weight:900;letter-spacing:1px;
 box-shadow:0 0 18px #19beeb22;animation:stockFloat 4s ease-in-out infinite}
.stock small{display:block;font-size:8px;color:#64dfa9;margin-top:3px;letter-spacing:1px}
.s1{left:7%;top:38%}.s2{right:7%;top:37%;animation-delay:.8s}
.s3{left:13%;bottom:17%;animation-delay:1.4s}.s4{right:12%;bottom:17%;animation-delay:2s}
.s5{left:42%;top:26%;animation-delay:2.5s}.s6{right:38%;bottom:9%;animation-delay:1.1s}
@keyframes stockFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-12px)}}
.planet{position:absolute;border-radius:50%;z-index:3;box-shadow:0 0 25px currentColor,inset -8px -8px 15px #0006;animation:planetFloat 4s ease-in-out infinite}
.p1{width:25px;height:25px;top:25%;left:31%;color:#35d7e8;background:radial-gradient(circle at 30% 25%,white,#35d7e8 45%,#1750a0)}
.p2{width:18px;height:18px;right:28%;top:29%;color:#a17cff;background:radial-gradient(circle at 30% 25%,white,#a17cff 45%,#412080);animation-delay:1s}
.p3{width:13px;height:13px;left:34%;bottom:17%;color:#35e6a2;background:#35e6a2;animation-delay:2s}
@keyframes planetFloat{50%{transform:translateY(-16px) scale(1.12)}}
.caption{position:absolute;z-index:10;bottom:15px;left:0;width:100%;text-align:center;color:#9fc5df;
 font-size:9px;letter-spacing:2px}
@media(max-width:650px){.scene{height:350px}.headline{font-size:17px}.stock{font-size:9px;padding:6px 7px}.s5{top:34%}.s6{bottom:8%}}
@media(prefers-reduced-motion:reduce){*{animation:none!important}}
</style></head><body>
<div class="scene">
 <div class="topline"><div class="kicker">STOCKPILOT AI / MARKET INTELLIGENCE</div>
 <div class="headline">3D MARKET UNIVERSE</div><div class="subline">NSE STOCKS • MACHINE LEARNING • PAPER TRADING</div></div>
 <div class="floor"></div><div class="ring a"></div><div class="ring b"></div><div class="ring c"></div>
 <div class="core-wrap"><div class="core">
  <div class="face front">SP</div><div class="face back">AI</div><div class="face right">MARKET</div>
  <div class="face left">TRADE</div><div class="face top">▲</div><div class="face bottom">▼</div>
 </div></div>
 <div class="stock s1">RELIANCE<small>NSE • ENERGY</small></div>
 <div class="stock s2">TCS<small>NSE • TECHNOLOGY</small></div>
 <div class="stock s3">HDFCBANK<small>NSE • BANKING</small></div>
 <div class="stock s4">INFY<small>NSE • IT SERVICES</small></div>
 <div class="stock s5">NIFTY 50<small>MARKET INDEX</small></div>
 <div class="stock s6">ICICIBANK<small>NSE • BANKING</small></div>
 <div class="planet p1"></div><div class="planet p2"></div><div class="planet p3"></div>
 <div class="caption">REAL MARKET DATA • AI ANALYTICS • VIRTUAL TRADING ONLY</div>
</div></body></html>
"""


def render_3d_scene():
    # IMPORTANT: components.html, not st.markdown. This prevents raw HTML
    # from appearing as visible text in the dashboard.
    components.html(dashboard_3d_scene(), height=410, scrolling=False)


# ================================ DATABASE ================================

def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_db():
    """Create only StockPilot-owned tables; never drop or reset any table."""
    with connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sp_users(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          username TEXT UNIQUE NOT NULL,
          salt TEXT NOT NULL,password_hash TEXT NOT NULL,created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sp_wallets(
          username TEXT PRIMARY KEY,cash REAL NOT NULL DEFAULT 1000000,updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sp_holdings(
          id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT NOT NULL,symbol TEXT NOT NULL,
          quantity REAL NOT NULL,avg_price REAL NOT NULL,updated_at TEXT NOT NULL,
          UNIQUE(username,symbol)
        );
        CREATE TABLE IF NOT EXISTS sp_orders(
          id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT NOT NULL,symbol TEXT NOT NULL,
          side TEXT NOT NULL,quantity REAL NOT NULL,price REAL NOT NULL,total REAL NOT NULL,
          created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sp_watchlist(
          username TEXT NOT NULL,symbol TEXT NOT NULL,added_at TEXT NOT NULL,
          PRIMARY KEY(username,symbol)
        );
        CREATE TABLE IF NOT EXISTS sp_alerts(
          id INTEGER PRIMARY KEY AUTOINCREMENT,username TEXT NOT NULL,symbol TEXT NOT NULL,
          condition TEXT NOT NULL,target REAL NOT NULL,active INTEGER NOT NULL DEFAULT 1,
          created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sp_trade_journal(
          id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
          symbol TEXT NOT NULL, side TEXT NOT NULL, entry REAL NOT NULL,
          exit_price REAL, thesis TEXT NOT NULL, lesson TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sp_payments(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          username TEXT NOT NULL,
          razorpay_qr_id TEXT NOT NULL UNIQUE,
          purpose TEXT NOT NULL CHECK(purpose IN ('wallet','subscription')),
          amount_paise INTEGER NOT NULL CHECK(amount_paise > 0),
          currency TEXT NOT NULL DEFAULT 'INR',
          status TEXT NOT NULL DEFAULT 'created',
          plan_code TEXT,
          qr_image_url TEXT,
          short_url TEXT,
          razorpay_payment_id TEXT UNIQUE,
          created_at TEXT NOT NULL,
          paid_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_sp_payments_user_created
          ON sp_payments(username, created_at DESC);
        CREATE TABLE IF NOT EXISTS sp_subscriptions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          username TEXT NOT NULL,
          plan_code TEXT NOT NULL,
          plan_name TEXT NOT NULL,
          amount_paise INTEGER NOT NULL,
          starts_at TEXT NOT NULL,
          expires_at TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'active',
          payment_id INTEGER NOT NULL UNIQUE,
          created_at TEXT NOT NULL,
          FOREIGN KEY(payment_id) REFERENCES sp_payments(id)
        );
        CREATE INDEX IF NOT EXISTS idx_sp_subscriptions_user_expiry
          ON sp_subscriptions(username, expires_at DESC);

        -- Personal EMI module: isolated from paper-wallet and Razorpay tables.
        CREATE TABLE IF NOT EXISTS sp_emi_customers(
          id INTEGER PRIMARY KEY AUTOINCREMENT, owner_username TEXT NOT NULL,
          customer_name TEXT NOT NULL, linked_username TEXT, phone TEXT DEFAULT '',
          notes TEXT DEFAULT '', created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sp_emi_customers_owner
          ON sp_emi_customers(owner_username, customer_name);
        CREATE TABLE IF NOT EXISTS sp_emi_schedules(
          id INTEGER PRIMARY KEY AUTOINCREMENT, owner_username TEXT NOT NULL,
          customer_id INTEGER NOT NULL, title TEXT NOT NULL, principal_amount REAL NOT NULL,
          monthly_emi REAL NOT NULL, installment_count INTEGER NOT NULL,
          start_date TEXT NOT NULL, due_day INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'active',
          created_at TEXT NOT NULL,
          FOREIGN KEY(customer_id) REFERENCES sp_emi_customers(id)
        );
        CREATE INDEX IF NOT EXISTS idx_sp_emi_schedules_owner
          ON sp_emi_schedules(owner_username, customer_id);
        CREATE TABLE IF NOT EXISTS sp_emi_payments(
          id INTEGER PRIMARY KEY AUTOINCREMENT, owner_username TEXT NOT NULL,
          customer_id INTEGER NOT NULL, schedule_id INTEGER, installment_number INTEGER,
          payer_username TEXT NOT NULL, payment_type TEXT NOT NULL, amount REAL NOT NULL CHECK(amount > 0),
          utr TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'submitted',
          submitted_at TEXT NOT NULL, verified_at TEXT, verified_by TEXT, owner_note TEXT DEFAULT '',
          FOREIGN KEY(customer_id) REFERENCES sp_emi_customers(id),
          FOREIGN KEY(schedule_id) REFERENCES sp_emi_schedules(id)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_sp_emi_unique_utr
          ON sp_emi_payments(owner_username, utr) WHERE utr <> '';
        CREATE INDEX IF NOT EXISTS idx_sp_emi_payments_owner_status
          ON sp_emi_payments(owner_username, status, submitted_at DESC);
        """)


# ================================ AUTH ================================

def password_digest(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    ).hex()


def verify_legacy_user(username: str, password: str) -> bool:
    """Read-only check for a recognizable legacy users table."""
    try:
        with connect() as conn:
            tables = {r["name"] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            if "users" not in tables:
                return False
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)")}
            user_col = next((c for c in ("username", "user_name", "email") if c in cols), None)
            pass_col = next((c for c in ("password_hash", "password", "password_digest") if c in cols), None)
            if not user_col or not pass_col:
                return False
            row = conn.execute(
                f'SELECT "{pass_col}" AS pw FROM users WHERE "{user_col}"=? LIMIT 1',
                (username,),
            ).fetchone()
            if not row or not row["pw"]:
                return False
            stored = str(row["pw"])
            if "$" not in stored:
                return False
            salt, expected = stored.split("$", 1)
            return hmac.compare_digest(password_digest(password, salt), expected)
    except Exception:
        return False


def create_user(username, password):
    username = username.strip()
    if len(username) < 3:
        return False, "Username must contain at least 3 characters."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    salt = secrets.token_hex(16)
    digest = password_digest(password, salt)
    try:
        with connect() as conn:
            conn.execute(
                "INSERT INTO sp_users(username,salt,password_hash,created_at) VALUES(?,?,?,?)",
                (username, salt, digest, now_text()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO sp_wallets(username,cash,updated_at) VALUES(?,?,?)",
                (username, STARTING_CASH, now_text()),
            )
        return True, "Account created. You can now sign in."
    except sqlite3.IntegrityError:
        return False, "That username already exists."
    except Exception as exc:
        return False, f"Could not create account: {exc}"


def authenticate(username, password):
    username = username.strip()
    with connect() as conn:
        row = conn.execute(
            "SELECT salt,password_hash FROM sp_users WHERE username=?", (username,)
        ).fetchone()
    if row:
        return hmac.compare_digest(
            password_digest(password, row["salt"]), row["password_hash"]
        )
    return verify_legacy_user(username, password)


# ================================ PORTFOLIO / TRADING ================================

def ensure_wallet(username):
    with connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sp_wallets(username,cash,updated_at) VALUES(?,?,?)",
            (username, STARTING_CASH, now_text()),
        )


def get_wallet(username):
    ensure_wallet(username)
    with connect() as conn:
        row = conn.execute(
            "SELECT cash FROM sp_wallets WHERE username=?", (username,)
        ).fetchone()
    return float(row["cash"]) if row else STARTING_CASH


def get_holdings(username):
    with connect() as conn:
        rows = conn.execute(
            "SELECT symbol,quantity,avg_price FROM sp_holdings WHERE username=? ORDER BY symbol",
            (username,),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows],
                        columns=["symbol", "quantity", "avg_price"])


def get_orders(username, limit=200):
    with connect() as conn:
        rows = conn.execute(
            "SELECT symbol,side,quantity,price,total,created_at FROM sp_orders "
            "WHERE username=? ORDER BY id DESC LIMIT ?", (username, int(limit))
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows],
                        columns=["symbol", "side", "quantity", "price", "total", "created_at"])


def place_order(username, symbol, side, quantity, price):
    symbol = normalize_symbol(symbol)
    side = str(side).upper()
    quantity, price = float(quantity), float(price)
    if not symbol:
        return False, "Enter a valid stock symbol."
    if symbol.startswith("^"):
        return False, "Index symbols are for market analysis only; paper orders require an individual stock."
    if quantity <= 0 or price <= 0 or not math.isfinite(quantity * price):
        return False, "Quantity and price must be valid positive numbers."
    total = quantity * price
    with connect() as conn:
        wallet = conn.execute(
            "SELECT cash FROM sp_wallets WHERE username=?", (username,)
        ).fetchone()
        if not wallet:
            return False, "Wallet not found."
        cash = float(wallet["cash"])
        holding = conn.execute(
            "SELECT quantity,avg_price FROM sp_holdings WHERE username=? AND symbol=?",
            (username, symbol),
        ).fetchone()

        if side == "BUY":
            if total > cash:
                return False, f"Insufficient virtual cash. Available: ₹{cash:,.2f}"
            old_qty = float(holding["quantity"]) if holding else 0.0
            old_avg = float(holding["avg_price"]) if holding else 0.0
            new_qty = old_qty + quantity
            new_avg = ((old_qty * old_avg) + total) / new_qty
            conn.execute(
                "INSERT INTO sp_holdings(username,symbol,quantity,avg_price,updated_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(username,symbol) DO UPDATE SET "
                "quantity=excluded.quantity,avg_price=excluded.avg_price,updated_at=excluded.updated_at",
                (username, symbol, new_qty, new_avg, now_text()),
            )
            cash -= total
        elif side == "SELL":
            if not holding or float(holding["quantity"]) + 1e-9 < quantity:
                return False, "You do not have enough shares to sell."
            new_qty = float(holding["quantity"]) - quantity
            if new_qty <= 1e-9:
                conn.execute(
                    "DELETE FROM sp_holdings WHERE username=? AND symbol=?",
                    (username, symbol),
                )
            else:
                conn.execute(
                    "UPDATE sp_holdings SET quantity=?,updated_at=? WHERE username=? AND symbol=?",
                    (new_qty, now_text(), username, symbol),
                )
            cash += total
        else:
            return False, "Invalid order side."

        conn.execute(
            "UPDATE sp_wallets SET cash=?,updated_at=? WHERE username=?",
            (cash, now_text(), username),
        )
        conn.execute(
            "INSERT INTO sp_orders(username,symbol,side,quantity,price,total,created_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (username, symbol, side, quantity, price, total, now_text()),
        )
    return True, f"{side} paper order completed: {quantity:g} × {symbol}."


def get_watchlist(username):
    with connect() as conn:
        rows = conn.execute(
            "SELECT symbol FROM sp_watchlist WHERE username=? ORDER BY symbol",
            (username,),
        ).fetchall()
    return [r["symbol"] for r in rows]


def add_watch(username, symbol):
    with connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sp_watchlist(username,symbol,added_at) VALUES(?,?,?)",
            (username, normalize_symbol(symbol), now_text()),
        )


def remove_watch(username, symbol):
    with connect() as conn:
        conn.execute(
            "DELETE FROM sp_watchlist WHERE username=? AND symbol=?",
            (username, symbol),
        )


def add_alert(username, symbol, condition, target):
    with connect() as conn:
        conn.execute(
            "INSERT INTO sp_alerts(username,symbol,condition,target,active,created_at) "
            "VALUES(?,?,?,?,1,?)",
            (username, normalize_symbol(symbol), condition, float(target), now_text()),
        )


def get_alerts(username):
    with connect() as conn:
        rows = conn.execute(
            "SELECT id,symbol,condition,target,active,created_at FROM sp_alerts "
            "WHERE username=? ORDER BY id DESC", (username,)
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows],
                        columns=["id", "symbol", "condition", "target", "active", "created_at"])


# ================================ MARKET DATA ================================

def normalize_symbol(symbol):
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    index_aliases = {
        "NIFTY": "^NSEI", "NIFTY50": "^NSEI", "NIFTY 50": "^NSEI",
        "BANKNIFTY": "^NSEBANK", "NIFTYBANK": "^NSEBANK", "NIFTY BANK": "^NSEBANK",
        "SENSEX": "^BSESN", "INDIAVIX": "^INDIAVIX", "INDIA VIX": "^INDIAVIX",
        "NIFTYIT": "^CNXIT", "NIFTY IT": "^CNXIT",
    }
    compact = raw.replace(" ", "")
    if raw in index_aliases:
        return index_aliases[raw]
    if compact in index_aliases:
        return index_aliases[compact]
    symbol = compact
    if symbol.startswith("^") or symbol.endswith((".NS", ".BO")):
        return symbol
    # NSE symbols may contain hyphens (e.g. BAJAJ-AUTO), so do not use isalpha().
    if all(ch.isalnum() or ch in "-&" for ch in symbol):
        return symbol + ".NS"
    return symbol


def symbol_candidates(symbol):
    """Try NSE first for Indian shares, then BSE; preserve index tickers."""
    symbol = normalize_symbol(symbol)
    if not symbol:
        return []
    if symbol.startswith("^"):
        return [symbol]
    if symbol.endswith(".NS"):
        base = symbol[:-3]
        return [symbol, base + ".BO"]
    if symbol.endswith(".BO"):
        base = symbol[:-3]
        return [symbol, base + ".NS"]
    return [symbol]


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def fetch_history(symbol, period="1y", interval="1d"):
    if yf is None:
        raise RuntimeError(
            "The yfinance package is not installed. Run: py -m pip install --upgrade yfinance"
        )
    requested = normalize_symbol(symbol)
    errors = []
    for candidate in symbol_candidates(requested):
        try:
            ticker = yf.Ticker(candidate)
            data = ticker.history(
                period=period, interval=interval, auto_adjust=True,
                actions=False, raise_errors=True
            )
            if data is None or data.empty:
                # Fallback to download; some yfinance releases behave differently.
                data = yf.download(
                    candidate, period=period, interval=interval,
                    auto_adjust=True, progress=False, threads=False
                )
            if data is None or data.empty:
                errors.append(f"{candidate}: no rows returned")
                continue

            df = data.copy()
            if isinstance(df.columns, pd.MultiIndex):
                # yfinance may return (Price, Ticker) columns.
                df.columns = [
                    str(col[0] if isinstance(col, tuple) else col) for col in df.columns
                ]
            df = df.reset_index()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [str(c[0]) for c in df.columns]
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
            date_col = next((c for c in ("date", "datetime") if c in df.columns), None)
            if date_col is None:
                date_col = df.columns[0]
            required = ["open", "high", "low", "close"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                errors.append(f"{candidate}: missing columns {missing}")
                continue
            if "volume" not in df.columns:
                df["volume"] = 0
            for col in required + ["volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["date"] = pd.to_datetime(df[date_col], errors="coerce")
            # Convert timezone-aware dates to timezone-naive display values.
            try:
                if getattr(df["date"].dt, "tz", None) is not None:
                    df["date"] = df["date"].dt.tz_localize(None)
            except Exception:
                pass
            df = df.dropna(subset=["date", "close"]).sort_values("date")
            df = df.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
            if not df.empty:
                df.attrs["resolved_symbol"] = candidate
                return df
            errors.append(f"{candidate}: all returned rows were invalid")
        except Exception as exc:
            errors.append(f"{candidate}: {str(exc)[:180]}")
    raise ValueError(
        f"Could not retrieve market data for {requested or symbol}. "
        + " | ".join(errors)
        + " | Check internet access, symbol spelling, Yahoo Finance availability, "
          "and run: py -m pip install --upgrade yfinance"
    )


def get_live_price(symbol):
    try:
        df = fetch_history(symbol, "5d", "1d")
        if df.empty:
            return None, None, "No price rows returned"
        return float(df["close"].iloc[-1]), df, None
    except Exception as exc:
        return None, None, str(exc)


def add_indicators(df):
    out = df.copy()
    close = out["close"]
    out["sma20"] = close.rolling(20).mean()
    out["sma50"] = close.rolling(50).mean()
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100 - (100 / (1 + rs))
    out["rsi"] = out["rsi"].fillna(50)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["daily_return"] = close.pct_change()
    out["volatility"] = out["daily_return"].rolling(20).std() * np.sqrt(252)
    out["bb_mid"] = close.rolling(20).mean()
    out["bb_std"] = close.rolling(20).std()
    out["bb_upper"] = out["bb_mid"] + 2 * out["bb_std"]
    out["bb_lower"] = out["bb_mid"] - 2 * out["bb_std"]
    out["atr"] = pd.concat([
        out["high"] - out["low"],
        (out["high"] - close.shift()).abs(),
        (out["low"] - close.shift()).abs(),
    ], axis=1).max(axis=1).rolling(14).mean()
    out["volume_sma20"] = out["volume"].rolling(20).mean()
    out["volume_ratio"] = out["volume"] / out["volume_sma20"].replace(0, np.nan)
    return out


def format_inr(value):
    return f"₹{float(value):,.2f}"


def market_status_label(change):
    return "positive" if change >= 0 else "negative"


def make_price_chart(df, symbol):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"], low=df["low"],
        close=df["close"], name=symbol,
        increasing_line_color="#35d39a", decreasing_line_color="#ff6685",
    ))
    for col, label, color in [
        ("sma20", "SMA 20", "#35d7e8"), ("sma50", "SMA 50", "#a18cff")
    ]:
        if col in df:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df[col], mode="lines", name=label,
                line=dict(width=1.6, color=color),
            ))
    # Layout deliberately sits OUTSIDE the indicator loop.
    fig.update_layout(
        template="plotly_dark", height=440,
        margin=dict(l=10, r=10, t=25, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(7,17,31,.35)",
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02),
        hovermode="x unified",
    )
    return fig


def model_prediction(df):
    features = [
        "sma20", "sma50", "ema20", "rsi", "macd", "signal",
        "volatility", "daily_return"
    ]
    data = add_indicators(df).copy()
    data["target"] = (data["close"].shift(-1) > data["close"]).astype(int)
    data = data.iloc[:-1].dropna(subset=features + ["target"])
    if len(data) < 80:
        return None, "Not enough clean historical data. Select a longer training period."
    if not SKLEARN_AVAILABLE:
        return None, "scikit-learn is missing. Run: py -m pip install scikit-learn"
    split = int(len(data) * .8)
    X_train, X_test = data[features].iloc[:split], data[features].iloc[split:]
    y_train, y_test = data["target"].iloc[:split], data["target"].iloc[split:]
    if y_train.nunique() < 2:
        return None, "The training sample contains only one target class."
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("forest", RandomForestClassifier(
            n_estimators=220, max_depth=5, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ])
    model.fit(X_train, y_train)
    latest = add_indicators(df).dropna(subset=features).tail(1)
    if latest.empty:
        return None, "Could not calculate indicators for the latest session."
    probabilities = model.predict_proba(latest[features])[0]
    classes = list(model.named_steps["forest"].classes_)
    up_prob = float(probabilities[classes.index(1)]) if 1 in classes else 0.0
    down_prob = 1.0 - up_prob
    accuracy = float(model.score(X_test, y_test)) if len(X_test) else float("nan")
    return {
        "up": up_prob, "down": down_prob, "accuracy": accuracy,
        "signal": "BULLISH" if up_prob >= .55 else ("BEARISH" if up_prob <= .45 else "NEUTRAL"),
    }, None


# ================================ SHARED UI ================================

def metric_card(label, value, note="", css=""):
    st.markdown(
        f'<div class="glass"><div class="metric-label">{label}</div>'
        f'<div class="metric-value {css}">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def hero(title="Your market command centre",
         subtitle="Real market data. Machine-learning insights. Disciplined virtual trading."):
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">AI MARKET INTELLIGENCE PLATFORM</div>'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )


# ================================ AUTH PAGE ================================

def auth_page():
    hero(
        "Navigate markets with intelligence",
        "A refined workspace for market research, AI-assisted analysis and risk-aware paper trading."
    )
    left, right = st.columns([1.1, .9], gap="large")
    with left:
        st.markdown("### Built for curious, disciplined market learners")
        st.markdown("""
        - **Market intelligence** — price action, trend and momentum indicators.
        - **AI prediction lab** — an educational machine-learning direction estimate.
        - **Paper trading** — practice orders using a virtual wallet, never a broker.
        - **Portfolio tracking** — holdings, average cost and estimated market value.
        - **Watchlists and alerts** — keep important symbols close.
        """)
        st.info("Market prices may be delayed. Predictions are experimental estimates, not financial advice.")
    with right:
        login_tab, register_tab = st.tabs(["Sign in", "Create account"])
        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", key="login_username")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Sign in", use_container_width=True)
            if submitted:
                if authenticate(username, password):
                    st.session_state.user = username.strip()
                    ensure_wallet(username.strip())
                    st.rerun()
                else:
                    st.error("Login failed. Check your username and password.")
        with register_tab:
            with st.form("register_form"):
                new_user = st.text_input("Choose a username", key="register_username")
                new_password = st.text_input("Create password (8+ characters)", type="password")
                confirm = st.text_input("Confirm password", type="password")
                created = st.form_submit_button("Create account", use_container_width=True)
            if created:
                if new_password != confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, message = create_user(new_user, new_password)
                    (st.success if ok else st.error)(message)


# ================================ DASHBOARD ================================

def dashboard_page(username):
    """Distinct command-centre dashboard; avoids repeating every quote as a metric card."""
    st.markdown(
        '<div class="dash-intro"><div class="dash-eyebrow">STOCKPILOT / COMMAND CENTRE</div>'
        '<div class="dash-heading">See the market.<br><span>Read the momentum.</span></div>'
        '<div class="dash-copy">A single view of your virtual portfolio, market movement and recent decisions.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    render_3d_scene()

    holdings = get_holdings(username)
    cash = float(get_wallet(username))
    orders = get_orders(username, 500)
    position_value = 0.0
    invested = 0.0
    holding_rows = []
    # Build one per-rerun quote cache so a held symbol that is also in the
    # market pulse is resolved only once by this dashboard.
    dashboard_symbols = list(dict.fromkeys(
        [str(x) for x in holdings["symbol"].tolist()] + list(DEFAULT_SYMBOLS[:10])
    )) if not holdings.empty else list(DEFAULT_SYMBOLS[:10])
    dashboard_quotes = {symbol: get_live_price(symbol) for symbol in dashboard_symbols}
    if not holdings.empty:
        for _, holding in holdings.iterrows():
            symbol = str(holding["symbol"])
            qty = float(holding["quantity"])
            avg = float(holding["avg_price"])
            price, _, _ = dashboard_quotes.get(symbol, (None, None, "Not loaded"))
            price = float(price) if price is not None else avg
            value = qty * price
            cost = qty * avg
            position_value += value
            invested += cost
            holding_rows.append({
                "Symbol": symbol.replace(".NS", ""),
                "Quantity": qty,
                "Avg. cost": avg,
                "Last price": price,
                "Market value": value,
                "Unrealised P/L": value - cost,
            })

    account_value = cash + position_value
    pnl = position_value - invested
    st.markdown('<div class="dash-section-kicker">01 / YOUR CAPITAL</div>', unsafe_allow_html=True)
    a, b, c = st.columns([1.25, 1, 1])
    with a:
        st.markdown(
            f'<div class="equity-panel"><div class="metric-label">TOTAL VIRTUAL EQUITY</div>'
            f'<div class="equity-value">{format_inr(account_value)}</div>'
            f'<div class="equity-foot">Cash + marked-to-market positions</div></div>',
            unsafe_allow_html=True,
        )
    with b:
        metric_card("Available cash", format_inr(cash), "Ready for virtual orders")
    with c:
        metric_card("Open positions", str(len(holdings)), "Distinct symbols currently held")

    pnl_class = "positive" if pnl >= 0 else "negative"
    pnl_label = "Unrealised gain" if pnl >= 0 else "Unrealised loss"
    st.markdown(
        f'<div class="pnl-ribbon"><span>{pnl_label}</span>'
        f'<strong class="{pnl_class}">{format_inr(pnl)}</strong>'
        f'<small>Across currently held positions · estimated from latest available quotes</small></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="dash-section-kicker">02 / MARKET RADAR</div>', unsafe_allow_html=True)
    st.markdown("### What is moving today")
    st.caption("A compact market view replaces the old wall of repeated price cards. Quotes may be delayed.")
    pulse_symbols = DEFAULT_SYMBOLS[:10]
    quote_rows, errors = [], []
    for symbol in pulse_symbols:
        price, hist, error = dashboard_quotes.get(symbol, (None, None, "Not loaded"))
        if price is None:
            errors.append(f"{symbol}: {error or 'Quote unavailable'}")
            continue
        previous = float(hist["close"].iloc[-2]) if hist is not None and len(hist) > 1 else float(price)
        change = (float(price) / previous - 1) * 100 if previous else 0.0
        quote_rows.append({
            "Symbol": symbol.replace(".NS", ""),
            "Last price": float(price),
            "Change %": change,
            "Previous close": previous,
            "Volume": float(hist["volume"].iloc[-1]) if hist is not None and "volume" in hist else 0.0,
        })

    if quote_rows:
        quotes = pd.DataFrame(quote_rows).sort_values("Change %", ascending=False)
        left, right = st.columns([1.45, 1], gap="large")
        with left:
            fig = go.Figure(go.Bar(
                x=quotes["Change %"], y=quotes["Symbol"], orientation="h",
                marker=dict(color=quotes["Change %"], colorscale=[[0, "#ff6685"], [0.5, "#64748b"], [1, "#35d39a"]],
                            cmid=0, line=dict(width=0)),
                hovertemplate="%{y}<br>Session change: %{x:+.2f}%<extra></extra>",
            ))
            fig.add_vline(x=0, line_color="rgba(220,235,255,.45)", line_width=1)
            fig.update_layout(
                template="plotly_dark", height=340,
                margin=dict(l=8, r=12, t=12, b=12),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Change from previous close (%)", yaxis_title="",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with right:
            leaders = quotes.copy()
            leaders["Last price"] = leaders["Last price"].map(format_inr)
            leaders["Previous close"] = leaders["Previous close"].map(format_inr)
            # The chart already communicates session percentage change; this
            # table is deliberately limited to price/volume context.
            leaders["Volume"] = leaders["Volume"].map(lambda value: f"{value:,.0f}")
            st.markdown("#### Price & liquidity reference")
            st.dataframe(leaders[["Symbol", "Last price", "Previous close", "Volume"]],
                         use_container_width=True, hide_index=True, height=340)
    else:
        st.warning("Market quotes are currently unavailable. Check your connection and refresh later.")
    if errors:
        with st.expander(f"{len(errors)} symbols could not be loaded"):
            for message in errors:
                st.write(message)

    st.markdown('<div class="dash-section-kicker">03 / YOUR POSITIONS</div>', unsafe_allow_html=True)
    if holding_rows:
        position_df = pd.DataFrame(holding_rows)
        st.dataframe(position_df, use_container_width=True, hide_index=True)
    else:
        st.info("Your portfolio is clear. Open Paper Trading to create a virtual position and track it here.")

    st.markdown('<div class="dash-section-kicker">04 / RECENT DECISIONS</div>', unsafe_allow_html=True)
    if orders.empty:
        st.caption("No paper orders yet. Your activity timeline will appear here after your first virtual trade.")
    else:
        recent = orders.head(6).copy()
        st.dataframe(recent, use_container_width=True, hide_index=True)

    controls = st.columns([1, 5])
    with controls[0]:
        if st.button("↻ Refresh", key="dashboard_refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()


# ================================ MARKET EXPLORER ================================

def market_explorer_page():
    hero("Market explorer", "Explore NSE symbols with price action, technical indicators and analytical charts.")
    col1, col2, col3 = st.columns([1.4, 1, 1])
    with col1:
        explorer_symbols = all_nse_symbols() + list(INDEX_SYMBOLS.keys())
        symbol_choice = st.selectbox("Choose NSE stock or index", explorer_symbols, index=explorer_symbols.index("RELIANCE"))
        custom_symbol = st.text_input("Or enter another symbol (optional)", "")
        symbol_input = custom_symbol.strip() or symbol_choice
    with col2:
        period_input = st.selectbox("History", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
    with col3:
        interval_input = st.selectbox("Interval", ["1d", "1wk"], index=0)
    if st.button("Load market data", type="primary"):
        st.session_state.market_symbol = normalize_symbol(symbol_input)
        st.session_state.market_period = period_input
        st.session_state.market_interval = interval_input
    symbol = st.session_state.get("market_symbol", normalize_symbol(symbol_input))
    period = st.session_state.get("market_period", period_input)
    interval = st.session_state.get("market_interval", interval_input)
    try:
        raw = fetch_history(symbol, period, interval)
        df = add_indicators(raw)
        last = df.iloc[-1]
        previous = df.iloc[-2] if len(df) > 1 else last
        change = (float(last.close) / float(previous.close) - 1) * 100 if previous.close else 0
        a, b, c, d = st.columns(4)
        with a:
            metric_card("Last close", format_inr(last.close), f"{change:+.2f}%")
        with b:
            metric_card("RSI (14)", f"{last.rsi:.1f}", "Momentum indicator")
        with c:
            metric_card("SMA 20", format_inr(last.sma20) if pd.notna(last.sma20) else "—", "Short trend")
        with d:
            metric_card("Volume", f"{last.volume:,.0f}", "Latest reported volume")
        resolved = raw.attrs.get("resolved_symbol", symbol)
        st.caption(f"Data symbol: {resolved}")
        st.plotly_chart(make_price_chart(df, symbol), use_container_width=True)
        tab1, tab2 = st.tabs(["Technical indicators", "Historical data"])
        with tab1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df.date, y=df.rsi, name="RSI",
                line=dict(color="#35d7e8", width=2)
            ))
            fig.add_hline(y=70, line_dash="dash", line_color="#ff6685")
            fig.add_hline(y=30, line_dash="dash", line_color="#35d39a")
            fig.update_layout(
                template="plotly_dark", height=260, margin=dict(l=5, r=5, t=20, b=5),
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                df[["date", "close", "sma20", "sma50", "rsi", "macd", "volume"]].tail(20),
                use_container_width=True, hide_index=True
            )
        with tab2:
            st.dataframe(
                raw.tail(100).sort_values("date", ascending=False),
                use_container_width=True, hide_index=True
            )
    except Exception as exc:
        st.error(str(exc))


# ================================ AI PREDICTION ================================

def prediction_page():
    hero("AI prediction lab", "An educational model estimates the probability of the next session closing higher or lower.")
    col1, col2 = st.columns([1, 1])
    with col1:
        symbol_choice = st.selectbox("Choose NSE stock", all_nse_symbols(), index=all_nse_symbols().index("TCS"))
        custom_symbol = st.text_input("Or enter another symbol (optional)", "", key="prediction_custom_symbol")
        symbol_input = custom_symbol.strip() or symbol_choice
    with col2:
        period = st.selectbox("Training history", ["1y", "2y", "5y"], index=1)
    symbol = normalize_symbol(symbol_input)
    if st.button("Run AI analysis", type="primary"):
        with st.spinner("Downloading data and training the model..."):
            try:
                df = fetch_history(symbol, period, "1d")
                result, error = model_prediction(df)
                if error:
                    st.warning(error)
                else:
                    st.session_state.last_prediction = (symbol, result)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
    saved = st.session_state.get("last_prediction")
    if saved and saved[0] == symbol:
        result = saved[1]
        st.markdown(f"### Model outlook for {symbol}")
        a, b, c = st.columns(3)
        with a:
            metric_card("Bullish probability", f"{result['up']*100:.1f}%", "Estimated next-session direction")
        with b:
            metric_card("Bearish probability", f"{result['down']*100:.1f}%", "Estimated next-session direction")
        with c:
            accuracy = result["accuracy"]
            metric_card("Test accuracy", f"{accuracy*100:.1f}%" if math.isfinite(accuracy) else "—", "Historical holdout sample")
        st.subheader(f"Signal: {result['signal']}")
        st.progress(max(0, min(100, int(result["up"] * 100))))
        st.caption("Educational estimate only. It is not a guaranteed forecast or a buy/sell recommendation.")


# ================================ PORTFOLIO ================================

def portfolio_page(username):
    hero("Portfolio studio", "Track virtual positions, cost basis and estimated market value.")
    holdings = get_holdings(username)
    cash = get_wallet(username)
    rows = []
    market_value = 0.0
    cost_value = 0.0
    if not holdings.empty:
        for _, h in holdings.iterrows():
            price, _, _ = get_live_price(h.symbol)
            price = float(price) if price is not None else float(h.avg_price)
            qty, avg = float(h.quantity), float(h.avg_price)
            value, cost = qty * price, qty * avg
            market_value += value
            cost_value += cost
            rows.append({
                "Symbol": h.symbol, "Quantity": qty, "Average cost": avg,
                "Last price": price, "Market value": value, "P/L": value - cost
            })
    a, b, c = st.columns(3)
    with a:
        metric_card("Cash balance", format_inr(cash), "Virtual wallet")
    with b:
        metric_card("Holdings value", format_inr(market_value), "Latest available prices")
    with c:
        metric_card("Unrealized P/L", format_inr(market_value - cost_value), "Open positions",
                    "positive" if market_value >= cost_value else "negative")
    if rows:
        frame = pd.DataFrame(rows)
        st.dataframe(frame, use_container_width=True, hide_index=True)
        fig = px.pie(frame, names="Symbol", values="Market value", hole=.62)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=360
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Your portfolio is empty. Practice with a virtual BUY order in Paper Trading.")


# ================================ PAPER TRADING ================================

def paper_trading_page(username):
    hero("Paper trading desk", "Practice BUY and SELL orders with virtual money. No real broker order is placed.")
    with st.form("paper_order"):
        a, b, c = st.columns(3)
        with a:
            symbol_choice = st.selectbox("Choose NSE stock", all_nse_symbols(), index=all_nse_symbols().index("RELIANCE"))
            custom_symbol = st.text_input("Or enter another stock (optional)", "", key="paper_custom_symbol")
            symbol_input = custom_symbol.strip() or symbol_choice
        with b:
            side = st.selectbox("Order side", ["BUY", "SELL"])
        with c:
            quantity = st.number_input("Quantity", min_value=1.0, value=1.0, step=1.0)
        symbol = normalize_symbol(symbol_input)
        live_price, _, price_error = get_live_price(symbol) if symbol else (None, None, "Enter a symbol")
        price = st.number_input(
            "Execution price (₹)", min_value=0.01,
            value=float(live_price or 100.0), step=0.5
        )
        if live_price is None:
            st.caption("Live price unavailable; enter a paper execution price manually.")
        else:
            st.caption(f"Latest retrieved price: {format_inr(live_price)}")
        submitted = st.form_submit_button("Place virtual order", use_container_width=True)
    if submitted:
        ok, msg = place_order(username, symbol, side, float(quantity), float(price))
        (st.success if ok else st.error)(msg)
        if ok:
            st.rerun()
    st.markdown("### Order history")
    orders = get_orders(username)
    if orders.empty:
        st.caption("Your paper-trading orders will appear here.")
    else:
        st.dataframe(orders, use_container_width=True, hide_index=True)


# ================================ WATCHLIST ================================

def watchlist_page(username):
    hero("Watchlist", "Keep the stocks you follow in one focused workspace.")
    with st.form("watch_add"):
        choices = all_nse_symbols()
        symbol_choice = st.selectbox("Choose NSE stock", choices, index=choices.index("INFY"))
        symbol_custom = st.text_input("Or enter another symbol (optional)")
        symbol_input = symbol_custom.strip() or symbol_choice
        add = st.form_submit_button("Add to watchlist")
    if add and symbol_input.strip():
        symbol = normalize_symbol(symbol_input)
        add_watch(username, symbol)
        st.success(f"{symbol} added.")
        st.rerun()
    symbols = get_watchlist(username)
    if not symbols:
        st.info("Your watchlist is empty.")
        return
    rows = []
    for sym in symbols:
        price, df, error = get_live_price(sym)
        if price is None:
            rows.append({"Symbol": sym, "Last price": "Unavailable", "Change": "—"})
        else:
            prev = float(df.close.iloc[-2]) if len(df) > 1 else price
            change = (price / prev - 1) * 100 if prev else 0
            rows.append({"Symbol": sym, "Last price": format_inr(price), "Change": f"{change:+.2f}%"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    selected = st.selectbox("Remove a symbol", symbols)
    if st.button("Remove selected symbol"):
        remove_watch(username, selected)
        st.rerun()


# ================================ PRICE ALERTS ================================

def alerts_page(username):
    hero("Price alerts", "Create ABOVE or BELOW watch conditions for your selected symbols.")
    with st.form("new_alert"):
        a, b, c = st.columns(3)
        with a:
            choices = all_nse_symbols()
            symbol_choice = st.selectbox("Choose NSE stock", choices, index=choices.index("RELIANCE"))
            symbol_custom = st.text_input("Or enter another symbol (optional)")
            symbol = normalize_symbol(symbol_custom.strip() or symbol_choice)
        with b:
            condition = st.selectbox("Condition", ["ABOVE", "BELOW"])
        with c:
            target = st.number_input("Target price (₹)", min_value=0.01, value=1000.0, step=1.0)
        save = st.form_submit_button("Create alert")
    if save:
        add_alert(username, symbol, condition, target)
        st.success("Alert created.")
        st.rerun()
    alerts = get_alerts(username)
    if alerts.empty:
        st.caption("No price alerts configured.")
    else:
        st.dataframe(alerts, use_container_width=True, hide_index=True)
        for _, alert in alerts[alerts.active == 1].iterrows():
            price, _, _ = get_live_price(alert.symbol)
            if price is not None:
                hit = price >= alert.target if alert.condition == "ABOVE" else price <= alert.target
                if hit:
                    st.warning(
                        f"Condition met: {alert.symbol} is {format_inr(price)} "
                        f"({alert.condition} {format_inr(alert.target)})."
                    )


# ================================ TRADE HISTORY ================================

def trade_history_page(username):
    hero("Trade history", "Review every virtual order recorded in this application.")
    orders = get_orders(username, 1000)
    if orders.empty:
        st.info("No paper-trading activity yet.")
    else:
        st.dataframe(orders, use_container_width=True, hide_index=True)
        csv_data = orders.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download trade history CSV", csv_data,
            "stockpilot_trade_history.csv", "text/csv"
        )


# ================================ EXPANDED MARKET MODULES ================================

def all_nse_symbols():
    seen = set()
    result = []
    for group, symbols in NSE_UNIVERSE.items():
        for symbol in symbols:
            if symbol not in seen:
                seen.add(symbol)
                result.append(symbol)
    return result


def _load_market_snapshot(symbols, period="5d"):
    rows, errors = [], []
    for raw_symbol in symbols:
        symbol = normalize_symbol(raw_symbol)
        price, hist, error = get_live_price(symbol) if period == "5d" else _safe_history_price(symbol, period)
        if price is None or hist is None or hist.empty:
            errors.append(f"{symbol}: {error or 'No market data'}")
            continue
        prev = float(hist.close.iloc[-2]) if len(hist) > 1 else float(price)
        change = (float(price) / prev - 1) * 100 if prev else 0.0
        rows.append({"Symbol": symbol.replace(".NS", ""), "Price (₹)": float(price), "Change %": change, "Volume": float(hist.volume.iloc[-1]) if "volume" in hist else 0})
    return pd.DataFrame(rows), errors


def _safe_history_price(symbol, period):
    try:
        hist = fetch_history(symbol, period, "1d")
        return float(hist.close.iloc[-1]), hist, None
    except Exception as exc:
        return None, None, str(exc)


def live_market_page():
    hero("Live market monitor", "Refreshable NSE market watch. Yahoo Finance quotes can be delayed and are not exchange-direct streaming prices.")
    top = st.columns([1, 1, 2])
    market_categories = list(NSE_UNIVERSE.keys()) + ["All NSE tracked stocks", "Major Indices"]
    with top[0]:
        category = st.selectbox("Market segment", market_categories)
    with top[1]:
        if st.button("↻ Refresh quotes", type="primary", use_container_width=True, key="live_market_refresh"):
            st.cache_data.clear()
            st.rerun()
    with top[2]:
        st.caption(f"Last page refresh: {now_text()} · Source: Yahoo Finance / yfinance")
    if category == "Major Indices":
        symbols = list(INDEX_SYMBOLS.keys())
    elif category == "All NSE tracked stocks":
        symbols = all_nse_symbols()[:50]
    else:
        symbols = NSE_UNIVERSE[category]
    with st.spinner(f"Retrieving {len(symbols)} market quotes..."):
        rows, errors = _load_market_snapshot(symbols)
    if not rows.empty:
        rows = rows.sort_values("Change %", ascending=False)
        a,b,c = st.columns(3)
        with a: metric_card("Symbols loaded", str(len(rows)), f"of {len(symbols)} selected")
        with b: metric_card("Top gainer", rows.iloc[0]["Symbol"], f"{rows.iloc[0]['Change %']:+.2f}%")
        with c: metric_card("Top decliner", rows.iloc[-1]["Symbol"], f"{rows.iloc[-1]['Change %']:+.2f}%")
        st.dataframe(rows.style.format({"Price (₹)":"₹{:,.2f}","Change %":"{:+.2f}%","Volume":"{:,.0f}"}), use_container_width=True, hide_index=True)
        fig=px.bar(rows.head(15).sort_values("Change %"), x="Change %", y="Symbol", orientation="h", color="Change %", color_continuous_scale="RdYlGn", title="Top 15 movers in selected segment")
        fig.update_layout(template="plotly_dark",height=480,paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
    if errors:
        with st.expander(f"{len(errors)} symbols could not be loaded"):
            st.caption("A failed quote can mean a temporary Yahoo response, unsupported ticker, holiday or network issue. The rest of the market list continues loading.")
            for err in errors:
                st.write("• " + err)


def technical_analysis_page():
    hero("Technical analysis workstation", "Candlesticks, trend, momentum, volatility and volume indicators for supported symbols.")
    choices = all_nse_symbols()
    selected = st.selectbox("Choose NSE share", choices, index=choices.index("RELIANCE") if "RELIANCE" in choices else 0)
    period = st.selectbox("Analysis period", ["1mo","3mo","6mo","1y","2y","5y"], index=3, key="ta_period")
    try:
        raw=fetch_history(selected,period,"1d")
        df=add_indicators(raw)
        last=df.iloc[-1]
        a,b,c,d,e=st.columns(5)
        metric_card("Last close",format_inr(last.close),selected)
        metric_card("RSI 14",f"{last.rsi:.1f}","Oversold <30 · Overbought >70")
        metric_card("MACD",f"{last.macd:.2f}","Momentum")
        metric_card("ATR 14",format_inr(last.atr) if pd.notna(last.atr) else "—","Average true range")
        metric_card("Volatility",f"{last.volatility*100:.1f}%" if pd.notna(last.volatility) else "—","Annualised estimate")
        st.plotly_chart(make_price_chart(df,selected),use_container_width=True)
        tabs=st.tabs(["Momentum","Bollinger bands","Volume & data"])
        with tabs[0]:
            fig=go.Figure(); fig.add_trace(go.Scatter(x=df.date,y=df.rsi,name="RSI 14",line=dict(color="#35d7e8",width=2)))
            fig.add_hline(y=70,line_dash="dash",line_color="#ff6685"); fig.add_hline(y=30,line_dash="dash",line_color="#35d39a")
            fig.update_layout(template="plotly_dark",height=300,paper_bgcolor="rgba(0,0,0,0)",yaxis_range=[0,100])
            st.plotly_chart(fig,use_container_width=True)
            macd=go.Figure(); macd.add_trace(go.Scatter(x=df.date,y=df.macd,name="MACD")); macd.add_trace(go.Scatter(x=df.date,y=df.signal,name="Signal")); macd.update_layout(template="plotly_dark",height=280,paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(macd,use_container_width=True)
        with tabs[1]:
            fig=go.Figure(); fig.add_trace(go.Scatter(x=df.date,y=df.bb_upper,name="Upper band",line=dict(dash="dot"))); fig.add_trace(go.Scatter(x=df.date,y=df.bb_mid,name="Middle band")); fig.add_trace(go.Scatter(x=df.date,y=df.bb_lower,name="Lower band",fill="tonexty")); fig.add_trace(go.Scatter(x=df.date,y=df.close,name="Close")); fig.update_layout(template="plotly_dark",height=380,paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig,use_container_width=True)
        with tabs[2]:
            st.dataframe(df.tail(100).sort_values("date",ascending=False),use_container_width=True,hide_index=True)
            st.download_button("Download indicator data CSV",df.to_csv(index=False).encode(),f"{selected}_indicators.csv","text/csv")
    except Exception as exc:
        st.error(f"Technical analysis could not load {selected}: {exc}")


def market_scanner_page():
    hero("NSE market scanner", "Scan a broad tracked universe for momentum, trend alignment and unusual volume.")
    group=st.selectbox("Universe",list(NSE_UNIVERSE.keys())+["All NSE tracked stocks"],key="scanner_universe")
    max_scan=st.slider("Maximum symbols to scan",10,60,25,5)
    if st.button("Run market scan",type="primary"):
        symbols=all_nse_symbols() if group=="All NSE tracked stocks" else NSE_UNIVERSE[group]
        symbols=symbols[:max_scan]
        results=[]; failures=[]
        bar=st.progress(0)
        for i,sym in enumerate(symbols):
            price,hist,err=_safe_history_price(sym,"6mo")
            if hist is not None and len(hist)>=55:
                ind=add_indicators(hist); z=ind.iloc[-1]
                score=0
                score += 1 if z.close>z.sma20 else -1
                score += 1 if z.sma20>z.sma50 else -1
                score += 1 if z.macd>z.signal else -1
                score += 1 if z.rsi<70 and z.rsi>50 else (-1 if z.rsi>70 or z.rsi<30 else 0)
                results.append({"Symbol":sym,"Price":price,"Change %":(hist.close.iloc[-1]/hist.close.iloc[-2]-1)*100,"RSI":z.rsi,"MACD trend":"Bullish" if z.macd>z.signal else "Bearish","Volume ratio":z.volume_ratio,"Score":score,"Setup":"Bullish" if score>=2 else ("Bearish" if score<=-2 else "Mixed")})
            elif err: failures.append(f"{sym}: {err}")
            bar.progress((i+1)/len(symbols))
        if results:
            out=pd.DataFrame(results).sort_values("Score",ascending=False)
            st.dataframe(out.style.format({"Price":"₹{:,.2f}","Change %":"{:+.2f}%","RSI":"{:.1f}","Volume ratio":"{:.2f}x"}),use_container_width=True,hide_index=True)
            st.caption("Scanner scores are rule-based research filters, not validated trading recommendations.")
            st.download_button("Download scan results",out.to_csv(index=False).encode(),"stockpilot_market_scan.csv","text/csv")
        else: st.warning("No symbols returned enough clean history for scanning.")
        if failures:
            with st.expander(f"Unavailable symbols ({len(failures)})"):
                st.write("\n".join(failures))


def trading_signals_page():
    hero("Trading signals desk", "A focused single-stock decision brief. The technical workstation contains the full charts and indicator history.")
    symbols = all_nse_symbols()
    selected = st.selectbox("Select stock for signal review", symbols, key="signal_symbol")
    try:
        df = add_indicators(fetch_history(selected, "1y", "1d"))
        last = df.iloc[-1]
        checks = [
            ("Price above 20-session average", bool(last.close > last.sma20), "Trend confirmation"),
            ("20-session average above 50-session", bool(last.sma20 > last.sma50), "Medium-term alignment"),
            ("MACD above signal line", bool(last.macd > last.signal), "Momentum confirmation"),
            ("RSI in constructive zone (50–70)", bool(50 < last.rsi < 70), "Momentum strength"),
        ]
        bullish = sum(1 for _, passed, _ in checks if passed)
        bearish = sum(1 for _, passed, _ in checks if not passed)
        signal = "BULLISH SETUP" if bullish >= 3 else ("BEARISH / WEAK SETUP" if bullish <= 1 else "MIXED CONDITIONS")
        signal_class = "positive" if bullish >= 3 else ("negative" if bullish <= 1 else "")
        st.markdown(
            f'<div class="equity-panel"><div class="metric-label">RULE-BASED SIGNAL · {selected}</div>'
            f'<div class="equity-value {signal_class}">{signal}</div>'
            f'<div class="equity-foot">{bullish} of 4 bullish conditions currently pass · not a forecast</div></div>',
            unsafe_allow_html=True,
        )
        a, b, c = st.columns(3)
        with a: metric_card("Conditions passed", f"{bullish}/4", "Trend and momentum rules")
        with b: metric_card("Latest RSI", f"{last.rsi:.1f}", "14-session momentum")
        with c: metric_card("Volume activity", f"{last.volume_ratio:.2f}x" if pd.notna(last.volume_ratio) else "—", "Versus 20-session average")
        st.markdown("### Signal evidence")
        evidence = pd.DataFrame([{"Rule": name, "Status": "PASS" if passed else "NOT MET", "Interpretation": note} for name, passed, note in checks])
        st.dataframe(evidence, use_container_width=True, hide_index=True)
        st.caption("This page provides a compact rule summary only. Use Technical Analysis for candlesticks, RSI/MACD charts, Bollinger bands and downloadable indicator history.")
    except Exception as exc:
        st.error(f"Signal calculation failed: {exc}")


def risk_management_page(username):
    hero("Risk & exposure monitor", "Measure concentration, cash reserve and portfolio allocation without repeating the portfolio valuation table.")
    holdings = get_holdings(username)
    cash = float(get_wallet(username))
    exposure_rows = []
    total_market_value = 0.0
    for _, holding in holdings.iterrows():
        symbol = str(holding.symbol)
        quantity = float(holding.quantity)
        average = float(holding.avg_price)
        latest, _, error = get_live_price(symbol)
        mark = float(latest) if latest is not None else average
        value = quantity * mark
        total_market_value += value
        exposure_rows.append({
            "Symbol": symbol.replace(".NS", ""),
            "Market exposure": value,
            "Portfolio weight %": 0.0,
            "Price source": "Latest quote" if latest is not None else "Average-cost fallback",
        })
    account_value = cash + total_market_value
    for row in exposure_rows:
        row["Portfolio weight %"] = (row["Market exposure"] / account_value * 100) if account_value else 0.0
    cash_weight = cash / account_value * 100 if account_value else 100.0
    weights = [row["Portfolio weight %"] for row in exposure_rows]
    largest_weight = max(weights) if weights else 0.0
    concentration_index = sum((weight / 100.0) ** 2 for weight in weights)
    a, b, c = st.columns(3)
    with a: metric_card("Cash reserve", f"{cash_weight:.1f}%", "Share of total virtual equity")
    with b: metric_card("Largest position", f"{largest_weight:.1f}%", "Single-symbol concentration")
    with c: metric_card("Concentration index", f"{concentration_index:.3f}", "Sum of squared position weights")
    st.markdown("### Exposure distribution")
    if exposure_rows:
        exposure = pd.DataFrame(exposure_rows).sort_values("Market exposure", ascending=False)
        left, right = st.columns([1.25, 1], gap="large")
        with left:
            fig = px.bar(exposure, x="Portfolio weight %", y="Symbol", orientation="h",
                         color="Portfolio weight %", color_continuous_scale="Tealgrn",
                         title="Position weight in virtual equity")
            fig.update_layout(template="plotly_dark", height=360, paper_bgcolor="rgba(0,0,0,0)",
                              coloraxis_showscale=False, margin=dict(l=5, r=5, t=35, b=5))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.dataframe(exposure.style.format({"Market exposure": "₹{:,.2f}", "Portfolio weight %": "{:.2f}%"}),
                         use_container_width=True, hide_index=True, height=360)
    else:
        st.info("No open positions. Exposure analysis will appear after your first virtual BUY order.")
    st.markdown("### Risk controls checklist")
    st.markdown("- Set a maximum position size before entering a virtual trade\n- Check sector overlap as well as individual-stock weights\n- Keep a cash reserve for flexibility\n- Treat stop-loss values as planning references, not guaranteed execution prices")
    alerts = get_alerts(username)
    active_alerts = int((alerts["active"] == 1).sum()) if not alerts.empty and "active" in alerts else 0
    st.caption(f"Active price alerts configured: {active_alerts}. Manage their target levels in Price Alerts.")


def advanced_trading_page(username):
    hero("Advanced order planner", "Calculate position size from a risk budget, stop level and target before submitting a virtual order.")
    cash = float(get_wallet(username))
    st.markdown("### Risk-based order construction")
    with st.form("advanced_order_planner"):
        left, right = st.columns(2)
        with left:
            symbol = st.selectbox("NSE stock", all_nse_symbols(), key="advanced_symbol")
            side = st.selectbox("Direction", ["BUY", "SELL"], key="advanced_side")
            entry = st.number_input("Planned entry price (₹)", min_value=0.01, value=100.0, step=0.5, key="advanced_entry")
            stop = st.number_input("Stop-loss reference (₹)", min_value=0.01, value=95.0, step=0.5, key="advanced_stop")
        with right:
            target = st.number_input("Target reference (₹)", min_value=0.01, value=110.0, step=0.5, key="advanced_target")
            risk_pct = st.slider("Virtual capital risk budget (%)", 0.25, 5.0, 1.0, 0.25, key="advanced_risk_pct")
            submit = st.form_submit_button("Calculate & place virtual order", type="primary", use_container_width=True)
    risk_per_share = abs(float(entry) - float(stop))
    risk_budget = cash * float(risk_pct) / 100.0
    quantity = int(risk_budget / risk_per_share) if risk_per_share > 0 else 0
    exposure = quantity * float(entry)
    reward_per_share = abs(float(target) - float(entry))
    reward_risk = reward_per_share / risk_per_share if risk_per_share > 0 else 0.0
    levels_valid = (float(stop) < float(entry) < float(target)) if side == "BUY" else (float(target) < float(entry) < float(stop))
    funding_valid = side == "SELL" or exposure <= cash
    a, b, c, d = st.columns(4)
    with a: metric_card("Risk budget", format_inr(risk_budget), f"{risk_pct:.2f}% of available cash")
    with b: metric_card("Suggested quantity", f"{quantity:,}", "Whole shares from risk budget")
    with c: metric_card("Estimated exposure", format_inr(exposure), "Entry × suggested quantity")
    with d: metric_card("Reward / risk", f"{reward_risk:.2f}R", "Based on entered target and stop")
    if risk_per_share <= 0:
        st.warning("Entry and stop-loss must be different prices.")
    elif not levels_valid:
        st.warning("For BUY: stop must be below entry and target above it. For SELL: target must be below entry and stop above it.")
    elif quantity <= 0:
        st.warning("Risk budget is too small for one share at the selected stop distance.")
    elif not funding_valid:
        st.warning("Suggested BUY quantity exceeds available virtual cash. Reduce the risk budget or choose a lower-priced stock.")
    if submit:
        if risk_per_share <= 0 or not levels_valid or quantity <= 0 or not funding_valid:
            st.error("Order was not placed. Correct the risk sizing inputs above.")
        else:
            ok, message = place_order(username, normalize_symbol(symbol), side, float(quantity), float(entry))
            (st.success if ok else st.error)(message)
            if ok:
                st.session_state["advanced_last_plan"] = {"symbol": symbol, "side": side, "quantity": quantity, "entry": entry, "stop": stop, "target": target, "risk": risk_budget, "rr": reward_risk}
                st.rerun()
    st.markdown("### Planning guardrails")
    st.caption("This is a virtual position-sizing aid. It does not submit broker orders, guarantee stop execution, or account for fees, slippage, taxes or gaps.")
    plan = st.session_state.get("advanced_last_plan")
    if plan:
        st.markdown("#### Last calculated order")
        st.write(f"{plan['side']} {plan['quantity']} {plan['symbol']} · entry {format_inr(plan['entry'])} · stop {format_inr(plan['stop'])} · target {format_inr(plan['target'])}")


def backtesting_page():
    hero("Strategy backtester", "Simple historical moving-average crossover simulation. Educational only; excludes fees, slippage and taxes.")
    symbols=all_nse_symbols(); sym=st.selectbox("Stock",symbols,key="bt_symbol")
    period=st.selectbox("History",["1y","2y","5y"],index=1,key="bt_period")
    fast=st.slider("Fast SMA",5,40,20); slow=st.slider("Slow SMA",30,150,50)
    if fast>=slow: st.warning("Fast SMA must be smaller than slow SMA."); return
    if st.button("Run backtest",type="primary"):
        try:
            df=fetch_history(sym,period,"1d").copy(); df["fast"]=df.close.rolling(fast).mean(); df["slow"]=df.close.rolling(slow).mean()
            df["position"]=(df.fast>df.slow).astype(int); df["strategy_return"]=df.close.pct_change().fillna(0)*df.position.shift(1).fillna(0); df["buy_hold_return"]=df.close.pct_change().fillna(0)
            df["strategy_equity"]=(1+df.strategy_return).cumprod()*100000; df["buy_hold_equity"]=(1+df.buy_hold_return).cumprod()*100000
            st.session_state.backtest_df=df
            st.session_state.backtest_stats={"Strategy return %":(df.strategy_equity.iloc[-1]/100000-1)*100,"Buy & hold return %":(df.buy_hold_equity.iloc[-1]/100000-1)*100,"Trades / position changes":int(df.position.diff().abs().fillna(0).sum())}
        except Exception as exc: st.error(f"Backtest failed: {exc}")
    if "backtest_df" in st.session_state:
        df=st.session_state.backtest_df; stats=st.session_state.backtest_stats
        a,b,c=st.columns(3)
        with a: metric_card("Strategy return",f"{stats['Strategy return %']:+.2f}%")
        with b: metric_card("Buy & hold",f"{stats['Buy & hold return %']:+.2f}%")
        with c: metric_card("Position changes",str(stats["Trades / position changes"]))
        fig=go.Figure(); fig.add_trace(go.Scatter(x=df.date,y=df.strategy_equity,name="SMA strategy")); fig.add_trace(go.Scatter(x=df.date,y=df.buy_hold_equity,name="Buy & hold")); fig.update_layout(template="plotly_dark",height=380,paper_bgcolor="rgba(0,0,0,0)"); st.plotly_chart(fig,use_container_width=True)
        st.caption("Past simulated performance does not predict future results. This backtest is simplified and not execution-realistic.")


def strategy_builder_page():
    hero("Strategy builder", "Explore a basic indicator rule and inspect how it would have signalled historically.")
    symbols=all_nse_symbols(); sym=st.selectbox("Symbol",symbols,key="strategy_symbol")
    rule=st.selectbox("Rule",["RSI below 30: oversold watch","RSI above 70: overbought watch","MACD crosses above signal","Close crosses above SMA20"])
    try:
        df=add_indicators(fetch_history(sym,"1y","1d"))
        if rule.startswith("RSI below"): df["rule_hit"]=df.rsi<30
        elif rule.startswith("RSI above"): df["rule_hit"]=df.rsi>70
        elif rule.startswith("MACD"): df["rule_hit"]=(df.macd>df.signal)&(df.macd.shift(1)<=df.signal.shift(1))
        else: df["rule_hit"]=(df.close>df.sma20)&(df.close.shift(1)<=df.sma20.shift(1))
        hits=df[df.rule_hit.fillna(False)]
        st.metric("Historical rule matches",len(hits))
        st.dataframe(hits[["date","close","rsi","macd","signal","sma20"]].tail(30),use_container_width=True,hide_index=True)
        st.caption("This is a rule exploration tool, not an automated order system.")
    except Exception as exc: st.error(f"Could not build strategy view: {exc}")


def market_news_page():
    hero("Market news feed", "Company headlines when Yahoo Finance provides them. News availability varies by symbol and region.")
    sym=st.selectbox("Company",all_nse_symbols(),key="news_symbol")
    if st.button("Load company headlines"):
        if yf is None: st.error("Install yfinance to load headlines."); return
        try:
            news=yf.Ticker(normalize_symbol(sym)).news
            if not news: st.info("No headlines were returned for this symbol.")
            for item in news[:15]:
                content=item.get("content",item)
                headline=content.get("title") or item.get("title") or "Untitled headline"
                provider=content.get("provider",{}).get("displayName","") if isinstance(content.get("provider"),dict) else ""
                link=content.get("canonicalUrl",{}).get("url") if isinstance(content.get("canonicalUrl"),dict) else item.get("link")
                st.markdown(f"**{headline}**")
                if provider: st.caption(provider)
                if link: st.markdown(f"[Open article]({link})")
                st.divider()
        except Exception as exc: st.warning(f"News could not be retrieved: {exc}")


# ================================ REAL PAYMENTS ================================

# Change these display prices to match the subscription plans you actually sell.
# Amounts are in INR; Razorpay API requests always use paise.
SUBSCRIPTION_PLANS = {
    "pro_monthly": {"name": "StockPilot Pro · 30 days", "amount": 499, "days": 30},
    "elite_monthly": {"name": "StockPilot Elite · 30 days", "amount": 999, "days": 30},
}


def razorpay_credentials():
    """Read credentials from Streamlit secrets first, then environment variables."""
    key_id = os.getenv("RAZORPAY_KEY_ID", "").strip()
    key_secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
    try:
        key_id = str(st.secrets.get("RAZORPAY_KEY_ID", key_id)).strip()
        key_secret = str(st.secrets.get("RAZORPAY_KEY_SECRET", key_secret)).strip()
    except Exception:
        pass
    return key_id, key_secret


def razorpay_request(method, endpoint, payload=None, params=None):
    if not REQUESTS_AVAILABLE:
        raise RuntimeError("The requests package is missing. Run: py -m pip install requests")
    key_id, key_secret = razorpay_credentials()
    if not key_id or not key_secret:
        raise RuntimeError("Razorpay is not configured. Add RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET to Streamlit secrets or environment variables.")
    response = requests.request(
        method=method.upper(),
        url="https://api.razorpay.com/v1/" + endpoint.lstrip("/"),
        auth=(key_id, key_secret),
        json=payload,
        params=params,
        timeout=25,
    )
    try:
        body = response.json()
    except Exception:
        body = {}
    if not response.ok:
        detail = body.get("error", {}).get("description") or body.get("message") or f"Razorpay returned HTTP {response.status_code}."
        raise RuntimeError(str(detail))
    return body


def create_razorpay_upi_qr(username, purpose, amount_rupees, plan_code=None):
    """Create a single-use, fixed-amount UPI QR and persist its ownership."""
    amount_paise = int(round(float(amount_rupees) * 100))
    if amount_paise < 10000 or amount_paise > 10000000:
        raise ValueError("Payment amount must be between ₹100 and ₹1,00,000.")
    reference = "sp_" + secrets.token_hex(10)
    payload = {
        "type": "upi_qr",
        "name": "StockPilot AI payment",
        "usage": "single_use",
        "fixed_amount": True,
        "payment_amount": amount_paise,
        "description": "StockPilot AI " + ("wallet top-up" if purpose == "wallet" else "subscription"),
        "close_by": int(time.time()) + 1800,
        "notes": {
            "app": "StockPilot AI",
            "username": username[:50],
            "reference": reference,
            "purpose": purpose,
            "plan_code": plan_code or "none",
        },
    }
    result = razorpay_request("POST", "payments/qr_codes", payload=payload)
    qr_id = result.get("id")
    if not qr_id:
        raise RuntimeError("Razorpay did not return a QR code ID.")
    with connect() as conn:
        conn.execute(
            """INSERT INTO sp_payments
            (username,razorpay_qr_id,purpose,amount_paise,currency,status,plan_code,qr_image_url,short_url,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (username, qr_id, purpose, amount_paise, "INR", "created", plan_code,
             result.get("image_url"), result.get("short_url") or result.get("image_url"), now_text()),
        )
    return qr_id


def get_user_payments(username, limit=20):
    with connect() as conn:
        rows = conn.execute(
            """SELECT id,razorpay_qr_id,purpose,amount_paise,currency,status,plan_code,
                      qr_image_url,short_url,razorpay_payment_id,created_at,paid_at
               FROM sp_payments WHERE username=? ORDER BY id DESC LIMIT ?""",
            (username, int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def get_active_subscription(username):
    now = now_text()
    with connect() as conn:
        row = conn.execute(
            """SELECT plan_code,plan_name,amount_paise,starts_at,expires_at
               FROM sp_subscriptions WHERE username=? AND status='active' AND expires_at>=?
               ORDER BY expires_at DESC LIMIT 1""",
            (username, now),
        ).fetchone()
    return dict(row) if row else None


def verify_and_apply_qr_payment(username, qr_id):
    """Fetch payment state directly from Razorpay and apply a payment once only."""
    with connect() as conn:
        local = conn.execute(
            "SELECT * FROM sp_payments WHERE username=? AND razorpay_qr_id=?",
            (username, qr_id),
        ).fetchone()
    if not local:
        raise ValueError("This payment QR does not belong to the signed-in account.")
    if local["status"] == "paid":
        return True, "This payment has already been verified and applied."
    result = razorpay_request("GET", f"payments/qr_codes/{qr_id}/payments", params={"count": 100})
    items = result.get("items", [])
    matching = [p for p in items if p.get("status") == "captured" and p.get("captured") is True]
    matching = [p for p in matching if int(p.get("amount", -1)) == int(local["amount_paise"])
                and p.get("currency") == "INR" and p.get("method") == "upi"]
    if not matching:
        return False, "No captured UPI payment for the exact amount has been found yet. If you just paid, wait a few seconds and verify again."
    payment = matching[-1]
    payment_id = payment.get("id")
    if not payment_id:
        return False, "Razorpay returned a captured payment without a payment ID. Contact support before retrying."
    paid_at = now_text()
    with connect() as conn:
        # The status transition and the wallet/subscription mutation share one transaction.
        current = conn.execute(
            "SELECT * FROM sp_payments WHERE username=? AND razorpay_qr_id=?",
            (username, qr_id),
        ).fetchone()
        if not current:
            raise ValueError("Payment record not found.")
        if current["status"] == "paid":
            return True, "This payment has already been verified and applied."
        duplicate = conn.execute(
            "SELECT id FROM sp_payments WHERE razorpay_payment_id=? AND id<>?",
            (payment_id, current["id"]),
        ).fetchone()
        if duplicate:
            raise RuntimeError("This Razorpay payment ID has already been applied to another record.")
        applied = conn.execute(
            "UPDATE sp_payments SET status='paid',razorpay_payment_id=?,paid_at=? WHERE id=? AND status<>'paid'",
            (payment_id, paid_at, current["id"]),
        )
        if applied.rowcount != 1:
            return True, "This payment was already applied by another verification request."
        if current["purpose"] == "wallet":
            conn.execute(
                "INSERT OR IGNORE INTO sp_wallets(username,cash,updated_at) VALUES(?,?,?)",
                (username, STARTING_CASH, paid_at),
            )
            conn.execute(
                "UPDATE sp_wallets SET cash=cash+?,updated_at=? WHERE username=?",
                (int(current["amount_paise"]) / 100.0, paid_at, username),
            )
        elif current["purpose"] == "subscription":
            plan = SUBSCRIPTION_PLANS.get(current["plan_code"])
            if not plan:
                raise RuntimeError("The subscription plan attached to this payment is no longer configured. Contact support; the payment is recorded for reconciliation.")
            existing = conn.execute(
                "SELECT expires_at FROM sp_subscriptions WHERE username=? AND status='active' ORDER BY expires_at DESC LIMIT 1",
                (username,),
            ).fetchone()
            now = datetime.now()
            if existing:
                try:
                    previous_expiry = datetime.strptime(existing["expires_at"], "%Y-%m-%d %H:%M:%S")
                    if previous_expiry > now:
                        now = previous_expiry
                except Exception:
                    pass
            expiry = now + timedelta(days=int(plan["days"]))
            conn.execute(
                "INSERT INTO sp_subscriptions(username,plan_code,plan_name,amount_paise,starts_at,expires_at,status,payment_id,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (username, current["plan_code"], plan["name"], current["amount_paise"],
                 now.strftime("%Y-%m-%d %H:%M:%S"), expiry.strftime("%Y-%m-%d %H:%M:%S"),
                 "active", current["id"], paid_at),
            )
        else:
            raise RuntimeError("Unsupported payment purpose.")
    return True, "Payment verified with Razorpay and applied successfully."


def payments_page(username):
    hero("Payments & membership", "Secure UPI payments for paper-wallet credits and StockPilot subscriptions.")
    key_id, key_secret = razorpay_credentials()
    configured = bool(key_id and key_secret and REQUESTS_AVAILABLE)
    active = get_active_subscription(username)
    wallet = float(get_wallet(username))
    left, right = st.columns(2)
    with left:
        metric_card("Paper-trading cash", format_inr(wallet), "Virtual buying power · not withdrawable")
    with right:
        if active:
            metric_card("Membership", active["plan_name"], f"Valid until {active['expires_at']}")
        else:
            metric_card("Membership", "Free", "No active paid subscription")
    if not configured:
        st.warning("Live payments are not configured yet. Add your Razorpay API key ID and key secret in Streamlit secrets or environment variables. Never paste secret keys into this chat or commit them to GitHub.")
    st.markdown("### 1 · Add paper-trading credits")
    st.caption("A real UPI payment is collected by your Razorpay merchant account. After server-side verification, the same amount is added only as non-withdrawable virtual paper-trading buying power. It is not a brokerage deposit or investment balance.")
    with st.form("sp_wallet_topup_form"):
        topup = st.number_input("Top-up amount (₹)", min_value=100, max_value=100000, value=500, step=100)
        make_topup = st.form_submit_button("Generate secure UPI QR", use_container_width=True, disabled=not configured)
    if make_topup:
        try:
            qr_id = create_razorpay_upi_qr(username, "wallet", float(topup))
            st.session_state["sp_last_payment_qr"] = qr_id
            st.success("Your single-use payment QR is ready.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not create payment QR: {exc}")
    st.markdown("### 2 · Choose a StockPilot subscription")
    plan_cols = st.columns(len(SUBSCRIPTION_PLANS))
    for (plan_code, plan), col in zip(SUBSCRIPTION_PLANS.items(), plan_cols):
        with col:
            st.markdown(f"#### {plan['name']}")
            st.markdown(f"<div class='glass'><div class='metric-label'>30-day membership</div><div class='metric-value'>{format_inr(plan['amount'])}</div><div class='metric-note'>One-time UPI payment</div></div>", unsafe_allow_html=True)
            if st.button(f"Pay ₹{plan['amount']} · Generate QR", key=f"buy_{plan_code}", use_container_width=True, disabled=not configured):
                try:
                    qr_id = create_razorpay_upi_qr(username, "subscription", plan["amount"], plan_code)
                    st.session_state["sp_last_payment_qr"] = qr_id
                    st.success("Subscription payment QR created.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not create subscription QR: {exc}")
    st.markdown("### 3 · Scan and verify payment")
    payments = get_user_payments(username, 30)
    pending = [item for item in payments if item["status"] != "paid"]
    selected_qr = st.session_state.get("sp_last_payment_qr")
    selected = next((item for item in pending if item["razorpay_qr_id"] == selected_qr), None)
    if selected is None and pending:
        selected = pending[0]
    if selected:
        st.info(f"Pending {selected['purpose']} payment · {format_inr(selected['amount_paise']/100)} · QR expires according to Razorpay's 30-minute close window.")
        if selected.get("qr_image_url"):
            try:
                st.image(selected["qr_image_url"], caption="Scan with any supported UPI app", width=260)
            except Exception:
                pass
        if selected.get("short_url"):
            st.markdown(f"[Open Razorpay QR / payment link]({selected['short_url']})")
        if st.button("I have paid · Verify with Razorpay", key=f"verify_{selected['id']}", type="primary", disabled=not configured):
            try:
                ok, message = verify_and_apply_qr_payment(username, selected["razorpay_qr_id"])
                (st.success if ok else st.warning)(message)
                if ok:
                    st.session_state.pop("sp_last_payment_qr", None)
                    st.rerun()
            except Exception as exc:
                st.error(f"Payment verification failed: {exc}")
    elif not payments:
        st.caption("No payment attempts yet. Generate a QR above to begin.")
    st.markdown("### Payment history")
    if payments:
        history = pd.DataFrame([{
            "Created": x["created_at"], "Purpose": x["purpose"].title(),
            "Amount": format_inr(x["amount_paise"] / 100), "Status": x["status"].upper(),
            "Razorpay QR": x["razorpay_qr_id"], "Payment ID": x["razorpay_payment_id"] or "—",
            "Paid at": x["paid_at"] or "—",
        } for x in payments])
        st.dataframe(history, use_container_width=True, hide_index=True)
    st.warning("Important: Razorpay QR Codes must be enabled for your merchant account. The app verifies captured UPI payments against Razorpay's API before crediting anything. A successful payment is not a broker deposit, does not place stock orders, and does not create withdrawable funds. Subscription status is recorded here; premium feature access must be connected to individual features separately.")


# ============================ PERSONAL EMI PAYMENTS ============================

def _emi_setting(name, default=""):
    """Read public display configuration from Streamlit secrets or environment."""
    try:
        value = st.secrets.get(name, default)
        if value not in (None, ""):
            return str(value).strip()
    except Exception:
        pass
    return str(os.getenv(name, default)).strip()


def _emi_is_owner(username):
    configured_owner = _emi_setting("PERSONAL_EMI_OWNER_USERNAME")
    return bool(configured_owner and hmac.compare_digest(str(username), configured_owner))


def _emi_upi_id():
    return _emi_setting("PERSONAL_UPI_ID")


def _emi_payee_name():
    return _emi_setting("PERSONAL_UPI_PAYEE_NAME", "Personal EMI collection")


def _emi_due_date(start_date, installment_number, due_day):
    year = start_date.year + (start_date.month - 1 + installment_number - 1) // 12
    month = (start_date.month - 1 + installment_number - 1) % 12 + 1
    # Clamp due day for short months (e.g. 31st -> last day of February).
    if month == 12:
        next_month = datetime(year + 1, 1, 1)
    else:
        next_month = datetime(year, month + 1, 1)
    last_day = (next_month - timedelta(days=1)).day
    return datetime(year, month, min(int(due_day), last_day)).date()


def _emi_customers(owner_username, linked_username=None):
    with connect() as conn:
        if linked_username is None:
            rows = conn.execute(
                "SELECT * FROM sp_emi_customers WHERE owner_username=? ORDER BY customer_name",
                (owner_username,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM sp_emi_customers WHERE owner_username=? AND linked_username=? ORDER BY customer_name",
                (owner_username, linked_username),
            ).fetchall()
    return [dict(r) for r in rows]


def _emi_schedules(owner_username, customer_id=None):
    with connect() as conn:
        sql = "SELECT s.*,c.customer_name FROM sp_emi_schedules s JOIN sp_emi_customers c ON c.id=s.customer_id WHERE s.owner_username=?"
        args = [owner_username]
        if customer_id is not None:
            sql += " AND s.customer_id=?"
            args.append(int(customer_id))
        sql += " ORDER BY s.id DESC"
        rows = conn.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def _emi_verified_total(schedule_id, installment_number):
    with connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(amount),0) AS paid FROM sp_emi_payments WHERE schedule_id=? AND installment_number=? AND status='verified'",
            (int(schedule_id), int(installment_number)),
        ).fetchone()
    return float(row["paid"] or 0)


def _emi_payment_rows(owner_username, customer_id=None, status=None, limit=300):
    sql = """SELECT p.*,c.customer_name,s.title AS schedule_title
             FROM sp_emi_payments p JOIN sp_emi_customers c ON c.id=p.customer_id
             LEFT JOIN sp_emi_schedules s ON s.id=p.schedule_id
             WHERE p.owner_username=?"""
    args = [owner_username]
    if customer_id is not None:
        sql += " AND p.customer_id=?"; args.append(int(customer_id))
    if status and status != "All":
        sql += " AND p.status=?"; args.append(status.lower())
    sql += " ORDER BY p.id DESC LIMIT ?"; args.append(int(limit))
    with connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def _emi_make_upi_uri(amount, note):
    upi = _emi_upi_id()
    if not upi:
        return ""
    parts = [f"pa={quote(upi, safe='@.-_')}", f"pn={quote(_emi_payee_name())}", "cu=INR"]
    if amount and float(amount) > 0:
        parts.append(f"am={float(amount):.2f}")
    if note:
        parts.append(f"tn={quote(str(note)[:80])}")
    return "upi://pay?" + "&".join(parts)


def _emi_qr_bytes(uri):
    if not (QR_AVAILABLE and uri):
        return None
    qr = qrcode.QRCode(version=None, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=8, border=3)
    qr.add_data(uri); qr.make(fit=True)
    image = qr.make_image(fill_color="#101827", back_color="white")
    buffer = BytesIO(); image.save(buffer, format="PNG")
    return buffer.getvalue()


def _emi_add_payment(owner_username, customer_id, payer_username, amount, utr, payment_type, schedule_id=None, installment_number=None):
    amount = round(float(amount), 2)
    utr = str(utr or "").strip()
    if amount <= 0:
        raise ValueError("Enter a payment amount greater than zero.")
    if not utr or len(utr) < 6 or len(utr) > 80:
        raise ValueError("Enter the UTR / transaction reference (6–80 characters).")
    with connect() as conn:
        customer = conn.execute(
            "SELECT id FROM sp_emi_customers WHERE id=? AND owner_username=?",
            (int(customer_id), owner_username),
        ).fetchone()
        if not customer:
            raise ValueError("Customer record not found.")
        if schedule_id is not None:
            schedule = conn.execute(
                "SELECT id,customer_id FROM sp_emi_schedules WHERE id=? AND owner_username=?",
                (int(schedule_id), owner_username),
            ).fetchone()
            if not schedule or int(schedule["customer_id"]) != int(customer_id):
                raise ValueError("The selected EMI schedule does not belong to this customer.")
        conn.execute(
            "INSERT INTO sp_emi_payments(owner_username,customer_id,schedule_id,installment_number,payer_username,payment_type,amount,utr,status,submitted_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (owner_username, int(customer_id), int(schedule_id) if schedule_id else None,
             int(installment_number) if installment_number else None, payer_username,
             payment_type, amount, utr, "submitted", now_text()),
        )


def _emi_review_payment(owner_username, payment_id, new_status, reviewer, note=""):
    if new_status not in ("verified", "rejected"):
        raise ValueError("Invalid review status.")
    with connect() as conn:
        cur = conn.execute(
            "UPDATE sp_emi_payments SET status=?,verified_at=?,verified_by=?,owner_note=? WHERE id=? AND owner_username=? AND status='submitted'",
            (new_status, now_text(), reviewer, str(note)[:500], int(payment_id), owner_username),
        )
        if cur.rowcount != 1:
            raise ValueError("Payment is no longer pending review or was not found.")


def _emi_receipt_text(row):
    return (
        "STOCKPILOT AI — PERSONAL EMI PAYMENT RECEIPT\
"
        "=============================================\
"
        f"Receipt ID: EMI-{row['id']}\
"
        f"Customer: {row['customer_name']}\
"
        f"Payment type: {row['payment_type'].title()}\
"
        f"EMI plan: {row.get('schedule_title') or 'Custom payment'}\
"
        f"Installment: {row.get('installment_number') or '—'}\
"
        f"Amount: ₹{float(row['amount']):,.2f}\
"
        f"UTR: {row['utr']}\
"
        f"Status: {row['status'].upper()}\
"
        f"Submitted: {row['submitted_at']}\
"
        f"Verified: {row.get('verified_at') or 'Not verified'}\
"
        f"Verified by: {row.get('verified_by') or '—'}\
\
"
        "This receipt records the application's manual review status. Keep your original PhonePe transaction confirmation.\
"
    )


def personal_emi_page(username):
    owner = _emi_is_owner(username)
    upi_id = _emi_upi_id()
    hero("Personal EMI payments", "A separate PhonePe UPI collection desk for monthly instalments and custom payments.")
    if not upi_id:
        st.warning("PhonePe UPI details are not configured yet. Add PERSONAL_UPI_ID and PERSONAL_UPI_PAYEE_NAME in Streamlit secrets or environment variables. The page can still be used by the owner to manage EMI records.")
    else:
        st.markdown("### PhonePe payment details")
        a, b = st.columns([1, 1.3])
        with a:
            st.markdown(f"<div class='glass'><div class='metric-label'>PERSONAL UPI ID</div><div class='metric-value' style='font-size:20px'>{upi_id}</div><div class='metric-note'>{_emi_payee_name()}</div></div>", unsafe_allow_html=True)
            st.code(upi_id, language=None)
        with b:
            st.caption("Scan this QR with PhonePe or another UPI app. A fixed amount is included when generating an EMI QR; custom payments can use a chosen amount.")
            if QR_AVAILABLE:
                sample_uri = _emi_make_upi_uri(0, "StockPilot personal EMI")
                qr_image = _emi_qr_bytes(sample_uri)
                if qr_image: st.image(qr_image, width=210, caption="Personal UPI QR · amount entered by payer")
            else:
                st.info("For in-app QR rendering, install the optional package: py -m pip install qrcode[pil]")

    if owner:
        st.success("Owner mode enabled · you can create customers, set up EMI plans and manually verify submitted UTRs.")
        customers = _emi_customers(username)
        with st.expander("＋ Add borrower / customer", expanded=not customers):
            with st.form("emi_add_customer_form"):
                cname = st.text_input("Customer / borrower name")
                linked = st.text_input("Linked StockPilot username (optional)", help="If supplied, that signed-in account can view this customer's EMI schedule and submit payment references.")
                phone = st.text_input("Phone number (optional)")
                notes = st.text_area("Notes (optional)")
                save_customer = st.form_submit_button("Save customer", use_container_width=True)
            if save_customer:
                if not cname.strip(): st.error("Customer name is required.")
                else:
                    with connect() as conn:
                        conn.execute("INSERT INTO sp_emi_customers(owner_username,customer_name,linked_username,phone,notes,created_at) VALUES(?,?,?,?,?,?)", (username,cname.strip(),linked.strip() or None,phone.strip(),notes.strip(),now_text()))
                    st.success("Customer added."); st.rerun()

        customers = _emi_customers(username)
        if customers:
            customer_options = {f"{c['customer_name']} · ID {c['id']}": c for c in customers}
            selected_label = st.selectbox("Select borrower", list(customer_options), key="emi_owner_customer")
            customer = customer_options[selected_label]
            with st.expander("＋ Create fixed monthly EMI plan", expanded=False):
                with st.form("emi_create_schedule_form"):
                    plan_title = st.text_input("Plan / loan description", value="Monthly EMI")
                    principal = st.number_input("Total principal / agreed amount (₹)", min_value=1.0, value=10000.0, step=500.0)
                    monthly = st.number_input("Monthly EMI amount (₹)", min_value=1.0, value=1000.0, step=100.0)
                    count = st.number_input("Number of monthly instalments", min_value=1, max_value=600, value=10, step=1)
                    start = st.date_input("First EMI due date", value=datetime.now().date())
                    due_day = st.number_input("Monthly due day", min_value=1, max_value=31, value=int(start.day), step=1)
                    create_plan = st.form_submit_button("Create EMI schedule", use_container_width=True)
                if create_plan:
                    if monthly * int(count) + 0.001 < principal:
                        st.warning("Total scheduled instalments are less than the agreed principal. You can still create this only if that is intentional.")
                    with connect() as conn:
                        conn.execute("INSERT INTO sp_emi_schedules(owner_username,customer_id,title,principal_amount,monthly_emi,installment_count,start_date,due_day,created_at) VALUES(?,?,?,?,?,?,?,?,?)", (username,customer['id'],plan_title.strip() or 'Monthly EMI',float(principal),float(monthly),int(count),start.isoformat(),int(due_day),now_text()))
                    st.success("Monthly EMI schedule created."); st.rerun()

            st.markdown("### Borrower overview")
            st.write(f"**Name:** {customer['customer_name']}  ·  **Phone:** {customer.get('phone') or '—'}  ·  **Linked login:** {customer.get('linked_username') or 'Not linked'}")
            schedules = _emi_schedules(username, customer['id'])
            if schedules:
                for schedule in schedules:
                    st.markdown(f"#### {schedule['title']} · Plan #{schedule['id']}")
                    start_date = datetime.strptime(schedule['start_date'], "%Y-%m-%d").date()
                    rows = []
                    for n in range(1, int(schedule['installment_count']) + 1):
                        due = _emi_due_date(start_date, n, schedule['due_day'])
                        paid = _emi_verified_total(schedule['id'], n)
                        due_amount = float(schedule['monthly_emi'])
                        remaining = max(0.0, due_amount - paid)
                        state = "PAID" if remaining <= 0.009 else ("OVERDUE" if due < datetime.now().date() else ("PARTIALLY PAID" if paid > 0 else "PENDING"))
                        rows.append({"Instalment": n, "Due date": due.isoformat(), "EMI (₹)": due_amount, "Verified paid (₹)": round(paid,2), "Balance (₹)": round(remaining,2), "Status": state})
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    outstanding = float(df['Balance (₹)'].sum())
                    paid_total = float(df['Verified paid (₹)'].sum())
                    m1,m2,m3 = st.columns(3)
                    m1.metric("Scheduled total", format_inr(float(schedule['monthly_emi'])*int(schedule['installment_count'])))
                    m2.metric("Verified received", format_inr(paid_total))
                    m3.metric("Remaining", format_inr(outstanding))

            st.markdown("### Record a payment / submit UTR")
            schedule_choices = {"Custom amount (not tied to a monthly instalment)": None}
            for sc in schedules:
                schedule_choices[f"{sc['title']} · Plan #{sc['id']}"] = sc
            chosen = st.selectbox("Payment category", list(schedule_choices), key="emi_payment_category")
            chosen_schedule = schedule_choices[chosen]
            installment = None
            if chosen_schedule:
                installment = st.selectbox("Instalment number", list(range(1,int(chosen_schedule['installment_count'])+1)), key="emi_installment_num")
                default_amount = float(chosen_schedule['monthly_emi'])
            else:
                default_amount = 500.0
            amount = st.number_input("Amount paid (₹)", min_value=1.0, value=float(default_amount), step=100.0, key="emi_owner_payment_amount")
            if upi_id:
                amount_uri = _emi_make_upi_uri(amount, f"EMI {customer['customer_name']} {installment or 'custom'}")
                st.markdown(f"[Open {format_inr(amount)} payment in PhonePe / UPI]({amount_uri})")
                if QR_AVAILABLE:
                    amount_qr = _emi_qr_bytes(amount_uri)
                    if amount_qr: st.image(amount_qr, width=190, caption=f"Scan to pay {format_inr(amount)}")
            with st.form("emi_submit_payment_form"):
                utr = st.text_input("PhonePe UTR / transaction reference")
                payer = st.text_input("Payer name (optional)")
                submit_payment = st.form_submit_button("Submit payment for owner verification", use_container_width=True)
            if submit_payment:
                try:
                    _emi_add_payment(username,customer['id'],username,amount,utr,"emi" if chosen_schedule else "custom",chosen_schedule['id'] if chosen_schedule else None,installment)
                    st.success("Payment reference submitted. It remains unverified until the owner checks PhonePe and approves it."); st.rerun()
                except sqlite3.IntegrityError:
                    st.error("This UTR has already been submitted. Check the transaction reference.")
                except Exception as exc: st.error(str(exc))

        st.markdown("### Payment verification queue")
        pending_rows = _emi_payment_rows(username,status="submitted")
        if pending_rows:
            for item in pending_rows:
                with st.container(border=True):
                    st.write(f"**{item['customer_name']}** · {format_inr(item['amount'])} · {item['payment_type'].upper()} · UTR `{item['utr']}`")
                    st.caption(f"Submitted {item['submitted_at']} · {item.get('schedule_title') or 'Custom payment'} · Instalment {item.get('installment_number') or '—'} · Submitted by {item['payer_username']}")
                    with st.form(f"emi_review_{item['id']}"):
                        review_note = st.text_input("Owner note (optional)", key=f"emi_note_{item['id']}")
                        c1,c2 = st.columns(2)
                        approve = c1.form_submit_button("✓ Verify as paid", use_container_width=True)
                        reject = c2.form_submit_button("Reject reference", use_container_width=True)
                    if approve or reject:
                        try:
                            _emi_review_payment(username,item['id'],"verified" if approve else "rejected",username,review_note)
                            st.success("Payment status updated."); st.rerun()
                        except Exception as exc: st.error(str(exc))
        else: st.info("No payments are waiting for verification.")

        st.markdown("### All EMI payment records")
        all_rows = _emi_payment_rows(username,limit=500)
        if all_rows:
            hist = pd.DataFrame([{
                "ID":r['id'],"Customer":r['customer_name'],"Type":r['payment_type'].title(),
                "Plan":r.get('schedule_title') or "Custom","Instalment":r.get('installment_number') or "—",
                "Amount":format_inr(r['amount']),"UTR":r['utr'],"Status":r['status'].upper(),
                "Submitted":r['submitted_at'],"Verified":r.get('verified_at') or "—"
            } for r in all_rows])
            st.dataframe(hist,use_container_width=True,hide_index=True)
            csv = hist.to_csv(index=False).encode('utf-8-sig')
            st.download_button("Download EMI payment history (CSV)",csv,"personal_emi_history.csv","text/csv")
            st.markdown("### Receipts")
            receipt_item = st.selectbox("Select payment receipt", all_rows, format_func=lambda r:f"EMI-{r['id']} · {r['customer_name']} · ₹{r['amount']:.2f} · {r['status'].upper()}", key="emi_receipt_select")
            st.download_button("Download selected receipt (TXT)",_emi_receipt_text(receipt_item),f"EMI_receipt_{receipt_item['id']}.txt","text/plain")

    else:
        st.info("Borrower view · your owner must link your StockPilot username to a customer record before your EMI schedule appears here.")
        borrower_customers = _emi_customers(_emi_setting("PERSONAL_EMI_OWNER_USERNAME"), linked_username=username) if _emi_setting("PERSONAL_EMI_OWNER_USERNAME") else []
        if borrower_customers:
            for customer in borrower_customers:
                st.markdown(f"### {customer['customer_name']}")
                for schedule in _emi_schedules(_emi_setting("PERSONAL_EMI_OWNER_USERNAME"),customer['id']):
                    st.write(f"**{schedule['title']}** · {format_inr(schedule['monthly_emi'])} monthly · {schedule['installment_count']} instalments")
                owner_name = _emi_setting("PERSONAL_EMI_OWNER_USERNAME")
                borrower_payments = _emi_payment_rows(owner_name,customer['id'])
                if borrower_payments:
                    st.dataframe(pd.DataFrame([{"Amount":format_inr(r['amount']),"UTR":r['utr'],"Status":r['status'].upper(),"Submitted":r['submitted_at']} for r in borrower_payments]),use_container_width=True,hide_index=True)
                borrower_schedules = _emi_schedules(owner_name, customer['id'])
                choices = {"Custom amount": None}
                for sc in borrower_schedules:
                    choices[f"{sc['title']} · Plan #{sc['id']}"] = sc
                selected_choice = st.selectbox("Payment category", list(choices), key=f"borrower_emi_choice_{customer['id']}")
                selected_plan = choices[selected_choice]
                inst_no = None
                pay_default = 500.0
                if selected_plan:
                    inst_no = st.selectbox("Instalment number", list(range(1,int(selected_plan['installment_count'])+1)), key=f"borrower_emi_inst_{customer['id']}")
                    pay_default = float(selected_plan['monthly_emi'])
                pay_amount = st.number_input("Amount paid (₹)", min_value=1.0, value=float(pay_default), step=100.0, key=f"borrower_emi_amount_{customer['id']}")
                if upi_id:
                    payment_uri = _emi_make_upi_uri(pay_amount, f"EMI {customer['customer_name']} {inst_no or 'custom'}")
                    st.markdown(f"[Open this amount in PhonePe / UPI]({payment_uri})")
                    if QR_AVAILABLE:
                        payment_qr = _emi_qr_bytes(payment_uri)
                        if payment_qr: st.image(payment_qr, width=190, caption=f"Scan to pay {format_inr(pay_amount)}")
                with st.form(f"borrower_emi_submit_{customer['id']}"):
                    borrower_utr = st.text_input("PhonePe UTR / transaction reference")
                    borrower_submit = st.form_submit_button("Submit payment for owner verification", use_container_width=True)
                if borrower_submit:
                    try:
                        _emi_add_payment(owner_name,customer['id'],username,pay_amount,borrower_utr,"emi" if selected_plan else "custom",selected_plan['id'] if selected_plan else None,inst_no)
                        st.success("Payment reference submitted. It remains pending until the owner verifies it in PhonePe."); st.rerun()
                    except sqlite3.IntegrityError:
                        st.error("This UTR has already been submitted.")
                    except Exception as exc: st.error(str(exc))
        st.caption("Payment references remain pending until the owner independently confirms the transaction. Payments are never auto-verified.")

    st.warning("PhonePe personal UPI QR payments cannot be trusted as verified merely because a user submits a screenshot or UTR. The owner must independently confirm the transaction in PhonePe before marking it verified. This module does not credit the paper wallet, create subscriptions, or place trades. Never ask for or enter a UPI PIN, OTP, or banking password here.")


# ================================ SETTINGS ================================

def settings_page(username):
    hero("Workspace settings", "Account and application information.")
    st.markdown("### Account")
    st.write(f"**Signed in as:** {username}")
    st.write(f"**Database file:** `{DB_PATH.name}`")
    st.write("**Application mode:** Paper trading only")
    st.markdown("### Data and safety")
    st.info(
        "Market data is supplied by Yahoo Finance through yfinance and may be delayed, "
        "incomplete or unavailable. This application does not connect to a broker."
    )
    st.markdown("### Theme")
    st.write("Midnight Graphite with Electric Cyan, Violet and animated 3D NSE stock universe.")
    st.markdown("### Dependencies")
    st.write(f"Yahoo Finance connector: {'Available' if yf is not None else 'Not installed'}")
    st.write(f"scikit-learn: {'Available' if SKLEARN_AVAILABLE else 'Not installed'}")
    st.write(f"Razorpay payments: {'Configured' if (razorpay_credentials()[0] and razorpay_credentials()[1] and REQUESTS_AVAILABLE) else 'Not configured'}")
    st.caption("Use the persistent sidebar control to sign out.")


# ================================ SIGNATURE LABS ================================

def market_regime_lab_page():
    hero("Market Regime Lab", "Classify the broad market environment using trend, momentum and realized volatility.")
    index_name = st.selectbox("Market benchmark", ["NIFTY 50", "NIFTY BANK", "SENSEX"], key="regime_index")
    symbol = {"NIFTY 50": "^NSEI", "NIFTY BANK": "^NSEBANK", "SENSEX": "^BSESN"}[index_name]
    period = st.selectbox("Analysis window", ["6mo", "1y", "2y", "5y"], index=1, key="regime_period")
    try:
        df = fetch_history(symbol, period, "1d").copy()
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(close) < 60:
            st.warning("Not enough history to classify the market regime.")
            return
        returns = close.pct_change().dropna()
        sma20, sma50 = close.rolling(20).mean().iloc[-1], close.rolling(50).mean().iloc[-1]
        momentum = (close.iloc[-1] / close.iloc[-21] - 1) * 100
        vol = returns.tail(20).std() * np.sqrt(252) * 100
        if close.iloc[-1] > sma20 > sma50 and momentum > 1:
            regime, detail, tone = "UPTREND", "Price is above both trend averages and recent momentum is positive.", "positive"
        elif close.iloc[-1] < sma20 < sma50 and momentum < -1:
            regime, detail, tone = "DOWNTREND", "Price is below both trend averages and recent momentum is negative.", "negative"
        else:
            regime, detail, tone = "SIDEWAYS / TRANSITION", "Trend signals are mixed; avoid treating a single indicator as confirmation.", ""
        risk = "HIGH" if vol >= 25 else "MODERATE" if vol >= 14 else "LOW"
        a,b,c,d=st.columns(4)
        with a: metric_card("Market regime",regime,detail)
        with b: metric_card("20-day momentum",f"{momentum:+.2f}%")
        with c: metric_card("Annualized volatility",f"{vol:.1f}%",f"{risk} volatility")
        with d: metric_card("Latest close",format_inr(float(close.iloc[-1])))
        plot=pd.DataFrame({"Close":close,"SMA 20":close.rolling(20).mean(),"SMA 50":close.rolling(50).mean()})
        fig=go.Figure()
        for col in plot.columns: fig.add_trace(go.Scatter(x=plot.index,y=plot[col],name=col))
        fig.update_layout(template="plotly_dark",height=390,paper_bgcolor="rgba(0,0,0,0)",legend_orientation="h")
        st.plotly_chart(fig,use_container_width=True)
        st.info("Regime labels are rule-based observations, not predictions. Volatility is calculated from recent daily returns and annualized.")
    except Exception as exc: st.error(f"Regime analysis unavailable: {exc}")


def trade_journal_page(username):
    hero("AI Trade Journal", "Capture the reasoning behind every practice trade and review what you learned.")
    with st.form("journal_entry_form", clear_on_submit=True):
        left,right=st.columns(2)
        with left:
            symbol=st.text_input("Stock symbol", "RELIANCE.NS").strip().upper()
            side=st.selectbox("Trade side",["BUY","SELL"])
            entry=st.number_input("Entry price (₹)",min_value=0.01,value=100.0,step=1.0)
            exit_price=st.number_input("Exit price (₹, optional; 0 if still open)",min_value=0.0,value=0.0,step=1.0)
        with right:
            thesis=st.text_area("Why did you take this trade?",placeholder="Trend, setup, catalyst, risk/reward...")
            lesson=st.text_area("What did you learn?",placeholder="What worked, what failed, what would you change?")
        submitted=st.form_submit_button("Save journal entry",type="primary")
    if submitted:
        if not symbol or not thesis.strip(): st.error("Enter a symbol and a short trade thesis.")
        else:
            with connect() as conn:
                conn.execute("INSERT INTO sp_trade_journal(username,symbol,side,entry,exit_price,thesis,lesson,created_at) VALUES(?,?,?,?,?,?,?,?)",
                    (username,normalize_symbol(symbol),side,float(entry),float(exit_price) if exit_price>0 else None,thesis.strip(),lesson.strip(),now_text()))
            st.success("Journal entry saved.")
    with connect() as conn:
        records=conn.execute("SELECT * FROM sp_trade_journal WHERE username=? ORDER BY id DESC LIMIT 100",(username,)).fetchall()
    if records:
        rows=[]; wins=0; closed=0; net=0.0
        for r in records:
            pnl=None
            if r["exit_price"] is not None:
                pnl=(r["exit_price"]-r["entry"])*(1 if r["side"]=="BUY" else -1)
                closed+=1; net+=pnl; wins += int(pnl>0)
            rows.append({"Date":r["created_at"],"Symbol":r["symbol"],"Side":r["side"],"Entry":r["entry"],"Exit":r["exit_price"] or "Open","P/L per share":round(pnl,2) if pnl is not None else "—","Thesis":r["thesis"],"Lesson":r["lesson"]})
        a,b,c=st.columns(3)
        with a: metric_card("Journal entries",str(len(records)))
        with b: metric_card("Closed trade win rate",f"{wins/closed*100:.1f}%" if closed else "—",f"{wins} wins / {closed} closed")
        with c: metric_card("Net P/L per share",format_inr(net),"Sum of recorded per-share outcomes")
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    else: st.info("Your journal is empty. Add your first practice-trade reflection above.")


def portfolio_stress_lab_page(username):
    hero("Portfolio Stress Lab", "Explore hypothetical price shocks against your current virtual holdings.")
    holdings=get_holdings(username)
    if holdings.empty:
        st.info("Add virtual positions in Paper Trading to run a portfolio stress test.")
        return
    shocks=st.multiselect("Stress scenarios",["Mild correction (-5%)","Sharp correction (-10%)","Bear market (-20%)","Severe shock (-30%)","Custom shock"],default=["Mild correction (-5%)","Sharp correction (-10%)","Bear market (-20%)"])
    custom=st.slider("Custom shock (%)",-60,0,-15) if "Custom shock" in shocks else None
    rows=[]; total=0.0
    for _,h in holdings.iterrows():
        price,_,_=get_live_price(h.symbol); price=float(price) if price is not None else float(h.avg_price)
        value=float(h.quantity)*price; total+=value
        rows.append({"Symbol":h.symbol,"Quantity":float(h.quantity),"Price":price,"Current value":value})
    frame=pd.DataFrame(rows)
    shock_values={"Mild correction (-5%)":-5,"Sharp correction (-10%)":-10,"Bear market (-20%)":-20,"Severe shock (-30%)":-30}
    if custom is not None: shock_values["Custom shock"]=custom
    out=[]
    for label in shocks:
        pct=shock_values[label]
        stressed=total*(1+pct/100)
        out.append({"Scenario":label,"Market shock":f"{pct}%","Estimated portfolio value":stressed,"Estimated loss":stressed-total,"Loss %":pct})
    a,b=st.columns(2)
    with a: metric_card("Current holdings value",format_inr(total),f"{len(frame)} positions")
    with b: metric_card("Largest position",frame.loc[frame["Current value"].idxmax(),"Symbol"],f"{frame['Current value'].max()/total*100:.1f}% of holdings")
    if out:
        st.dataframe(pd.DataFrame(out),use_container_width=True,hide_index=True)
        fig=px.bar(pd.DataFrame(out),x="Scenario",y="Estimated loss",title="Hypothetical portfolio impact")
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=330)
        st.plotly_chart(fig,use_container_width=True)
    st.caption("This is a simple uniform-shock scenario: every holding is assumed to move by the same percentage. It does not model correlations, liquidity, hedges, taxes or future prices.")


def strategy_arena_page():
    hero("Strategy Arena", "Compare three transparent rule sets on the same stock and historical period.")
    symbols=all_nse_symbols(); sym=st.selectbox("Stock",symbols,key="arena_symbol")
    period=st.selectbox("History",["1y","2y","5y"],index=1,key="arena_period")
    if st.button("Run strategy tournament",type="primary",key="arena_run"):
        try:
            df=add_indicators(fetch_history(sym,period,"1d").copy())
            ret=df.close.pct_change().fillna(0)
            rules={
                "SMA trend":(df.close>df.sma20).astype(int),
                "RSI recovery":(df.rsi<35).astype(int),
                "MACD momentum":(df.macd>df.signal).astype(int),
            }
            results=[]; curves={}
            for name,pos in rules.items():
                strat=ret*pos.shift(1).fillna(0)
                equity=(1+strat).cumprod()*100000
                peak=equity.cummax(); drawdown=(equity/peak-1)*100
                trades=int(pos.diff().abs().fillna(0).sum())
                results.append({"Strategy":name,"Return %":(equity.iloc[-1]/100000-1)*100,"Max drawdown %":drawdown.min(),"Position changes":trades,"Positive days %":(strat>0).mean()*100})
                curves[name]=equity
            curves["Buy & hold"]=(1+ret).cumprod()*100000
            st.session_state.arena_results=pd.DataFrame(results).sort_values("Return %",ascending=False)
            st.session_state.arena_curves=pd.DataFrame(curves)
        except Exception as exc: st.error(f"Tournament failed: {exc}")
    if "arena_results" in st.session_state:
        st.dataframe(st.session_state.arena_results,use_container_width=True,hide_index=True)
        curves=st.session_state.arena_curves
        fig=go.Figure()
        for col in curves.columns: fig.add_trace(go.Scatter(x=curves.index,y=curves[col],name=col))
        fig.update_layout(template="plotly_dark",height=390,paper_bgcolor="rgba(0,0,0,0)",legend_orientation="h")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Educational comparison only. Signals execute on the next bar in this simplified model; transaction costs, slippage and taxes are excluded. Historical results do not predict future performance.")


# ================================ APP ROUTER ================================

NAV_GROUPS = {
    "OVERVIEW": [("Dashboard", "⌂")],
    "MARKET INTELLIGENCE": [
        ("Live Market Data", "◉"), ("Market Explorer", "⌕"),
        ("Technical Analysis", "⌁"), ("Market Scanner", "▦"),
        ("Trading Signals", "↗"), ("Market Regime Lab", "◈"), ("Market News", "▤"),
    ],
    "TRADING DESK": [
        ("AI Prediction Lab", "✧"), ("Paper Trading", "⇄"),
        ("Advanced Trading", "⌘"), ("Backtesting", "⟳"),
        ("Strategy Builder", "⚙"), ("Strategy Arena", "🏁"),
    ],
    "PORTFOLIO & CONTROLS": [
        ("Portfolio", "◫"), ("Risk Management", "⛨"),
        ("Portfolio Stress Lab", "⚡"), ("AI Trade Journal", "✎"),
        ("Watchlist", "☆"), ("Price Alerts", "♧"), ("Trade History", "≋"),
    ],
    "PERSONAL FINANCE": [("Personal EMI Payments", "₹")],
    "WORKSPACE": [("Payments & Membership", "₹"), ("Settings", "⚑")],
}
NAV_KEYS = {
    "OVERVIEW": "nav_overview", "MARKET INTELLIGENCE": "nav_market",
    "TRADING DESK": "nav_trading", "PORTFOLIO & CONTROLS": "nav_portfolio",
    "WORKSPACE": "nav_workspace", "PERSONAL FINANCE": "nav_personal_finance",
}

def _navigation_changed(widget_key):
    selected = st.session_state.get(widget_key)
    if selected:
        st.session_state.active_page = selected
        for other_key in NAV_KEYS.values():
            if other_key != widget_key:
                st.session_state[other_key] = None


def main():
    init_db()
    inject_theme()
    if "user" not in st.session_state:
        st.session_state.user = None

    if not st.session_state.user:
        auth_page()
        st.markdown(
            '<div class="footer">STOCKPILOT AI · MARKET INTELLIGENCE · PAPER TRADING ONLY</div>',
            unsafe_allow_html=True
        )
        return

    username = st.session_state.user
    ensure_wallet(username)
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"
    if "nav_overview" not in st.session_state:
        st.session_state.nav_overview = "Dashboard"

    with st.sidebar:
        st.markdown(
            '<div class="sp-brand"><div class="sp-brand-orb">SP</div>'
            '<div><div class="sp-brand-name">STOCKPILOT AI</div>'
            '<div class="sp-brand-sub">MARKET INTELLIGENCE TERMINAL</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="sp-user">SIGNED IN AS <b>{username}</b></div>', unsafe_allow_html=True)
        for group, entries in NAV_GROUPS.items():
            st.markdown(f'<div class="sp-nav-label">{group}</div>', unsafe_allow_html=True)
            key = NAV_KEYS[group]
            pages = [name for name, _ in entries]
            icons = {name: icon for name, icon in entries}
            st.radio(
                group, pages, key=key, index=None,
                format_func=lambda name, icons=icons: f"{icons[name]}   {name}",
                label_visibility="collapsed",
                on_change=_navigation_changed, args=(key,),
            )
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.caption("◌  Yahoo Finance · May be delayed")
        st.caption("◇  Paper trading only")
        if st.button("↪  Sign out", use_container_width=True, key="sidebar_signout"):
            st.session_state.user = None
            st.session_state.active_page = "Dashboard"
            st.rerun()

    page = st.session_state.active_page
    if page == "Dashboard":
        dashboard_page(username)
    elif page == "Live Market Data":
        live_market_page()
    elif page == "Market Explorer":
        market_explorer_page()
    elif page == "Technical Analysis":
        technical_analysis_page()
    elif page == "Market Scanner":
        market_scanner_page()
    elif page == "Market Regime Lab":
        market_regime_lab_page()
    elif page == "AI Prediction Lab":
        prediction_page()
    elif page == "Trading Signals":
        trading_signals_page()
    elif page == "Portfolio":
        portfolio_page(username)
    elif page == "Paper Trading":
        paper_trading_page(username)
    elif page == "Advanced Trading":
        advanced_trading_page(username)
    elif page == "Risk Management":
        risk_management_page(username)
    elif page == "Portfolio Stress Lab":
        portfolio_stress_lab_page(username)
    elif page == "AI Trade Journal":
        trade_journal_page(username)
    elif page == "Strategy Arena":
        strategy_arena_page()
    elif page == "Watchlist":
        watchlist_page(username)
    elif page == "Price Alerts":
        alerts_page(username)
    elif page == "Trade History":
        trade_history_page(username)
    elif page == "Backtesting":
        backtesting_page()
    elif page == "Strategy Builder":
        strategy_builder_page()
    elif page == "Market News":
        market_news_page()
    elif page == "Payments & Membership":
        payments_page(username)
    elif page == "Personal EMI Payments":
        personal_emi_page(username)
    elif page == "Settings":
        settings_page(username)

    st.markdown(
        '<div class="footer">STOCKPILOT AI · BUILT FOR MARKET LEARNING · NOT FINANCIAL ADVICE</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
