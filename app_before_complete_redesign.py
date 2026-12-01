from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import sqlite3, hashlib, secrets, re
from decimal import Decimal, InvalidOperation
import streamlit as st
import pandas as pd
import joblib
import yfinance as yf
import plotly.graph_objects as go
import os
import json
import html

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

/* StockPilot animated exchange visual */
.sp-market-shell{background:linear-gradient(115deg,#101d31,#142b43 55%,#101b2d);border:1px solid #294663;border-radius:18px;padding:17px 18px 15px;margin:10px 0 20px;box-shadow:0 12px 35px rgba(0,0,0,.22);overflow:hidden}
.sp-market-top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.sp-market-kicker{font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#8ba9c8;font-weight:700}
.sp-market-price{font-size:27px;font-weight:800;color:#f8fafc;line-height:1.2}
.sp-market-meta{font-size:12px;color:#a8bfd8;margin-top:4px}
.sp-live-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#f59e0b;margin-right:7px;box-shadow:0 0 0 0 rgba(245,158,11,.65);animation:sp-pulse 1.7s infinite}
.sp-live-dot.upstox{background:#22c55e;box-shadow:0 0 0 0 rgba(34,197,94,.65)}
/* Animated stock-market chart — no cars or roads */
.sp-stock-chart{height:125px;position:relative;overflow:hidden;border:1px solid #294663;border-radius:12px;background:linear-gradient(rgba(56,189,248,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(56,189,248,.07) 1px,transparent 1px),linear-gradient(120deg,#101d31,#0b1422);background-size:25px 25px,25px 25px,auto}
.sp-chart-heading{position:absolute;top:9px;left:13px;color:#8ba9c8;font-size:10px;font-weight:800;letter-spacing:1.5px;z-index:3}
.sp-candles{position:absolute;left:5%;right:5%;bottom:12px;height:82px;display:flex;align-items:center;justify-content:space-around;gap:8px}
.sp-candle{position:relative;width:13px;border-radius:2px;animation:sp-candle-pulse 2s ease-in-out infinite alternate}
.sp-candle:before{content:"";position:absolute;left:5px;top:-12px;bottom:-12px;width:2px;background:inherit;opacity:.85}
.sp-candle.green{background:#22c55e;box-shadow:0 0 10px rgba(34,197,94,.35)}
.sp-candle.red{background:#fb7185;box-shadow:0 0 10px rgba(251,113,133,.3)}
.sp-chart-scan{position:absolute;top:0;bottom:0;width:65px;background:linear-gradient(90deg,transparent,rgba(56,189,248,.13),transparent);animation:sp-stock-scan 4s linear infinite;z-index:2}
.sp-chart-status{position:absolute;right:12px;top:10px;color:#4ade80;font-size:10px;font-weight:800;letter-spacing:1px;z-index:3}
.sp-ticker-window{overflow:hidden;margin-top:12px;border-top:1px solid #2a4058;padding-top:10px;white-space:nowrap}
.sp-ticker-track{display:inline-flex;gap:42px;min-width:max-content;animation:sp-ticker 24s linear infinite}
.sp-ticker-item{font-size:12px;color:#c8d7e7;font-weight:700}
.sp-ticker-item b{color:#fff;margin-right:7px}
.sp-ticker-item .up{color:#4ade80}
.sp-ticker-item .down{color:#fb7185}
.sp-market-shell:hover .sp-ticker-track{animation-play-state:paused}
.sp-market-shell:hover .sp-chart-scan,.sp-market-shell:hover .sp-candle{animation-play-state:paused}
@keyframes sp-candle-pulse{from{opacity:.65;transform:scaleY(.88)}to{opacity:1;transform:scaleY(1.08)}}
@keyframes sp-stock-scan{from{left:-70px}to{left:110%}}
@keyframes sp-ticker{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@keyframes sp-pulse{0%{box-shadow:0 0 0 0 rgba(34,197,94,.55)}70%{box-shadow:0 0 0 8px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
@media(prefers-reduced-motion:reduce){.sp-chart-scan,.sp-candle,.sp-ticker-track,.sp-live-dot{animation:none!important}}


/* Premium animation system */
@keyframes sp-premium-fade{from{opacity:0;transform:translateY(15px)}to{opacity:1;transform:translateY(0)}}
@keyframes sp-premium-gradient{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
@keyframes sp-premium-orbit{to{transform:rotate(360deg)}}
@keyframes sp-premium-rev{from{transform:rotate(360deg)}to{transform:rotate(0deg)}}
@keyframes sp-premium-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
@keyframes sp-premium-shine{0%{transform:translateX(-160%) skewX(-18deg)}100%{transform:translateX(430%) skewX(-18deg)}}
@keyframes sp-premium-bars{0%,100%{transform:scaleY(.3);opacity:.55}50%{transform:scaleY(1);opacity:1}}
@keyframes sp-premium-ping{0%{transform:scale(.82);opacity:.8}100%{transform:scale(1.25);opacity:0}}
.sp-premium-hero{position:relative;isolation:isolate;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:18px;min-height:112px;margin:12px 0 20px;padding:20px 24px;border:1px solid rgba(113,170,220,.3);border-radius:18px;background:linear-gradient(115deg,#101c30,#152d49,#102038,#182b45);background-size:240% 240%;animation:sp-premium-gradient 14s ease infinite,sp-premium-fade .65s ease both;box-shadow:0 16px 42px rgba(0,0,0,.25)}
.sp-premium-hero:before{content:"";position:absolute;z-index:-1;width:210px;height:210px;right:14%;top:-115px;border-radius:50%;background:rgba(38,145,255,.24);filter:blur(22px);animation:sp-premium-float 5s ease-in-out infinite}
.sp-premium-hero:after{content:"";position:absolute;z-index:0;top:-40%;bottom:-40%;left:-50%;width:24%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.08),transparent);animation:sp-premium-shine 8s ease-in-out infinite;pointer-events:none}
.sp-premium-copy{position:relative;z-index:2;min-width:0}.sp-premium-kicker{font-size:10px;letter-spacing:2.2px;font-weight:800;color:#83b8e8;text-transform:uppercase;margin-bottom:7px}.sp-premium-title{font-size:22px;line-height:1.2;font-weight:850;color:#f8fbff}.sp-premium-subtitle{font-size:12px;color:#b6cbe0;margin-top:7px;max-width:660px}
.sp-premium-art{position:relative;z-index:1;width:112px;height:78px;flex:0 0 112px;display:flex;align-items:center;justify-content:center}.sp-premium-orbit{position:absolute;width:66px;height:66px;border:1px solid rgba(103,190,255,.55);border-radius:50%;animation:sp-premium-orbit 12s linear infinite}.sp-premium-orbit:before{content:"";position:absolute;width:8px;height:8px;left:7px;top:8px;border-radius:50%;background:#6ee7ff;box-shadow:0 0 14px #38bdf8}.sp-premium-orbit.alt{width:88px;height:52px;transform:rotate(55deg);border-color:rgba(52,211,153,.4);animation:sp-premium-rev 16s linear infinite}.sp-premium-core{width:24px;height:24px;border-radius:8px;display:grid;place-items:center;color:#e0f2fe;font-size:14px;font-weight:900;background:linear-gradient(135deg,#2563eb,#0ea5e9);box-shadow:0 0 25px rgba(56,189,248,.55);animation:sp-premium-float 3s ease-in-out infinite}
.sp-premium-bars{height:54px;display:flex;align-items:center;gap:5px}.sp-premium-bars i{display:block;width:5px;border-radius:5px;background:linear-gradient(180deg,#67e8f9,#2563eb);transform-origin:bottom;animation:sp-premium-bars 1s ease-in-out infinite}.sp-premium-bars i:nth-child(2n){animation-delay:.16s}.sp-premium-bars i:nth-child(3n){animation-delay:.31s}
.sp-premium-ring{position:relative;width:72px;height:72px;border:2px solid rgba(74,222,128,.65);border-radius:50%}.sp-premium-ring:before,.sp-premium-ring:after{content:"";position:absolute;inset:-8px;border:1px solid rgba(74,222,128,.55);border-radius:50%;animation:sp-premium-ping 2.4s ease-out infinite}.sp-premium-ring:after{animation-delay:1.2s}.sp-premium-ring span{position:absolute;inset:0;display:grid;place-items:center;color:#86efac;font-size:21px}.sp-premium-star{font-size:42px;color:#facc15;text-shadow:0 0 18px rgba(250,204,21,.6);animation:sp-premium-float 2.8s ease-in-out infinite}
.stApp [data-testid="stMetric"]{transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;animation:sp-premium-fade .55s ease both}.stApp [data-testid="stMetric"]:hover{transform:translateY(-4px);border-color:#60a5fa;box-shadow:0 12px 26px rgba(37,99,235,.15)}.stButton button{transition:transform .2s ease,box-shadow .2s ease}.stButton button:hover{transform:translateY(-2px);box-shadow:0 8px 22px rgba(37,99,235,.28)}[data-testid="stDataFrame"],[data-testid="stPlotlyChart"]{animation:sp-premium-fade .7s ease both}
@media(max-width:650px){.sp-premium-hero{padding:16px;min-height:100px}.sp-premium-title{font-size:18px}.sp-premium-art{transform:scale(.8);width:82px;flex-basis:82px}}
@media(prefers-reduced-motion:reduce){.sp-premium-hero,.sp-premium-hero:before,.sp-premium-hero:after,.sp-premium-orbit,.sp-premium-orbit.alt,.sp-premium-core,.sp-premium-bars i,.sp-premium-ring:before,.sp-premium-ring:after,.sp-premium-star,.stApp [data-testid="stMetric"],[data-testid="stDataFrame"],[data-testid="stPlotlyChart"]{animation:none!important;transition:none!important}}

/* ============================================================
   STOCKPILOT AI — SIGNATURE WOW EXPERIENCE
   Pure presentation layer: no trading, database or broker logic.
   ============================================================ */
:root{
  --sp-bg:#060b16;--sp-panel:#0d1728;--sp-panel-2:#111f34;
  --sp-line:rgba(120,170,220,.16);--sp-cyan:#39d7ff;
  --sp-blue:#527bff;--sp-green:#39e6a5;--sp-text:#edf6ff;
}
.stApp{
  background:
    radial-gradient(ellipse at 12% 0%,rgba(29,105,190,.20),transparent 34%),
    radial-gradient(ellipse at 88% 12%,rgba(0,213,190,.10),transparent 28%),
    linear-gradient(145deg,#050914 0%,#091426 48%,#07101e 100%)!important;
  color:var(--sp-text)!important;
}
.stApp:before{
  content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.18;
  background-image:linear-gradient(rgba(90,160,220,.10) 1px,transparent 1px),linear-gradient(90deg,rgba(90,160,220,.10) 1px,transparent 1px);
  background-size:54px 54px;
  mask-image:linear-gradient(to bottom,black,transparent 82%);
}
.stApp [data-testid="stAppViewContainer"]{background:transparent!important}
.stApp [data-testid="stMainBlockContainer"]{position:relative;z-index:1;padding-top:2rem;padding-bottom:3rem;max-width:1500px}
.stApp p,.stApp li,.stApp label{color:#d8e7f7}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{letter-spacing:-.035em;color:#f4f9ff!important}
.stApp h1{font-size:clamp(2rem,4vw,3.1rem)!important;font-weight:850!important}
.stApp h2{font-weight:800!important}
.stApp hr{border-color:rgba(115,165,220,.16)!important}

/* Sidebar: dark glass navigation */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0d1a2d 0%,#091321 100%)!important;
  border-right:1px solid rgba(87,157,220,.18);
  box-shadow:12px 0 50px rgba(0,0,0,.18);
}
[data-testid="stSidebar"]>div:first-child{background:transparent!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2{color:#f3f8ff!important}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.75rem}

/* Premium glass surfaces and KPI tiles */
.stApp [data-testid="stMetric"]{
  position:relative;overflow:hidden;min-height:116px;padding:19px 20px!important;
  border:1px solid rgba(107,169,226,.22)!important;border-radius:18px!important;
  background:linear-gradient(145deg,rgba(18,39,66,.94),rgba(9,22,40,.96))!important;
  box-shadow:0 14px 38px rgba(0,0,0,.20),inset 0 1px 0 rgba(255,255,255,.045)!important;
}
.stApp [data-testid="stMetric"]:before{
  content:"";position:absolute;right:-35px;top:-48px;width:120px;height:120px;border-radius:50%;
  background:radial-gradient(circle,rgba(49,203,255,.19),transparent 68%);pointer-events:none;
}
.stApp [data-testid="stMetricLabel"]{color:#91abc8!important;font-size:.78rem!important;font-weight:750!important;letter-spacing:.06em;text-transform:uppercase}
.stApp [data-testid="stMetricValue"]{color:#f4faff!important;font-weight:850!important;letter-spacing:-.045em}
.stApp [data-testid="stMetricDelta"]{font-weight:750!important}

/* Tabs become a premium navigation rail */
.stTabs [data-baseweb="tab-list"]{
  gap:7px;background:rgba(9,20,36,.72);padding:7px;border:1px solid rgba(103,158,211,.18);
  border-radius:15px;box-shadow:inset 0 1px 0 rgba(255,255,255,.035);
}
.stTabs [data-baseweb="tab"]{
  height:43px;padding:0 15px;border-radius:10px;color:#a9bfd8!important;font-weight:750!important;
  background:transparent;transition:all .22s ease;
}
.stTabs [data-baseweb="tab"]:hover{color:#fff!important;background:rgba(55,130,210,.13)}
.stTabs [aria-selected="true"]{color:#fff!important;background:linear-gradient(110deg,rgba(36,111,220,.35),rgba(20,190,190,.18))!important;box-shadow:inset 0 0 0 1px rgba(92,190,255,.30),0 5px 18px rgba(0,110,220,.12)}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#38bdf8,#34e6b0)!important;height:2px}

/* Buttons: bright, confident and tactile */
.stButton button,.stFormSubmitButton button,button[kind="primary"]{
  min-height:42px;border:1px solid rgba(104,193,255,.35)!important;border-radius:11px!important;
  color:#fff!important;font-weight:800!important;letter-spacing:.01em;
  background:linear-gradient(110deg,#245be8 0%,#087fbd 55%,#087e86 100%)!important;
  box-shadow:0 8px 22px rgba(15,112,220,.20),inset 0 1px 0 rgba(255,255,255,.18)!important;
  transition:transform .2s ease,filter .2s ease,box-shadow .2s ease!important;
}
.stButton button:hover,.stFormSubmitButton button:hover,button[kind="primary"]:hover{
  transform:translateY(-2px);filter:brightness(1.13);
  box-shadow:0 13px 30px rgba(20,151,245,.30),0 0 0 3px rgba(56,189,248,.08)!important;
}
.stButton button:active,.stFormSubmitButton button:active{transform:translateY(0) scale(.985)}

/* Form fields */
.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input{
  border-radius:10px!important;border:1px solid rgba(100,160,215,.35)!important;
  box-shadow:0 4px 14px rgba(0,0,0,.12)!important;
}
.stTextInput input:focus,.stTextArea textarea:focus,.stNumberInput input:focus{
  border-color:#39cfff!important;box-shadow:0 0 0 3px rgba(57,207,255,.14)!important;
}
div[data-baseweb="select"]>div{border-radius:10px!important}

/* Dataframes, charts, expanders and alerts */
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"],[data-testid="stTable"]{
  border:1px solid rgba(105,165,220,.17);border-radius:16px;overflow:hidden;
  box-shadow:0 12px 30px rgba(0,0,0,.14);background:rgba(10,23,40,.42);
}
[data-testid="stExpander"]{border:1px solid rgba(105,165,220,.20)!important;border-radius:13px!important;background:rgba(12,27,47,.68)!important}
[data-testid="stAlert"]{border-radius:12px!important}
.stCaption{color:#8fa9c5!important}

/* Signature hero: more depth, light trails and a live-market glow */
.sp-premium-hero{
  min-height:158px!important;padding:27px 30px!important;margin:15px 0 25px!important;
  border:1px solid rgba(97,187,255,.34)!important;border-radius:23px!important;
  background:
    radial-gradient(circle at 82% 45%,rgba(0,218,205,.18),transparent 22%),
    radial-gradient(circle at 68% 5%,rgba(67,115,255,.27),transparent 32%),
    linear-gradient(112deg,#0b1730 0%,#10284a 48%,#0b2939 100%)!important;
  box-shadow:0 22px 58px rgba(0,0,0,.30),inset 0 1px 0 rgba(255,255,255,.08),0 0 36px rgba(28,143,255,.08)!important;
}
.sp-premium-hero:before{
  width:310px!important;height:310px!important;right:8%!important;top:-185px!important;
  background:radial-gradient(circle,rgba(34,211,238,.28),rgba(37,99,235,.10) 42%,transparent 70%)!important;
  filter:blur(12px)!important;
}
.sp-premium-hero:after{
  width:34%!important;left:-48%!important;
  background:linear-gradient(90deg,transparent,rgba(115,225,255,.14),rgba(255,255,255,.05),transparent)!important;
  animation:sp-premium-shine 6.5s ease-in-out infinite!important;
}
.sp-premium-copy{max-width:78%}
.sp-premium-kicker{display:flex;align-items:center;gap:9px;color:#77e7f2!important;font-size:10px!important;letter-spacing:2.6px!important}
.sp-premium-kicker:before{content:"";width:7px;height:7px;border-radius:50%;background:#43edb4;box-shadow:0 0 12px #43edb4;animation:sp-pulse 1.8s infinite}
.sp-premium-title{font-size:clamp(23px,3vw,34px)!important;font-weight:900!important;letter-spacing:-1.3px;text-shadow:0 4px 24px rgba(0,0,0,.28)}
.sp-premium-subtitle{font-size:13px!important;color:#b8d2e9!important;line-height:1.6;max-width:700px}
.sp-premium-art{width:150px!important;height:104px!important;flex-basis:150px!important;filter:drop-shadow(0 0 18px rgba(51,190,255,.22))}
.sp-premium-orbit{width:82px!important;height:82px!important;border:1px solid rgba(96,220,255,.72)!important;box-shadow:0 0 24px rgba(37,181,255,.10),inset 0 0 18px rgba(37,181,255,.08)}
.sp-premium-orbit.alt{width:112px!important;height:66px!important;border-color:rgba(56,230,181,.62)!important}
.sp-premium-core{width:34px!important;height:34px!important;border-radius:11px!important;background:linear-gradient(135deg,#3c75ff,#04c9c4)!important;box-shadow:0 0 34px rgba(33,198,255,.68)!important}
.sp-premium-bars i{width:7px!important;border-radius:7px!important;box-shadow:0 0 13px rgba(60,207,255,.34)}
.sp-premium-ring{width:82px!important;height:82px!important;box-shadow:0 0 26px rgba(52,211,153,.16),inset 0 0 18px rgba(52,211,153,.08)}
.sp-premium-star{font-size:55px!important;color:#8beaff!important;text-shadow:0 0 12px #38bdf8,0 0 32px rgba(56,189,248,.65)!important}

/* Exchange animation panel: richer glass + glowing chart */
.sp-market-shell{
  position:relative;border:1px solid rgba(91,174,230,.27)!important;border-radius:20px!important;
  background:radial-gradient(circle at 85% 0%,rgba(0,200,190,.12),transparent 34%),linear-gradient(135deg,#0d1d34,#102b43 58%,#091a2d)!important;
  box-shadow:0 18px 48px rgba(0,0,0,.27),inset 0 1px 0 rgba(255,255,255,.06)!important;
}
.sp-stock-chart{height:145px!important;border-color:rgba(65,178,235,.26)!important;border-radius:14px!important;background-size:22px 22px,22px 22px,auto!important}
.sp-candle{filter:drop-shadow(0 0 5px currentColor)}
.sp-ticker-window{border-color:rgba(94,169,221,.22)!important}
.sp-ticker-item{letter-spacing:.02em}

/* Page-load reveal and reduced-motion accessibility */
@keyframes sp-wow-enter{0%{opacity:0;transform:translateY(13px) scale(.995);filter:blur(3px)}100%{opacity:1;transform:translateY(0) scale(1);filter:blur(0)}}
.stApp [data-testid="stVerticalBlock"]>div[data-testid="stVerticalBlockBorderWrapper"]{animation:sp-wow-enter .55s ease both}
@media(max-width:760px){
 .sp-premium-hero{padding:20px!important;min-height:125px!important}
 .sp-premium-copy{max-width:100%}.sp-premium-art{width:88px!important;flex-basis:88px!important;transform:scale(.78)}
 .sp-premium-title{font-size:22px!important}.stTabs [data-baseweb="tab"]{padding:0 9px;font-size:12px}
}
@media(prefers-reduced-motion:reduce){
 .stApp:before,.sp-premium-hero,.sp-premium-hero:before,.sp-premium-hero:after,
 .sp-premium-orbit,.sp-premium-orbit.alt,.sp-premium-core,.sp-premium-bars i,
 .sp-premium-ring:before,.sp-premium-ring:after,.sp-premium-star,
 .sp-market-shell *,.stApp [data-testid="stVerticalBlock"]>div[data-testid="stVerticalBlockBorderWrapper"]{
  animation:none!important;transition:none!important;filter:none!important
 }
}

</style>''', unsafe_allow_html=True)


def render_premium_hero(title, subtitle, section="dashboard", art="orbit"):
    safe_title = html.escape(str(title))
    safe_subtitle = html.escape(str(subtitle))
    if art == "bars":
        artwork = '<div class="sp-premium-bars">' + ''.join(f'<i style="height:{h}px"></i>' for h in (18, 34, 25, 48, 30, 42, 21, 38, 27)) + '</div>'
    elif art == "ring":
        artwork = '<div class="sp-premium-ring"><span>✓</span></div>'
    elif art == "star":
        artwork = '<div class="sp-premium-star">✦</div>'
    else:
        artwork = '<div class="sp-premium-orbit"></div><div class="sp-premium-orbit alt"></div><div class="sp-premium-core">↗</div>'
    st.markdown(f"""<section class="sp-premium-hero {html.escape(str(section))}">
      <div class="sp-premium-copy"><div class="sp-premium-kicker">STOCKPILOT AI · {html.escape(str(section).upper())}</div>
      <div class="sp-premium-title">{safe_title}</div><div class="sp-premium-subtitle">{safe_subtitle}</div></div>
      <div class="sp-premium-art">{artwork}</div></section>""", unsafe_allow_html=True)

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
        # Safe, additive migration: existing holdings and transactions are preserved.
        holding_columns = {row['name'] for row in con.execute('PRAGMA table_info(holdings)').fetchall()}
        if 'stop_loss' not in holding_columns:
            con.execute('ALTER TABLE holdings ADD COLUMN stop_loss REAL')
        if 'target_price' not in holding_columns:
            con.execute('ALTER TABLE holdings ADD COLUMN target_price REAL')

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

def _money(value):
    """Convert an input to a finite, positive amount rounded to paise."""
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
        # Acquire the SQLite write lock before reading the balance. This avoids
        # two simultaneous requests spending or withdrawing the same balance.
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT cash FROM users WHERE username=?", (username,)
        ).fetchone()
        if row is None:
            return False, "User not found."

        cash = Decimal(str(row["cash"]))
        if kind == "WITHDRAW" and amount > cash:
            return False, "Insufficient virtual balance."

        new_cash = cash + amount if kind == "DEPOSIT" else cash - amount
        con.execute(
            "UPDATE users SET cash=? WHERE username=?",
            (float(new_cash), username),
        )
        con.execute(
            """INSERT INTO transactions
            (username, kind, amount, created_at)
            VALUES (?, ?, ?, ?)""",
            (username, kind, float(amount), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    return True, f"{kind.title()} successful. New balance: ₹{new_cash:,.2f}"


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
        if (not quantity.is_finite() or quantity < 1
                or quantity != quantity.to_integral_value()):
            return False, "Quantity must be a whole number of at least 1."
        if not unit_price.is_finite() or unit_price <= 0:
            return False, "Enter a valid price greater than zero."
        quantity_int = int(quantity)
        unit_price = unit_price.quantize(Decimal("0.01"))
        amount = (quantity * unit_price).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError, TypeError):
        return False, "Invalid quantity or price."

    if unit_price <= 0 or amount <= 0:
        return False, "Invalid quantity or price."

    with db() as con:
        # Lock before reading cash/holdings so every trade is all-or-nothing.
        con.execute("BEGIN IMMEDIATE")
        user = con.execute(
            "SELECT cash FROM users WHERE username=?", (username,)
        ).fetchone()
        if user is None:
            return False, "User not found."

        holding = con.execute(
            """SELECT quantity, avg_price FROM holdings
            WHERE username=? AND symbol=?""",
            (username, symbol),
        ).fetchone()
        cash = Decimal(str(user["cash"]))
        owned = int(holding["quantity"]) if holding else 0

        if side == "BUY":
            if amount > cash:
                return False, "Insufficient virtual cash."

            new_qty = owned + quantity_int
            old_value = (
                Decimal(owned) * Decimal(str(holding["avg_price"]))
                if holding else Decimal("0")
            )
            new_avg = ((old_value + amount) / Decimal(new_qty)).quantize(Decimal("0.01"))

            con.execute(
                "UPDATE users SET cash=? WHERE username=?",
                (float(cash - amount), username),
            )
            con.execute(
                """INSERT INTO holdings(username, symbol, quantity, avg_price)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(username, symbol) DO UPDATE SET
                    quantity=excluded.quantity,
                    avg_price=excluded.avg_price""",
                (username, symbol, new_qty, float(new_avg)),
            )
        else:
            if quantity_int > owned:
                return False, f"You own only {owned} shares of {symbol}."

            new_qty = owned - quantity_int
            con.execute(
                "UPDATE users SET cash=? WHERE username=?",
                (float(cash + amount), username),
            )
            if new_qty == 0:
                con.execute(
                    "DELETE FROM holdings WHERE username=? AND symbol=?",
                    (username, symbol),
                )
            else:
                con.execute(
                    "UPDATE holdings SET quantity=? WHERE username=? AND symbol=?",
                    (new_qty, username, symbol),
                )

        con.execute(
            """INSERT INTO transactions
            (username, kind, symbol, quantity, price, amount, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (username, side, symbol, quantity_int, float(unit_price), float(amount),
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )

    return True, (
        f"{side.title()} order simulated: {quantity_int} {symbol} "
        f"at ₹{unit_price:,.2f}."
    )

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
    """Return the latest available Yahoo Finance intraday price (may be delayed)."""
    try:
        h = yf.Ticker(ticker).history(period='1d', interval='1m', auto_adjust=False)
        if h.empty:
            h = yf.Ticker(ticker).history(period='5d', interval='15m', auto_adjust=False)
        h = h.dropna(subset=['Close'])
        if h.empty:
            return None
        return {'price': float(h['Close'].iloc[-1]), 'time': str(h.index[-1])}
    except Exception:
        return None


@st.cache_data(ttl=60)
def get_yahoo_intraday(ticker):
    """Fetch Yahoo Finance intraday OHLC candles for the selected NSE stock."""
    try:
        frame = yf.Ticker(ticker).history(
            period='1d', interval='1m', auto_adjust=False
        )
        if frame.empty:
            # Some symbols/accounts return no one-minute candles; try a wider interval.
            frame = yf.Ticker(ticker).history(
                period='5d', interval='15m', auto_adjust=False
            )
        if frame.empty:
            return pd.DataFrame()
        frame = frame.dropna(subset=['Close']).copy()
        frame.index.name = 'Time'
        frame = frame.reset_index()
        if 'Time' not in frame.columns:
            frame = frame.rename(columns={frame.columns[0]: 'Time'})
        return frame
    except Exception:
        return pd.DataFrame()

def label_prediction(value, labels):
    try: value=value.item()
    except (AttributeError,ValueError): pass
    if isinstance(labels,dict): return str({v:k for k,v in labels.items()}.get(value,value))
    if isinstance(labels,(list,tuple)):
        try: return str(labels[int(value)])
        except (ValueError,TypeError,IndexError): pass
    return str(value)

def build_analysis_signal(prediction, probabilities, latest_row):
    """Create a cautious directional signal from model output and historical indicators."""
    label = str(prediction or '').strip().upper()
    confidence = max((float(item.get('Probability', 0.0)) for item in probabilities), default=None)
    if any(word in label for word in ('UP', 'BULL', 'BUY', 'POSITIVE')):
        direction = 'BULLISH'
    elif any(word in label for word in ('DOWN', 'BEAR', 'SELL', 'NEGATIVE')):
        direction = 'BEARISH'
    elif any(word in label for word in ('FLAT', 'HOLD', 'NEUTRAL', 'SIDEWAYS')):
        direction = 'NEUTRAL'
    else:
        direction = 'UNKNOWN'

    ma5 = pd.to_numeric(pd.Series([latest_row.get('MA_5')]), errors='coerce').iloc[0]
    ma10 = pd.to_numeric(pd.Series([latest_row.get('MA_10')]), errors='coerce').iloc[0]
    rsi = pd.to_numeric(pd.Series([latest_row.get('RSI_14')]), errors='coerce').iloc[0]
    ma_available = pd.notna(ma5) and pd.notna(ma10)
    rsi_available = pd.notna(rsi)

    if direction == 'NEUTRAL':
        signal = 'HOLD'
        reason = 'The model predicts a flat or neutral direction.'
    elif direction == 'UNKNOWN' or confidence is None:
        signal = 'HOLD'
        reason = 'A directional class or model probability is unavailable.'
    elif confidence < 0.60:
        signal = 'HOLD'
        reason = 'Model confidence is below the configured 60% signal threshold.'
    elif direction == 'BULLISH':
        confirmed = (not ma_available or ma5 > ma10) and (not rsi_available or 35 <= rsi <= 70)
        signal = 'BUY' if confirmed else 'HOLD'
        reason = ('Bullish model output has supporting moving-average/RSI conditions.' if confirmed
                  else 'Bullish model output is not fully supported by the available moving-average/RSI checks.')
    else:
        confirmed = (not ma_available or ma5 < ma10) and (not rsi_available or 30 <= rsi <= 65)
        signal = 'SELL' if confirmed else 'HOLD'
        reason = ('Bearish model output has supporting moving-average/RSI conditions.' if confirmed
                  else 'Bearish model output is not fully supported by the available moving-average/RSI checks.')
    return signal, direction, confidence, reason


def build_signal_score(direction, confidence, latest_row):
    """Build an explainable indicator score; this is not a calibrated probability."""
    ma5 = pd.to_numeric(pd.Series([latest_row.get('MA_5')]), errors='coerce').iloc[0]
    ma10 = pd.to_numeric(pd.Series([latest_row.get('MA_10')]), errors='coerce').iloc[0]
    rsi = pd.to_numeric(pd.Series([latest_row.get('RSI_14')]), errors='coerce').iloc[0]
    score = 50.0
    notes = []
    if confidence is not None:
        confidence_points = max(0.0, min(20.0, (float(confidence) - 0.5) * 40.0))
        score += confidence_points if direction == 'BULLISH' else -confidence_points if direction == 'BEARISH' else 0
        notes.append(f'Model probability: {float(confidence):.1%}')
    if pd.notna(ma5) and pd.notna(ma10):
        if ma5 > ma10:
            score += 15
            notes.append('MA_5 is above MA_10 (positive short-term trend)')
        elif ma5 < ma10:
            score -= 15
            notes.append('MA_5 is below MA_10 (negative short-term trend)')
        else:
            notes.append('MA_5 and MA_10 are equal')
    else:
        notes.append('Moving-average confirmation unavailable')
    if pd.notna(rsi):
        if 50 <= rsi <= 70:
            score += 10
            notes.append(f'RSI {rsi:.1f}: positive but not above 70')
        elif 30 <= rsi < 50:
            score -= 5
            notes.append(f'RSI {rsi:.1f}: momentum is not strong')
        elif rsi > 70:
            score -= 15
            notes.append(f'RSI {rsi:.1f}: high/overbought zone; chase risk')
        else:
            score -= 10
            notes.append(f'RSI {rsi:.1f}: low momentum zone')
    else:
        notes.append('RSI confirmation unavailable')
    score = max(0.0, min(100.0, score))
    return score, notes


def build_risk_plan(price, atr_pct):
    """Calculate indicative ATR-based levels; these are not broker orders."""
    try:
        price, atr_pct = float(price), float(atr_pct)
        if not (pd.notna(price) and pd.notna(atr_pct) and price > 0 and atr_pct > 0):
            return None
        distance = price * atr_pct / 100.0
        return {
            'entry': price,
            'buy_stop': price - distance,
            'buy_target': price + 2 * distance,
            'sell_stop': price + distance,
            'sell_target': price - 2 * distance,
            'atr_pct': atr_pct,
        }
    except (TypeError, ValueError):
        return None


def render_market_motion(symbol, price, source_label, quote_time,
                         reference_close, is_upstox=False):
    """Display an animated stock-market visual; candles are decorative."""
    safe_symbol = html.escape(str(symbol))
    safe_price = f"₹{float(price):,.2f}"
    safe_source = html.escape(str(source_label))
    safe_time = html.escape(str(quote_time or "Timestamp unavailable"))

    try:
        baseline = float(reference_close)
        change = float(price) - baseline
        change_pct = change / baseline * 100.0 if baseline else 0.0
        change_text = f"{change:+,.2f} ({change_pct:+.2f}%) vs latest dataset close"
        trend = "up" if change >= 0 else "down"
    except (TypeError, ValueError):
        change_text = "Change comparison unavailable"
        trend = "up"

    dot_class = "upstox" if is_upstox else ""
    source_text = "UPSTOX STREAM" if is_upstox else "LATEST AVAILABLE QUOTE"
    ticker = (
        f'<span class="sp-ticker-item"><b>{safe_symbol}</b>{safe_price} '
        f'<span class="{trend}">{html.escape(change_text)}</span></span>'
        f'<span class="sp-ticker-item"><b>DATA SOURCE</b>{safe_source}</span>'
        f'<span class="sp-ticker-item"><b>AI ENGINE</b>Monitoring {safe_symbol}</span>'
        f'<span class="sp-ticker-item"><b>QUOTE TIME</b>{safe_time}</span>'
    )

    candles = [
        ("green", 30), ("red", 42), ("green", 54), ("green", 36),
        ("red", 28), ("green", 63), ("green", 46), ("red", 38),
        ("green", 70), ("green", 52), ("red", 34), ("green", 61),
        ("green", 43), ("red", 30), ("green", 68), ("green", 50),
    ]
    candle_html = "".join(
        f'<span class="sp-candle {color}" style="height:{height}px;animation-delay:{i * 0.12}s"></span>'
        for i, (color, height) in enumerate(candles)
    )

    st.markdown(f"""<div class="sp-market-shell">
      <div class="sp-market-top">
        <div>
          <div class="sp-market-kicker"><span class="sp-live-dot {dot_class}"></span>STOCKPILOT AI · {source_text}</div>
          <div class="sp-market-price">{safe_symbol} &nbsp; {safe_price}</div>
          <div class="sp-market-meta">{html.escape(change_text)} · {safe_source} · {safe_time}</div>
        </div>
        <div style="text-align:right">
          <div class="sp-market-kicker">STOCK MARKET ANALYSIS</div>
          <div style="font-size:14px;font-weight:800;color:#dbeafe">AI Stock Monitoring</div>
          <div class="sp-market-meta">Animated stock-market visual</div>
        </div>
      </div>
      <div class="sp-stock-chart">
        <div class="sp-chart-heading">{safe_symbol} · MARKET MOVEMENT</div>
        <div class="sp-chart-status">STOCK ANALYSIS</div>
        <div class="sp-candles">{candle_html}</div>
        <div class="sp-chart-scan"></div>
      </div>
      <div class="sp-ticker-window"><div class="sp-ticker-track">{ticker}{ticker}</div></div>
    </div>""", unsafe_allow_html=True)


# ---------- authentication ----------
def auth_screen():
    render_premium_hero('Your intelligent stock workspace', 'Secure sign-in · AI-powered market analysis · Simulated trading', 'login', 'orbit')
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
            # Stop any active stream and clear broker credentials/data before logout.
            stream = st.session_state.get('upstox_stream')
            if stream:
                try:
                    stream.stop()
                except Exception:
                    pass
            for key in list(st.session_state.keys()):
                if key == 'user' or key.startswith('upstox_'):
                    st.session_state.pop(key, None)
            st.rerun()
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
        st.caption('Market data source: Yahoo Finance (may be delayed).')
        if st.button('🔄 Refresh Yahoo quote', use_container_width=True):
            live_quote.clear()
            get_yahoo_intraday.clear()
            st.rerun()
    # Yahoo Finance is the primary quote source in this configuration.
    # Its one-minute interval data may be delayed and is not an exchange-grade live feed.
    quote=live_quote(symbol+'.NS'); ticker_price=quote['price'] if quote else None
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=60_000, key='stockpilot_yahoo_auto_refresh')
    except ImportError:
        pass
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
    analysis_signal, model_direction, model_confidence, signal_reason = build_analysis_signal(
        prediction_label, probabilities, latest
    )
    signal_score, signal_checks = build_signal_score(model_direction, model_confidence, latest)
    dataset_date = pd.to_datetime(latest.Date, errors='coerce')
    dataset_age_days = (pd.Timestamp.now().normalize() - dataset_date.normalize()).days if pd.notna(dataset_date) else None
    st.markdown(f'### {symbol} overview')
    m1,m2,m3,m4=st.columns(4)
    m1.metric('Reference price',f'₹{ref_price:,.2f}')
    m2.metric('Quote status', 'Upstox live feed' if live_tick and live_tick.get('ltp') is not None else ('Yahoo delayed/fallback' if quote else 'Historical close'))
    m3.metric('Historical rows',f'{len(stock):,}')
    m4.metric('Latest dataset date',latest.Date.strftime('%d %b %Y'))
    signal_col, direction_col, confidence_col = st.columns(3)
    signal_col.metric('AI analysis signal', analysis_signal)
    direction_col.metric('Model direction', model_direction)
    confidence_col.metric(
        'Model confidence',
        f'{model_confidence:.1%}' if model_confidence is not None else 'Unavailable'
    )
    st.caption('Signal is a rule-based interpretation of the saved model and historical indicators; it does not place an order.')
    if quote:
        st.caption(f"Yahoo Finance quote timestamp: {quote.get('time', 'not supplied')} · Quotes may be delayed; refreshes approximately every 60 seconds when auto-refresh is installed.")
    elif ticker_price is None:
        st.warning('Yahoo Finance did not return a quote. The displayed reference price is the latest close in your local historical dataset, not a live price.')
    if dataset_age_days is not None:
        if dataset_age_days > 7:
            st.warning(f'Model data freshness: dataset is {dataset_age_days} days old (latest row: {dataset_date:%d %b %Y}). Predictions and indicators may be stale.')
        elif dataset_age_days > 2:
            st.info(f'Model data freshness: latest dataset row is {dataset_age_days} days old ({dataset_date:%d %b %Y}).')
        else:
            st.success(f'Model data freshness: latest dataset row is {dataset_date:%d %b %Y}.')
    quote_source = 'Upstox genuine market stream' if live_tick and live_tick.get('ltp') is not None else ('Yahoo Finance delayed quote' if quote else 'Local historical dataset close')
    quote_timestamp = (live_tick.get('last_trade_time') if live_tick else (quote.get('time') if quote else 'Historical dataset'))
    render_market_motion(
        symbol, ref_price, quote_source, quote_timestamp, latest.get('Close', ref_price),
        is_upstox=bool(live_tick and live_tick.get('ltp') is not None)
    )
    dash,lab,assistant,wallet,portfolio,watch,broker=st.tabs(['📊 Dashboard','🧠 AI Prediction','💬 AI Assistant','💰 Wallet','💼 Portfolio','⭐ Watchlist','🔌 Upstox'])
    with dash:
        render_premium_hero('Market dashboard', 'Track price movement, historical candles and market context in one place.', 'dashboard', 'orbit')
        st.markdown('#### How a real stock exchange moves prices')
        ex1, ex2, ex3, ex4 = st.columns(4)
        ex1.markdown('**1 · BUY orders**\n\nBuyers submit the maximum price they are willing to pay (bid).')
        ex2.markdown('**2 · SELL orders**\n\nSellers submit the minimum price they are willing to accept (ask).')
        ex3.markdown('**3 · Order matching**\n\nThe exchange matches compatible buy and sell orders.')
        ex4.markdown('**4 · Last traded price**\n\nThe displayed price changes when trades execute at new prices.')
        st.caption('This panel explains exchange mechanics. StockPilot only displays a genuine broker feed when Upstox is connected; Yahoo quotes may be delayed. No synthetic bid/ask values are presented as real market depth.')
        st.markdown('#### Historical price chart')
        chart = stock.tail(250)
        fig = go.Figure(go.Candlestick(
            x=chart.Date,
            open=chart.Open,
            high=chart.High,
            low=chart.Low,
            close=chart.Close,
            name=symbol
        ))
        if ticker_price is not None:
            fig.add_hline(
                y=ref_price,
                line_dash='dash',
                line_color='#22c55e',
                annotation_text=f'Latest available ₹{ref_price:,.2f}',
                annotation_position='top left'
            )
        fig.update_layout(
            template='plotly_dark', height=470,
            xaxis_rangeslider_visible=False,
            paper_bgcolor='#0b1220', plot_bgcolor='#111c30',
            font_color='white'
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('#### Yahoo Finance intraday price movement')
        intraday = get_yahoo_intraday(symbol + '.NS')
        if not intraday.empty and {'Time', 'Close'}.issubset(intraday.columns):
            intraday = intraday.sort_values('Time').dropna(subset=['Close'])
            intraday_fig = go.Figure()
            intraday_fig.add_trace(go.Scatter(
                x=intraday['Time'], y=intraday['Close'],
                mode='lines', name='Yahoo intraday price',
                line=dict(width=2)
            ))
            intraday_fig.update_layout(
                template='plotly_dark', height=350,
                xaxis_title='Time', yaxis_title='Price (₹)',
                paper_bgcolor='#0b1220', plot_bgcolor='#111c30',
                font_color='white'
            )
            st.plotly_chart(intraday_fig, use_container_width=True)

            first_price = float(intraday['Close'].iloc[0])
            last_price = float(intraday['Close'].iloc[-1])
            change = last_price - first_price
            change_pct = (change / first_price * 100) if first_price else 0.0
            st.metric(
                'Intraday price change',
                f'₹{change:,.2f}',
                f'{change_pct:.2f}%'
            )
            st.caption(
                'Intraday candles are supplied by Yahoo Finance and may be delayed. '
                'They are not a guaranteed real-time exchange feed.'
            )
        else:
            st.warning(
                'Yahoo Finance intraday candles are currently unavailable. '
                'The historical chart remains available above.'
            )

        if live_tick and live_tick.get('ltp') is not None:
            st.caption(
                f"Upstox tick · LTP ₹{live_tick['ltp']:,.2f} · "
                f"Last trade time: {live_tick.get('last_trade_time') or 'not supplied'}. "
                'Historical candles remain sourced from your existing dataset.'
            )
            history_key = f'upstox_price_history_{symbol}'
            tick_history = st.session_state.setdefault(history_key, [])
            raw_tick_time = live_tick.get('last_trade_time')
            if isinstance(raw_tick_time, (int, float)) or (
                isinstance(raw_tick_time, str) and raw_tick_time.isdigit()
            ):
                parsed_tick_time = pd.to_datetime(
                    int(raw_tick_time), unit='ms', utc=True
                ).tz_convert('Asia/Kolkata').tz_localize(None)
            else:
                parsed_tick_time = pd.to_datetime(raw_tick_time, errors='coerce')
            if pd.isna(parsed_tick_time):
                parsed_tick_time = pd.Timestamp.now()
            tick_time = parsed_tick_time.isoformat(timespec='seconds')
            tick_price = float(live_tick['ltp'])
            if (
                not tick_history
                or tick_history[-1].get('price') != tick_price
                or tick_history[-1].get('time') != tick_time
            ):
                tick_history.append({'time': tick_time, 'price': tick_price})
                del tick_history[:-300]
            if len(tick_history) >= 2:
                live_chart = pd.DataFrame(tick_history)
                live_chart['time'] = pd.to_datetime(
                    live_chart['time'], errors='coerce'
                )
                live_chart = live_chart.dropna(subset=['time']).set_index('time')
                st.markdown('#### Live price movement · genuine Upstox ticks')
                st.line_chart(
                    live_chart[['price']], height=220,
                    use_container_width=True
                )
            else:
                st.info('Waiting for the next genuine Upstox tick to draw the live movement chart.')

        st.subheader('Technical indicators')
        cols = st.columns(4)
        for i, key in enumerate([
            'RSI_14', 'MA_5', 'MA_10', 'Volatility_5',
            'BB_WIDTH_PCT', 'ATR_14_PCT', 'MOMENTUM_5', 'VOLUME_RATIO_20'
        ]):
            if key in stock and pd.notna(latest.get(key)):
                cols[i % 4].metric(key, f'{latest[key]:.3f}')
        st.subheader('Recent records')
        st.dataframe(
            stock[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
            .tail(20).sort_values('Date', ascending=False),
            use_container_width=True, hide_index=True
        )
    with lab:
        render_premium_hero('AI prediction engine', 'Explore saved-model output, technical indicators and experimental directional signals.', 'prediction', 'bars')
        st.subheader('Model prediction')
        st.write(f'Stock: **{symbol}**  |  Model: **{model_name}**')
        if prediction_error: st.error(prediction_error)
        elif prediction_label:
            st.metric('Raw model prediction', prediction_label)
            signal_color = {'BUY': 'success', 'SELL': 'error', 'HOLD': 'info'}.get(analysis_signal, 'info')
            getattr(st, signal_color)(f'**Analysis signal: {analysis_signal}** — {signal_reason}')
            st.caption('The model uses the latest historical dataset row, not the current Yahoo/Upstox quote.')
            if model_confidence is not None:
                st.metric('Highest model class probability', f'{model_confidence:.1%}')
                st.progress(max(0.0, min(1.0, float(model_confidence))))
                st.caption('This is the model’s class probability, not a calibrated chance of making a profit.')
            else:
                st.info('This saved model does not provide predict_proba(); confidence cannot be calculated.')
            st.markdown('**Combined indicator score (experimental)**')
            st.metric('Directional score', f'{signal_score:.0f}/100')
            st.progress(signal_score / 100.0)
            for check in signal_checks:
                st.write('• ' + check)
            if probabilities:
                pdf=pd.DataFrame(probabilities).sort_values('Probability', ascending=False)
                st.bar_chart(pdf.set_index('Class'))
                st.dataframe(pdf,use_container_width=True,hide_index=True)
            st.markdown('**Technical confirmation**')
            t1,t2,t3=st.columns(3)
            t1.metric('RSI (14)', f"{latest['RSI_14']:.2f}" if pd.notna(latest.get('RSI_14')) else 'Unavailable')
            t2.metric('MA (5)', f"₹{latest['MA_5']:,.2f}" if pd.notna(latest.get('MA_5')) else 'Unavailable')
            t3.metric('MA (10)', f"₹{latest['MA_10']:,.2f}" if pd.notna(latest.get('MA_10')) else 'Unavailable')
            st.write(f'Model input features: {len(features)}')
            st.divider()
            st.markdown('**🎯 Stop-loss and target calculator**')
            atr_raw = pd.to_numeric(pd.Series([latest.get('ATR_14_PCT')]), errors='coerce').iloc[0]
            risk_plan = build_risk_plan(ref_price, atr_raw) if pd.notna(atr_raw) else None
            if risk_plan:
                r1, r2, r3 = st.columns(3)
                r1.metric('Reference entry', f"₹{risk_plan['entry']:,.2f}")
                r2.metric('ATR volatility', f"{risk_plan['atr_pct']:.2f}%")
                r3.metric('Risk / reward', '1 : 2')
                buy_a, buy_b, buy_c = st.columns(3)
                buy_a.metric('Hypothetical BUY stop', f"₹{risk_plan['buy_stop']:,.2f}")
                buy_b.metric('Hypothetical BUY target', f"₹{risk_plan['buy_target']:,.2f}")
                buy_c.metric('BUY entry', f"₹{risk_plan['entry']:,.2f}")
                sell_a, sell_b, sell_c = st.columns(3)
                sell_a.metric('Hypothetical SELL stop', f"₹{risk_plan['sell_stop']:,.2f}")
                sell_b.metric('Hypothetical SELL target', f"₹{risk_plan['sell_target']:,.2f}")
                sell_c.metric('SELL entry', f"₹{risk_plan['entry']:,.2f}")
                st.caption('Indicative levels use historical ATR and the current available reference price. They are not active orders or guarantees. The indicator data date may differ from the quote timestamp.')
            else:
                st.info('ATR data is unavailable for this stock; stop-loss and target levels cannot be calculated.')
        st.warning('Experimental model output only. The 60% threshold is a simple app rule, not a calibrated guarantee. Prior project evaluation did not beat the majority-class baseline. This is not financial advice and does not place trades.')
    with assistant:
        render_premium_hero('StockPilot assistant', 'Ask questions about the selected stock, model output and historical indicators.', 'assistant', 'star')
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
        render_premium_hero('Virtual wallet', 'Manage demo funds and review simulated wallet transactions.', 'wallet', 'ring')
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
        render_premium_hero('Paper trading portfolio', 'Practice BUY and SELL using virtual cash; no real-money order is placed here.', 'portfolio', 'bars')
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
                holds=pd.read_sql_query('SELECT symbol,quantity,avg_price,stop_loss,target_price FROM holdings WHERE username=? ORDER BY symbol',con,params=(username,))
                tx=pd.read_sql_query('SELECT kind,symbol,quantity,price,amount,created_at FROM transactions WHERE username=? ORDER BY id DESC LIMIT 50',con,params=(username,))
            if not holds.empty:
                quote_map = {}
                for held_symbol in holds.symbol:
                    held_quote = live_quote(held_symbol + '.NS')
                    quote_map[held_symbol] = float(held_quote['price']) if held_quote and held_quote.get('price') else None
                holds['Reference price'] = holds.symbol.map(quote_map)
                holds['Price source'] = holds['Reference price'].apply(lambda x: 'Yahoo delayed' if pd.notna(x) else 'Average cost fallback')
                holds['Valuation price'] = holds['Reference price'].fillna(holds.avg_price)
                holds['Invested amount'] = holds.quantity * holds.avg_price
                holds['Market value'] = holds.quantity * holds['Valuation price']
                holds['Unrealized P/L'] = holds['Market value'] - holds['Invested amount']
                holds['Return %'] = holds.apply(lambda r: (r['Unrealized P/L'] / r['Invested amount'] * 100) if r['Invested amount'] else 0.0, axis=1)
                invested_total = float(holds['Invested amount'].sum())
                market_total = float(holds['Market value'].sum())
                pnl_total = float(holds['Unrealized P/L'].sum())
                cash_total = user_cash(username)
                equity_total = cash_total + market_total
                initial_capital = STARTING_CASH
                total_return = ((equity_total - initial_capital) / initial_capital * 100) if initial_capital else 0.0
                st.markdown('#### Portfolio performance')
                p1,p2,p3,p4 = st.columns(4)
                p1.metric('Invested amount', f'₹{invested_total:,.2f}')
                p2.metric('Current holdings value', f'₹{market_total:,.2f}')
                p3.metric('Unrealized P/L', f'₹{pnl_total:,.2f}', f'{(pnl_total / invested_total * 100):.2f}%' if invested_total else '0.00%')
                p4.metric('Total virtual equity', f'₹{equity_total:,.2f}', f'{total_return:.2f}% vs starting cash')
                st.caption('Portfolio valuations use Yahoo Finance delayed/fallback quotes where available; if a quote is unavailable, average cost is used. Total virtual equity = wallet cash + holdings value.')
                display_cols = ['symbol','quantity','avg_price','Reference price','Market value','Invested amount','Unrealized P/L','Return %','stop_loss','target_price','Price source']
                st.subheader('Holdings')
                st.dataframe(holds[display_cols].rename(columns={'symbol':'Symbol','quantity':'Quantity','avg_price':'Average cost','stop_loss':'Stop-loss','target_price':'Target'}),use_container_width=True,hide_index=True)
                st.markdown('#### Stop-loss / target monitoring')
                st.caption('Alerts only. StockPilot will not automatically sell or place broker orders when a level is reached.')
                for _, holding_row in holds.iterrows():
                    held_symbol = holding_row['symbol']
                    current = holding_row['Valuation price']
                    has_live_reference = pd.notna(holding_row['Reference price'])
                    sl = holding_row['stop_loss']
                    target = holding_row['target_price']
                    with st.expander(f"{held_symbol} · {int(holding_row['quantity'])} shares"):
                        if not has_live_reference:
                            st.warning('A current Yahoo quote is unavailable. Monitoring alerts are paused until a quote is available; the table uses average cost only as a valuation fallback.')
                        elif pd.notna(sl) and current <= float(sl):
                            st.error(f"STOP-LOSS LEVEL REACHED: ₹{current:,.2f} ≤ ₹{float(sl):,.2f}")
                        elif pd.notna(sl):
                            st.info(f"Stop-loss: ₹{float(sl):,.2f} · current reference ₹{current:,.2f}")
                        else:
                            st.write('Stop-loss: not set')
                        if has_live_reference and pd.notna(target) and current >= float(target):
                            st.success(f"TARGET LEVEL REACHED: ₹{current:,.2f} ≥ ₹{float(target):,.2f}")
                        elif has_live_reference and pd.notna(target):
                            st.info(f"Target: ₹{float(target):,.2f} · current reference ₹{current:,.2f}")
                        else:
                            st.write('Target: not set')
                        with st.form(f"risk_levels_{held_symbol}"):
                            sl_value = st.number_input('Stop-loss price (₹; 0 clears)', min_value=0.0, value=float(sl) if pd.notna(sl) else 0.0, step=0.05, key=f"sl_{held_symbol}")
                            target_value = st.number_input('Target price (₹; 0 clears)', min_value=0.0, value=float(target) if pd.notna(target) else 0.0, step=0.05, key=f"target_{held_symbol}")
                            save_levels = st.form_submit_button('Save monitoring levels')
                        if save_levels:
                            if (sl_value > 0 and sl_value >= current) or (target_value > 0 and target_value <= current):
                                st.error('For a long holding, stop-loss should be below the current reference price and target should be above it. Adjust the values or enter 0 to clear.')
                            else:
                                with db() as con:
                                    con.execute('UPDATE holdings SET stop_loss=?, target_price=? WHERE username=? AND symbol=?', (sl_value or None, target_value or None, username, held_symbol))
                                st.success(f'Monitoring levels saved for {held_symbol}.')
                                st.rerun()
                st.metric('Portfolio unrealized P/L',f"₹{pnl_total:,.2f}")
            else:
                st.info('No holdings yet. Buy a stock to start your demo portfolio.')
                st.metric('Available virtual cash', f'₹{user_cash(username):,.2f}')
            st.subheader('Transaction history'); st.dataframe(tx,use_container_width=True,hide_index=True)
    with watch:
        render_premium_hero('Your stock watchlist', 'Keep selected NSE symbols together and review their latest available references.', 'watchlist', 'star')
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
        render_premium_hero('Upstox connection', 'Manage broker authorization and clearly separated live-market or broker features.', 'upstox', 'orbit')
        render_upstox_panel(username, symbol, trading_mode)
    st.divider(); st.caption('STOCKPILOT AI • AI analysis is experimental • Paper trading remains separate from broker trading • Not investment advice')

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        st.error('StockPilot could not complete startup. See the error details below.')
        st.exception(exc)