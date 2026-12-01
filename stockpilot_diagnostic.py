import streamlit as st

st.set_page_config(page_title="StockPilot Diagnostic")
st.title("StockPilot Startup Diagnostic")
st.success("Streamlit started")

st.write("Checking pandas...")
import pandas as pd
st.success("Pandas OK")

st.write("Checking joblib...")
import joblib
st.success("Joblib OK")

st.write("Checking yfinance...")
import yfinance as yf
st.success("Yahoo Finance OK")

st.write("Checking Plotly...")
import plotly.graph_objects as go
st.success("Plotly OK")

st.write("Checking SQLite...")
import sqlite3
con = sqlite3.connect("stockpilot.db")
con.execute("SELECT 1")
con.close()
st.success("Database connection OK")

st.title("All startup checks completed")
