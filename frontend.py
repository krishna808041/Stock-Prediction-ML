"""
Stock Price Direction Predictor
================================
Predicts whether a stock's closing price will go UP or DOWN
on the next trading day using Logistic Regression & Random Forest.

Run with:
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from ml import run_pipeline

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Direction Predictor",
    page_icon="📈",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0d0d0d;
    color: #e8e8e8;
}
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; letter-spacing: -0.5px; }
.stApp { background-color: #0d0d0d; }

.card {
    background: #181818;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 20px 24px;
    margin: 10px 0;
}
.metric-label {
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #666;
    margin-bottom: 6px;
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 28px;
    font-weight: 600;
    color: #fff;
}
.up-badge {
    display: inline-block;
    background: #0d2b1a;
    color: #22c55e;
    border: 1px solid #22c55e;
    border-radius: 4px;
    padding: 4px 16px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: 2px;
}
.down-badge {
    display: inline-block;
    background: #2b0d0d;
    color: #ef4444;
    border: 1px solid #ef4444;
    border-radius: 4px;
    padding: 4px 16px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: 2px;
}
.acc-bar-bg {
    background: #2a2a2a;
    border-radius: 4px;
    height: 8px;
    width: 100%;
    margin-top: 8px;
}
.disclaimer {
    font-size: 12px;
    color: #555;
    border-top: 1px solid #222;
    padding-top: 14px;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ── Stock universe ────────────────────────────────────────────────────────────
STOCKS = {
    "Apple (AAPL)":                      "AAPL",
    "Microsoft (MSFT)":                  "MSFT",
    "Google (GOOGL)":                    "GOOGL",
    "Amazon (AMZN)":                     "AMZN",
    "Tesla (TSLA)":                      "TSLA",
    "NVIDIA (NVDA)":                     "NVDA",
    "Meta (META)":                       "META",
    "JPMorgan Chase (JPM)":              "JPM",
    "Berkshire Hathaway (BRK-B)":        "BRK-B",
    "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
    "Infosys (INFY)":                    "INFY",
}

# ── UI helper ─────────────────────────────────────────────────────────────────
def acc_card(label, acc, highlight=False):
    color  = "#facc15" if highlight else "#aaaaaa"
    border = "border-color:#facc15;" if highlight else ""
    return f"""
    <div class="card" style="{border}">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color};">{acc*100:.1f}%</div>
        <div class="acc-bar-bg">
            <div style="background:{color};height:8px;border-radius:4px;width:{min(acc*100,100):.1f}%;"></div>
        </div>
    </div>"""

# ═════════════════════════════════════════════════════════════════════════════
#  UI
# ═════════════════════════════════════════════════════════════════════════════

st.markdown("## 📈 Stock Direction Predictor")
st.markdown(
    "<span style='color:#555;font-size:13px;'>"
    "Machine Learning · Binary Classification · Real Daily OHLCV Data"
    "</span>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    selected_name = st.selectbox("Select a stock", list(STOCKS.keys()))
    ticker = STOCKS[selected_name]
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown("""
1. Downloads ~3 years of daily price data  
2. Engineers 4 simple features  
3. Trains Logistic Regression & Random Forest  
4. Predicts UP / DOWN for tomorrow  
""")
    st.markdown("---")
    st.markdown("**Features used**")
    st.markdown("""
- `daily_return` — % change in close  
- `ma5` — 5-day moving average  
- `ma10` — 10-day moving average  
- `vol_change` — % change in volume  
""")
    st.markdown("---")
    st.markdown("**Train / Test split**  \n80 % train · 20 % test  \nTime-ordered, no shuffling.")

# ── Run pipeline (all ML logic lives in ml.py) ────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def cached_pipeline(ticker):
    return run_pipeline(ticker)

with st.spinner(f"Fetching data and training models for **{ticker}** …"):
    try:
        r      = cached_pipeline(ticker)
        data_ok = True
    except Exception as e:
        data_ok = False
        err_msg = str(e)

if not data_ok:
    st.error(f"❌ Could not load data: {err_msg}")
    st.stop()

# ── Unpack results from ml.py ─────────────────────────────────────────────────
rf_pred      = r["rf_pred"]
rf_proba     = r["rf_proba"]
lr_pred      = r["lr_pred"]
lr_acc       = r["lr_acc"]
rf_acc       = r["rf_acc"]
importances  = r["importances"]
close_series = r["close_series"]
today_close  = r["today_close"]
next_close   = r["next_close"]
direction    = r["direction"]
price_sym    = r["price_sym"]
models_agree = r["models_agree"]

# ── Row 1: Today's close + Prediction ────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown(f"""
    <div class="card">
        <div class="metric-label">Today's Close ({ticker})</div>
        <div class="metric-value">{price_sym}{today_close:,.2f}</div>
    </div>""", unsafe_allow_html=True)

with col2:
    badge_cls = "up-badge" if rf_pred == 1 else "down-badge"
    st.markdown(f"""
    <div class="card">
        <div class="metric-label">Next-Day Prediction (Random Forest)</div>
        <div style="margin-top:10px;"><span class="{badge_cls}">{direction}</span></div>
    </div>""", unsafe_allow_html=True)

# ── Row 2: Est. next close + Confidence ──────────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.markdown(f"""
    <div class="card">
        <div class="metric-label">Estimated Next-Day Close</div>
        <div class="metric-value">{price_sym}{next_close:,.2f}</div>
        <div style="font-size:11px;color:#555;margin-top:4px;">Based on avg. recent daily move</div>
    </div>""", unsafe_allow_html=True)

with col4:
    conf       = max(rf_proba) * 100
    conf_color = "#22c55e" if rf_pred == 1 else "#ef4444"
    st.markdown(f"""
    <div class="card">
        <div class="metric-label">Model Confidence</div>
        <div class="metric-value" style="color:{conf_color};">{conf:.1f}%</div>
        <div class="acc-bar-bg">
            <div style="background:{conf_color};height:8px;border-radius:4px;width:{min(conf,100):.1f}%;"></div>
        </div>
    </div>""", unsafe_allow_html=True)

# ── Agreement indicator ───────────────────────────────────────────────────────
lr_lbl = "UP ▲" if lr_pred == 1 else "DOWN ▼"
lr_col = "#22c55e" if lr_pred == 1 else "#ef4444"
msg    = "✅ Both models agree" if models_agree else "⚠️ Models disagree — treat with caution"

st.markdown(f"""
<div class="card" style="padding:14px 24px;">
    <span class="metric-label">Logistic Regression also predicts: </span>
    <span style="font-family:'IBM Plex Mono',monospace;color:{lr_col};font-weight:600;">{lr_lbl}</span>
    &nbsp;&nbsp;
    <span style="font-size:12px;color:#555;">{msg}</span>
</div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Accuracy comparison ───────────────────────────────────────────────────────
st.markdown("#### 🧪 Model Accuracy on Test Set")

c5, c6, c7 = st.columns(3)
lr_better = lr_acc > rf_acc
rf_better = rf_acc > lr_acc

with c5:
    st.markdown(acc_card("Random Baseline", 0.50), unsafe_allow_html=True)

with c6:
    st.markdown(
        acc_card(
            "Logistic Regression ★" if lr_better else "Logistic Regression",
            lr_acc,
            highlight=lr_better
        ),
        unsafe_allow_html=True
    )

with c7:
    st.markdown(
        acc_card(
            "Random Forest ★" if rf_better else "Random Forest",
            rf_acc,
            highlight=rf_better
        ),
        unsafe_allow_html=True
    )

# ── Feature importances ───────────────────────────────────────────────────────
st.markdown("#### 🔍 Feature Importances (Random Forest)")
imp_df = (
    pd.DataFrame({"Feature": list(importances.keys()), "Importance": list(importances.values())})
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)
st.dataframe(imp_df.style.format({"Importance": "{:.4f}"}), hide_index=True, use_container_width=True)

# ── Explainer ─────────────────────────────────────────────────────────────────
with st.expander("📖 Why does Random Forest beat random guessing?"):
    st.markdown("""
**Random Forest** builds 200 decision trees on random data subsets, then takes a **majority vote**.

| Reason | Explanation |
|--------|-------------|
| **Ensemble voting** | Averages errors across trees, reducing noise |
| **Feature interaction** | Captures non-linear patterns (MA5 vs MA10 crossovers, etc.) |
| **Bagging** | Each tree sees a bootstrapped sample → lower variance |
| **No scaling required** | Works on raw feature magnitudes directly |

Logistic Regression assumes a **linear** boundary — too rigid for stock data.
Random Forest is more flexible without needing deep learning.
""")

# ── Price chart ───────────────────────────────────────────────────────────────
with st.expander("📊 Recent Closing Prices (last 60 days)"):
    st.line_chart(close_series.tail(60), use_container_width=True)

# ── Limitations ───────────────────────────────────────────────────────────────
with st.expander("⚠️ Limitations & Disclaimer"):
    st.markdown("""
**Why stock prediction with ML is hard:**

1. **Markets reflect millions of actors** — no model captures all signals.  
2. **Lagging features** — moving averages describe the past, not future news.  
3. **Regime change** — bull-market models may fail in bear markets.  
4. **Transaction costs** — a 55% model can still lose money after fees.  
5. **Short memory** — 3 years of data is limited for structural pattern learning.  

> ⚠️ **For EDUCATIONAL purposes only. Not financial advice.**
""")

st.markdown(
    "<div class='disclaimer'>"
    "Built with Python · scikit-learn · yfinance · Streamlit &nbsp;|&nbsp; "
    "Educational ML project · Not financial advice"
    "</div>",
    unsafe_allow_html=True,
)