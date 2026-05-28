import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, precision_score
import joblib
import os
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Tesla Stock Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.pred-up {
    background: linear-gradient(135deg, #1a472a, #2d6a4f);
    color: #52b788;
    padding: 24px;
    border-radius: 12px;
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: 2px;
    border: 1px solid #52b788;
}
.pred-down {
    background: linear-gradient(135deg, #4c1a1a, #7f2121);
    color: #ff6b6b;
    padding: 24px;
    border-radius: 12px;
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: 2px;
    border: 1px solid #ff6b6b;
}
</style>
""", unsafe_allow_html=True)


# ─── helpers ────────────────────────────────────────────────────────────────

def rsi_category(rsi: float) -> int:
    if rsi < 30:
        return 0   # oversold
    elif rsi > 70:
        return 2   # overbought
    return 1       # neutral


RSI_LABELS = {0: "Oversold  (<30)", 1: "Neutral  (30–70)", 2: "Overbought  (>70)"}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_data(start: str, end: str) -> pd.DataFrame:
    tsla = yf.download("TSLA", start=start, end=end, auto_adjust=True, progress=False)
    if tsla.empty:
        return pd.DataFrame()

    # flatten multi-index if present
    if isinstance(tsla.columns, pd.MultiIndex):
        tsla.columns = [c[0].lower() for c in tsla.columns]
    else:
        tsla.columns = tsla.columns.str.lower()

    tsla.reset_index(inplace=True)
    tsla.rename(columns={"index": "date", "Date": "date"}, inplace=True)
    tsla.columns = tsla.columns.str.lower()
    tsla["date"] = pd.to_datetime(tsla["date"])

    # target
    tsla["up"] = ((tsla["close"] - tsla["open"]) > 0).astype(int)

    # MACD
    tsla["ema12"] = tsla["close"].ewm(span=12, adjust=False).mean()
    tsla["ema26"] = tsla["close"].ewm(span=26, adjust=False).mean()
    tsla["macd"] = tsla["ema12"] - tsla["ema26"]
    tsla["signal_line"] = tsla["macd"].ewm(span=9, adjust=False).mean()
    tsla["macd_hist"] = tsla["macd"] - tsla["signal_line"]

    # Bollinger Bands
    tsla["sma20"] = tsla["close"].rolling(20).mean()
    tsla["std20"] = tsla["close"].rolling(20).std()
    tsla["upper_band"] = tsla["sma20"] + 2 * tsla["std20"]
    tsla["lower_band"] = tsla["sma20"] - 2 * tsla["std20"]
    tsla["bandwidth"] = (tsla["upper_band"] - tsla["lower_band"]) / tsla["sma20"]

    # moving averages
    tsla["ma10"] = tsla["close"].rolling(10).mean()
    tsla["ma50"] = tsla["close"].rolling(50).mean()

    # RSI
    delta = tsla["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    tsla["rsi"] = 100 - (100 / (1 + rs))
    tsla["rsi_cat"] = tsla["rsi"].apply(lambda x: rsi_category(x) if pd.notna(x) else np.nan)

    return tsla


@st.cache_resource(show_spinner=False)
def get_model(start: str, end: str):
    """Load saved model or train on fetched data."""
    model_path = os.path.join(os.path.dirname(__file__), "svm_model.joblib")
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        return model, None, None, None

    data = fetch_data(start, end)
    if data.empty or "macd_hist" not in data.columns:
        return None, None, None, None
    df = data[["up", "macd_hist", "rsi_cat"]].dropna()
    if len(df) < 60:
        return None, None, None, None

    X = df[["macd_hist", "rsi_cat"]]
    y = df["up"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=3255, test_size=0.2
    )
    model = SVC(kernel="rbf", gamma="scale", C=1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return (
        model,
        f1_score(y_test, y_pred),
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred),
    )


# ─── sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚡ TSLA Predictor")
    st.markdown("---")

    st.subheader("Date Range")
    today = datetime.today().date()
    default_start = today - timedelta(days=3 * 365)
    start_date = st.date_input("Start", value=default_start)
    end_date = st.date_input("End", value=today)

    st.markdown("---")
    st.subheader("Manual Prediction")
    st.caption("Override with custom indicator values")
    manual_macd = st.number_input("MACD Histogram", value=0.0, step=0.01, format="%.4f")
    manual_rsi = st.slider("RSI", 0, 100, 50)
    st.caption(f"RSI category: **{RSI_LABELS[rsi_category(manual_rsi)]}**")
    run_manual = st.button("Run Prediction", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("Model: SVM (RBF, C=1)\nFeatures: MACD Histogram + RSI Category\nData: Yahoo Finance")


# ─── data + model load ──────────────────────────────────────────────────────

start_str = str(start_date)
end_str = str(end_date)

with st.spinner("Fetching Tesla data…"):
    data = fetch_data(start_str, end_str)

if data.empty:
    st.error("No data returned. Try adjusting the date range.")
    st.stop()

with st.spinner("Loading model…"):
    model, f1, acc, prec = get_model(start_str, end_str)

if model is None:
    st.error("Not enough data to train the model. Widen your date range (at least ~6 months).")
    st.stop()

latest = data.dropna(subset=["macd_hist", "rsi_cat"]).iloc[-1]


# ─── main ───────────────────────────────────────────────────────────────────

st.title("Tesla Stock Direction Predictor")
st.caption(
    f"Predicting whether TSLA closes **above** or **below** its open price · "
    f"Data from {data['date'].min().strftime('%b %d, %Y')} to {data['date'].max().strftime('%b %d, %Y')}"
)

# top KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Close", f"${latest['close']:.2f}")
k2.metric("Open", f"${latest['open']:.2f}")
k3.metric("MACD Hist", f"{latest['macd_hist']:.4f}")
k4.metric("RSI", f"{latest['rsi']:.1f}")
prev_close = data.dropna(subset=["close"]).iloc[-2]["close"] if len(data) > 1 else None
pct = ((latest["close"] - prev_close) / prev_close * 100) if prev_close else None
k5.metric("Day Change", f"{pct:+.2f}%" if pct is not None else "—")

st.divider()

# ── prediction + metrics ────────────────────────────────────────────────────
pred_col, metrics_col = st.columns([1, 1], gap="large")

with pred_col:
    st.subheader("Prediction")

    if run_manual:
        features = pd.DataFrame([[manual_macd, rsi_category(manual_rsi)]],
                                columns=["macd_hist", "rsi_cat"])
        used_macd, used_rsi = manual_macd, manual_rsi
        label = "Manual Input"
    else:
        features = pd.DataFrame([[latest["macd_hist"], latest["rsi_cat"]]],
                                columns=["macd_hist", "rsi_cat"])
        used_macd, used_rsi = latest["macd_hist"], latest["rsi"]
        label = f"Latest ({latest['date'].strftime('%b %d, %Y')})"

    pred = model.predict(features)[0]

    if pred == 1:
        st.markdown('<div class="pred-up">▲ PREDICTED UP</div>', unsafe_allow_html=True)
        st.success("Model predicts TSLA will close **above its open**.")
    else:
        st.markdown('<div class="pred-down">▼ PREDICTED DOWN</div>', unsafe_allow_html=True)
        st.error("Model predicts TSLA will close **below its open**.")

    st.caption(
        f"**{label}** — MACD Hist: `{used_macd:.4f}` · "
        f"RSI: `{used_rsi:.1f}` ({RSI_LABELS[rsi_category(used_rsi)]})"
    )

with metrics_col:
    st.subheader("Model Performance")

    if f1 is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{acc:.1%}")
        m2.metric("F1 Score", f"{f1:.3f}")
        m3.metric("Precision", f"{prec:.3f}")
    else:
        st.info("Model loaded from `svm_model.joblib` — metrics were recorded at training time.")

    clean = data.dropna(subset=["up"])
    up_n = int(clean["up"].sum())
    down_n = int((clean["up"] == 0).sum())
    fig_pie = go.Figure(go.Pie(
        labels=["Up", "Down"],
        values=[up_n, down_n],
        hole=0.45,
        marker_colors=["#52b788", "#ff6b6b"],
        textinfo="label+percent",
    ))
    fig_pie.update_layout(
        height=200, margin=dict(t=10, b=10, l=10, r=10),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    st.caption(f"Historical balance: {up_n} up days / {down_n} down days")

st.divider()

# ── charts ──────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["Price & Bollinger Bands", "MACD", "RSI"])

# Price chart
with tab1:
    p = data.dropna(subset=["sma20", "upper_band", "lower_band"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=p["date"], y=p["upper_band"],
        line=dict(color="rgba(255,107,107,0.4)", width=1),
        name="Upper Band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=p["date"], y=p["lower_band"],
        line=dict(color="rgba(82,183,136,0.4)", width=1),
        fill="tonexty", fillcolor="rgba(150,150,150,0.08)",
        name="Lower Band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=p["date"], y=p["close"],
        line=dict(color="#74c0fc", width=2), name="Close",
    ))
    fig.add_trace(go.Scatter(
        x=p["date"], y=p["sma20"],
        line=dict(color="white", width=1, dash="dot"), name="SMA (20)",
    ))
    fig.add_trace(go.Scatter(
        x=p["date"], y=p["ma10"],
        line=dict(color="#ffd43b", width=1, dash="dash"), name="MA (10)",
    ))
    fig.add_trace(go.Scatter(
        x=p["date"], y=p["ma50"],
        line=dict(color="#f783ac", width=1, dash="dash"), name="MA (50)",
    ))
    fig.update_layout(
        height=420, template="plotly_dark",
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

# MACD chart
with tab2:
    m = data.dropna(subset=["macd", "signal_line", "macd_hist"])
    colors = ["#52b788" if v >= 0 else "#ff6b6b" for v in m["macd_hist"]]
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Bar(
        x=m["date"], y=m["macd_hist"],
        marker_color=colors, name="Histogram", opacity=0.7,
    ))
    fig_macd.add_trace(go.Scatter(
        x=m["date"], y=m["macd"],
        line=dict(color="#74c0fc", width=1.5), name="MACD",
    ))
    fig_macd.add_trace(go.Scatter(
        x=m["date"], y=m["signal_line"],
        line=dict(color="#ff6b6b", width=1.5), name="Signal Line",
    ))
    fig_macd.update_layout(
        height=380, template="plotly_dark",
        xaxis_title="Date", yaxis_title="Value",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_macd, use_container_width=True)

# RSI chart
with tab3:
    r = data.dropna(subset=["rsi"])
    fig_rsi = go.Figure()
    fig_rsi.add_hrect(y0=70, y1=100, fillcolor="rgba(255,107,107,0.07)", line_width=0)
    fig_rsi.add_hrect(y0=0, y1=30, fillcolor="rgba(82,183,136,0.07)", line_width=0)
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="rgba(255,107,107,0.5)",
                      annotation_text="Overbought (70)", annotation_position="right")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="rgba(82,183,136,0.5)",
                      annotation_text="Oversold (30)", annotation_position="right")
    fig_rsi.add_trace(go.Scatter(
        x=r["date"], y=r["rsi"],
        line=dict(color="#da77f2", width=1.5), name="RSI (14)",
        fill="tozeroy", fillcolor="rgba(218,119,242,0.07)",
    ))
    fig_rsi.update_layout(
        height=320, template="plotly_dark",
        xaxis_title="Date", yaxis_title="RSI",
        yaxis=dict(range=[0, 100]),
        hovermode="x unified",
    )
    st.plotly_chart(fig_rsi, use_container_width=True)

st.divider()

# ── data table ──────────────────────────────────────────────────────────────

with st.expander("Recent Data (last 30 rows)"):
    show_cols = ["date", "open", "high", "low", "close", "volume",
                 "macd_hist", "rsi", "bandwidth", "up"]
    display = data[show_cols].dropna().tail(30).copy()
    display["up"] = display["up"].map({1: "▲ Up", 0: "▼ Down"})
    display = display.sort_values("date", ascending=False).set_index("date")
    for col in ["open", "high", "low", "close"]:
        display[col] = display[col].map("${:.2f}".format)
    display["volume"] = display["volume"].map("{:,.0f}".format)
    display["macd_hist"] = display["macd_hist"].map("{:.4f}".format)
    display["rsi"] = display["rsi"].map("{:.1f}".format)
    display["bandwidth"] = display["bandwidth"].map("{:.4f}".format)
    st.dataframe(display, use_container_width=True)
