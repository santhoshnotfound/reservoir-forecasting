import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="Hydrological Residual Forecasting",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS = Path("results")
DATA = Path("data")

# =====================================================================
# CUSTOM CSS
# =====================================================================
st.markdown("""
<style>
    .stApp { background-color: #0d1117; }
    .main .block-container { padding-top: 1.5rem; max-width: 1400px; }

    h1, h2, h3, h4, p, span, label, div { font-family: 'Inter', -apple-system, sans-serif; }
    h1 { color: #f0f6fc; font-weight: 700; }
    h2, h3 { color: #e6edf3; font-weight: 600; }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #30363d;
    }

    .kpi-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 10px;
    }
    .kpi-title { color: #8b949e; font-size: 0.8rem; font-weight: 500; text-transform: uppercase;
                 letter-spacing: 0.04em; margin-bottom: 6px; }
    .kpi-value { color: #f0f6fc; font-size: 1.9rem; font-weight: 700; line-height: 1.1; }
    .kpi-delta-amber { color: #f59e0b; font-size: 0.95rem; font-weight: 600; margin-top: 4px; }
    .kpi-delta-emerald { color: #10b981; font-size: 0.95rem; font-weight: 600; margin-top: 4px; }
    .kpi-caption { color: #6e7681; font-size: 0.78rem; margin-top: 8px; line-height: 1.4; font-style: italic; }

    .badge-rolling {
        background-color: rgba(56, 189, 248, 0.15); color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 3px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    }
    .badge-static {
        background-color: rgba(239, 68, 68, 0.15); color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 3px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    }

    .finding-block {
        background-color: #161b22; border: 1px solid #334155; border-left: 3px solid #38bdf8;
        border-radius: 10px; padding: 20px 24px; color: #c9d1d9; line-height: 1.6;
    }
    .finding-block b { color: #f0f6fc; }

    [data-testid="stDataFrame"] { border: 1px solid #30363d; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# DATA LOADING (with fallback demo data so the app always runs)
# =====================================================================

FALLBACK_METRICS = pd.DataFrame([
    {"model": "SARIMA-rolling only", "RMSE": 277.66, "MAE": 177.63, "R2": 0.948},
    {"model": "SARIMA-rolling + ANN", "RMSE": 286.74, "MAE": 198.89, "R2": 0.945},
    {"model": "SARIMA-rolling + LSTM", "RMSE": 284.50, "MAE": 185.86, "R2": 0.946},
    {"model": "SARIMA-static only", "RMSE": 2259.44, "MAE": 1852.61, "R2": -2.424},
    {"model": "SARIMA-static + ANN", "RMSE": 2206.27, "MAE": 1752.72, "R2": -2.264},
    {"model": "SARIMA-static + LSTM", "RMSE": 1679.61, "MAE": 1398.07, "R2": -0.892},
])


@st.cache_data
def load_reshaped_reservoir(path):
    """Minimal, self-contained reshape (mirrors src/data_utils.py) so this
    file doesn't require importing from src/."""
    df = pd.read_csv(path)
    df.columns = [c.strip().split(" (")[0] for c in df.columns]
    long_df = df.melt(id_vars="Year", var_name="Month", value_name="level")
    month_map = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
                 "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
    long_df["Month"] = long_df["Month"].map(month_map)
    long_df["date"] = pd.to_datetime(dict(year=long_df["Year"], month=long_df["Month"], day=1))
    long_df = long_df.sort_values("date").set_index("date")[["level"]]
    return long_df.asfreq("MS")


@st.cache_data
def load_all_data():
    """
    Loads real metrics + reconstructs both arms' forecasts from results/.
    Falls back to synthetic demo data if any file is missing, so the
    dashboard always renders something.
    """
    try:
        metrics = pd.read_csv(RESULTS / "metrics.csv")
    except FileNotFoundError:
        metrics = FALLBACK_METRICS.copy()

    try:
        df = load_reshaped_reservoir(DATA / "reservoir_raw.csv")
        split_idx = int(len(df) * 0.85)
        test = df.iloc[split_idx:]

        rolling_pred = pd.read_csv(RESULTS / "rolling_test_pred.csv", index_col=0).iloc[:, 0]
        static_pred = pd.read_csv(RESULTS / "static_test_pred.csv", index_col=0).iloc[:, 0]
        test_residuals = pd.read_csv(RESULTS / "test_residuals.csv", index_col=0).iloc[:, 0]
        static_test_residuals = pd.read_csv(RESULTS / "static_test_residuals.csv", index_col=0).iloc[:, 0]
        train_residuals = pd.read_csv(RESULTS / "train_residuals.csv", index_col=0).iloc[:, 0]

        ann_pred_scaled = np.load(RESULTS / "ann_test_pred.npy")
        lstm_pred_scaled = np.load(RESULTS / "lstm_test_pred.npy")
        ann_pred_static_scaled = np.load(RESULTS / "ann_test_pred_static.npy")
        lstm_pred_static_scaled = np.load(RESULTS / "lstm_test_pred_static.npy")

        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaler.fit(train_residuals.values.reshape(-1, 1))

        def inv(a):
            return scaler.inverse_transform(a.reshape(-1, 1)).flatten()

        actual_test = rolling_pred.values + test_residuals.values

        arms = {
            "rolling": {
                "dates": test.index,
                "actual": actual_test,
                "sarima": rolling_pred.values,
                "ann": rolling_pred.values + inv(ann_pred_scaled),
                "lstm": rolling_pred.values + inv(lstm_pred_scaled),
            },
            "static": {
                "dates": test.index,
                "actual": actual_test,
                "sarima": static_pred.values,
                "ann": static_pred.values + inv(ann_pred_static_scaled),
                "lstm": static_pred.values + inv(lstm_pred_static_scaled),
            },
        }
        return metrics, arms, True

    except FileNotFoundError:
        # Synthetic fallback so the UI is still fully demonstrable
        dates = pd.date_range("2019-02-01", periods=35, freq="MS")
        rng = np.random.default_rng(42)
        actual = 1500 + 1500 * np.sin(np.linspace(0, 3.2, 35)) + rng.normal(0, 80, 35)
        arms = {
            "rolling": {
                "dates": dates, "actual": actual,
                "sarima": actual + rng.normal(0, 100, 35),
                "ann": actual + rng.normal(0, 130, 35),
                "lstm": actual + rng.normal(0, 120, 35),
            },
            "static": {
                "dates": dates, "actual": actual,
                "sarima": actual - 1800 + rng.normal(0, 150, 35),
                "ann": actual - 1700 + rng.normal(0, 200, 35),
                "lstm": actual - 800 + rng.normal(0, 250, 35),
            },
        }
        return metrics, arms, False


metrics, arms, using_real_data = load_all_data()

if not using_real_data:
    st.warning("Some result files were not found — showing demo data matching the real "
               "schema so the dashboard remains explorable.", icon="⚠️")


def get_rmse(model_name, default=None):
    row = metrics.loc[metrics["model"] == model_name, "RMSE"]
    return row.values[0] if len(row) else default


rolling_only_rmse = get_rmse("SARIMA-rolling only", 277.66)
rolling_lstm_rmse = get_rmse("SARIMA-rolling + LSTM", 284.50)
static_only_rmse = get_rmse("SARIMA-static only", 2259.44)
static_lstm_rmse = get_rmse("SARIMA-static + LSTM", 1679.61)

rolling_delta_pct = (rolling_lstm_rmse - rolling_only_rmse) / rolling_only_rmse * 100
static_delta_pct = (static_lstm_rmse - static_only_rmse) / static_only_rmse * 100


# =====================================================================
# HELPERS
# =====================================================================

def kpi_card(title, value, delta_text, delta_style, caption):
    delta_class = "kpi-delta-amber" if delta_style == "amber" else "kpi-delta-emerald"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="{delta_class}">{delta_text}</div>
        <div class="kpi-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def build_forecast_chart(arm_name, arm_data, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=arm_data["dates"], y=arm_data["actual"], name="Actual Storage",
        mode="lines+markers", line=dict(color="#e6edf3", width=2.5),
        marker=dict(size=5, color="#38bdf8"),
    ))
    fig.add_trace(go.Scatter(
        x=arm_data["dates"], y=arm_data["sarima"], name=f"SARIMA-{arm_name}",
        mode="lines", line=dict(color="#8b949e", width=1.8, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=arm_data["dates"], y=arm_data["ann"], name="+ ANN",
        mode="lines", line=dict(color="#f59e0b", width=1.8),
    ))
    fig.add_trace(go.Scatter(
        x=arm_data["dates"], y=arm_data["lstm"], name="+ LSTM",
        mode="lines", line=dict(color="#10b981", width=2.2),
    ))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        plot_bgcolor="#161b22", paper_bgcolor="#161b22",
        font=dict(color="#c9d1d9", family="Inter, sans-serif"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", showline=True, linecolor="#30363d"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title="Storage (mcft)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=60, b=10),
        hovermode="x unified",
        height=440,
    )
    return fig


def styled_metrics_table(df, arm_filter=None):
    d = df.copy()
    if arm_filter:
        d = d[d["model"].str.contains(arm_filter)]
    min_rmse_idx = d["RMSE"].idxmin()

    def highlight_min(row):
        if row.name == min_rmse_idx:
            return ["background-color: rgba(16, 185, 129, 0.18); color: #10b981; font-weight: 600"] * len(row)
        return [""] * len(row)

    styled = (
        d.set_index("model")
        .style.apply(highlight_min, axis=1)
        .format({"RMSE": "{:.2f}", "MAE": "{:.2f}", "R2": "{:.3f}"})
    )
    st.dataframe(styled, use_container_width=True)


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.markdown("### 🌊 Hydrological Forecasting Lab")
    st.caption("SARIMA-ANN vs. SARIMA-LSTM · Chennai Reservoir Storage")
    st.markdown(
        '<span class="badge-rolling">v1.0</span>&nbsp;'
        '<span class="badge-static">Research Build</span>',
        unsafe_allow_html=True,
    )
    st.link_button("View on GitHub", "https://github.com/", use_container_width=True)

    st.markdown("---")
    mode = st.radio(
        "Mode",
        ["🔬 Comparative Mode (Two-Arm View)",
         "🔄 Rolling Baseline Arm",
         "🛑 Static Baseline Arm"],
        index=0,
    )

    st.markdown("---")
    with st.expander("📋 Locked Study Parameters", expanded=False):
        st.markdown("""
        **Target:** Chennai Reservoir Storage (mcft)
        **Train Split:** 2003-01 → 2019-01 (193 samples)
        **Test Split:** 2019-02 → 2021-12 (35 samples)
        **Seasonality:** m = 12 (monsoon-locked)
        **ADF Test:** p = 0.0012 → d = 0
        **Residual Lookback:** 6 months
        **Seed:** 42 (ANN + LSTM)
        """)

# =====================================================================
# HEADER
# =====================================================================
st.title("Hydrological Residual Forecasting")
st.caption(
    "Two-stage hybrid time-series forecasting — comparing neural residual "
    "correctors (ANN vs. LSTM) across a well-specified rolling SARIMA baseline "
    "and a naive static long-horizon baseline."
)

st.markdown("### Executive KPI Deck")
col1, col2 = st.columns(2)
with col1:
    kpi_card(
        "Rolling Arm · SARIMA vs +LSTM",
        f"{rolling_only_rmse:.2f} → {rolling_lstm_rmse:.2f}",
        f"▲ Δ {rolling_delta_pct:+.1f}% (degradation)",
        "amber",
        "Residuals are Gaussian white noise; neural augmentation introduces minor "
        "parameter variance rather than signal.",
    )
with col2:
    kpi_card(
        "Static Arm · SARIMA vs +LSTM",
        f"{static_only_rmse:.2f} → {static_lstm_rmse:.2f}",
        f"▼ Δ {static_delta_pct:+.1f}% (reduction)",
        "emerald",
        "Severe long-horizon drift; LSTM recurrent gates successfully extract "
        "directional trend outside the training distribution.",
    )

st.markdown("---")

# =====================================================================
# MAIN CONTENT — mode-dependent
# =====================================================================
if mode.startswith("🔬"):
    tab1, tab2 = st.tabs(["🔄 Rolling Arm", "🛑 Static Arm"])
    with tab1:
        st.plotly_chart(build_forecast_chart("rolling", arms["rolling"],
                                              "Rolling Arm — Actual vs Predicted"),
                         use_container_width=True)
        styled_metrics_table(metrics, arm_filter="rolling")
    with tab2:
        st.plotly_chart(build_forecast_chart("static", arms["static"],
                                              "Static Arm — Actual vs Predicted"),
                         use_container_width=True)
        styled_metrics_table(metrics, arm_filter="static")

elif mode.startswith("🔄"):
    st.markdown('<span class="badge-rolling">Rolling Baseline · White-noise residuals</span>',
                unsafe_allow_html=True)
    st.plotly_chart(build_forecast_chart("rolling", arms["rolling"],
                                          "Rolling Arm — Actual vs Predicted"),
                     use_container_width=True)
    styled_metrics_table(metrics, arm_filter="rolling")

else:
    st.markdown('<span class="badge-static">Static Baseline · Distribution shift</span>',
                unsafe_allow_html=True)
    st.plotly_chart(build_forecast_chart("static", arms["static"],
                                          "Static Arm — Actual vs Predicted"),
                     use_container_width=True)
    styled_metrics_table(metrics, arm_filter="static")

st.markdown("---")

# =====================================================================
# RESEARCH FINDING CALLOUT
# =====================================================================
st.markdown("### Research Finding")
st.markdown(f"""
<div class="finding-block">
<b>Core Empirical Insight:</b> The utility of recurrent residual learning is
<b>strictly conditional</b> on baseline calibration. Under a well-specified rolling
SARIMA model, residuals exhibit white-noise behavior (RMSE {rolling_delta_pct:+.1f}%
under LSTM augmentation) where neural architectures add variance rather than signal.
Under long-horizon static forecasting, LSTM acts as a temporal drift compensator,
cutting RMSE by {abs(static_delta_pct):.1f}% and outperforming feedforward networks by
maintaining directional context outside the training distribution.
</div>
""", unsafe_allow_html=True)