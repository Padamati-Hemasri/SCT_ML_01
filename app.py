# Interactive House Price Dashboard — run: streamlit run app.py
# (Run house_price_analysis.ipynb first to generate model/.)

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
FEATURES = ["GrLivArea", "BedroomAbvGr", "TotalBath"]

st.set_page_config(
    page_title="House Price Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 15% 0%, #182238 0%, #0B0F19 45%), #0B0F19;
    }

    section[data-testid="stSidebar"] {
        background: #0E1420;
        border-right: 1px solid #1F2A40;
    }

    h1, h2, h3 { color: #F1F5F9 !important; font-weight: 700 !important; }

    .metric-card {
        background: linear-gradient(145deg, #141B2D, #10162399);
        border: 1px solid #24304A;
        border-radius: 14px;
        padding: 18px 20px;
        transition: border-color 0.2s ease, transform 0.15s ease;
    }
    .metric-card:hover { border-color: #22D3EE55; transform: translateY(-2px); }
    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #7C8AA5;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 800;
        color: #22D3EE;
        line-height: 1.1;
    }
    .metric-sub { font-size: 12px; color: #556080; margin-top: 4px; }

    .price-hero {
        text-align: center;
        background: linear-gradient(160deg, #12203a, #0d1526);
        border: 1px solid #22D3EE33;
        border-radius: 18px;
        padding: 28px 20px 22px;
        margin-bottom: 6px;
    }
    .price-hero .label {
        font-family: 'JetBrains Mono', monospace;
        color: #7C8AA5;
        letter-spacing: 0.12em;
        font-size: 12px;
        text-transform: uppercase;
    }
    .price-hero .value {
        font-size: 44px;
        font-weight: 800;
        background: linear-gradient(90deg, #22D3EE, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 4px 0;
    }
    .price-hero .range { color: #556080; font-size: 12.5px; font-family: 'JetBrains Mono', monospace; }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        background: #141B2D;
        border-radius: 8px 8px 0 0;
        color: #7C8AA5;
        padding: 10px 18px;
    }
    .stTabs [aria-selected="true"] { color: #22D3EE !important; background: #1B2438 !important; }

    div[data-testid="stMetricValue"] { color: #22D3EE; }
    .stButton>button {
        background: linear-gradient(135deg, #22D3EE, #6366F1);
        color: #0B0F19;
        border: none;
        font-weight: 700;
        border-radius: 8px;
    }
    .stButton>button:hover { opacity: 0.88; }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#C9D3E8"),
    margin=dict(l=10, r=10, t=40, b=10),
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "linear_model.joblib")


@st.cache_data
def load_metrics():
    with open(MODEL_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_predictions():
    return pd.read_csv(MODEL_DIR / "predictions.csv")


@st.cache_data
def load_test_predictions():
    return pd.read_csv(MODEL_DIR / "test_predictions.csv")


@st.cache_data
def load_correlation():
    return pd.read_csv(MODEL_DIR / "correlation.csv", index_col=0)


missing = [
    p for p in ["linear_model.joblib", "metrics.json", "predictions.csv", "test_predictions.csv", "correlation.csv"]
    if not (MODEL_DIR / p).exists()
]
if missing:
    st.error(
        "Model artifacts not found: "
        + ", ".join(missing)
        + ".\n\nRun `house_price_analysis.ipynb` (Run All) first, then restart the dashboard."
    )
    st.stop()

model = load_model()
metrics = load_metrics()
preds = load_predictions()
test_preds = load_test_predictions()
corr = load_correlation()
ranges = metrics["feature_ranges"]


def predict_price(sqft, beds, baths):
    input_data = pd.DataFrame([[sqft, beds, baths]], columns=FEATURES)
    return model.predict(input_data)[0]


st.sidebar.markdown("## 🔮 Predict a Price")

sqft = st.sidebar.slider(
    "Living area (sq ft)",
    int(ranges["GrLivArea"][0]), int(ranges["GrLivArea"][1]),
    int(ranges["GrLivArea"][2]), step=10,
)
beds = st.sidebar.slider(
    "Bedrooms",
    int(ranges["BedroomAbvGr"][0]), int(ranges["BedroomAbvGr"][1]),
    int(ranges["BedroomAbvGr"][2]), step=1,
)
baths = st.sidebar.slider(
    "Bathrooms",
    float(ranges["TotalBath"][0]), float(ranges["TotalBath"][1]),
    float(ranges["TotalBath"][2]), step=0.5,
)
st.sidebar.caption("Half bathrooms count as 0.5.")

current_pred = predict_price(sqft, beds, baths)
rmse = metrics["rmse_test"]

if "auto_history" not in st.session_state:
    st.session_state.auto_history = []

_last = st.session_state.auto_history[-1] if st.session_state.auto_history else None
if _last is None or (_last["Sqft"], _last["Beds"], _last["Baths"]) != (sqft, beds, baths):
    st.session_state.auto_history.append(
        {"Sqft": sqft, "Beds": beds, "Baths": baths, "Predicted Price": round(float(current_pred), 2)}
    )

st.sidebar.markdown(
    f"""
    <div class="price-hero">
        <div class="label">Estimated Price</div>
        <div class="value">${current_pred:,.0f}</div>
        <div class="range">Test RMSE: ${rmse:,.0f}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "scenarios" not in st.session_state:
    st.session_state.scenarios = []

col_a, col_b = st.sidebar.columns(2)
with col_a:
    if st.button("💾 Save scenario", use_container_width=True):
        st.session_state.scenarios.append(
            {
                "Sqft": sqft, "Beds": beds, "Baths": baths,
                "Predicted Price": round(float(current_pred), 2),
            }
        )
with col_b:
    if st.button("🗑️ Clear all", use_container_width=True):
        st.session_state.scenarios = []

st.sidebar.markdown("---")

st.markdown("# 🏠 House Price Intelligence Dashboard")
st.caption("Linear Regression • Ames Housing Dataset • Interactive Price Prediction")
k1, k2, k3, k4, k5 = st.columns(5)
kpi_defs = [
    (k1, "R² (test)", f"{metrics['r2_test']:.3f}", f"train {metrics['r2_train']:.3f}"),
    (k2, "RMSE", f"${metrics['rmse_test']:,.0f}", "test set"),
    (k3, "MAE", f"${metrics['mae_test']:,.0f}", "test set"),
    (k4, "Samples", f"{metrics['n_rows']:,}", f"{metrics['n_train']} train / {metrics['n_test']} test"),
    (k5, "Average Sale Price", f"${preds['SalePrice'].mean():,.0f}", f"median ${preds['SalePrice'].median():,.0f}"),
]
for col, label, value, sub in kpi_defs:
    col.markdown(
        f"""<div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-sub">{sub}</div>
            </div>""",
        unsafe_allow_html=True,
    )

st.write("")

tab_predict, tab_explore, tab_performance, tab_scenarios = st.tabs(
    ["🎯 Prediction Breakdown", "🔍 Explore Data", "📈 Model Performance", "📌 Saved Scenarios"]
)

with tab_predict:
    c1, c2 = st.columns([1.1, 1])

    with c1:
        st.markdown("#### How Each Feature Affects the Prediction")
        intercept = metrics["intercept"]
        coefs = metrics["coefficients"]
        contrib_sqft = coefs["GrLivArea"] * sqft
        contrib_beds = coefs["BedroomAbvGr"] * beds
        contrib_baths = coefs["TotalBath"] * baths

        fig = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=["Base price", "Sq. footage", "Bedrooms", "Bathrooms", "Predicted"],
                y=[intercept, contrib_sqft, contrib_beds, contrib_baths, None],
                connector={"line": {"color": "#2A3550"}},
                increasing={"marker": {"color": "#34D399"}},
                decreasing={"marker": {"color": "#F87171"}},
                totals={"marker": {"color": "#22D3EE"}},
                text=[f"${v:,.0f}" for v in [intercept, contrib_sqft, contrib_beds, contrib_baths, current_pred]],
                textposition="outside",
            )
        )
        fig.update_layout(**PLOTLY_DARK, height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### How this compares to the dataset")
        pct = (preds["SalePrice"] < current_pred).mean() * 100
        st.metric("Percentile vs. dataset", f"{pct:.0f}th")
        price_per_sqft = current_pred / sqft
        median_pps = (preds["SalePrice"] / preds["GrLivArea"]).median()
        st.metric("Price per sq ft (this scenario)", f"${price_per_sqft:,.0f}", f"{price_per_sqft - median_pps:+.0f} vs. dataset median")

        fig2 = px.histogram(preds, x="SalePrice", nbins=40, opacity=0.75, color_discrete_sequence=["#6366F1"])
        fig2.add_vline(x=current_pred, line_color="#22D3EE", line_width=2, line_dash="dash",
                        annotation_text="Your estimate", annotation_font_color="#22D3EE")
        fig2.update_layout(**PLOTLY_DARK, height=280, xaxis_title="Sale Price", yaxis_title="Count")
        st.plotly_chart(fig2, use_container_width=True)

    history = st.session_state.auto_history
    if len(history) >= 2:
        st.markdown("#### Prediction History (this session)")
        hist_df = pd.DataFrame(history).reset_index().rename(columns={"index": "Prediction #"})
        hist_df["Prediction #"] = hist_df["Prediction #"] + 1
        fig3 = px.line(
            hist_df, x="Prediction #", y="Predicted Price", markers=True,
            hover_data=["Sqft", "Beds", "Baths"],
            color_discrete_sequence=["#22D3EE"],
        )
        fig3.update_layout(**PLOTLY_DARK, height=260)
        st.plotly_chart(fig3, use_container_width=True)

with tab_explore:
    st.markdown("#### Filter the dataset")
    f1, f2, f3 = st.columns(3)
    bed_opts = sorted(preds["BedroomAbvGr"].unique())
    bath_opts = sorted(preds["TotalBath"].unique())
    sel_beds = f1.multiselect("Bedrooms", bed_opts, default=bed_opts)
    sel_baths = f2.multiselect("Bathrooms", bath_opts, default=bath_opts)
    sqft_range = f3.slider(
        "Sq ft range", int(preds["GrLivArea"].min()), int(preds["GrLivArea"].max()),
        (int(preds["GrLivArea"].min()), int(preds["GrLivArea"].max())),
    )

    filtered = preds[
        preds["BedroomAbvGr"].isin(sel_beds)
        & preds["TotalBath"].isin(sel_baths)
        & preds["GrLivArea"].between(*sqft_range)
    ]
    st.caption(f"Showing {len(filtered):,} of {len(preds):,} homes")

    if filtered.empty:
        st.warning("No homes match these filters. Try expanding your selections.")
    elif len(filtered) < 5:
        st.info(
            f"Only {len(filtered)} home{'s' if len(filtered) != 1 else ''} match these filters. "
            "Broaden the filters to see meaningful distributions — showing the matching "
            "home(s) directly instead."
        )
        st.dataframe(filtered, use_container_width=True)
        st.download_button(
            "⬇️ Download filtered data as CSV",
            filtered.to_csv(index=False).encode("utf-8"),
            "filtered_houses.csv", "text/csv",
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                filtered, x="GrLivArea", y="SalePrice", color="BedroomAbvGr",
                color_continuous_scale="Tealgrn", opacity=0.7,
                labels={"GrLivArea": "Living Area (sq ft)", "SalePrice": "Sale Price"},
            )
            fig.update_layout(**PLOTLY_DARK, height=380, title="Living Area vs. Price")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="Tealgrn", aspect="auto",
            )
            fig.update_layout(**PLOTLY_DARK, height=380, title="Feature Correlation Matrix")
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig = px.histogram(filtered, x="GrLivArea", nbins=30, color_discrete_sequence=["#22D3EE"])
            fig.update_layout(**PLOTLY_DARK, height=280, title="Living Area Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            fig = px.box(filtered, x="BedroomAbvGr", y="SalePrice", color_discrete_sequence=["#818CF8"])
            fig.update_layout(**PLOTLY_DARK, height=280, title="Price Spread by Bedroom Count")
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View filtered raw data"):
            st.dataframe(filtered, use_container_width=True)
            st.download_button(
                "⬇️ Download filtered data as CSV",
                filtered.to_csv(index=False).encode("utf-8"),
                "filtered_houses.csv", "text/csv",
            )

with tab_performance:
    m1, m2, m3, m4, m5 = st.columns(5)
    perf_metrics = [
        (m1, "R²", f"{metrics['r2_test']:.3f}"),
        (m2, "Adjusted R²", f"{metrics.get('adjusted_r2_test', metrics['r2_test']):.3f}"),
        (m3, "RMSE", f"${metrics['rmse_test']:,.0f}"),
        (m4, "MAE", f"${metrics['mae_test']:,.0f}"),
        (m5, "MAPE", f"{metrics.get('mape_test', 0):.1f}%"),
    ]
    for col, label, value in perf_metrics:
        col.markdown(
            f"""<div class="metric-card" style="text-align:center;">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value" style="font-size:22px;">{value}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(
            test_preds, x="SalePrice", y="Predicted", opacity=0.55,
            color_discrete_sequence=["#22D3EE"],
            labels={"SalePrice": "Actual Price", "Predicted": "Predicted Price"},
        )
        lo, hi = test_preds["SalePrice"].min(), test_preds["SalePrice"].max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="#F87171", dash="dash"))
        fig.update_layout(**PLOTLY_DARK, height=380, title="Actual vs. Predicted Price (test set)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.scatter(
            test_preds, x="Predicted", y="Residual", opacity=0.55,
            color_discrete_sequence=["#818CF8"],
            labels={"Predicted": "Predicted Price", "Residual": "Residual (Actual − Predicted)"},
        )
        fig.add_hline(y=0, line_color="#F87171", line_dash="dash")
        fig.update_layout(**PLOTLY_DARK, height=380, title="Residual Plot (test set)")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        std_coef = metrics["std_coefficients"]
        fig = px.bar(
            x=list(std_coef.values()), y=list(std_coef.keys()), orientation="h",
            color=list(std_coef.values()), color_continuous_scale="RdYlGn",
            labels={"x": "Standardized coefficient", "y": ""},
        )
        fig.update_layout(**PLOTLY_DARK, height=280, title="Standardized Feature Coefficients", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        fig = px.histogram(test_preds, x="Residual", nbins=40, color_discrete_sequence=["#34D399"])
        fig.add_vline(x=0, line_color="#F87171", line_dash="dash")
        fig.update_layout(**PLOTLY_DARK, height=280, title="Residual Distribution (test set)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Model Equation")
    coefs = metrics["coefficients"]

    def format_term(coef, feature):
        sign = "+" if coef >= 0 else "-"
        return f"  {sign} {abs(coef):,.2f} \u00d7 {feature}"

    equation = (
        f"SalePrice = {metrics['intercept']:,.0f}\n"
        f"{format_term(coefs['GrLivArea'], 'GrLivArea')}\n"
        f"{format_term(coefs['BedroomAbvGr'], 'BedroomAbvGr')}\n"
        f"{format_term(coefs['TotalBath'], 'TotalBath')}"
    )
    st.code(equation)

with tab_scenarios:
    if not st.session_state.scenarios:
        st.info("No scenarios saved yet. Adjust the sliders in the sidebar and click **💾 Save scenario** to compare different homes side by side.")
    else:
        scenario_df = pd.DataFrame(st.session_state.scenarios)

        st.markdown("#### Saved Scenarios")
        cards_per_row = 3
        rows = [scenario_df.iloc[i:i + cards_per_row] for i in range(0, len(scenario_df), cards_per_row)]
        for row in rows:
            cols = st.columns(cards_per_row)
            for col, (_, sc) in zip(cols, row.iterrows()):
                idx = sc.name + 1
                col.markdown(
                    f"""<div class="metric-card" style="margin-bottom:12px;">
                            <div class="metric-label">Scenario {idx}</div>
                            <div style="font-family:'JetBrains Mono',monospace; font-size:12px; color:#7C8AA5; margin:4px 0 8px;">
                                {sc['Sqft']:,.0f} sq ft &middot; {sc['Beds']:.0f} bed{'s' if sc['Beds'] != 1 else ''} &middot; {sc['Baths']:.1f} bath{'s' if sc['Baths'] != 1 else ''}
                            </div>
                            <div class="metric-value">${sc['Predicted Price']:,.0f}</div>
                        </div>""",
                    unsafe_allow_html=True,
                )

        if len(scenario_df) >= 2:
            st.markdown("#### Comparison")
            chart_df = scenario_df.reset_index()
            chart_df["Scenario"] = chart_df["index"].apply(lambda i: f"Scenario {i+1}")
            fig = px.bar(
                chart_df, x="Scenario", y="Predicted Price",
                color="Predicted Price", color_continuous_scale="Tealgrn",
            )
            fig.update_layout(**PLOTLY_DARK, height=320, title="Scenario Comparison", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Save at least one more scenario to see a side-by-side comparison chart.")

        with st.expander("View as table"):
            table_df = scenario_df.copy()
            table_df.index = [f"Scenario {i+1}" for i in range(len(table_df))]
            st.dataframe(table_df.style.format({"Predicted Price": "${:,.0f}"}), use_container_width=True)

        st.download_button(
            "⬇️ Download scenarios as CSV",
            scenario_df.to_csv().encode("utf-8"),
            "saved_scenarios.csv", "text/csv",
        )

