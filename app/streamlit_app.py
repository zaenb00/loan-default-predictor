import streamlit as st
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import joblib
import matplotlib.pyplot as plt
import os

# CONFIG
API_URL    = os.getenv("API_URL", "http://localhost:8000")
MODELS_DIR = "models"

st.set_page_config(
    page_title = "Loan Default Predictor",
    page_icon  = "🏦",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# CUSTOM CSS — clean professional look
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .risk-badge {
        padding: 10px 20px;
        border-radius: 8px;
        font-size: 1.4rem;
        font-weight: bold;
        text-align: center;
        margin: 10px 0;
    }
    .LOW      { background: #d4edda; color: #155724; }
    .MEDIUM   { background: #fff3cd; color: #856404; }
    .HIGH     { background: #f8d7da; color: #721c24; }
    .CRITICAL { background: #721c24; color: #fff;    }
    .metric-card {
        background: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stSlider > div { padding-bottom: 5px; }
    h1 { color: #1a1a2e; }
    h3 { color: #16213e; }
</style>
""", unsafe_allow_html=True)


# CACHED LOADERS — load model artifacts once, reuse forever
@st.cache_resource
def load_model_artifacts():
    """Load model + scaler once. Cached across all sessions."""
    try:
        model         = joblib.load(f"{MODELS_DIR}/best_model.pkl")
        scaler        = joblib.load(f"{MODELS_DIR}/scaler.pkl")
        feature_names = joblib.load(f"{MODELS_DIR}/feature_names.pkl")
        return model, scaler, feature_names
    except Exception as e:
        return None, None, None

@st.cache_resource
def build_shap_explainer(_model):
    """
    Build SHAP explainer once — expensive operation.
    Underscore prefix tells Streamlit not to hash the model object.
    """
    try:
        return shap.TreeExplainer(_model)
    except Exception:
        return None


# HELPERS
def get_risk_color(tier: str) -> str:
    return {"LOW": "#28a745", "MEDIUM": "#ffc107",
            "HIGH": "#dc3545", "CRITICAL": "#721c24"}.get(tier, "#6c757d")

def get_risk_emoji(tier: str) -> str:
    return {"LOW": "🟢", "MEDIUM": "🟡",
            "HIGH": "🔴", "CRITICAL": "⛔"}.get(tier, "❓")

def engineer_features_for_shap(raw: dict) -> pd.DataFrame:
    """
    Replicate the feature engineering from src/preprocess.py
    for SHAP — must match exactly what was used during training.
    """
    import numpy as np
    d = raw.copy()

    d["MonthlyIncome_log"]       = np.log1p(d["MonthlyIncome"])
    d["IncomePerDependent_log"]  = np.log1p(
        d["MonthlyIncome"] / (d["NumberOfDependents"] + 1)
    )
    d["TotalPastDue"] = (
        d["NumberOfTime30-59DaysPastDueNotWorse"] +
        d["NumberOfTime60-89DaysPastDueNotWorse"] +
        d["NumberOfTimes90DaysLate"]
    )
    d["EverSeriouslyLate"]  = int(d["NumberOfTimes90DaysLate"] > 0)
    d["DelinquencyRatio"]   = d["TotalPastDue"] / (
        d["NumberOfOpenCreditLinesAndLoans"] + 1
    )
    d["DebtToIncome"]       = d["DebtRatio"] / (d["MonthlyIncome_log"] + 1e-5)
    d["CreditStress"]       = (
        d["RevolvingUtilizationOfUnsecuredLines"] * d["DebtRatio"]
    )
    d["HighUtilization"]    = int(
        d["RevolvingUtilizationOfUnsecuredLines"] > 0.8
    )
    age = d["age"]
    d["AgeGroup"]           = (
        0 if age < 25 else 1 if age < 35 else
        2 if age < 50 else 3 if age < 65 else 4
    )
    d["YoungHighUtilization"] = int(
        age < 30 and d["RevolvingUtilizationOfUnsecuredLines"] > 0.5
    )
    d["TotalCreditExposure"] = (
        d["NumberOfOpenCreditLinesAndLoans"] +
        d["NumberRealEstateLoansOrLines"]
    )
    d["CreditLinesPerAge"]  = d["TotalCreditExposure"] / (age + 1)

    # Drop raw income (replaced by log version)
    for k in ["MonthlyIncome"]:
        d.pop(k, None)

    return pd.DataFrame([d])


def call_predict_api(payload: dict):
    """Call FastAPI /predict and return the JSON response."""
    try:
        r = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=10
        )
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to API. Is `uvicorn api.main:app` running?"
    except requests.exceptions.Timeout:
        return None, "⏱️ API request timed out."
    except Exception as e:
        return None, f"API error: {str(e)}"


def render_gauge(probability: float, risk_tier: str) -> go.Figure:
    """Plotly gauge chart for default probability."""
    color = get_risk_color(risk_tier)
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = probability * 100,
        number = {"suffix": "%", "font": {"size": 40}},
        delta  = {"reference": 30, "valueformat": ".1f",
                  "suffix": "%", "position": "bottom"},
        title  = {"text": "Default Probability", "font": {"size": 18}},
        gauge  = {
            "axis"  : {"range": [0, 100], "ticksuffix": "%"},
            "bar"   : {"color": color, "thickness": 0.3},
            "steps" : [
                {"range": [0,  10], "color": "#d4edda"},
                {"range": [10, 25], "color": "#fff3cd"},
                {"range": [25, 50], "color": "#f8d7da"},
                {"range": [50, 100],"color": "#f5c6cb"},
            ],
            "threshold": {
                "line" : {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": 30  # decision threshold
            }
        }
    ))
    fig.update_layout(
        height=280, margin=dict(t=60, b=20, l=30, r=30),
        paper_bgcolor="white"
    )
    return fig


def render_shap_chart(shap_values, feature_names, feature_values):
    """Horizontal bar chart of SHAP values — most impactful features."""
    indices = np.argsort(np.abs(shap_values))[-10:]  # top 10
    sv   = shap_values[indices]
    fv   = [feature_values[i] for i in indices]
    fn   = [feature_names[i] for i in indices]
    colors = ["#dc3545" if v > 0 else "#28a745" for v in sv]
    labels = [f"{n}<br><sub>value={v:.3f}</sub>" for n, v in zip(fn, fv)]

    fig = go.Figure(go.Bar(
        x           = sv,
        y           = labels,
        orientation = "h",
        marker_color = colors,
        text        = [f"{v:+.4f}" for v in sv],
        textposition = "outside"
    ))
    fig.update_layout(
        title      = "🔍 Why this prediction? (SHAP feature impact)",
        xaxis_title= "Impact on default probability →",
        height     = 420,
        margin     = dict(l=220, r=80, t=50, b=40),
        paper_bgcolor = "white",
        plot_bgcolor  = "#f8f9fa",
        showlegend    = False
    )
    fig.add_vline(x=0, line_color="black", line_width=1)
    return fig


# SIDEBAR — Input Form
def render_sidebar():
    st.sidebar.header("🏦 Borrower Information")
    st.sidebar.markdown("Adjust the sliders to match the borrower's profile.")

    with st.sidebar.expander("💰 Financial Profile", expanded=True):
        monthly_income = st.slider(
            "Monthly Income ($)", 0, 20000, 4500, step=100,
            help="Gross monthly income in USD"
        )
        debt_ratio = st.slider(
            "Debt Ratio", 0.0, 1.0, 0.35, step=0.01,
            help="Monthly debt payments / monthly income"
        )
        revolving_util = st.slider(
            "Credit Utilization", 0.0, 1.0, 0.30, step=0.01,
            help="Credit card balance / credit limit"
        )

    with st.sidebar.expander("👤 Personal Info", expanded=True):
        age         = st.slider("Age", 18, 85, 40)
        dependents  = st.slider("Number of Dependents", 0, 10, 1)

    with st.sidebar.expander("📋 Payment History", expanded=True):
        late_3059 = st.slider("Times 30–59 Days Late", 0, 10, 0)
        late_6089 = st.slider("Times 60–89 Days Late", 0, 10, 0)
        late_90   = st.slider("Times 90+ Days Late",   0, 10, 0)

    with st.sidebar.expander("🏗️ Credit Lines", expanded=True):
        open_lines   = st.slider("Open Credit Lines", 0, 30, 7)
        real_estate  = st.slider("Real Estate Loans",  0, 10, 1)

    return {
        "RevolvingUtilizationOfUnsecuredLines"  : revolving_util,
        "age"                                    : age,
        "NumberOfTime30-59DaysPastDueNotWorse"   : late_3059,
        "DebtRatio"                              : debt_ratio,
        "MonthlyIncome"                          : float(monthly_income),
        "NumberOfOpenCreditLinesAndLoans"         : open_lines,
        "NumberOfTimes90DaysLate"                : late_90,
        "NumberRealEstateLoansOrLines"            : real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse"   : late_6089,
        "NumberOfDependents"                     : dependents,
    }

def main():
    # Header
    st.title("🏦 Loan Default Prediction System")
    st.markdown(
        "An end-to-end ML system predicting the probability "
        "a borrower will be **90+ days past due** within 2 years. "
        f"Model served via **FastAPI** at `{API_URL}`"
    )
    st.divider()

    # Load artifacts
    model, scaler, feature_names = load_model_artifacts()
    explainer = build_shap_explainer(model) if model else None

    # API status badge
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200:
            st.success(f"✅ API connected — model: `{r.json().get('model_type')}`")
        else:
            st.warning("⚠️ API reachable but returned non-200")
    except Exception:
        st.error("❌ API offline — start with: `uvicorn api.main:app --reload --port 8000`")

    # Input form from sidebar
    raw_input = render_sidebar()

    # ── PREDICT BUTTON ──
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        predict_clicked = st.button(
            "🔮 Predict Default Risk",
            type="primary",
            use_container_width=True
        )

    if not predict_clicked:
        st.info("👈 Set borrower details in the sidebar, then click **Predict Default Risk**.")
        return

    # ── CALL API ──
    with st.spinner("Calling prediction API..."):
        result, error = call_predict_api(raw_input)

    if error:
        st.error(error)
        return

    prob  = result["default_probability"]
    tier  = result["risk_tier"]
    emoji = get_risk_emoji(tier)

    # ── RESULTS LAYOUT ──
    st.subheader("📊 Prediction Results")
    col1, col2, col3 = st.columns([1.2, 1, 1.8])

    # Gauge chart
    with col1:
        st.plotly_chart(
            render_gauge(prob, tier),
            use_container_width=True
        )

    # Risk tier badge + key metrics
    with col2:
        st.markdown(
            f'<div class="risk-badge {tier}">'
            f'{emoji} {tier} RISK</div>',
            unsafe_allow_html=True
        )

        decision = "⚠️ Likely to Default" if result["default_prediction"] == 1 \
                   else "✅ Likely Safe"
        st.markdown(
            f'<div class="metric-card"><b>Decision</b><br>{decision}</div>',
            unsafe_allow_html=True
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-card"><b>Confidence</b>'
            f'<br>{result["confidence"]}</div>',
            unsafe_allow_html=True
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-card"><b>Model</b>'
            f'<br>{result["model_version"]}</div>',
            unsafe_allow_html=True
        )

    # Summary table
    with col3:
        st.markdown("**📋 Borrower Summary**")
        summary = pd.DataFrame({
            "Feature": [
                "Monthly Income", "Age", "Debt Ratio",
                "Credit Utilization", "Dependents",
                "Times 90+ Late", "Total Late Payments"
            ],
            "Value": [
                f"${raw_input['MonthlyIncome']:,.0f}",
                f"{raw_input['age']} yrs",
                f"{raw_input['DebtRatio']:.0%}",
                f"{raw_input['RevolvingUtilizationOfUnsecuredLines']:.0%}",
                raw_input['NumberOfDependents'],
                raw_input['NumberOfTimes90DaysLate'],
                (raw_input['NumberOfTime30-59DaysPastDueNotWorse'] +
                 raw_input['NumberOfTime60-89DaysPastDueNotWorse'] +
                 raw_input['NumberOfTimes90DaysLate'])
            ]
        })
        st.dataframe(summary, hide_index=True, use_container_width=True)

    st.divider()

    # ── SHAP EXPLAINABILITY ──
    st.subheader("🔍 Model Explainability — Why this prediction?")

    if explainer and scaler and feature_names:
        with st.spinner("Computing SHAP values..."):
            # Build the engineered feature vector
            df_engineered = engineer_features_for_shap(raw_input)
            for col in feature_names:
                if col not in df_engineered.columns:
                    df_engineered[col] = 0
            df_aligned    = df_engineered[feature_names]
            X_scaled      = scaler.transform(df_aligned)
            shap_vals     = explainer.shap_values(X_scaled)

            # For binary classifiers, shap_values returns list [class0, class1]
            # We want class 1 (default)
            if isinstance(shap_vals, list):
                sv = shap_vals[1][0]
            else:
                sv = shap_vals[0]

            fv = df_aligned.values[0]
            st.plotly_chart(
                render_shap_chart(sv, feature_names, fv),
                use_container_width=True
            )

            # SHAP explanation in plain English
            top_idx  = np.argmax(np.abs(sv))
            top_feat = feature_names[top_idx]
            top_val  = sv[top_idx]
            direction = "increasing" if top_val > 0 else "decreasing"
            st.info(
                f"💡 **Most influential factor:** `{top_feat}` is "
                f"**{direction}** default risk "
                f"(SHAP impact: `{top_val:+.4f}`)"
            )
    else:
        st.warning(
            "SHAP explainability unavailable — "
            "ensure model artifacts are in `models/` directory."
        )

    st.divider()

    # ── RISK INTERPRETATION ──
    with st.expander("📖 How to interpret these results"):
        st.markdown("""
| Risk Tier | Probability | Recommendation |
|-----------|-------------|----------------|
| 🟢 LOW      | < 10%       | Standard approval — proceed normally |
| 🟡 MEDIUM   | 10–25%      | Consider additional verification |
| 🔴 HIGH     | 25–50%      | Requires manual review or collateral |
| ⛔ CRITICAL  | > 50%       | Strong indicator of default — decline or specialist review |

**Decision threshold:** The model uses **0.30** (not 0.50) because in lending,
missing a real defaulter (false negative) is far more costly than
rejecting a safe borrower (false positive).

**SHAP chart:** Red bars push probability **up** (riskier).
Green bars push probability **down** (safer).
Bar length = magnitude of impact.
        """)


if __name__ == "__main__":
    main()