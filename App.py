import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main > div { padding-top: 1.5rem; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        height: 3em;
    }
    section[data-testid="stSidebar"] { background-color: #131722; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("💳 Credit Risk / Loan Default Predictor")
st.caption("Predicts the likelihood of a customer defaulting / subscribing based on profile & campaign history.")

# ─────────────────────────────────────────────────────────
# Load model bundle
# ─────────────────────────────────────────────────────────
@st.cache_resource
def load_bundle():
    return joblib.load("credit_risk_model_bundle.pkl")

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("Model file 'credit_risk_model_bundle.pkl' not found. Place it in the same folder as this app.")
    st.stop()

scaler = bundle["scaler"]
poly = bundle["poly"]
lr_model = bundle["lr_model"]
poly_model = bundle["poly_model"]
dtree_model = bundle["dtree_model"]
feature_columns = bundle["feature_columns"]

MODEL_INFO = {
    "Logistic Regression": {
        "desc": "Best recall — catches the most at-risk customers. Interpretable, standard for financial risk.",
        "accuracy": 0.78, "recall": 0.58, "f1": 0.37,
    },
    "Polynomial Logistic Regression": {
        "desc": "Captures non-linear interactions between features. Performance close to plain LR.",
        "accuracy": 0.77, "recall": 0.57, "f1": 0.36,
    },
    "Decision Tree": {
        "desc": "Highest overall accuracy, but misses more at-risk customers than Logistic Regression.",
        "accuracy": 0.86, "recall": 0.45, "f1": 0.43,
    },
}

# ─────────────────────────────────────────────────────────
# Session state for prediction history
# ─────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Model")
    model_choice = st.selectbox("Choose model", list(MODEL_INFO.keys()))

    info = MODEL_INFO[model_choice]
    st.caption(info["desc"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{info['accuracy']*100:.0f}%")
    m2.metric("Recall", f"{info['recall']*100:.0f}%")
    m3.metric("F1", f"{info['f1']*100:.0f}%")

    st.markdown("---")
    st.caption("**Recall** = share of actual risky customers correctly caught. In credit risk, missing a defaulter usually costs more than a false alarm.")

    st.markdown("---")
    if st.session_state.history:
        st.header("🕒 Recent predictions")
        for h in reversed(st.session_state.history[-5:]):
            st.write(f"{h['emoji']} **{h['risk_pct']}%** · {h['model']}")
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()

# ─────────────────────────────────────────────────────────
# Input form — grouped into tabs
# ─────────────────────────────────────────────────────────
st.subheader("Customer Profile")

tab1, tab2, tab3 = st.tabs(["👤 Personal", "📞 Campaign History", "☎️ Contact Details"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=17, max_value=95, value=35)
        marital = st.selectbox("Marital status", ["married", "divorced", "single"])
    with c2:
        job = st.selectbox(
            "Job",
            ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
             "retired", "self-employed", "services", "student", "technician", "unemployed"]
        )
        education = st.selectbox(
            "Education",
            ["high.school", "basic.4y", "basic.6y", "basic.9y",
             "illiterate", "professional.course", "university.degree"]
        )
    with c3:
        has_default = st.selectbox("Has credit in default?", ["No", "Yes / Unknown"])
        housing = st.selectbox("Has housing loan?", ["Unknown", "Yes", "No"])
        loan = st.selectbox("Has personal loan?", ["Unknown", "Yes", "No"])

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        campaign = st.number_input("Contacts (this campaign)", min_value=1, max_value=50, value=1)
        previous = st.number_input("Contacts (before this campaign)", min_value=0, max_value=20, value=0)
    with c2:
        poutcome = st.selectbox("Outcome of previous campaign", ["nonexistent", "failure", "success"])
        was_contacted_before = 1 if previous > 0 else 0
        st.info(f"Derived → `was_contacted_before` = **{was_contacted_before}**, `total_contacts` = **{campaign + previous}**")

with tab3:
    c1, c2, c3 = st.columns(3)
    with c1:
        contact = st.selectbox("Contact type", ["Cellular", "Telephone"])
    with c2:
        month = st.selectbox(
            "Last contact month",
            ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
        )
    with c3:
        day_of_week = st.selectbox("Last contact day", ["mon", "tue", "wed", "thu", "fri"])

st.write("")

# ─────────────────────────────────────────────────────────
# Build feature vector matching training columns
# ─────────────────────────────────────────────────────────
def build_input_row():
    row = {col: 0 for col in feature_columns}

    row["age"] = age
    row["campaign"] = campaign
    row["previous"] = previous
    row["total_contacts"] = campaign + previous
    row["was_contacted_before"] = was_contacted_before
    row["no_previous_contact"] = 1 if previous == 0 else 0
    row["not_working"] = 1 if job in ["student", "retired", "unemployed"] else 0

    for prefix, val in [("job", job), ("marital", marital), ("education", education),
                         ("month", month), ("day_of_week", day_of_week), ("poutcome", poutcome)]:
        col = f"{prefix}_{val}"
        if col in row:
            row[col] = 1

    row["default_no"] = 1 if has_default == "No" else 0

    if housing == "Yes":
        row["housing_yes"] = 1
    elif housing == "No":
        row["housing_no"] = 1

    if loan == "Yes":
        row["loan_yes"] = 1
    elif loan == "No":
        row["loan_no"] = 1

    if contact == "Cellular":
        row["contact_cellular"] = 1
    else:
        row["contact_telephone"] = 1

    return pd.DataFrame([row])[feature_columns]

# ─────────────────────────────────────────────────────────
# Gauge chart
# ─────────────────────────────────────────────────────────
def make_gauge(risk_pct, category):
    color = {"Low": "#2ecc71", "Medium": "#f1c40f", "High": "#e74c3c"}[category]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 30], "color": "#1e3d2f"},
                {"range": [30, 60], "color": "#3d371e"},
                {"range": [60, 100], "color": "#3d1e1e"},
            ],
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10),
                       paper_bgcolor="rgba(0,0,0,0)", font={"color": "white"})
    return fig

# ─────────────────────────────────────────────────────────
# Predict
# ─────────────────────────────────────────────────────────
predict_clicked = st.button("🔍 Predict Risk", type="primary", use_container_width=True)

if predict_clicked:
    x_input = build_input_row()

    if model_choice == "Logistic Regression":
        x_scaled = scaler.transform(x_input)
        prob = lr_model.predict_proba(x_scaled)[0][1]

    elif model_choice == "Polynomial Logistic Regression":
        x_scaled = scaler.transform(x_input)
        x_poly = poly.transform(x_scaled)
        prob = poly_model.predict_proba(x_poly)[0][1]

    else:  # Decision Tree (trained on unscaled data)
        prob = dtree_model.predict_proba(x_input)[0][1]

    risk_pct = round(prob * 100, 1)

    if risk_pct < 30:
        category, emoji = "Low", "✅"
    elif risk_pct < 60:
        category, emoji = "Medium", "🟡"
    else:
        category, emoji = "High", "⚠️"

    st.session_state.history.append({"risk_pct": risk_pct, "category": category, "emoji": emoji, "model": model_choice})

    st.markdown("---")
    st.subheader("Result")

    left, right = st.columns([1, 1])

    with left:
        st.plotly_chart(make_gauge(risk_pct, category), use_container_width=True)

    with right:
        st.write("")
        st.write("")
        if category == "Low":
            st.success(f"### {emoji} Low Risk")
        elif category == "Medium":
            st.warning(f"### {emoji} Medium Risk")
        else:
            st.error(f"### {emoji} High Risk")

        st.metric("Predicted probability of default/risk", f"{risk_pct}%")
        st.metric("Model used", model_choice)

    with st.expander("🔎 See feature vector sent to model"):
        st.dataframe(x_input.T.rename(columns={0: "value"}), use_container_width=True)
else:
    st.info("Fill in the customer details above and click **Predict Risk** to see the result.")