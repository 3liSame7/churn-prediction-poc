"""Streamlit UI for Churn Prediction."""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ── Config ───────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

st.set_page_config(
    page_title="Churn Prediction",
    page_icon="📊",
    layout="wide",
)


# ── Helpers ──────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df["Total_Charges"] = pd.to_numeric(df["Total_Charges"], errors="coerce").fillna(0)
    return df


def api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def api_chat(message: str, session_id: str = None):
    payload = {"message": message}
    if session_id:
        payload["session_id"] = session_id
    r = requests.post(f"{API_BASE}/api/v1/chat", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def api_predict(features: dict):
    r = requests.post(f"{API_BASE}/api/v1/predict", json=features, timeout=30)
    r.raise_for_status()
    return r.json()


def risk_color(level: str):
    return {"Low": "green", "Medium": "orange", "High": "red"}.get(level, "gray")


# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 Churn Prediction")
    st.caption("ML-powered churn prediction for the marketing team")

    healthy = api_health()
    if healthy:
        st.success("API is online", icon="✅")
    else:
        st.error("API is offline — start the server first", icon="🔴")

    st.divider()
    page = st.radio("Navigate", ["💬 Chat", "🔧 Manual Prediction", "📈 Dashboard"], label_visibility="collapsed")


# ══════════════════════════════════════════════════════════════════════
# PAGE 1: CHAT
# ══════════════════════════════════════════════════════════════════════
if page == "💬 Chat":
    st.header("💬 Chat with the Churn Model")
    st.caption("Describe a customer or ask about data trends — the AI handles the rest.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = None

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("prediction"):
                pred = msg["prediction"]
                col1, col2, col3 = st.columns(3)
                col1.metric("Churn", pred["churn"])
                col2.metric("Probability", f"{pred['probability']:.1%}")
                col3.metric("Risk", pred["risk_level"])

    has_response = any(m["role"] == "assistant" for m in st.session_state.messages)

    if has_response:
        if st.button("🆕 Ask a new question", type="primary", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = None
            st.rerun()
    else:
        with st.form("chat_form", clear_on_submit=True):
            prompt = st.text_input(
                "Your question",
                placeholder="e.g. Will a senior citizen on month-to-month contract paying $95/month churn?",
                label_visibility="collapsed",
            )
            sent = st.form_submit_button("Send", use_container_width=True)

        if sent and prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})

            if not healthy:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "⚠️ API is offline. Start the server with: `uvicorn src.api.app:app --reload`",
                    "prediction": None,
                })
            else:
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            data = api_chat(prompt, st.session_state.session_id)
                            st.session_state.session_id = data.get("session_id")

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": data["answer"],
                                "prediction": data.get("prediction"),
                            })
                        except Exception as e:
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": f"❌ Error: {e}",
                                "prediction": None,
                            })

            st.rerun()


# ══════════════════════════════════════════════════════════════════════
# PAGE 2: MANUAL PREDICTION
# ══════════════════════════════════════════════════════════════════════
elif page == "🔧 Manual Prediction":
    st.header("🔧 Manual Churn Prediction")
    st.caption("Fill in customer details and get an instant prediction.")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)

        with col2:
            st.subheader("Services")
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            dual = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

        with col3:
            st.subheader("Billing")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Monthly Charges ($)", 0.0, 500.0, 50.0, step=5.0)
            total = st.number_input("Total Charges ($)", 0.0, 10000.0, 0.0, step=50.0)

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        if not healthy:
            st.error("API is offline. Start the server first.")
        else:
            features = {
                "gender": gender, "senior_citizen": senior,
                "is_married": married, "dependents": dependents,
                "tenure": tenure, "phone_service": phone, "dual": dual,
                "internet_service": internet, "online_security": security,
                "online_backup": backup, "device_protection": protection,
                "tech_support": tech, "streaming_tv": tv, "streaming_movies": movies,
                "contract": contract, "paperless_billing": paperless,
                "payment_method": payment, "monthly_charges": monthly,
                "total_charges": total,
            }

            with st.spinner("Running prediction..."):
                try:
                    result = api_predict(features)

                    color = risk_color(result["risk_level"])
                    st.divider()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Churn Prediction", result["churn"])
                    c2.metric("Probability", f"{result['probability']:.1%}")
                    c3.metric("Risk Level", result["risk_level"])

                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result["probability"] * 100,
                        number={"suffix": "%"},
                        title={"text": "Churn Probability"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": color},
                            "steps": [
                                {"range": [0, 30], "color": "#d4edda"},
                                {"range": [30, 60], "color": "#fff3cd"},
                                {"range": [60, 100], "color": "#f8d7da"},
                            ],
                        },
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)

                    if result.get("top_factors"):
                        st.subheader("Top Risk Factors")
                        for i, f in enumerate(result["top_factors"], 1):
                            st.write(f"**{i}.** {f}")

                except Exception as e:
                    st.error(f"Prediction failed: {e}")


# ══════════════════════════════════════════════════════════════════════
# PAGE 3: DASHBOARD
# ══════════════════════════════════════════════════════════════════════
elif page == "📈 Dashboard":
    st.header("📈 Customer Churn Dashboard")

    df = load_data()

    # KPIs
    total = len(df)
    churned = (df["Churn"] == "Yes").sum()
    churn_rate = churned / total

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{total:,}")
    k2.metric("Churned", f"{churned:,}")
    k3.metric("Churn Rate", f"{churn_rate:.1%}")
    k4.metric("Retained", f"{total - churned:,}")

    st.divider()

    # Row 1: churn distribution + contract breakdown
    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(df, names="Churn", title="Churn Distribution",
                     color="Churn", color_discrete_map={"No": "#4C72B0", "Yes": "#DD5143"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        ct = df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index()
        ct.columns = ["Contract", "Churn Rate (%)"]
        fig = px.bar(ct, x="Contract", y="Churn Rate (%)", title="Churn Rate by Contract Type",
                     color="Churn Rate (%)", color_continuous_scale=["green", "red"])
        st.plotly_chart(fig, use_container_width=True)

    # Row 2: internet service + payment method
    col3, col4 = st.columns(2)

    with col3:
        it = df.groupby("Internet_Service")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index()
        it.columns = ["Internet Service", "Churn Rate (%)"]
        fig = px.bar(it, x="Internet Service", y="Churn Rate (%)", title="Churn Rate by Internet Service",
                     color="Churn Rate (%)", color_continuous_scale=["green", "red"])
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        pm = df.groupby("Payment_Method")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index()
        pm.columns = ["Payment Method", "Churn Rate (%)"]
        fig = px.bar(pm, x="Payment Method", y="Churn Rate (%)", title="Churn Rate by Payment Method",
                     color="Churn Rate (%)", color_continuous_scale=["green", "red"])
        st.plotly_chart(fig, use_container_width=True)

    # Row 3: tenure distribution + monthly charges
    col5, col6 = st.columns(2)

    with col5:
        fig = px.histogram(df, x="tenure", color="Churn", nbins=24,
                           title="Tenure Distribution by Churn",
                           color_discrete_map={"No": "#4C72B0", "Yes": "#DD5143"},
                           barmode="overlay", opacity=0.7)
        fig.update_layout(xaxis_title="Tenure (months)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        fig = px.box(df, x="Churn", y="Monthly_Charges", color="Churn",
                     title="Monthly Charges by Churn Status",
                     color_discrete_map={"No": "#4C72B0", "Yes": "#DD5143"})
        st.plotly_chart(fig, use_container_width=True)

    # Row 4: heatmap — contract x internet
    st.subheader("Churn Rate: Contract Type × Internet Service")
    cross = df.groupby(["Contract", "Internet_Service"])["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).reset_index()
    cross.columns = ["Contract", "Internet Service", "Churn Rate (%)"]
    pivot = cross.pivot(index="Contract", columns="Internet Service", values="Churn Rate (%)")
    fig = px.imshow(pivot, text_auto=".1f", color_continuous_scale="RdYlGn_r",
                    title="Churn Rate Heatmap (%)", aspect="auto")
    st.plotly_chart(fig, use_container_width=True)
