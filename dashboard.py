"""Interactive customer churn dashboard."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from churn.data import CATEGORIES, FEATURES, generate_data, prepare_data
from churn.modeling import MODEL_NAMES, ROOT, load_or_train, predict, train
from churn.schemas import Customer

st.set_page_config(page_title="Churn Analytics", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1350px; padding-top: 2rem;}
[data-testid="stMetric"] {background: #142b38; border: 1px solid #294553;
 border-radius: 14px; padding: 16px; color: #e4f4f5;}
[data-testid="stMetric"] label, [data-testid="stMetricValue"] {color: #e4f4f5;}
.eyebrow {color: #168b85; font-size: .8rem; font-weight: 700; letter-spacing: .14em;}
.hero {background: linear-gradient(110deg,#102936,#164b51); border-radius: 18px;
 padding: 24px 30px; color: #e9f7f6; margin-bottom: 16px;}
.hero h1 {color: #fff; margin: 0; font-size: 2.25rem;}
.hero p {margin: 6px 0 0; color: #b9d9d9;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def default_bundle():
    return load_or_train()

@st.cache_data
def default_data():
    return default_bundle()["data"]

st.sidebar.title("Churn Analytics")
page = st.sidebar.radio("Workspace", ["Overview", "Customer prediction", "Model comparison", "Data explorer"])
st.sidebar.divider()
st.sidebar.caption("Demo dataset • Telecom customer retention")
uploaded = st.sidebar.file_uploader("Use a labeled CSV", type="csv",
                                   help="Upload the documented schema to train models for this session.")
if uploaded is not None:
    try:
        import hashlib
        raw = uploaded.getvalue()
        fingerprint = hashlib.sha256(raw).hexdigest()
        if st.session_state.get("fingerprint") != fingerprint:
            import io
            candidate = pd.read_csv(io.BytesIO(raw))
            prepare_data(candidate)
            with st.spinner("Training models on uploaded data…"):
                bundle = train(candidate)
            st.session_state["custom_bundle"] = bundle
            st.session_state["custom_data"] = candidate
            st.session_state["fingerprint"] = fingerprint
        bundle = st.session_state["custom_bundle"]
        data = st.session_state["custom_data"]
        st.sidebar.success("Uploaded dataset active")
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Unable to use this dataset: {exc}")
        st.stop()
else:
    for key in ("fingerprint", "custom_bundle", "custom_data"):
        st.session_state.pop(key, None)
    bundle = default_bundle()
    data = default_data()

st.markdown('<div class="hero"><div class="eyebrow" style="color:#72d8ca">RETENTION INTELLIGENCE</div>'
            '<h1>Customer churn prediction</h1><p>Explore customer behavior, compare models and assess retention risk.</p></div>',
            unsafe_allow_html=True)
st.caption("Uploaded data" if uploaded else "Synthetic demonstration data • Results are for educational use.")

if page == "Overview":
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(data):,}")
    b.metric("Observed churn", f"{data['churn'].mean():.1%}")
    c.metric("Selected model test ROC-AUC", f"{bundle['models'][bundle['best_model']]['metrics']['roc_auc']:.3f}")
    d.metric("Selected model", bundle["best_model"])
    left, right = st.columns(2)
    with left:
        st.subheader("Churn by contract")
        rates = data.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(rates.index, rates.values, color="#168b85")
        ax.set_ylabel("Churn rate")
        ax.set_ylim(0, 1)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Global feature importance")
        importance = bundle["models"][bundle["best_model"]]["importance"]
        fig, ax = plt.subplots(figsize=(5, 3))
        names = list(importance)[::-1]
        ax.barh([n.replace("_", " ") for n in names], [importance[n] for n in names], color="#2e779b")
        ax.set_xlabel("Relative weight")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Aggregated absolute coefficients or forest impurity importance. These are global, model-specific weights.")

elif page == "Customer prediction":
    st.subheader("Assess a customer")
    model = st.selectbox("Prediction model", MODEL_NAMES, index=MODEL_NAMES.index(bundle["best_model"]))
    with st.form("customer"):
        left, right = st.columns(2)
        with left:
            contract = st.selectbox("Contract type", CATEGORIES["contract_type"])
            charges = st.number_input("Monthly charges", min_value=0.0, max_value=10000.0, value=75.0)
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=1200, value=8)
            tickets = st.number_input("Support tickets", min_value=0, max_value=10000, value=3)
        with right:
            internet = st.selectbox("Internet service", CATEGORIES["internet_service"])
            payment = st.selectbox("Payment method", CATEGORIES["payment_method"])
            auto = st.selectbox("Auto pay", CATEGORIES["auto_pay"])
            late = st.number_input("Late payments", min_value=0, max_value=10000, value=1)
        submitted = st.form_submit_button("Calculate churn risk", type="primary")
    if submitted:
        customer = Customer(contract_type=contract, monthly_charges=charges, tenure_months=tenure,
                            support_tickets=tickets, internet_service=internet, payment_method=payment,
                            auto_pay=auto, late_payments=late)
        result = predict(bundle, customer.model_dump(), model)
        a, b = st.columns(2)
        a.metric("Churn probability", f"{result['churn_probability']:.1%}")
        b.metric("Risk level", result["risk"])
        st.progress(result["churn_probability"])
        st.info("Recommended action · " + result["recommended_action"])
        st.caption("Risk thresholds: medium ≥ 40%, high ≥ 70%. Recommendations are illustrative.")

elif page == "Model comparison":
    st.subheader("Held-out test performance")
    table = pd.DataFrame({name: r["metrics"] for name, r in bundle["models"].items()}).T
    st.dataframe(table.style.format("{:.3f}"), use_container_width=True)
    st.caption(f"Training rows: {bundle['train_rows']:,} · Test rows: {bundle['test_rows']:,} · Selected by validation ROC-AUC: {bundle['best_model']}")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, result in bundle["models"].items():
        ax.plot(result["roc"]["fpr"], result["roc"]["tpr"], label=f"{name} ({result['metrics']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

else:
    st.subheader("Explore the dataset")
    st.dataframe(data.head(200), use_container_width=True)
    st.caption(f"Showing up to 200 of {len(data):,} rows.")
    st.write("Missing values")
    st.dataframe(data[FEATURES + ["churn"]].isna().sum().rename("Missing"))
    numeric = st.selectbox("Distribution", ["monthly_charges", "tenure_months", "support_tickets", "late_payments"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(data[numeric].dropna(), bins=25, color="#168b85", edgecolor="white")
    ax.set(xlabel=numeric.replace("_", " "), ylabel="Customers")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
