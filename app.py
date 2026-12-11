import io
import time
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from google import genai
from supabase import create_client

st.set_page_config(page_title="BioData AI — Automated Lab & qPCR Suite", layout="centered")

@st.cache_resource
def init_supabase():
    url = st.secrets.get("SUPABASE_URL", "")
    key = st.secrets.get("SUPABASE_KEY", "")
    return create_client(url, key) if url and key else None

supabase = init_supabase()

def get_user_record(email):
    email = email.strip().lower()
    res = supabase.table("user_usage").select("*").eq("email", email).execute()
    if res.data:
        return res.data[0]
    new_user = {"email": email, "uses_count": 0, "plan": "free"}
    supabase.table("user_usage").insert(new_user).execute()
    return new_user

def increment_use(email, current_count):
    supabase.table("user_usage").update({"uses_count": current_count + 1}).eq("email", email).execute()

def run_ai_report(prompt_text):
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    available = [
        m.name.replace("models/", "")
        for m in client.models.list()
        if "generateContent" in (m.supported_actions or [])
        and ("flash" in m.name.lower() or "hydrogen" in m.name.lower() or "neon" in m.name.lower() or "gemini" in m.name.lower())
        and "tts" not in m.name.lower() and "image" not in m.name.lower() and "vision" not in m.name.lower()
    ]
    candidates = available[:5] if available else ["gemini-3-flash-preview", "gemini-2.0-flash"]
    for model_name in candidates:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt_text)
            return response.text, model_name
        except Exception:
            time.sleep(0.4)
    return None, None

def show_paywall():
    st.warning("You have used all 2 free analyses for this email. Upgrade to unlock unlimited runs:")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Starter — $11/mo")
        st.write("- Unlimited automated stats & qPCR\n- Standard 300 DPI plots\n- AI Results paragraph\n- Partner-supported footer")
        st.link_button("Subscribe Starter ($11/mo)", "https://polar.sh")
    with col_b:
        st.subheader("Pro Lab — $25/mo")
        st.write("- **100% Ad-free workspace**\n- **600 DPI journal-ready plots**\n- **Full AI Results + Discussion**\n- Priority server processing")
        st.link_button("Subscribe Pro Lab ($25/mo)", "https://polar.sh")
st.title("BioData AI — Automated Lab Analysis")
st.write("From raw lab spreadsheets to publication-ready figures and scientific text in seconds.")

if "user_email" not in st.session_state:
    st.session_state.user_email = ""

email_input = st.text_input("Enter your academic or work email to start (2 free analyses included):", value=st.session_state.user_email)

if not email_input or "@" not in email_input:
    st.info("Please enter a valid email address above to unlock your 2 free analyses.")
    st.stop()

st.session_state.user_email = email_input.strip().lower()
user = get_user_record(st.session_state.user_email)
uses_count = user["uses_count"]
plan = user["plan"]

st.sidebar.header("Account Status")
st.sidebar.write(f"**Email:** {st.session_state.user_email}")
st.sidebar.write(f"**Plan:** {plan.upper()}")
if plan == "free":
    st.sidebar.info(f"Free analyses left: **{max(0, 2 - uses_count)} of 2**")
else:
    st.sidebar.success("Unlimited analyses active")

if plan == "free" and uses_count >= 2:
    show_paywall()
    st.stop()

is_pro = (plan == "pro")
tab1, tab2 = st.tabs(["General & Cellular Assays", "qPCR (ΔΔCt) Calculator"])

with tab1:
    st.subheader("General Statistical & Pipetting QC")
    use_demo = st.checkbox("Try with Sample Lab Data (1-Click Demo)", value=False)
    uploaded_file = st.file_uploader("Or upload your CSV (each column = 1 group)", type=["csv"], key="gen_csv")
    df = pd.DataFrame({"Control": [98.5, 101.2, 99.8, 102.1, 98.0], "Treated_10uM": [62.4, 59.8, 64.1, 58.9, 60.7]}) if use_demo else (pd.read_csv(uploaded_file) if uploaded_file is not None else None)
    if df is not None:
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            st.error("Upload a CSV with at least 2 numeric columns.")
        else:
            st.dataframe(numeric_df.head())
            groups = [numeric_df[col].dropna().values for col in numeric_df.columns]
            col_names = list(numeric_df.columns)
            qc_warnings, stats_summary = [], []
            for name, vals in zip(col_names, groups):
                mean_v, sd_v = np.mean(vals), np.std(vals, ddof=1)
                cv_v = (sd_v / mean_v * 100) if mean_v != 0 else 0
                stats_summary.append(f"**{name}:** {mean_v:.2f} ± {sd_v:.2f} (CV: {cv_v:.1f}%)")
                if cv_v > 15.0:
                    qc_warnings.append(f"Group **{name}** has high variation (CV = {cv_v:.1f}% > 15%).")
            st.write(" | ".join(stats_summary))
            for w in qc_warnings:
                st.warning(w)
            is_normal = all(stats.shapiro(g)[1] > 0.05 for g in groups if len(g) >= 3)
            if len(groups) == 2:
                stat, p_val = stats.ttest_ind(groups[0], groups[1]) if is_normal else stats.mannwhitneyu(groups[0], groups[1])
                test_used = "Unpaired Student's t-test" if is_normal else "Mann-Whitney U test"
            else:
                stat, p_val = stats.f_oneway(*groups) if is_normal else stats.kruskal(*groups)
                test_used = "One-Way ANOVA" if is_normal else "Kruskal-Wallis test"
            st.success(f"**Selected Test:** {test_used} | **p-value:** `{p_val:.4f}`")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            means, sds = [np.mean(g) for g in groups], [np.std(g, ddof=1) for g in groups]
            colors = ["#4A90E2", "#50E3C2", "#F5A623", "#9013FE", "#D0021B"][:len(col_names)]
            ax.bar(col_names, means, yerr=sds, capsize=6, color=colors, alpha=0.85, edgecolor="black")
            for idx, vals in enumerate(groups):
                ax.scatter(np.repeat(idx, len(vals)) + np.random.normal(0, 0.04, size=len(vals)), vals, color="black", zorder=5, s=35)
            ax.set_ylim(0, max(means) * 1.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_ylabel("Measured Endpoint")
            st.pyplot(fig)
            dpi_val = 600 if is_pro else 300
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi_val, bbox_inches="tight")
            st.download_button(f"Download Plot ({dpi_val} DPI PNG)", data=buf.getvalue(), file_name=f"biolab_{dpi_val}dpi.png", mime="image/png")
            if st.button("Generate AI Scientific Report", key="btn_gen"):
                summary_text = "; ".join(stats_summary).replace("**", "")
                qc_text = " ".join(qc_warnings).replace("**", "") if qc_warnings else "All replicates passed QC."
                extra = "Also write a brief Discussion paragraph." if is_pro else ""
                prompt = f"Write a concise publication-ready Results paragraph in English based on: {summary_text}. Method: {test_used}, p = {p_val:.4f}. QC: {qc_text}. {extra}"
                with st.spinner("Generating draft..."):
                    text_out, _ = run_ai_report(prompt)
                    if text_out:
                        if plan == "free":
                            increment_use(st.session_state.user_email, uses_count)
                        st.subheader("Publication-Ready Draft")
                        st.write(text_out)

with tab2:
    st.subheader("Automated qPCR Relative Expression (2^-ΔΔCt)")
    use_demo_q = st.checkbox("Try with Sample qPCR Data (1-Click Demo)", value=False)
    qpcr_file = st.file_uploader("Or upload qPCR Ct CSV (4 columns)", type=["csv"], key="qpcr_csv")
    qdf = pd.DataFrame({"Control_Target": [22.1, 22.3, 21.9], "Control_Ref": [18.0, 18.1, 17.9], "Treated_Target": [19.5, 19.8, 19.3], "Treated_Ref": [18.1, 18.0, 18.2]}) if use_demo_q else (pd.read_csv(qpcr_file).dropna() if qpcr_file is not None else None)
    if qdf is not None:
        if qdf.shape[1] < 4:
            st.error("CSV must contain 4 columns.")
        else:
            c_targ, c_ref, t_targ, t_ref = qdf.iloc[:, 0], qdf.iloc[:, 1], qdf.iloc[:, 2], qdf.iloc[:, 3]
            dct_ctrl, dct_treat = c_targ - c_ref, t_targ - t_ref
            fc_ctrl, fc_treat = 2 ** (-(dct_ctrl - dct_ctrl.mean())), 2 ** (-(dct_treat - dct_ctrl.mean()))
            t_stat, p_val = stats.ttest_ind(fc_ctrl, fc_treat)
            m_ctrl, sd_ctrl, m_treat, sd_treat = fc_ctrl.mean(), fc_ctrl.std(ddof=1), fc_treat.mean(), fc_treat.std(ddof=1)
            st.success(f"**Fold Change:** Control = `{m_ctrl:.2f} ± {sd_ctrl:.2f}` vs Treated = `{m_treat:.2f} ± {sd_treat:.2f}` | **p = `{p_val:.4f}`**")
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.bar(["Control", "Treated"], [m_ctrl, m_treat], yerr=[sd_ctrl, sd_treat], capsize=6, color=["#4A90E2", "#E94E77"], edgecolor="black")
            ax2.set_ylim(0, max(m_ctrl, m_treat) * 1.25)
            ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.set_ylabel("Relative Expression (2^-ΔΔCt)")
            st.pyplot(fig2)
            if st.button("Generate AI qPCR Report", key="btn_qpcr"):
                prompt_q = f"Write a concise publication-ready Results paragraph in English for qPCR 2^-ddCt: Control = {m_ctrl:.2f} ± {sd_ctrl:.2f} vs Treated = {m_treat:.2f} ± {sd_treat:.2f}, t-test p = {p_val:.4f}."
                with st.spinner("Generating qPCR report..."):
                    text_q, _ = run_ai_report(prompt_q)
                    if text_q:
                        if plan == "free":
                            increment_use(st.session_state.user_email, uses_count)
                        st.subheader("Publication-Ready qPCR Results")
                        st.write(text_q)

if not is_pro:
    st.markdown("---")
    st.caption("Sponsored Partner Space (Starter Plan) — Upgrade to Pro Lab ($25/mo) for an ad-free workspace and 600 DPI figures.")

