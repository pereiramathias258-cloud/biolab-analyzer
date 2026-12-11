import io
import time
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from google import genai

st.set_page_config(page_title="BioData AI — Automated Lab & qPCR Suite", layout="centered")

if "free_uses" not in st.session_state:
    st.session_state.free_uses = 0

def run_ai_report(prompt_text):
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        st.error("API Key not configured in Streamlit Secrets.")
        return None, None
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    available = [
        m.name.replace("models/", "")
        for m in client.models.list()
        if "generateContent" in (m.supported_actions or [])
        and ("flash" in m.name.lower() or "hydrogen" in m.name.lower() or "neon" in m.name.lower() or "gemini" in m.name.lower())
        and "tts" not in m.name.lower()
        and "image" not in m.name.lower()
        and "vision" not in m.name.lower()
    ]
    candidates = available[:5] if available else ["gemini-3-flash-preview", "gemini-2.0-flash"]
    for model_name in candidates:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt_text)
            return response.text, model_name
        except Exception:
            time.sleep(0.4)
            continue
    return None, None

def show_paywall():
    st.warning("You have reached your limit of 2 free analyses. Choose a plan to unlock unlimited runs:")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Starter — $11/mo")
        st.write("- Unlimited automated stats & qPCR\n- Standard 300 DPI plots\n- AI Results paragraph\n- Partner-supported footer")
        st.link_button("Subscribe Starter ($11/mo)", "https://lemonsqueezy.com")
    with col_b:
        st.subheader("Pro Lab — $25/mo")
        st.write("- **100% Ad-free workspace**\n- **600 DPI journal-ready plots**\n- **Full AI Results + Discussion**\n- Priority server processing")
        st.link_button("Subscribe Pro Lab ($25/mo)", "https://lemonsqueezy.com")

remaining = max(0, 2 - st.session_state.free_uses)
st.sidebar.header("BioData AI Suite")
st.sidebar.info(f"Free analyses remaining: **{remaining} of 2**")
plan_preview = st.sidebar.radio("Preview Mode:", ["Free / Starter ($11 - 300 DPI)", "Pro Lab ($25 - 600 DPI + Discussion)"])
st.sidebar.markdown("---")
st.sidebar.markdown("### Upgrade Plans")
st.sidebar.markdown("**Starter ($11/mo):** Unlimited stats, 300 DPI plots & AI Results.")
st.sidebar.markdown("**Pro Lab ($25/mo):** Ad-free, 600 DPI plots & Full Discussion.")

st.title("BioData AI — Automated Lab Analysis")
st.write("From raw lab spreadsheets to publication-ready figures and scientific text in seconds.")

tab1, tab2 = st.tabs(["General & Cellular Assays", "qPCR (ΔΔCt) Calculator"])

with tab1:
    st.subheader("General Statistical & Pipetting QC")
    uploaded_file = st.file_uploader("Upload CSV (each column = 1 experimental group)", type=["csv"], key="gen_csv")

    if uploaded_file is not None:
        if st.session_state.free_uses >= 2:
            show_paywall()
        else:
            try:
                df = pd.read_csv(uploaded_file)
                numeric_df = df.select_dtypes(include=[np.number])

                if numeric_df.shape[1] < 2:
                    st.error("Upload a CSV with at least 2 numeric columns (e.g., Control, Treated).")
                else:
                    st.dataframe(numeric_df.head())
                    groups = [numeric_df[col].dropna().values for col in numeric_df.columns]
                    col_names = list(numeric_df.columns)

                    qc_warnings = []
                    stats_summary = []
                    for name, vals in zip(col_names, groups):
                        mean_v = np.mean(vals)
                        sd_v = np.std(vals, ddof=1)
                        cv_v = (sd_v / mean_v * 100) if mean_v != 0 else 0
                        stats_summary.append(f"**{name}:** {mean_v:.2f} ± {sd_v:.2f} (CV: {cv_v:.1f}%)")
                        if cv_v > 15.0:
                            qc_warnings.append(f"Group **{name}** has high variation (CV = {cv_v:.1f}% > 15%). Check for pipetting errors.")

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
                    means = [np.mean(g) for g in groups]
                    sds = [np.std(g, ddof=1) for g in groups]
                    colors = ["#4A90E2", "#50E3C2", "#F5A623", "#9013FE", "#D0021B"][:len(col_names)]

                    ax.bar(col_names, means, yerr=sds, capsize=6, color=colors, alpha=0.85, edgecolor="black", linewidth=1.2)
                    for idx, vals in enumerate(groups):
                        jitter = np.random.normal(0, 0.04, size=len(vals))
                        ax.scatter(np.repeat(idx, len(vals)) + jitter, vals, color="black", zorder=5, s=35, alpha=0.8)

                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.set_ylabel("Measured Endpoint")
                    ax.set_title(f"Experimental Comparison ({test_used}, p = {p_val:.4f})")
                    st.pyplot(fig)

                    is_pro = "Pro Lab" in plan_preview
                    dpi_val = 600 if is_pro else 300
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=dpi_val, bbox_inches="tight")
                    st.download_button(f"Download Plot ({dpi_val} DPI PNG)", data=buf.getvalue(), file_name=f"biolab_{dpi_val}dpi.png", mime="image/png")

                    if st.button("Generate AI Scientific Report", key="btn_gen"):
                        summary_text = "; ".join(stats_summary).replace("**", "")
                        qc_text = " ".join(qc_warnings).replace("**", "") if qc_warnings else "All replicates passed QC (CV < 15%)."
                        extra_instruction = "Also write a brief Discussion paragraph interpreting potential biological mechanisms and experimental limitations." if is_pro else ""

                        prompt = (
                            f"You are a senior biomedical scientist. Write a concise, publication-ready Results paragraph in English "
                            f"based on these metrics: {summary_text}. Statistical method: {test_used}, p-value = {p_val:.4f}. "
                            f"Quality Control: {qc_text}. {extra_instruction} Do not invent numbers."
                        )
                        with st.spinner("Generating scientific draft..."):
                            text_out, used_model = run_ai_report(prompt)
                            if text_out:
                                st.session_state.free_uses += 1
                                st.subheader("Publication-Ready Draft")
                                st.caption(f"Engine: {used_model}")
                                st.write(text_out)
                            else:
                                st.error("AI servers are busy. Please try again in a few seconds.")
            except Exception as e:
                st.error(f"Error reading file: {e}")

with tab2:
    st.subheader("Automated qPCR Relative Expression (2^-ΔΔCt)")
    st.write("Upload a CSV with 4 columns: `Control_Target`, `Control_Ref`, `Treated_Target`, `Treated_Ref` (raw Ct values).")
    qpcr_file = st.file_uploader("Upload qPCR Ct CSV", type=["csv"], key="qpcr_csv")

    if qpcr_file is not None:
        if st.session_state.free_uses >= 2:
            show_paywall()
        else:
            try:
                qdf = pd.read_csv(qpcr_file).dropna()
                if qdf.shape[1] < 4:
                    st.error("CSV must contain 4 columns: Control_Target, Control_Ref, Treated_Target, Treated_Ref.")
                else:
                    c_targ, c_ref, t_targ, t_ref = qdf.iloc[:, 0], qdf.iloc[:, 1], qdf.iloc[:, 2], qdf.iloc[:, 3]
                    dct_ctrl = c_targ - c_ref
                    dct_treat = t_targ - t_ref
                    mean_dct_ctrl = dct_ctrl.mean()

                    ddct_ctrl = dct_ctrl - mean_dct_ctrl
                    ddct_treat = dct_treat - mean_dct_ctrl

                    fc_ctrl = 2 ** (-ddct_ctrl)
                    fc_treat = 2 ** (-ddct_treat)

                    t_stat, p_val = stats.ttest_ind(fc_ctrl, fc_treat)
                    m_ctrl, sd_ctrl = fc_ctrl.mean(), fc_ctrl.std(ddof=1)
                    m_treat, sd_treat = fc_treat.mean(), fc_treat.std(ddof=1)

                    st.success(f"**Fold Change (2^-ΔΔCt):** Control = `{m_ctrl:.2f} ± {sd_ctrl:.2f}` vs. Treated = `{m_treat:.2f} ± {sd_treat:.2f}` | **p-value:** `{p_val:.4f}`")

                    fig2, ax2 = plt.subplots(figsize=(6, 4))
                    ax2.bar(["Control", "Treated"], [m_ctrl, m_treat], yerr=[sd_ctrl, sd_treat], capsize=6, color=["#4A90E2", "#E94E77"], edgecolor="black")
                    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
                    ax2.spines["top"].set_visible(False)
                    ax2.spines["right"].set_visible(False)
