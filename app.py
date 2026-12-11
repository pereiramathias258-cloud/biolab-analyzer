import io
import time
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from google import genai

st.set_page_config(page_title="BioData AI — Automated Lab & Statistical Suite", layout="centered")

if "free_uses" not in st.session_state:
    st.session_state.free_uses = 0

st.title("BioData AI — Automated Lab Analysis")
st.write("Upload your raw CSV experiment file (2 or more groups). Get automated normality checks, publication-grade plots, pipetting QC alerts, and AI results.")

remaining = max(0, 2 - st.session_state.free_uses)
st.sidebar.header("Account & Plan")
st.sidebar.info(f"Free analyses remaining: **{remaining} of 2**")
st.sidebar.markdown("---")
st.sidebar.markdown("### Upgrade Plans")
st.sidebar.markdown("**Starter — $11/mo**\n- Unlimited analyses\n- Standard 300 DPI plots\n- Ad-supported footer")
st.sidebar.markdown("**Pro Lab — $25/mo**\n- Ad-free workspace\n- 600 DPI journal-ready plots\n- Deep AI Discussion & QC")

api_key = st.secrets.get("GEMINI_API_KEY", "")
uploaded_file = st.file_uploader("Upload your CSV file (each column = 1 experimental group)", type=["csv"])

if uploaded_file is not None:
    if st.session_state.free_uses >= 2:
        st.warning("You have reached your limit of 2 free analyses.")
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Starter — $11/mo")
            st.write("Unlimited automated stats, standard plots, and AI summaries.")
            st.link_button("Subscribe Starter ($11)", "https://lemonsqueezy.com")
        with col_b:
            st.subheader("Pro Lab — $25/mo")
            st.write("Ad-free, 600 DPI publication plots, full Discussion draft, and priority AI.")
            st.link_button("Subscribe Pro ($25)", "https://lemonsqueezy.com")
    else:
        try:
            df = pd.read_csv(uploaded_file)
            numeric_df = df.select_dtypes(include=[np.number])

            if numeric_df.shape[1] < 2:
                st.error("Please upload a CSV with at least 2 numeric columns (e.g., Control, Treatment_A, Treatment_B).")
            else:
                st.subheader("1. Data & Pipetting Quality Control (QC)")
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
                        qc_warnings.append(f"Group **{name}** shows high replicate variation (CV = {cv_v:.1f}% > 15%). Check for pipetting errors or outliers.")

                st.write(" | ".join(stats_summary))
                for w in qc_warnings:
                    st.warning(w)

                # Automated Normality & Hypothesis Test Selection
                is_normal = all(stats.shapiro(g)[1] > 0.05 for g in groups if len(g) >= 3)

                if len(groups) == 2:
                    if is_normal:
                        stat, p_val = stats.ttest_ind(groups[0], groups[1])
                        test_used = "Unpaired Student's t-test (parametric, normal distribution confirmed)"
                    else:
                        stat, p_val = stats.mannwhitneyu(groups[0], groups[1])
                        test_used = "Mann-Whitney U test (non-parametric, skewed data detected)"
                else:
                    if is_normal:
                        stat, p_val = stats.f_oneway(*groups)
                        test_used = "One-Way ANOVA (parametric, normal distribution confirmed)"
                    else:
                        stat, p_val = stats.kruskal(*groups)
                        test_used = "Kruskal-Wallis test (non-parametric, skewed data detected)"

                st.subheader("2. Automated Statistical Audit & Plot")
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
                ax.set_title(f"Experimental Comparison ({test_used.split(' (')[0]}, p = {p_val:.4f})")
                st.pyplot(fig)

                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
                st.download_button("Download Publication Plot (PNG)", data=buf.getvalue(), file_name="biolab_figure.png", mime="image/png")

                if st.button("Generate AI Scientific Report"):
                    if not api_key:
                        st.error("API Key not configured in Streamlit Secrets.")
                    else:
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

                        summary_text = "; ".join(stats_summary).replace("**", "")
                        qc_text = " ".join(qc_warnings).replace("**", "") if qc_warnings else "All replicates passed QC (CV < 15%)."

                        prompt = (
                            f"You are a senior biomedical scientist. Write a concise, publication-ready Results paragraph in English "
                            f"based on these exact metrics: {summary_text}. Statistical method automatically selected: {test_used}, "
                            f"resulting in p-value = {p_val:.4f}. Quality Control note: {qc_text}. "
                            f"State the biological and statistical significance clearly without inventing numbers."
                        )

                        response = None
                        used_model = None
                        last_error = None

                        with st.spinner("Generating scientific report (with automatic failover)..."):
                            for model_name in candidates:
                                try:
                                    response = client.models.generate_content(model=model_name, contents=prompt)
                                    used_model = model_name
                                    break
                                except Exception as e:
                                    last_error = e
                                    time.sleep(0.5)
                                    continue

                        if response is not None:
                            st.session_state.free_uses += 1
                            st.subheader("3. Publication-Ready Results Draft")
                            st.caption(f"Engine: {used_model}")
                            st.write(response.text)
                        else:
                            st.error(f"All AI models are temporarily busy. Please try again in a few seconds. Detail: {last_error}")
        except Exception as e:
            st.error(f"Could not read file: {e}")

