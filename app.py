import streamlit as st
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from google import genai

st.set_page_config(page_title="BioData AI Analyzer", layout="centered")
st.title("BioData AI — Automated Lab Analysis")
st.write("Upload your raw CSV experiment file (Control vs. Treated) for instant statistics, publication-ready plots, and AI biological interpretation.")

api_key = st.secrets.get("GEMINI_API_KEY", "")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("1. Raw Data Preview")
    st.dataframe(df.head())

    if len(df.columns) >= 2:
        col1, col2 = df.columns[0], df.columns[1]
        group1 = df[col1].dropna()
        group2 = df[col2].dropna()

        t_stat, p_val = stats.ttest_ind(group1, group2)
        mean1, mean2 = group1.mean(), group2.mean()
        sd1, sd2 = group1.std(), group2.std()

        st.subheader("2. Statistical Summary & Plot")
        st.write(f"**{col1}:** Mean = {mean1:.2f} ± {sd1:.2f} | **{col2}:** Mean = {mean2:.2f} ± {sd2:.2f}")
        st.write(f"**Student's t-test p-value:** `{p_val:.4f}`")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([col1, col2], [mean1, mean2], yerr=[sd1, sd2], capsize=8, color=["#4A90E2", "#50E3C2"], edgecolor="black")
        ax.set_ylabel("Measured Value")
        ax.set_title(f"Comparison (p = {p_val:.4f})")
        st.pyplot(fig)

        if st.button("Generate AI Scientific Report"):
            if not api_key:
                st.error("API Key not configured in Streamlit Secrets.")
            else:
                try:
                    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
                    available = [
                        m.name.replace("models/", "")
                        for m in client.models.list()
                        if "generateContent" in (m.supported_actions or [])
                        and ("flash" in m.name.lower() or "hydrogen" in m.name.lower() or "gemini" in m.name.lower())
                        and "tts" not in m.name.lower()
                        and "image" not in m.name.lower()
                    ]
                    chosen_model = available[0] if available else "gemini-3-flash-preview"

                    prompt = (
                        f"You are a senior biomedical researcher. Write a concise, publication-ready Results paragraph in English "
                        f"interpreting this experiment: Group '{col1}' (mean={mean1:.2f}, SD={sd1:.2f}) vs Group '{col2}' "
                        f"(mean={mean2:.2f}, SD={sd2:.2f}), two-sample t-test p-value={p_val:.4f}. Highlight statistical significance clearly."
                    )
                    with st.spinner(f"Analyzing results with {chosen_model}..."):
                        response = client.models.generate_content(model=chosen_model, contents=prompt)
                        st.subheader("3. Publication-Ready Results Draft")
                        st.caption(f"Model used: {chosen_model}")
                        st.write(response.text)
                except Exception as e:
                    st.error(f"Error detail: {e}")
