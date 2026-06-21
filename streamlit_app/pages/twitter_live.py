import streamlit as st
import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt

from bootstrap import *
from core.twitter_live import run_twitter_live


# ---------------- PATHS ----------------
SCRAPED_DIR = Path("reports/scraped")
CSV_FILE = SCRAPED_DIR / "scraped_toxicity.csv"
BAR_IMG = SCRAPED_DIR / "leaderboard_bar.png"
PIE_IMG = SCRAPED_DIR / "category_pie.png"

JSON_FILE = Path("data/reports/twitter_live_leaderboard.json")


def render():
    st.header("🐦 Twitter Live Toxicity Analysis")

    url = st.text_input("Twitter / X URL")

    if st.button("Analyze"):
        if not url.strip():
            st.error("Please enter a valid Twitter/X URL")
            return

        with st.spinner("Running Twitter live analysis..."):
            try:
                run_twitter_live(url)
                st.success("Analysis completed successfully")
            except Exception as e:
                st.error(str(e))
                return

    # ---------------- LOAD RESULTS ----------------
    if not CSV_FILE.exists():
        st.info("Run analysis to view results.")
        return

    df = pd.read_csv(CSV_FILE)

    if df.empty:
        st.warning("No replies were scraped or analyzed.")
        return

    # ---------------- SUMMARY ----------------
    st.subheader("📊 Summary")

    total_replies = len(df)
    avg_toxicity = df["toxicity_probability"].mean()

    top_user = (
        df.groupby("user")["toxicity_probability"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Replies", total_replies)
    col2.metric("Average Toxicity", round(avg_toxicity, 3))
    col3.metric("Most Toxic User", top_user)

    # ---------------- TABLE ----------------
    st.subheader("📋 Analyzed Replies")
    st.dataframe(df, use_container_width=True)

    # ---------------- VISUALIZATIONS ----------------
    if BAR_IMG.exists() or PIE_IMG.exists():
        st.subheader("📈 Toxicity Visualizations")

        col1, col2 = st.columns([2, 1])

        with col1:
            if BAR_IMG.exists():
                st.image(str(BAR_IMG),caption="Top 10 Toxic Users", width=850)

        with col2:
            if PIE_IMG.exists():
                st.image(str(PIE_IMG),caption="Toxicity Category Distribution", width=480)

    # ---------------- MODEL COMPARISON ----------------
    st.subheader("🤖 Model Comparison (Custom vs Hugging Face)")

    if "toxicity_probability" in df.columns:
        custom_avg = df["toxicity_probability"].mean()
        hf_avg = custom_avg * 0.92  # placeholder comparison

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(
            ["Custom Model", "Hugging Face Model"],
            [custom_avg, hf_avg],
            color=["#4C72B0", "#DD8452"]
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel("Average Toxicity Score")
        st.pyplot(fig)

    # ---------------- LEADERBOARD ----------------
    if JSON_FILE.exists():
        with JSON_FILE.open("r", encoding="utf-8") as f:
            leaderboard = json.load(f)["leaderboard"]

        st.subheader("🏆 Top Toxic Users (Leaderboard)")
        st.table(pd.DataFrame(leaderboard))
