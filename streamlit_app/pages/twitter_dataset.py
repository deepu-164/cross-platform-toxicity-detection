import streamlit as st
from pathlib import Path

from bootstrap import *
from core.csv_analysis import analyze_csv


def render():
    st.header("📂 CSV Toxicity Analysis")

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file and st.button("Analyze"):
        path = Path("data/upload.csv")
        path.write_bytes(file.getvalue())

        leaderboard, graph = analyze_csv(path)
        st.table(leaderboard)
        st.image(str(graph))
