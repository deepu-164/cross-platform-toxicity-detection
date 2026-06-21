# streamlit_app/pages/xai.py

import streamlit as st
from bootstrap import *   # ensures project root is in sys.path

from core.xai import explain_text


def render():
    st.header("🧠 Explainable AI (XAI)")

    text = st.text_area("Enter a word or sentence")

    if st.button("Analyze"):
        if not text.strip():
            st.error("Please enter some text")
            return

        try:
            result = explain_text(text)

            st.metric(
                "Toxicity Probability",
                round(result["probability"], 3)
            )
            st.write("**Category:**", result["category"])
            st.write("**Explanation:**", result["explanation"])

        except Exception as e:
            st.error(str(e))
