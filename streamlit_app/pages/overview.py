import streamlit as st


def render():
    st.markdown("## 📌 Project Overview")
    st.markdown("---")

    # ------------------- CARDS ROW -------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="card">
                <h4>🔍 What This System Does</h4>
                <p>
                Detects toxic behavior across <b>Twitter</b> and <b>Discord</b>
                using fine-tuned Transformer-based NLP models.
                </p>
                <p>
                The system analyzes comments, identifies toxic users,
                and generates platform-wise insights.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="card">
                <h4>🧠 Models Used</h4>
                <ul>
                    <li><b>Fine-Tuned DistilBERT</b> (Primary)</li>
                    <li><b>HuggingFace Toxic-BERT</b> (Comparison)</li>
                </ul>
                <p>
                Custom model is trained on curated toxicity datasets,
                while HuggingFace model is used for benchmark comparison.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="card">
                <h4>📊 Key Features</h4>
                <ul>
                    <li>Live Twitter toxicity detection</li>
                    <li>Toxic user leaderboards</li>
                    <li>Cross-platform profiling</li>
                    <li>Explainable AI (XAI)</li>
                    <li>Automated reports & exports</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    # ------------------- FOOT NOTE -------------------
    st.caption(
        "© 2025 Cross-Platform Toxicity Detection System | Built with Streamlit & Transformers"
    )
