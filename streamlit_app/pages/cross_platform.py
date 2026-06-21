import streamlit as st
import matplotlib.pyplot as plt

from core.cross_platform import analyze_user


def render():
    st.header("🔗 Cross-Platform User Analysis")

    username = st.text_input("Enter User ID (e.g., user_000001)")

    if st.button("Analyze User"):
        if not username.strip():
            st.warning("Please enter a user ID.")
            return

        try:
            with st.spinner("Analyzing user across platforms..."):
                local_avg, hf_avg, comparison, graph_path = analyze_user(username)

            # ---------- SUMMARY ----------
            st.subheader("📊 Toxicity Summary")
            c1, c2 = st.columns(2)
            c1.metric("Your Model (Avg)", local_avg)
            c2.metric("HuggingFace Model (Avg)", hf_avg)

            if hf_avg == 0.0:
                st.warning(
                    "Hugging Face model could not be loaded "
                    "(offline or network issue). HF scores may be zero."
                )

            # ---------- COMPARISON GRAPH ----------
            st.subheader("📈 Platform-wise Comparison")

            fig, ax = plt.subplots(figsize=(10, 4))  

            labels = list(comparison.keys())
            values = list(comparison.values())

            ax.bar(labels, values)
            ax.set_ylabel("Average Toxicity")
            ax.set_ylim(0, 1)
            ax.set_title("Cross-Platform Toxicity Comparison")

            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig) 

            # ---------- SAVED REPORT ----------
            st.subheader("📁 Saved Report")
            st.image(str(graph_path), caption="Saved Cross-Platform Report Graph")

        except FileNotFoundError as e:
            st.error(str(e))

        except ValueError as e:
            st.warning(str(e))

        except Exception as e:
            st.error(f"Unexpected error: {e}")
