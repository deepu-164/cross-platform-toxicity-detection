import streamlit as st

def navbar():
    col1, col2 = st.columns([8, 2])
    with col1:
        st.markdown("### Cross-Platform Toxicity Detection System")
    with col2:
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.rerun()
    st.markdown("---")
