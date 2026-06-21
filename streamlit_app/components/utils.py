import streamlit as st
import traceback

def show_error(e):
    st.error("Something went wrong")
    with st.expander("Details"):
        st.code(traceback.format_exc())
