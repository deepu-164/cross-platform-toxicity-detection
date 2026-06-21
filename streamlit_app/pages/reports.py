import streamlit as st
from pathlib import Path


def render():
    st.header("📊 Reports")

    folder = st.selectbox(
        "Select Report Type",
        ["scraped", "csv_prediction", "cross"]
    )

    report_path = Path("reports") / folder

    if not report_path.exists():
        st.warning("No reports available")
        return

    for file in report_path.iterdir():
        if file.suffix in [".png", ".jpg"]:
            st.image(str(file))
        elif file.suffix == ".csv":
            st.download_button(
                label=f"Download {file.name}",
                data=file.read_bytes(),
                file_name=file.name
            )
