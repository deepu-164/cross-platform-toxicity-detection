import streamlit as st

from pages import (
    overview,
    twitter_live,
    twitter_dataset,
    cross_platform,
    xai,
    reports,
)

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Cross-Platform Toxicity Detection",
    layout="wide",
)

# --------------------------------------------------
# SESSION DEFAULTS
# --------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "prev_page" not in st.session_state:
    st.session_state.prev_page = "Dashboard"

if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# --------------------------------------------------
# PAGE ORDER (FOR DIRECTION LOGIC)
# --------------------------------------------------
PAGE_ORDER = [
    "Dashboard",
    "Twitter Live",
    "Twitter Dataset",
    "Cross Platform",
    "Explain (XAI)",
    "Reports",
]

# --------------------------------------------------
# THEME
# --------------------------------------------------
def apply_theme():
    if st.session_state.theme == "dark":
        st.markdown(
            """
            <style>
            body, .stApp {
                background:#0f172a;
                color:#e5e7eb;
            }
            button {
                background:#1f2937 !important;
                color:white !important;
            }
            </style>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <style>
            body, .stApp {
                background:#f8fafc;
                color:#0f172a;
            }
            button {
                background:#e5e7eb !important;
                color:#0f172a !important;
            }
            </style>
            """,
            unsafe_allow_html=True
        )

apply_theme()

# --------------------------------------------------
# GLOBAL CSS (NAVBAR + TRANSITIONS)
# --------------------------------------------------
st.markdown(
    """
    <style>
    /* NAV BUTTONS */
    .nav-btn button {
        border-radius: 12px;
        transition: all 0.25s ease;
    }

    .nav-btn button:hover {
        box-shadow: 0 0 12px rgba(59,130,246,0.7);
        transform: translateY(-2px);
    }

    /* PAGE TRANSITIONS */
    .slide-right {
        animation: slideRight 0.45s ease;
    }

    .slide-left {
        animation: slideLeft 0.45s ease;
    }

    @keyframes slideRight {
        from { opacity:0; transform:translateX(30px); }
        to { opacity:1; transform:translateX(0); }
    }

    @keyframes slideLeft {
        from { opacity:0; transform:translateX(-30px); }
        to { opacity:1; transform:translateX(0); }
    }

    /* LOGIN CARD */
    .login-box {
        animation: fadeIn 0.6s ease;
        max-width: 420px;
        margin: auto;
        padding: 2rem;
        border-radius: 14px;
        background: rgba(255,255,255,0.04);
        box-shadow: 0 12px 30px rgba(0,0,0,0.3);
    }

    @keyframes fadeIn {
        from { opacity:0; transform:translateY(20px); }
        to { opacity:1; transform:translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# LOGIN PAGE
# --------------------------------------------------
def login_page():
    st.markdown(
        """
        <div class="login-box">
            <h2 style="text-align:center;">🔐 Admin Login</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
            st.session_state.page = "Dashboard"
            st.session_state.prev_page = "Dashboard"
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid credentials")

# --------------------------------------------------
# LOGOUT
# --------------------------------------------------
def handle_logout():
    st.session_state.clear()
    st.success("You have been logged out successfully.")
    st.stop()

# --------------------------------------------------
# NAVBAR
# --------------------------------------------------
def navbar():
    cols = st.columns([1,1,1,1,1,1,0.5,1])

    for idx, page in enumerate(PAGE_ORDER):
        with cols[idx]:
            if st.button(page):
                st.session_state.prev_page = st.session_state.page
                st.session_state.page = page
                st.rerun()

    # THEME TOGGLE
    with cols[6]:
        if st.button("🌙" if st.session_state.theme == "dark" else "☀️"):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()

    # ADMIN DROPDOWN
    with cols[7]:
        with st.popover("👤 Admin"):
            st.markdown("**Logged in as:** admin")
            if st.button("Logout"):
                handle_logout()

    st.markdown("---")

# --------------------------------------------------
# ROUTER (DIRECTION-AWARE)
# --------------------------------------------------
def router():
    current = st.session_state.page
    previous = st.session_state.prev_page

    current_idx = PAGE_ORDER.index(current)
    prev_idx = PAGE_ORDER.index(previous)

    animation_class = "slide-right" if current_idx > prev_idx else "slide-left"

    st.markdown(f'<div class="{animation_class}">', unsafe_allow_html=True)

    if current == "Dashboard":
        overview.render()
    elif current == "Twitter Live":
        twitter_live.render()
    elif current == "Twitter Dataset":
        twitter_dataset.render()
    elif current == "Cross Platform":
        cross_platform.render()
    elif current == "Explain (XAI)":
        xai.render()
    elif current == "Reports":
        reports.render()

    st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------
# APP FLOW
# --------------------------------------------------
if not st.session_state.logged_in:
    login_page()
else:
    navbar()
    router()
