"""
Simple authentication simulation for the Streamlit app.

No real passwords are stored – this is a university demo.
The module provides helper functions to manage Streamlit session state
for login/logout and role-based access control.
"""
import streamlit as st
from src.storage import get_or_create_user


# ---------------------------------------------------------------------------
# Session-state keys
# ---------------------------------------------------------------------------

_KEY_LOGGED_IN = "auth_logged_in"
_KEY_USER_ID = "auth_user_id"
_KEY_USERNAME = "auth_username"
_KEY_ROLE = "auth_role"


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def is_logged_in() -> bool:
    return st.session_state.get(_KEY_LOGGED_IN, False)


def current_user_id() -> str:
    return st.session_state.get(_KEY_USER_ID, "")


def current_username() -> str:
    return st.session_state.get(_KEY_USERNAME, "")


def current_role() -> str:
    return st.session_state.get(_KEY_ROLE, "user")


def is_admin() -> bool:
    return current_role() == "admin"


def login(username: str, role: str) -> dict:
    """
    'Log in' a user: persist to storage and set session state.
    Returns the user record.
    """
    if not username.strip():
        raise ValueError("Username cannot be empty.")
    if role not in ("admin", "user"):
        raise ValueError("Role must be 'admin' or 'user'.")

    user = get_or_create_user(username, role)
    st.session_state[_KEY_LOGGED_IN] = True
    st.session_state[_KEY_USER_ID] = user["user_id"]
    st.session_state[_KEY_USERNAME] = user["username"]
    st.session_state[_KEY_ROLE] = role
    return user


def logout() -> None:
    """Clear all auth-related session state keys."""
    for key in (_KEY_LOGGED_IN, _KEY_USER_ID, _KEY_USERNAME, _KEY_ROLE):
        st.session_state.pop(key, None)


def require_login() -> bool:
    """
    Show a login form if not logged in.
    Returns True when the user is authenticated, False otherwise.
    """
    if is_logged_in():
        return True

    st.title("🔐 Client Requirements AI Bot")
    st.subheader("Login")

    with st.form("login_form"):
        username = st.text_input("Username", placeholder="Enter your username")
        role = st.selectbox("Role", options=["user", "admin"])
        submitted = st.form_submit_button("Login")

    if submitted:
        try:
            login(username, role)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    return False
