"""앱 비밀번호 잠금. 비밀번호는 코드가 아니라 Streamlit Secrets의 APP_PASSWORD에 둔다."""
import hmac, time
import streamlit as st

def require_password():
    if st.session_state.get("auth_ok"):
        return
    try:
        expected = str(st.secrets.get("APP_PASSWORD", "")).strip()
    except Exception:
        expected = ""
    st.title("🔒 비공개 앱")
    if len(expected) < 8:
        st.error("비밀번호가 아직 설정되지 않아 잠겨 있습니다. Streamlit 앱 설정의 Secrets에 APP_PASSWORD를 8자 이상으로 추가해 주세요.")
        st.stop()
    with st.form("login"):
        typed = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("들어가기", use_container_width=True)
    if submitted:
        if hmac.compare_digest(typed.strip().encode(), expected.encode()):
            st.session_state["auth_ok"] = True
            st.rerun()
        time.sleep(2)   # 연속 대입을 느리게
        st.error("비밀번호가 맞지 않습니다.")
    st.stop()
