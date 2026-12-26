import json, os
import FinanceDataReader as fdr
import pandas as pd
import streamlit as st

st.set_page_config(page_title="단기 스윙 검색기", page_icon="📈", layout="centered")
from auth import require_password
require_password()

import swing_core as core
from daily_telegram import summarize_news

OLD_HISTORY = "recommended_history.json"   # 예전 앱이 저장하던 추천 기록
V = core.VERIFIED

@st.cache_data(ttl=86400)
def get_stocks():
    df = fdr.StockListing("KRX")
    df["Display"] = df["Name"] + " (" + df["Code"] + ")"
    return df[["Name", "Code", "Display"]]

@st.cache_data(ttl=3600)
def get_chart(code, days):
    return core.add_signals(core.load_prices(code, days))

@st.cache_data(ttl=600)
def refreshed_records():
    return core.update_records(core.load_records())

def stats(rets):
    c1, c2, c3 = st.columns(3)
    c1.metric("끝난 매매", f"{len(rets)}건")
    c2.metric("승률", f"{(rets > 0).mean() * 100:.1f}%" if len(rets) else "-")
    c3.metric("평균 수익", f"{rets.mean():+.2f}%" if len(rets) else "-")

def tab_check(stock):
    if not st.button("🔍 조건 확인", type="primary", use_container_width=True):
        return
    if stock is None:
        st.warning("먼저 종목을 선택해 주세요.")
        return
    df = get_chart(stock["Code"], 600)
    r = df.iloc[-1]
    st.metric(f"{df.index[-1]:%Y-%m-%d} 종가", f"{r['Close']:,.0f}원")
    checks = [("주가가 20일선 위", r["Close"] > r["MA20"]), ("20일선이 60일선 위", r["MA20"] > r["MA60"]),
              (f"52주 고가의 95% 이상 (현재 {r['Near_High']:.1f}%)", r["Near_High"] >= 95),
              (f"거래량 평균의 150% 이상 (현재 {r['Vol_Ratio']:.0f}%)", r["Vol_Ratio"] >= 150)]
    for text, ok in checks:
        st.write(("✅ " if ok else "⬜ ") + text)
    passed = sum(bool(ok) for _, ok in checks)
    st.info(f"조건 4개 중 {passed}개 충족. 오를 확률이 아니라 검색 조건에 맞는지만 보여줍니다.")
    st.line_chart(df[["Close", "MA20", "MA60"]].tail(120))
    news, link = summarize_news(stock["Name"])
    st.write(f"📰 {news}")
    if link:
        st.link_button("뉴스 보기", link)

def tab_backtest(stock):
    st.caption("신호 다음 거래일 시가에 사고, 거래 비용 0.35%를 뺀 결과입니다.")
    c1, c2, c3 = st.columns(3)
    hold = c1.slider("보유 거래일", 3, 20, core.HOLD)
    tp = c2.slider("익절(%)", 3.0, 30.0, core.TP, 1.0)
    sl = c3.slider("손절(%)", 2.0, 15.0, core.SL, 1.0)
    if not st.button("🧪 과거 매매 보기", type="primary", use_container_width=True):
        return
    if stock is None:
        st.warning("먼저 종목을 선택해 주세요.")
        return
    t = core.backtest(get_chart(stock["Code"], 2200), hold, tp, sl)
    if t.empty:
        st.warning("이 종목은 과거에 조건이 맞은 적이 없습니다.")
        return
    stats(t["ret"])
    if len(t) < 30:
        st.warning(f"매매가 {len(t)}번뿐이라 이 승률은 우연일 수 있습니다. 한 종목 결과로 설정을 고르지 마세요.")
    st.dataframe(t[["entry_date", "entry", "exit_date", "exit", "reason", "ret"]].rename(columns={
        "entry_date": "매수일", "entry": "매수가", "exit_date": "매도일", "exit": "매도가", "reason": "사유", "ret": "수익률(%)"}), use_container_width=True)

def tab_scan():
    st.write(f"**검색 조건:** {core.RULE_TEXT}")
    st.caption("시총 상위 500 중 거래대금 상위 100종목에서 고가에 가까운 순으로 최대 5개를 고릅니다. 텔레그램 알림과 같은 규칙입니다.")
    if st.button("🔥 지금 검색 (2~3분)", type="primary", use_container_width=True):
        bar = st.progress(0.0)
        day, picks = core.scan(bar.progress)
        bar.empty()
        st.session_state["scan"] = (day, picks)
    if "scan" in st.session_state:
        day, picks = st.session_state["scan"]
        st.subheader(f"{day} 기준 {len(picks)}종목")
        if picks:
            st.dataframe(pd.DataFrame(picks)[["name", "code", "close", "vol", "near_high"]].rename(columns={
                "name": "종목", "code": "코드", "close": "종가", "vol": "거래량(%)", "near_high": "52주 고가 대비(%)"}), use_container_width=True, hide_index=True)
        else:
            st.info("조건에 맞는 종목이 없습니다.")

def tab_records():
    st.caption("매일 저녁 텔레그램으로 보낸 추천의 실제 결과입니다. 자동으로 쌓이고 지울 수 없습니다.")
    records = refreshed_records()
    if not records:
        st.info("아직 기록이 없습니다. 다음 평일 저녁 알림부터 쌓입니다.")
    else:
        df = pd.DataFrame(records)
        stats(df.loc[df["status"] == "종료", "ret"] if "ret" in df else pd.Series(dtype=float))
        cols = {"date": "추천일", "name": "종목", "status": "상태", "entry": "매수가", "exit": "매도가", "reason": "사유", "ret": "수익률(%)"}
        st.dataframe(df.reindex(columns=list(cols)).rename(columns=cols).iloc[::-1], use_container_width=True, hide_index=True)
    if os.path.exists(OLD_HISTORY):
        with st.expander("예전 방식으로 저장된 추천 기록"):
            with open(OLD_HISTORY, encoding="utf-8") as f:
                old = json.load(f)
            st.dataframe(pd.DataFrame(old), use_container_width=True)
            st.download_button("내려받기", json.dumps(old, ensure_ascii=False, indent=2), file_name="swing_history.json")

st.title("📈 1~2주 단기 스윙 검색기")
st.warning(f"과거 검증({V['기간']}, {V['건수']:,}건): 승률 {V['승률']}%, 거래당 평균 {V['평균']:+.2f}%. "
           f"같은 날 다른 종목보다 {V['초과']:+.2f}%p로 뚜렷한 차이가 없었습니다. 매수 신호가 아니라 관심종목을 추리는 용도로 쓰세요.")
stocks = get_stocks()
sel = st.selectbox("종목 선택", stocks["Display"].tolist(), index=None, placeholder="예: 삼성전자, SK하이닉스...")
stock = stocks[stocks["Display"] == sel].iloc[0] if sel else None
t1, t2, t3, t4 = st.tabs(["🔍 종목 확인", "📊 백테스트", "🏆 오늘의 검색", "📒 실제 성적"])
with t1:
    tab_check(stock)
with t2:
    tab_backtest(stock)
with t3:
    tab_scan()
with t4:
    tab_records()
