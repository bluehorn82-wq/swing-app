import concurrent.futures as cf
import json, math, os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="단기 스윙 검색기", page_icon="📈", layout="centered")
from auth import require_password
require_password()

import swing_core as core
from daily_telegram import summarize_news
import legacy_scanner

OLD_HISTORY = "recommended_history.json"   # 예전 앱이 저장하던 추천 기록
V = core.VERIFIED

@st.cache_data(ttl=86400)
def get_stocks():
    df = core.load_listing()
    df["Display"] = df["Name"] + " (" + df["Code"] + ")"
    return df[["Name", "Code", "Market", "Display"]]

@st.cache_data(ttl=3600)
def get_chart(code, days):
    return core.add_signals(core.load_prices(code, days))

@st.cache_data(ttl=3600)
def get_market_up():
    return core.market_up()

def norm_code(code):
    s = str(code or "").strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(6) if s else ""

def _finite(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None

def change_pct(rec_price, cur_price):
    """추천가 대비 현재가 수익률(%). 추천가가 없거나 0 이하면 None."""
    rec, cur = _finite(rec_price), _finite(cur_price)
    if rec is None or cur is None or rec <= 0:
        return None
    return (cur - rec) / rec * 100

def fmt_won(v):
    f = _finite(v)
    return "-" if f is None else f"{int(round(f)):,}원"

def fmt_pct(v):
    f = _finite(v)
    return "-" if f is None else f"{f:+.2f}%"

def fmt_signal(v):
    """Signal 점수(검색 조건 4개 중 맞은 개수)를 '3/4' 꼴로. 예전 기록처럼 값이 없으면 '-'."""
    f = _finite(v)
    return "-" if f is None else f"{int(round(f))}/4"

def fmt_level(v, scale=1, digits=0):
    f = _finite(v)
    return "-" if f is None else f"{f * scale:.{digits}f}%"

VERDICT_NOTE = ("'관망'은 과거 승률표(win_table.json)의 엄격 기준(두 기간 모두 평균 > 0, 같은 날 전체보다 높음, t ≥ 2)을 "
                "통과한 구간이 없어서 붙습니다. Signal 점수는 검색 조건 4개(주가>20일선, 20일선>60일선, 52주 고가 95% 이상, "
                "거래량 150% 이상) 중 맞은 개수이고 매수 신호가 아닙니다.")

@st.cache_data(ttl=300)
def latest_closes(codes):
    """종목코드 → (최근 종가, 기준일). 종목별 실패는 (None, '')로 두고 계속 진행한다."""
    def one(code):
        try:
            close = core.load_prices(code, 20)["Close"].dropna()
            if close.empty:
                return code, (None, "")
            return code, (float(close.iloc[-1]), f"{close.index[-1]:%Y-%m-%d}")
        except Exception:
            return code, (None, "")
    codes = list(dict.fromkeys(c for c in codes if c))
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(one, codes))

def perf_summary(rows):
    """수익률이 계산된 행들만 모아 상승·하락 건수와 평균을 낸다."""
    chgs = [r["chg"] for r in rows if r["chg"] is not None]
    dates = [r["price_date"] for r in rows if r["price_date"]]
    return {"n": len(chgs), "up": sum(c > 0 for c in chgs), "down": sum(c < 0 for c in chgs),
            "avg": sum(chgs) / len(chgs) if chgs else None, "date": max(dates) if dates else ""}

def show_perf_summary(s):
    c1, c2, c3 = st.columns(3)
    c1.metric("추천가 대비 평균", "-" if s["avg"] is None else f"{s['avg']:+.2f}%")
    c2.metric("오른 / 내린 종목", f"{s['up']} / {s['down']}" if s["n"] else "-")
    c3.metric("현재가 기준일", s["date"] or "-")

CHAT_SIGNALS_URL = "https://raw.githubusercontent.com/bluehorn82-wq/swing-app/main/chat/signals/latest.json"
CHAT_SIGNALS_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat", "signals", "latest.json")
CHAT_DISCLAIMER = "단톡방 언급 참고용 · 검증 안 됨 · 매수 근거 아님"
CHAT_TONE = {"bullish": "긍정", "bearish": "부정", "neutral": "중립"}
CHAT_CATEGORY = {"crypto": "크립토", "overseas": "해외", "macro": "매크로"}

@st.cache_data(ttl=300)
def load_chat_signals():
    """단톡방 하루치 집계. GitHub에서 먼저 받고, 실패하면 저장소 안 파일을 쓴다. 없거나 깨져도 앱은 계속 돈다."""
    try:
        res = requests.get(CHAT_SIGNALS_URL, timeout=5)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    try:
        with open(CHAT_SIGNALS_LOCAL, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def _chat_time(ts):
    try:
        return pd.to_datetime(ts).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)

def chat_mention(code):
    """이 종목이 단톡방 집계에 있으면 한 줄 참고 문구를 만든다."""
    data = load_chat_signals()
    for s in data.get("stocks") or []:
        if str(s.get("code", "")).zfill(6) == str(code):
            rooms = ", ".join(s.get("rooms") or [])
            return (f"💬 최근 단톡방 언급: {s.get('mentions', 0)}회 ({rooms}) — "
                    f"{s.get('summary_1line', '')} · 참고용")
    return None

def show_outlook(o, price):
    if o is None:
        st.info("거래가 적거나 상장된 지 얼마 안 돼 승률을 계산하지 않습니다.")
        return
    top = max(o["plans"], key=lambda p: p["win"])
    text = f"지금 가격 {price:,.0f}원 · 과거 승률 약 {top['win']}% · {o['verdict']}"
    (st.success if o["verdict"] != "관망" else st.warning)(f"### {text}")
    for p in o["plans"]:
        st.write(f"**{p['name']}** ({p['hold']}거래일 안에 {p['target']:,}원 +{p['tp']}% / 손절 {p['stop']:,}원 -{p['sl']}%)  \n"
                 f"승률 약 **{p['win']}%** · 거래당 평균 **{p['avg']:+.2f}%** · 비슷한 과거 사례 {p['n']:,}건")
    if o["verdict"] == "관망":
        st.caption("관망인 이유: 비슷한 상태에서 산 결과가 비용을 빼면 꾸준히 이익이라는 증거가 없었고, "
                   "과거 승률표(win_table.json)의 엄격 기준을 통과한 구간이 아직 없습니다.")
    st.caption(f"{core.WIN['기간']} 실제 주가 기준이며 앞으로의 확률이 아닙니다. 다른 기간에서는 평균 4~6%p 어긋났습니다. 승률이 높아도 평균이 마이너스면 오래 할수록 손해입니다.")

@st.cache_data(ttl=600)
def refreshed_records():
    return core.update_records(core.load_records())

def stats(rets):
    c1, c2, c3 = st.columns(3)
    c1.metric("끝난 매매", f"{len(rets)}건")
    c2.metric("승률", f"{(rets > 0).mean() * 100:.1f}%" if len(rets) else "-")
    c3.metric("평균 수익", f"{rets.mean():+.2f}%" if len(rets) else "-")

def tab_check(stock):
    mention = chat_mention(stock["Code"]) if stock is not None else None
    if mention:
        st.caption(mention)
    if not st.button("🔍 지금 가격 승률 보기", type="primary", use_container_width=True):
        return
    if stock is None:
        st.warning("먼저 종목을 선택해 주세요.")
        return
    df = get_chart(stock["Code"], 600)
    r = df.iloc[-1]
    st.metric(f"{df.index[-1]:%Y-%m-%d} 종가", f"{r['Close']:,.0f}원")
    show_outlook(core.outlook(r, stock["Market"], get_market_up()), r["Close"])
    st.divider()
    checks = [("주가가 20일선 위", r["Close"] > r["MA20"]), ("20일선이 60일선 위", r["MA20"] > r["MA60"]),
              (f"52주 고가의 95% 이상 (현재 {r['Near_High']:.1f}%)", r["Near_High"] >= 95),
              (f"거래량 평균의 150% 이상 (현재 {r['Vol_Ratio']:.0f}%)", r["Vol_Ratio"] >= 150)]
    for text, ok in checks:
        st.write(("✅ " if ok else "⬜ ") + text)
    passed = sum(bool(ok) for _, ok in checks)
    st.info(f"Signal {passed}/4 — 검색 조건 4개 중 {passed}개 충족. 오를 확률이 아니라 검색 조건에 맞는지만 보여줍니다.")
    st.line_chart(df[["Close", "MA20", "MA60"]].tail(120))
    news, link = summarize_news(stock["Name"])
    st.write(f"📰 {news}")
    if link:
        st.link_button("뉴스 보기", link)

def tab_backtest(stock):
    st.caption(f"조건({core.RULE_TEXT})이 맞은 다음 거래일 시가에 사고, 거래 비용 0.35%를 뺀 결과입니다. "
               f"전체 종목 검증({V['기간']}, {V['건수']:,}건)에서는 승률 {V['승률']}%, 평균 {V['평균']:+.2f}%로 다른 종목과 뚜렷한 차이가 없었습니다.")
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
    st.caption("시총 상위 500 중 거래대금 상위 100종목에서, 비슷한 상태의 과거 승률이 높은 순으로 최대 3개를 고릅니다. 텔레그램 알림과 같은 규칙입니다. "
               "Signal 점수는 검색 조건 4개 중 맞은 개수입니다.")
    if st.button("🔥 승률 높은 종목 찾기 (2~3분)", type="primary", use_container_width=True):
        bar = st.progress(0.0)
        st.session_state["scan"] = core.scan(bar.progress)
        bar.empty()
    if "scan" in st.session_state:
        day, picks = st.session_state["scan"]
        st.subheader(f"{day} 종가 기준 {len(picks)}종목")
        for p in picks:
            st.write(f"**{p['name']}** ({p['code']}) {p['close']:,}원  \n"
                     f"👉 과거 승률 약 **{p['win']}%** · **{p['verdict']}** · Signal **{fmt_signal(p.get('signal'))}**  \n"
                     f"{p['hold']}거래일 안 목표 {p['target']:,}원(+{p['tp']}%) / 손절 {p['stop']:,}원(-{p['sl']}%) · 거래당 평균 {p['avg']:+.2f}%  \n"
                     f"거래량 {fmt_level(p.get('vol_ratio'))} (20일 평균 대비) · 20일 변동폭 {fmt_level(p.get('range20'), 100, 1)}")
        if picks and any(p.get("verdict") == "관망" for p in picks):
            st.caption(VERDICT_NOTE)
        if not picks:
            st.info("오늘은 보낼 만한 종목이 없습니다.")

def tab_records():
    st.caption("매일 저녁 텔레그램으로 보낸 추천의 실제 결과입니다. 자동으로 쌓이고 지울 수 없습니다.")
    records = refreshed_records()
    old = []
    if os.path.exists(OLD_HISTORY):
        try:
            with open(OLD_HISTORY, encoding="utf-8") as f:
                old = json.load(f)
            if not isinstance(old, list):
                old = []
        except Exception:
            old = []
    codes = sorted(({norm_code(r.get("code")) for r in records} |
                    {norm_code(h.get("종목코드")) for h in old if isinstance(h, dict)}) - {""})
    prices = latest_closes(tuple(codes))
    if not records:
        st.info("아직 기록이 없습니다. 다음 평일 저녁 알림부터 쌓입니다.")
    else:
        df = pd.DataFrame(records)
        stats(df.loc[df["status"] == "종료", "ret"] if "ret" in df else pd.Series(dtype=float))
        rows = []
        for r in records:
            code = norm_code(r.get("code"))
            cur, pdate = prices.get(code, (None, ""))
            rec_price = r.get("close")
            chg = change_pct(rec_price, cur)
            rows.append({
                "추천일": r.get("date", ""), "종목": r.get("name", ""), "코드": code,
                "추천가": fmt_won(rec_price), "현재가": fmt_won(cur), "수익률(%)": fmt_pct(chg),
                "상태": r.get("status", ""), "Signal": fmt_signal(r.get("signal")),
                "매수가": fmt_won(r.get("entry")), "매도가": fmt_won(r.get("exit")),
                "사유": r.get("reason", "") or "", "종료 수익률(%)": fmt_pct(r.get("ret")),
                "같은 기간 코스피(%)": fmt_pct(r.get("kospi")), "chg": chg, "price_date": pdate,
            })
        s = perf_summary(rows)
        if s["n"]:
            show_perf_summary(s)
        st.caption("현재가는 최근 종가이고, 수익률(%) = (현재가 − 추천가) ÷ 추천가 × 100(거래 비용 미반영)입니다. "
                   "종료 수익률(%)은 다음 거래일 시가 매수·거래 비용 0.35%를 뺀 결과입니다. "
                   "Signal은 검색 조건 4개 중 맞은 개수(4/4가 조건 전체 충족)이고, 이 기능 이전 기록은 '-'입니다.")
        table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("chg", "price_date")} for r in rows])
        st.dataframe(table.iloc[::-1], use_container_width=True, hide_index=True)
    if old:
        with st.expander("예전 방식으로 저장된 추천 기록"):
            old_rows = []
            for h in old:
                if not isinstance(h, dict):
                    continue
                code = norm_code(h.get("종목코드"))
                cur, pdate = prices.get(code, (None, ""))
                rec_price = h.get("추천당시가")
                chg = change_pct(rec_price, cur)
                row = {}
                for k, v in h.items():
                    row[k] = v
                    if k == "추천당시가":
                        row["현재가"], row["수익률(%)"] = fmt_won(cur), fmt_pct(chg)
                if "추천당시가" not in h:
                    row["현재가"], row["수익률(%)"] = fmt_won(cur), fmt_pct(chg)
                row["chg"], row["price_date"] = chg, pdate
                old_rows.append(row)
            s = perf_summary(old_rows)
            if s["n"]:
                show_perf_summary(s)
            st.caption("현재가는 최근 종가이고, 수익률(%) = (현재가 − 추천당시가) ÷ 추천당시가 × 100(거래 비용 미반영)입니다.")
            table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("chg", "price_date")} for r in old_rows])
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button("내려받기", json.dumps(old, ensure_ascii=False, indent=2), file_name="swing_history.json")

def tab_chat():
    data = load_chat_signals()
    if not data:
        st.info("단톡방 요약을 아직 불러오지 못했습니다. 잠시 뒤 다시 열어 주세요.")
        return
    st.caption(f"업데이트 {_chat_time(data.get('updated_at', ''))} · {data.get('disclaimer', CHAT_DISCLAIMER)}")
    st.subheader("방별 최근 하루 메시지")
    for rm in data.get("rooms") or []:
        st.markdown(f"**{rm.get('name', '')}** · {rm.get('messages_24h', 0)}건  \n{rm.get('topic_1line', '')}")
    st.divider()
    st.subheader("종목별 언급")
    stocks = data.get("stocks") or []
    if not stocks:
        st.info("최근 하루 동안 종목 언급이 없었습니다.")
    for s in stocks:
        rooms = ", ".join(s.get("rooms") or [])
        tone = CHAT_TONE.get(s.get("tone"), s.get("tone") or "")
        st.markdown(f"**{s.get('name', '')}** ({s.get('code', '')}) · {s.get('mentions', 0)}회 · {tone}  \n"
                    f"{s.get('summary_1line', '')}  \n방: {rooms}")
    st.divider()
    st.subheader("해외·크립토·매크로 키워드")
    keys = data.get("keywords") or []
    if keys:
        rows = [{"구분": CHAT_CATEGORY.get(k.get("category"), k.get("category") or ""),
                 "키워드": k.get("keyword", ""),
                 "언급": k.get("mentions", 0),
                 "요약": k.get("summary_1line", "")} for k in keys]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("최근 하루 동안 해외·크립토·매크로 키워드가 없었습니다.")

st.title("📈 1~2주 단기 스윙 검색기")
st.caption("승률은 비슷했던 과거 사례의 비율이며 앞으로의 확률이 아닙니다. '관망'은 사도 유리하다는 증거가 없다는 뜻입니다.")
stocks = get_stocks()
sel = st.selectbox("종목 선택", stocks["Display"].tolist(), index=None, placeholder="예: 삼성전자, SK하이닉스...")
stock = stocks[stocks["Display"] == sel].iloc[0] if sel else None
t1, t2, t3, t4, t5, t6 = st.tabs(["🔍 종목 확인", "📊 백테스트", "🏆 오늘의 검색", "📒 실제 성적", "💬 단톡방", "🕰️ 기존 스윙 검색"])
with t1:
    tab_check(stock)
with t2:
    tab_backtest(stock)
with t3:
    tab_scan()
with t4:
    tab_records()
with t5:
    tab_chat()
with t6:
    legacy_scanner.render_tab()
