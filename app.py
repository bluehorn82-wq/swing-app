import streamlit as st
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import numpy as np
import urllib.request, urllib.parse, json, os, time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from google import genai
from bs4 import BeautifulSoup

st.set_page_config(page_title="단기 스윙 AI & 백테스트", page_icon="📈", layout="centered")
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
HISTORY_FILE = "recommended_history.json"

WEIGHT_PRESETS = {
    "균형형(10/10/10/10/10)": {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10},
    "추세돌파형(이평·일목강화)": {'ma': 15, 'ichi': 15, 'rsi': 5, 'macd': 10, 'bb': 5},
    "모멘텀형(RSI·MACD강화)": {'ma': 5, 'ichi': 5, 'rsi': 15, 'macd': 15, 'bb': 10},
    "눌림목반등형(볼밴·RSI강화)": {'ma': 10, 'ichi': 5, 'rsi': 15, 'macd': 5, 'bb': 15},
}

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(records):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

@st.cache_data(ttl=86400)
def get_krx_stocks():
    df = fdr.StockListing('KRX')
    df['Display'] = df['Name'] + " (" + df['Code'] + ")"
    return df[['Name', 'Code', 'Display']]

@st.cache_data(ttl=3600)
def get_chart_data(ticker: str, days: int = 800):
    start = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    df = fdr.DataReader(ticker, start).copy()
    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))
    df['MACD_Hist'] = (df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean())
    df['MACD_Hist'] -= df['MACD_Hist'].ewm(span=9, adjust=False).mean()
    std20 = df['Close'].rolling(20).std()
    df['BB_Upper'], df['BB_Lower'] = df['MA20'] + std20 * 2, df['MA20'] - std20 * 2
    df['Tenkan'] = (df['High'].rolling(9).max() + df['Low'].rolling(9).min()) / 2
    df['Kijun'] = (df['High'].rolling(26).max() + df['Low'].rolling(26).min()) / 2
    df['SpanA'] = ((df['Tenkan'] + df['Kijun']) / 2).shift(26)
    df['SpanB'] = ((df['High'].rolling(52).max() + df['Low'].rolling(52).min()) / 2).shift(26)
    return df

def calc_scores(df: pd.DataFrame, w: dict):
    out = df.copy()
    s_ma = np.where((out['Close'] > out['MA20']) & (out['MA5'] > out['MA20']), w['ma'], np.where(out['Close'] > out['MA20'], w['ma']*0.5, 0))
    cloud = np.maximum(out['SpanA'], out['SpanB'])
    s_ichi = np.where((out['Close'] > cloud) & (out['Tenkan'] > out['Kijun']), w['ichi'], np.where(out['Close'] > cloud, w['ichi']*0.6, 0))
    s_rsi = np.where((out['RSI'] >= 45) & (out['RSI'] <= 65), w['rsi'], np.where((out['RSI'] < 35) & (out['RSI'] > out['RSI'].shift(1)), w['rsi']*0.8, 0))
    s_macd = np.where((out['MACD_Hist'] > 0) & (out['MACD_Hist'] > out['MACD_Hist'].shift(1)), w['macd'], np.where(out['MACD_Hist'] > out['MACD_Hist'].shift(1), w['macd']*0.6, 0))
    s_bb = np.where((out['Close'] > out['MA20']) & (out['Close'] < out['BB_Upper']), w['bb'], np.where(out['Close'] <= out['BB_Lower'], w['bb']*0.6, 0))
    out['Score'] = np.round(s_ma + s_ichi + s_rsi + s_macd + s_bb, 1)
    return out
@st.cache_data(ttl=1800)
def analyze_macro():
    data = yf.download(['^IXIC', '^TNX', 'KRW=X'], period='5d', progress=False)['Close']
    score, reasons = 10, []
    nq = (data['^IXIC'].iloc[-1] / data['^IXIC'].iloc[-2] - 1) * 100
    if nq > 0.5: score += 5; reasons.append(f"나스닥 강세(+{nq:.2f}%)")
    elif nq < -1.0: score -= 5; reasons.append(f"나스닥 약세({nq:.2f}%)")
    tnx = data['^TNX'].iloc[-1] - data['^TNX'].iloc[-2]
    if tnx < -0.03: score += 3; reasons.append("미 국채금리 하락")
    elif tnx > 0.05: score -= 3; reasons.append("미 국채금리 급등")
    krw = (data['KRW=X'].iloc[-1] / data['KRW=X'].iloc[-2] - 1) * 100
    if krw < -0.3: score += 2; reasons.append("원화 강세")
    elif krw > 0.5: score -= 2; reasons.append("환율 급등")
    return max(0, min(20, score)), reasons

def analyze_news(stock_name: str):
    titles, links = [], []
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    try:
        q = urllib.parse.quote(f"{stock_name} 주가")
        host = "".join([chr(110), chr(101), chr(119), chr(115), chr(46), chr(103), chr(111), chr(111), chr(103), chr(108), chr(101), chr(46), chr(99), chr(111), chr(109)])
        url = f"https://{host}/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
        req = urllib.request.Request(url, headers=headers)
        items = ET.fromstring(urllib.request.urlopen(req, timeout=7).read()).findall('./channel/item')
        for it in items[:6]:
            t, l = it.find('title').text or "", it.find('link').text or ""
            if t and l: titles.append(f"- {t}"); links.append((t, l))
    except Exception:
        pass
    if not links:
        try:
            q = urllib.parse.quote(f"{stock_name} 주가")
            daum_host = "".join([chr(115), chr(101), chr(97), chr(114), chr(99), chr(104), chr(46), chr(100), chr(97), chr(117), chr(109), chr(46), chr(110), chr(101), chr(116)])
            d_url = f"https://{daum_host}/search?w=news&q={q}&sort=recency"
            req = urllib.request.Request(d_url, headers=headers)
            soup = BeautifulSoup(urllib.request.urlopen(req, timeout=7).read(), 'html.parser')
            for a in soup.select('a.tit_main, a.f_link_b')[:6]:
                t, l = a.get_text(strip=True), a.get('href', '')
                if t and l.startswith('http'): titles.append(f"- {t}"); links.append((t, l))
        except Exception as e:
            return 15, f"뉴스 수집 오류: {e}", []
    if not links: return 15, "최신 관련 뉴스 없음", []
    if not GEMINI_API_KEY: return 15, "Gemini API 키 미설정", links[:4]
    try:
        prompt = f"한국 주식 1~2주 단기 스윙 애널리스트로서 '{stock_name}' 뉴스 호재 강도를 0~30점(15점 중립)으로 평가하고 JSON으로만 답하세요: {{\"score\": 정수, \"summary\": \"1줄요약\"}}\n" + "\n".join(titles)
        res = genai.Client(api_key=GEMINI_API_KEY).models.generate_content(model='gemini-2.5-flash', contents=prompt)
        data = json.loads(res.text.strip().replace('```json', '').replace('```', ''))
        return int(data['score']), data['summary'], links[:4]
    except Exception as e:
        return 15, f"AI 분석 오류: {e}", links[:4]

def run_backtest(df: pd.DataFrame, entry_score: float, hold_days: int, tp: float, sl: float):
    df = df.dropna(subset=['SpanB', 'Score']).reset_index()
    trades, i, n = [], 0, len(df)
    while i < n - 1:
        if df.loc[i, 'Score'] >= entry_score:
            ep = df.loc[i, 'Close']
            edate = df.loc[i, 'Date'].strftime('%Y-%m-%d')
            ex_idx, ex_p, reason = min(i + hold_days, n - 1), None, "기간만료"
            for j in range(i + 1, ex_idx + 1):
                if df.loc[j, 'Low'] <= ep * (1 - sl / 100):
                    ex_idx, ex_p, reason = j, ep * (1 - sl / 100), f"손절(-{sl}%)"
                    break
                if df.loc[j, 'High'] >= ep * (1 + tp / 100):
                    ex_idx, ex_p, reason = j, ep * (1 + tp / 100), f"익절(+{tp}%)"
                    break
            if ex_p is None: ex_p = df.loc[ex_idx, 'Close']
            ret = round(((ex_p / ep) - 1) * 100 - 0.2, 2)
            trades.append({"매수일": edate, "매수가": int(ep), "매도일": df.loc[ex_idx, 'Date'].strftime('%Y-%m-%d'), "매도가": int(ex_p), "사유": reason, "수익률(%)": ret})
            i = ex_idx + 1
        else:
            i += 1
    return pd.DataFrame(trades)
def run_auto_optimizer(df_raw: pd.DataFrame):
    results = []
    for p_name, w in WEIGHT_PRESETS.items():
        df_scored = calc_scores(df_raw, w)
        for entry_s in range(30, 46, 5):
            for hold_d in range(5, 16, 5):
                for tp_p, sl_p in [(6.0, 3.0), (8.0, 4.0), (10.0, 5.0)]:
                    t_df = run_backtest(df_scored, entry_s, hold_d, tp_p, sl_p)
                    if len(t_df) >= 8:
                        win_rate = (len(t_df[t_df['수익률(%)'] > 0]) / len(t_df)) * 100
                        cum_ret = ((1 + t_df['수익률(%)'] / 100).prod() - 1) * 100
                        avg_ret = t_df['수익률(%)'].mean()
                        results.append({
                            "전략유형": p_name, "진입점수": entry_s, "보유일": hold_d,
                            "익절(%)": tp_p, "손절(%)": sl_p, "매매횟수": len(t_df),
                            "승률(%)": round(win_rate, 1), "평균수익(%)": round(avg_ret, 2), "2년누적(%)": round(cum_ret, 1)
                        })
    if not results: return pd.DataFrame()
    return pd.DataFrame(results).sort_values(by=["승률(%)", "2년누적(%)"], ascending=False).head(5).reset_index(drop=True)

def render_realtime_tab(stocks_df, sel):
    if st.button("🚀 매수/매도 타이밍 분석 실행", type="primary", use_container_width=True):
        if not sel:
            st.warning("먼저 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 분석 중..."):
            df = calc_scores(get_chart_data(row['Code'], 300), st.session_state['w'])
            curr = df.iloc[-1]
            max_w = sum(st.session_state['w'].values())
            norm_c = round((curr['Score'] / max_w) * 50, 1) if max_w > 0 else 0
            m_score, m_reasons = analyze_macro()
            n_score, n_sum, links = analyze_news(row['Name'])
            total = round(norm_c + m_score + n_score, 1)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("현재가", f"{curr['Close']:,.0f}원")
        c2.metric("최종 매수 확률", f"{total}%")
        if total >= 75: st.success("🟢 **강력 매수 타이밍**")
        elif total >= 60: st.info("🟡 **분할 매수 고려**")
        elif total >= 40: st.warning("⚪ **관망**")
        else: st.error("🔴 **매도 / 진입 금지**")

        st.write(f"**1. 차트 점수:** {norm_c}/50점 (원점수 {curr['Score']}/{max_w}점 · 권장진입 {st.session_state['entry_s']}점 이상)")
        st.write(f"**2. 미국장/채권/환율:** {m_score}/20점 ({', '.join(m_reasons) if m_reasons else '보합'})")
        st.write(f"**3. 뉴스 AI 모멘텀:** {n_score}/30점 ({n_sum})")
        st.line_chart(df[['Close', 'MA5', 'MA20']].tail(60))
        st.subheader("🔗 최신 관련 뉴스")
        for t, l in links:
            st.write(f"• {t}")
            st.caption(l)

def render_backtest_tab(stocks_df, sel):
    c1, c2 = st.columns(2)
    w_ma = c1.slider("이동평균선 배점", 0, 20, st.session_state['w']['ma'])
    w_ichi = c2.slider("일목균형표 배점", 0, 20, st.session_state['w']['ichi'])
    w_rsi = c1.slider("RSI 배점", 0, 20, st.session_state['w']['rsi'])
    w_macd = c2.slider("MACD 배점", 0, 20, st.session_state['w']['macd'])
    w_bb = c1.slider("볼린저밴드 배점", 0, 20, st.session_state['w']['bb'])
    st.session_state['w'] = {'ma': w_ma, 'ichi': w_ichi, 'rsi': w_rsi, 'macd': w_macd, 'bb': w_bb}
    max_w = sum(st.session_state['w'].values())

    m1, m2 = st.columns(2)
    entry_s = m1.slider("매수 진입 기준(점 이상)", 10, max(10, max_w), min(st.session_state['entry_s'], max_w))
    hold_d = m2.slider("보유 기간(거래일)", 3, 20, st.session_state['hold_d'])
    tp_p = m1.slider("익절 목표(%)", 2.0, 25.0, st.session_state['tp_p'], 0.5)
    sl_p = m2.slider("손절 제한(%)", 1.0, 15.0, st.session_state['sl_p'], 0.5)
    st.session_state.update({'entry_s': entry_s, 'hold_d': hold_d, 'tp_p': tp_p, 'sl_p': sl_p})

    col_btn1, col_btn2 = st.columns(2)
    run_manual = col_btn1.button("🧪 현재 설정 백테스트", type="primary", use_container_width=True)
    run_auto = col_btn2.button("🤖 AI 최적 세팅 찾기", use_container_width=True)

    if run_manual:
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 과거 2년 시뮬레이션 중..."):
            df_bt = calc_scores(get_chart_data(row['Code'], 800), st.session_state['w'])
            t_df = run_backtest(df_bt, entry_s, hold_d, tp_p, sl_p)
        st.divider()
        if t_df.empty:
            st.warning("조건을 만족한 매수 신호가 없습니다.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("매매 횟수", f"{len(t_df)}회")
            k2.metric("승률", f"{(len(t_df[t_df['수익률(%)'] > 0]) / len(t_df)) * 100:.1f}%")
            k3.metric("평균 수익", f"{t_df['수익률(%)'].mean():+.2f}%")
            k4.metric("2년 누적", f"{((1 + t_df['수익률(%)'] / 100).prod() - 1) * 100:+.1f}%")
            t_df['누적자산'] = 100 * (1 + t_df['수익률(%)'] / 100).cumprod()
            st.line_chart(t_df.set_index('매도일')['누적자산'])
            st.dataframe(t_df.drop(columns=['누적자산']), use_container_width=True)

    if run_auto:
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 108가지 전략 조합 탐색 중..."):
            st.session_state['top5_df'] = run_auto_optimizer(get_chart_data(row['Code'], 800))
            st.session_state['opt_stock'] = row['Name']

    if 'top5_df' in st.session_state and not st.session_state['top5_df'].empty:
        top5 = st.session_state['top5_df']
        st.divider()
        st.subheader(f"🏆 '{st.session_state.get('opt_stock', '')}' 최적 세팅 TOP 5")
        st.dataframe(top5, use_container_width=True)
        options = [f"{i+1}위: {r['전략유형']} | 진입 {r['진입점수']}점 | {r['보유일']}일 | +{r['익절(%)']}%/-{r['손절(%)']}%" for i, r in top5.iterrows()]
        picked = st.selectbox("적용할 세팅 순위 선택:", options)
        if st.button("⚡ 선택한 최적 세팅 즉시 적용", type="primary", use_container_width=True):
            best = top5.iloc[options.index(picked)]
            st.session_state['w'] = WEIGHT_PRESETS[best['전략유형']].copy()
            st.session_state['entry_s'] = int(best['진입점수'])
            st.session_state['hold_d'] = int(best['보유일'])
            st.session_state['tp_p'] = float(best['익절(%)'])
            st.session_state['sl_p'] = float(best['손절(%)'])
            st.rerun()
def render_scanner_tab():
    st.subheader("🏆 거래대금 상위 50 전수조사 + 뉴스·미국장 통합 스캐너")
    c1, c2 = st.columns(2)
    scan_count = c1.slider("스캔할 거래대금 상위 종목 수", 20, 50, 50, step=10)
    min_win_rate = c2.slider("최소 과거 승률 커트라인 (%)", 50, 85, 60, step=5)

    if st.button("🔥 거래대금 상위 50 전수 스캔 & TOP 5 추천", type="primary", use_container_width=True):
        with st.spinner("거래대금 상위 종목 및 미국장 데이터 조회 중..."):
            krx_full = fdr.StockListing('KRX')
            krx_full = krx_full[~krx_full['Name'].str.endswith(('우', '우B', '스팩'))]
            if 'Amount' in krx_full.columns:
                top_targets = krx_full.sort_values(by='Amount', ascending=False).head(scan_count)
            else:
                krx_full['CalcAmount'] = krx_full['Close'] * krx_full['Volume']
                top_targets = krx_full.sort_values(by='CalcAmount', ascending=False).head(scan_count)
            m_score, _ = analyze_macro()

        chart_candidates = []
        bar = st.progress(0)
        msg = st.empty()

        for idx, (_, row) in enumerate(top_targets.iterrows()):
            name, code = row['Name'], row['Code']
            msg.text(f"[1단계: 차트 108종 전수검증 {idx+1}/{scan_count}] '{name}' 분석 중...")
            bar.progress((idx + 1) / scan_count)
            try:
                raw_df = get_chart_data(code, 800)
                if len(raw_df) < 120: continue
                best = None
                for p_name, w in WEIGHT_PRESETS.items():
                    df_s = calc_scores(raw_df, w)
                    curr_s = df_s.iloc[-1]['Score']
                    for entry_s in range(30, 46, 5):
                        if curr_s < entry_s: continue
                        for hold_d in range(5, 16, 5):
                            for tp_p, sl_p in [(6.0, 3.0), (8.0, 4.0), (10.0, 5.0)]:
                                t_df = run_backtest(df_s, entry_s, hold_d, tp_p, sl_p)
                                if len(t_df) >= 8:
                                    wr = (len(t_df[t_df['수익률(%)'] > 0]) / len(t_df)) * 100
                                    cr = ((1 + t_df['수익률(%)'] / 100).prod() - 1) * 100
                                    if wr >= min_win_rate and (best is None or (wr, cr) > (best['과거승률(%)'], best['2년누적(%)'])):
                                        best = {
                                            "name": name, "code": code, "price": int(df_s.iloc[-1]['Close']),
                                            "전략": p_name, "최적보유일": f"{hold_d}일", "익절손절": f"+{tp_p}%/-{sl_p}%",
                                            "차트점수": curr_s, "과거승률(%)": round(wr, 1), "2년누적(%)": round(cr, 1)
                                        }
                if best: chart_candidates.append(best)
            except Exception:
                continue

        chart_candidates = sorted(chart_candidates, key=lambda x: (x['과거승률(%)'], x['2년누적(%)']), reverse=True)[:10]
        final_list = []
        for idx, c in enumerate(chart_candidates):
            msg.text(f"[2단계: AI 뉴스 분석 {idx+1}/{len(chart_candidates)}] '{c['name']}' 뉴스 스캔 중...")
            n_score, n_sum, _ = analyze_news(c['name'])
            total_prob = round(c['차트점수'] + m_score + n_score, 1)
            final_list.append({
                "종목명": f"{c['name']} ({c['code']})", "현재가": f"{c['price']:,}원",
                "최종매수확률(%)": total_prob, "과거승률(%)": c['과거승률(%)'],
                "최적보유일": c['최적보유일'], "익절/손절": c['익절손절'],
                "최적전략": c['전략'], "AI뉴스요약": n_sum,
                "_raw_name": c['name'], "_raw_code": c['code'], "_raw_price": c['price'], "_hold": c['최적보유일']
            })
            time.sleep(1.5)

        msg.empty(); bar.empty(); st.divider()
        if not final_list:
            st.warning("오늘 조건을 돌파한 종목이 없습니다. 승률 커트라인을 낮춰보세요.")
        else:
            res_df = pd.DataFrame(final_list).sort_values(by=["과거승률(%)", "최종매수확률(%)"], ascending=False).head(5).reset_index(drop=True)
            res_df.index = res_df.index + 1
            st.success(f"🎯 거래대금 상위 {scan_count}개 전수조사 + 뉴스·미국장 통합 TOP {len(res_df)}")
            st.dataframe(res_df.drop(columns=["_raw_name", "_raw_code", "_raw_price", "_hold"]), use_container_width=True)

            today_str = datetime.now().strftime('%Y-%m-%d')
            hist = load_history()
            for _, r in res_df.iterrows():
                if not any(h['추천일'] == today_str and h['종목코드'] == r['_raw_code'] for h in hist):
                    hist.insert(0, {
                        "추천일": today_str, "종목명": r['_raw_name'], "종목코드": r['_raw_code'],
                        "추천당시가": r['_raw_price'], "최적보유일": r['_hold'], "과거승률": r['과거승률(%)'],
                        "최종확률": r['최종매수확률(%)'], "추천전략": r['최적전략']
                    })
            save_history(hist)
            st.info("✅ 추천된 TOP 5 종목이 4번째 탭 **[📌 추천 기록 & 수익률]**에 자동 저장되었습니다.")

def render_history_tab():
    st.subheader("📌 역대 스캐너 추천 종목 & 현재 수익률 추적")
    hist = load_history()
    if not hist:
        st.info("아직 저장된 추천 기록이 없습니다. 3번 탭에서 스캐너를 먼저 실행해 주세요!")
        return

    if st.button("🔄 현재가 기준 수익률 새로고침", type="primary", use_container_width=True):
        st.cache_data.clear()

    rows = []
    for h in hist:
        try:
            df_now = fdr.DataReader(h['종목코드'], (datetime.now() - timedelta(days=10)).strftime('%Y-%m-%d'))
            curr_p = int(df_now.iloc[-1]['Close'])
            ret_pct = round(((curr_p / h['추천당시가']) - 1) * 100 - 0.2, 2)
            days_passed = (datetime.now().date() - datetime.strptime(h['추천일'], '%Y-%m-%d').date()).days
            rows.append({
                "추천일": h['추천일'], "경과일": f"{days_passed}일차",
                "종목명": f"{h['종목명']} ({h['종목코드']})",
                "추천당시가": f"{h['추천당시가']:,}원", "현재가": f"{curr_p:,}원",
                "현재수익률(%)": ret_pct, "권장보유일": h['최적보유일'],
                "당시승률(%)": h['과거승률'], "추천전략": h['추천전략']
            })
        except Exception:
            continue

    if rows:
        df_hist = pd.DataFrame(rows)
        c1, c2, c3 = st.columns(3)
        c1.metric("누적 추천 종목 수", f"{len(df_hist)}개")
        c2.metric("현재 플러스 비율", f"{(len(df_hist[df_hist['현재수익률(%)'] > 0]) / len(df_hist)) * 100:.1f}%")
        c3.metric("추천종목 평균 수익률", f"{df_hist['현재수익률(%)'].mean():+.2f}%")
        st.dataframe(df_hist, use_container_width=True)

    with st.expander("💾 기록 백업 / 복원 / 초기화"):
        st.download_button("📥 추천 기록 JSON 백업 다운로드", data=json.dumps(hist, ensure_ascii=False, indent=2), file_name="swing_history.json")
        uploaded = st.file_uploader("📤 백업 파일 복원하기", type=["json"])
        if uploaded:
            save_history(json.load(uploaded))
            st.success("복원 완료! 새로고침해 주세요.")
        if st.button("🗑️ 기록 전체 삭제"):
            save_history([])
            st.rerun()

st.title("📈 1~2주 단기 스윙 AI & 전수 스캐너")
stocks_df = get_krx_stocks()
sel = st.selectbox("종목명 검색/선택:", options=stocks_df['Display'].tolist(), index=None, placeholder="예: 삼성전자, SK하이닉스...")

if 'w' not in st.session_state:
    st.session_state['w'] = {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10}
if 'entry_s' not in st.session_state:
    st.session_state.update({'entry_s': 36, 'hold_d': 10, 'tp_p': 8.0, 'sl_p': 4.0})

tab1, tab2, tab3, tab4 = st.tabs(["🔍 실시간 분석", "📊 백테스트 & 수정", "🏆 거래대금 50 스캐너", "📌 추천 기록 & 수익률"])
with tab1:
    w = st.session_state['w']
    st.caption(f"적용 배점: 이평({w['ma']}) · 일목({w['ichi']}) · RSI({w['rsi']}) · MACD({w['macd']}) · 볼밴({w['bb']}) | 기준: {st.session_state['entry_s']}점 이상 / 목표 +{st.session_state['tp_p']}% / 손절 -{st.session_state['sl_p']}%")
    render_realtime_tab(stocks_df, sel)
with tab2:
    render_backtest_tab(stocks_df, sel)
with tab3:
    render_scanner_tab()
with tab4:
    render_history_tab()
st.divider()
st.caption("© 2026 Made by Min · AI & Quant Swing Analyzer")
