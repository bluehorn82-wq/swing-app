import streamlit as st
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import numpy as np
import urllib.request, urllib.parse, json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from google import genai
from bs4 import BeautifulSoup

st.set_page_config(page_title="단기 스윙 AI & 백테스트", page_icon="📈", layout="centered")
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")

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
    if not links: return 15, "최신 관련 뉴스를 찾지 못했습니다.", []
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

        st.write(f"**1. 차트 점수:** {norm_c}/50점 (원점수 {curr['Score']}/{max_w})")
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
    entry_s = m1.slider("매수 진입 기준(점 이상)", 10, max(10, max_w), min(36, max_w))
    hold_d = m2.slider("보유 기간(거래일)", 3, 20, 10)
    tp_p = m1.slider("익절 목표(%)", 2.0, 25.0, 8.0, 0.5)
    sl_p = m2.slider("손절 제한(%)", 1.0, 15.0, 4.0, 0.5)

    if st.button("🧪 과거 2년 백테스트 실행", type="primary", use_container_width=True):
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 과거 2년 시뮬레이션 중..."):
            df_bt = calc_scores(get_chart_data(row['Code'], 800), st.session_state['w'])
            t_df = run_backtest(df_bt, entry_s, hold_d, tp_p, sl_p)
        st.divider()
        if t_df.empty:
            st.warning("조건을 만족한 매수 신호가 없습니다. 진입 기준 점수를 낮춰보세요.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("매매 횟수", f"{len(t_df)}회")
import streamlit as st
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import numpy as np
import urllib.request, urllib.parse, json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from google import genai
from bs4 import BeautifulSoup

st.set_page_config(page_title="단기 스윙 AI & 백테스트", page_icon="📈", layout="centered")
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")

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
    if not links: return 15, "최신 관련 뉴스를 찾지 못했습니다.", []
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

        st.write(f"**1. 차트 점수:** {norm_c}/50점 (원점수 {curr['Score']}/{max_w})")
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
    entry_s = m1.slider("매수 진입 기준(점 이상)", 10, max(10, max_w), min(36, max_w))
    hold_d = m2.slider("보유 기간(거래일)", 3, 20, 10)
    tp_p = m1.slider("익절 목표(%)", 2.0, 25.0, 8.0, 0.5)
    sl_p = m2.slider("손절 제한(%)", 1.0, 15.0, 4.0, 0.5)

    if st.button("🧪 과거 2년 백테스트 실행", type="primary", use_container_width=True):
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 과거 2년 시뮬레이션 중..."):
            df_bt = calc_scores(get_chart_data(row['Code'], 800), st.session_state['w'])
            t_df = run_backtest(df_bt, entry_s, hold_d, tp_p, sl_p)
        st.divider()
        if t_df.empty:
            st.warning("조건을 만족한 매수 신호가 없습니다. 진입 기준 점수를 낮춰보세요.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("매매 횟수", f"{len(t_df)}회")
import streamlit as st
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import numpy as np
import urllib.request, urllib.parse, json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from google import genai
from bs4 import BeautifulSoup

st.set_page_config(page_title="단기 스윙 AI & 백테스트", page_icon="📈", layout="centered")
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")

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
    if not links: return 15, "최신 관련 뉴스를 찾지 못했습니다.", []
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

        st.write(f"**1. 차트 점수:** {norm_c}/50점 (원점수 {curr['Score']}/{max_w})")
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
    entry_s = m1.slider("매수 진입 기준(점 이상)", 10, max(10, max_w), min(36, max_w))
    hold_d = m2.slider("보유 기간(거래일)", 3, 20, 10)
    tp_p = m1.slider("익절 목표(%)", 2.0, 25.0, 8.0, 0.5)
    sl_p = m2.slider("손절 제한(%)", 1.0, 15.0, 4.0, 0.5)

    if st.button("🧪 과거 2년 백테스트 실행", type="primary", use_container_width=True):
        if not sel:
            st.warning("먼저 맨 위에서 종목을 선택해 주세요!")
            return
        row = stocks_df[stocks_df['Display'] == sel].iloc[0]
        with st.spinner(f"'{row['Name']}' 과거 2년 시뮬레이션 중..."):
            df_bt = calc_scores(get_chart_data(row['Code'], 800), st.session_state['w'])
            t_df = run_backtest(df_bt, entry_s, hold_d, tp_p, sl_p)
        st.divider()
        if t_df.empty:
            st.warning("조건을 만족한 매수 신호가 없습니다. 진입 기준 점수를 낮춰보세요.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("매매 횟수", f"{len(t_df)}회")
            k2.metric("승률", f"{(len(t_df[t_df['수익률(%)'] > 0]) / len(t_df)) * 100:.1f}%")
            k3.metric("평균 수익", f"{t_df['수익률(%)'].mean():+.2f}%")
            k4.metric("2년 누적", f"{((1 + t_df['수익률(%)'] / 100).prod() - 1) * 100:+.1f}%")
            t_df['누적자산'] = 100 * (1 + t_df['수익률(%)'] / 100).cumprod()
            st.line_chart(t_df.set_index('매도일')['누적자산'])
            st.dataframe(t_df.drop(columns=['누적자산']), use_container_width=True)
            st.title("📈 1~2주 단기 스윙 AI & 백테스트")
            stocks_df = get_krx_stocks()
            sel = st.selectbox("종목명 검색/선택:", options=stocks_df['Display'].tolist(), index=None, placeholder="예: 삼성전자, SK하이닉스...")
         if 'w' not in st.session_state:
            st.session_state['w'] = {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10}
            tab1, tab2 = st.tabs(["🔍 실시간 스윙 분석", "📊 과거 2년 백테스트 & 수정"])
         with tab1:
              render_realtime_tab(stocks_df, sel)
         with tab2:
              render_backtest_tab(stocks_df, sel)
