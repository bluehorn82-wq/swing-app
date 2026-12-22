import streamlit as st
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import numpy as np
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
from datetime import datetime, timedelta
from google import genai

st.set_page_config(page_title="단기 스윙 AI & 백테스트", page_icon="📈", layout="centered")
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")

@st.cache_data(ttl=86400)
def get_krx_stocks():
    df_krx = fdr.StockListing('KRX')
    df_krx['Display'] = df_krx['Name'] + " (" + df_krx['Code'] + ")"
    return df_krx[['Name', 'Code', 'Display']]

@st.cache_data(ttl=3600)
def load_and_calc_indicators(ticker: str, days: int = 800):
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    df = fdr.DataReader(ticker, start_date).copy()
    
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    df['BB_Mid'] = df['MA20']
    std20 = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + (std20 * 2)
    df['BB_Lower'] = df['BB_Mid'] - (std20 * 2)
    
    high9, low9 = df['High'].rolling(9).max(), df['Low'].rolling(9).min()
    df['Tenkan'] = (high9 + low9) / 2
    high26, low26 = df['High'].rolling(26).max(), df['Low'].rolling(26).min()
    df['Kijun'] = (high26 + low26) / 2
    high52, low52 = df['High'].rolling(52).max(), df['Low'].rolling(52).min()
    df['SpanA'] = ((df['Tenkan'] + df['Kijun']) / 2).shift(26)
    df['SpanB'] = ((high52 + low52) / 2).shift(26)
    return df

def calc_daily_chart_scores(df: pd.DataFrame, weights: dict):
    w_ma, w_ichi, w_rsi, w_macd, w_bb = weights['ma'], weights['ichi'], weights['rsi'], weights['macd'], weights['bb']

    s_ma = np.where((df['Close'] > df['MA20']) & (df['MA5'] > df['MA20']), w_ma,
           np.where(df['Close'] > df['MA20'], w_ma * 0.5, 0))

    cloud_top = np.maximum(df['SpanA'], df['SpanB'])
    s_ichi = np.where((df['Close'] > cloud_top) & (df['Tenkan'] > df['Kijun']), w_ichi,
             np.where(df['Close'] > cloud_top, w_ichi * 0.6, 0))

    rsi_prev = df['RSI'].shift(1)
    s_rsi = np.where((df['RSI'] >= 45) & (df['RSI'] <= 65), w_rsi,
            np.where((df['RSI'] < 35) & (df['RSI'] > rsi_prev), w_rsi * 0.8,
            np.where(df['RSI'] > 75, w_rsi * 0.2, 0)))

    macd_prev = df['MACD_Hist'].shift(1)
    s_macd = np.where((df['MACD_Hist'] > 0) & (df['MACD_Hist'] > macd_prev), w_macd,
             np.where(df['MACD_Hist'] > macd_prev, w_macd * 0.6, 0))

    s_bb = np.where((df['Close'] > df['BB_Mid']) & (df['Close'] < df['BB_Upper']), w_bb,
           np.where(df['Close'] <= df['BB_Lower'], w_bb * 0.6, 0))

    out = df.copy()
    out['Chart_Score'] = np.round(s_ma + s_ichi + s_rsi + s_macd + s_bb, 1)
    return out

def analyze_macro():
    data = yf.download(['^IXIC', '^TNX', 'KRW=X'], period='5d', progress=False)['Close']
    score, reasons = 10, []
    
    nasdaq_ret = (data['^IXIC'].iloc[-1] / data['^IXIC'].iloc[-2] - 1) * 100
    if nasdaq_ret > 0.5:
        score += 5
        reasons.append(f"나스닥 강세(+{nasdaq_ret:.2f}%)")
    elif nasdaq_ret < -1.0:
        score -= 5
        reasons.append(f"나스닥 약세({nasdaq_ret:.2f}%)")
        
    tnx_diff = data['^TNX'].iloc[-1] - data['^TNX'].iloc[-2]
    if tnx_diff < -0.03:
        score += 3
        reasons.append(f"미 국채10년 금리 하락({data['^TNX'].iloc[-1]:.2f}%)")
    elif tnx_diff > 0.05:
        score -= 3
        reasons.append(f"미 국채10년 금리 급등({data['^TNX'].iloc[-1]:.2f}%)")

    krw_ret = (data['KRW=X'].iloc[-1] / data['KRW=X'].iloc[-2] - 1) * 100
    if krw_ret < -0.3:
        score += 2
        reasons.append("원화 강세(외국인 수급 우호)")
    elif krw_ret > 0.5:
        score -= 2
        reasons.append("환율 급등 주의")

    return max(0, min(20, score)), reasons

def analyze_news_with_ai(stock_name: str):
    try:
        query = urllib.parse.quote(f"{stock_name} 주가 OR 특징주")
        base_host = "news." + "google" + ".com"
        rss_url = f"https://{base_host}/rss/search?q={query}&hl=ko&gl=KR&ceid=KR:ko"
        
        req = urllib.request.Request(rss_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        items = root.findall('./channel/item')
    except Exception as e:
        return 15, f"뉴스 수집 오류: {e}", []

    if not items:
        return 15, "최신 뉴스 없음 (중립)", []

    news_list, links = [], []
    for item in items[:7]:
        title = item.find('title').text if item.find('title') is not None else ""
        link = item.find('link').text if item.find('link') is not None else ""
        pub_date = item.find('pubDate').text if item.find('pubDate') is not None else ""
        news_list.append(f"- 제목: {title} ({pub_date})")
        links.append((title, link))

    if not GEMINI_API_KEY:
        return 15, "Secrets에 Gemini API 키가 등록되지 않았습니다.", links[:4]

    prompt = f"""
    당신은 대한민국 주식시장 1~2주 단기 스윙 전문 퀀트 애널리스트입니다.
    다음은 '{stock_name}'에 대한 최신 뉴스 헤드라인입니다.
    향후 1~2주 주가 상승에 미칠 단기 모멘텀을 0점에서 30점 사이로 평가하세요.
    (0점: 매우 강한 악재, 15점: 재료 소멸 또는 중립, 30점: 수주/실적 서프라이즈/정책 수혜 등 강력한 단기 호재)
    [뉴스 목록]
    {chr(10).join(news_list)}
    반드시 아래 JSON 형식으로만 응답하세요:
    {{"score": 정수(0~30), "summary": "핵심 재료 1줄 요약"}}
    """
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        raw_text = response.text.strip().replace('```json', '').replace('```', '')
        result = json.loads(raw_text)
        return int(result['score']), result['summary'], links[:4]
    except Exception as e:
        return 15, f"AI 분석 오류: {e}", links[:4]

def run_backtest(df: pd.DataFrame, entry_score: float, hold_days: int, tp_pct: float, sl_pct: float):
    df = df.dropna(subset=['SpanB', 'Chart_Score']).reset_index()
    trades = []
    i = 0
    n = len(df)
    
    while i < n - 1:
        if df.loc[i, 'Chart_Score'] >= entry_score:
            entry_date = df.loc[i, 'Date']
            entry_price = df.loc[i, 'Close']
            tp_price = entry_price * (1 + tp_pct / 100)
            sl_price = entry_price * (1 - sl_pct / 100)
            
            exit_date = None
            exit_price = None
            exit_reason = "기간만료"
            exit_idx = min(i + hold_days, n - 1)
            
            for j in range(i + 1, exit_idx + 1):
                if df.loc[j, 'Low'] <= sl_price:
                    exit_date = df.loc[j, 'Date']
                    exit_price = sl_price
                    exit_reason = f"손절(-{sl_pct}%)"
                    exit_idx = j
                    break
                elif df.loc[j, 'High'] >= tp_price:
                    exit_date = df.loc[j, 'Date']
                    exit_price = tp_price
                    exit_reason = f"익절(+{tp_pct}%)"
                    exit_idx = j
                    break
            
            if exit_date is None:
                exit_date = df.loc[exit_idx, 'Date']
                exit_price = df.loc[exit_idx, 'Close']
                
            ret_pct = ((exit_price / entry_price) - 1) * 100 - 0.2
            trades.append({
                "매수일": entry_date.strftime('%Y-%m-%d'),
                "매수가": int(entry_price),
                "매도일": exit_date.strftime('%Y-%m-%d'),
                "매도가": int(exit_price),
                "사유": exit_reason,
                "수익률(%)": round(ret_pct, 2)
            })
            i = exit_idx + 1
        else:
            i += 1
            
    return pd.DataFrame(trades)

# ==========================================
# 메인 UI (탭 1: 실시간 분석 / 탭 2: 백테스트)
# ==========================================
st.title("📈 1~2주 단기 스윙 AI & 백테스트")

try:
    stocks_df = get_krx_stocks()
except Exception as e:
    st.error(f"종목 리스트 로딩 실패: {e}")
    st.stop()

selected_display = st.selectbox(
    "분석 및 검증할 종목명을 입력하거나 선택하세요:",
    options=stocks_df['Display'].tolist(),
    index=None,
    placeholder="예: 삼성전자, SK하이닉스, 한화에어로스페이스..."
)

if 'weights' not in st.session_state:
    st.session_state['weights'] = {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10}

tab1, tab2 = st.tabs(["🔍 실시간 스윙 분석", "📊 과거 2년 백테스트 & 가중치 튜닝"])

with tab1:
    w = st.session_state['weights']
    st.caption(f"적용 배점: 이평({w['ma']}) · 일목({w['ichi']}) · RSI({w['rsi']}) · MACD({w['macd']}) · 볼밴({w['bb']})")
    
    if st.button("🚀 매수/매도 타이밍 분석 실행", type="primary", use_container_width=True):
        if not selected_display:
            st.warning("먼저 위에서 종목을 선택해 주세요!")
        else:
            row = stocks_df[stocks_df['Display'] == selected_display].iloc[0]
            stock_name, ticker = row['Name'], row['Code']
            
            with st.spinner(f"'{stock_name}' 실시간 데이터 및 AI 분석 중..."):
                raw_df = load_and_calc_indicators(ticker, days=300)
                df = calc_daily_chart_scores(raw_df, st.session_state['weights'])
                
                curr = df.iloc[-1]
                chart_score = curr['Chart_Score']
                macro_score, macro_reasons = analyze_macro()
                news_score, news_summary, top_links = analyze_news_with_ai(stock_name)
                
                max_chart = sum(st.session_state['weights'].values())
                norm_chart = round((chart_score / max_chart) * 50, 1) if max_chart > 0 else 0
                total_pct = round(norm_chart + macro_score + news_score, 1)

