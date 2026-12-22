import streamlit as st
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import requests
import json
from datetime import datetime, timedelta
from google import genai

# ==========================================
# 1. 페이지 설정 및 API 키
# ==========================================
st.set_page_config(page_title="단기 스윙 AI 분석기", page_icon="📈", layout="centered")

NAVER_CLIENT_ID = st.secrets.get("REMOVED_SECRET", "")
NAVER_CLIENT_SECRET = st.secrets.get("REMOVED_SECRET", "")
GEMINI_API_KEY = st.secrets.get("REMOVED_SECRET", "")

# ==========================================
# 2. 국내 전 종목 리스트 자동 불러오기
# ==========================================
@st.cache_data(ttl=86400)
def get_krx_stocks():
    df_krx = fdr.StockListing('KRX')
    df_krx['Display'] = df_krx['Name'] + " (" + df_krx['Code'] + ")"
    return df_krx[['Name', 'Code', 'Display']]

# ==========================================
# 3. 차트 · 거시경제 · 뉴스 AI 분석 함수
# ==========================================
def analyze_chart(ticker: str):
    start_date = (datetime.now() - timedelta(days=200)).strftime('%Y-%m-%d')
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

    curr, prev = df.iloc[-1], df.iloc[-2]
    score, reasons = 0, []

    if curr['Close'] > curr['MA20'] and curr['MA5'] > curr['MA20']:
        score += 10; reasons.append("이평선 정배열(5일>20일)")
    elif curr['Close'] > curr['MA20']:
        score += 5; reasons.append("20일선 상회")

    cloud_top = max(curr['SpanA'], curr['SpanB'])
    if curr['Close'] > cloud_top and curr['Tenkan'] > curr['Kijun']:
        score += 10; reasons.append("일목 구름대 돌파 & 호전")
    elif curr['Close'] > cloud_top:
        score += 6; reasons.append("일목 구름대 상단 위치")

    if 45 <= curr['RSI'] <= 65:
        score += 10; reasons.append(f"RSI 최적 모멘텀({curr['RSI']:.1f})")
    elif curr['RSI'] < 35 and curr['RSI'] > prev['RSI']:
        score += 8; reasons.append(f"RSI 과매도 반등({curr['RSI']:.1f})")
    elif curr['RSI'] > 75:
        score += 2; reasons.append(f"RSI 단기 과열 주의({curr['RSI']:.1f})")

    if curr['MACD_Hist'] > 0 and curr['MACD_Hist'] > prev['MACD_Hist']:
        score += 10; reasons.append("MACD 상승 추세 강화")
    elif curr['MACD_Hist'] > prev['MACD_Hist']:
        score += 6; reasons.append("MACD 오실레이터 반등")

    if curr['BB_Mid'] < curr['Close'] < curr['BB_Upper']:
        score += 10; reasons.append("볼린저밴드 상단 영역 순항")
    elif curr['Close'] <= curr['BB_Lower']:
        score += 6; reasons.append("볼린저밴드 하단 지지 테스트")

    return score, reasons, curr['Close'], df

def analyze_macro():
    data = yf.download(['^IXIC', '^TNX', 'KRW=X'], period='5d', progress=False)['Close']
    score, reasons = 10, []
    
    nasdaq_ret = (data['^IXIC'].iloc[-1] / data['^IXIC'].iloc[-2] - 1) * 100
    if nasdaq_ret > 0.5: score += 5; reasons.append(f"나스닥 강세(+{nasdaq_ret:.2f}%)")
    elif nasdaq_ret < -1.0: score -= 5; reasons.append(f"나스닥 약세({nasdaq_ret:.2f}%)")
        
    tnx_diff = data['^TNX'].iloc[-1] - data['^TNX'].iloc[-2]
    if tnx_diff < -0.03: score += 3; reasons.append(f"미 국채10년 금리 하락({data['^TNX'].iloc[-1]:.2f}%)")
    elif tnx_diff > 0.05: score -= 3; reasons.append(f"미 국채10년 금리 급등({data['^TNX'].iloc[-1]:.2f}%)")

    krw_ret = (data['KRW=X'].iloc[-1] / data['KRW=X'].iloc[-2] - 1) * 100
    if krw_ret < -0.3: score += 2; reasons.append("원화 강세(외국인 수급 우호)")
    elif krw_ret > 0.5: score -= 2; reasons.append("환율 급등 주의")

    return max(0, min(20, score)), reasons

def analyze_news_with_ai(stock_name: str):
    if not NAVER_CLIENT_ID or not NAVER_CLIENT_SECRET:
        return 15, "Secrets에 네이버 API 키가 등록되지 않았습니다.", []

    api_url = "https://" + "https://naver.com" + "/v1/search/news.json"
    params = {"query": stock_name, "display": 10, "sort": "date"}
    headers = {
        "X-Naver-Client-Id": NAVER_CLIENT_ID,
        "X-Naver-Client-Secret": NAVER_CLIENT_SECRET
    }
    
    try:
        res = requests.get(api_url, headers=headers, params=params, timeout=10).json()
        items = res.get('items', [])
    except Exception as e:
        return 15, f"뉴스 수집 오류: {e}", []
    
    if not items:
        return 15, "최신 뉴스 없음 (중립)", []

    news_list, links = [], []
    for item in items[:7]:
        title = item['title'].replace('<b>', '').replace('</b>', '').replace('&quot;', '"')
        desc = item['description'].replace('<b>', '').replace('</b>', '').replace('&quot;', '"')
        news_list.append(f"- 제목: {title} / 요약: {desc}")
        links.append((title, item['link']))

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

# ==========================================
# 4. 웹앱 UI 화면 구성
# ==========================================
st.title("📈 1~2주 단기 스윙 AI 분석기")
st.caption("차트 5대 지표(50%) + 미국장/채권/환율(20%) + 실시간 뉴스 AI(30%)")

try:
    stocks_df = get_krx_stocks()
except Exception as e:
    st.error(f"종목 리스트 로딩 실패: {e}")
    st.stop()

selected_display = st.selectbox(
    "분석할 종목명을 입력하거나 선택하세요:",
    options=stocks_df['Display'].tolist(),
    index=None,
    placeholder="예: 삼성전자, 한화에어로스페이스..."
)

if st.button("🔍 매수/매도 타이밍 분석 실행", type="primary", use_container_width=True):
    if not selected_display:
        st.warning("먼저 종목을 선택해 주세요!")
    else:
        row = stocks_df[stocks_df['Display'] == selected_display].iloc[0]
        stock_name, ticker = row['Name'], row['Code']
        
        with st.spinner(f"'{stock_name}'의 차트, 미국장, 최신 뉴스를 분석하는 중..."):
            chart_score, chart_reasons, close_price, df = analyze_chart(ticker)
            macro_score, macro_reasons = analyze_macro()
            news_score, news_summary, top_links = analyze_news_with_ai(stock_name)
            total_pct = chart_score + macro_score + news_score

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("현재가", f"{close_price:,.0f}원")
        col2.metric("최종 매수 확률", f"{total_pct}%")

        if total_pct >= 75:
            st.success("🟢 **강력 매수 타이밍** (단기 스윙 진입 적기)")
        elif total_pct >= 60:
            st.info("🟡 **분할 매수 고려** (상승 모멘텀 양호)")
        elif total_pct >= 40:
            st.warning("⚪ **관망** (방향성 탐색 구간)")
        else:
            st.error("🔴 **매도 / 진입 금지** (하락 추세 또는 악재)")

        st.subheader("📊 세부 분석 리포트")
        st.write(f"**1. 차트 기술적 점수 ({chart_score}/50점):** {', '.join(chart_reasons) if chart_reasons else '특이 신호 없음'}")
        st.write(f"**2. 미국 증시·채권·환율 ({macro_score}/20점):** {', '.join(macro_reasons) if macro_reasons else '보합세'}")
        st.write(f"**3. 뉴스 AI 모멘텀 ({news_score}/30점):** {news_summary}")

        st.subheader("📉 최근 60일 주가 및 이동평균선")
        st.line_chart(df[['Close', 'MA5', 'MA20']].tail(60))

        st.subheader("🔗 최신 관련 뉴스 (클릭 시 이동)")
        for title, link in top_links:
            st.markdown(f"- [{title}]({link})")
