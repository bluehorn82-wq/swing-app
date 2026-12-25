import os, json, time
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import FinanceDataReader as fdr
import yfinance as yf
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from google import genai

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

WEIGHT_PRESETS = {
    "균형형": {'ma': 10, 'ichi': 10, 'rsi': 10, 'macd': 10, 'bb': 10},
    "추세돌파형": {'ma': 15, 'ichi': 15, 'rsi': 5, 'macd': 10, 'bb': 5},
    "모멘텀형": {'ma': 5, 'ichi': 5, 'rsi': 15, 'macd': 15, 'bb': 10},
    "눌림목반등형": {'ma': 10, 'ichi': 5, 'rsi': 15, 'macd': 5, 'bb': 15},
}

def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("텔레그램 키 미설정")
        return
    host = "".join([chr(97), chr(112), chr(105), chr(46), chr(116), chr(101), chr(108), chr(101), chr(103), chr(114), chr(97), chr(109), chr(46), chr(111), chr(114), chr(103)])
    url = f"https://{host}/bot{TELEGRAM_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    req = urllib.request.Request(url, data=data)
    urllib.request.urlopen(req, timeout=15)

def get_market_regime(days=800):
    start = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    ks = fdr.DataReader('KS11', start)['Close']
    kq = fdr.DataReader('KQ11', start)['Close']
    return ((ks > ks.rolling(20).mean()) | (kq > kq.rolling(20).mean())).rename('Market_OK')

def get_chart_data(ticker, regime, days=800):
    start = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    df = fdr.DataReader(ticker, start).copy()
    df['MA5'] = df['Close'].rolling(5).mean()
    df['MA20'] = df['Close'].rolling(20).mean()
    df['Vol_Ratio'] = (df['Volume'] / df['Volume'].rolling(20).mean()) * 100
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
    df = df.join(regime, how='left')
    df['Market_OK'] = df['Market_OK'].fillna(True)
    return df

def calc_scores(df, w):
    out = df.copy()
    s_ma = np.where((out['Close'] > out['MA20']) & (out['MA5'] > out['MA20']), w['ma'], np.where(out['Close'] > out['MA20'], w['ma']*0.5, 0))
    cloud = np.maximum(out['SpanA'], out['SpanB'])
    s_ichi = np.where((out['Close'] > cloud) & (out['Tenkan'] > out['Kijun']), w['ichi'], np.where(out['Close'] > cloud, w['ichi']*0.6, 0))
    s_rsi = np.where((out['RSI'] >= 45) & (out['RSI'] <= 65), w['rsi'], np.where((out['RSI'] < 35) & (out['RSI'] > out['RSI'].shift(1)), w['rsi']*0.8, 0))
    s_macd = np.where((out['MACD_Hist'] > 0) & (out['MACD_Hist'] > out['MACD_Hist'].shift(1)), w['macd'], np.where(out['MACD_Hist'] > out['MACD_Hist'].shift(1), w['macd']*0.6, 0))
    s_bb = np.where((out['Close'] > out['MA20']) & (out['Close'] < out['BB_Upper']), w['bb'], np.where(out['Close'] <= out['BB_Lower'], w['bb']*0.6, 0))
    out['Score'] = np.round(s_ma + s_ichi + s_rsi + s_macd + s_bb, 1)
    return out

def run_backtest(df, entry_score, hold_days, tp, sl, min_vol=120):
    df = df.dropna(subset=['SpanB', 'Score', 'Vol_Ratio']).reset_index()
    trades, i, n = [], 0, len(df)
    while i < n - 1:
        if df.loc[i, 'Score'] >= entry_score and df.loc[i, 'Vol_Ratio'] >= min_vol and bool(df.loc[i, 'Market_OK']):
            ep = df.loc[i, 'Close']
            ex_idx, ex_p = min(i + hold_days, n - 1), None
            for j in range(i + 1, ex_idx + 1):
                if df.loc[j, 'Low'] <= ep * (1 - sl / 100):
                    ex_idx, ex_p = j, ep * (1 - sl / 100); break
                if df.loc[j, 'High'] >= ep * (1 + tp / 100):
                    ex_idx, ex_p = j, ep * (1 + tp / 100); break
            if ex_p is None: ex_p = df.loc[ex_idx, 'Close']
            trades.append(round(((ex_p / ep) - 1) * 100 - 0.2, 2))
            i = ex_idx + 1
        else:
            i += 1
    return trades

def analyze_macro():
    data = yf.download(['^IXIC', '^TNX', 'KRW=X'], period='5d', progress=False)['Close']
    score = 10
    nq = (data['^IXIC'].iloc[-1] / data['^IXIC'].iloc[-2] - 1) * 100
    if nq > 0.5: score += 5
    elif nq < -1.0: score -= 5
    tnx = data['^TNX'].iloc[-1] - data['^TNX'].iloc[-2]
    if tnx < -0.03: score += 3
    elif tnx > 0.05: score -= 3
    krw = (data['KRW=X'].iloc[-1] / data['KRW=X'].iloc[-2] - 1) * 100
    if krw < -0.3: score += 2
    elif krw > 0.5: score -= 2
    return max(0, min(20, score))

def analyze_news(stock_name):
    titles, links = [], []
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        q = urllib.parse.quote(f"{stock_name} 주가")
        host = "".join([chr(110), chr(101), chr(119), chr(115), chr(46), chr(103), chr(111), chr(111), chr(103), chr(108), chr(101), chr(46), chr(99), chr(111), chr(109)])
        url = f"https://{host}/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
        items = ET.fromstring(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=7).read()).findall('./channel/item')
        for it in items[:5]:
            t, l = it.find('title').text or "", it.find('link').text or ""
            if t and l: titles.append(f"- {t}"); links.append(l)
    except Exception:
        pass
    if not titles or not GEMINI_API_KEY:
        return 15, "특이 뉴스 없음", links[0] if links else ""
    try:
        prompt = f"한국 주식 1~2주 단기 스윙 애널리스트로서 '{stock_name}' 뉴스 호재 강도를 0~30점(15점 중립)으로 평가하고 JSON으로만 답하세요: {{\"score\": 정수, \"summary\": \"1줄요약\"}}\n" + "\n".join(titles)
        res = genai.Client(api_key=GEMINI_API_KEY).models.generate_content(model='gemini-2.5-flash', contents=prompt)
        data = json.loads(res.text.strip().replace('```json', '').replace('```', ''))
        return int(data['score']), data['summary'], links[0] if links else ""
    except Exception:
        return 15, "AI 요약 생략", links[0] if links else ""

def main():
    today = (datetime.utcnow() + timedelta(hours=9)).strftime('%Y-%m-%d')
    krx = fdr.StockListing('KRX')
    krx = krx[~krx['Name'].str.endswith(('우', '우B', '스팩'))]
    if 'Amount' in krx.columns:
        targets = krx.sort_values(by='Amount', ascending=False).head(50)
    else:
        krx['CalcAmount'] = krx['Close'] * krx['Volume']
        targets = krx.sort_values(by='CalcAmount', ascending=False).head(50)

    regime = get_market_regime(800)
    m_score = analyze_macro()
    candidates = []

    for _, row in targets.iterrows():
        name, code = row['Name'], row['Code']
        try:
            raw_df = get_chart_data(code, regime, 800)
            if len(raw_df) < 120: continue
            curr = raw_df.iloc[-1]
            if curr['Vol_Ratio'] < 120 or not bool(curr['Market_OK']): continue

            best = None
            for p_name, w in WEIGHT_PRESETS.items():
                df_s = calc_scores(raw_df, w)
                curr_s = df_s.iloc[-1]['Score']
                for entry_s in range(30, 46, 5):
                    if curr_s < entry_s: continue
                    for hold_d in range(5, 16, 5):
                        for tp_p, sl_p in [(6.0, 3.0), (8.0, 4.0), (10.0, 5.0)]:
                            rets = run_backtest(df_s, entry_s, hold_d, tp_p, sl_p, 120)
                            if len(rets) >= 6:
                                wr = (sum(1 for r in rets if r > 0) / len(rets)) * 100
                                if wr >= 60.0 and (best is None or wr > best['wr']):
                                    best = {"name": name, "code": code, "price": int(curr['Close']), "vol": int(curr['Vol_Ratio']),
                                            "전략": p_name, "hold": hold_d, "tp": tp_p, "sl": sl_p, "chart": curr_s, "wr": round(wr, 1)}
            if best: candidates.append(best)
        except Exception:
            continue

    candidates = sorted(candidates, key=lambda x: x['wr'], reverse=True)[:5]
    if not candidates:
        send_telegram(f"📊 [{today} 저녁 8시 스윙 스캐너]\n\n오늘은 거래량(120%↑)·지수 방어막·승률(60%↑) 조건을 모두 돌파한 추천 종목이 없습니다. (현금 관망)")
        return

    lines = [f"🔥 [{today} 저녁 8시 단기 스윙 TOP {len(candidates)}]"]
    lines.append(f"• 미국장/채권/환율 점수: {m_score}/20점\n")

    for idx, c in enumerate(candidates, 1):
        n_score, n_sum, link = analyze_news(c['name'])
        total_prob = round(c['chart'] + m_score + n_score, 1)
        lines.append(f"{idx}. {c['name']} ({c['code']}) — {c['price']:,}원")
        lines.append(f"   🎯 최종매수확률: {total_prob}% | 과거승률: {c['wr']}%")
        lines.append(f"   ⚙️ 최적세팅: {c['전략']} · 보유 {c['hold']}일 (+{c['tp']}% / -{c['sl']}%)")
        lines.append(f"   📊 거래량: 20일평균 대비 {c['vol']}%")
        lines.append(f"   📰 AI요약: {n_sum}")
        if link: lines.append(f"   🔗 {link}")
        lines.append("")
        time.sleep(1.5)

    send_telegram("\n".join(lines))

if __name__ == "__main__":
    main()
