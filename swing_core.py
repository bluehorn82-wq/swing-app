"""스윙 검색기의 공통 규칙. 텔레그램 알림, 앱, 추천 기록이 모두 이 파일을 사용한다.

규칙은 2021-06 ~ 2024-06 실제 주가에서 고르고, 고를 때 쓰지 않은 2024-07 ~ 2026-12로 채점했다.
신호는 장 마감 후에 나오므로 매수는 항상 '다음 거래일 시가'로 계산한다."""
import concurrent.futures as cf
import json, os, time
from datetime import datetime, timedelta
import FinanceDataReader as fdr
import pandas as pd

HOLD, TP, SL, COST = 15, 20.0, 7.0, 0.35      # 보유 거래일, 익절%, 손절%, 왕복 비용%
UNIVERSE, LIQUID, TOP = 500, 100, 5           # 시총 상위 500 중 20일 평균 거래대금 상위 100, 하루 최대 5개
VERIFIED = {"기간": "2024.7~2026.12", "건수": 1223, "승률": 37.0, "평균": 0.60, "초과": 0.15}
RECORDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history", "records.json")
RULE_TEXT = "주가 > 20일선 > 60일선, 52주 고가의 95% 이상, 거래량이 20일 평균의 150% 이상"

def load_prices(code, days=600):
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    for attempt in range(3):
        try:
            df = fdr.DataReader(code, start)[["Open", "High", "Low", "Close", "Volume"]].astype(float)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    halted = (df["Open"] <= 0) | (df["Volume"] <= 0)   # 거래정지일
    for c in ("Open", "High", "Low"):
        df.loc[halted, c] = df.loc[halted, "Close"]
    df["Halted"] = halted
    return df

def add_signals(df):
    c = df["Close"]
    df["MA20"], df["MA60"] = c.rolling(20).mean(), c.rolling(60).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean() * 100
    df["Near_High"] = c / df["High"].rolling(250, min_periods=200).max() * 100
    df["Amt20"] = (c * df["Volume"]).rolling(20).mean()
    df["Signal"] = (c > df["MA20"]) & (df["MA20"] > df["MA60"]) & (df["Near_High"] >= 95) & (df["Vol_Ratio"] >= 150)
    return df

def simulate(df, i, hold=HOLD, tp=TP, sl=SL):
    """i번째 날 신호 → 다음 거래일 시가 매수. 같은 날 익절/손절이 겹치면 손절로 본다."""
    n = len(df)
    if i + 1 >= n:
        return {"status": "대기"}
    o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    if df["Halted"].iloc[i + 1]:
        return {"status": "매수불가"}
    ep = o[i + 1]
    stop, goal = ep * (1 - sl / 100), ep * (1 + tp / 100)
    out = {"entry_date": f"{df.index[i + 1]:%Y-%m-%d}", "entry": round(ep)}
    def close_at(j, price, reason):
        return {**out, "status": "종료", "exit_date": f"{df.index[j]:%Y-%m-%d}", "exit": round(price),
                "ret": round((price / ep - 1) * 100 - COST, 2), "reason": reason}
    for j in range(i + 1, min(i + hold, n - 1) + 1):
        if j > i + 1 and o[j] <= stop:
            return close_at(j, o[j], "손절")
        if j > i + 1 and o[j] >= goal:
            return close_at(j, o[j], "익절")
        if l[j] <= stop:
            return close_at(j, stop, "손절")
        if h[j] >= goal:
            return close_at(j, goal, "익절")
    if i + hold < n:
        return close_at(i + hold, c[i + hold], "기간만료")
    return {**out, "status": "보유", "ret": round((c[-1] / ep - 1) * 100 - COST, 2)}

def backtest(df, hold=HOLD, tp=TP, sl=SL):
    """한 종목의 과거 매매 목록 (끝난 매매만, 보유 중 신호는 건너뜀)"""
    trades, i = [], 0
    signal = df["Signal"].to_numpy()
    while i < len(df) - 1:
        if signal[i]:
            t = simulate(df, i, hold, tp, sl)
            if t["status"] == "종료":
                trades.append(t)
                i = df.index.get_loc(pd.Timestamp(t["exit_date"])) + 1
                continue
            if t["status"] == "보유":
                break
        i += 1
    return pd.DataFrame(trades)

def scan(progress=None):
    """오늘 조건에 맞는 종목. (기준일, 목록)을 돌려준다."""
    k = fdr.StockListing("KRX")
    k = k[~k["Name"].str.contains(r"스팩|우$|우B$|우C$", regex=True) & k["Code"].str.fullmatch(r"\d{5}0")]
    k = k.sort_values("Marcap", ascending=False).head(UNIVERSE)
    names, last = dict(zip(k["Code"], k["Name"])), {}
    def one(code):
        try:
            df = add_signals(load_prices(code))
            return code, df.index[-1], df.iloc[-1]
        except Exception:
            return code, None, None
    with cf.ThreadPoolExecutor(6) as pool:
        for n, (code, day, row) in enumerate(pool.map(one, names), 1):
            if row is not None:
                last[code] = (day, row)
            if progress:
                progress(n / len(names))
    if len(last) < len(names) * 0.8:
        raise RuntimeError(f"시세를 {len(last)}/{len(names)}개만 받아 검색을 중단했습니다.")
    today = max(d for d, _ in last.values())
    rows = [(c, r) for c, (d, r) in last.items() if d == today]
    rows = sorted(rows, key=lambda x: -x[1]["Amt20"])[:LIQUID]
    hits = sorted([(c, r) for c, r in rows if r["Signal"] and not r["Halted"]], key=lambda x: -x[1]["Near_High"])[:TOP]
    return f"{today:%Y-%m-%d}", [{"date": f"{today:%Y-%m-%d}", "code": c, "name": names[c], "close": int(r["Close"]),
                                 "vol": int(r["Vol_Ratio"]), "near_high": round(float(r["Near_High"]), 1)} for c, r in hits]

def load_records():
    if not os.path.exists(RECORDS):
        return []
    with open(RECORDS, encoding="utf-8") as f:
        return json.load(f)

def save_records(records):
    os.makedirs(os.path.dirname(RECORDS), exist_ok=True)
    with open(RECORDS, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

def update_records(records):
    """끝나지 않은 추천의 결과를 새 시세로 갱신"""
    for r in records:
        if r.get("status") in ("종료", "매수불가"):
            continue
        try:
            df = load_prices(r["code"], 120)
            r.update(simulate(df, df.index.get_loc(pd.Timestamp(r["date"]))))
        except Exception as e:
            print(f"[기록 갱신 실패] {r['name']}: {e}", flush=True)
    return records

def summary(records):
    done = [r["ret"] for r in records if r.get("status") == "종료"]
    if not done:
        return None
    return {"건수": len(done), "승률": round(sum(x > 0 for x in done) / len(done) * 100, 1), "평균": round(sum(done) / len(done), 2)}
