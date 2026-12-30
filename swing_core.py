"""스윙 검색기의 공통 규칙. 텔레그램 알림, 앱, 추천 기록이 모두 이 파일을 사용한다.

규칙은 2021-06 ~ 2024-06 실제 주가에서 고르고, 고를 때 쓰지 않은 2024-07 ~ 2026-12로 채점했다.
신호는 장 마감 후에 나오므로 매수는 항상 '다음 거래일 시가'로 계산한다."""
import concurrent.futures as cf
import json, math, os, time
from datetime import datetime, timedelta
import FinanceDataReader as fdr
import pandas as pd

HOLD, TP, SL, COST = 15, 20.0, 7.0, 0.35      # 보유 거래일, 익절%, 손절%, 왕복 비용%
UNIVERSE, LIQUID, TOP = 500, 100, 3           # 시총 상위 500 중 20일 평균 거래대금 상위 100, 하루 최대 3개
VERIFIED = {"기간": "2024.7~2026.12", "건수": 1223, "승률": 37.0, "평균": 0.60, "초과": 0.15}
RECORDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history", "records.json")
LISTING = os.path.join(os.path.dirname(RECORDS), "listing.csv")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "win_table.json"), encoding="utf-8") as _f:
    WIN = json.load(_f)
RULE_TEXT = "주가 > 20일선 > 60일선, 52주 고가의 95% 이상, 거래량이 20일 평균의 150% 이상"

def load_listing():
    """종목 목록. 거래소가 요청을 거절하면 저장해 둔 목록을 쓴다."""
    try:
        return fdr.StockListing("KRX")[["Code", "Name", "Market", "Marcap"]]
    except Exception as e:
        print(f"[종목 목록 조회 실패] {str(e)[:100]}", flush=True)
        if not os.path.exists(LISTING):
            raise RuntimeError("거래소에서 종목 목록을 받지 못했습니다. 잠시 뒤 다시 시도해 주세요.") from None
        return pd.read_csv(LISTING, dtype={"Code": str})

def save_listing(k):
    """저장본이 7일 넘게 지났을 때만 갱신"""
    stamp = LISTING + ".date"
    today = datetime.now()
    if os.path.exists(LISTING) and os.path.exists(stamp):
        with open(stamp) as f:
            if (today - datetime.strptime(f.read().strip(), "%Y-%m-%d")).days < 7:
                return
    os.makedirs(os.path.dirname(LISTING), exist_ok=True)
    k.to_csv(LISTING, index=False)
    with open(stamp, "w") as f:
        f.write(f"{today:%Y-%m-%d}")

def market_up():
    """시장별로 지수가 60일 평균 위인지"""
    out = {}
    for name, code in (("KOSPI", "KS11"), ("KOSDAQ", "KQ11")):
        c = load_prices(code, 200)["Close"]
        out[name] = bool(c.iloc[-1] > c.rolling(60).mean().iloc[-1])
    return out

def outlook(row, market, up):
    """지금과 비슷한 상태였던 과거 사례의 승률. 표에 없거나 거래가 적으면 None."""
    if not row["Amt20"] >= 1e9 or pd.isna(row["Near_High"]) or pd.isna(row["MA60"]) or pd.isna(row["Range20"]):
        return None
    trend = 2 if row["Close"] > row["MA20"] > row["MA60"] else 1 if row["Close"] > row["MA60"] else 0
    vol = 0 if row["Range20"] <= WIN["cut"][0] else 1 if row["Range20"] <= WIN["cut"][1] else 2
    pos = 2 if row["Near_High"] >= 95 and row["Vol_Ratio"] >= 150 else 1 if row["Near_High"] >= 85 else 0
    base = trend * 18 + vol * 6 + int(up["KOSDAQ" if "KOSDAQ" in str(market) else "KOSPI"]) * 3
    # 사례가 200건이 안 돼 표에 없으면 위치만 한 단계 낮춘 가장 가까운 상태를 쓴다
    key = next((str(base + x) for x in range(pos, -1, -1) if str(base + x) in WIN["plans"][0]["table"]), "")
    plans = []
    for p in WIN["plans"]:
        if key in p["table"]:
            n, win, avg, good = p["table"][key]
            plans.append({**{k: p[k] for k in ("name", "hold", "tp", "sl")}, "n": n, "win": round(win), "avg": avg, "good": bool(good),
                          "target": int(row["Close"] * (1 + p["tp"] / 100)), "stop": int(row["Close"] * (1 - p["sl"] / 100))})
    if not plans:
        return None
    return {"verdict": "분할매수 관점" if any(p["good"] for p in plans) else "관망", "plans": plans}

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
    df["Range20"] = ((df["High"] - df["Low"]) / c).rolling(20).mean()
    df["Signal"] = (c > df["MA20"]) & (df["MA20"] > df["MA60"]) & (df["Near_High"] >= 95) & (df["Vol_Ratio"] >= 150)
    return df

def signal_score(row):
    """검색 조건(Signal) 4개 중 맞은 개수 (0~4). 4/4면 Signal 조건 전체 충족.
    조건: 주가 > 20일선, 20일선 > 60일선, 52주 고가의 95% 이상, 거래량이 20일 평균의 150% 이상"""
    close, ma20, ma60 = row["Close"], row["MA20"], row["MA60"]
    near, vol = row["Near_High"], row["Vol_Ratio"]
    checks = [pd.notna(close) and pd.notna(ma20) and close > ma20,
              pd.notna(ma20) and pd.notna(ma60) and ma20 > ma60,
              pd.notna(near) and near >= 95,
              pd.notna(vol) and vol >= 150]
    return sum(bool(x) for x in checks)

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
    """비슷한 상태의 과거 승률이 가장 높은 종목. (기준일, 목록)을 돌려준다."""
    k = load_listing()
    save_listing(k)
    up = market_up()
    k = k[~k["Name"].str.contains(r"스팩|우$|우B$|우C$", regex=True) & k["Code"].str.fullmatch(r"\d{5}0")]
    k = k.sort_values("Marcap", ascending=False).head(UNIVERSE)
    names, last = dict(zip(k["Code"], k["Name"])), {}
    market = dict(zip(k["Code"], k["Market"]))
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
    picks = []
    for c, r in rows:
        o = None if r["Halted"] else outlook(r, market[c], up)
        # 승률이 높아도 과거 평균이 손해였던 방법은 뺀다
        plans = [p for p in o["plans"] if p["avg"] > 0] if o else []
        if plans:
            best = max(plans, key=lambda p: (p["win"], p["avg"]))
            vr = float(r["Vol_Ratio"]) if pd.notna(r["Vol_Ratio"]) else 0.0
            rg = float(r["Range20"]) if pd.notna(r["Range20"]) else 0.0
            picks.append({"date": f"{today:%Y-%m-%d}", "code": c, "name": names[c], "close": int(r["Close"]),
                          "verdict": "분할매수 관점" if best["good"] else "관망", "amt": float(r["Amt20"]),
                          "signal": signal_score(r),
                          "vol_ratio": vr if math.isfinite(vr) else 0.0,
                          "range20": rg if math.isfinite(rg) else 0.0,
                          **{k: best[k] for k in ("win", "avg", "n", "hold", "tp", "sl", "target", "stop")}})
    # 비슷한 상태의 종목은 승률이 같으므로, 같으면 거래량이 20일 평균보다 많이 터졌고 변동성이 큰 순
    picks.sort(key=lambda p: (-p["win"], -p["avg"], -p["vol_ratio"], -p["range20"]))
    return f"{today:%Y-%m-%d}", picks[:TOP]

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
    """끝나지 않은 추천의 결과를 새 시세로 갱신. 같은 기간 코스피 수익률도 함께 적는다."""
    try:
        kospi = load_prices("KS11", 200)
    except Exception as e:
        print(f"[코스피 조회 실패] {e}", flush=True)
        kospi = None
    for r in records:
        if r.get("status") in ("종료", "매수불가"):
            continue
        try:
            df = load_prices(r["code"], 120)
            r.update(simulate(df, df.index.get_loc(pd.Timestamp(r["date"])), r.get("hold", HOLD), r.get("tp", TP), r.get("sl", SL)))
            if kospi is not None and r.get("entry_date"):
                span = kospi.loc[r["entry_date"]:r.get("exit_date")]
                r["kospi"] = round(float(span["Close"].iloc[-1] / span["Open"].iloc[0] - 1) * 100, 2)
        except Exception as e:
            print(f"[기록 갱신 실패] {r['name']}: {e}", flush=True)
    return records

def summary(records):
    done = [r["ret"] for r in records if r.get("status") == "종료"]
    if not done:
        return None
    ks = [r["kospi"] for r in records if r.get("status") == "종료" and r.get("kospi") is not None]
    return {"코스피": round(sum(ks) / len(ks), 2) if len(ks) == len(done) else None, "건수": len(done), "승률": round(sum(x > 0 for x in done) / len(done) * 100, 1), "평균": round(sum(done) / len(done), 2)}
