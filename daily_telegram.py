import os, time
from datetime import datetime, timedelta, timezone
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from google import genai
import swing_core as core
from crosscheck import crosscheck

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
DRY_RUN = os.environ.get("DRY_RUN", "").lower() in ("1", "true")   # 보내지도 저장하지도 않는 시험 실행
MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

def send_telegram(text: str):
    if DRY_RUN or not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"----- 보내지 않은 메시지 -----\n{text}", flush=True)
        return
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage", data=data), timeout=15)

LAST_TITLES = {}   # 교차점검이 같은 제목을 보도록 보관

def summarize_news(stock_name):
    """최근 3일 뉴스 요약. 참고용이며 종목 선정이나 점수에는 쓰지 않는다."""
    try:
        q = urllib.parse.quote(f"{stock_name} 주가 when:3d")
        req = urllib.request.Request(f"https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko", headers={"User-Agent": "Mozilla/5.0"})
        items = ET.fromstring(urllib.request.urlopen(req, timeout=10).read()).findall("./channel/item")[:6]
    except Exception:
        return "뉴스 조회 실패", ""
    if not items:
        return "최근 3일 뉴스 없음", ""
    link = items[0].findtext("link") or ""
    LAST_TITLES[stock_name] = [i.findtext("title") or "" for i in items]
    prompt = (f"아래는 '{stock_name}' 관련 최근 뉴스 제목입니다. 제목에 있는 사실만으로 왜 주목받는지 한 문장(60자 안)으로 요약하세요. "
              "주가 전망이나 매수 의견은 쓰지 말고, 이유가 없으면 '뚜렷한 이유 확인 안 됨'이라고만 쓰세요.\n" + "\n".join(f"- {i.findtext('title')}" for i in items))
    client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
    for model in MODELS if client else []:
        try:
            text = (client.models.generate_content(model=model, contents=prompt).text or "").strip()
            if text:
                return text.splitlines()[0], link
        except Exception as e:
            print(f"[뉴스 요약 실패] {model}: {str(e)[:120]}", flush=True)
    return "AI 요약 실패", link

MEDAL = ["🥇", "🥈", "🥉"]

def kst_now():
    return datetime.now(timezone(timedelta(hours=9)))

def is_trading_day(day):
    """아침에는 아직 오늘 시세가 없으므로 거래소 달력으로 휴장일을 거른다."""
    try:
        import exchange_calendars as xc
        return bool(xc.get_calendar("XKRX").is_session(day))
    except Exception as e:
        print(f"[휴장일 확인 실패] {str(e)[:100]}", flush=True)
        return True

def us_close():
    """간밤 미국 증시. 실패하면 빈 문자열."""
    out = []
    for name, code in (("나스닥", "IXIC"), ("S&P500", "US500")):
        try:
            c = core.load_prices(code, 15)["Close"].dropna()
            out.append(f"{name} {(c.iloc[-1] / c.iloc[-2] - 1) * 100:+.2f}% ({c.index[-1]:%m/%d})")
        except Exception as e:
            print(f"[미국 지수 조회 실패] {name}: {str(e)[:100]}", flush=True)
    return " · ".join(out)

def main():
    now = kst_now()
    today, morning = now.strftime("%Y-%m-%d"), now.hour < 12
    if morning and not DRY_RUN and not is_trading_day(today):
        print("오늘은 휴장일이라 보내지 않습니다.", flush=True)
        return
    day, picks = core.scan()
    if not morning and not DRY_RUN and day != today:
        print(f"오늘은 휴장일이라 보내지 않습니다. (마지막 거래일 {day})", flush=True)
        return
    records = core.load_records()
    if not morning and any(r["date"] == day for r in records):
        print(f"{day} 결과는 이미 보냈습니다. (재실행)", flush=True)
        return
    before = {(r["date"], r["code"]) for r in records if r.get("status") == "종료"}
    core.update_records(records)
    closed = [r for r in records if r.get("status") == "종료" and (r["date"], r["code"]) not in before]

    lines = [f"{'🌅 아침' if morning else '🌙 저녁'} 과거 승률 높은 종목 TOP {len(picks)}", f"{day} 종가 기준"]
    if morning:
        us = us_close()
        if us:
            lines.append(f"🇺🇸 {us}")
    lines.append("")
    if not picks:
        lines += ["오늘은 보낼 만한 종목이 없습니다. (관망)", ""]
    for i, p in enumerate(picks):
        news, link = summarize_news(p["name"])
        lines += [f"{MEDAL[i]} {p['name']} ({p['code']}) {p['close']:,}원", f"👉 과거 승률 약 {p['win']}% · {p['verdict']}",
                  f"   {p['hold']}거래일 안 목표 {p['target']:,}원(+{p['tp']}%) / 손절 {p['stop']:,}원(-{p['sl']}%)",
                  f"   비슷한 사례 {p['n']:,}건, 거래당 평균 {p['avg']:+.2f}%", f"   📰 {news}",
                  "   " + crosscheck(p["name"], news, LAST_TITLES.get(p["name"], []))]
        if link:
            lines.append(f"   🔗 {link}")
        lines.append("")
        time.sleep(1.5)
    if closed and not morning:
        lines.append("🔔 새로 끝난 추천")
        lines += [f"• {r['name']} ({r['date']}) {r['reason']} {r['ret']:+.2f}%" for r in closed] + [""]
    s = core.summary(records)
    if s:
        lines.append(f"📒 실제 성적: {s['건수']}건 · 승률 {s['승률']}% · 평균 {s['평균']:+.2f}%" + (f" (같은 기간 코스피 {s['코스피']:+.2f}%)" if s.get("코스피") is not None else ""))
    lines.append("ℹ️ 비슷했던 과거 사례의 비율이지 앞으로의 확률이 아닙니다. '관망'은 사도 유리하다는 증거가 없다는 뜻입니다.")
    send_telegram("\n".join(lines))

    if not DRY_RUN and not morning:   # 추천 기록은 하루 한 번, 저녁 것만 남긴다
        core.save_records(records + [{**{k: v for k, v in p.items() if k != "amt"}, "status": "대기"} for p in picks])

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        send_telegram(f"⚠️ [스윙 검색기 실패] {str(e)[:200]}")
        raise
