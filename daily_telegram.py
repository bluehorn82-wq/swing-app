import os, time
from datetime import datetime, timedelta, timezone
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from google import genai
import swing_core as core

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
    prompt = (f"아래는 '{stock_name}' 관련 최근 뉴스 제목입니다. 제목에 있는 사실만으로 왜 주목받는지 한 문장(60자 안)으로 요약하세요. "
              "주가 전망이나 매수 의견은 쓰지 말고, 이유가 없으면 '뚜렷한 이유 확인 안 됨'이라고만 쓰세요.\n" + "\n".join(f"- {i.findtext('title')}" for i in items))
    for model in MODELS if GEMINI_API_KEY else []:
        try:
            text = (genai.Client(api_key=GEMINI_API_KEY).models.generate_content(model=model, contents=prompt).text or "").strip()
            if text:
                return text.splitlines()[0], link
        except Exception as e:
            print(f"[뉴스 요약 실패] {model}: {str(e)[:120]}", flush=True)
    return "AI 요약 실패", link

def kst_today():
    return datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")

def main():
    day, picks = core.scan()
    if not DRY_RUN and day != kst_today():
        print(f"오늘은 휴장일이라 보내지 않습니다. (마지막 거래일 {day})", flush=True)
        return
    records = core.load_records()
    if any(r["date"] == day for r in records):
        print(f"{day} 결과는 이미 보냈습니다. (재실행)", flush=True)
        return
    before = {(r["date"], r["code"]) for r in records if r.get("status") == "종료"}
    core.update_records(records)
    closed = [r for r in records if r.get("status") == "종료" and (r["date"], r["code"]) not in before]

    v = core.VERIFIED
    lines = [f"📊 [{day} 스윙 검색기] {len(picks)}종목", ""]
    if not picks:
        lines += ["오늘은 조건에 맞는 종목이 없습니다.", ""]
    for i, p in enumerate(picks, 1):
        news, link = summarize_news(p["name"])
        lines += [f"{i}. {p['name']} ({p['code']}) {p['close']:,}원",
                  f"   거래량 평균의 {p['vol']}% · 52주 고가의 {p['near_high']}%", f"   📰 {news}"]
        o = p["outlook"]
        if o:
            best = o["plans"][0]
            lines.insert(len(lines) - 1, f"   👉 {o['verdict']} · 비슷했던 과거 승률 약 {best['win']}% ({best['hold']}일 안 +{best['tp']}% / -{best['sl']}% 기준, 평균 {best['avg']:+.2f}%)")
        if link:
            lines.append(f"   🔗 {link}")
        lines.append("")
        time.sleep(1.5)
    if picks:
        lines += [f"⚙️ 계산 기준: 다음 거래일 시가 매수, +{core.TP:g}% 익절 / -{core.SL:g}% 손절, 최대 {core.HOLD}거래일", ""]
    if closed:
        lines.append("🔔 새로 끝난 추천")
        lines += [f"• {r['name']} ({r['date']} 추천) {r['reason']} {r['ret']:+.2f}%" for r in closed] + [""]
    s = core.summary(records)
    lines.append(f"📒 실제 추천 성적: {s['건수']}건 · 승률 {s['승률']}% · 평균 {s['평균']:+.2f}%" if s else "📒 실제 추천 성적: 아직 끝난 추천 없음")
    lines.append(f"🧪 과거 검증({v['기간']}): 승률 {v['승률']}% · 평균 {v['평균']:+.2f}%. 같은 날 다른 종목과 뚜렷한 차이가 없었으니 관심종목 참고용으로만 보세요.")
    send_telegram("\n".join(lines))

    if not DRY_RUN:
        core.save_records(records + [{**{k: v for k, v in p.items() if k != "outlook"}, "status": "대기"} for p in picks])

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        send_telegram(f"⚠️ [스윙 검색기 실패] {str(e)[:200]}")
        raise
