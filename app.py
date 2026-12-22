import streamlit as st
import requests
from bs4 import BeautifulSoup
import urllib.parse
import re
from google import genai

st.set_page_config(page_title="유튜브 5분 핫이슈 대본 생성기", page_icon="🎬", layout="wide")

# ==========================================
# 1. Secrets에서 API 키 불러오기 (없으면 화면 입력창 표시)
# ==========================================
API_KEY = ""
if "GEMINI_API_KEY" in st.secrets:
    API_KEY = str(st.secrets["GEMINI_API_KEY"]).strip()

with st.sidebar:
    st.header("🔑 API 설정")
    if API_KEY:
        st.success("✅ 서버 금고(Secrets)에 API 키가 정상 연결되었습니다.")
    else:
        API_KEY = st.text_input("Gemini API 키를 입력하세요:", type="password").strip()
        st.info("Secrets 설정이 안 되어 있을 때만 여기에 입력하세요.")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}
MODEL_NAME = "gemini-3.5-flash-lite"

# ==========================================
# 2. 실시간 뉴스 수집 & 키워드 10개 추출
# ==========================================
def parse_feed(url, limit=12):
    res = requests.get(url, headers=HEADERS, timeout=10)
    res.encoding = "utf-8"
    soup = BeautifulSoup(res.text, "html.parser")
    results = []
    for item in soup.find_all("item")[:limit]:
        title_tag = item.find("title")
        if title_tag:
            text = title_tag.get_text(strip=True)
            if text:
                results.append(text)
    return results

def fetch_realtime_trends_and_news():
    trends_list = []
    breaking_list = []

    try:
        g_main_url = "https://google.com"
        trends_list = [t.rsplit(" - ", 1)[0] for t in parse_feed(g_main_url, limit=12)]
    except Exception:
        pass

    try:
        y_url = "https://yna.co.kr"
        breaking_list = parse_feed(y_url, limit=12)
    except Exception:
        pass

    return trends_list, breaking_list

def extract_top10_keywords(api_key, news_list):
    valid_news = [n for n in news_list if not n.startswith("[")]
    if not valid_news:
        raise ValueError("실시간 뉴스 헤드라인을 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")

    client = genai.Client(api_key=api_key)
    joined_news = "\n".join(valid_news)
    prompt = f"""
    [오늘의 실시간 뉴스 헤드라인 목록]
    {joined_news}

    위 뉴스 헤드라인 목록만을 기반으로, 지금 유튜브 영상으로 만들었을 때 조회수가 가장 잘 나올 핵심 키워드 10개를 추출하세요.
    인사말, 설명, 번호, 줄바꿈을 절대 쓰지 말고 오직 2~6글자 내외의 명사형 키워드 10개만 쉼표(,)로 구분해서 한 줄로 출력하세요.
    """
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    raw_text = response.text.strip()
    clean_text = re.sub(r"[\n\r\d\.\-\*]", " ", raw_text)
    keywords = [kw.strip() for kw in clean_text.split(",") if 1 <= len(kw.strip()) <= 15]
    return keywords[:10]

def fetch_keyword_articles(keyword):
    enc_text = urllib.parse.quote(keyword)
    combined = []

    try:
        g_url = f"https://google.com{enc_text}&hl=ko&gl=KR&ceid=KR:ko"
        res = requests.get(g_url, headers=HEADERS, timeout=10)
        res.encoding = "utf-8"
        soup = BeautifulSoup(res.text, "html.parser")
        for item in soup.find_all("item")[:8]:
            title_tag = item.find("title")
            pub_tag = item.find("pubdate")
            if title_tag:
                t_txt = title_tag.get_text(strip=True)
                p_txt = pub_tag.get_text(strip=True) if pub_tag else ""
                combined.append(f"[구글뉴스] {t_txt} ({p_txt})")
    except Exception:
        pass

    if not combined:
        raise ValueError("해당 키워드로 수집된 기사가 없습니다. 다른 키워드를 선택하거나 직접 입력해 주세요.")

    return "\n\n".join(combined)

# ==========================================
# 3. 5분 유튜브 대본 생성
# ==========================================
def generate_5min_script(api_key, keyword, news_context):
    client = genai.Client(api_key=api_key)
    prompt = f"""
    당신은 구독자 100만 명을 보유한 대한민국 최고의 유튜브 이슈/정보 채널 전문 작가입니다.
    다음은 '{keyword}'에 관한 실시간 최신 뉴스 기사 목록입니다.

    [수집된 최신 뉴스 자료]
    {news_context}

    이 자료를 바탕으로 유튜브에 업로드할 5분 분량(공백 포함 약 2,200~2,500자)의 영상 기획안과 전체 대본을 작성해 주세요.

    ---
    ### 1. 클릭을 부르는 유튜브 제목 추천 5개
    - 호기심 자극, 숫자 활용, 위기감/혜택 강조 스타일로 5개 제안

    ### 2. 썸네일 문구 추천 3개
    - 10자 이내의 강렬하고 직관적인 카피

    ### 3. 5분 영상 전체 내레이션 대본 (Vrew 붙여넣기용)
    - 말투: 친근하면서도 신뢰감 있는 구어체 (~했습니다, ~인데요)
    - 구성: 오프닝(0:00~0:30 강력한 후킹) -> 본론1(사건 전말) -> 본론2(심층 분석 및 반응) -> 본론3(파급력 및 전망) -> 클로징(핵심 요약 및 댓글 유도)
    - 각 문단 시작에 [화면 추천: 검색할 이미지/영상 키워드]를 표기해 주세요.
    ---
    """
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    return response.text

# ==========================================
# 4. 웹 화면 (UI) 구성
# ==========================================
st.title("🎬 실시간 핫이슈 키워드 추출 & 5분 유튜브 대본 생성기")

if "trends" not in st.session_state:
    st.session_state.trends = []
if "breaking" not in st.session_state:
    st.session_state.breaking = []
if "top10_keywords" not in st.session_state:
    st.session_state.top10_keywords = []
if "selected_kw" not in st.session_state:
    st.session_state.selected_kw = ""

st.header("1단계: 실시간 뉴스 수집 & 핫이슈 키워드 TOP 10 추출")
if st.button("🔄 실시간 뉴스 긁어오고 핵심 키워드 10개 뽑기", type="primary"):
    if not API_KEY:
        st.warning("⚠️ API 키가 없습니다. 왼쪽 사이드바에 키를 입력하거나 Secrets를 설정해 주세요.")
    else:
        with st.spinner("실시간 뉴스를 수집하고 AI가 핵심 키워드 10개를 추출 중입니다..."):
            try:
                t_list, b_list = fetch_realtime_trends_and_news()
                st.session_state.trends = t_list
                st.session_state.breaking = b_list
                all_headlines = t_list + b_list
                st.session_state.top10_keywords = extract_top10_keywords(API_KEY, all_headlines)
                st.success(f"실시간 뉴스 {len(all_headlines)}건 수집 및 핵심 키워드 10개 추출 완료!")
            except Exception as e:
                st.error(f"오류가 발생했습니다: {e}")

if st.session_state.top10_keywords:
    st.subheader("🔥 AI가 뽑은 지금 가장 핫한 키워드 TOP 10 (클릭하면 자동 입력)")
    cols = st.columns(5)
    for idx, kw in enumerate(st.session_state.top10_keywords):
        with cols[idx % 5]:
            if st.button(f"#{idx+1} {kw}", key=f"kw_btn_{idx}", use_container_width=True):
                st.session_state.selected_kw = kw

if st.session_state.trends or st.session_state.breaking:
    with st.expander("📰 수집된 실시간 뉴스 원문 헤드라인 펼쳐보기"):
        col_t, col_b = st.columns(2)
        with col_t:
            st.markdown("**🌐 구글 뉴스 주요 헤드라인**")
            for idx, kw in enumerate(st.session_state.trends, 1):
                st.write(f"{idx}. {kw}")
        with col_b:
            st.markdown("**⚡ 연합뉴스 실시간 속보**")
            for idx, news in enumerate(st.session_state.breaking, 1):
                st.write(f"{idx}. {news}")

st.divider()

st.header("2단계: 선택된 키워드로 5분 대본 생성")
selected_keyword = st.text_input(
    "위에서 키워드 버튼을 누르거나, 직접 원하는 주제를 입력하세요:",
    value=st.session_state.selected_kw
)

if st.button("✨ 5분 유튜브 대본 & 썸네일 문구 생성하기", type="primary"):
    if not API_KEY:
        st.warning("⚠️ API 키가 없습니다. 왼쪽 사이드바에 키를 입력하거나 Secrets를 설정해 주세요.")
    elif not selected_keyword:
        st.warning("⚠️ 대본을 만들 키워드를 선택하거나 입력해 주세요!")
    else:
        with st.spinner(f"'{selected_keyword}' 관련 최신 기사를 모으고 5분 대본을 작성 중입니다..."):
            try:
                related_articles = fetch_keyword_articles(selected_keyword)
                script_result = generate_5min_script(API_KEY, selected_keyword, related_articles)
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.subheader("📰 참고한 최신 기사 목록")
                    st.text_area("수집 데이터", related_articles, height=450)
                with col2:
                    st.subheader("📝 완성된 5분 유튜브 대본")
                    st.markdown(script_result)
                    st.download_button(
                        label="💾 대본 텍스트 파일(.txt)로 다운로드",
                        data=script_result,
                        file_name=f"{selected_keyword}_유튜브대본.txt",
                        mime="text/plain"
                    )
            except Exception as e:
                st.error(f"대본 생성 오류: {e}")
