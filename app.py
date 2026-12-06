import os
import platform
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="취향 분석 & 숨은 명작 추천 플랫폼", layout="wide")

def get_font_path():
    sys_name = platform.system()
    if sys_name == "Windows":
        return "C:/Windows/Fonts/malgun.ttf"
    elif sys_name == "Darwin":
        return "/System/Library/Fonts/Supplemental/AppleGothic.ttf"
    else:
        linux_font = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
        return linux_font if os.path.exists(linux_font) else None

RAW_DATA = {
    "영화": [
        {"id": 1, "title": "인터스텔라", "genres": "SF 드라마 모험", "keywords": "우주 시간여행 블랙홀 가족애 상대성이론 웅장함", "rating": 9.1, "popularity": 95, "mood": "웅장한/몰입감"},
        {"id": 2, "title": "인셉션", "genres": "SF 액션 스릴러", "keywords": "꿈 무의식 시간 반전 팀워크 두뇌싸움", "rating": 9.0, "popularity": 94, "mood": "긴장감/반전"},
        {"id": 3, "title": "마션", "genres": "SF 모험 드라마", "keywords": "화성 우주 생존 과학 유머 긍정", "rating": 8.4, "popularity": 85, "mood": "유쾌한/몰입감"},
        {"id": 4, "title": "컨택트", "genres": "SF 드라마 미스터리", "keywords": "외계인 언어 시간 비선형 감동 철학", "rating": 8.3, "popularity": 68, "mood": "잔잔한/여운"},
        {"id": 5, "title": "기생충", "genres": "드라마 스릴러 블랙코미디", "keywords": "계급 가족 반전 풍자 저택 긴장", "rating": 8.9, "popularity": 96, "mood": "긴장감/반전"},
        {"id": 6, "title": "올드보이", "genres": "스릴러 미스터리 액션", "keywords": "복수 감금 반전 충격 비극 미스터리", "rating": 8.7, "popularity": 82, "mood": "긴장감/반전"},
        {"id": 7, "title": "라라랜드", "genres": "로맨스 뮤지컬 드라마", "keywords": "재즈 꿈 사랑 이별 영상미 음악", "rating": 8.5, "popularity": 91, "mood": "감성적/여운"},
        {"id": 8, "title": "비긴 어게인", "genres": "드라마 음악 로맨스", "keywords": "버스킹 뉴욕 치유 음악 우정 희망", "rating": 8.4, "popularity": 84, "mood": "잔잔한/힐링"},
        {"id": 9, "title": "어바웃 타임", "genres": "로맨스 판타지 드라마", "keywords": "시간여행 가족 사랑 일상 감동 따뜻함", "rating": 8.8, "popularity": 89, "mood": "감성적/힐링"},
        {"id": 10, "title": "다크 나이트", "genres": "액션 범죄 스릴러", "keywords": "히어로 조커 혼돈 정의 심리전 어두움", "rating": 9.3, "popularity": 98, "mood": "웅장한/긴장감"},
        {"id": 11, "title": "더 문", "genres": "SF 미스터리 드라마", "keywords": "달 복제인간 고독 반전 철학 우주", "rating": 8.1, "popularity": 52, "mood": "잔잔한/여운"},
        {"id": 12, "title": "프레스티지", "genres": "미스터리 스릴러 드라마", "keywords": "마술 집착 복수 반전 경쟁 비밀", "rating": 8.5, "popularity": 64, "mood": "긴장감/반전"},
        {"id": 13, "title": "서치", "genres": "미스터리 스릴러 드라마", "keywords": "실종 SNS 추리 반전 부성애 스릴", "rating": 8.2, "popularity": 71, "mood": "긴장감/반전"},
        {"id": 14, "title": "그랜드 부다페스트 호텔", "genres": "코미디 모험 미스터리", "keywords": "색감 영상미 호텔 유산 유머 동화", "rating": 8.4, "popularity": 75, "mood": "유쾌한/감성적"},
        {"id": 15, "title": "트루먼 쇼", "genres": "드라마 SF 코미디", "keywords": "자유 미디어 인생 철학 반전 감동", "rating": 8.9, "popularity": 86, "mood": "감성적/여운"},
        {"id": 16, "title": "코히어런스", "genres": "SF 미스터리 스릴러", "keywords": "평행우주 혜성 반전 심리전 저예산명작", "rating": 8.0, "popularity": 45, "mood": "긴장감/반전"}
    ],
    "게임": [
        {"id": 101, "title": "엘든 링", "genres": "액션 RPG 오픈월드", "keywords": "소울라이크 고난이도 판타지 탐험 보스전 성취감", "rating": 9.5, "popularity": 96, "mood": "도전적/웅장함"},
        {"id": 102, "title": "젤다의 전설: 왕국의 눈물", "genres": "어드벤처 오픈월드 액션", "keywords": "자유도 퍼즐 탐험 크래프팅 판타지 모험", "rating": 9.6, "popularity": 97, "mood": "자유로운/몰입감"},
        {"id": 103, "title": "발더스 게이트 3", "genres": "RPG 전략 어드벤처", "keywords": "턴제 자유도 스토리 판타지 선택 서사", "rating": 9.7, "popularity": 93, "mood": "서사중심/몰입감"},
        {"id": 104, "title": "스타듀 밸리", "genres": "시뮬레이션 인디 RPG", "keywords": "농장 힐링 도트 연애 자유도 평화", "rating": 9.2, "popularity": 91, "mood": "힐링/평화로운"},
        {"id": 105, "title": "모여봐요 동물의 숲", "genres": "시뮬레이션 캐주얼 힐링", "keywords": "꾸미기 소통 힐링 수집 일상 귀여움", "rating": 8.9, "popularity": 95, "mood": "힐링/평화로운"},
        {"id": 106, "title": "리그 오브 레전드", "genres": "MOBA 전략 액션", "keywords": "경쟁 팀워크 PvP 컨트롤 e스포츠 긴장", "rating": 8.5, "popularity": 99, "mood": "경쟁/긴장감"},
        {"id": 107, "title": "발로란트", "genres": "FPS 전략 슈팅", "keywords": "총기 팀워크 경쟁 전술 PvP 집중", "rating": 8.4, "popularity": 94, "mood": "경쟁/긴장감"},
        {"id": 108, "title": "사이버펑크 2077", "genres": "RPG 오픈월드 FPS", "keywords": "미래도시 SF 스토리 액션 커스터마이징 네온", "rating": 8.7, "popularity": 88, "mood": "서사중심/몰입감"},
        {"id": 109, "title": "하데스", "genres": "로그라이크 액션 인디", "keywords": "신화 스피드 액션 반복성장 스토리 타격감", "rating": 9.1, "popularity": 78, "mood": "도전적/스피드"},
        {"id": 110, "title": "데이브 더 다이버", "genres": "어드벤처 시뮬레이션 인디", "keywords": "해양탐험 초밥경영 도트 힐링 유머 수집", "rating": 9.0, "popularity": 82, "mood": "힐링/유쾌한"},
        {"id": 111, "title": "디트로이트: 비컴 휴먼", "genres": "어드벤처 인터랙티브 드라마", "keywords": "안드로이드 SF 분기점 스토리 철학 반전", "rating": 8.8, "popularity": 74, "mood": "서사중심/여운"},
        {"id": 112, "title": "할로우 나이트", "genres": "메트로배니아 액션 인디", "keywords": "탐험 고난이도 분위기 도트 보스전 몽환", "rating": 9.2, "popularity": 69, "mood": "도전적/몽환적"},
        {"id": 113, "title": "아우터 와일즈", "genres": "어드벤처 미스터리 SF", "keywords": "우주탐험 타임루프 추리 퍼즐 감동 명작", "rating": 9.4, "popularity": 54, "mood": "서사중심/여운"},
        {"id": 114, "title": "투 더 문", "genres": "어드벤처 인디 드라마", "keywords": "기억 스토리 감동 도트 눈물 피아노", "rating": 9.1, "popularity": 61, "mood": "서사중심/여운"}
    ],
    "음악": [
        {"id": 201, "title": "Drowning - 우즈", "genres": "록 발라드 K-POP", "keywords": "애절함 폭발적가창력 밴드사운드 이별 고음 록", "rating": 9.2, "popularity": 94, "mood": "강렬한/애절함"},
        {"id": 202, "title": "Ditto - 뉴진스", "genres": "댄스 R&B K-POP", "keywords": "몽환적 겨울감성 아련함 비트 청춘 감성", "rating": 9.3, "popularity": 98, "mood": "몽환적/감성"},
        {"id": 203, "title": "밤양갱 - 비비", "genres": "포크 인디 발라드", "keywords": "동화풍 왈츠 담백함 이별 중독성 귀여움", "rating": 8.8, "popularity": 95, "mood": "잔잔한/유쾌함"},
        {"id": 204, "title": "한 페이지가 될 수 있게 - DAY6", "genres": "록 밴드 K-POP", "keywords": "청량함 청춘 희망 밴드사운드 에너지 질주", "rating": 9.4, "popularity": 96, "mood": "청량한/에너지"},
        {"id": 205, "title": "예뻤어 - DAY6", "genres": "록 발라드 밴드", "keywords": "이별 후회 아련함 밴드사운드 감성 떼창", "rating": 9.3, "popularity": 95, "mood": "감성적/애절함"},
        {"id": 206, "title": "Cruel Summer - Taylor Swift", "genres": "팝 신스팝 댄스", "keywords": "여름 에너지 드라이브 중독성 사랑 화려함", "rating": 9.1, "popularity": 97, "mood": "청량한/에너지"},
        {"id": 207, "title": "Blinding Lights - The Weeknd", "genres": "신스팝 R&B 댄스", "keywords": "레트로 80년대 드라이브 밤감성 비트 네온", "rating": 9.2, "popularity": 98, "mood": "에너지/밤감성"},
        {"id": 208, "title": "사랑하게 될 거야 - 한로로", "genres": "인디 록 포크", "keywords": "청춘 위로 새벽감성 서정적 밴드 희망", "rating": 8.9, "popularity": 63, "mood": "감성적/위로"},
        {"id": 209, "title": "주저하는 연인들을 위해 - 잔나비", "genres": "인디 록 발라드", "keywords": "레트로 서정적 아련함 밴드사운드 가을 시적", "rating": 9.2, "popularity": 91, "mood": "감성적/여운"},
        {"id": 210, "title": "Off My Face - Justin Bieber", "genres": "팝 어쿠스틱 R&B", "keywords": "달달함 기타선율 사랑 고백 잔잔함 따뜻함", "rating": 8.9, "popularity": 88, "mood": "잔잔한/달달함"},
        {"id": 211, "title": "EVERYTHING - 검정치마", "genres": "인디 록 얼터너티브", "keywords": "새벽감성 몽환적 사랑 잔잔함 고백 분위기", "rating": 9.0, "popularity": 76, "mood": "몽환적/잔잔함"},
        {"id": 212, "title": "Supernova - 에스파", "genres": "댄스 일렉트로닉 K-POP", "keywords": "강렬함 SF 미래지향 비트 에너지 중독성", "rating": 9.1, "popularity": 97, "mood": "강렬한/에너지"},
        {"id": 213, "title": "시퍼런 봄 - 쏜애플", "genres": "인디 록 사이키델릭", "keywords": "청춘 혼란 밴드사운드 몽환적 강렬함 시적", "rating": 8.9, "popularity": 58, "mood": "강렬한/몽환적"},
        {"id": 214, "title": "나무 - 카더가든", "genres": "인디 발라드 R&B", "keywords": "음색 위로 새벽감성 잔잔함 가을 감성", "rating": 9.0, "popularity": 79, "mood": "잔잔한/위로"}
    ]
}

def fetch_tmdb_poster(title, api_key):
    if not api_key:
        return None
    try:
        url = "https://api.themoviedb.org/3/search/movie"
        params = {"api_key": api_key, "query": title, "language": "ko-KR"}
        res = requests.get(url, params=params, timeout=3).json()
        results = res.get("results", [])
        if results and results[0].get("poster_path"):
            return f"https://image.tmdb.org/t/p/w300{results[0]['poster_path']}"
    except Exception:
        return None
    return None

@st.cache_data
def build_engine(domain, uploaded_df=None):
    if uploaded_df is not None:
        df = uploaded_df.copy()
    else:
        df = pd.DataFrame(RAW_DATA[domain])
    df["combined"] = df["genres"].fillna("") + " " + df["genres"].fillna("") + " " + df["keywords"].fillna("")
    tfidf = TfidfVectorizer()
    matrix = tfidf.fit_transform(df["combined"])
    sim_matrix = cosine_similarity(matrix, matrix)
    return df, sim_matrix

def generate_report_and_recs(df, sim_matrix, user_ratings, preferred_mood, hidden_gem_mode, top_n=4):
    rated_titles = list(user_ratings.keys())
    selected_df = df[df["title"].isin(rated_titles)].copy()
    selected_df["user_score"] = selected_df["title"].map(user_ratings)

    genre_weights = Counter()
    keyword_weights = Counter()

    for _, row in selected_df.iterrows():
        weight = row["user_score"]
        for g in str(row["genres"]).split():
            genre_weights[g] += weight
        for k in str(row["keywords"]).split():
            keyword_weights[k] += weight

    total_g = sum(genre_weights.values())
    genre_ratio = {k: round((v / total_g) * 100, 1) for k, v in genre_weights.items()}
    top_keywords = keyword_weights.most_common(15)

    avg_user_pop = selected_df["popularity"].mean()
    avg_total_pop = df["popularity"].mean()
    hipster_score = round(max(0, min(100, 50 + (avg_total_pop - avg_user_pop) * 2.5)), 1)

    top_genre = max(genre_weights, key=genre_weights.get)
    top_kw = top_keywords[0][0] if top_keywords else "취향"
    persona = f"당신은 '{top_kw}' 키워드에 열광하는 {top_genre} 마니아!"

    weighted_sim = np.zeros(len(df))
    total_weight = sum(user_ratings.values())

    for title, score in user_ratings.items():
        idx = df[df["title"] == title].index[0]
        weighted_sim += sim_matrix[idx] * (score / total_weight)

    candidates = []
    for idx in range(len(df)):
        title = df.iloc[idx]["title"]
        if title in rated_titles:
            continue

        base_sim = weighted_sim[idx]
        mood_bonus = 0.08 if preferred_mood != "상관없음" and preferred_mood in str(df.iloc[idx]["mood"]) else 0.0
        pop_val = df.iloc[idx]["popularity"]
        gem_bonus = ((100 - pop_val) / 100) * 0.15 if hidden_gem_mode else 0.0
        rating_bonus = (df.iloc[idx]["rating"] / 10.0) * 0.05

        final_score = base_sim + mood_bonus + gem_bonus + rating_bonus

        best_match_title = max(
            rated_titles,
            key=lambda t: sim_matrix[df[df["title"] == t].index[0], idx] * user_ratings[t]
        )

        candidates.append({
            "title": title,
            "genres": df.iloc[idx]["genres"],
            "keywords": df.iloc[idx]["keywords"],
            "mood": df.iloc[idx]["mood"],
            "rating": df.iloc[idx]["rating"],
            "popularity": pop_val,
            "match_rate": min(99.9, round(final_score * 100, 1)),
            "is_hidden_gem": pop_val < 75,
            "reason": f"높은 평점을 주신 '{best_match_title}'의 핵심 요소와 취향 가중치가 일치합니다."
        })

    candidates.sort(key=lambda x: x["match_rate"], reverse=True)
    return {
        "persona": persona,
        "genre_ratio": genre_ratio,
        "keyword_weights": dict(top_keywords),
        "hipster_score": hipster_score,
        "avg_user_rating": round(float(selected_df["user_score"].mean()), 2),
        "recommendations": candidates[:top_n]
    }

st.sidebar.title("플랫폼 설정")
domain = st.sidebar.radio("1. 분석 카테고리 선택", ["영화", "게임", "음악"])
hidden_gem_mode = st.sidebar.toggle("숨은 명작(비주류) 우선 추천", value=True)
preferred_mood = st.sidebar.selectbox("2. 현재 선호 분위기(설문)", ["상관없음", "긴장감", "반전", "힐링", "감성적", "여운", "에너지", "도전적", "서사중심"])

st.sidebar.markdown("---")
with st.sidebar.expander("Kaggle CSV / TMDB API 확장"):
    uploaded_file = st.file_uploader("커스텀 CSV 업로드 (title, genres, keywords, rating, popularity, mood 컬럼 필요)", type=["csv"])
    tmdb_api_key = st.text_input("TMDB API Key (영화 포스터 연동용)", type="password")

custom_df = pd.read_csv(uploaded_file) if uploaded_file is not None else None
df, sim_matrix = build_engine(domain, custom_df)

st.title(f"개인 맞춤형 {domain} 취향 분석 & 추천 플랫폼")
st.markdown("경험한 콘텐츠에 **평점(1~5점)**을 매기고 간단한 설문을 선택하면, 성향 리포트(워드클라우드·레이더 차트)와 숨은 명작을 추천합니다.")

selected_items = st.multiselect(
    f"평가할 {domain}을(를) 2개 이상 선택하세요:",
    options=df["title"].tolist(),
    default=df["title"].tolist()[:3]
)

user_ratings = {}
if selected_items:
    st.markdown("#### 선택한 콘텐츠 별점 입력 (높은 점수를 준 작품의 취향이 더 강하게 반영됩니다)")
    cols = st.columns(min(len(selected_items), 4))
    for i, item in enumerate(selected_items):
        with cols[i % 4]:
            user_ratings[item] = st.slider(f"{item}", 1.0, 5.0, 4.5, 0.5, key=f"rate_{domain}_{item}")

if st.button("내 취향 리포트 생성 및 추천받기", type="primary"):
    if len(selected_items) < 2:
        st.warning("최소 2개 이상의 콘텐츠를 선택하고 평점을 입력해 주세요.")
    else:
        report = generate_report_and_recs(df, sim_matrix, user_ratings, preferred_mood, hidden_gem_mode)

        st.markdown("---")
        st.header(f"리포트 결과: {report['persona']}")

        k1, k2, k3 = st.columns(3)
        k1.metric("평가한 작품 수", f"{len(selected_items)}개")
        k2.metric("내가 준 평균 별점", f"{report['avg_user_rating']} / 5.0")
        k3.metric("숨은 명작(마이너) 지수", f"{report['hipster_score']}점")

        c_left, c_right = st.columns(2)

        with c_left:
            st.subheader("선호 장르 밸런스 (레이더 차트)")
            r_labels = list(report["genre_ratio"].keys())
            r_values = list(report["genre_ratio"].values())
            if len(r_labels) >= 3:
                fig_radar = go.Figure(data=go.Scatterpolar(
                    r=r_values + [r_values[0]],
                    theta=r_labels + [r_labels[0]],
                    fill="toself",
                    line_color="#1f77b4"
                ))
                fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, max(r_values) + 10])), showlegend=False, height=380)
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                fig_bar = px.bar(x=r_labels, y=r_values, labels={"x": "장르", "y": "선호 비중(%)"}, color=r_labels)
                st.plotly_chart(fig_bar, use_container_width=True)

        with c_right:
            st.subheader("취향 핵심 키워드 (워드클라우드)")
            font_path = get_font_path()
            wc = WordCloud(
                font_path=font_path,
                width=600,
                height=380,
                background_color="white",
                colormap="viridis"
            ).generate_from_frequencies(report["keyword_weights"])

            fig_wc, ax = plt.subplots(figsize=(6, 3.8))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)

        st.markdown("---")
        st.subheader(f"당신을 위한 맞춤 {domain} 추천 TOP 4")

        for rank, rec in enumerate(report["recommendations"], 1):
            with st.container(border=True):
                col_img, col_info, col_score = st.columns([1, 4, 1.2])
                with col_img:
                    poster_url = fetch_tmdb_poster(rec["title"], tmdb_api_key) if domain == "영화" else None
                    if poster_url:
                        st.image(poster_url, use_container_width=True)
                    else:
                        st.markdown(f"### #{rank}")
                        if rec["is_hidden_gem"]:
                            st.success("숨은 명작")
                with col_info:
                    st.markdown(f"#### {rec['title']}  (`{rec['genres']}`)")
                    st.caption(f"분위기: {rec['mood']} | 핵심 태그: {rec['keywords']}")
                    st.write(rec["reason"])
                with col_score:
                    st.metric("취향 일치율", f"{rec['match_rate']}%")
                    st.write(f"평균 평점: **{rec['rating']}**")