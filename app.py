import streamlit as st
import pandas as pd
from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# ==== 경로 설정 ====
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

DEPT_FILE = DATA_DIR / "부서별 역량 및 관심분야 예시.csv"
API_FILE = DATA_DIR / "사업공고 API,크롤링.csv"


# ==== 공통 CSV 로딩 함수 ====
def clean_csv(path: Path) -> pd.DataFrame:
    """
    0행에 실제 컬럼명이 들어 있고,
    1행부터 데이터가 있는 CSV를 깨끗하게 로딩하는 함수
    """
    df_raw = pd.read_csv(path, header=None)
    df_raw.columns = df_raw.iloc[0]       # 0행 → 컬럼명
    df = df_raw.iloc[1:].reset_index(drop=True)  # 1행부터 데이터
    return df


@st.cache_data
def load_department_profiles() -> pd.DataFrame:
    return clean_csv(DEPT_FILE)


@st.cache_data
def load_api_sources() -> pd.DataFrame:
    return clean_csv(API_FILE)

@st.cache_data
def load_sample_projects() -> pd.DataFrame:
    """추천 로직 테스트용 더미 사업공고 데이터"""
    data = [
        {
            "공고ID": "P001",
            "사업명": "스마트건설 기술개발 및 실증 지원사업",
            "주관부처": "국토교통부",
            "분야": "스마트건설/디지털트윈",
            "사업설명": "BIM·디지털트윈을 활용한 스마트건설 기술 개발 및 실증을 지원하는 사업으로, 대형 건설현장의 공정·안전·품질 향상을 목표로 함.",
            "주요키워드": "스마트건설, BIM, 디지털트윈, 공정관리, 건설안전",
            "공고링크": "https://example.com/p001",
            "마감일": "2025-03-31",
        },
        {
            "공고ID": "P002",
            "사업명": "탄소중립형 에너지전환 R&D 지원사업",
            "주관부처": "산업통상자원부",
            "분야": "에너지/탄소저감",
            "사업설명": "수소·CCUS·에너지효율 향상 기술 등 탄소중립 실현을 위한 에너지전환 핵심 기술개발을 지원.",
            "주요키워드": "에너지전환, 탄소저감, 수소, CCUS, 에너지효율",
            "공고링크": "https://example.com/p002",
            "마감일": "2025-04-15",
        },
        {
            "공고ID": "P003",
            "사업명": "SOC 스마트인프라 구축 시범사업",
            "주관부처": "국토교통부",
            "분야": "SOC/스마트인프라",
            "사업설명": "도로·철도·공항 등 SOC 인프라에 센서·IoT·데이터 플랫폼을 도입하여 스마트 유지관리 체계를 구축하는 시범사업.",
            "주요키워드": "SOC, 스마트인프라, 도로, 철도, 공항, 모니터링",
            "공고링크": "https://example.com/p003",
            "마감일": "2025-05-10",
        },
        {
            "공고ID": "P004",
            "사업명": "디지털트윈 기반 도시재생 모델 실증사업",
            "주관부처": "국토교통부",
            "분야": "도시재생/디지털트윈",
            "사업설명": "노후 도심 지역을 대상으로 디지털트윈 기반 도시재생 모델을 설계·실증하여 공간 활용도와 에너지 효율을 높이는 사업.",
            "주요키워드": "도시재생, 디지털트윈, 스마트시티, 에너지효율, 도시계획",
            "공고링크": "https://example.com/p004",
            "마감일": "2025-03-20",
        },
        {
            "공고ID": "P005",
            "사업명": "글로벌 플랜트 수출지원 및 실증 프로젝트",
            "주관부처": "산업통상자원부",
            "분야": "플랜트/글로벌진출",
            "사업설명": "발전·산업플랜트 분야의 해외 실증·수출 프로젝트를 지원하여 국내 EPC 기업의 글로벌 경쟁력 강화를 목표로 하는 사업.",
            "주요키워드": "플랜트, 발전플랜트, 글로벌, EPC, 수출지원",
            "공고링크": "https://example.com/p005",
            "마감일": "2025-06-01",
        },
    ]

    df = pd.DataFrame(data)

    # 나중에 키워드 매칭을 위해 리스트 형태 컬럼도 하나 만들어두기
    def split_keywords(text: str) -> list[str]:
        if pd.isna(text):
            return []
        parts = [p.strip() for p in str(text).replace(";", ",").split(",") if p.strip()]
        return parts

    df["키워드리스트"] = df["주요키워드"].apply(split_keywords)

    return df


# ==== 🔥 2단계: 부서별 키워드 추출 파이프라인 ====

# 키워드로 사용할 소스 컬럼들
KEYWORD_SOURCE_COLS = ["핵심역량", "관심지원분야", "주요키워드"]


def build_department_keywords(df: pd.DataFrame) -> pd.DataFrame:
    """
    부서별로 '핵심역량', '관심지원분야', '주요키워드'를 합쳐
    검색용 키워드 리스트를 만들어 '검색키워드' 컬럼에 추가.
    """

    def row_to_keywords(row: pd.Series) -> list[str]:
        texts = []

        # 1) 소스 컬럼들에서 텍스트 모으기
        for col in KEYWORD_SOURCE_COLS:
            if col in row and pd.notna(row[col]):
                texts.append(str(row[col]))

        if not texts:
            return []

        combined = " / ".join(texts)

        # 2) 다양한 구분자를 하나로 통일
        for sep in ["/", ",", "·", "ㆍ", "|"]:
            combined = combined.replace(sep, "|")

        # 3) 잘라서 단어 리스트 만들기
        parts = [p.strip() for p in combined.split("|") if p.strip()]

        # 4) 중복 제거 (순서 유지)
        seen = set()
        keywords = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                keywords.append(p)

        return keywords

    df = df.copy()
    df["검색키워드"] = df.apply(row_to_keywords, axis=1)

    # 보기 편하게 문자열 버전도 하나 추가 (나중에 디버깅/출력용)
    df["검색키워드_문자열"] = df["검색키워드"].apply(
        lambda ks: ", ".join(ks) if isinstance(ks, list) else ""
    )

    return df

def score_projects_for_department(dept_keywords: list[str], projects_df: pd.DataFrame) -> pd.DataFrame:
    """
    부서의 검색키워드 리스트와 각 사업공고의 키워드리스트를 비교해
    매칭 개수를 점수로 계산하고, 정렬된 DataFrame을 반환.
    """
    if not isinstance(dept_keywords, list):
        dept_keywords = []

    # 소문자 세트로 변환해서 비교 (대소문자 섞여도 안전하게)
    dept_set = {str(k).strip().lower() for k in dept_keywords if str(k).strip()}

    def compute_score(row: pd.Series):
        proj_kws = row.get("키워드리스트", [])
        proj_set = {str(k).strip().lower() for k in proj_kws if str(k).strip()}

        overlap = dept_set & proj_set
        score = len(overlap)
        return score, list(overlap)

    scored_df = projects_df.copy()
    scored_df[["매칭점수", "매칭키워드"]] = scored_df.apply(
        lambda r: pd.Series(compute_score(r)), axis=1
    )

    # 점수 높은 순으로 정렬
    scored_df = scored_df.sort_values(by="매칭점수", ascending=False).reset_index(drop=True)
    return scored_df

@st.cache_resource
def get_llm():
    """
    엘리스 ML API에 업로드된 OpenAI 모델을 호출하기 위한 LLM 초기화.
    .env에 OPENAI_API_KEY, LLM_BASE_URL 이 있어야 정상 동작.
    """
    load_dotenv(".env", override=True)

    jwt_token = os.getenv("OPENAI_API_KEY")
    llm_url = os.getenv("LLM_BASE_URL")

    if not jwt_token or not llm_url:
        st.warning("⚠️ .env에 OPENAI_API_KEY 또는 LLM_BASE_URL 이 설정되어 있지 않습니다.")
        return None

    llm = ChatOpenAI(
        model="openai/gpt-5",   # 또는 "openai/gpt-4o-mini" 등 엘리스에서 안내한 모델명
        #temperature=0.2,
        openai_api_key=jwt_token,
        base_url=llm_url,
    )
    return llm

def build_proposal_prompt(dept_row: pd.Series, project_row: pd.Series) -> str:
    """
    선택된 부서 정보 + 사업공고 정보를 바탕으로
    제안서 초안을 생성하기 위한 프롬프트 텍스트 생성.
    """
    dept_name = dept_row.get("부서명", "")
    dept_core = dept_row.get("핵심역량", "")
    dept_interest = dept_row.get("관심지원분야", "")
    dept_keywords = dept_row.get("검색키워드", [])
    dept_role = dept_row.get("참여 가능 역할", "")
    dept_recent = dept_row.get("최근수행사업 예시", "")

    proj_title = project_row.get("사업명", "")
    proj_desc = project_row.get("사업설명", "")
    proj_field = project_row.get("분야", "")
    proj_keywords = project_row.get("주요키워드", "")
    proj_ministry = project_row.get("주관부처", "")
    proj_deadline = project_row.get("마감일", "")

    prompt = f"""
당신은 대형 건설사의 사업기획 담당자로서, 정부지원사업 제안서를 작성하는 역할을 맡고 있습니다.
아래 정보를 바탕으로, 해당 부서가 이 사업에 지원하기 위한 제안서 초안을 한국어로 작성하세요.

[부서 정보]
- 부서명: {dept_name}
- 핵심역량: {dept_core}
- 관심 지원분야: {dept_interest}
- 검색 키워드: {", ".join(dept_keywords) if isinstance(dept_keywords, list) else dept_keywords}
- 참여 가능 역할: {dept_role}
- 최근 수행사업 예시: {dept_recent}

[사업공고 정보]
- 사업명: {proj_title}
- 주관부처: {proj_ministry}
- 분야: {proj_field}
- 마감일: {proj_deadline}
- 주요 키워드: {proj_keywords}
- 사업 설명: {proj_desc}

[작성 요구사항]
1. 전체 분량은 A4 기준 1페이지 정도 분량으로 작성합니다.
2. 아래와 같은 섹션 구조를 따라 주세요.
   1) 사업 개요 요약
   2) 우리 부서의 참여 배경 및 필요성
   3) 우리 부서의 강점 및 차별화 포인트
   4) 수행 내용 및 추진 전략 (간단한 단계 구조)
   5) 기대 효과 (정량/정성적 효과 위주)
3. 실제 공공기관에 제출할 수 있을 만큼 자연스럽고 격식 있는 문체로 작성하세요.
4. 글머리표를 적절히 활용해 가독성을 높여 주세요.

이제 위 조건을 만족하는 제안서 초안을 작성해 주세요.
"""
    return prompt

# ==== Streamlit UI 시작 ====
st.set_page_config(
    page_title="정부지원사업 추천 & 제안서 작성 AI Agent",
    layout="wide",
)

st.title("정부지원사업 추천 및 제안서 작성 AI Agent (베타)")
st.write("먼저 **부서 프로필**과 **사업공고 API 메타데이터**, 그리고 **부서별 검색 키워드**를 준비합니다.")

# ==== 데이터 로딩 ====
dept_df = load_department_profiles()
api_df = load_api_sources()
dept_df = build_department_keywords(dept_df)
projects_df = load_sample_projects()
llm = get_llm()

# ---- 사이드바: 부서 선택 ----
st.sidebar.title("🔧 설정 패널")

# --- 1) 부서 선택 ---
st.sidebar.subheader("1. 부서 선택")
dept_names = dept_df["부서명"].dropna().tolist()
selected_dept = st.sidebar.selectbox("정부사업을 추천받을 부서를 선택하세요", dept_names)
st.sidebar.caption("※ 부서별 역량/관심 키워드를 기반으로 사업을 추천합니다.")

dept_row = dept_df[dept_df["부서명"] == selected_dept].iloc[0]
dept_keywords = dept_row.get("검색키워드", [])

st.sidebar.markdown("---")

# --- 2) 추천 설정 ---
st.sidebar.subheader("2. 추천 옵션 설정")
top_n = st.sidebar.slider(
    "추천할 사업 개수 (TOP N)",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
)
st.sidebar.caption("※ 점수 기준 상위 N개만 추천 리스트에 표시합니다.")

# 점수 계산
scored_projects_df = score_projects_for_department(dept_keywords, projects_df)
top_scored = scored_projects_df.head(top_n)

st.sidebar.markdown("---")

# --- 3) 제안서 대상 사업 선택 ---
st.sidebar.subheader("3. 제안서 생성 대상 사업 선택")

project_options = [
    f"{row['공고ID']} - {row['사업명']}"
    for _, row in top_scored.iterrows()
]

if project_options:
    selected_project_label = st.sidebar.selectbox(
        "제안서를 생성할 사업을 선택하세요",
        project_options,
    )
    selected_project_id = selected_project_label.split(" - ")[0]
    project_row = top_scored[top_scored["공고ID"] == selected_project_id].iloc[0]
else:
    selected_project_label = "(추천 결과 없음)"
    selected_project_id = None
    project_row = None

st.sidebar.caption("※ 선택한 사업은 '제안서 초안 생성' 탭에서 활용됩니다.")
    
    

tab1, tab2, tab3, tab4 = st.tabs([
    "1) 부서별 역량/관심분야 + 키워드",
    "2) 사업공고 API 소스 메타데이터",
    "3) 추천용 사업공고 & 매칭 결과",
    "4) 제안서 초안 생성",
])

with tab1:
    st.subheader("1) 부서별 역량 및 검색 키워드")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("#### 📋 전체 부서 프로필 테이블")
        st.dataframe(dept_df, use_container_width=True)

    with col2:
        st.markdown("#### 🔍 선택된 부서 요약")
        st.markdown(f"**부서명:** {dept_row.get('부서명', '')}")
        st.markdown(f"**소속부문:** {dept_row.get('소속부문', '')}")
        st.markdown(f"**핵심역량:** {dept_row.get('핵심역량', '')}")
        st.markdown(f"**관심지원분야:** {dept_row.get('관심지원분야', '')}")
        st.markdown(f"**참여 가능 역할:** {dept_row.get('참여 가능 역할', '')}")

        st.markdown("#### 🔑 검색 키워드")
        st.write(dept_keywords)

        with st.expander("📄 상세 프로필 JSON 보기"):
            st.json({
                "부서명": dept_row.get("부서명", ""),
                "소속부문": dept_row.get("소속부문", ""),
                "핵심역량": dept_row.get("핵심역량", ""),
                "관심지원분야": dept_row.get("관심지원분야", ""),
                "주요키워드": dept_row.get("주요키워드", ""),
                "지원사업 형태 선호": dept_row.get("지원사업 형태 선호", ""),
                "참여 가능 역할": dept_row.get("참여 가능 역할", ""),
                "관심지역": dept_row.get("관심지역", ""),
                "예산 선호규모": dept_row.get("예산 선호규모", ""),
                "최근수행사업 예시": dept_row.get("최근수행사업 예시", ""),
                "제외항목": dept_row.get("제외항목", ""),
                "검색키워드": dept_row.get("검색키워드", []),
            })

with tab2:
    st.subheader("사업공고 API / 크롤링 소스 메타데이터")
    st.dataframe(api_df, use_container_width=True)

with tab3:
    st.subheader("3) 추천용 사업공고 & 매칭 결과")

    # 상단 요약
    total_cnt = len(projects_df)
    matched_cnt = (scored_projects_df["매칭점수"] > 0).sum()
    st.markdown(
        f"- 전체 후보 사업 수: **{total_cnt}개**  \n"
        f"- 이 부서와 키워드가 1개 이상 매칭된 사업: **{matched_cnt}개**"
    )

    st.markdown("### 📊 추천 점수 상위 리스트 (Top N)")
    filtered = scored_projects_df.copy()

    st.dataframe(
        filtered.head(top_n)[
            ["공고ID", "사업명", "주관부처", "분야", "마감일", "매칭점수", "매칭키워드"]
        ],
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("### 📦 선택된 제안 대상 사업 상세")

    if project_row is not None:
        st.markdown(f"**[{project_row.get('공고ID', '')}] {project_row.get('사업명', '')}**")
        st.markdown(f"- 주관부처: {project_row.get('주관부처', '')}")
        st.markdown(f"- 분야: {project_row.get('분야', '')}")
        st.markdown(f"- 마감일: {project_row.get('마감일', '')}")
        st.markdown(f"- 주요 키워드: {project_row.get('주요키워드', '')}")
        st.markdown(f"- 매칭 키워드: {project_row.get('매칭키워드', [])}")
        st.markdown(f"- 공고 링크: {project_row.get('공고링크', '')}")

        st.info("ℹ️ 이 사업을 대상으로 한 제안서 초안은 **[4) 제안서 초안 생성] 탭**에서 만들 수 있습니다.")
    else:
        st.info("추천 결과가 없거나, 제안서 대상으로 선택된 사업이 없습니다.")
        
with tab4:
    st.subheader("4) 제안서 초안 생성")

    if llm is None:
        st.error("LLM이 초기화되지 않았습니다. .env에 OPENAI_API_KEY, LLM_BASE_URL을 설정해 주세요.")
    elif project_row is None:
        st.info("제안서 생성을 위해 먼저 사이드바에서 사업을 선택해 주세요.")
    else:
        st.markdown("#### ✨ 생성 대상 정보 요약")
        st.markdown(f"- **부서:** {dept_row.get('부서명', '')}")
        st.markdown(f"- **사업:** {project_row.get('사업명', '')}")
        st.markdown(f"- **주관부처:** {project_row.get('주관부처', '')}")
        st.markdown(f"- **마감일:** {project_row.get('마감일', '')}")

        st.markdown("---")

        # 옵션: 제안서 스타일 선택 (지금은 prompt에만 반영하거나 나중에 활용)
        style = st.radio(
            "작성 스타일 선택",
            ["기본(격식 있는 보고서)", "조금 더 간결하게", "요약본(짧게)"],
            index=0,
            horizontal=True,
        )

        if st.button("🚀 제안서 초안 생성하기"):
            with st.spinner("제안서 초안을 생성하는 중입니다..."):
                base_prompt = build_proposal_prompt(dept_row, project_row)

                # 스타일 옵션에 따라 프롬프트 살짝 조정
                if style == "조금 더 간결하게":
                    base_prompt += "\n추가 지시사항: 전체 분량을 약간 줄이고, 문장을 더 간결하게 작성해 주세요.\n"
                elif style == "요약본(짧게)":
                    base_prompt += "\n추가 지시사항: A4 1/2 페이지 이내 분량으로, 핵심 내용만 요약해서 작성해 주세요.\n"

                response = llm.invoke(base_prompt)
                proposal_text = response.content if hasattr(response, "content") else str(response)

            st.markdown("### 📄 생성된 제안서 초안")
            st.markdown(proposal_text)

            with st.expander("📋 원문 복사용 텍스트"):
                st.text_area(
                    "아래 내용을 복사하여 워드/한글에 붙여넣어 사용하세요.",
                    proposal_text,
                    height=400,
                )