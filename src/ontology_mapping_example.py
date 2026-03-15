"""
기업 교육 추천을 위한 온톨로지 매핑 예제

온톨로지(Ontology): 개념 간의 관계를 정의한 지식 체계
- 기업 속성 → 교육 니즈 → 교육 패키지로 연결
"""

# ============================================================
# 1. 온톨로지 정의 (Ontology Definition)
# ============================================================

# 업종(industry) 온톨로지 — 업종별 핵심 역량 매핑
INDUSTRY_ONTOLOGY = {
    "IT/소프트웨어": {
        "core_skills": ["프로그래밍", "클라우드", "보안", "데이터분석"],
        "compliance": ["개인정보보호", "정보보안"],
        "trends": ["AI/ML", "DevOps", "마이크로서비스"],
    },
    "제조업": {
        "core_skills": ["품질관리", "생산관리", "안전관리", "SCM"],
        "compliance": ["산업안전", "환경규제", "ISO인증"],
        "trends": ["스마트팩토리", "디지털트윈", "ESG"],
    },
    "금융/보험": {
        "core_skills": ["리스크관리", "재무분석", "고객상담", "규제준수"],
        "compliance": ["자금세탁방지", "금융소비자보호", "내부통제"],
        "trends": ["핀테크", "마이데이터", "AI심사"],
    },
    "유통/커머스": {
        "core_skills": ["MD기획", "CRM", "물류관리", "데이터마케팅"],
        "compliance": ["소비자보호", "전자상거래법"],
        "trends": ["옴니채널", "라이브커머스", "개인화추천"],
    },
}

# 규모(scale) 온톨로지 — 규모별 교육 특성 매핑
SCALE_ONTOLOGY = {
    "스타트업": {  # 50인 미만
        "style": ["실무중심", "속성과정", "온라인"],
        "needs": ["멀티역할수행", "빠른적용", "비용효율"],
        "budget_tier": "basic",
    },
    "중소기업": {  # 50-299인
        "style": ["혼합학습", "분기별집합교육", "OJT"],
        "needs": ["체계화", "직무전문성", "리더십기초"],
        "budget_tier": "standard",
    },
    "중견기업": {  # 300-999인
        "style": ["LMS기반", "계층별교육", "외부위탁"],
        "needs": ["승진연계", "글로벌역량", "조직문화"],
        "budget_tier": "premium",
    },
    "대기업": {  # 1000인 이상
        "style": ["사내대학", "해외연수", "임원코칭"],
        "needs": ["리더십파이프라인", "DT전환", "ESG경영"],
        "budget_tier": "enterprise",
    },
}

# 직급/연차(seniority) 온톨로지 — 계층별 교육 니즈 매핑
SENIORITY_ONTOLOGY = {
    "신입": {
        "focus": ["직무기초", "조직적응", "비즈니스매너"],
        "depth": "입문",
        "duration_preference": "단기집중",
    },
    "주니어": {  # 2-4년차
        "focus": ["직무심화", "문제해결", "협업스킬"],
        "depth": "초중급",
        "duration_preference": "분기별",
    },
    "시니어": {  # 5-9년차
        "focus": ["전문성강화", "프로젝트리딩", "후배육성"],
        "depth": "중고급",
        "duration_preference": "선택형",
    },
    "리더": {  # 팀장급
        "focus": ["리더십", "성과관리", "조직운영", "전략사고"],
        "depth": "고급",
        "duration_preference": "워크숍형",
    },
    "임원": {
        "focus": ["경영전략", "변화관리", "비전수립"],
        "depth": "최고위",
        "duration_preference": "1:1코칭",
    },
}


# ============================================================
# 2. 교육 패키지 카탈로그 (Training Catalog)
# ============================================================

TRAINING_CATALOG = {
    "TRN-001": {
        "name": "AI/데이터 리터러시 입문",
        "tags": ["AI/ML", "데이터분석"],
        "seniority": ["신입", "주니어"],
        "duration": "16시간",
        "format": "온라인",
        "budget_tier": ["basic", "standard", "premium", "enterprise"],
    },
    "TRN-002": {
        "name": "스마트팩토리 실무 과정",
        "tags": ["스마트팩토리", "생산관리", "품질관리"],
        "seniority": ["주니어", "시니어"],
        "duration": "40시간",
        "format": "혼합학습",
        "budget_tier": ["standard", "premium", "enterprise"],
    },
    "TRN-003": {
        "name": "개인정보보호 법정의무교육",
        "tags": ["개인정보보호", "정보보안"],
        "seniority": ["신입", "주니어", "시니어", "리더", "임원"],
        "duration": "4시간",
        "format": "온라인",
        "budget_tier": ["basic", "standard", "premium", "enterprise"],
    },
    "TRN-004": {
        "name": "디지털 전환 리더십",
        "tags": ["DT전환", "변화관리", "리더십"],
        "seniority": ["리더", "임원"],
        "duration": "24시간",
        "format": "워크숍형",
        "budget_tier": ["premium", "enterprise"],
    },
    "TRN-005": {
        "name": "핀테크 트렌드와 실무",
        "tags": ["핀테크", "리스크관리", "AI심사"],
        "seniority": ["주니어", "시니어"],
        "duration": "32시간",
        "format": "혼합학습",
        "budget_tier": ["standard", "premium", "enterprise"],
    },
    "TRN-006": {
        "name": "ESG 경영 전략 과정",
        "tags": ["ESG", "ESG경영", "환경규제"],
        "seniority": ["리더", "임원"],
        "duration": "16시간",
        "format": "워크숍형",
        "budget_tier": ["premium", "enterprise"],
    },
    "TRN-007": {
        "name": "옴니채널 마케팅 실전",
        "tags": ["옴니채널", "CRM", "데이터마케팅", "개인화추천"],
        "seniority": ["주니어", "시니어"],
        "duration": "24시간",
        "format": "혼합학습",
        "budget_tier": ["standard", "premium", "enterprise"],
    },
    "TRN-008": {
        "name": "신입사원 온보딩 패키지",
        "tags": ["직무기초", "조직적응", "비즈니스매너"],
        "seniority": ["신입"],
        "duration": "40시간",
        "format": "혼합학습",
        "budget_tier": ["basic", "standard", "premium", "enterprise"],
    },
}


# ============================================================
# 3. 추천 엔진 (Recommendation Engine)
# ============================================================

def extract_needs(company: dict) -> dict:
    """기업 속성에서 교육 니즈(needs)를 온톨로지 기반으로 추출한다."""
    industry = INDUSTRY_ONTOLOGY.get(company["industry"], {})
    scale = SCALE_ONTOLOGY.get(company["scale"], {})

    # 관련 태그(tag) 수집 — 업종의 핵심역량 + 법정교육 + 트렌드
    relevant_tags = set()
    relevant_tags.update(industry.get("core_skills", []))
    relevant_tags.update(industry.get("compliance", []))
    relevant_tags.update(industry.get("trends", []))

    # 규모별 니즈(needs) 추가
    relevant_tags.update(scale.get("needs", []))

    return {
        "tags": relevant_tags,
        "budget_tier": scale.get("budget_tier", "standard"),
        "style": scale.get("style", []),
        "seniority_distribution": company.get("seniority_distribution", {}),
    }


def score_training(training: dict, needs: dict) -> float:
    """교육 과정과 기업 니즈 간의 적합도 점수(relevance score)를 계산한다."""
    score = 0.0

    # 태그 매칭 점수 (tag matching)
    training_tags = set(training["tags"])
    matched_tags = training_tags & needs["tags"]
    if not matched_tags:
        return 0.0  # 관련 태그가 없으면 추천 제외
    score += len(matched_tags) * 2.0

    # 예산 등급 매칭 (budget tier)
    if needs["budget_tier"] in training["budget_tier"]:
        score += 1.0

    # 대상 직급 매칭 (seniority matching)
    for seniority, ratio in needs["seniority_distribution"].items():
        if seniority in training["seniority"]:
            score += ratio * 3.0  # 비율이 높은 직급에 가중치(weight)

    return round(score, 2)


def recommend(company: dict, top_n: int = 5) -> list[dict]:
    """기업 정보를 입력받아 맞춤 교육 패키지를 추천한다."""
    needs = extract_needs(company)

    scored = []
    for code, training in TRAINING_CATALOG.items():
        s = score_training(training, needs)
        if s > 0:
            scored.append({
                "code": code,
                "name": training["name"],
                "score": s,
                "matched_reason": list(set(training["tags"]) & needs["tags"]),
                "format": training["format"],
                "duration": training["duration"],
            })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_n]


# ============================================================
# 4. 실행 예제 (Demo)
# ============================================================

if __name__ == "__main__":
    # 예시 기업 프로필
    companies = [
        {
            "name": "A전자 (대기업 제조)",
            "industry": "제조업",
            "scale": "대기업",
            "employee_count": 5000,
            "seniority_distribution": {
                "신입": 0.15,
                "주니어": 0.30,
                "시니어": 0.30,
                "리더": 0.15,
                "임원": 0.10,
            },
        },
        {
            "name": "B핀테크 (스타트업 금융)",
            "industry": "금융/보험",
            "scale": "스타트업",
            "employee_count": 30,
            "seniority_distribution": {
                "신입": 0.20,
                "주니어": 0.50,
                "시니어": 0.25,
                "리더": 0.05,
            },
        },
        {
            "name": "C커머스 (중견기업 유통)",
            "industry": "유통/커머스",
            "scale": "중견기업",
            "employee_count": 500,
            "seniority_distribution": {
                "신입": 0.10,
                "주니어": 0.35,
                "시니어": 0.30,
                "리더": 0.15,
                "임원": 0.10,
            },
        },
    ]

    for company in companies:
        print(f"\n{'='*60}")
        print(f"기업: {company['name']}")
        print(f"업종: {company['industry']} | 규모: {company['scale']} | 인원: {company['employee_count']}명")
        print(f"{'='*60}")

        results = recommend(company)

        if not results:
            print("  추천 교육이 없습니다.")
            continue

        for i, r in enumerate(results, 1):
            print(f"\n  [{i}위] {r['name']} (적합도: {r['score']})")
            print(f"      매칭 사유: {', '.join(r['matched_reason'])}")
            print(f"      형식: {r['format']} | 기간: {r['duration']}")
