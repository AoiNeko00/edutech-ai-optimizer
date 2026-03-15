"""
이해도 평가기(Comprehension Evaluator) 모듈:
학습자의 실제 이해도(comprehension)를 다층적으로 평가하고,
적응형(adaptive) 난이도를 조정한다.

핵심 인사이트(insight): 현재 시스템은 빠른 응답 = 이해로 간주하지만,
데이터 분석 결과 quick 학습자의 completion_rate는 0.33(33%)로 낮다.
빠르게 답한 사용자가 실제로 이해했는지 검증이 필요하다.

사용자 세그먼트(segment)별 차등 전략:
- deep 학습자(비용 $42/월): 높은 만족도(4.83), 높은 완료율(0.97) → 비용 가치가 있다
- quick 학습자(비용 $0.19/월): 낮은 완료율(0.33) → 이해도 의심, 추가 검증이 필요하다
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DifficultyLevel(Enum):
    """학습 콘텐츠의 난이도(difficulty) 수준을 나타낸다."""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class ComprehensionLevel(Enum):
    """학습자의 이해도(comprehension) 수준을 나타낸다."""
    NOT_ASSESSED = "not_assessed"
    # 추가 설명이 필요한 수준이다
    LOW = "low"
    # 기본 이해를 갖추었으며 심화가 가능한 수준이다
    MODERATE = "moderate"
    # 완전히 이해하여 다음 단계로 진행 가능한 수준이다
    HIGH = "high"


@dataclass
class ResponseAnalysis:
    """사용자 응답의 분석 결과를 담는다."""
    response_time_seconds: float
    # 답변 길이를 토큰(token) 수로 나타낸다
    answer_length: int
    # 핵심 키워드(keyword) 중 실제 포함된 수
    keywords_matched: int
    # 전체 핵심 키워드 수
    total_keywords: int
    # 복사 붙여넣기(copy-paste) 의심 여부
    is_copy_paste: bool


@dataclass
class ComprehensionResult:
    """이해도 평가 결과를 담는다."""
    level: ComprehensionLevel
    # 판정 신뢰도(confidence)를 0~1 범위로 나타낸다
    confidence: float
    suggested_difficulty: DifficultyLevel
    # 후속 조치(follow-up action) 권고 문구
    follow_up_action: str
    # 판정 근거(reasoning)를 문자열로 나타낸다
    reasoning: str


@dataclass
class LearnerProfile:
    """학습자 프로필(profile)을 관리하며, 장기 학습 효과를 추적한다."""
    user_id: str
    current_difficulty: DifficultyLevel = DifficultyLevel.BEGINNER
    correct_streak: int = 0
    wrong_streak: int = 0
    total_assessments: int = 0
    comprehension_history: list[ComprehensionLevel] = field(default_factory=list)
    # 주제별 숙달도(mastery)를 0~1 범위로 추적한다
    topic_mastery: dict[str, float] = field(default_factory=dict)

    @property
    def avg_comprehension(self) -> float:
        """최근 10회 평가의 평균 이해도 점수를 반환한다."""
        if not self.comprehension_history:
            return 0.0
        level_scores = {
            ComprehensionLevel.LOW: 0.25,
            ComprehensionLevel.MODERATE: 0.6,
            ComprehensionLevel.HIGH: 1.0,
            ComprehensionLevel.NOT_ASSESSED: 0.0,
        }
        scores = [level_scores.get(h, 0) for h in self.comprehension_history[-10:]]
        return sum(scores) / len(scores)


class ComprehensionEvaluator:
    """
    다층 이해도 평가기.

    핵심 원칙: "빠른 응답 ≠ 이해"

    평가 전략:
    1. 응답 시간 분석 — 너무 빠르면 이해 의심 (찍기, 복붙)
    2. 키워드 커버리지 — 핵심 개념어 포함 여부
    3. 답변 품질 — 길이, 구조, 논리성
    4. 일관성 검증 — 유사 문제 반복 시 일관성 확인
    """

    def __init__(
        self,
        min_response_time_seconds: float = 3.0,
        fast_response_penalty: float = 0.3,
        keyword_weight: float = 0.4,
        time_weight: float = 0.3,
        length_weight: float = 0.3,
    ):
        # 최소 응답 시간(minimum response time) — 이보다 빠르면 찍기를 의심한다
        self.min_response_time = min_response_time_seconds
        self.fast_penalty = fast_response_penalty
        self.keyword_weight = keyword_weight
        self.time_weight = time_weight
        self.length_weight = length_weight

        # 학습자 프로필 저장소
        self.profiles: dict[str, LearnerProfile] = {}

    def _get_profile(self, user_id: str) -> LearnerProfile:
        """학습자 프로필을 조회하거나, 없으면 새로 생성하여 반환한다."""
        if user_id not in self.profiles:
            self.profiles[user_id] = LearnerProfile(user_id=user_id)
        return self.profiles[user_id]

    def evaluate(
        self,
        user_id: str,
        response_analysis: ResponseAnalysis,
        topic: str = "general",
    ) -> ComprehensionResult:
        """
        학습자의 이해도를 평가한다.

        3가지 신호(signal)를 가중 합산하여 종합 판정한다:
        1. 응답 시간 신호 (time_score)
        2. 키워드 매칭 신호 (keyword_score)
        3. 답변 길이 신호 (length_score)

        Args:
            user_id: 학습자 고유 ID를 지정한다.
            response_analysis: 응답 분석 결과를 전달한다.
            topic: 평가 주제를 지정한다.

        Returns:
            이해도 평가 결과를 ComprehensionResult로 반환한다.
        """
        profile = self._get_profile(user_id)
        ra = response_analysis

        # 1. 응답 시간 점수(time score) 산출
        if ra.response_time_seconds < self.min_response_time:
            time_score = self.fast_penalty
            time_reason = f"응답 {ra.response_time_seconds:.1f}초 (최소 {self.min_response_time}초 미만 → 찍기 의심)"
        elif ra.response_time_seconds > 120:
            time_score = 0.5
            time_reason = f"응답 {ra.response_time_seconds:.0f}초 (과도한 시간 → 어려움 겪는 중)"
        else:
            time_score = min(1.0, ra.response_time_seconds / 30.0)
            time_reason = f"응답 {ra.response_time_seconds:.1f}초 (적정)"

        # 2. 키워드 커버리지(keyword coverage) 점수 산출
        if ra.total_keywords > 0:
            keyword_score = ra.keywords_matched / ra.total_keywords
            keyword_reason = f"키워드 {ra.keywords_matched}/{ra.total_keywords} 매칭"
        else:
            keyword_score = 0.5
            keyword_reason = "키워드 정보 없음"

        # 3. 답변 길이(length score) 점수 산출
        if ra.answer_length < 10:
            length_score = 0.2
            length_reason = f"답변 {ra.answer_length}토큰 (불충분)"
        elif ra.answer_length > 200:
            length_score = 0.9
            length_reason = f"답변 {ra.answer_length}토큰 (상세)"
        else:
            length_score = 0.3 + (ra.answer_length / 200) * 0.6
            length_reason = f"답변 {ra.answer_length}토큰"

        # 복사 붙여넣기(copy-paste) 감지 시 키워드 점수를 감점한다
        if ra.is_copy_paste:
            keyword_score *= 0.5
            keyword_reason += " (복붙 의심 → 감점)"

        # 가중 합산(weighted sum)으로 종합 점수를 산출한다
        total_score = (
            time_score * self.time_weight
            + keyword_score * self.keyword_weight
            + length_score * self.length_weight
        )

        # 임계값(threshold) 기반 이해도 수준 판정
        if total_score >= 0.7:
            level = ComprehensionLevel.HIGH
        elif total_score >= 0.4:
            level = ComprehensionLevel.MODERATE
        else:
            level = ComprehensionLevel.LOW

        # 학습자 프로필에 평가 결과를 반영한다
        profile.total_assessments += 1
        profile.comprehension_history.append(level)

        if level == ComprehensionLevel.HIGH:
            profile.correct_streak += 1
            profile.wrong_streak = 0
        elif level == ComprehensionLevel.LOW:
            profile.wrong_streak += 1
            profile.correct_streak = 0
        else:
            profile.correct_streak = 0
            profile.wrong_streak = 0

        # 주제별 숙달도(mastery)를 지수이동평균(EMA) 방식으로 갱신한다
        level_to_score = {
            ComprehensionLevel.LOW: 0.25,
            ComprehensionLevel.MODERATE: 0.6,
            ComprehensionLevel.HIGH: 1.0,
        }
        current_mastery = profile.topic_mastery.get(topic, 0.5)
        new_mastery = current_mastery * 0.7 + level_to_score[level] * 0.3
        profile.topic_mastery[topic] = round(new_mastery, 3)

        # 적응형 난이도(adaptive difficulty) 조정
        suggested = self._adjust_difficulty(profile)

        # 이해도 수준에 따른 후속 조치를 결정한다
        follow_up = self._determine_follow_up(level, profile)

        reasoning = f"time={time_score:.2f}({time_reason}), keyword={keyword_score:.2f}({keyword_reason}), length={length_score:.2f}({length_reason}) → total={total_score:.2f}"

        return ComprehensionResult(
            level=level,
            confidence=round(total_score, 3),
            suggested_difficulty=suggested,
            follow_up_action=follow_up,
            reasoning=reasoning,
        )

    def _adjust_difficulty(self, profile: LearnerProfile) -> DifficultyLevel:
        """
        적응형 난이도 조정(adaptive difficulty adjustment)을 수행한다.

        규칙:
        - 3연속 HIGH → 난이도를 상향한다
        - 2연속 LOW → 난이도를 하향한다
        - 그 외 → 현재 수준을 유지한다
        """
        current = profile.current_difficulty

        if profile.correct_streak >= 3:
            if current == DifficultyLevel.BEGINNER:
                profile.current_difficulty = DifficultyLevel.INTERMEDIATE
            elif current == DifficultyLevel.INTERMEDIATE:
                profile.current_difficulty = DifficultyLevel.ADVANCED
            profile.correct_streak = 0

        elif profile.wrong_streak >= 2:
            if current == DifficultyLevel.ADVANCED:
                profile.current_difficulty = DifficultyLevel.INTERMEDIATE
            elif current == DifficultyLevel.INTERMEDIATE:
                profile.current_difficulty = DifficultyLevel.BEGINNER
            profile.wrong_streak = 0

        return profile.current_difficulty

    def _determine_follow_up(
        self,
        level: ComprehensionLevel,
        profile: LearnerProfile,
    ) -> str:
        """이해도 수준에 따른 후속 조치를 결정한다."""
        if level == ComprehensionLevel.LOW:
            return "같은 개념을 다른 방식으로 재설명 (예시/비유 추가)"
        elif level == ComprehensionLevel.MODERATE:
            return "확인 질문으로 이해 심화 (예: '이 개념을 본인만의 말로 설명해보세요')"
        else:  # HIGH
            if profile.correct_streak >= 2:
                return "다음 단계 심화 학습으로 진행"
            return "다른 맥락의 응용 문제 제시"

    def recommend_next_topic(
        self,
        user_id: str,
        available_topics: list[str],
        prerequisites: dict[str, list[str]] | None = None,
    ) -> str | None:
        """학습자의 숙달도 기반으로 다음 학습 토픽을 추천한다.

        선수 토픽의 숙달도(mastery)가 0.7 이상인 토픽 중
        가장 숙달도가 낮은 토픽을 추천한다.

        Args:
            user_id: 학습자 고유 ID
            available_topics: 학습 가능한 토픽 목록
            prerequisites: 토픽별 선수 토픽 딕셔너리 (예: {"loops": ["variables"]})

        Returns:
            추천 토픽 문자열. 추천 불가 시 None을 반환한다.
        """
        profile = self._get_profile(user_id)
        prerequisites = prerequisites or {}

        candidates = []
        for topic in available_topics:
            mastery = profile.topic_mastery.get(topic, 0.0)
            # 이미 숙달(mastery >= 0.8)한 토픽은 제외한다
            if mastery >= 0.8:
                continue
            # 선수 토픽이 모두 숙달(>= 0.7)되었는지 확인한다
            prereqs = prerequisites.get(topic, [])
            if all(profile.topic_mastery.get(p, 0.0) >= 0.7 for p in prereqs):
                candidates.append((topic, mastery))

        if not candidates:
            return None

        # 숙달도가 가장 낮은 토픽을 우선 추천한다
        candidates.sort(key=lambda x: x[1])
        return candidates[0][0]

    def get_learner_report(self, user_id: str) -> dict:
        """학습자의 장기 학습 효과 리포트(report)를 딕셔너리로 생성하여 반환한다."""
        profile = self._get_profile(user_id)
        return {
            "user_id": user_id,
            "total_assessments": profile.total_assessments,
            "current_difficulty": profile.current_difficulty.value,
            "avg_comprehension": round(profile.avg_comprehension, 3),
            "topic_mastery": profile.topic_mastery,
            "recent_trend": [h.value for h in profile.comprehension_history[-5:]],
            "streak": {
                "correct": profile.correct_streak,
                "wrong": profile.wrong_streak,
            },
        }


def demo_evaluation():
    """이해도 평가 시나리오별 데모(demo)를 실행한다."""
    evaluator = ComprehensionEvaluator()

    # 시나리오 1: 빠르게 답한 학습자 (찍기 의심)
    print("=== 시나리오 1: 빠른 응답 (2초) ===")
    result = evaluator.evaluate(
        user_id="u042",
        response_analysis=ResponseAnalysis(
            response_time_seconds=2.0,
            answer_length=5,
            keywords_matched=1,
            total_keywords=4,
            is_copy_paste=False,
        ),
        topic="python_basics",
    )
    print(f"  이해도: {result.level.value}")
    print(f"  신뢰도: {result.confidence}")
    print(f"  후속 조치: {result.follow_up_action}")
    print(f"  근거: {result.reasoning}")

    # 시나리오 2: 충분히 고민한 학습자
    print("\n=== 시나리오 2: 충분한 응답 (25초) ===")
    result = evaluator.evaluate(
        user_id="u089",
        response_analysis=ResponseAnalysis(
            response_time_seconds=25.0,
            answer_length=150,
            keywords_matched=3,
            total_keywords=4,
            is_copy_paste=False,
        ),
        topic="data_structures",
    )
    print(f"  이해도: {result.level.value}")
    print(f"  신뢰도: {result.confidence}")
    print(f"  난이도 조정: {result.suggested_difficulty.value}")
    print(f"  후속 조치: {result.follow_up_action}")

    # 시나리오 3: 연속 정답 → 난이도 상향
    print("\n=== 시나리오 3: 연속 정답 → 난이도 상향 ===")
    for i in range(3):
        result = evaluator.evaluate(
            user_id="u089",
            response_analysis=ResponseAnalysis(
                response_time_seconds=20.0,
                answer_length=120,
                keywords_matched=4,
                total_keywords=4,
                is_copy_paste=False,
            ),
            topic="algorithms",
        )
        print(f"  평가 {i+1}: {result.level.value} → 난이도: {result.suggested_difficulty.value}")

    # 학습자 장기 리포트(report) 출력
    print("\n=== 학습자 장기 리포트 ===")
    report = evaluator.get_learner_report("u089")
    print(f"  총 평가: {report['total_assessments']}")
    print(f"  현재 난이도: {report['current_difficulty']}")
    print(f"  평균 이해도: {report['avg_comprehension']}")
    print(f"  주제별 숙달도: {report['topic_mastery']}")
    print(f"  최근 추세: {report['recent_trend']}")


if __name__ == "__main__":
    demo_evaluation()
