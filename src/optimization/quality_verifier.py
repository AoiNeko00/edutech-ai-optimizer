"""
품질 검증기(Quality Verifier):
모델 다운그레이드 시 콘텐츠 정확도 > 95% 제약을 방어하는 자동 검증 시스템.

5% 랜덤 샘플을 GPT-4o로 평가하여 품질 하한선을 유지한다.
현재는 규칙 기반 시뮬레이션으로 구현하며, 실 운영 시 LLM API 연동으로 전환한다.
"""
import random
from dataclasses import dataclass


@dataclass
class QualityScore:
    """품질 평가 결과를 담는다."""
    accuracy: float      # 사실 정확성(factual accuracy) 0~1.0
    completeness: float  # 완전성(completeness) 0~1.0
    pedagogy: float      # 교육 적합성(pedagogical quality) 0~1.0

    @property
    def overall(self) -> float:
        """종합 점수를 가중 평균(weighted average)으로 산출한다."""
        return self.accuracy * 0.5 + self.completeness * 0.3 + self.pedagogy * 0.2


class QualityVerifier:
    """LLM-as-a-Judge 기반 품질 검증기.

    모델 다운그레이드(GPT-4 → GPT-4o-mini) 후 콘텐츠 정확도 95% 이상을
    유지하는지 자동으로 검증한다.

    Attributes:
        sample_rate: 랜덤 샘플링 비율 (기본 5%)
        quality_threshold: 품질 하한 임계값 (기본 0.8)
        auto_upgrade_threshold: 자동 모델 상향 임계값 (기본 0.6)
    """

    def __init__(
        self,
        sample_rate: float = 0.05,
        quality_threshold: float = 0.8,
        auto_upgrade_threshold: float = 0.6,
    ):
        self.sample_rate = sample_rate
        self.quality_threshold = quality_threshold
        self.auto_upgrade_threshold = auto_upgrade_threshold
        self._scores: list[QualityScore] = []
        self._flagged_types: dict[str, int] = {}

    def should_evaluate(self) -> bool:
        """현재 요청을 샘플링 대상으로 선정할지 결정한다."""
        return random.random() < self.sample_rate

    def evaluate(self, response_text: str, request_type: str, model_used: str) -> QualityScore:
        """응답 품질을 평가한다.

        실 운영 시 GPT-4o에 평가를 요청한다. 현재는 규칙 기반 시뮬레이션이다.

        Args:
            response_text: LLM 응답 텍스트
            request_type: 요청 유형 (content_generation, quick_check 등)
            model_used: 사용된 모델명

        Returns:
            QualityScore 평가 결과
        """
        # 규칙 기반 시뮬레이션: 응답 길이와 모델에 따라 점수를 추정한다
        base_accuracy = 0.95 if "4o" in model_used and "mini" not in model_used else 0.88
        length_bonus = min(len(response_text) / 500, 0.1)

        score = QualityScore(
            accuracy=min(base_accuracy + length_bonus, 1.0),
            completeness=0.85 if len(response_text) > 100 else 0.65,
            pedagogy=0.90 if request_type == "content_generation" else 0.80,
        )

        self._scores.append(score)

        # 품질 하한 위반 시 해당 request_type을 플래그한다
        if score.overall < self.quality_threshold:
            self._flagged_types[request_type] = self._flagged_types.get(request_type, 0) + 1

        return score

    def get_upgrade_recommendations(self) -> list[str]:
        """자동 모델 상향이 필요한 request_type 목록을 반환한다."""
        return [
            rt for rt, count in self._flagged_types.items()
            if count >= 3
        ]

    def get_report(self) -> dict:
        """주간 품질 리포트를 딕셔너리로 반환한다."""
        if not self._scores:
            return {"total_evaluated": 0, "avg_overall": 0.0, "flagged_types": {}}

        return {
            "total_evaluated": len(self._scores),
            "avg_overall": round(sum(s.overall for s in self._scores) / len(self._scores), 3),
            "avg_accuracy": round(sum(s.accuracy for s in self._scores) / len(self._scores), 3),
            "above_threshold_pct": round(
                sum(1 for s in self._scores if s.overall >= self.quality_threshold)
                / len(self._scores) * 100, 1
            ),
            "flagged_types": dict(self._flagged_types),
            "upgrade_recommendations": self.get_upgrade_recommendations(),
        }


if __name__ == "__main__":
    verifier = QualityVerifier(sample_rate=1.0)  # 데모에서는 100% 샘플링

    # 시뮬레이션: 다양한 모델의 응답 품질을 평가한다
    responses = [
        ("GPT-4o-mini로 생성된 파이썬 기초 설명 응답입니다." * 5, "content_generation", "gpt-4o-mini"),
        ("네, 맞습니다.", "quick_check", "gpt-4o-mini"),
        ("GPT-4o로 생성된 상세한 시스템 설계 리뷰입니다." * 10, "content_generation", "gpt-4o"),
    ]

    print("=== 품질 검증 시뮬레이션 ===")
    for text, req_type, model in responses:
        score = verifier.evaluate(text, req_type, model)
        print(f"  [{model}] {req_type}: overall={score.overall:.3f} "
              f"(정확성={score.accuracy:.2f}, 완전성={score.completeness:.2f}, 교육적합성={score.pedagogy:.2f})")

    report = verifier.get_report()
    print(f"\n📋 품질 리포트")
    print(f"  평가 건수: {report['total_evaluated']}")
    print(f"  평균 점수: {report['avg_overall']}")
    print(f"  임계값 이상: {report['above_threshold_pct']}%")
