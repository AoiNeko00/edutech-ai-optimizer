"""
모델 라우터(Model Router): 요청 복잡도에 따라 최적 LLM 모델을 선택한다.

핵심 인사이트: 현재 시스템은 모든 요청에 GPT-4를 사용하고 있으나,
데이터 분석 결과 content_generation(99% 비용)도 복잡도가 다양하다.
단순 요청을 GPT-4o-mini로 전환하면 비용을 50-200x 절감할 수 있다.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Complexity(Enum):
    """요청 복잡도(complexity)를 3단계로 분류한다."""
    # 단순 퀴즈, 팩트 체크, 단답형
    SIMPLE = "simple"
    # 개념 설명, 요약, 기본 피드백
    MEDIUM = "medium"
    # 심화 분석, 멀티스텝 추론, 창의적 생성
    COMPLEX = "complex"


@dataclass
class ModelConfig:
    """LLM 모델의 비용·성능 설정을 담는다.

    Attributes:
        name: 모델 식별자
        input_cost_per_1m: 입력 100만 토큰당 비용(USD)
        output_cost_per_1m: 출력 100만 토큰당 비용(USD)
        max_context: 최대 컨텍스트 윈도우(context window) 크기(토큰)
        avg_latency_ms: 평균 응답 지연(latency, ms)
    """
    name: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    max_context: int
    avg_latency_ms: int


# 모델 가격표(pricing) 2024-2025 기준
MODELS = {
    "gpt-4o-mini": ModelConfig(
        name="gpt-4o-mini",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        max_context=128000,
        avg_latency_ms=500,
    ),
    "gpt-4o": ModelConfig(
        name="gpt-4o",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        max_context=128000,
        avg_latency_ms=1500,
    ),
    "gpt-4": ModelConfig(
        name="gpt-4",
        input_cost_per_1m=30.00,
        output_cost_per_1m=60.00,
        max_context=8192,
        avg_latency_ms=2500,
    ),
}


# 복잡도 판별(classification) 규칙
COMPLEXITY_RULES = {
    "quick_check": Complexity.SIMPLE,
    "quiz_generation": Complexity.SIMPLE,
    "factual_qa": Complexity.SIMPLE,
    "concept_explanation": Complexity.MEDIUM,
    # 기본은 MEDIUM이며, 토큰 수에 따라 상향될 수 있다
    "content_generation": Complexity.MEDIUM,
    "feedback": Complexity.MEDIUM,
    "adaptive_lesson": Complexity.COMPLEX,
    "multi_step_reasoning": Complexity.COMPLEX,
    "creative_content": Complexity.COMPLEX,
}

# 복잡도별 모델 매핑(routing)
ROUTING_TABLE = {
    Complexity.SIMPLE: "gpt-4o-mini",
    Complexity.MEDIUM: "gpt-4o-mini",
    Complexity.COMPLEX: "gpt-4o",
}


@dataclass
class RoutingDecision:
    """라우팅(routing) 결정 결과를 담는다.

    Attributes:
        model: 선택된 모델명
        complexity: 판정된 복잡도
        reason: 라우팅 사유 요약 문자열
        estimated_cost_usd: 선택 모델 기준 예상 비용(USD)
        original_cost_usd: GPT-4 기준 비용(USD)
        savings_pct: 비용 절감률(%)
    """
    model: str
    complexity: Complexity
    reason: str
    estimated_cost_usd: float
    original_cost_usd: float
    savings_pct: float


class ModelRouter:
    """요청 복잡도를 분류하고 최적 모델을 선택하는 라우터(router)이다.

    분류 기준:
        1. 요청 유형(request_type)
        2. 사용자 프롬프트 길이(user_prompt_length)
        3. 예상 출력 토큰 수(expected_output_tokens)
    """

    def __init__(
        self,
        complex_threshold_tokens: int = 200,
        force_complex_types: Optional[list[str]] = None,
    ):
        # 프롬프트 길이 임계값(threshold): 초과 시 복잡도를 상향한다
        self.complex_threshold = complex_threshold_tokens
        # 항상 COMPLEX로 분류할 요청 유형 목록
        self.force_complex = force_complex_types or ["adaptive_lesson", "multi_step_reasoning"]

    def classify(
        self,
        request_type: str,
        user_prompt_length: int,
        context_tokens: int = 0,
    ) -> Complexity:
        """요청의 복잡도를 분류한다.

        Args:
            request_type: 요청 유형 식별자
            user_prompt_length: 사용자 프롬프트 토큰 수
            context_tokens: 누적 컨텍스트 토큰 수

        Returns:
            분류된 Complexity 레벨
        """
        if request_type in self.force_complex:
            return Complexity.COMPLEX

        base = COMPLEXITY_RULES.get(request_type, Complexity.MEDIUM)

        # 프롬프트가 임계값을 초과하면 복잡도를 한 단계 상향한다
        if user_prompt_length > self.complex_threshold:
            if base == Complexity.SIMPLE:
                return Complexity.MEDIUM
            if base == Complexity.MEDIUM:
                return Complexity.COMPLEX

        # 컨텍스트가 3000토큰을 초과하면 장기 대화(conversation)로 판단한다
        if context_tokens > 3000:
            if base == Complexity.SIMPLE:
                return Complexity.MEDIUM

        return base

    def route(
        self,
        request_type: str,
        user_prompt_length: int,
        context_tokens: int,
        generation_tokens: int,
    ) -> RoutingDecision:
        """최적 모델을 선택하고 비용 절감 효과를 계산한다.

        Args:
            request_type: 요청 유형 식별자
            user_prompt_length: 사용자 프롬프트 토큰 수
            context_tokens: 누적 컨텍스트 토큰 수
            generation_tokens: 예상 출력 토큰 수

        Returns:
            모델·비용·절감률을 포함한 RoutingDecision
        """
        complexity = self.classify(request_type, user_prompt_length, context_tokens)
        model_name = ROUTING_TABLE[complexity]
        model = MODELS[model_name]
        gpt4 = MODELS["gpt-4"]

        # 비용 계산(cost calculation)
        total_input = context_tokens + user_prompt_length
        new_cost = (
            total_input * model.input_cost_per_1m / 1_000_000
            + generation_tokens * model.output_cost_per_1m / 1_000_000
        )
        original_cost = (
            total_input * gpt4.input_cost_per_1m / 1_000_000
            + generation_tokens * gpt4.output_cost_per_1m / 1_000_000
        )
        savings = (1 - new_cost / original_cost) * 100 if original_cost > 0 else 0

        return RoutingDecision(
            model=model_name,
            complexity=complexity,
            reason=f"{request_type} (prompt={user_prompt_length}tok) → {complexity.value} → {model_name}",
            estimated_cost_usd=round(new_cost, 6),
            original_cost_usd=round(original_cost, 6),
            savings_pct=round(savings, 1),
        )


def simulate_with_data(logs_path: str = "data/llm_request_logs.xlsx") -> dict:
    """실제 데이터로 모델 라우팅(routing) 절감 효과를 시뮬레이션한다.

    Args:
        logs_path: LLM 요청 로그 엑셀 파일 경로

    Returns:
        총 원본 비용, 최적화 비용, 절감액, 절감률, 상세 내역을 담은 dict
    """
    import pandas as pd

    df = pd.read_excel(logs_path)
    router = ModelRouter()

    total_original = 0.0
    total_new = 0.0
    results = []

    for _, row in df.iterrows():
        decision = router.route(
            request_type=row["request_type"],
            user_prompt_length=row["user_prompt_length"],
            context_tokens=row["context_tokens"],
            generation_tokens=row["generation_tokens"],
        )
        total_original += decision.original_cost_usd
        total_new += decision.estimated_cost_usd
        results.append({
            "request_id": row["request_id"],
            "original_model": row["model_used"],
            "new_model": decision.model,
            "complexity": decision.complexity.value,
            "original_cost": decision.original_cost_usd,
            "new_cost": decision.estimated_cost_usd,
            "savings_pct": decision.savings_pct,
        })

    return {
        "total_original_cost": round(total_original, 4),
        "total_new_cost": round(total_new, 4),
        "total_savings": round(total_original - total_new, 4),
        "savings_pct": round((1 - total_new / total_original) * 100, 1),
        "details": results,
    }


if __name__ == "__main__":
    result = simulate_with_data()
    print(f"=== 모델 라우팅 시뮬레이션 결과 ===")
    print(f"기존 비용 (GPT-4): ${result['total_original_cost']}")
    print(f"최적화 비용:       ${result['total_new_cost']}")
    print(f"절감액:            ${result['total_savings']}")
    print(f"절감률:            {result['savings_pct']}%")
    print(f"\n상세:")
    for d in result["details"][:5]:
        print(f"  {d['request_id']}: {d['original_model']}→{d['new_model']} "
              f"({d['complexity']}) ${d['original_cost']:.4f}→${d['new_cost']:.6f} "
              f"(-{d['savings_pct']}%)")
