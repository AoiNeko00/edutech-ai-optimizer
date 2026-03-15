"""ModelRouter 핵심 기능을 테스트한다 — 복잡도(complexity) 분류 및 비용 계산을 검증한다."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from optimization.model_router import ModelRouter, Complexity

router = ModelRouter()  # complex_threshold=200 (기본값)


def test_simple_classification():
    """단순 요청(simple request)이 SIMPLE로 분류되는지 검증한다."""
    assert router.classify("quick_check", 50) == Complexity.SIMPLE
    assert router.classify("factual_qa", 100) == Complexity.SIMPLE


def test_complex_classification():
    """강제 복잡 유형(force complex)이 COMPLEX로 분류되는지 검증한다."""
    assert router.classify("adaptive_lesson", 10) == Complexity.COMPLEX
    assert router.classify("multi_step_reasoning", 50) == Complexity.COMPLEX


def test_boundary_prompt_length():
    """경계값(boundary) threshold=200에서 복잡도 상향이 올바르게 작동하는지 검증한다."""
    # 200 이하이면 상향이 일어나지 않는다
    assert router.classify("quick_check", 200) == Complexity.SIMPLE
    # 201 → SIMPLE→MEDIUM 상향
    assert router.classify("quick_check", 201) == Complexity.MEDIUM
    # MEDIUM + 긴 프롬프트 → COMPLEX 상향
    assert router.classify("content_generation", 201) == Complexity.COMPLEX


def test_context_tokens_upgrade():
    """컨텍스트(context) 토큰이 3000 초과일 때 SIMPLE에서 MEDIUM으로 상향되는지 검증한다."""
    assert router.classify("quiz_generation", 50, context_tokens=3001) == Complexity.MEDIUM
    # MEDIUM은 context_tokens로 상향되지 않는다 (규칙에 없음)
    assert router.classify("content_generation", 50, context_tokens=5000) == Complexity.MEDIUM


def test_unknown_request_type():
    """미등록 request_type이 기본값 MEDIUM으로 분류되는지 검증한다."""
    assert router.classify("unknown_type", 50) == Complexity.MEDIUM


def test_route_cost_calculation():
    """route() 메서드의 비용 계산(cost calculation)이 정확한지 검증한다."""
    decision = router.route("quick_check", 100, context_tokens=0, generation_tokens=500)
    assert decision.model == "gpt-4o-mini"
    assert decision.complexity == Complexity.SIMPLE
    # 비용 수식 검증: input=100tok, output=500tok
    expected_new = 100 * 0.15 / 1e6 + 500 * 0.60 / 1e6
    expected_old = 100 * 30.0 / 1e6 + 500 * 60.0 / 1e6
    assert abs(decision.estimated_cost_usd - round(expected_new, 6)) < 1e-9
    assert abs(decision.original_cost_usd - round(expected_old, 6)) < 1e-9
    assert decision.savings_pct > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS: {name}")
    print("model_router: 전체 테스트 통과")
