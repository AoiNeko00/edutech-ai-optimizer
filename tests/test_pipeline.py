"""OptimizationPipeline 통합 테스트(integration test) — 캐시, 예산, 라우팅, 컨텍스트 압축을 검증한다."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from api.pipeline import OptimizationPipeline, PipelineRequest


def _make_request(
    user_prompt: str = "파이썬이 뭐야?",
    request_type: str = "factual_qa",
    user_id: str = "user_test",
    session_id: str = "sess_001",
    user_prompt_tokens: int = 50,
    context_tokens: int = 0,
    expected_generation_tokens: int = 200,
) -> PipelineRequest:
    """테스트용 PipelineRequest를 생성하는 팩토리(factory) 함수이다."""
    return PipelineRequest(
        user_id=user_id,
        session_id=session_id,
        request_type=request_type,
        user_prompt=user_prompt,
        user_prompt_tokens=user_prompt_tokens,
        context_tokens=context_tokens,
        expected_generation_tokens=expected_generation_tokens,
    )


def test_cache_hit_returns_cached():
    """동일 질문을 두 번 요청하면 두 번째는 캐시(cache) 히트가 되는지 검증한다."""
    pipeline = OptimizationPipeline()

    req = _make_request(user_prompt="머신러닝이 뭐야?")

    # 첫 번째 요청 — 캐시 미스(miss)
    first = pipeline.process(req)
    assert first.cache_hit is False

    # 두 번째 동일 요청 — 캐시 히트(hit)
    second = pipeline.process(req)
    assert second.cache_hit is True
    assert second.cost_usd == 0.0
    assert second.model_used == "cache"


def test_budget_exceeded_downgrades_model():
    """예산(budget) 초과 시 gpt-4o-mini로 강제 다운그레이드(downgrade)되는지 검증한다."""
    # 예산을 매우 작게 설정하여 첫 요청에서 초과되도록 만든다
    pipeline = OptimizationPipeline(budget_per_user=0.000001)

    # 첫 요청으로 예산을 소진한다
    warmup = _make_request(
        user_prompt="예산 소진용 질문",
        user_id="budget_user",
        session_id="sess_budget",
    )
    pipeline.process(warmup)

    # 예산이 이미 소진된 상태에서 두 번째 요청
    req = _make_request(
        user_prompt="예산 초과 후 질문",
        request_type="adaptive_lesson",   # COMPLEX → 원래 gpt-4o 대상
        user_id="budget_user",
        session_id="sess_budget_2",
        user_prompt_tokens=50,
    )
    resp = pipeline.process(req)

    # 예산 초과 시 gpt-4o-mini 강제 전환을 검증한다
    assert resp.model_used == "gpt-4o-mini"
    assert "[Router] 예산 초과 → 강제 gpt-4o-mini" in " ".join(resp.processing_steps)


def test_complex_request_routes_to_4o():
    """복잡(complex) 요청이 gpt-4o로 라우팅(routing)되는지 검증한다."""
    pipeline = OptimizationPipeline(budget_per_user=10.0)

    # adaptive_lesson 은 COMPLEX → gpt-4o 배정
    req = _make_request(
        user_prompt="심화 적응형 수업을 설계해줘",
        request_type="adaptive_lesson",
        user_id="user_complex",
        session_id="sess_complex",
        user_prompt_tokens=50,
    )
    resp = pipeline.process(req)

    assert resp.model_used == "gpt-4o"
    assert resp.cache_hit is False


def test_context_compression_reduces_tokens():
    """긴 대화 히스토리가 압축(compression)되어 절감 토큰이 발생하는지 검증한다."""
    # max_context_tokens를 작게 설정하여 압축이 쉽게 발생하도록 만든다
    pipeline = OptimizationPipeline(
        budget_per_user=10.0,
        max_context_tokens=500,
    )
    session_id = "sess_compress"
    user_id = "user_compress"

    # 여러 번 요청을 보내어 컨텍스트를 충분히 축적한다
    for i in range(8):
        req = _make_request(
            user_prompt=f"질문 번호 {i}: " + "긴 컨텍스트 " * 10,
            user_id=user_id,
            session_id=session_id,
            user_prompt_tokens=80,
            context_tokens=100 * i,
        )
        pipeline.process(req)

    # 마지막 응답에서 압축 결과를 확인한다
    final_req = _make_request(
        user_prompt="최종 질문",
        user_id=user_id,
        session_id=session_id,
        user_prompt_tokens=20,
        context_tokens=500,
    )
    resp = pipeline.process(final_req)

    # processing_steps 에서 [Context] 레이어 정보 추출
    compress_steps = [s for s in resp.processing_steps if "[Context]" in s]
    assert len(compress_steps) == 1
    compression_info = compress_steps[0]

    # 압축이 1회 이상 발생했는지 확인한다 ("압축: N회" 패턴)
    assert "압축:" in compression_info
    compression_count = int(
        compression_info.split("압축:")[1].split("회")[0].strip()
    )
    assert compression_count >= 1

    # 절감 토큰이 양수인지 확인한다
    savings_tokens = int(
        compression_info.split("절감:")[1].split("tok")[0].strip()
    )
    assert savings_tokens > 0


def test_asset_resolution_for_code_request():
    """코드 관련 요청 시 사전 생성 에셋(asset)이 매칭되는지 검증한다."""
    pipeline = OptimizationPipeline()

    req = _make_request(
        user_prompt="버블 정렬 코드 구현 예제를 보여줘",
        request_type="content_generation",
    )
    resp = pipeline.process(req)

    assert len(resp.assets) >= 1
    assert any(a["type"] == "code" for a in resp.assets)
    assert all(a["cost_usd"] == 0.0 for a in resp.assets)
    assert "[Asset]" in " ".join(resp.processing_steps)


def test_content_generation_gets_default_diagram():
    """content_generation 요청에 키워드가 없어도 기본 다이어그램(diagram) 에셋이 첨부되는지 검증한다."""
    pipeline = OptimizationPipeline()

    req = _make_request(
        user_prompt="미적분 기초를 설명해줘",
        request_type="content_generation",
    )
    resp = pipeline.process(req)

    assert len(resp.assets) >= 1
    assert any(a["type"] == "diagram" for a in resp.assets)


def test_text_only_request_has_empty_assets():
    """텍스트 전용 요청(quick_check)에는 에셋이 없는지 검증한다."""
    pipeline = OptimizationPipeline()

    req = _make_request(
        user_prompt="파이썬이 뭐야?",
        request_type="quick_check",
    )
    resp = pipeline.process(req)

    assert resp.assets == []
    assert "[Asset] 해당 에셋 없음" in " ".join(resp.processing_steps)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS: {name}")
    print("pipeline: 전체 테스트 통과")
