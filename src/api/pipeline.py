"""
LLM 비용 최적화 파이프라인(Pipeline):
모든 최적화 레이어를 통합하여 요청을 처리한다.

처리 흐름:
  요청 → 캐시 조회 → 모델 라우팅 → 컨텍스트 관리 → API 호출 → 응답 캐싱 → 비용 기록
"""
from dataclasses import dataclass, field
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optimization.model_router import ModelRouter, MODELS
from optimization.context_manager import ContextWindowManager
from optimization.semantic_cache import SemanticCache
from utils.cost_monitor import CostMonitor

# 사전 생성 에셋(asset) 매칭용 키워드 사전
_ASSET_KEYWORDS: dict[str, list[str]] = {
    "code": ["코드", "구현", "예제", "함수", "알고리즘", "code", "implement", "function"],
    "image": ["그림", "다이어그램", "도식", "시각화", "image", "diagram", "figure"],
    "diagram": ["흐름도", "구조도", "아키텍처", "flowchart", "architecture", "구조"],
}


@dataclass
class PipelineRequest:
    """파이프라인(pipeline) 입력 요청을 나타낸다."""
    user_id: str
    session_id: str
    request_type: str
    user_prompt: str
    user_prompt_tokens: int
    context_tokens: int = 0
    expected_generation_tokens: int = 400
    # 콘텐츠 유형: "text" | "code" | "image" | "mixed"
    content_type: str = "text"


@dataclass
class PipelineResponse:
    """파이프라인 응답

    NOTE: 본 파이프라인은 Data-Driven Simulator로서, content 필드에
    실제 LLM 추론 결과가 아닌 시뮬레이션 마커를 반환한다.
    비용 계산(cost_usd, savings_usd)은 OpenAI 공식 단가 기반 실측치이다.
    """
    content: str
    model_used: str
    cost_usd: float
    # 최적화 미적용 시 비용
    original_cost_usd: float
    savings_usd: float
    cache_hit: bool
    context_tokens_used: int
    processing_steps: list[str]
    # 멀티모달(multimodal) 에셋 참조 목록
    assets: list[dict] = field(default_factory=list)


class OptimizationPipeline:
    """
    Data-Driven Engineering Simulator — Multi-Layer 비용 최적화 파이프라인.

    실제 외부 API 호출 없이, 제공된 베타 테스트 데이터(5종)의 통계를 기반으로
    각 최적화 레이어의 비용 절감 효과를 정량적으로 시뮬레이션한다.
    모델별 단가와 토큰 소비량으로 비용을 계산하며, 네트워크 I/O는 발생하지 않는다.

    레이어 구성:
    1. Budget Check → 예산 초과 시 경량 모델 강제 전환
    2. Semantic Cache → 캐시 히트 시 즉시 반환 (API 호출 0)
    3. Model Router → 요청 복잡도에 따른 최적 모델 선택
    4. Context Manager → 컨텍스트 윈도우 압축
    5. Cost Recording → 비용 기록 및 추적
    """

    def __init__(
        self,
        budget_per_user: float = 0.50,
        total_budget: float = 5000.0,
        max_context_tokens: int = 2000,
        cache_hit_rate_target: float = 0.40,
    ):
        self.router = ModelRouter()
        self.cache = SemanticCache()
        self.monitor = CostMonitor(
            monthly_budget_per_user=budget_per_user,
            total_monthly_budget=total_budget,
        )
        # 세션(session)별 컨텍스트 매니저를 관리한다
        self._context_managers: dict[str, ContextWindowManager] = {}
        self.max_context_tokens = max_context_tokens

    def _get_context_manager(self, session_id: str) -> ContextWindowManager:
        """세션별 컨텍스트 매니저를 반환한다."""
        if session_id not in self._context_managers:
            self._context_managers[session_id] = ContextWindowManager(
                max_context_tokens=self.max_context_tokens,
            )
        return self._context_managers[session_id]

    def _resolve_assets(self, request_type: str, user_prompt: str) -> list[dict]:
        """사전 생성된 멀티모달(multimodal) 에셋을 검색한다 (Data-Driven Simulator).

        실 운영 환경에서는 Vector DB(pgvector) + CDN 검색으로 대체된다.
        현재는 키워드(keyword) 매칭으로 에셋 존재 여부를 시뮬레이션한다.

        반환값:
            매칭된 에셋 목록. 각 에셋은 type, source, topic, cost_usd 키를 갖는다.
        """
        assets: list[dict] = []
        prompt_lower = user_prompt.lower()

        for asset_type, keywords in _ASSET_KEYWORDS.items():
            if any(kw in prompt_lower for kw in keywords):
                assets.append({
                    "type": asset_type,
                    "source": "pre_generated",
                    "topic": user_prompt[:30].strip(),
                    # 사전 생성(pre-generated)이므로 추가 비용이 없다
                    "cost_usd": 0.0,
                })

        # content_generation 요청은 보조 다이어그램(diagram)을 자동 첨부한다
        if request_type == "content_generation" and not assets:
            assets.append({
                "type": "diagram",
                "source": "pre_generated",
                "topic": user_prompt[:30].strip(),
                "cost_usd": 0.0,
            })

        return assets

    def process(self, request: PipelineRequest) -> PipelineResponse:
        """
        요청을 처리하고 최적화된 응답을 반환한다.
        """
        steps = []

        # === Layer 1: Budget Check ===
        gpt4_model = MODELS["gpt-4"]
        estimated_original = (
            (request.context_tokens + request.user_prompt_tokens) * gpt4_model.input_cost_per_1m / 1_000_000
            + request.expected_generation_tokens * gpt4_model.output_cost_per_1m / 1_000_000
        )

        budget_check = self.monitor.check_budget(request.user_id, estimated_original)
        steps.append(f"[Budget] {budget_check['reason']} (잔여: ${budget_check['remaining']:.4f})")

        # === Layer 2: Semantic Cache ===
        cached = self.cache.get(request.user_prompt)
        if cached is not None:
            steps.append("[Cache] HIT — API 호출 생략")
            self.monitor.record(
                user_id=request.user_id,
                session_id=request.session_id,
                request_type=request.request_type,
                model="cache",
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                cache_hit=True,
            )
            # 캐시 히트(cache hit)여도 보조 에셋은 검색하여 첨부한다
            cached_assets = self._resolve_assets(request.request_type, request.user_prompt)
            if cached_assets:
                steps.append(f"[Asset] 사전 생성 에셋 {len(cached_assets)}건 첨부")
            return PipelineResponse(
                content=cached,
                model_used="cache",
                cost_usd=0.0,
                original_cost_usd=estimated_original,
                savings_usd=estimated_original,
                cache_hit=True,
                context_tokens_used=0,
                processing_steps=steps,
                assets=cached_assets,
            )
        steps.append("[Cache] MISS")

        # === Layer 3: Model Router ===
        routing = self.router.route(
            request_type=request.request_type,
            user_prompt_length=request.user_prompt_tokens,
            context_tokens=request.context_tokens,
            generation_tokens=request.expected_generation_tokens,
        )

        # 예산 초과 시 경량 모델로 강제 전환(forced downgrade)한다
        if not budget_check["allowed"] and budget_check["action"] == "downgrade_model":
            routing_model = "gpt-4o-mini"
            steps.append(f"[Router] 예산 초과 → 강제 gpt-4o-mini")
        else:
            routing_model = routing.model
            steps.append(f"[Router] {routing.reason}")

        # === Layer 4: Context Management ===
        ctx_manager = self._get_context_manager(request.session_id)
        ctx_manager.add_message("user", request.user_prompt, request.user_prompt_tokens)

        ctx_state = ctx_manager.get_state()
        managed_tokens = ctx_state.total_tokens
        steps.append(
            f"[Context] {request.context_tokens}→{managed_tokens}tok "
            f"(절감: {ctx_state.savings_tokens}tok, 압축: {ctx_state.compression_count}회)"
        )

        # === Layer 5: Cost Calculation ===
        model = MODELS.get(routing_model, MODELS["gpt-4o-mini"])
        actual_cost = (
            managed_tokens * model.input_cost_per_1m / 1_000_000
            + request.expected_generation_tokens * model.output_cost_per_1m / 1_000_000
        )
        savings = estimated_original - actual_cost
        steps.append(
            f"[Cost] ${estimated_original:.6f} → ${actual_cost:.6f} "
            f"(절감: ${savings:.6f}, {routing.savings_pct}%)"
        )

        # === Layer 5.5: Asset Resolution (멀티모달 에셋 검색) ===
        assets = self._resolve_assets(request.request_type, request.user_prompt)
        if assets:
            asset_types = ", ".join(a["type"] for a in assets)
            steps.append(f"[Asset] 사전 생성 에셋 {len(assets)}건 매칭 ({asset_types})")
        else:
            steps.append("[Asset] 해당 에셋 없음 — 텍스트 전용 응답")

        # === Layer 6: API Call (Data-Driven Simulator) ===
        response_content = f"[Simulated response from {routing_model}]"
        steps.append(f"[API] {routing_model} 호출 완료 (Data-Driven Simulator: 실제 API 미호출)")

        # 응답을 캐시(cache)에 저장한다
        self.cache.put(
            query=request.user_prompt,
            response=response_content,
            token_count=request.context_tokens + request.expected_generation_tokens,
            cost_usd=actual_cost,
        )

        # 컨텍스트(context)에 응답을 추가한다
        ctx_manager.add_message("assistant", response_content, request.expected_generation_tokens)

        # === Layer 7: Cost Recording ===
        self.monitor.record(
            user_id=request.user_id,
            session_id=request.session_id,
            request_type=request.request_type,
            model=routing_model,
            input_tokens=managed_tokens,
            output_tokens=request.expected_generation_tokens,
            cost_usd=actual_cost,
            cache_hit=False,
        )

        return PipelineResponse(
            content=response_content,
            model_used=routing_model,
            cost_usd=round(actual_cost, 6),
            original_cost_usd=round(estimated_original, 6),
            savings_usd=round(savings, 6),
            cache_hit=False,
            context_tokens_used=managed_tokens,
            processing_steps=steps,
            assets=assets,
        )

    def get_dashboard(self) -> dict:
        """전체 대시보드 데이터를 반환한다."""
        return {
            "cost_summary": self.monitor.get_summary(),
            "cache_stats": {
                "total_queries": self.cache.total_queries,
                "cache_hits": self.cache.cache_hits,
                "hit_rate": round(
                    self.cache.cache_hits / self.cache.total_queries * 100, 1
                ) if self.cache.total_queries > 0 else 0,
                "token_savings": self.cache.total_token_savings,
                "cost_savings": round(self.cache.total_cost_savings, 4),
            },
            "active_sessions": len(self._context_managers),
        }
