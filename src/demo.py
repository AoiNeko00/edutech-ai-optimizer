"""
데모(demo) 스크립트.

실제 데이터로 최적화 파이프라인(pipeline)의 효과를 시연한다.
beta_sessions와 llm_request_logs 데이터를 파이프라인에 통과시켜 최적화 전후 비용을 비교한다.
"""
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from api.pipeline import OptimizationPipeline, PipelineRequest
from optimization.model_router import simulate_with_data
from optimization.context_manager import simulate_context_savings
from optimization.semantic_cache import simulate_cache_impact


def run_pipeline_demo():
    """파이프라인(pipeline) 통합 데모를 실행하여 전후 비용을 비교한다."""
    print("=" * 70)
    print("  LLM 비용 최적화 파이프라인 — 통합 데모")
    print("=" * 70)

    logs = pd.read_excel("data/llm_request_logs.xlsx")
    sessions = pd.read_excel("data/beta_sessions.xlsx")
    users = pd.read_excel("data/user_behavior_patterns.xlsx")

    # 현재 상태를 요약한다
    print("\n📊 현재 시스템 상태 (Before)")
    print("-" * 50)
    current_cost = sessions["total_cost"].sum()
    print(f"  베타 50세션 총 비용:    ${current_cost:.2f}")
    print(f"  500명 월간 환산:        $34,704 (요구사항 기준)")
    print(f"  사용자당 월 비용:       ${current_cost * 30 / 50:.2f}")
    print(f"  p95 응답시간:           {sessions['p95_response_time'].quantile(0.95):.1f}초")
    print(f"  캐시 히트율:            {sessions['cache_hit_rate'].mean()*100:.1f}%")
    print(f"  사용 모델:              GPT-4 (86%)")

    # 파이프라인으로 데이터를 재처리한다
    print("\n🔧 최적화 파이프라인 적용 중...")
    print("-" * 50)

    pipeline = OptimizationPipeline(
        budget_per_user=0.50,
        total_budget=5000.0,
        max_context_tokens=2000,
    )

    total_original = 0.0
    total_optimized = 0.0
    results = []

    for _, row in logs.iterrows():
        request = PipelineRequest(
            user_id=row["session_id"][:4],  # 세션 ID에서 유저 추정
            session_id=row["session_id"],
            request_type=row["request_type"],
            user_prompt=f"Request {row['request_id']}",
            user_prompt_tokens=row["user_prompt_length"],
            context_tokens=row["context_tokens"],
            expected_generation_tokens=row["generation_tokens"],
        )

        response = pipeline.process(request)
        total_original += response.original_cost_usd
        total_optimized += response.cost_usd

        results.append({
            "request_id": row["request_id"],
            "model": response.model_used,
            "original": response.original_cost_usd,
            "optimized": response.cost_usd,
            "savings": response.savings_usd,
            "cache_hit": response.cache_hit,
        })

    # 결과를 출력한다
    print("\n✅ 최적화 결과 (After)")
    print("-" * 50)
    savings_pct = (1 - total_optimized / total_original) * 100

    print(f"  원래 비용 (GPT-4):      ${total_original:.4f}")
    print(f"  최적화 비용:            ${total_optimized:.4f}")
    print(f"  절감액:                 ${total_original - total_optimized:.4f}")
    print(f"  절감률:                 {savings_pct:.1f}%")

    # 파이프라인 50건 처리 결과의 절감률을 요구사항 기준 비용에 적용한다
    known_monthly_500 = 34_704  # 요구사항 기준: 500명 월 $34,704
    projected_monthly = known_monthly_500 * (1 - savings_pct / 100)

    print(f"\n📈 월간 비용 추정 (500명 → 10,000명 확장)")
    print("-" * 50)
    print(f"  현재 월 비용 (500명):   ${known_monthly_500:,} (요구사항 기준)")
    print(f"  파이프라인 절감률:      {savings_pct:.1f}%")
    print(f"  최적화 월 비용 (500명): ${projected_monthly:,.0f}")

    scale_factor = 10000 / 500
    print(f"  10,000명 확장 비용:     ${projected_monthly * scale_factor:,.0f}")
    print(f"  목표 예산:              $5,000")
    print(f"  달성 여부:              {'✅ 달성' if projected_monthly * scale_factor <= 5000 else '⚠️ 추가 최적화 필요'}")

    # 대시보드(dashboard)를 출력한다
    dashboard = pipeline.get_dashboard()
    print(f"\n📋 대시보드")
    print("-" * 50)
    print(f"  총 요청:                {dashboard['cost_summary']['requests']}")
    print(f"  캐시 히트율:            {dashboard['cache_stats']['hit_rate']}%")
    print(f"  활성 세션:              {dashboard['active_sessions']}")

    return results


def run_individual_simulations():
    """개별 최적화 기법(라우팅, 컨텍스트, 캐싱)의 효과를 시뮬레이션한다."""
    print("\n" + "=" * 70)
    print("  개별 최적화 기법 시뮬레이션")
    print("=" * 70)

    # 1. 모델 라우팅
    print("\n🔀 1. 모델 라우팅 (Model Routing)")
    print("-" * 50)
    routing = simulate_with_data()
    print(f"  GPT-4 비용:     ${routing['total_original_cost']:.4f}")
    print(f"  라우팅 후 비용: ${routing['total_new_cost']:.4f}")
    print(f"  절감률:         {routing['savings_pct']}%")

    # 2. 컨텍스트 관리
    print("\n📦 2. 컨텍스트 윈도우 관리 (Context Management)")
    print("-" * 50)
    ctx = simulate_context_savings()
    total_orig = sum(r["original_tokens"] for r in ctx.values())
    total_managed = sum(r["managed_tokens"] for r in ctx.values())
    print(f"  원본 토큰:      {total_orig:,}")
    print(f"  관리 후 토큰:   {total_managed:,}")
    print(f"  절감률:         {(1 - total_managed / total_orig) * 100:.1f}%")

    # 3. 시맨틱 캐싱
    print("\n💾 3. 시맨틱 캐싱 (Semantic Cache)")
    print("-" * 50)
    cache = simulate_cache_impact()
    print(f"  현재 비용:      ${cache['current_total_cost']:.4f}")
    print(f"  캐싱 절감:      ${cache['savings_usd']:.4f}")
    print(f"  절감률:         {cache['savings_pct']}%")

    # 4. 조합 효과를 추정한다
    print("\n🎯 4. 조합 효과 (Combined)")
    print("-" * 50)
    # 순차 적용한다: 캐싱(40% 제거) → 라우팅(나머지에서 99% 절감) → 컨텍스트 관리
    base_cost = routing["total_original_cost"]
    after_cache = base_cost * (1 - cache["savings_pct"] / 100)
    after_routing = after_cache * (routing["total_new_cost"] / routing["total_original_cost"])
    after_context = after_routing * (total_managed / total_orig)

    print(f"  원본:           ${base_cost:.4f}")
    print(f"  +캐싱 후:       ${after_cache:.4f} (-{cache['savings_pct']}%)")
    print(f"  +라우팅 후:     ${after_routing:.6f} (-{routing['savings_pct']}%)")
    print(f"  +컨텍스트 후:   ${after_context:.6f}")
    total_savings = (1 - after_context / base_cost) * 100
    print(f"  총 절감률:      {total_savings:.1f}%")

    # 월간 비용으로 환산한다
    monthly_base = base_cost * (500 / 50) * 30
    monthly_optimized = after_context * (500 / 50) * 30
    print(f"\n  월간 (500명):   ${monthly_base:,.0f} → ${monthly_optimized:,.2f}")
    print(f"  월간 (10,000명): ${monthly_base * 20:,.0f} → ${monthly_optimized * 20:,.2f}")
    print(f"  목표 $5,000:    {'✅ 달성' if monthly_optimized * 20 <= 5000 else '⚠️ 추가 최적화 필요'}")


if __name__ == "__main__":
    run_pipeline_demo()
    run_individual_simulations()
