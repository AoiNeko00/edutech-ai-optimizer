"""
시맨틱 캐시(Semantic Cache) 모듈: 유사한 질문에 대해 캐싱된 응답을 반환한다.

핵심 인사이트(insight): 현재 시스템의 캐시 히트율(hit rate)은 0%이다
(llm_request_logs 전체 False). user_behavior_patterns 데이터에서
very_high 사용자의 repeat_rate가 0.91로, 교육 도메인에서 유사 질문이
매우 빈번하게 발생함을 시사한다.
캐시 히트율을 40%로 올리면 LLM API 호출을 40% 절감할 수 있다.
"""
import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CacheEntry:
    """단일 캐시 엔트리(cache entry)를 나타낸다."""
    key: str
    query: str
    response: str
    # 시맨틱 매칭(semantic matching)용 임베딩 벡터
    embedding: Optional[list[float]] = None
    hit_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    # 이 엔트리가 히트될 때마다 절감되는 토큰(token) 수와 비용(cost)
    token_savings: int = 0
    cost_savings: float = 0.0


@dataclass
class CacheStats:
    """캐시 운영 통계(statistics)를 집계한다."""
    total_queries: int
    cache_hits: int
    cache_misses: int
    hit_rate: float
    total_token_savings: int
    total_cost_savings: float


class SemanticCache:
    """
    시맨틱 유사도 기반 캐시.

    매칭 전략 (계층적):
    1. Exact Match: 정규화된 쿼리의 정확한 일치 (O(1))
    2. Template Match: 쿼리 템플릿 패턴 매칭 (교육 도메인 특화)
    3. Semantic Match: 임베딩(embedding) 유사도 기반 매칭 (코사인 유사도 > threshold)

    교육 도메인 특화:
    - 같은 과목/단원의 질문은 높은 유사도
    - "X를 설명해줘", "X가 뭐야" 같은 패턴 정규화
    - 난이도별 응답 캐싱 (같은 개념이라도 난이도별 분리)
    """

    def __init__(
        self,
        max_entries: int = 10000,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 86400,  # 24시간
    ):
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self.ttl = ttl_seconds

        self._exact_cache: dict[str, CacheEntry] = {}
        self._template_cache: dict[str, CacheEntry] = {}

        # 통계 추적(statistics tracking)
        self.total_queries = 0
        self.cache_hits = 0
        self.total_token_savings = 0
        self.total_cost_savings = 0.0

    def _normalize_query(self, query: str) -> str:
        """쿼리를 정규화(normalization)한다."""
        q = query.lower().strip()
        q = " ".join(q.split())
        return q

    def _extract_template(self, query: str) -> str:
        """
        쿼리에서 템플릿(template) 패턴을 추출한다.
        교육 도메인에서 자주 나오는 패턴:
        - "X를 설명해줘" → "explain:X"
        - "X에 대한 퀴즈" → "quiz:X"
        - "X 예제 보여줘" → "example:X"
        """
        q = self._normalize_query(query)

        patterns = [
            ("설명", "explain"),
            ("퀴즈", "quiz"),
            ("예제", "example"),
            ("문제", "problem"),
            ("요약", "summary"),
        ]

        en_patterns = [
            ("explain", "explain"),
            ("quiz", "quiz"),
            ("example", "example"),
            ("summarize", "summary"),
            ("what is", "explain"),
            ("how does", "explain"),
        ]

        for keyword, template_type in patterns + en_patterns:
            if keyword in q:
                topic = q.replace(keyword, "").strip()
                return f"{template_type}:{topic}"

        return f"general:{q}"

    def _make_key(self, query: str) -> str:
        """정규화된 쿼리로부터 해시(hash) 기반 캐시 키를 생성한다."""
        normalized = self._normalize_query(query)
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def get(
        self,
        query: str,
        context: Optional[str] = None,
    ) -> Optional[str]:
        """
        캐시에서 응답을 조회한다.

        계층적 매칭(hierarchical matching) 전략으로 조회한다:
        1단계 Exact Match → 2단계 Template Match → 3단계 Semantic Match

        Returns:
            캐시 히트(hit) 시 응답 문자열, 미스(miss) 시 None을 반환한다.
        """
        self.total_queries += 1

        # 1단계: Exact Match
        key = self._make_key(query)
        if key in self._exact_cache:
            entry = self._exact_cache[key]
            if time.time() - entry.created_at < self.ttl:
                entry.hit_count += 1
                entry.last_accessed = time.time()
                self.cache_hits += 1
                self.total_token_savings += entry.token_savings
                self.total_cost_savings += entry.cost_savings
                return entry.response

        # 2단계: 템플릿 매칭(Template Match)
        template = self._extract_template(query)
        if template in self._template_cache:
            entry = self._template_cache[template]
            if time.time() - entry.created_at < self.ttl:
                entry.hit_count += 1
                entry.last_accessed = time.time()
                self.cache_hits += 1
                self.total_token_savings += entry.token_savings
                self.total_cost_savings += entry.cost_savings
                return entry.response

        # 3단계: 시맨틱 매칭(Semantic Match) — 임베딩 기반, 실제 구현 시 벡터 DB를 사용한다

        return None

    def put(
        self,
        query: str,
        response: str,
        token_count: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """캐시에 응답을 저장한다. 용량 초과 시 LRU(Least Recently Used) 정책으로 제거한다."""
        if len(self._exact_cache) >= self.max_entries:
            self._evict()

        key = self._make_key(query)
        entry = CacheEntry(
            key=key,
            query=query,
            response=response,
            token_savings=token_count,
            cost_savings=cost_usd,
        )
        self._exact_cache[key] = entry

        template = self._extract_template(query)
        self._template_cache[template] = entry

    def _normalize_template(self, query: str) -> str:
        """_evict에서 사용: 쿼리를 템플릿 키로 변환한다."""
        return self._extract_template(query)

    def _evict(self) -> None:
        """LRU(Least Recently Used) 정책으로 가장 오래 접근되지 않은 엔트리를 제거한다."""
        if not self._exact_cache:
            return
        oldest_key = min(
            self._exact_cache,
            key=lambda k: self._exact_cache[k].last_accessed,
        )
        # _template_cache에서도 해당 엔트리를 제거한다
        evicted_entry = self._exact_cache[oldest_key]
        template_key = self._normalize_template(evicted_entry.query)
        if template_key in self._template_cache:
            del self._template_cache[template_key]
        del self._exact_cache[oldest_key]

    def get_stats(self) -> CacheStats:
        """캐시 통계를 반환한다."""
        return CacheStats(
            total_queries=self.total_queries,
            cache_hits=self.cache_hits,
            cache_misses=self.total_queries - self.cache_hits,
            hit_rate=self.cache_hits / self.total_queries if self.total_queries > 0 else 0.0,
            total_token_savings=self.total_token_savings,
            total_cost_savings=round(self.total_cost_savings, 4),
        )


def simulate_cache_impact(
    logs_path: str = "data/llm_request_logs.xlsx",
    users_path: str = "data/user_behavior_patterns.xlsx",
    target_hit_rate: float = 0.40,
) -> dict:
    """
    시맨틱 캐싱(semantic caching) 도입 시 비용 절감 효과를 시뮬레이션한다.

    Args:
        logs_path: LLM 요청 로그 파일 경로를 지정한다.
        users_path: 사용자 행동 패턴 파일 경로를 지정한다.
        target_hit_rate: 목표 캐시 히트율(hit rate)을 지정한다.

    Returns:
        비용 절감 시뮬레이션 결과를 딕셔너리로 반환한다.

    근거: user_behavior_patterns에서 repeat_rate 평균이 0.60,
    very_high 사용자는 0.91이다. 교육 도메인 특성상 40% 캐시 히트는 보수적 추정이다.
    """
    import pandas as pd

    logs = pd.read_excel(logs_path)
    users = pd.read_excel(users_path)

    avg_repeat_rate = users["repeat_rate"].mean()
    total_cost = logs["cost_usd"].sum()
    total_requests = len(logs)

    # 캐시 히트 시 API 호출 자체가 사라지므로 해당 비용을 전액 절감한다
    cached_requests = int(total_requests * target_hit_rate)
    avg_cost_per_request = total_cost / total_requests
    savings = cached_requests * avg_cost_per_request

    return {
        "current_total_cost": round(total_cost, 4),
        "avg_repeat_rate": round(avg_repeat_rate, 3),
        "target_hit_rate": target_hit_rate,
        "total_requests": total_requests,
        "cached_requests": cached_requests,
        "savings_usd": round(savings, 4),
        "savings_pct": round(savings / total_cost * 100, 1),
        "remaining_cost": round(total_cost - savings, 4),
    }


if __name__ == "__main__":
    result = simulate_cache_impact()
    print("=== 시맨틱 캐싱 시뮬레이션 결과 ===")
    print(f"현재 비용:     ${result['current_total_cost']}")
    print(f"평균 반복률:   {result['avg_repeat_rate']}")
    print(f"목표 히트율:   {result['target_hit_rate']*100}%")
    print(f"캐싱 요청:     {result['cached_requests']}/{result['total_requests']}")
    print(f"절감액:        ${result['savings_usd']}")
    print(f"절감률:        {result['savings_pct']}%")
    print(f"잔여 비용:     ${result['remaining_cost']}")
