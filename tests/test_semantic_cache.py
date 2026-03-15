"""SemanticCache 핵심 기능을 테스트한다 — CRUD, TTL, 정규화(normalization), LRU 정책을 검증한다."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from optimization.semantic_cache import SemanticCache


def test_put_get_basic():
    """기본 put/get 동작이 올바르게 작동하는지 검증한다."""
    cache = SemanticCache()
    cache.put("파이썬이 뭐야?", "프로그래밍 언어입니다")
    assert cache.get("파이썬이 뭐야?") == "프로그래밍 언어입니다"


def test_ttl_expiry():
    """TTL 만료(expiry) 시 None을 반환하는지 검증한다."""
    cache = SemanticCache(ttl_seconds=0)  # 즉시 만료
    cache.put("질문", "응답")
    time.sleep(0.01)
    assert cache.get("질문") is None


def test_normalization_consistency():
    """정규화(normalization)가 대소문자와 공백을 무시하고 동일 키로 매칭하는지 검증한다."""
    cache = SemanticCache()
    cache.put("Hello World", "greeting")
    # 대소문자/공백 변형으로도 동일 키 매칭
    assert cache.get("hello   world") == "greeting"
    assert cache.get("  HELLO WORLD  ") == "greeting"


def test_template_matching():
    """템플릿 매칭(template matching)으로 교육 도메인 패턴이 올바르게 매칭되는지 검증한다."""
    cache = SemanticCache()
    cache.put("파이썬 설명", "파이썬은 인터프리터 언어")
    # 같은 템플릿 패턴의 다른 표현으로 매칭
    # "설명 파이썬" → explain:파이썬 (동일 템플릿 키)
    result = cache.get("설명 파이썬")
    # exact 캐시 미스 → 템플릿 캐시로 매칭
    assert result == "파이썬은 인터프리터 언어"


def test_lru_eviction():
    """LRU 퇴출 정책(eviction)으로 max_entries 초과 시 오래된 항목이 제거되는지 검증한다."""
    cache = SemanticCache(max_entries=2)
    cache.put("q1", "a1")
    cache.put("q2", "a2")
    # q1에 접근하여 최근 사용으로 갱신한다
    cache.get("q1")
    # max 초과 시 가장 오래된(q2)이 제거된다
    cache.put("q3", "a3")
    assert cache.get("q1") is not None  # 접근했으므로 유지된다
    assert len(cache._exact_cache) == 2


def test_stats_tracking():
    """통계 추적(stats tracking)이 히트/미스 수를 정확히 기록하는지 검증한다."""
    cache = SemanticCache()
    cache.put("q", "a")
    cache.get("q")      # hit
    cache.get("없는질문")  # miss
    stats = cache.get_stats()
    assert stats.total_queries == 2
    assert stats.cache_hits == 1
    assert stats.hit_rate == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS: {name}")
    print("semantic_cache: 전체 테스트 통과")
