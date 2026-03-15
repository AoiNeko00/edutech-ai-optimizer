"""ContextWindowManager 단위 테스트(unit test) — 압축, 시스템 프롬프트 보존, 토큰 상한을 검증한다."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from optimization.context_manager import ContextWindowManager


def _add_turns(manager: ContextWindowManager, n: int, tokens_each: int = 100) -> None:
    """테스트용 n턴 대화(conversation)를 매니저에 추가하는 헬퍼(helper) 함수이다."""
    for i in range(n):
        manager.add_message("user", f"질문 {i}", tokens_each)
        manager.add_message("assistant", f"응답 {i}", tokens_each)


def test_short_history_no_compression():
    """4턴(turn) 이하의 대화는 압축(compression) 없이 그대로 반환되는지 검증한다."""
    # recent_window_size=4, max_context_tokens를 충분히 크게 설정
    manager = ContextWindowManager(max_context_tokens=10000, recent_window_size=4)

    # 4턴 = user 4 + assistant 4 = 메시지 8개 추가
    _add_turns(manager, 4, tokens_each=50)

    state = manager.get_state()
    # 압축이 없으므로 compression_count가 0이어야 한다
    assert state.compression_count == 0
    # 절감 토큰도 0이어야 한다
    assert state.savings_tokens == 0
    # 메시지 수(8개)가 유지되어야 한다
    assert state.message_count == 8


def test_long_history_triggers_summary():
    """4턴 초과하고 토큰 상한(cap)을 돌파하면 요약(summarization) 압축이 발생하는지 검증한다."""
    # max_context_tokens=500 으로 설정, 메시지당 100 토큰 → 5개 메시지 후 압축
    manager = ContextWindowManager(max_context_tokens=500, recent_window_size=4)

    # 8턴 추가 (메시지 16개, 총 1600 토큰 → 상한 500 돌파)
    _add_turns(manager, 8, tokens_each=100)

    state = manager.get_state()
    # 압축이 1회 이상 발생했어야 한다
    assert state.compression_count >= 1
    # 압축 후 절감 토큰이 양수여야 한다
    assert state.savings_tokens > 0


def test_system_prompt_always_preserved():
    """요약(summarization) 후에도 시스템(system) 프롬프트 메시지가 유지되는지 검증한다."""
    manager = ContextWindowManager(max_context_tokens=400, recent_window_size=4)

    # 시스템(system) 메시지를 먼저 추가한다
    manager.add_message("system", "당신은 교육 도우미입니다.", 50)

    # 압축을 유발할 충분한 대화를 추가한다
    _add_turns(manager, 6, tokens_each=100)

    # 압축이 발생했는지 확인한다
    state = manager.get_state()
    assert state.compression_count >= 1

    # 컨텍스트(context) 메시지 목록에 system 역할이 여전히 존재해야 한다
    context = manager.get_context()
    roles = [m["role"] for m in context]
    assert "system" in roles


def test_max_tokens_respected():
    """압축 후 총 컨텍스트 토큰이 max_context_tokens 이하를 유지하는지 검증한다."""
    max_tokens = 600
    manager = ContextWindowManager(max_context_tokens=max_tokens, recent_window_size=4)

    # 대량 메시지를 추가하여 반복 압축을 유발한다
    _add_turns(manager, 12, tokens_each=100)

    state = manager.get_state()
    # 압축 후 총 토큰이 상한(cap) 이하여야 한다
    assert state.total_tokens <= max_tokens


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS: {name}")
    print("context_manager: 전체 테스트 통과")
