"""ComprehensionEvaluator를 테스트한다 — 이해도 판정, 적응형 난이도(adaptive difficulty), 엣지 케이스를 검증한다."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from optimization.comprehension_evaluator import (
    ComprehensionEvaluator, ComprehensionLevel, DifficultyLevel, ResponseAnalysis,
)

ev = ComprehensionEvaluator()  # 기본 가중치: time=0.3, keyword=0.4, length=0.3


def _make(time_s=15.0, length=80, matched=2, total=4, copy=False):
    """테스트용 ResponseAnalysis 인스턴스를 생성하는 헬퍼(helper) 함수이다."""
    return ResponseAnalysis(time_s, length, matched, total, copy)


def test_fast_response_is_low():
    """빠른 응답(2초)이 LOW로 판정되는지 검증한다 (찍기 의심)."""
    r = ev.evaluate("fast_user", _make(time_s=2.0, length=5, matched=1, total=4))
    assert r.level == ComprehensionLevel.LOW


def test_good_response_is_high():
    """충분한 응답(25초, 높은 키워드 매칭)이 HIGH로 판정되는지 검증한다."""
    r = ev.evaluate("good_user", _make(time_s=25.0, length=150, matched=4, total=4))
    assert r.level == ComprehensionLevel.HIGH


def test_boundary_score_070():
    """경계값에서 total_score가 0.7 이상이면 HIGH, 미만이면 MODERATE인지 검증한다."""
    # time=30초→score=1.0, keyword=3/5=0.6, length=100→0.3+0.3=0.6
    # total = 1.0*0.3 + 0.6*0.4 + 0.6*0.3 = 0.30+0.24+0.18 = 0.72 → HIGH
    r = ev.evaluate("b1", _make(time_s=30.0, length=100, matched=3, total=5))
    assert r.level == ComprehensionLevel.HIGH

    # keyword를 2/5=0.4로 낮추면 → 0.30+0.16+0.18 = 0.64 → MODERATE
    r = ev.evaluate("b2", _make(time_s=30.0, length=100, matched=2, total=5))
    assert r.level == ComprehensionLevel.MODERATE


def test_three_highs_upgrade_difficulty():
    """3연속 HIGH 판정 시 난이도가 BEGINNER에서 INTERMEDIATE로 상향되는지 검증한다."""
    ev2 = ComprehensionEvaluator()
    good = _make(time_s=25.0, length=150, matched=4, total=4)
    for _ in range(3):
        r = ev2.evaluate("upgrade_user", good)
    assert r.suggested_difficulty == DifficultyLevel.INTERMEDIATE


def test_two_lows_downgrade_difficulty():
    """2연속 LOW 판정 시 난이도가 하향되는지 검증한다."""
    ev2 = ComprehensionEvaluator()
    # INTERMEDIATE로 먼저 올린다 (3연속 HIGH)
    good = _make(time_s=25.0, length=150, matched=4, total=4)
    for _ in range(3):
        ev2.evaluate("down_user", good)
    assert ev2.profiles["down_user"].current_difficulty == DifficultyLevel.INTERMEDIATE
    # 2연속 LOW
    bad = _make(time_s=2.0, length=5, matched=0, total=4)
    for _ in range(2):
        r = ev2.evaluate("down_user", bad)
    assert r.suggested_difficulty == DifficultyLevel.BEGINNER


def test_copy_paste_penalty():
    """복사 붙여넣기(copy-paste) 감지 시 키워드 점수가 감점되는지 검증한다."""
    ev2 = ComprehensionEvaluator()
    normal = ev2.evaluate("cp1", _make(time_s=20.0, length=100, matched=4, total=4))
    with_cp = ev2.evaluate("cp2", _make(time_s=20.0, length=100, matched=4, total=4, copy=True))
    # 복붙 시 keyword_score *= 0.5 → 총점 하락
    assert with_cp.confidence < normal.confidence


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  PASS: {name}")
    print("comprehension_evaluator: 전체 테스트 통과")
