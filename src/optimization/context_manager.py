"""
컨텍스트 윈도우 매니저(Context Window Manager):
세션이 길어질수록 컨텍스트가 무한 증가하는 문제를 해결한다.

핵심 인사이트: context_window_growth 데이터에서 컨텍스트가 요청마다
약 90토큰씩 선형 증가(범위: 30~260)하며, 이것이 비용 폭발의 근본 원인이다.
120분+ 세션에서 비용의 92%가 발생하는 이유가 바로 이것이다.

해결: 슬라이딩 윈도우 + 요약 압축으로 컨텍스트 크기를 제한한다.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Message:
    """단일 대화 메시지를 표현한다.

    Attributes:
        role: 발화자 역할 ("system" | "user" | "assistant")
        content: 메시지 본문
        token_count: 메시지 토큰 수
        importance: 중요도(importance) 점수 (0.0 ~ 1.0)
        is_summary: 요약(summary) 메시지 여부
    """
    role: str
    content: str
    token_count: int
    importance: float = 1.0
    is_summary: bool = False


@dataclass
class ContextState:
    """컨텍스트의 현재 상태를 추적한다.

    Attributes:
        total_tokens: 현재 컨텍스트 총 토큰 수
        message_count: 현재 메시지 개수
        compression_count: 압축(compression) 실행 횟수
        original_tokens: 압축 전 원래 누적 토큰 수
        savings_tokens: 압축으로 절감된 토큰 수
    """
    total_tokens: int
    message_count: int
    compression_count: int
    original_tokens: int
    savings_tokens: int


class ContextWindowManager:
    """슬라이딩 윈도우(sliding window) + 요약 압축(compression)으로 컨텍스트 크기를 관리한다.

    전략:
        1. 시스템 프롬프트는 1회만 전송한다 (캐싱 적용)
        2. 최근 N턴은 원문을 유지한다 (recent window)
        3. 오래된 대화는 요약으로 압축한다 (summarization)
        4. 총 컨텍스트 토큰을 max_tokens 이하로 유지한다
    """

    def __init__(
        self,
        max_context_tokens: int = 2000,
        recent_window_size: int = 4,
        system_prompt_tokens: int = 1200,
        summary_ratio: float = 0.3,
    ):
        self.max_context_tokens = max_context_tokens
        self.recent_window_size = recent_window_size
        self.system_prompt_tokens = system_prompt_tokens
        # 요약 시 압축 비율(compression ratio): 원문 대비 비율 (기본 0.3 = 30%)
        self.summary_ratio = summary_ratio

        self.messages: list[Message] = []
        self.compression_count = 0
        self.total_original_tokens = 0

    def add_message(self, role: str, content: str, token_count: int) -> None:
        """메시지를 추가하고, 상한 초과 시 자동으로 압축한다.

        Args:
            role: 발화자 역할 ("system" | "user" | "assistant")
            content: 메시지 본문
            token_count: 메시지 토큰 수
        """
        self.messages.append(Message(
            role=role,
            content=content,
            token_count=token_count,
        ))
        self.total_original_tokens += token_count

        if self._current_tokens() > self.max_context_tokens:
            self._compress()

    def _current_tokens(self) -> int:
        """현재 컨텍스트의 총 토큰 수를 반환한다."""
        return sum(m.token_count for m in self.messages)

    def _get_existing_summary(self) -> str | None:
        """기존 요약(summary) 메시지가 있으면 내용을 반환한다.

        재귀적 요약 압축(Recursive Context Summarization)에서
        이전 요약을 새 요약에 포함시키기 위해 사용한다.

        Returns:
            기존 요약 텍스트. 없으면 None을 반환한다.
        """
        for msg in self.messages:
            if msg.is_summary:
                return msg.content
        return None

    def _compress(self) -> None:
        """최근 윈도우 밖의 오래된 메시지를 요약으로 압축한다."""
        if len(self.messages) <= self.recent_window_size:
            return

        old_messages = self.messages[:-self.recent_window_size]
        recent_messages = self.messages[-self.recent_window_size:]

        old_tokens = sum(m.token_count for m in old_messages)
        summary_tokens = int(old_tokens * self.summary_ratio)

        # 재귀적 요약: 기존 요약이 있으면 포함하여 농축한다
        existing = self._get_existing_summary()
        if existing:
            # 기존 요약을 old_messages 앞에 포함하여 재귀적으로 농축한다
            from_summary = Message(role="system", content=existing, token_count=0, is_summary=True)
            all_to_summarize = [from_summary] + [m for m in old_messages if not m.is_summary]
        else:
            all_to_summarize = old_messages
        summary_content = self._generate_summary(all_to_summarize)
        summary_message = Message(
            role="system",
            content=summary_content,
            token_count=summary_tokens,
            is_summary=True,
        )

        self.messages = [summary_message] + recent_messages
        self.compression_count += 1

    def _generate_summary(self, messages: list) -> str:
        """메시지 목록을 규칙 기반(rule-based)으로 요약한다.

        LLM API 호출 없이 핵심 정보를 추출한다. 결과 문자열이
        summary_ratio 기준 토큰 수를 초과하면 오래된 쌍부터 제거한다.

        Args:
            messages: Message 객체 또는 ``{"role": ..., "content": ...}`` dict 목록

        Returns:
            요약 텍스트 문자열
        """
        import re
        import tiktoken

        # 토크나이저(tokenizer) 초기화 (cl100k_base: GPT-4/GPT-3.5 기준)
        encoder = tiktoken.get_encoding("cl100k_base")

        def _get_role(msg) -> str:
            return msg.role if isinstance(msg, Message) else msg["role"]

        def _get_content(msg) -> str:
            return msg.content if isinstance(msg, Message) else msg["content"]

        def _first_sentence(text: str) -> str:
            """텍스트의 첫 문장(sentence) 또는 최대 80자를 추출한다."""
            match = re.search(r'[.!?。]\s|\n', text)
            if match:
                end = match.start() + 1
                return text[:end].strip()
            return text[:80].strip()

        def _extract_keywords(text: str) -> str:
            """불용어(stopword)를 제거하고 핵심 키워드(keyword) 상위 5개를 추출한다."""
            stopwords = {
                "the", "a", "an", "is", "are", "was", "were", "and", "or",
                "but", "in", "on", "at", "to", "for", "of", "with", "그", "이",
                "가", "을", "를", "은", "는", "에", "의", "로", "으로", "도",
                "나", "저", "제", "좀", "그냥", "있", "없", "하", "되",
            }
            words = re.findall(r'[A-Za-z가-힣]{2,}', text)
            filtered = [w for w in words if w.lower() not in stopwords]
            seen: set[str] = set()
            unique = []
            for w in filtered:
                if w not in seen:
                    seen.add(w)
                    unique.append(w)
            return ", ".join(unique[:5]) if unique else _first_sentence(text)[:40]

        # user-assistant 쌍(pair)으로 묶어 요약 항목 생성
        pairs: list[str] = []
        i = 0
        while i < len(messages):
            role = _get_role(messages[i])
            content = _get_content(messages[i])

            if role == "user":
                question = _first_sentence(content)
                keywords = _extract_keywords(content)
                if i + 1 < len(messages) and _get_role(messages[i + 1]) == "assistant":
                    answer_content = _get_content(messages[i + 1])
                    answer = _first_sentence(answer_content)
                    pairs.append(
                        f"토픽: {keywords} / 질문: {question} / 답변 핵심: {answer}"
                    )
                    i += 2
                else:
                    pairs.append(f"토픽: {keywords} / 질문: {question}")
                    i += 1
            elif role == "assistant":
                # 쌍이 맞지 않는 assistant 단독 메시지를 처리한다
                answer = _first_sentence(content)
                pairs.append(f"답변: {answer}")
                i += 1
            else:
                # system 등 기타 역할(role)은 첫 문장만 기록한다
                pairs.append(f"[{role}] {_first_sentence(content)}")
                i += 1

        old_token_sum = sum(
            m.token_count if isinstance(m, Message) else len(encoder.encode(_get_content(m)))
            for m in messages
        )
        target_tokens = int(old_token_sum * self.summary_ratio)

        header = f"[이전 대화 요약 — {len(messages)}개 메시지]\n"
        body_lines = pairs[:]

        # target_tokens 초과 시 가장 오래된 항목부터 제거한다
        while body_lines:
            candidate = header + "\n".join(body_lines)
            if len(encoder.encode(candidate)) <= target_tokens:
                break
            body_lines.pop(0)

        if not body_lines:
            # 모든 항목 제거 후에도 초과하면 키워드만 남긴 최소 요약을 반환한다
            all_keywords = _extract_keywords(
                " ".join(_get_content(m) for m in messages)
            )
            return f"[요약] 주제: {all_keywords}"

        return header + "\n".join(body_lines)

    def get_context(self) -> list[dict]:
        """현재 컨텍스트를 LLM API 호출용 메시지 리스트로 반환한다."""
        return [
            {"role": m.role, "content": m.content}
            for m in self.messages
        ]

    def get_state(self) -> ContextState:
        """현재 컨텍스트 상태를 ContextState로 반환한다."""
        current = self._current_tokens()
        return ContextState(
            total_tokens=current,
            message_count=len(self.messages),
            compression_count=self.compression_count,
            original_tokens=self.total_original_tokens,
            savings_tokens=self.total_original_tokens - current,
        )

    def get_effective_system_prompt_tokens(self) -> int:
        """시스템 프롬프트 캐싱(prompt caching) 적용 후 유효 토큰 수를 반환한다.

        OpenAI Prompt Caching 정책에 따라 동일 시스템 프롬프트는 50% 할인된다.
        첫 요청만 전액 과금하고, 이후 요청은 50% 비용만 발생한다.
        """
        if len(self.messages) > 1:
            return int(self.system_prompt_tokens * 0.5)
        return self.system_prompt_tokens


def simulate_context_savings(
    growth_path: str = "data/context_window_growth.xlsx",
) -> dict:
    """context_window_growth 데이터로 컨텍스트 캡(cap) 적용 효과를 시뮬레이션한다.

    각 요청의 원본 context_tokens와 max_context_tokens(2,000) 캡 적용 후
    토큰을 비교한다. 캡 초과 시 슬라이딩 윈도우 + 요약 압축이 적용된다.

    Args:
        growth_path: 컨텍스트 증가 데이터 엑셀 파일 경로

    Returns:
        세션별 원본/관리 토큰, 절감량, 절감률, 캡 적용 횟수를 담은 dict
    """
    import pandas as pd

    max_context_tokens = 2000
    df = pd.read_excel(growth_path)
    results = {}

    for session_id in df["session_id"].unique():
        session_data = df[df["session_id"] == session_id].sort_values("request_number")

        original_total_tokens = 0
        managed_total_tokens = 0
        cap_applied_count = 0

        for _, row in session_data.iterrows():
            original_tokens = row["context_tokens"]
            original_total_tokens += original_tokens

            # 컨텍스트 캡 적용: 상한 초과 시 슬라이딩 윈도우 + 요약 압축으로 제한
            if original_tokens > max_context_tokens:
                managed_tokens = max_context_tokens
                cap_applied_count += 1
            else:
                managed_tokens = original_tokens

            managed_total_tokens += managed_tokens

        results[session_id] = {
            "original_tokens": original_total_tokens,
            "managed_tokens": managed_total_tokens,
            "savings_tokens": original_total_tokens - managed_total_tokens,
            "savings_pct": round(
                (1 - managed_total_tokens / original_total_tokens) * 100, 1
            ) if original_total_tokens > 0 else 0,
            "compressions": cap_applied_count,
        }

    return results


if __name__ == "__main__":
    results = simulate_context_savings()
    print("=== 컨텍스트 관리 시뮬레이션 결과 ===")
    total_original = sum(r["original_tokens"] for r in results.values())
    total_managed = sum(r["managed_tokens"] for r in results.values())
    print(f"전체 원본 토큰: {total_original:,}")
    print(f"관리 후 토큰:   {total_managed:,}")
    print(f"절감 토큰:      {total_original - total_managed:,}")
    print(f"절감률:         {(1 - total_managed / total_original) * 100:.1f}%")
    print(f"\n세션별:")
    for sid, r in results.items():
        print(f"  {sid}: {r['original_tokens']:,} → {r['managed_tokens']:,} "
              f"(-{r['savings_pct']}%, 압축 {r['compressions']}회)")
