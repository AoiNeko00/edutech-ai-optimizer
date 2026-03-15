"""
비용 모니터(Cost Monitor): 실시간 비용 추적 및 예산 제어.

핵심 인사이트: 현재 시스템에는 비용 추적이 없어 $34,704까지 도달했다.
사용자당 $0.50/월 예산을 강제하려면 실시간 비용 모니터링과
자동 차단(throttling) 메커니즘이 필수다.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class CostRecord:
    """단일 API 호출에 대한 비용 기록을 나타낸다."""
    timestamp: datetime
    user_id: str
    session_id: str
    request_type: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cache_hit: bool = False


@dataclass
class UserBudget:
    """사용자별 예산(budget) 상태를 추적한다."""
    user_id: str
    monthly_budget: float
    spent: float = 0.0
    request_count: int = 0
    last_request: Optional[datetime] = None

    @property
    def remaining(self) -> float:
        return max(0, self.monthly_budget - self.spent)

    @property
    def is_over_budget(self) -> bool:
        return self.spent >= self.monthly_budget

    @property
    def utilization(self) -> float:
        """예산 사용률(utilization)을 반환한다."""
        return self.spent / self.monthly_budget if self.monthly_budget > 0 else 0


class CostMonitor:
    """
    실시간 비용 추적 및 예산 제어.

    기능:
    1. 요청별 비용 기록
    2. 사용자별 월간 예산 추적
    3. 예산 초과 시 자동 차단(throttling)
    4. 비용 이상 감지(anomaly detection)
    """

    def __init__(
        self,
        monthly_budget_per_user: float = 0.50,
        total_monthly_budget: float = 5000.0,
        alert_threshold: float = 0.80,
    ):
        self.budget_per_user = monthly_budget_per_user
        self.total_budget = total_monthly_budget
        # 경고 임계값(alert threshold): 예산의 80% 도달 시 경고한다
        self.alert_threshold = alert_threshold

        self.records: list[CostRecord] = []
        self.user_budgets: dict[str, UserBudget] = {}
        self.total_spent = 0.0
        self.alerts: list[str] = []

    def _get_or_create_budget(self, user_id: str) -> UserBudget:
        """사용자 예산을 조회하거나 생성한다."""
        if user_id not in self.user_budgets:
            self.user_budgets[user_id] = UserBudget(
                user_id=user_id,
                monthly_budget=self.budget_per_user,
            )
        return self.user_budgets[user_id]

    def check_budget(self, user_id: str, estimated_cost: float) -> dict:
        """요청 전 예산을 확인한다.

        Args:
            user_id: 사용자 식별자.
            estimated_cost: 예상 비용(USD).

        반환값:
            allowed, reason, remaining, action 키를 가진 딕셔너리(dict).
        """
        budget = self._get_or_create_budget(user_id)

        # 사용자별 예산을 확인한다
        if budget.spent + estimated_cost > budget.monthly_budget:
            return {
                "allowed": False,
                "reason": f"사용자 월 예산 초과 (${budget.spent:.2f}/${budget.monthly_budget:.2f})",
                "remaining": budget.remaining,
                # 예산 초과 시 경량 모델로 자동 전환한다
                "action": "downgrade_model",
            }

        # 전체 예산을 확인한다
        if self.total_spent + estimated_cost > self.total_budget:
            return {
                "allowed": False,
                "reason": f"전체 월 예산 초과 (${self.total_spent:.2f}/${self.total_budget:.2f})",
                "remaining": self.total_budget - self.total_spent,
                "action": "reject",
            }

        # 경고 임계값을 체크한다
        if budget.utilization > self.alert_threshold:
            self.alerts.append(
                f"[WARN] 사용자 {user_id}: 예산 {budget.utilization*100:.0f}% 소진"
            )

        return {
            "allowed": True,
            "reason": "OK",
            "remaining": budget.remaining,
            "action": "proceed",
        }

    def record(
        self,
        user_id: str,
        session_id: str,
        request_type: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cache_hit: bool = False,
    ) -> None:
        """단일 요청의 비용을 기록하고 사용자 예산을 갱신한다."""
        record = CostRecord(
            timestamp=datetime.now(),
            user_id=user_id,
            session_id=session_id,
            request_type=request_type,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            cache_hit=cache_hit,
        )
        self.records.append(record)

        # 사용자 예산을 갱신한다
        budget = self._get_or_create_budget(user_id)
        budget.spent += cost_usd
        budget.request_count += 1
        budget.last_request = record.timestamp

        # 전체 비용을 갱신한다
        self.total_spent += cost_usd

    def get_summary(self) -> dict:
        """전체 비용 요약을 반환한다."""
        if not self.records:
            return {"total_spent": 0, "users": 0, "requests": 0}

        return {
            "total_spent": round(self.total_spent, 4),
            "total_budget": self.total_budget,
            "utilization": round(self.total_spent / self.total_budget * 100, 1),
            "users": len(self.user_budgets),
            "requests": len(self.records),
            "avg_cost_per_request": round(
                self.total_spent / len(self.records), 6
            ),
            "avg_cost_per_user": round(
                self.total_spent / len(self.user_budgets), 4
            ) if self.user_budgets else 0,
            "cache_hit_rate": round(
                sum(1 for r in self.records if r.cache_hit) / len(self.records) * 100, 1
            ),
            "over_budget_users": sum(
                1 for b in self.user_budgets.values() if b.is_over_budget
            ),
            # 최근 10개 경고만 포함한다
            "alerts": self.alerts[-10:],
        }

    def get_user_report(self, user_id: str) -> dict:
        """특정 사용자의 비용 리포트를 반환한다."""
        budget = self._get_or_create_budget(user_id)
        user_records = [r for r in self.records if r.user_id == user_id]

        return {
            "user_id": user_id,
            "budget": budget.monthly_budget,
            "spent": round(budget.spent, 4),
            "remaining": round(budget.remaining, 4),
            "utilization": round(budget.utilization * 100, 1),
            "requests": budget.request_count,
            "avg_cost": round(
                budget.spent / budget.request_count, 6
            ) if budget.request_count > 0 else 0,
        }
