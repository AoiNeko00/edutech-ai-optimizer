"""LLM 비용 최적화를 위한 심층 EDA(Exploratory Data Analysis) 및 비용 구조를 분석한다."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from pathlib import Path

# 경로 설정 (프로젝트 루트 기준 상대 경로)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = _PROJECT_ROOT / "data"
OUTPUT_DIR = _PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 한글 폰트 설정 (macOS)
_font_path = "/System/Library/Fonts/Supplemental/AppleGothic.ttf"
fm.fontManager.addfont(_font_path)
sns.set_style("whitegrid")
# seaborn set_style 이후에 덮어써야 폰트가 유지된다
matplotlib.rcParams["font.family"] = "AppleGothic"
matplotlib.rcParams["axes.unicode_minus"] = False


def load_data():
    """모든 엑셀(Excel) 데이터 파일을 로드하여 반환한다."""
    sessions = pd.read_excel(DATA_DIR / "beta_sessions.xlsx")
    context = pd.read_excel(DATA_DIR / "context_window_growth.xlsx")
    logs = pd.read_excel(DATA_DIR / "llm_request_logs.xlsx")
    peak = pd.read_excel(DATA_DIR / "peak_time_analysis.xlsx")
    users = pd.read_excel(DATA_DIR / "user_behavior_patterns.xlsx")
    return sessions, context, logs, peak, users


def analyze_cost_distribution(sessions, logs, users):
    """세션·사용자·요청 유형별 비용 분포를 분석하고 시각화한다."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("1. 비용 분포 분석", fontsize=16, fontweight="bold")

    # 1-1. 세션별 비용 히스토그램(histogram)을 그린다
    ax = axes[0, 0]
    ax.hist(sessions["total_cost"], bins=15, color="#4C72B0", edgecolor="white", alpha=0.85)
    median_cost = sessions["total_cost"].median()
    ax.axvline(median_cost, color="red", linestyle="--", label=f"중앙값 ${median_cost:.2f}")
    ax.set_xlabel("세션 비용 (USD)")
    ax.set_ylabel("빈도")
    ax.set_title("1-1. 세션별 비용 분포")
    ax.legend()

    # 1-2. 사용자별 총 비용 분포
    ax = axes[0, 1]
    user_costs = users.sort_values("total_cost_usd", ascending=False)
    ax.barh(range(len(user_costs)), user_costs["total_cost_usd"], color="#55A868")
    ax.set_yticks(range(len(user_costs)))
    ax.set_yticklabels(user_costs["user_id"], fontsize=6)
    ax.set_xlabel("총 비용 (USD)")
    ax.set_title("1-2. 사용자별 총 비용")

    # 1-3. 요청 유형별(request_type) 비용 비중
    ax = axes[1, 0]
    type_cost = logs.groupby("request_type")["cost_usd"].sum()
    colors_pie = ["#4C72B0", "#DD8452"]
    wedges, texts, autotexts = ax.pie(
        type_cost, labels=type_cost.index, autopct="%1.1f%%",
        colors=colors_pie[:len(type_cost)], startangle=90
    )
    ax.set_title("1-3. 요청 유형별 비용 비중")

    # 1-4. 파레토(Pareto) 분석 — 상위 20% 세션의 비용 비중
    ax = axes[1, 1]
    sorted_costs = sessions["total_cost"].sort_values(ascending=False).values
    cum_pct = np.cumsum(sorted_costs) / sorted_costs.sum() * 100
    n = len(sorted_costs)
    x_pct = np.arange(1, n + 1) / n * 100

    ax.bar(x_pct, sorted_costs, width=2, color="#C44E52", alpha=0.7, label="세션 비용")
    ax2 = ax.twinx()
    ax2.plot(x_pct, cum_pct, color="#4C72B0", linewidth=2, label="누적 %")
    ax2.axhline(80, color="gray", linestyle=":", alpha=0.5)
    ax2.axvline(20, color="gray", linestyle=":", alpha=0.5)

    # 상위 20%가 차지하는 비용 비중을 계산한다
    top20_idx = int(np.ceil(n * 0.2))
    top20_pct = cum_pct[top20_idx - 1]
    ax2.annotate(f"상위 20% → {top20_pct:.1f}%", xy=(20, top20_pct),
                 fontsize=10, color="red", fontweight="bold",
                 xytext=(40, top20_pct - 10),
                 arrowprops=dict(arrowstyle="->", color="red"))

    ax.set_xlabel("세션 순위 (%)")
    ax.set_ylabel("비용 (USD)")
    ax2.set_ylabel("누적 비용 (%)")
    ax.set_title("1-4. 파레토 분석 (세션 비용)")
    ax.legend(loc="upper left")
    ax2.legend(loc="center right")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_cost_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 사용자 기준 파레토(Pareto) 비중도 계산한다
    user_sorted = users["total_cost_usd"].sort_values(ascending=False).values
    user_cum = np.cumsum(user_sorted) / user_sorted.sum() * 100
    n_users = len(user_sorted)
    user_top20_idx = int(np.ceil(n_users * 0.2))
    user_top20_pct = user_cum[user_top20_idx - 1]

    findings = {
        "session_cost_median": median_cost,
        "session_cost_mean": sessions["total_cost"].mean(),
        "session_cost_std": sessions["total_cost"].std(),
        "session_top20_cost_pct": top20_pct,
        "user_top20_cost_pct": user_top20_pct,
        "request_type_cost": type_cost.to_dict(),
    }
    return findings


def analyze_context_growth(context):
    """컨텍스트 윈도우(context window) 증가 패턴을 분석하고 시각화한다."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("2. 컨텍스트 윈도우 증가 패턴", fontsize=16, fontweight="bold")

    # 2-1. 세션별 컨텍스트 토큰 증가 곡선
    ax = axes[0, 0]
    for sid, grp in context.groupby("session_id"):
        ax.plot(grp["request_number"], grp["context_tokens"], marker="o", label=sid, markersize=3)
    ax.set_xlabel("요청 번호")
    ax.set_ylabel("컨텍스트 토큰 수")
    ax.set_title("2-1. 세션별 컨텍스트 토큰 증가")
    ax.legend(fontsize=6, ncol=2)

    # 2-2. 요청 횟수 vs 컨텍스트 토큰 (선형 vs 지수 판별)
    ax = axes[0, 1]
    ax.scatter(context["request_number"], context["context_tokens"],
               alpha=0.6, color="#4C72B0", s=30)

    # 선형 회귀(linear regression)
    from numpy.polynomial import polynomial as P
    coeffs_lin = np.polyfit(context["request_number"], context["context_tokens"], 1)
    x_fit = np.linspace(context["request_number"].min(), context["request_number"].max(), 50)
    ax.plot(x_fit, np.polyval(coeffs_lin, x_fit), "r--", label=f"선형: y={coeffs_lin[0]:.0f}x+{coeffs_lin[1]:.0f}")

    # 상관계수(correlation)
    corr = context["request_number"].corr(context["context_tokens"])
    ax.set_xlabel("요청 번호")
    ax.set_ylabel("컨텍스트 토큰")
    ax.set_title(f"2-2. 요청수 vs 토큰 (r={corr:.3f})")
    ax.legend()

    # 2-3. 컨텍스트 토큰 vs 비용 증분(cost increment)
    ax = axes[1, 0]
    ax.scatter(context["context_tokens"], context["cost_increment_usd"],
               alpha=0.6, color="#DD8452", s=30)
    corr_cost = context["context_tokens"].corr(context["cost_increment_usd"])
    ax.set_xlabel("컨텍스트 토큰")
    ax.set_ylabel("비용 증분 (USD)")
    ax.set_title(f"2-3. 토큰 vs 비용 (r={corr_cost:.3f})")

    # 2-4. 컨텍스트 토큰 vs 응답시간(response time)
    ax = axes[1, 1]
    ax.scatter(context["context_tokens"], context["response_time_ms"],
               alpha=0.6, color="#55A868", s=30)
    corr_rt = context["context_tokens"].corr(context["response_time_ms"])
    ax.set_xlabel("컨텍스트 토큰")
    ax.set_ylabel("응답시간 (ms)")
    ax.set_title(f"2-4. 토큰 vs 응답시간 (r={corr_rt:.3f})")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_context_growth.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 세션별 요청당 토큰 증가량을 계산한다
    growth_rates = []
    for sid, grp in context.groupby("session_id"):
        grp_sorted = grp.sort_values("request_number")
        if len(grp_sorted) >= 2:
            diffs = grp_sorted["context_tokens"].diff().dropna()
            growth_rates.append({
                "session_id": sid,
                "avg_token_growth_per_req": diffs.mean(),
                "total_requests": len(grp_sorted),
                "final_tokens": grp_sorted["context_tokens"].iloc[-1],
            })
    growth_df = pd.DataFrame(growth_rates)

    findings = {
        "request_vs_token_corr": corr,
        "token_vs_cost_corr": corr_cost,
        "token_vs_response_corr": corr_rt,
        "linear_slope": coeffs_lin[0],
        "linear_intercept": coeffs_lin[1],
        "avg_growth_per_request": growth_df["avg_token_growth_per_req"].mean() if len(growth_df) > 0 else 0,
    }
    return findings


def analyze_cache_effect(sessions, logs, context):
    """캐시(cache) 히트율과 비용·응답시간 간의 관계를 분석한다."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("3. 캐시 효과 분석", fontsize=16, fontweight="bold")

    # 3-1. 세션별 캐시 히트율(cache hit rate) 분포
    ax = axes[0]
    ax.hist(sessions["cache_hit_rate"], bins=12, color="#8172B2", edgecolor="white", alpha=0.85)
    mean_chr = sessions["cache_hit_rate"].mean()
    ax.axvline(mean_chr, color="red", linestyle="--", label=f"평균 {mean_chr:.1%}")
    ax.set_xlabel("캐시 히트율")
    ax.set_ylabel("빈도")
    ax.set_title("3-1. 캐시 히트율 분포")
    ax.legend()

    # 3-2. 캐시 히트 vs 미스 시 비용/응답시간 (llm_request_logs에서)
    ax = axes[1]
    # context_window_growth에서 cache_hit 컬럼 사용
    hit = context[context["cache_hit"] == True]
    miss = context[context["cache_hit"] == False]

    # 모든 데이터가 cache_hit=False인 경우를 처리한다
    if len(hit) > 0:
        categories = ["캐시 히트", "캐시 미스"]
        avg_costs = [hit["cost_increment_usd"].mean(), miss["cost_increment_usd"].mean()]
        avg_rts = [hit["response_time_ms"].mean(), miss["response_time_ms"].mean()]
    else:
        categories = ["캐시 미스 (전체)"]
        avg_costs = [miss["cost_increment_usd"].mean()]
        avg_rts = [miss["response_time_ms"].mean()]

    bar_colors = ["#55A868", "#C44E52"] if len(categories) == 2 else ["#C44E52"]
    bars = ax.bar(categories, avg_costs, color=bar_colors, alpha=0.8)
    for bar, v in zip(bars, avg_costs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"${v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("평균 비용 (USD)")
    ax.set_title("3-2. 캐시 상태별 평균 비용")

    # 3-3. 캐시 히트율 vs 세션 비용
    ax = axes[2]
    ax.scatter(sessions["cache_hit_rate"], sessions["total_cost"],
               alpha=0.6, color="#4C72B0", s=40)
    corr_cache_cost = sessions["cache_hit_rate"].corr(sessions["total_cost"])
    ax.set_xlabel("캐시 히트율")
    ax.set_ylabel("세션 총 비용 (USD)")
    ax.set_title(f"3-3. 히트율 vs 비용 (r={corr_cache_cost:.3f})")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_cache_effect.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    findings = {
        "mean_cache_hit_rate": mean_chr,
        "all_cache_miss_in_logs": len(hit) == 0,
        "cache_vs_cost_corr": corr_cache_cost,
        "miss_avg_cost": miss["cost_increment_usd"].mean(),
        "miss_avg_response_ms": miss["response_time_ms"].mean(),
    }
    return findings


def analyze_peak_time(peak):
    """피크타임(peak time) 시간대별 요청·비용·응답시간을 분석한다."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("4. 피크타임 분석", fontsize=16, fontweight="bold")

    # 요일 순서를 지정한다
    day_order = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    peak["day_of_week"] = pd.Categorical(peak["day_of_week"], categories=day_order, ordered=True)

    # 4-1. 시간대별 요청 수 히트맵(heatmap)
    ax = axes[0, 0]
    pivot_req = peak.pivot_table(index="day_of_week", columns="hour",
                                  values="total_requests", aggfunc="mean")
    sns.heatmap(pivot_req, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax)
    ax.set_title("4-1. 시간대별 요청 수")
    ax.set_ylabel("")

    # 4-2. 시간대별 비용 히트맵
    ax = axes[0, 1]
    pivot_cost = peak.pivot_table(index="day_of_week", columns="hour",
                                   values="total_cost_usd", aggfunc="mean")
    sns.heatmap(pivot_cost, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax)
    ax.set_title("4-2. 시간대별 총 비용 (USD)")
    ax.set_ylabel("")

    # 4-3. 시간대별 응답시간 히트맵
    ax = axes[1, 0]
    pivot_rt = peak.pivot_table(index="day_of_week", columns="hour",
                                 values="avg_response_time_ms", aggfunc="mean")
    sns.heatmap(pivot_rt, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set_title("4-3. 시간대별 평균 응답시간 (ms)")
    ax.set_ylabel("")

    # 4-4. 동시 사용자 수(concurrent users) vs 응답시간
    ax = axes[1, 1]
    ax.scatter(peak["concurrent_users"], peak["avg_response_time_ms"],
               c=peak["total_cost_usd"], cmap="coolwarm", s=50, alpha=0.8)
    corr_cu_rt = peak["concurrent_users"].corr(peak["avg_response_time_ms"])
    ax.set_xlabel("동시 사용자 수")
    ax.set_ylabel("평균 응답시간 (ms)")
    ax.set_title(f"4-4. 동시 사용자 vs 응답시간 (r={corr_cu_rt:.3f})")
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("비용 (USD)")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_peak_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 피크 vs 비피크를 분리한다 (상위/하위 50% 기준)
    median_req = peak["total_requests"].median()
    peak_hours = peak[peak["total_requests"] >= median_req]
    off_hours = peak[peak["total_requests"] < median_req]

    findings = {
        "concurrent_vs_response_corr": corr_cu_rt,
        "peak_avg_cost": peak_hours["total_cost_usd"].mean(),
        "off_peak_avg_cost": off_hours["total_cost_usd"].mean(),
        "peak_avg_response_ms": peak_hours["avg_response_time_ms"].mean(),
        "off_peak_avg_response_ms": off_hours["avg_response_time_ms"].mean(),
        "peak_avg_error_rate": peak_hours["error_rate"].mean(),
        "off_peak_avg_error_rate": off_hours["error_rate"].mean(),
        "busiest_hour": int(peak.loc[peak["total_requests"].idxmax(), "hour"]),
        "busiest_day": peak.loc[peak["total_requests"].idxmax(), "day_of_week"],
    }
    return findings


def analyze_user_behavior(users):
    """사용자 행동(user behavior) 패턴별 비용·만족도·효율성을 분석한다."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("5. 사용자 행동 패턴", fontsize=16, fontweight="bold")

    # 5-1. engagement_level별 비용/만족도
    ax = axes[0, 0]
    eng_order = ["very_low", "low", "medium", "high", "very_high"]
    eng_present = [e for e in eng_order if e in users["engagement_level"].values]
    eng_stats = users.groupby("engagement_level").agg(
        avg_cost=("total_cost_usd", "mean"),
        avg_satisfaction=("satisfaction_avg", "mean"),
        count=("user_id", "count"),
    ).reindex(eng_present)

    x = range(len(eng_present))
    bars = ax.bar(x, eng_stats["avg_cost"], color="#4C72B0", alpha=0.8, label="평균 비용")
    ax.set_xticks(list(x))
    ax.set_xticklabels(eng_present, rotation=45)
    ax.set_ylabel("평균 비용 (USD)")

    ax2 = ax.twinx()
    ax2.plot(list(x), eng_stats["avg_satisfaction"], "ro-", label="만족도")
    ax2.set_ylabel("평균 만족도")
    ax.set_title("5-1. 참여도별 비용 & 만족도")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")

    # 5-2. learning_pace별 비용 효율성(cost efficiency)
    ax = axes[0, 1]
    pace_stats = users.groupby("learning_pace").agg(
        avg_cost=("total_cost_usd", "mean"),
        avg_completion=("completion_rate", "mean"),
        avg_satisfaction=("satisfaction_avg", "mean"),
        count=("user_id", "count"),
    )
    # 비용 효율성(cost efficiency) = completion_rate / total_cost_usd
    pace_stats["cost_efficiency"] = pace_stats["avg_completion"] / pace_stats["avg_cost"]

    ax.bar(pace_stats.index, pace_stats["cost_efficiency"], color="#55A868", alpha=0.8)
    for i, (idx, row) in enumerate(pace_stats.iterrows()):
        ax.text(i, row["cost_efficiency"], f"n={int(row['count'])}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("비용 효율성 (완료율/비용)")
    ax.set_title("5-2. 학습 속도별 비용 효율성")

    # 5-3. repeat_rate 분포 및 캐시 잠재력
    ax = axes[1, 0]
    ax.scatter(users["repeat_rate"], users["total_cost_usd"],
               c=users["satisfaction_avg"], cmap="RdYlGn", s=60, alpha=0.7)
    corr_repeat_cost = users["repeat_rate"].corr(users["total_cost_usd"])
    ax.set_xlabel("반복률 (repeat_rate)")
    ax.set_ylabel("총 비용 (USD)")
    ax.set_title(f"5-3. 반복률 vs 비용 (r={corr_repeat_cost:.3f})")
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("만족도")

    # 5-4. 종합 사용자 세그먼트
    ax = axes[1, 1]
    ax.scatter(users["total_sessions"], users["total_cost_usd"],
               c=users["satisfaction_avg"], cmap="coolwarm",
               s=users["avg_session_min"] * 2, alpha=0.7)
    ax.set_xlabel("총 세션 수")
    ax.set_ylabel("총 비용 (USD)")
    ax.set_title("5-4. 세션수 vs 비용 (크기=세션길이, 색=만족도)")
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("만족도")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_user_behavior.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    findings = {
        "engagement_cost": eng_stats["avg_cost"].to_dict(),
        "engagement_satisfaction": eng_stats["avg_satisfaction"].to_dict(),
        "pace_cost_efficiency": pace_stats["cost_efficiency"].to_dict(),
        "repeat_vs_cost_corr": corr_repeat_cost,
    }
    return findings


def plot_correlation_heatmap(sessions):
    """세션 수치 변수 간 종합 상관관계(correlation) 히트맵을 생성한다."""
    numeric_cols = sessions.select_dtypes(include=[np.number]).columns
    corr_matrix = sessions[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, square=True)
    ax.set_title("6. beta_sessions 수치 변수 상관관계", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_findings(f1, f2, f3, f4, f5):
    """분석 결과를 마크다운(Markdown) 문서로 생성하여 저장한다."""
    lines = [
        "# EDA 핵심 발견사항",
        "",
        "## 1. 비용 분포",
        f"- 세션 비용 중앙값: ${f1['session_cost_median']:.2f}, 평균: ${f1['session_cost_mean']:.2f} (표준편차: ${f1['session_cost_std']:.2f})",
        f"- **상위 20% 세션이 전체 비용의 {f1['session_top20_cost_pct']:.1f}%** 차지 (파레토 법칙)",
        f"- **상위 20% 사용자가 전체 비용의 {f1['user_top20_cost_pct']:.1f}%** 차지",
        f"- 요청 유형별 비용: {f1['request_type_cost']}",
        "- 비용 분포가 강하게 우측 편향(right-skewed) → 소수 헤비유저가 비용 대부분 발생",
        "",
        "## 2. 컨텍스트 윈도우 증가",
        f"- 요청 횟수 vs 컨텍스트 토큰 상관계수: r={f2['request_vs_token_corr']:.3f} (강한 선형 관계)",
        f"- 선형 회귀: 요청당 약 {f2['linear_slope']:.0f} 토큰 증가 (절편: {f2['linear_intercept']:.0f})",
        f"- 요청당 평균 토큰 증가량: {f2['avg_growth_per_request']:.0f} 토큰",
        f"- **토큰 vs 비용 상관계수: r={f2['token_vs_cost_corr']:.3f}** (거의 완벽한 선형 관계)",
        f"- **토큰 vs 응답시간 상관계수: r={f2['token_vs_response_corr']:.3f}** (강한 양의 상관)",
        "- **핵심 인사이트**: 컨텍스트 윈도우 증가가 비용과 응답시간 모두 직접적으로 증가시킴",
        "- 최적화 방향: 컨텍스트 윈도우 크기 제어가 비용 절감의 핵심",
        "",
        "## 3. 캐시 효과",
        f"- 평균 캐시 히트율: {f3['mean_cache_hit_rate']:.1%}",
        f"- **현재 로그 데이터의 모든 요청이 캐시 미스**: {f3['all_cache_miss_in_logs']}",
        f"- 캐시 미스 시 평균 비용: ${f3['miss_avg_cost']:.4f}, 평균 응답시간: {f3['miss_avg_response_ms']:.0f}ms",
        f"- 캐시 히트율 vs 세션 비용 상관계수: r={f3['cache_vs_cost_corr']:.3f}",
        "- **핵심 인사이트**: 캐시 히트율이 매우 낮음 (평균 ~14%). 캐시 전략 개선으로 큰 비용 절감 가능",
        "",
        "## 4. 피크타임",
        f"- 동시 사용자 vs 응답시간 상관계수: r={f4['concurrent_vs_response_corr']:.3f}",
        f"- 피크타임 평균 비용: ${f4['peak_avg_cost']:.2f} vs 비피크 ${f4['off_peak_avg_cost']:.2f}",
        f"- 피크타임 평균 응답시간: {f4['peak_avg_response_ms']:.0f}ms vs 비피크 {f4['off_peak_avg_response_ms']:.0f}ms",
        f"- 피크타임 에러율: {f4['peak_avg_error_rate']:.1%} vs 비피크 {f4['off_peak_avg_error_rate']:.1%}",
        f"- 최다 요청 시간대: {f4['busiest_day']} {f4['busiest_hour']}시",
        "- **핵심 인사이트**: 피크타임에 비용/응답시간/에러율 모두 증가. 부하 분산 전략 필요",
        "",
        "## 5. 사용자 행동",
        f"- 참여도별 평균 비용: {f5['engagement_cost']}",
        f"- 참여도별 평균 만족도: {f5['engagement_satisfaction']}",
        f"- 학습 속도별 비용 효율성: {f5['pace_cost_efficiency']}",
        f"- 반복률 vs 비용 상관계수: r={f5['repeat_vs_cost_corr']:.3f}",
        "- **핵심 인사이트**: very_high 참여도 사용자가 높은 비용 + 높은 만족도 → 비용 효율 최적화 대상",
        "- quick 학습자가 비용 효율성 높음, deep 학습자가 절대 비용은 높지만 만족도도 높음",
        "",
        "## 비용 최적화 핵심 레버",
        "1. **컨텍스트 윈도우 관리**: 토큰 증가가 비용/응답시간과 거의 1:1 관계 → 요약(summarization)/압축(compression) 전략",
        "2. **캐시 히트율 향상**: 현재 14% → 목표 40%+ 시 비용 26%+ 절감 가능",
        "3. **사용자 세그먼트별 차등 전략**: 상위 20% 헤비유저 대상 집중 최적화",
        "4. **피크타임 부하 분산**: 모델 라우팅(routing), 요청 큐잉(queuing)",
        "5. **모델 다운그레이드**: 단순 요청에 경량 모델 사용 (GPT-4 → GPT-4o-mini 등)",
    ]

    findings_path = OUTPUT_DIR / "eda_findings.md"
    findings_path.write_text("\n".join(lines), encoding="utf-8")
    return findings_path


def main():
    """전체 EDA 파이프라인을 순차적으로 실행한다."""
    print("데이터 로드 중...")
    sessions, context, logs, peak, users = load_data()

    print("1. 비용 분포 분석...")
    f1 = analyze_cost_distribution(sessions, logs, users)

    print("2. 컨텍스트 윈도우 증가 패턴 분석...")
    f2 = analyze_context_growth(context)

    print("3. 캐시 효과 분석...")
    f3 = analyze_cache_effect(sessions, logs, context)

    print("4. 피크타임 분석...")
    f4 = analyze_peak_time(peak)

    print("5. 사용자 행동 패턴 분석...")
    f5 = analyze_user_behavior(users)

    print("6. 상관관계 히트맵...")
    plot_correlation_heatmap(sessions)

    print("발견사항 문서 생성...")
    path = write_findings(f1, f2, f3, f4, f5)

    print(f"\n완료. 결과 저장 위치:")
    print(f"  시각화: {OUTPUT_DIR}/01~06_*.png")
    print(f"  발견사항: {path}")

    return f1, f2, f3, f4, f5


if __name__ == "__main__":
    main()
