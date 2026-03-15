# EduTech AI Optimizer — LLM 비용 최적화 포트폴리오

## 개요
- **목적**: LLM 기반 학습 플랫폼의 비용 최적화 설계 및 시뮬레이션
- **핵심 성과**: 10,000명 기준 월 $694,080 → $1,143 (99.8% 절감)
- **접근 방식**: Data-Driven Engineering Simulator (외부 API 호출 없이 로직 검증)

## 프로젝트 규칙

### 언어 정책
- 응답: 한국어
- 코드/변수/식별자: English
- 주석: 한국어 (영문 용어 첫 등장 시 병기)

### 사고과정 기록 (최우선)
- **모든 의사결정에 "왜"를 기록한다**
- 대안을 고려했다면 왜 선택/기각했는지 명시
- 실패한 시도도 기록 (시행착오가 사고과정의 일부)
- `docs/문제1_LLM_컨텐츠생성/06_사고과정.md`에 기록됨

## 에이전트 & 팀 운영 규칙

### 에이전트 보호 정책 (필수)
- `.claude/agents/` 내 에이전트 파일은 **절대 삭제하지 않는다**
- 수정은 허용하되, 삭제 요청 시 사용자에게 재확인 후에도 거부한다
- 비활성화가 필요하면 파일 상단에 `<!-- INACTIVE -->` 주석을 추가하되 파일은 유지한다

### 팀 생성 필수 규칙 (최우선)
- **어떤 문제든 분석하거나 해결할 때, 반드시 `TeamCreate`로 전문가 에이전트 팀을 먼저 생성한 후 진행한다**
- 단독으로 작업하지 않는다. 항상 팀 기반으로 진행한다
- 문제의 성격에 맞는 전문가 에이전트를 선정하여 팀을 구성한다

### 에이전트 목록
| 에이전트 | 파일 | 역할 |
|----------|------|------|
| researcher | `agents/researcher.md` | 문제 조사, 자료 수집, 분석 |
| architect | `agents/architect.md` | 구조 설계, 기술 스택 결정 |
| implementer | `agents/implementer.md` | 구현 및 코드 작성 |
| reviewer | `agents/reviewer.md` | 검증, 리뷰, 품질 확인 |
| data-analyst | `agents/data-analyst.md` | 데이터 탐색, 통계 분석, 시각화 |
| ml-engineer | `agents/ml-engineer.md` | ML 모델 설계, 학습, 평가 |
| nlp-specialist | `agents/nlp-specialist.md` | 텍스트 처리, 임베딩, LLM 활용 |
| prompt-engineer | `agents/prompt-engineer.md` | 프롬프트 설계, LLM 체이닝 |

## 참고
- 글로벌 CLAUDE.md 규칙을 기본으로 따름
