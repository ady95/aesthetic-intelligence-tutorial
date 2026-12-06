# ch07_ontology — 07장 미적 온톨로지

연구 질문: RQ7

상태: 07-1~07-5 완료 (온톨로지 v0.1, LLM 초안 추출, 검토 절차·검정력 시뮬레이션, VLM 근거 실험, 설명·유지보수 측정). 전문가 검토와 사람 데이터 판단은 B단계 이후

## 온톨로지 (`ontology/`, `src/aesthetic_intel/ontology.py`)

- 원본: `ontology/aesthetic_ontology_v0.1.json` (용어 38 · 특성 34 · 관계 20 · 규칙 13 · 근거 4 · 맥락 3 · 취향 모형 2)
- 형식: `ontology/schema/aesthetic_ontology.schema.json` (JSON Schema 2020-12)
- 모듈: 형식·참조 검사, RDF(Turtle) 왕복, 규칙 추론기(점수 = 규칙 기여의 합), 검토 상태 전이(`TRANSITIONS`, `transition`, `history_errors`), 검토 양식(`review_form`)
- 추론에 쓸 규칙: `USABLE["research"]`(반박·거부·폐기 제외), `USABLE["production"]`(전문가 승인 또는 데이터 지지만)

## 실행

```bash
uv sync --extra ontology --extra features
uv run python experiments/ch07_ontology/07_1_ontology.py            # 형식·신뢰도 대조·RDF 왕복·규칙 적용 범위
uv run python experiments/ch07_ontology/07_2_llm_extraction.py      # LLM 3종 × 10회 규칙 추출 (OpenAI·DeepSeek 키 필요, 텍스트만)
uv run python experiments/ch07_ontology/07_3_review_power.py        # 검토 워크플로 + 데이터 판단 검정력 (약 11분, 8프로세스)
uv run python experiments/ch07_ontology/07_4_vlm_grounding.py       # VLM 근거 6변형 1,728회 (OpenAI 키, 약 9달러)
uv run python experiments/ch07_ontology/07_4_rule_prior.py          # 규칙 사전지식 가상 시나리오 (약 16분)
uv run python experiments/ch07_ontology/07_5_explain_maintain.py    # 추적·충실도·유지보수 (07-4 결과를 읽음)
```

- 07-1·07-4·07-5는 03-2 결과와 03-4 렌더 배치가 필요하다. 렌더 재측정은 `data/features/`에 캐시한다
- 07-2는 DeepSeek(미국 밖 서버)에 어휘와 지시문(텍스트)만 보낸다. 07-4는 합성 인물 렌더만 OpenAI로 보낸다
- API 실험은 `--resume <폴더>`로 실패 건만 다시 묻고, `--analyze <폴더>`로 분석만 다시 한다
- 07-3은 07-2 결과가 있으면 LLM 안정 원자 중 v0.1에 없는 것을 검토 대기열(`review_queue_llm.csv`)에 올린다

## 07-1 결과 (2026-12-06)

- 스키마·참조 오류 0, 규칙 13개 중 10개 판정 가능, RDF 1,752 triples 왕복 무손실, 03-2 신뢰도 표 12개 일치
- 05-1 후보 얼굴 안 서로 다른 점수 7.33개, 길이·숱을 다루는 규칙 0개, 렌더 10조건 변화 중 설계값 규칙 몫은 4조건

## 07-2 결과

- 안정 비율(10회 중 6회 이상) terra 0.303, sol 0.225, deepseek-v4-pro 0.009, 문헌 인용 0건(모두 현장 관행)
- 기준 원자 재현 0.267~0.333, 같은 회사 쌍 Jaccard 0.583 vs 다른 회사 0.100·0.111

## 07-3 결과

- 금지 전이 53개 전부 거부, 운영용 규칙 0개
- b = 0.5(전형적 효과), 고객 50명 지지 비율 문턱 0.475 / 연속 0.560, 0.8에는 고객 200명 필요
- b = 0 거짓 지지 최대 0.055(척도 간접 경로), 대조 세계 0.020~0.040

## 07-4 결과

- VLM: onto_full에서 온톨로지 점수와의 얼굴 안 상관 terra 0.127 → 0.404, sol 0.178 → 0.364, 비선호 단서 하락 20~40% 감소, 모델 간 일치는 낮아짐
- 가상: 정확한 규칙 성분 +0.006, 무작위 -0.001, 규칙만 쓰면 오차 1에서 -0.048~-0.082

## 07-5 결과

- 기여 1,541건 구조상 추적 100%, 품질까지 추적 0%(근거 미검증), 원인 정밀도 0.499(두께 0.000)
- 편집 3종 검사 통과, 영향 재계산 0.04초 미만 vs VLM 재평가 288회 1.63달러
