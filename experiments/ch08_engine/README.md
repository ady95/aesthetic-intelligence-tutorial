# ch08_engine — 08장 Aesthetic Intelligence Engine

연구 질문: RQ8

상태: 08-1~08-5 완료 (엔진 aie_v0.1, 실제 렌더 엔진 적용·VLM 2,340회, 순위 API, 가상 세계 모형 비교, 단계별 비용). 사람 평가로 하는 검증은 B단계 이후

## 엔진 (`src/aesthetic_intel/engine.py`, `src/aesthetic_intel/engine_api.py`)

- 엔진: G 형태 조화(온톨로지 규칙), S 집단, E 전문가, P 고객 본인, I 목표 적합도(렌더 측정 강도), V VLM 어울림
- 결합: 쌍 비교 로지스틱 모형. 공통 가중치 + 고객별 후보 보정 b(라플라스 근사), 빠진 엔진은 0으로 채우고 불확실성에 가중치²를 더함
- 게이트: fail(범위 밖·미지원 범주·렌더 없음·Gate 미통과)은 순위에서 뺌, flag(측정 실패·플랫폼 경고·VLM 자연스러움 ≤ 2)는 사유 표시
- 설명: 블록별 기여의 합 = 점수 (가법성)
- API: `GET /v1/health`, `POST /v1/evaluate`. 상태를 저장하지 않음(고객 쌍 응답 전체를 요청마다 보냄), 응답에 이미지·경로·VLM 원문 없음

```bash
uv sync --extra app --extra ontology --extra features
uv run python -m aesthetic_intel.engine_api --port 8766      # 사전 가중치 모형, 기본 127.0.0.1
```

## 실행

```bash
uv sync --extra features --extra ontology --extra app --extra ml
uv run python experiments/ch08_engine/08_1_architecture.py     # 구조 계약 + 가상 세계 보정·피드백 (약 1분)
uv run python experiments/ch08_engine/08_2_engines.py          # VLM 2,340회 (OpenAI 키, 약 11달러) + 분석
uv run python experiments/ch08_engine/08_3_ranking_api.py      # 게이트·API·재렌더·피드백 봇 (08-2 결과를 읽음)
uv run python experiments/ch08_engine/08_4_model_compare.py    # M0~M7·제거 실험, 12개 세계 × 100회 (약 5분, 8프로세스)
uv run python experiments/ch08_engine/08_4_baselines.py        # 사후 분석: 고객 정보만 쓴 기준선, VLM + 고객 정보 (08-4 결과를 읽음, 약 5분)
uv run python experiments/ch08_engine/08_5_cost.py             # 단계별 시간·비용 (GPU, 08-2·08-3·08-4 결과를 읽음)
uv run python experiments/ch08_engine/08_5_profile_cv.py       # CV 측정 단계 cProfile 분해
```

- 03-2 결과, 05-2 렌더 배치, 07장 온톨로지가 필요하다
- 08-2는 합성 인물 렌더만 OpenAI로 보낸다. `--resume <폴더>`로 실패 건만 다시 묻고, `--analyze <폴더>`로 분석만 다시 한다
- 08-3 지연(H3-2)은 다른 무거운 작업과 동시에 돌리면 기준(p95 50 ms)을 넘을 수 있다

## 08-1 결과 (2026-12-06)

- 실제 입력: G 330·I 318 판정 가능, 게이트 pass 311·flag 49, 가법성 오차 1.1e-16, 불확실성 ±1.47
- 가상: 확신 하위 20% 보류 시 정확도 +0.052(쌍 0)·+0.056(쌍 32), ECE 0.041·0.024, 보정 기울기 1.33·1.19(소심함), 결측 분산 반영은 ECE를 낮추지 못함(H1-4 기각)

## 08-2 결과

- 2,340회 성공, terra 3.54달러·sol 7.28달러(단가 기준일 2026-12-03)
- 얼굴 안 ICC terra 0.664·sol 0.710, 재렌더 잡음 비율 G 0·측정 강도 0.650·terra 0.793·sol 0.608(H2-2 기각)
- 어울림 ~ 자연스러움 0.544·0.624(H2-5 기각, 후광), 어울림 ~ G 0.106·−0.115, terra ~ sol 0.503

## 08-3 결과

- 게이트 pass 256·flag 104, 05-3에서 눈으로 찾은 실패 얼굴 F03·M02 22장 모두 flag, 다른 얼굴 82/308 flag
- API 계약 통과, 비정상 요청 6종 422, p95 15.9 ms(부하 중 51.0 ms), 재렌더 후 1순위 유지 0.833
- 피드백 봇: 0.775 → 0.772(쌍 8) → 0.845(쌍 32)

## 08-4 결과

- M6 − M1 +0.215~+0.338(모든 세계), M1은 ν = 1에서도 M0보다 낮음(H4-7 기각)
- 제거 시 하락 b 0.036~0.068, P 0.011~0.028, 나머지 ±0.003 이내, CV는 빼면 조금 오름
- Full − (Full − V) ±0.0005, M7 − M6 ±0.0003, 고객 30명으로 M7 > M6 검출률 0.01~0.09

## 08-5 결과

- 고객 1명: 렌더 162.8초, CV GPU 16.9초(CPU 38.3초), VLM terra 7.6초·0.036달러, 결합 0.42 ms
- CV 시간의 72.7%가 전체 이미지 Lab 변환(이미지당 3회), SegFormer는 9.9%
- 임베딩 12장 CLIP 0.29초·SigLIP 0.25초, 1 GB 미만. 파레토 경계는 모든 세계에서 Full − V
