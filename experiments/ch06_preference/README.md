# ch06_preference — 06장 개인화 미적 평가 모델

연구 질문: RQ6

상태: 06-1~06-5 완료 (가상 시나리오로 절차 검증, 06-4 1부는 실제 렌더 측정). 사람 평가 수집 후 같은 스크립트로 재실행

## 가상 취향 세계 (`src/aesthetic_intel/preference.py`)

사람 데이터가 없으므로 답을 아는 세계에서 학습 방법과 평가 절차를 검증한다.

- 실제 값: 합성 인물 30명의 후보 12종 디자인 파라미터(05-1), 얼굴 기하(03-1 `features.csv`, 먼저 03-1 실행 필요)
- 가상: 고객 효용 u = √(1-π)·공유 취향 + √π·개인 취향(공유 취향과 상관 0), 이상점 모형(디자인 파라미터의 2차 함수)
- 관측: 전문가 5명·일반 평가자 5명 어울림, 고객 본인 어울림, 05-4 일정 쌍 비교 54쌍(검증 16 / 학습 32 / 재질문 6)
- 시나리오: 개인 취향 몫 π = 0.25 / 0.5 / 0.75, 반복 100회

## 실행

```bash
uv sync --extra features --extra stats --extra ml --extra bayes
uv run python experiments/ch06_preference/06_1_bfs.py              # BFS 고정·학습·고객별 가중치 (약 1.5분)
uv run python experiments/ch06_preference/06_2_bradley_terry.py    # 공통·고객별·혼합 BT 학습 곡선 (약 5분)
uv run python experiments/ch06_preference/06_3_bayesian.py         # 계층 베이즈, 보정, PyMC 대조 (--skip-mcmc)
uv run python experiments/ch06_preference/06_4_embedding_ltr.py    # CLIP·SigLIP 해독(GPU) + LambdaMART
uv run python experiments/ch06_preference/06_5_active_learning.py  # 질문 선택 전략
uv run python experiments/ch06_preference/06_1_sensitivity.py      # 사후 분석: 응답 방식, 고객 수 × 쌍 수 (약 7분, 8프로세스)
uv run python experiments/ch06_preference/06_3_query_check.py      # 사후 분석: 라플라스 근사로 고른 다음 질문 점검 (약 15분, --workers 6)
```

06-4는 05-2 렌더 배치(`data/renders/05_2_*`)가 필요하고, 임베딩을 `data/embeddings/`에 캐시한다.

## 06-1 결과 (2026-12-06)

- 학습 가중치의 P(고객 본인 평가) 몫 0.457/0.600/0.696 (고정 0.25) → 고정 BFS는 π = 0.75에서 P 하나보다 낮음
- 검증 480쌍의 관측 정확도는 반복 간 ±0.03~0.04 흔들림 → 0.02~0.04 차이 판정 불가 (H1-1~5 모두 기각)
- 신규 고객 단계에서 학습·고정 가중치 차이 ±0.003, G-E 상관 0.689, G 몫 95% 범위 0.003~0.208

## 06-2 결과

- 참 순서 일치율 +0.02(하한) 최소 쌍 수: π = 0.25 → 24, 0.5 → 12, 0.75 → 6 (H2-2 지지)
- 같은 응답 12개면 어울림 평가가 쌍 비교보다 정확 (π = 0.5 참 순서 -0.035), 특성 단위 개인화 이득 없음

## 06-4 결과

- 실제 렌더: 형태 5종 정확도 0.49~0.59, 기법 0.87~1.00, 연속 파라미터 R² 평균 0.05~0.24, 눈썹 크롭이 얼굴 전체보다 낮음
- 가상: 임베딩 순위 모형 NDCG@3이 디자인 파라미터보다 0.017~0.030 낮음, LambdaMART·제곱항 이득 없음

## 06-3 결과

- 결합 모형(공통 가중치 + 고객별 b) 경험적 베이즈 τ 1.010/1.420/1.739 ≈ 참 크기 2√π (따로 맞추면 0.26~0.34 작음)
- Brier: hier_bayes - mle n = 12 -0.075/-0.065/-0.056 (H3-1 지지), 순위 손실 없음 (H3-4 지지)
- 사후 적분: ECE 0.065 → 0.048이지만 참 확률 오차 0.181 → 0.193 (보정 ≠ 정확), PyMC τ 1.90 [1.32, 2.65] vs 라플라스 1.50

## 06-5 결과

- π = 0.5: schedule 24개 참 순서 0.832 ≈ bald 16개 0.833, schedule 24개 Top-1 0.413 ≈ duel_ts 6개 0.407
- 질문 8개 시점 차이(+0.014~0.017, Top-1 +0.08~0.16)는 고객 30명 흔들림 안 → H5-1~4 기각
- RQ6(가상): 질문 8개 참 순서 향상 +0.035/+0.061/+0.091 (π 0.25/0.5/0.75), 사람 데이터 판정은 B단계 이후

## 실험 계획

- 06-1 Beauty Fit Score 기본 모델 (완료)
- 06-2 Bradley-Terry 선호 학습 (완료)
- 06-3 Bayesian Preference Learning (완료)
- 06-4 이미지 임베딩 + Learning-to-Rank (완료)
- 06-5 Active Learning으로 질문 수 줄이기 (완료)
