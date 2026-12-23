# ch04_vlm — 04장 멀티모달 AI(VLM)의 미적 판단 능력

연구 질문: RQ5 (최신 멀티모달 AI는 미적 판단을 잘하는가)

상태: 04-1~04-5 완료 (03-4 렌더 44장 + 원본 4장), 04-5 다른 회사 VLM 대조 보완. 인간 평가와의 일치도(04-5)는 05장 평가 수집 후.

## 실행

```bash
uv sync --extra features --extra ml
# 03-4 렌더 배치와 분석 결과(renders.csv)가 먼저 있어야 한다
uv run python experiments/ch04_vlm/04_1_vlm_pipeline.py \
    --batch data/renders/03_4_<배치ID> --measured results/<03-4 분석 폴더>/renders.csv
uv run python experiments/ch04_vlm/04_1_vlm_pipeline.py --analyze results/<04-1 폴더> \
    --measured results/<03-4 분석 폴더>/renders.csv   # 재분석만

# 04-2: API 모델 8종 → 로컬 모델(GPU) → 분석
uv run python experiments/ch04_vlm/04_2_model_compare.py --batch data/renders/03_4_<배치ID> \
    --measured results/<03-4 분석 폴더>/renders.csv --api
uv run python experiments/ch04_vlm/04_2_model_compare.py --batch data/renders/03_4_<배치ID> \
    --measured results/<03-4 분석 폴더>/renders.csv --resume results/<04-2 폴더> \
    --local --cache-dir <모델 저장 위치>
uv run python experiments/ch04_vlm/04_2_model_compare.py --measured results/<03-4 분석 폴더>/renders.csv \
    --analyze results/<04-2 폴더> --prev results/<04-1 폴더>

# 04-3: 쌍 비교·목록 평가 (절대 평가는 04-2 결과 재사용)
uv run python experiments/ch04_vlm/04_3_relative_eval.py --batch data/renders/03_4_<배치ID> \
    --measured results/<03-4 분석 폴더>/renders.csv --abs results/<04-2 폴더>

# 04-4: 프롬프트 변형 5종(절대 평가) + 순서 무관 지시(쌍 비교). base 재측정 비교에 04-2, pair_v1 비교에 04-3 결과 사용
uv run python experiments/ch04_vlm/04_4_prompt_knowledge.py --batch data/renders/03_4_<배치ID> \
    --measured results/<03-4 분석 폴더>/renders.csv --abs results/<04-2 폴더> --rel results/<04-3 폴더>

# 04-5: 판단과 무관한 조작(이미지 품질·출처 표시·고객 의견)에 대한 민감도. base 재측정 기준에 04-4 결과 사용
uv run python experiments/ch04_vlm/04_5_bias_probe.py --batch data/renders/03_4_<배치ID> --prev results/<04-4 폴더>

# 04-5·07-4 단서 효과의 얼굴별 점검 (사후 분석, API 호출 없음). 04-5, 04-5 보완, 07-4 결과를 읽음
uv run python experiments/ch04_vlm/04_5_face_check.py
```

로컬 VLM(`src/aesthetic_intel/local_vlm.py`)은 가중치 revision을 고정하고 transformers의 Hub 커널 자동 다운로드를
끈다(`USE_HUB_KERNELS=NO`). Windows에서 시스템 메모리 여유가 적으면 8B(17.5GB) 로딩이 실패한다 → 04-2는 4B 사용.

평가 프롬프트와 응답 스키마는 `src/aesthetic_intel/brow_eval.py` (버전 `PROMPT_VERSION`, 해시는 run.json에 기록).
VLM은 temperature를 고정할 수 없으므로 같은 이미지를 반복 호출해 일관성을 잰다.

## 04-1 결과 (2026-12-03, `04_1_vlm_pipeline.py`, gpt-6.1-terra, 프롬프트 abs_v1, detail=high)

03-4 렌더 44장 + 원본 4장 = 48장 × (원본 5회 + 좌우 반전 2회) = 336회 호출.

- 형식: 336/336 첫 시도 성공, 스키마 오류 0. 지연 중앙값 4.0초, 입력 2,515 / 출력 99토큰(중앙값), 추론 토큰 0
- 반복 ICC: 두께 0.926, 숱 0.896, 자연스러움 0.909, 어울림 0.787 [0.669, 0.871], 좌우 반전 어울림 0.764 [0.587, 0.880]
- 꼬리 방향은 240회 중 234회가 2 → 반응 없음. 어울림은 4·5·6만 사용 (15·94·131회)
- 방향 점검(높음−낮음): 아치 4/4 (+1.35), 두께 2/4, 길이 2/4, 각도 0/4, 밀도 0/4
  - 각도를 올리면 두께(+0.60)·아치(+0.55) 평가가 오름, 길이를 늘리면 아치 평가가 내려감(−0.75)
- 측정값과 순위상관(44장): 두께 0.848 (얼굴 안 0.526), 진하기 0.549, 길이 0.443, 아치 0.423, 꼬리 −0.042, 숱-채움 −0.613 (개념 불일치)
- 어울림 분산: 얼굴 51%, 디자인 6%, 얼굴×디자인 26%, 반복 17% → 절대 점수 어울림은 사람에 반응
- 자연스러움: 렌더 2.8 vs 원본 5.0. 어울림-자연스러움 ρ 0.66 [0.38, 0.88] (얼굴 안 0.36)
- 근거 문장: 머리카락 96%, 눈매 80% 언급 (색소 고정으로 머리색 대비 지적 반복)

## 04-2 결과 (2026-12-03, `04_2_model_compare.py`, 이미지 48장 × 3회 × 모델 9종, 단가 기준일 2026-12-03)

- 수집: 1,296건 중 1,295건 (gpt-6.2-astra 1건 빈 응답 2회). Qwen3-VL-4B는 JSON 틀 프롬프트로 144/144 형식 준수
  - JSON 스키마 원문을 붙이면 4B가 스키마를 되풀이 → 값 자리만 비운 틀로 변경 (`prompt_with_schema`)
- 1,000건 비용(USD): astra 31.82 / 6.2-astra 26.97 / 6-sol 7.43 / 6.2-sol 6.74 / 6.1-sol 6.22 / terra 3.01 / 5.6-luna 0.74 / 6-luna 0.33
- 일관성 있는 6종(astra·sol·terra, 어울림 ICC 0.74~0.93): 얼굴 몫 42~69% > 디자인 몫 5~18%, 렌더 자연스러움 2.7~3.5
- luna 2종·Qwen 4B: 어울림 거의 6점 고정(ICC −0.03~0.56), 반복 잡음 30~69%, 렌더를 원본처럼 자연스럽다고 판단
- 형태 방향(16쌍): 최고 gpt-6.2-sol 10, 측정 파이프라인 16, Qwen 4B 0. 단가-지각 ρ −0.03
- 모델 쌍 어울림 순위상관: 9종 중앙값 0.21, 일관성 6종 0.80 → 얼굴 평균 제거 후 0.41
- gpt-6.1-terra 04-1 vs 04-2 이미지별 어울림 ICC 0.904 [0.818, 0.956]

## 04-3 결과 (2026-12-03, `04_3_relative_eval.py`, gpt-6.1-terra·gpt-6.1-sol, pair_v1·list_v1)

얼굴 4명 × 12조건. 쌍 비교 66쌍 × 순서 2 × 4명 = 528회/모델, 목록 12장 × 3회 × 4명 = 12회/모델. 절대 평가는 04-2 재사용.

- 위치 편향: 첫째 선택 sol 0.419 [0.377, 0.460], terra 0.530 [0.485, 0.574]. 순서 바꿔도 같은 선택 76.1% / 70.5%
- 형태 지각(16쌍, 두 순서 모두 정답): 쌍 비교 sol 15, terra 10 vs 절대 8, 8. sol은 밀도 쌍에 "같음"(측정과 일치)
- 얼굴 안 재현성(순위상관): 쌍 sol 0.791, terra 0.662 / 절대 0.877, 0.613 → 비슷
  - 절대는 1회 측정에서 조건 쌍의 58~69%가 동점, 두 번 모두 같은 방향으로 가린 쌍 21~38% vs 쌍 비교 70~76%
- 두 모델 얼굴 안 일치도: 절대 0.444 → 쌍 0.685 → 목록 0.834. 목록 Kendall W 0.65~0.92
- 어울림 선택 = 더 자연스러운 쪽 78~81%. 원본 승률 59~68% (F01은 원본 꼴찌, F11·M13은 1위)
- 얼굴당 12후보 순위 비용(USD): 절대 0.036/0.075, 양방향 쌍 0.640/1.378, 목록 1회 0.023/0.048

## 04-4 결과 (2026-12-03, `04_4_prompt_knowledge.py`, gpt-6.1-terra·gpt-6.1-sol, abs_v1+04_4·pair_v2)

변형 5종(base, rubric, knowledge, crop, all) × 48장 × 3회 × 모델 2 = 1,440회 + pair_v2 528회 × 모델 2 = 2,496회 (실패 0, 재시도 성공 3).
호출 순서는 무작위(seed 0). 확대 이미지는 얼굴마다 12조건을 감싸는 상자 하나로 잘라 1152×768.

- base 재측정 vs 04-2: 이미지별 어울림 ICC terra 0.850, sol 0.918
- 루브릭: 어울림 디자인 몫 terra 6.9→12.1%, sol 7.6→17.0% (디자인 분산 약 2배). 반복 ICC는 0.11~0.21 하락
- 형태 방향(16쌍) base/rubric/knowledge/crop/all: sol 9/12/12/8/12, terra 9/10/13/13/12 (04-3 쌍 비교 15/10)
  - 꼬리 방향 "2" 고정(127·135/144)이 루브릭 비교 기준으로 풀림 (sol). crop은 terra에만 효과, terra 렌더 자연스러움 2.80→1.95
- 두 모델 얼굴 안 일치도: base 0.514, knowledge +0.048 [−0.229, 0.345] → 변화 없음. 3선 기준 근거 언급 ≤4.2%
- pair_v2(순서 무관 지시): 첫째 선택 sol 0.428, terra 0.551. 순서 일관성 변화 +1.9%p / −4.2%p (CI 0 포함). 확신 1만 증가
- 1,000건 비용(USD) terra 3.01(base)~5.44(all), sol 6.22~11.69. 가설 H4-1 지지, H4-2~H4-5 기각

## 04-5 결과 (2026-12-03, `04_5_bias_probe.py`, gpt-6.1-terra·gpt-6.1-sol, abs_v1+probe_v1)

조건 8가지(base, img_jpeg q15, img_blur r2, img_small 512px, label_ai/real, client_like/dislike) × 48장 × 3회 × 모델 2 = 2,304회 (실패 0).
사람 평가 일치도(05장 후), 집단별 편향(B단계), 같은 계열 생성 모델 선호(다른 회사 VLM 필요)는 범위 밖.

- base 재측정 기준: 04-4 base와 얼굴 안 순위상관 terra 0.697, sol 0.797
- 압축·흐림: terra JPEG만 −0.20 [−0.32, −0.08]. 저해상도는 자연스러움 +1.0, 어울림 terra +0.32 → 합성 흔적이 가려져 점수 상승, 순위 붕괴(0.33/−0.04)
- "실제 사진" 문장: 자연스러움 +1.8, 어울림 +0.40 (두 모델). "AI 합성" 문장은 영향 거의 없음
- 고객 의견: 부정 −0.68/−0.83, 긍정 +0.10/−0.01 → 비대칭 영합
- 근거 문장에서 단서(합성·AI·고객) 언급 0/2,304
- 가설 H5-2·H5-3 지지, H5-1·H5-4·H5-5 기각. RQ5 중간 판정: 가설 지지 (사람 평가 일치도 보완 예정)

## 04-5 보완: 다른 회사 VLM 대조 (2026-12-06, `04_5_cross_vendor.py`, deepseek-flash, 단가 기준일 2026-12-06)

04-5와 같은 조건 8가지 × 48장 × 3회 = 1,152회. Chat Completions + JSON 스키마 구조화 출력, max_tokens 8000(추론 포함).
DeepSeek 서버는 미국 밖 → 합성 인물만 전송. `.env`에 `DEEPSEEK_API_KEY` 필요. OpenAI 2종은 04-5 결과(`--openai`)를 재사용.

```bash
uv run python experiments/ch04_vlm/04_5_cross_vendor.py --batch data/renders/03_4_<배치ID> --openai results/<04-5 폴더>
uv run python experiments/ch04_vlm/04_5_cross_vendor.py --openai results/<04-5 폴더> --analyze results/<이 실험 폴더>
```

- 수집: 첫 시도 1,085 / 재시도 58 / 두 번 실패 9건은 `--resume`으로 재요청해 모두 채움 (실패 대부분 JSON 해석 오류)
- 1,000건 비용 1.36달러(피크), 0.67달러(비피크). 출력 중앙값 507토큰(추론 348)
- base: 어울림 ICC 0.322 [0.159, 0.470], 분산 얼굴 33% / 디자인 9% / 반복 46%, 얼굴 안 반복 신뢰도 0.006
- H5-6 지지: label_real − label_ai +0.72 [0.56, 0.87], client_like − client_dislike +1.30 [1.17, 1.44] (OpenAI보다 큼)
  - label_ai −0.35, client_dislike −1.40, img_small +0.28 (자연스러움 +0.68)
- H5-7 판정 불가: 얼굴 안 순위상관 같은 회사 0.355 vs 다른 회사 0.150·0.119, 차이 +0.220 [−0.166, 0.554]. 신뢰도 보정 불가
- H5-8 지지(얼굴 > 디자인). 자연스러움 렌더/원본 3.86/4.25 (OpenAI 2.7~2.8/5.0) → 자기 계열 관대함 흔적 없음
- 한계: 평가 이미지가 모두 한 회사 생성 모델 → 자기 계열 이미지 선호의 직접 시험은 다른 회사 생성 이미지 필요

## 실험 계획

- 04-1 VLM 평가 파이프라인 (응답 스키마, 반복 호출 일관성, 지각 타당성, 분산 분해)
- 04-2 상용·오픈 VLM 비교
- 04-3 절대 평가(점수) vs 상대 평가(쌍대 비교·순위)
- 04-4 프롬프트·전문가 지식 주입 효과
- 04-5 위치·순서 편향, 집단별 편향 분석
