# aesthetic-intelligence-tutorial

위키독스 책 「[AI 뷰티테크 따라하기](https://wikidocs.net/book/22426)」의 연구 실험·재현 코드입니다.

<a href="https://wikidocs.net/book/22426"><img src="assets/book-cover.jpg" alt="AI 뷰티테크 따라하기 책 표지" width="300"></a>

**책 구매**

- YES24: 준비중
- 교보문고: 준비중
- 위키독스: https://wikidocs.net/book/22426

책의 각 연구 장(03~09장)에서 수행한 특성 추출, VLM 벤치마크, 선호도 학습, 순위 실험의 코드입니다. 예제 데이터(AI로 생성한 가상 인물 사진과 스타일 렌더)를 내려받으면 저장된 이미지로 측정과 분석을 다시 실행할 수 있습니다. VLM 실험에는 API 키와 비용이 들고 응답이 매번 달라질 수 있습니다. 렌더를 새로 만드는 시뮬레이션 플랫폼은 들어 있지 않습니다.

## 구성

```
src/aesthetic_intel/   공통 모듈
  config.py            경로·API 설정 (.env)
  synthetic.py         합성 인물 데이터 로더
  vlm.py               VLM 호출 래퍼 (OpenAI Responses API, 이미지 입력)
  records.py           실험 실행 기록 (일자·모델 ID·데이터 규모·커밋)
experiments/           장별 실험 코드 (ch03~ch09)
scripts/check_env.py   환경 점검
scripts/fetch_data.py  예제 데이터 내려받기
notebooks/             분석 노트북
data/                  예제 데이터 (git 미추적, data/README.md 참고)
results/               실험 산출물 (git 미추적)
tests/
```

| 폴더 | 책 | 연구 질문 |
|---|---|---|
| `experiments/ch03_features` | 03장 미적 특성의 정량화 | RQ1 |
| `experiments/ch04_vlm` | 04장 멀티모달 AI의 미적 판단 능력 | RQ5 |
| `experiments/ch05_dataset` | 05장 자체 미적 평가 데이터셋 구축 | RQ2~RQ4 |
| `experiments/ch06_preference` | 06장 개인화 미적 평가 모델 | RQ6 |
| `experiments/ch07_ontology` | 07장 미적 온톨로지 | RQ7 |
| `experiments/ch08_engine` | 08장 Aesthetic Intelligence Engine | RQ8 |
| `experiments/ch09_transfer` | 09장 범용성 검증 | RQ9 |

## 시작하기

[uv](https://docs.astral.sh/uv/)와 Python 3.11~3.12가 필요합니다.

```bash
uv sync                      # 기본 패키지 + 개발 도구
cp .env.example .env         # OPENAI_API_KEY, OPENAI_MODEL 입력
uv run python scripts/fetch_data.py   # 예제 데이터 (약 210 MiB, 전체는 --all)
uv run python scripts/check_env.py
uv run pytest
```

장별로 필요한 패키지는 extra로 나눠 두었습니다. 책의 실험을 두루 실행하려면 한 번에 설치하세요. `ml`에는 PyTorch가 들어 있어 용량이 큽니다.

```bash
uv sync --extra features --extra stats --extra bayes --extra ml --extra ontology --extra app
```

`uv sync`는 명령에 적은 extra만 남기고 나머지를 제거합니다. 아래를 한 줄씩 차례로 실행하면 앞에서 설치한 패키지가 지워지므로, 필요한 extra를 한 명령에 함께 적으세요.

```bash
uv sync --extra features     # 03장: MediaPipe, OpenCV, scikit-image
uv sync --extra stats        # 05~06장: statsmodels, scikit-learn, pingouin
uv sync --extra bayes        # 06장: PyMC
uv sync --extra ml           # 06·08장: PyTorch, OpenCLIP, LightGBM, XGBoost
uv sync --extra ontology     # 07장: jsonschema, rdflib
uv sync --extra app          # 05·08장: FastAPI, uvicorn (평가 웹앱, 엔진 API)
```

GPU에서 PyTorch를 쓰려면 사용하는 CUDA 버전에 맞는 PyTorch 빌드를 설치하세요.

VLM 호출까지 확인하려면 다음을 실행합니다. 합성 인물 1장을 API로 보냅니다.

```bash
uv run python scripts/check_env.py --api
```

## 어디까지 실행할 수 있나

| 필요한 것 | 실험 |
|---|---|
| 없음 | 10-1 가설 집계 |
| 예제 데이터 | 03-1~03-4, 05-1, 05-2 분석, 06장, 07-1, 07-3, 07-4 규칙 시나리오(`07_4_rule_prior.py`), 08-1, 10-4 |
| 예제 데이터 + Chrome | 05-3, 05-4(봇이 평가 화면을 조작, `--extra render` 필요). 05-5는 이 두 결과를 읽음 |
| 예제 데이터 + API 키(유료) | 04장, 07-2, 07-4 VLM 실험, 08-2, 09-1~09-3 |
| 위 API 실험의 결과 | 04-5 얼굴별 점검, 07-5, 08-3~08-5, 09-4, 09-5 |
| 공개하지 않은 시뮬레이션 플랫폼 | 렌더를 새로 만드는 `*_render_batch.py`. 만든 렌더는 예제 데이터에 들어 있음 |

새로 받은 저장소에서 03-1~03-4, 05-1, 05-2 분석, 06-1, 07-1, 08-1, 10-1을 실행해 집계 수치가 책의 실행 기록과 같은 것을 확인했습니다(2026-12-23, Windows, RTX 3090). 실험은 앞 절의 결과를 읽으므로 03-1, 03-2부터 순서대로 실행하세요.

```bash
uv run python experiments/ch10_synthesis/10_1_hypotheses.py   # 데이터 없이 실행되는 예
```

## 데이터와 개인정보

- 예제 데이터는 AI로 생성한 가상 인물 사진입니다. 준비 방법과 사용 규칙은 [data/README.md](data/README.md), 이용 조건은 [data/NOTICE.md](data/NOTICE.md)를 보세요.
- 합성 인물 manifest의 속성은 생성 프롬프트의 의도값이며 정답 라벨이 아닙니다.
- 실제 참여자의 얼굴 이미지와 개인별 평가 원자료는 이 저장소에 포함하지 않습니다.
- 이 연구는 사람의 외모에 점수를 매기지 않습니다. 평가 대상은 "사람과 스타일의 관계"입니다.

## 라이선스

이 저장소의 코드는 [MIT 라이선스](LICENSE)로 배포합니다. 책 표지 이미지(`assets/book-cover.jpg`)는 MIT 라이선스 대상이 아닙니다. 예제 데이터에는 별도 조건([data/NOTICE.md](data/NOTICE.md))이 적용됩니다. 위키독스 책의 원고와 `uv sync`로 설치하는 외부 패키지, 실험에서 내려받는 외부 모델에는 각자의 라이선스와 이용 조건이 적용됩니다.

## AI 활용 안내

이 저장소의 코드는 Claude Code(AI)를 활용해 작성합니다. 책에 실린 실험 수치는 이 코드로 직접 실행한 결과이며, 실행 기록(일자·모델 ID·데이터 규모·커밋)은 `results/<실험>/run.json`에 남깁니다.
