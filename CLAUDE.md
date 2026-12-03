# 개발 규칙 — aesthetic-intelligence-tutorial

위키독스 책 「AI는 아름다움을 어떻게 판단하는가?」의 연구 실험·재현 코드 저장소다.
원고 저장소는 상위 폴더의 wikidocs/, 기획 문서는 상위 폴더의 PRD_위키독스_도서제작.txt (둘 다 이 저장소 밖).

## 구조와 책 대응

- `src/aesthetic_intel/` 공통 모듈. 장별 코드가 2개 장 이상에서 쓰이면 여기로 올린다
- `experiments/chNN_*/` 책 NN장 실험. 파일명은 절 번호로 시작한다 (예: `ch04_vlm/04_2_model_compare.py`)
- `results/` 실행 산출물 (git 미추적). 모든 실험은 `records.start_run()`으로 시작하고 `finish_run()`으로 집계를 남긴다
- 책에 인용하는 수치는 원고 저장소의 measurements.json에 등록한다. 재실험으로 바뀌면 인용한 페이지를 함께 고친다

## 실험 규칙

- 평균만 남기지 않는다. 표본 수, 신뢰구간, 평가자별 편차, 제외 건수(렌더 실패·Quality Gate 경고)를 함께 기록한다
- VLM은 temperature를 고정할 수 없는 경우가 있다. 같은 입력을 반복 호출해 일관성을 측정한다
- 기록할 모델 ID는 요청한 ID가 아니라 응답에 찍힌 ID(`VlmResult.model`)
- 비용은 토큰 사용량 × 공식 API 단가로 환산하고 단가 기준일을 함께 적는다
- 쌍대 비교는 좌우 순서를 바꿔 두 번 묻고 위치 편향을 따로 보고한다
- 평가 이미지(눈썹 후보 렌더)는 기존 시술 시뮬레이션 플랫폼이 만든다. 이 저장소는 그 산출물을 읽기만 하고 플랫폼 코드를 복제하지 않는다. 배치마다 플랫폼 커밋 해시·프롬프트 버전·이미지 모델 ID를 run.json에 기록한다

## 데이터·개인정보

- 저장소와 예제는 합성 인물(synthetic_v1)만 쓴다. `NEG_*`는 평가에서 제외한다
- manifest 속성은 프롬프트 의도값이다. 정답 라벨로 쓰지 않는다 (`SyntheticFace.intended`)
- 실제 참여자 얼굴·개인별 평가 원자료는 이 저장소에 두지 않는다. 동의와 데이터 이전 정책 확정 전에는 외부 API로 보내지 않는다. 미국 외 국외 서버로 보내지 않는다
- 외모를 점수화하는 코드·변수명·출력 문구를 쓰지 않는다. 대상은 사람과 스타일의 관계(Beauty Fit)다

## 보안 (공개 대상 저장소)

- 내부 IP·포트·API 키·계정명·호스트명·내부 파일 경로·사내 저장소 이름을 코드·주석·노트북 출력에 남기지 않는다
- 코드는 표준 OpenAI API 기준으로 작성한다. 호환 엔드포인트는 `.env`의 OPENAI_BASE_URL로만 바꾼다
- 노트북은 커밋 전에 출력을 지우거나 내부 정보가 없는지 확인한다
- push 전 check_security.py 실행 → 위반 0건 확인. 검사 결과를 파이프로 잘라 `&&`에 연결하지 않는다
  - 공개 모델의 커밋 해시(버전 고정)는 오탐이므로 `--allow '^[A-Z0-9_]+_REVISION = |"local_revision": '` 로 제외한다
    (상수 이름에 숫자가 들어가는 경우 포함, `"local_revision"`은 results/의 실행 기록)
  - 외부 모델은 revision(커밋 해시)을 고정하고 `*_REVISION` 상수로 둔다

## 개발 환경

- uv + Python 3.12 (`uv sync`, `uv run ...`). 무거운 패키지는 extra로 분리 (features/stats/bayes/ml)
- 커밋 전 `uv run ruff check .`, `uv run pytest`
- 커밋 메시지: `[chNN] 내용` / 공통 모듈은 `[core] 내용`
