# ch09_transfer — 09장 범용성 검증

연구 질문: RQ9

상태: 09-1~09-5 완료 (입술 렌더 360장·헤어 컬러 210장·헤어스타일 시도 99장, VLM 5,766회, 조화 합성 240장, 다분야 가상 취향 세계, 재사용 점검). 사람 평가로 하는 검증은 B단계 이후

## 공통 모듈

- `src/aesthetic_intel/domains.py`: 입술·헤어 디자인 라이브러리(플랫폼 초안, 전문가 검토 전), 후보 계획, VLM 프롬프트(lip_abs_v1, hair_abs_v1, harmony_v1)
- `src/aesthetic_intel/domain_measure.py`: 입술(원본 입술 영역의 Lab·ΔE00)·머리카락(색·면적·길이·폭·앞머리) 측정
- `src/aesthetic_intel/domain_eval.py`: 렌더 배치 읽기(manifest의 실제 사양), VLM 수집, 얼굴 안 통계(08-2와 같은 정의)

## 실행

렌더에는 기존 시술 시뮬레이션 플랫폼의 개발 서버가 필요하다(개발용 훅 `window.__beautyDev`, 플랫폼 코드는 수정하지 않음).

```bash
uv sync --extra features --extra ontology
# 렌더 (플랫폼 개발 서버 실행 후)
uv run python experiments/ch09_transfer/09_render_batch.py --domain lip --platform-dir <플랫폼 저장소>
uv run python experiments/ch09_transfer/09_render_batch.py --domain hair --platform-dir <플랫폼 저장소> --faces F01 M01
uv run python experiments/ch09_transfer/09_render_batch.py --domain hair --platform-dir <플랫폼 저장소> --resume data/renders/09_hair_<id>
#   ↑ 스타일 렌더 도중 중단(8명). 나머지는 컬러만:
uv run python experiments/ch09_transfer/09_render_batch.py --domain hair --platform-dir <플랫폼 저장소> --resume data/renders/09_hair_<id> \
    --skip-kind hair_style --note "<사유>"
# 평가·분석
uv run python experiments/ch09_transfer/09_1_lip.py          # VLM 2,292회 (약 10달러) + 측정·분석
uv run python experiments/ch09_transfer/09_2_hair.py         # VLM 2,034회 (약 9달러)
uv run python experiments/ch09_transfer/09_3_harmony.py      # 합성 240장 + VLM 1,440회 (약 6달러), 08-2·09-1·09-2 결과를 읽음
uv run python experiments/ch09_transfer/09_3_overlap_check.py # 사후 분석: 눈썹·헤어 영역이 겹친 얼굴을 뺀 재계산 (09-3 결과를 읽음)
uv run python experiments/ch09_transfer/09_4_transfer.py     # 가상 세계 (약 3분), 09-1·09-2 측정값을 읽음
uv run python experiments/ch09_transfer/09_5_reuse_audit.py  # 재사용 점검 (git 필요)
```

- `--resume <폴더>`는 실패한 호출만 다시 묻고, `--analyze <폴더>`는 분석만 다시 한다(09-1~09-3)
- 후보 계획의 난수는 얼굴 목록 안의 순번으로 정해진다. `--faces`로 일부를 먼저 돌리면 그 얼굴은 일부 목록 기준 계획을 따르므로(헤어 M01), 분석은 manifest의 spec을 기준으로 한다
- VLM에는 합성 인물 이미지만 보낸다

## 09-1 결과 (입술, 2026-12-07)

- 게이트 352/360(미달 8은 ΔE < 1.5), 7.1분, L1·L1r 30쌍 픽셀 동일
- ICC 0.919·0.942, 잡음 비율 0.138·0.195, 모델 일치 0.860, 후광 0.807·0.745(H9-1e 기각)
- 색온도 ~ 색상각 0.885·0.889, 진하기 ~ ΔE00 0.286·0.190(H9-1a 기각), 사후: 진하기 ~ −L* 0.621·0.673
- 비용 terra 3.41·sol 6.99달러

## 09-2 결과 (헤어)

- 컬러 210/210, 스타일 시도 3/99 통과(보호 영역 SSIM 중앙값 0.830) → 8명에서 스타일 렌더 중단
- 컬러: ICC 0.791·0.831, 밝기 0.847·0.852, 색온도 0.177·0.282, 후광 0.738·0.800, 모델 일치 0.719
- 스타일 진단: 길이 0.819·0.710, 측정 잡음 비율 0.063, VLM 어울림 잡음 비율 4.6·1.74, 자연스러움 ~ 보호 SSIM 0.286·0.490(H9-2f 기각)

## 09-3 결과 (조화)

- 주효과 B +0.303·+0.433, L +0.847·+0.928, H +1.019·+1.006 / 입술×헤어 +0.203·+0.239(H9-3b 기각), 상호작용 비율 3.2%·5.2%
- (hi,hi,hi) 1위 0.844, 축소: 상위 5개씩(125조합) 손실 0.07, 1등만 0.82

## 09-4 결과 (전이, 가상)

- τ=0.5: eb − pop +0.003, eb − target(8쌍) +0.0003 / τ=0: naive − target −0.014(8쌍), eb +0.0005
- 공통 축 상한 0.80~0.82(pop 0.75), 검정력 0.80은 N=200(τ=0.5)
- VLM 강도 기울기의 분야 간 상관 −0.29~0.30(모두 p > 0.14)

## 09-5 결과 (재사용 점검)

- 기존 파이썬 파일 변경 0줄, 기존 모듈 10개·이름 30개 재사용, 새 코드 1,932줄, 09장 VLM 5,766회·25.99달러
