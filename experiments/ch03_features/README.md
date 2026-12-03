# ch03_features — 03장 미적 특성의 정량화

연구 질문: RQ1 (기하학적·색채적 특성으로 인간 평가의 일부를 설명할 수 있는가)

상태: 03-1 특성 추출 1차 완료 (합성 인물 30명). 03-5 인간 평가 대조는 05장 평가 수집 후.

## 실행

```bash
uv sync --extra features --extra ml   # MediaPipe + PyTorch(CUDA) + transformers
uv run python experiments/ch03_features/03_1_extract_features.py
```

처음 실행하면 MediaPipe Face Landmarker 모델(models/)과 얼굴 파싱 모델(Hugging Face 캐시)을 내려받습니다.

## 측정 파이프라인

1. 랜드마크 478점 (MediaPipe Face Landmarker) → 홍채 중심 간 거리(IOD)로 정규화, 홍채선으로 기울기 보정
2. 랜드마크 기반 눈썹 형태(아치·각도·눈썹산 위치·높이)와 얼굴 비율
3. 얼굴 파싱(SegFormer, CelebAMask-HQ 19클래스)으로 실제 눈썹 털 영역 분할 → 두께·면적·색
4. 가림 판정: clear / partial(형태 특성 제외) / occluded
5. 재측정 신뢰도: 좌우 반전, 50% 축소 → ICC(A,1)

특성 정의는 `src/aesthetic_intel/features/dictionary.py` (Aesthetic Feature Dictionary v0.1).

## 03-1 1차 결과 (2026-12-03, synthetic_v1 30명, 실행 기록 results/2026-12-03_03_1_extract_features_103639)

- 검출: 30/30. 눈썹 60개 쪽 중 clear 47, partial 6 (F02·F09·M02), occluded 7 (F03·F12 양쪽, F04·F16·M01 한쪽)
- 랜드마크 눈썹 두께는 실제 털 두께를 반영하지 못함
  - 프롬프트 의도 thick/bushy(9) vs thin/sparse(9): 랜드마크 두께 중앙값 0.102 vs 0.100 (p=0.90),
    분할 두께 0.195 vs 0.114 (p=0.004), 분할 면적 0.135 vs 0.068 (p=0.002)
  - 랜드마크 두께와 분할 두께의 Spearman ρ = 0.06 (n=47쪽, p=0.69), 얼굴 간 SD 0.008 vs 0.041
  - 랜드마크 눈썹 다각형과 분할 마스크의 IoU 중앙값 0.575
- 랜드마크는 가려진 눈썹에도 위치를 추정해 찍는다 → 가림 판정 없이 쓰면 머리카락을 눈썹으로 잰다
- 좌우 비대칭 특성(랜드마크 기반)은 재측정 신뢰도가 낮음: 좌우 반전 ICC −0.09~0.78, 잡음/얼굴 간 SD 0.54~1.31
- 그 외 특성은 안정적: 랜드마크 특성 좌우 반전 ICC 중앙값 0.961, 분할 특성 0.987, 50% 축소 ICC 최소 0.825(비대칭 특성)

주의: 프롬프트 의도값은 정답 라벨이 아니다. 위 집단 비교는 "측정이 의도 방향을 따라가는가"를 보는 점검이며 n이 작다.

## 남은 일

- 03-2 비율·대칭·곡률·색채: 분할 마스크 기반 곡률·비대칭 재정의 (랜드마크 비대칭 대체)
- 03-3 미적 의미 공간 축 정의, 03-4 플랫폼 디자인 파라미터(두께·길이·아치·각도·밀도)와 측정 특성 대응
- 03-5 인간 평가와 대조 (05장 평가 데이터 필요)
- 분할 모델 학습 데이터(CelebAMask-HQ)는 비상업 연구용 → 서비스 적용 시 대체 모델 검토
