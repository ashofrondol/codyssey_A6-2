# A6-2 : AI가 어디서 자꾸 틀리는지 찾아내서 더 똑똑하게 만들기

> 분야: 딥러닝 · 학습시간: 80시간 · 필수
>
> 과제 명세 원문: [docs/A6-2.pdf](docs/A6-2.pdf) · 개념 공부 순서: [STUDY.md](STUDY.md)

두 트랙에서 **베이스라인 → 딥러닝 → 편향/분산 진단과 오차 분석 → 개선과 측정**의 성능 개선 사이클을 돌렸다.

- **트랙 A (이미지, Few-shot 전이 학습)**: Oxford-IIIT Pet의 고양이 6품종을 클래스당 5~40장으로 학습했다. ImageNet 사전 학습 ResNet18의 학습 범위(LP, FT-layer4, FT-full)를 비교하고, Test에서 틀린 93장을 모두 태깅한 뒤 원인에 맞춘 처방을 시험했다.
- **트랙 B (시계열, AAPL 일봉)**: 베이스라인 9개를 먼저 측정한 뒤 LSTM/GRU로 다음 날 종가를 예측했다. 누수 방지 규칙 4개는 코드로 자동 검사했다.

## 목차

- [결과 요약](#결과-요약)
- [명세 기준 통과 여부](#명세-기준-통과-여부)
- [설치와 실행](#설치와-실행)
- [재현 방법](#재현-방법)
- [프로젝트 구조](#프로젝트-구조)
- [데이터](#데이터)
- [트랙 A: Few-shot 전이 학습](#트랙-a-few-shot-전이-학습)
- [트랙 B: 시계열 예측과 베이스라인 비교](#트랙-b-시계열-예측과-베이스라인-비교)
- [편향/분산 진단](#편향분산-진단)
- [누수 방지](#누수-방지)
- [필수 시각화 4종](#필수-시각화-4종)
- [보너스 1: Hyperparameter Tuning](#보너스-1-hyperparameter-tuning)
- [보너스 2: Attention](#보너스-2-attention)
- [평가 문항과 답이 있는 곳](#평가-문항과-답이-있는-곳)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [참고 자료와 출처](#참고-자료와-출처)

## 결과 요약

| 항목 | 결과 |
|---|---|
| 트랙 A: LP vs Fine-tuning | K=5에서는 **LP**가 가장 좋고(Test 0.621, FT보다 3.8~4.3%p 높음), K≥10에서는 **Fine-tuning**이 앞선다. K=40 Test 정확도: LP 0.834, FT-layer4 0.844, FT-full 0.846 |
| 트랙 A: Scratch 대비 전이 학습 | K=40 Test 0.531 → 0.844 (**+31.3%p**). 전이 학습 K=10(0.772)이 Scratch K=40보다 높다 |
| 트랙 A: 오차 분석 | 오분류 93건 전부 태깅. **클래스 유사성 60.2%**, 배경/잡음 16.1%, 모델 한계 12.9%, 데이터 품질 9.7%, 라벨 오류 1.1%. 신뢰도 0.9 이상으로 틀린 사진 37건 |
| 트랙 A: 개선 | 고해상도(320) + 강한 증강. 시드 3개 평균 Test **0.828 ± 0.025 → 0.843 ± 0.006 (+1.5%p)**, Validation 0.859 → 0.891. 시드 간 흔들림이 4분의 1로 줄었다 |
| 트랙 B: 최고 베이스라인 | **Naive** (Validation MAE 3.021, Test MAE 3.120, RMSE 4.400, MAPE 1.102%) |
| 트랙 B: 최고 딥러닝 (Validation 기준) | **v2 GRU-수익률** (Test MAE 3.132 ± 0.013, RMSE 4.391, MAPE 1.107%) |
| 트랙 B: 개선율 (Test MAE) | vs Naive **-0.38%**, vs SMA(5) **+36.65%**, vs EMA(0.5) **+15.43%**, vs SMA(20) +66.80% |
| 트랙 B: 진단 | 덜 학습(v0) → 더 오래 학습(Test MAE 33.8% 감소), 가격 외삽(v1) → 수익률 입력(8.7% 감소), 큰 LSTM은 High Variance(Train Loss 0.0024, Validation 2.137) → 정규화 후 Naive 수준. 남은 오차는 데이터에 신호가 없어서 생긴 오차 |
| 누수 검사 | **20개 검사 모두 PASS**. 일부러 만든 누수 피쳐는 오차를 38% 줄인 것처럼 속인다 |
| 보너스 1 | Random Search 24회 + Coarse-to-Fine 12회. 가장 큰 영향: weight_decay, 학습률. 최고 설정도 Test MAE 3.123(Naive 대비 -0.07%) |
| 보너스 2 | Adding Problem 길이 120에서 RNN·LSTM은 MSE 0.158(못 배움), **LSTM+Attention 0.0001**. AAPL 수익률에서는 효과 없음 |

## 명세 기준 통과 여부

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| Few-shot 데이터 크기 | 클래스당 50장 미만 | 클래스당 Train 5, 10, 20, 40장 (`make_splits`가 `k < 50`을 검사) | ✅ |
| CNN 사전 학습 모델 | ResNet, EfficientNet 등 | ResNet18 (ImageNet1K_V1) | ✅ |
| Linear Probing vs Fine-tuning | 두 방식 성능 비교 | LP, FT-layer4, FT-full × K 4개 = 12개 실험 + Scratch 2개 | ✅ |
| 오차 분석표 | 최소 30건, 실패 원인 태깅과 통계 | 93건 태깅, 카테고리·세부 원인·혼동 쌍 통계 ([reports/error_analysis.md](reports/error_analysis.md)) | ✅ (태그는 사용자 검토 필요, [아래](#명세에서-확인할-점)) |
| 시계열 데이터 | 1개 티커, 최소 3년 일봉 | AAPL 1,737거래일 (2020-01-02 ~ 2026-11-30, 약 6.9년) | ✅ |
| 분할 | Train/Validation/Test = 7/1/2, 시간순 | 1,215 / 174 / 348행, 시간순 (검사 PASS) | ✅ |
| 정규화 | Train 통계로만 fit | `TrainOnlyScaler`, fit 행 20~1214 (검사 PASS) | ✅ |
| 베이스라인 | 최소 2개, 딥러닝 전에 측정 | 9개 (Naive, SMA 5/10/20, EMA 0.1/0.3/0.5, 선형회귀 시간·지연값). 딥러닝보다 먼저 측정(로그: 베이스라인 19:27:39 → 딥러닝 19:27:46)하고, 결과 파일이 없으면 딥러닝이 실행을 거부한다 | ✅ |
| LSTM/GRU | RNN 계열로 예측 | LSTM, GRU (v0~v4) | ✅ |
| 공정 비교 | 같은 Test 구간 | 모든 모델이 같은 348일 (2025-07-15 ~ 2026-11-30) | ✅ |
| 지표와 개선율 | MAE, RMSE, MAPE, 베이스라인 대비 % | [reports/baseline_comparison.md](reports/baseline_comparison.md) | ✅ |
| 편향/분산 진단 | 각 실험의 Loss 곡선, 진단과 해결책 | 트랙 A 14개, 트랙 B 6개 실험의 곡선 기록, [reports/diagnosis.md](reports/diagnosis.md) | ✅ |
| 누수 방지 체크포인트 | 4개 항목 준수와 근거 | [reports/leakage.md](reports/leakage.md), 자동 검사 20개 PASS | ✅ |
| 필수 시각화 | 4종 | [아래](#필수-시각화-4종) | ✅ |
| 용어 통일 | Train/Validation/Test | 문서·그림·로그 모두 Train/Validation/Test | ✅ |
| 보너스 1 | Random Search 또는 Coarse-to-Fine, 시각화, 영향 분석 | 둘 다 적용, [figures/bonus_hparam_search.png](figures/bonus_hparam_search.png) | ✅ |
| 보너스 2 | Attention 또는 Transformer, 긴 시퀀스 효과 | LSTM+Attention, 길이 20/60/120 비교, [figures/bonus_attention.png](figures/bonus_attention.png) | ✅ |

## 설치와 실행

**환경**: Python 3.12, PyTorch 2.2.2(CPU). 결과는 Intel Core i9-9880H(macOS, GPU 없음)에서 만들었다. Intel Mac용 PyTorch 휠은 2.2.2가 마지막이라 버전을 고정했고, 그래서 NumPy도 2.0 미만이다.

```bash
uv sync
```

pip를 쓰면:

```bash
pip install -r requirements.txt
```

**실행 순서**. 데이터는 처음 실행할 때 자동으로 `data/`에 받는다(인터넷 필요). 트랙 B는 명세 규칙대로 베이스라인을 먼저 실행한다.

```bash
uv run python src/baselines.py
```

```bash
uv run python src/timeseries_rnn.py
```

```bash
uv run python src/leakage_check.py
```

```bash
uv run python src/transfer_learning.py
```

```bash
uv run python src/error_review.py
```

`error_review.py`가 만든 `data/error_review/sheet_*.png`를 보며 `reports/error_tags.csv`의 `tag`, `subtag`, `note` 칸을 채운 뒤 통계와 갤러리를 만든다.

```bash
uv run python src/error_analysis.py
```

```bash
uv run python src/improve_pet.py
```

```bash
uv run python src/improve_pet_seeds.py
```

보너스와 리포트 표:

```bash
uv run python src/hparam_search.py
```

```bash
uv run python src/attention_experiment.py
```

```bash
uv run python src/make_tables.py
```

| 스크립트 | 걸린 시간 (이 컴퓨터, 다른 작업과 CPU를 나눠 쓴 상태) |
|---|---|
| baselines.py, leakage_check.py, error_review.py, error_analysis.py, make_tables.py | 각 30초 이내 |
| timeseries_rnn.py | 약 15~25분 |
| hparam_search.py | 약 15분 |
| attention_experiment.py | 약 10분 |
| transfer_learning.py | 약 1시간 40분 (Scratch 2개가 약 1시간) |
| improve_pet.py | 약 25분 |
| improve_pet_seeds.py | 약 25분 |

## 재현 방법

- **시드**: 모든 실험의 기본 시드는 42다(`common.SEED`). 트랙 B 딥러닝은 시드 42, 43, 44로 세 번 돌려 평균 ± 표준편차를 낸다. 트랙 A의 개선 효과도 시드 3개로 확인했다.
- **트랙 B는 같은 숫자가 다시 나온다**: `timeseries_rnn.py`를 두 번 돌려 모든 실험의 MAE가 소수점 셋째 자리까지 같은 것을 확인했다.
- **트랙 A는 같은 시드에서도 흔들린다**: CPU 멀티스레드 합성곱은 덧셈 순서가 실행마다 달라 결과가 비트 단위로 같지 않다. K=40 FT-layer4를 같은 시드로 다시 돌렸을 때 Test가 0.844와 0.799로 달랐다(Validation 곡선이 출렁여 최저 epoch가 6 → 4로 바뀜). 그래서 트랙 A에서 몇 %p 이내의 차이는 결론으로 삼지 않고, 처방 효과는 시드 3개 평균으로 판단했다([diagnosis.md](reports/diagnosis.md#오차-분석-후-개선)).
- **Few-shot 표본 고정**: `make_splits(k, seed=42)`가 품종마다 파일을 같은 순서로 섞고, 뽑힌 파일 목록을 `results/pet_split_k{5,10,20,40}.json`에 저장한다. K가 작은 Train은 큰 Train의 부분집합이다.
- **주가 고정**: 처음 받은 AAPL 데이터를 `data/AAPL_2020-01-01_2026-11-30.csv`로 저장하고 이후에는 이 파일만 쓴다. 끝 날짜를 2026-11-30으로 고정했다. 받은 시각은 `data/AAPL_2020-01-01_2026-11-30.downloaded_at.txt`에 남는다(2026-12-04 16:36:35). 나중에 받으면 Yahoo의 수정주가 보정 때문에 숫자가 조금 다를 수 있다.
- **숫자의 출처**: 리포트의 표는 `src/make_tables.py`가 `results/*.json`에서 만든 `results/tables.md`, `src/error_analysis.py`가 만든 `results/error_tables.md`, 그리고 각 `logs/*.log`에서 옮겼다.

## 프로젝트 구조

```
codyssey_A6-2/
├── src/
│   ├── common.py               # 경로, 시드, 로그(Tee), 그림 설정(AppleGothic)
│   ├── pet_data.py             # 트랙 A 데이터: 6품종 추출, Few-shot 분할, ImageNet 전처리
│   ├── transfer_learning.py    # 트랙 A: LP / FT-layer4 / FT-full / Scratch × K
│   ├── error_review.py         # 트랙 A: 오분류 추출, 사람이 볼 확인용 시트, 태그 표 틀
│   ├── error_analysis.py       # 트랙 A: 태그 통계, 태그별 갤러리
│   ├── improve_pet.py          # 트랙 A: 오차 분석에 맞춘 처방 4가지 비교
│   ├── improve_pet_seeds.py    # 트랙 A: 기준 vs 고른 처방을 시드 3개로 확인
│   ├── ts_data.py              # 트랙 B 데이터: 다운로드, 7/1/2 분할, 피쳐, 윈도우, 스케일러, 지표
│   ├── baselines.py            # 트랙 B 베이스라인 (딥러닝보다 먼저 실행)
│   ├── ts_models.py            # 트랙 B 모델: RNN/LSTM/GRU, Attention, 조기 종료 학습
│   ├── timeseries_rnn.py       # 트랙 B 딥러닝 실험 v0~v4, 개선율, 그림 3종
│   ├── leakage_check.py        # 트랙 B 누수 자동 검사 20개 + 누수 반례
│   ├── hparam_search.py        # 보너스 1
│   ├── attention_experiment.py # 보너스 2
│   └── make_tables.py          # results/*.json → 리포트용 표
├── reports/
│   ├── diagnosis.md            # 편향/분산 진단과 해결 전략
│   ├── error_analysis.md       # 오차 분석표 93건, 통계, 처방과 결과
│   ├── error_tags.csv          # 태그 원본 (사람이 채우는 표)
│   ├── baseline_comparison.md  # 베이스라인 vs 딥러닝 비교표와 개선율
│   └── leakage.md              # 누수 방지 근거
├── figures/                    # 그림 10장 (필수 4종은 5장: Loss 곡선이 트랙별로 1장씩, 보조 3장, 보너스 2장)
├── logs/                       # 스크립트별 실행 로그
├── results/                    # 숫자 결과(JSON, CSV), 분할 목록, 예측값 (모델 가중치 .pt는 git 제외)
├── data/                       # 원본 데이터 (git 제외)
├── docs/A6-2.pdf               # 과제 명세
├── STUDY.md                    # 공부 순서와 핵심 개념·공식
├── pyproject.toml, uv.lock, requirements.txt
└── README.md
```

## 데이터

| 트랙 | 데이터 | 출처 | 라이선스 | 받은 날짜 |
|---|---|---|---|---|
| A | Oxford-IIIT Pet 중 고양이 6품종 | [원본](https://www.robots.ox.ac.uk/~vgg/data/pets/), 실제로는 같은 데이터의 [Hugging Face 사본](https://huggingface.co/datasets/timm/oxford-iiit-pet) (공식 trainval/test 분할 그대로) | CC BY-SA 4.0 | 2026-12-04 |
| B | AAPL 일봉 수정주가 | yfinance (`auto_adjust=True`) | 데이터는 Yahoo 약관(개인 용도). 저장소에 올리지 않는다 | 2026-12-04 |

**트랙 A 품종 선택**: 생김새가 비슷한 짝 3쌍을 일부러 골라 "클래스 유사성" 오분류를 관찰했다.

| 짝 | 품종 | 비슷한 점 | 가르는 단서 |
|---|---|---|---|
| 점무늬 단모 | 벵갈 (bengal) ↔ 이집션마우 (egyptian_mau) | 점무늬 | 벵갈은 두 색 로제트·갈색 바탕, 이집션마우는 단색 점·은색/브론즈 |
| 포인트 장모 | 버만 (birman) ↔ 랙돌 (ragdoll) | 얼굴·귀·꼬리가 짙은 장모 | 버만은 네 발끝이 흰 "장갑" |
| 회색 단모 | 브리티시쇼트헤어 (british_shorthair) ↔ 러시안블루 (russian_blue) | 회청색 털 | 브리티시는 구리색 눈·둥근 얼굴, 러시안블루는 초록 눈·갸름한 얼굴 |

**트랙 A 분할**: 공식 trainval(품종당 93~100장)을 섞어 앞 50장은 Validation(300장, 모든 실험 공통)으로, 나머지에서 K장을 Train으로 쓴다. 공식 test(597장)는 모두 Test다. 같은 파일이 두 구간에 들어가지 않는지 `make_splits`가 검사한다. 원본 서버가 매우 느려서(약 70KB/s) 같은 데이터를 Hugging Face parquet으로 받았다. 라벨 번호와 품종 이름의 대응은 파일 이름(`Bengal_31` 등)으로 확인했다.

## 트랙 A: Few-shot 전이 학습

> 자세한 내용: [reports/diagnosis.md](reports/diagnosis.md#트랙-a-few-shot-전이-학습), [reports/error_analysis.md](reports/error_analysis.md)

**모델과 전처리**: ImageNet1K로 학습한 ResNet18의 마지막 fc(1000종)를 6품종용 fc로 바꿨다. 입력은 사전 학습 때와 같은 규격으로 맞췄다. 평가할 때는 짧은 변을 256으로 줄이고 가운데 224×224를 자른 뒤, ImageNet 평균 (0.485, 0.456, 0.406)과 표준편차 (0.229, 0.224, 0.225)로 정규화한다. 학습할 때는 무작위 크기·위치로 잘라(RandomResizedCrop 0.5~1) 224로 맞추고 좌우로 뒤집는다.

**학습 범위 (Layer Freezing Strategy)**

| 전략 | 학습하는 부분 | 학습 파라미터 | 학습률 (몸통, fc) | epoch |
|---|---|---|---|---|
| LP | fc만 (몸통이 만든 512차원 특징을 캐시) | 3,078 | -, 3e-3 | 60 |
| FT-layer4 | layer4 + fc | 8,396,806 | 3e-4, 3e-3 | 20 |
| FT-full | 전체 | 11,179,590 | 1e-4, 3e-3 | 20 |
| Scratch | 전체 (사전 학습 없음) | 11,179,590 | 1e-3, 1e-3 | 40 |

공통 설정: AdamW(weight decay 1e-4), 배치 16, Cosine 학습률 감소. 매 epoch Train(증강 없이)과 Validation의 Loss를 기록하고, Validation Loss가 가장 낮은 epoch로 되돌린 뒤 Test를 한 번 평가한다. 얼린 층의 BatchNorm은 평가 모드로 둔다.

**Test 정확도 (Validation 300장으로 고른 epoch 기준)**

| K (클래스당 Train) | LP | FT-layer4 | FT-full | Scratch |
|---|---|---|---|---|
| 5 | **0.621** | 0.578 | 0.583 | - |
| 10 | 0.729 | 0.734 | **0.772** | 0.348 |
| 20 | 0.787 | 0.814 | **0.827** | - |
| 40 | 0.834 | 0.844 | **0.846** | 0.531 |

- 데이터가 아주 적은 K=5에서는 3,078개만 학습하는 LP가 가장 좋다. K≥10에서는 몸통까지 푸는 쪽이 낫다. K=40의 세 전략 차이(1.2%p)는 실행 간 흔들림보다 작아서 "비슷하다"까지만 결론으로 삼는다.
- 오차 분석 모델은 K=40에서 **Validation 정확도가 가장 높은 FT-layer4**(0.880)로 골랐다. Test는 FT-full이 0.002 높지만 Test로 모델을 고르지 않는다.

**오차 분석 (93건)**

| 태그 카테고리 | 건수 | 비율 | 대표 세부 원인 |
|---|---|---|---|
| 클래스 유사성 | 56 | 60.2% | 새끼 고양이 15, 포인트 장모(발 안 보임) 14, 털색 변종 13, 점·마블 무늬 12, 회색 단모 2 |
| 배경/잡음 | 15 | 16.1% | 복잡한 배경 6, 자세로 가림 6, 소품·사람 손 3 |
| 모델 한계 | 12 | 12.9% | 구분 단서(눈 색, 로제트, 흰 장갑)가 선명한데 틀림 |
| 데이터 품질 | 9 | 9.7% | 어두운 조명 3, 대상이 작음 2, 플래시 2, 색 왜곡 1, 검은 띠 1 |
| 라벨 오류 | 1 | 1.1% | 흰 무늬가 있는 "이집션마우" |

가장 치명적인 실패 패턴은 **신뢰도 0.9 이상으로 틀린 37건**이다. 특히 브리티시쇼트헤어의 구리색 눈이 선명한데도 러시안블루로 답한 사진들을 보면, 모델이 "회색 털"에만 기대고 작은 단서를 무시한다.

**개선 (오차 분석 → 처방)**: 작은 단서를 놓치는 문제(클래스 유사성 + 모델 한계 = 73%)에는 입력 해상도를 224에서 320으로 올렸다. 가림과 다양성 부족에는 강한 증강(작게 자르기, 색 흔들기, Random Erasing)을 넣었다. 네 조합 중 Validation으로 "고해상도 + 강한 증강"을 골랐다.

| 설정 | Validation (시드 3개) | Test (시드 3개) | 시드별 Test |
|---|---|---|---|
| 기준 (224) | 0.859 ± 0.021 | 0.828 ± 0.025 | 0.799, 0.824, 0.861 |
| 고해상도 + 강한 증강 (320) | **0.891 ± 0.009** | **0.843 ± 0.006** | 0.839, 0.851, 0.839 |

- 평균 Test +1.5%p, Validation +3.2%p. 시드 간 흔들림은 4분의 1로 줄었다. 평균 차이가 기준의 흔들림(±2.5%p)보다 작아서 "분명한 향상"보다는 **"조금 높고 훨씬 안정적"** 이 정직한 결론이다.
- 처음 틀린 93장 중 39장이 풀렸다. 겨냥한 곳이 잘 풀렸다: 모델 한계 7/12, 점·마블 무늬 8/12, 자세로 가림 6/6. 겨냥하지 않은 데이터 품질은 1/9, 새끼·드문 털색은 7/28만 풀렸다. 이 둘은 Train에 그런 사진을 더 모아야 풀린다.

## 트랙 B: 시계열 예측과 베이스라인 비교

> 자세한 내용: [reports/baseline_comparison.md](reports/baseline_comparison.md)

| 구분 | 모델 | Validation MAE | Test MAE | Test RMSE | Test MAPE(%) | vs Naive (MAE) |
|---|---|---|---|---|---|---|
| 베이스라인 | **Naive** | **3.021** | **3.120** | **4.400** | **1.102** | - |
| 베이스라인 | SMA(5) | 5.107 | 4.945 | 6.611 | 1.770 | |
| 베이스라인 | SMA(10) | 6.682 | 6.645 | 8.342 | 2.372 | |
| 베이스라인 | SMA(20) | 8.054 | 9.435 | 11.207 | 3.354 | |
| 베이스라인 | EMA(0.1) | 6.738 | 7.927 | 9.550 | 2.821 | |
| 베이스라인 | EMA(0.3) | 4.729 | 4.637 | 6.115 | 1.657 | |
| 베이스라인 | EMA(0.5) | 3.792 | 3.704 | 5.121 | 1.319 | |
| 베이스라인 | 선형회귀(시간) | 20.349 | 49.193 | 57.296 | 16.363 | |
| 베이스라인 | 선형회귀(지연5) | 3.057 | 3.139 | 4.435 | 1.108 | |
| 딥러닝 | v0 LSTM-가격(150ep) | 4.348 | 5.198 | 6.871 | 1.806 | -66.57% |
| 딥러닝 | v1 LSTM-가격 | 3.067 | 3.442 | 4.802 | 1.203 | -10.31% |
| 딥러닝 | v2 LSTM-수익률 | 3.027 | 3.141 | 4.403 | 1.112 | -0.65% |
| 딥러닝 | **v2 GRU-수익률** | **3.017** | **3.132** | **4.391** | **1.107** | **-0.38%** |
| 딥러닝 | v4 LSTM-규제 | 3.026 | 3.116 | 4.394 | 1.101 | +0.16% |

딥러닝 숫자는 시드 3개의 평균이다(표준편차와 v3은 [리포트](reports/baseline_comparison.md#성능-비교표-test-348일)에 있다). 일반 RNN 대신 게이트가 있는 LSTM/GRU를 쓴 이유는 [리포트의 해당 절](reports/baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나)에 있다. 30일 전 신호의 기울기가 일반 RNN에서는 0.9³⁰ ≈ 0.042배로 줄지만, LSTM 기억 칸에서는 망각 문 f = 0.99일 때 0.74배가 남는다. 모든 모델은 같은 Test 348일(2025-07-15 ~ 2026-11-30)에서 평가했다.

**해석**
- 딥러닝은 평균형 베이스라인(SMA, EMA)보다 15~67% 좋지만, **Naive와는 사실상 같다**. Validation으로 고른 GRU는 Naive보다 0.38% 나쁘고, v4가 0.16% 좋은 것은 시드 간 흔들림(약 0.4%)보다 작다.
- 원인은 데이터에 있다. 일별 주가는 랜덤 워크에 가까워 "어제 값"이 가장 좋은 예측이다. 선형회귀(지연5)도 스스로 "어제 값 × 1.004"를 골랐다.
- 개선 단계: 더 오래 학습(v0 → v1, Test MAE 5.198 → 3.442), **입력을 가격에서 수익률로**(v1 → v2, 3.442 → 3.141, 8.7% 감소). 가격 모델은 Train에서 본 적 없는 높은 가격대(Train 최고 $234, Test 최고 $359)에서 예측이 눌렸다.

## 편향/분산 진단

> 자세한 내용: [reports/diagnosis.md](reports/diagnosis.md)

| 실험 | Train | Validation | 진단 | 처방 → 결과 |
|---|---|---|---|---|
| A: LP/FT, K=5 | 정확도 1.000 | 0.65~0.71 | High Variance (격차 0.29~0.35) | 많이 얼리기(LP) → K=5에서 최고 |
| A: LP/FT, K=40 | 정확도 1.000 | 0.87~0.88 | High Variance (격차 0.12~0.13) | 데이터↑로 격차가 줄어드는 것 확인. 강한 증강 → 시드 간 흔들림 0.025 → 0.006, 평균 Test +1.5%p |
| A: Scratch, K=40 | Loss 0.164, 정확도 0.975 | Loss 1.183, 정확도 0.550 | High Bias + High Variance | 사전 학습 가중치 → +31.3%p |
| B: v0 LSTM-가격 150ep | Loss가 Naive의 1.6배 | Loss가 Naive의 1.8배 | High Bias (최저점이 148~150 epoch, 덜 학습) | epoch 400(v1) → Test MAE 5.198 → 3.442 |
| B: v1 LSTM-가격 | Loss ≈ Naive | Loss ≈ Naive | 학습 구간에서는 정상, Test에서 외삽 실패 | 수익률 입력(v2) → Test MAE 8.7% 감소 |
| B: v3 LSTM-과적합 | Loss 0.0024 | Loss 2.137 (Naive 1.191) | High Variance | Dropout 0.3 + L2 + 조기 종료(v4) → 격차 사라짐 |
| B: v4 LSTM-규제 | Loss 0.796 ≈ Naive | Loss 1.191 = Naive | 줄일 수 없는 오차 | 복잡도를 올리면 v3처럼 과적합 → 새 정보가 필요 |

## 누수 방지

> 자세한 내용: [reports/leakage.md](reports/leakage.md) · 검사 로그: [logs/leakage_check.log](logs/leakage_check.log)

| 체크포인트 | 방법 | 자동 검사 |
|---|---|---|
| 1. 시간순 분할 | 날짜순 앞 70% / 10% / 20%, shuffle 없음 | Train 끝(2024-10-29) < Validation(2024-10-30 ~ 2025-07-14) < Test 시작(2025-07-15) |
| 2. 전처리 Fit 구간 | `TrainOnlyScaler.fit(x, rows)`가 Train 행만 사용, 나머지는 `transform` | 스케일러 3개의 fit 행이 모두 1214 이하 |
| 3. 윈도우 | t일 예측의 입력 = t-window ~ t-1 | 창 길이 4종 × 구간 3개, 모든 창의 마지막 입력 = 대상 - 1 |
| 4. 피쳐 생성 시점 | 분할 전에 `shift(1)`과 오른쪽 끝 `rolling`만으로 생성 | d일까지 자른 데이터로 만든 d일 피쳐 = 전체 데이터로 만든 d일 피쳐 |

일부러 미래 2일을 쓰는 피쳐(가운데 정렬 이동평균)를 넣으면 Test MAE가 3.133 → 1.942로 38% 좋아 보인다. 누수가 성능을 얼마나 속이는지 보여 주는 반례다.

## 필수 시각화 4종

### 1. Train/Validation Loss 곡선

트랙 A (K=10, 40 × 네 전략). 전이 학습 전략은 모두 Train Loss가 0 근처까지 떨어지는데 Validation Loss는 0.26~0.50에 머문다(High Variance). Scratch는 둘 다 높다.

![트랙 A Loss 곡선](figures/pet_loss_curves.png)

트랙 B (v0~v4). 회색 점선은 Naive의 Validation Loss다. v3은 두 곡선이 X자로 벌어지는 전형적인 과적합이다.

![트랙 B Loss 곡선](figures/ts_loss_curves.png)

### 2. 예측 vs 실제 (시계열)

파란선이 실제 종가, 빨간선이 예측이다. (가) 가격 모델은 높은 가격대에서 예측이 눌린다. (나)(다) 수익률 모델은 실제선을 하루 늦게 따라가며 Naive(회색 점선)와 거의 겹친다.

![예측 vs 실제](figures/ts_pred_vs_actual.png)

### 3. 베이스라인 비교 막대그래프

X축은 모델, Y축은 Test MAE와 RMSE다. 빨간 점선이 Naive다.

![베이스라인 비교](figures/ts_baseline_comparison.png)

### 4. 오분류 이미지 갤러리 (태그별)

태그마다 신뢰도가 높은 순으로 최대 6장을 보여 준다. 사진: Oxford-IIIT Pet (Parkhi et al., 2012), CC BY-SA 4.0. 이 그림도 같은 CC BY-SA 4.0 조건으로 공개한다.

![오분류 갤러리](figures/pet_error_gallery.png)

### 보조 그림

| 그림 | 내용 |
|---|---|
| [figures/pet_shots_vs_strategy.png](figures/pet_shots_vs_strategy.png) | K에 따른 Test 정확도와 Train-Validation 격차 |
| [figures/pet_confusion_matrix.png](figures/pet_confusion_matrix.png) | 오차 분석 모델의 Test 혼동 행렬 |
| [figures/pet_improvement.png](figures/pet_improvement.png) | 처방별 정확도와 태그별 해결 수 (시드 42) |

## 보너스 1: Hyperparameter Tuning

> 코드: [src/hparam_search.py](src/hparam_search.py) · 로그: [logs/hparam_search.log](logs/hparam_search.log)

v2 수익률 모델의 파라미터 7개(셀 종류, 창 길이, hidden, 층 수, Dropout, 학습률, weight decay)를 탐색했다. Grid로 값을 4개씩만 잡아도 4⁷ = 16,384번 학습해야 한다. 그래서 **Random Search 24회(Coarse)** 로 넓게 본 뒤, 상위 5개가 차지한 범위로 좁혀 **12회 더(Fine)** 찾았다. 학습률과 weight decay는 로그 눈금으로 뽑았다. 선택 기준은 Validation Loss이고, Test는 고른 설정 하나만 시드 3개로 평가했다.

![보너스 1](figures/bonus_hparam_search.png)

| 파라미터 | 랜덤 포레스트 중요도 | 순위 상관 (Validation Loss와) | 해석 |
|---|---|---|---|
| weight_decay | 0.309 | +0.343 | 클수록 Loss가 높다. 강한 L2는 모델을 "항상 0 예측"으로 눌러 버린다 |
| lr | 0.254 | -0.316 | 클수록 Loss가 낮다. 1e-4 근처는 100 epoch 안에 거의 배우지 못한다 |
| hidden | 0.125 | +0.020 | 크기 자체는 거의 상관없다 |
| cell | 0.121 | +0.502 | GRU(1)일수록 Loss가 높다. 이 탐색에서는 LSTM이 낫다 |
| window | 0.086 | -0.417 | 창이 길수록 Loss가 조금 낮다 |
| dropout | 0.078 | -0.047 | 거의 상관없다 |
| layers | 0.028 | +0.094 | 거의 상관없다 |

- 최고 설정: LSTM, 창 60일, hidden 30, 1층, Dropout 0.40, 학습률 7.0e-3, weight decay 1.2e-5 (Coarse 18번째). Validation Loss 1.1483.
- Fine 단계의 최저값(1.1488)은 Coarse 최저값을 넘지 못했다. 36번 시도 전체의 Validation Loss가 1.148~1.200 안에 갇혀 있어, 좁혀 봐도 더 내려갈 곳이 없었다.
- 최고 설정의 Test MAE는 3.123으로 Naive(3.120)보다 0.07% 나쁘다. Validation MAE도 3.076으로 Naive(3.021)보다 나쁘다. MSE(학습 Loss)를 가장 낮춘 설정이 MAE(평가 지표)까지 낮추지는 못했다.
- 배운 점: 하이퍼파라미터 탐색은 모델이 배울 신호가 있을 때 그 신호를 더 잘 뽑는 도구다. 신호가 없는 문제에서는 어떤 설정도 Naive를 넘지 못한다는 것을 36번의 시도가 확인해 주었다.

## 보너스 2: Attention

> 코드: [src/attention_experiment.py](src/attention_experiment.py), [src/ts_models.py](src/ts_models.py) (`AdditiveAttention`) · 로그: [logs/attention_experiment.log](logs/attention_experiment.log)

LSTM의 모든 시점 은닉 상태에 점수 eᵢ = vᵀ tanh(W hᵢ)를 매긴다. 이 점수를 softmax 가중치로 바꿔 섞은 context를 마지막 은닉 상태와 이어 붙여 예측한다.

![보너스 2](figures/bonus_attention.png)

| 실험 | 모델 | 길이 20 | 길이 60 | 길이 120 |
|---|---|---|---|---|
| Adding Problem, Test MSE (못 배우면 0.167) | RNN | 0.0122 | 0.1550 | 0.1579 |
| | LSTM | 0.0008 | 0.0020 | 0.1578 |
| | **LSTM+Attention** | **0.0001** | **0.0000** | **0.0001** |
| AAPL 수익률, Test MAE (Naive 3.120) | LSTM | 3.132 ± 0.006 | 3.141 ± 0.010 | 3.141 ± 0.010 |
| | LSTM+Attention | 3.135 ± 0.008 | 3.136 ± 0.004 | 3.141 ± 0.011 |

- **Adding Problem**(수열에서 표시된 두 값의 합 맞히기)은 먼 과거의 한 지점을 기억해야 풀린다. RNN은 길이 60에서, LSTM은 길이 120에서 "평균만 맞히는" 수준(0.158)으로 무너졌다. Attention은 120걸음 전의 값도 직접 가져와 세 길이 모두 거의 완벽했다. 그림 (나)에서 가중치가 표시된 두 위치에 0.5씩 몰려 있다.
- **LSTM이 RNN보다 긴 수열에 강한 이유**도 여기서 보인다. RNN은 60걸음에서 이미 실패했지만 LSTM은 60걸음까지 버텼다. 기억 칸(cell state)이 덧셈으로 이어져 기울기가 덜 사라지기 때문이다([STUDY.md 7단계](STUDY.md#7단계-rnn-lstm-gru)).
- **AAPL**에서는 창을 늘려도, Attention을 붙여도 Naive를 넘지 못했다. 평균 Attention 가중치는 모든 날에 거의 균등했다(그림 (라)에서 점선 1/창 길이 근처). 가져올 정보가 없으면 Attention도 고를 것이 없다.

## 평가 문항과 답이 있는 곳

| 평가 문항 | 답 |
|---|---|
| LP, Fine-tuning이 동작하고 비교 결과가 있는가 | [트랙 A](#트랙-a-few-shot-전이-학습), [diagnosis.md](reports/diagnosis.md#linear-probing-vs-fine-tuning) |
| 베이스라인 2개 이상과 개선율(%) | [baseline_comparison.md](reports/baseline_comparison.md#개선율-딥러닝이-베이스라인보다-몇--나은가) |
| Loss 곡선과 편향/분산 진단 | [diagnosis.md](reports/diagnosis.md), [시각화 1](#1-trainvalidation-loss-곡선) |
| 오차 분석표 30건 이상 | [error_analysis.md](reports/error_analysis.md) (93건) |
| 필수 시각화 4종 | [필수 시각화 4종](#필수-시각화-4종) |
| 누수 방지 근거 섹션 | [leakage.md](reports/leakage.md) |
| 분할을 누수 없이 어떻게 했나 | [leakage.md 체크포인트 1](reports/leakage.md#1-시간순-분할-shuffle-금지). 트랙 A는 [데이터](#데이터)의 파일 단위 중복 검사 |
| 사전 학습 모델 입력 규격(크기, 정규화) | [트랙 A](#트랙-a-few-shot-전이-학습), [STUDY.md 4단계](STUDY.md#사전-학습-모델의-입력-규격-평가-문항) |
| 베이스라인을 별도 모듈로 나눈 이유 | [baseline_comparison.md](reports/baseline_comparison.md#베이스라인을-별도-모듈로-나눈-이유와-구조) |
| Scaling Fit이 Train에만 한정된 것을 코드에서 | `src/ts_data.py`의 `TrainOnlyScaler.fit(x, rows)`, `src/timeseries_rnn.py`의 `build_dataset`에서 `train_fit_rows = np.arange(20, split.train_end)`. 검사는 `src/leakage_check.py` |
| High Variance에서 적용한 해결책과 이유 | [diagnosis.md 트랙 B v4](reports/diagnosis.md#실험별-진단), [트랙 A 처방](reports/diagnosis.md#적용한-처방과-이유) |
| Scratch 대비 전이 학습의 이점 | [diagnosis.md](reports/diagnosis.md#scratch-대비-전이-학습의-이점) |
| Look-ahead Bias와 코드의 방지 처리 | [leakage.md 체크포인트 3](reports/leakage.md#3-윈도우-생성-규칙-look-ahead-bias-방지), `make_windows`의 `assert` |
| 가장 치명적인 실패 패턴과 조치 | [error_analysis.md 패턴 2](reports/error_analysis.md#2-가장-치명적인-패턴-확신하며-틀림-신뢰도-09-이상-37건), [조치와 결과](reports/error_analysis.md#가장-큰-실패-패턴에-대한-조치와-결과) |
| 딥러닝이 베이스라인보다 낮은 원인을 데이터 특성과 연결 | [baseline_comparison.md](reports/baseline_comparison.md#왜-딥러닝이-naive를-이기지-못했나-데이터-특성과-연결) |
| LSTM이 RNN보다 긴 시퀀스에 유리한 이유 | [baseline_comparison.md: 왜 일반 RNN이 아니라 LSTM/GRU를 썼나](reports/baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나) (게이트 식, 기울기 숫자 예시, 실험 근거, 선택 이유), `src/ts_models.py` 모듈 설명, [보너스 2](#보너스-2-attention), [STUDY.md 7단계](STUDY.md#7단계-rnn-lstm-gru) |
| 누수 구간 열거와 코드의 방지 방법 | [leakage.md](reports/leakage.md), [누수 방지](#누수-방지) |
| 모델 구조 문제 vs 데이터 품질 문제 분리 | [diagnosis.md 교차 분석](reports/diagnosis.md#모델-구조-문제인가-데이터-문제인가-교차-분석) |
| 베이스라인보다 낮다면 무엇을 의심하고 시도하나 | [baseline_comparison.md](reports/baseline_comparison.md#딥러닝이-베이스라인보다-낮을-때-의심할-것과-다음-시도) |

## 명세에서 확인할 점

- **오차 분석의 Human-in-the-loop**: 명세는 "모델이 틀린 실제 데이터를 사람이 직접 확인"하라고 한다. 이번 93건의 태그는 이 저장소를 만든 AI 보조 도구(Claude)가 확인용 시트의 사진을 하나씩 직접 보고 붙였다. 제출 전에 사용자가 `data/error_review/sheet_01~08.png`를 보며 `reports/error_tags.csv`를 검토·수정해야 명세를 온전히 만족한다. 수정했다면 `uv run python src/error_analysis.py`로 `results/error_tables.md`와 갤러리를 다시 만들고, 그 표로 `reports/error_analysis.md`의 통계 부분과 README·diagnosis의 태그 숫자를 고친다. `improve_pet.py`도 다시 실행해야 태그별 해결 수가 맞는다.
- **오차 분석에 Test를 쓴 것**: 30건 이상을 모으려면 Validation(300장, 오분류 약 36건)보다 Test(597장, 93건)가 넉넉해서 Test 오분류를 분석했다. 대신 처방은 Validation 정확도로 골랐고, Test는 고른 뒤 비교에만 썼다. 그래도 Test 사진을 본 사람이 처방 후보를 정했으므로 Test 개선 폭은 조금 낙관적일 수 있다.
- **용어 통일 규칙과 명세 자체의 표기**: 제약 사항은 Train/Validation/Test로 통일하라고 하지만, 명세 본문은 "Train/Dev/Test"(과제 목표), "Train/Val Loss"(결과물, 시각화 가이드)를 쓴다. 이 저장소는 규칙대로 Validation으로 적었다.
- **피쳐 생성 시점**: 체크포인트 4는 "분할 전에 생성"하라고 한다. 분할 전에 만들어도 안전한 것은 과거 값만 쓰는 피쳐뿐이라, 이 저장소는 "잘라 보기 검사"로 그 조건을 확인했다([leakage.md](reports/leakage.md#4-피쳐-생성-시점-분할-전에-과거-값만으로)).
- **시계열 증강 범주**: 명세는 "금지/주의 범주를 반드시 확인"하라고 하지만 목록이 없다. 이 저장소는 트랙 B에 증강을 쓰지 않았고, 판단 근거를 [leakage.md](reports/leakage.md#시계열-증강-명세-주의-사항)에 적었다.
- **"최소 기준" 건수**: 기능 요구 사항 5의 제목은 "최소 기준"인데 본문에 건수가 없다. 최종 결과물의 "최소 30건"을 따랐다.
- **제공 CSV 파일**: "인터넷 불가 시 제공 CSV 사용 가능"이라는데 위치가 명세에 없다. 처음 받은 주가를 `data/`에 CSV로 저장해 그 파일로 실험했다.
- **Dogs vs Cats 대신 Oxford-IIIT Pet**: 명세 추천 표의 Dogs vs Cats는 라이선스가 불명확해서, 라이선스가 분명한(CC BY-SA 4.0) Oxford-IIIT Pet을 썼다. 명세의 "클래스당 50장 미만" 조건은 Train에만 적용했다(Validation과 Test는 평가용이라 더 많다).

## 참고 자료와 출처

- 과제 명세: [docs/A6-2.pdf](docs/A6-2.pdf)
- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and Dogs. CVPR. (Oxford-IIIT Pet, CC BY-SA 4.0)
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR. (ResNet)
- Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation. (LSTM, Adding Problem)
- Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR. (Additive Attention)
- Bergstra, J., Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. JMLR.
- yfinance (Apache-2.0). AAPL 데이터는 Yahoo 약관에 따라 저장소에 올리지 않았다.
