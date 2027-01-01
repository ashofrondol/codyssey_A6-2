# A6-2 : AI가 어디서 자꾸 틀리는지 찾아내서 더 똑똑하게 만들기

> 분야: 딥러닝 · 학습시간: 80시간 · 필수

두 트랙에서 **베이스라인 → 딥러닝 → 편향/분산 진단과 오차 분석 → 개선과 측정**의 성능 개선 사이클을 돌렸다.

- **트랙 A (이미지, Few-shot 전이 학습)**: Oxford-IIIT Pet의 고양이 6품종을 클래스당 5\~40장으로 학습했다. ImageNet 사전 학습 ResNet18의 학습 범위(LP, FT-layer4, FT-full)를 비교하고, Test에서 틀린 93장을 모두 태깅한 뒤 원인에 맞춘 처방을 시험했다.
- **트랙 B (시계열, AAPL 일봉)**: 베이스라인 9개를 먼저 측정한 뒤 LSTM/GRU로 다음 날 종가를 예측했다. 누수 방지 규칙 4개는 코드로 자동 검사했다.

**목차**: [결과 요약](#결과-요약) · [핵심 결과 표](#핵심-결과-표) · [편향/분산 진단](#편향분산-진단) · [누수 방지](#누수-방지) · [필수 시각화 4종](#필수-시각화-4종) · [공부용 문서](#공부용-문서) · [명세 기준 통과 여부](#명세-기준-통과-여부) · [데이터](#데이터) · [프로젝트 구조](#프로젝트-구조) · [설치와 실행](#설치와-실행) · [재현 방법](#재현-방법) · [명세에서 확인할 점](#명세에서-확인할-점)

## 결과 요약

| 항목 | 결과 |
|---|---|
| 트랙 A: LP vs Fine-tuning | 실행 1회 비교에서는 K=5에서 **LP**(Test 0.621, FT보다 3.8\~4.3%p 높음), K≥10에서 Fine-tuning이 앞섰다. 그러나 그 LP에는 증강이 없었다. **LP에도 같은 증강을 넣고 시드 3개로 다시 재자** K=10에서 LP-aug 0.764 ± 0.008, FT-layer4 0.755 ± 0.002, FT-full 0.747 ± 0.016으로 **비슷했다**. K=20, 40에서도 LP-aug(0.827, 0.851)가 FT의 실행 1회 결과와 같거나 조금 높다 ([재실험](docs/03_transfer_learning.md#재실험-lp에도-같은-증강을-넣으면)) |
| 트랙 A: Scratch 대비 전이 학습 | K=40 Test 0.531 → 0.844 (**+31.3%p**). 전이 학습 K=10(0.772)이 Scratch K=40보다 높다 |
| 트랙 A: 오차 분석 | 오분류 93건 전부 태깅. **클래스 유사성 60.2%**, 배경/잡음 16.1%, 모델 한계 12.9%, 데이터 품질 9.7%, 라벨 오류 1.1%. 신뢰도 0.9 이상으로 틀린 사진 37건 |
| 트랙 A: 개선 | 고해상도(320) + 강한 증강. 시드 3개 평균 Test **0.828 ± 0.025 → 0.843 ± 0.006 (+1.5%p)**, Validation 0.859 → 0.891 (±는 표준편차). 시드별 Test 차이가 +4.0, +2.7, −2.2%p로 엇갈려, 시드 3개로는 향상도 흔들림 감소도 확실하지 않다 |
| 트랙 B: 최고 베이스라인 | **Naive** (Validation MAE 3.021, Test MAE 3.120, RMSE 4.400, MAPE 1.102%) |
| 트랙 B: 최고 딥러닝 (Validation 기준) | **v2 GRU-수익률** (Test MAE 3.132 ± 0.013, RMSE 4.391, MAPE 1.107%) |
| 트랙 B: 개선율 (Test MAE) | vs Naive **-0.38%**, vs SMA(5) **+36.65%**, vs EMA(0.5) **+15.43%**, vs SMA(20) +66.80% |
| 트랙 B: 진단 | 덜 학습(v0) → 더 오래 학습(Test MAE 33.8% 감소), 가격 외삽(v1) → 수익률 입력(8.7% 감소), 큰 LSTM은 High Variance(Train Loss 0.0024, Validation 2.137) → 정규화 후 Naive 수준. 남은 오차는 데이터에 신호가 없어서 생긴 오차 |
| 누수 검사 | **20개 검사 모두 PASS**. 일부러 만든 누수 피쳐는 오차를 38% 줄인 것처럼 속인다 |
| 보너스 1 | Random Search 24회 + Coarse-to-Fine 12회. 가장 큰 영향: weight_decay, 학습률. 최고 설정도 Test MAE 3.123(Naive 대비 -0.07%) |
| 보너스 2 | Adding Problem 길이 120에서 RNN·LSTM은 MSE 0.158(못 배움), **LSTM+Attention 0.0001**. AAPL 수익률에서는 효과 없음 |
| 규제 비교 (추가 실험) | 트랙 A LP, 시드 5개. 사진 60장(K=10)에서는 **데이터 증강이 +2.61 ± 0.37%p**로 가장 컸고, 240장(K=40)에서는 조기 종료 +0.44 ± 0.16%p. L2·AdamW·Dropout은 ±0.6%p 안, Label smoothing은 −1.5\~−2.5%p로 손해 ([규제 비교](docs/06_diagnosis_regularization.md#규제-종류별-설명과-비교-실험)) |

## 핵심 결과 표

**트랙 A: Test 정확도** (LP (seed 42), FT, Scratch는 조건별 실행 1회. LP-aug는 LP에도 FT와 같은 증강을 넣은 재실험)

| K (클래스당 Train) | LP (seed 42) | LP (시드 3개 평균) | LP-aug (시드 3개 평균) | FT-layer4 | FT-full | Scratch |
|---|---|---|---|---|---|---|
| 5 | 0.621 | 0.656 | 0.672 | 0.578 | 0.583 | - |
| 10 | 0.729 | 0.733 | 0.764 | 0.734 | 0.772 | 0.348 |
| 20 | 0.787 | 0.790 | 0.827 | 0.814 | 0.827 | - |
| 40 | 0.834 | 0.846 | 0.851 | 0.844 | 0.846 | 0.531 |

증강 효과는 시드 3개 평균 두 열끼리 비교한다. 같은 시드끼리의 차이는 K=5 +1.62 ± 1.10, K=10 +3.18 ± 0.10, K=20 +3.74 ± 0.39, K=40 +0.50 ± 0.26%p다.

K=10의 FT도 시드 3개로 다시 재면 평균 0.755(FT-layer4), 0.747(FT-full)이라 LP-aug와 비슷했다. 자세한 해석: [전이 학습과 미세 조정](docs/03_transfer_learning.md#재실험-lp에도-같은-증강을-넣으면)

**트랙 B: Test 오차와 베이스라인 대비 개선율** (같은 Test 348일, 딥러닝은 시드 3개 평균)

| 모델 | Test MAE | RMSE | MAPE(%) | vs Naive (MAE) |
|---|---|---|---|---|
| **Naive (최고 베이스라인)** | 3.120 | 4.400 | 1.102 | - |
| SMA(5) | 4.945 | 6.611 | 1.770 | |
| EMA(0.5) | 3.704 | 5.121 | 1.319 | |
| v1 LSTM-가격 | 3.442 | 4.802 | 1.203 | -10.31% |
| v2 LSTM-수익률 | 3.141 | 4.403 | 1.112 | -0.65% |
| **v2 GRU-수익률 (Validation 최고)** | 3.132 | 4.391 | 1.107 | -0.38% |
| v4 LSTM-규제 | 3.116 | 4.394 | 1.101 | +0.16% |

딥러닝은 이동평균보다는 좋지만 Naive와 사실상 같다. 일별 주가가 "어제 값 + 예측할 수 없는 잡음"에 가까워, 데이터에 배울 신호가 거의 없기 때문이다. 베이스라인 9개 전체 표와 해석: [시계열 예측과 RNN 계열](docs/05_time_series.md#베이스라인과-딥러닝-비교)

## 편향/분산 진단

> 자세한 내용: [reports/diagnosis.md](reports/diagnosis.md)

| 실험 | Train | Validation | 진단 | 처방 → 결과 |
|---|---|---|---|---|
| A: LP/FT, K=5 | 정확도 1.000 | 0.65\~0.71 | High Variance (격차 0.29\~0.35) | 많이 얼리기(LP) → K=5에서 최고 |
| A: LP/FT, K=40 | 정확도 1.000 | 0.87\~0.88 | High Variance (격차 0.12\~0.13) | 데이터↑로 격차가 줄어드는 것 확인. 고해상도 + 강한 증강 → 평균 Test +1.5%p, 시드 간 흔들림 0.025 → 0.006 (시드 3개라 확실하지 않음) |
| A: Scratch, K=40 | Loss 0.164, 정확도 0.975 | Loss 1.183, 정확도 0.550 | High Bias + High Variance | 사전 학습 가중치 → +31.3%p |
| B: v0 LSTM-가격 150ep | Loss가 Naive의 1.6배 | Loss가 Naive의 1.8배 | High Bias (최저점이 148\~150 epoch, 덜 학습) | epoch 400(v1) → Test MAE 5.198 → 3.442 |
| B: v1 LSTM-가격 | Loss ≈ Naive | Loss ≈ Naive | 학습 구간에서는 정상, Test에서 외삽 실패 | 수익률 입력(v2) → Test MAE 8.7% 감소 |
| B: v3 LSTM-과적합 | Loss 0.0024 | Loss 2.137 (Naive 1.191) | High Variance | Dropout 0.3 + L2 + 조기 종료(v4) → 격차 사라짐 |
| B: v4 LSTM-규제 | Loss 0.796 ≈ Naive | Loss 1.191 = Naive | 줄일 수 없는 오차 | 복잡도를 올리면 v3처럼 과적합 → 새 정보가 필요 |

## 누수 방지

> 자세한 내용: [reports/leakage.md](reports/leakage.md) · 검사 로그: [logs/leakage_check.log](logs/leakage_check.log)

| 체크포인트 | 방법 | 자동 검사 |
|---|---|---|
| 1. 시간순 분할 | 날짜순 앞 70% / 10% / 20%, shuffle 없음 | Train 끝(2024-10-29) < Validation(2024-10-30 \~ 2025-07-14) < Test 시작(2025-07-15) |
| 2. 전처리 Fit 구간 | `TrainOnlyScaler.fit(x, rows)`가 Train 행만 사용, 나머지는 `transform` | 스케일러 3개의 fit 행이 모두 1214 이하 |
| 3. 윈도우 | t일 예측의 입력 = t-window \~ t-1 | 창 길이 4종 × 구간 3개, 모든 창의 마지막 입력 = 대상 - 1 |
| 4. 피쳐 생성 시점 | 분할 전에 `shift(1)`과 오른쪽 끝 `rolling`만으로 생성 | d일까지 자른 데이터로 만든 d일 피쳐 = 전체 데이터로 만든 d일 피쳐 |

일부러 미래 2일을 쓰는 피쳐(가운데 정렬 이동평균)를 넣으면 Test MAE가 3.133 → 1.942로 38% 좋아 보인다. 누수가 성능을 얼마나 속이는지 보여 주는 반례다.

## 필수 시각화 4종

### 1. Train/Validation Loss 곡선

트랙 A (K=10, 40 × 네 전략). 전이 학습 전략은 모두 Train Loss가 0 근처까지 떨어지는데 Validation Loss는 0.26\~0.50에 머문다(High Variance). Scratch는 둘 다 높다.

![트랙 A Loss 곡선](figures/pet_loss_curves.png)

트랙 B (v0\~v4). 회색 점선은 Naive의 Validation Loss다. v3은 두 곡선이 X자로 벌어지는 전형적인 과적합이다.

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
| [figures/arch_track_a_resnet18.png](figures/arch_track_a_resnet18.png) | 트랙 A 모델 구조 (ResNet18, 얼린 층과 학습한 층, 전략별 학습 범위) |
| [figures/arch_track_b_lstm.png](figures/arch_track_b_lstm.png) | 트랙 B 모델 구조 (시간 방향으로 펼친 LSTM, v0\~v4 설정표) |
| [figures/arch_bonus_lstm_attention.png](figures/arch_bonus_lstm_attention.png) | 보너스 2 모델 구조 (LSTM + Additive Attention) |
| [figures/reg_comparison.png](figures/reg_comparison.png) | 규제 종류별 Test 정확도와 Validation Loss 곡선 |
| [figures/activations.png](figures/activations.png) | 활성화 함수의 모양과 autograd 미분 |
| [figures/pet_lp_augment.png](figures/pet_lp_augment.png) | LP vs LP-aug(증강을 맞춘 LP) vs FT, 시드 3개 평균 ± 표준오차 |
| [figures/lineage.png](figures/lineage.png) | 방법론 계보: 이 과제의 방법이 이미지 분류·시계열 예측 연구 흐름의 어디에 있는가 |

## 공부용 문서

개념 설명, 숫자 예시, 원 논문 발췌, 방법의 계보는 주제별로 나눠 `docs/`에 두었다. 1은 공통 기초, 2\~4는 트랙 A, 5는 트랙 B, 6은 두 트랙에 모두 쓰인다.

권장 순서는 1 → 6의 앞부분 → 2, 3, 4 → 5 → 7이고 8과 9는 필요할 때 찾아본다. 역전파와 경사하강법은 안다고 보고 썼다([A6-1](https://github.com/ashofrondol/codyssey_A6-1)). **급하면** 1 → 6의 편향과 분산을 가르는 방법 → 2의 층별 역할과 입력 규격 → 3의 네 전략, 실험 결과, 재실험 → 4의 오차 분석과 개선 → 5의 베이스라인, LSTM, 데이터 누수만 읽는다. "이 방법은 어디서 왔나"와 계보 절은 나중에 읽어도 된다.

| 문서 | 무엇을 알 수 있나 |
|---|---|
| [1. 성능 개선 사이클과 기초 개념](docs/01_basics.md) | 왜 베이스라인이 먼저인가, Train/Validation/Test의 역할, Cross-Entropy·MAE·RMSE·MAPE 계산 |
| [2. CNN과 ResNet18](docs/02_cnn_resnet.md) | 합성곱·풀링·BatchNorm·잔차 연결의 숫자 예시, ResNet18 층별 역할, 입력 전처리 규격 |
| [3. 전이 학습과 미세 조정 (트랙 A)](docs/03_transfer_learning.md) | LP·FT-layer4·FT-full·Scratch의 차이와 결과, 증강을 맞춘 재실험, Adam·AdamW |
| [4. 오차 분석과 개선 (트랙 A)](docs/04_error_analysis.md) | 오분류 93건의 원인 통계, 가장 치명적인 실패 패턴, 처방과 효과 |
| [5. 시계열 예측과 RNN 계열 (트랙 B)](docs/05_time_series.md) | Naive가 강한 이유, LSTM이 긴 수열에 유리한 이유, 베이스라인 비교, Look-ahead Bias와 누수 |
| [6. 편향/분산 진단과 규제](docs/06_diagnosis_regularization.md) | High Bias와 High Variance 구별, 모델 문제와 데이터 문제 나누기, 규제 7가지 비교 |
| [7. 하이퍼파라미터 탐색과 Attention (보너스)](docs/07_tuning_attention.md) | Random Search와 Coarse-to-Fine 결과, Attention의 계산과 효과 |
| [8. 활성화 함수, 실제 프레임워크와 비교](docs/08_frameworks_activations.md) | 활성화 함수의 모양과 쓰임, 실제 라이브러리와 같은 점과 다른 점 |
| [9. 용어 사전과 관련 논문](docs/09_papers_glossary.md) | 용어 뜻, 원 논문 목록과 원문 확인 여부, 방법론 계보 |
| [진단](reports/diagnosis.md), [오차 분석](reports/error_analysis.md), [베이스라인 비교](reports/baseline_comparison.md), [누수 방지](reports/leakage.md) | 제출용 리포트 4개 |

원 논문은 그 방법을 처음 설명하는 곳 바로 뒤에 **이 방법은 어디서 왔나** 표시로 붙였다(3은 문서 뒤쪽 "더 읽기" 절에 모았다). **원문에서** 아래의 따옴표 안은 논문 원문 그대로이고, 괄호 안은 그 위치다.

## 명세 기준 통과 여부

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| Few-shot 데이터 크기 | 클래스당 50장 미만 | 클래스당 Train 5, 10, 20, 40장 (`make_splits`가 `k < 50`을 검사) | ✅ |
| CNN 사전 학습 모델 | ResNet, EfficientNet 등 | ResNet18 (ImageNet1K_V1) | ✅ |
| Linear Probing vs Fine-tuning | 두 방식 성능 비교 | LP, FT-layer4, FT-full × K 4개 = 12개 실험 + Scratch 2개 | ✅ |
| 오차 분석표 | 최소 30건, 실패 원인 태깅과 통계 | 93건 태깅, 카테고리·세부 원인·혼동 쌍 통계 ([reports/error_analysis.md](reports/error_analysis.md)) | ✅ (태그는 AI가 붙이고 사용자가 검토, [명세에서 확인할 점](#명세에서-확인할-점)) |
| 시계열 데이터 | 1개 티커, 최소 3년 일봉 | AAPL 1,737거래일 (2020-01-02 \~ 2026-11-30, 약 6.9년) | ✅ |
| 분할 | Train/Validation/Test = 7/1/2, 시간순 | 1,215 / 174 / 348행, 시간순 (검사 PASS) | ✅ |
| 정규화 | Train 통계로만 fit | `TrainOnlyScaler`, fit 행 20\~1214 (검사 PASS) | ✅ |
| 베이스라인 | 최소 2개, 딥러닝 전에 측정 | 9개 (Naive, SMA 5/10/20, EMA 0.1/0.3/0.5, 선형회귀 시간·지연값). 딥러닝보다 먼저 측정(로그: 베이스라인 19:27:39 → 딥러닝 19:27:46)하고, 결과 파일이 없으면 딥러닝이 실행을 거부한다 | ✅ |
| LSTM/GRU | RNN 계열로 예측 | LSTM, GRU (v0\~v4) | ✅ |
| 공정 비교 | 같은 Test 구간 | 모든 모델이 같은 348일 (2025-07-15 \~ 2026-11-30) | ✅ |
| 지표와 개선율 | MAE, RMSE, MAPE, 베이스라인 대비 % | [reports/baseline_comparison.md](reports/baseline_comparison.md) | ✅ |
| 편향/분산 진단 | 각 실험의 Loss 곡선, 진단과 해결책 | 트랙 A 14개, 트랙 B 6개 실험의 곡선 기록, [reports/diagnosis.md](reports/diagnosis.md) | ✅ |
| 누수 방지 체크포인트 | 4개 항목 준수와 근거 | [reports/leakage.md](reports/leakage.md), 자동 검사 20개 PASS | ✅ |
| 필수 시각화 | 4종 | [위 그림 4종](#필수-시각화-4종) | ✅ |
| 용어 통일 | Train/Validation/Test | 문서·그림·로그 모두 Train/Validation/Test | ✅ |
| 보너스 1 | Random Search 또는 Coarse-to-Fine, 시각화, 영향 분석 | 둘 다 적용, [figures/bonus_hparam_search.png](figures/bonus_hparam_search.png) | ✅ |
| 보너스 2 | Attention 또는 Transformer, 긴 시퀀스 효과 | LSTM+Attention, 길이 20/60/120 비교, [figures/bonus_attention.png](figures/bonus_attention.png) | ✅ |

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

**트랙 A 분할**: 공식 trainval(품종당 93\~100장)을 섞어 앞 50장은 Validation(300장, 모든 실험 공통)으로, 나머지에서 K장을 Train으로 쓴다. 공식 test(597장)는 모두 Test다. 같은 파일이 두 구간에 들어가지 않는지 `make_splits`가 검사한다. 원본 서버가 매우 느려서(약 70KB/s) 같은 데이터를 Hugging Face parquet으로 받았다. 라벨 번호와 품종 이름의 대응은 파일 이름(`Bengal_31` 등)으로 확인했다.

## 프로젝트 구조

```
codyssey_A6-2/
├── src/
│   ├── common.py                         # 경로, 시드, 로그(Tee), 그림 설정(AppleGothic)
│   ├── make_tables.py                    # results/*.json → 리포트용 표
│   ├── track_a/                          # 트랙 A: 고양이 6품종 이미지 분류
│   │   ├── pet_data.py                   #   데이터: 6품종 추출, Few-shot 분할, ImageNet 전처리
│   │   ├── transfer_learning.py          #   LP / FT-layer4 / FT-full / Scratch × K
│   │   ├── error_review.py               #   오분류 추출, 사람이 볼 확인용 시트, 태그 표 틀
│   │   ├── error_analysis.py             #   태그 통계, 태그별 갤러리
│   │   ├── improve_pet.py                #   오차 분석에 맞춘 처방 4가지 비교
│   │   └── improve_pet_seeds.py          #   기준 vs 고른 처방을 시드 3개로 확인
│   ├── track_b/                          # 트랙 B: AAPL 주가 예측
│   │   ├── ts_data.py                    #   데이터: 다운로드, 7/1/2 분할, 피쳐, 윈도우, 스케일러, 지표
│   │   ├── baselines.py                  #   베이스라인 (딥러닝보다 먼저 실행)
│   │   ├── ts_models.py                  #   모델: RNN/LSTM/GRU, Attention, 조기 종료 학습
│   │   ├── timeseries_rnn.py             #   딥러닝 실험 v0~v4, 개선율, 그림 3종
│   │   ├── leakage_check.py              #   누수 자동 검사 20개 + 누수 반례
│   │   ├── hparam_search.py              #   보너스 1
│   │   └── attention_experiment.py       #   보너스 2
│   └── experiments/                      # 추가 비교 실험과 설명 그림
│       ├── experiment_regularization.py  #   규제 종류·세기 비교 실험 (트랙 A LP, 시드 5개)
│       ├── lp_augment_experiment.py      #   LP에 FT와 같은 증강을 넣은 재실험 (시드 3개)
│       ├── compare_frameworks.py         #   직접 만든 부분과 실제 라이브러리 비교 측정
│       ├── draw_architectures.py         #   모델 구조 그림 3장 (AlexNet Figure 2 방식)
│       ├── draw_activations.py           #   활성화 함수 모양과 autograd 미분 그림
│       └── draw_lineage.py               #   방법론 계보 그림 (이미지 분류·전이 학습, 시계열 예측)
├── reports/
│   ├── diagnosis.md            # 편향/분산 진단과 해결 전략
│   ├── error_analysis.md       # 오차 분석표 93건, 통계, 처방과 결과
│   ├── error_tags.csv          # 태그 원본 (사람이 채우는 표)
│   ├── baseline_comparison.md  # 베이스라인 vs 딥러닝 비교표와 개선율
│   └── leakage.md              # 누수 방지 근거
├── figures/                    # 그림 17장 (필수 4종은 5장: Loss 곡선이 트랙별로 1장씩, 모델 구조 3장, 보조 3장, 보너스 2장, 추가 실험 3장, 방법론 계보 1장)
├── logs/                       # 스크립트별 실행 로그
├── results/                    # 숫자 결과(JSON, CSV), 분할 목록, 예측값 (모델 가중치 .pt는 git 제외)
├── data/                       # 원본 데이터 (git 제외)
├── docs/
│   ├── 01_basics.md ~ 09_papers_glossary.md  # 공부용 문서 9개 (위 "공부용 문서" 표)
│   └── presentation.html       # 발표 슬라이드 (브라우저로 열기, ← → 이동, N 발표자 노트)
├── setup.sh            # 준비 스크립트 (source ./setup.sh)
├── pyproject.toml, uv.lock, requirements.txt
└── README.md
```

## 설치와 실행

**환경**: Python 3.12, PyTorch 2.2.2(CPU). 결과는 Intel Core i9-9880H(macOS, GPU 없음)에서 만들었다. Intel Mac용 PyTorch 휠은 2.2.2가 마지막이라 버전을 고정했고, 그래서 NumPy도 2.0 미만이다.

**한 번에 준비하기 (Mac의 zsh·bash)**: 저장소 맨 위 폴더에서 실행한다.

```bash
source ./setup.sh
```

[setup.sh](setup.sh)는 [CabinMacSetupFile](https://github.com/Rara-rookie/CabinMacSetupFile)을 `~/.cache/codyssey`에 클론하고, 그 안의 `uv.sh`로 [uv](https://docs.astral.sh/uv/)를 활성화한 뒤 `uv sync --locked`로 라이브러리를 설치한다. uv가 없으면 관리자 권한 없이 `~/.local/bin`에 설치한다. Python은 `.python-version`에 적힌 버전을 uv가 받는다. 터미널 설정을 바꾸므로 `bash`가 아니라 `source`로 실행한다. 준비가 끝나면 이 문서의 `uv run ...` 명령을 그대로 쓴다. 새 터미널을 열어 `uv`를 찾지 못하면 같은 명령을 다시 실행한다.

`uv.sh`는 Python 3.12와 그 pip도 준비하고, 현재 터미널에 바탕 화면으로 가는 별칭 `d`를 만든다. 잠시 꺼 둔 `python`·`pip` 별칭은 `source ./setup.sh off`로 되돌린다.

uv가 이미 있으면 아래 명령만 실행해도 된다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgomp1`은 병렬 계산용이다. 리눅스에서는 `pyproject.toml`의 설정에 따라 CPU 전용 `torch 2.2.2+cpu`, `torchvision 0.17.2+cpu`가 설치된다(GPU용 `nvidia-*` 패키지 없음). pip을 쓰면 `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgomp1
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv sync --locked
```

**OrbStack으로 자동 시연 (Mac)**: [OrbStack](https://orbstack.dev/download)을 설치하고 앱을 한 번 실행해 두면, 이 폴더에서 아래 한 줄로 Ubuntu 24.04 LTS 머신 `codyssey`를 만들고(처음 한 번), 이 저장소를 머신 안 `~/codyssey/` 아래로 복사해 위의 설치와 시연을 차례로 한다. Mac 쪽 파일은 바꾸지 않고, 끝나면 머신 안 결과 폴더를 Finder로 연다(`~/OrbStack/codyssey/home/<사용자>/codyssey/codyssey_A6-2`). 이 저장소를 만든 Mac에서 설치를 뺀 시연 시간은 약 11분이었다(대부분 RNN 시계열 예측 약 8분). `--full`은 나머지 실험까지 전체를 다시 만든다.

```bash
bash scripts/orbstack_demo.sh
```

시연 단계 ([scripts/orbstack_demo.sh](scripts/orbstack_demo.sh)):

1. 주가 베이스라인 (데이터 자동)
2. RNN 계열 시계열 예측
3. 데이터 누수 점검

pip를 쓰면:

```bash
pip install -r requirements.txt
```

**실행 순서**. 데이터는 처음 실행할 때 자동으로 `data/`에 받는다(인터넷 필요). 트랙 B는 명세 규칙대로 베이스라인을 먼저 실행한다.

```bash
uv run python src/track_b/baselines.py
```

```bash
uv run python src/track_b/timeseries_rnn.py
```

```bash
uv run python src/track_b/leakage_check.py
```

```bash
uv run python src/track_a/transfer_learning.py
```

```bash
uv run python src/track_a/error_review.py
```

`error_review.py`가 만든 `data/error_review/sheet_*.png`를 보며 `reports/error_tags.csv`의 `tag`, `subtag`, `note` 칸을 채운 뒤 통계와 갤러리를 만든다. 태그가 있으면 시트의 사진 위에 파란 글씨로 함께 표시된다. `error_analysis.py`는 `results/error_tables.md`(표)와 갤러리만 다시 만들고 `reports/error_analysis.md`는 다시 쓰지 않으므로, 태그를 고쳤다면 표를 리포트에 옮겨 붙인다.

```bash
uv run python src/track_a/error_analysis.py
```

```bash
uv run python src/track_a/improve_pet.py
```

```bash
uv run python src/track_a/improve_pet_seeds.py
```

보너스와 리포트 표:

```bash
uv run python src/track_b/hparam_search.py
```

```bash
uv run python src/track_b/attention_experiment.py
```

```bash
uv run python src/make_tables.py
```

모델 구조 그림 3장:

```bash
uv run python src/experiments/draw_architectures.py
```

실제 라이브러리와 비교(statsmodels는 실행할 때만 임시 설치):

```bash
uv run --with statsmodels python src/experiments/compare_frameworks.py
```

규제 비교 실험과 활성화 함수 그림:

```bash
uv run python src/experiments/experiment_regularization.py
```

LP에 미세 조정과 같은 증강을 넣은 재실험(트랙 A):

```bash
uv run python src/experiments/lp_augment_experiment.py
```

```bash
uv run python src/experiments/draw_activations.py
```

방법론 계보 그림([관련 논문: 방법론 계보](docs/09_papers_glossary.md#방법론-계보-이-과제의-방법은-어디쯤인가)):

```bash
uv run python src/experiments/draw_lineage.py
```

| 스크립트 | 걸린 시간 (이 컴퓨터, 다른 작업과 CPU를 나눠 쓴 상태) |
|---|---|
| baselines.py, leakage_check.py, error_review.py, error_analysis.py, make_tables.py, draw_architectures.py, compare_frameworks.py, draw_activations.py, draw_lineage.py | 각 30초 이내 |
| experiment_regularization.py | 약 2분 30초 |
| lp_augment_experiment.py | 약 54분 |
| timeseries_rnn.py | 약 15\~25분 |
| hparam_search.py | 약 15분 |
| attention_experiment.py | 약 10분 |
| transfer_learning.py | 약 1시간 40분 (Scratch 2개가 약 1시간) |
| improve_pet.py | 약 25분 |
| improve_pet_seeds.py | 약 25분 |

## 재현 방법

- **시드**: 모든 실험의 기본 시드는 42다(`common.SEED`). 트랙 B 딥러닝은 시드 42, 43, 44로 세 번 돌려 평균 ± 표준편차를 낸다. 트랙 A의 개선 효과도 시드 3개로 확인했다.
- **트랙 B는 같은 숫자가 다시 나온다**: `timeseries_rnn.py`를 두 번 돌려 모든 실험의 MAE가 소수점 셋째 자리까지 같은 것을 확인했다.
- **트랙 A는 같은 시드에서도 흔들린다**: CPU 멀티스레드 합성곱은 덧셈 순서가 실행마다 달라 결과가 비트 단위로 같지 않다. K=40 FT-layer4를 같은 시드로 다시 돌렸을 때 Test가 0.844(`logs/transfer_learning.log`, 오차 분석 모델, 오분류 93장)와 0.799(`logs/improve_pet.log`의 "기준 (224)", 오분류 120장)로 달랐다(Validation 곡선이 출렁여 최저 epoch가 6 → 4로 바뀜). 그래서 `transfer_learning.py`를 다시 돌리면 트랙 A의 표와 오분류 목록이 조금 달라질 수 있다. 그래서 트랙 A에서 몇 %p 이내의 차이는 결론으로 삼지 않고, 처방 효과는 시드 3개 평균으로 판단했다([diagnosis.md](reports/diagnosis.md#오차-분석-후-개선)).
- **Few-shot 표본 고정**: `make_splits(k, seed=42)`가 품종마다 파일을 같은 순서로 섞고, 뽑힌 파일 목록을 `results/pet_split_k{5,10,20,40}.json`에 저장한다. K가 작은 Train은 큰 Train의 부분집합이다.
- **주가 고정**: 처음 받은 AAPL 데이터를 `data/AAPL_2020-01-01_2026-11-30.csv`로 저장하고 이후에는 이 파일만 쓴다. 끝 날짜를 2026-11-30으로 고정했다. 받은 시각은 `data/AAPL_2020-01-01_2026-11-30.downloaded_at.txt`에 남는다(2026-12-04 16:36:35). 나중에 받으면 Yahoo의 수정주가 보정 때문에 숫자가 조금 다를 수 있다.
- **로그 시각**: `logs/baselines.log`(19:27:39)와 `logs/timeseries_rnn.log`(19:27:46)는 로그 표의 열 이름을 "Val MAE"에서 "Validation MAE"로 고친 뒤 다시 실행한 것이다. 처음 실행(베이스라인 16:36:35 → 딥러닝 16:38:23)과 숫자가 완전히 같았다. 보너스 로그(`hparam_search.log` 17:07, `attention_experiment.log` 17:14)는 처음 베이스라인 결과(같은 숫자)를 읽어서 만든 것이라, 지금 저장된 베이스라인 로그보다 시각이 앞선다. 베이스라인이 딥러닝보다 먼저라는 순서는 두 실행 모두 지켰다.
- **숫자의 출처**: 리포트의 표는 `src/make_tables.py`가 `results/*.json`에서 만든 `results/tables.md`, `src/track_a/error_analysis.py`가 만든 `results/error_tables.md`, 그리고 각 `logs/*.log`에서 옮겼다.

## 명세에서 확인할 점

- **오차 분석의 Human-in-the-loop**: 명세는 "모델이 틀린 실제 데이터를 사람이 직접 확인"하라고 한다. 이번 93건의 태그는 처음에 이 저장소를 만든 AI 보조 도구(Claude)가 확인용 시트의 사진을 하나씩 직접 보고 붙였다. 그 뒤 사용자가 태그를 함께 표시한 시트(`data/error_review/sheet_01~08.png`, 사진 위 파란 글씨)로 93건을 검토했고 고친 태그는 없었다(2026-12-04). 처음 판단을 AI가 했다는 점을 밝혀 둔다. 나중에 태그를 고친다면(`reports/error_analysis.md`는 자동으로 다시 만들어지지 않는다) `uv run python src/track_a/error_analysis.py`로 `results/error_tables.md`와 갤러리를 다시 만들고, 그 표로 `reports/error_analysis.md`의 통계 부분과 README·diagnosis의 태그 숫자를 고친다. `improve_pet.py`도 다시 실행해야 태그별 해결 수가 맞는다.
- **오차 분석에 Test를 쓴 것**: 30건 이상을 모으려면 Validation(300장, 오분류 약 36건)보다 Test(597장, 93건)가 넉넉해서 Test 오분류를 분석했다. 대신 처방은 Validation 정확도로 골랐고, Test는 고른 뒤 비교에만 썼다. 그래도 Test 사진을 본 사람이 처방 후보를 정했으므로 Test 개선 폭은 조금 낙관적일 수 있다.
- **용어 통일 규칙과 명세 자체의 표기**: 제약 사항은 Train/Validation/Test로 통일하라고 하지만, 명세 본문은 "Train/Dev/Test"(과제 목표), "Train/Val Loss"(결과물, 시각화 가이드)를 쓴다. 이 저장소는 규칙대로 Validation으로 적었다.
- **피쳐 생성 시점**: 체크포인트 4는 "분할 전에 생성"하라고 한다. 분할 전에 만들어도 안전한 것은 과거 값만 쓰는 피쳐뿐이라, 이 저장소는 "잘라 보기 검사"로 그 조건을 확인했다([leakage.md](reports/leakage.md#4-피쳐-생성-시점-분할-전에-과거-값만으로)).
- **시계열 증강 범주**: 명세는 "금지/주의 범주를 반드시 확인"하라고 하지만 목록이 없다. 이 저장소는 트랙 B에 증강을 쓰지 않았고, 판단 근거를 [leakage.md](reports/leakage.md#시계열-증강-명세-주의-사항)에 적었다.
- **"최소 기준" 건수**: 기능 요구 사항 5의 제목은 "최소 기준"인데 본문에 건수가 없다. 최종 결과물의 "최소 30건"을 따랐다.
- **제공 CSV 파일**: "인터넷 불가 시 제공 CSV 사용 가능"이라는데 위치가 명세에 없다. 처음 받은 주가를 `data/`에 CSV로 저장해 그 파일로 실험했다.
- **Dogs vs Cats 대신 Oxford-IIIT Pet**: 명세 추천 표의 Dogs vs Cats는 라이선스가 불명확해서, 라이선스가 분명한(CC BY-SA 4.0) Oxford-IIIT Pet을 썼다. 명세의 "클래스당 50장 미만" 조건은 Train에만 적용했다(Validation과 Test는 평가용이라 더 많다).
