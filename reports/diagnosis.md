# 성능 진단 리포트 (편향/분산)

> 그림: [figures/pet_loss_curves.png](../figures/pet_loss_curves.png), [figures/pet_shots_vs_strategy.png](../figures/pet_shots_vs_strategy.png), [figures/ts_loss_curves.png](../figures/ts_loss_curves.png), [figures/pet_improvement.png](../figures/pet_improvement.png)
>
> 로그: [logs/transfer_learning.log](../logs/transfer_learning.log), [logs/timeseries_rnn.log](../logs/timeseries_rnn.log), [logs/improve_pet.log](../logs/improve_pet.log)

## 한 줄 결론

- **트랙 A (이미지)**: 사전 학습 모델을 쓴 모든 실험이 **High Variance**다(Train 정확도 1.000, Validation 0.65~0.88). 데이터를 늘릴수록(K = 5 → 40) 격차가 0.29~0.35 → 0.12~0.13으로 줄었고, 데이터가 아주 적을 때(K=5)는 **많이 얼리는 것(LP)** 이 가장 좋았다. 처음부터 학습한 Scratch는 Train에서도 덜 배우고(Train Loss 0.16~0.19) Validation은 훨씬 나쁜 **High Bias + High Variance**였다.
- **트랙 B (시계열)**: 큰 LSTM(v3)은 전형적인 **High Variance**(Train Loss 0.0024, Validation Loss 2.137)였고, Dropout·L2·조기 종료(v4)로 격차를 없앴다. 그런데 격차가 사라진 자리에서 모델은 Naive와 같은 수준에 머물렀다. 남은 오차는 모델 문제가 아니라 **데이터에 예측할 신호가 거의 없어서 생긴 줄일 수 없는 오차**다.

## 진단 기준

| 상태 | Train Loss | Validation Loss | 처방 |
|---|---|---|---|
| High Bias | 높음 | 높음 (Train과 비슷) | 모델 복잡도↑, 더 오래 학습, 더 좋은 입력 |
| High Variance | 낮음 | 높음 (큰 격차) | 정규화(Dropout, L2), 데이터↑(증강), 조기 종료, 얼리기 |

"높다/낮다"는 기준점과 비교해야 한다.
- 트랙 A 기준점: 6품종을 아무렇게나 찍으면 Cross-Entropy = ln 6 ≈ 1.79, 정확도 1/6 ≈ 0.167.
- 트랙 B 기준점: Naive(어제 값 그대로)의 Loss. 곡선 그림에 회색 점선으로 그렸다.

---

## 트랙 A: Few-shot 전이 학습

### 모델 구조

![트랙 A 모델 구조](../figures/arch_track_a_resnet18.png)

AlexNet 논문(Krizhevsky et al., 2012) Figure 2 방식으로 직접 그린 구조도(`src/draw_architectures.py`). 상자는 각 층의 출력 텐서이고 세로·깊이는 H×W, 가로 두께는 채널 수다(길이는 제곱근 비례로 축소). 회색은 얼린 층, 주황은 학습하는 층이고, 아래 표는 네 전략의 학습 범위다. 이 리포트의 진단은 모두 이 그림의 학습 범위(LP, FT-layer4, FT-full, Scratch)를 비교한 것이다.

### 실험 결과 (최저 Validation Loss epoch 기준)

| K | 전략 | 학습 파라미터 | best/총 epoch | Train Loss | Validation Loss | Train 정확도 | Validation 정확도 | Test 정확도 |
|---|---|---|---|---|---|---|---|---|
| 5 | **LP** | 3,078 | 36/60 | 0.039 | 0.709 | 1.000 | **0.713** | **0.621** |
| 5 | FT-layer4 | 8,396,806 | 15/20 | 0.000 | 0.753 | 1.000 | 0.687 | 0.578 |
| 5 | FT-full | 11,179,590 | 8/20 | 0.007 | 0.727 | 1.000 | 0.653 | 0.583 |
| 10 | LP | 3,078 | 60/60 | 0.040 | 0.502 | 1.000 | 0.800 | 0.729 |
| 10 | FT-layer4 | 8,396,806 | 6/20 | 0.003 | 0.436 | 1.000 | 0.810 | 0.734 |
| 10 | **FT-full** | 11,179,590 | 15/20 | 0.004 | 0.378 | 1.000 | **0.843** | **0.772** |
| 10 | Scratch | 11,179,590 | 25/40 | 0.189 | 2.289 | 0.967 | 0.410 | 0.348 |
| 20 | LP | 3,078 | 57/60 | 0.031 | 0.371 | 1.000 | 0.847 | 0.787 |
| 20 | FT-layer4 | 8,396,806 | 17/20 | 0.000 | 0.293 | 1.000 | 0.867 | 0.814 |
| 20 | **FT-full** | 11,179,590 | 19/20 | 0.001 | 0.270 | 1.000 | **0.877** | **0.827** |
| 40 | LP | 3,078 | 23/60 | 0.046 | 0.335 | 1.000 | 0.867 | 0.834 |
| 40 | **FT-layer4** | 8,396,806 | 6/20 | 0.009 | 0.340 | 1.000 | **0.880** | 0.844 |
| 40 | FT-full | 11,179,590 | 6/20 | 0.007 | 0.259 | 1.000 | 0.877 | **0.846** |
| 40 | Scratch | 11,179,590 | 37/40 | 0.164 | 1.183 | 0.975 | 0.550 | 0.531 |

K는 클래스당 Train 장수, 6품종이므로 Train은 6K장이다(K=40이면 240장). Validation 300장, Test 597장은 모든 실험에 같다. 굵은 글씨는 K마다 Validation 정확도가 가장 높은 전략이다.

### Linear Probing vs Fine-tuning

| K | LP Test | FT-layer4 Test | FT-full Test | Validation으로 고른 전략 |
|---|---|---|---|---|
| 5 | **0.621** | 0.578 | 0.583 | LP |
| 10 | 0.729 | 0.734 | **0.772** | FT-full |
| 20 | 0.787 | 0.814 | **0.827** | FT-full |
| 40 | 0.834 | 0.844 | **0.846** | FT-layer4 (Validation 0.880, FT-full과 0.003 차이) |

**데이터 크기에 따른 Fine-tuning 범위 (Layer Freezing Strategy)**

- **K=5 (30장)**: LP가 가장 좋다(Test 0.621, FT보다 3.8~4.3%p 높음). 학습할 파라미터가 3,078개뿐이라 30장으로도 덜 외운다. FT-layer4는 Train Loss가 0.000까지 떨어져 30장을 완전히 외웠고, 그만큼 Validation이 나빴다.
- **K=10 이상**: 몸통까지 미세 조정하는 쪽이 좋아진다. 품종 구분에 필요한 "털 무늬·눈 색" 같은 특징은 ImageNet 특징을 그대로 쓰는 것만으로는 부족하고, 사진이 60장을 넘으면 몸통을 조금 바꿀 만큼의 정보가 생긴다.
- **K=40**: 세 전략의 차이가 1.2%p 안으로 줄어든다. 데이터가 충분해지면 무엇을 얼리든 비슷해진다.
- 결론: **데이터가 적을수록 많이 얼리고(LP), 늘어날수록 더 깊이 푼다(FT).** 이 저장소의 경계는 클래스당 5장과 10장 사이였다.

### 편향/분산 진단

[figures/pet_loss_curves.png](../figures/pet_loss_curves.png)에서 K=10, 40의 네 전략을 볼 수 있다.

1. **전이 학습 전략은 모두 High Variance.** Train 정확도는 모두 1.000이고 Train Loss는 0.000~0.046인데, Validation Loss는 0.26~0.75다. Train 사진을 모두 외운 상태다. FT-layer4와 FT-full의 곡선에서는 Train Loss가 5 epoch 안에 0 근처로 떨어지고, 그 뒤 Validation Loss가 다시 오르거나 출렁인다.
2. **데이터가 늘수록 격차가 줄어든다.** Train 정확도 − Validation 정확도는 K=5에서 0.29~0.35, K=40에서 0.12~0.13이다([figures/pet_shots_vs_strategy.png](../figures/pet_shots_vs_strategy.png) 오른쪽). "데이터↑"가 High Variance의 처방이라는 것을 그대로 보여 준다.
3. **Scratch는 High Bias와 High Variance가 함께 있다.** Train Loss가 0.16~0.19로 전이 학습(0.00~0.05)보다 훨씬 높고(덜 배움), Validation Loss는 1.18~2.29로 무작위 찍기(1.79) 근처다(못 일반화함). 1,100만 개 파라미터를 240장으로 처음부터 맞추려 해서 둘 다 실패했다.

### 적용한 처방과 이유

| 처방 | 어디에 | 왜 이것을 골랐나 |
|---|---|---|
| 사전 학습 가중치 사용 (전이 학습) | 모든 전략 | Scratch는 K=40에서도 Test 0.531. 사전 학습 FT-layer4는 0.844로 31.3%p 높다. 데이터를 늘릴 수 없는 Few-shot에서 가장 큰 처방이다 |
| 얼리기 (학습 범위 줄이기) | K=5에서 LP 선택 | 학습 파라미터를 3,600배 줄여(1,118만 → 3,078) 외울 여지를 없앴다 |
| 조기 종료 | 모든 실험 | Validation Loss가 가장 낮은 epoch(예: K=40 FT-layer4는 20 epoch 중 6번째)의 가중치로 되돌린다 |
| L2 규제 (weight decay 1e-4) | 모든 실험 | AdamW의 기본 규제. 가중치가 커지지 않게 한다 |
| 차등 학습률 | FT | 몸통 1e-4·3e-4, fc 3e-3. 사전 학습 특징을 크게 망가뜨리지 않고 조금만 바꾼다 |
| 데이터 증강 | 모든 FT | RandomResizedCrop(0.5~1), 좌우 뒤집기. 오차 분석 뒤 더 강한 증강을 시험했다([아래](#오차-분석-후-개선)) |

Dropout은 쓰지 않았다. ResNet18은 원래 Dropout이 없는 구조이고, 학습하는 층이 fc 하나뿐인 LP에서는 Dropout보다 얼리기 자체가 더 강한 규제이기 때문이다. 나중에 LP에서 규제 7가지를 시드 5개로 비교한 추가 실험에서도 Dropout은 효과가 없었고(K=10 −0.50 ± 0.25%p, K=40 −0.40 ± 0.48%p), 사진이 가장 적을 때는 데이터 증강(+2.61 ± 0.37%p), 240장일 때는 조기 종료(+0.44 ± 0.16%p)가 가장 나았다([README 규제 비교](../README.md#규제-종류별-설명과-비교-실험)).

### Scratch 대비 전이 학습의 이점

| K | Scratch Test | 전이 학습 최고 Test | 차이 |
|---|---|---|---|
| 10 | 0.348 | 0.772 (FT-full) | +42.4%p |
| 40 | 0.531 | 0.846 (FT-full) | +31.5%p |

가장 큰 이점은 **"보는 법"을 처음부터 배우지 않아도 된다**는 점이다. 선·모서리·털 질감을 찾는 필터는 ImageNet 120만 장으로 이미 배워 두었고, 우리 240장은 "이 특징 조합이면 어떤 품종"만 배우면 된다. 그래서 전이 학습은 K=10(60장)만으로도 Scratch K=40(240장)보다 24.1%p 높다. 데이터를 4배 모은 것보다 사전 학습이 더 큰 효과를 냈다.

### 모델 구조 문제인가, 데이터 문제인가 (교차 분석)

학습 곡선과 오차 분석 태그([error_analysis.md](error_analysis.md))를 함께 보면 다음과 같다.

| 관찰 | 학습 곡선 | 오차 태그 분포 | 판단 |
|---|---|---|---|
| Train은 다 맞히고 Validation에서 틀림 | High Variance | - | Train에 없는 경우를 일반화하지 못함 |
| 틀린 93장 중 56장이 비슷한 품종끼리 | - | 클래스 유사성 60.2% | 모델이 세부 특징(무늬, 눈 색, 발끝)을 충분히 구분하지 못함 |
| 그중 15장은 새끼 고양이, 13장은 드문 털색 | - | 세부 원인 | Train 40장에 이런 경우가 거의 없음 → **데이터 다양성 문제** |
| 12장은 단서가 선명한데 틀림 | - | 모델 한계 12.9% | 해상도·구조의 한계 → **모델 쪽 문제** |
| 데이터 품질·라벨 오류는 10장 | - | 10.8% | 사진 자체의 문제는 작은 몫 |

정리하면 오차의 대부분은 "비슷한 품종을 가르는 작은 특징을 덜 배운 것"이고, 그 원인은 Train에 다양한 경우(새끼, 드문 털색)가 부족한 데이터 문제와 작은 무늬를 보는 해상도·구조 문제가 섞여 있다. 그래서 개선은 두 방향(고해상도 = 모델 쪽, 강한 증강 = 데이터 쪽)을 따로 시험해 어느 쪽이 효과가 있는지 분리했다.

### 오차 분석 후 개선

오차 분석([error_analysis.md](error_analysis.md#가장-큰-실패-패턴에-대한-조치와-결과))에서 정한 처방(고해상도 320 + 강한 증강)을 K=40 FT-layer4에 적용했다. 시드 3개 평균으로 Validation 0.859 ± 0.021 → 0.891 ± 0.009, Test 0.828 ± 0.025 → 0.843 ± 0.006(+1.5%p)이다.

편향/분산 관점에서 보면, 기준 설정은 1~4 epoch만에 Train을 외우고 Validation이 출렁였다(High Variance). 강한 증강 뒤에는 시드 3개 중 2개에서 최저 Validation epoch가 15~17로 늦어졌고(나머지 1개는 2), 시드 간 Test 표준편차가 0.025 → 0.006으로 줄었다. **증강이 외우기를 늦춰 결과의 흔들림(분산)을 줄인 것**으로 보인다. 다만 고른 epoch의 Train 정확도가 여전히 0.963~1.000이고 Validation은 0.883~0.903이라 High Variance 자체가 사라지지는 않았다. 남은 처방은 Train 사진을 늘리는 것이다(새끼, 드문 털색).

**실행 간 흔들림 주의**: 같은 K=40 FT-layer4 설정을 다시 돌렸을 때 Test가 0.844(오차 분석 모델)와 0.799로 달랐다. CPU 멀티스레드 계산이 비트 단위로 같지 않고, 출렁이는 Validation 곡선에서 최저 epoch가 바뀌기 때문이다. 위 전략 표에서 K=40의 세 전략 차이(1.2%p)는 이 흔들림보다 작으므로 "K=40에서는 셋이 비슷하다"까지만 결론으로 삼는다. K=5에서 LP가 앞선 차이(3.8~4.3%p)와 Scratch와의 차이(31%p 이상)는 흔들림보다 훨씬 크다.

---

## 트랙 B: 시계열

### 실험 결과 (seed 42, 최저 Validation Loss epoch)

| 모델 | best/stop epoch | Train Loss | Validation Loss | Naive Train Loss | Naive Validation Loss | Train MAE ($) | Validation MAE ($) |
|---|---|---|---|---|---|---|---|
| v0 LSTM-가격(150ep) | 149/150 | 0.0003638 | 0.001136 | 0.0002261 | 0.0006376 | 2.669 | 4.298 |
| v1 LSTM-가격(400ep) | 333/363 | 0.0002269 | 0.0006312 | 0.0002261 | 0.0006376 | 2.025 | 3.051 |
| v2 LSTM-수익률 | 44/64 | 0.7422 | 1.136 | 0.7993 | 1.191 | 1.993 | 3.012 |
| v2 GRU-수익률 | 31/51 | 0.7754 | 1.169 | 0.7993 | 1.191 | 2.006 | 3.030 |
| v3 LSTM-과적합 (최저점) | 5/150 | 0.794 | 1.192 | 0.7993 | 1.191 | 2.014 | 3.024 |
| v3 LSTM-과적합 (150 epoch째) | - | 0.002441 | 2.137 | 0.7993 | 1.191 | - | - |
| v4 LSTM-규제 | 5/25 | 0.7961 | 1.191 | 0.7993 | 1.191 | 2.015 | 3.019 |

Loss 단위: v0·v1은 Train MinMax로 0~1로 바꾼 종가의 MSE, v2~v4는 Train 평균·표준편차로 표준화한 로그 수익률의 MSE.

**Validation Loss가 Train Loss보다 원래 높은 이유**: Naive의 Loss도 Train 0.799, Validation 1.191로 Validation이 높다. Validation 구간(2024-11 ~ 2025-07)에 2025년 4월 초 하루 ±7~14% 같은 큰 변동(2025-04-03, 04-04, 04-09)이 있어 수익률이 Train보다 출렁였기 때문이다. 그래서 두 곡선의 **절대 격차가 아니라, 같은 구간의 Naive 점선과 비교**해서 진단한다.

### 실험별 진단

**v0 → v1: High Bias (덜 학습함) → 더 오래 학습**
- v0(최대 150 epoch)은 세 시드 모두 최저 Validation epoch가 148~150이었다. 곡선이 끝까지 내려가는 중에 멈춘 것이다.
- Train Loss 0.000364는 Naive(0.000226)의 1.6배, Validation Loss 0.001136은 Naive(0.000638)의 1.8배다. Train과 Validation이 **둘 다 기준보다 비슷한 비율로 높다** → High Bias(덜 배움). 가격 MAE도 Train 2.669, Validation 4.298로 Naive(Validation 3.021)보다 나쁘다.
- 처방: 모델 복잡도를 올리기 전에 가장 값싼 처방인 "더 오래 학습"부터 했다. epoch 상한 400, 조기 종료 인내 30(v1).
- 결과(시드 3개 평균): Validation MAE 4.348 → 3.067, Test MAE 5.198 → 3.442 (**33.8% 감소**). Train·Validation Loss가 Naive 수준까지 내려왔다.

**v1: 학습 구간에서는 Naive와 같고, Test에서 무너짐 → 분포 이동(외삽) 문제**
- Train Loss 0.0002269 ≈ Naive 0.0002261, Validation Loss 0.0006312 ≈ Naive 0.0006376. Train과 Validation에서는 "어제 값 그대로"를 배웠다. 격차는 Naive와 같은 크기라 High Variance가 아니다.
- 그런데 Test MAE는 3.442로 Naive(3.120)보다 10.3% 나쁘다. Test 가격($201~$359)이 Train 최고가($234)를 넘어서 MinMax 값이 1을 넘고, 모델이 본 적 없는 범위가 되었다. 이것은 편향/분산이 아니라 **입력 표현의 문제**다.
- 처방: 가격 대신 수익률을 예측(v2). Test MAE 3.442 → 3.141 (8.7% 감소).

**v2: 약한 High Variance + 신호 부족**
- Train Loss 0.742는 Naive(0.799)보다 7.1% 낮지만, Validation Loss 1.136은 Naive(1.191)보다 4.6%만 낮다. Train에서 찾은 패턴의 일부만 Validation에 남았다.
- 44 epoch 이후 Train Loss는 계속 내려가는데 Validation Loss는 다시 오른다(과적합 시작). 조기 종료가 44 epoch 가중치로 되돌렸다.

**v3: 전형적인 High Variance**
- hidden 128, 2층(약 20만 파라미터)에 규제 없이 150 epoch를 돌리면 Train Loss는 0.0024까지 떨어지고(1,074개 표본을 거의 외움), Validation Loss는 2.137로 Naive(1.191)의 1.8배가 된다. [figures/ts_loss_curves.png](../figures/ts_loss_curves.png)의 v3 그림에서 두 곡선이 X자로 벌어진다.

**v4: v3에 정규화 적용 → 격차는 사라지고 Naive 수준에 머묾**
- 처방: Dropout 0.3, L2(weight decay 1e-3), 조기 종료 20.
- **왜 이 처방인가**: High Variance의 처방은 "정규화"와 "데이터 늘리기"다. 주가는 과거 데이터를 더 만들 수 없고, 시계열 증강(Jittering, Time-warping)은 금융 데이터의 성질을 망가뜨려 쓰지 않기로 했다([leakage.md](leakage.md#시계열-증강-명세-주의-사항)). 그래서 데이터 없이 쓸 수 있는 세 가지(Dropout: 특정 뉴런에 기대 외우는 것 방지, L2: 가중치 크기 제한, 조기 종료: 외우기 시작하기 전에 멈춤)를 함께 적용했다.
- 결과: Train Loss 0.796, Validation Loss 1.191로 둘 다 Naive와 같다. 격차는 사라졌다. 하지만 이 자리는 "좋은 상태"가 아니라 **Naive 수준의 High Bias**처럼 보인다.
- 이 남은 오차를 모델 복잡도를 올려 줄일 수 있을까? v3이 이미 답했다. 복잡도를 올리면 Train만 좋아지고 Validation은 나빠진다. 보너스 1의 36번 탐색에서도 Validation Loss가 1.148~1.200 안에 갇혀 있었다. 남은 오차는 **줄일 수 없는 오차(신호가 없는 잡음)** 로 판단한다.

### 모델 구조 선택: 왜 LSTM/GRU인가

![트랙 B 모델 구조](../figures/arch_track_b_lstm.png)

입력 창이 30일(보너스에서는 120일까지)이라 일반 RNN은 기울기 소실 때문에 먼 날을 배우기 어렵다. 그래서 기억 칸과 게이트가 있는 LSTM/GRU를 기본으로 썼다(게이트 식과 근거: [baseline_comparison.md](baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나)). 다만 v4에서 본 것처럼 AAPL의 남은 오차는 구조가 아니라 신호 부족에서 온다. 그래서 셀을 바꾸거나(LSTM ↔ GRU) 창을 늘려도(20 → 120일) Test MAE가 3.13~3.14에서 움직이지 않았다.

### 트랙 B에서 남은 개선 방향

- 다른 정보 넣기: 시장 지수(나스닥), 금리, 실적 발표일처럼 AAPL 과거 값에 없는 정보
- 목표 바꾸기: 정확한 가격 대신 오를지 내릴지(방향), 또는 변동성 크기 예측
- Loss 바꾸기: 평가 지표가 MAE이므로 MSE 대신 L1 Loss로 학습

## 재현

```bash
uv run python src/transfer_learning.py
uv run python src/improve_pet.py
uv run python src/baselines.py
uv run python src/timeseries_rnn.py
```
