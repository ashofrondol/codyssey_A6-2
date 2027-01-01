# 하이퍼파라미터 탐색과 Attention (보너스)

하이퍼파라미터를 어떻게 찾았고 무엇이 가장 큰 영향을 줬는지, Attention이 먼 시점의 정보를 어떻게 직접 가져오는지 알 수 있다.

[← 이전: 편향/분산 진단과 규제](06_diagnosis_regularization.md) · [README](../README.md) · [다음: 활성화 함수, 실제 프레임워크와 비교 →](08_frameworks_activations.md)

## 목차

- [Grid Search vs Random Search](#grid-search-vs-random-search)
- [보너스 1: Hyperparameter Tuning](#보너스-1-hyperparameter-tuning)
  - [Random Search: 격자보다 무작위가 나은 이유](#random-search-격자보다-무작위가-나은-이유)
- [Attention의 원리](#attention의-원리)
  - [이 저장소의 Attention을 숫자로 따라가기](#이-저장소의-attention을-숫자로-따라가기)
  - [다른 방식: 내적 Attention (Transformer, 이 저장소는 쓰지 않음)](#다른-방식-내적-attention-transformer-이-저장소는-쓰지-않음)
- [보너스 2: Attention](#보너스-2-attention)
  - [Attention: 먼 곳을 직접 보는 장치](#attention-먼-곳을-직접-보는-장치)

## Grid Search vs Random Search

파라미터 2개(학습률 lr, Dropout)를 9번 시험한다고 하자.
- Grid: lr 3개 × Dropout 3개. **lr은 3가지 값만** 본다.
- Random: 9번 모두 다른 lr과 다른 Dropout. **lr을 9가지 값**으로 본다.

중요한 파라미터가 lr 하나뿐이라면 Random이 같은 비용으로 3배 촘촘히 찾는다. **Coarse-to-Fine**은 넓게 무작위로 본 뒤, 좋았던 설정들이 모인 범위로 좁혀 다시 무작위로 찾는다.

학습률은 1e-4와 1e-2 사이에서 **로그 눈금으로** 뽑는다. 보통 눈금으로 뽑으면 대부분 0.001\~0.01에 몰려 0.0001\~0.001을 거의 시험하지 못한다.

## 보너스 1: Hyperparameter Tuning

> 코드: [src/track_b/hparam_search.py](../src/track_b/hparam_search.py) · 로그: [logs/hparam_search.log](../logs/hparam_search.log)

v2 수익률 모델의 파라미터 7개(셀 종류, 창 길이, hidden, 층 수, Dropout, 학습률, weight decay)를 탐색했다. Grid로 값을 4개씩만 잡아도 4⁷ = 16,384번 학습해야 한다. 그래서 **Random Search 24회(Coarse)** 로 넓게 본 뒤, 상위 5개가 차지한 범위로 좁혀 **12회 더(Fine)** 찾았다. 학습률과 weight decay는 로그 눈금으로 뽑았다. 선택 기준은 Validation Loss이고, Test는 고른 설정 하나만 시드 3개로 평가했다.

![보너스 1](../figures/bonus_hparam_search.png)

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
- Fine 단계의 최저값(1.1488)은 Coarse 최저값을 넘지 못했다. 36번 시도 전체의 Validation Loss가 1.148\~1.200 안에 갇혀 있어, 좁혀 봐도 더 내려갈 곳이 없었다.
- 최고 설정의 Test MAE는 3.123으로 Naive(3.120)보다 0.07% 나쁘다. Validation MAE도 3.076으로 Naive(3.021)보다 나쁘다. MSE(학습 Loss)를 가장 낮춘 설정이 MAE(평가 지표)까지 낮추지는 못했다.
- 배운 점: 하이퍼파라미터 탐색은 모델이 배울 신호가 있을 때 그 신호를 더 잘 뽑는 도구다. 신호가 없는 문제에서는 어떤 설정도 Naive를 넘지 못한다는 것을 36번의 시도가 확인해 주었다.

### Random Search: 격자보다 무작위가 나은 이유

**이 방법은 어디서 왔나** (원 논문에서: Bergstra & Bengio 2012). 위에서 Grid 대신 Random Search로 넓게 본 근거다.

**논문**: J. Bergstra, Y. Bengio 2012, *Random Search for Hyper-Parameter Optimization* (JMLR 13:281–305).

- **핵심 주장**: 같은 범위에서 무작위로 고르면 격자(grid)보다 "계산 시간의 일부만으로 같거나 더 좋은" 모델을 찾는다.
- **이유(낮은 유효 차원)**: 결과를 정말 좌우하는 하이퍼파라미터는 보통 몇 개뿐이다. 격자는 값 3개 × 3개 = 9번을 해도 중요한 파라미터를 3가지 값으로만 보지만, 무작위 9번은 9가지 값으로 본다.
- **숫자**: 신경망 실험(하이퍼파라미터 7개)에서 무작위 8번이 평균 100번짜리 격자와 같거나 더 좋았다(그림 5). 더 큰 범위에서는 32번이 있어야 격자를 꾸준히 이겼다. 심층 신경망(32차원 탐색 공간)에서는 7개 데이터 중 4개에서 같고 1개에서 더 좋았다.

**원문에서**

> "This paper shows empirically and theoretically that randomly chosen trials are more efficient for hyper-parameter optimization than trials on a grid." (Abstract, p. 281)
>
> "random search is more efficient than grid search in high-dimensional spaces because functions Ψ of interest have a low effective dimensionality; essentially, Ψ of interest are more sensitive to changes in some dimensions than others" (Section 1, p. 283)

무작위 탐색이 격자보다 효율적인 이유는 결과(Ψ)가 **일부 하이퍼파라미터에만 민감하기** 때문이다(낮은 유효 차원).

**이 과제와 연결**: 보너스 1에서 36번 탐색한 결과, Validation Loss를 좌우한 것은 weight decay(중요도 0.309)와 학습률(0.254) 두 개였고 층 수(0.028)·Dropout(0.078)은 거의 상관없었다. 논문의 "유효 차원이 낮다"는 설명과 맞는다.

## Attention의 원리

LSTM은 마지막 은닉 상태 h(T) 하나에 모든 과거를 눌러 담는다. Attention은 모든 시점의 h(1), …, h(T)에 점수를 매겨 중요한 시점을 골라 섞는다.

점수 eᵢ = vᵀ tanh(W hᵢ) → 가중치 aᵢ = softmax(e)ᵢ = e^{eᵢ} ÷ Σⱼ e^{eⱼ} → context = Σ aᵢ hᵢ

**softmax 숫자 예시**: 점수 (2, 0, 0) → e² = 7.39, e⁰ = 1 → 가중치 (7.39, 1, 1) ÷ 9.39 = (0.79, 0.11, 0.11). 첫 시점에 79% 집중한다.

멀리 떨어진 시점도 한 번에 직접 가져오므로, 기억을 60걸음 동안 들고 갈 필요가 없다. 다만 **가져올 정보가 실제로 있어야** 효과가 있다. 보너스 2는 정보가 있는 합성 데이터와 거의 없는 주가 수익률에서 이 차이를 비교한다.

### 이 저장소의 Attention을 숫자로 따라가기

`ts_models.AdditiveAttention`은 Bahdanau 외(2015)의 더하기(additive) 방식에서 질의(번역 중인 쪽 상태)를 뺀 형태다. "창 안의 어느 날이 중요한가"를 날마다 따로 점수 매긴다.

1. **점수**: eᵢ = vᵀ tanh(W hᵢ + b). 시점마다 은닉 상태를 작은 신경망(W, tanh, v)에 넣어 숫자 하나를 얻는다.
2. **가중치**: a = softmax(e). 모두 양수이고 합이 1이다.
3. **요약(context)**: Σ aᵢ hᵢ. 가중치대로 섞은 은닉 상태다.
4. 이 context를 마지막 은닉 상태 h(T)와 이어 붙여 출력층에 넣는다.

**숫자 예시** (3일, hidden 2). h₁ = (1, 0), h₂ = (0, 1), h₃ = (1, 1). W는 항등 행렬, b = 0, v = (2, −1).

| 단계 | 1일 | 2일 | 3일 |
|---|---|---|---|
| tanh(W hᵢ) | (0.7616, 0) | (0, 0.7616) | (0.7616, 0.7616) |
| 점수 eᵢ = vᵀ(…) | 2 × 0.7616 = **1.5232** | −0.7616 | 2 × 0.7616 − 0.7616 = 0.7616 |
| e^(eᵢ) | 4.5868 | 0.4669 | 2.1417 (합 7.1954) |
| 가중치 aᵢ | **0.6375** | 0.0649 | 0.2976 |

context = 0.6375 × (1, 0) + 0.0649 × (0, 1) + 0.2976 × (1, 1) = **(0.9351, 0.3625)**. v가 첫 번째 칸을 좋아하도록(+2) 정해져 있어서 1일에 64%가 몰렸다. 이 저장소의 `AdditiveAttention`에 같은 가중치를 넣어도 같은 가중치·context가 나온다. 학습은 W, b, v를 바꿔 "어느 날에 점수를 줄지"를 배운다. Adding Problem에서는 표시된 두 날에 0.5씩 몰리도록 배웠다(아래 [보너스 2](#보너스-2-attention) 그림 (나)).

### 다른 방식: 내적 Attention (Transformer, 이 저장소는 쓰지 않음)

Transformer는 질의(query) q, 열쇠(key) k, 값(value) v를 따로 두고 점수를 **내적**으로 매긴다.

점수 = q · kᵢ ÷ √d, 가중치 = softmax(점수), 출력 = Σ 가중치ᵢ × vᵢ

**숫자 예시**: 위 h₁\~h₃를 열쇠로, 값을 (1, 2, 3)으로, 질의 q = (1, 1), d = 2.
- 점수: (1·1 + 1·0) ÷ √2 = 0.7071, 0.7071, (1 + 1) ÷ √2 = 1.4142
- 가중치: 0.2483, 0.2483, **0.5035** → 출력 = 0.2483 × 1 + 0.2483 × 2 + 0.5035 × 3 = **2.2552** (PyTorch `scaled_dot_product_attention`과 같다)
- q와 방향이 가장 비슷한 열쇠(h₃)에 가장 많이 몰린다. **√d로 나누는 이유**: 차원 d가 크면 내적 값이 커져 softmax가 한 칸에 거의 다 몰린다(기울기가 거의 0). √d로 나눠 점수 크기를 비슷하게 유지한다.

| | 더하기 방식 (이 저장소) | 내적 방식 (Transformer) |
|---|---|---|
| 점수 | vᵀ tanh(W hᵢ + b) | q · kᵢ ÷ √d |
| 질의 | 없음(고정된 v가 "중요한 날"의 기준) | 있음(위치마다 다른 질의) |
| 계산 | 작은 신경망 | 행렬 곱 한 번 |

- **Self-attention**: 같은 수열에서 q, k, v를 모두 만든다(각각 다른 행렬을 곱한다). 모든 위치가 모든 위치를 본다.
- **마스킹(masking)**: 미래를 보면 안 되는 문제에서는 softmax 전에 미래 위치의 점수를 −∞로 바꿔 가중치를 0으로 만든다. 이 저장소의 창은 처음부터 과거 30\~120일만 담아서 따로 마스킹하지 않는다.
- **Multi-head**: 서로 다른 행렬로 만든 Attention 여러 개를 나란히 계산해 이어 붙인다. 이 저장소는 Attention 하나만 쓴다.

## 보너스 2: Attention

> 코드: [src/track_b/attention_experiment.py](../src/track_b/attention_experiment.py), [src/track_b/ts_models.py](../src/track_b/ts_models.py) (`AdditiveAttention`) · 로그: [logs/attention_experiment.log](../logs/attention_experiment.log)

LSTM의 모든 시점 은닉 상태에 점수 eᵢ = vᵀ tanh(W hᵢ)를 매긴다. 이 점수를 softmax 가중치로 바꿔 섞은 context를 마지막 은닉 상태와 이어 붙여 예측한다.

![보너스 2 모델 구조: LSTM + Additive Attention](../figures/arch_bonus_lstm_attention.png)

![보너스 2](../figures/bonus_attention.png)

| 실험 | 모델 | 길이 20 | 길이 60 | 길이 120 |
|---|---|---|---|---|
| Adding Problem, Test MSE (못 배우면 0.167) | RNN | 0.0122 | 0.1550 | 0.1579 |
| | LSTM | 0.0008 | 0.0020 | 0.1578 |
| | **LSTM+Attention** | **0.0001** | **0.0000** | **0.0001** |
| AAPL 수익률, Test MAE (Naive 3.120) | LSTM | 3.132 ± 0.006 | 3.141 ± 0.010 | 3.141 ± 0.010 |
| | LSTM+Attention | 3.135 ± 0.008 | 3.136 ± 0.004 | 3.141 ± 0.011 |

- **Adding Problem**(수열에서 표시된 두 값의 합 맞히기)은 먼 과거의 한 지점을 기억해야 풀린다. RNN은 길이 60에서, LSTM은 길이 120에서 "평균만 맞히는" 수준(0.158)으로 무너졌다. Attention은 120걸음 전의 값도 직접 가져와 세 길이 모두 거의 완벽했다. 그림 (나)에서 가중치가 표시된 두 위치에 0.5씩 몰려 있다.
- **LSTM이 RNN보다 긴 수열에 강한 이유**도 여기서 보인다. RNN은 60걸음에서 이미 실패했지만 LSTM은 60걸음까지 버텼다. 기억 칸(cell state)이 덧셈으로 이어져 기울기가 덜 사라지기 때문이다([RNN, LSTM, GRU](05_time_series.md#rnn-lstm-gru)).
- **AAPL**에서는 창을 늘려도, Attention을 붙여도 Naive를 넘지 못했다. 평균 Attention 가중치는 모든 날에 거의 균등했다(그림 (라)에서 점선 1/창 길이 근처). 가져올 정보가 없으면 Attention도 고를 것이 없다.

### Attention: 먼 곳을 직접 보는 장치

**이 방법은 어디서 왔나** (원 논문에서: Bahdanau 외 2015). 위 점수 eᵢ = vᵀ tanh(W hᵢ)의 원형이다.

**논문**: D. Bahdanau, K. Cho, Y. Bengio 2015, *Neural Machine Translation by Jointly Learning to Align and Translate* (ICLR, arXiv 1409.0473).

**문제**: 번역할 문장 전체를 고정된 길이의 벡터 하나에 눌러 담으면, 문장이 길수록 정보가 빠진다.

**아이디어**: 번역할 단어마다 원문 단어 각각에 점수 e = vᵀ tanh(W s + U h)를 매기고, softmax로 가중치를 만들어 원문의 은닉 상태를 가중 평균한다. 이 과제의 `AdditiveAttention`이 이 식에서 질의 s(번역 중인 쪽의 상태)를 뺀 형태 vᵀ tanh(W h)다.

| 영어→프랑스어 BLEU (Table 1) | 전체 문장 | 모르는 단어 없는 문장 |
|---|---|---|
| RNNencdec-50 (Attention 없음) | 17.82 | 26.71 |
| RNNsearch-50 (Attention) | **26.75** | **34.16** |

BLEU는 기계 번역이 사람 번역과 얼마나 겹치는지 0\~100으로 잰 점수다. 논문 그림 2에서 Attention 없는 모델은 문장이 길수록 점수가 급격히 떨어졌지만, RNNsearch-50은 50단어 이상 문장에서도 떨어지지 않았다.

**원문에서**

> "Cho et al. (2014b) showed that indeed the performance of a basic encoder–decoder deteriorates rapidly as the length of an input sentence increases." (Section 1)
>
> "we conjecture that the use of a fixed-length vector is a bottleneck in improving the performance of this basic encoder–decoder architecture, and propose to extend this by allowing a model to automatically (soft-)search for parts of a source sentence that are relevant to predicting a target word" (Abstract)

문장이 길수록 성능이 **급격히** 떨어지는 원인을 고정 길이 벡터 하나에 다 눌러 담는 데서 찾았다. 그래서 단어를 낼 때마다 원문에서 필요한 부분을 **부드럽게(soft) 찾아보게** 했다. 점수 함수는 부록 A.1.2의 a(s_{i−1}, h_j) = v_aᵀ tanh(W_a s_{i−1} + U_a h_j)이고, 위의 e = vᵀ tanh(W s + U h)가 이 식이다.

**이 과제와 연결**: Adding Problem 길이 120에서 LSTM은 실패하고(Test MSE 0.158) LSTM+Attention은 풀었다(0.0001). "길수록 무너진다 → Attention이 막는다"는 논문의 발견이 작은 문제에서도 그대로 보였다. 반대로 AAPL 수익률에서는 효과가 없었다. 가져올 정보가 없으면 Attention도 고를 것이 없다.

---

[← 이전: 편향/분산 진단과 규제](06_diagnosis_regularization.md) · [README](../README.md) · [다음: 활성화 함수, 실제 프레임워크와 비교 →](08_frameworks_activations.md)
