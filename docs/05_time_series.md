# 시계열 예측과 RNN 계열 (트랙 B)

주가 예측에서 베이스라인이 왜 강한지, RNN·LSTM·GRU가 창 하나를 어떻게 계산하는지, 데이터 누수가 어디서 생기는지 알 수 있다.

[← 이전: 오차 분석과 개선 (트랙 A)](04_error_analysis.md) · [README](../README.md) · [다음: 편향/분산 진단과 규제 →](06_diagnosis_regularization.md)

## 목차

- [시계열과 베이스라인](#시계열과-베이스라인)
  - [베이스라인 4종](#베이스라인-4종)
  - [왜 Naive가 강한가 (랜덤 워크)](#왜-naive가-강한가-랜덤-워크)
  - [가격 대신 수익률을 예측하는 이유](#가격-대신-수익률을-예측하는-이유)
- [데이터 누수](#데이터-누수)
- [RNN, LSTM, GRU](#rnn-lstm-gru)
  - [CNN과 RNN의 차이](#cnn과-rnn의-차이)
  - [RNN](#rnn)
  - [RNN: 한 걸음씩 펼쳐 보기](#rnn-한-걸음씩-펼쳐-보기)
  - [LSTM](#lstm)
  - [GRU](#gru)
- [이 과제의 모델](#이-과제의-모델)
- [층별 역할: 시계열 모델이 창 하나를 처리하는 순서](#층별-역할-시계열-모델이-창-하나를-처리하는-순서)
  - [RNN과 BPTT: 순환 신경망의 원형과 학습법](#rnn과-bptt-순환-신경망의-원형과-학습법)
  - [기울기 소실·폭발과 기울기 클리핑](#기울기-소실폭발과-기울기-클리핑)
  - [LSTM과 Adding Problem](#lstm과-adding-problem)
  - [GRU: 문을 2개로 줄인 LSTM](#gru-문을-2개로-줄인-lstm)
- [베이스라인과 딥러닝 비교](#베이스라인과-딥러닝-비교)
  - [주가 예측에서 Naive(랜덤 워크)를 이기기 어려운 이유](#주가-예측에서-naive랜덤-워크를-이기기-어려운-이유)
  - [계보: 이동평균·ARIMA → GARCH → RNN/LSTM → Transformer → 다시 단순 모델](#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델)

## 시계열과 베이스라인

시계열은 시간 순서가 있는 데이터다. 순서를 섞으면 뜻이 사라진다.

### 베이스라인 4종

종가 y = (10, 12, 11, 13, 14)일 때 다음 날(6일째)을 예측해 보자.

| 방법 | 공식 | 계산 | 예측 |
|---|---|---|---|
| Naive | ŷ(t) = y(t−1) | 어제 값 | 14 |
| SMA(3) | 최근 3일 평균 | (11 + 13 + 14) ÷ 3 | 12.67 |
| EMA(α=0.5) | ŷ(t) = α·y(t−1) + (1−α)·ŷ(t−1) | ŷ₂=10, ŷ₃=11, ŷ₄=11, ŷ₅=12, ŷ₆=0.5·14+0.5·12 | 13 |
| 선형 회귀(시간) | ŷ(t) = a·t + b | 5개 점에 직선을 맞추면 a=0.9, b=9.3 → 0.9·6 + 9.3 | 14.7 |

- 주가처럼 올라가는 추세에서는 평균(SMA)이 항상 뒤처진다. 창이 길수록(SMA 20) 더 뒤처진다.
- EMA의 α가 1에 가까울수록 Naive와 같아진다.
- 시간 선형 회귀는 Train 기간의 직선을 미래로 그대로 연장하므로, 추세가 바뀌면 크게 빗나간다.

### 왜 Naive가 강한가 (랜덤 워크)

주가가 "어제 값 + 예측할 수 없는 잡음"에 가깝다면(랜덤 워크), 내일을 가장 잘 맞히는 값은 오늘 값이다. 잡음은 평균이 0이라 어떤 모델도 미리 알 수 없다. 그래서 주가 예측 논문에서도 Naive를 이기기가 어렵다. 딥러닝이 Naive와 비슷하게 나왔다면 그것은 실패가 아니라 **데이터에 예측할 신호가 거의 없다**는 정보다.

### 가격 대신 수익률을 예측하는 이유

| 입력 | 문제 |
|---|---|
| 가격 수준 (예: $230) | Train에 없던 가격($350)이 Test에 나오면 모델이 본 적 없는 영역이라 예측이 눌린다(외삽 문제) |
| 수익률 (예: +0.5%) | 가격이 $100이든 $350이든 비슷한 범위(대부분 ±3%)에 있어 Train과 Test의 분포가 비슷하다 |

수익률 r을 예측하면 가격은 어제 종가 × e^r로 되돌린다. 예: 어제 $300, r̂ = 0.01 → 300 × e^0.01 ≈ $303.02.

**로그 수익률**: ln(오늘 ÷ 어제). 오늘 101, 어제 100이면 ln 1.01 ≈ 0.00995 ≈ 1%.

## 데이터 누수

**누수**: 예측 시점에 알 수 없는 정보(미래, Test의 통계)가 학습이나 입력에 섞이는 것. 점수가 실제보다 좋아 보인다.

| 구간 | 누수 예 | 막는 법 | 코드(`src/track_b/ts_data.py`) |
|---|---|---|---|
| 분할 | 날짜를 섞어서 나눔 | 시간순 7:1:2, shuffle 금지 | `chronological_split` |
| 스케일링 | 전체 기간 최댓값으로 MinMax | Train 행으로만 fit, 나머지는 transform만 | `TrainOnlyScaler.fit`, `TrainOnlyMinMax.fit` |
| 윈도우 | t일을 맞히는 입력에 t일 값 포함 | 입력은 t−window \~ t−1 | `make_windows` |
| 피쳐 생성 | 가운데 정렬 이동평균(미래 2일 사용) | 과거만 쓰는 연산(`shift(1)`, 오른쪽 끝 `rolling`) | `make_features` |

**Look-ahead Bias**: 미래 값을 미리 본 효과로 생기는 착시. 예: t일 종가를 맞히는데 입력에 t일 종가가 있으면 그냥 베끼면 된다.

**숫자 예시 (스케일링 누수)**: Train 최저가 $54, 최고가 $234, 전체 최고가 $359. Train으로만 fit하면 $234는 1.0이 된다. 전체로 fit하면 $234가 (234 − 54) ÷ (359 − 54) ≈ 0.59로 바뀐다. 모델은 "가격이 1.0까지, 즉 $359까지 갈 수 있다"는 미래 정보를 Train에서 이미 받는다.

자세한 근거와 자동 검사 결과는 [reports/leakage.md](../reports/leakage.md)에 있다.

## RNN, LSTM, GRU

### CNN과 RNN의 차이

| | CNN | RNN 계열 |
|---|---|---|
| 잘 다루는 데이터 | 이미지(가로·세로 격자) | 시계열, 문장(순서가 있는 줄) |
| 핵심 아이디어 | 같은 필터를 위치마다 재사용 → 어디에 있든 같은 무늬를 찾음 | 같은 셀을 시점마다 재사용 → 앞 내용을 은닉 상태 h에 담아 다음으로 전달 |
| 이 과제 | 트랙 A (품종 분류) | 트랙 B (주가 예측) |

### RNN

h(t) = tanh(W·x(t) + U·h(t−1) + b). 어제까지의 요약 h(t−1)과 오늘 입력 x(t)를 섞어 새 요약을 만든다.

**긴 수열에 약한 이유 (기울기 소실)**: 오차를 거꾸로 전달할 때 시점마다 비슷한 수를 곱한다. 0.9를 60번 곱하면 0.9⁶⁰ ≈ 0.0018. 60일 전 정보가 Loss에 주는 영향이 거의 0이 되어 먼 과거를 배우지 못한다.

### RNN: 한 걸음씩 펼쳐 보기

같은 셀을 시점마다 다시 쓰므로, 시간 방향으로 펼치면 "같은 가중치를 공유하는 층을 T개 쌓은 것"과 같다. 모델 전체의 층 순서와 파라미터 수는 아래 [층별 역할](#층별-역할-시계열-모델이-창-하나를-처리하는-순서)에 있다.

**숫자 예시** (입력 1개, 은닉 1개, W = 0.5, U = 0.8, b = 0). 첫날만 1이고 나머지는 0인 입력 x = (1, 0, 0)을 넣는다. h(0) = 0에서 시작한다.

| 시점 | 계산 | h |
|---|---|---|
| 1 | tanh(0.5 × 1 + 0.8 × 0) = tanh(0.5) | **0.4621** |
| 2 | tanh(0.5 × 0 + 0.8 × 0.4621) = tanh(0.3697) | **0.3537** |
| 3 | tanh(0.8 × 0.3537) = tanh(0.2829) | **0.2757** |

첫날의 정보가 날마다 0.8배 정도로 흐려진다. 같은 가중치로 PyTorch `nn.RNN`을 돌려도 같은 값이 나온다.

**거꾸로 펼쳐 학습하기 (BPTT, Backpropagation Through Time)**: 펼친 모양에 보통의 역전파를 쓴다. 3일째에서 1일째로 기울기를 보내려면 시점마다 ∂h(t)/∂h(t−1) = U × (1 − h(t)²)를 곱한다.
- 위 예시: 2일째 0.8 × (1 − 0.3537²) = 0.6999, 3일째 0.8 × (1 − 0.2757²) = 0.7392. 곱하면 ∂h(3)/∂h(1) = **0.5174**. 두 걸음 만에 절반이 됐다.
- 이 곱이 30번, 60번 이어지면 0.9³⁰ ≈ 0.042, 0.9⁶⁰ ≈ 0.0018처럼 사라진다(기울기 소실). 반대로 1보다 크면 폭발한다. 이 저장소가 기울기 길이를 1로 자르는(`clip_grad_norm_`) 이유다.
- **기울기 클리핑 (숫자로)**: 곱하는 수가 1.1이면 60번 뒤 1.1⁶⁰ ≈ 304배가 되어 한 걸음에 가중치가 크게 튄다. 그래서 모든 파라미터의 기울기를 한 벡터로 보고 길이가 1을 넘으면 1로 줄인다. 기울기 (3, 4)는 길이 √(3² + 4²) = 5라 5로 나눠 **(0.6, 0.8)** 이 되고, (0.3, 0.4)는 길이 0.5라 그대로 둔다. 방향은 그대로이고 크기만 줄어든다(PyTorch `clip_grad_norm_`으로 확인). 클리핑은 폭발만 막고 소실은 막지 못한다. 소실의 대책이 아래 LSTM의 기억 칸이다. 원 논문(Pascanu 외 2013) 발췌는 [원 논문 발췌](#기울기-소실폭발과-기울기-클리핑)에 있다.

### LSTM

LSTM은 "기억 칸(cell state) c"를 따로 두고 문 3개로 관리한다.

- 망각 문 f: 기존 기억을 얼마나 남길지 (0\~1)
- 입력 문 i: 새 정보를 얼마나 쓸지
- 출력 문 o: 기억 중 얼마를 내보낼지

c(t) = f ⊙ c(t−1) + i ⊙ (새 후보). 기억이 **곱셈이 아니라 덧셈**으로 이어지므로, f가 1에 가까우면 기울기가 거의 줄지 않고 먼 과거까지 전달된다. 이것이 LSTM이 긴 수열에 유리한 이유다. 보너스 2의 Adding Problem 실험이 이 차이를 숫자로 보여 준다.

**전체 식** (PyTorch `nn.LSTM`이 계산하는 순서). σ는 0\~1로 누르는 시그모이드, ⊙는 같은 자리끼리 곱하기다.

```
i = σ(W_i x(t) + U_i h(t−1) + b_i)     입력 문
f = σ(W_f x(t) + U_f h(t−1) + b_f)     망각 문
g = tanh(W_g x(t) + U_g h(t−1) + b_g)  새 기억 후보 (−1~1)
o = σ(W_o x(t) + U_o h(t−1) + b_o)     출력 문
c(t) = f ⊙ c(t−1) + i ⊙ g              기억 칸: 남길 만큼 남기고 새것을 더한다
h(t) = o ⊙ tanh(c(t))                  내보낼 만큼만 꺼낸다
```

**숫자 예시** (입력 1개, 은닉 1개). x = 1, 어제 h = 0, 어제 기억 c = 0.5. 입력 가중치 W_i = 1, W_f = 2, W_g = 1, W_o = 0.5, 나머지는 0.

| 값 | 계산 | 결과 |
|---|---|---|
| 입력 문 i | σ(1) | 0.7311 |
| 망각 문 f | σ(2) | 0.8808 |
| 후보 g | tanh(1) | 0.7616 |
| 출력 문 o | σ(0.5) | 0.6225 |
| 기억 c | 0.8808 × 0.5 + 0.7311 × 0.7616 | **0.9972** |
| 출력 h | 0.6225 × tanh(0.9972) | **0.4733** |

어제 기억 0.5의 88%를 남기고 새 정보 0.557을 더했다. PyTorch `nn.LSTM`에 같은 가중치를 넣어도 c = 0.9972, h = 0.4733이다.

**기울기가 오래 남는 이유**: ∂c(t)/∂c(t−1) = f다(위 예시에서 0.8808). 행렬 곱과 tanh를 거치지 않고 f만 곱해진다. 모델이 f를 0.99 근처로 배우면 30일 뒤에도 0.99³⁰ ≈ 0.74, 60일 뒤에도 0.99⁶⁰ ≈ 0.55가 남는다. 일반 RNN의 0.042, 0.0018과 비교된다.

### GRU

LSTM을 단순하게 만든 것. 문이 2개(갱신 문, 리셋 문)이고 기억 칸과 은닉 상태를 합쳤다. 파라미터가 약 25% 적어 데이터가 적을 때 비슷하거나 조금 나은 경우가 많다.

**전체 식** (PyTorch `nn.GRU`가 계산하는 방향)

```
r = σ(W_r x(t) + U_r h(t−1) + b_r)            리셋 문: 어제 상태를 후보 계산에 얼마나 쓸지
z = σ(W_z x(t) + U_z h(t−1) + b_z)            갱신 문: 어제 상태를 얼마나 그대로 넘길지
n = tanh(W_n x(t) + b_n + r ⊙ (U_n h(t−1) + b_hn))  새 후보
h(t) = (1 − z) ⊙ n + z ⊙ h(t−1)
```

z가 1에 가까우면 어제 상태가 그대로 넘어간다(LSTM의 f ≈ 1과 같은 덧셈 통로). 논문마다 z와 1 − z의 자리가 반대인 경우가 있는데 같은 모델이다([GRU 원 논문 발췌](#gru-문을-2개로-줄인-lstm)).

**숫자 예시** (입력 1개, 은닉 1개). x = 1, 어제 h = 0.6. W_r = 1, W_z = −1, W_n = 1, U_n = 1, 나머지는 0.

| 값 | 계산 | 결과 |
|---|---|---|
| 리셋 문 r | σ(1) | 0.7311 |
| 갱신 문 z | σ(−1) | 0.2689 |
| 후보 n | tanh(1 + 0.7311 × 0.6) | 0.8934 |
| 새 h | (1 − 0.2689) × 0.8934 + 0.2689 × 0.6 | **0.8145** |

어제 상태 0.6은 27%만 그대로 넘기고, 73%는 새 후보로 바꿨다. PyTorch `nn.GRU`도 0.8145다.

**파라미터 수** (입력 5, hidden 32): 묶음 하나 = 입력 행렬 32 × 5 + 은닉 행렬 32 × 32 + 편향 32 × 2 = 1,248개. RNN 1묶음 1,248개, GRU 3묶음 3,744개, LSTM 4묶음 4,992개.

**이 저장소에서**: `ts_models.RNNRegressor(cell="RNN"|"LSTM"|"GRU")`.

## 이 과제의 모델

> 자세한 내용: [reports/baseline_comparison.md](../reports/baseline_comparison.md)

**모델 구조**: 최근 30일 × 특성 5개(로그 수익률, 거래량 변화, 하루 변동폭, SMA5·SMA20과의 거리) 창을 LSTM 셀 하나(hidden 32)에 하루씩 넣고, 마지막 은닉 상태를 Dropout 0.2 → FC(32→1)에 통과시켜 내일 로그 수익률을 낸다. 가격은 어제 종가 × e^(예측 수익률)로 되돌린다. 아래 표는 v0\~v4의 설정과 학습 파라미터 수다.

![트랙 B 모델 구조: 시간 방향으로 펼친 LSTM](../figures/arch_track_b_lstm.png)

## 층별 역할: 시계열 모델이 창 하나를 처리하는 순서

v2 LSTM-수익률(창 30일, 특성 5개, hidden 32) 기준이다. B는 배치 크기이고, 파라미터 수는 `src/track_b/ts_models.py`의 `RNNRegressor`를 직접 만들어 셌다. 셀 안의 계산(RNN·LSTM·GRU의 식과 숫자 예시)은 위 [RNN: 한 걸음씩 펼쳐 보기](#rnn-한-걸음씩-펼쳐-보기)부터, Attention은 [Attention의 원리](07_tuning_attention.md#attention의-원리)에 있다.

| 단계 | 하는 일 | 출력 모양 | 파라미터 |
|---|---|---|---|
| 입력 창 | 최근 30일 × 특성 5개(Train 기준으로 표준화) | B × 30 × 5 | - |
| LSTM (5 → 32, 1층) | **같은 셀 하나**를 1일째부터 30일째까지 30번 적용한다. 매일 오늘 입력과 어제의 은닉 상태 h, 기억 칸 c를 받아 새 h, c를 낸다 | 모든 날의 h: B × 30 × 32 | 4,992 = 4 × (32 × 5 + 32 × 32 + 32 + 32) |
| 마지막 날 h(T) 꺼내기 | 30일을 다 읽은 뒤의 요약 하나만 쓴다 | B × 32 | - |
| Dropout 0.2 | 학습 때만 32개 중 무작위 20%를 0으로 | B × 32 | - |
| Output (FC 32 → 1) | 32개의 가중합 + 편향 = 내일 로그 수익률(표준화 단위) | B | 33 |
| 합계 | | | **5,025** |

- **LSTM 파라미터가 "4 ×"인 이유**: 문 3개(입력 i, 망각 f, 출력 o)와 새 기억 후보 g가 각자 입력용 행렬(32 × 5), 은닉 상태용 행렬(32 × 32), 편향 2개(PyTorch는 입력 쪽과 은닉 쪽 편향을 따로 둔다)를 가진다. GRU는 같은 묶음이 3개(리셋 r, 갱신 z, 후보 n)라 3,744개, 일반 RNN은 1개라 1,248개다.
- **30일 동안 파라미터가 늘지 않는다.** 같은 셀을 날마다 재사용하므로 창을 60일, 120일로 늘려도 4,992개 그대로다. CNN이 같은 필터를 위치마다 재사용하는 것과 같은 생각을 시간 방향으로 한 것이다.
- **v3·v4(hidden 128, 2층)**: 1층의 h(B × 30 × 128)가 2층 LSTM의 입력이 된다. LSTM 201,216개 + Output 129개 = 201,345개다.
- **보너스 2의 LSTM + Attention** (v2와 같은 설정, 창 T = 20·60·120일): T일의 h(B × T × 32)를 모두 쓴다. Attention이 날마다 점수를 매겨(W: 32 × 32 + 편향 = 1,056개, v: 32개) 가중 평균 context(B × 32)를 만들고, 이것을 h(T)와 이어 붙여(B × 64) Output(FC 64 → 1, 65개)에 넣는다. 합계 6,145개이고 T와 상관없다. Adding Problem(입력 특성 2개)에서는 5,761개다.

### RNN과 BPTT: 순환 신경망의 원형과 학습법

**이 방법은 어디서 왔나** (원 논문에서: Elman 1990, Werbos 1990). 위 표의 "같은 셀 하나를 30번 적용한다"는 생각의 원형과, 그렇게 펼친 신경망을 학습하는 방법(BPTT)이다.

**논문**: J. L. Elman 1990, *Finding Structure in Time* (Cognitive Science 14, 179–211). P. J. Werbos 1990, *Backpropagation Through Time: What It Does and How to Do It* (Proceedings of the IEEE 78(10), 1550–1560).

- **Elman 1990**: 은닉층의 출력을 따로 둔 칸(context units)에 복사해 두었다가, 다음 시점에 입력과 함께 은닉층에 다시 넣는 신경망을 제안했다. 흔히 Elman 신경망(단순 순환 신경망)이라 부르는 구조다. PyTorch `nn.RNN`(문서에 "Elman RNN"이라 적혀 있다)과 이 저장소 `cell="RNN"`의 h(t) = tanh(W·x(t) + U·h(t−1) + b)가 이 형태다. Elman은 이 생각을 Jordan(1986)이 먼저 냈다고 밝혔다(Jordan은 은닉층이 아니라 출력을 되먹였다).
- **Werbos 1990**: 시간 방향으로 펼친 신경망에 역전파를 쓰는 방법(BPTT)을 식과 의사 코드로 정리했다. 마지막 시점 T의 기울기부터 구해 시점 1까지 거꾸로 내려간다. PyTorch에서는 펼친 계산 전체에 `loss.backward()`를 부르면 자동으로 이 계산이 된다.

**원문에서**

> "hidden unit patterns are fed back to themselves; the internal representations which develop thus reflect task demands in the context of prior internal states." (Elman 1990, Abstract, p. 179)
>
> "Both the input units and context units activate the hidden units; the hidden units then feed forward to activate the output units. The hidden units also feed back to activate the context units." (Elman 1990, p. 182)

은닉층의 값이 자기 자신에게 되돌아간다. 그래서 은닉층에 생기는 표현은 지금 입력뿐 아니라 **이전의 내부 상태**를 함께 담는다. 지금 입력과 context(어제의 은닉 값)가 함께 은닉층을 움직이고, 은닉층 값은 다시 context로 복사된다.

> "we can only use this equation by proceeding backwards in time" (Werbos 1990, Section III-C, p. 1555)

시점 t의 기울기는 t+1, t+2의 기울기를 알아야 구할 수 있으므로, 이 식은 **시간을 거꾸로** 가면서만 쓸 수 있다.

**이 과제와 연결**: 위 [RNN: 한 걸음씩 펼쳐 보기](#rnn-한-걸음씩-펼쳐-보기)에 W = 0.5, U = 0.8인 RNN을 3일 펼친 숫자 예시와, BPTT로 3일째에서 1일째로 보낸 기울기가 0.5174로 줄어드는 계산이 있다. Elman 신경망 그대로인 `cell="RNN"`은 보너스 2의 Adding Problem에서 길이 20은 풀었지만(Test MSE 0.0122) 길이 60에서 0.1550으로, 못 배운 수준(0.167)에 가까워졌다. 이 실패의 원인이 다음 절의 기울기 소실이다.

### 기울기 소실·폭발과 기울기 클리핑

**이 방법은 어디서 왔나** (원 논문에서: Bengio 외 1994, Pascanu 외 2013). 트랙 B의 모든 실험이 쓴 기울기 클리핑(1.0)과, 일반 RNN 대신 LSTM/GRU를 쓴 이유의 근거다.

**논문**: Y. Bengio, P. Simard, P. Frasconi 1994, *Learning Long-Term Dependencies with Gradient Descent is Difficult* (IEEE Transactions on Neural Networks 5(2), 157–166). R. Pascanu, T. Mikolov, Y. Bengio 2013, *On the difficulty of training recurrent neural networks* (ICML, arXiv 1211.5063).

- **Bengio 외 1994는 원문 확인 못 함.** 구한 사본이 글자를 뽑을 수 없는 스캔본이었다. 이 논문이 기울기 소실·폭발 문제를 자세히 다룬 원전이라는 점은 아래 Pascanu 외 2013의 첫 문장으로 확인했다.
- **Pascanu 외 2013**이 정리한 두 문제:
  - 폭발: 먼 과거에서 오는 성분이 지수적으로 커져 기울기의 길이가 갑자기 커진다.
  - 소실: 반대로 먼 과거 성분이 지수적으로 0이 되어, 멀리 떨어진 사건 사이의 관계를 배울 수 없다.
- 순환 가중치 행렬의 가장 큰 고윳값(절댓값) λ1이 1/γ보다 작으면 소실이 일어나기에 충분하다고 증명했다. γ는 활성화 함수 미분의 상한이고 tanh는 1이다.
- 폭발에 대한 해법으로 **기울기 길이(norm) 클리핑**을 제안했다. 기울기 전체의 길이가 문턱을 넘으면 방향은 그대로 두고 길이만 문턱으로 줄인다(Algorithm 1). PyTorch `clip_grad_norm_`이 이 방식이다. 소실에는 클리핑이 소용없고, 이 저장소는 그 대책으로 LSTM/GRU를 썼다.

**원문에서**

> "There are two widely known issues with properly training Recurrent Neural Networks, the vanishing and the exploding gradient problems detailed in Bengio et al. (1994)." (Pascanu 외 2013, Abstract)
>
> "The vanishing gradients problem refers to the opposite behaviour, when long term components go exponentially fast to norm 0, making it impossible for the model to learn correlation between temporally distant events." (Pascanu 외 2013, Section 2)

RNN 학습의 두 문제는 기울기 소실과 폭발이고, 둘 다 Bengio 외(1994)가 자세히 다뤘다. 소실은 먼 과거 성분이 지수적으로 빠르게 0이 되어 **시간상 멀리 떨어진 사건의 관계를 배울 수 없게** 되는 것이다.

> "one simple mechanism to deal with a sudden increase in the norm of the gradients is to rescale them whenever they go over a threshold" (Pascanu 외 2013, Section 3.2)

기울기 길이가 갑자기 커지는 것을 막는 간단한 방법은 문턱을 넘을 때마다 크기를 다시 맞추는 것이다.

**이 과제와 연결 (숫자로)**: `train_model`은 매 걸음 `clip_grad_norm_(..., 1.0)`으로 기울기 길이를 1로 제한한다. 기울기 (3, 4)를 줄이는 계산과 소실 조건은 모두 위 [1개짜리 RNN 예시](#rnn-한-걸음씩-펼쳐-보기)에서 볼 수 있다. U = 0.8은 고윳값 0.8 < 1/γ = 1이라 소실 조건에 해당하고, 실제로 두 걸음 만에 기울기가 0.5174배가 되었다. 이 저장소는 클리핑이 실제로 몇 번 작동했는지는 기록하지 않았다.

### LSTM과 Adding Problem

**이 방법은 어디서 왔나** (원 논문에서: Hochreiter & Schmidhuber 1997). 위 [층별 역할](#층별-역할-시계열-모델이-창-하나를-처리하는-순서) 표의 LSTM 셀과, 보너스 2에서 쓴 Adding Problem의 원전이다.

**논문**: S. Hochreiter, J. Schmidhuber 1997, *Long Short-Term Memory* (Neural Computation 9(8)).

**아이디어(constant error carousel)**: 자기 자신에게 가중치 1.0으로 이어진 칸은 값이 그대로 유지되어, 오차도 줄지 않고 먼 과거까지 흘러간다. 논문은 이 칸을 "constant error carousel"(일정한 오차가 도는 회전목마)이라 불렀다. 이 칸에 입력 문과 출력 문을 달아 "언제 쓰고 언제 읽을지"를 배우게 한 것이 LSTM이다.
- **1997년 LSTM에는 망각 문이 없었다.** 망각 문은 F. A. Gers, J. Schmidhuber, F. Cummins의 기술 보고서 *Learning to Forget: Continual Prediction with LSTM*(IDSIA-01-99, 1999)이 추가했다. PyTorch `nn.LSTM`과 이 과제가 쓴 LSTM은 망각 문이 있는 형태다.

**Adding Problem (논문 실험 4)**: 쌍(값, 표시)의 수열에서 값은 −1\~1의 실수이고, 두 쌍에만 표시가 있다. 첫 표시는 앞 10쌍 안, 둘째는 앞 T/2−1쌍 안에 있다. 정답은 0.5 + (X1 + X2)/4이고, 마지막 출력의 오차가 0.04보다 작으면 맞힌 것으로 본다. 수열 길이는 T \~ T + T/10이다(Table 7, 가중치 93개, 10번 평균).

| 최소 길이 T | 최소 시간 차 | 학습에 쓴 수열 수 | 2,560개 Test 수열 중 틀린 수 |
|---|---|---|---|
| 100 | 50 | 74,000 | 1 |
| 500 | 250 | 209,000 | 0 |
| 1000 | 500 | 853,000 | 1 |

논문은 이 문제를 "다른 순환 신경망 알고리즘이 푼 적이 없는 종류"라고 적었다(다른 방법의 결과표는 없다).

**원문에서**

> "LSTM can learn to bridge minimal time lags in excess of 1000 discrete-time steps by enforcing constant error flow through constant error carousels within special units. Multiplicative gate units learn to open and close access to the constant error flow." (Abstract)

LSTM은 오차가 줄지 않고 흐르는 칸(constant error carousel)으로 **1000걸음 넘게 떨어진** 정보도 잇는다. 곱셈으로 작동하는 문(gate)이 이 흐름에 들어가고 나오는 것을 열고 닫는 법을 배운다.

> "The difficult task in this section is of a type that has never been solved by other recurrent net algorithms." (Section 5.4)
>
> "At the end of each sequence, the task is to output the sum of the first components of those pairs that are marked by second components equal to 1.0." (Section 5.4.1)
>
> "the target is 0.5 + (X1 + X2)/4.0 (the sum X1 + X2 scaled to the interval [0, 1])." (Section 5.4.1)

수열 끝에서 **표시된 두 값의 합**을 내는 문제이고, 정답은 그 합을 0\~1로 줄인 값이다. 위 문단의 실험 설정은 이 절의 내용이다.

**이 과제와 연결**: 보너스 2의 Adding Problem은 이것을 단순하게 바꾼 것이다(값 0\~1, 정답 = 두 값의 합, 표시는 앞쪽 절반과 뒤쪽 절반에 하나씩, MSE로 평가). 학습 수열 3,000개 × 최대 40 epoch로, 일반 RNN은 길이 60에서, LSTM은 길이 120에서 실패했다. 논문의 LSTM은 길이 1000도 풀었지만 수열 85만 개를 썼다. 이 과제의 LSTM이 120에서 실패한 것은 LSTM의 한계라기보다 학습량(최대 12만 번)과 설정 차이일 가능성이 크고, 같은 학습량에서 Attention은 세 길이를 모두 풀었다.

### GRU: 문을 2개로 줄인 LSTM

**이 방법은 어디서 왔나** (원 논문에서: Cho 외 2014, Chung 외 2014). v2 GRU-수익률이 쓴 셀이다. 위 [층별 역할](#층별-역할-시계열-모델이-창-하나를-처리하는-순서)에서 GRU의 파라미터를 3,744개(묶음 3개)로 센 것이 이 구조(문 2개 + 후보 1개)에서 나온다.

**논문**: K. Cho 외 2014, *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation* (arXiv 1406.1078). 비교: J. Chung, C. Gulcehre, K. Cho, Y. Bengio 2014, *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling* (arXiv 1412.3555).

- Cho 외 2014는 번역 모델을 만들며 LSTM에서 출발했지만 계산과 구현이 훨씬 간단한 새 은닉 단위를 제안했다. **리셋 문 r**과 **갱신 문 z** 두 개로, 기억 칸과 은닉 상태를 하나로 합쳤다. 이 논문에는 "GRU"라는 이름이 없고, Chung 외 2014가 GRU라고 불렀다.
- 식의 방향이 논문마다 다르다. Cho 외 2014와 PyTorch `nn.GRU`는 h(t) = z ⊙ h(t−1) + (1 − z) ⊙ h̃(t)로 **z가 1이면 어제를 유지**한다. Chung 외 2014는 h(t) = (1 − z) ⊙ h(t−1) + z ⊙ h̃(t)로 반대다. 이 저장소의 설명([리포트](../reports/baseline_comparison.md#gru-문-2개로-줄인-lstm))은 Chung 외 2014의 방향으로 적었다. 둘은 z를 1 − z로 바꿔 부른 것일 뿐 같은 모델이다.
- **Chung 외 2014의 결론**: 음악·음성 데이터에서 게이트가 있는 단위(LSTM, GRU)가 tanh 단위(일반 RNN)보다 분명히 좋았고, GRU는 LSTM과 "비슷했다". 둘 중 어느 것이 낫다는 결론은 내리지 못했다고 적었다.

**원문에서**

> "we also propose a new type of hidden unit (f in Eq. (1)) that has been motivated by the LSTM unit but is much simpler to compute and implement." (Cho 외 2014, Section 2.3)

> "In this formulation, when the reset gate is close to 0, the hidden state is forced to ignore the previous hidden state and reset with the current input only." (Cho 외 2014, Section 2.3)
>
> "On the other hand, the update gate controls how much information from the previous hidden state will carry over to the current hidden state. This acts similarly to the memory cell in the LSTM network and helps the RNN to remember longterm information." (Cho 외 2014, Section 2.3)

**리셋 문**이 0에 가까우면 어제의 은닉 상태를 무시하고 오늘 입력만으로 새로 시작한다. **갱신 문**은 어제 상태를 오늘로 얼마나 넘길지 정하며, LSTM의 기억 칸 역할을 한다. LSTM의 기억 칸과 문 4개 대신 문 2개로 같은 일을 한다.

> "Also, we found GRU to be comparable to LSTM." (Chung 외 2014, Abstract)
>
> "However, we could not make concrete conclusion on which of the two gating units was better." (Chung 외 2014, Section 6)

**이 과제와 연결**: AAPL에서 v2 LSTM(Test MAE 3.141)과 v2 GRU(3.132)는 거의 같았고, Adding Problem에서는 게이트가 없는 RNN만 길이 60에서 실패했다. Chung 외 2014의 결론과 같은 그림이다.

## 베이스라인과 딥러닝 비교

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

딥러닝 숫자는 시드 3개의 평균이다(표준편차와 v3은 [리포트](../reports/baseline_comparison.md#성능-비교표-test-348일)에 있다). 일반 RNN 대신 게이트가 있는 LSTM/GRU를 쓴 이유는 [리포트의 해당 절](../reports/baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나)에 있다. 30일 전 신호의 기울기가 일반 RNN에서는 0.9³⁰ ≈ 0.042배로 줄지만, LSTM 기억 칸에서는 망각 문 f = 0.99일 때 0.74배가 남는다. 모든 모델은 같은 Test 348일(2025-07-15 \~ 2026-11-30)에서 평가했다.

**해석**
- 딥러닝은 평균형 베이스라인(SMA, EMA)보다 15\~67% 좋지만, **Naive와는 사실상 같다**. Validation으로 고른 GRU는 Naive보다 0.38% 나쁘고, v4가 0.16% 좋은 것은 시드 간 흔들림(약 0.4%)보다 작다.
- 원인은 데이터에 있다. 일별 주가는 랜덤 워크에 가까워 "어제 값"이 가장 좋은 예측이다. 선형회귀(지연5)도 스스로 "어제 값 × 1.004"를 골랐다.
- 개선 단계: 더 오래 학습(v0 → v1, Test MAE 5.198 → 3.442), **입력을 가격에서 수익률로**(v1 → v2, 3.442 → 3.141, 8.7% 감소). 가격 모델은 Train에서 본 적 없는 높은 가격대(Train 최고 $234, Test 최고 $359)에서 예측이 눌렸다.

### 주가 예측에서 Naive(랜덤 워크)를 이기기 어려운 이유

**이 결과는 어디서 예상되었나** (원 논문에서: Fama 1970, Meese & Rogoff 1983, Makridakis 외 2018). 위 해석의 "일별 주가는 랜덤 워크에 가까워 어제 값이 가장 좋은 예측이다"를 뒷받침하는 연구들이다.

| 논문 | 무엇을 보였나 |
|---|---|
| E. F. Fama 1970, *Efficient Capital Markets: A Review of Theory and Empirical Work* (J. Finance 25(2)) | 과거 가격만 쓰는 검정(약형 효율성)에서 시장이 효율적이라는 가설에 반하는 "중요한 증거가 없다"고 정리했다. 과거 가격만으로는 미래 수익률을 거의 예측할 수 없다는 뜻이다. 다만 Fama도 이 가설이 문자 그대로 참이라고 보지는 않았다 |
| R. A. Meese, K. Rogoff 1983, *Empirical exchange rate models of the seventies: Do they fit out of sample?* (J. International Economics 14) | 달러/파운드, 달러/마르크, 달러/엔 등 환율에서 1\~12개월 예측 시 랜덤 워크가 "어떤 추정 모델만큼 잘 맞혔다". 경제 이론 모델은 실제 미래 값을 넣어 줘도 성능이 나빴다 |
| S. Makridakis, E. Spiliotis, V. Assimakopoulos 2018, *Statistical and Machine Learning forecasting methods: Concerns and ways forward* (PLoS ONE 13(3)) | M3 대회 월별 시계열 1,045개에서 머신러닝 방법이 통계 방법보다 모든 지표·기간에서 나빴다. 한 걸음 앞 sMAPE: ETS 7.19%, ARIMA 7.34%, Naive 2 8.59%, MLP 8.39%, RNN 9.48%, **LSTM 11.67%**. 논문은 LSTM이 RNN·MLP 같은 단순한 신경망보다 "학습 데이터에는 더 잘 맞지만 예측은 더 나빴다"고 적었다(Naive 2는 계절성을 고려한 랜덤 워크다) |

**원문에서**

> "We find that a random walk model performs as well as any estimated model at one to twelve month horizons for the dollar/pound, dollar/mark, dollar/yen and trade-weighted dollar exchange rates." (Meese & Rogoff 1983, Abstract, p. 3)
>
> "The structural models perform poorly despite the fact that we base their forecasts on actual realized values of future explanatory variables." (Meese & Rogoff 1983, Abstract, p. 3)

경제 이론 모델에 **실제 미래 값**을 넣어 줘도 랜덤 워크보다 낫지 않았다. 설명 변수를 알아도 환율은 예측되지 않았다는 뜻이다.

> "Another interesting example could be the case of LSTM that compared to simpler NNs like RNN and MLP, report better model fitting but worse forecasting accuracy." (Makridakis 외 2018, p. 19)

LSTM은 RNN·MLP 같은 단순한 신경망과 비교해 **학습 데이터에는 더 잘 맞지만 예측은 더 나빴다**.

> "A market in which prices always "fully reflect" available information is called "efficient."" (Fama 1970, Section I, p. 383)
>
> "Though we shall argue that the model stands up rather well to the data, it is obviously an extreme null hypothesis." (Fama 1970, Section III, p. 388)
>
> "we shall contend that there is no important evidence against the hypothesis in the weak and semi-strong form tests" (Fama 1970, Section III, p. 388)

가격이 늘 이용할 수 있는 정보를 "완전히 반영"하는 시장을 "효율적"이라 부른다. 이 모형은 자료와 꽤 잘 맞지만 그대로 참일 리 없는 **극단적인 귀무가설**이다. 그래도 과거 가격만 쓰는 검정(약형)과 공개 정보를 쓰는 검정(준강형)에서는 이 가설에 반하는 중요한 증거가 없다. Fama 1970은 글자를 뽑을 수 있는 JSTOR 사본(학술지 쪽 번호 383\~417)에서 확인했다.

**이 과제와 연결**: AAPL 일봉에서 LSTM/GRU(3.132\~3.141), 선형 회귀(3.139), ARIMA(3.116, [실제 프레임워크와 비교](08_frameworks_activations.md#실제-프레임워크와-비교))가 모두 Naive(3.120)와 거의 같았다. Train에서는 Naive보다 Loss가 7% 낮았지만 Validation·Test에서는 사라졌다. Makridakis 외 2018의 "학습에는 더 맞지만 예측은 나쁘다"는 LSTM 관찰과 같은 현상이다. 딥러닝이 Naive를 이기지 못한 것은 모델을 잘못 만든 탓이라기보다, 과거 가격만으로는 예측할 신호가 거의 없는 데이터의 성질 때문이라고 보는 것이 이 논문들과 맞다.

### 계보: 이동평균·ARIMA → GARCH → RNN/LSTM → Transformer → 다시 단순 모델

트랙 B의 베이스라인과 딥러닝이 시계열 예측 연구의 어디쯤인지 정리했다. 그림 아래쪽 (나)가 이 계보다(그림 읽는 법은 [트랙 A의 계보](02_cnn_resnet.md#계보-손으로-설계한-특징--cnn--깊은-cnn)에 있다).

![방법론 계보: 이미지 분류·전이 학습(위)과 시계열 예측(아래)](../figures/lineage.png)

**한 줄 요약 (트랙 B)**: 트랙 B의 베이스라인은 **1950\~70년대 방법**(이동평균, 지수 평활, 랜덤 워크)이고 딥러닝은 **1997\~2015년 방법**(LSTM, GRU, Attention)이다. 최근 연구(2023)는 "복잡한 Transformer보다 단순 선형이나 '마지막 값 그대로'가 나은 데이터가 있다"고 보고했고, 이 과제의 결과(Naive 3.120 ≈ GRU 3.132)도 그 쪽이다.

1. **이동평균과 지수 평활 (1950년대)**: 최근 값들의 평균으로 다음 값을 예측한다. 지수 평활은 가까운 날에 큰 가중치를 주는 평균이고, 이 과제의 EMA(α = 0.1, 0.3, 0.5)가 그것이다. Holt(1957), Brown(1959), Winters(1960)가 제안했다(fpp3 8장. 원 논문은 확인 못 함).
2. **ARIMA (Box & Jenkins 1970)**: "오늘 값은 어제 값들과 어제 오차들의 가중합"이라는 모형을 데이터에 맞춘다. 지수 평활과 함께 지금도 가장 널리 쓰이는 두 통계 방법이다. 이 과제는 직접 쓰지 않고 [실제 프레임워크와 비교](08_frameworks_activations.md#실제-프레임워크와-비교)에서 statsmodels `ARIMA(1,1,1)`로만 돌렸다(Test MAE 3.116).
3. **ARCH·GARCH (Engle 1982, Bollerslev 1986)**: 금융 시계열에서 방향(오를지 내릴지)은 거의 예측이 안 되지만, **흔들림의 크기(변동성)** 는 "크게 흔들린 날 다음에 또 크게 흔들린다"는 식으로 예측된다. 그래서 평균 대신 분산을 모형으로 만든 것이 ARCH이고, 과거 분산까지 넣어 일반화한 것이 GARCH다.
4. **순환 신경망 (Elman RNN 1990 → LSTM 1997 → GRU 2014)**: 정해진 식 대신 신경망이 시간 패턴을 배운다. 이 과제의 딥러닝 모델이 여기다([RNN](#rnn과-bptt-순환-신경망의-원형과-학습법), [LSTM](#lstm과-adding-problem), [GRU](#gru-문을-2개로-줄인-lstm)).
5. **Attention → Transformer → 긴 시계열용 Transformer (Bahdanau 2015 → Vaswani 2017 → Informer 2021)**: 먼 과거를 직접 보는 Attention(이 과제의 보너스 2)이 Transformer로 발전했고, Informer 같은 모델이 수백 걸음 앞을 예측하는 긴 시계열 문제에 Transformer를 맞췄다.
6. **다시 단순 모델 (Makridakis 외 2018, Zeng 외 2023 DLinear)**: M3 대회 데이터에서 통계 방법이 ML보다 나았다는 보고(Makridakis 외, [위 절](#주가-예측에서-naive랜덤-워크를-이기기-어려운-이유))에 이어, Zeng 외는 **선형 층 1개**가 Transformer 계열을 모든 벤치마크에서 이겼다고 보고했다. 일별 환율 데이터에서는 "마지막 값 그대로(Repeat)"가 모든 Transformer보다 나았다.

**원문에서 확인한 핵심 문장**

> "Exponential smoothing was proposed in the late 1950s (Brown, 1959; Holt, 1957; Winters, 1960)" (Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* 3판, 8장 첫 문단)
>
> "Exponential smoothing and ARIMA models are the two most widely used approaches to time series forecasting" (같은 책, 9장 첫 문단)

지수 평활은 1950년대 후반에 제안되었고, ARIMA와 함께 가장 널리 쓰이는 두 시계열 예측 방법이다. 같은 책 9.12절은 ARIMA를 널리 알린 고전으로 Box & Jenkins(1970)를 든다.

> "the ARCH (Autoregressive Conditional Heteroskedastic) process introduced in Engle (1982) allows the conditional variance to change over time as a function of past errors" (Bollerslev 1986, Section 1, p. 307)

ARCH는 분산(흔들림의 크기)이 과거 오차에 따라 시간마다 달라지게 한 모형이다. Bollerslev는 여기에 과거 분산까지 넣어 GARCH로 넓혔다. Engle 1982 원문은 확인하지 못했다.

> "there are several severe issues with Transformer that prevent it from being directly applicable to LSTF, including quadratic time complexity, high memory usage" (Zhou 외 2021, Informer, Abstract, p. 1)

Transformer를 긴 시계열 예측에 바로 쓰기 어려운 이유는 계산량이 길이의 제곱으로 늘고 메모리를 많이 쓰기 때문이다. Informer는 이를 줄이는 Attention을 제안했다.

> "LTSF-Linear surprisingly outperforms existing sophisticated Transformer-based LTSF models in all cases, and often by a large margin." (Zeng 외 2023, Abstract, p. 1)
>
> "the naive Repeat method ... surprisingly outperforms all Transformer-based methods on Exchange-Rate (around 45%)." (Zeng 외 2023, Section 5.2, p. 4. 가운데 생략)

선형 층 하나짜리 모델이 복잡한 Transformer 모델을 모든 경우에 이겼고, 일별 환율에서는 마지막 값을 그대로 쓰는 Repeat가 모든 Transformer보다 약 45% 나았다. 논문은 Transformer가 학습 데이터의 갑작스러운 잡음에 맞춰 추세를 잘못 예측했기 때문이라고 설명한다.

**숫자로 본 흐름: 일별 환율 8개 (Exchange-Rate), 96일 앞과 720일 앞 예측 오차** (Zeng 외 2023 Table 2, p. 5. 표준화한 값의 MSE·MAE라 단위가 없고, 낮을수록 좋음)

| 방법 | 연도 | 종류 | 96일 MSE | 96일 MAE | 720일 MSE | 720일 MAE |
|---|---|---|---|---|---|---|
| **Repeat** (마지막 값 그대로 = 이 과제의 Naive와 같은 생각) | - | 기준선 | **0.081** | **0.196** | 0.823 | 0.681 |
| DLinear | 2023 | 선형 1층 (이동평균으로 추세 분리) | **0.081** | 0.203 | **0.643** | **0.601** |
| FEDformer | 2022 | Transformer | 0.148 | 0.278 | 1.195 | 0.841 |
| Autoformer | 2021 | Transformer | 0.197 | 0.323 | 1.447 | 0.941 |
| Informer | 2021 | Transformer | 0.847 | 0.752 | 2.478 | 1.310 |

FEDformer·Autoformer·Informer 값은 Zeng 외가 FEDformer 논문에서 옮긴 것이고, Repeat·DLinear는 Zeng 외가 직접 잰 것이다(표 아래 주석). 이 표는 여러 변수를 함께 넣고 수십\~수백 걸음 앞을 맞히는 문제라, 하루 앞 종가를 달러로 재는 이 과제의 MAE와 숫자를 직접 비교할 수는 없다. 비교할 것은 **순서**다. 환율처럼 랜덤 워크에 가까운 데이터에서는 짧은 구간일수록 "마지막 값 그대로"를 넘기 어렵다.

**이 과제의 결과와의 연결**

- 이 과제의 Test MAE는 Naive 3.120, 지수 평활(α를 statsmodels로 추정하니 0.9814, 사실상 "어제 값") 3.120, ARIMA(1,1,1) 3.116(AR·MA 계수가 0.5746과 −0.5991로 거의 상쇄), v4 LSTM 3.116, GRU 3.132였다([실제 프레임워크와 비교](08_frameworks_activations.md#실제-프레임워크와-비교), [베이스라인 비교](#베이스라인과-딥러닝-비교)). **1950년대 방법부터 2014년 방법까지 모두 "어제 값 그대로"에 모였다.** Zeng 외의 환율 표에서 Repeat가 Transformer를 이긴 것과 같은 현상이고, 원인도 같다. 데이터에 예측할 방향 신호가 거의 없다.
- 그래서 이 과제의 결론("딥러닝이 Naive를 못 이긴 것은 모델 탓보다 데이터 탓")은 계보의 마지막 단계(2018 Makridakis, 2023 Zeng)와 맞는다. Transformer나 Informer로 바꿔도 하루 앞 수익률에서 Naive를 이긴다는 근거는 찾지 못했다.

**이 과제의 한계를 푸는 후속 방법** (대표 모델과 정직한 한계)

| 이 과제의 한계 (숫자) | 후속 방법 | 무엇이 바뀌나 | 정직한 한계 |
|---|---|---|---|
| 트랙 B: 방향(평균)은 Naive를 못 넘음 | **GARCH** | 방향 대신 변동성(흔들림의 크기)을 예측. 위험 관리에는 이쪽이 쓸모 있다 | 이 저장소에서는 실행하지 않았다. 수익률 예측(MAE) 자체를 좋게 하지는 않는다 |
| 트랙 B: 같은 | **DLinear, Informer** | 여러 변수·긴 구간 예측용 | 긴 구간 벤치마크 결과이고, 하루 앞 주가에서 Naive를 이긴다는 보고는 찾지 못했다 |

---

[← 이전: 오차 분석과 개선 (트랙 A)](04_error_analysis.md) · [README](../README.md) · [다음: 편향/분산 진단과 규제 →](06_diagnosis_regularization.md)
