# 활성화 함수, 실제 프레임워크와 비교

활성화 함수의 모양과 쓰임, 그리고 직접 만든 부분이 실제 라이브러리와 얼마나 같은지 알 수 있다.

[← 이전: 하이퍼파라미터 탐색과 Attention (보너스)](07_tuning_attention.md) · [README](../README.md) · [다음: 용어 사전과 관련 논문 →](09_papers_glossary.md)

## 목차

- [활성화 함수의 모양과 쓰임](#활성화-함수의-모양과-쓰임)
- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
  - [같은 입력으로 잰 결과](#같은-입력으로-잰-결과)
  - [기능과 계산식 비교](#기능과-계산식-비교)
  - [라이브러리를 그대로 쓴 부분 안에서 실제로 일어나는 일](#라이브러리를-그대로-쓴-부분-안에서-실제로-일어나는-일)

## 활성화 함수의 모양과 쓰임

> 코드: [src/experiments/draw_activations.py](../src/experiments/draw_activations.py) · 로그: [logs/draw_activations.log](../logs/draw_activations.log)

![활성화 함수의 모양과 미분](../figures/activations.png)

실선이 함수, 점선이 미분이다. 미분은 손으로 쓴 식이 아니라 PyTorch autograd(`backward()`)로 구한 값이다.

**왜 활성화 함수가 필요한가**: 활성화 없이 선형 층만 쌓으면 아무리 깊어도 선형 층 하나와 같다. 예를 들어 2배 한 뒤 다시 3배 하면 6배 한 번과 같다. 활성화가 중간에서 값을 "꺾어" 줘야 고양이 품종처럼 복잡한 경계를 배울 수 있다.

**미분 모양이 학습을 정한다**: 역전파에서 기울기는 층(또는 RNN의 시점)을 지날 때마다 활성화의 미분이 곱해진다. Sigmoid 미분의 최댓값은 0.25라, 10번 지나면 많아야 0.25¹⁰ ≈ 0.000001배(100만분의 1)로 줄어든다(그림 오른쪽 아래). Tanh와 ReLU는 최댓값이 1이다. 그래서 은닉층에는 ReLU를, 게이트처럼 "0\~1 비율"이 필요한 곳에만 Sigmoid를 쓴다.

| 함수 | 식 | 출력 범위 | 미분 최댓값 (autograd) | 이 과제에서 쓰는 곳 | 왜 여기에 쓰나 |
|---|---|---|---|---|---|
| **ReLU** | max(0, x) | 0 \~ ∞ | 1 (x > 0), 0 (x ≤ 0) | 트랙 A: ResNet18의 conv1 뒤, 모든 BasicBlock 안(합성곱 → BN → ReLU) | 계산이 가장 싸고, 양수 쪽 미분이 정확히 1이라 18층을 지나도 기울기가 줄지 않는다. 음수를 0으로 만들어 "이 무늬가 없다"를 표현한다 |
| **Sigmoid** σ | 1 / (1 + e⁻ˣ) | 0 \~ 1 | 0.25 (x = 0) | 트랙 B: LSTM의 입력 문 i·망각 문 f·출력 문 o, GRU의 리셋 문 r·갱신 문 z | 게이트는 "얼마나 통과시킬지"를 곱하는 **비율**이라 0(닫힘)\~1(열림) 사이여야 한다. 예: f = 0.9면 어제 기억의 90%를 남긴다. 음수나 1보다 큰 값이 나오면 기억을 뒤집거나 키워 버린다 |
| **Tanh** | (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ) | −1 \~ 1 | 1 (x = 0) | 트랙 B: LSTM의 후보값 g와 출력 tanh(c), GRU의 후보값 h̃, 일반 RNN의 은닉 상태. 보너스 2: Attention 점수 vᵀ tanh(W h) | 후보값은 기억에 **더하거나 빼야** 하므로 부호가 있어야 한다(−1 \~ 1). 0을 중심으로 대칭이라 학습이 고르고, 범위가 정해져 있어 매일 더해도 값이 폭발하지 않는다 |
| **Softmax** | eᶻⁱ / Σⱼ eᶻʲ | 각 0 \~ 1, 합 1 | 0.25 (그림: 3개 중 첫째, 나머지 점수 0) | 트랙 A: 6품종 점수 → 확률(평가할 때 `softmax`, 학습은 `CrossEntropyLoss`가 내부에서 처리). 보너스 2: 점수 eᵢ → 가중치 aᵢ | 여러 점수를 **합이 1인 확률·비율**로 바꾼다. 큰 점수를 더 크게 강조한다 |
| **항등 (활성화 없음)** | x | −∞ \~ ∞ | 1 | 트랙 B 출력층: FC 32→1이 낸 값을 그대로 "내일 수익률"로 쓴다 | 회귀는 음수도 양수도 나와야 하므로 범위를 자르면 안 된다 |

**LSTM 게이트가 Sigmoid이고 후보값이 Tanh인 이유를 숫자로**: 기억 칸은 c(t) = f ⊙ c(t−1) + i ⊙ g다.
- 망각 문 f와 입력 문 i는 Sigmoid라 0\~1이다. f = 0.9, i = 0.2면 "어제 기억 90% + 오늘 후보 20%"처럼 **섞는 비율**이 된다.
- 후보값 g는 Tanh라 −1\~1이다. g = −0.8이면 기억을 **줄이는** 방향, g = 0.8이면 **늘리는** 방향이다. Sigmoid(0\~1)였다면 기억을 늘리기만 할 수 있다.
- 출력은 h = o ⊙ tanh(c)다. 기억 c가 여러 날 쌓여 3이 되어도 tanh(3) ≈ 0.995라, 밖으로 내보내는 값은 −1\~1로 유지된다.

**이 과제 결과와 연결**: 보너스 2의 Adding Problem에서 게이트가 없는 일반 RNN(tanh만 매일 곱해짐)은 길이 60에서 실패했고(Test MSE 0.155), Sigmoid 게이트와 덧셈 기억 칸이 있는 LSTM은 성공했다(0.002). Tanh 미분(최대 1, 대부분 1보다 작음)을 60번 곱하면 기울기가 사라지지만, LSTM 기억 칸은 망각 문 f를 곱할 뿐이라 f가 1에 가까우면 기울기가 남는다([LSTM/GRU를 쓴 이유](../reports/baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나)).

## 실제 프레임워크와 비교

> 코드: [src/experiments/compare_frameworks.py](../src/experiments/compare_frameworks.py) · 로그: [logs/compare_frameworks.log](../logs/compare_frameworks.log) · 숫자: `results/compare_frameworks.json`

이 과제에서는 개념을 보이려고 몇 가지를 직접 만들었다(Attention, 베이스라인, 학습 루프와 조기 종료, 하이퍼파라미터 탐색, Train 전용 스케일러, 층 얼리기). 같은 일을 하는 실제 라이브러리와 무엇이 같고 다른지, 같은 입력으로 잰 결과와 함께 정리했다.

**측정 방법**: 비교용 statsmodels는 이 프로젝트의 의존성에 넣지 않고 실행할 때만 임시로 설치한다. 속도는 같은 입력으로 30번 잰 중앙값이고, CPU 4스레드에서 다른 작업과 함께 잰 것이라 대략적인 값이다.

```bash
uv run --with statsmodels python src/experiments/compare_frameworks.py
```

### 같은 입력으로 잰 결과

| 비교 | 직접 만든 것 | 실제 라이브러리 | 결과 |
|---|---|---|---|
| Attention (입력 64×60×32) | `AdditiveAttention`: context 64×32, 가중치 64×60, 파라미터 1,088, 0.364 ms | `nn.MultiheadAttention(32, 1)`, 마지막 시점을 query로: context 64×1×32, 가중치 64×1×60, 파라미터 4,224, 0.466 ms | 둘 다 가중치 합이 1인 "창 안 가중 평균". 계산식이 다르다(아래 표) |
| LSTM (입력 64×30×5, hidden 32) | 같은 가중치로 시점마다 파이썬 반복문을 돈 LSTM: 4.025 ms | `nn.LSTM`: 0.984 ms | 출력 최대 차이 1.19e-07(같은 계산). 라이브러리가 약 4.1배 빠르다 |
| SMA(5/10/20) | `baselines.sma` (누적합) | `Series.rolling(n).mean().shift(1)` | 최대 차이 5.68e-14 (반올림 수준) |
| EMA(0.1/0.3/0.5) | `baselines.ema` (점화식) | `Series.ewm(alpha, adjust=False).mean().shift(1)` | 최대 차이 0. pandas 기본값 `adjust=True`는 초기값을 다르게 다뤄 처음 며칠이 최대 0.669달러 다르다 |
| 지수 평활의 α | 명세 가이드대로 0.1, 0.3, 0.5만 시험 | statsmodels `SimpleExpSmoothing`이 Train으로 α를 추정 | 추정한 α = **0.9814**. Test MAE 3.120으로 Naive와 같다. 데이터가 "어제 값 그대로"를 고른 것이다 |
| ARIMA (직접 만들지 않음) | - | statsmodels `ARIMA(1,1,1)`을 Train으로 맞추고 계수를 고정해 하루 앞 예측 | Validation MAE 3.039, Test MAE 3.116(Naive 3.120보다 0.14% 좋음). 이 프로젝트의 v4 LSTM(3.116), GRU(3.132)와 같은 수준이다. 고전 통계 모델도 Naive를 넘지 못했다 |
| 이미지 전처리 | `pet_data.eval_transform()` | `ResNet18_Weights.IMAGENET1K_V1.transforms()` (Resize 256, CenterCrop 224, 같은 평균·표준편차, BILINEAR) | 출력 3×224×224, 최대 차이 0. 사전 학습 규격과 똑같다 |

### 기능과 계산식 비교

| 직접 만든 부분 | 비교 대상 | 계산식·기본값의 차이 | 수치 안정성 | 실제 도구에만 있는 기능 |
|---|---|---|---|---|
| Additive Attention (`ts_models.AdditiveAttention`) | `nn.MultiheadAttention`, `nn.TransformerEncoder` | 직접 구현은 Bahdanau 방식 eᵢ = vᵀ tanh(W hᵢ). 질의(query) 없이 점수를 매긴다. PyTorch는 scaled dot-product: softmax(QKᵀ/√d)V, Q·K·V 투영 3개와 출력 투영 1개가 있다 | 둘 다 `softmax`가 내부에서 최댓값을 빼서 넘침이 없다. √d로 나누는 것은 내적이 커져 softmax가 한쪽으로 쏠리는 것을 막는다 | 여러 헤드, 마스크(미래 시점 가리기, 패딩), 위치 인코딩과 함께 쓰는 Transformer 층, 효율적인 fused 커널(PyTorch 2의 `scaled_dot_product_attention`) |
| Naive/SMA/EMA (`baselines.py`) | pandas `rolling`/`ewm`, statsmodels `SimpleExpSmoothing`/`ExponentialSmoothing`, sktime `NaiveForecaster` | 값은 같다(위 측정). statsmodels는 α를 Loss로 추정하고, 추세·계절을 넣는 Holt-Winters까지 확장된다. sktime `NaiveForecaster(strategy="last" / "mean", window_length=n)`가 Naive·SMA에 해당한다 | 직접 만든 SMA는 누적합의 차이로 계산해 아주 긴 수열에서는 반올림 오차가 쌓일 수 있다(여기서는 5.68e-14) | 예측 구간(신뢰 구간), 여러 걸음 앞 예측, 시계열 교차 검증(`ExpandingWindowSplitter`), 자동 모델 선택 |
| ARIMA | statsmodels `ARIMA`, pmdarima `auto_arima` | 직접 만들지 않았다. 차분(d=1)한 수익률에 AR 1개, MA 1개를 맞춘다. 추정한 ar 0.5746과 ma −0.5991이 거의 상쇄되어 사실상 랜덤 워크다 | 최대우도 추정, 정상성 검사를 라이브러리가 처리 | 차수 자동 선택(AIC), 계절 ARIMA, 외부 변수(ARIMAX) |
| 학습 루프와 조기 종료 (`ts_models.train_model`, `transfer_learning.run`) | Keras `model.fit` + `EarlyStopping`, PyTorch Lightning `Trainer` + `EarlyStopping`/`ModelCheckpoint` | 직접 구현: Validation Loss가 patience번 나아지지 않으면 멈추고 **최저 epoch 가중치로 되돌림**. Keras는 `restore_best_weights=False`가 기본값이라 따로 켜야 같아진다. Lightning은 멈추기만 하고, 최저점 가중치는 `ModelCheckpoint`로 저장해 다시 읽어야 한다 | 직접 구현도 기울기 클리핑(1.0)을 한다. Lightning은 `gradient_clip_val`, Keras는 옵티마이저의 `clipnorm` | 혼합 정밀도(float16), 여러 GPU 분산 학습, 학습률 스케줄러 연결, 로그(TensorBoard), 체크포인트 이어 학습, 콜백 |
| 하이퍼파라미터 탐색 (`hparam_search.py`: Random → Coarse-to-Fine) | Optuna(TPE), Ray Tune(ASHA, PBT), scikit-learn `RandomizedSearchCV` | 직접 구현은 2단계 무작위 탐색이고, 2단계 범위는 상위 5개의 최소\~최대로 좁힌다. Optuna TPE는 매 시도마다 "좋았던 설정의 분포"를 갱신해 다음 값을 고른다(베이지안 최적화의 한 종류). 기본 sampler가 TPE다 | 해당 없음 | 가지치기(pruning: 가망 없는 시도를 중간에 멈춤), 병렬·분산 실행, 결과 DB 저장과 시각화. 이 과제는 시도 36번 × 최대 100 epoch을 모두 끝까지 돌렸지만, ASHA나 Optuna pruner를 쓰면 나쁜 시도를 몇 epoch 만에 끊어 같은 시간에 더 많이 시험할 수 있다(이번에는 재지 않음) |
| Train 전용 스케일러 (`ts_data.TrainOnlyScaler`, `TrainOnlyMinMax`) | scikit-learn `StandardScaler`, `MinMaxScaler`, `Pipeline`/`TimeSeriesSplit` | 계산식은 같다(모집단 표준편차, ddof=0). 직접 구현은 fit에 쓴 행 번호를 기억해 누수 검사에 쓴다. 표준편차가 0이면 직접 구현은 1e-8을 더하고, scikit-learn은 그 열의 scale을 1로 둔다 | 위와 같음 | `Pipeline`으로 묶으면 교차 검증의 각 fold에서 fit이 자동으로 Train 부분에만 걸린다 |
| 층 얼리기와 차등 학습률 (`transfer_learning.build_model`) | torchvision/timm 미세 조정 관례 | 같은 원리: `requires_grad=False`로 얼리고, 옵티마이저 param group마다 학습률을 따로 준다. 직접 구현은 얼린 앞부분의 BatchNorm을 `eval()`로 고정하고 그 출력을 캐시해 속도를 높였다. timm은 층이 깊을수록 학습률을 점점 줄이는 layer-wise LR decay와 `resolve_data_config`(모델별 전처리 자동 설정)를 제공한다 | 해당 없음 | 수백 개 사전 학습 모델, 모델별 전처리 자동 설정, EMA 가중치, 강한 증강 정책(RandAugment, Mixup) |

### 라이브러리를 그대로 쓴 부분 안에서 실제로 일어나는 일

- **`nn.LSTM`**: 게이트 4개(입력 i, 망각 f, 후보 g, 출력 o)의 가중치를 따로 두지 않고 `weight_ih_l0`(128×5)와 `weight_hh_l0`(128×32)에 세로로 쌓아 둔다(4 × hidden 32 = 128). 그래서 시점마다 행렬곱 두 번으로 게이트 4개를 한꺼번에 계산하고 4조각으로 나눈다. 위 비교용 반복문도 같은 방식이지만, 라이브러리는 이 반복을 C++ 안에서 돌리고 입력 쪽 행렬곱(x·W_ih)을 모든 시점에 대해 한 번에 계산해 약 4배 빠르다. GPU에서는 cuDNN이 시퀀스 전체를 하나의 융합 커널로 처리해 차이가 더 커진다. 이 저장소는 CPU만 썼으므로 cuDNN은 쓰지 않았다.
- **`nn.GRU`**: 같은 방식으로 게이트 3개(리셋 r, 갱신 z, 후보 n)를 96행(3 × 32)에 쌓는다.
- **ResNet18 (`torchvision.models.resnet18`)**: 합성곱은 CPU에서 oneDNN(MKL-DNN) 라이브러리가 입력 크기와 CPU 명령어(AVX2 등)에 맞춘 커널을 골라 계산한다. 파이썬에서 픽셀마다 곱하고 더하는 것과 비교할 수 없을 만큼 빠르다. 평가 모드의 BatchNorm은 저장된 평균·분산으로 정규화하는 곱셈·덧셈일 뿐이라 합성곱에 합칠 수 있지만, 일반 실행(eager)에서는 따로 계산한다(`torch.jit`, `torch.compile`이 합친다).
- **`nn.CrossEntropyLoss`**: softmax를 따로 계산하지 않고 `log_softmax`와 음의 로그우도를 한 번에 계산한다. 최댓값을 빼는 log-sum-exp로 확률이 0에 가까워도 log(0)이 생기지 않는다. 그래서 모델의 마지막 층은 softmax 없이 점수(logit)를 내고, 확률은 평가할 때만 따로 `softmax`로 구한다(`transfer_learning.evaluate`).
- **`torch.optim.AdamW`**: L2 규제를 기울기에 더하지 않고 가중치에서 직접 빼는 "분리된 weight decay"다. Adam에 L2를 더하는 방식은 적응 학습률 때문에 규제 세기가 파라미터마다 달라지는데, AdamW는 그 문제를 피한다. 트랙 B의 `torch.optim.Adam(weight_decay=...)`는 L2를 기울기에 더하는 쪽이다.
- **`nn.utils.clip_grad_norm_`**: 모든 파라미터의 기울기를 한 벡터로 보고 길이(노름)가 1.0을 넘으면 같은 비율로 줄인다. RNN의 기울기 폭발을 막는다.

---

[← 이전: 하이퍼파라미터 탐색과 Attention (보너스)](07_tuning_attention.md) · [README](../README.md) · [다음: 용어 사전과 관련 논문 →](09_papers_glossary.md)
