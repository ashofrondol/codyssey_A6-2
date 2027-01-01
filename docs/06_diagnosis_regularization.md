# 편향/분산 진단과 규제

학습 곡선을 보고 덜 배운 것인지 외운 것인지 가르는 방법과, 규제 종류별 원리와 비교 실험 결과를 알 수 있다.

[← 이전: 시계열 예측과 RNN 계열 (트랙 B)](05_time_series.md) · [README](../README.md) · [다음: 하이퍼파라미터 탐색과 Attention (보너스) →](07_tuning_attention.md)

## 목차

- [편향과 분산을 가르는 방법](#편향과-분산을-가르는-방법)
- [규제 종류별 설명과 비교 실험](#규제-종류별-설명과-비교-실험)
  - [규제 정리](#규제-정리)
  - [비교 실험](#비교-실험)

## 편향과 분산을 가르는 방법

| 상태 | 비유 | Train Loss | Validation Loss | 처방 |
|---|---|---|---|---|
| High Bias (Underfitting) | 공부를 덜 함 | 높음 | 높음 (Train과 비슷) | 모델을 키운다, 더 오래 학습, 더 좋은 입력 |
| High Variance (Overfitting) | 문제를 통째로 외움 | 낮음 | 높음 (큰 격차) | 정규화(Dropout, L2), 데이터 늘리기(증강), 조기 종료, 학습 범위 줄이기 |
| 좋은 상태 | 이해함 | 낮음 | 낮음 (작은 격차) | 그대로 |

**숫자 예시**: Train 정확도 99%, Validation 75% → 격차 24%p → High Variance. Train 60%, Validation 58% → 둘 다 낮고 비슷 → High Bias.

**중요: "높다/낮다"의 기준이 필요하다.** 기준이 없으면 Loss 0.8이 높은지 낮은지 알 수 없다. 이 저장소는 곡선 그림에 **베이스라인(Naive)의 Loss를 점선으로** 함께 그린다.
- 모델 Loss가 점선과 같으면 → 베이스라인보다 나은 것을 하나도 못 배움
- Train은 점선 아래, Validation은 점선 위 → Train에만 있는 우연한 패턴을 외움(High Variance)

**처방 도구 정리**
- **Dropout**: 학습 중 뉴런 일부를 무작위로 끈다. 특정 뉴런 하나에 기대어 외우는 것을 막는다.
  - 숫자로: 값 [2, 4, 6, 8]에 PyTorch `Dropout(p=0.5)`를 걸고 이번에 2·4번째가 꺼졌다면, 남은 값을 1 ÷ (1 − 0.5) = 2배로 키워 **[4, 0, 12, 0]** 이 된다. 각 값이 남을 확률이 절반이고 남으면 2배라, 평균적으로는 원래 값과 같다. 평가 때(`eval()`)는 끄지 않고 [2, 4, 6, 8] 그대로 쓴다.
- **L2 규제 (weight decay)**: Loss에 λ·Σw²를 더해 가중치가 커지지 못하게 한다. λ = 0.001, w = (3, 4)면 벌점 0.001 × 25 = 0.025.
- **조기 종료 (early stopping)**: Validation Loss가 가장 낮았던 epoch의 가중치로 되돌린다.
- **데이터 증강**: 사진을 자르고 뒤집어 "다른 사진처럼" 보이게 해 사실상 데이터를 늘린다.
- **얼리기 (freezing)**: 학습하는 파라미터 수를 줄여 외울 여지를 줄인다([어디까지 얼릴까](03_transfer_learning.md#어디까지-얼릴까-layer-freezing-strategy)).

**모델 문제인지 데이터 문제인지 나누는 법**
- 학습 곡선이 High Variance인데 오분류 태그가 "데이터 품질·라벨 오류"에 몰려 있다 → 데이터부터 정제·증강
- 학습 곡선이 High Bias이고 태그가 "클래스 유사성·모델 한계"에 몰려 있다 → 모델 구조·학습 범위 변경
- Train도 Validation도 베이스라인과 같다 → 입력에 예측할 신호가 있는지부터 의심(트랙 B의 수익률이 이 경우)

**이 저장소에서**: `figures/ts_loss_curves.png`, `figures/pet_loss_curves.png`, [reports/diagnosis.md](../reports/diagnosis.md).

## 규제 종류별 설명과 비교 실험

> 코드: [src/experiments/experiment_regularization.py](../src/experiments/experiment_regularization.py) · 로그: [logs/experiment_regularization.log](../logs/experiment_regularization.log) · 숫자: `results/experiment_regularization.json`

**규제(regularization)란**: 모델이 Train 데이터를 "외우지" 못하게 일부러 제약을 거는 방법이다. 이 과제의 전이 학습 모델은 Train 정확도가 거의 모두 1.000인데 Validation은 0.65\~0.88이다([편향/분산 진단](../README.md#편향분산-진단)). 이 차이가 외운 몫(High Variance)이고, 규제는 이 차이를 줄여 처음 보는 사진에서 더 잘 맞히려는 것이다.

### 규제 정리

| 규제 | 식 | 숫자 예시 | 하는 일 | 언제 쓰나 | 이 과제에서 |
|---|---|---|---|---|---|
| **L2 (Adam의 weight_decay)** | 기울기에 λw를 더한다(손실 + (λ/2)Σw²) | λ = 0.01, w = 2면 기울기에 0.02가 더해진다 | 큰 가중치일수록 세게 0 쪽으로 끈다 | SGD와 함께 쓸 때 가장 기본 | 트랙 B 모든 실험(`torch.optim.Adam(weight_decay=...)`) |
| **AdamW (분리된 weight decay)** | 기울기와 따로, 매 걸음 w ← (1 − ηλ)w | 학습률 η = 0.003, λ = 1이면 한 걸음에 0.3%씩. 240걸음 뒤 0.997²⁴⁰ ≈ 0.49배 | Adam이 기울기를 나누는 과정과 상관없이 모든 가중치를 같은 비율로 줄인다 | Adam으로 학습하면서 가중치를 줄이고 싶을 때 | 트랙 A 모든 실험(`torch.optim.AdamW(weight_decay=1e-4)`) |
| **Dropout** | 학습 때 값을 확률 p로 0으로 만들고 남은 값을 1/(1 − p)배 | p = 0.5면 512개 특징 중 약 256개만 쓰고 2배로 키운다 | 특정 뉴런·특징 몇 개에 기대 외우는 것을 막는다 | 큰 은닉층, 데이터가 적을 때 | 트랙 B v2(0.2), v4(0.3) |
| **조기 종료** | Validation Loss가 가장 낮은 epoch의 가중치를 쓴다 | 아래 실험 K=40에서 60 epoch 중 평균 20번째 | 외우기 시작하기 전에 멈춘다 | 거의 언제나(공짜에 가깝다) | 트랙 A·B 모든 실험 |
| **데이터 증강** | 학습 사진을 무작위로 자르고 뒤집어 매번 다른 사진처럼 쓴다 | 사진 60장 × 증강 10가지 = 사실상 600가지 | 같은 사진을 두 번 보지 않게 해 외우기 어렵게 한다 | 이미지처럼 "바꿔도 정답이 같은" 데이터 | 트랙 A 미세 조정, [오차 분석 후 처방](04_error_analysis.md#오차-분석과-개선). 트랙 B에는 쓰지 않음([이유](../reports/leakage.md#시계열-증강-명세-주의-사항)) |
| **층 얼리기(동결)** | 사전 학습 층의 `requires_grad = False` | LP는 학습 파라미터가 11,179,590개 → 3,078개(약 3,600분의 1) | 바꿀 수 있는 것을 줄여 외울 여지를 줄인다. 사전 학습 특징을 그대로 지킨다 | 데이터가 아주 적을 때 | 트랙 A: K=5에서 LP 0.621 > FT 0.578·0.583 |
| **Label smoothing** | 정답 확률 목표를 1 대신 1 − ε + ε/C, 나머지는 ε/C로 | ε = 0.1, 6품종이면 목표가 정답 0.917, 나머지 각 0.017 | 정답에 100% 확신하지 않게 해 점수(logit)가 끝없이 커지는 것을 막는다 | 클래스가 많고 학습을 오래 할 때(대규모 이미지 분류) | 이 실험에서만 시험 |
| **기울기 클리핑** (규제라기보다 안정화) | 기울기 전체 길이가 1.0을 넘으면 같은 비율로 줄인다 | 길이 4인 기울기 → 4분의 1로 | 한 번에 너무 큰 걸음을 막는다(RNN 기울기 폭발) | RNN, 학습이 출렁일 때 | 트랙 B 모든 실험 |

AdamW와 L2(Adam의 weight_decay)의 원 논문은 트랙 A의 [AdamW와 Cosine 학습률](03_transfer_learning.md#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기), 데이터 증강은 [데이터 증강](04_error_analysis.md#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기), 기울기 클리핑은 트랙 B의 [기울기 소실·폭발과 기울기 클리핑](05_time_series.md#기울기-소실폭발과-기울기-클리핑)에 있다. 나머지 셋(Dropout, Label smoothing, 조기 종료)의 원 논문은 바로 아래에 있다.

#### Dropout: 학습 때 뉴런을 무작위로 끄기

**이 방법은 어디서 왔나** (원 논문에서: Srivastava 외 2014). 위 [규제 정리](#규제-정리) 표의 Dropout 줄이다.

**논문**: N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov 2014, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR 15:1929–1958).

- 학습 걸음마다 뉴런을 무작위로 지워 "얇아진" 신경망을 학습한다. 뉴런들이 서로 기대어 함께 외우는 것(co-adaptation)을 막고, 가중치를 공유하는 아주 많은 신경망을 평균하는 효과를 낸다.
- **p의 뜻이 PyTorch와 반대다.** 논문의 p는 뉴런을 **남길** 확률이고 Test 때 가중치에 p를 곱한다. PyTorch `nn.Dropout(p)`의 p는 **끌** 확률이고, 학습 때 남은 값을 1/(1 − p)배로 키워 Test 때는 그대로 쓴다. 두 방식 모두 학습과 Test에서 출력의 기댓값을 같게 맞춘다. 숫자 예시는 위 [편향과 분산을 가르는 방법](#편향과-분산을-가르는-방법)에 있다.

**원문에서**

> "The key idea is to randomly drop units (along with their connections) from the neural network during training. This prevents units from co-adapting too much." (Abstract)

학습 중 뉴런을 연결과 함께 무작위로 지운다. 그러면 뉴런들이 서로에게 지나치게 맞춰지지 못한다.

> "If a unit is retained with probability p during training, the outgoing weights of that unit are multiplied by p at test time as shown in Figure 2." (Section 1)

**이 과제와 연결**: 트랙 B v3(hidden 128, 2층, Dropout 0)는 Validation Loss가 2.137로 Naive(1.191)보다 크게 나빴고, Dropout 0.3 + L2 + 조기 종료를 함께 넣은 v4는 1.191로 격차가 사라졌다. 세 가지를 함께 넣었으므로 Dropout만의 몫은 따로 재지 않았다. 반대로 파라미터 3,078개뿐인 LP의 512차원 특징에 건 Dropout은 −0.50, −0.40%p로 도움이 되지 않았고, 보너스 1 탐색에서도 Dropout의 중요도는 0.078로 낮았다. 이 저장소 결과만 보면 Dropout은 큰 은닉층이 외우는 상황에서만 효과가 보였다.

#### Label smoothing: 정답에 100% 확신하지 않게

**이 방법은 어디서 왔나** (원 논문에서: Szegedy 외 2016). 위 [규제 정리](#규제-정리) 표의 Label smoothing 줄이다.

**논문**: C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna 2016, *Rethinking the Inception Architecture for Computer Vision* (CVPR, arXiv 1512.00567) 7절.

- Cross-Entropy는 정답 확률을 1로 밀려고 정답 점수(logit)를 다른 점수보다 끝없이 크게 만든다. 논문은 이것이 과적합과 새 데이터에 대한 적응력 저하를 낳는다고 보고, 목표 분포를 (1 − ε) × (정답만 1) + ε × (모든 클래스 균등 1/K)로 바꿨다(label-smoothing regularization, LSR).
- ImageNet(K = 1000, ε = 0.1)에서 top-1, top-5 오류가 모두 약 0.2%p 줄었다.

**원문에서**

> "First, it may result in over-fitting: if the model learns to assign full probability to the ground-truth label for each training example, it is not guaranteed to generalize." (Section 7)

모든 Train 사진에서 정답에 확률 100%를 주도록 배우면, 처음 보는 사진에서도 잘 맞힌다는 보장이 없다.

> "In our ImageNet experiments with K = 1000 classes, we used u(k) = 1/1000 and ε = 0.1. For ILSVRC 2012, we have found a consistent improvement of about 0.2% absolute both for top-1 error and the top-5 error" (Section 7)

**이 과제와 연결 (숫자로)**: 6품종에서 ε = 0.1이면 목표는 정답 1 − 0.1 + 0.1/6 = 0.917, 나머지 각 0.1/6 = 0.017이다. 논문의 효과도 1000종에서 0.2%p로 작았고, 이 저장소의 [규제 비교 실험](#비교-실험)(6품종, 60\~240장, fc만 학습)에서는 가장 약한 ε = 0.05도 −1.51%p(K=10), −2.48%p(K=40)로 나빠졌다. 큰 분류 문제에서 나온 기법이 작은 Few-shot 문제에서는 반대로 작동할 수 있다는 예다(원인은 따로 확인하지 않았다).

#### 조기 종료: 언제 멈출까

**이 방법은 어디서 왔나** (원 논문에서: Prechelt 1998). 위 [규제 정리](#규제-정리) 표의 조기 종료 줄이다.

**논문**: L. Prechelt 1998, *Early Stopping — But When?* (G. B. Orr, K.-R. Müller 편, *Neural Networks: Tricks of the Trade*, LNCS 1524). 확인한 사본은 카를스루에 대학(KIT) 저장소에 있는 원고이고, 절 번호는 그 사본 기준이다.

- 기본 방법: Train 일부를 Validation으로 떼어 두고, 학습 중 Validation 오류를 가끔 재다가 올라가기 시작하면 멈추고 그 직전의 가중치를 쓴다.
- 문제: 실제 Validation 곡선은 매끄럽지 않다. 논문 그림 2의 곡선(Glass 데이터)은 심한 과적합이 시작되는 400 epoch 전까지 국소 최저점이 16개였고, 가장 좋은 멈춤 지점은 205 epoch였다.
- 문제 12개 × 구조 24개, 학습 1,296번을 비교한 결과, 더 늦게 멈추는 기준이 일반화를 평균 약 4% 좋게 했지만 학습 시간은 평균 약 4배 걸렸다.

**원문에서**

> "Real validation error curves almost always have more than one local minimum." (Section 1.3)

실제 Validation 곡선에는 거의 언제나 국소 최저점이 여러 개 있다. 처음 올라갈 때 바로 멈추면 더 좋은 지점을 놓칠 수 있다.

> "slower stopping criteria allow for small improvements in generalization (here: about 4% on average), but cost much more training time (here: about factor 4 longer on average)." (Abstract)

**이 과제와 연결**: 트랙 B는 Validation Loss가 20 epoch(`patience=20`) 동안 나아지지 않을 때 멈추고 최저점 가중치로 되돌린다. 바로 멈추지 않고 20번 기다리는 것이 "국소 최저점이 여러 개"라는 문제에 대한 대비다. 트랙 A는 정해진 epoch를 다 돈 뒤 Validation Loss가 가장 낮았던 epoch로 되돌린다(늦게 멈출수록 좋다는 쪽의 끝이고, 시간은 아끼지 않는다). [규제 비교 실험](#비교-실험)에서 이 방식은 K=40에서 60 epoch 중 평균 20번째를 골랐고, Test +0.44 ± 0.16%p로 가장 나았다.

### 비교 실험

**설정**: 트랙 A의 Linear Probing(얼린 ResNet18이 만든 512차원 특징 + fc 512→6)에서 규제를 하나씩 바꿨다. LP는 한 번 학습이 1초 안팎이라 규제 7가지(그중 4종은 세기 3가지씩) × 시드 5개 × K 2개, 모두 150번을 돌릴 수 있다(약 2분 30초, 대부분 증강 특징 계산).
- Train/Validation/Test는 기존과 같다. 시드(0\~4)는 가중치 초기값, 미니배치 순서, Dropout, 증강 선택만 바꾼다.
- Adam(학습률 0.003), 배치 16, 60 epoch. "조기 종료"만 Validation Loss가 가장 낮은 epoch를 쓰고, 나머지는 모두 60번째 epoch를 써서 효과가 조기 종료와 섞이지 않게 했다.
- **세기는 Validation 정확도(시드 5개 평균)로 고르고, Test는 고른 뒤에만 봤다.** 기존 실험 숫자는 바꾸지 않았다.

| 규제 | 시도한 세기 | K=10: 고른 값 | K=10 Test | 없음 대비 | K=40: 고른 값 | K=40 Test | 없음 대비 |
|---|---|---|---|---|---|---|---|
| 없음 | - | - | 0.735 ± 0.002 | - | - | 0.841 ± 0.001 | - |
| L2 (Adam) | 0.001, 0.01, 0.1 | 0.1 | 0.733 ± 0.003 | −0.20 ± 0.15%p | 0.001 | 0.841 ± 0.001 | +0.00 ± 0.05%p |
| AdamW | 0.1, 1, 10 | 1 | 0.741 ± 0.003 | +0.57 ± 0.35%p | 0.1 | 0.843 ± 0.001 | +0.17 ± 0.12%p |
| Dropout (특징에) | 0.2, 0.5, 0.8 | 0.2 | 0.730 ± 0.004 | −0.50 ± 0.25%p | 0.5 | 0.837 ± 0.004 | −0.40 ± 0.48%p |
| Label smoothing | 0.05, 0.1, 0.2 | 0.05 | 0.720 ± 0.002 | **−1.51 ± 0.14%p** | 0.05 | 0.816 ± 0.003 | **−2.48 ± 0.33%p** |
| 조기 종료 | - | - | 0.738 ± 0.001 | +0.23 ± 0.19%p | - | **0.845 ± 0.001** | **+0.44 ± 0.16%p** |
| 데이터 증강 (10가지) | - | - | **0.761 ± 0.003** | **+2.61 ± 0.37%p** | - | 0.837 ± 0.005 | −0.37 ± 0.56%p |

값은 시드 5개의 평균 ± 표준오차(표준편차 ÷ √5)다. "없음 대비"는 같은 시드끼리 뺀 차이의 평균 ± 표준오차다.

![규제 종류별 비교](../figures/reg_comparison.png)

**결과에서 배운 것**

- **데이터가 가장 적을 때(K=10, 60장) 가장 효과가 큰 규제는 데이터 증강이었다(+2.61%p).** 그림 오른쪽에서도 증강(빨강)만 Validation Loss가 뚜렷이 낮다. 사진 60장으로는 어떤 가중치 규제로도 Train 정확도 1.000을 막지 못했지만, 증강은 "다른 사진"을 보여 줘 일반화 자체를 늘린다.
- **데이터가 늘면(K=40) 증강 효과가 사라지고 조기 종료가 가장 나았다(+0.44%p, 평균 20번째 epoch).** 240장이면 원본만으로도 꽤 다양해서, 증강한 사진이 원본 특징과 조금 다른 분포가 되는 손해가 이득과 비슷해진 것으로 보인다(원인은 따로 확인하지 않음).
- **가중치 규제(L2, AdamW)와 Dropout은 ±0.6%p 안이었다.** 분류기 하나(파라미터 3,078개)만 학습하는 LP는 이미 강하게 규제된 상태라 더 누를 여지가 작다. 너무 세게 걸면 오히려 나빴다(K=40, AdamW λ = 10: 0.780, Train 정확도도 0.907로 떨어짐 = High Bias 쪽으로 넘어감).
- **Label smoothing은 두 K 모두에서 나빠졌다(−1.5, −2.5%p).** 가장 약한 0.05에서도 나빴다. 이 기법은 클래스가 많고 오래 학습하는 대규모 분류에서 주로 쓰이는데, 6품종·60\~240장·분류기 하나만 학습하는 이 설정에는 맞지 않았다. 정확한 원인은 따로 확인하지 않았다.
- **Validation으로 고른 값이 Test에서도 최선은 아니었다.** K=10에서 L2는 λ = 0.1이 Validation 0.823으로 가장 높아 골랐지만, Test는 λ = 0.01(0.736)보다 낮은 0.733이었다. Validation 300장의 정확도 82%는 사진 표본 때문에 ±2.2%p쯤 흔들리므로(이항 표준오차 √(0.82 × 0.18 ÷ 300)), 1%p 안팎의 Validation 차이로는 세기를 확실히 고를 수 없다.
- **불확실성을 정직하게 보면**: 위 ±는 시드(초기값·순서)에 따른 흔들림만 잰 것이다. Test 597장 자체도 표본이라 정확도 0.74\~0.84는 ±1.5\~1.8%p쯤 흔들린다. 같은 Test 사진에서 비교한 차이라 이 흔들림이 차이에 그대로 더해지지는 않지만, 다른 고양이 사진에서도 같은 순서가 나올지는 이 실험만으로 장담할 수 없다. 표준오차의 2배를 넘는 차이(K=10 증강 +2.61 ± 0.37, 두 K의 label smoothing, K=40 조기 종료 +0.44 ± 0.16)만 "효과가 있다/없다"고 말할 수 있다.
- **층 얼리기도 규제다.** 기존 실험에서 K=5(30장)일 때 학습 파라미터를 3,078개로 줄인 LP가 Test 0.621로, 840만\~1,120만 개를 학습한 FT(0.578, 0.583)보다 높았다([트랙 A](03_transfer_learning.md#문제와-모델)). 데이터가 적을수록 "덜 바꾸게 하는 것"이 강한 규제가 된다.

**언제 무엇을 쓰나** (이 과제에서 확인한 것 + 실무 관례)
- 이미지가 아주 적다 → **데이터 증강**과 **층 얼리기**부터.
- 데이터가 조금 있다 → **조기 종료**는 거의 공짜이니 늘 쓴다.
- Adam으로 가중치를 줄이고 싶다 → L2보다 **AdamW**. 세기는 Validation으로 고르되, 1%p 안팎 차이는 믿지 않는다.
- 큰 은닉층이 있다 → **Dropout**(트랙 B v4처럼 큰 LSTM에서 과적합을 없앴다).
- 클래스가 많고 학습이 길다 → **Label smoothing**을 시험해 볼 만하지만, 작은 Few-shot 분류에서는 이 실험처럼 손해일 수 있다.

---

[← 이전: 시계열 예측과 RNN 계열 (트랙 B)](05_time_series.md) · [README](../README.md) · [다음: 하이퍼파라미터 탐색과 Attention (보너스) →](07_tuning_attention.md)
