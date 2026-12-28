# 전이 학습과 미세 조정 (트랙 A)

사전 학습 모델을 어디까지 얼리고 어디부터 학습할지에 따라 결과가 어떻게 달라지는지, 증강 조건을 맞춘 재실험이 처음 결론을 어떻게 바꿨는지 알 수 있다.

[← 이전: CNN과 ResNet18](02_cnn_resnet.md) · [README](../README.md) · [다음: 오차 분석과 개선 (트랙 A) →](04_error_analysis.md)

## 목차

- [문제와 모델](#문제와-모델)
- [전이 학습(Transfer Learning)](#전이-학습transfer-learning)
- [어디까지 얼릴까 (Layer Freezing Strategy)](#어디까지-얼릴까-layer-freezing-strategy)
- [네 전략은 무엇인가](#네-전략은-무엇인가)
  - [전이 학습: 앞쪽 층은 어디에나 쓸모 있다](#전이-학습-앞쪽-층은-어디에나-쓸모-있다)
  - [전이 학습 전략: 얼린 특징 위의 분류기부터 미세 조정까지](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지)
  - [He 초기화: 처음부터 학습할 때의 시작값](#he-초기화-처음부터-학습할-때의-시작값)
- [실험 설정과 결과](#실험-설정과-결과)
  - [Adam과 AdamW를 숫자로](#adam과-adamw를-숫자로)
  - [Adam: 파라미터마다 걸음 크기를 맞추는 최적화](#adam-파라미터마다-걸음-크기를-맞추는-최적화)
  - [AdamW와 Cosine 학습률: 가중치 감소를 기울기와 떼어 놓기](#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기)
- [재실험: LP에도 같은 증강을 넣으면](#재실험-lp에도-같은-증강을-넣으면)
  - [계보: few-shot 전용 방법과 단순한 LP](#계보-few-shot-전용-방법과-단순한-lp)

## 문제와 모델

> 자세한 내용: [reports/diagnosis.md](../reports/diagnosis.md#트랙-a-few-shot-전이-학습), [reports/error_analysis.md](../reports/error_analysis.md)

**모델과 전처리**: ImageNet1K로 학습한 ResNet18의 마지막 fc(1000종)를 6품종용 fc로 바꿨다. 입력은 사전 학습 때와 같은 규격으로 맞췄다. 평가할 때는 짧은 변을 256으로 줄이고 가운데 224×224를 자른 뒤, ImageNet 평균 (0.485, 0.456, 0.406)과 표준편차 (0.229, 0.224, 0.225)로 정규화한다. 학습할 때는 무작위 크기·위치로 잘라(RandomResizedCrop 0.5\~1) 224로 맞추고 좌우로 뒤집는다. 이렇게 정답이 바뀌지 않는 변형으로 사진을 늘리는 것(데이터 증강)의 원 논문은 다음 문서의 [데이터 증강](04_error_analysis.md#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기)에 있다.

**모델 구조**

![트랙 A 모델 구조: ResNet18과 학습 범위](../figures/arch_track_a_resnet18.png)

AlexNet 논문(Krizhevsky et al., 2012) Figure 2 방식으로 직접 그린 구조도(`src/draw_architectures.py`). 상자는 각 층의 출력 텐서이고 세로·깊이는 H×W, 가로 두께는 채널 수다(길이는 제곱근 비례로 축소). 회색은 얼린 층, 주황은 학습하는 층이고, 아래 표는 네 전략의 학습 범위다.

**층 이름 규칙**: torchvision 모듈 이름(conv1, layer1\~layer4)을 그대로 쓰고 ResNet 논문 Table 1의 단계 이름(conv2_x\~conv5_x)을 괄호로 붙였다. 일반 연산은 관례대로 Input, Conv, BN, ReLU, MaxPool, AvgPool, 시계열 모델은 Input, LSTM(GRU), Attention, Concat으로 쓰고, 마지막 층은 역할대로 Output이라 했다(계산은 fc·FC와 같다). 출력층 앞에 은닉 FC가 있으면 FC1, FC2로 번호를 붙이는 규칙인데, 이 과제 모델에는 은닉 FC가 없다.

## 전이 학습(Transfer Learning)

ImageNet(사진 120만 장, 1000종)으로 이미 학습한 ResNet18을 가져와 마지막 층만 6품종용으로 바꾼다. 앞쪽 층이 이미 "선, 털, 눈"을 볼 줄 알기 때문에 사진 몇십 장으로도 품종을 구분한다.

**Scratch(처음부터 학습)보다 유리한 이유**: ResNet18의 파라미터는 약 1,100만 개다. Train 사진 240장(40장 × 6품종)으로 1,100만 개를 처음부터 맞추면 "선이 무엇인지"부터 배워야 하고, 배울 수 있는 것보다 외울 수 있는 것이 훨씬 많아 과적합된다. 전이 학습은 이미 배운 1,100만 개를 출발점으로 쓴다.

## 어디까지 얼릴까 (Layer Freezing Strategy)

| 전략 | 학습하는 파라미터 수 | 언제 좋은가 |
|---|---|---|
| LP (Linear Probing, fc만) | 3,078개 (512 × 6 + 6) | 데이터가 아주 적을 때. 외울 여지가 작다 |
| FT-layer4 (마지막 블록 + fc) | 약 840만 개 | 데이터가 조금 더 있고, 새 과제가 원래 과제와 조금 다를 때 |
| FT-full (전체, 작은 학습률) | 약 1,120만 개 | 데이터가 충분하거나 원래 과제와 많이 다를 때 |

경험 규칙: **데이터가 적을수록 많이 얼리고, 많을수록 많이 푼다.** 이 저장소는 K = 5, 10, 20, 40에서 세 전략을 모두 돌려 이 규칙을 숫자로 확인해 보았다(`figures/pet_shots_vs_strategy.png`).

**이 저장소에서 확인한 것은 절반이다.** K=5에서 LP가 FT보다 나은 것은 맞았다. 하지만 K≥10에서 FT가 앞선 것처럼 보인 것은 **LP에만 데이터 증강이 없었기 때문**에 가까웠다. LP에도 FT와 같은 증강을 넣자(LP-aug) K=10에서 시드 3개 평균 0.764로 FT-layer4 0.755, FT-full 0.747과 비슷했고, K=20, 40에서도 FT의 실행 1회 결과와 같거나 조금 높았다(아래 [재실험](#재실험-lp에도-같은-증강을-넣으면), `figures/pet_lp_augment.png`). 교훈은 두 가지다.
- 두 방법을 비교할 때는 **비교하려는 것 말고 다른 조건(여기서는 증강)도 같은지** 먼저 확인한다.
- 실행 1회의 1\~4%p 차이는 시드만 바꿔도 뒤집힐 수 있다(K=10 FT-full: 0.772 → 시드 3개 0.777, 0.742, 0.722).

**논문에서는**: 이 결과는 큰 연구와도 어긋나지 않는다. Kornblith 외(2019)는 ImageNet 모델 16개 × 데이터 12개에서, 데이터를 다 쓰면 미세 조정이 거의 항상 이기지만 "데이터가 적을 때(전체 47\~800장)는 얼린 특징 위 로지스틱 회귀가 미세 조정과 비슷하거나 낫다"고 보고했다. 이 저장소의 Train은 30\~240장이다. 얼린 특징에 증강을 넣는 것(LP-aug)도 Razavian 외(2014)가 이미 쓴 방법이다. 반대로 Kumar 외(2022)는 분포가 바뀐 Test에서는 미세 조정이 특징을 뒤틀어 LP보다 나빠질 수 있다고 했는데, 이 저장소는 같은 분포의 Test만 쟀으므로 그 부분은 확인하지 않았다. 원문 발췌는 [원 논문 발췌](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지)에 있다.

**학습률을 나누는 이유**: 미세 조정할 때 몸통은 작은 학습률(1e-4), 새 fc는 큰 학습률(3e-3)을 쓴다. 몸통은 이미 좋은 값이라 조금만 바꾸고, fc는 무작위로 시작했으니 빨리 배워야 하기 때문이다. 이렇게 층마다 학습률을 다르게 주는 것을 Howard & Ruder(2018, ULMFiT)는 discriminative fine-tuning이라 불렀다. 그 논문은 마지막 층부터 하나씩 푸는 gradual unfreezing도 함께 제안했는데, 이 저장소는 단계적으로 풀지 않는다. 다만 이 저장소의 구체적인 값(1e-4, 3e-4, 3e-3)과 epoch 수는 손으로 정했고, 고른 근거나 탐색 기록은 없다.

**얼린 층의 BatchNorm**: BatchNorm은 배치 평균·분산을 저장해 둔다. 얼린 층인데 학습 모드로 두면 16장짜리 작은 배치의 통계가 ImageNet 통계를 덮어써 "얼렸다"는 뜻이 깨진다. 그래서 얼린 앞부분은 항상 평가 모드로 둔다.

## 네 전략은 무엇인가

네 전략은 **같은 ResNet18을 어디서 잘라, 앞은 얼리고 뒤만 학습하느냐**가 다르다. 잘린 앞부분은 학습 중에 바뀌지 않는다. 앞 문서의 [층별 역할](02_cnn_resnet.md#층별-역할-resnet18이-사진을-처리하는-순서) 표의 오른쪽 세 칸이 자르는 위치다.

- **LP (Linear Probing)**: 몸통 전체(conv1 \~ avgpool)를 얼리고 마지막 fc(512 → 6)만 학습한다. 얼린 몸통은 바뀌지 않으므로 사진마다 512개 특징을 **한 번만 계산해 저장(캐시)** 해 두고, fc는 이 고정된 숫자로만 학습한다. 사실상 512차원 특징 위의 소프트맥스(다항 로지스틱) 회귀다. 학습할 것이 3,078개뿐이라 사진이 아주 적어도 덜 외운다. 대신 ImageNet 특징이 품종 구분에 부족하면 고칠 방법이 없다.
- **FT-layer4 (부분 미세 조정)**: conv1 \~ layer3을 얼리고 layer4와 fc를 학습한다. 이름은 "마지막 블록만"이지만 **파라미터의 75.1%(8,393,728개)를 학습**한다. 앞쪽의 일반적인 특징(선·질감·부분)은 그대로 쓰고, 그것을 품종에 맞게 조합하는 뒤쪽만 고친다.
- **FT-full (전체 미세 조정)**: 모든 층을 학습한다. 사전 학습 가중치에서 출발하되 몸통은 작은 학습률(1e-4)로 조금만 움직인다. 품종 구분에 필요한 작은 단서(눈 색, 털 무늬)를 앞쪽 층부터 다듬을 수 있지만, 사진이 적으면 1,118만 개를 맞추느라 외우기 쉽다.
- **Scratch (처음부터 학습)**: 같은 구조를 **무작위 가중치**에서 전체 학습한다. 전략이라기보다 **사전 학습이 얼마나 도움이 되는지 재는 기준선**이다. K=40에서 Test 0.531로, 사전 학습을 쓴 FT-layer4(0.844)보다 31.3%p 낮았다.

**파라미터는 어디에 있나** (앞 문서의 [층별 역할](02_cnn_resnet.md#층별-역할-resnet18이-사진을-처리하는-순서) 표를 세 묶음으로)

| 묶음 | 파라미터 | 비중 | 이 묶음을 학습하는 전략 |
|---|---|---|---|
| conv1 \~ layer3 | 2,782,784 | 24.9% | FT-full, Scratch |
| layer4 | 8,393,728 | 75.1% | FT-layer4, FT-full, Scratch |
| fc | 3,078 | 0.03% | 네 전략 모두 |
| 합계 | 11,179,590 | 100% | |

"부분 미세 조정"이라는 이름과 달리 **FT-layer4는 전체의 4분의 3을 학습한다.** 얼리는 앞부분(층 개수로는 대부분)은 파라미터로는 4분의 1뿐이다. 그래서 학습 파라미터 수로 보면 LP(3,078개)와 FT-layer4(8,396,806개)의 차이가 FT-layer4와 FT-full(11,179,590개)의 차이보다 훨씬 크다.

**학습 한 걸음에서 무엇이 다른가** (`src/transfer_learning.py`의 `build_model`, `run`)

| | LP | FT-layer4 | FT-full | Scratch |
|---|---|---|---|---|
| 시작 가중치 | ImageNet | ImageNet | ImageNet | 무작위 |
| 얼린 부분 | conv1 \~ avgpool | conv1 \~ layer3 | 없음 | 없음 |
| 순전파 | 저장해 둔 512개 특징 → fc | 사진 → 얼린 앞부분(기울기 계산 안 함) → layer4 → fc | 사진 → 전체 | 사진 → 전체 |
| 역전파가 멈추는 곳 | fc | layer4 입구 | 입력 | 입력 |
| BatchNorm | 모두 평가 모드(ImageNet 통계 고정) | 앞부분 평가 모드, layer4는 배치 통계로 학습 | 모두 학습 모드 | 모두 학습 모드 |
| 데이터 증강 | **없음** (특징을 증강 없는 사진으로 한 번만 계산) | 매 배치 (무작위 자르기·좌우 뒤집기) | 매 배치 | 매 배치 |
| 학습률 (몸통, fc) | -, 3e-3 | 3e-4, 3e-3 | 1e-4, 3e-3 | 1e-3, 1e-3 |
| epoch | 60 | 20 | 20 | 40 |
| 한 번 학습 시간 (K=40) | 0.8초 | 263초 | 732초 | 2,236초 |

- **앞쪽을 얼리는 이유**: 앞쪽 특징은 데이터가 바뀌어도 쓸모 있고 뒤쪽일수록 원래 과제에 특화된다([Yosinski 외 2014 발췌](#전이-학습-앞쪽-층은-어디에나-쓸모-있다)). 그래서 보통은 데이터가 적을수록 많이 얼리고, 늘수록 더 깊이 푼다(이 저장소에서 "K≥10이면 더 깊이" 부분은 [재실험](#재실험-lp에도-같은-증강을-넣으면)에서 확인되지 않았다). 자세한 경험 규칙은 위 [어디까지 얼릴까](#어디까지-얼릴까-layer-freezing-strategy)에 있다.
- **얼린 층의 BatchNorm을 평가 모드로 두는 이유**: 학습 모드면 16장짜리 배치의 평균·분산이 ImageNet 통계를 덮어써, 가중치를 얼렸는데도 층의 출력이 바뀐다.
- **LP에만 증강이 없다는 점은 비교의 조건 차이다.** LP는 특징을 한 번만 계산해 캐시하는 고전적인 방식으로 구현되어(`run()`의 설명) 증강이 빠졌다. 왜 이렇게 정했는지는 기록이 없다. 이 차이가 결론에 얼마나 섞였는지 아래 [증강을 맞춘 재실험](#재실험-lp에도-같은-증강을-넣으면)으로 확인했다.
- **이 전략들은 어디서 왔나**: 얼린 특징 위에 선형 분류기만 학습하는 LP의 대표적인 초기 연구는 DeCAF·Razavian 외(2014)이고, 사전 학습 뒤 목표 데이터로 다시 학습하는 미세 조정은 R-CNN(2014)이 "사전 학습 → 미세 조정" 순서로 정리했다. Kornblith 외(2019)는 세 방식(얼린 특징, 미세 조정, 처음부터 학습)을 한꺼번에 비교해 "데이터가 적으면 얼린 특징 위 로지스틱 회귀가 미세 조정과 비슷하거나 낫다"고 보고했다. 원문 발췌와 이 저장소 결과와의 관계는 바로 아래 [전이 학습 전략](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지)에 있다.
- **학습률과 epoch를 고른 근거는 기록되어 있지 않다.** 전략마다 손으로 정한 값이고 탐색하지 않았다. 몸통 학습률을 fc보다 작게 둔 이유(이미 좋은 값이라 조금만 바꾼다)만 위 [어디까지 얼릴까](#어디까지-얼릴까-layer-freezing-strategy)에 있다.

### 전이 학습: 앞쪽 층은 어디에나 쓸모 있다

**이 방법은 어디서 왔나** (원 논문에서: Yosinski 외 2014). 위에서 "앞쪽을 얼리는 이유"로 든 근거가 이 실험이다.

**논문**: J. Yosinski, J. Clune, Y. Bengio, H. Lipson 2014, *How transferable are features in deep neural networks?* (NIPS, arXiv 1411.1792).

**실험**: ImageNet 1000종을 500종씩 두 묶음(A, B)으로 나눠 각각 신경망을 학습한 뒤, A 신경망의 앞쪽 n개 층을 B 문제에 옮겨 쓰면 얼마나 잘 되는지 층마다 쟀다(기준 신경망의 top-1 정확도 0.625).

**발견**
1. **첫 층의 특징은 어디에나 쓸모 있다**(일반적이다). 선, 색 경계처럼 어떤 사진에도 있는 것을 찾기 때문이다.
2. 옮겨 쓴 성능이 떨어지는 원인은 두 가지다. (가) 뒤쪽 층일수록 원래 문제에 특화되어 있다. (나) 서로 맞춰 학습된 가운데 층을 중간에서 잘라 내면 최적화가 어려워진다.
3. **옮겨 온 층을 다시 미세 조정하면, 처음부터 학습한 것보다 일반화가 좋아진다.** 층 1\~7에 걸쳐 평균 1.6%(5층 이상 남기면 2.1%) 높았고, 이 이득은 미세 조정을 오래 해도 남았다.
4. 두 문제가 비슷할수록 잘 옮겨진다. 마지막 층까지 옮기면 정확도가 비슷한 문제는 8%, 다른 문제(사람이 만든 물체 vs 자연물)는 25% 떨어졌다.

**원문에서**

> "first-layer features appear not to be specific to a particular dataset or task, but general in that they are applicable to many datasets and tasks." (Abstract)

첫 층의 특징은 특정 데이터에 묶여 있지 않고 **어디에나** 쓸 수 있다(발견 1).

> "Transferability is negatively affected by two distinct issues: (1) the specialization of higher layer neurons to their original task at the expense of performance on the target task, which was expected, and (2) optimization difficulties related to splitting networks between co-adapted neurons, which was not expected." (Abstract)

옮겨 쓰기를 방해하는 원인은 둘이다. (1) 뒤쪽 층이 원래 문제에 특화된 것(예상한 결과), (2) 서로 맞춰 학습된 뉴런 사이를 잘라 낼 때 생기는 최적화 어려움(예상 못 한 결과)이다(발견 2).

> "initializing a network with transferred features from almost any number of layers can produce a boost to generalization that lingers even after fine-tuning to the target dataset." (Abstract)

옮겨 온 층으로 시작하면, 몇 개 층을 옮기든 **미세 조정 뒤에도 남는** 일반화 이득이 있다(발견 3).

**이 과제와 연결**: ImageNet 1000종에는 집고양이 종류가 5개(tabby, tiger cat, Persian cat, Siamese cat, Egyptian cat) 들어 있어, 고양이 품종 분류는 "비슷한 문제"다. 그래서 몸통을 모두 얼린 LP만으로도 K=40에서 Test 0.834가 나왔다. 처음부터 학습(Scratch)한 0.531보다 30%p 높다. 본 실험(실행 1회)에서 데이터가 10장 이상이면 미세 조정한 쪽이 더 좋아 보였지만, [증강을 맞춘 재실험](#재실험-lp에도-같은-증강을-넣으면)에서는 LP-aug와 FT가 비슷했다. 발견 3은 "미세 조정이 처음부터 학습보다 낫다"는 것이지 "미세 조정이 얼린 특징보다 낫다"는 것이 아니므로, 이 재실험 결과와 부딪히지 않는다.

### 전이 학습 전략: 얼린 특징 위의 분류기부터 미세 조정까지

**이 방법은 어디서 왔나** (원 논문에서: DeCAF·Razavian 외 2014, R-CNN 2014, Alain & Bengio 2016, ULMFiT 2018, Kornblith 외 2019, He 외 2019, Kumar 외 2022).

[네 전략](#네-전략은-무엇인가)(LP, FT-layer4, FT-full, Scratch)과 재실험의 LP-aug가 각각 어느 연구에서 나왔고, 그 연구들이 무엇을 쟀는지 정리했다. 아래 논문 8편은 모두 arXiv PDF에서 글자를 뽑아 인용문을 대조했다. 이 과제는 **고양이 6품종, 클래스당 Train 5\~40장, Test도 같은 분포**에서 잰 작은 실험이라, 아래 논문들의 결론(특히 큰 데이터나 분포가 바뀐 Test에 대한 것)을 확인했다고 말할 수는 없다. "같은 방향인가, 다른 조건인가"만 적었다.

**계보에서의 자리** (전이 학습, DeCAF·Razavian 2014, R-CNN 2014): ImageNet에서 배운 몸통을 다른 문제에 가져다 쓴다. 몸통을 얼리고 마지막 분류기만 학습하면 **LP**, 몸통까지 조금 다시 학습하면 **미세 조정(FT)** 이다. 이 과제의 네 전략이 정확히 이 둘과 그 사이다. 바로 앞 단계(손설계 특징 → CNN)는 [앞 문서의 계보](02_cnn_resnet.md#계보-손으로-설계한-특징--cnn--깊은-cnn)에, 다음 단계(few-shot 연구)는 [재실험 뒤의 계보](#계보-few-shot-전용-방법과-단순한-lp)에 있다.

| 이 저장소의 전략 | 가장 가까운 연구 | 그 연구가 한 것 |
|---|---|---|
| LP (얼린 특징 + 선형 분류기, 증강 없음) | Donahue 외 2014 (DeCAF), Kornblith 외 2019 | 사전 학습 신경망의 한 층 출력을 고정된 특징으로 쓰고 로지스틱 회귀·SVM만 학습 |
| LP-aug (얼린 특징 + 증강) | Razavian 외 2014, Kornblith 외 2019 부록 G.2 | 같은 방식에 자르기·회전 같은 증강을 더함 |
| "probe"라는 이름 | Alain & Bengio 2016 | 층마다 선형 분류기를 붙여 특징을 "재는" 도구로 제안 |
| FT-layer4, FT-full | Girshick 외 2014 (R-CNN), Kornblith 외 2019 | 사전 학습 뒤 목표 데이터로 신경망을 다시 학습 |
| 몸통·fc 학습률을 다르게 | Howard & Ruder 2018 (ULMFiT) | 층마다 다른 학습률, 뒤에서부터 차례로 풀기 |
| Scratch | He 외 2019, Kornblith 외 2019 | 사전 학습 없이 같은 구조를 처음부터 학습 |
| (실험하지 않음) LP-FT | Kumar 외 2022 | 먼저 LP로 fc를 맞춘 뒤 전체를 미세 조정 |

#### 얼린 특징 + 선형 분류기 (LP의 뿌리): DeCAF, Razavian 외

**논문**: J. Donahue 외 2014, *DeCAF: A Deep Convolutional Activation Feature for Generic Visual Recognition* (ICML, arXiv 1310.1531). A. S. Razavian, H. Azizpour, J. Sullivan, S. Carlsson 2014, *CNN Features off-the-shelf: an Astounding Baseline for Recognition* (CVPR Workshops, arXiv 1403.6382).

> "We evaluate whether features extracted from the activation of a deep convolutional network trained in a fully supervised fashion on a large, fixed set of object recognition tasks can be re-purposed to novel generic tasks." (DeCAF, Abstract)
>
> "In each evaluation, the classifier, a logistic regression (LogReg) or support vector machine (SVM), is trained on a random set of 30 samples per class" (DeCAF, Section 4.1, Caltech-101)

ImageNet으로 학습한 신경망의 중간 출력을 **고정된 특징**으로 떼어 내 다른 문제에 쓸 수 있는지 잰 연구다. 클래스당 30장으로 로지스틱 회귀나 SVM만 학습했다. 이 저장소의 LP(얼린 몸통의 512차원 출력 + fc 하나 = 다항 로지스틱 회귀, 클래스당 5\~40장)가 같은 구조다.

> "The results are achieved using a linear SVM classifier (or L2 distance in case of retrieval) applied to a feature representation of size 4096 extracted from a layer in the net. The representations are further modified using simple augmentation techniques e.g. jittering." (Razavian 외, Abstract)
>
> "We further augment the training set by adding cropped and rotated samples and doing component-wise power transform and report separate results (CNNaug+SVM)." (Razavian 외, Section 3.1)

같은 "얼린 특징 + 선형 분류기"에 **잘라 낸 사진·회전한 사진을 Train에 더하는** 증강을 넣고 결과를 따로 보고했다(CNNaug+SVM). 얼린 특징에도 증강을 넣을 수 있다는 것은 이미 2014년에 쓰인 방법이고, 이 저장소의 LP-aug가 같은 생각이다. 차이는 방식이다. Razavian 외는 증강한 사진을 Train에 **미리 더해** 두었고(이 저장소의 [규제 비교](06_diagnosis_regularization.md#규제-종류별-설명과-비교-실험)에서 증강 특징 10장을 미리 만든 것과 같다), LP-aug는 매 배치 새로 증강한다.

#### "probe"라는 이름: Alain & Bengio

**논문**: G. Alain, Y. Bengio 2016, *Understanding intermediate layers using linear classifier probes* (arXiv 1610.01644).

> "We use linear classifiers, which we refer to as “probes”, trained entirely independently of the model itself." (Abstract)
>
> "we observe experimentally that the linear separability of features increase monotonically along the depth of the model." (Abstract)

신경망은 그대로 두고 **층마다 선형 분류기("probe", 탐침)를 따로 붙여** 그 층의 특징이 분류에 얼마나 쓸 만한지 재는 도구로 제안했다. 깊은 층일수록 선형 분류기로 가르기 쉬워졌다(Inception v3, ResNet-50). Linear Probing이라는 이름은 여기서 왔지만, 원래는 전이 학습 방법보다 **특징을 재는 온도계**에 가까운 뜻이었다. 뒤의 Kumar 외 2022도 이렇게 적었다.

> "Probing is commonly used but usually for interpretability or assessing feature quality." (Kumar 외 2022, 각주 1)

이 저장소의 LP는 avgpool 뒤 한 곳에만 탐침을 꽂은 셈이다. 깊은 층의 특징이 선형으로 잘 갈린다는 관찰은 LP가 fc 하나로 K=40에서 0.834를 낸 것과 같은 방향이다.

#### 사전 학습 후 미세 조정 (FT의 뿌리): R-CNN

**논문**: R. Girshick, J. Donahue, T. Darrell, J. Malik 2014, *Rich feature hierarchies for accurate object detection and semantic segmentation* (CVPR, arXiv 1311.2524).

> "when labeled training data is scarce, supervised pre-training for an auxiliary task, followed by domain-specific fine-tuning, yields a significant performance boost." (Abstract)

정답이 달린 데이터가 적을 때, **데이터가 많은 다른 문제(ImageNet 분류)로 먼저 학습하고 목표 문제(물체 검출)로 다시 미세 조정**하면 성능이 크게 오른다는 것을 보였다. 이 "사전 학습 → 미세 조정" 순서가 이 저장소의 FT-layer4, FT-full이다. 이 논문의 목표 문제는 검출이고 이 저장소는 분류라 숫자는 비교할 수 없다.

#### 층마다 다른 학습률, 뒤에서부터 풀기: ULMFiT

**논문**: J. Howard, S. Ruder 2018, *Universal Language Model Fine-tuning for Text Classification* (ACL, arXiv 1801.06146).

> "As different layers capture different types of information (Yosinski et al., 2014), they should be fine-tuned to different extents." (Section 3.2, discriminative fine-tuning)
>
> "Rather than fine-tuning all layers at once, which risks catastrophic forgetting, we propose to gradually unfreeze the model starting from the last layer as this contains the least general knowledge (Yosinski et al., 2014)" (Section 3.3, gradual unfreezing)

층마다 담긴 정보가 다르니 **층마다 학습률을 다르게** 하고(discriminative fine-tuning), 한꺼번에 다 풀면 사전 학습한 내용을 잊을 수 있으니 **마지막 층부터 하나씩 푼다**(gradual unfreezing). 텍스트 분류(언어 모델) 논문이지만 근거로 Yosinski 외 2014를 들었다.

**이 과제와 연결**: 이 저장소가 몸통(1e-4, 3e-4)과 fc(3e-3)에 학습률을 다르게 준 것은 discriminative fine-tuning을 두 묶음으로 단순하게 한 것에 해당한다. FT-layer4는 "뒤에서부터 풀기"를 layer4에서 멈춘 상태와 모양이 같지만, 이 저장소는 단계적으로 풀지 않고 처음부터 그 범위를 한 번에 학습한다. 논문은 마지막 층 학습률을 먼저 정하고 아래 층마다 2.6으로 나눈 값을 썼다고 적었지만, 이 저장소의 값은 그 규칙을 따르지 않았다([학습률 근거는 기록 없음](#네-전략은-무엇인가)).

#### 세 방식을 한 번에 비교: Kornblith 외

**논문**: S. Kornblith, J. Shlens, Q. V. Le 2019, *Do Better ImageNet Models Transfer Better?* (CVPR, arXiv 1805.08974). ImageNet 모델 16개 × 데이터 12개(Oxford-IIIT Pets 포함)에서 (1) 얼린 끝에서 두 번째 층 특징 + 로지스틱 회귀, (2) 미세 조정, (3) 처음부터 학습을 비교했다.

> "training an L2-regularized logistic regression classifier on penultimate layer activations using L-BFGS [50] without data augmentation." (Section 4.1)

본문의 "얼린 특징" 실험은 **증강 없이** 했다. 이 저장소의 본 실험 LP와 같은 조건이다.

> "Fine-tuning improved performance over logistic regression in 179 out of 192 dataset and model combinations" (Section 4.3)
>
> "Fine-tuning remained clearly superior to logistic regression with data augmentation, achieving better results for 188/192 dataset/model pairs" (Appendix G.2)
>
> "Data augmentation gave a slight improvement in average log odds (1.35 vs. 1.32)" (Appendix G.2)

**전체 데이터**를 쓰면 미세 조정이 거의 항상 이겼고, 로지스틱 회귀에 증강을 넣어도(부록 G.2, LP-aug와 같은 생각) 조금 좋아질 뿐 미세 조정이 여전히 192개 중 188개에서 이겼다.

> "When data is sparse (47-800 total examples), logistic regression is a strong baseline, achieving accuracy comparable to or better than fine-tuning." (Section 4.7)

하지만 **데이터가 적을 때(전체 47\~800장)는 로지스틱 회귀가 미세 조정과 비슷하거나 더 나았다.** 이 저장소의 Train은 6품종 × 5\~40장 = 30\~240장이라 이 범위의 아래쪽이다.

> "Most of the cat and dog breeds present in Oxford-IIIT Pets correspond directly to ImageNet classes" (Section 4.5)

**이 과제와 연결**
- 재실험에서 LP-aug가 K=10에서 FT와 비슷하고 K=5에서는 LP가 FT보다 나았던 것은 Section 4.7의 "데이터가 적으면 로지스틱 회귀가 강한 기준선"과 같은 방향이다. 데이터가 많아지면 미세 조정이 앞선다는 이 논문의 결과는, 클래스당 최대 40장인 이 저장소에서 확인할 수 없다.
- 증강의 효과는 크기가 다르다. 이 논문은 전체 데이터에서 증강이 로지스틱 회귀를 "조금"만 올렸다고 했고, 이 저장소에서는 K=10, 20에서 +3%p 넘게 올렸다. Train이 30\~240장으로 훨씬 적어 증강의 몫이 커졌을 수 있지만, 이 저장소는 그 원인을 따로 재지 않았다.
- Pets의 품종 대부분이 ImageNet 클래스와 바로 대응된다는 점은 [Yosinski 절](#전이-학습-앞쪽-층은-어디에나-쓸모-있다)의 "비슷한 문제" 설명과 같다. 얼린 특징만으로도 잘 되는 이유 중 하나다.

#### 처음부터 학습은 언제 따라오나: He 외 2019

**논문**: K. He, R. Girshick, P. Dollár 2019, *Rethinking ImageNet Pre-training* (ICCV, arXiv 1811.08883). COCO 물체 검출에서 사전 학습 없이 처음부터 학습한 모델을 충분히 오래 학습시켜 비교했다.

> "ImageNet pre-training speeds up convergence early in training, but does not necessarily provide regularization or improve final target task accuracy." (Abstract)
>
> "Training from scratch requires more iterations to sufficiently converge." (Section 6)
>
> "ImageNet pre-training does not necessarily help reduce overfitting unless we enter a very small data regime." (Section 6)

데이터가 충분하고 오래 학습하면 처음부터 학습해도 사전 학습과 비슷해진다. 사전 학습의 확실한 이득은 **빨리 수렴한다는 것**과, **데이터가 아주 적을 때** 과적합을 줄인다는 것이다. 논문에서는 COCO 1만 장까지는 처음부터 학습도 사전 학습과 비슷했지만(25.9 vs 26.0 AP), 3,500장에서는 9.3 vs 16.0 AP로 크게 뒤졌다. 무너지는 지점은 3,500\~1만 장 사이였다(Section 5.2).

**이 과제와 연결**: 이 저장소의 Scratch(K=10 0.348, K=40 0.531)는 Train 60\~240장으로 논문이 말한 "아주 적은 데이터" 쪽이라, 사전 학습 모델보다 크게 낮은 것은 이 논문과 맞는다. 또 Scratch는 40 epoch만 학습했다. 논문의 "처음부터 학습은 더 오래 학습해야 수렴한다"를 생각하면 이 Scratch는 덜 학습되었을 수 있고, 그래서 이 저장소의 Scratch 숫자는 "사전 학습 없이 같은 예산을 썼을 때"로 읽어야 한다. 이 논문은 검출 문제라 숫자를 직접 비교할 수는 없다.

#### LP와 FT의 다른 면: Kumar 외 2022

**논문**: A. Kumar, A. Raghunathan, R. Jones, T. Ma, P. Liang 2022, *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution* (ICLR, arXiv 2202.10054).

> "two popular methods are full fine-tuning (updating all the model parameters) and linear probing (updating only the last linear layer—the “head”)." (Abstract)
>
> "fine-tuning can achieve worse accuracy than linear probing out-of-distribution (OOD) when the pretrained features are good and the distribution shift is large." (Abstract)
>
> "This suggests a simple two-step strategy of first linear-probing to find a good head and then full fine-tuning (LP-FT)." (Section 1)

전체 미세 조정(FT-full)과 Linear Probing(LP)을 이 이름 그대로 정의하고 비교했다. Train과 같은 분포의 Test(ID)에서는 미세 조정이 평균 2% 높았지만, **분포가 크게 바뀐 Test(OOD)에서는 7% 낮았다**(Abstract, 데이터 10개). 무작위 fc로 시작해 몸통까지 함께 학습하면, fc가 맞춰지는 동안 몸통의 특징이 Train 쪽으로 **뒤틀린다(distort)** 는 설명이다. 그래서 **먼저 LP로 fc를 맞춘 뒤 전체를 미세 조정하는 LP-FT**를 제안했다.

**이 과제와 연결**
- 이 저장소의 Test는 Train과 같은 Oxford-IIIT Pet 사진(같은 분포, ID)이다. OOD 성능은 재지 않았으므로 이 논문의 핵심 결과(OOD에서 FT가 LP보다 나쁨)는 확인할 수 없다.
- ID에서 "미세 조정이 2% 높다"는 이 논문의 평균과 달리, 이 저장소에서는 K=10에서 LP-aug와 FT가 비슷했다. 이 논문은 데이터 전체를 썼고 이 저장소는 클래스당 10장이라 조건이 다르다.
- 이 저장소의 FT는 무작위 fc에서 시작한다. LP-FT(LP로 학습한 fc에서 FT-full을 시작)는 이 저장소에서 바로 해 볼 수 있는 다음 실험이지만 **하지 않았다**.

### He 초기화: 처음부터 학습할 때의 시작값

**이 방법은 어디서 왔나** (원 논문에서: He 외 2015). Scratch가 "무작위 가중치"에서 시작할 때, 그 무작위 값을 어떤 크기로 뽑을지 정하는 규칙이다.

**논문**: K. He, X. Zhang, S. Ren, J. Sun 2015, *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* (ICCV, arXiv 1502.01852).

- 무작위 시작값이 너무 작으면 층을 지날 때마다 신호가 줄어 사라지고, 너무 크면 계속 커진다. ReLU는 음수를 0으로 자르므로 신호의 절반쯤을 버린다. 논문은 이것을 보정해 가중치를 평균 0, 표준편차 √(2/n)인 정규 분포에서 뽑자고 했다(n은 필터 하나가 보는 입력 수, 예: 3 × 3 × 64).
- 역전파 쪽을 기준으로 n을 출력 쪽 수(필터 크기 × 출력 채널)로 잡아도 된다고 했다. torchvision ResNet은 이 방식(`kaiming_normal_(mode="fan_out", nonlinearity="relu")`)으로 합성곱 가중치를 초기화한다.

**원문에서**

> "we derive a robust initialization method that particularly considers the rectifier nonlinearities. This method enables us to train extremely deep rectified models directly from scratch" (Abstract)
>
> "A proper initialization method should avoid reducing or magnifying the magnitudes of input signals exponentially." (Section 2.2)

ReLU에 맞춘 초기화로 아주 깊은 신경망도 **처음부터** 학습할 수 있다. 좋은 초기화는 층을 지날 때 신호가 지수적으로 줄거나 커지지 않게 하는 것이다.

**이 과제와 연결 (숫자로)**: Scratch는 `resnet18(weights=None)`이라 torchvision이 이 방식으로 시작값을 정한다(새로 붙인 fc만 PyTorch `nn.Linear` 기본값). conv1(7×7, 출력 64채널)은 n = 7 × 7 × 64 = 3,136이라 표준편차 √(2 ÷ 3,136) ≈ 0.0253, layer1의 3×3 합성곱(출력 64채널)은 √(2 ÷ 576) ≈ 0.0589다. 시작값이 안정적이어도 Scratch는 K=40에서 Test 0.531에 그쳤다. 좋은 초기화는 학습이 시작되게 할 뿐, 사진 240장으로 1,118만 개를 맞춰야 하는 데이터 부족을 메워 주지는 않는다.

## 실험 설정과 결과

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

- 이 표는 **조건별로 한 번씩만 돌린 결과(seed 42)** 다. 이 표만 보면 K=5에서는 LP가, K≥10에서는 몸통까지 푸는 쪽이 낫다. 하지만 **이 표의 LP에는 데이터 증강이 없다**(위 [네 전략](#네-전략은-무엇인가) 표). 아래 재실험에서 증강을 맞추고 시드를 늘리자 K=10 이상의 결론이 달라졌다.
- 오차 분석 모델은 K=40에서 **Validation 정확도가 가장 높은 FT-layer4**(0.880)로 골랐다. Test는 FT-full이 0.002 높지만 Test로 모델을 고르지 않는다.

### Adam과 AdamW를 숫자로

**Adam과 AdamW (숫자로 먼저)**: 이 저장소는 가중치를 Adam(트랙 B)과 AdamW(트랙 A)로 움직인다.
- Adam은 파라미터마다 기울기의 이동 평균 m과 기울기 제곱의 이동 평균 v를 기억한다. m ← 0.9m + 0.1g, v ← 0.999v + 0.001g²이고, 처음에 0에서 시작한 치우침을 m̂ = m ÷ (1 − 0.9ᵗ), v̂ = v ÷ (1 − 0.999ᵗ)로 고친 뒤 **w ← w − 학습률 × m̂ ÷ (√v̂ + ε)** 로 움직인다.
- 학습률 0.001, 첫 기울기 g = 0.5: m = 0.05, v = 0.00025 → m̂ = 0.05 ÷ 0.1 = 0.5, v̂ = 0.00025 ÷ 0.001 = 0.25 → 걸음 = 0.001 × 0.5 ÷ √0.25 = **0.001**.
- 둘째 기울기 g = 0.1: m = 0.055, v = 0.00025975 → m̂ = 0.055 ÷ 0.19 = 0.2895, v̂ = 0.00025975 ÷ 0.001999 = 0.1299 → 걸음 = 0.001 × 0.2895 ÷ 0.3605 = **0.000803**. 두 걸음 합 0.001803은 PyTorch `torch.optim.Adam`과 같다.
- 기울기를 100배(50, 10)로 바꿔도 m̂과 √v̂이 똑같이 100배가 되어 걸음은 그대로다. 같은 학습률의 보통 경사 하강법이면 0.5와 50의 걸음이 100배 차이 난다. Adam의 걸음 크기는 대략 학습률을 넘지 않는다.
- **AdamW**: Adam에 L2를 그냥 더하면 벌점의 기울기 λw도 √v̂로 나뉜다. w = 1, λ = 0.01, 학습률 0.001일 때 기울기가 늘 10 근처인 가중치는 0.001 × 0.01 ÷ 10 = 0.000001씩, 0.1 근처인 가중치는 ÷ 0.1이라 0.0001씩 줄어 100배 차이가 난다. AdamW는 감소를 따로 떼어 w ← w − 학습률 × λ × w로 둘 다 0.00001씩 줄인다. 원 논문 발췌는 [원 논문 발췌](#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기)에 있다.

### Adam: 파라미터마다 걸음 크기를 맞추는 최적화

**이 방법은 어디서 왔나** (원 논문에서: Kingma & Ba 2015). 위 공통 설정의 AdamW는 Adam을 고친 것이라 Adam부터 본다. Adam은 트랙 B 모든 모델과 [규제 비교 실험](06_diagnosis_regularization.md#비교-실험)의 최적화 방법이기도 하다.

**논문**: D. P. Kingma, J. Ba 2015, *Adam: A Method for Stochastic Optimization* (ICLR, arXiv 1412.6980). 인용은 arXiv v9 기준이다.

- 파라미터마다 기울기의 이동 평균 m(1차 모멘트)과 기울기 제곱의 이동 평균 v(2차 모멘트)를 저장하고, 걸음 = 학습률 × m̂ ÷ (√v̂ + ε)만큼 움직인다. m̂, v̂는 m, v가 0에서 시작해 생기는 치우침을 1 − βᵗ로 나눠 고친 값이다.
- 이름은 adaptive moment estimation에서 왔다. 드문드문한 기울기에 강한 AdaGrad와, 목표가 바뀌는 상황에 강한 RMSProp의 장점을 합치려 했다.
- 논문이 권한 기본값(α = 0.001, β1 = 0.9, β2 = 0.999, ε = 10⁻⁸)이 PyTorch `torch.optim.Adam`의 기본값과 같다.

**원문에서**

> "The method computes individual adaptive learning rates for different parameters from estimates of first and second moments of the gradients; the name Adam is derived from adaptive moment estimation." (Section 1)

기울기의 1차·2차 모멘트(평균과 제곱 평균)를 추정해 **파라미터마다 다른 학습률**을 정한다.

> "The effective magnitude of the steps taken in parameter space at each timestep are approximately bounded by the stepsize setting α" (Section 2.1)

한 걸음의 크기는 대략 학습률 α를 넘지 않는다.

> "Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ε = 10⁻⁸." (Algorithm 1)

**이 과제와 연결 (숫자로)**: 트랙 B의 모든 모델은 Adam(학습률 1e-3, 논문 기본값)이고, 규제 비교 실험은 Adam·AdamW(학습률 0.003)다. 첫 걸음에서는 m̂ = g, v̂ = g²이라 m̂ ÷ √v̂ = ±1이 되어, 기울기가 0.5든 50이든 정확히 학습률(0.001)만큼 움직인다. PyTorch로 기울기 0.5, 0.1을 차례로 넣은 경우와 그 100배(50, 10)를 넣은 경우의 두 걸음 합은 모두 0.001803으로 같았다. 걸음 크기를 기울기의 절대 크기가 아니라 **방향이 얼마나 꾸준한지**가 정한다. 계산 과정은 [편향과 분산을 가르는 방법](06_diagnosis_regularization.md#편향과-분산을-가르는-방법)에 있다.

### AdamW와 Cosine 학습률: 가중치 감소를 기울기와 떼어 놓기

**이 방법은 어디서 왔나** (원 논문에서: Loshchilov & Hutter 2019, 2017). 위 공통 설정의 "AdamW(weight decay 1e-4), Cosine 학습률 감소"가 이 두 논문에서 왔다.

**논문**: I. Loshchilov, F. Hutter 2019, *Decoupled Weight Decay Regularization* (ICLR, arXiv 1711.05101). 같은 저자 2017, *SGDR: Stochastic Gradient Descent with Warm Restarts* (ICLR, arXiv 1608.03983).

- SGD에서는 L2 규제(손실에 (λ/2)Σw²를 더하기)와 weight decay(매 걸음 w를 일정 비율로 줄이기)가 같지만, Adam에서는 다르다. L2 항의 기울기 λw도 Adam이 √v̂로 나누므로, 기울기가 컸던 가중치일수록 덜 줄어든다.
- 해법(AdamW): 가중치 감소를 기울기 갱신에서 떼어 w ← w − η·λ·w를 따로 한다. 논문은 이것으로 Adam의 일반화가 좋아져 이미지 분류(CIFAR-10 등)에서 Test 오류가 상대적으로 15% 줄었다고 보고했다.
- SGDR은 학습률을 코사인 곡선을 따라 최댓값에서 최솟값까지 줄이고, 주기마다 다시 올리는(warm restart) 방법이다. 이 저장소는 다시 올리지 않고 한 주기만 쓴다(`CosineAnnealingLR(T_max=epochs)`, epoch마다 한 번 줄임).

**원문에서**

> "L2 regularization and weight decay regularization are equivalent for standard stochastic gradient descent (when rescaled by the learning rate), but as we demonstrate this is not the case for adaptive gradient algorithms, such as Adam." (Abstract)
>
> "In particular, when combined with adaptive gradients, L2 regularization leads to weights with large historic parameter and/or gradient amplitudes being regularized less than they would be when using weight decay." (Section 1)

L2 규제와 weight decay는 보통의 SGD에서는 같지만 Adam 같은 적응형 방법에서는 다르다. Adam에서 L2를 쓰면, 과거에 값이나 기울기가 컸던 가중치가 weight decay를 쓸 때보다 **덜 규제된다**.

> "Within the i-th run, we decay the learning rate with a cosine annealing for each batch as follows" (SGDR, Section 3)

**Cosine 학습률을 숫자로**: FT-layer4의 fc는 학습률 0.003에서 시작해 20 epoch 동안 아래처럼 줄었다(PyTorch `CosineAnnealingLR(T_max=20)`로 직접 계산).

| epoch | 1 | 2 | 6 | 11 | 16 | 20 |
|---|---|---|---|---|---|---|
| 학습률 | 0.003 | 0.00298 | 0.00256 | 0.0015 | 0.00044 | 0.0000185 |

- 처음 몇 epoch는 거의 그대로이고, 가운데(11번째)에서 정확히 절반, 마지막에는 거의 0이다.
- 직선으로 줄이면 epoch마다 같은 양(0.003 ÷ 20 = 0.00015)씩 줄지만, 코사인은 처음과 끝에서 천천히, 가운데서 빠르게 줄인다. 처음에는 큰 걸음으로 빨리 내려가고, 끝에서는 작은 걸음으로 최저점 근처를 조심스럽게 다듬는 셈이다.
- 식으로 쓰면, e번 줄인 뒤의 학습률은 처음 학습률 × (1 + cos(π × e ÷ T)) ÷ 2다(이 저장소는 최솟값 0, T = epoch 수). 11번째 epoch는 10번 줄인 뒤라 e = 10이고, cos(π × 10 ÷ 20) = cos(π/2) = 0이므로 0.003 × (1 + 0) ÷ 2 = 0.0015다.
- 몸통(학습률 3e-4)도 같은 비율로 줄어 11번째 epoch에 0.00015가 된다.

**이 과제와 연결 (숫자로)**: 두 가중치 A, B가 모두 w = 1이고 λ = 0.01, 학습률 0.001이며, A의 기울기는 늘 10 근처, B는 0.1 근처라고 하자. Adam + L2에서 감소 몫은 대략 0.001 × (0.01 × 1) ÷ √v̂라서 A는 ÷ 10으로 0.000001, B는 ÷ 0.1로 0.0001이다. 같은 λ인데 100배 차이가 난다. AdamW에서는 둘 다 0.001 × 0.01 × 1 = 0.00001로 같다. 트랙 A의 모든 실험은 AdamW(weight decay 1e-4)다. [규제 비교 실험](06_diagnosis_regularization.md#비교-실험)에서 Validation으로 고른 세기끼리 비교하면 AdamW(K=10 +0.57 ± 0.35%p, K=40 +0.17 ± 0.12%p)가 L2(Adam)(−0.20 ± 0.15, +0.00 ± 0.05%p)보다 조금 높았지만, 표준오차의 2배 안이라 논문의 개선을 이 실험으로 확인했다고 말할 수는 없다.

## 재실험: LP에도 같은 증강을 넣으면

> 코드: [src/lp_augment_experiment.py](../src/lp_augment_experiment.py) · 로그: [logs/lp_augment_experiment.log](../logs/lp_augment_experiment.log) · 결과: [results/lp_augment_experiment.json](../results/lp_augment_experiment.json)

**왜 다시 했나**: 위 [실험 설정과 결과](#실험-설정과-결과)의 표에서 FT는 매 배치 증강한 사진(무작위 자르기·좌우 뒤집기)으로 배우고, LP는 증강 없는 사진의 특징으로만 배운다. 그래서 "LP vs FT"의 차이에 "증강 있음 vs 없음"이 섞여 있다. 게다가 실행 1회의 결과라 시드에 따른 흔들림을 모른다.

**설정**
- **LP-aug**: 몸통은 LP처럼 얼린다(평가 모드, 기울기 계산 안 함). 대신 특징을 캐시하지 않고, 매 배치 FT와 **같은 증강**(`train_transform`)을 거친 사진을 몸통에 통과시켜 fc만 학습한다. 학습률 3e-3, 60 epoch, AdamW(weight decay 1e-4), 배치 16, Cosine, Validation Loss 최저 epoch로 되돌리기는 LP와 같다.
- **LP**: 위 [본 실험 표](#실험-설정과-결과)와 같은 방식(증강 없음)을 같은 시드로 다시 돌렸다. 본 실험의 `run()`을 그대로 쓰며, seed 42로 돌리면 그 표의 K=10 LP 0.729가 그대로 나오는 것을 확인했다.
- 시드 3개(0, 1, 2) × K 4개 × 2가지 = 24회. 결론이 갈리는 K=10에서는 FT-layer4, FT-full도 같은 시드 3개로 다시 돌렸다(6회). 모두 30회, 약 54분(Intel i9 CPU).
- Train/Validation/Test 사진은 본 실험과 같다(표본 seed 42 고정). 시드는 초기값·미니배치 순서·증강만 바꾼다. 본 실험의 결과·로그·그림은 바뀌지 않았다(실행 전후 파일 체크섬이 같다).

**Test 정확도 (시드 3개 평균 ± 표준오차)**

| K | LP | LP-aug | LP-aug − LP (같은 시드끼리) | FT-layer4 | FT-full |
|---|---|---|---|---|---|
| 5 | 0.656 ± 0.008 | 0.672 ± 0.016 | +1.62 ± 1.10%p | (0.578, 실행 1회) | (0.583, 실행 1회) |
| 10 | 0.733 ± 0.007 | **0.764 ± 0.008** | **+3.18 ± 0.10%p** | 0.755 ± 0.002 | 0.747 ± 0.016 |
| 20 | 0.790 ± 0.004 | **0.827 ± 0.002** | **+3.74 ± 0.39%p** | (0.814, 실행 1회) | (0.827, 실행 1회) |
| 40 | 0.846 ± 0.004 | 0.851 ± 0.005 | +0.50 ± 0.26%p | (0.844, 실행 1회) | (0.846, 실행 1회) |

괄호 안은 위 본 실험(seed 42)의 숫자다. 표준오차는 표준편차 ÷ √3이다.

![LP vs LP-aug vs FT](../figures/pet_lp_augment.png)

**K=10, 같은 시드끼리의 차이** (시드 0, 1, 2)

| 비교 | 시드별 차이 | 평균 ± 표준오차 |
|---|---|---|
| FT-layer4 − LP | +2.01, +1.51, +3.18%p | +2.23 ± 0.50%p |
| FT-full − LP | +4.02, 0.00, +0.34%p | +1.45 ± 1.29%p |
| LP-aug − FT-layer4 | +1.17, +1.84, −0.17%p | +0.95 ± 0.59%p |
| LP-aug − FT-full | −0.84, +3.35, +2.68%p | +1.73 ± 1.30%p |

**결과에서 배운 것**
- **증강만 넣어도 LP가 K=10, 20에서 3%p 넘게 오른다.** 시드 3개 모두 같은 방향이다(K=10: +3.0\~+3.4%p, K=20: +3.0\~+4.4%p). [규제 비교](06_diagnosis_regularization.md#규제-종류별-설명과-비교-실험)에서 미리 만든 증강 특징 10장으로 잰 +2.61 ± 0.37%p(K=10)와도 맞는다. K=40에서는 +0.5%p로 작아진다.
- **증강을 맞추면 K=10에서 LP와 FT의 차이가 사라진다.** 증강 없는 LP보다는 FT-layer4가 +2.2%p 높지만(시드 3개 모두 FT 쪽), LP-aug는 FT-layer4보다 +0.95 ± 0.59%p, FT-full보다 +1.73 ± 1.30%p 높았다. 둘 다 표준오차의 2배 안이라 "LP-aug가 낫다"가 아니라 **"비슷하다"** 가 정직한 결론이다.
- **본 실험의 K=10 FT-full 0.772는 좋은 쪽으로 나온 한 번이었다.** 같은 설정을 시드 3개로 돌리면 0.777, 0.742, 0.722(평균 0.747)였다. FT-full은 시드에 따라 5.5%p까지 흔들려 네 방식 중 가장 불안정했다.
- **K=20, 40에서도 LP-aug(0.827, 0.851)는 FT의 실행 1회 결과(0.814\~0.827, 0.844\~0.846)와 같거나 조금 높다.** 다만 이 K에서 FT는 한 번씩만 돌려서 FT가 진짜 낮은지는 말할 수 없다.
- **고친 결론**: "K≥10에서는 몸통까지 푸는 쪽이 낫다"는 **증강 유무의 차이를 FT의 효과로 잘못 읽은 것**에 가까웠다. 이 데이터(고양이 6품종, 클래스당 5\~40장)에서는 **증강을 넣은 LP가 FT와 비슷한 정확도를 내면서 학습 파라미터는 3,078개, 학습 시간은 FT-full의 약 4분의 1**(K=10, 시드 3개 합계 약 238초 vs 1,039초)이다. K=5에서 LP가 FT보다 낫다는 결론은 그대로다(LP 시드 3개 0.647\~0.672 모두 FT 실행 1회 0.578, 0.583보다 높다).

**남은 불확실성**
- 시드는 3개뿐이고, FT는 K=10에서만 여러 시드로 돌렸다.
- 모든 시드가 같은 Train 사진을 쓴다. 다른 사진 30\~240장을 뽑았을 때의 흔들림은 재지 않았다. Test 597장 자체도 표본이라 정확도 0.75 근처에서 ±1.8%p쯤 흔들린다.
- **FT의 학습률·epoch는 조정하지 않았다**(위 [학습 범위 표](#실험-설정과-결과)의 값을 손으로 정했다). FT를 조정하면 FT가 더 좋아질 수 있다. 이 재실험이 보여 준 것은 "지금 설정의 FT가 증강한 LP보다 낫다는 근거는 없다"까지다.
- 본 실험 표의 숫자와 오차 분석(K=40 FT-layer4)은 바꾸지 않았다.

### 계보: few-shot 전용 방법과 단순한 LP

위 재실험의 결론(증강을 넣은 LP가 FT와 비슷하다)은 few-shot 연구의 흐름에서도 나온 이야기다.

**few-shot 전용 방법 (ProtoNet 2017) → "좋은 특징이면 단순해도 된다" (Chen 외 2019, Tian 외 2020)**: 클래스마다 몇 장뿐일 때를 위해 "여러 작은 문제를 풀며 배우는 법을 배우는"(메타 학습) 방법들이 나왔다. ProtoNet은 클래스마다 특징의 평균(프로토타입)을 구하고 가장 가까운 평균으로 분류한다. 그런데 뒤 연구들이 공정하게 다시 재 보니, **얼린 특징 위에 새 분류기만 학습하는 단순한 방법(= 이 과제의 LP)** 이 메타 학습과 비슷하거나 더 나았다.

**ProtoNet의 "가장 가까운 평균"을 숫자로** (설명을 위해 만든 숫자): 품종 2개, 특징 2개짜리라고 하자. 벵갈 사진 2장의 특징이 (1, 4), (3, 2)면 벵갈의 평균(프로토타입)은 ((1 + 3) ÷ 2, (4 + 2) ÷ 2) = (2, 3)이다. 랙돌 사진 2장이 (6, 1), (8, 3)이면 평균은 (7, 2)다. 새 사진의 특징이 (3, 3)이면 벵갈 평균까지 거리는 √((3 − 2)² + (3 − 3)²) = 1, 랙돌 평균까지는 √((3 − 7)² + (3 − 2)²) = √17 ≈ 4.12라서 더 가까운 벵갈로 답한다. 새 품종을 더할 때는 그 품종 사진 몇 장의 평균만 구하면 되고 다시 학습할 것이 없다. 이 과제의 LP는 평균 대신 fc(가중치 3,078개)를 학습한다는 점이 다르다.

**원문에서 확인한 핵심 문장** (PDF에서 글자를 뽑아 대조. 쪽은 PDF 쪽)

> "We take a class's prototype to be the mean of its support set in the embedding space." (Snell 외 2017, ProtoNet, Section 1, p. 1)

클래스의 대표(프로토타입)는 그 클래스 사진 몇 장의 특징 평균이다.

> "we fix the pre-trained network parameter θ in our feature extractor fθ and train a new classifier" (Chen 외 2019, Section 3.1, p. 4)

Chen 외의 "Baseline"은 사전 학습한 몸통을 얼리고 새 분류기만 학습한다. 이 과제의 LP와 같은 방식이고, 몸통도 같은 ResNet-18이다.

> "a simple baseline: learning a supervised or self-supervised representation on the meta-training set, followed by training a linear classifier on top of this representation, outperforms state-of-the-art few-shot learning methods." (Tian 외 2020, Abstract, p. 1)

좋은 특징을 먼저 배우고 그 위에 선형 분류기만 학습하는 단순한 방법이 최신 few-shot 방법보다 나았다.

**숫자로 본 흐름 (3): few-shot 벤치마크에서 "단순한 LP"의 자리** (5개 클래스 중 고르기, 클래스당 5장. 정확도, ± 는 95% 신뢰구간)

| 방법 | 종류 | miniImageNet 5-way 5-shot | 출처 |
|---|---|---|---|
| ProtoNet (4층 CNN) | 메타 학습 | 68.20 ± 0.66% | ProtoNet 논문 Table 2, p. 6 |
| MetaOptNet (ResNet-12) | 메타 학습 | 78.63 ± 0.46% | Tian 외 Table 1, p. 5 |
| Tian 외 "simple" (ResNet-12, 얼린 특징 + 로지스틱 회귀) | **LP와 같은 방식** | 79.64 ± 0.44% | Tian 외 Table 1, p. 5 |

| 방법 (ResNet-18, miniImageNet으로 사전 학습 → 새 품종 사진 CUB-200에서 5-shot) | 정확도 | 출처 |
|---|---|---|
| Baseline (얼린 몸통 + 새 분류기 = **LP**) | **65.57 ± 0.70%** | Chen 외 Table 3, p. 9 |
| ProtoNet | 62.02 ± 0.70% | Chen 외 Table 3, p. 9 |
| MAML | 51.34 ± 0.72% | Chen 외 Table 3, p. 9 |

Chen 외의 두 번째 표는 이 과제와 조건이 가장 가깝다(ResNet-18, 사전 학습 데이터와 다른 세밀한 품종 분류, 5-shot). 거기서도 LP 방식이 메타 학습보다 나았다.

**이 과제의 결과와의 연결**

- **K=5에서 LP가 앞선 것(0.621 vs FT 0.578·0.583)** 과 **증강을 맞추자 K=10에서 LP-aug 0.764 ≈ FT 0.747\~0.755** 였던 것은 Chen 외·Tian 외의 "좋은 사전 학습 특징 + 선형 분류기면 충분하다"와 같은 방향이다([재실험](#재실험-lp에도-같은-증강을-넣으면)). 사진이 적을수록 최대 1,118만 개 파라미터를 움직이는 FT보다 3,078개만 학습하는 LP가 덜 흔들린다.

**이 과제의 한계를 푸는 후속 방법** (대표 모델과 정직한 한계)

| 이 과제의 한계 (숫자) | 후속 방법 | 무엇이 바뀌나 | 정직한 한계 |
|---|---|---|---|
| 클래스가 자주 바뀌는 상황 (이 과제는 해당 없음) | **ProtoNet** 등 메타 학습 | 새 클래스를 다시 학습 없이 평균 특징만으로 추가 | 같은 몸통에서는 LP와 비슷하거나 낮았다(Chen 외, Tian 외) |

---

[← 이전: CNN과 ResNet18](02_cnn_resnet.md) · [README](../README.md) · [다음: 오차 분석과 개선 (트랙 A) →](04_error_analysis.md)
