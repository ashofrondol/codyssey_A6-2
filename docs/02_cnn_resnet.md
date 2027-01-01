# CNN과 ResNet18

합성곱·풀링·BatchNorm·잔차 연결이 각각 무엇을 계산하는지, ResNet18이 사진 한 장을 어떤 순서로 처리하는지 알 수 있다. 데이터와 구조의 원 논문도 함께 정리했다.

[← 이전: 성능 개선 사이클과 기초 개념](01_basics.md) · [README](../README.md) · [다음: 전이 학습과 미세 조정 (트랙 A) →](03_transfer_learning.md)

## 목차

- [CNN이 하는 일](#cnn이-하는-일)
- [합성곱은 어떻게 계산하나](#합성곱은-어떻게-계산하나)
- [출력 크기: stride와 padding](#출력-크기-stride와-padding)
- [수용 영역: 깊을수록 넓게 본다](#수용-영역-깊을수록-넓게-본다)
- [풀링: 크기를 줄이는 층](#풀링-크기를-줄이는-층)
- [BatchNorm: 층마다 값의 범위를 맞춘다](#batchnorm-층마다-값의-범위를-맞춘다)
- [잔차 연결(지름길): 깊어도 학습되게](#잔차-연결지름길-깊어도-학습되게)
- [ResNet18 전체 흐름 한 줄 요약](#resnet18-전체-흐름-한-줄-요약)
- [층별 역할: ResNet18이 사진을 처리하는 순서](#층별-역할-resnet18이-사진을-처리하는-순서)
- [사전 학습 모델의 입력 규격](#사전-학습-모델의-입력-규격)
- [CNN: 같은 필터를 위치마다 다시 쓰는 신경망](#cnn-같은-필터를-위치마다-다시-쓰는-신경망)
- [ResNet: 층을 깊게 쌓아도 학습이 되게 한 지름길 연결](#resnet-층을-깊게-쌓아도-학습이-되게-한-지름길-연결)
- [ImageNet: 사전 학습 가중치가 배운 데이터](#imagenet-사전-학습-가중치가-배운-데이터)
- [계보: 손으로 설계한 특징 → CNN → 깊은 CNN](#계보-손으로-설계한-특징--cnn--깊은-cnn)
- [BatchNorm: 추론 때는 모집단 통계를 쓴다](#batchnorm-추론-때는-모집단-통계를-쓴다)
- [Oxford-IIIT Pet: 이 과제 데이터의 원 논문](#oxford-iiit-pet-이-과제-데이터의-원-논문)

## CNN이 하는 일

CNN(합성곱 신경망)은 작은 필터(예: 3×3)를 사진 위에서 미끄러뜨리며 무늬를 찾는다. 층이 깊어질수록 찾는 것이 커진다.

| 층 위치 | 찾는 것 | 품종이 바뀌어도 쓸모 있나 |
|---|---|---|
| 앞쪽 (conv1, layer1) | 선, 모서리, 색 | 거의 모든 사진에 공통 |
| 중간 (layer2, layer3) | 털 질감, 눈, 귀 모양 | 대부분 공통 |
| 뒤쪽 (layer4) | 얼굴 전체, 무늬 배치 | 과제마다 조금 다름 |
| 마지막 (fc) | "이 조합이면 이 품종" | 과제마다 완전히 다름 |

**3×3 필터 숫자 예시**: 사진 조각 [[0,0,9],[0,0,9],[0,0,9]](오른쪽만 밝음)에 세로 경계 필터 [[−1,0,1],[−1,0,1],[−1,0,1]]을 곱해 더하면 (−0+9)×3 = 27로 크게 반응한다. 밝기가 고른 조각이면 0이다.

ResNet18의 단계별 출력 모양·파라미터 수·학습 범위는 아래 [층별 역할](#층별-역할-resnet18이-사진을-처리하는-순서)에 표로 있다. 아래는 각 층이 실제로 무엇을 계산하는지다. 숫자는 모두 NumPy·PyTorch로 계산해 확인했다.

## 합성곱은 어떻게 계산하나

**필터를 미끄러뜨리며 내적한다.** 3×3 필터를 입력 위에 올려 같은 자리끼리 곱해 모두 더하면 출력 한 칸이 된다. 한 칸 옮겨 다시 계산한다.

5×5 입력(왼쪽 2열은 0, 오른쪽 3열은 9)에 세로 경계 필터 [[−1,0,1],[−1,0,1],[−1,0,1]]을 쓰면:

```
입력                 출력 (3×3)
0 0 9 9 9            27 27  0
0 0 9 9 9            27 27  0
0 0 9 9 9            27 27  0
0 0 9 9 9
0 0 9 9 9
```

- 왼쪽 위 칸: 조각 [[0,0,9],[0,0,9],[0,0,9]] → (−1×0 + 0×0 + 1×9) × 3줄 = 27.
- 가운데 칸: 조각 [[0,9,9],…] → (−1×0 + 0×9 + 1×9) × 3 = 27.
- 오른쪽 칸: 조각 [[9,9,9],…] → (−9 + 0 + 9) × 3 = 0. 밝기가 고르면 반응하지 않는다.

출력은 "세로 경계가 어디에 있나"를 표시한 지도(특징 맵)다. 같은 필터를 모든 위치에 쓰므로, 경계가 사진 어디에 있든 같은 방식으로 찾는다.

**채널**: 컬러 사진은 R, G, B 3장이다. 필터 하나는 3장을 한꺼번에 덮는 3 × 7 × 7 덩어리이고, 세 장의 결과를 모두 더해 출력 한 장을 만든다. conv1은 이런 필터가 64개라 출력이 64장이고 파라미터는 64 × 3 × 7 × 7 = 9,408개다. **파라미터 수는 사진 크기와 상관없다.** 224px이든 320px이든 같은 필터를 미끄러뜨릴 뿐이다.

**학습되는 것은 필터의 숫자다.** 위의 세로 경계 필터는 사람이 정한 예시이고, 실제 CNN은 9,408개 숫자를 학습으로 정한다. 그 결과가 선·색 경계를 찾는 필터가 된다.

## 출력 크기: stride와 padding

출력 크기 = ⌊(입력 + 2 × padding − 필터) ÷ stride⌋ + 1

| 층 | 입력 | 필터 | stride | padding | 출력 |
|---|---|---|---|---|---|
| conv1 | 224 | 7 | 2 | 3 | ⌊(224 + 6 − 7) ÷ 2⌋ + 1 = 112 |
| maxpool | 112 | 3 | 2 | 1 | ⌊(112 + 2 − 3) ÷ 2⌋ + 1 = 56 |
| layer2 첫 합성곱 | 56 | 3 | 2 | 1 | 28 |
| layer2 지름길 1×1 | 56 | 1 | 2 | 0 | 28 |

- **stride**는 필터를 몇 칸씩 옮기느냐다. 2면 출력이 대략 반으로 준다.
- **padding**은 가장자리에 0을 둘러 가장자리도 필터 가운데에 오게 한다. 3×3에 padding 1이면 stride 1일 때 크기가 그대로다(layer1).

## 수용 영역: 깊을수록 넓게 본다

출력 한 칸이 입력 사진에서 볼 수 있는 범위다. 3×3 합성곱을 두 번 쌓으면 5×5를, 세 번 쌓으면 7×7을 본다. stride로 크기를 줄이면 그 뒤의 3×3 한 칸이 원래 사진에서 더 넓은 곳을 덮는다.

| 위치 | conv1 | maxpool | layer1 끝 | layer2 끝 | layer3 끝 | layer4 끝 |
|---|---|---|---|---|---|---|
| 수용 영역 | 7px | 11px | 43px | 99px | 211px | 435px |

그래서 앞쪽은 선처럼 작은 것만 볼 수 있고, layer4는 사진 전체(224px)를 넘는 범위를 본다. "앞쪽 = 작은 무늬, 뒤쪽 = 전체 조합"이 구조에서 나오는 이유다.

## 풀링: 크기를 줄이는 층

- **최대 풀링(max pooling)**: 칸 안에서 가장 큰 값만 남긴다. 4×4 입력 [[1,3,2,0],[4,2,1,1],[0,1,5,6],[2,2,7,3]]에 2×2, stride 2를 쓰면 [[4,2],[2,7]]이다. "이 근처에 그 무늬가 있었나"만 남기고 정확한 위치는 버린다. 파라미터가 없다.
- **평균 풀링(avgpool)**: ResNet18 끝에서 layer4의 7×7 칸을 평균 내 채널마다 숫자 하나로 만든다(512 × 7 × 7 → 512). 무늬가 사진의 어디에 있든 같은 512개 특징이 된다. LP가 쓰는 "512차원 특징"이 이것이다.

## BatchNorm: 층마다 값의 범위를 맞춘다

배치 안에서 채널마다 평균 0, 분산 1로 맞춘 뒤 학습하는 두 숫자 γ(배율), β(이동)로 다시 조절한다.

**숫자 예시**: 한 채널의 배치 값이 [2, 4, 6, 8]이면 평균 5, 분산 5다. (x − 5) ÷ √5 = **[−1.342, −0.447, 0.447, 1.342]**. γ = 1, β = 0이면 이것이 출력이다(PyTorch `BatchNorm1d`와 같은 값).

- 앞 층의 출력 범위가 학습 중에 흔들려도 다음 층은 비슷한 범위의 값을 받아 학습이 안정된다.
- **학습 모드**는 지금 배치의 평균·분산을 쓰고, 이동 평균으로 저장해 둔다. **평가 모드**는 저장해 둔 값을 쓴다. 얼린 층을 평가 모드로 두는 이유가 이것이다([어디까지 얼릴까](03_transfer_learning.md#어디까지-얼릴까-layer-freezing-strategy)).
  - 숫자로: 저장해 둔 평균이 3, 분산이 4(표준편차 2)라면 평가 모드에서 값 6은 어느 배치에 있든 (6 − 3) ÷ 2 = **1.5**다. 학습 모드에서는 같은 6이 배치 [2, 4, 6, 8] 안에서는 위 예시처럼 0.447, 배치 [6, 6, 6, 6] 안에서는 0이 된다. 같은 사진의 출력이 함께 묶인 사진에 따라 달라지는 것이다. 원 논문도 추론 때는 배치가 아니라 전체 통계를 쓰라고 했다([원 논문 발췌](#batchnorm-추론-때는-모집단-통계를-쓴다)).
- 파라미터는 채널마다 γ, β 2개다(bn1: 64 × 2 = 128개).

## 잔차 연결(지름길): 깊어도 학습되게

BasicBlock의 출력은 y = ReLU(F(x) + x)다. F는 3×3 합성곱 → BatchNorm → ReLU → 3×3 합성곱 → BatchNorm이다. 블록은 x를 통째로 새로 만들지 않고 **더할 차이 F(x)** 만 배운다.

**기울기가 사라지지 않는 이유**: 더하기 부분의 미분은 ∂(F(x) + x)/∂x = F′(x) + **1**이다.
- 그냥 쌓은 층 10개가 각각 기울기를 0.5배로 줄이면 0.5¹⁰ ≈ **0.001**만 남는다. 앞쪽 층은 거의 배우지 못한다.
- 지름길이 있으면 F′가 0에 가까워도 1이 남아 기울기가 그대로 앞까지 간다. F가 쓸모없으면 0으로 두기만 하면 되므로, 층을 더 쌓아도 얕은 모델보다 나빠지기 어렵다([ResNet 원 논문 발췌](#resnet-층을-깊게-쌓아도-학습이-되게-한-지름길-연결)).

**모양이 바뀌는 블록**: layer2\~4의 첫 블록은 크기가 반, 채널이 2배가 되어 x를 그대로 더할 수 없다. 그래서 지름길에 1×1 합성곱(stride 2) + BatchNorm을 두어 모양을 맞춘다(`downsample`). 1×1 합성곱은 위치마다 채널들의 가중합만 계산한다.

## ResNet18 전체 흐름 한 줄 요약

사진(3 × 224 × 224) → conv1·maxpool로 크기 4분의 1(64 × 56 × 56) → layer1\~4에서 크기를 3번 반으로, 채널을 3번 2배로(512 × 7 × 7) → 평균 풀링(512) → fc(6) → softmax(품종 확률).

## 층별 역할: ResNet18이 사진을 처리하는 순서

입력 224×224 사진 한 장이 지나가는 순서다. 모양은 (채널, 세로, 가로)이고, 파라미터 수와 모양은 torchvision으로 직접 세고 통과시켜 확인했다. 합성곱·풀링·BatchNorm·잔차 연결이 각각 무엇을 계산하는지는 위 [합성곱은 어떻게 계산하나](#합성곱은-어떻게-계산하나)부터 차례로 숫자 예시로 풀었다.

| 단계 | 하는 일 | 출력 모양 | 수용 영역 | 파라미터 | 비중 | LP | FT-layer4 | FT-full |
|---|---|---|---|---|---|---|---|---|
| 입력 | ImageNet 평균·표준편차로 정규화한 RGB 사진 | 3 × 224 × 224 | - | - | - | | | |
| conv1 + bn1 + ReLU | 7×7 필터 64개, 2칸씩 이동. 선·색 경계를 찾는다 | 64 × 112 × 112 | 7px | 9,536 | 0.09% | 얼림 | 얼림 | 학습 |
| maxpool | 3×3 안에서 가장 큰 값만 남겨 크기를 반으로 | 64 × 56 × 56 | 11px | 0 | - | | | |
| layer1 (conv2_x) | 3×3 합성곱 블록 2개. 크기 그대로, 선을 이어 모서리·짧은 무늬로 | 64 × 56 × 56 | 43px | 147,968 | 1.3% | 얼림 | 얼림 | 학습 |
| layer2 (conv3_x) | 첫 블록이 2칸씩 이동해 크기를 반으로, 채널은 2배. 털 질감 같은 반복 무늬 | 128 × 28 × 28 | 99px | 525,568 | 4.7% | 얼림 | 얼림 | 학습 |
| layer3 (conv4_x) | 같은 방식. 눈·귀·코 같은 부분 | 256 × 14 × 14 | 211px | 2,099,712 | 18.8% | 얼림 | 얼림 | 학습 |
| layer4 (conv5_x) | 같은 방식. 얼굴 전체, 무늬 배치처럼 품종에 가까운 조합 | 512 × 7 × 7 | 435px | 8,393,728 | 75.1% | 얼림 | **학습** | 학습 |
| avgpool | 7×7 칸을 평균 내 512개 숫자 하나로 (위치 정보를 버린다) | 512 | - | 0 | - | | | |
| fc (Output) | 512개 특징의 가중합으로 6품종 점수. softmax로 확률 | 6 | - | 3,078 | 0.03% | **학습** | **학습** | 학습 |
| 합계 | | | | **11,179,590** | | 3,078 | 8,396,806 | 11,179,590 |

- **수용 영역**은 출력 한 칸이 입력 사진에서 볼 수 있는 범위다. 층이 깊어지고 크기가 줄수록 넓어진다. layer4의 한 칸은 이론상 435px를 보므로 224px 사진 전체를 본다. 앞쪽은 작은 무늬, 뒤쪽은 사진 전체의 조합을 다루는 이유다.
- **크기는 줄이고 채널은 늘린다.** 64 × 56 × 56 = 200,704개 숫자가 layer4에서 512 × 7 × 7 = 25,088개가 된다. "어디에 있나"를 줄이고 "무엇이 있나"를 늘리는 방향이다.
- **파라미터는 뒤쪽에 몰려 있다.** 3×3 합성곱 하나의 파라미터는 채널 수의 제곱에 비례한다(layer1 64 × 64 × 9 = 36,864개, layer4 512 × 512 × 9 = 2,359,296개). 그래서 layer4 하나가 전체의 75.1%다.
- **각 layer는 BasicBlock 2개**다. 블록은 3×3 합성곱 두 번(+ BatchNorm, ReLU)에 입력을 그대로 더하는 지름길이 붙은 구조다. 크기와 채널이 바뀌는 layer2\~4의 첫 블록만 지름길에 1×1 합성곱(`downsample`)을 둔다(layer2 8,448개, layer3 33,280개, layer4 132,096개).
- **층마다 찾는 것**(선 → 질감 → 부분 → 물체)은 학습된 신경망의 필터를 시각화한 연구에서 관찰된 경향이다. Zeiler & Fergus(2014)는 "Layer 2 responds to corners and other edge/color conjunctions. Layer 3 has more complex invariances, capturing similar textures ... Layer 4 shows significant variation, but is more class-specific ... Layer 5 shows entire objects with significant pose variation"라고 적었다(Section 4 "Convnet Visualization"의 Feature Visualization 단락, arXiv 1311.2901). 그 논문의 신경망은 합성곱 5층이라 ResNet18의 단계와 번호가 그대로 맞지는 않는다. 앞쪽 특징이 어디에나 쓸모 있다는 것은 [전이 학습 논문 발췌](03_transfer_learning.md#전이-학습-앞쪽-층은-어디에나-쓸모-있다)에 있다.
- 처방에서 쓴 320×320 입력은 모든 단계의 크기만 커진다(layer4 512 × 10 × 10). 파라미터는 같다.

## 사전 학습 모델의 입력 규격

ResNet18은 ImageNet 사진을 아래처럼 다듬어 학습했으므로 우리 사진도 똑같이 다듬는다.

1. 크기: 짧은 변을 256으로 줄이고 가운데 224×224를 자른다(학습 때는 무작위 위치·크기로 잘라 224로 맞춘다).
2. 값 범위: 0\~255 픽셀을 0\~1로 바꾼다(`ToTensor`).
3. 정규화: 채널마다 (x − 평균) ÷ 표준편차. 평균 (0.485, 0.456, 0.406), 표준편차 (0.229, 0.224, 0.225)는 ImageNet 사진 전체의 통계다.
   - 예: 빨강 채널 값 0.6 → (0.6 − 0.485) ÷ 0.229 ≈ 0.50.

이 규격이 다르면(예: 정규화를 빼면) 앞쪽 필터가 학습 때와 다른 범위의 숫자를 받아 특징을 엉뚱하게 뽑는다.

**이 저장소에서**: `pet_data.eval_transform`, `pet_data.train_transform`, `transfer_learning.build_model`.

## CNN: 같은 필터를 위치마다 다시 쓰는 신경망

**이 방법은 어디서 왔나** (원 논문에서: LeCun 외 1998). 위 [층별 역할](#층별-역할-resnet18이-사진을-처리하는-순서) 표에서 conv1이 7×7 필터 64개만으로 사진 전체를 훑을 수 있는 것은 "같은 필터를 모든 위치에 다시 쓴다"는 CNN의 생각 덕분이다.

**논문**: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner 1998, *Gradient-Based Learning Applied to Document Recognition* (Proceedings of the IEEE 86(11)). 확인한 사본은 저자 사본이라 쪽 번호는 사본 기준이다.

- 손글씨 숫자를 읽는 LeNet-5를 소개하며 합성곱 신경망(CNN)의 세 가지 생각을 정리했다. 작은 구역만 보기(국소 수용 영역), 같은 필터를 모든 위치에 쓰기(가중치 공유), 크기 줄이기(하위 표본 추출, 지금의 풀링)다.
- ResNet18도 세 가지를 그대로 쓴다. 3×3·7×7 합성곱이 작은 구역을 보고, 한 필터를 위치마다 재사용하며, stride 2 합성곱과 max pool이 크기를 줄인다.

**원문에서**

> "Convolutional Networks combine three architectural ideas to ensure some degree of shift, scale, and distortion invariance: local receptive fields, shared weights (or weight replication), and spatial or temporal sub-sampling." (Section II-A, p. 6)

CNN은 세 가지 생각을 합쳐, 물체가 조금 옮겨지거나 커지거나 찌그러져도 같은 것으로 알아보게 한다.

**이 과제와 연결 (숫자로)**: ResNet18의 conv1은 RGB 3채널에 7×7 필터 64개를 쓰므로 가중치가 7 × 7 × 3 × 64 = 9,408개다. 같은 입력(224 × 224 × 3 = 150,528개 값)을 같은 크기의 출력(112 × 112 × 64 = 802,816개)으로 바꾸는 완전 연결 층이라면 가중치가 150,528 × 802,816 ≈ 1,208억 개 필요하다. 가중치 공유로 약 1,285만분의 1이 되었다. 사진 수십 장으로도 학습이 되는 바탕이다.

## ResNet: 층을 깊게 쌓아도 학습이 되게 한 지름길 연결

**이 방법은 어디서 왔나** (원 논문에서: He 외 2016). 위 [층별 역할](#층별-역할-resnet18이-사진을-처리하는-순서) 표의 각 layer를 이루는 BasicBlock의 지름길(입력을 그대로 더하는 길)이 이 논문에서 왔다.

**논문**: K. He, X. Zhang, S. Ren, J. Sun 2016, *Deep Residual Learning for Image Recognition* (CVPR, arXiv 1512.03385). 숫자는 arXiv v1 기준이다.

**문제(degradation)**: 층을 더 쌓으면 더 좋아져야 할 것 같은데, 그냥 쌓은 34층 신경망은 18층보다 오히려 나빴다. 논문은 34층이 Train 오류부터 더 높다는 점을 보였다. 외워서(과적합) 나빠진 것이 아니라 **학습 자체가 잘 안 된** 것이다.

**아이디어**: 층이 출력 전체를 새로 만들지 않고 "입력에 더할 차이"만 배우게 한다. 출력 = 입력 + F(입력)이다. F가 0이면 입력이 그대로 지나가므로, 층을 더 쌓아도 최소한 얕은 모델보다 나빠지지 않는다. 이 그대로 지나가는 길을 지름길(shortcut) 연결이라 한다. 이 과제 ResNet18의 BasicBlock(합성곱 두 번 + 지름길)이 바로 이것이다.

| ImageNet Validation top-1 오류 (10-crop, Table 2) | 그냥 쌓음 (plain) | ResNet |
|---|---|---|
| 18층 | 27.94% | 27.88% |
| 34층 | 28.54% (18층보다 나쁨) | **25.03%** (18층보다 좋음) |

- 18층에서는 둘이 비슷했고(논문은 ResNet이 더 빨리 수렴한다고 적었다), 34층에서 차이가 3.5%p로 벌어졌다.
- 여러 ResNet을 합친 앙상블은 ImageNet Test top-5 오류 3.57%로 ILSVRC 2015 분류 1위를 했다.
- 이 과제에서 쓴 torchvision `ResNet18_Weights.IMAGENET1K_V1`은 공식 문서 기준 ImageNet top-1 정확도 69.758%, top-5 89.078%, 파라미터 11,689,512개다. 마지막 fc(1000종)를 6품종용으로 바꾸면 이 과제의 11,179,590개가 된다.
- 그림의 층 이름은 이 논문 Table 1의 단계 이름(conv1, conv2_x \~ conv5_x, average pool, fc)과 torchvision 모듈 이름(conv1, bn1, relu, maxpool, layer1\~layer4, avgpool, fc)을 따랐다.

**원문에서**

> "Unexpectedly, such degradation is not caused by overfitting, and adding more layers to a suitably deep model leads to higher training error" (Section 1)

층을 더 쌓았더니 나빠진 원인이 과적합이 아니다. **Train 오류부터** 높아졌다. 외워서 나빠진 것이 아니라 학습(최적화)이 안 된 것이다.

> "Instead of hoping each few stacked layers directly fit a desired underlying mapping, we explicitly let these layers fit a residual mapping." (Section 1)
>
> "if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers." (Section 1)

층 몇 개가 원하는 함수 H(x)를 통째로 배우게 하지 않고, **차이 F(x) = H(x) − x만** 배우게 한다. 입력을 그대로 내보내는 것이 최선이라면, 비선형 층 여러 개로 "그대로 내보내기"를 흉내 내는 것보다 F를 0으로 만드는 것이 훨씬 쉽다.

> "Identity shortcut connections add neither extra parameter nor computational complexity." (Section 1)

입력을 그대로 더하는 지름길은 파라미터도 계산량도 늘리지 않는다. 다만 채널 수와 크기가 바뀌는 곳에서는 모양을 맞춰야 해서, torchvision ResNet18은 layer2\~4의 첫 블록(3곳)에서만 1×1 합성곱 지름길(`downsample`)을 쓴다. 이 3곳의 파라미터는 173,824개로 전체 11,689,512개의 1.5%다.

## ImageNet: 사전 학습 가중치가 배운 데이터

**이 데이터는 어디서 왔나** (원 논문에서: Deng 외 2009, Russakovsky 외 2015). 트랙 A가 가져다 쓴 `ResNet18_Weights.IMAGENET1K_V1` 가중치가 처음 학습한 사진들이다.

**논문**: J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei 2009, *ImageNet: A Large-Scale Hierarchical Image Database* (CVPR). O. Russakovsky 외 2015, *ImageNet Large Scale Visual Recognition Challenge* (IJCV, arXiv 1409.0575).

- Deng 외 2009는 WordNet의 명사 개념(synset)마다 깨끗한 사진을 평균 500\~1000장씩 모으는 데이터베이스를 제안했다. 논문을 쓸 당시 12개 하위 트리, 5,247개 개념, 사진 320만 장이었다.
- 흔히 "ImageNet으로 사전 학습했다"고 할 때의 데이터는 그 일부인 ILSVRC 분류 대회 데이터다. Russakovsky 외 2015 Table 2 기준 ILSVRC2012\~14는 1000종, Train 1,281,167장(종마다 732\~1300장), Validation 50,000장(종마다 50장), Test 100,000장이다.
- 이 저장소의 `ResNet18_Weights.IMAGENET1K_V1`이 이 1000종 데이터로 학습한 가중치다.

**원문에서**

> "ImageNet aims to populate the majority of the 80,000 synsets of WordNet with an average of 500-1000 clean and full resolution images." (Deng 외 2009, Abstract)

WordNet의 명사 개념 약 8만 개 대부분을 개념마다 깨끗한 고해상도 사진 500\~1000장으로 채우는 것이 목표였다.

> "Data for the image classification task consists of photographs collected from Flickr and other search engines, manually labeled with the presence of one of 1000 object categories." (Russakovsky 외 2015, Section 2.1)

분류 대회 데이터는 Flickr와 검색 엔진에서 모은 사진에 사람이 1000종 중 하나의 라벨을 붙인 것이다.

**이 과제와 연결**: 사전 학습 데이터(Train 1,281,167장)는 이 과제의 K=40 Train(240장)의 약 5,300배다. 몸통을 얼리고 fc만 학습한 LP가 K=40에서 Test 0.834, 같은 구조를 240장으로만 학습한 Scratch가 0.531이었다. 이 30%p 차이가 128만 장에서 배운 특징의 몫이다. 1000종 안에 집고양이 5종이 들어 있다는 점은 [전이 학습 절](03_transfer_learning.md#전이-학습-앞쪽-층은-어디에나-쓸모-있다)에 있다.

## 계보: 손으로 설계한 특징 → CNN → 깊은 CNN

위 세 논문(CNN, ResNet, ImageNet)이 연구 흐름의 어디쯤인지 그림으로 먼저 본다. 그림 위쪽 (가)가 트랙 A, 아래쪽 (나)가 트랙 B의 계보다. 트랙 B 부분은 [트랙 B의 계보](05_time_series.md#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델)에서 다시 다룬다.

![방법론 계보: 이미지 분류·전이 학습(위)과 시계열 예측(아래)](../figures/lineage.png)

*그림: 빨간 굵은 테두리 + 빨간 글씨가 이 과제에서 쓴 방법이다. 실선 화살표는 앞 방법을 직접 고치거나 넓힌 관계, 점선은 문제의식이나 아이디어를 물려받은 관계이고, 대표적인 연결만 골랐다. 글상자가 겹치지 않게 가로 위치를 1\~2년 옮긴 것이 있으니 연도는 글상자 안 숫자를 본다. (나)는 2000년 앞뒤로 가로 축척이 다르다. 다시 그리기: `uv run python src/experiments/draw_lineage.py`.*

**한 줄 요약 (트랙 A)**: 트랙 A는 **2014\~2016년의 방법**(사전 학습 CNN + LP/미세 조정)에 서 있고, 그 뒤 연구(2019\~2020)가 "few-shot에서는 얼린 특징 + 선형 분류기가 의외로 강하다"고 확인했다.

1. **손으로 설계한 특징 + 분류기 (SIFT 2004, HOG 2005)**: 사람이 "모서리 방향의 분포" 같은 계산 규칙을 정하고, 그 숫자들을 SVM 같은 분류기에 넣었다. 이 과제 데이터의 원 논문(Parkhi 외 2012)도 이 방식이라 37품종에서 59.21%였다([아래 절](#oxford-iiit-pet-이-과제-데이터의-원-논문)).
2. **CNN이 특징을 스스로 배운다 (AlexNet 2012 → VGG 2015 → ResNet 2016)**: 규칙을 사람이 정하지 않고, 128만 장(ImageNet)에서 신경망이 필터를 배운다. 층을 깊게 쌓을수록 좋아졌고(VGG는 3×3 필터를 19층까지), ResNet이 지름길 연결로 100층 이상도 학습되게 했다. 이 과제의 ResNet18이 여기서 왔다.

**원문에서 확인한 핵심 문장** (PDF에서 글자를 뽑아 대조. 쪽은 PDF 쪽)

> "The features are invariant to image scale and rotation" (Lowe 2004, SIFT, Abstract, p. 1)

SIFT 특징은 사진 크기와 회전이 바뀌어도 같게 나오도록 사람이 설계했다.

> "grids of Histograms of Oriented Gradient (HOG) descriptors significantly outperform existing feature sets for human detection." (Dalal & Triggs 2005, Abstract, p. 1)

모서리 방향의 히스토그램(HOG)을 격자로 모은 특징이 사람 찾기에서 기존 특징보다 훨씬 나았다. 분류기는 선형 SVM이다.

**숫자로 본 흐름 (1): ImageNet 1000종 분류 오류율** (낮을수록 좋음. 값은 모두 해당 논문 표에서 직접 확인)

| 방법 | 연도 | 종류 | top-1 오류 | top-5 오류 | 출처와 조건 |
|---|---|---|---|---|---|
| Sparse coding (ILSVRC-2010 대회 1위) | 2010 | 손설계 특징 | 47.1% | 28.2% | AlexNet 논문 Table 1, ILSVRC-2010 Test |
| SIFT + Fisher Vector | 2010 대회 뒤 | 손설계 특징 | 45.7% | 25.7% | AlexNet 논문 Table 1, ILSVRC-2010 Test (AlexNet 이전 발표된 최고 기록) |
| AlexNet (CNN 1개) | 2012 | CNN | 37.5% | 17.0% | AlexNet 논문 Table 1, ILSVRC-2010 Test |
| AlexNet (CNN 1개) | 2012 | CNN | 40.7% | 18.2% | AlexNet 논문 Table 2, ILSVRC-2012 Validation. 같은 해 대회 2등(SIFT + FV)은 Test top-5 26.2% |
| VGG (1개) | 2015 | 깊은 CNN | 24.4% | 7.1% | VGG 논문 Table 7, ILSVRC-2012 Validation |
| ResNet-18 | 2016 | 잔차 CNN | 27.88% | - | ResNet 논문 Table 2 (10-crop). torchvision의 이 과제 가중치(IMAGENET1K_V1)는 공식 문서상 top-1 정확도 69.758%(오류 30.24%, 1-crop) |
| ResNet-152 (1개) | 2016 | 잔차 CNN | 19.38% | 4.49% | ResNet 논문 Table 4, ILSVRC-2012 Validation |
| ViT-H/14 (JFT-300M 사전 학습) | 2021 | Transformer | 정확도 88.55% (오류 11.45%) | - | ViT 논문 Table 2. 사전 학습 데이터가 다르다 |
| CLIP (zero-shot) | 2021 | 사진-글 사전 학습 | 정확도 76.2% (오류 23.8%) | - | CLIP 논문 Table 1. ImageNet 학습 사진을 쓰지 않음 |

같은 ILSVRC라도 2010 Test와 2012 Validation은 다른 사진이라 줄끼리 엄밀히 비교하면 안 된다. 그래도 흐름은 분명하다. **손설계 특징(45.7%) → CNN(37.5%)** 에서 한 번, **깊이(40.7% → 24.4% → 19.38%)** 에서 또 한 번 크게 줄었다. 표 끝의 ViT와 CLIP은 사전 학습 데이터 자체를 키운 다음 단계이고, 트랙 A 끝의 [대규모 사전 학습 계보](04_error_analysis.md#계보-대규모-사전-학습vit-clip과-남은-한계)에서 설명한다.

## BatchNorm: 추론 때는 모집단 통계를 쓴다

**이 방법은 어디서 왔나** (원 논문에서: Ioffe & Szegedy 2015). [네 전략](03_transfer_learning.md#네-전략은-무엇인가)의 "학습 한 걸음" 표에서 BatchNorm 줄(얼린 부분은 평가 모드)과 [어디까지 얼릴까](03_transfer_learning.md#어디까지-얼릴까-layer-freezing-strategy)의 "얼린 층의 BatchNorm" 문단의 근거다.

**논문**: S. Ioffe, C. Szegedy 2015, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* (ICML, arXiv 1502.03167).

- 학습 중 앞 층의 가중치가 바뀌면 다음 층이 받는 값의 분포도 계속 바뀐다. 논문은 이것을 internal covariate shift라 부르고, 미니배치마다 층 입력을 평균 0·분산 1로 맞춘 뒤 γ(배율), β(이동)로 다시 조절하는 층을 제안했다. 계산 예시는 위 [BatchNorm 절](#batchnorm-층마다-값의-범위를-맞춘다)에 있다.
- 결과: ImageNet 분류 모델에서 같은 정확도에 학습 걸음이 14분의 1로 줄었고, 앙상블로 top-5 Validation 오류 4.9%를 냈다.
- **학습이 끝난 뒤(추론)에는 미니배치가 아니라 모집단(학습 데이터 전체) 통계를 쓴다.** PyTorch의 평가 모드(`eval()`)가 저장해 둔 이동 평균·분산을 쓰는 것이 이것이다.

**원문에서**

> "Training Deep Neural Networks is complicated by the fact that the distribution of each layer's inputs changes during training, as the parameters of the previous layers change." (Abstract)
>
> "Batch Normalization allows us to use much higher learning rates and be less careful about initialization." (Abstract)

앞 층의 파라미터가 바뀌면 각 층이 받는 입력의 분포가 학습 중에 바뀌어 학습이 어려워진다. BatchNorm을 쓰면 학습률을 훨씬 크게 잡을 수 있고 초기값에 덜 신경 써도 된다.

> "The normalization of activations that depends on the mini-batch allows efficient training, but is neither necessary nor desirable during inference; we want the output to depend only on the input, deterministically." (Section 3.1)

미니배치에 따라 달라지는 정규화는 학습에는 좋지만 추론에는 필요 없고 바람직하지도 않다. 추론 때 출력은 **입력에만** 달려 있어야 한다.

**이 과제와 연결**: LP와 FT-layer4의 얼린 부분을 평가 모드로 두는 이유가 세 번째 인용이다(`src/track_a/transfer_learning.py`의 `build_model` 설명). 얼린 층을 학습 모드로 두면 16장짜리 배치의 평균·분산으로 정규화하고 저장해 둔 ImageNet 통계까지 덮어써서, 가중치를 얼렸는데도 같은 사진의 출력이 배치마다 달라진다. 이 저장소는 두 모드를 비교하는 실험은 하지 않았다.

## Oxford-IIIT Pet: 이 과제 데이터의 원 논문

**이 데이터는 어디서 왔나** (원 논문에서: Parkhi 외 2012). README [데이터 표](../README.md#데이터)의 트랙 A 데이터를 처음 공개한 논문이다. 2012년에 이 데이터로 어떤 방법이 얼마나 맞혔는지 알아 두면, [다음 문서](03_transfer_learning.md#실험-설정과-결과)에서 사전 학습 CNN이 낸 숫자가 어느 정도인지 가늠할 수 있다.

**논문**: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar 2012, *Cats and Dogs* (CVPR).

- 사진 7,349장, 37품종(개 25, 고양이 12), 품종마다 약 200장이다. 원 논문은 품종마다 Train 50, Validation 50, Test 100장으로 나눴다.
- **방법**: 딥러닝 이전 방식이다. 얼굴 모양 모델(deformable part model)과 털 무늬 특징(bag-of-words)을 SVM으로 분류했다.
- **결과**: 37품종 전체 평균 정확도는 자동 분할을 쓰면 56.68%, 정답 분할(사람이 그린 배경 마스크)을 쓰면 59.21%였다. 고양이·개를 알려 준 상태에서 고양이 12품종만 가르면 63.48%(정답 분할 사용 시 66.07%)였다.

**원문에서**

> "The visual problem is very challenging as these animals, particularly cats, are very deformable and there can be quite subtle differences between the breeds." (Abstract)

동물은 자세에 따라 모양이 크게 바뀌고(특히 **고양이**), 품종 사이 차이가 미묘해서 어렵다. 이 과제가 고양이 6품종, 그중 3쌍을 일부러 비슷한 품종으로 고른 것이 이 어려움을 겨냥한 것이다.

> "The dataset contains about 200 images for each breed (which have been split randomly into 50 for training, 50 for validation, and 100 for testing)." (Section 2.1)

**이 과제와 비교할 때 주의**: 이 과제는 고양이 6품종(그중 3쌍은 일부러 비슷한 품종)이고 품종당 Train이 5\~40장이라, 원 논문의 12품종·50장과 문제가 다르다. 직접 비교할 수는 없지만, 사전 학습 CNN이 품종 수가 절반인 문제에서 83\~85%(LP 0.834, 미세 조정 0.844\~0.846)를 낸 것은 2012년 손으로 설계한 특징 방식과의 차이를 짐작하게 한다.

---

[← 이전: 성능 개선 사이클과 기초 개념](01_basics.md) · [README](../README.md) · [다음: 전이 학습과 미세 조정 (트랙 A) →](03_transfer_learning.md)
