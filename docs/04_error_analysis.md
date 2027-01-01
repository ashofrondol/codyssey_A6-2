# 오차 분석과 개선 (트랙 A)

틀린 사진을 사람이 보고 원인을 태깅해 처방을 정하는 과정과, 그 처방이 실제로 얼마나 나아지게 했는지 알 수 있다.

[← 이전: 전이 학습과 미세 조정 (트랙 A)](03_transfer_learning.md) · [README](../README.md) · [다음: 시계열 예측과 RNN 계열 (트랙 B) →](05_time_series.md)

## 목차

- [오차 분석을 하는 방법](#오차-분석을-하는-방법)
- [오차 분석과 개선](#오차-분석과-개선)
  - [데이터 증강: 정답이 바뀌지 않는 변형으로 사진 늘리기](#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기)
  - [계보: 대규모 사전 학습(ViT, CLIP)과 남은 한계](#계보-대규모-사전-학습vit-clip과-남은-한계)

## 오차 분석을 하는 방법

정확도 숫자 하나는 "몇 개 틀렸나"만 말한다. **어떻게 틀렸나**를 알아야 무엇을 고칠지 정할 수 있다.

순서
1. Test에서 틀린 사진을 모두 뽑는다(`src/track_a/error_review.py`).
2. 사람이 사진을 하나씩 보고 실패 원인 태그를 붙인다(Human-in-the-loop).
3. 태그별로 세어 가장 큰 원인을 찾는다(`src/track_a/error_analysis.py`).
4. 그 원인에 맞는 처방을 하고 다시 잰다.

| 태그 | 예 | 처방 |
|---|---|---|
| 데이터 품질 | 어두움, 흐림, 작은 해상도 | 밝기·흐림 증강 |
| 배경/잡음 | 복잡한 배경, 가림, 사람·물건이 함께 | 배경 제거, Random Erasing |
| 클래스 유사성 | 생김새가 비슷한 품종 | 특징 학습 강화(더 깊이 미세 조정) |
| 라벨 오류 | 원래 라벨이 틀린 것 같음 | 데이터 정제 |
| 모델 한계 | 사진이 깨끗한데 자신 있게 틀림 | 모델 구조 변경 |

**숫자로 우선순위 정하기**: 오분류 60장 중 클래스 유사성 30장, 데이터 품질 6장이면, 데이터 품질을 완벽히 고쳐도 최대 6장(Test 600장 중 1%p)밖에 못 줄인다. 클래스 유사성 쪽이 최대 5%p다. **가장 큰 덩어리부터** 고친다.

**신뢰도도 본다**: 0.95로 틀린 것은 모델이 "확실하다"고 착각한 것이라 위험하다. 0.4로 틀린 것은 헷갈린 것이다.

**이 저장소에서**: [reports/error_analysis.md](../reports/error_analysis.md), `figures/pet_error_gallery.png`.

## 오차 분석과 개선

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

±는 표준편차다([전이 학습 문서](03_transfer_learning.md#재실험-lp에도-같은-증강을-넣으면)의 ±는 표준오차).

- 평균 Test는 +1.5%p(Validation은 +3.2%p)지만 시드별 Test 차이가 +4.0, +2.7, −2.2%p로 엇갈려 좋아졌다고 말할 수 없다. 흔들림도 줄어 보이지만(0.025 → 0.006) 시드 3개로는 확실하지 않다. 같은 K=40에서 몸통을 얼린 LP-aug가 0.851(다른 시드 3개)이라 이 처방이 가장 좋은 방법이라는 근거도 없다. 다음 실험은 시드를 늘리고 LP-aug에도 같은 처방을 넣는 것이다.
- 처음 틀린 93장 중 39장이 풀렸다. 겨냥한 곳이 잘 풀렸다: 모델 한계 7/12, 점·마블 무늬 8/12, 자세로 가림 6/6. 겨냥하지 않은 데이터 품질은 1/9, 새끼·드문 털색은 7/28만 풀렸다. 이 둘은 Train에 그런 사진을 더 모아야 풀린다.
- 주의: 이 해결 수는 오차 분석 모델(실행 1회)과 처방 모델(시드 42, 실행 1회)을 사진 한 장씩 비교한 것이라 실행 간 흔들림이 섞여 있다. 처방 없이 같은 설정을 다시 돌려도 오분류가 93장에서 120장으로 달라졌다(README [재현 방법](../README.md#재현-방법)). 그래서 효과의 결론은 위 시드 3개 평균으로 내고, 태그별 해결 수는 어느 원인이 풀리는 경향인지 보는 참고로만 쓴다.

### 데이터 증강: 정답이 바뀌지 않는 변형으로 사진 늘리기

**이 방법은 어디서 왔나** (원 논문에서: Simard 외 2003, Krizhevsky 외 2012, Szegedy 외 2015, Zhong 외 2020). 위 처방의 강한 증강(작게 자르기, Random Erasing)과, 모든 미세 조정·LP-aug가 쓴 무작위 자르기·좌우 뒤집기의 원전이다.

**논문**: P. Y. Simard, D. Steinkraus, J. C. Platt 2003, *Best Practices for Convolutional Neural Networks Applied to Visual Document Analysis* (ICDAR). A. Krizhevsky, I. Sutskever, G. E. Hinton 2012, *ImageNet Classification with Deep Convolutional Neural Networks* (NIPS) 4.1절. C. Szegedy 외 2015, *Going Deeper with Convolutions* (CVPR, arXiv 1409.4842) 6절. Z. Zhong, L. Zheng, G. Kang, S. Li, Y. Yang 2020, *Random Erasing Data Augmentation* (AAAI, arXiv 1708.04896).

| 이 저장소의 증강 | 코드 | 가장 가까운 원전 |
|---|---|---|
| 무작위 자르기 + 좌우 뒤집기 | `train_transform`: `RandomResizedCrop(scale=(0.5, 1.0))`, `RandomHorizontalFlip` | Krizhevsky 외 2012(256×256 사진에서 224×224 조각을 무작위로 자르고 좌우 뒤집기), Szegedy 외 2015(넓이 8\~100%, 가로세로 비 3/4\~4/3인 조각. torchvision `RandomResizedCrop`의 기본값이 이 범위다) |
| 더 작게 자르기 | `src/track_a/improve_pet.py`: `scale=(0.25, 1.0)` | Szegedy 외 2015 |
| 밝기·대비·채도 흔들기 | `src/track_a/improve_pet.py`: `ColorJitter(0.4, 0.4, 0.3)` | 원전을 확인하지 않았다 |
| Random Erasing | `src/track_a/improve_pet.py`: `RandomErasing(p=0.5, scale=(0.02, 0.2))` | Zhong 외 2020(논문 실험값은 확률 0.5, 지우는 넓이 비율 0.02\~0.4) |

**원문에서**

> "The most important practice is getting a training set as large as possible: we expand the training set by adding a new form of distorted data." (Simard 외 2003, Abstract)

가장 중요한 요령은 Train을 최대한 크게 만드는 것이고, 그래서 일그러뜨린 사진을 더했다.

> "The easiest and most common method to reduce overfitting on image data is to artificially enlarge the dataset using label-preserving transformations" (Krizhevsky 외 2012, Section 4.1)
>
> "This increases the size of our training set by a factor of 2048, though the resulting training examples are, of course, highly interdependent." (Krizhevsky 외 2012, Section 4.1)

이미지의 과적합을 줄이는 가장 쉬운 방법은 **정답이 바뀌지 않는 변형**으로 데이터를 늘리는 것이다. 자르는 위치가 가로 32 × 세로 32 = 1,024가지이고 뒤집기까지 2배라 2,048배가 된다. 다만 이렇게 만든 사진들은 서로 매우 닮았다.

> "In training, Random Erasing randomly selects a rectangle region in an image and erases its pixels with random values." (Zhong 외 2020, Abstract)

학습 때 사진의 직사각형 구역 하나를 무작위로 골라 무작위 값으로 지운다. 가려진 사진에 강해지게 하려는 것이다.

**이 과제와 연결**: [규제 비교 실험](06_diagnosis_regularization.md#비교-실험)에서 증강은 사진이 가장 적은 K=10(60장)에서 Test +2.61 ± 0.37%p로 가장 효과가 컸지만, K=40(240장)에서는 −0.37 ± 0.56%p로 사라졌다. "2,048배라도 서로 매우 닮았다"는 원문의 단서처럼, 증강은 진짜 새 사진을 대신하지 못한다. [오차 분석 뒤 처방](#오차-분석과-개선)에서는 작게 자르기·색 흔들기·Random Erasing을 고해상도와 함께 넣어 "자세로 가림" 오분류 6건이 모두 풀렸다. 다만 해상도와 증강을 함께 바꿨으므로 Random Erasing만의 몫은 따로 재지 않았다.

### 계보: 대규모 사전 학습(ViT, CLIP)과 남은 한계

위 오차 분석에서 가장 큰 몫(클래스 유사성 60.2%)은 처방 뒤에도 다 풀리지 않았다. 계보의 다음 단계가 바로 이 문제, 즉 특징 자체의 질을 키운 쪽이다.

**대규모 사전 학습 (ViT 2021, CLIP 2021)**: 이제는 모델 구조보다 **사전 학습 데이터의 규모**가 핵심이 되었다. ViT는 사진을 작은 정사각형 조각(예: 16×16 픽셀)으로 잘라 Transformer에 넣고 3억 장(JFT-300M)으로 사전 학습했다. CLIP은 인터넷의 사진-글 짝 4억 개로 학습해, 품종 이름만 글로 주면 **학습 사진 0장으로** 분류한다(zero-shot).

**원문에서 확인한 핵심 문장** (PDF에서 글자를 뽑아 대조. 쪽은 PDF 쪽)

> "Transformers lack some of the inductive biases inherent to CNNs, such as translation equivariance and locality, and therefore do not generalize well when trained on insufficient amounts of data." (Dosovitskiy 외 2021, ViT, Section 1, pp. 1–2)

Transformer에는 CNN이 타고난 가정(물체가 옮겨져도 같은 필터로 찾기, 가까운 픽셀끼리 보기)이 없어서, 데이터가 부족하면 일반화가 잘 안 된다. 그래서 ViT는 3억 장 규모의 사전 학습이 필요했다. 사진 수십 장인 이 과제에서 CNN을 쓴 것과 같은 이유다.

> "we match the accuracy of the original ResNet-50 on ImageNet zero-shot without needing to use any of the 1.28 million training examples it was trained on." (Radford 외 2021, CLIP, Abstract, p. 1)

CLIP은 ImageNet 학습 사진 128만 장을 한 장도 쓰지 않고 ResNet-50과 같은 정확도를 냈다.

**숫자로 본 흐름 (2): Oxford-IIIT Pet 37품종 (이 과제 데이터의 전체판)**

| 방법 | 연도 | 학습에 쓴 Pet 사진 | 정확도 | 출처 |
|---|---|---|---|---|
| 손설계 특징 + SVM (Parkhi 외, 정답 분할 사용) | 2012 | 품종당 약 100장(Train + Validation) | 59.21% | Parkhi 외 2012 ([원 논문 발췌](02_cnn_resnet.md#oxford-iiit-pet-이-과제-데이터의-원-논문)) |
| 사람 (예시 0장 / 1장 / 2장) | 2021 | 0 / 1 / 2장 | 53.7% / 75.7% / 75.7% | CLIP 논문 Table 2, p. 17 (클래스별 평균 정확도) |
| CLIP (zero-shot) | 2021 | **0장** | 93.5% | CLIP 논문 Table 2, p. 17 |
| BiT-L (ResNet152x4) 미세 조정 | 2020 | 전체 Train | 96.62% | ViT 논문 Table 2 |
| ViT-H/14 미세 조정 | 2021 | 전체 Train | 97.56% | ViT 논문 Table 2 |
| *(참고) 이 과제: 고양이 6품종, ResNet18* | | 품종당 40장 | LP 0.834, FT 0.844\~0.846 | [실험 결과](03_transfer_learning.md#실험-설정과-결과) |

이 과제는 6품종(그중 3쌍은 일부러 비슷한 품종)이고 Train이 품종당 40장이라 37품종 결과와 바로 비교할 수 없다. 표가 보여 주는 것은 **같은 데이터에서 2012년 59% → 2021년 97%** 라는 흐름과, 그 대부분이 "모델이 무엇으로 사전 학습했는가"에서 왔다는 점이다.

**이 과제의 결과와의 연결**

- **남은 오류의 60.2%가 클래스 유사성**이었다. 이것은 학습 방식(LP냐 FT냐)보다 **특징의 질** 문제다. ResNet18은 ImageNet 1000종(그중 집고양이 5종)을 가르도록 배운 특징이라 "구리색 눈 vs 초록 눈" 같은 미세한 단서에 약하다. 계보의 다음 단계(CLIP, ViT)가 바로 더 큰 사전 학습으로 특징 자체를 좋게 만든 것이다.

**이 과제의 한계를 푸는 후속 방법** (대표 모델과 정직한 한계)

| 이 과제의 한계 (숫자) | 후속 방법 | 무엇이 바뀌나 | 정직한 한계 |
|---|---|---|---|
| 비슷한 품종 혼동이 오류의 60.2%, 신뢰도 0.9 이상 오답 37건 | **CLIP** (zero-shot 또는 CLIP 특징 위 LP) | 4억 개 사진-글 짝으로 배운 특징. 37품종 zero-shot 93.5% | 사전 학습 데이터·계산을 우리가 재현할 수 없다. 학습 데이터에 Pet 같은 인터넷 사진이 얼마나 겹치는지는 이 저장소에서 확인하지 않았다 |
| 같은 | **ViT** (대규모 사전 학습 후 미세 조정) | 37품종 전체 Train으로 97.56% | 원 논문 최고 모델은 사전 학습에 TPUv3 2.5k 코어-일이 들었다(Table 2). 사진 수십 장만으로 처음부터 학습하면 CNN보다 불리하다(위 인용) |

---

[← 이전: 전이 학습과 미세 조정 (트랙 A)](03_transfer_learning.md) · [README](../README.md) · [다음: 시계열 예측과 RNN 계열 (트랙 B) →](05_time_series.md)
