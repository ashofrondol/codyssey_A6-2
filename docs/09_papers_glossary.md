# 용어 사전과 관련 논문

자주 나오는 용어, 이 과제에서 쓴 방법의 원 논문 목록과 발췌 위치, 방법론의 계보와 참고 자료를 모았다.

[← 이전: 활성화 함수, 실제 프레임워크와 비교](08_frameworks_activations.md) · [README](../README.md)

## 목차

- [용어 사전](#용어-사전)
- [관련 논문 한눈에 보기](#관련-논문-한눈에-보기)
  - [방법론 계보: 이 과제의 방법은 어디쯤인가](#방법론-계보-이-과제의-방법은-어디쯤인가)
- [참고 자료와 출처](#참고-자료와-출처)

## 용어 사전

| 용어 | 뜻 |
|---|---|
| Epoch | Train 데이터를 한 바퀴 모두 학습한 횟수 |
| 미니배치 | 한 번에 묶어서 학습하는 표본 묶음(여기서는 16장 또는 64개 창) |
| Few-shot | 클래스당 표본이 아주 적은 상황(이 과제는 50장 미만) |
| 사전 학습(Pretrained) | 다른 큰 데이터로 미리 학습해 둔 가중치 |
| Fine-tuning | 사전 학습 가중치를 새 과제에 맞게 조금 더 학습 |
| Linear Probing | 몸통은 얼리고 마지막 선형 분류기만 학습 |
| BatchNorm | 층 출력을 배치 평균·분산으로 정규화하는 층 |
| Softmax | 점수를 합이 1인 확률로 바꾸는 함수 |
| 신뢰도 | 모델이 고른 클래스에 준 확률 |
| 혼동 행렬 | 실제(행) × 예측(열)별 개수 표 |
| 창(window) | 예측 하나에 쓰는 과거 날짜 수 |
| 랜덤 워크 | 다음 값 = 지금 값 + 예측 불가능한 잡음인 수열 |
| 외삽 | 학습 때 본 범위 밖의 값을 예측하는 것 |
| 조기 종료 | Validation Loss가 더 나아지지 않으면 학습을 멈추고 최저점 가중치로 되돌림 |
| Adam | 파라미터마다 기울기의 이동 평균과 제곱 이동 평균으로 걸음 크기를 정하는 최적화 방법 |
| AdamW | Adam에서 가중치 감소(weight decay)를 기울기 계산과 떼어 따로 하는 방법 |
| 기울기 클리핑 | 기울기 전체의 길이가 정한 값을 넘으면 방향은 두고 길이만 줄이는 것 |
| 하이퍼파라미터 | 사람이 정하는 설정값(학습률, 층 수, 창 길이 등) |

## 관련 논문 한눈에 보기

각 방법의 원 논문 발췌는 본문에서 그 방법을 처음 설명하는 곳에 **이 방법은 어디서 왔나** 표시와 함께 붙였다. 이 절은 그 발췌들의 목록이다(첫 칸을 누르면 해당 문서의 위치로 간다). 숫자는 모두 원문(arXiv, 학술지 PDF, 공식 문서)에서 직접 확인한 것이고, 확인하지 못한 것은 쓰지 않았다.

논문마다 **원문에서** 칸에 핵심 문장을 영어 그대로 옮겼다(따옴표 안은 원문, 괄호 안은 위치). 아래에 우리말 뜻과 이 과제의 어디에 해당하는지를 적었다. 원문을 구하지 못했거나 글자를 읽을 수 없는 스캔본(Gers 외 1999, Bengio 외 1994)은 인용하지 않고 요지만 적었다. Fama 1970은 글자를 읽을 수 있는 JSTOR 사본을 찾아 인용을 더했다. 인용문은 PDF에서 글자를 뽑아 원문과 대조했다(줄바꿈 하이픈과 띄어쓰기만 정리). 이 과제의 방법이 기존 연구 흐름의 어디에 있는지는 본문의 "계보" 절들에 주제별로 나눠 적었고, 이 절 끝의 [방법론 계보](#방법론-계보-이-과제의-방법은-어디쯤인가)에 한눈에 모았다.

| 방법 | 코드 위치 | 원 논문 | 원문 확인 |
|---|---|---|---|
| [합성곱 신경망(가중치 공유)](02_cnn_resnet.md#cnn-같은-필터를-위치마다-다시-쓰는-신경망) | `torchvision.models.resnet18` (`src/track_a/transfer_learning.py`) | LeCun 외 1998 | 확인 (저자 사본) |
| [잔차 연결(ResNet18)](02_cnn_resnet.md#resnet-층을-깊게-쌓아도-학습이-되게-한-지름길-연결) | `src/track_a/transfer_learning.py` `build_model` | He 외 2016 | 확인 |
| [ImageNet 사전 학습 가중치](02_cnn_resnet.md#imagenet-사전-학습-가중치가-배운-데이터) | `ResNet18_Weights.IMAGENET1K_V1` | Deng 외 2009, Russakovsky 외 2015 | 확인 |
| [BatchNorm(얼린 층은 평가 모드)](02_cnn_resnet.md#batchnorm-추론-때는-모집단-통계를-쓴다) | ResNet18 내부, `src/track_a/transfer_learning.py` `build_model` | Ioffe & Szegedy 2015 | 확인 |
| [He 초기화(Scratch)](03_transfer_learning.md#he-초기화-처음부터-학습할-때의-시작값) | torchvision ResNet의 `kaiming_normal_` | He 외 2015 | 확인 |
| [전이 학습(LP, 미세 조정)](03_transfer_learning.md#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지) | `src/track_a/transfer_learning.py`, `src/experiments/lp_augment_experiment.py` | Yosinski 외 2014, DeCAF, Razavian 외 2014, R-CNN, ULMFiT, Kornblith 외 2019, He 외 2019, Kumar 외 2022, Alain & Bengio 2016 | 확인 |
| [데이터셋](02_cnn_resnet.md#oxford-iiit-pet-이-과제-데이터의-원-논문) | `src/track_a/pet_data.py` | Parkhi 외 2012 | 확인 |
| [데이터 증강(자르기, 뒤집기, Random Erasing)](04_error_analysis.md#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기) | `src/track_a/pet_data.py` `train_transform`, `src/track_a/improve_pet.py` | Simard 외 2003, Krizhevsky 외 2012, Szegedy 외 2015, Zhong 외 2020 | 확인 |
| [Adam](03_transfer_learning.md#adam-파라미터마다-걸음-크기를-맞추는-최적화) | `src/track_b/ts_models.py` `train_model`, `src/experiments/experiment_regularization.py` | Kingma & Ba 2015 | 확인 |
| [AdamW, Cosine 학습률 감소](03_transfer_learning.md#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기) | `src/track_a/transfer_learning.py`, `src/experiments/experiment_regularization.py` | Loshchilov & Hutter 2019, 2017 | 확인 |
| [Dropout](06_diagnosis_regularization.md#dropout-학습-때-뉴런을-무작위로-끄기) | `src/track_b/ts_models.py` `RNNRegressor`, `src/experiments/experiment_regularization.py` | Srivastava 외 2014 | 확인 |
| [Label smoothing](06_diagnosis_regularization.md#label-smoothing-정답에-100-확신하지-않게) | `src/experiments/experiment_regularization.py` | Szegedy 외 2016 | 확인 |
| [조기 종료](06_diagnosis_regularization.md#조기-종료-언제-멈출까) | `src/track_b/ts_models.py` `train_model`(`patience`), `src/track_a/transfer_learning.py` `run` | Prechelt 1998 | 확인 (KIT 저장소 사본) |
| [RNN(Elman), BPTT](05_time_series.md#rnn과-bptt-순환-신경망의-원형과-학습법) | `src/track_b/ts_models.py` (`nn.RNN`, `loss.backward()`) | Elman 1990, Werbos 1990 | 확인 |
| [기울기 소실·폭발, 기울기 클리핑](05_time_series.md#기울기-소실폭발과-기울기-클리핑) | `src/track_b/ts_models.py` `train_model`(`clip_grad_norm_`) | Bengio 외 1994, Pascanu 외 2013 | Pascanu 외만 확인 (Bengio 외 1994는 못 함) |
| [LSTM, Adding Problem](05_time_series.md#lstm과-adding-problem) | `src/track_b/ts_models.py`, `src/track_b/attention_experiment.py` | Hochreiter & Schmidhuber 1997 | 확인 (망각 문의 Gers 외 1999는 못 함) |
| [GRU](05_time_series.md#gru-문을-2개로-줄인-lstm) | `src/track_b/ts_models.py` | Cho 외 2014, Chung 외 2014 | 확인 |
| [Additive Attention](07_tuning_attention.md#attention-먼-곳을-직접-보는-장치) | `src/track_b/ts_models.py` `AdditiveAttention` | Bahdanau 외 2015 | 확인 |
| [Random Search](07_tuning_attention.md#random-search-격자보다-무작위가-나은-이유) | `src/track_b/hparam_search.py` | Bergstra & Bengio 2012 | 확인 |
| [Naive(랜덤 워크) 기준선](05_time_series.md#주가-예측에서-naive랜덤-워크를-이기기-어려운-이유) | `src/track_b/baselines.py` | Fama 1970, Meese & Rogoff 1983, Makridakis 외 2018 | 확인 |
| [지수 평활(EMA 베이스라인)](05_time_series.md#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델) | `src/track_b/baselines.py` `ema` | Holt 1957, Brown 1959, Winters 1960 | 원 논문은 확인 못 함. 연도와 저자는 Hyndman & Athanasopoulos 교과서(fpp3) 8장에서 확인 |
| [ARIMA(비교용으로만 실행)](05_time_series.md#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델) | `src/experiments/compare_frameworks.py` | Box & Jenkins 1970 | 원 책은 확인 못 함. fpp3 9장에서 확인 |
| [방법론 계보에 나오는 앞뒤 연구](#방법론-계보-이-과제의-방법은-어디쯤인가) (SIFT, HOG, VGG, ProtoNet, Chen 외, Tian 외, ViT, CLIP, GARCH, Informer, DLinear) | 코드 없음 (위치 설명용) | 각 절 참고 | 확인 (Engle 1982 ARCH만 못 함) |

### 방법론 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: 두 트랙이 푸는 문제(적은 사진으로 비슷한 품종 가르기, 내일 주가 맞히기)를 예전에는 어떻게 풀었는지, 이 과제가 쓴 방법이 그 흐름의 어디에 있는지, 그 뒤에 무엇이 나왔는지. 다른 문서에서 이미 인용한 논문(ResNet, DeCAF, R-CNN, LSTM, GRU, Attention, Fama, Makridakis 등)은 여기서 다시 인용하지 않고 이름만 쓴다.

**한 줄 요약**: 트랙 A는 **2014\~2016년의 방법**(사전 학습 CNN + LP/미세 조정)에 서 있고, 그 뒤 연구(2019\~2020)가 "few-shot에서는 얼린 특징 + 선형 분류기가 의외로 강하다"고 확인했다. 트랙 B의 베이스라인은 **1950\~70년대 방법**(이동평균, 지수 평활, 랜덤 워크)이고 딥러닝은 **1997\~2015년 방법**(LSTM, GRU, Attention)이다. 최근 연구(2023)는 "복잡한 Transformer보다 단순 선형이나 '마지막 값 그대로'가 나은 데이터가 있다"고 보고했고, 이 과제의 결과(Naive 3.120 ≈ GRU 3.132)도 그 쪽이다.

주제별 계보는 본문에서 그 방법을 설명한 뒤에 있다. 그림([figures/lineage.png](../figures/lineage.png))은 첫 계보 절에 있다.

| 트랙 | 계보 | 본문 위치 |
|---|---|---|
| A | 손으로 설계한 특징(SIFT, HOG) → CNN(AlexNet, VGG, ResNet) | [계보: 손으로 설계한 특징 → CNN → 깊은 CNN](02_cnn_resnet.md#계보-손으로-설계한-특징--cnn--깊은-cnn) (트랙 A 층별 역할 뒤) |
| A | CNN → 전이 학습(DeCAF, R-CNN, LP와 미세 조정) | [전이 학습 전략](03_transfer_learning.md#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지)의 "계보에서의 자리" (문서 뒤쪽 "더 읽기") |
| A | few-shot 전용 방법(ProtoNet) → "좋은 특징이면 단순해도 된다"(Chen 외, Tian 외) | [계보: few-shot 전용 방법과 단순한 LP](03_transfer_learning.md#계보-few-shot-전용-방법과-단순한-lp) (문서 뒤쪽 "더 읽기") |
| A | 대규모 사전 학습(ViT, CLIP) | [계보: 대규모 사전 학습(ViT, CLIP)과 남은 한계](04_error_analysis.md#계보-대규모-사전-학습vit-clip과-남은-한계) (오차 분석 뒤) |
| B | 이동평균·지수 평활 → ARIMA → GARCH → RNN/LSTM/GRU → Transformer → 다시 단순 모델 | [계보: 이동평균·ARIMA → … → 다시 단순 모델](05_time_series.md#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델) (베이스라인과 딥러닝 비교 뒤) |

## 참고 자료와 출처

- 과제 명세: Codyssey 과제 원문 (저장소에 올리지 않음)
- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and Dogs. CVPR. https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/parkhi12a.pdf (Oxford-IIIT Pet, CC BY-SA 4.0)
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR. https://arxiv.org/abs/1512.03385 (ResNet)
- torchvision ResNet18 문서: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE 86(11), 2278–2324. https://doi.org/10.1109/5.726791 (CNN의 세 가지 생각. 확인한 사본: http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf)
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image Database. CVPR. https://wordnet.cs.princeton.edu/papers/imagenet_cvpr09.pdf
- Russakovsky, O. et al. (2015). ImageNet Large Scale Visual Recognition Challenge. IJCV 115, 211–252. https://arxiv.org/abs/1409.0575 (ILSVRC 1000종 데이터)
- Ioffe, S., Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML. https://arxiv.org/abs/1502.03167
- He, K., Zhang, X., Ren, S., Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. ICCV. https://arxiv.org/abs/1502.01852 (He 초기화)
- Simard, P. Y., Steinkraus, D., Platt, J. C. (2003). Best Practices for Convolutional Neural Networks Applied to Visual Document Analysis. ICDAR. https://www.microsoft.com/en-us/research/publication/best-practices-for-convolutional-neural-networks-applied-to-visual-document-analysis/ (데이터 증강)
- Szegedy, C. et al. (2015). Going Deeper with Convolutions. CVPR. https://arxiv.org/abs/1409.4842 (6절, 무작위 크기 자르기)
- Zhong, Z., Zheng, L., Kang, G., Li, S., Yang, Y. (2020). Random Erasing Data Augmentation. AAAI. https://arxiv.org/abs/1708.04896
- Yosinski, J., Clune, J., Bengio, Y., Lipson, H. (2014). How transferable are features in deep neural networks? NIPS. https://arxiv.org/abs/1411.1792
- Zeiler, M. D., Fergus, R. (2014). Visualizing and Understanding Convolutional Networks. ECCV. https://arxiv.org/abs/1311.2901 (층마다 찾는 특징)
- Donahue, J. et al. (2014). DeCAF: A Deep Convolutional Activation Feature for Generic Visual Recognition. ICML. https://arxiv.org/abs/1310.1531 (얼린 특징 + 선형 분류기)
- Razavian, A. S., Azizpour, H., Sullivan, J., Carlsson, S. (2014). CNN Features off-the-shelf: an Astounding Baseline for Recognition. CVPR Workshops. https://arxiv.org/abs/1403.6382 (얼린 특징 + 증강)
- Girshick, R., Donahue, J., Darrell, T., Malik, J. (2014). Rich feature hierarchies for accurate object detection and semantic segmentation. CVPR. https://arxiv.org/abs/1311.2524 (사전 학습 후 미세 조정)
- Alain, G., Bengio, Y. (2016). Understanding intermediate layers using linear classifier probes. https://arxiv.org/abs/1610.01644 (probe라는 이름)
- Howard, J., Ruder, S. (2018). Universal Language Model Fine-tuning for Text Classification. ACL. https://arxiv.org/abs/1801.06146 (층마다 다른 학습률, 차례로 풀기)
- Kornblith, S., Shlens, J., Le, Q. V. (2019). Do Better ImageNet Models Transfer Better? CVPR. https://arxiv.org/abs/1805.08974 (얼린 특징 vs 미세 조정 vs 처음부터 학습)
- He, K., Girshick, R., Dollár, P. (2019). Rethinking ImageNet Pre-training. ICCV. https://arxiv.org/abs/1811.08883 (처음부터 학습)
- Kumar, A., Raghunathan, A., Jones, R., Ma, T., Liang, P. (2022). Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. ICLR. https://arxiv.org/abs/2202.10054 (LP vs FT, LP-FT)
- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. https://arxiv.org/abs/1706.03762 (내적 Attention, [Attention의 원리](07_tuning_attention.md#attention의-원리)에서 비교용으로만 설명)
- Elman, J. L. (1990). Finding Structure in Time. Cognitive Science 14, 179–211. https://doi.org/10.1207/s15516709cog1402_1 (단순 순환 신경망)
- Werbos, P. J. (1990). Backpropagation Through Time: What It Does and How to Do It. Proceedings of the IEEE 78(10), 1550–1560. https://doi.org/10.1109/5.58337 (BPTT)
- Bengio, Y., Simard, P., Frasconi, P. (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult. IEEE Transactions on Neural Networks 5(2), 157–166. https://doi.org/10.1109/72.279181 (원문 확인 못 함)
- Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training recurrent neural networks. ICML. https://arxiv.org/abs/1211.5063 (기울기 소실·폭발, 기울기 클리핑)
- Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735 (LSTM, Adding Problem. 인용의 절 번호는 원문 기준)
- Gers, F. A., Schmidhuber, J., Cummins, F. (1999). Learning to Forget: Continual Prediction with LSTM. Technical Report IDSIA-01-99. (망각 문)
- Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. https://arxiv.org/abs/1406.1078 (GRU)
- Chung, J., Gulcehre, C., Cho, K., Bengio, Y. (2014). Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling. https://arxiv.org/abs/1412.3555
- Bahdanau, D., Cho, K., Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR. https://arxiv.org/abs/1409.0473 (Additive Attention)
- Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR. https://arxiv.org/abs/1412.6980
- Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR. https://arxiv.org/abs/1711.05101 (AdamW)
- Loshchilov, I., Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR. https://arxiv.org/abs/1608.03983 (Cosine 학습률 감소)
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15, 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. CVPR. https://arxiv.org/abs/1512.00567 (7절, Label smoothing)
- Prechelt, L. (1998). Early Stopping — But When? In Orr, G. B., Müller, K.-R. (eds.), Neural Networks: Tricks of the Trade, LNCS 1524. https://doi.org/10.1007/3-540-49430-8_3 (확인한 사본: KIT 저장소 https://publikationen.bibliothek.kit.edu/7498/1832)
- Bergstra, J., Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. JMLR 13, 281–305. https://www.jmlr.org/papers/volume13/bergstra12a/bergstra12a.pdf
- Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. Journal of Finance 25(2), 383–417. https://doi.org/10.2307/2325486 (JSTOR 사본으로 확인)
- Meese, R. A., Rogoff, K. (1983). Empirical exchange rate models of the seventies: Do they fit out of sample? Journal of International Economics 14, 3–24. https://doi.org/10.1016/0022-1996(83)90017-X
- Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2018). Statistical and Machine Learning forecasting methods: Concerns and ways forward. PLoS ONE 13(3): e0194889. https://doi.org/10.1371/journal.pone.0194889
- Krizhevsky, A., Sutskever, I., Hinton, G. E. (2012). ImageNet Classification with Deep Convolutional Neural Networks. NIPS. https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html (구조 그림 방식, 4.1절 데이터 증강)
- (방법론 계보) Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. IJCV 60(2), 91–110. 확인한 저자 사본: https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf (SIFT)
- (방법론 계보) Dalal, N., Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR. 확인한 저자 사본: https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf (HOG)
- (방법론 계보) Simonyan, K., Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. ICLR. https://arxiv.org/abs/1409.1556 (VGG, Table 7)
- (방법론 계보) Snell, J., Swersky, K., Zemel, R. (2017). Prototypical Networks for Few-shot Learning. NeurIPS. https://arxiv.org/abs/1703.05175 (ProtoNet)
- (방법론 계보) Chen, W.-Y., Liu, Y.-C., Kira, Z., Wang, Y.-C. F., Huang, J.-B. (2019). A Closer Look at Few-shot Classification. ICLR. https://arxiv.org/abs/1904.04232
- (방법론 계보) Tian, Y., Wang, Y., Krishnan, D., Tenenbaum, J. B., Isola, P. (2020). Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need? ECCV. https://arxiv.org/abs/2003.11539
- (방법론 계보) Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR. https://arxiv.org/abs/2010.11929 (ViT, Table 2)
- (방법론 계보) Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML. https://arxiv.org/abs/2103.00020 (CLIP, Table 1·2)
- (방법론 계보) Hyndman, R. J., Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts. 8장 https://otexts.com/fpp3/expsmooth.html , 9장 https://otexts.com/fpp3/arima.html (지수 평활의 기원 Holt 1957·Brown 1959·Winters 1960, ARIMA와 Box & Jenkins 1970. 원 논문·원 책은 확인 못 함)
- (방법론 계보) Engle, R. F. (1982). Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation. Econometrica 50(4), 987–1007. https://doi.org/10.2307/1912773 (ARCH. 원문 확인 못 함, Bollerslev 1986의 설명으로만 인용)
- (방법론 계보) Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity. Journal of Econometrics 31, 307–327. https://doi.org/10.1016/0304-4076(86)90063-1 (GARCH. 확인한 저자 사본: https://public.econ.duke.edu/~boller/Published_Papers/joe_86.pdf)
- (방법론 계보) Zhou, H. et al. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. AAAI. https://arxiv.org/abs/2012.07436
- (방법론 계보) Zeng, A., Chen, M., Zhang, L., Xu, Q. (2023). Are Transformers Effective for Time Series Forecasting? AAAI. https://arxiv.org/abs/2205.13504 (DLinear, Table 2)
- yfinance (Apache-2.0). AAPL 데이터는 Yahoo 약관에 따라 저장소에 올리지 않았다.

---

[← 이전: 활성화 함수, 실제 프레임워크와 비교](08_frameworks_activations.md) · [README](../README.md)
