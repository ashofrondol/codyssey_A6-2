# A6-2 : AI가 어디서 자꾸 틀리는지 찾아내서 더 똑똑하게 만들기

> 분야: 딥러닝 · 학습시간: 80시간 · 필수
>
> 과제 명세 원문: [docs/A6-2.pdf](docs/A6-2.pdf) · 개념 공부 순서: [STUDY.md](STUDY.md)

두 트랙에서 **베이스라인 → 딥러닝 → 편향/분산 진단과 오차 분석 → 개선과 측정**의 성능 개선 사이클을 돌렸다.

- **트랙 A (이미지, Few-shot 전이 학습)**: Oxford-IIIT Pet의 고양이 6품종을 클래스당 5\~40장으로 학습했다. ImageNet 사전 학습 ResNet18의 학습 범위(LP, FT-layer4, FT-full)를 비교하고, Test에서 틀린 93장을 모두 태깅한 뒤 원인에 맞춘 처방을 시험했다.
- **트랙 B (시계열, AAPL 일봉)**: 베이스라인 9개를 먼저 측정한 뒤 LSTM/GRU로 다음 날 종가를 예측했다. 누수 방지 규칙 4개는 코드로 자동 검사했다.

## 목차

- [결과 요약](#결과-요약)
- [명세 기준 통과 여부](#명세-기준-통과-여부)
- [설치와 실행](#설치와-실행)
- [재현 방법](#재현-방법)
- [프로젝트 구조](#프로젝트-구조)
- [데이터](#데이터)
  - 원 논문: [Oxford-IIIT Pet](#oxford-iiit-pet-이-과제-데이터의-원-논문)
- [트랙 A: Few-shot 전이 학습](#트랙-a-few-shot-전이-학습)
  - 원 논문: [CNN](#cnn-같은-필터를-위치마다-다시-쓰는-신경망), [ResNet](#resnet-층을-깊게-쌓아도-학습이-되게-한-지름길-연결), [ImageNet](#imagenet-사전-학습-가중치가-배운-데이터), [전이 학습(Yosinski 외)](#전이-학습-앞쪽-층은-어디에나-쓸모-있다), [전이 학습 전략(LP, 미세 조정)](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지), [BatchNorm](#batchnorm-추론-때는-모집단-통계를-쓴다), [He 초기화](#he-초기화-처음부터-학습할-때의-시작값), [Adam](#adam-파라미터마다-걸음-크기를-맞추는-최적화), [AdamW와 Cosine 학습률](#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기), [데이터 증강](#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기)
  - 계보: [손으로 설계한 특징 → CNN](#계보-손으로-설계한-특징--cnn--깊은-cnn), [few-shot과 단순한 LP](#계보-few-shot-전용-방법과-단순한-lp), [대규모 사전 학습](#계보-대규모-사전-학습vit-clip과-남은-한계)
- [트랙 B: 시계열 예측과 베이스라인 비교](#트랙-b-시계열-예측과-베이스라인-비교)
  - 원 논문: [RNN과 BPTT](#rnn과-bptt-순환-신경망의-원형과-학습법), [기울기 소실·폭발과 클리핑](#기울기-소실폭발과-기울기-클리핑), [LSTM](#lstm과-adding-problem), [GRU](#gru-문을-2개로-줄인-lstm), [Naive(랜덤 워크)](#주가-예측에서-naive랜덤-워크를-이기기-어려운-이유)
  - 계보: [이동평균·ARIMA → … → 다시 단순 모델](#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델)
- [편향/분산 진단](#편향분산-진단)
- [규제 종류별 설명과 비교 실험](#규제-종류별-설명과-비교-실험)
  - 원 논문: [Dropout](#dropout-학습-때-뉴런을-무작위로-끄기), [Label smoothing](#label-smoothing-정답에-100-확신하지-않게), [조기 종료](#조기-종료-언제-멈출까)
- [누수 방지](#누수-방지)
- [필수 시각화 4종](#필수-시각화-4종)
- [보너스 1: Hyperparameter Tuning](#보너스-1-hyperparameter-tuning)
  - 원 논문: [Random Search](#random-search-격자보다-무작위가-나은-이유)
- [보너스 2: Attention](#보너스-2-attention)
  - 원 논문: [Attention](#attention-먼-곳을-직접-보는-장치)
- [활성화 함수의 모양과 쓰임](#활성화-함수의-모양과-쓰임)
- [실제 프레임워크와 비교](#실제-프레임워크와-비교)
- [관련 논문 한눈에 보기](#관련-논문-한눈에-보기)
- [명세에서 확인할 점](#명세에서-확인할-점)
- [참고 자료와 출처](#참고-자료와-출처)

**원 논문 발췌 읽는 법**: 이 과제에서 쓴 방법마다, 본문에서 그 방법을 처음 설명하는 곳 바로 뒤에 **이 방법은 어디서 왔나** 표시로 원 논문을 붙였다(예: 데이터 절 뒤에 Oxford-IIIT Pet 논문, ResNet18 층별 역할 뒤에 CNN·ResNet·ImageNet 논문, 시계열 모델 층별 역할 뒤에 RNN·LSTM·GRU 논문). **원문에서** 아래의 따옴표 안은 논문 원문 그대로이고, 괄호 안은 그 위치다. 이 방법들이 연구 흐름의 어디쯤인지는 같은 자리의 **계보** 절에 나눠 적었다. 전체 목록과 원문 확인 여부는 끝의 [관련 논문 한눈에 보기](#관련-논문-한눈에-보기)에 있다.

## 결과 요약

| 항목 | 결과 |
|---|---|
| 트랙 A: LP vs Fine-tuning | 실행 1회 비교에서는 K=5에서 **LP**(Test 0.621, FT보다 3.8\~4.3%p 높음), K≥10에서 Fine-tuning이 앞섰다. 그러나 그 LP에는 증강이 없었다. **LP에도 같은 증강을 넣고 시드 3개로 다시 재자** K=10에서 LP-aug 0.764 ± 0.008, FT-layer4 0.755 ± 0.002, FT-full 0.747 ± 0.016으로 **비슷했다**. K=20, 40에서도 LP-aug(0.827, 0.851)가 FT의 실행 1회 결과와 같거나 조금 높다 ([재실험](#재실험-lp에도-같은-증강을-넣으면)) |
| 트랙 A: Scratch 대비 전이 학습 | K=40 Test 0.531 → 0.844 (**+31.3%p**). 전이 학습 K=10(0.772)이 Scratch K=40보다 높다 |
| 트랙 A: 오차 분석 | 오분류 93건 전부 태깅. **클래스 유사성 60.2%**, 배경/잡음 16.1%, 모델 한계 12.9%, 데이터 품질 9.7%, 라벨 오류 1.1%. 신뢰도 0.9 이상으로 틀린 사진 37건 |
| 트랙 A: 개선 | 고해상도(320) + 강한 증강. 시드 3개 평균 Test **0.828 ± 0.025 → 0.843 ± 0.006 (+1.5%p)**, Validation 0.859 → 0.891. 시드 간 흔들림이 4분의 1로 줄었다 |
| 트랙 B: 최고 베이스라인 | **Naive** (Validation MAE 3.021, Test MAE 3.120, RMSE 4.400, MAPE 1.102%) |
| 트랙 B: 최고 딥러닝 (Validation 기준) | **v2 GRU-수익률** (Test MAE 3.132 ± 0.013, RMSE 4.391, MAPE 1.107%) |
| 트랙 B: 개선율 (Test MAE) | vs Naive **-0.38%**, vs SMA(5) **+36.65%**, vs EMA(0.5) **+15.43%**, vs SMA(20) +66.80% |
| 트랙 B: 진단 | 덜 학습(v0) → 더 오래 학습(Test MAE 33.8% 감소), 가격 외삽(v1) → 수익률 입력(8.7% 감소), 큰 LSTM은 High Variance(Train Loss 0.0024, Validation 2.137) → 정규화 후 Naive 수준. 남은 오차는 데이터에 신호가 없어서 생긴 오차 |
| 누수 검사 | **20개 검사 모두 PASS**. 일부러 만든 누수 피쳐는 오차를 38% 줄인 것처럼 속인다 |
| 보너스 1 | Random Search 24회 + Coarse-to-Fine 12회. 가장 큰 영향: weight_decay, 학습률. 최고 설정도 Test MAE 3.123(Naive 대비 -0.07%) |
| 보너스 2 | Adding Problem 길이 120에서 RNN·LSTM은 MSE 0.158(못 배움), **LSTM+Attention 0.0001**. AAPL 수익률에서는 효과 없음 |
| 규제 비교 (추가 실험) | 트랙 A LP, 시드 5개. 사진 60장(K=10)에서는 **데이터 증강이 +2.61 ± 0.37%p**로 가장 컸고, 240장(K=40)에서는 조기 종료 +0.44 ± 0.16%p. L2·AdamW·Dropout은 ±0.6%p 안, Label smoothing은 −1.5\~−2.5%p로 손해 ([규제 비교](#규제-종류별-설명과-비교-실험)) |

## 명세 기준 통과 여부

| 항목 | 명세 기준 | 결과 | 통과 |
|---|---|---|---|
| Few-shot 데이터 크기 | 클래스당 50장 미만 | 클래스당 Train 5, 10, 20, 40장 (`make_splits`가 `k < 50`을 검사) | ✅ |
| CNN 사전 학습 모델 | ResNet, EfficientNet 등 | ResNet18 (ImageNet1K_V1) | ✅ |
| Linear Probing vs Fine-tuning | 두 방식 성능 비교 | LP, FT-layer4, FT-full × K 4개 = 12개 실험 + Scratch 2개 | ✅ |
| 오차 분석표 | 최소 30건, 실패 원인 태깅과 통계 | 93건 태깅, 카테고리·세부 원인·혼동 쌍 통계 ([reports/error_analysis.md](reports/error_analysis.md)) | ✅ (태그는 AI가 붙이고 사용자가 검토, [아래](#명세에서-확인할-점)) |
| 시계열 데이터 | 1개 티커, 최소 3년 일봉 | AAPL 1,737거래일 (2020-01-02 \~ 2026-11-30, 약 6.9년) | ✅ |
| 분할 | Train/Validation/Test = 7/1/2, 시간순 | 1,215 / 174 / 348행, 시간순 (검사 PASS) | ✅ |
| 정규화 | Train 통계로만 fit | `TrainOnlyScaler`, fit 행 20\~1214 (검사 PASS) | ✅ |
| 베이스라인 | 최소 2개, 딥러닝 전에 측정 | 9개 (Naive, SMA 5/10/20, EMA 0.1/0.3/0.5, 선형회귀 시간·지연값). 딥러닝보다 먼저 측정(로그: 베이스라인 19:27:39 → 딥러닝 19:27:46)하고, 결과 파일이 없으면 딥러닝이 실행을 거부한다 | ✅ |
| LSTM/GRU | RNN 계열로 예측 | LSTM, GRU (v0\~v4) | ✅ |
| 공정 비교 | 같은 Test 구간 | 모든 모델이 같은 348일 (2025-07-15 \~ 2026-11-30) | ✅ |
| 지표와 개선율 | MAE, RMSE, MAPE, 베이스라인 대비 % | [reports/baseline_comparison.md](reports/baseline_comparison.md) | ✅ |
| 편향/분산 진단 | 각 실험의 Loss 곡선, 진단과 해결책 | 트랙 A 14개, 트랙 B 6개 실험의 곡선 기록, [reports/diagnosis.md](reports/diagnosis.md) | ✅ |
| 누수 방지 체크포인트 | 4개 항목 준수와 근거 | [reports/leakage.md](reports/leakage.md), 자동 검사 20개 PASS | ✅ |
| 필수 시각화 | 4종 | [아래](#필수-시각화-4종) | ✅ |
| 용어 통일 | Train/Validation/Test | 문서·그림·로그 모두 Train/Validation/Test | ✅ |
| 보너스 1 | Random Search 또는 Coarse-to-Fine, 시각화, 영향 분석 | 둘 다 적용, [figures/bonus_hparam_search.png](figures/bonus_hparam_search.png) | ✅ |
| 보너스 2 | Attention 또는 Transformer, 긴 시퀀스 효과 | LSTM+Attention, 길이 20/60/120 비교, [figures/bonus_attention.png](figures/bonus_attention.png) | ✅ |

## 설치와 실행

**환경**: Python 3.12, PyTorch 2.2.2(CPU). 결과는 Intel Core i9-9880H(macOS, GPU 없음)에서 만들었다. Intel Mac용 PyTorch 휠은 2.2.2가 마지막이라 버전을 고정했고, 그래서 NumPy도 2.0 미만이다.

```bash
uv sync
```

**Ubuntu 24.04 LTS (OrbStack 등 리눅스)**: 시스템 패키지와 uv를 먼저 설치하고 `uv sync --locked`를 쓴다. `fonts-nanum`은 그림의 한글(NanumGothic), `libgl1`·`libglib2.0-0t64`는 OpenCV, `libgomp1`은 병렬 계산용이다. 리눅스에서는 `pyproject.toml`의 설정에 따라 CPU 전용 `torch 2.2.2+cpu`, `torchvision 0.17.2+cpu`가 설치된다(GPU용 `nvidia-*` 패키지 없음). pip을 쓰면 `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates fontconfig fonts-nanum libgl1 libglib2.0-0t64 libgomp1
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
uv run python src/baselines.py
```

```bash
uv run python src/timeseries_rnn.py
```

```bash
uv run python src/leakage_check.py
```

```bash
uv run python src/transfer_learning.py
```

```bash
uv run python src/error_review.py
```

`error_review.py`가 만든 `data/error_review/sheet_*.png`를 보며 `reports/error_tags.csv`의 `tag`, `subtag`, `note` 칸을 채운 뒤 통계와 갤러리를 만든다. 태그가 있으면 시트의 사진 위에 파란 글씨로 함께 표시된다. `error_analysis.py`는 `results/error_tables.md`(표)와 갤러리만 다시 만들고 `reports/error_analysis.md`는 다시 쓰지 않으므로, 태그를 고쳤다면 표를 리포트에 옮겨 붙인다.

```bash
uv run python src/error_analysis.py
```

```bash
uv run python src/improve_pet.py
```

```bash
uv run python src/improve_pet_seeds.py
```

보너스와 리포트 표:

```bash
uv run python src/hparam_search.py
```

```bash
uv run python src/attention_experiment.py
```

```bash
uv run python src/make_tables.py
```

모델 구조 그림 3장:

```bash
uv run python src/draw_architectures.py
```

실제 라이브러리와 비교(statsmodels는 실행할 때만 임시 설치):

```bash
uv run --with statsmodels python src/compare_frameworks.py
```

규제 비교 실험과 활성화 함수 그림:

```bash
uv run python src/experiment_regularization.py
```

LP에 미세 조정과 같은 증강을 넣은 재실험(트랙 A):

```bash
uv run python src/lp_augment_experiment.py
```

```bash
uv run python src/draw_activations.py
```

방법론 계보 그림([관련 논문: 방법론 계보](#방법론-계보-이-과제의-방법은-어디쯤인가)):

```bash
uv run python src/draw_lineage.py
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
- **숫자의 출처**: 리포트의 표는 `src/make_tables.py`가 `results/*.json`에서 만든 `results/tables.md`, `src/error_analysis.py`가 만든 `results/error_tables.md`, 그리고 각 `logs/*.log`에서 옮겼다.

## 프로젝트 구조

```
codyssey_A6-2/
├── src/
│   ├── common.py               # 경로, 시드, 로그(Tee), 그림 설정(AppleGothic)
│   ├── pet_data.py             # 트랙 A 데이터: 6품종 추출, Few-shot 분할, ImageNet 전처리
│   ├── transfer_learning.py    # 트랙 A: LP / FT-layer4 / FT-full / Scratch × K
│   ├── error_review.py         # 트랙 A: 오분류 추출, 사람이 볼 확인용 시트, 태그 표 틀
│   ├── error_analysis.py       # 트랙 A: 태그 통계, 태그별 갤러리
│   ├── improve_pet.py          # 트랙 A: 오차 분석에 맞춘 처방 4가지 비교
│   ├── improve_pet_seeds.py    # 트랙 A: 기준 vs 고른 처방을 시드 3개로 확인
│   ├── ts_data.py              # 트랙 B 데이터: 다운로드, 7/1/2 분할, 피쳐, 윈도우, 스케일러, 지표
│   ├── baselines.py            # 트랙 B 베이스라인 (딥러닝보다 먼저 실행)
│   ├── ts_models.py            # 트랙 B 모델: RNN/LSTM/GRU, Attention, 조기 종료 학습
│   ├── timeseries_rnn.py       # 트랙 B 딥러닝 실험 v0~v4, 개선율, 그림 3종
│   ├── leakage_check.py        # 트랙 B 누수 자동 검사 20개 + 누수 반례
│   ├── hparam_search.py        # 보너스 1
│   ├── attention_experiment.py # 보너스 2
│   ├── make_tables.py          # results/*.json → 리포트용 표
│   ├── draw_architectures.py   # 모델 구조 그림 3장 (AlexNet Figure 2 방식)
│   ├── compare_frameworks.py   # 직접 만든 부분과 실제 라이브러리 비교 측정
│   ├── experiment_regularization.py # 규제 종류·세기 비교 실험 (트랙 A LP, 시드 5개)
│   ├── lp_augment_experiment.py # 트랙 A: LP에 FT와 같은 증강을 넣은 재실험 (시드 3개)
│   ├── draw_activations.py     # 활성화 함수 모양과 autograd 미분 그림
│   └── draw_lineage.py         # 방법론 계보 그림 (이미지 분류·전이 학습, 시계열 예측)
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
│   ├── A6-2.pdf                # 과제 명세
│   └── presentation.html       # 발표 슬라이드 (브라우저로 열기, ← → 이동, N 발표자 노트)
├── STUDY.md                    # 공부 순서와 핵심 개념·공식
├── pyproject.toml, uv.lock, requirements.txt
└── README.md
```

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

### Oxford-IIIT Pet: 이 과제 데이터의 원 논문

**이 데이터는 어디서 왔나** (원 논문에서: Parkhi 외 2012). 위 표의 트랙 A 데이터를 처음 공개한 논문이다. 2012년에 이 데이터로 어떤 방법이 얼마나 맞혔는지 알아 두면, 뒤에서 사전 학습 CNN이 낸 숫자가 어느 정도인지 가늠할 수 있다.

**논문**: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar 2012, *Cats and Dogs* (CVPR).

- 사진 7,349장, 37품종(개 25, 고양이 12), 품종마다 약 200장이다. 원 논문은 품종마다 Train 50, Validation 50, Test 100장으로 나눴다.
- **방법**: 딥러닝 이전 방식이다. 얼굴 모양 모델(deformable part model)과 털 무늬 특징(bag-of-words)을 SVM으로 분류했다.
- **결과**: 37품종 전체 평균 정확도는 자동 분할을 쓰면 56.68%, 정답 분할(사람이 그린 배경 마스크)을 쓰면 59.21%였다. 고양이·개를 알려 준 상태에서 고양이 12품종만 가르면 63.48%(정답 분할 사용 시 66.07%)였다.

**원문에서**

> "The visual problem is very challenging as these animals, particularly cats, are very deformable and there can be quite subtle differences between the breeds." (Abstract)

동물은 자세에 따라 모양이 크게 바뀌고(특히 **고양이**), 품종 사이 차이가 미묘해서 어렵다. 이 과제가 고양이 6품종, 그중 3쌍을 일부러 비슷한 품종으로 고른 것이 이 어려움을 겨냥한 것이다.

> "The dataset contains about 200 images for each breed (which have been split randomly into 50 for training, 50 for validation, and 100 for testing)." (Section 2.1)

**이 과제와 비교할 때 주의**: 이 과제는 고양이 6품종(그중 3쌍은 일부러 비슷한 품종)이고 품종당 Train이 5\~40장이라, 원 논문의 12품종·50장과 문제가 다르다. 직접 비교할 수는 없지만, 사전 학습 CNN이 품종 수가 절반인 문제에서 83\~85%(LP 0.834, 미세 조정 0.844\~0.846)를 낸 것은 2012년 손으로 설계한 특징 방식과의 차이를 짐작하게 한다.

## 트랙 A: Few-shot 전이 학습

> 자세한 내용: [reports/diagnosis.md](reports/diagnosis.md#트랙-a-few-shot-전이-학습), [reports/error_analysis.md](reports/error_analysis.md)

**모델과 전처리**: ImageNet1K로 학습한 ResNet18의 마지막 fc(1000종)를 6품종용 fc로 바꿨다. 입력은 사전 학습 때와 같은 규격으로 맞췄다. 평가할 때는 짧은 변을 256으로 줄이고 가운데 224×224를 자른 뒤, ImageNet 평균 (0.485, 0.456, 0.406)과 표준편차 (0.229, 0.224, 0.225)로 정규화한다. 학습할 때는 무작위 크기·위치로 잘라(RandomResizedCrop 0.5\~1) 224로 맞추고 좌우로 뒤집는다. 이렇게 정답이 바뀌지 않는 변형으로 사진을 늘리는 것(데이터 증강)의 원 논문은 [오차 분석과 개선](#오차-분석과-개선) 뒤의 [데이터 증강](#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기)에 있다.

**모델 구조**

![트랙 A 모델 구조: ResNet18과 학습 범위](figures/arch_track_a_resnet18.png)

AlexNet 논문(Krizhevsky et al., 2012) Figure 2 방식으로 직접 그린 구조도(`src/draw_architectures.py`). 상자는 각 층의 출력 텐서이고 세로·깊이는 H×W, 가로 두께는 채널 수다(길이는 제곱근 비례로 축소). 회색은 얼린 층, 주황은 학습하는 층이고, 아래 표는 네 전략의 학습 범위다.

**층 이름 규칙**: torchvision 모듈 이름(conv1, layer1\~layer4)을 그대로 쓰고 ResNet 논문 Table 1의 단계 이름(conv2_x\~conv5_x)을 괄호로 붙였다. 일반 연산은 관례대로 Input, Conv, BN, ReLU, MaxPool, AvgPool, 시계열 모델은 Input, LSTM(GRU), Attention, Concat으로 쓰고, 마지막 층은 역할대로 Output이라 했다(계산은 fc·FC와 같다). 출력층 앞에 은닉 FC가 있으면 FC1, FC2로 번호를 붙이는 규칙인데, 이 과제 모델에는 은닉 FC가 없다.

### 층별 역할: ResNet18이 사진을 처리하는 순서

입력 224×224 사진 한 장이 지나가는 순서다. 모양은 (채널, 세로, 가로)이고, 파라미터 수와 모양은 torchvision으로 직접 세고 통과시켜 확인했다. 합성곱·풀링·BatchNorm·잔차 연결이 각각 무엇을 계산하는지는 [STUDY.md 4단계](STUDY.md#합성곱은-어떻게-계산하나)에 숫자 예시로 풀었다.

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
- **층마다 찾는 것**(선 → 질감 → 부분 → 물체)은 학습된 신경망의 필터를 시각화한 연구에서 관찰된 경향이다. Zeiler & Fergus(2014)는 "Layer 2 responds to corners and other edge/color conjunctions. Layer 3 has more complex invariances, capturing similar textures ... Layer 4 shows significant variation, but is more class-specific ... Layer 5 shows entire objects with significant pose variation"라고 적었다(Section 4 "Convnet Visualization"의 Feature Visualization 단락, arXiv 1311.2901). 그 논문의 신경망은 합성곱 5층이라 ResNet18의 단계와 번호가 그대로 맞지는 않는다. 앞쪽 특징이 어디에나 쓸모 있다는 것은 [전이 학습 논문 발췌](#전이-학습-앞쪽-층은-어디에나-쓸모-있다)에 있다.
- 처방에서 쓴 320×320 입력은 모든 단계의 크기만 커진다(layer4 512 × 10 × 10). 파라미터는 같다.

#### CNN: 같은 필터를 위치마다 다시 쓰는 신경망

**이 방법은 어디서 왔나** (원 논문에서: LeCun 외 1998). 위 표에서 conv1이 7×7 필터 64개만으로 사진 전체를 훑을 수 있는 것은 "같은 필터를 모든 위치에 다시 쓴다"는 CNN의 생각 덕분이다.

**논문**: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner 1998, *Gradient-Based Learning Applied to Document Recognition* (Proceedings of the IEEE 86(11)). 확인한 사본은 저자 사본이라 쪽 번호는 사본 기준이다.

- 손글씨 숫자를 읽는 LeNet-5를 소개하며 합성곱 신경망(CNN)의 세 가지 생각을 정리했다. 작은 구역만 보기(국소 수용 영역), 같은 필터를 모든 위치에 쓰기(가중치 공유), 크기 줄이기(하위 표본 추출, 지금의 풀링)다.
- ResNet18도 세 가지를 그대로 쓴다. 3×3·7×7 합성곱이 작은 구역을 보고, 한 필터를 위치마다 재사용하며, stride 2 합성곱과 max pool이 크기를 줄인다.

**원문에서**

> "Convolutional Networks combine three architectural ideas to ensure some degree of shift, scale, and distortion invariance: local receptive fields, shared weights (or weight replication), and spatial or temporal sub-sampling." (Section II-A, p. 6)

CNN은 세 가지 생각을 합쳐, 물체가 조금 옮겨지거나 커지거나 찌그러져도 같은 것으로 알아보게 한다.

**이 과제와 연결 (숫자로)**: ResNet18의 conv1은 RGB 3채널에 7×7 필터 64개를 쓰므로 가중치가 7 × 7 × 3 × 64 = 9,408개다. 같은 입력(224 × 224 × 3 = 150,528개 값)을 같은 크기의 출력(112 × 112 × 64 = 802,816개)으로 바꾸는 완전 연결 층이라면 가중치가 150,528 × 802,816 ≈ 1,208억 개 필요하다. 가중치 공유로 약 1,285만분의 1이 되었다. 사진 수십 장으로도 학습이 되는 바탕이다.

#### ResNet: 층을 깊게 쌓아도 학습이 되게 한 지름길 연결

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

#### ImageNet: 사전 학습 가중치가 배운 데이터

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

**이 과제와 연결**: 사전 학습 데이터(Train 1,281,167장)는 이 과제의 K=40 Train(240장)의 약 5,300배다. 몸통을 얼리고 fc만 학습한 LP가 K=40에서 Test 0.834, 같은 구조를 240장으로만 학습한 Scratch가 0.531이었다. 이 30%p 차이가 128만 장에서 배운 특징의 몫이다. 1000종 안에 집고양이 5종이 들어 있다는 점은 [전이 학습 절](#전이-학습-앞쪽-층은-어디에나-쓸모-있다)에 있다.

#### 계보: 손으로 설계한 특징 → CNN → 깊은 CNN

위 세 논문(CNN, ResNet, ImageNet)이 연구 흐름의 어디쯤인지 그림으로 먼저 본다. 그림 위쪽 (가)가 트랙 A, 아래쪽 (나)가 트랙 B의 계보다. 트랙 B 부분은 [트랙 B의 계보](#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델)에서 다시 다룬다.

![방법론 계보: 이미지 분류·전이 학습(위)과 시계열 예측(아래)](figures/lineage.png)

*그림: 빨간 굵은 테두리 + 빨간 글씨가 이 과제에서 쓴 방법이다. 실선 화살표는 앞 방법을 직접 고치거나 넓힌 관계, 점선은 문제의식이나 아이디어를 물려받은 관계이고, 대표적인 연결만 골랐다. 글상자가 겹치지 않게 가로 위치를 1\~2년 옮긴 것이 있으니 연도는 글상자 안 숫자를 본다. (나)는 2000년 앞뒤로 가로 축척이 다르다. 다시 그리기: `uv run python src/draw_lineage.py`.*

**한 줄 요약 (트랙 A)**: 트랙 A는 **2014\~2016년의 방법**(사전 학습 CNN + LP/미세 조정)에 서 있고, 그 뒤 연구(2019\~2020)가 "few-shot에서는 얼린 특징 + 선형 분류기가 의외로 강하다"고 확인했다.

1. **손으로 설계한 특징 + 분류기 (SIFT 2004, HOG 2005)**: 사람이 "모서리 방향의 분포" 같은 계산 규칙을 정하고, 그 숫자들을 SVM 같은 분류기에 넣었다. 이 과제 데이터의 원 논문(Parkhi 외 2012)도 이 방식이라 37품종에서 59.21%였다([위 절](#oxford-iiit-pet-이-과제-데이터의-원-논문)).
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

같은 ILSVRC라도 2010 Test와 2012 Validation은 다른 사진이라 줄끼리 엄밀히 비교하면 안 된다. 그래도 흐름은 분명하다. **손설계 특징(45.7%) → CNN(37.5%)** 에서 한 번, **깊이(40.7% → 24.4% → 19.38%)** 에서 또 한 번 크게 줄었다. 표 끝의 ViT와 CLIP은 사전 학습 데이터 자체를 키운 다음 단계이고, 트랙 A 끝의 [대규모 사전 학습 계보](#계보-대규모-사전-학습vit-clip과-남은-한계)에서 설명한다.

### 네 전략은 무엇인가

네 전략은 **같은 ResNet18을 어디서 잘라, 앞은 얼리고 뒤만 학습하느냐**가 다르다. 잘린 앞부분은 학습 중에 바뀌지 않는다. 위 [층별 역할](#층별-역할-resnet18이-사진을-처리하는-순서) 표의 오른쪽 세 칸이 자르는 위치다.

- **LP (Linear Probing)**: 몸통 전체(conv1 \~ avgpool)를 얼리고 마지막 fc(512 → 6)만 학습한다. 얼린 몸통은 바뀌지 않으므로 사진마다 512개 특징을 **한 번만 계산해 저장(캐시)** 해 두고, fc는 이 고정된 숫자로만 학습한다. 사실상 512차원 특징 위의 소프트맥스(다항 로지스틱) 회귀다. 학습할 것이 3,078개뿐이라 사진이 아주 적어도 덜 외운다. 대신 ImageNet 특징이 품종 구분에 부족하면 고칠 방법이 없다.
- **FT-layer4 (부분 미세 조정)**: conv1 \~ layer3을 얼리고 layer4와 fc를 학습한다. 이름은 "마지막 블록만"이지만 **파라미터의 75.1%(8,393,728개)를 학습**한다. 앞쪽의 일반적인 특징(선·질감·부분)은 그대로 쓰고, 그것을 품종에 맞게 조합하는 뒤쪽만 고친다.
- **FT-full (전체 미세 조정)**: 모든 층을 학습한다. 사전 학습 가중치에서 출발하되 몸통은 작은 학습률(1e-4)로 조금만 움직인다. 품종 구분에 필요한 작은 단서(눈 색, 털 무늬)를 앞쪽 층부터 다듬을 수 있지만, 사진이 적으면 1,118만 개를 맞추느라 외우기 쉽다.
- **Scratch (처음부터 학습)**: 같은 구조를 **무작위 가중치**에서 전체 학습한다. 전략이라기보다 **사전 학습이 얼마나 도움이 되는지 재는 기준선**이다. K=40에서 Test 0.531로, 사전 학습을 쓴 FT-layer4(0.844)보다 31.3%p 낮았다.

**파라미터는 어디에 있나** (위 [층별 역할](#층별-역할-resnet18이-사진을-처리하는-순서) 표를 세 묶음으로)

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

- **앞쪽을 얼리는 이유**: 앞쪽 특징은 데이터가 바뀌어도 쓸모 있고 뒤쪽일수록 원래 과제에 특화된다([Yosinski 외 2014 발췌](#전이-학습-앞쪽-층은-어디에나-쓸모-있다)). 그래서 보통은 데이터가 적을수록 많이 얼리고, 늘수록 더 깊이 푼다(이 저장소에서 "K≥10이면 더 깊이" 부분은 [재실험](#재실험-lp에도-같은-증강을-넣으면)에서 확인되지 않았다). 자세한 경험 규칙은 [STUDY.md 4단계](STUDY.md#어디까지-얼릴까-layer-freezing-strategy)에 있다.
- **얼린 층의 BatchNorm을 평가 모드로 두는 이유**: 학습 모드면 16장짜리 배치의 평균·분산이 ImageNet 통계를 덮어써, 가중치를 얼렸는데도 층의 출력이 바뀐다.
- **LP에만 증강이 없다는 점은 비교의 조건 차이다.** LP는 특징을 한 번만 계산해 캐시하는 고전적인 방식으로 구현되어(`run()`의 설명) 증강이 빠졌다. 왜 이렇게 정했는지는 기록이 없다. 이 차이가 결론에 얼마나 섞였는지 아래 [증강을 맞춘 재실험](#재실험-lp에도-같은-증강을-넣으면)으로 확인했다.
- **이 전략들은 어디서 왔나**: 얼린 특징 위에 선형 분류기만 학습하는 LP의 대표적인 초기 연구는 DeCAF·Razavian 외(2014)이고, 사전 학습 뒤 목표 데이터로 다시 학습하는 미세 조정은 R-CNN(2014)이 "사전 학습 → 미세 조정" 순서로 정리했다. Kornblith 외(2019)는 세 방식(얼린 특징, 미세 조정, 처음부터 학습)을 한꺼번에 비교해 "데이터가 적으면 얼린 특징 위 로지스틱 회귀가 미세 조정과 비슷하거나 낫다"고 보고했다. 원문 발췌와 이 저장소 결과와의 관계는 바로 아래 [전이 학습 전략](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지)에 있다.
- **학습률과 epoch를 고른 근거는 기록되어 있지 않다.** 전략마다 손으로 정한 값이고 탐색하지 않았다. 몸통 학습률을 fc보다 작게 둔 이유(이미 좋은 값이라 조금만 바꾼다)만 [STUDY.md](STUDY.md#어디까지-얼릴까-layer-freezing-strategy)에 있다.

#### 전이 학습: 앞쪽 층은 어디에나 쓸모 있다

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

#### 전이 학습 전략: 얼린 특징 위의 분류기부터 미세 조정까지

**이 방법은 어디서 왔나** (원 논문에서: DeCAF·Razavian 외 2014, R-CNN 2014, Alain & Bengio 2016, ULMFiT 2018, Kornblith 외 2019, He 외 2019, Kumar 외 2022).

[네 전략](#네-전략은-무엇인가)(LP, FT-layer4, FT-full, Scratch)과 재실험의 LP-aug가 각각 어느 연구에서 나왔고, 그 연구들이 무엇을 쟀는지 정리했다. 아래 논문 8편은 모두 arXiv PDF에서 글자를 뽑아 인용문을 대조했다. 이 과제는 **고양이 6품종, 클래스당 Train 5\~40장, Test도 같은 분포**에서 잰 작은 실험이라, 아래 논문들의 결론(특히 큰 데이터나 분포가 바뀐 Test에 대한 것)을 확인했다고 말할 수는 없다. "같은 방향인가, 다른 조건인가"만 적었다.

**계보에서의 자리** (전이 학습, DeCAF·Razavian 2014, R-CNN 2014): ImageNet에서 배운 몸통을 다른 문제에 가져다 쓴다. 몸통을 얼리고 마지막 분류기만 학습하면 **LP**, 몸통까지 조금 다시 학습하면 **미세 조정(FT)** 이다. 이 과제의 네 전략이 정확히 이 둘과 그 사이다. 바로 앞 단계(손설계 특징 → CNN)는 [층별 역할 뒤의 계보](#계보-손으로-설계한-특징--cnn--깊은-cnn)에, 다음 단계(few-shot 연구)는 [재실험 뒤의 계보](#계보-few-shot-전용-방법과-단순한-lp)에 있다.

| 이 저장소의 전략 | 가장 가까운 연구 | 그 연구가 한 것 |
|---|---|---|
| LP (얼린 특징 + 선형 분류기, 증강 없음) | Donahue 외 2014 (DeCAF), Kornblith 외 2019 | 사전 학습 신경망의 한 층 출력을 고정된 특징으로 쓰고 로지스틱 회귀·SVM만 학습 |
| LP-aug (얼린 특징 + 증강) | Razavian 외 2014, Kornblith 외 2019 부록 G.2 | 같은 방식에 자르기·회전 같은 증강을 더함 |
| "probe"라는 이름 | Alain & Bengio 2016 | 층마다 선형 분류기를 붙여 특징을 "재는" 도구로 제안 |
| FT-layer4, FT-full | Girshick 외 2014 (R-CNN), Kornblith 외 2019 | 사전 학습 뒤 목표 데이터로 신경망을 다시 학습 |
| 몸통·fc 학습률을 다르게 | Howard & Ruder 2018 (ULMFiT) | 층마다 다른 학습률, 뒤에서부터 차례로 풀기 |
| Scratch | He 외 2019, Kornblith 외 2019 | 사전 학습 없이 같은 구조를 처음부터 학습 |
| (실험하지 않음) LP-FT | Kumar 외 2022 | 먼저 LP로 fc를 맞춘 뒤 전체를 미세 조정 |

##### 얼린 특징 + 선형 분류기 (LP의 뿌리): DeCAF, Razavian 외

**논문**: J. Donahue 외 2014, *DeCAF: A Deep Convolutional Activation Feature for Generic Visual Recognition* (ICML, arXiv 1310.1531). A. S. Razavian, H. Azizpour, J. Sullivan, S. Carlsson 2014, *CNN Features off-the-shelf: an Astounding Baseline for Recognition* (CVPR Workshops, arXiv 1403.6382).

> "We evaluate whether features extracted from the activation of a deep convolutional network trained in a fully supervised fashion on a large, fixed set of object recognition tasks can be re-purposed to novel generic tasks." (DeCAF, Abstract)
>
> "In each evaluation, the classifier, a logistic regression (LogReg) or support vector machine (SVM), is trained on a random set of 30 samples per class" (DeCAF, Section 4.1, Caltech-101)

ImageNet으로 학습한 신경망의 중간 출력을 **고정된 특징**으로 떼어 내 다른 문제에 쓸 수 있는지 잰 연구다. 클래스당 30장으로 로지스틱 회귀나 SVM만 학습했다. 이 저장소의 LP(얼린 몸통의 512차원 출력 + fc 하나 = 다항 로지스틱 회귀, 클래스당 5\~40장)가 같은 구조다.

> "The results are achieved using a linear SVM classifier (or L2 distance in case of retrieval) applied to a feature representation of size 4096 extracted from a layer in the net. The representations are further modified using simple augmentation techniques e.g. jittering." (Razavian 외, Abstract)
>
> "We further augment the training set by adding cropped and rotated samples and doing component-wise power transform and report separate results (CNNaug+SVM)." (Razavian 외, Section 3.1)

같은 "얼린 특징 + 선형 분류기"에 **잘라 낸 사진·회전한 사진을 Train에 더하는** 증강을 넣고 결과를 따로 보고했다(CNNaug+SVM). 얼린 특징에도 증강을 넣을 수 있다는 것은 이미 2014년에 쓰인 방법이고, 이 저장소의 LP-aug가 같은 생각이다. 차이는 방식이다. Razavian 외는 증강한 사진을 Train에 **미리 더해** 두었고(이 저장소의 [규제 비교](#규제-종류별-설명과-비교-실험)에서 증강 특징 10장을 미리 만든 것과 같다), LP-aug는 매 배치 새로 증강한다.

##### "probe"라는 이름: Alain & Bengio

**논문**: G. Alain, Y. Bengio 2016, *Understanding intermediate layers using linear classifier probes* (arXiv 1610.01644).

> "We use linear classifiers, which we refer to as “probes”, trained entirely independently of the model itself." (Abstract)
>
> "we observe experimentally that the linear separability of features increase monotonically along the depth of the model." (Abstract)

신경망은 그대로 두고 **층마다 선형 분류기("probe", 탐침)를 따로 붙여** 그 층의 특징이 분류에 얼마나 쓸 만한지 재는 도구로 제안했다. 깊은 층일수록 선형 분류기로 가르기 쉬워졌다(Inception v3, ResNet-50). Linear Probing이라는 이름은 여기서 왔지만, 원래는 전이 학습 방법보다 **특징을 재는 온도계**에 가까운 뜻이었다. 뒤의 Kumar 외 2022도 이렇게 적었다.

> "Probing is commonly used but usually for interpretability or assessing feature quality." (Kumar 외 2022, 각주 1)

이 저장소의 LP는 avgpool 뒤 한 곳에만 탐침을 꽂은 셈이다. 깊은 층의 특징이 선형으로 잘 갈린다는 관찰은 LP가 fc 하나로 K=40에서 0.834를 낸 것과 같은 방향이다.

##### 사전 학습 후 미세 조정 (FT의 뿌리): R-CNN

**논문**: R. Girshick, J. Donahue, T. Darrell, J. Malik 2014, *Rich feature hierarchies for accurate object detection and semantic segmentation* (CVPR, arXiv 1311.2524).

> "when labeled training data is scarce, supervised pre-training for an auxiliary task, followed by domain-specific fine-tuning, yields a significant performance boost." (Abstract)

정답이 달린 데이터가 적을 때, **데이터가 많은 다른 문제(ImageNet 분류)로 먼저 학습하고 목표 문제(물체 검출)로 다시 미세 조정**하면 성능이 크게 오른다는 것을 보였다. 이 "사전 학습 → 미세 조정" 순서가 이 저장소의 FT-layer4, FT-full이다. 이 논문의 목표 문제는 검출이고 이 저장소는 분류라 숫자는 비교할 수 없다.

##### 층마다 다른 학습률, 뒤에서부터 풀기: ULMFiT

**논문**: J. Howard, S. Ruder 2018, *Universal Language Model Fine-tuning for Text Classification* (ACL, arXiv 1801.06146).

> "As different layers capture different types of information (Yosinski et al., 2014), they should be fine-tuned to different extents." (Section 3.2, discriminative fine-tuning)
>
> "Rather than fine-tuning all layers at once, which risks catastrophic forgetting, we propose to gradually unfreeze the model starting from the last layer as this contains the least general knowledge (Yosinski et al., 2014)" (Section 3.3, gradual unfreezing)

층마다 담긴 정보가 다르니 **층마다 학습률을 다르게** 하고(discriminative fine-tuning), 한꺼번에 다 풀면 사전 학습한 내용을 잊을 수 있으니 **마지막 층부터 하나씩 푼다**(gradual unfreezing). 텍스트 분류(언어 모델) 논문이지만 근거로 Yosinski 외 2014를 들었다.

**이 과제와 연결**: 이 저장소가 몸통(1e-4, 3e-4)과 fc(3e-3)에 학습률을 다르게 준 것은 discriminative fine-tuning을 두 묶음으로 단순하게 한 것에 해당한다. FT-layer4는 "뒤에서부터 풀기"를 layer4에서 멈춘 상태와 모양이 같지만, 이 저장소는 단계적으로 풀지 않고 처음부터 그 범위를 한 번에 학습한다. 논문은 마지막 층 학습률을 먼저 정하고 아래 층마다 2.6으로 나눈 값을 썼다고 적었지만, 이 저장소의 값은 그 규칙을 따르지 않았다([학습률 근거는 기록 없음](#네-전략은-무엇인가)).

##### 세 방식을 한 번에 비교: Kornblith 외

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

##### 처음부터 학습은 언제 따라오나: He 외 2019

**논문**: K. He, R. Girshick, P. Dollár 2019, *Rethinking ImageNet Pre-training* (ICCV, arXiv 1811.08883). COCO 물체 검출에서 사전 학습 없이 처음부터 학습한 모델을 충분히 오래 학습시켜 비교했다.

> "ImageNet pre-training speeds up convergence early in training, but does not necessarily provide regularization or improve final target task accuracy." (Abstract)
>
> "Training from scratch requires more iterations to sufficiently converge." (Section 6)
>
> "ImageNet pre-training does not necessarily help reduce overfitting unless we enter a very small data regime." (Section 6)

데이터가 충분하고 오래 학습하면 처음부터 학습해도 사전 학습과 비슷해진다. 사전 학습의 확실한 이득은 **빨리 수렴한다는 것**과, **데이터가 아주 적을 때** 과적합을 줄인다는 것이다. 논문에서는 COCO 1만 장까지는 처음부터 학습도 사전 학습과 비슷했지만(25.9 vs 26.0 AP), 3,500장에서는 9.3 vs 16.0 AP로 크게 뒤졌다. 무너지는 지점은 3,500\~1만 장 사이였다(Section 5.2).

**이 과제와 연결**: 이 저장소의 Scratch(K=10 0.348, K=40 0.531)는 Train 60\~240장으로 논문이 말한 "아주 적은 데이터" 쪽이라, 사전 학습 모델보다 크게 낮은 것은 이 논문과 맞는다. 또 Scratch는 40 epoch만 학습했다. 논문의 "처음부터 학습은 더 오래 학습해야 수렴한다"를 생각하면 이 Scratch는 덜 학습되었을 수 있고, 그래서 이 저장소의 Scratch 숫자는 "사전 학습 없이 같은 예산을 썼을 때"로 읽어야 한다. 이 논문은 검출 문제라 숫자를 직접 비교할 수는 없다.

##### LP와 FT의 다른 면: Kumar 외 2022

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

#### BatchNorm: 추론 때는 모집단 통계를 쓴다

**이 방법은 어디서 왔나** (원 논문에서: Ioffe & Szegedy 2015). [네 전략](#네-전략은-무엇인가)의 "학습 한 걸음" 표에서 BatchNorm 줄(얼린 부분은 평가 모드)과 "얼린 층의 BatchNorm을 평가 모드로 두는 이유"의 근거다.

**논문**: S. Ioffe, C. Szegedy 2015, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* (ICML, arXiv 1502.03167).

- 학습 중 앞 층의 가중치가 바뀌면 다음 층이 받는 값의 분포도 계속 바뀐다. 논문은 이것을 internal covariate shift라 부르고, 미니배치마다 층 입력을 평균 0·분산 1로 맞춘 뒤 γ(배율), β(이동)로 다시 조절하는 층을 제안했다. 계산 예시는 [STUDY.md 4단계](STUDY.md#batchnorm-층마다-값의-범위를-맞춘다)에 있다.
- 결과: ImageNet 분류 모델에서 같은 정확도에 학습 걸음이 14분의 1로 줄었고, 앙상블로 top-5 Validation 오류 4.9%를 냈다.
- **학습이 끝난 뒤(추론)에는 미니배치가 아니라 모집단(학습 데이터 전체) 통계를 쓴다.** PyTorch의 평가 모드(`eval()`)가 저장해 둔 이동 평균·분산을 쓰는 것이 이것이다.

**원문에서**

> "Training Deep Neural Networks is complicated by the fact that the distribution of each layer's inputs changes during training, as the parameters of the previous layers change." (Abstract)
>
> "Batch Normalization allows us to use much higher learning rates and be less careful about initialization." (Abstract)

앞 층의 파라미터가 바뀌면 각 층이 받는 입력의 분포가 학습 중에 바뀌어 학습이 어려워진다. BatchNorm을 쓰면 학습률을 훨씬 크게 잡을 수 있고 초기값에 덜 신경 써도 된다.

> "The normalization of activations that depends on the mini-batch allows efficient training, but is neither necessary nor desirable during inference; we want the output to depend only on the input, deterministically." (Section 3.1)

미니배치에 따라 달라지는 정규화는 학습에는 좋지만 추론에는 필요 없고 바람직하지도 않다. 추론 때 출력은 **입력에만** 달려 있어야 한다.

**이 과제와 연결**: LP와 FT-layer4의 얼린 부분을 평가 모드로 두는 이유가 세 번째 인용이다(`src/transfer_learning.py`의 `build_model` 설명). 얼린 층을 학습 모드로 두면 16장짜리 배치의 평균·분산으로 정규화하고 저장해 둔 ImageNet 통계까지 덮어써서, 가중치를 얼렸는데도 같은 사진의 출력이 배치마다 달라진다. 이 저장소는 두 모드를 비교하는 실험은 하지 않았다.

#### He 초기화: 처음부터 학습할 때의 시작값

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

### 실험 설정과 결과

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

#### Adam: 파라미터마다 걸음 크기를 맞추는 최적화

**이 방법은 어디서 왔나** (원 논문에서: Kingma & Ba 2015). 위 공통 설정의 AdamW는 Adam을 고친 것이라 Adam부터 본다. Adam은 트랙 B 모든 모델과 [규제 비교 실험](#비교-실험)의 최적화 방법이기도 하다.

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

**이 과제와 연결 (숫자로)**: 트랙 B의 모든 모델은 Adam(학습률 1e-3, 논문 기본값)이고, 규제 비교 실험은 Adam·AdamW(학습률 0.003)다. 첫 걸음에서는 m̂ = g, v̂ = g²이라 m̂ ÷ √v̂ = ±1이 되어, 기울기가 0.5든 50이든 정확히 학습률(0.001)만큼 움직인다. PyTorch로 기울기 0.5, 0.1을 차례로 넣은 경우와 그 100배(50, 10)를 넣은 경우의 두 걸음 합은 모두 0.001803으로 같았다. 걸음 크기를 기울기의 절대 크기가 아니라 **방향이 얼마나 꾸준한지**가 정한다. 계산 과정은 [STUDY.md 3단계](STUDY.md#3단계-편향과-분산-진단)에 있다.

#### AdamW와 Cosine 학습률: 가중치 감소를 기울기와 떼어 놓기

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

**이 과제와 연결 (숫자로)**: 두 가중치 A, B가 모두 w = 1이고 λ = 0.01, 학습률 0.001이며, A의 기울기는 늘 10 근처, B는 0.1 근처라고 하자. Adam + L2에서 감소 몫은 대략 0.001 × (0.01 × 1) ÷ √v̂라서 A는 ÷ 10으로 0.000001, B는 ÷ 0.1로 0.0001이다. 같은 λ인데 100배 차이가 난다. AdamW에서는 둘 다 0.001 × 0.01 × 1 = 0.00001로 같다. 트랙 A의 모든 실험은 AdamW(weight decay 1e-4)다. [규제 비교 실험](#비교-실험)에서 Validation으로 고른 세기끼리 비교하면 AdamW(K=10 +0.57 ± 0.35%p, K=40 +0.17 ± 0.12%p)가 L2(Adam)(−0.20 ± 0.15, +0.00 ± 0.05%p)보다 조금 높았지만, 표준오차의 2배 안이라 논문의 개선을 이 실험으로 확인했다고 말할 수는 없다.

### 재실험: LP에도 같은 증강을 넣으면

> 코드: [src/lp_augment_experiment.py](src/lp_augment_experiment.py) · 로그: [logs/lp_augment_experiment.log](logs/lp_augment_experiment.log) · 결과: [results/lp_augment_experiment.json](results/lp_augment_experiment.json)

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

![LP vs LP-aug vs FT](figures/pet_lp_augment.png)

**K=10, 같은 시드끼리의 차이** (시드 0, 1, 2)

| 비교 | 시드별 차이 | 평균 ± 표준오차 |
|---|---|---|
| FT-layer4 − LP | +2.01, +1.51, +3.18%p | +2.23 ± 0.50%p |
| FT-full − LP | +4.02, 0.00, +0.34%p | +1.45 ± 1.29%p |
| LP-aug − FT-layer4 | +1.17, +1.84, −0.17%p | +0.95 ± 0.59%p |
| LP-aug − FT-full | −0.84, +3.35, +2.68%p | +1.73 ± 1.30%p |

**결과에서 배운 것**
- **증강만 넣어도 LP가 K=10, 20에서 3%p 넘게 오른다.** 시드 3개 모두 같은 방향이다(K=10: +3.0\~+3.4%p, K=20: +3.0\~+4.4%p). [규제 비교](#규제-종류별-설명과-비교-실험)에서 미리 만든 증강 특징 10장으로 잰 +2.61 ± 0.37%p(K=10)와도 맞는다. K=40에서는 +0.5%p로 작아진다.
- **증강을 맞추면 K=10에서 LP와 FT의 차이가 사라진다.** 증강 없는 LP보다는 FT-layer4가 +2.2%p 높지만(시드 3개 모두 FT 쪽), LP-aug는 FT-layer4보다 +0.95 ± 0.59%p, FT-full보다 +1.73 ± 1.30%p 높았다. 둘 다 표준오차의 2배 안이라 "LP-aug가 낫다"가 아니라 **"비슷하다"** 가 정직한 결론이다.
- **본 실험의 K=10 FT-full 0.772는 좋은 쪽으로 나온 한 번이었다.** 같은 설정을 시드 3개로 돌리면 0.777, 0.742, 0.722(평균 0.747)였다. FT-full은 시드에 따라 5.5%p까지 흔들려 네 방식 중 가장 불안정했다.
- **K=20, 40에서도 LP-aug(0.827, 0.851)는 FT의 실행 1회 결과(0.814\~0.827, 0.844\~0.846)와 같거나 조금 높다.** 다만 이 K에서 FT는 한 번씩만 돌려서 FT가 진짜 낮은지는 말할 수 없다.
- **고친 결론**: "K≥10에서는 몸통까지 푸는 쪽이 낫다"는 **증강 유무의 차이를 FT의 효과로 잘못 읽은 것**에 가까웠다. 이 데이터(고양이 6품종, 클래스당 5\~40장)에서는 **증강을 넣은 LP가 FT와 비슷한 정확도를 내면서 학습 파라미터는 3,078개, 학습 시간은 FT-full의 약 4분의 1**(K=10, 시드 3개 합계 약 238초 vs 1,039초)이다. K=5에서 LP가 FT보다 낫다는 결론은 그대로다(LP 시드 3개 0.647\~0.672 모두 FT 실행 1회 0.578, 0.583보다 높다).

**남은 불확실성**
- 시드는 3개뿐이고, FT는 K=10에서만 여러 시드로 돌렸다.
- 모든 시드가 같은 Train 사진을 쓴다. 다른 사진 30\~240장을 뽑았을 때의 흔들림은 재지 않았다. Test 597장 자체도 표본이라 정확도 0.75 근처에서 ±1.8%p쯤 흔들린다.
- **FT의 학습률·epoch는 조정하지 않았다**(위 [학습 범위 표](#실험-설정과-결과)의 값을 손으로 정했다). FT를 조정하면 FT가 더 좋아질 수 있다. 이 재실험이 보여 준 것은 "지금 설정의 FT가 증강한 LP보다 낫다는 근거는 없다"까지다.
- 본 실험 표의 숫자와 오차 분석(K=40 FT-layer4)은 바꾸지 않았다.

#### 계보: few-shot 전용 방법과 단순한 LP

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

### 오차 분석과 개선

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

- 평균 Test +1.5%p, Validation +3.2%p. 시드 간 흔들림은 4분의 1로 줄었다. 평균 차이가 기준의 흔들림(±2.5%p)보다 작아서 "분명한 향상"보다는 **"조금 높고 훨씬 안정적"** 이 정직한 결론이다.
- 처음 틀린 93장 중 39장이 풀렸다. 겨냥한 곳이 잘 풀렸다: 모델 한계 7/12, 점·마블 무늬 8/12, 자세로 가림 6/6. 겨냥하지 않은 데이터 품질은 1/9, 새끼·드문 털색은 7/28만 풀렸다. 이 둘은 Train에 그런 사진을 더 모아야 풀린다.
- 주의: 이 해결 수는 오차 분석 모델(실행 1회)과 처방 모델(시드 42, 실행 1회)을 사진 한 장씩 비교한 것이라 실행 간 흔들림이 섞여 있다. 처방 없이 같은 설정을 다시 돌려도 오분류가 93장에서 120장으로 달라졌다(아래 [재현 방법](#재현-방법)). 그래서 효과의 결론은 위 시드 3개 평균으로 내고, 태그별 해결 수는 어느 원인이 풀리는 경향인지 보는 참고로만 쓴다.

#### 데이터 증강: 정답이 바뀌지 않는 변형으로 사진 늘리기

**이 방법은 어디서 왔나** (원 논문에서: Simard 외 2003, Krizhevsky 외 2012, Szegedy 외 2015, Zhong 외 2020). 위 처방의 강한 증강(작게 자르기, Random Erasing)과, 모든 미세 조정·LP-aug가 쓴 무작위 자르기·좌우 뒤집기의 원전이다.

**논문**: P. Y. Simard, D. Steinkraus, J. C. Platt 2003, *Best Practices for Convolutional Neural Networks Applied to Visual Document Analysis* (ICDAR). A. Krizhevsky, I. Sutskever, G. E. Hinton 2012, *ImageNet Classification with Deep Convolutional Neural Networks* (NIPS) 4.1절. C. Szegedy 외 2015, *Going Deeper with Convolutions* (CVPR, arXiv 1409.4842) 6절. Z. Zhong, L. Zheng, G. Kang, S. Li, Y. Yang 2020, *Random Erasing Data Augmentation* (AAAI, arXiv 1708.04896).

| 이 저장소의 증강 | 코드 | 가장 가까운 원전 |
|---|---|---|
| 무작위 자르기 + 좌우 뒤집기 | `train_transform`: `RandomResizedCrop(scale=(0.5, 1.0))`, `RandomHorizontalFlip` | Krizhevsky 외 2012(256×256 사진에서 224×224 조각을 무작위로 자르고 좌우 뒤집기), Szegedy 외 2015(넓이 8\~100%, 가로세로 비 3/4\~4/3인 조각. torchvision `RandomResizedCrop`의 기본값이 이 범위다) |
| 더 작게 자르기 | `src/improve_pet.py`: `scale=(0.25, 1.0)` | Szegedy 외 2015 |
| 밝기·대비·채도 흔들기 | `src/improve_pet.py`: `ColorJitter(0.4, 0.4, 0.3)` | 원전을 확인하지 않았다 |
| Random Erasing | `src/improve_pet.py`: `RandomErasing(p=0.5, scale=(0.02, 0.2))` | Zhong 외 2020(논문 실험값은 확률 0.5, 지우는 넓이 비율 0.02\~0.4) |

**원문에서**

> "The most important practice is getting a training set as large as possible: we expand the training set by adding a new form of distorted data." (Simard 외 2003, Abstract)

가장 중요한 요령은 Train을 최대한 크게 만드는 것이고, 그래서 일그러뜨린 사진을 더했다.

> "The easiest and most common method to reduce overfitting on image data is to artificially enlarge the dataset using label-preserving transformations" (Krizhevsky 외 2012, Section 4.1)
>
> "This increases the size of our training set by a factor of 2048, though the resulting training examples are, of course, highly interdependent." (Krizhevsky 외 2012, Section 4.1)

이미지의 과적합을 줄이는 가장 쉬운 방법은 **정답이 바뀌지 않는 변형**으로 데이터를 늘리는 것이다. 자르는 위치가 가로 32 × 세로 32 = 1,024가지이고 뒤집기까지 2배라 2,048배가 된다. 다만 이렇게 만든 사진들은 서로 매우 닮았다.

> "In training, Random Erasing randomly selects a rectangle region in an image and erases its pixels with random values." (Zhong 외 2020, Abstract)

학습 때 사진의 직사각형 구역 하나를 무작위로 골라 무작위 값으로 지운다. 가려진 사진에 강해지게 하려는 것이다.

**이 과제와 연결**: [규제 비교 실험](#비교-실험)에서 증강은 사진이 가장 적은 K=10(60장)에서 Test +2.61 ± 0.37%p로 가장 효과가 컸지만, K=40(240장)에서는 −0.37 ± 0.56%p로 사라졌다. "2,048배라도 서로 매우 닮았다"는 원문의 단서처럼, 증강은 진짜 새 사진을 대신하지 못한다. [오차 분석 뒤 처방](#오차-분석과-개선)에서는 작게 자르기·색 흔들기·Random Erasing을 고해상도와 함께 넣어 "자세로 가림" 오분류 6건이 모두 풀렸다. 다만 해상도와 증강을 함께 바꿨으므로 Random Erasing만의 몫은 따로 재지 않았다.

#### 계보: 대규모 사전 학습(ViT, CLIP)과 남은 한계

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
| 손설계 특징 + SVM (Parkhi 외, 정답 분할 사용) | 2012 | 품종당 약 100장(Train + Validation) | 59.21% | Parkhi 외 2012 ([위 절](#oxford-iiit-pet-이-과제-데이터의-원-논문)) |
| 사람 (예시 0장 / 1장 / 2장) | 2021 | 0 / 1 / 2장 | 53.7% / 75.7% / 75.7% | CLIP 논문 Table 2, p. 17 (클래스별 평균 정확도) |
| CLIP (zero-shot) | 2021 | **0장** | 93.5% | CLIP 논문 Table 2, p. 17 |
| BiT-L (ResNet152x4) 미세 조정 | 2020 | 전체 Train | 96.62% | ViT 논문 Table 2 |
| ViT-H/14 미세 조정 | 2021 | 전체 Train | 97.56% | ViT 논문 Table 2 |
| *(참고) 이 과제: 고양이 6품종, ResNet18* | | 품종당 40장 | LP 0.834, FT 0.844\~0.846 | [실험 결과](#실험-설정과-결과) |

이 과제는 6품종(그중 3쌍은 일부러 비슷한 품종)이고 Train이 품종당 40장이라 37품종 결과와 바로 비교할 수 없다. 표가 보여 주는 것은 **같은 데이터에서 2012년 59% → 2021년 97%** 라는 흐름과, 그 대부분이 "모델이 무엇으로 사전 학습했는가"에서 왔다는 점이다.

**이 과제의 결과와의 연결**

- **남은 오류의 60.2%가 클래스 유사성**이었다. 이것은 학습 방식(LP냐 FT냐)보다 **특징의 질** 문제다. ResNet18은 ImageNet 1000종(그중 집고양이 5종)을 가르도록 배운 특징이라 "구리색 눈 vs 초록 눈" 같은 미세한 단서에 약하다. 계보의 다음 단계(CLIP, ViT)가 바로 더 큰 사전 학습으로 특징 자체를 좋게 만든 것이다.

**이 과제의 한계를 푸는 후속 방법** (대표 모델과 정직한 한계)

| 이 과제의 한계 (숫자) | 후속 방법 | 무엇이 바뀌나 | 정직한 한계 |
|---|---|---|---|
| 비슷한 품종 혼동이 오류의 60.2%, 신뢰도 0.9 이상 오답 37건 | **CLIP** (zero-shot 또는 CLIP 특징 위 LP) | 4억 개 사진-글 짝으로 배운 특징. 37품종 zero-shot 93.5% | 사전 학습 데이터·계산을 우리가 재현할 수 없다. 학습 데이터에 Pet 같은 인터넷 사진이 얼마나 겹치는지는 이 저장소에서 확인하지 않았다 |
| 같은 | **ViT** (대규모 사전 학습 후 미세 조정) | 37품종 전체 Train으로 97.56% | 원 논문 최고 모델은 사전 학습에 TPUv3 2.5k 코어-일이 들었다(Table 2). 사진 수십 장만으로 처음부터 학습하면 CNN보다 불리하다(위 인용) |

## 트랙 B: 시계열 예측과 베이스라인 비교

> 자세한 내용: [reports/baseline_comparison.md](reports/baseline_comparison.md)

**모델 구조**: 최근 30일 × 특성 5개(로그 수익률, 거래량 변화, 하루 변동폭, SMA5·SMA20과의 거리) 창을 LSTM 셀 하나(hidden 32)에 하루씩 넣고, 마지막 은닉 상태를 Dropout 0.2 → FC(32→1)에 통과시켜 내일 로그 수익률을 낸다. 가격은 어제 종가 × e^(예측 수익률)로 되돌린다. 아래 표는 v0\~v4의 설정과 학습 파라미터 수다.

![트랙 B 모델 구조: 시간 방향으로 펼친 LSTM](figures/arch_track_b_lstm.png)

### 층별 역할: 시계열 모델이 창 하나를 처리하는 순서

v2 LSTM-수익률(창 30일, 특성 5개, hidden 32) 기준이다. B는 배치 크기이고, 파라미터 수는 `src/ts_models.py`의 `RNNRegressor`를 직접 만들어 셌다. 셀 안의 계산(RNN·LSTM·GRU의 식과 숫자 예시)은 [STUDY.md 7단계](STUDY.md#rnn-한-걸음씩-펼쳐-보기), Attention은 [STUDY.md 9단계](STUDY.md#attention)에 있다.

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

#### RNN과 BPTT: 순환 신경망의 원형과 학습법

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

**이 과제와 연결**: [STUDY.md 7단계](STUDY.md#rnn-한-걸음씩-펼쳐-보기)에 W = 0.5, U = 0.8인 RNN을 3일 펼친 숫자 예시와, BPTT로 3일째에서 1일째로 보낸 기울기가 0.5174로 줄어드는 계산이 있다. Elman 신경망 그대로인 `cell="RNN"`은 보너스 2의 Adding Problem에서 길이 20은 풀었지만(Test MSE 0.0122) 길이 60에서 0.1550으로, 못 배운 수준(0.167)에 가까워졌다. 이 실패의 원인이 다음 절의 기울기 소실이다.

#### 기울기 소실·폭발과 기울기 클리핑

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

**이 과제와 연결 (숫자로)**: `train_model`은 매 걸음 `clip_grad_norm_(..., 1.0)`으로 기울기 길이를 1로 제한한다. 기울기가 (3, 4)면 길이가 √(3² + 4²) = 5라 5분의 1로 줄여 (0.6, 0.8)이 되고, (0.3, 0.4)는 길이 0.5라 그대로다(PyTorch로 확인). 소실 조건은 STUDY.md의 1개짜리 RNN 예시로 볼 수 있다. U = 0.8은 고윳값 0.8 < 1/γ = 1이라 소실 조건에 해당하고, 실제로 두 걸음 만에 기울기가 0.5174배가 되었다. 이 저장소는 클리핑이 실제로 몇 번 작동했는지는 기록하지 않았다.

#### LSTM과 Adding Problem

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

#### GRU: 문을 2개로 줄인 LSTM

**이 방법은 어디서 왔나** (원 논문에서: Cho 외 2014, Chung 외 2014). v2 GRU-수익률이 쓴 셀이다. 위 [층별 역할](#층별-역할-시계열-모델이-창-하나를-처리하는-순서)에서 GRU의 파라미터를 3,744개(묶음 3개)로 센 것이 이 구조(문 2개 + 후보 1개)에서 나온다.

**논문**: K. Cho 외 2014, *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation* (arXiv 1406.1078). 비교: J. Chung, C. Gulcehre, K. Cho, Y. Bengio 2014, *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling* (arXiv 1412.3555).

- Cho 외 2014는 번역 모델을 만들며 LSTM에서 출발했지만 계산과 구현이 훨씬 간단한 새 은닉 단위를 제안했다. **리셋 문 r**과 **갱신 문 z** 두 개로, 기억 칸과 은닉 상태를 하나로 합쳤다. 이 논문에는 "GRU"라는 이름이 없고, Chung 외 2014가 GRU라고 불렀다.
- 식의 방향이 논문마다 다르다. Cho 외 2014와 PyTorch `nn.GRU`는 h(t) = z ⊙ h(t−1) + (1 − z) ⊙ h̃(t)로 **z가 1이면 어제를 유지**한다. Chung 외 2014는 h(t) = (1 − z) ⊙ h(t−1) + z ⊙ h̃(t)로 반대다. 이 저장소의 설명([리포트](reports/baseline_comparison.md#gru-문-2개로-줄인-lstm))은 Chung 외 2014의 방향으로 적었다. 둘은 z를 1 − z로 바꿔 부른 것일 뿐 같은 모델이다.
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

### 베이스라인과 딥러닝 비교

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

딥러닝 숫자는 시드 3개의 평균이다(표준편차와 v3은 [리포트](reports/baseline_comparison.md#성능-비교표-test-348일)에 있다). 일반 RNN 대신 게이트가 있는 LSTM/GRU를 쓴 이유는 [리포트의 해당 절](reports/baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나)에 있다. 30일 전 신호의 기울기가 일반 RNN에서는 0.9³⁰ ≈ 0.042배로 줄지만, LSTM 기억 칸에서는 망각 문 f = 0.99일 때 0.74배가 남는다. 모든 모델은 같은 Test 348일(2025-07-15 \~ 2026-11-30)에서 평가했다.

**해석**
- 딥러닝은 평균형 베이스라인(SMA, EMA)보다 15\~67% 좋지만, **Naive와는 사실상 같다**. Validation으로 고른 GRU는 Naive보다 0.38% 나쁘고, v4가 0.16% 좋은 것은 시드 간 흔들림(약 0.4%)보다 작다.
- 원인은 데이터에 있다. 일별 주가는 랜덤 워크에 가까워 "어제 값"이 가장 좋은 예측이다. 선형회귀(지연5)도 스스로 "어제 값 × 1.004"를 골랐다.
- 개선 단계: 더 오래 학습(v0 → v1, Test MAE 5.198 → 3.442), **입력을 가격에서 수익률로**(v1 → v2, 3.442 → 3.141, 8.7% 감소). 가격 모델은 Train에서 본 적 없는 높은 가격대(Train 최고 $234, Test 최고 $359)에서 예측이 눌렸다.

#### 주가 예측에서 Naive(랜덤 워크)를 이기기 어려운 이유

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

**이 과제와 연결**: AAPL 일봉에서 LSTM/GRU(3.132\~3.141), 선형 회귀(3.139), ARIMA(3.116, [실제 프레임워크와 비교](#실제-프레임워크와-비교))가 모두 Naive(3.120)와 거의 같았다. Train에서는 Naive보다 Loss가 7% 낮았지만 Validation·Test에서는 사라졌다. Makridakis 외 2018의 "학습에는 더 맞지만 예측은 나쁘다"는 LSTM 관찰과 같은 현상이다. 딥러닝이 Naive를 이기지 못한 것은 모델을 잘못 만든 탓이라기보다, 과거 가격만으로는 예측할 신호가 거의 없는 데이터의 성질 때문이라고 보는 것이 이 논문들과 맞다.

#### 계보: 이동평균·ARIMA → GARCH → RNN/LSTM → Transformer → 다시 단순 모델

트랙 B의 베이스라인과 딥러닝이 시계열 예측 연구의 어디쯤인지 정리했다. 그림 아래쪽 (나)가 이 계보다(그림 읽는 법은 [트랙 A의 계보](#계보-손으로-설계한-특징--cnn--깊은-cnn)에 있다).

![방법론 계보: 이미지 분류·전이 학습(위)과 시계열 예측(아래)](figures/lineage.png)

**한 줄 요약 (트랙 B)**: 트랙 B의 베이스라인은 **1950\~70년대 방법**(이동평균, 지수 평활, 랜덤 워크)이고 딥러닝은 **1997\~2015년 방법**(LSTM, GRU, Attention)이다. 최근 연구(2023)는 "복잡한 Transformer보다 단순 선형이나 '마지막 값 그대로'가 나은 데이터가 있다"고 보고했고, 이 과제의 결과(Naive 3.120 ≈ GRU 3.132)도 그 쪽이다.

1. **이동평균과 지수 평활 (1950년대)**: 최근 값들의 평균으로 다음 값을 예측한다. 지수 평활은 가까운 날에 큰 가중치를 주는 평균이고, 이 과제의 EMA(α = 0.1, 0.3, 0.5)가 그것이다. Holt(1957), Brown(1959), Winters(1960)가 제안했다(fpp3 8장. 원 논문은 확인 못 함).
2. **ARIMA (Box & Jenkins 1970)**: "오늘 값은 어제 값들과 어제 오차들의 가중합"이라는 모형을 데이터에 맞춘다. 지수 평활과 함께 지금도 가장 널리 쓰이는 두 통계 방법이다. 이 과제는 직접 쓰지 않고 [실제 프레임워크와 비교](#실제-프레임워크와-비교)에서 statsmodels `ARIMA(1,1,1)`로만 돌렸다(Test MAE 3.116).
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

- 이 과제의 Test MAE는 Naive 3.120, 지수 평활(α를 statsmodels로 추정하니 0.9814, 사실상 "어제 값") 3.120, ARIMA(1,1,1) 3.116(AR·MA 계수가 0.5746과 −0.5991로 거의 상쇄), v4 LSTM 3.116, GRU 3.132였다([실제 프레임워크와 비교](#실제-프레임워크와-비교), [베이스라인 비교](#베이스라인과-딥러닝-비교)). **1950년대 방법부터 2014년 방법까지 모두 "어제 값 그대로"에 모였다.** Zeng 외의 환율 표에서 Repeat가 Transformer를 이긴 것과 같은 현상이고, 원인도 같다. 데이터에 예측할 방향 신호가 거의 없다.
- 그래서 이 과제의 결론("딥러닝이 Naive를 못 이긴 것은 모델 탓보다 데이터 탓")은 계보의 마지막 단계(2018 Makridakis, 2023 Zeng)와 맞는다. Transformer나 Informer로 바꿔도 하루 앞 수익률에서 Naive를 이긴다는 근거는 찾지 못했다.

**이 과제의 한계를 푸는 후속 방법** (대표 모델과 정직한 한계)

| 이 과제의 한계 (숫자) | 후속 방법 | 무엇이 바뀌나 | 정직한 한계 |
|---|---|---|---|
| 트랙 B: 방향(평균)은 Naive를 못 넘음 | **GARCH** | 방향 대신 변동성(흔들림의 크기)을 예측. 위험 관리에는 이쪽이 쓸모 있다 | 이 저장소에서는 실행하지 않았다. 수익률 예측(MAE) 자체를 좋게 하지는 않는다 |
| 트랙 B: 같은 | **DLinear, Informer** | 여러 변수·긴 구간 예측용 | 긴 구간 벤치마크 결과이고, 하루 앞 주가에서 Naive를 이긴다는 보고는 찾지 못했다 |

## 편향/분산 진단

> 자세한 내용: [reports/diagnosis.md](reports/diagnosis.md)

| 실험 | Train | Validation | 진단 | 처방 → 결과 |
|---|---|---|---|---|
| A: LP/FT, K=5 | 정확도 1.000 | 0.65\~0.71 | High Variance (격차 0.29\~0.35) | 많이 얼리기(LP) → K=5에서 최고 |
| A: LP/FT, K=40 | 정확도 1.000 | 0.87\~0.88 | High Variance (격차 0.12\~0.13) | 데이터↑로 격차가 줄어드는 것 확인. 강한 증강 → 시드 간 흔들림 0.025 → 0.006, 평균 Test +1.5%p |
| A: Scratch, K=40 | Loss 0.164, 정확도 0.975 | Loss 1.183, 정확도 0.550 | High Bias + High Variance | 사전 학습 가중치 → +31.3%p |
| B: v0 LSTM-가격 150ep | Loss가 Naive의 1.6배 | Loss가 Naive의 1.8배 | High Bias (최저점이 148\~150 epoch, 덜 학습) | epoch 400(v1) → Test MAE 5.198 → 3.442 |
| B: v1 LSTM-가격 | Loss ≈ Naive | Loss ≈ Naive | 학습 구간에서는 정상, Test에서 외삽 실패 | 수익률 입력(v2) → Test MAE 8.7% 감소 |
| B: v3 LSTM-과적합 | Loss 0.0024 | Loss 2.137 (Naive 1.191) | High Variance | Dropout 0.3 + L2 + 조기 종료(v4) → 격차 사라짐 |
| B: v4 LSTM-규제 | Loss 0.796 ≈ Naive | Loss 1.191 = Naive | 줄일 수 없는 오차 | 복잡도를 올리면 v3처럼 과적합 → 새 정보가 필요 |

## 규제 종류별 설명과 비교 실험

> 코드: [src/experiment_regularization.py](src/experiment_regularization.py) · 로그: [logs/experiment_regularization.log](logs/experiment_regularization.log) · 숫자: `results/experiment_regularization.json`

**규제(regularization)란**: 모델이 Train 데이터를 "외우지" 못하게 일부러 제약을 거는 방법이다. 이 과제의 전이 학습 모델은 Train 정확도가 거의 모두 1.000인데 Validation은 0.65\~0.88이다([편향/분산 진단](#편향분산-진단)). 이 차이가 외운 몫(High Variance)이고, 규제는 이 차이를 줄여 처음 보는 사진에서 더 잘 맞히려는 것이다.

### 규제 정리

| 규제 | 식 | 숫자 예시 | 하는 일 | 언제 쓰나 | 이 과제에서 |
|---|---|---|---|---|---|
| **L2 (Adam의 weight_decay)** | 기울기에 λw를 더한다(손실 + (λ/2)Σw²) | λ = 0.01, w = 2면 기울기에 0.02가 더해진다 | 큰 가중치일수록 세게 0 쪽으로 끈다 | SGD와 함께 쓸 때 가장 기본 | 트랙 B 모든 실험(`torch.optim.Adam(weight_decay=...)`) |
| **AdamW (분리된 weight decay)** | 기울기와 따로, 매 걸음 w ← (1 − ηλ)w | 학습률 η = 0.003, λ = 1이면 한 걸음에 0.3%씩. 240걸음 뒤 0.997²⁴⁰ ≈ 0.49배 | Adam이 기울기를 나누는 과정과 상관없이 모든 가중치를 같은 비율로 줄인다 | Adam으로 학습하면서 가중치를 줄이고 싶을 때 | 트랙 A 모든 실험(`torch.optim.AdamW(weight_decay=1e-4)`) |
| **Dropout** | 학습 때 값을 확률 p로 0으로 만들고 남은 값을 1/(1 − p)배 | p = 0.5면 512개 특징 중 약 256개만 쓰고 2배로 키운다 | 특정 뉴런·특징 몇 개에 기대 외우는 것을 막는다 | 큰 은닉층, 데이터가 적을 때 | 트랙 B v2(0.2), v4(0.3) |
| **조기 종료** | Validation Loss가 가장 낮은 epoch의 가중치를 쓴다 | 아래 실험 K=40에서 60 epoch 중 평균 20번째 | 외우기 시작하기 전에 멈춘다 | 거의 언제나(공짜에 가깝다) | 트랙 A·B 모든 실험 |
| **데이터 증강** | 학습 사진을 무작위로 자르고 뒤집어 매번 다른 사진처럼 쓴다 | 사진 60장 × 증강 10가지 = 사실상 600가지 | 같은 사진을 두 번 보지 않게 해 외우기 어렵게 한다 | 이미지처럼 "바꿔도 정답이 같은" 데이터 | 트랙 A 미세 조정, [오차 분석 후 처방](#트랙-a-few-shot-전이-학습). 트랙 B에는 쓰지 않음([이유](reports/leakage.md#시계열-증강-명세-주의-사항)) |
| **층 얼리기(동결)** | 사전 학습 층의 `requires_grad = False` | LP는 학습 파라미터가 11,179,590개 → 3,078개(약 3,600분의 1) | 바꿀 수 있는 것을 줄여 외울 여지를 줄인다. 사전 학습 특징을 그대로 지킨다 | 데이터가 아주 적을 때 | 트랙 A: K=5에서 LP 0.621 > FT 0.578·0.583 |
| **Label smoothing** | 정답 확률 목표를 1 대신 1 − ε + ε/C, 나머지는 ε/C로 | ε = 0.1, 6품종이면 목표가 정답 0.917, 나머지 각 0.017 | 정답에 100% 확신하지 않게 해 점수(logit)가 끝없이 커지는 것을 막는다 | 클래스가 많고 학습을 오래 할 때(대규모 이미지 분류) | 이 실험에서만 시험 |
| **기울기 클리핑** (규제라기보다 안정화) | 기울기 전체 길이가 1.0을 넘으면 같은 비율로 줄인다 | 길이 4인 기울기 → 4분의 1로 | 한 번에 너무 큰 걸음을 막는다(RNN 기울기 폭발) | RNN, 학습이 출렁일 때 | 트랙 B 모든 실험 |

AdamW와 L2(Adam의 weight_decay)의 원 논문은 트랙 A의 [AdamW와 Cosine 학습률](#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기), 데이터 증강은 [데이터 증강](#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기), 기울기 클리핑은 트랙 B의 [기울기 소실·폭발과 기울기 클리핑](#기울기-소실폭발과-기울기-클리핑)에 있다. 나머지 셋(Dropout, Label smoothing, 조기 종료)의 원 논문은 바로 아래에 있다.

#### Dropout: 학습 때 뉴런을 무작위로 끄기

**이 방법은 어디서 왔나** (원 논문에서: Srivastava 외 2014). 위 [규제 정리](#규제-정리) 표의 Dropout 줄이다.

**논문**: N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov 2014, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR 15:1929–1958).

- 학습 걸음마다 뉴런을 무작위로 지워 "얇아진" 신경망을 학습한다. 뉴런들이 서로 기대어 함께 외우는 것(co-adaptation)을 막고, 가중치를 공유하는 아주 많은 신경망을 평균하는 효과를 낸다.
- **p의 뜻이 PyTorch와 반대다.** 논문의 p는 뉴런을 **남길** 확률이고 Test 때 가중치에 p를 곱한다. PyTorch `nn.Dropout(p)`의 p는 **끌** 확률이고, 학습 때 남은 값을 1/(1 − p)배로 키워 Test 때는 그대로 쓴다. 두 방식 모두 학습과 Test에서 출력의 기댓값을 같게 맞춘다. 숫자 예시는 [STUDY.md 3단계](STUDY.md#3단계-편향과-분산-진단)에 있다.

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

![규제 종류별 비교](figures/reg_comparison.png)

**결과에서 배운 것**

- **데이터가 가장 적을 때(K=10, 60장) 가장 효과가 큰 규제는 데이터 증강이었다(+2.61%p).** 그림 오른쪽에서도 증강(빨강)만 Validation Loss가 뚜렷이 낮다. 사진 60장으로는 어떤 가중치 규제로도 Train 정확도 1.000을 막지 못했지만, 증강은 "다른 사진"을 보여 줘 일반화 자체를 늘린다.
- **데이터가 늘면(K=40) 증강 효과가 사라지고 조기 종료가 가장 나았다(+0.44%p, 평균 20번째 epoch).** 240장이면 원본만으로도 꽤 다양해서, 증강한 사진이 원본 특징과 조금 다른 분포가 되는 손해가 이득과 비슷해진 것으로 보인다(원인은 따로 확인하지 않음).
- **가중치 규제(L2, AdamW)와 Dropout은 ±0.6%p 안이었다.** 분류기 하나(파라미터 3,078개)만 학습하는 LP는 이미 강하게 규제된 상태라 더 누를 여지가 작다. 너무 세게 걸면 오히려 나빴다(K=40, AdamW λ = 10: 0.780, Train 정확도도 0.907로 떨어짐 = High Bias 쪽으로 넘어감).
- **Label smoothing은 두 K 모두에서 나빠졌다(−1.5, −2.5%p).** 가장 약한 0.05에서도 나빴다. 이 기법은 클래스가 많고 오래 학습하는 대규모 분류에서 주로 쓰이는데, 6품종·60\~240장·분류기 하나만 학습하는 이 설정에는 맞지 않았다. 정확한 원인은 따로 확인하지 않았다.
- **Validation으로 고른 값이 Test에서도 최선은 아니었다.** K=10에서 L2는 λ = 0.1이 Validation 0.823으로 가장 높아 골랐지만, Test는 λ = 0.01(0.736)보다 낮은 0.733이었다. Validation 300장의 정확도 82%는 사진 표본 때문에 ±2.2%p쯤 흔들리므로(이항 표준오차 √(0.82 × 0.18 ÷ 300)), 1%p 안팎의 Validation 차이로는 세기를 확실히 고를 수 없다.
- **불확실성을 정직하게 보면**: 위 ±는 시드(초기값·순서)에 따른 흔들림만 잰 것이다. Test 597장 자체도 표본이라 정확도 0.74\~0.84는 ±1.5\~1.8%p쯤 흔들린다. 같은 Test 사진에서 비교한 차이라 이 흔들림이 차이에 그대로 더해지지는 않지만, 다른 고양이 사진에서도 같은 순서가 나올지는 이 실험만으로 장담할 수 없다. 표준오차의 2배를 넘는 차이(K=10 증강 +2.61 ± 0.37, 두 K의 label smoothing, K=40 조기 종료 +0.44 ± 0.16)만 "효과가 있다/없다"고 말할 수 있다.
- **층 얼리기도 규제다.** 기존 실험에서 K=5(30장)일 때 학습 파라미터를 3,078개로 줄인 LP가 Test 0.621로, 840만\~1,120만 개를 학습한 FT(0.578, 0.583)보다 높았다([트랙 A](#트랙-a-few-shot-전이-학습)). 데이터가 적을수록 "덜 바꾸게 하는 것"이 강한 규제가 된다.

**언제 무엇을 쓰나** (이 과제에서 확인한 것 + 실무 관례)
- 이미지가 아주 적다 → **데이터 증강**과 **층 얼리기**부터.
- 데이터가 조금 있다 → **조기 종료**는 거의 공짜이니 늘 쓴다.
- Adam으로 가중치를 줄이고 싶다 → L2보다 **AdamW**. 세기는 Validation으로 고르되, 1%p 안팎 차이는 믿지 않는다.
- 큰 은닉층이 있다 → **Dropout**(트랙 B v4처럼 큰 LSTM에서 과적합을 없앴다).
- 클래스가 많고 학습이 길다 → **Label smoothing**을 시험해 볼 만하지만, 작은 Few-shot 분류에서는 이 실험처럼 손해일 수 있다.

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

## 보너스 1: Hyperparameter Tuning

> 코드: [src/hparam_search.py](src/hparam_search.py) · 로그: [logs/hparam_search.log](logs/hparam_search.log)

v2 수익률 모델의 파라미터 7개(셀 종류, 창 길이, hidden, 층 수, Dropout, 학습률, weight decay)를 탐색했다. Grid로 값을 4개씩만 잡아도 4⁷ = 16,384번 학습해야 한다. 그래서 **Random Search 24회(Coarse)** 로 넓게 본 뒤, 상위 5개가 차지한 범위로 좁혀 **12회 더(Fine)** 찾았다. 학습률과 weight decay는 로그 눈금으로 뽑았다. 선택 기준은 Validation Loss이고, Test는 고른 설정 하나만 시드 3개로 평가했다.

![보너스 1](figures/bonus_hparam_search.png)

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

## 보너스 2: Attention

> 코드: [src/attention_experiment.py](src/attention_experiment.py), [src/ts_models.py](src/ts_models.py) (`AdditiveAttention`) · 로그: [logs/attention_experiment.log](logs/attention_experiment.log)

LSTM의 모든 시점 은닉 상태에 점수 eᵢ = vᵀ tanh(W hᵢ)를 매긴다. 이 점수를 softmax 가중치로 바꿔 섞은 context를 마지막 은닉 상태와 이어 붙여 예측한다.

![보너스 2 모델 구조: LSTM + Additive Attention](figures/arch_bonus_lstm_attention.png)

![보너스 2](figures/bonus_attention.png)

| 실험 | 모델 | 길이 20 | 길이 60 | 길이 120 |
|---|---|---|---|---|
| Adding Problem, Test MSE (못 배우면 0.167) | RNN | 0.0122 | 0.1550 | 0.1579 |
| | LSTM | 0.0008 | 0.0020 | 0.1578 |
| | **LSTM+Attention** | **0.0001** | **0.0000** | **0.0001** |
| AAPL 수익률, Test MAE (Naive 3.120) | LSTM | 3.132 ± 0.006 | 3.141 ± 0.010 | 3.141 ± 0.010 |
| | LSTM+Attention | 3.135 ± 0.008 | 3.136 ± 0.004 | 3.141 ± 0.011 |

- **Adding Problem**(수열에서 표시된 두 값의 합 맞히기)은 먼 과거의 한 지점을 기억해야 풀린다. RNN은 길이 60에서, LSTM은 길이 120에서 "평균만 맞히는" 수준(0.158)으로 무너졌다. Attention은 120걸음 전의 값도 직접 가져와 세 길이 모두 거의 완벽했다. 그림 (나)에서 가중치가 표시된 두 위치에 0.5씩 몰려 있다.
- **LSTM이 RNN보다 긴 수열에 강한 이유**도 여기서 보인다. RNN은 60걸음에서 이미 실패했지만 LSTM은 60걸음까지 버텼다. 기억 칸(cell state)이 덧셈으로 이어져 기울기가 덜 사라지기 때문이다([STUDY.md 7단계](STUDY.md#7단계-rnn-lstm-gru)).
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

## 활성화 함수의 모양과 쓰임

> 코드: [src/draw_activations.py](src/draw_activations.py) · 로그: [logs/draw_activations.log](logs/draw_activations.log)

![활성화 함수의 모양과 미분](figures/activations.png)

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

**이 과제 결과와 연결**: 보너스 2의 Adding Problem에서 게이트가 없는 일반 RNN(tanh만 매일 곱해짐)은 길이 60에서 실패했고(Test MSE 0.155), Sigmoid 게이트와 덧셈 기억 칸이 있는 LSTM은 성공했다(0.002). Tanh 미분(최대 1, 대부분 1보다 작음)을 60번 곱하면 기울기가 사라지지만, LSTM 기억 칸은 망각 문 f를 곱할 뿐이라 f가 1에 가까우면 기울기가 남는다([LSTM/GRU를 쓴 이유](reports/baseline_comparison.md#왜-일반-rnn이-아니라-lstmgru를-썼나)).

## 실제 프레임워크와 비교

> 코드: [src/compare_frameworks.py](src/compare_frameworks.py) · 로그: [logs/compare_frameworks.log](logs/compare_frameworks.log) · 숫자: `results/compare_frameworks.json`

이 과제에서는 개념을 보이려고 몇 가지를 직접 만들었다(Attention, 베이스라인, 학습 루프와 조기 종료, 하이퍼파라미터 탐색, Train 전용 스케일러, 층 얼리기). 같은 일을 하는 실제 라이브러리와 무엇이 같고 다른지, 같은 입력으로 잰 결과와 함께 정리했다.

**측정 방법**: 비교용 statsmodels는 이 프로젝트의 의존성에 넣지 않고 실행할 때만 임시로 설치한다. 속도는 같은 입력으로 30번 잰 중앙값이고, CPU 4스레드에서 다른 작업과 함께 잰 것이라 대략적인 값이다.

```bash
uv run --with statsmodels python src/compare_frameworks.py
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

## 관련 논문 한눈에 보기

각 방법의 원 논문 발췌는 본문에서 그 방법을 처음 설명하는 곳에 **이 방법은 어디서 왔나** 표시와 함께 붙였다. 이 절은 그 발췌들의 목록이다(첫 칸을 누르면 본문의 해당 위치로 간다). 숫자는 모두 원문(arXiv, 학술지 PDF, 공식 문서)에서 직접 확인한 것이고, 확인하지 못한 것은 쓰지 않았다.

논문마다 **원문에서** 칸에 핵심 문장을 영어 그대로 옮겼다(따옴표 안은 원문, 괄호 안은 위치). 아래에 우리말 뜻과 이 과제의 어디에 해당하는지를 적었다. 원문을 구하지 못했거나 글자를 읽을 수 없는 스캔본(Gers 외 1999, Bengio 외 1994)은 인용하지 않고 요지만 적었다. Fama 1970은 글자를 읽을 수 있는 JSTOR 사본을 찾아 인용을 더했다. 인용문은 PDF에서 글자를 뽑아 원문과 대조했다(줄바꿈 하이픈과 띄어쓰기만 정리). 이 과제의 방법이 기존 연구 흐름의 어디에 있는지는 본문의 "계보" 절들에 주제별로 나눠 적었고, 이 절 끝의 [방법론 계보](#방법론-계보-이-과제의-방법은-어디쯤인가)에 한눈에 모았다.

| 방법 | 코드 위치 | 원 논문 | 원문 확인 |
|---|---|---|---|
| [합성곱 신경망(가중치 공유)](#cnn-같은-필터를-위치마다-다시-쓰는-신경망) | `torchvision.models.resnet18` (`src/transfer_learning.py`) | LeCun 외 1998 | 확인 (저자 사본) |
| [잔차 연결(ResNet18)](#resnet-층을-깊게-쌓아도-학습이-되게-한-지름길-연결) | `src/transfer_learning.py` `build_model` | He 외 2016 | 확인 |
| [ImageNet 사전 학습 가중치](#imagenet-사전-학습-가중치가-배운-데이터) | `ResNet18_Weights.IMAGENET1K_V1` | Deng 외 2009, Russakovsky 외 2015 | 확인 |
| [BatchNorm(얼린 층은 평가 모드)](#batchnorm-추론-때는-모집단-통계를-쓴다) | ResNet18 내부, `src/transfer_learning.py` `build_model` | Ioffe & Szegedy 2015 | 확인 |
| [He 초기화(Scratch)](#he-초기화-처음부터-학습할-때의-시작값) | torchvision ResNet의 `kaiming_normal_` | He 외 2015 | 확인 |
| [전이 학습(LP, 미세 조정)](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지) | `src/transfer_learning.py`, `src/lp_augment_experiment.py` | Yosinski 외 2014, DeCAF, Razavian 외 2014, R-CNN, ULMFiT, Kornblith 외 2019, He 외 2019, Kumar 외 2022, Alain & Bengio 2016 | 확인 |
| [데이터셋](#oxford-iiit-pet-이-과제-데이터의-원-논문) | `src/pet_data.py` | Parkhi 외 2012 | 확인 |
| [데이터 증강(자르기, 뒤집기, Random Erasing)](#데이터-증강-정답이-바뀌지-않는-변형으로-사진-늘리기) | `src/pet_data.py` `train_transform`, `src/improve_pet.py` | Simard 외 2003, Krizhevsky 외 2012, Szegedy 외 2015, Zhong 외 2020 | 확인 |
| [Adam](#adam-파라미터마다-걸음-크기를-맞추는-최적화) | `src/ts_models.py` `train_model`, `src/experiment_regularization.py` | Kingma & Ba 2015 | 확인 |
| [AdamW, Cosine 학습률 감소](#adamw와-cosine-학습률-가중치-감소를-기울기와-떼어-놓기) | `src/transfer_learning.py`, `src/experiment_regularization.py` | Loshchilov & Hutter 2019, 2017 | 확인 |
| [Dropout](#dropout-학습-때-뉴런을-무작위로-끄기) | `src/ts_models.py` `RNNRegressor`, `src/experiment_regularization.py` | Srivastava 외 2014 | 확인 |
| [Label smoothing](#label-smoothing-정답에-100-확신하지-않게) | `src/experiment_regularization.py` | Szegedy 외 2016 | 확인 |
| [조기 종료](#조기-종료-언제-멈출까) | `src/ts_models.py` `train_model`(`patience`), `src/transfer_learning.py` `run` | Prechelt 1998 | 확인 (KIT 저장소 사본) |
| [RNN(Elman), BPTT](#rnn과-bptt-순환-신경망의-원형과-학습법) | `src/ts_models.py` (`nn.RNN`, `loss.backward()`) | Elman 1990, Werbos 1990 | 확인 |
| [기울기 소실·폭발, 기울기 클리핑](#기울기-소실폭발과-기울기-클리핑) | `src/ts_models.py` `train_model`(`clip_grad_norm_`) | Bengio 외 1994, Pascanu 외 2013 | Pascanu 외만 확인 (Bengio 외 1994는 못 함) |
| [LSTM, Adding Problem](#lstm과-adding-problem) | `src/ts_models.py`, `src/attention_experiment.py` | Hochreiter & Schmidhuber 1997 | 확인 (망각 문의 Gers 외 1999는 못 함) |
| [GRU](#gru-문을-2개로-줄인-lstm) | `src/ts_models.py` | Cho 외 2014, Chung 외 2014 | 확인 |
| [Additive Attention](#attention-먼-곳을-직접-보는-장치) | `src/ts_models.py` `AdditiveAttention` | Bahdanau 외 2015 | 확인 |
| [Random Search](#random-search-격자보다-무작위가-나은-이유) | `src/hparam_search.py` | Bergstra & Bengio 2012 | 확인 |
| [Naive(랜덤 워크) 기준선](#주가-예측에서-naive랜덤-워크를-이기기-어려운-이유) | `src/baselines.py` | Fama 1970, Meese & Rogoff 1983, Makridakis 외 2018 | 확인 |
| [지수 평활(EMA 베이스라인)](#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델) | `src/baselines.py` `ema` | Holt 1957, Brown 1959, Winters 1960 | 원 논문은 확인 못 함. 연도와 저자는 Hyndman & Athanasopoulos 교과서(fpp3) 8장에서 확인 |
| [ARIMA(비교용으로만 실행)](#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델) | `src/compare_frameworks.py` | Box & Jenkins 1970 | 원 책은 확인 못 함. fpp3 9장에서 확인 |
| [방법론 계보에 나오는 앞뒤 연구](#방법론-계보-이-과제의-방법은-어디쯤인가) (SIFT, HOG, VGG, ProtoNet, Chen 외, Tian 외, ViT, CLIP, GARCH, Informer, DLinear) | 코드 없음 (위치 설명용) | 각 절 참고 | 확인 (Engle 1982 ARCH만 못 함) |

### 방법론 계보: 이 과제의 방법은 어디쯤인가

> **이 절에서 알 수 있는 것**: 두 트랙이 푸는 문제(적은 사진으로 비슷한 품종 가르기, 내일 주가 맞히기)를 예전에는 어떻게 풀었는지, 이 과제가 쓴 방법이 그 흐름의 어디에 있는지, 그 뒤에 무엇이 나왔는지. 위 절들에서 이미 인용한 논문(ResNet, DeCAF, R-CNN, LSTM, GRU, Attention, Fama, Makridakis 등)은 여기서 다시 인용하지 않고 이름만 쓴다.

**한 줄 요약**: 트랙 A는 **2014\~2016년의 방법**(사전 학습 CNN + LP/미세 조정)에 서 있고, 그 뒤 연구(2019\~2020)가 "few-shot에서는 얼린 특징 + 선형 분류기가 의외로 강하다"고 확인했다. 트랙 B의 베이스라인은 **1950\~70년대 방법**(이동평균, 지수 평활, 랜덤 워크)이고 딥러닝은 **1997\~2015년 방법**(LSTM, GRU, Attention)이다. 최근 연구(2023)는 "복잡한 Transformer보다 단순 선형이나 '마지막 값 그대로'가 나은 데이터가 있다"고 보고했고, 이 과제의 결과(Naive 3.120 ≈ GRU 3.132)도 그 쪽이다.

주제별 계보는 본문에서 그 방법을 설명한 바로 뒤에 있다. 그림([figures/lineage.png](figures/lineage.png))은 첫 계보 절에 있다.

| 트랙 | 계보 | 본문 위치 |
|---|---|---|
| A | 손으로 설계한 특징(SIFT, HOG) → CNN(AlexNet, VGG, ResNet) | [계보: 손으로 설계한 특징 → CNN → 깊은 CNN](#계보-손으로-설계한-특징--cnn--깊은-cnn) (트랙 A 층별 역할 뒤) |
| A | CNN → 전이 학습(DeCAF, R-CNN, LP와 미세 조정) | [전이 학습 전략](#전이-학습-전략-얼린-특징-위의-분류기부터-미세-조정까지)의 "계보에서의 자리" (네 전략 뒤) |
| A | few-shot 전용 방법(ProtoNet) → "좋은 특징이면 단순해도 된다"(Chen 외, Tian 외) | [계보: few-shot 전용 방법과 단순한 LP](#계보-few-shot-전용-방법과-단순한-lp) (재실험 뒤) |
| A | 대규모 사전 학습(ViT, CLIP) | [계보: 대규모 사전 학습(ViT, CLIP)과 남은 한계](#계보-대규모-사전-학습vit-clip과-남은-한계) (오차 분석 뒤) |
| B | 이동평균·지수 평활 → ARIMA → GARCH → RNN/LSTM/GRU → Transformer → 다시 단순 모델 | [계보: 이동평균·ARIMA → … → 다시 단순 모델](#계보-이동평균arima--garch--rnnlstm--transformer--다시-단순-모델) (베이스라인과 딥러닝 비교 뒤) |

## 명세에서 확인할 점

- **오차 분석의 Human-in-the-loop**: 명세는 "모델이 틀린 실제 데이터를 사람이 직접 확인"하라고 한다. 이번 93건의 태그는 처음에 이 저장소를 만든 AI 보조 도구(Claude)가 확인용 시트의 사진을 하나씩 직접 보고 붙였다. 그 뒤 사용자가 태그를 함께 표시한 시트(`data/error_review/sheet_01~08.png`, 사진 위 파란 글씨)로 93건을 검토했고 고친 태그는 없었다(2026-12-04). 처음 판단을 AI가 했다는 점을 밝혀 둔다. 나중에 태그를 고친다면(`reports/error_analysis.md`는 자동으로 다시 만들어지지 않는다) `uv run python src/error_analysis.py`로 `results/error_tables.md`와 갤러리를 다시 만들고, 그 표로 `reports/error_analysis.md`의 통계 부분과 README·diagnosis의 태그 숫자를 고친다. `improve_pet.py`도 다시 실행해야 태그별 해결 수가 맞는다.
- **오차 분석에 Test를 쓴 것**: 30건 이상을 모으려면 Validation(300장, 오분류 약 36건)보다 Test(597장, 93건)가 넉넉해서 Test 오분류를 분석했다. 대신 처방은 Validation 정확도로 골랐고, Test는 고른 뒤 비교에만 썼다. 그래도 Test 사진을 본 사람이 처방 후보를 정했으므로 Test 개선 폭은 조금 낙관적일 수 있다.
- **용어 통일 규칙과 명세 자체의 표기**: 제약 사항은 Train/Validation/Test로 통일하라고 하지만, 명세 본문은 "Train/Dev/Test"(과제 목표), "Train/Val Loss"(결과물, 시각화 가이드)를 쓴다. 이 저장소는 규칙대로 Validation으로 적었다.
- **피쳐 생성 시점**: 체크포인트 4는 "분할 전에 생성"하라고 한다. 분할 전에 만들어도 안전한 것은 과거 값만 쓰는 피쳐뿐이라, 이 저장소는 "잘라 보기 검사"로 그 조건을 확인했다([leakage.md](reports/leakage.md#4-피쳐-생성-시점-분할-전에-과거-값만으로)).
- **시계열 증강 범주**: 명세는 "금지/주의 범주를 반드시 확인"하라고 하지만 목록이 없다. 이 저장소는 트랙 B에 증강을 쓰지 않았고, 판단 근거를 [leakage.md](reports/leakage.md#시계열-증강-명세-주의-사항)에 적었다.
- **"최소 기준" 건수**: 기능 요구 사항 5의 제목은 "최소 기준"인데 본문에 건수가 없다. 최종 결과물의 "최소 30건"을 따랐다.
- **제공 CSV 파일**: "인터넷 불가 시 제공 CSV 사용 가능"이라는데 위치가 명세에 없다. 처음 받은 주가를 `data/`에 CSV로 저장해 그 파일로 실험했다.
- **Dogs vs Cats 대신 Oxford-IIIT Pet**: 명세 추천 표의 Dogs vs Cats는 라이선스가 불명확해서, 라이선스가 분명한(CC BY-SA 4.0) Oxford-IIIT Pet을 썼다. 명세의 "클래스당 50장 미만" 조건은 Train에만 적용했다(Validation과 Test는 평가용이라 더 많다).

## 참고 자료와 출처

- 과제 명세: [docs/A6-2.pdf](docs/A6-2.pdf)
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
- Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS. https://arxiv.org/abs/1706.03762 (내적 Attention, STUDY.md에서 비교용으로만 설명)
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
