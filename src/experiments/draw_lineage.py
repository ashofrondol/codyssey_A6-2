"""이 과제가 쓰는 방법이 기존 연구 흐름의 어디에 있는지 계보 그림으로 그린다(figures/lineage.png).

위: 이미지 분류·전이 학습 계보 (트랙 A), 아래: 시계열 예측 계보 (트랙 B).
연도와 이름은 docs/09_papers_glossary.md "방법론 계보" 절에서 원문으로 확인한 것만 쓴다.
빨간 굵은 테두리 + 빨간 글씨가 이 과제에서 쓴 방법이다.

실행: uv run python src/experiments/draw_lineage.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, GREEN, RED, save_figure, setup_style


def xpos_series(year):
    """시계열 그림: 2000년 이전은 1년 = 0.45칸, 이후는 1년 = 1.6칸(최근에 방법이 몰려 있어서)."""
    return (year - 1955) * 0.45 if year < 2000 else 45 * 0.45 + (year - 2000) * 1.6


def xpos_image(year):
    """이미지 그림: 1996년부터 1년 = 1칸."""
    return year - 1996


# (키, 그릴 가로 위치(연도 단위), 글상자 문구, 줄(0이 아래), 이 과제에서 썼나, 갈래 색)
# 글상자가 겹치지 않게 가로 위치를 실제 연도에서 1~2년 옮긴 것이 있다. 정확한 연도는 글상자 안 숫자다.
IMAGE = [
    ("lenet", 1998, "LeNet-5 (1998)\n합성곱·가중치 공유", 1, False, GRAY),
    ("sift", 2004, "SIFT (2004)\n손으로 설계한 특징", 3, False, GRAY),
    ("hog", 2005.5, "HOG + 선형 SVM\n(2005)", 1, False, GRAY),
    ("parkhi", 2009.8, "Parkhi 외 (2012)\nPet 37품종 59.21%\n(손설계 특징+SVM)", 3, False, GRAY),
    ("alexnet", 2012, "AlexNet (2012)\nGPU로 학습한 CNN", 0, False, BLUE),
    ("decaf", 2012.9, "DeCAF·Razavian (2014)\n얼린 특징 + 선형\n= LP", 3, True, GREEN),
    ("rcnn", 2014.5, "R-CNN (2014)\n사전 학습→미세 조정\n= FT", 2, True, GREEN),
    ("vgg", 2015, "VGG (2015)\n3×3을 깊게", 1, False, BLUE),
    ("resnet", 2016.3, "ResNet (2016)\n지름길 연결\n(이 과제 ResNet18)", 0, True, BLUE),
    ("proto", 2017.4, "ProtoNet (2017)\nfew-shot 메타 학습", 2, False, GREEN),
    ("chen", 2018.6, "Chen 외 (2019)\n얼린 특징+새 분류기가\n메타 학습과 비슷", 3, False, GREEN),
    ("tian", 2019.6, "Tian 외 (2020)\n좋은 특징 + 선형이면\n충분", 1, False, GREEN),
    ("vit", 2021, "ViT (2021)\n사진을 조각내\nTransformer로", 0, False, BLUE),
    ("clip", 2021.6, "CLIP (2021)\n글과 사진을 함께 학습\nPet zero-shot 93.5%", 2, False, BLUE),
]
IMAGE_LINKS = [
    ("lenet", "alexnet", "-"), ("sift", "parkhi", ":"), ("hog", "parkhi", ":"),
    ("alexnet", "vgg", "-"), ("vgg", "resnet", "-"), ("alexnet", "decaf", "-"),
    ("alexnet", "rcnn", "-"), ("resnet", "vit", ":"), ("rcnn", "proto", ":"),
    ("decaf", "chen", "-"), ("proto", "chen", ":"), ("chen", "tian", "-"),
    ("tian", "clip", ":"), ("parkhi", "decaf", ":"),
]

SERIES = [
    ("es", 1958, "지수 평활\n(Holt 1957·Brown 1959·\nWinters 1960) = EMA", 3, True, GRAY),
    ("fama", 1970, "효율적 시장·랜덤 워크\n(Fama 1970)\n= Naive 기준선", 0, True, GRAY),
    ("arima", 1971, "ARIMA\n(Box & Jenkins 1970)\n※ 비교용으로만 실행", 1, True, GRAY),
    ("arch", 1982, "ARCH (Engle 1982)\n변동성 자체를 예측", 3, False, GRAY),
    ("garch", 1986, "GARCH\n(Bollerslev 1986)", 0, False, GRAY),
    ("elman", 1990, "단순 RNN\n(Elman 1990)", 1, False, BLUE),
    ("lstm", 1997, "LSTM (1997)\n기억 칸", 3, True, BLUE),
    ("gru", 2014, "GRU (2014)\n문 2개", 0, True, BLUE),
    ("attn", 2015, "Attention\n(Bahdanau 2015)\n= 보너스 2", 3, True, BLUE),
    ("trans", 2017, "Transformer\n(Vaswani 2017)", 1, False, BLUE),
    ("mak", 2018, "Makridakis 외 (2018)\nM3에서 통계 > ML", 0, False, GRAY),
    ("informer", 2021, "Informer (2021)\n긴 시계열용\nTransformer", 3, False, BLUE),
    ("dlinear", 2023, "DLinear (2023)\n선형 1층이\nTransformer를 이김", 0, False, GREEN),
]
SERIES_LINKS = [
    ("es", "arima", ":"), ("arima", "arch", ":"), ("arch", "garch", "-"),
    ("elman", "lstm", "-"), ("lstm", "gru", "-"), ("gru", "attn", "-"),
    ("attn", "trans", "-"), ("trans", "informer", "-"), ("informer", "dlinear", ":"),
]

LANE_Y = {0: 0.0, 1: 1.2, 2: 2.4, 3: 3.6}


def draw_panel(ax, nodes, links, title, years, xpos, xlim):
    pos = {}
    for key, year, text, lane, ours, color in nodes:
        x, y = xpos(year), LANE_Y[lane]
        pos[key] = (x, y)
        ax.text(
            x, y, text, ha="center", va="center",
            fontsize=8.6 if ours else 7.8,
            fontweight="bold" if ours else "normal",
            color=RED if ours else "#222222",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#FFF1F0" if ours else "white",
                edgecolor=RED if ours else color,
                linewidth=2.2 if ours else 1.0,
            ),
            zorder=3,
        )
    for a, b, style in links:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                linestyle="-" if style == "-" else (0, (2, 2)),
                color="#777777", linewidth=1.0, shrinkA=22, shrinkB=22, zorder=1,
            )
        )
    ax.set_xticks([xpos(y) for y in years])
    ax.set_xticklabels([str(y) for y in years], fontsize=8)
    ax.set_yticks([])
    ax.set_ylim(-0.7, 4.3)
    ax.set_xlim(xpos(xlim[0]), xpos(xlim[1]))
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=11, loc="left")


def main():
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(15, 11))
    draw_panel(
        axes[0], IMAGE, IMAGE_LINKS,
        "(가) 트랙 A: 이미지 분류 → 전이 학습 → few-shot → 대규모 사전 학습",
        list(range(1996, 2025, 2)), xpos_image, (1996.3, 2023.2),
    )
    draw_panel(
        axes[1], SERIES, SERIES_LINKS,
        "(나) 트랙 B: 시계열 예측 — 통계 모델 → 순환 신경망 → Transformer → 다시 단순 모델",
        [1960, 1970, 1980, 1990, 2000, 2004, 2008, 2012, 2016, 2020, 2024], xpos_series, (1953, 2024.6),
    )
    axes[1].axvline(xpos_series(2000), color=GRAY, linewidth=0.8, linestyle=(0, (1, 3)))
    fig.text(
        0.01, 0.005,
        "빨간 굵은 테두리 + 빨간 글씨 = 이 과제에서 쓴 방법. 실선 = 직접 고치거나 넓힘, 점선 = 문제의식·아이디어를 물려받음. "
        "(나)의 가로축은 2000년 앞뒤로 축척이 다르다(점선 세로줄). 글상자가 겹치지 않게 가로 위치를 1~2년 옮긴 것이 있으니 연도는 글상자 안 숫자를 본다.",
        fontsize=8.5, color="#444444",
    )
    save_figure(fig, "lineage")


if __name__ == "__main__":
    main()
