"""모델 구조 그림 3장을 AlexNet 논문(Krizhevsky et al., 2012) Figure 2 방식으로 직접 그린다.

그리는 규칙 (AlexNet 그림과 같은 표현)
- 각 층의 출력 텐서를 3D 상자로 그린다. 세로·깊이는 공간 크기(H, W), 가로 두께는 채널 수(C)를 나타낸다.
  실제 비율대로 그리면 224와 7이 32배 차이라 작은 상자가 안 보이므로, 길이는 제곱근에 비례하게 줄였다.
- 합성곱은 입력 상자 안의 작은 커널 상자와, 그 커널이 다음 상자의 한 점으로 이어지는 투영선으로 그린다.
- 완전연결층은 길고 얇은 상자에 유닛 수를 적는다.
- 색: 회색 계열 = 얼린 층(학습하지 않음), 주황 = 학습하는 층.

층 크기는 실제 코드에서 그대로 가져왔다.
- 트랙 A: torchvision resnet18, src/track_a/transfer_learning.py의 STRATEGIES와 LAYERS (fc 512 → 6)
- 트랙 B: src/track_b/timeseries_rnn.py의 EXPERIMENTS, src/track_b/ts_models.py의 RNNRegressor
- 보너스 2: src/track_b/ts_models.py의 AdditiveAttention (proj 32→32, v 32→1, head 64→1)

실행: uv run python src/experiments/draw_architectures.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, ORANGE, RED, save_figure, setup_style
from track_b.timeseries_rnn import EXPERIMENTS, FEATURES
from track_a.transfer_learning import LAYERS, STRATEGIES

FROZEN = "#B8C4D6"     # 얼린 층
TRAINED = "#F2A65A"    # 학습하는 층
INPUT = "#E8E8E8"      # 입력
EDGE = "#333333"
DX, DY = 0.55, 0.42    # 깊이 방향(W)을 비스듬히 그릴 때의 기울기


def box(ax, x, y, t, h, d, color, z=2):
    """3D 상자. (x, y)는 앞면 왼쪽 아래, t=가로 두께(채널), h=세로(H), d=깊이(W)."""
    ox, oy = d * DX, d * DY
    front = [(x, y), (x + t, y), (x + t, y + h), (x, y + h)]
    top = [(x, y + h), (x + t, y + h), (x + t + ox, y + h + oy), (x + ox, y + h + oy)]
    side = [(x + t, y), (x + t + ox, y + oy), (x + t + ox, y + h + oy), (x + t, y + h)]
    for pts, shade in ((side, 0.80), (top, 0.92), (front, 1.0)):
        rgb = np.array(plt.matplotlib.colors.to_rgb(color)) * shade
        ax.add_patch(Polygon(pts, closed=True, fc=rgb, ec=EDGE, lw=0.8, zorder=z))
    return dict(x=x, y=y, t=t, h=h, d=d)


def kernel(ax, b, k_h, k_d, frac=(0.35, 0.45), color="#5B6B8C"):
    """상자 b의 앞면 근처에 작은 커널 상자를 그리고, 투영선이 시작할 꼭짓점을 돌려준다."""
    kx = b["x"] + b["t"] * 0.15
    ky = b["y"] + b["h"] * frac[0]
    kt = max(b["t"] * 0.7, 0.06)
    box(ax, kx + b["d"] * DX * frac[1], ky + b["d"] * DY * frac[1], kt, k_h, k_d, color, z=3)
    cx = kx + b["d"] * DX * frac[1] + kt + k_d * DX
    cy = ky + b["d"] * DY * frac[1] + k_h / 2 + k_d * DY / 2
    return cx, cy


def project(ax, src, dst_box, frac=(0.45, 0.5)):
    """커널 꼭짓점에서 다음 상자의 한 점으로 투영선 두 개를 긋는다."""
    tx = dst_box["x"] + dst_box["d"] * DX * frac[1]
    ty = dst_box["y"] + dst_box["h"] * frac[0] + dst_box["d"] * DY * frac[1]
    for dy in (-0.12, 0.12):
        ax.plot([src[0], tx], [src[1] + dy, ty], color="#5B6B8C", lw=0.7, ls="--", zorder=4)
    ax.plot(tx, ty, "o", ms=2.5, color="#5B6B8C", zorder=5)
    return tx, ty


def arrow(ax, x0, y0, x1, y1, color=EDGE, lw=1.2, text=None, fs=8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, zorder=6))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.25, text, ha="center", va="bottom", fontsize=fs, color=color)


def s_len(n, base=224, full=6.0):
    """공간 크기 n을 그림 길이로 바꾼다(제곱근 비례)."""
    return full * np.sqrt(n / base)


def c_len(c):
    """채널 수 c를 상자 두께로 바꾼다(제곱근 비례)."""
    return 0.11 * np.sqrt(c)


# --------------------------------------------------------------------------- 트랙 A
RESNET = [  # (이름, H=W, C, 설명, LAYERS 안의 위치)
    ("Input", 224, 3, "224×224×3\nImageNet 정규화", None),
    ("conv1", 112, 64, "112×112×64\n7×7 Conv, stride 2\n+ BN + ReLU", 0),
    ("maxpool", 56, 64, "56×56×64\n3×3 MaxPool\nstride 2", 3),
    ("layer1", 56, 64, "56×56×64\nBasicBlock ×2\n(3×3 Conv ×4)", 4),
    ("layer2", 28, 128, "28×28×128\nBasicBlock ×2\n(첫 Conv stride 2)", 5),
    ("layer3", 14, 256, "14×14×256\nBasicBlock ×2\n(첫 Conv stride 2)", 6),
    ("layer4", 7, 512, "7×7×512\nBasicBlock ×2\n(첫 Conv stride 2)", 7),
]
KERNELS = {"conv1": 7, "maxpool": 3, "layer1": 3, "layer2": 3, "layer3": 3, "layer4": 3}
# 그림에 쓰는 층 이름: torchvision 모듈 이름을 그대로 쓰고, ResNet 논문(He et al. 2016) Table 1의 단계 이름을 괄호로 붙인다
DISPLAY = {"Input": "Input", "conv1": "conv1\n(Conv + BN + ReLU)", "maxpool": "MaxPool\n(논문: conv2_x 첫 줄)",
           "layer1": "layer1\n(conv2_x)", "layer2": "layer2\n(conv3_x)", "layer3": "layer3\n(conv4_x)",
           "layer4": "layer4\n(conv5_x)"}


def trainable(strategy, layer_index):
    """STRATEGIES의 cut보다 뒤(같거나 큼)에 있는 층이 학습된다. Scratch는 사전 학습이 없어 전부 학습."""
    if layer_index is None:
        return None
    return layer_index >= STRATEGIES[strategy]["cut"]


def draw_resnet(strategy="FT-layer4"):
    fig = plt.figure(figsize=(18, 10.5))
    ax = fig.add_axes([0.01, 0.30, 0.98, 0.66])
    ax.set_xlim(-1, 46)
    ax.set_ylim(-4.2, 10.2)
    ax.axis("off")

    boxes, x = [], 0.0
    for name, hw, c, desc, li in RESNET:
        h = s_len(hw)
        t = c_len(c)
        color = INPUT if li is None else (TRAINED if trainable(strategy, li) else FROZEN)
        y = 2.0 - h / 2
        b = box(ax, x, y, t, h, h * 0.9, color)
        b.update(name=name, desc=desc)
        boxes.append(b)
        ax.text(x + t / 2 + h * 0.45 * DX, y - 0.35, desc, ha="center", va="top", fontsize=8.5)
        ax.text(x + t / 2 + h * 0.45 * DX, y + h + h * 0.9 * DY + 0.25, DISPLAY[name], ha="center", va="bottom",
                fontsize=10, fontweight="normal")
        x += t + h * 0.9 * DX + 2.2

    # 합성곱 커널과 투영선 (입력 상자 안의 커널 → 다음 상자의 한 점)
    for src, dst in zip(boxes[:-1], boxes[1:]):
        k = KERNELS[dst["name"]]
        kh = max(s_len(k), 0.35)
        p = kernel(ax, src, kh, kh * 0.9)
        tx, ty = project(ax, p, dst)
        # 커널 크기는 상자 모서리와 겹치지 않게 상자 사이 빈칸의 투영선 위에 쓴다
        gx = (src["x"] + src["t"] + src["d"] * DX + dst["x"]) / 2
        gy = p[1] + (ty - p[1]) * (gx - p[0]) / (tx - p[0])
        ax.text(gx, gy + 0.3, f"{k}×{k}", fontsize=8, color="#5B6B8C", ha="center", va="bottom", zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.6))

    # 평균 풀링 → fc (길고 얇은 상자)
    last = boxes[-1]
    x0 = last["x"] + last["t"] + last["d"] * DX + 0.6
    arrow(ax, x0, 2.0, x0 + 1.4, 2.0)
    box(ax, x0 + 1.6, -1.4, 0.35, 6.8, 0.35, "white")  # 평균 풀링은 파라미터가 없다
    ax.text(x0 + 1.8, -1.75, "512", ha="center", va="top", fontsize=9)
    ax.text(x0 + 1.8, 5.9, "AvgPool\n(전역 평균,\n파라미터 없음)", ha="center", va="bottom", fontsize=9)
    arrow(ax, x0 + 2.3, 2.0, x0 + 3.7, 2.0, text="512→6")
    box(ax, x0 + 3.9, 0.9, 0.35, 2.2, 0.35, TRAINED)
    ax.text(x0 + 4.1, 0.55, "6", ha="center", va="top", fontsize=9)
    ax.text(x0 + 4.1, 3.5, "Output\n(fc, 새로 만든\n분류기)", ha="center", va="bottom", fontsize=9)
    arrow(ax, x0 + 4.6, 2.0, x0 + 5.8, 2.0)
    ax.text(x0 + 5.9, 2.0, "softmax\n→ 6품종\n확률", ha="left", va="center", fontsize=9)

    ax.set_title(f"트랙 A: ImageNet 사전 학습 ResNet18 + 6품종 분류기 (오차 분석 모델 = {strategy}, K=40)\n"
                 "상자 = 각 층의 출력 텐서 (세로·깊이 = H×W, 가로 두께 = 채널 수, 길이는 제곱근 비례로 축소)",
                 fontsize=12)
    ax.add_patch(Rectangle((0, 8.9), 0.6, 0.45, fc=FROZEN, ec=EDGE))
    ax.text(0.8, 9.12, "얼린 층 (ImageNet 가중치 그대로, BatchNorm도 평가 모드)", va="center", fontsize=9)
    ax.add_patch(Rectangle((17, 8.9), 0.6, 0.45, fc=TRAINED, ec=EDGE))
    ax.text(17.8, 9.12, "학습하는 층", va="center", fontsize=9)
    ax.plot([25, 26.2], [9.12, 9.12], ls="--", color="#5B6B8C", lw=0.8)
    ax.text(26.4, 9.12, "합성곱 커널(작은 상자)이 다음 층의 한 점을 만든다", va="center", fontsize=9)

    # 아래: 전략별 학습 범위 표
    tab = fig.add_axes([0.06, 0.03, 0.88, 0.24])
    tab.axis("off")
    cols = ["conv1 (Conv+BN)", "MaxPool", "layer1", "layer2", "layer3", "layer4", "Output (fc 512→6)"]
    col_idx = [0, 3, 4, 5, 6, 7, 10]
    names = ["LP", "FT-layer4", "FT-full", "Scratch"]
    n_params = {"LP": "3,078", "FT-layer4": "8,396,806", "FT-full": "11,179,590", "Scratch": "11,179,590"}
    for j, c in enumerate(cols):
        tab.text(j + 1.5, len(names) + 0.35, c, ha="center", va="center", fontsize=9)
    tab.text(len(cols) + 1.6, len(names) + 0.35, "학습 파라미터", ha="center", va="center", fontsize=9)
    for i, st in enumerate(names):
        row = len(names) - 1 - i
        tab.text(0.9, row + 0.5, st + (" (사전 학습 없음)" if st == "Scratch" else ""), ha="right", va="center", fontsize=9)
        for j, li in enumerate(col_idx):
            on = li >= STRATEGIES[st]["cut"]
            if j == 1:  # maxpool은 파라미터가 없다
                fc_, label = "white", "없음"
            else:
                fc_, label = (TRAINED, "학습") if on else (FROZEN, "얼림")
            tab.add_patch(Rectangle((j + 1, row + 0.08), 0.96, 0.84, fc=fc_, ec=EDGE, lw=0.6))
            tab.text(j + 1.48, row + 0.5, label, ha="center", va="center", fontsize=8.5)
        tab.text(len(cols) + 1.6, row + 0.5, n_params[st], ha="center", va="center", fontsize=9)
    tab.set_xlim(-1.6, len(cols) + 2.4)
    tab.set_ylim(0, len(names) + 0.7)
    tab.text(-1.5, len(names) + 0.35, "전략별 학습 범위", fontsize=10, va="center")
    fig.text(0.5, 0.005, "오차 분석 후 처방(고해상도)은 입력만 320×320으로 바꾼 같은 구조다(layer4 출력 10×10×512). "
             "층 구성은 torchvision resnet18, 학습 범위는 src/track_a/transfer_learning.py의 STRATEGIES(cut) 그대로다.",
             ha="center", fontsize=9, color="#444444")
    save_figure(fig, "arch_track_a_resnet18")


# --------------------------------------------------------------------------- 트랙 B
def lstm_cell(ax, x, y, w=1.3, h=1.3, color=TRAINED, label="LSTM"):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec=EDGE, lw=1, zorder=3))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5, zorder=4)


def draw_track_b():
    cfg = EXPERIMENTS["v2 LSTM-수익률"]
    W, F, H = cfg["window"], len(FEATURES), cfg["hidden"]
    fig = plt.figure(figsize=(17, 10))
    ax = fig.add_axes([0.01, 0.36, 0.98, 0.58])
    ax.set_xlim(-1, 35)
    ax.set_ylim(-3.6, 8.6)
    ax.axis("off")

    # (1) 입력 텐서: 창 W일 × 특성 F개
    b_in = box(ax, 0, 0.2, 0.9, s_len(W, 30, 5.0), 1.6, INPUT)
    ax.text(0.9, -0.3, f"입력 창\n{W}일 × {F}특성\n(Train 표준화)", ha="center", va="top", fontsize=9)
    ax.text(1.1, 6.4, "Input", ha="center", fontsize=10)
    feat_txt = "\n".join(FEATURES)
    ax.text(-0.9, 2.7, feat_txt, ha="right", va="center", fontsize=7.5, color="#555555")

    # (2) 시간 방향으로 펼친 LSTM 셀
    xs = [4.0, 6.6, 9.2, 13.4, 16.0]
    labels = ["t-30", "t-29", "t-28", "t-2", "t-1"]
    for k, (xc, lb) in enumerate(zip(xs, labels)):
        lstm_cell(ax, xc, 2.2, label="LSTM")
        ax.add_patch(Rectangle((xc + 0.35, -0.2), 0.6, 1.1, fc=INPUT, ec=EDGE, lw=0.8))
        ax.text(xc + 0.65, 0.35, f"x\n({F})", ha="center", va="center", fontsize=7)
        ax.text(xc + 0.65, -0.45, lb, ha="center", va="top", fontsize=8)
        arrow(ax, xc + 0.65, 0.9, xc + 0.65, 2.2)
        if k < len(xs) - 1 and k != 2:
            arrow(ax, xc + 1.3, 3.05, xs[k + 1], 3.05, text="h, c" if k == 0 else None)
            arrow(ax, xc + 1.3, 2.55, xs[k + 1], 2.55)
    ax.text(11.6, 2.85, "· · ·", ha="center", va="center", fontsize=16)
    arrow(ax, 10.5, 3.05, 11.1, 3.05)
    arrow(ax, 12.2, 3.05, 13.4, 3.05)
    ax.text(10.0, 5.2, f"같은 LSTM 셀 하나(hidden {H}, 1층)를 {W}번 재사용한다 (시간 방향으로 펼친 모습)\n"
            "c = 기억 칸, h = 은닉 상태(출력)", ha="center", va="bottom", fontsize=9.5)
    ax.annotate("", xy=(4.0, 4.6), xytext=(17.3, 4.6), arrowprops=dict(arrowstyle="<->", color=GRAY))
    arrow(ax, 1.9 + 0.2, 2.8, 4.0, 2.8, color=GRAY)

    # (3) 마지막 은닉 상태 → Dropout → FC → 출력
    box(ax, 18.6, 1.0, 0.35, 4.0, 0.35, TRAINED)
    ax.text(18.9, 0.65, f"h(t-1)\n{H}", ha="center", va="top", fontsize=9)
    arrow(ax, 17.3, 2.85, 18.5, 2.85)
    arrow(ax, 19.2, 2.85, 20.9, 2.85, text=f"Dropout {cfg['dropout']}")
    box(ax, 21.0, 2.3, 0.35, 1.1, 0.35, TRAINED)
    ax.text(21.2, 1.95, f"Output\n(FC {H}→1)", ha="center", va="top", fontsize=9)
    arrow(ax, 21.6, 2.85, 23.0, 2.85)
    ax.text(23.1, 2.85, r"$\hat{r}(t)$" + "\n내일 로그 수익률\n(표준화 단위)", ha="left", va="center", fontsize=9)
    arrow(ax, 27.2, 2.85, 28.4, 2.85, text="역변환")
    ax.text(28.5, 2.85, "가격(t) =\n종가(t-1) × " + r"$e^{\hat{r}}$", ha="left", va="center", fontsize=9.5)

    # LSTM 셀 안쪽
    gx, gy = 22.5, 5.6
    ax.add_patch(Rectangle((gx, gy), 11.5, 2.8, fc="#FFF6EC", ec=EDGE, lw=0.8))
    ax.text(gx + 0.2, gy + 2.6, "LSTM 셀 안 (게이트 3개)", va="top", fontsize=9.5)
    ax.text(gx + 0.2, gy + 2.0,
            "f = σ(W_f x + U_f h + b_f)   망각 문: 어제 기억을 얼마나 남길지\n"
            "i = σ(W_i x + U_i h + b_i)    입력 문: 오늘 정보를 얼마나 쓸지\n"
            "o = σ(W_o x + U_o h + b_o)   출력 문: 기억을 얼마나 내보낼지\n"
            "c(t) = f⊙c(t-1) + i⊙g,  h(t) = o⊙tanh(c(t))",
            va="top", fontsize=8.5, linespacing=1.5)

    ax.set_title(f"트랙 B: v2 LSTM-수익률 (창 {W}일 × 특성 {F}개 → LSTM {H} → FC → 내일 수익률)", fontsize=12)

    # 아래: 실험별 설정표 (EXPERIMENTS에서 그대로 읽음)
    tab = fig.add_axes([0.04, 0.02, 0.92, 0.30])
    tab.axis("off")
    head = ["실험", "입력", "셀", "hidden", "층", "Dropout", "L2", "출력", "학습 파라미터"]
    rows = []
    from track_b.ts_models import RNNRegressor
    for name, c in EXPERIMENTS.items():
        n_feat = 1 if c["kind"] == "level" else F
        m = RNNRegressor(n_feat, c["hidden"], c["layers"], c["dropout"], c["cell"])
        n_par = sum(p.numel() for p in m.parameters())
        rows.append([name, f"{c['window']}일 × {n_feat}" + (" (종가)" if c["kind"] == "level" else ""),
                     c["cell"], str(c["hidden"]), str(c["layers"]), str(c["dropout"]), f"{c['weight_decay']:g}",
                     "내일 종가(0~1)" if c["kind"] == "level" else "내일 수익률", f"{n_par:,}"])
    widths = [3.2, 2.2, 1.0, 1.0, 0.7, 1.1, 0.9, 2.0, 1.6]
    xs_ = np.concatenate([[0], np.cumsum(widths)])
    for r, row in enumerate([head] + rows):
        yy = len(rows) - r
        for j, cell in enumerate(row):
            fc_ = "#EDEDED" if r == 0 else ("#FFF6EC" if "v2 LSTM" in row[0] else "white")
            tab.add_patch(Rectangle((xs_[j], yy), widths[j], 1, fc=fc_, ec="#999999", lw=0.5))
            tab.text(xs_[j] + widths[j] / 2, yy + 0.5, cell, ha="center", va="center", fontsize=8.5)
    tab.set_xlim(-0.1, xs_[-1] + 0.1)
    tab.set_ylim(-0.1, len(rows) + 1.1)
    fig.text(0.5, 0.005, "설정은 src/track_b/timeseries_rnn.py의 EXPERIMENTS, 모델은 src/track_b/ts_models.py의 RNNRegressor에서 그대로 읽었다. "
             "위 그림은 강조 표시한 v2 LSTM-수익률이다(v2 GRU는 셀만 GRU).", ha="center", fontsize=9, color="#444444")
    save_figure(fig, "arch_track_b_lstm")


# --------------------------------------------------------------------------- 보너스 2
def draw_attention():
    cfg = EXPERIMENTS["v2 LSTM-수익률"]
    F, H = len(FEATURES), cfg["hidden"]
    fig, ax = plt.subplots(figsize=(17, 8.2))
    ax.set_xlim(-2.2, 34)
    ax.set_ylim(-1.5, 11)
    ax.axis("off")
    xs = [1.0, 3.6, 6.2, 10.4, 13.0]
    labels = ["1", "2", "3", "T-1", "T"]
    for k, (xc, lb) in enumerate(zip(xs, labels)):
        ax.add_patch(Rectangle((xc + 0.05, -0.6), 1.2, 1.0, fc=INPUT, ec=EDGE, lw=0.8))
        ax.text(xc + 0.65, -0.1, rf"$x_{{{lb}}}$", ha="center", va="center", fontsize=10)
        arrow(ax, xc + 0.65, 0.4, xc + 0.65, 1.4)
        lstm_cell(ax, xc, 1.4)
        if k < len(xs) - 1 and k != 2:
            arrow(ax, xc + 1.3, 2.05, xs[k + 1], 2.05)
        # 은닉 상태 h_i
        box(ax, xc + 0.5, 3.3, 0.3, 1.4, 0.3, TRAINED)
        ax.text(xc + 0.25, 4.0, f"h{lb}", ha="right", va="center", fontsize=8)
        arrow(ax, xc + 0.65, 2.7, xc + 0.65, 3.3)
        # 점수 e_i
        ax.add_patch(plt.Circle((xc + 0.65, 5.8), 0.38, fc=TRAINED, ec=EDGE, zorder=3))
        ax.text(xc + 0.65, 5.8, f"e{lb}", ha="center", va="center", fontsize=8, zorder=4)
        arrow(ax, xc + 0.65, 4.85, xc + 0.65, 5.4)
    ax.text(8.6, 2.05, "· · ·", ha="center", va="center", fontsize=16)
    for yy, lb in ((-0.1, "Input"), (2.05, "LSTM"), (5.8, "Attention\n(score)"), (8.0, "Softmax")):
        ax.text(0.3, yy, lb, ha="right", va="center", fontsize=9.5)
    ax.text(8.6, 5.8, "· · ·", ha="center", va="center", fontsize=16)
    ax.text(15.2, 5.8, r"$e_i = v^T \tanh(W h_i)$" + f"\nW: {H}×{H}, v: {H}→1", ha="left", va="center", fontsize=9)

    # softmax 가중치 막대
    wts = np.array([0.05, 0.08, 0.06, 0.30, 0.51])
    ax.add_patch(Rectangle((0.6, 6.9), 13.6, 2.2, fc="#FFF6EC", ec=EDGE, lw=0.8))
    for xc, wv in zip(xs, wts):
        ax.add_patch(Rectangle((xc + 0.35, 7.1), 0.6, 1.7 * wv / wts.max(), fc=RED, ec=EDGE, lw=0.6))
    ax.text(14.4, 8.0, "softmax → 가중치 " + r"$a_i$" + " (합 = 1)\n(막대 높이는 설명용 예시)", ha="left", va="center", fontsize=9)
    for xc in xs:
        arrow(ax, xc + 0.65, 6.2, xc + 0.65, 6.9, color=GRAY, lw=0.8)

    # context, 결합, FC
    box(ax, 21.0, 7.0, 0.35, 2.0, 0.35, TRAINED)
    ax.text(21.2, 9.4, "context\n" + r"$= \sum_i a_i h_i$" + f"\n({H})", ha="center", va="bottom", fontsize=9)
    arrow(ax, 14.3 + 4.4, 8.0, 20.9, 8.0)
    box(ax, 21.0, 2.8, 0.35, 2.0, 0.35, TRAINED)
    ax.text(21.2, 2.45, f"h_T ({H})\n마지막 은닉 상태", ha="center", va="top", fontsize=9)
    arrow(ax, 14.0, 3.8, 20.9, 3.8, color=GRAY)
    arrow(ax, 21.7, 8.0, 23.6, 6.2)
    arrow(ax, 21.7, 3.8, 23.6, 5.4)
    box(ax, 23.7, 4.6, 0.35, 2.4, 0.35, TRAINED)
    ax.text(23.9, 7.4, f"Concat\n[context; h_T]\n({2 * H})", ha="center", va="bottom", fontsize=9)
    arrow(ax, 24.3, 5.8, 26.1, 5.8, text=f"Dropout {cfg['dropout']}")
    box(ax, 26.2, 5.3, 0.35, 1.0, 0.35, TRAINED)
    ax.text(26.4, 4.95, f"Output\n(FC {2 * H}→1)", ha="center", va="top", fontsize=9)
    arrow(ax, 26.8, 5.8, 28.2, 5.8)
    ax.text(28.3, 5.8, r"$\hat{y}$" + "\n(AAPL: 내일 수익률,\nAdding Problem: 합)", ha="left", va="center", fontsize=9)

    ax.text(17.0, -0.9,
            f"AAPL 실험: 입력 특성 {F}개, LSTM hidden {H}, 창 T = 20 / 60 / 120일, Dropout {cfg['dropout']}, L2 {cfg['weight_decay']:g}\n"
            f"Adding Problem: 입력 특성 2개(값, 표시), LSTM hidden {H}, 길이 T = 20 / 60 / 120, Dropout 0\n"
            "Attention 없는 LSTM은 context 없이 h_T만 FC(32→1)에 넣는다",
            ha="center", va="top", fontsize=9, color="#444444")
    ax.set_title("보너스 2: LSTM + Additive Attention (모든 시점의 은닉 상태에 점수를 매겨 가중 평균)", fontsize=12)
    save_figure(fig, "arch_bonus_lstm_attention")


def main():
    setup_style()
    plt.rcParams["axes.grid"] = False
    assert LAYERS[STRATEGIES["FT-layer4"]["cut"]] == "layer4" and LAYERS[STRATEGIES["LP"]["cut"]] == "fc"
    draw_resnet()
    draw_track_b()
    draw_attention()


if __name__ == "__main__":
    main()
