"""이 과제 모델에 나오는 활성화 함수의 모양과 미분을 그린다(figures/activations.png).

미분은 손으로 쓴 식이 아니라 PyTorch autograd(backward)로 구한다.
- ReLU      : ResNet18의 모든 합성곱 블록 뒤 (트랙 A)
- Sigmoid   : LSTM의 입력·망각·출력 문, GRU의 리셋·갱신 문 (트랙 B)
- Tanh      : LSTM·GRU의 후보값과 LSTM 출력, 일반 RNN의 은닉 상태, Attention 점수 vᵀ tanh(W h) (트랙 B, 보너스 2)
- Softmax   : 6품종 확률(트랙 A 출력), Attention 가중치(보너스 2)
- 항등 함수 : 트랙 B 출력층(FC 32→1). 회귀라 활성화 없이 값을 그대로 낸다

실행: uv run python src/experiments/draw_activations.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, RED, Tee, save_figure, setup_style


def curve(fn, x):
    """fn(x)와 autograd로 구한 dfn/dx를 돌려준다."""
    t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    y = fn(t)
    y.sum().backward()
    return y.detach().numpy(), t.grad.numpy()


def softmax_first(z):
    """다른 두 점수가 0일 때, 첫 점수 z가 바뀌면 첫 클래스 확률 p₁이 어떻게 바뀌나."""
    zeros = torch.zeros_like(z)
    logits = torch.stack([z, zeros, zeros], dim=-1)
    return torch.softmax(logits, dim=-1)[..., 0]


def main():
    tee = Tee("draw_activations")
    setup_style()
    x = np.linspace(-6, 6, 1201)
    items = [
        ("ReLU", torch.relu, "트랙 A: ResNet18의 합성곱 블록 뒤"),
        ("Sigmoid", torch.sigmoid, "트랙 B: LSTM·GRU의 게이트 (0 = 닫힘, 1 = 열림)"),
        ("Tanh", torch.tanh, "트랙 B: LSTM·GRU의 후보값·출력,\n보너스 2: Attention 점수 tanh(W h)"),
        ("Softmax (3개 중 첫째, 나머지 점수 0)", softmax_first, "트랙 A: 6품종 확률, 보너스 2: Attention 가중치"),
        ("항등 (출력 그대로)", lambda t: t * 1.0, "트랙 B: 출력층 FC 32→1 (회귀)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    print("함수               미분 최댓값   x=0에서 값   x=0에서 미분")
    for ax, (name, fn, use) in zip(axes, items):
        y, dy = curve(fn, x)
        ax.plot(x, y, color=BLUE, lw=2, label="함수")
        ax.plot(x, dy, color=RED, lw=1.6, ls="--", label="미분 (autograd)")
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.axvline(0, color=GRAY, lw=0.6)
        i0 = np.argmin(np.abs(x))
        ax.set_title(f"{name}\n미분 최댓값 {dy.max():.3f}", fontsize=10)
        ax.text(0.02, 0.97, use, transform=ax.transAxes, va="top", fontsize=8.5, color="#444444",
                bbox=dict(fc="white", ec="none", alpha=0.8))
        ax.set_xlabel("x (입력)")
        ax.legend(fontsize=8, loc="lower right")
        print(f"{name:18s} {dy.max():10.4f} {y[i0]:12.4f} {dy[i0]:12.4f}")
    # 여섯째 칸: 미분을 여러 번 곱하면 (기울기가 층·시점을 지날 때)
    ax = axes[5]
    steps = np.arange(0, 31)
    for v, c, lb in ((0.25, RED, "Sigmoid 미분 최댓값 0.25"), (0.9, GRAY, "0.9 (예시)"), (1.0, BLUE, "Tanh·ReLU 최댓값 1")):
        ax.semilogy(steps, v ** steps, color=c, label=lb)
    from matplotlib import ticker
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("곱한 횟수 (층 수 또는 시점 수)")
    ax.set_ylabel("남은 기울기 비율 (로그 눈금)")
    ax.set_title("미분을 여러 번 곱하면: 기울기 소실", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("이 과제 모델에 나오는 활성화 함수 (실선: 함수, 점선: PyTorch autograd로 구한 미분)", fontsize=12)
    save_figure(fig, "activations")
    tee.close()


if __name__ == "__main__":
    main()
