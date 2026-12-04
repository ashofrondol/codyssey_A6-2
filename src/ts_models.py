"""트랙 B 모델과 학습 루프: RNN/LSTM/GRU 회귀 모델, (보너스 2) Attention, 조기 종료 학습.

모델 구조
    입력 창 (batch, window, n_feat)
      → RNN 계열 층 (hidden 크기, layers 층)
      → [Attention 없음] 마지막 시점의 은닉 상태 h_T
        [Attention 있음] 모든 시점 h_1..h_T에 점수를 매겨 가중 평균한 context와 h_T를 이어 붙임
      → Linear → 다음 날 값 하나
"""

import copy

import numpy as np
import torch
from torch import nn


class AdditiveAttention(nn.Module):
    """점수 e_i = vᵀ tanh(W h_i), 가중치 a = softmax(e), context = Σ a_i h_i.

    "창 안의 어느 날이 내일 예측에 중요한가"를 모델이 스스로 고르게 한다.
    """

    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, h):  # h: (B, T, H)
        scores = self.v(torch.tanh(self.proj(h))).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=1)
        context = (weights.unsqueeze(-1) * h).sum(dim=1)  # (B, H)
        return context, weights


class RNNRegressor(nn.Module):
    def __init__(self, n_feat, hidden=32, layers=1, dropout=0.0, cell="LSTM", attention=False):
        super().__init__()
        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.rnn = rnn_cls(
            n_feat, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.attention = AdditiveAttention(hidden) if attention else None
        self.head = nn.Linear(hidden * (2 if attention else 1), 1)
        self.last_weights = None

    def forward(self, x):
        h, _ = self.rnn(x)  # (B, T, H)
        last = h[:, -1]
        if self.attention is not None:
            context, self.last_weights = self.attention(h)
            last = torch.cat([context, last], dim=1)
        return self.head(self.drop(last)).squeeze(-1)


def _loss_on(model, X, Y, loss_fn, batch=512):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            total += loss_fn(model(X[i : i + batch]), Y[i : i + batch]).item() * len(X[i : i + batch])
    return total / len(X)


def predict(model, X, batch=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i : i + batch]) for i in range(0, len(X), batch)]).numpy()


def train_model(
    model, data, lr=1e-3, weight_decay=0.0, epochs=150, batch=64, patience=20, seed=42, verbose=True
):
    """미니배치 Adam으로 MSE를 줄인다. 매 epoch 끝에 Train, Validation Loss를 기록한다.

    Train Loss도 Dropout을 끈 평가 모드로 다시 계산한다. 그래야 Validation Loss와 같은 조건에서
    비교할 수 있고, 두 곡선의 격차(Gap)를 편향/분산 진단에 쓸 수 있다.

    patience: Validation Loss가 이 epoch 수 동안 나아지지 않으면 멈춘다(조기 종료).
              None이면 끝까지 학습한다(과적합을 일부러 보여 줄 때).
    학습이 끝나면 Validation Loss가 가장 낮았던 epoch의 가중치로 되돌린다.

    Args:
        data: {"Train": (X, Y), "Validation": (X, Y)} torch 텐서.
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    Xtr, Ytr = data["Train"]
    Xva, Yva = data["Validation"]
    hist = {"train": [], "val": []}
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)  # Train 창 안에서만 섞는다(창 내부 순서는 그대로)
        for i in range(0, len(Xtr), batch):
            b = perm[i : i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[b]), Ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tr, va = _loss_on(model, Xtr, Ytr, loss_fn), _loss_on(model, Xva, Yva, loss_fn)
        hist["train"].append(tr)
        hist["val"].append(va)
        if va < best - 1e-7:
            best, best_state, best_epoch, wait = va, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
        if verbose and (epoch == 1 or epoch % 25 == 0):
            print(f"    epoch {epoch:3d}  Train {tr:.4f}  Validation {va:.4f}")
        if patience is not None and wait >= patience:
            break
    model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    hist["stopped_epoch"] = epoch
    return hist
