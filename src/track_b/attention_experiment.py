"""보너스 2: LSTM에 Attention 층을 붙였을 때 긴 시퀀스에서 무엇이 달라지는지 확인한다.

실험 1 (합성 데이터, Adding Problem)
    길이 T의 수열에 [0,1] 무작위 값과 표시(0 또는 1)가 있다. 표시는 앞쪽 절반과 뒤쪽 절반에
    하나씩 찍히고, 정답은 표시된 두 값의 합이다. 앞쪽 표시는 최대 T 걸음 전에 있으므로
    "먼 과거의 한 지점을 기억하는 능력"을 직접 잴 수 있다(Hochreiter & Schmidhuber, 1997).
    아무것도 배우지 못한 모델(항상 평균 1.0 예측)의 MSE는 1/6 ≈ 0.167이다.
    T = 20, 60, 120에서 RNN, LSTM, LSTM+Attention을 비교한다.

실험 2 (실제 데이터, AAPL 수익률)
    timeseries_rnn.py의 v2 설정으로 창 길이 20, 60, 120에서 LSTM과 LSTM+Attention을 비교한다.

실행: uv run python src/track_b/attention_experiment.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, Tee, load_json, save_figure, save_json, set_seed, setup_style
from track_b.ts_data import load_prices
from track_b.ts_models import RNNRegressor, predict, train_model
from track_b.timeseries_rnn import EXPERIMENTS, run_experiment

LENGTHS = (20, 60, 120)
MODELS = {
    "RNN": dict(cell="RNN", attention=False),
    "LSTM": dict(cell="LSTM", attention=False),
    "LSTM+Attention": dict(cell="LSTM", attention=True),
}


def adding_problem(n, T, rng):
    x = np.zeros((n, T, 2), np.float32)
    x[:, :, 0] = rng.uniform(0, 1, (n, T))
    i = rng.integers(0, T // 2, n)
    j = rng.integers(T // 2, T, n)
    x[np.arange(n), i, 1] = 1
    x[np.arange(n), j, 1] = 1
    y = x[np.arange(n), i, 0] + x[np.arange(n), j, 0]
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), i, j


def synthetic(seed=42):
    rng = np.random.default_rng(seed)
    out, examples = {}, {}
    for T in LENGTHS:
        data = {part: adding_problem(n, T, rng) for part, n in (("Train", 3000), ("Validation", 600), ("Test", 600))}
        for name, cfg in MODELS.items():
            set_seed(seed)
            model = RNNRegressor(2, hidden=32, layers=1, dropout=0.0, **cfg)
            hist = train_model(model, {p: data[p][:2] for p in ("Train", "Validation")}, lr=3e-3,
                               epochs=40, batch=64, patience=10, seed=seed, verbose=False)
            Xte, Yte = data["Test"][:2]
            mse = float(np.mean((predict(model, Xte) - Yte.numpy()) ** 2))
            out[f"{name}|{T}"] = {"test_mse": mse, "best_epoch": hist["best_epoch"], "val_loss": hist["val"]}
            print(f"  T={T:3d} {name:15s} Test MSE {mse:.4f}  (best epoch {hist['best_epoch']})")
            if cfg["attention"] and T == 60:
                model.eval()
                with torch.no_grad():
                    model(Xte[:4])
                examples = {"weights": model.last_weights.numpy().tolist(),
                            "marks": [[int(a), int(b)] for a, b in zip(data["Test"][2][:4], data["Test"][3][:4])]}
    return out, examples


def real(df):
    out, avg_w = {}, {}
    base = EXPERIMENTS["v2 LSTM-수익률"]
    for T in LENGTHS:
        for att in (False, True):
            name = "LSTM+Attention" if att else "LSTM"
            cfg = dict(base, window=T, attention=att)
            maes, vals = [], []
            for s in (42, 43, 44):
                res, model, ds = run_experiment(df, name, cfg, s)
                maes.append(res["metrics"]["Test"]["MAE"])
                vals.append(res["metrics"]["Validation"]["MAE"])
                if att and s == 42:
                    model.eval()
                    with torch.no_grad():
                        model(ds["Test"][0])
                    avg_w[T] = model.last_weights.mean(0).numpy().tolist()
            out[f"{name}|{T}"] = {"test_mae": float(np.mean(maes)), "test_mae_std": float(np.std(maes)),
                                  "val_mae": float(np.mean(vals))}
            print(f"  window {T:3d} {name:15s} Validation MAE {np.mean(vals):.3f}  Test MAE {np.mean(maes):.3f} ± {np.std(maes):.3f}")
    return out, avg_w


def main():
    tee = Tee("attention_experiment")
    setup_style()
    torch.set_num_threads(4)
    print("실험 1: Adding Problem (평균만 맞히는 모델의 MSE = 0.167)")
    syn, examples = synthetic()
    print("\n실험 2: AAPL 수익률 (v2 설정, 시드 3개 평균)")
    df = load_prices()
    rea, avg_w = real(df)
    naive = load_json("baselines")["models"]["Naive"]["Test"]["MAE"]
    print(f"  참고: Naive Test MAE {naive:.3f}")
    save_json({"synthetic": syn, "real": rea, "naive_test_mae": naive, "attention_examples": examples,
               "real_avg_attention": {str(k): v for k, v in avg_w.items()}}, "attention_experiment")
    plot(syn, rea, examples, avg_w, naive)
    tee.close()


def plot(syn, rea, examples, avg_w, naive):
    import matplotlib.pyplot as plt

    colors = {"RNN": GRAY, "LSTM": BLUE, "LSTM+Attention": RED}
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    ax = axes[0, 0]
    w = 0.26
    x = np.arange(len(LENGTHS))
    for i, name in enumerate(MODELS):
        vals = [syn[f"{name}|{T}"]["test_mse"] for T in LENGTHS]
        ax.bar(x + (i - 1) * w, vals, w, color=colors[name], label=name)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(1 / 6, color=GREEN, ls="--", lw=1, label="아무것도 못 배움 (0.167)")
    ax.set_xticks(x, [f"T={T}" for T in LENGTHS])
    ax.set_ylabel("Test MSE (낮을수록 좋음)")
    ax.set_title("(가) Adding Problem: 수열이 길수록 RNN이 무너지고 Attention이 버틴다")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    wts = np.array(examples["weights"])
    for k in range(2):
        ax.plot(wts[k], color=[PURPLE, ORANGE][k], label=f"예시 {k + 1}의 Attention 가중치")
        for m in examples["marks"][k]:
            ax.axvline(m, color=[PURPLE, ORANGE][k], ls=":", lw=1.2)
    ax.set_xlabel("수열 위치 (T=60)")
    ax.set_ylabel("가중치")
    ax.set_title("(나) Attention이 표시된 두 위치(점선)에 집중한다")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    w = 0.35
    for i, name in enumerate(("LSTM", "LSTM+Attention")):
        vals = [rea[f"{name}|{T}"]["test_mae"] for T in LENGTHS]
        sds = [rea[f"{name}|{T}"]["test_mae_std"] for T in LENGTHS]
        ax.bar(x + (i - 0.5) * w, vals, w, yerr=sds, capsize=3, color=colors[name], label=name)
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(naive, color=GREEN, ls="--", lw=1, label=f"Naive {naive:.3f}")
    lo = min(min(r["test_mae"] for r in rea.values()), naive)
    ax.set_ylim(lo * 0.97, max(r["test_mae"] for r in rea.values()) * 1.02)
    ax.set_xticks(x, [f"창 {T}일" for T in LENGTHS])
    ax.set_ylabel("Test MAE ($)")
    ax.set_title("(다) AAPL 수익률: 창을 늘려도, Attention을 붙여도 Naive와 비슷하다")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for T, c in zip(LENGTHS, (BLUE, ORANGE, RED)):
        wv = np.array(avg_w[T])
        ax.plot(np.arange(-T, 0), wv, color=c, label=f"창 {T}일")
        ax.axhline(1 / T, color=c, ls=":", lw=0.8)
    ax.set_xlabel("며칠 전 (-1 = 어제)")
    ax.set_ylabel("평균 Attention 가중치")
    ax.set_title("(라) AAPL: Test 평균 가중치 (점선: 모든 날 균등 = 1/창 길이)")
    ax.legend(fontsize=8)
    fig.suptitle("보너스 2: Attention 메커니즘의 효과", fontsize=12)
    save_figure(fig, "bonus_attention")


if __name__ == "__main__":
    main()
