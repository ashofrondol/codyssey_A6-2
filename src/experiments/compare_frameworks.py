"""직접 만든 부분과 실제 라이브러리를 같은 입력으로 비교한다(docs/08_frameworks_activations.md).

비교 항목
1. 직접 만든 Additive Attention vs PyTorch nn.MultiheadAttention (출력 모양, 파라미터 수, 속도)
2. 라이브러리 nn.LSTM vs 같은 가중치로 파이썬 반복문을 돌린 LSTM (값이 같은지, 속도, 게이트 4개를 한 행렬곱으로 묶는 방식)
3. 직접 만든 베이스라인 SMA/EMA vs pandas rolling/ewm (값이 같은지)
4. statsmodels의 SimpleExpSmoothing(α 자동 추정), ARIMA(1,1,1)을 같은 Train으로 맞추고 같은 Test 348일에서 평가
5. 직접 만든 평가용 전처리 vs torchvision이 사전 학습 가중치와 함께 주는 전처리(ResNet18_Weights.transforms())

statsmodels는 이 프로젝트의 의존성이 아니다. 비교할 때만 임시로 설치해 실행한다.
실행: uv run --with statsmodels python src/experiments/compare_frameworks.py
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import Tee, save_json, set_seed
from track_b.ts_data import FIRST_TARGET, chronological_split, load_prices, metrics, target_rows
from track_b.ts_models import AdditiveAttention
from track_b.baselines import ema, naive, sma


def timeit(fn, repeat=30):
    fn()  # 첫 호출(준비 시간)은 빼고 잰다
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)  # ms


def compare_attention(out):
    print("== 1. Additive Attention(직접 구현) vs nn.MultiheadAttention ==")
    set_seed(0)
    B, T, H = 64, 60, 32
    h = torch.randn(B, T, H)
    ours = AdditiveAttention(H).eval()
    mha = nn.MultiheadAttention(H, num_heads=1, batch_first=True).eval()
    q = h[:, -1:, :]  # 마지막 시점을 질의(query)로 삼으면 "창 전체에서 무엇을 볼까"라는 같은 질문이 된다
    with torch.no_grad():
        c1, w1 = ours(h)
        c2, w2 = mha(q, h, h, need_weights=True)
        t_ours = timeit(lambda: ours(h))
        t_mha = timeit(lambda: mha(q, h, h, need_weights=True))
    p_ours = sum(p.numel() for p in ours.parameters())
    p_mha = sum(p.numel() for p in mha.parameters())
    print(f"  입력 h: {tuple(h.shape)} (배치, 시점, hidden)")
    print(f"  직접 구현    context {tuple(c1.shape)}, 가중치 {tuple(w1.shape)}, 가중치 합 {w1.sum(1).mean():.4f}, 파라미터 {p_ours:,}, {t_ours:.3f} ms")
    print(f"  MultiheadAttention context {tuple(c2.shape)}, 가중치 {tuple(w2.shape)}, 가중치 합 {w2.sum(-1).mean():.4f}, 파라미터 {p_mha:,}, {t_mha:.3f} ms")
    out["attention"] = dict(input=list(h.shape), ours_context=list(c1.shape), ours_weights=list(w1.shape), ours_params=p_ours,
                            ours_ms=t_ours, mha_context=list(c2.shape), mha_weights=list(w2.shape), mha_params=p_mha, mha_ms=t_mha)


class LoopLSTM(nn.Module):
    """nn.LSTM과 같은 가중치를 쓰되, 시점마다 파이썬에서 식을 하나씩 계산하는 LSTM(비교용)."""

    def __init__(self, ref: nn.LSTM):
        super().__init__()
        self.ref = ref

    def forward(self, x):
        W_ih, W_hh = self.ref.weight_ih_l0, self.ref.weight_hh_l0  # (4H, 입력), (4H, H): 게이트 4개가 세로로 쌓여 있다
        b = self.ref.bias_ih_l0 + self.ref.bias_hh_l0
        B, T, _ = x.shape
        H = W_hh.shape[1]
        h = x.new_zeros(B, H)
        c = x.new_zeros(B, H)
        outs = []
        for t in range(T):
            z = x[:, t] @ W_ih.T + h @ W_hh.T + b      # 행렬곱 한 번에 게이트 4개를 한꺼번에 계산
            i, f, g, o = z.chunk(4, dim=1)              # PyTorch의 게이트 순서: 입력, 망각, 후보, 출력
            i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            c = f * c + i * g
            h = o * c.tanh()
            outs.append(h)
        return torch.stack(outs, 1)


def compare_lstm(out):
    print("\n== 2. nn.LSTM(라이브러리) vs 같은 가중치의 반복문 LSTM ==")
    set_seed(0)
    B, T, F, H = 64, 30, 5, 32
    x = torch.randn(B, T, F)
    lstm = nn.LSTM(F, H, batch_first=True).eval()
    loop = LoopLSTM(lstm).eval()
    with torch.no_grad():
        y1, _ = lstm(x)
        y2 = loop(x)
        diff = float((y1 - y2).abs().max())
        t_lib = timeit(lambda: lstm(x))
        t_loop = timeit(lambda: loop(x))
    print(f"  weight_ih_l0 {tuple(lstm.weight_ih_l0.shape)}, weight_hh_l0 {tuple(lstm.weight_hh_l0.shape)} (4H = {4 * H}: 게이트 4개를 한 행렬에)")
    print(f"  두 출력의 최대 차이 {diff:.2e} (같은 계산)")
    print(f"  nn.LSTM {t_lib:.3f} ms, 반복문 {t_loop:.3f} ms (배치 {B}, 창 {T}일, 특성 {F}, hidden {H}, CPU)")
    out["lstm"] = dict(max_abs_diff=diff, lib_ms=t_lib, loop_ms=t_loop, weight_ih=list(lstm.weight_ih_l0.shape),
                       weight_hh=list(lstm.weight_hh_l0.shape))


def compare_baselines(out):
    print("\n== 3. 직접 만든 SMA/EMA vs pandas ==")
    df = load_prices()
    y = df["Close"].to_numpy(float)
    s = pd.Series(y)
    res = {}
    for n in (5, 10, 20):
        ours = sma(y, n)
        lib = s.rolling(n).mean().shift(1).to_numpy()  # 어제까지 n일 평균 → 오늘 예측
        d = float(np.nanmax(np.abs(ours - lib)))
        res[f"SMA({n})"] = d
        print(f"  SMA({n:2d}) vs Series.rolling({n}).mean().shift(1): 최대 차이 {d:.2e}")
    for a in (0.1, 0.3, 0.5):
        ours = ema(y, a)
        lib = s.ewm(alpha=a, adjust=False).mean().shift(1).to_numpy()  # ŷ(t) = EMA(t-1)
        d = float(np.nanmax(np.abs(ours[1:] - lib[1:])))
        res[f"EMA({a})"] = d
        print(f"  EMA({a}) vs Series.ewm(alpha={a}, adjust=False).mean().shift(1): 최대 차이 {d:.2e}")
    lib_adj = s.ewm(alpha=0.1, adjust=True).mean().shift(1).to_numpy()
    d_adj = float(np.nanmax(np.abs(ema(y, 0.1)[1:] - lib_adj[1:])))
    first_day = float(np.abs(ema(y, 0.1)[2] - lib_adj[2]))
    print(f"  참고: pandas 기본값 adjust=True는 초기값 처리가 달라 EMA(0.1)과 최대 {d_adj:.2e} 차이(처음 며칠, 예: 둘째 예측에서 {first_day:.3f})")
    res["EMA(0.1)_adjust_true_maxdiff"] = d_adj
    out["baselines_vs_pandas"] = res


def compare_statsmodels(out):
    print("\n== 4. statsmodels: SimpleExpSmoothing(α 추정), ARIMA(1,1,1) ==")
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing
    except ImportError:
        print("  statsmodels가 없어 건너뜀 (uv run --with statsmodels로 실행)")
        return
    import statsmodels

    df = load_prices()
    y = df["Close"].to_numpy(float)
    split = chronological_split(len(y))
    rows = target_rows(split, FIRST_TARGET)
    tr_end = split.train_end
    res = {"statsmodels_version": statsmodels.__version__}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # SES: Train으로 α를 추정한 뒤, 같은 α로 전체 기간 하루 앞 예측(미래 값으로 다시 맞추지 않음)
        ses = SimpleExpSmoothing(y[:tr_end], initialization_method="known", initial_level=y[0]).fit()
        alpha = float(ses.params["smoothing_level"])
        pred_ses = ema(y, alpha)
        # ARIMA: Train으로 계수를 추정하고, 그 계수 그대로 전체 기간에 적용해 하루 앞 예측(append, refit=False)
        t0 = time.perf_counter()
        ar = ARIMA(y[:tr_end], order=(1, 1, 1)).fit()
        fit_s = time.perf_counter() - t0
        ar_full = ar.apply(y)
        pred_ar = ar_full.fittedvalues  # t시점 값 = t-1까지의 정보로 낸 하루 앞 예측
    m_ses = {part: metrics(y[r], pred_ses[r]) for part, r in rows.items()}
    m_ar = {part: metrics(y[r], pred_ar[r]) for part, r in rows.items()}
    m_naive = metrics(y[rows["Test"]], naive(y)[rows["Test"]])
    print(f"  SES가 Train으로 추정한 α = {alpha:.4f} (직접 만든 EMA는 명세 가이드대로 0.1, 0.3, 0.5만 시험)")
    print(f"  SES   Validation MAE {m_ses['Validation']['MAE']:.3f}  Test MAE {m_ses['Test']['MAE']:.3f}  RMSE {m_ses['Test']['RMSE']:.3f}  MAPE {m_ses['Test']['MAPE']:.3f}%")
    print(f"  ARIMA(1,1,1) 계수 {np.round(ar.params, 4).tolist()} (ar, ma, 분산), 맞추는 데 {fit_s:.2f}초")
    print(f"  ARIMA Validation MAE {m_ar['Validation']['MAE']:.3f}  Test MAE {m_ar['Test']['MAE']:.3f}  RMSE {m_ar['Test']['RMSE']:.3f}  MAPE {m_ar['Test']['MAPE']:.3f}%")
    print(f"  참고: Naive Test MAE {m_naive['MAE']:.3f}")
    res.update(ses_alpha=alpha, ses=m_ses, arima_params=[float(v) for v in ar.params], arima=m_ar, naive_test=m_naive)
    out["statsmodels"] = res


def compare_transforms(out):
    print("\n== 5. 직접 만든 평가용 전처리 vs ResNet18_Weights.IMAGENET1K_V1.transforms() ==")
    from PIL import Image
    from torchvision.models import ResNet18_Weights

    from track_a.pet_data import eval_transform

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (375, 500, 3), dtype=np.uint8))
    a = eval_transform()(img)
    b = ResNet18_Weights.IMAGENET1K_V1.transforms()(img)
    d = float((a - b).abs().max())
    print(f"  출력 모양 {tuple(a.shape)} vs {tuple(b.shape)}, 최대 차이 {d:.2e}")
    print(f"  torchvision 설정: {ResNet18_Weights.IMAGENET1K_V1.transforms()}".replace("\n", " "))
    out["transforms"] = dict(shape=list(a.shape), max_abs_diff=d)


def main():
    tee = Tee("compare_frameworks")
    torch.set_num_threads(4)
    print(f"torch {torch.__version__}, CPU 스레드 {torch.get_num_threads()}")
    out = {}
    compare_attention(out)
    compare_lstm(out)
    compare_baselines(out)
    compare_statsmodels(out)
    compare_transforms(out)
    save_json(out, "compare_frameworks")
    tee.close()


if __name__ == "__main__":
    main()
