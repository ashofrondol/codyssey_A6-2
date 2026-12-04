"""트랙 B 베이스라인: Naive, SMA(5/10/20), EMA(0.1/0.3/0.5), 선형 회귀(시간 인덱스, 지연값).

명세 규칙 "베이스라인은 딥러닝 학습 전에 먼저 구현하고 성능을 측정한다"를 지키려고
딥러닝 코드와 다른 파일로 나눴다. 이 파일을 실행하면 results/baselines.json이 생기고,
timeseries_rnn.py는 이 파일이 없으면 실행을 멈춘다. 그래서 순서가 코드로 강제된다.

모든 베이스라인은 "t일 종가를 t-1일까지의 실제 종가로 예측"한다. 학습이 필요한 선형 회귀는
Train 구간 예측 대상 날짜로만 계수를 맞춘다.

실행: uv run python src/baselines.py
"""

import numpy as np
from sklearn.linear_model import LinearRegression

from datetime import datetime

from common import RESULTS, Tee, save_json, set_seed
from ts_data import (
    FIRST_TARGET,
    END,
    START,
    TICKER,
    chronological_split,
    load_prices,
    metrics,
    target_rows,
)


def naive(y):
    """ŷ[t] = y[t-1]. 첫 날은 예측할 수 없어 NaN."""
    pred = np.full_like(y, np.nan)
    pred[1:] = y[:-1]
    return pred


def sma(y, n):
    """ŷ[t] = (y[t-1] + ... + y[t-n]) / n. 오늘(t) 값은 쓰지 않는다."""
    pred = np.full_like(y, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    for t in range(n, len(y)):
        pred[t] = (csum[t] - csum[t - n]) / n  # y[t-n] ~ y[t-1]의 합
    return pred


def ema(y, alpha):
    """ŷ[t] = α·y[t-1] + (1-α)·ŷ[t-1]. 첫 예측 ŷ[1]은 y[0]으로 시작한다.

    α가 클수록 어제 값에 더 크게 반응한다(α=1이면 Naive와 같다).
    """
    pred = np.full_like(y, np.nan)
    pred[1] = y[0]
    for t in range(2, len(y)):
        pred[t] = alpha * y[t - 1] + (1 - alpha) * pred[t - 1]
    return pred


def linear_time(y, train_rows):
    """ŷ[t] = a·t + b. Train 구간 날짜로만 a, b를 맞추고 뒤 구간으로 직선을 연장한다."""
    t_all = np.arange(len(y)).reshape(-1, 1)
    model = LinearRegression().fit(t_all[train_rows], y[train_rows])
    return model.predict(t_all), {"a": float(model.coef_[0]), "b": float(model.intercept_)}


def linear_lag(y, train_rows, n_lags=5):
    """ŷ[t] = w1·y[t-1] + ... + w5·y[t-5] + b. 지연값(lag feature) 선형 회귀."""
    lagged = np.full((len(y), n_lags), np.nan)
    for k in range(1, n_lags + 1):
        lagged[k:, k - 1] = y[:-k]  # k일 전 값. 미래 값(y[t+k])은 쓰지 않는다
    model = LinearRegression().fit(lagged[train_rows], y[train_rows])
    pred = np.full_like(y, np.nan)
    pred[n_lags:] = model.predict(lagged[n_lags:])
    return pred, {"weights": [float(w) for w in model.coef_], "b": float(model.intercept_)}


def all_baseline_predictions(y, train_rows):
    """모든 베이스라인의 전체 기간 예측을 {이름: 예측 배열}로 돌려준다."""
    preds, params = {"Naive": naive(y)}, {}
    for n in (5, 10, 20):
        preds[f"SMA({n})"] = sma(y, n)
    for a in (0.1, 0.3, 0.5):
        preds[f"EMA({a})"] = ema(y, a)
    preds["선형회귀(시간)"], params["선형회귀(시간)"] = linear_time(y, train_rows)
    preds["선형회귀(지연5)"], params["선형회귀(지연5)"] = linear_lag(y, train_rows)
    return preds, params


def main():
    set_seed()
    tee = Tee("baselines")
    df = load_prices()
    y = df["Close"].to_numpy(float)
    split = chronological_split(len(y))
    rows = target_rows(split, FIRST_TARGET)
    dates = df.index

    print(f"데이터: {TICKER} {START} ~ {END}, {len(y)}일 (약 {len(y) / 252:.1f}년)")
    for name, r in rows.items():
        print(f"  {name:10s}: {len(r):4d}일  {dates[r[0]].date()} ~ {dates[r[-1]].date()}")

    preds, params = all_baseline_predictions(y, rows["Train"])
    result = {"meta": {"ticker": TICKER, "start": START, "end": END, "n_days": len(y)}}
    result["meta"]["measured_at"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    result["split"] = {
        name: {"n": int(len(r)), "first": str(dates[r[0]].date()), "last": str(dates[r[-1]].date())}
        for name, r in rows.items()
    }
    result["models"] = {}
    print("\n모델별 성능 (Validation / Test)")
    print(f"{'모델':14s} {'Validation MAE':>14s} {'Test MAE':>9s} {'Test RMSE':>10s} {'Test MAPE%':>10s}")
    for name, p in preds.items():
        m = {part: metrics(y[r], p[r]) for part, r in rows.items()}
        result["models"][name] = m
        print(
            f"{name:14s} {m['Validation']['MAE']:14.3f} {m['Test']['MAE']:9.3f}"
            f" {m['Test']['RMSE']:10.3f} {m['Test']['MAPE']:10.3f}"
        )
    best = min(result["models"], key=lambda k: result["models"][k]["Validation"]["MAE"])
    result["best_by_validation"] = best
    result["params"] = params
    print(f"\nValidation MAE 기준 최고 베이스라인: {best}")
    print(f"선형회귀(지연5) 계수: {np.round(params['선형회귀(지연5)']['weights'], 3).tolist()}")
    save_json(result, "baselines")
    # 예측값 자체도 저장해 두고 그림에서 재사용한다
    np.savez(
        RESULTS / "baseline_predictions.npz",
        names=np.array(list(preds)),
        values=np.stack([preds[k] for k in preds]),
    )
    tee.close()


if __name__ == "__main__":
    main()
