"""트랙 B 누수(Data Leakage) 방지 체크포인트 4개를 코드로 검사하고, 누수가 있으면 결과가
얼마나 부풀려지는지 일부러 보여 준다.

검사 결과는 logs/leakage_check.log에 PASS/FAIL로 남는다. reports/leakage.md의 근거다.
실행: uv run python src/track_b/leakage_check.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import Tee
from track_b.ts_data import FIRST_TARGET, chronological_split, load_prices, make_features, metrics, target_rows
from track_b.timeseries_rnn import FEATURES, build_dataset


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def truncation_test(df, feature_fn, n_checks=60, seed=0):
    """d일 행의 피쳐가 d일 이후 데이터에 의존하지 않는지 확인한다.

    데이터를 d일까지만 잘라서 만든 피쳐와, 전체 데이터로 만든 피쳐의 d일 행이 같아야 한다.
    미래 값을 하나라도 쓰면 잘린 데이터에서는 그 값이 없으므로 결과가 달라진다.
    """
    full = feature_fn(df)
    rng = np.random.default_rng(seed)
    days = rng.choice(np.arange(30, len(df) - 5), n_checks, replace=False)
    worst = 0.0
    for d in days:
        cut = feature_fn(df.iloc[: d + 1])
        a, b = full.iloc[d].to_numpy(float), cut.iloc[d].to_numpy(float)
        both = ~(np.isnan(a) | np.isnan(b))
        worst = max(worst, float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0)
        if np.isnan(a).sum() != np.isnan(b).sum():
            worst = np.inf
    return worst


def leaky_features(df):
    """일부러 만든 누수 피쳐: 가운데 정렬 이동평균(center=True)은 d일 기준 앞뒤 2일을 쓴다."""
    f = pd.DataFrame(index=df.index)
    f["sma5_center"] = df["Close"].rolling(5, center=True).mean()
    return f


def main():
    tee = Tee("leakage_check")
    df = load_prices()
    close = df["Close"].to_numpy(float)
    split = chronological_split(len(df))
    rows = target_rows(split, FIRST_TARGET)
    d = df.index
    results = []

    print("== 체크포인트 1: 시간순 분할 (shuffle 금지) ==")
    results.append(check("날짜가 오름차순으로 정렬되어 있다", d.is_monotonic_increasing))
    results.append(check(
        "Train 마지막 날 < Validation 첫날 < Validation 마지막 날 < Test 첫날",
        d[rows["Train"][-1]] < d[rows["Validation"][0]] <= d[rows["Validation"][-1]] < d[rows["Test"][0]],
        f"{d[rows['Train'][-1]].date()} < {d[rows['Validation'][0]].date()} ~ {d[rows['Validation'][-1]].date()} < {d[rows['Test'][0]].date()}",
    ))
    n = len(df)
    results.append(check(
        "분할 비율 7/1/2 (행 기준)",
        (split.train_end, split.val_end - split.train_end, n - split.val_end) == (int(n * .7), int(n * .8) - int(n * .7), n - int(n * .8)),
        f"Train {split.train_end}행, Validation {split.val_end - split.train_end}행, Test {n - split.val_end}행 / 전체 {n}행",
    ))

    print("\n== 체크포인트 2: 스케일러 fit은 Train 구간에서만 ==")
    for kind in ("level", "return"):
        ds = build_dataset(df, kind, 30, split)
        for sc in ds["scalers"]:
            results.append(check(
                f"[{kind}] {type(sc).__name__} fit 행이 모두 Train 구간(< {split.train_end})",
                sc.fit_rows.max() < split.train_end,
                f"fit 행 {sc.fit_rows.min()}~{sc.fit_rows.max()}",
            ))
    train_max, all_max = close[: split.train_end].max(), close.max()
    print(f"  참고: Train 최고가 ${train_max:.2f}, 전체 최고가 ${all_max:.2f}."
          f" 전체로 fit했다면 MinMax의 1.0이 ${all_max:.0f}가 되어 Test 최고가 정보가 Train에 새어 들어간다.")

    print("\n== 체크포인트 3: 입력 창에 미래 값이 없다 (Look-ahead Bias 방지) ==")
    for window in (10, 30, 60, 120):
        ds = build_dataset(df, "return", window, split)
        for part, r in rows.items():
            idx = ds[f"{part}_idx"]
            results.append(check(
                f"window {window:3d}, {part:10s}: 모든 창의 마지막 입력 행 = 예측 대상 행 - 1",
                bool((idx[:, -1] == r - 1).all() and (idx.max(axis=1) < r).all()),
            ))
    ds = build_dataset(df, "return", 30, split)
    first_val = ds["Validation_idx"][0]
    print(f"  참고: Validation 첫 예측({d[rows['Validation'][0]].date()})의 입력 창은"
          f" {d[first_val[0]].date()}~{d[first_val[-1]].date()} (Train 끝부분, 과거 값이므로 허용)")

    print("\n== 체크포인트 4: 피쳐는 분할 전에, 과거 값만으로 만든다 ==")
    worst = truncation_test(df, lambda x: make_features(x)[FEATURES])
    results.append(check("make_features: d일까지 자른 데이터로 만든 d일 피쳐 = 전체로 만든 d일 피쳐",
                         worst < 1e-9, f"최대 차이 {worst:.2e}"))
    worst_leak = truncation_test(df, leaky_features)
    check_ok = worst_leak > 1e-6
    results.append(check("검사기 자체 확인: 누수 피쳐(가운데 정렬 이동평균)는 이 검사에서 걸린다",
                         check_ok, "잘린 데이터에는 d+1, d+2일 값이 없어 결과가 달라짐" if np.isinf(worst_leak) else f"최대 차이 {worst_leak:.2f}"))

    print("\n== 누수가 있으면 얼마나 좋아 보이나 (일부러 만든 반례) ==")
    tr, te = rows["Train"], rows["Test"][:-2]  # 마지막 2일은 가운데 정렬 SMA가 비어 제외(두 모델 모두)
    lag = np.column_stack([np.r_[np.full(k, np.nan), close[:-k]] for k in (1, 2, 3)])
    clean = LinearRegression().fit(lag[tr], close[tr])
    m_clean = metrics(close[te], clean.predict(lag[te]))
    leak = leaky_features(df)["sma5_center"].to_numpy()
    xl = np.column_stack([lag, leak])
    leaky = LinearRegression().fit(xl[tr], close[tr])
    m_leak = metrics(close[te], leaky.predict(xl[te]))
    print(f"  지연값 3개 선형 회귀           Test MAE {m_clean['MAE']:.3f}  MAPE {m_clean['MAPE']:.3f}%")
    print(f"  + 가운데 정렬 SMA5(누수) 추가   Test MAE {m_leak['MAE']:.3f}  MAPE {m_leak['MAPE']:.3f}%")
    print(f"  → 누수 피쳐 하나로 오차가 {(1 - m_leak['MAE'] / m_clean['MAE']) * 100:.0f}% 줄어든 것처럼 보인다."
          " 실제 운영에서는 내일·모레 값을 알 수 없으므로 이 성능은 가짜다.")

    print(f"\n총 {len(results)}개 검사 중 {sum(results)}개 PASS")
    tee.close()
    assert all(results)


if __name__ == "__main__":
    main()
