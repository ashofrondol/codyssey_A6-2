"""트랙 B 데이터 준비: 주가 받기, 시간순 7/1/2 분할, 피쳐 생성, 윈도우 만들기, 평가 지표.

누수(Data Leakage)를 막는 규칙은 모두 이 파일에 모아 두었다. 베이스라인(baselines.py)과
딥러닝(timeseries_rnn.py)이 같은 함수로 같은 분할과 같은 Test 구간을 쓴다.

용어
- "t일의 예측"은 t일 종가 y[t]를 t-1일까지의 정보만으로 맞히는 것(하루 앞 예측)이다.
- 분할은 "예측 대상 날짜(target day)" 기준이다. Train 구간 날짜의 종가를 맞히는 예측은 Train,
  Validation 구간 날짜면 Validation, Test 구간 날짜면 Test 예측이다.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import DATA

TICKER = "AAPL"
START = "2020-01-01"
END = "2026-11-30"  # 이 날짜까지 포함한다. 끝을 고정해야 같은 결과를 다시 만들 수 있다
CSV_PATH = DATA / f"{TICKER}_{START}_{END}.csv"
SPLIT_RATIO = (0.7, 0.1, 0.2)


def load_prices():
    """AAPL 일봉을 불러온다. data/에 CSV가 있으면 그것을, 없으면 yfinance로 받아 저장한다.

    auto_adjust=True: 액면분할·배당을 반영한 수정주가를 쓴다(2020-08 4:1 분할 때문에 필수).
    결측치는 명세 예시처럼 dropna()로 지운다.
    """
    if not CSV_PATH.exists():
        import yfinance as yf

        end_exclusive = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = yf.download(TICKER, start=START, end=end_exclusive, auto_adjust=True, progress=False)
        raw.columns = [c[0] for c in raw.columns]  # (Price, Ticker) 2단 열 이름을 1단으로
        DATA.mkdir(exist_ok=True)
        raw.to_csv(CSV_PATH)
        (DATA / f"{CSV_PATH.stem}.downloaded_at.txt").write_text(
            pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8"
        )
    df = pd.read_csv(CSV_PATH, index_col=0, parse_dates=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
    return df


@dataclass
class Split:
    """시간순 분할 경계. 행 번호 [0, train_end)가 Train, [train_end, val_end)가 Validation,
    [val_end, n)이 Test다. shuffle은 하지 않는다."""

    n: int
    train_end: int
    val_end: int

    def slices(self):
        return {
            "Train": slice(0, self.train_end),
            "Validation": slice(self.train_end, self.val_end),
            "Test": slice(self.val_end, self.n),
        }


def chronological_split(n, ratio=SPLIT_RATIO):
    """행 개수 n을 앞에서부터 7:1:2로 자른다(시간순 분할, 체크포인트 1)."""
    train_end = int(n * ratio[0])
    val_end = int(n * (ratio[0] + ratio[1]))
    return Split(n, train_end, val_end)


def make_features(df):
    """분할 전에 전체 기간에서 피쳐를 만든다(체크포인트 4).

    모든 피쳐는 그날(d)과 그 이전 값만 쓴다: pct_change, rolling(...).mean()은
    오른쪽 끝이 d인 창이고, shift(-k)(미래 당겨오기)는 쓰지 않는다. 그래서 분할 전에 만들어도
    d일 행에 d+1일 이후 정보가 섞이지 않는다. 분할 후 구간마다 따로 만들면 Validation/Test
    첫 20일의 이동평균이 비어 버리므로 분할 전에 만든다.

    Returns:
        DataFrame. 열:
        - log_ret: ln(C[d] / C[d-1]) 하루 로그 수익률
        - vol_chg: ln(V[d] / V[d-1]) 거래량 변화
        - hl_range: (High - Low) / Close 하루 변동폭
        - sma5_gap, sma20_gap: C[d] / SMA_n[d] - 1 (이동평균에서 얼마나 떨어졌는가)
    """
    close, vol = df["Close"], df["Volume"].replace(0, np.nan)
    feats = pd.DataFrame(index=df.index)
    feats["log_ret"] = np.log(close / close.shift(1))
    feats["vol_chg"] = np.log(vol / vol.shift(1))
    feats["hl_range"] = (df["High"] - df["Low"]) / close
    feats["sma5_gap"] = close / close.rolling(5).mean() - 1
    feats["sma20_gap"] = close / close.rolling(20).mean() - 1
    return feats


class TrainOnlyScaler:
    """열마다 (x - 평균) / 표준편차로 바꾸는 표준화기. fit은 Train 행에서만 한다(체크포인트 2).

    sklearn StandardScaler와 같은 계산이지만, 어떤 행으로 fit했는지(fit_rows)를 기록해 두고
    누수 검사(check_leakage)에서 그 행이 모두 Train 구간인지 확인한다.
    """

    def fit(self, x, rows):
        self.fit_rows = np.asarray(rows)
        self.mean_ = np.nanmean(x[self.fit_rows], axis=0)
        self.std_ = np.nanstd(x[self.fit_rows], axis=0) + 1e-8
        return self

    def transform(self, x):
        return (x - self.mean_) / self.std_

    def inverse_transform(self, z):
        return z * self.std_ + self.mean_


class TrainOnlyMinMax(TrainOnlyScaler):
    """(x - Train 최솟값) / (Train 최댓값 - Train 최솟값). 가격 수준을 0~1로 줄일 때 쓴다.

    Test 가격이 Train 최댓값보다 높으면 1을 넘는다. 이것이 가격 수준 모델(v1)의 약점이다.
    """

    def fit(self, x, rows):
        self.fit_rows = np.asarray(rows)
        lo, hi = np.nanmin(x[self.fit_rows], axis=0), np.nanmax(x[self.fit_rows], axis=0)
        self.mean_, self.std_ = lo, hi - lo
        return self


def make_windows(x, y, targets, window):
    """target 행 t마다 입력 x[t-window : t]와 정답 y[t]를 묶는다(체크포인트 3).

    입력 창의 마지막 행은 t-1이다. 즉 t일 정답을 맞힐 때 t일 값은 입력에 들어가지 않는다
    (Look-ahead Bias 방지). Validation 첫 예측의 입력 창에는 Train 끝부분 값이 들어가는데,
    이것은 과거 값이므로 누수가 아니다(실제 운영에서도 어제까지의 값은 알고 있다).

    Returns:
        X (len(targets), window, n_feat), Y (len(targets),), 각 창의 입력 행 번호 idx
    """
    targets = np.asarray(targets)
    idx = targets[:, None] - window + np.arange(window)[None, :]  # t-window ... t-1
    assert (idx.max(axis=1) < targets).all(), "입력 창에 예측 대상 날짜 이후 값이 들어갔다"
    assert idx.min() >= 0, "창이 데이터 시작보다 앞으로 나갔다"
    return x[idx], y[targets], idx


def target_rows(split, start_min):
    """각 구간의 예측 대상 행 번호. 창과 피쳐가 모두 준비되는 start_min 이후부터 쓴다."""
    s = split.slices()
    out = {}
    for name, sl in s.items():
        out[name] = np.arange(max(sl.start, start_min), sl.stop)
    return out


def metrics(y_true, y_pred):
    """MAE, RMSE, MAPE(%)를 계산한다.

    MAE  = 평균 |y - ŷ|           (달러 단위, 직관적)
    RMSE = √(평균 (y - ŷ)²)       (큰 오차에 더 민감)
    MAPE = 평균 |y - ŷ| / |y| × 100 (가격 수준이 달라도 비교 가능)
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(np.abs(err) / np.abs(y_true)) * 100),
    }


# 모든 모델이 같은 Test 날짜에서 평가되도록 예측 시작 행을 하나로 고정한다.
# 가장 긴 창(보너스 2의 120일)과 가장 긴 피쳐(20일 이동평균)를 고려해 넉넉히 잡는다.
# Validation, Test 구간은 이 값보다 훨씬 뒤에서 시작하므로 Validation/Test는 잘리지 않는다.
FIRST_TARGET = 141
