"""트랙 B 딥러닝: LSTM/GRU로 AAPL 다음 날 종가를 예측하고 베이스라인과 비교한다.

실험 (모두 같은 Train/Validation/Test 날짜, 같은 평가 지표)
- v0 LSTM-가격(150ep): v1과 같고 최대 150 epoch. 첫 시도였고, 곡선이 끝까지 내려가는 중이라 v1에서 늘렸다
- v1 LSTM-가격   : 최근 30일 종가(MinMax 0~1)로 내일 종가를 바로 예측
- v2 LSTM-수익률 : 최근 30일의 수익률·거래량 변화 등 5개 피쳐(표준화)로 내일 로그 수익률을 예측,
                   가격 = 어제 종가 × exp(예측 수익률)로 되돌린다
- v2 GRU-수익률  : v2와 같고 셀만 GRU
- v3 LSTM-과적합 : 큰 모델(hidden 128, 2층), 규제 없음, 조기 종료 없음 → High Variance 관찰용
- v4 LSTM-규제   : v3와 같은 크기 + Dropout 0.3 + L2(weight decay) + 조기 종료 → v3 처방

실행 순서: baselines.py를 먼저 실행해야 한다(results/baselines.json이 없으면 멈춘다).
실행: uv run python src/track_b/timeseries_rnn.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import (
    BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, RESULTS, Tee, load_json, save_figure, save_json,
    set_seed, setup_style,
)
from track_b.ts_data import (
    FIRST_TARGET, TrainOnlyMinMax, TrainOnlyScaler, chronological_split, load_prices,
    make_features, make_windows, metrics, target_rows,
)
from track_b.ts_models import RNNRegressor, predict, train_model

SEEDS = (42, 43, 44)
FEATURES = ["log_ret", "vol_chg", "hl_range", "sma5_gap", "sma20_gap"]

EXPERIMENTS = {
    "v0 LSTM-가격(150ep)": dict(kind="level", window=30, cell="LSTM", hidden=64, layers=1, dropout=0.0,
                              lr=1e-3, weight_decay=0.0, patience=20, epochs=150),
    "v1 LSTM-가격": dict(kind="level", window=30, cell="LSTM", hidden=64, layers=1, dropout=0.0,
                        lr=1e-3, weight_decay=0.0, patience=30, epochs=400),
    "v2 LSTM-수익률": dict(kind="return", window=30, cell="LSTM", hidden=32, layers=1, dropout=0.2,
                         lr=1e-3, weight_decay=1e-4, patience=20, epochs=150),
    "v2 GRU-수익률": dict(kind="return", window=30, cell="GRU", hidden=32, layers=1, dropout=0.2,
                        lr=1e-3, weight_decay=1e-4, patience=20, epochs=150),
    "v3 LSTM-과적합": dict(kind="return", window=30, cell="LSTM", hidden=128, layers=2, dropout=0.0,
                         lr=1e-3, weight_decay=0.0, patience=None, epochs=150),
    "v4 LSTM-규제": dict(kind="return", window=30, cell="LSTM", hidden=128, layers=2, dropout=0.3,
                        lr=1e-3, weight_decay=1e-3, patience=20, epochs=150),
}


def build_dataset(df, kind, window, split=None):
    """실험 종류에 맞게 입력 X, 정답 Y, 가격으로 되돌리는 함수를 만든다.

    스케일러는 Train 구간 행으로만 fit하고 전체에 transform만 적용한다(체크포인트 2).
    """
    close = df["Close"].to_numpy(float)
    split = split or chronological_split(len(close))
    rows = target_rows(split, FIRST_TARGET)
    train_fit_rows = np.arange(20, split.train_end)  # 20일 이동평균이 준비된 뒤의 Train 행만

    if kind == "level":
        raw = close.reshape(-1, 1)
        sx = TrainOnlyMinMax().fit(raw, train_fit_rows)
        x = sx.transform(raw)
        y = x[:, 0]

        def to_price(pred, t):
            return sx.inverse_transform(pred.reshape(-1, 1))[:, 0]

        scalers = [sx]
    else:
        feats = make_features(df)[FEATURES].to_numpy(float)
        sx = TrainOnlyScaler().fit(feats, train_fit_rows)
        x = sx.transform(feats)
        ret = feats[:, [0]]
        sy = TrainOnlyScaler().fit(ret, train_fit_rows)
        y = sy.transform(ret)[:, 0]

        def to_price(pred, t):
            r = sy.inverse_transform(pred.reshape(-1, 1))[:, 0]
            return close[t - 1] * np.exp(r)  # 어제 종가(이미 아는 값) × exp(예측 수익률)

        scalers = [sx, sy]

    out = {"rows": rows, "to_price": to_price, "scalers": scalers, "split": split, "close": close}
    for part, r in rows.items():
        X, Y, idx = make_windows(x.astype(np.float32), y.astype(np.float32), r, window)
        out[part] = (torch.from_numpy(X), torch.from_numpy(Y))
        out[f"{part}_idx"] = idx
    # 기준선: Naive(어제 값 그대로)를 이 실험의 Loss 단위로 바꾼 값. 곡선 그림에 점선으로 그린다
    out["naive_loss"] = {}
    for part, r in rows.items():
        if kind == "level":
            naive_z = x[r - 1, 0]
        else:
            naive_z = sy.transform(np.zeros((len(r), 1)))[:, 0]  # 수익률 0 = 어제 값 그대로
        out["naive_loss"][part] = float(np.mean((naive_z - y[r]) ** 2))
    return out


def run_experiment(df, name, cfg, seed):
    set_seed(seed)
    ds = build_dataset(df, cfg["kind"], cfg["window"])
    n_feat = ds["Train"][0].shape[-1]
    model = RNNRegressor(n_feat, cfg["hidden"], cfg["layers"], cfg["dropout"], cfg["cell"],
                         cfg.get("attention", False))
    hist = train_model(model, ds, lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                       epochs=cfg["epochs"], patience=cfg["patience"], seed=seed, verbose=False)
    res = {"hist": hist, "metrics": {}, "pred": {}, "naive_loss": ds["naive_loss"]}
    for part, r in ds["rows"].items():
        p = ds["to_price"](predict(model, ds[part][0]), r)
        res["metrics"][part] = metrics(ds["close"][r], p)
        res["pred"][part] = p
    return res, model, ds


def improvement(base, model):
    """베이스라인 대비 개선율(%) = (베이스라인 오차 - 모델 오차) / 베이스라인 오차 × 100.
    양수면 딥러닝이 더 좋고, 음수면 더 나쁘다."""
    return (base - model) / base * 100


def main():
    if not (RESULTS / "baselines.json").exists():
        raise SystemExit("먼저 베이스라인을 실행하세요: uv run python src/track_b/baselines.py")
    base = load_json("baselines")
    tee = Tee("timeseries_rnn")
    print(f"베이스라인 측정 시각(딥러닝보다 먼저): {base['meta']['measured_at']}")
    setup_style()
    torch.set_num_threads(4)
    df = load_prices()
    dates = df.index

    all_res, keep = {}, {}
    for name, cfg in EXPERIMENTS.items():
        seeds = (42,) if cfg["patience"] is None else SEEDS
        print(f"\n[{name}] {cfg}")
        runs = []
        for s in seeds:
            res, model, ds = run_experiment(df, name, cfg, s)
            m = res["metrics"]
            h = res["hist"]
            print(
                f"  seed {s}: best epoch {h['best_epoch']:3d}/{h['stopped_epoch']:3d}"
                f"  Loss Train {h['train'][h['best_epoch'] - 1]:.4f} / Validation {h['val'][h['best_epoch'] - 1]:.4f}"
                f"  | 가격 MAE Train {m['Train']['MAE']:.3f}  Validation {m['Validation']['MAE']:.3f}"
                f"  Test {m['Test']['MAE']:.3f}  RMSE {m['Test']['RMSE']:.3f}  MAPE {m['Test']['MAPE']:.3f}%"
            )
            runs.append(res)
        keep[name] = (runs[0], ds)
        summary = {}
        for part in ("Train", "Validation", "Test"):
            summary[part] = {
                k: {
                    "mean": float(np.mean([r["metrics"][part][k] for r in runs])),
                    "std": float(np.std([r["metrics"][part][k] for r in runs])),
                }
                for k in ("MAE", "RMSE", "MAPE")
            }
        all_res[name] = {
            "config": cfg,
            "seeds": list(seeds),
            "summary": summary,
            "runs": [
                {"seed": s, "metrics": r["metrics"], "best_epoch": r["hist"]["best_epoch"],
                 "stopped_epoch": r["hist"]["stopped_epoch"], "train_loss": r["hist"]["train"],
                 "val_loss": r["hist"]["val"]}
                for s, r in zip(seeds, runs)
            ],
            "naive_loss": runs[0]["naive_loss"],
        }

    # ---- 베이스라인 대비 개선율 ----
    best_base = base["best_by_validation"]
    print(f"\n베이스라인 대비 Test 개선율(%) (+면 딥러닝 우수, 시드 평균 기준)")
    print(f"{'모델':16s} {'vs ' + best_base + ' MAE':>14s} {'RMSE':>8s} {'MAPE':>8s} {'vs SMA(5) MAE':>14s} {'vs EMA(0.5) MAE':>16s}")
    for name, r in all_res.items():
        imp = {}
        for bname in base["models"]:
            imp[bname] = {
                k: improvement(base["models"][bname]["Test"][k], r["summary"]["Test"][k]["mean"])
                for k in ("MAE", "RMSE", "MAPE")
            }
        r["improvement_vs_baselines"] = imp
        b = imp[best_base]
        print(f"{name:16s} {b['MAE']:14.2f} {b['RMSE']:8.2f} {b['MAPE']:8.2f}"
              f" {imp['SMA(5)']['MAE']:14.2f} {imp['EMA(0.5)']['MAE']:16.2f}")

    best_dl = min(
        (n for n in all_res if "과적합" not in n),
        key=lambda n: all_res[n]["summary"]["Validation"]["MAE"]["mean"],
    )
    print(f"\nValidation MAE 기준 최고 딥러닝 모델: {best_dl}")
    save_json({"experiments": all_res, "best_dl_by_validation": best_dl,
               "best_baseline_by_validation": best_base}, "timeseries_rnn")

    plot_loss_curves(all_res)
    plot_pred_vs_actual(keep, best_dl, dates)
    plot_baseline_bars(base, all_res)
    tee.close()


def plot_loss_curves(all_res):
    import matplotlib.pyplot as plt

    names = list(all_res)
    ncol = 3
    nrow = (len(names) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow))
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax, name in zip(axes.ravel(), names):
        r = all_res[name]["runs"][0]
        ep = np.arange(1, len(r["train_loss"]) + 1)
        ax.plot(ep, r["train_loss"], color=BLUE, label="Train Loss")
        ax.plot(ep, r["val_loss"], color=RED, label="Validation Loss")
        nl = all_res[name]["naive_loss"]
        ax.axhline(nl["Validation"], color=GRAY, ls="--", lw=1, label="Naive의 Validation Loss")
        ax.axvline(r["best_epoch"], color=GREEN, ls=":", lw=1, label=f"최저 Validation (epoch {r['best_epoch']})")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE, 표준화 단위)" if "가격" not in name else "Loss (MSE, 0~1 단위)")
        if "가격" in name:
            ax.set_yscale("log")
            from matplotlib import ticker
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            lo = min(min(r["train_loss"]), nl["Validation"]) * 0.9
            ax.set_ylim(lo, max(max(r["val_loss"][:]), nl["Validation"]) * 1.08)
        ax.legend(fontsize=7)
    fig.suptitle("트랙 B: Train/Validation Loss 곡선 (seed 42)", fontsize=12)
    save_figure(fig, "ts_loss_curves")


def plot_pred_vs_actual(keep, best_dl, dates):
    import matplotlib.pyplot as plt

    res_v1, ds = keep["v1 LSTM-가격"]
    r_test = ds["rows"]["Test"]
    close = ds["close"]
    res_best, _ = keep[best_dl]
    d = dates[r_test]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    ax = axes[0]
    ax.plot(d, close[r_test], color=BLUE, label="실제 종가")
    ax.plot(d, res_v1["pred"]["Test"], color=RED, label="예측 (v1 LSTM-가격)")
    train_max = close[: ds["split"].train_end].max()
    ax.axhline(train_max, color=GRAY, ls="--", lw=1, label=f"Train 구간 최고가 ${train_max:.0f}")
    ax.set_title("(가) v1 LSTM-가격: Train에서 본 적 없는 높은 가격대에서 예측이 눌린다")
    ax.set_ylabel("종가 ($)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(d, close[r_test], color=BLUE, label="실제 종가")
    ax.plot(d, res_best["pred"]["Test"], color=RED, lw=1, label=f"예측 ({best_dl})")
    ax.set_title(f"(나) {best_dl}: Test 전체 구간")
    ax.set_ylabel("종가 ($)")
    ax.legend(fontsize=8)
    ax = axes[2]
    z = slice(-60, None)
    ax.plot(d[z], close[r_test][z], color=BLUE, marker="o", ms=3, label="실제 종가")
    ax.plot(d[z], res_best["pred"]["Test"][z], color=RED, marker="o", ms=3, label=f"예측 ({best_dl})")
    ax.plot(d[z], close[r_test - 1][z], color=GRAY, ls="--", lw=1, label="Naive (어제 종가)")
    ax.set_title("(다) Test 마지막 60일 확대: 예측선이 실제선을 하루 늦게 따라간다")
    ax.set_ylabel("종가 ($)")
    ax.set_xlabel("날짜")
    ax.legend(fontsize=8)
    fig.suptitle("트랙 B: 예측 vs 실제 (AAPL, Test 구간)", fontsize=12)
    save_figure(fig, "ts_pred_vs_actual")


def plot_baseline_bars(base, all_res):
    import matplotlib.pyplot as plt

    names, mae, rmse, mae_sd, rmse_sd, colors = [], [], [], [], [], []
    for n, m in base["models"].items():
        names.append(n)
        mae.append(m["Test"]["MAE"]); rmse.append(m["Test"]["RMSE"])
        mae_sd.append(0); rmse_sd.append(0)
        colors.append(GRAY)
    for n, r in all_res.items():
        if "과적합" in n or n.startswith("v0"):
            continue
        s = r["summary"]["Test"]
        names.append(n)
        mae.append(s["MAE"]["mean"]); rmse.append(s["RMSE"]["mean"])
        mae_sd.append(s["MAE"]["std"]); rmse_sd.append(s["RMSE"]["std"])
        colors.append(ORANGE if "가격" in n else PURPLE)
    cap = 16
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    x = np.arange(len(names))
    naive = base["models"]["Naive"]["Test"]
    for ax, vals, sds, metric in ((axes[0], mae, mae_sd, "MAE"), (axes[1], rmse, rmse_sd, "RMSE")):
        shown = np.minimum(vals, cap)
        ax.bar(x, shown, yerr=sds, color=colors, capsize=3)
        ax.axhline(naive[metric], color=RED, ls="--", lw=1, label=f"Naive {metric} = {naive[metric]:.2f}")
        for xi, v in zip(x, vals):
            ax.text(xi, min(v, cap) + 0.2, f"{v:.2f}" + ("↑" if v > cap else ""), ha="center", fontsize=7)
        ax.set_ylim(0, cap + 1.5)
        ax.set_ylabel(f"Test {metric} ($)")
        ax.legend(fontsize=8, loc="upper left")
    axes[1].set_xticks(x, names, rotation=35, ha="right", fontsize=8)
    axes[1].set_xlabel("모델 (회색: 베이스라인, 주황: 가격 수준 LSTM, 보라: 수익률 LSTM/GRU, 오차막대: 시드 3개 표준편차)")
    fig.suptitle(f"트랙 B: 베이스라인 vs 딥러닝 (낮을수록 좋음, {cap}을 넘는 막대는 잘라서 표시)", fontsize=12)
    save_figure(fig, "ts_baseline_comparison")


if __name__ == "__main__":
    main()
