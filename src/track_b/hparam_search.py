"""보너스 1: Random Search → Coarse-to-Fine으로 트랙 B 수익률 모델의 하이퍼파라미터를 찾는다.

왜 Grid Search가 아닌가
    7개 파라미터에 값을 4개씩만 잡아도 Grid는 4^7 = 16,384번 학습해야 한다. Random Search는
    정해진 횟수 안에서 파라미터마다 서로 다른 값을 많이 시험하므로, 중요한 파라미터가 몇 개뿐일 때
    같은 예산으로 더 좋은 값을 찾는다(Bergstra & Bengio, 2012).

단계
    1) Coarse: 넓은 범위에서 무작위로 24번
    2) Fine  : Coarse 상위 5개가 차지한 범위로 좁혀서 12번 더
    선택 기준은 Validation Loss(MSE, 표준화 단위)다. Test는 마지막에 고른 설정 하나만 평가한다.

실행: uv run python src/track_b/hparam_search.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, GREEN, ORANGE, RED, Tee, load_json, save_figure, save_json, setup_style
from track_b.ts_data import load_prices
from track_b.timeseries_rnn import run_experiment

N_COARSE, N_FINE, TOP = 24, 12, 5
SPACE = {  # 이름: (종류, 범위)
    "cell": ("choice", ["LSTM", "GRU"]),
    "window": ("choice", [10, 20, 30, 60]),
    "hidden": ("log_int", (8, 128)),
    "layers": ("choice", [1, 2]),
    "dropout": ("uniform", (0.0, 0.5)),
    "lr": ("log", (1e-4, 1e-2)),
    "weight_decay": ("log", (1e-6, 1e-2)),
}


def sample(space, rng):
    cfg = {}
    for name, (kind, rngdef) in space.items():
        if kind == "choice":
            cfg[name] = rngdef[rng.integers(len(rngdef))]
        elif kind == "uniform":
            cfg[name] = float(rng.uniform(*rngdef))
        elif kind == "log":
            cfg[name] = float(np.exp(rng.uniform(np.log(rngdef[0]), np.log(rngdef[1]))))
        elif kind == "log_int":
            cfg[name] = int(round(np.exp(rng.uniform(np.log(rngdef[0]), np.log(rngdef[1])))))
    for k in ("window", "layers"):
        cfg[k] = int(cfg[k])
    return cfg


def narrow(space, top_cfgs):
    """상위 설정들이 쓴 값의 범위로 탐색 공간을 좁힌다(연속값은 최소~최대, 선택지는 나온 값만)."""
    new = {}
    for name, (kind, rngdef) in space.items():
        vals = [c[name] for c in top_cfgs]
        if kind == "choice":
            new[name] = (kind, sorted(set(vals), key=str))
        else:
            new[name] = (kind, (min(vals), max(vals)) if min(vals) < max(vals) else (vals[0], vals[0] * 1.0001))
    return new


def trial(df, cfg, i, stage):
    full = dict(kind="return", epochs=100, patience=12, **cfg)
    res, _, _ = run_experiment(df, f"trial{i}", full, seed=42)
    h = res["hist"]
    out = {"id": i, "stage": stage, **cfg, "val_loss": min(h["val"]),
           "val_mae": res["metrics"]["Validation"]["MAE"], "best_epoch": h["best_epoch"]}
    print(f"  [{stage:6s} {i:2d}] {cfg['cell']:4s} win {cfg['window']:2d} hid {cfg['hidden']:3d} L{cfg['layers']}"
          f" drop {cfg['dropout']:.2f} lr {cfg['lr']:.1e} wd {cfg['weight_decay']:.1e}"
          f" → Validation Loss {out['val_loss']:.4f}  MAE {out['val_mae']:.3f}")
    return out


def importance(trials):
    """파라미터별 영향 크기: (1) 순위 상관(Spearman), (2) 랜덤 포레스트 중요도."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import RandomForestRegressor

    names = list(SPACE)
    X = np.array([[_num(t, n) for n in names] for t in trials])
    y = np.array([t["val_loss"] for t in trials])
    rho = {n: float(spearmanr(X[:, j], y).statistic) for j, n in enumerate(names)}
    rf = RandomForestRegressor(n_estimators=500, random_state=0, min_samples_leaf=2).fit(X, y)
    imp = {n: float(v) for n, v in zip(names, rf.feature_importances_)}
    return rho, imp


def _num(t, n):
    v = t[n]
    if n == "cell":
        return 1.0 if v == "GRU" else 0.0
    if n in ("lr", "weight_decay", "hidden"):
        return float(np.log10(v))
    return float(v)


def main():
    tee = Tee("hparam_search")
    setup_style()
    torch.set_num_threads(4)
    df = load_prices()
    rng = np.random.default_rng(0)
    trials = []
    print(f"1단계 Coarse: {N_COARSE}회")
    for i in range(N_COARSE):
        trials.append(trial(df, sample(SPACE, rng), i, "coarse"))
    top = sorted(trials, key=lambda t: t["val_loss"])[:TOP]
    fine_space = narrow(SPACE, top)
    print(f"\n2단계 Fine: 상위 {TOP}개로 좁힌 범위 {fine_space}")
    for i in range(N_COARSE, N_COARSE + N_FINE):
        trials.append(trial(df, sample(fine_space, rng), i, "fine"))

    best = min(trials, key=lambda t: t["val_loss"])
    rho, imp = importance(trials)
    print("\n파라미터별 영향 (Validation Loss 기준)")
    for n in sorted(imp, key=imp.get, reverse=True):
        print(f"  {n:13s} 랜덤포레스트 중요도 {imp[n]:.3f}   순위상관 {rho[n]:+.3f}")
    print(f"\n최고 설정 (trial {best['id']}, {best['stage']}): Validation Loss {best['val_loss']:.4f}")

    # 고른 설정 하나만 시드 3개로 다시 학습해 Test를 평가한다
    cfg = {k: best[k] for k in SPACE}
    full = dict(kind="return", epochs=100, patience=12, **cfg)
    tests = []
    for s in (42, 43, 44):
        res, _, _ = run_experiment(df, "best", full, seed=s)
        tests.append(res["metrics"]["Test"])
    test = {k: float(np.mean([t[k] for t in tests])) for k in ("MAE", "RMSE", "MAPE")}
    base = load_json("baselines")
    naive = base["models"]["Naive"]["Test"]
    print(f"최고 설정 Test (시드 3개 평균): MAE {test['MAE']:.3f} RMSE {test['RMSE']:.3f} MAPE {test['MAPE']:.3f}%")
    print(f"Naive 대비 MAE 개선율 {(naive['MAE'] - test['MAE']) / naive['MAE'] * 100:+.2f}%")
    save_json({"trials": trials, "best": best, "fine_space": {k: list(v[1]) for k, v in fine_space.items()},
               "spearman": rho, "rf_importance": imp, "best_test": test, "best_test_runs": tests}, "hparam_search")
    plot(trials, rho, imp, best)
    tee.close()


def plot(trials, rho, imp, best):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 5)
    ax = fig.add_subplot(gs[0, :2])
    ids = [t["id"] for t in trials]
    vl = [t["val_loss"] for t in trials]
    cols = [BLUE if t["stage"] == "coarse" else ORANGE for t in trials]
    ax.scatter(ids, vl, c=cols, s=25)
    ax.plot(ids, np.minimum.accumulate(vl), color=RED, label="지금까지의 최저값")
    ax.axvline(N_COARSE - 0.5, color=GRAY, ls="--", lw=1)
    ax.text(N_COARSE * 0.45, max(vl), "Coarse (넓은 범위)", ha="center", va="top", color=BLUE)
    ax.text(N_COARSE + N_FINE / 2, max(vl), "Fine (좁힌 범위)", ha="center", va="top", color=ORANGE)
    ax.set_xlabel("시도 번호")
    ax.set_ylabel("Validation Loss")
    ax.set_title("탐색 과정")
    ax.legend(fontsize=8, loc="center right")

    ax = fig.add_subplot(gs[0, 2:4])
    order = sorted(imp, key=imp.get)
    ax.barh(order, [imp[n] for n in order], color=GREEN)
    for i, n in enumerate(order):
        ax.text(imp[n], i, f"  ρ={rho[n]:+.2f}", va="center", fontsize=8)
    ax.set_xlabel("랜덤 포레스트 중요도 (클수록 Validation Loss에 큰 영향)")
    ax.set_title("파라미터 중요도 (ρ: 순위 상관, -면 값이 클수록 Loss가 낮음)")

    num_params = ["lr", "hidden", "dropout", "weight_decay", "window", "layers"]
    for j, n in enumerate(num_params):
        ax = fig.add_subplot(gs[1, j] if j < 5 else gs[0, 4])
        xs = [t[n] for t in trials]
        ax.scatter(xs, vl, c=cols, s=18)
        ax.scatter([best[n]], [best["val_loss"]], marker="*", s=180, color=RED, zorder=3)
        if n in ("lr", "weight_decay", "hidden"):
            from matplotlib import ticker

            ax.set_xscale("log")  # 눈금은 1e-04 형태로 표시(수식 마이너스 기호 깨짐 방지)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel(n)
        ax.set_ylabel("Validation Loss")
    fig.suptitle("보너스 1: Random Search → Coarse-to-Fine (파랑: Coarse, 주황: Fine, 별: 최고 설정)", fontsize=12)
    save_figure(fig, "bonus_hparam_search")


if __name__ == "__main__":
    main()
