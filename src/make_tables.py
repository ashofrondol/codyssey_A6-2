"""results/*.json의 숫자로 리포트용 Markdown 표를 만든다(results/tables.md).

리포트와 README의 숫자는 이 파일이 출력한 표에서 옮긴다. 손으로 숫자를 옮겨 적다 생기는
오타를 막기 위해서다.

실행: uv run python src/make_tables.py
"""

from common import RESULTS, load_json


def fmt(x, d=3):
    return f"{x:.{d}f}"


def ts_tables():
    base = load_json("baselines")
    rnn = load_json("timeseries_rnn")
    out = ["## 트랙 B: 베이스라인 + 딥러닝 (Test, 같은 348일)", "",
           "| 구분 | 모델 | Validation MAE | Test MAE | Test RMSE | Test MAPE(%) |", "|---|---|---|---|---|---|"]
    for n, m in base["models"].items():
        out.append(f"| 베이스라인 | {n} | {fmt(m['Validation']['MAE'])} | {fmt(m['Test']['MAE'])} | {fmt(m['Test']['RMSE'])} | {fmt(m['Test']['MAPE'])} |")
    for n, r in rnn["experiments"].items():
        s = r["summary"]
        pm = lambda part, k: f"{fmt(s[part][k]['mean'])}" + (f" ± {fmt(s[part][k]['std'])}" if len(r["seeds"]) > 1 else "")
        out.append(f"| 딥러닝 | {n} | {pm('Validation', 'MAE')} | {pm('Test', 'MAE')} | {pm('Test', 'RMSE')} | {pm('Test', 'MAPE')} |")
    out += ["", f"Validation 기준 최고 베이스라인: {base['best_by_validation']}, 최고 딥러닝: {rnn['best_dl_by_validation']}", ""]
    out += ["### 개선율(%) = (베이스라인 - 딥러닝) / 베이스라인 × 100, Test MAE 기준", ""]
    names = ["Naive", "SMA(5)", "SMA(20)", "EMA(0.5)", "선형회귀(지연5)", "선형회귀(시간)"]
    out += ["| 딥러닝 모델 | " + " | ".join(f"vs {n}" for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    for n, r in rnn["experiments"].items():
        imp = r["improvement_vs_baselines"]
        out.append(f"| {n} | " + " | ".join(f"{imp[b]['MAE']:+.2f}" for b in names) + " |")
    out += ["", "### vs Naive, 세 지표", "", "| 딥러닝 모델 | MAE | RMSE | MAPE |", "|---|---|---|---|"]
    for n, r in rnn["experiments"].items():
        i = r["improvement_vs_baselines"]["Naive"]
        out.append(f"| {n} | {i['MAE']:+.2f} | {i['RMSE']:+.2f} | {i['MAPE']:+.2f} |")
    out += ["", "### Loss (seed 42, 최저 Validation epoch)", "",
            "| 모델 | best/stop epoch | Train Loss | Validation Loss | Naive Train Loss | Naive Validation Loss | Train MAE | Validation MAE |", "|---|---|---|---|---|---|---|---|"]
    for n, r in rnn["experiments"].items():
        run = r["runs"][0]
        i = run["best_epoch"] - 1
        out.append(f"| {n} | {run['best_epoch']}/{run['stopped_epoch']} | {run['train_loss'][i]:.4g} | {run['val_loss'][i]:.4g} |"
                   f" {r['naive_loss']['Train']:.4g} | {r['naive_loss']['Validation']:.4g} | {fmt(run['metrics']['Train']['MAE'])} | {fmt(run['metrics']['Validation']['MAE'])} |")
        if "과적합" in n:
            out.append(f"| (v3 마지막 epoch) | {run['stopped_epoch']} | {run['train_loss'][-1]:.4g} | {run['val_loss'][-1]:.4g} | | | | |")
    return out


def pet_tables():
    tl = load_json("transfer_learning")
    out = ["## 트랙 A: 전략 × K (최저 Validation Loss epoch 기준)", "",
           "| K | 전략 | 학습 파라미터 | best/총 epoch | Train Loss | Validation Loss | Train 정확도 | Validation 정확도 | Test 정확도 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(tl["runs"], key=lambda r: (["LP", "FT-layer4", "FT-full", "Scratch"].index(r["strategy"]), r["k"])):
        b = r["best"]
        out.append(f"| {r['k']} | {r['tag']} | {r['n_trainable']:,} | {r['best_epoch']}/{r['epochs']} | {b['train_loss']:.3f} | {b['val_loss']:.3f} |"
                   f" {b['train_acc']:.3f} | {b['val_acc']:.3f} | {b['test_acc']:.3f} |")
    out += ["", f"오차 분석 모델: K={tl['main']['k']}, {tl['main']['strategy']}", ""]
    if (RESULTS / "improve_pet.json").exists():
        imp = load_json("improve_pet")
        out += ["## 트랙 A: 오차 분석 후 개선", "", "| 설정 | Validation 정확도 | Test 정확도 | Test 오분류 |", "|---|---|---|---|"]
        for r in imp["runs"]:
            out.append(f"| {r['tag']} | {r['val_acc']:.3f} | {r['test_acc']:.3f} | {r['test_errors']} |")
        out.append("")
    return out


def bonus_tables():
    out = []
    if (RESULTS / "hparam_search.json").exists():
        h = load_json("hparam_search")
        b = h["best"]
        out += ["## 보너스 1", "", f"최고 설정: {b['cell']}, window {b['window']}, hidden {b['hidden']}, layers {b['layers']},"
                f" dropout {b['dropout']:.2f}, lr {b['lr']:.1e}, weight_decay {b['weight_decay']:.1e}"
                f" (trial {b['id']}, {b['stage']}) Validation Loss {b['val_loss']:.4f}, Validation MAE {b['val_mae']:.3f}",
                f"Test (시드 3개 평균): MAE {h['best_test']['MAE']:.3f}, RMSE {h['best_test']['RMSE']:.3f}, MAPE {h['best_test']['MAPE']:.3f}",
                "", "| 파라미터 | RF 중요도 | 순위상관 |", "|---|---|---|"]
        for n in sorted(h["rf_importance"], key=h["rf_importance"].get, reverse=True):
            out.append(f"| {n} | {h['rf_importance'][n]:.3f} | {h['spearman'][n]:+.3f} |")
        vl = sorted(t["val_loss"] for t in h["trials"])
        out += ["", f"Validation Loss 범위: {vl[0]:.4f} \\~ {vl[-1]:.4f}, coarse 최저 {min(t['val_loss'] for t in h['trials'] if t['stage'] == 'coarse'):.4f}, fine 최저 {min(t['val_loss'] for t in h['trials'] if t['stage'] == 'fine'):.4f}", ""]
    if (RESULTS / "attention_experiment.json").exists():
        a = load_json("attention_experiment")
        out += ["## 보너스 2", "", "| 실험 | 모델 | T=20 | T=60 | T=120 |", "|---|---|---|---|---|"]
        for m in ("RNN", "LSTM", "LSTM+Attention"):
            out.append(f"| Adding Problem Test MSE | {m} | " + " | ".join(f"{a['synthetic'][f'{m}|{T}']['test_mse']:.4f}" for T in (20, 60, 120)) + " |")
        for m in ("LSTM", "LSTM+Attention"):
            out.append(f"| AAPL Test MAE | {m} | " + " | ".join(f"{a['real'][f'{m}|{T}']['test_mae']:.3f} ± {a['real'][f'{m}|{T}']['test_mae_std']:.3f}" for T in (20, 60, 120)) + " |")
        out += ["", f"Naive Test MAE {a['naive_test_mae']:.3f}", ""]
    return out


def main():
    lines = ts_tables() + [""]
    if (RESULTS / "transfer_learning.json").exists():
        lines += pet_tables()
    lines += bonus_tables()
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
