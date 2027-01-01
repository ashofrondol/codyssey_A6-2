"""트랙 A 추가 실험: Linear Probing에도 미세 조정과 같은 데이터 증강을 넣으면?

본 실험(src/track_a/transfer_learning.py)의 LP는 얼린 몸통이 만든 512차원 특징을 한 번만 계산해 캐시하고,
fc는 그 고정된 특징으로만 학습한다. 그래서 LP만 데이터 증강(무작위 자르기·좌우 뒤집기)이 없다.
미세 조정(FT-layer4, FT-full)은 매 배치 증강한 사진을 쓰므로, "LP vs FT" 차이에 증강 유무가 섞여 있다.

이 스크립트는 본 실험의 run()을 그대로 쓰고, 전략 하나만 더한다.
- LP     : 본 실험과 같다(캐시한 특징, 증강 없음).
- LP-aug : 매 배치 증강한 사진을 얼린 몸통(평가 모드, no_grad)에 통과시키고 fc만 학습한다.
           학습률·epoch·옵티마이저·조기 종료는 LP와 같다(AdamW wd 1e-4, fc 3e-3, 60 epoch, Cosine).
- FT-layer4, FT-full : 결론이 갈리는 K=10에서만 같은 시드로 다시 돌려 시드 간 흔들림을 잰다.

본 실험의 결과·그림·로그는 건드리지 않는다(STRATEGIES 사전에 실행 중에만 항목을 더한다).
Few-shot 표본(Train/Validation/Test)은 본 실험과 같고(seed 42 고정), 시드는 초기값·미니배치 순서·증강만 바꾼다.

실행: uv run python src/experiments/lp_augment_experiment.py            (Intel i9 CPU에서 약 54분)
      uv run python src/experiments/lp_augment_experiment.py --plot-only (저장된 결과로 그림만 다시)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
import track_a.transfer_learning as tl
from common import BLUE, GREEN, ORANGE, RED, Tee, load_json, save_figure, save_json, setup_style

SEEDS = (0, 1, 2)
NAME = "lp_augment_experiment"
tl.STRATEGIES["LP-aug"] = dict(tl.STRATEGIES["LP"])  # 설정은 LP와 같고, run()이 증강 경로를 탄다


def plan():
    jobs = [(k, st, s) for s in SEEDS for k in tl.SHOTS for st in ("LP", "LP-aug")]
    jobs += [(10, st, s) for st in ("FT-layer4", "FT-full") for s in SEEDS]
    return jobs


def summarize(runs):
    """(전략, K)마다 시드 평균 ± 표준오차(표준편차 ÷ √n)와, LP-aug − LP의 같은 시드끼리 차이."""
    table = {}
    for st in ("LP", "LP-aug", "FT-layer4", "FT-full"):
        for k in tl.SHOTS:
            xs = [r["best"]["test_acc"] for r in runs if r["strategy"] == st and r["k"] == k]
            vs = [r["best"]["val_acc"] for r in runs if r["strategy"] == st and r["k"] == k]
            if xs:
                se = float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else float("nan")
                table[f"{st}|{k}"] = {"n": len(xs), "test_mean": float(np.mean(xs)), "test_se": se,
                                      "val_mean": float(np.mean(vs)), "tests": xs}
    diffs = {}
    for k in tl.SHOTS:
        d = []
        for s in SEEDS:
            a = [r for r in runs if r["strategy"] == "LP-aug" and r["k"] == k and r["seed"] == s]
            b = [r for r in runs if r["strategy"] == "LP" and r["k"] == k and r["seed"] == s]
            if a and b:
                d.append(a[0]["best"]["test_acc"] - b[0]["best"]["test_acc"])
        if len(d) > 1:
            diffs[k] = {"mean": float(np.mean(d)), "se": float(np.std(d, ddof=1) / np.sqrt(len(d))), "each": d}
    return table, diffs


def report(table, diffs):
    print("\n=== Test 정확도: 시드 평균 ± 표준오차 (시드 " + ", ".join(map(str, SEEDS)) + ") ===")
    print(f"{'K':>3} | {'LP':>15} | {'LP-aug':>15} | {'LP-aug − LP':>15} | {'FT-layer4':>15} | {'FT-full':>15}")
    for k in tl.SHOTS:
        cell = lambda st: (f"{table[f'{st}|{k}']['test_mean']:.3f} ± {table[f'{st}|{k}']['test_se']:.3f}"
                           if f"{st}|{k}" in table else "-")
        d = f"{diffs[k]['mean'] * 100:+.2f} ± {diffs[k]['se'] * 100:.2f}%p" if k in diffs else "-"
        print(f"{k:>3} | {cell('LP'):>15} | {cell('LP-aug'):>15} | {d:>15} | {cell('FT-layer4'):>15} | {cell('FT-full'):>15}")
    main = {(r["k"], r["strategy"]): r["best"]["test_acc"] for r in load_json("transfer_learning")["runs"]}
    print("\n참고: 본 실험(seed 42, 실행 1회) Test — "
          + ", ".join(f"K={k} LP {main[(k, 'LP')]:.3f} / FT-layer4 {main[(k, 'FT-layer4')]:.3f} / "
                      f"FT-full {main[(k, 'FT-full')]:.3f}" for k in tl.SHOTS))


def plot(table):
    import matplotlib.pyplot as plt

    main = {(r["k"], r["strategy"]): r["best"]["test_acc"] for r in load_json("transfer_learning")["runs"]}
    ks = np.array(tl.SHOTS)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for st, c, off in (("LP", BLUE, -0.6), ("LP-aug", ORANGE, 0.6)):
        m = [table[f"{st}|{k}"]["test_mean"] for k in ks]
        e = [table[f"{st}|{k}"]["test_se"] for k in ks]
        ax.errorbar(ks + off, m, yerr=e, fmt="o-", color=c, capsize=4, lw=2,
                    label=f"{st} (시드 {len(SEEDS)}개 평균 ± 표준오차)")
    for st, c in (("FT-layer4", GREEN), ("FT-full", RED)):
        ax.plot(ks, [main[(k, st)] for k in ks], "s--", color=c, alpha=0.55, lw=1.2,
                label=f"{st} (본 실험, 실행 1회)")
        key = f"{st}|10"
        if key in table:
            ax.errorbar([10 + (1.6 if st == "FT-full" else 1.0)], [table[key]["test_mean"]],
                        yerr=[table[key]["test_se"]], fmt="D", color=c, capsize=4, ms=7,
                        label=f"{st} K=10 (시드 {table[key]['n']}개)")
    ax.set_xticks(ks)
    ax.set_xlabel("클래스당 Train 장수 K")
    ax.set_ylabel("Test 정확도")
    ax.set_title("Linear Probing에 미세 조정과 같은 증강을 넣으면")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    save_figure(fig, "pet_lp_augment")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    setup_style()
    if args.plot_only:
        plot(load_json(NAME)["table"])
        return
    tee = Tee(NAME)
    torch.set_num_threads(8)
    print(f"시드 {SEEDS}, 계획 {len(plan())}회 실행. 표본은 본 실험과 같다(seed 42).")
    runs, t0 = [], time.time()
    for k, st, s in plan():
        print(f"[seed {s}]", end="")
        r, *_ = tl.run(k, st, seed=s)
        runs.append({key: r[key] for key in ("k", "strategy", "seed", "best_epoch", "epochs", "seconds", "best")})
        table, diffs = summarize(runs)
        save_json({"seeds": list(SEEDS), "runs": runs, "table": table, "diffs": diffs}, NAME)  # 중간 저장
    print(f"\n전체 {time.time() - t0:.0f}초")
    table, diffs = summarize(runs)
    report(table, diffs)
    plot(table)
    tee.close()


if __name__ == "__main__":
    main()
