"""트랙 A 개선: 오차 분석 결과(클래스 유사성 60%)에 맞춘 처방을 적용하고 효과를 잰다.

오차 분석에서 나온 원인과 처방
- 클래스 유사성(56건, 60.2%): 털 무늬, 눈 색, 발끝 흰 장갑처럼 작은 부분이 품종을 가른다.
  → 입력 해상도를 224에서 320으로 올려 작은 무늬를 더 많은 픽셀로 보게 한다(특징 학습 강화).
- 배경/잡음(16.1%)과 데이터 품질(9.7%): 가림, 복잡한 배경, 어두운 조명
  → 강한 증강: 더 작게 자르기(scale 0.25~1), 밝기·대비·채도 흔들기, Random Erasing(사진 일부 지우기)

모든 설정은 K=40, FT-layer4(오차 분석 모델과 같은 전략), seed 42, 20 epoch로 같게 두고
Validation 정확도로 하나를 고른 뒤 Test를 비교한다.

실행: uv run python src/track_a/improve_pet.py   (Intel i9 CPU에서 약 30분)
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, RED, REPORTS, Tee, load_json, save_figure, save_json, setup_style
from track_a.error_analysis import CATEGORIES
from track_a.pet_data import CLASSES
from track_a.transfer_learning import MAIN_K, run, save_predictions

STRONG = dict(
    scale=(0.25, 1.0),
    extra_aug=[transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3)],
    post_aug=[transforms.RandomErasing(p=0.5, scale=(0.02, 0.2))],
)
VARIANTS = {
    "기준 (224)": dict(),
    "고해상도 (320)": dict(size=320),
    "강한 증강 (224)": dict(**STRONG),
    "고해상도 + 강한 증강 (320)": dict(size=320, **STRONG),
}


def main():
    tee = Tee("improve_pet")
    setup_style()
    torch.set_num_threads(8)
    strategy = load_json("transfer_learning")["main"]["strategy"]
    print(f"K={MAIN_K}, {strategy}에 처방을 하나씩 더한다")
    runs, keep = [], {}
    for tag, kw in VARIANTS.items():
        res, model, splits, probs, labels = run(MAIN_K, strategy, tag=tag, **kw)
        b = res["best"]
        runs.append({"tag": tag, "val_acc": b["val_acc"], "val_loss": b["val_loss"], "test_acc": b["test_acc"],
                     "test_errors": int((probs.argmax(1) != labels).sum()), "train_loss": res["train_loss"],
                     "val_loss_curve": res["val_loss"], "best_epoch": res["best_epoch"]})
        keep[tag] = (splits, probs, labels)

    best = max(runs, key=lambda r: (r["val_acc"], -r["val_loss"]))
    base = runs[0]
    print(f"\nValidation 정확도로 고른 설정: {best['tag']}"
          f" (Validation {base['val_acc']:.3f} → {best['val_acc']:.3f},"
          f" Test {base['test_acc']:.3f} → {best['test_acc']:.3f}, {(best['test_acc'] - base['test_acc']) * 100:+.1f}%p,"
          f" 오분류 {base['test_errors']} → {best['test_errors']})")
    splits, probs, labels = keep[best["tag"]]
    save_predictions("pet_improved", splits, probs, labels)

    # 처음 태깅한 오분류 93건이 개선 후 얼마나 맞았는지 태그별로 센다
    with open(REPORTS / "error_tags.csv", encoding="utf-8") as f:
        tagged = {r["file"]: r for r in csv.DictReader(f)}
    pred = probs.argmax(1)
    now_wrong = {f"{p.parent.name}/{p.name}" for (p, _), y, yh in zip(splits["Test"], labels, pred) if y != yh}
    by_tag = {}
    for c in CATEGORIES:
        files = [f for f, r in tagged.items() if r["tag"] == c]
        fixed = sum(f not in now_wrong for f in files)
        by_tag[c] = {"before": len(files), "fixed": fixed, "still_wrong": len(files) - fixed}
    sub = {}
    for f, r in tagged.items():
        d = sub.setdefault(f"{r['tag']} / {r['subtag']}", {"before": 0, "fixed": 0})
        d["before"] += 1
        d["fixed"] += f not in now_wrong
    new_errors = len(now_wrong - set(tagged))
    print("\n처음 오분류된 사진이 개선 후 맞은 수 (태그별)")
    for c, d in by_tag.items():
        print(f"  {c:8s} {d['before']:3d}건 중 {d['fixed']:3d}건 해결")
    print(f"  새로 틀린 사진: {new_errors}건 (처음에는 맞았는데 개선 후 틀림)")
    save_json({"runs": runs, "chosen": best["tag"], "by_tag": by_tag, "by_subtag": sub,
               "new_errors": new_errors}, "improve_pet")
    plot(runs, by_tag, best["tag"], new_errors)
    tee.close()


def plot(runs, by_tag, chosen, new_errors):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    x = np.arange(len(runs))
    ax.bar(x - 0.2, [r["val_acc"] for r in runs], 0.4, color=BLUE, label="Validation 정확도")
    ax.bar(x + 0.2, [r["test_acc"] for r in runs], 0.4, color=RED, label="Test 정확도")
    for xi, r in zip(x, runs):
        ax.text(xi - 0.2, r["val_acc"] + 0.003, f"{r['val_acc']:.3f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, r["test_acc"] + 0.003, f"{r['test_acc']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [r["tag"] + (" ★" if r["tag"] == chosen else "") for r in runs], fontsize=8)
    lo = min(min(r["val_acc"], r["test_acc"]) for r in runs)
    ax.set_ylim(lo - 0.04, 1.0)
    ax.set_ylabel("정확도")
    ax.set_title("처방별 정확도 (★: Validation으로 고른 설정)")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    cats = [c for c in CATEGORIES if by_tag[c]["before"]]
    x = np.arange(len(cats))
    ax.bar(x, [by_tag[c]["before"] for c in cats], color=GRAY, label="처음 오분류")
    ax.bar(x, [by_tag[c]["still_wrong"] for c in cats], color=RED, label=f"{chosen} 후에도 틀림")
    for xi, c in zip(x, cats):
        d = by_tag[c]
        ax.text(xi, d["before"] + 0.8, f"{d['fixed']}/{d['before']} 해결", ha="center", fontsize=8)
    ax.set_xticks(x, cats)
    ax.set_ylabel("사진 수")
    ax.set_title(f"태그별로 해결된 오분류 (새로 틀린 사진 {new_errors}건)")
    ax.legend(fontsize=8)
    fig.suptitle("트랙 A: 오차 분석에 맞춘 처방의 효과 (K=40, Test 597장)", fontsize=12)
    save_figure(fig, "pet_improvement")


if __name__ == "__main__":
    main()
