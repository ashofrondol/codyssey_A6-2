"""트랙 A: ImageNet으로 사전 학습된 ResNet18로 고양이 6품종 Few-shot 분류.

비교하는 학습 범위(Layer Freezing Strategy)
- LP        : Linear Probing. 몸통(합성곱 층)은 모두 얼리고 마지막 분류기(fc)만 학습
- FT-layer4 : 마지막 블록(layer4)과 fc만 학습, 앞쪽 층은 얼림(부분 미세 조정)
- FT-full   : 모든 층을 작은 학습률로 다시 학습(전체 미세 조정)
- Scratch   : 사전 학습 없이 무작위 가중치에서 전체 학습(전이 학습의 이점을 재는 기준)

클래스당 Train 장수 K = 5, 10, 20, 40 (모두 50장 미만)마다 위 전략을 돌려,
"데이터가 적을수록 어디까지 얼리는 것이 좋은가"를 확인한다.

실행: uv run python src/track_a/transfer_learning.py         (전체 실험, Intel i9 CPU에서 약 1시간)
      uv run python src/track_a/transfer_learning.py --quick (K=10 LP만, 동작 확인용)
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import (
    BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, RESULTS, Tee, save_figure, save_json, set_seed,
    setup_style,
)
from track_a.pet_data import CLASSES, KOREAN, PetDataset, eval_transform, make_splits, train_transform

SHOTS = (5, 10, 20, 40)
MAIN_K = 40  # 오차 분석에 쓰는 기본 설정
STRATEGIES = {
    #   cut: 얼린 앞부분(prefix)과 학습하는 뒷부분(suffix)을 나누는 위치 (LAYERS의 번호)
    "LP": dict(cut=10, lr=(0.0, 3e-3), epochs=60, pretrained=True),
    "FT-layer4": dict(cut=7, lr=(3e-4, 3e-3), epochs=20, pretrained=True),
    "FT-full": dict(cut=0, lr=(1e-4, 3e-3), epochs=20, pretrained=True),
    "Scratch": dict(cut=0, lr=(1e-3, 1e-3), epochs=40, pretrained=False),
}
LAYERS = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "flatten", "fc"]
_FEATURE_CACHE = {}  # (cut, 파일 경로) → 얼린 앞부분의 출력. 얼린 층은 바뀌지 않으므로 한 번만 계산한다


def _base(size):
    """size×size로 자르기 전에 캐시해 둘 짧은 변 길이 (224 → 256)."""
    return round(size * 256 / 224)


def build_model(strategy, n_classes=len(CLASSES)):
    """ResNet18을 (얼린 앞부분 prefix, 학습할 뒷부분 suffix)로 나눠 돌려준다.

    - 마지막 fc(ImageNet 1000개 클래스)는 6품종용 새 fc로 바꾼다.
    - LP는 fc만, FT-layer4는 layer4부터, FT-full과 Scratch는 처음부터 학습한다.
    - 얼린 앞부분은 항상 평가 모드(eval)로 둔다. BatchNorm이 작은 배치 통계로 ImageNet 통계를
      덮어쓰지 않게 하기 위해서다.
    """
    cfg = STRATEGIES[strategy]
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if cfg["pretrained"] else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    model.flatten = nn.Flatten()
    mods = [getattr(model, name) for name in LAYERS]
    prefix, suffix = nn.Sequential(*mods[: cfg["cut"]]), nn.Sequential(*mods[cfg["cut"] :])
    for p in prefix.parameters():
        p.requires_grad = False
    prefix.eval()
    return prefix, suffix


def cached_prefix(prefix, cut, items, size=224):
    """평가용 변환(증강 없음)을 거친 사진을 얼린 앞부분에 통과시킨 결과를 캐시에서 꺼낸다."""
    missing = [it for it in items if (cut, size, it[0]) not in _FEATURE_CACHE]
    if missing:
        loader = DataLoader(PetDataset(missing, eval_transform(size), base=_base(size)), batch_size=64)
        outs = []
        with torch.no_grad():
            for x, _ in loader:
                outs.append(prefix(x) if cut else x)
        for it, f in zip(missing, torch.cat(outs)):
            _FEATURE_CACHE[(cut, size, it[0])] = f
    x = torch.stack([_FEATURE_CACHE[(cut, size, it[0])] for it in items])
    y = torch.tensor([it[1] for it in items])
    return torch.utils.data.TensorDataset(x, y)


def evaluate(suffix, loader, loss_fn):
    """평균 Loss, 정확도, 각 사진의 확률을 돌려준다. loader는 얼린 앞부분을 이미 거친 입력을 준다."""
    suffix.eval()
    total, correct, probs, labels = 0.0, 0, [], []
    with torch.no_grad():
        for x, y in loader:
            out = suffix(x)
            total += loss_fn(out, y).item() * len(y)
            p = out.softmax(1)
            correct += (p.argmax(1) == y).sum().item()
            probs.append(p)
            labels.append(y)
    n = len(loader.dataset)
    return total / n, correct / n, torch.cat(probs).numpy(), torch.cat(labels).numpy()


def run(k, strategy, seed=42, extra_aug=None, epochs=None, tag=None, size=224, scale=(0.5, 1.0), post_aug=None):
    """한 설정(K, 전략)을 학습하고 Train/Validation Loss 곡선과 Test 결과를 돌려준다.

    - LP: 얼린 몸통이 만든 512차원 특징(증강 없음)으로 fc만 학습한다(고전적인 Linear Probing).
    - 나머지: 매 미니배치마다 증강한 사진을 얼린 앞부분(no_grad) → 학습하는 뒷부분 순서로 통과시킨다.
    매 epoch 끝에 Train(증강 없이, 평가 모드)과 Validation의 Loss·정확도를 잰다.
    Validation Loss가 가장 낮았던 epoch의 가중치로 되돌린 뒤 Test를 딱 한 번 평가한다.
    """
    set_seed(seed)
    splits = make_splits(k, seed=42)  # 표본은 항상 같은 seed로 고정해 전략끼리 같은 사진을 쓴다
    cfg = STRATEGIES[strategy]
    cut = cfg["cut"] if cfg["pretrained"] else -1  # Scratch는 캐시를 쓰지 않는다
    epochs = epochs or cfg["epochs"]
    g = torch.Generator().manual_seed(seed)
    prefix, suffix = build_model(strategy)

    def eval_loader(part):
        if cut > 0:
            return DataLoader(cached_prefix(prefix, cut, splits[part], size), batch_size=256)
        return DataLoader(PetDataset(splits[part], eval_transform(size), base=_base(size)), batch_size=64)

    if strategy == "LP":
        train_loader = DataLoader(cached_prefix(prefix, cut, splits["Train"], size), batch_size=16,
                                  shuffle=True, generator=g)
    else:
        train_loader = DataLoader(PetDataset(splits["Train"], train_transform(extra_aug, size, scale, post_aug), base=_base(size)), batch_size=16,
                                  shuffle=True, generator=g)
    eval_loaders = {part: eval_loader(part) for part in ("Train", "Validation")}
    head = list(suffix[-1].parameters())  # fc
    body = [p for p in suffix[:-1].parameters()]
    groups = [{"params": head, "lr": cfg["lr"][1]}]
    if body:
        groups.append({"params": body, "lr": cfg["lr"][0]})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, best_state, best_epoch = np.inf, None, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        suffix.train()
        for x, y in train_loader:
            if strategy != "LP" and cut > 0:
                with torch.no_grad():
                    x = prefix(x)
            opt.zero_grad()
            loss_fn(suffix(x), y).backward()
            opt.step()
        sched.step()
        tl, ta, _, _ = evaluate(suffix, eval_loaders["Train"], loss_fn)
        vl, va, _, _ = evaluate(suffix, eval_loaders["Validation"], loss_fn)
        for key, v in zip(hist, (tl, vl, ta, va)):
            hist[key].append(v)
        if vl < best:
            best, best_state, best_epoch = vl, copy.deepcopy(suffix.state_dict()), epoch
    suffix.load_state_dict(best_state)
    test_loss, test_acc, probs, labels = evaluate(suffix, eval_loader("Test"), loss_fn)
    i = best_epoch - 1
    res = {
        "k": k, "strategy": strategy, "tag": tag or strategy, "seed": seed, "best_epoch": best_epoch,
        "epochs": epochs, "seconds": round(time.time() - t0, 1), **hist,
        "best": {"train_loss": hist["train_loss"][i], "val_loss": hist["val_loss"][i],
                 "train_acc": hist["train_acc"][i], "val_acc": hist["val_acc"][i],
                 "test_loss": test_loss, "test_acc": test_acc},
        "n_trainable": int(sum(p.numel() for p in suffix.parameters() if p.requires_grad)),
    }
    print(
        f"  K={k:2d} {res['tag']:12s} best epoch {best_epoch:2d}/{epochs}"
        f"  Loss Train {res['best']['train_loss']:.3f} Validation {res['best']['val_loss']:.3f}"
        f"  Acc Train {res['best']['train_acc']:.3f} Validation {res['best']['val_acc']:.3f}"
        f" Test {test_acc:.3f}  ({res['seconds']:.0f}s, 학습 파라미터 {res['n_trainable']:,})"
    )
    model = nn.Sequential(*prefix, *suffix)
    return res, model, splits, probs, labels


def save_predictions(name, splits, probs, labels):
    """Test 사진마다 정답, 예측, 신뢰도를 CSV로 저장한다(오차 분석의 출발점)."""
    import csv

    pred = probs.argmax(1)
    path = RESULTS / f"{name}_test_predictions.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "confidence", "p_true", "correct"])
        for (p, _), y, yhat, pr in zip(splits["Test"], labels, pred, probs):
            w.writerow([f"{p.parent.name}/{p.name}", CLASSES[y], CLASSES[yhat], f"{pr[yhat]:.4f}",
                        f"{pr[y]:.4f}", int(y == yhat)])
    print(f"[예측 저장] {path.relative_to(RESULTS.parent)}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    tee = Tee("transfer_learning_quick" if args.quick else "transfer_learning")
    torch.set_num_threads(8)
    setup_style()
    print(f"클래스(6품종): {', '.join(f'{c}({KOREAN[c]})' for c in CLASSES)}")
    s = make_splits(MAIN_K)
    print(f"분할(K={MAIN_K}): Train {len(s['Train'])}장, Validation {len(s['Validation'])}장, Test {len(s['Test'])}장")

    plan = [(10, "LP")] if args.quick else (
        [(k, st) for st in ("LP", "FT-layer4", "FT-full") for k in SHOTS] + [(10, "Scratch"), (40, "Scratch")]
    )
    results, main_run = [], None
    for k, st in plan:
        res, model, splits, probs, labels = run(k, st)
        results.append(res)
        if k == MAIN_K and st != "Scratch":
            if main_run is None or res["best"]["val_acc"] > main_run[0]["best"]["val_acc"]:
                main_run = (res, model, splits, probs, labels)
    if args.quick:
        tee.close()
        return

    res, model, splits, probs, labels = main_run
    print(f"\nK={MAIN_K}에서 Validation 정확도가 가장 높은 전략: {res['strategy']} → 오차 분석에 사용")
    torch.save(model.state_dict(), RESULTS / "pet_main_model.pt")
    save_predictions("pet_main", splits, probs, labels)
    save_json({"main": {"k": MAIN_K, "strategy": res["strategy"]}, "runs": results}, "transfer_learning")
    plot_loss_curves(results)
    plot_shots(results)
    plot_confusion(probs, labels, f"K={MAIN_K}, {res['strategy']}")
    tee.close()


def plot_loss_curves(results):
    import matplotlib.pyplot as plt

    picks = [(k, st) for k in (10, 40) for st in ("LP", "FT-layer4", "FT-full", "Scratch")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, (k, st) in zip(axes.ravel(), picks):
        r = next(x for x in results if x["k"] == k and x["strategy"] == st)
        ep = np.arange(1, len(r["train_loss"]) + 1)
        ax.plot(ep, r["train_loss"], color=BLUE, label="Train Loss")
        ax.plot(ep, r["val_loss"], color=RED, label="Validation Loss")
        ax.axvline(r["best_epoch"], color=GREEN, ls=":", lw=1)
        b = r["best"]
        ax.set_title(f"K={k}, {st}\nAcc Train {b['train_acc']:.2f} / Validation {b['val_acc']:.2f}", fontsize=9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (Cross-Entropy)")
        ax.legend(fontsize=7)
    fig.suptitle("트랙 A: Train/Validation Loss 곡선 (점선: Validation Loss가 가장 낮은 epoch)", fontsize=12)
    save_figure(fig, "pet_loss_curves")


def plot_shots(results):
    import matplotlib.pyplot as plt

    colors = {"LP": BLUE, "FT-layer4": GREEN, "FT-full": RED, "Scratch": GRAY}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for st, c in colors.items():
        rs = sorted((r for r in results if r["strategy"] == st), key=lambda r: r["k"])
        ks = [r["k"] for r in rs]
        axes[0].plot(ks, [r["best"]["test_acc"] for r in rs], "o-", color=c, label=st)
        axes[1].plot(ks, [r["best"]["train_acc"] - r["best"]["val_acc"] for r in rs], "o-", color=c, label=st)
    axes[0].set_title("클래스당 Train 장수 K에 따른 Test 정확도")
    axes[0].set_ylabel("Test 정확도")
    axes[1].set_title("Train 정확도 - Validation 정확도 (격차가 클수록 과적합)")
    axes[1].set_ylabel("정확도 격차")
    for ax in axes:
        ax.set_xlabel("클래스당 Train 장수 K")
        ax.set_xticks(SHOTS)
        ax.legend(fontsize=8)
    save_figure(fig, "pet_shots_vs_strategy")


def plot_confusion(probs, labels, title):
    import matplotlib.pyplot as plt

    pred = probs.argmax(1)
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    for y, p in zip(labels, pred):
        cm[y, p] += 1
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    names = [KOREAN[c] for c in CLASSES]
    ax.set_xticks(range(n), names, rotation=40, ha="right")
    ax.set_yticks(range(n), names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("예측")
    ax.set_ylabel("실제")
    ax.set_title(f"Test 혼동 행렬 ({title})")
    save_figure(fig, "pet_confusion_matrix")


if __name__ == "__main__":
    main()
