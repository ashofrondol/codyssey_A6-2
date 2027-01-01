"""규제 종류·세기 비교 실험 (트랙 A, Linear Probing 분류기).

왜 이 설정인가
- 얼린 ResNet18이 만든 512차원 특징 위에 분류기(fc 512→6)만 학습하는 LP는 한 번 학습이 1초 안팎이라,
  CPU에서도 규제 7종 × 세기 3개 × 시드 5개 × K 2개(10장, 40장)를 모두 돌릴 수 있다.
- 기존 실험에서 LP는 Train 정확도 1.000, Validation 0.80~0.87로 과적합(High Variance)이 뚜렷하다.

규칙
- Train/Validation/Test 분할은 기존과 같다(make_splits, seed 42). 시드(0~4)는 가중치 초기값·미니배치 순서·Dropout·증강 선택만 바꾼다.
- 세기는 Validation 정확도의 시드 평균으로 고른다. Test는 고른 뒤 비교에만 쓴다.
- "조기 종료"만 Validation Loss가 가장 낮은 epoch의 가중치를 쓰고, 나머지는 모두 마지막(60번째) epoch를 쓴다.
  그래야 각 규제의 효과가 조기 종료와 섞이지 않는다.
- 기존 실험의 숫자(logs/transfer_learning.log 등)는 바꾸지 않는다. 결과는 새 로그·그림에만 쓴다.

실행: uv run python src/experiments/experiment_regularization.py   (Intel i9 CPU에서 약 5분, 대부분 증강 특징 계산)
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, TEAL, Tee, save_figure, save_json, setup_style
from track_a.pet_data import PetDataset, train_transform
from track_a.transfer_learning import build_model, cached_prefix
from track_a.pet_data import make_splits

SEEDS = (0, 1, 2, 3, 4)
EPOCHS, BATCH, LR = 60, 16, 3e-3
N_AUG = 10  # 학습 사진 한 장당 미리 만들어 둘 증강 사진 수
CONFIGS = {  # 이름: [(세기 표기, 설정)]
    "없음": [("-", {})],
    "L2 (Adam)": [(f"{v:g}", {"l2": v}) for v in (1e-3, 1e-2, 1e-1)],
    "AdamW": [(f"{v:g}", {"adamw": v}) for v in (0.1, 1.0, 10.0)],
    "Dropout": [(f"{v:g}", {"dropout": v}) for v in (0.2, 0.5, 0.8)],
    "Label smoothing": [(f"{v:g}", {"smoothing": v}) for v in (0.05, 0.1, 0.2)],
    "조기 종료": [("-", {"early_stop": True})],
    "데이터 증강": [(f"{N_AUG}장", {"augment": True})],
}


def features(k_max=40):
    """얼린 ResNet18 몸통(LP의 prefix)으로 Train(원본 + 증강)·Validation·Test 특징을 만든다."""
    splits = make_splits(k_max, seed=42)
    prefix, _ = build_model("LP")
    cut = 10
    feats = {}
    for part in ("Train", "Validation", "Test"):
        ds = cached_prefix(prefix, cut, splits[part])
        feats[part] = (ds.tensors[0], ds.tensors[1])
    torch.manual_seed(1234)  # 증강 사진은 한 번만 만들고 모든 시드가 같은 것을 쓴다
    loader = DataLoader(PetDataset(splits["Train"], train_transform()), batch_size=64)
    aug = []
    with torch.no_grad():
        for _ in range(N_AUG):
            aug.append(torch.cat([prefix(x) for x, _ in loader]))
    feats["TrainAug"] = torch.stack(aug, 1)  # (사진 수, N_AUG, 512)
    # 클래스마다 앞 K장이 K장 Train이다(make_splits가 K에 상관없이 같은 순서로 뽑는다)
    labels = feats["Train"][1].numpy()
    order = {}
    for k in (10, 40):
        idx = np.concatenate([np.where(labels == c)[0][:k] for c in range(6)])
        order[k] = torch.from_numpy(idx)
    return feats, order


def run(feats, idx, cfg, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xtr, ytr = feats["Train"][0][idx], feats["Train"][1][idx]
    Xaug = feats["TrainAug"][idx]
    Xva, yva = feats["Validation"]
    Xte, yte = feats["Test"]
    model = nn.Sequential(nn.Dropout(cfg.get("dropout", 0.0)), nn.Linear(512, 6))
    if "adamw" in cfg:
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=cfg["adamw"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=cfg.get("l2", 0.0))
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.get("smoothing", 0.0))
    eval_loss_fn = nn.CrossEntropyLoss()

    def evaluate(X, y):
        model.eval()
        with torch.no_grad():
            out = model(X)
            return eval_loss_fn(out, y).item(), (out.argmax(1) == y).float().mean().item()

    hist = {"val_loss": [], "val_acc": []}
    best = (np.inf, None, 0)
    n = len(idx)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        if cfg.get("augment"):  # 매 epoch 사진마다 증강본 10장 중 하나를 무작위로 고른다
            pick = torch.randint(0, N_AUG, (n,), generator=g)
            X_epoch = Xaug[torch.arange(n), pick]
        else:
            X_epoch = Xtr
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            b = perm[i : i + BATCH]
            opt.zero_grad()
            train_loss_fn(model(X_epoch[b]), ytr[b]).backward()
            opt.step()
        vl, va = evaluate(Xva, yva)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, epoch)
    if cfg.get("early_stop"):
        model.load_state_dict(best[1])
        used_epoch = best[2]
    else:
        used_epoch = EPOCHS
    tl, ta = evaluate(Xtr, ytr)
    vl, va = evaluate(Xva, yva)
    te_l, te_a = evaluate(Xte, yte)
    w_norm = model[1].weight.norm().item()
    return dict(train_acc=ta, val_acc=va, val_loss=vl, test_acc=te_a, test_loss=te_l, epoch=used_epoch,
                w_norm=w_norm, curve=hist)


def summarize(rows):
    a = np.array(rows)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))


def main():
    tee = Tee("experiment_regularization")
    setup_style()
    torch.set_num_threads(8)
    print("특징 계산 중 (얼린 ResNet18, Train 240장 × 증강 10장 + Validation 300장 + Test 597장)")
    feats, order = features()
    n_test = len(feats["Test"][1])
    results = {}
    for k in (10, 40):
        print(f"\n===== K = {k} (Train {6 * k}장) =====")
        print(f"{'규제':16s} {'세기':>6s} {'Validation':>16s} {'Test':>16s} {'Train':>7s} {'epoch':>6s} {'|W|':>6s}")
        res_k = {}
        base_test = None
        for name, options in CONFIGS.items():
            res_k[name] = {}
            for label, cfg in options:
                runs = [run(feats, order[k], cfg, s) for s in SEEDS]
                summ = {key: summarize([r[key] for r in runs]) for key in ("val_acc", "test_acc", "train_acc", "w_norm", "epoch")}
                summ["test_by_seed"] = [r["test_acc"] for r in runs]
                summ["val_by_seed"] = [r["val_acc"] for r in runs]
                summ["curve_seed0"] = runs[0]["curve"]["val_loss"]
                res_k[name][label] = summ
                print(f"{name:16s} {label:>6s} {summ['val_acc'][0]:.4f}±{summ['val_acc'][1]:.4f} "
                      f"{summ['test_acc'][0]:.4f}±{summ['test_acc'][1]:.4f} {summ['train_acc'][0]:7.3f} "
                      f"{summ['epoch'][0]:6.1f} {summ['w_norm'][0]:6.2f}")
        # 규제마다 Validation 평균이 가장 높은 세기를 고른다
        chosen = {}
        base = res_k["없음"]["-"]
        for name, by in res_k.items():
            label = max(by, key=lambda lb: by[lb]["val_acc"][0])
            s = by[label]
            diff = np.array(s["test_by_seed"]) - np.array(base["test_by_seed"])
            chosen[name] = dict(label=label, val=s["val_acc"], test=s["test_acc"], train=s["train_acc"],
                                diff=(float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))),
                                epoch=s["epoch"], w_norm=s["w_norm"])
        print(f"\nK = {k}: Validation으로 고른 세기와 Test (시드 {len(SEEDS)}개 평균 ± 표준오차)")
        for name, c in chosen.items():
            print(f"  {name:16s} {c['label']:>6s}  Validation {c['val'][0]:.4f}  Test {c['test'][0]:.4f} ± {c['test'][1]:.4f}"
                  f"  없음 대비 {c['diff'][0] * 100:+.2f}%p ± {c['diff'][1] * 100:.2f}  Train {c['train'][0]:.3f}")
        p = chosen["없음"]["test"][0]
        print(f"  참고: Test {n_test}장 한 번의 정확도 {p:.3f}는 사진 표본 때문에 ±{np.sqrt(p * (1 - p) / n_test) * 100:.2f}%p쯤 흔들린다"
              " (이항 표준오차, 위 ±는 시드에 따른 흔들림만 잰 것)")
        results[k] = {"all": res_k, "chosen": chosen}
    save_json({str(k): v for k, v in results.items()}, "experiment_regularization")
    plot(results)
    tee.close()


def plot(results):
    import matplotlib.pyplot as plt

    names = list(CONFIGS)
    colors = [GRAY, BLUE, PURPLE, ORANGE, TEAL, GREEN, RED]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, k in zip(axes[:2], (10, 40)):
        ch = results[k]["chosen"]
        x = np.arange(len(names))
        means = [ch[n]["test"][0] for n in names]
        ses = [ch[n]["test"][1] for n in names]
        ax.bar(x, means, yerr=ses, capsize=3, color=colors)
        for xi, n in zip(x, names):
            ax.text(xi, ch[n]["test"][0] + ch[n]["test"][1] + 0.002, f"{ch[n]['test'][0]:.3f}\n({ch[n]['label']})",
                    ha="center", va="bottom", fontsize=7.5)
        ax.axhline(ch["없음"]["test"][0], color=GRAY, ls="--", lw=1)
        ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8.5)
        lo = min(means) - 0.04
        ax.set_ylim(lo, max(means) + 0.04)
        ax.set_ylabel("Test 정확도 (시드 5개 평균 ± 표준오차)")
        ax.set_title(f"K = {k} (Train {6 * k}장): Validation으로 고른 세기")
    ax = axes[2]
    by = results[10]["all"]
    for (name, label), c in zip([("없음", "-"), ("L2 (Adam)", results[10]["chosen"]["L2 (Adam)"]["label"]),
                                 ("Dropout", results[10]["chosen"]["Dropout"]["label"]),
                                 ("데이터 증강", f"{N_AUG}장")], (GRAY, BLUE, ORANGE, RED)):
        curve = by[name][label]["curve_seed0"]
        ax.plot(np.arange(1, len(curve) + 1), curve, color=c, label=f"{name} {label if label != '-' else ''}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss (seed 0)")
    ax.set_title("K = 10: Validation Loss 곡선")
    ax.legend(fontsize=8)
    fig.suptitle("규제 종류별 비교 (트랙 A Linear Probing, 얼린 ResNet18 특징 + fc 512→6, 60 epoch)", fontsize=12)
    save_figure(fig, "reg_comparison")


if __name__ == "__main__":
    main()
