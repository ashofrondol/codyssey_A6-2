"""improve_pet.py의 "기준"과 "고른 처방"을 시드 43, 44로 더 돌려 차이가 우연인지 확인한다.

같은 설정을 다시 돌려도 CPU 멀티스레드 합성곱의 계산 순서가 조금씩 달라 결과가 흔들린다.
특히 Validation Loss 곡선이 출렁이면 "최저 epoch"가 바뀌어 Test 정확도가 몇 %p씩 달라진다.
그래서 처방의 효과는 시드 3개(42, 43, 44) 평균으로 판단한다.

실행: uv run python src/track_a/improve_pet_seeds.py   (improve_pet.py 다음에 실행)
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import Tee, load_json, save_json
from track_a.improve_pet import VARIANTS
from track_a.transfer_learning import MAIN_K, run


def main():
    tee = Tee("improve_pet_seeds")
    torch.set_num_threads(8)
    strategy = load_json("transfer_learning")["main"]["strategy"]
    first = load_json("improve_pet")
    base_tag, chosen = list(VARIANTS)[0], first["chosen"]
    out = {}
    for tag in dict.fromkeys([base_tag, chosen]):
        r42 = next(r for r in first["runs"] if r["tag"] == tag)
        rows = [{"seed": 42, "val_acc": r42["val_acc"], "test_acc": r42["test_acc"]}]
        for seed in (43, 44):
            res, *_ = run(MAIN_K, strategy, seed=seed, tag=f"{tag} s{seed}", **VARIANTS[tag])
            rows.append({"seed": seed, "val_acc": res["best"]["val_acc"], "test_acc": res["best"]["test_acc"]})
        v = np.array([r["val_acc"] for r in rows])
        t = np.array([r["test_acc"] for r in rows])
        out[tag] = {"runs": rows, "val_mean": float(v.mean()), "val_std": float(v.std()),
                    "test_mean": float(t.mean()), "test_std": float(t.std())}
    print("\n시드 42, 43, 44 평균 ± 표준편차")
    for tag, d in out.items():
        print(f"  {tag:22s} Validation {d['val_mean']:.3f} ± {d['val_std']:.3f}   Test {d['test_mean']:.3f} ± {d['test_std']:.3f}"
              f"   (시드별 Test {', '.join(f'{r['test_acc']:.3f}' for r in d['runs'])})")
    if chosen != base_tag:
        diff = out[chosen]["test_mean"] - out[base_tag]["test_mean"]
        print(f"  평균 Test 차이: {diff * 100:+.1f}%p")
    save_json({"base": base_tag, "chosen": chosen, "results": out}, "improve_pet_seeds")
    tee.close()


if __name__ == "__main__":
    main()
