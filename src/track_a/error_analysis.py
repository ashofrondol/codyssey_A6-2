"""트랙 A 오차 분석 2단계: 사람이 채운 reports/error_tags.csv로 통계표와 태그별 갤러리를 만든다.

출력
- results/error_stats.json        : 태그·세부 원인·혼동 쌍·신뢰도 통계
- results/error_tables.md         : reports/error_analysis.md에 그대로 붙이는 표(전체 목록 포함)
- figures/pet_error_gallery.png   : 태그별로 묶은 오분류 사진 (필수 시각화 4)

reports/error_analysis.md는 이 스크립트가 다시 만들지 않는다. 그 안의 통계표는 results/error_tables.md를
옮겨 붙인 것이고, 해석 문장은 사람이 썼다. 태그를 고치면 표를 다시 옮기고 해석 숫자를 손으로 고친다.

실행: uv run python src/track_a/error_analysis.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import FIGURES, REPORTS, RESULTS, save_figure, save_json, setup_style
from track_a.pet_data import KOREAN, PET_DIR

CATEGORIES = ["데이터 품질", "배경/잡음", "클래스 유사성", "라벨 오류", "모델 한계"]
DIRECTION = {
    "데이터 품질": "데이터 증강(밝기·흐림)",
    "배경/잡음": "배경 제거/증강(Random Erasing, 자르기)",
    "클래스 유사성": "특징 학습 강화(더 깊은 층까지 미세 조정, 고해상도)",
    "라벨 오류": "데이터 정제(라벨 재확인)",
    "모델 한계": "모델 구조 변경·보정(더 큰 모델, 확률 보정)",
}


def load_tags():
    with open(REPORTS / "error_tags.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [r["no"] for r in rows if r["tag"] not in CATEGORIES]
    assert not missing, f"태그가 비었거나 카테고리 밖인 행: {missing}"
    return rows


def stats(rows):
    n = len(rows)
    cat = Counter(r["tag"] for r in rows)
    sub = Counter((r["tag"], r["subtag"]) for r in rows)
    pairs = Counter((r["true"], r["pred"]) for r in rows)
    conf = {c: [float(r["confidence"]) for r in rows if r["tag"] == c] for c in CATEGORIES}
    return {
        "n": n,
        "category": {c: cat.get(c, 0) for c in CATEGORIES},
        "subtag": [{"tag": t, "subtag": s, "count": k} for (t, s), k in sub.most_common()],
        "pairs": [{"true": a, "pred": b, "count": k} for (a, b), k in pairs.most_common()],
        "confidence_mean": {c: (float(np.mean(v)) if v else None) for c, v in conf.items()},
        "high_conf_errors": sum(float(r["confidence"]) >= 0.9 for r in rows),
    }


def tables(rows, st):
    n = st["n"]
    lines = ["#### 카테고리별 통계", "", "| 태그 카테고리 | 건수 | 비율 | 평균 신뢰도 | 개선 방향 |", "|---|---|---|---|---|"]
    for c in sorted(CATEGORIES, key=lambda c: -st["category"][c]):
        k = st["category"][c]
        m = st["confidence_mean"][c]
        lines.append(f"| {c} | {k} | {k / n * 100:.1f}% | {m:.2f} | {DIRECTION[c]} |" if k else f"| {c} | 0 | 0.0% | - | {DIRECTION[c]} |")
    lines.append(f"| **합계** | **{n}** | 100% | | |")
    lines += ["", "#### 세부 원인별 통계", "", "| 카테고리 | 세부 원인 | 건수 |", "|---|---|---|"]
    lines += [f"| {d['tag']} | {d['subtag']} | {d['count']} |" for d in st["subtag"]]
    lines += ["", "#### 자주 헷갈린 품종 쌍 (실제 → 예측)", "", "| 실제 | 예측 | 건수 |", "|---|---|---|"]
    lines += [f"| {KOREAN[d['true']]} | {KOREAN[d['pred']]} | {d['count']} |" for d in st["pairs"]]
    lines += ["", "#### 오분류 전체 목록", "",
              "| 번호 | 파일명 | 실제 → 예측 | 신뢰도 | 실패 원인 태그 | 세부 원인 | 관찰 메모 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['no']} | {r['file'].split('/')[1]} | {KOREAN[r['true']]} → {KOREAN[r['pred']]} |"
            f" {float(r['confidence']):.2f} | {r['tag']} | {r['subtag']} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def gallery(rows, per_tag=6):
    import matplotlib.pyplot as plt

    cats = [c for c in CATEGORIES if any(r["tag"] == c for r in rows)]
    fig, axes = plt.subplots(len(cats), per_tag, figsize=(2.6 * per_tag, 2.9 * len(cats)))
    axes = np.atleast_2d(axes)
    for i, c in enumerate(cats):
        picks = [r for r in rows if r["tag"] == c][:per_tag]  # 신뢰도 높은 순(번호 순)
        for j in range(per_tag):
            ax = axes[i, j]
            ax.axis("off")
            if j >= len(picks):
                continue
            r = picks[j]
            img = Image.open(PET_DIR / "test" / r["file"]).convert("RGB")
            img.thumbnail((300, 300))
            ax.imshow(img)
            ax.set_title(f"#{r['no']} {KOREAN[r['true']]}→{KOREAN[r['pred']]} ({float(r['confidence']):.2f})\n{r['subtag']}",
                         fontsize=8)
        n_c = sum(r["tag"] == c for r in rows)
        axes[i, 0].text(-0.08, 0.5, f"{c}\n({n_c}건)", transform=axes[i, 0].transAxes, ha="right",
                        va="center", fontsize=11)
    fig.suptitle("트랙 A: 태그별 오분류 이미지 갤러리 (실제→예측, 신뢰도)\n"
                 "사진: Oxford-IIIT Pet (Parkhi et al., 2012), CC BY-SA 4.0", fontsize=11, y=1.02)
    save_figure(fig, "pet_error_gallery")


def main():
    setup_style()
    rows = load_tags()
    st = stats(rows)
    save_json(st, "error_stats")
    (RESULTS / "error_tables.md").write_text(tables(rows, st), encoding="utf-8")
    print(f"오분류 {st['n']}건 태깅 완료")
    for c, k in st["category"].items():
        print(f"  {c:8s} {k:3d}건 ({k / st['n'] * 100:.1f}%)")
    print(f"  신뢰도 0.9 이상으로 틀린 사진: {st['high_conf_errors']}건")
    gallery(rows)


if __name__ == "__main__":
    main()
