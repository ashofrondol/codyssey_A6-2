"""트랙 A 오차 분석 1단계: 오분류된 Test 사진을 뽑아 사람이 보기 쉬운 확인용 시트로 만든다.

1) results/pet_main_test_predictions.csv에서 틀린 사진만 골라 신뢰도 높은 순으로 번호를 매긴다.
2) data/error_review/sheet_XX.png에 번호·정답·예측·신뢰도를 붙여 12장씩 모은다
   (원본 사진을 담으므로 git에서 제외되는 data/에 둔다).
3) reports/error_tags.csv에 태깅할 빈 칸(tag: 5개 카테고리, subtag: 구체적 원인, note: 메모)을 만든다. 사람이 시트를 보며 채운다.
   이미 태그가 있는 파일은 덮어쓰지 않고, 시트의 사진 위에 파란 글씨로 함께 표시한다(검토용).

실행: uv run python src/track_a/error_review.py
"""

import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import DATA, REPORTS, RESULTS
from track_a.pet_data import KOREAN, PET_DIR

TILE, COLS, ROWS = 360, 4, 3
# macOS AppleGothic, Ubuntu NanumGothic(fonts-nanum) 순서로 있는 글꼴 파일을 쓴다
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
FONT_PATH = next((p for p in FONT_CANDIDATES if Path(p).exists()), FONT_CANDIDATES[0])


def load_errors(name="pet_main"):
    with open(RESULTS / f"{name}_test_predictions.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    errors = [r for r in rows if r["correct"] == "0"]
    errors.sort(key=lambda r: -float(r["confidence"]))
    return rows, errors


def tile(path, caption, font, tag_line=""):
    """사진 위에 캡션(번호·정답·예측)을, 태그가 있으면 그 아래 파란 글씨로 태그를 붙인다."""
    head = 66 if tag_line else 44
    img = Image.open(path).convert("RGB")
    img.thumbnail((TILE, TILE - head))
    canvas = Image.new("RGB", (TILE, TILE), "white")
    canvas.paste(img, ((TILE - img.width) // 2, head))
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text((6, 2), caption, fill="black", font=font, spacing=2)
    if tag_line:
        draw.text((6, 44), tag_line, fill=(30, 90, 200), font=font)
    return canvas


def main():
    rows, errors = load_errors()
    print(f"Test {len(rows)}장 중 오분류 {len(errors)}장")
    tags_path = REPORTS / "error_tags.csv"
    old = {}
    if tags_path.exists():  # 이미 태그가 있으면 시트에도 보여 줘서 사람이 사진과 태그를 함께 검토한다
        with open(tags_path, encoding="utf-8") as f:
            old = {r["file"]: r for r in csv.DictReader(f)}
    font = ImageFont.truetype(FONT_PATH, 16)
    out_dir = DATA / "error_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    per = COLS * ROWS
    for s in range(0, len(errors), per):
        sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), "white")
        for j, r in enumerate(errors[s : s + per]):
            no = s + j + 1
            cap = (f"#{no} {r['file'].split('/')[1]}\n"
                   f"{KOREAN[r['true']]} → {KOREAN[r['pred']]} ({float(r['confidence']):.2f})")
            t = old.get(r["file"], {})
            tag_line = f"[{t['tag']}] {t.get('subtag', '')}" if t.get("tag") else ""
            sheet.paste(tile(PET_DIR / "test" / r["file"], cap, font, tag_line),
                        ((j % COLS) * TILE, (j // COLS) * TILE))
        path = out_dir / f"sheet_{s // per + 1:02d}.png"
        sheet.save(path)
        print(f"[시트] {path.relative_to(DATA.parent)}")

    REPORTS.mkdir(exist_ok=True)
    with open(tags_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "file", "true", "pred", "confidence", "p_true", "tag", "subtag", "note"])
        for i, r in enumerate(errors, 1):
            prev = old.get(r["file"], {})
            w.writerow([i, r["file"], r["true"], r["pred"], r["confidence"], r["p_true"],
                        prev.get("tag", ""), prev.get("subtag", ""), prev.get("note", "")])
    print(f"[태그 표] {tags_path.relative_to(REPORTS.parent)}")


if __name__ == "__main__":
    main()
