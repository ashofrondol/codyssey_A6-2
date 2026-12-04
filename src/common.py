"""두 트랙이 함께 쓰는 도구: 경로, 시드 고정, 로그 기록, 그림 설정과 저장.

계산 로직은 담지 않는다. 실험 스크립트가 같은 폴더 규칙과 같은 그림 모양을 쓰게 하려고
한곳에 모았다.
"""

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"  # 숫자 결과(JSON, CSV). 리포트의 표는 여기서 만든다

SEED = 42

BLUE, RED, GREEN, ORANGE, GRAY = "#378ADD", "#E24B4A", "#1D9E75", "#BA7517", "#888780"
PURPLE, PINK, TEAL = "#7F77DD", "#D4537E", "#2BA6A0"


def set_seed(seed=SEED):
    """Python, NumPy, PyTorch의 난수를 한 번에 고정한다.

    같은 시드면 같은 Few-shot 표본, 같은 초기 가중치, 같은 미니배치 순서가 나온다.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


class Tee:
    """print 출력을 화면과 logs/<name>.log 파일에 동시에 쓴다."""

    def __init__(self, name):
        LOGS.mkdir(exist_ok=True)
        self.path = LOGS / f"{name}.log"
        self.file = open(self.path, "w", encoding="utf-8")
        self.stdout = sys.stdout
        sys.stdout = self
        print(f"# {name} 실행 시각: {datetime.now():%Y-%m-%d %H:%M:%S}")

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        sys.stdout = self.stdout
        self.file.close()


def setup_style():
    """설치된 한글 글꼴(macOS AppleGothic 우선)을 Matplotlib 기본 글꼴로 지정한다.

    axes.unicode_minus=False: 한글 글꼴에 없는 수식용 마이너스(U+2212) 대신 '-'를 쓴다.
    """
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (f for f in ("AppleGothic", "NanumGothic", "Malgun Gothic") if f in installed),
        "DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "font.family": font,
            "axes.unicode_minus": False,
            "mathtext.fontset": "dejavusans",
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def save_figure(fig, name):
    """그림을 figures/<name>.png로 저장하고 경로를 돌려준다."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[그림 저장] {path.relative_to(ROOT)}")
    return path


def save_json(obj, name):
    """숫자 결과를 results/<name>.json으로 저장한다."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[결과 저장] {path.relative_to(ROOT)}")
    return path


def load_json(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
