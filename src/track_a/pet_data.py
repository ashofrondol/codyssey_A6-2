"""트랙 A 데이터 준비: Oxford-IIIT Pet에서 고양이 6품종만 골라 Few-shot Train/Validation/Test를 만든다.

데이터
- Oxford-IIIT Pet (CC BY-SA 4.0). 원본 서버가 매우 느려서(약 70KB/s) 같은 데이터를 Hugging Face
  `timm/oxford-iiit-pet`의 parquet 파일(공식 trainval/test 분할 그대로)로 받는다.
- 명세 가이드처럼 필요한 클래스만 골라 data/pets/에 jpg로 꺼내 쓴다.

고른 6품종: 생김새가 비슷한 짝 3쌍을 일부러 넣어 "클래스 유사성" 오분류를 관찰한다.
- 점무늬 단모: bengal ↔ egyptian_mau
- 포인트 무늬 장모: birman ↔ ragdoll
- 회색 단모: british_shorthair ↔ russian_blue

분할 (클래스마다, seed 고정)
- 공식 trainval(품종당 약 100장)을 섞어 앞 50장은 Validation(모든 실험 공통),
  나머지에서 앞 K장을 Train으로 쓴다(K < 50, Few-shot). K가 작은 Train은 큰 Train의 부분집합이다.
- 공식 test(품종당 약 100장)는 전부 Test로 쓴다. 학습과 모델 선택에는 쓰지 않는다.
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/를 찾는 길에 넣는다
from common import DATA, RESULTS, SEED

CLASSES = ["bengal", "egyptian_mau", "birman", "ragdoll", "british_shorthair", "russian_blue"]
KOREAN = {
    "bengal": "벵갈", "egyptian_mau": "이집션마우", "birman": "버만", "ragdoll": "랙돌",
    "british_shorthair": "브리티시쇼트헤어", "russian_blue": "러시안블루",
}
HF_DIR = DATA / "oxford-iiit-pet-hf"
PET_DIR = DATA / "pets"
HF_URL = "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/{split}-00000-of-00001.parquet"
VAL_PER_CLASS = 50

# 사전 학습 모델(ImageNet)의 입력 규격: 224×224 RGB, ImageNet 평균·표준편차로 정규화
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def prepare():
    """parquet에서 6품종 이미지만 data/pets/{trainval,test}/{품종}/{image_id}.jpg로 꺼낸다."""
    if PET_DIR.exists() and any(PET_DIR.rglob("*.jpg")):
        return
    import pyarrow.parquet as pq
    import urllib.request

    HF_DIR.mkdir(parents=True, exist_ok=True)
    for hf_split, our_split in (("train", "trainval"), ("test", "test")):
        path = HF_DIR / f"{hf_split}.parquet"
        if not path.exists():
            urllib.request.urlretrieve(HF_URL.format(split=hf_split), path)
        table = pq.read_table(path)
        labels = table.column("label").to_pylist()
        ids = table.column("image_id").to_pylist()
        images = table.column("image")
        all_names = _hf_label_names()
        for i, (lab, iid) in enumerate(zip(labels, ids)):
            name = all_names[lab]
            if name not in CLASSES:
                continue
            out = PET_DIR / our_split / name / f"{iid}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(io.BytesIO(images[i].as_py()["bytes"])).convert("RGB")
            img.save(out, quality=95)


def _hf_label_names():
    """Hugging Face 판의 라벨 번호(0~36) → 품종 이름. 공식 목록을 알파벳 순으로 정렬한 순서다."""
    return [
        "abyssinian", "american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle",
        "bengal", "birman", "bombay", "boxer", "british_shorthair", "chihuahua", "egyptian_mau",
        "english_cocker_spaniel", "english_setter", "german_shorthaired", "great_pyrenees",
        "havanese", "japanese_chin", "keeshond", "leonberger", "maine_coon", "miniature_pinscher",
        "newfoundland", "persian", "pomeranian", "pug", "ragdoll", "russian_blue", "saint_bernard",
        "samoyed", "scottish_terrier", "shiba_inu", "siamese", "sphynx",
        "staffordshire_bull_terrier", "wheaten_terrier", "yorkshire_terrier",
    ]


def make_splits(k, seed=SEED):
    """클래스당 K장 Train, 50장 Validation, 공식 test 전체 Test 목록을 만든다.

    Returns:
        {"Train": [(경로, 라벨)], "Validation": [...], "Test": [...]}. 목록은 results/에도 저장한다.
    """
    assert k < 50, "명세: 클래스당 50장 미만"
    prepare()
    rng = np.random.default_rng(seed)
    splits = {"Train": [], "Validation": [], "Test": []}
    for label, name in enumerate(CLASSES):
        files = sorted((PET_DIR / "trainval" / name).glob("*.jpg"))
        order = rng.permutation(len(files))
        files = [files[i] for i in order]
        splits["Validation"] += [(f, label) for f in files[:VAL_PER_CLASS]]
        pool = files[VAL_PER_CLASS:]
        assert len(pool) >= k, f"{name}: Train 후보가 {len(pool)}장뿐"
        splits["Train"] += [(f, label) for f in pool[:k]]
        splits["Test"] += [(f, label) for f in sorted((PET_DIR / "test" / name).glob("*.jpg"))]
    # 같은 사진이 두 구간에 들어가지 않았는지 확인(파일 이름 기준)
    names = {part: {p.name for p, _ in items} for part, items in splits.items()}
    assert not (names["Train"] & names["Validation"]), "Train과 Validation이 겹친다"
    assert not (names["Train"] & names["Test"]) and not (names["Validation"] & names["Test"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"pet_split_k{k}.json").write_text(
        json.dumps({part: [f"{p.parent.name}/{p.name}" for p, _ in items] for part, items in splits.items()},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return splits


def eval_transform(size=224):
    """평가용: 짧은 변을 size×256/224(224면 256)로 줄이고 가운데 size×size를 잘라 ImageNet 통계로 정규화."""
    return transforms.Compose([
        transforms.Resize(round(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(extra=None, size=224, scale=(0.5, 1.0), post=None):
    """학습용: 무작위로 잘라 size로 맞추고 좌우 뒤집기.

    extra: 텐서로 바꾸기 전에 넣는 추가 증강(예: 밝기·대비 ColorJitter)
    post : 텐서로 바꾼 뒤 넣는 증강(예: RandomErasing은 텐서에만 적용된다)
    """
    ops = [transforms.RandomResizedCrop(size, scale=scale), transforms.RandomHorizontalFlip()]
    ops += extra or []
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    ops += post or []
    return transforms.Compose(ops)


class PetDataset(Dataset):
    """(경로, 라벨) 목록을 받아 이미지를 읽는다. 짧은 변을 base(기본 256)로 줄인 사진을 메모리에
    캐시해 epoch마다 jpg를 다시 풀지 않는다."""

    _cache = {}

    def __init__(self, items, transform, base=256):
        self.items, self.transform, self.base = items, transform, base

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        key = (path, self.base)
        if key not in self._cache:
            img = Image.open(path).convert("RGB")
            w, h = img.size
            s = self.base / min(w, h)
            self._cache[key] = img.resize((max(self.base, round(w * s)), max(self.base, round(h * s))),
                                          Image.BILINEAR)
        return self.transform(self._cache[key]), label
