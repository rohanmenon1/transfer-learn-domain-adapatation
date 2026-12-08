import os

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import random
import warnings
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import timm
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

warnings.filterwarnings("ignore", message=".*still experimental.*")
try:
    pa.jemalloc_set_decay_ms(0)
except (AttributeError, NotImplementedError, Exception):
    pass

HF_REPO = "wltjr1007/DomainNet"
ROOT = Path(os.environ.get("DOMAINNET_ROOT", "~/stuff/data/domainnet")).expanduser()
DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
NUM_CLASSES = 345
NUM_WORKERS = 0 if os.name == "nt" else 10
BACKBONES = {
    "dinov3": "vit_small_patch16_dinov3.lvd1689m",
    "dino": "vit_small_patch16_224.dino",
    "deit": "deit_small_patch16_224.fb_in1k",
    "resnet": "resnet50.tv_in1k",
    "resnet50": "resnet50.tv_in1k",
    "resnet18": "resnet18.a1_in1k",
    "resnet-18": "resnet18.a1_in1k",
    "resnet10": "resnet10t",
    "resnet10t": "resnet10t",
    "resnet-10": "resnet10t",
}

BICUBIC = T.InterpolationMode.BICUBIC
NORMALIZE = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, (0.5, 1), interpolation=BICUBIC), T.RandomHorizontalFlip(), T.ToTensor(), NORMALIZE])
TEST_TF = T.Compose([T.Resize(256, BICUBIC), T.CenterCrop(224), T.ToTensor(), NORMALIZE])


def open_image(source):
    if isinstance(source, (bytes, bytearray)):
        return Image.open(BytesIO(source))
    if hasattr(source, "as_py"):
        return Image.open(BytesIO(source.as_py()))
    return Image.open(ROOT / source)


def backbone(name, num_classes=0, pretrained=True):
    return timm.create_model(BACKBONES[name], pretrained=pretrained, num_classes=num_classes).cuda()


_PARQUET_FILES = {}


def get_parquet_files(split):
    if split not in _PARQUET_FILES:
        try:
            d = snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=f"data/{split}-*", local_files_only=True)
        except Exception:
            d = snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=f"data/{split}-*")
        _PARQUET_FILES[split] = sorted(str(f) for f in Path(d).glob(f"data/{split}-*.parquet"))
    return _PARQUET_FILES[split]


class DomainNet(Dataset):
    def __init__(self, domain, split, train=False, per_class=0, limit=0, seed=0):
        txt_path = ROOT / f"{domain}_{split}.txt"
        if txt_path.exists():
            lines = txt_path.read_text().split()
            items = [(path, int(label)) for path, label in zip(lines[::2], lines[1::2])]
            if per_class:
                by_class = defaultdict(list)
                for item in items:
                    by_class[item[1]].append(item)
                rng = random.Random(seed)
                items = [x for c in sorted(by_class) for x in (by_class[c] if len(by_class[c]) <= per_class else rng.sample(by_class[c], per_class))]
            if limit:
                items = random.Random(seed).sample(items, limit)
        else:
            files = get_parquet_files(split)
            table = pq.read_table(files, columns=["image", "label"], filters=[("domain", "=", DOMAINS.index(domain))])
            labels = table["label"].to_pylist()
            idx = list(range(len(labels)))
            if per_class:
                by_class = defaultdict(list)
                for i in idx:
                    by_class[labels[i]].append(i)
                rng = random.Random(seed)
                idx = [i for c in sorted(by_class) for i in (by_class[c] if len(by_class[c]) <= per_class else rng.sample(by_class[c], per_class))]
            if limit:
                idx = random.Random(seed).sample(idx, limit)
            images = pc.struct_field(table["image"], "bytes").cast(pa.large_binary())
            if len(idx) < len(labels):
                images = images.take(idx)
            items = [(images[k].as_py(), labels[idx[k]]) for k in range(len(idx))]
        self.items, self.tf = items, TRAIN_TF if train else TEST_TF

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.tf(open_image(path).convert("RGB")), label


def test_loader(domain, limit=0, seed=0):
    return DataLoader(DomainNet(domain, "test", limit=limit, seed=seed), batch_size=256, num_workers=NUM_WORKERS)


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    hits = 0
    for x, y in loader:
        with torch.autocast("cuda", torch.bfloat16):
            hits += (model(x.cuda()).argmax(1).cpu() == y).sum().item()
    model.train()
    return hits / len(loader.dataset)
