"""Datasets for cropped word images.

Two on-disk formats are supported, and a data path may point at either one or
at a folder that contains several of them (searched recursively):

* LMDB, in the format of deep-text-recognition-benchmark (Baek et al., ICCV
  2019), which is how MJSynth (90K), SynthText (ST) and the six benchmarks are
  distributed: keys ``num-samples``, ``image-%09d`` and ``label-%09d``, 1-based.
* A folder with ``labels.txt``: one ``<image path>\\t<label>`` per line, with
  image paths relative to the folder.
"""

import io
import os
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import ConcatDataset, Dataset

try:
    import lmdb
except ImportError:  # pragma: no cover
    lmdb = None

LABEL_FILE = "labels.txt"

# LMDB allows one open handle per database per process, so handles are shared.
_LMDB_ENVS = {}


def _open_lmdb(root):
    key = (os.getpid(), os.path.realpath(root))
    env = _LMDB_ENVS.get(key)
    if env is None:
        env = lmdb.open(
            root, readonly=True, lock=False, readahead=False, meminit=False, max_readers=64
        )
        _LMDB_ENVS[key] = env
    return env


class ImageTransform:
    """PIL image -> float tensor (C, H, W) in [-1, 1], resized to the model input."""

    def __init__(self, height=32, width=128, channels=3, augment=False):
        self.height, self.width, self.channels = height, width, channels
        self.augment = augment

    def __call__(self, img):
        img = img.convert("RGB" if self.channels == 3 else "L")
        if self.augment:
            img = self._augment(img)
        img = img.resize((self.width, self.height), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr[None] if arr.ndim == 2 else arr.transpose(2, 0, 1)
        return torch.from_numpy((arr - 0.5) / 0.5)

    @staticmethod
    def _augment(img):
        """Light photometric and geometric jitter."""
        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3))
        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
        if random.random() < 0.3:
            mean = np.asarray(img, dtype=np.float32).mean(axis=(0, 1))
            fill = int(mean) if img.mode == "L" else tuple(int(v) for v in mean)
            img = img.rotate(random.uniform(-5, 5), resample=Image.BILINEAR, fillcolor=fill)
        return img


class LmdbDataset(Dataset):
    def __init__(self, root, tokenizer, transform, filter_labels=True):
        if lmdb is None:
            raise ImportError("pip install lmdb to read LMDB datasets")
        self.root, self.transform = root, transform
        with _open_lmdb(root).begin() as txn:
            total = int(txn.get(b"num-samples"))
            if filter_labels:
                # Keep labels the model can learn: in the charset and not too long.
                self.indices = [
                    i
                    for i in range(1, total + 1)
                    if tokenizer.is_valid(txn.get(b"label-%09d" % i).decode("utf-8"))
                ]
            else:
                self.indices = list(range(1, total + 1))
        self.skipped = total - len(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        # Each DataLoader worker process opens its own handle on first use.
        with _open_lmdb(self.root).begin() as txn:
            label = txn.get(b"label-%09d" % idx).decode("utf-8")
            buf = txn.get(b"image-%09d" % idx)
        try:
            img = Image.open(io.BytesIO(buf))
            img.load()
        except Exception:
            # A few images in the public LMDBs are corrupt; use the next sample.
            return self[(i + 1) % len(self)]
        return self.transform(img), label


class FolderDataset(Dataset):
    def __init__(self, root, tokenizer, transform, filter_labels=True):
        self.root, self.transform = root, transform
        samples = []
        with open(os.path.join(root, LABEL_FILE), encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                path, label = line.split("\t", 1)
                samples.append((path, label))
        self.samples = (
            [s for s in samples if tokenizer.is_valid(s[1])] if filter_labels else samples
        )
        self.skipped = len(samples) - len(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(os.path.join(self.root, path)) as img:
            return self.transform(img), label


def find_datasets(path, tokenizer, transform, filter_labels=True):
    """Return [(name, dataset)] for every LMDB or labels.txt folder under path."""
    if os.path.isfile(os.path.join(path, "data.mdb")):
        return [
            (
                os.path.basename(os.path.normpath(path)),
                LmdbDataset(path, tokenizer, transform, filter_labels),
            )
        ]
    if os.path.isfile(os.path.join(path, LABEL_FILE)):
        return [
            (
                os.path.basename(os.path.normpath(path)),
                FolderDataset(path, tokenizer, transform, filter_labels),
            )
        ]
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    found = []
    for entry in sorted(os.listdir(path)):
        sub = os.path.join(path, entry)
        if os.path.isdir(sub):
            for name, ds in find_datasets(sub, tokenizer, transform, filter_labels):
                found.append((os.path.join(entry, name) if name != entry else entry, ds))
    if not found:
        raise FileNotFoundError("no LMDB (data.mdb) or %s found under %s" % (LABEL_FILE, path))
    return found


def build_dataset(paths, tokenizer, transform, filter_labels=True):
    """Concatenate every dataset found under the given paths."""
    datasets = [
        ds for p in paths for _, ds in find_datasets(p, tokenizer, transform, filter_labels)
    ]
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


class Collate:
    """Batch: images (B, C, H, W), labels [str], targets (B, T) or None.

    targets is None when some label cannot be encoded (only possible when
    filtering is turned off); accuracy can still be computed from the labels.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        images = torch.stack([b[0] for b in batch])
        labels = [b[1] for b in batch]
        if all(self.tokenizer.is_valid(t) for t in labels):
            targets = self.tokenizer.encode_batch(labels)
        else:
            targets = None
        return images, labels, targets


def write_lmdb(samples, out_dir, map_size=1 << 30):
    """Write (image bytes, label) pairs as an LMDB in the format above."""
    if lmdb is None:
        raise ImportError("pip install lmdb to write LMDB datasets")
    os.makedirs(out_dir, exist_ok=True)
    env = lmdb.open(out_dir, map_size=map_size)
    count = 0
    with env.begin(write=True) as txn:
        for count, (image_bytes, label) in enumerate(samples, start=1):
            txn.put(b"image-%09d" % count, image_bytes)
            txn.put(b"label-%09d" % count, label.encode("utf-8"))
        txn.put(b"num-samples", str(count).encode())
    env.close()
    return count
