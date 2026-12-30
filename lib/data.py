from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    from .model import crnn_out_len
except ImportError:
    from model import crnn_out_len

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPLITS = {"train": "iam-line-train.arrow",
          "validation": "iam-line-validation.arrow",
          "test": "iam-line-test.arrow"}

_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def load_split(name):
    path = DATA_DIR / SPLITS[name]
    with ipc.open_stream(path) as reader:
        batches = list(reader)
    df = pd.concat([b.to_pandas() for b in batches], ignore_index=True)
    df["split"] = name
    return df


def _resized_width(w, h, imgH):
    return max(int(w * imgH / h), 16)


def add_ctc_stats(df, imgH=32):
    """Adds columns:  new_w (width after resizing to height imgH),  T (CTC time steps),
    min_T (steps CTC needs for the label = length + one blank per repeated letter),
    feasible (T >= min_T).  Lines with feasible == False can never be aligned by CTC."""
    df = df.copy()
    new_w = []
    for b in df["image"]:
        w, h = Image.open(BytesIO(b["bytes"])).size      # reads the header only
        new_w.append(_resized_width(w, h, imgH))
    df["new_w"] = new_w
    df["T"] = [crnn_out_len(w) for w in new_w]
    df["min_T"] = [len(t) + sum(t[i] == t[i - 1] for i in range(1, len(t))) for t in df["text"]]
    df["feasible"] = df["T"] >= df["min_T"]
    return df


class LineDataset(Dataset):
    """Grayscale line images resized to height imgH keeping the aspect ratio.
    Returns (image (1,H,W) in [-1,1], label indices (int32), raw text)."""

    def __init__(self, df, codec, imgH=32, augment=None):
        df = df.reset_index(drop=True)
        self.images = [b["bytes"] for b in df["image"]]
        self.texts = df["text"].tolist()
        self.codec = codec
        self.imgH = imgH
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        img = Image.open(BytesIO(self.images[idx])).convert("L")
        # The width comes from the ORIGINAL image, so augmentation cannot change the number of CTC
        # steps. (A rotated canvas is much taller; keeping its aspect ratio would leave too few steps.)
        # TrOCR does the same thing in effect: it resizes every augmented image to a fixed size.
        w, h = img.size
        target = (_resized_width(w, h, self.imgH), self.imgH)
        if self.augment is not None:
            img = self.augment(img)
        img = img.resize(target, _BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32).copy()) / 255.0
        x = ((x - 0.5) / 0.5).unsqueeze(0)
        text = self.texts[idx]
        y = torch.tensor(self.codec.encode_one(text), dtype=torch.int32)
        return x, y, text


def collate(batch):
    """Pads on the right with white (1.0) and returns the real CTC length of every sample."""
    xs, ys, texts = zip(*batch)
    W = max(x.shape[2] for x in xs)
    imgs = torch.ones(len(xs), 1, xs[0].shape[1], W)
    for i, x in enumerate(xs):
        imgs[i, :, :, :x.shape[2]] = x
    in_lens = torch.tensor([crnn_out_len(x.shape[2]) for x in xs], dtype=torch.long)
    tgt_lens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    targets = torch.cat(ys)
    return imgs, targets, in_lens, tgt_lens, list(texts)
