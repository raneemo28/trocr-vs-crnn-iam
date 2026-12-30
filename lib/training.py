import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

try:
    from .data import collate
    from .utils import corpus_cer, corpus_wer, line_cer
except ImportError:
    from data import collate
    from utils import corpus_cer, corpus_wer, line_cer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_ctc():
    # reduction="none": we normalise per sample ourselves.
    # zero_infinity=True: a line CTC cannot align gets loss 0 and no gradient (instead of NaN);
    # we COUNT those lines (loss == 0) so they can never go unnoticed again.
    return nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)


def train_one_epoch(model, loader, criterion, optimizer, device, scheduler=None, clip=5.0):
    model.train()
    total, n, n_zero = 0.0, 0, 0
    for imgs, targets, in_lens, tgt_lens, _ in loader:
        logits = model(imgs.to(device))                                  # (T, B, C)
        assert logits.size(0) == int(in_lens.max()), "CTC length formula and model disagree"
        log_probs = logits.log_softmax(2)
        per_sample = criterion(log_probs, targets, in_lens, tgt_lens)   # (B,)
        n_zero += int((per_sample == 0).sum())                           # un-alignable lines
        loss = (per_sample / tgt_lens.to(per_sample.device).clamp(min=1)).mean()
        assert torch.isfinite(loss), "loss is not finite"
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(tgt_lens)
        n += len(tgt_lens)
    return {"loss": total / n, "n_zero_loss": n_zero}


@torch.no_grad()
def evaluate(model, loader, codec, device):
    """Greedy decoding. CER / WER are corpus level and case-sensitive."""
    model.eval()
    preds, gts = [], []
    for imgs, _, in_lens, _, texts in loader:
        logits = model(imgs.to(device))
        preds += codec.decode_greedy(logits, in_lens)
        gts += texts
    return {"cer": corpus_cer(preds, gts), "wer": corpus_wer(preds, gts), "preds": preds, "gts": gts}


def fit(model, train_loader, val_loader, codec, device, epochs, lr=1e-3, weight_decay=1e-2,
        ckpt_path=None, patience=None):
    """Trains with AdamW + one-cycle schedule; keeps the epoch with the best validation CER."""
    model.to(device)
    criterion = make_ctc()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.1)
    best = {"cer": float("inf"), "epoch": 0, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler)
        va = evaluate(model, val_loader, codec, device)
        history.append({"epoch": epoch, "train_loss": tr["loss"], "val_cer": va["cer"], "val_wer": va["wer"]})
        flag = ""
        if va["cer"] < best["cer"]:
            best = {"cer": va["cer"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if ckpt_path:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best["state"], ckpt_path)
            flag = "  <- best"
        print(f"epoch {epoch:3d}/{epochs}  train_loss/char {tr['loss']:.4f}  val_CER {va['cer']:.4f}  "
              f"val_WER {va['wer']:.4f}  un-alignable lines {tr['n_zero_loss']}  {time.time() - t0:.0f}s{flag}")
        if patience and epoch - best["epoch"] >= patience:
            print(f"early stop: no improvement for {patience} epochs")
            break
    model.load_state_dict(best["state"])
    return history, best


def overfit_test(make_model, dataset, codec, device, n=32, bs=16, max_epochs=400, lr=1e-3,
                 target_cer=0.03, log_every=25):
    """Sanity check BEFORE real training: a fresh model must memorise n training lines.
    `dataset` must NOT use augmentation. Passing means data, labels, lengths, loss and decoding agree."""
    set_seed(0)
    subset = Subset(dataset, list(range(n)))
    train_loader = DataLoader(subset, batch_size=bs, shuffle=True, collate_fn=collate)
    eval_loader = DataLoader(subset, batch_size=bs, shuffle=False, collate_fn=collate)
    model = make_model().to(device)
    criterion = make_ctc()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    passed, ev = False, None
    for epoch in range(1, max_epochs + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        if epoch % log_every == 0 or epoch == max_epochs:
            ev = evaluate(model, eval_loader, codec, device)
            print(f"overfit epoch {epoch:3d}  loss/char {tr['loss']:.4f}  CER on the {n} lines {ev['cer']:.4f}  "
                  f"un-alignable {tr['n_zero_loss']}")
            if ev["cer"] <= target_cer and tr["n_zero_loss"] == 0:
                passed = True
                break
    for g, p in list(zip(ev["gts"], ev["preds"]))[:3]:
        print("  truth:", g, "\n  pred :", p)
    print("OVERFIT TEST", "PASSED" if passed else
          "FAILED - check: blank index 0 unused by labels, (T,B,C) order, lengths, image background, learning rate")
    return {"passed": passed, "cer": ev["cer"], "epochs": epoch}


@torch.no_grad()
def benchmark_speed(model, dataset, codec, device, n=None, warmup=10):
    """Sentences per second at batch size 1 on already-preprocessed tensors
    (forward pass + greedy decoding; image loading is not counted)."""
    model.eval()
    count = len(dataset) if n is None else min(n, len(dataset))
    xs = [dataset[i][0].unsqueeze(0).to(device) for i in range(count)]
    lens = [torch.tensor([x.shape[3] // 4 + 1]) for x in xs]
    for x, l in list(zip(xs, lens))[:warmup]:
        codec.decode_greedy(model(x), l)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for x, l in zip(xs, lens):
        codec.decode_greedy(model(x), l)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return count / (time.time() - t0)


def save_predictions(path, gts, preds):
    """CSV with truth, prediction and per-line CER - keep one for every run."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": gts, "prediction": preds,
                  "line_cer": [line_cer(p, g) for p, g in zip(preds, gts)]}).to_csv(path, index=False)
