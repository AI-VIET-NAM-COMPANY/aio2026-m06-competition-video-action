"""Huấn luyện một baseline. Bị ngắt (Colab) thì chạy lại đúng lệnh cũ, chương trình tự train tiếp.

    python train.py --data ./data --model convnext_t --out runs/convnext_t
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset import ClipDataset, ClipTransform, list_clips
from models import MODELS, build_model, normalization

SEED = 59


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, device, optimizer=None, scaler=None, accum=1):
    train = optimizer is not None
    model.train(train)
    loss_sum = correct = total = 0
    for step, (videos, labels) in enumerate(tqdm(loader, desc="train" if train else "val", leave=False), 1):
        videos, labels = videos.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(videos)
            loss = F.cross_entropy(logits, labels)
        if train:
            scaler.scale(loss / accum).backward()
            if step % accum == 0 or step == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        loss_sum += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)
    return loss_sum / total, correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục chứa train/, val/, classes.json")
    ap.add_argument("--model", default="convnext_t", choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5, help="LR của backbone; phần mới gấp 5 lần")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((data / "classes.json").read_text())
    mean, std = normalization(args.model)

    def loader(split, train):
        ds = ClipDataset(list_clips(data / split, classes), args.frames, ClipTransform(mean, std, train=train))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=train, num_workers=args.workers,
                          pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(SEED))

    train_loader, val_loader = loader("train", True), loader("val", False)

    model = build_model(args.model, len(classes), pretrained=True).to(device)
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr}, {"params": rest, "lr": args.lr * 5}],
                                  weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best, start = [], -1.0, 0
    last = out / "last.pt"
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, start = state["history"], state["best"], state["epoch"]
        print(f"Train tiếp từ epoch {start + 1}")

    for epoch in range(start, args.epochs):
        set_seed(SEED + epoch)
        train_loader.generator.manual_seed(SEED + epoch)
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, scaler, args.accum)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "seconds": time.time() - t0})
        print(f"Epoch {epoch + 1}/{args.epochs} | train_acc={train_acc:.4f} | val_loss={val_loss:.4f} "
              f"| val_acc={val_acc:.4f} | {history[-1]['seconds']:.0f}s", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({"model_name": args.model, "num_frames": args.frames, "classes": classes,
                        "model": model.state_dict()}, out / "model.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best": best, "epoch": epoch + 1}, last)
        (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"Best val_acc = {best:.4f}")


if __name__ == "__main__":
    main()
