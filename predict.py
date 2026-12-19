"""Tạo file dự đoán để nộp lên LMS:

    python predict.py --data_dir ./test --output predictions.txt --weights runs/lsvit_s/model.pt

Được sửa phần bên trong (ensemble, TTA, ...) nhưng giữ định dạng đầu ra: mỗi dòng "<mã clip> <tên lớp>".
Các đội đứng đầu gửi file này cùng model.pt để ban tổ chức chạy lại trên bộ test và đối chiếu với file đã nộp.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import ClipDataset, ClipTransform, list_clips
from models import build_model, normalization


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default=str(Path(__file__).parent / "model.pt"))
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    mean, std = normalization(ckpt["model_name"])
    clips = list_clips(args.data_dir)
    loader = DataLoader(ClipDataset(clips, ckpt["num_frames"], ClipTransform(mean, std)),
                        batch_size=args.batch_size, num_workers=args.workers)
    preds = []
    with torch.inference_mode():
        for videos, _ in loader:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                preds += model(videos.to(device)).argmax(1).tolist()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{vid} {ckpt['classes'][p]}\n" for (vid, _, _), p in zip(clips, preds)))
    print(f"Đã ghi {len(preds)} dự đoán vào {out}")


if __name__ == "__main__":
    main()
