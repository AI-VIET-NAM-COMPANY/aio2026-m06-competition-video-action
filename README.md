# Cuộc thi nội bộ AIO2026: Nhận diện hành động trong video

[Mở notebook trên Google Colab](https://colab.research.google.com/github/AI-VIET-NAM-COMPANY/aio2026-m06-competition-video-action/blob/main/baseline_colab.ipynb)

## 1. Đề bài
Cho một clip ngắn (thư mục frame `.jpg`), dự đoán **một trong 51 hành động** của HMDB51.

- **Input:** `<mã clip>/frame_000.jpg, frame_001.jpg, ...` (tối đa 32 frame cách đều, giữ kích thước gốc).
- **Output:** tệp `predictions.txt`, mỗi dòng `<mã clip> <tên lớp>`, ví dụ `t48213 wave`.
- **Điểm:** top-1 accuracy. Bằng điểm thì xét macro-F1, sau đó xét thời điểm nộp sớm hơn.

## 2. Dữ liệu
| Tập | Số clip | Có nhãn | Dùng để |
|---|---|---|---|
| `train/<lớp>/<mã clip>` | 3992 | có | huấn luyện |
| `val/<lớp>/<mã clip>` | 710 | có | tự đánh giá |
| `test/<mã clip>` | 2064 | không | chạy mô hình, nộp file dự đoán |

Các clip cắt từ cùng một video gốc luôn nằm trong cùng một tập, nên điểm val phản ánh khả năng tổng quát hoá.

Bộ test gồm phần public (1044 clip, điểm hiện trên bảng xếp hạng trong thời gian thi) và phần private (1020 clip, xếp hạng chung cuộc), trộn lẫn. Mã clip là chữ `t` và 5 chữ số, không mang thông tin gì về nhãn.

### Tải về
Hai file dữ liệu nằm ở mục [Releases](../../releases/tag/v1) của repo này (bản `v1`). Notebook tải sẵn cả hai.

| File | Dung lượng | Nội dung |
|---|---|---|
| `train_val.zip` | 1,9 GB | `train/`, `val/`, `classes.json` |
| `test_inputs.zip` | 0,8 GB | `test/` gồm 2064 clip, không có nhãn |

Kiểm tra bộ test sau khi tải (SHA-256 của `test_inputs.zip`):

```
36717905e5dee42c161fd65aefd47905bfc33cf32796742137969afba3d4de15
```

## 3. Luật
1. Trọng số pre-train: **chỉ ImageNet** (1k hoặc 21k). Không dùng trọng số pre-train trên video (Kinetics, SSv2, ...) hay mô hình đa phương thức (CLIP, VLM).
2. Kiến trúc: CNN (ResNet, ConvNeXt, ...) và Transformer **encoder** (ViT, Swin, LS-ViT, ...).
3. Chỉ huấn luyện bằng `train` và `val` của cuộc thi. Không dùng bản HMDB51 đầy đủ hay dữ liệu video ngoài.
4. Không gán nhãn tay, không tra cứu nhãn của tập test dưới bất kỳ hình thức nào.
5. Các đội đứng đầu phải nộp mã huấn luyện để ban tổ chức chạy lại và kiểm tra.

## 4. Bắt đầu
Mở [`baseline_colab.ipynb`](https://colab.research.google.com/github/AI-VIET-NAM-COMPANY/aio2026-m06-competition-video-action/blob/main/baseline_colab.ipynb) trên Google Colab (GPU T4) rồi chạy lần lượt từng ô. Hoặc chạy tay:

```bash
pip install -r requirements.txt
python train.py --data ./data --model convnext_t --out runs/convnext_t
python predict.py --data_dir ./test --output predictions.txt --weights runs/convnext_t/model.pt
```

Colab bị ngắt thì chạy lại notebook **từ ô đầu tiên**, giữ nguyên lệnh train; chương trình train tiếp từ `last.pt`. Vì vậy `--out` phải nằm trên Google Drive.

Mỗi lần đổi cấu hình thì đổi thư mục `--out`. Giữ thư mục cũ thì chương trình không train lại, chỉ in điểm cũ.

## 5. Baseline
Train trên `train` (3992 clip), 10 epoch, seed 59, chọn epoch tốt nhất theo `val`.

| Mô hình | Số frame | val | public test | Thời gian/epoch (RTX A5000) | Vai trò |
|---|---|---|---|---|---|
| `convnext_t` + trung bình frame | 8 | 48.7% | 54.3% | 125 s | làm quen |
| `vit_s` + trung bình frame | 8 | 52.1% | 57.5% | 54 s | đối chứng |
| `lsvit_s` | 8 | **55.2%** | **57.1%** | 60 s | **baseline cần vượt** |
| `lsvit_b` | 16 | 62.3% | 60.0% | 233 s | tham khảo (nặng cho Colab) |

Thời gian trên Colab T4 sẽ lâu hơn (chưa đo).

## 6. Cách nộp bài
Nộp **file dự đoán** `predictions.txt` ở trang cuộc thi trên LMS (mục Benchmark). Không nộp code.

1. Tải bộ test `test_inputs.zip` (mục 2) rồi giải nén. File zip đã có sẵn thư mục `test/`, mỗi clip là `test/<mã clip>/frame_XXX.jpg`.
2. Chạy mô hình trên bộ test:
   `python predict.py --data_dir ./test --output predictions.txt --weights <đường dẫn model.pt>`
3. Nộp `predictions.txt`. Mỗi dòng là mã clip và tên lớp, cách nhau bởi dấu cách; đủ 2064 dòng, mỗi mã đúng một lần, tên lớp viết như trong `classes.json`:

```
t48213 wave
t10577 ride_bike
```

File sai định dạng bị từ chối ngay, kèm lý do, và không tính lượt. File đúng được chấm luôn: điểm public hiện trên bảng xếp hạng, điểm private công bố sau hạn chót. Mỗi đội tối đa 5 lượt mỗi ngày và chọn tối đa 2 bài để xét kết quả cuối. Bằng accuracy thì xét macro-F1.

**Giữ lại code và `model.pt`** của các bài định chọn: các đội đứng đầu phải gửi để ban tổ chức chạy lại `predict.py` trên bộ test và đối chiếu với file đã nộp.

## 7. Gợi ý cải tiến (xếp theo độ khó)
1. Tăng số frame (8 → 16), tăng số epoch.
2. Augmentation mạnh hơn (RandAugment, Mixup/CutMix), áp dụng **nhất quán cho cả clip**.
3. Label smoothing, layer-wise LR decay, EMA.
4. Đổi backbone: ConvNeXt-Small, Swin-T, ViT-S.
5. Mô hình hoá thời gian: temporal attention/transformer encoder trên đặc trưng từng frame; TSM; motion có dấu (LS-ViT hiện không phân biệt video xuôi và ngược).
6. Test-time augmentation, ensemble.
